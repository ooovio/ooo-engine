#include "GameFramework/Character.h"
#include "ooovio/vio_sim_ext.h"
#include "ooovio/vio_net_advanced.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {
struct FPawnReflectedPropsRegistrar {
    FPawnReflectedPropsRegistrar() {
        ooovio::RegisterReflectedProperty(APawn::StaticClass(), "AIControllerClass", &APawn::AIControllerClass);
    }
};
static FPawnReflectedPropsRegistrar GPawnReflectedPropsRegistrar;
} // namespace

void AController::Possess(APawn* InPawn) {
    if (PawnPrivate == InPawn) return;
    if (PawnPrivate) PawnPrivate->UnPossessed();
    PawnPrivate = InPawn;
    if (PawnPrivate) PawnPrivate->PossessedBy(this);
}

void AController::UnPossess() {
    if (PawnPrivate) {
        PawnPrivate->UnPossessed();
        PawnPrivate = nullptr;
    }
}

void UCapsuleComponent::RegisterComponent() {
    UPrimitiveComponent::RegisterComponent();
    UpdateBounds();
    SyncCollisionBody();
}

void UCapsuleComponent::SyncCollisionBody() {
    UWorld* W = GetWorld();
    if (!W) return;
    if (!IsCollisionEnabled()) {
        if (CollisionBodyId.IsValid()) {
            W->Collision.UpdateBodyState(CollisionBodyId, false, CollisionBlockMask);
        }
        return;
    }
    const double r = std::max(4.0, static_cast<double>(CapsuleRadius));
    const double h = std::max(8.0, static_cast<double>(CapsuleHalfHeight));
    const FBox local_box(FVector(-r, -r, -h), FVector(r, r, h));
    CollisionBodyId = W->Collision.AddOrUpdateLazyBody(
        CollisionBodyId,
        local_box,
        [r, h]() -> std::shared_ptr<ooovio::BVHMesh> {
            const float rf = static_cast<float>(r);
            const float hf = static_cast<float>(h);
            const float v[8][3] = {
                {-rf, -rf, -hf}, { rf, -rf, -hf}, { rf,  rf, -hf}, {-rf,  rf, -hf},
                {-rf, -rf,  hf}, { rf, -rf,  hf}, { rf,  rf,  hf}, {-rf,  rf,  hf}
            };
            static constexpr int kIdx[12][3] = {
                {0,2,1},{0,3,2}, {4,5,6},{4,6,7},
                {0,1,5},{0,5,4}, {2,3,7},{2,7,6},
                {0,4,7},{0,7,3}, {1,2,6},{1,6,5}
            };
            std::vector<ooovio::BVHTriangle> tris;
            tris.reserve(12);
            for (int i = 0; i < 12; ++i) {
                ooovio::BVHTriangle t{};
                std::memcpy(t.v0, v[kIdx[i][0]], sizeof(t.v0));
                std::memcpy(t.v1, v[kIdx[i][1]], sizeof(t.v1));
                std::memcpy(t.v2, v[kIdx[i][2]], sizeof(t.v2));
                tris.push_back(t);
            }
            auto bvh = std::make_shared<ooovio::BVHMesh>();
            bvh->Build(std::move(tris));
            return bvh;
        },
        GetComponentTransform(),
        true,
        CollisionBlockMask,
        this,
        GetOwner());
}

void UCharacterMovementComponent::DoJump() {
    if (MovementMode == MOVE_Walking) {
        Velocity.Z = static_cast<double>(JumpZVelocity);
        MovementMode = MOVE_Falling;
    }
}

void UCharacterMovementComponent::TickMovement(float DeltaSeconds) {
    if (!CharacterOwner || DeltaSeconds <= 0.f) return;
    UWorld* W = CharacterOwner->GetWorld();
    UCapsuleComponent* Cap = CharacterOwner->GetCapsuleComponent();
    if (!Cap) return;

    const double dt = static_cast<double>(DeltaSeconds);
    const double halfH = static_cast<double>(Cap->GetScaledCapsuleHalfHeight());
    const double rad = static_cast<double>(Cap->GetScaledCapsuleRadius());

    FVector input = CharacterOwner->ConsumeMovementInputVector();
    if (input.SizeSquared() > 1.0) input.Normalize();

    // Carry character smoothly along moving floor platform delta
    FVector curPos = CharacterOwner->GetActorLocation();
    if (MovementMode == MOVE_Walking && CurrentFloorBase && IsValid(CurrentFloorBase)) {
        FVector newBaseLoc = CurrentFloorBase->GetComponentLocation();
        FVector baseDelta = newBaseLoc - LastFloorBaseLocation;
        if (!baseDelta.IsNearlyZero(1e-5)) {
            curPos += baseDelta;
        }
        LastFloorBaseLocation = newBaseLoc;
    }

    // Horizontal acceleration & braking (modulated by PhysicalMaterial ground friction when present)
    FVector horizInput(input.X, input.Y, 0.0);
    FVector horizVel(Velocity.X, Velocity.Y, 0.0);
    double maxSpd = static_cast<double>(
        (MovementMode == MOVE_Swimming) ? MaxSwimSpeed : (bIsCrouching ? MaxWalkSpeed * 0.5f : MaxWalkSpeed));

    float floor_friction = 1.0f;
    if (CurrentFloorBase && IsValid(CurrentFloorBase) && CurrentFloorBase->PhysMaterial) {
        floor_friction = FMath::Clamp(CurrentFloorBase->PhysMaterial->Friction / 0.7f, 0.05f, 3.0f);
    }

    if (!horizInput.IsNearlyZero(1e-4)) {
        horizVel += horizInput * static_cast<double>(MaxAcceleration * floor_friction) * dt;
        double spd = horizVel.Size();
        if (spd > maxSpd) horizVel = horizVel * (maxSpd / spd);
    } else if (MovementMode == MOVE_Walking || MovementMode == MOVE_Swimming) {
        double spd = horizVel.Size();
        double decel_base = (MovementMode == MOVE_Swimming)
            ? static_cast<double>(BrakingDecelerationSwimming)
            : static_cast<double>(BrakingDecelerationWalking * floor_friction);
        double decel = decel_base * dt;
        if (spd <= decel) horizVel = FVector::ZeroVector;
        else horizVel = horizVel * ((spd - decel) / spd);
    }

    Velocity.X = horizVel.X;
    Velocity.Y = horizVel.Y;

    if (MovementMode == MOVE_Falling) {
        Velocity.Z += static_cast<double>(GravityZ * GravityScale) * dt;
    } else if (MovementMode == MOVE_Flying) {
        Velocity.Z = input.Z * maxSpd;
    } else if (MovementMode == MOVE_Swimming) {
        Velocity.Z = FMath::Lerp(Velocity.Z, input.Z * maxSpd, FMath::Clamp(dt * 4.0, 0.0, 1.0));
    }

    FVector desiredPos = curPos + Velocity * dt;

    // Consume live skeletal Root Motion from AnimInstance (rotated into world space, applied BEFORE wall sweep!)
    if (USkeletalMeshComponent* SkelMesh = CharacterOwner->GetMesh()) {
        if (SkelMesh->AnimScriptInstance && SkelMesh->AnimScriptInstance->bEnableRootMotion) {
            const FTransform rm = SkelMesh->AnimScriptInstance->ConsumeRootMotion();
            if (!rm.Translation.IsNearlyZero(1e-4)) {
                const FVector rm_ws = CharacterOwner->GetActorQuat().RotateVector(rm.Translation);
                desiredPos += rm_ws;
            }
            if (std::fabs(rm.Rotation.W) < 0.999999) {
                const FRotator rm_rot = rm.Rotation.Rotator();
                if (std::fabs(rm_rot.Yaw) > 1e-4) {
                    FRotator ar = CharacterOwner->GetActorRotation();
                    ar.Yaw += rm_rot.Yaw;
                    CharacterOwner->SetActorRotation(ar);
                }
            }
        }
    }

    if (W) {
        // Check if submerged inside any UVioWaterBodyComponent
        bool in_water = false;
        double water_z = 0.0;
        for (UPrimitiveComponent* pc : W->PrimitiveComponents) {
            if (!pc || !pc->IsVisible()) continue;
            if (auto* wb = Cast<UVioWaterBodyComponent>(pc)) {
                FVector wn;
                double wz = 0.0;
                wb->SampleWaterHeightAndNormal(desiredPos, wz, wn);
                const FBox wbox = wb->Bounds.GetBox();
                const bool inside_xy = (desiredPos.X >= wbox.Min.X && desiredPos.X <= wbox.Max.X &&
                                        desiredPos.Y >= wbox.Min.Y && desiredPos.Y <= wbox.Max.Y);
                if (desiredPos.Z < wz - 5.0 && inside_xy) {
                    in_water = true;
                    water_z = wz;
                    break;
                }
            }
        }
        if (in_water) {
            MovementMode = MOVE_Swimming;
            CurrentFloorBase = nullptr;
            if (desiredPos.Z > water_z - 5.0 && Velocity.Z > 0.0) {
                desiredPos.Z = water_z - 5.0;
            }
        } else if (MovementMode == MOVE_Swimming) {
            MovementMode = MOVE_Falling;
        }

        FCollisionQueryParams params;
        params.AddIgnoredActor(CharacterOwner);

        // Horizontal obstacle sweep (prevent walking into walls; allow step-up up to MaxStepHeight)
        FVector horizDelta(desiredPos.X - curPos.X, desiredPos.Y - curPos.Y, 0.0);
        if (horizDelta.SizeSquared() > 1e-6) {
            FHitResult wallHit;
            FCollisionShape capShape = FCollisionShape::MakeCapsule(static_cast<float>(rad), static_cast<float>(halfH));
            if (W->SweepSingleByChannel(wallHit, curPos + FVector(0, 0, 2.0),
                                        curPos + horizDelta + FVector(0, 0, 2.0),
                                        FQuat::Identity, ECC_WorldStatic, capShape, params)) {
                if (wallHit.ImpactNormal.Z < static_cast<double>(WalkableFloorZ)) {
                    // Slide along wall plane
                    FVector n2d(wallHit.ImpactNormal.X, wallHit.ImpactNormal.Y, 0.0);
                    n2d = n2d.GetSafeNormal();
                    double into = FVector::DotProduct(horizDelta, n2d);
                    if (into < 0.0) {
                        desiredPos.X -= n2d.X * into;
                        desiredPos.Y -= n2d.Y * into;
                        Velocity.X -= n2d.X * FVector::DotProduct(Velocity, n2d);
                        Velocity.Y -= n2d.Y * FVector::DotProduct(Velocity, n2d);
                    }
                }
            }
        }

        // Floor detection & landing raycast from capsule center down past feet
        if (MovementMode != MOVE_Swimming && MovementMode != MOVE_Flying) {
            FHitResult floorHit;
            double traceStartZ = std::max(curPos.Z, desiredPos.Z) + static_cast<double>(MaxStepHeight);
            double traceEndZ = desiredPos.Z - halfH - (MovementMode == MOVE_Walking ? static_cast<double>(MaxStepHeight) : 4.0);
            bool hitFloor = W->LineTraceSingleByChannel(
                floorHit,
                FVector(desiredPos.X, desiredPos.Y, traceStartZ),
                FVector(desiredPos.X, desiredPos.Y, traceEndZ),
                ECC_Visibility, params);

            if (hitFloor && floorHit.ImpactNormal.Z >= static_cast<double>(WalkableFloorZ)) {
                double standZ = floorHit.ImpactPoint.Z + halfH;
                if (MovementMode == MOVE_Walking || (Velocity.Z <= 0.0 && desiredPos.Z <= standZ + 2.0)) {
                    desiredPos.Z = standZ;
                    Velocity.Z = 0.0;
                    MovementMode = MOVE_Walking;
                    CurrentFloorBase = floorHit.GetComponent();
                    if (CurrentFloorBase) {
                        LastFloorBaseLocation = CurrentFloorBase->GetComponentLocation();
                    }
                }
            } else if (MovementMode == MOVE_Walking) {
                MovementMode = MOVE_Falling;
                CurrentFloorBase = nullptr;
            }
        }
    }

    CharacterOwner->SetActorLocation(desiredPos);
}

namespace {
std::unordered_map<ooovio::Uuid7, FVioPredictionController>& GetMovePredictionControllers() {
    static std::unordered_map<ooovio::Uuid7, FVioPredictionController> map;
    return map;
}
} // namespace

void UCharacterMovementComponent::SubmitPredictedMove(uint32 Seq, float DeltaSeconds, const FVector& MoveInput, bool bJump) {
    auto& ctrl = GetMovePredictionControllers()[ObjectId];
    FVioKinematicConfig cfg{};
    cfg.max_speed_cm_s = MaxWalkSpeed;
    cfg.acceleration_cm_s2 = MaxAcceleration;
    cfg.gravity_z_cm_s2 = GravityZ * GravityScale;
    cfg.jump_z_velocity_cm_s = JumpZVelocity;
    ctrl.SetConfig(cfg);
    if (ctrl.GetUnackedMoveCount() == 0 && ctrl.GetLastAckedSeq() == 0 && CharacterOwner) {
        ctrl.ResetState(CharacterOwner->GetActorLocation(), Velocity, IsMovingOnGround());
    }
    FVioMoveCommand cmd{};
    cmd.seq = Seq;
    cmd.dt = DeltaSeconds;
    cmd.move_input = MoveInput;
    cmd.jump = bJump;
    ctrl.PushAndPredict(cmd);
    Velocity = ctrl.GetVelocity();
    MovementMode = ctrl.IsGrounded() ? MOVE_Walking : MOVE_Falling;
    if (CharacterOwner) CharacterOwner->SetActorLocation(ctrl.GetPosition());
}

void UCharacterMovementComponent::ReconcileAuthoritativeState(uint32 AckSeq, const FVector& AuthPos, const FVector& AuthVel, bool bGrounded) {
    auto& ctrl = GetMovePredictionControllers()[ObjectId];
    FVioAuthState auth{};
    auth.ack_seq = AckSeq;
    auth.position = AuthPos;
    auth.velocity = AuthVel;
    auth.grounded = bGrounded;
    ctrl.ReconcileWithServer(auth);
    Velocity = ctrl.GetVelocity();
    MovementMode = ctrl.IsGrounded() ? MOVE_Walking : MOVE_Falling;
    if (CharacterOwner) CharacterOwner->SetActorLocation(ctrl.GetPosition());
}

double UCharacterMovementComponent::GetLastReconciliationErrorCm() const {
    auto& map = GetMovePredictionControllers();
    auto it = map.find(ObjectId);
    return (it != map.end()) ? it->second.GetReconciliationErrorCm() : 0.0;
}

size_t UCharacterMovementComponent::GetUnackedPredictedMoveCount() const {
    auto& map = GetMovePredictionControllers();
    auto it = map.find(ObjectId);
    return (it != map.end()) ? it->second.GetUnackedMoveCount() : 0u;
}

ACharacter::ACharacter()
    : ACharacter(FObjectInitializer::Get()) {}

ACharacter::ACharacter(const FObjectInitializer& ObjectInitializer) {
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.bStartWithTickEnabled = true;

    CapsuleComponent = ObjectInitializer.CreateDefaultSubobject<UCapsuleComponent>(this, CapsuleComponentName);
    CapsuleComponent->InitCapsuleSize(34.f, 88.f);
    SetRootComponent(CapsuleComponent);

    CharacterMovement = ObjectInitializer.CreateDefaultSubobject<UCharacterMovementComponent>(this, CharacterMovementComponentName);
    CharacterMovement->CharacterOwner = this;
    CharacterMovement->OwnerPrivate = this;
    OwnedComponents.Add(CharacterMovement);

    Mesh = ObjectInitializer.CreateDefaultSubobject<USkeletalMeshComponent>(this, MeshComponentName);
    Mesh->SetupAttachment(CapsuleComponent);
}

float ACharacter::PlayAnimMontage(UAnimMontage* AnimMontage, float InPlayRate, FName StartSectionName) {
    if (!AnimMontage || !Mesh) return 0.0f;
    return Mesh->PlayMontageAsset(AnimMontage, InPlayRate, StartSectionName);
}

void ACharacter::StopAnimMontage(UAnimMontage* AnimMontage) {
    if (Mesh) Mesh->StopMontageAsset(AnimMontage);
}

void ACharacter::Jump() {
    if (CharacterMovement) CharacterMovement->DoJump();
}

void ACharacter::StopJumping() {
    if (CharacterMovement && CharacterMovement->Velocity.Z > 0.0) {
        CharacterMovement->Velocity.Z *= 0.5;
    }
}

void ACharacter::Crouch() {
    if (CharacterMovement) CharacterMovement->bIsCrouching = true;
    if (CapsuleComponent) CapsuleComponent->InitCapsuleSize(34.f, 44.f);
}

void ACharacter::UnCrouch() {
    if (CharacterMovement) CharacterMovement->bIsCrouching = false;
    if (CapsuleComponent) CapsuleComponent->InitCapsuleSize(34.f, 88.f);
}

void ACharacter::Tick(float DeltaSeconds) {
    APawn::Tick(DeltaSeconds);
    if (CharacterMovement) CharacterMovement->TickMovement(DeltaSeconds);
}
