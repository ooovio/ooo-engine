#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "GameFramework/Pawn.h"
#include "Curves/CurveFloat.h"

class UProjectileMovementComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UProjectileMovementComponent, UActorComponent, Engine)
public:
    float InitialSpeed = 0.0f;
    float MaxSpeed = 0.0f;
    FVector Velocity = FVector::ZeroVector;
    float ProjectileGravityScale = 1.0f;
    bool bRotationFollowsVelocity = false;
    bool bInitialVelocityInLocalSpace = true;
    bool bShouldBounce = false;
    float Bounciness = 0.6f;
    float Friction = 0.2f;
    bool bIsHomingProjectile = false;
    float HomingAccelerationMagnitude = 0.0f;
    TWeakObjectPtr<USceneComponent> HomingTargetComponent;
    USceneComponent* UpdatedComponent = nullptr;
    ECollisionChannel TraceChannel = ECC_WorldDynamic;

    void SetUpdatedComponent(USceneComponent* NewUpdatedComponent) {
        UpdatedComponent = NewUpdatedComponent;
    }

    USceneComponent* GetUpdatedComponent() const {
        if (UpdatedComponent) return UpdatedComponent;
        AActor* Owner = GetOwner();
        return Owner ? Owner->GetRootComponent() : nullptr;
    }

    void SetVelocityInLocalSpace(const FVector& NewVelocity) {
        USceneComponent* Target = GetUpdatedComponent();
        if (Target) {
            Velocity = Target->GetComponentQuat().RotateVector(NewVelocity);
        } else {
            Velocity = NewVelocity;
        }
    }

    void StopMovementImmediately() {
        Velocity = FVector::ZeroVector;
    }

    virtual void InitializeComponent() override {
        USceneComponent* Target = GetUpdatedComponent();
        if (!UpdatedComponent && Target) {
            UpdatedComponent = Target;
        }

        if (InitialSpeed > 0.0f) {
            FVector Dir = Velocity.IsNearlyZero() ? FVector::ForwardVector : Velocity.GetSafeNormal();
            FVector Desired = Dir * static_cast<double>(InitialSpeed);
            if (bInitialVelocityInLocalSpace && Target) {
                Velocity = Target->GetComponentQuat().RotateVector(Desired);
            } else {
                Velocity = Desired;
            }
        } else if (bInitialVelocityInLocalSpace && Target && !Velocity.IsNearlyZero()) {
            Velocity = Target->GetComponentQuat().RotateVector(Velocity);
        }

        if (MaxSpeed > 0.0f) {
            const double SpeedSq = Velocity.SizeSquared();
            const double MaxSq = static_cast<double>(MaxSpeed) * static_cast<double>(MaxSpeed);
            if (SpeedSq > MaxSq) {
                Velocity = Velocity.GetSafeNormal() * static_cast<double>(MaxSpeed);
            }
        }

        if (bRotationFollowsVelocity && Target && !Velocity.IsNearlyZero()) {
            Target->SetWorldRotation(Velocity.Rotation());
        }
    }

    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override {
        (void)TickType;
        (void)ThisTickFunction;
        TickComponent(DeltaTime);
    }

    virtual void TickComponent(float DeltaTime) {
        if (DeltaTime <= 0.0f) return;

        USceneComponent* Target = GetUpdatedComponent();
        if (!Target) return;

        if (!bInitialized && InitialSpeed > 0.0f && Velocity.IsNearlyZero()) {
            InitializeComponent();
        }

        FVector Accel(0.0, 0.0, -980.0 * static_cast<double>(ProjectileGravityScale));
        if (bIsHomingProjectile && HomingTargetComponent.IsValid()) {
            const FVector ToTarget = (HomingTargetComponent->GetComponentLocation() - Target->GetComponentLocation()).GetSafeNormal();
            Accel += ToTarget * static_cast<double>(HomingAccelerationMagnitude);
        }

        Velocity += Accel * static_cast<double>(DeltaTime);

        if (MaxSpeed > 0.0f) {
            const double SpeedSq = Velocity.SizeSquared();
            const double MaxSq = static_cast<double>(MaxSpeed) * static_cast<double>(MaxSpeed);
            if (SpeedSq > MaxSq) {
                Velocity = Velocity.GetSafeNormal() * static_cast<double>(MaxSpeed);
            }
        }

        const FVector OldLocation = Target->GetComponentLocation();
        const FVector MoveDelta = Velocity * static_cast<double>(DeltaTime);
        if (MoveDelta.IsNearlyZero()) return;

        FVector NewLocation = OldLocation + MoveDelta;
        UWorld* World = GetWorld();
        if (World) {
            FCollisionQueryParams Params;
            AActor* Owner = GetOwner();
            if (Owner) {
                Params.AddIgnoredActor(Owner);
                if (APawn* Inst = Owner->GetInstigator()) {
                    Params.AddIgnoredActor(Inst);
                }
            }
            FHitResult Hit;
            const double Radius = FMath::Max(4.0, Target->Bounds.SphereRadius);
            if (World->SweepSingleByChannel(Hit, OldLocation, NewLocation, Target->GetComponentQuat(),
                                            TraceChannel, FCollisionShape::MakeSphere(static_cast<float>(Radius)), Params)) {
                NewLocation = Hit.Location;
                if (auto* PrimTarget = Cast<UPrimitiveComponent>(Target)) {
                    AActor* HitActor = Hit.GetActor();
                    UPrimitiveComponent* HitComp = Hit.GetComponent();
                    if (HitActor && HitActor != Owner) {
                        PrimTarget->OnComponentBeginOverlap.Broadcast(PrimTarget, HitActor, HitComp, 0, true, Hit);
                        if (Owner && !Owner->IsHidden() && IsActive()) {
                            PrimTarget->OnComponentHit.Broadcast(PrimTarget, HitActor, HitComp, Hit.ImpactNormal, Hit);
                        }
                    }
                }
                if (bShouldBounce) {
                    const FVector Normal = Hit.ImpactNormal.GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
                    const double VDotN = FVector::DotProduct(Velocity, Normal);
                    if (VDotN < 0.0) {
                        FVector NormalVel = Normal * VDotN;
                        FVector TangentVel = Velocity - NormalVel;
                        Velocity = TangentVel * static_cast<double>(FMath::Clamp(1.0f - Friction, 0.0f, 1.0f))
                                 - NormalVel * static_cast<double>(Bounciness);
                    }
                } else {
                    StopMovementImmediately();
                }
            }
        }

        Target->SetWorldLocation(NewLocation);
        if (bRotationFollowsVelocity && !Velocity.IsNearlyZero()) {
            Target->SetWorldRotation(Velocity.Rotation());
        }
    }
};
