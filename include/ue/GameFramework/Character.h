#pragma once

#include "GameFramework/Pawn.h"
#include "Components/SkeletalMeshComponent.h"

enum EMovementMode : uint8 {
    MOVE_None       = 0,
    MOVE_Walking    = 1,
    MOVE_NavWalking = 2,
    MOVE_Falling    = 3,
    MOVE_Swimming   = 4,
    MOVE_Flying     = 5,
    MOVE_Custom     = 6
};

class UCapsuleComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(UCapsuleComponent, UPrimitiveComponent, Engine)
public:
    float CapsuleHalfHeight = 88.f;
    float CapsuleRadius = 34.f;

    void InitCapsuleSize(float InRadius, float InHalfHeight) {
        CapsuleRadius = InRadius;
        CapsuleHalfHeight = InHalfHeight;
        UpdateBounds();
        if (bRegistered) SyncCollisionBody();
    }
    void SetCapsuleSize(float InRadius, float InHalfHeight, bool bUpdateOverlaps = true) {
        (void)bUpdateOverlaps;
        InitCapsuleSize(InRadius, InHalfHeight);
    }
    float GetScaledCapsuleRadius() const { return CapsuleRadius; }
    float GetScaledCapsuleHalfHeight() const { return CapsuleHalfHeight; }

    virtual void RegisterComponent() override;
    virtual void SyncCollisionBody() override;

    virtual void UpdateBounds() override {
        FVector loc = GetComponentLocation();
        FVector ext(CapsuleRadius, CapsuleRadius, CapsuleHalfHeight);
        Bounds = FBoxSphereBounds(loc, ext, ext.Size());
    }
};

class UCharacterMovementComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UCharacterMovementComponent, UActorComponent, Engine)
public:
    class ACharacter* CharacterOwner = nullptr;
    EMovementMode MovementMode = MOVE_Walking;
    FVector Velocity = FVector::ZeroVector;
    FRotator RotationRate = FRotator(0.0, 540.0, 0.0);
    float MaxWalkSpeed = 600.f;          // cm/s
    float MaxSwimSpeed = 300.f;          // cm/s
    float MaxAcceleration = 2048.f;      // cm/s^2
    float BrakingDecelerationWalking = 2048.f;
    float BrakingDecelerationFalling = 0.f;
    float BrakingDecelerationSwimming = 600.f;
    float JumpZVelocity = 420.f;         // cm/s
    float GravityZ = -980.f;             // cm/s^2
    float GravityScale = 1.f;
    float MaxStepHeight = 45.f;
    float WalkableFloorZ = 0.71f;        // cos(~45 deg)
    bool bIsCrouching = false;
    bool bOrientRotationToMovement = false;
    bool bUseControllerDesiredRotation = false;
    UPrimitiveComponent* CurrentFloorBase = nullptr;
    FVector LastFloorBaseLocation = FVector::ZeroVector;

    bool IsMovingOnGround() const { return MovementMode == MOVE_Walking || MovementMode == MOVE_NavWalking; }
    bool IsFalling() const { return MovementMode == MOVE_Falling; }
    bool IsSwimming() const { return MovementMode == MOVE_Swimming; }
    void SetMovementMode(EMovementMode NewMode) { MovementMode = NewMode; }
    void SetGroundMovementMode(EMovementMode NewGroundMode) { MovementMode = NewGroundMode; }
    void DisableMovement() { MovementMode = MOVE_None; Velocity = FVector::ZeroVector; }
    void StopMovementImmediately() { Velocity = FVector::ZeroVector; }

    void DoJump();
    void TickMovement(float DeltaSeconds);

    // Client-side prediction & authoritative server reconciliation (keyed by component ObjectId)
    void SubmitPredictedMove(uint32 Seq, float DeltaSeconds, const FVector& MoveInput, bool bJump);
    void ReconcileAuthoritativeState(uint32 AckSeq, const FVector& AuthPos, const FVector& AuthVel, bool bGrounded);
    double GetLastReconciliationErrorCm() const;
    size_t GetUnackedPredictedMoveCount() const;
};

class ACharacter : public APawn {
    OOOVIO_DECLARE_CLASS(ACharacter, APawn, Engine)
public:
    static inline FName MeshComponentName = FName(TEXT("CharacterMesh0"));
    static inline FName CharacterMovementComponentName = FName(TEXT("CharMoveComp"));
    static inline FName CapsuleComponentName = FName(TEXT("CollisionCylinder"));

    UCapsuleComponent* CapsuleComponent = nullptr;
    UCharacterMovementComponent* CharacterMovement = nullptr;
    USkeletalMeshComponent* Mesh = nullptr;

    ACharacter();
    explicit ACharacter(const FObjectInitializer& ObjectInitializer);

    UCapsuleComponent* GetCapsuleComponent() const { return CapsuleComponent; }
    UCharacterMovementComponent* GetCharacterMovement() const { return CharacterMovement; }
    USkeletalMeshComponent* GetMesh() const { return Mesh; }

    virtual float PlayAnimMontage(UAnimMontage* AnimMontage, float InPlayRate = 1.f, FName StartSectionName = NAME_None);
    virtual void StopAnimMontage(UAnimMontage* AnimMontage = nullptr);

    void Jump();
    void StopJumping();
    void Crouch();
    void UnCrouch();

    virtual void Tick(float DeltaSeconds) override;
};
