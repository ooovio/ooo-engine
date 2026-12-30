#pragma once

#include "Engine/World.h"
#include "InputCoreTypes.h"

enum class EAutoPossessAI : uint8 {
    Disabled = 0,
    PlacedInWorld = 1,
    Spawned = 2,
    PlacedInWorldOrSpawned = 3
};

struct FInputActionHandlerSignature {
    FSimpleDelegate ManualDelegate;
    FSimpleDelegate& GetDelegateForManualSet() { return ManualDelegate; }
};

struct FInputActionBinding {
    FName ActionName = NAME_None;
    EInputEvent KeyEvent = IE_Pressed;
    bool bConsumeInput = true;
    bool bExecuteWhenPaused = false;
    FInputActionHandlerSignature ActionDelegate;

    FInputActionBinding() = default;
    FInputActionBinding(FName InActionName, EInputEvent InKeyEvent)
        : ActionName(InActionName), KeyEvent(InKeyEvent) {}
};

class UInputComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UInputComponent, UActorComponent, Engine)
public:
    TArray<FInputActionBinding> ActionBindings;

    FInputActionBinding& AddActionBinding(FInputActionBinding Binding) {
        return ActionBindings.Emplace_GetRef(std::move(Binding));
    }

    template <typename UserClass, typename FuncType>
    FInputActionBinding& BindAction(FName ActionName, int32 KeyEvent, UserClass* Object, FuncType Func) {
        (void)Object; (void)Func;
        return ActionBindings.Emplace_GetRef(ActionName, static_cast<EInputEvent>(KeyEvent));
    }
    template <typename UserClass, typename FuncType>
    FInputActionBinding& BindKey(FKey Key, int32 KeyEvent, UserClass* Object, FuncType Func) {
        (void)Key; (void)Object; (void)Func;
        return ActionBindings.Emplace_GetRef(Key.GetFName(), static_cast<EInputEvent>(KeyEvent));
    }
};

class AController : public AActor {
    OOOVIO_DECLARE_CLASS(AController, AActor, Engine)
public:
    class APawn* PawnPrivate = nullptr;
    class APlayerState* PlayerState = nullptr;
    UInputComponent* InputComponent = nullptr;
    FRotator ControlRotation = FRotator::ZeroRotator;

    AController() = default;
    explicit AController(const FObjectInitializer&) {}

    APawn* GetPawn() const { return PawnPrivate; }
    template <typename T>
    T* GetPawn() const { return Cast<T>(PawnPrivate); }
    APlayerState* GetPlayerState() const { return PlayerState; }
    template <typename T>
    T* GetPlayerState() const { return Cast<T>(PlayerState); }
    FRotator GetControlRotation() const { return ControlRotation; }
    void SetControlRotation(const FRotator& NewRot) { ControlRotation = NewRot; }
    bool IsLocalController() const { return true; }
    bool IsLocalPlayerController() const { return true; }
    bool IsPlayerController() const { return true; }

    virtual void Possess(APawn* InPawn);
    virtual void UnPossess();
    virtual void SetupInputComponent() {}
    virtual void BeginPlayingState() {}
    virtual void OnRep_PlayerState() {}

    bool LineOfSightTo(const AActor* Other, FVector ViewPoint = FVector::ZeroVector, bool bAlternateChecks = false) const;
};

class APawn : public AActor {
    OOOVIO_DECLARE_CLASS(APawn, AActor, Engine)
public:
    AController* Controller = nullptr;
    APlayerState* PlayerStatePrivate = nullptr;
    EAutoPossessAI AutoPossessAI = EAutoPossessAI::PlacedInWorld;
    TSubclassOf<AController> AIControllerClass;
    bool bUseControllerRotationPitch = false;
    bool bUseControllerRotationYaw = false;
    bool bUseControllerRotationRoll = false;
    float BaseEyeHeight = 64.0f;
    FVector PendingMovementInput = FVector::ZeroVector;
    FVector LastMovementInput = FVector::ZeroVector;

    APawn() = default;
    explicit APawn(const FObjectInitializer&) {}

    AController* GetController() const { return Controller; }
    template <typename T>
    T* GetController() const { return Cast<T>(Controller); }
    APlayerState* GetPlayerState() const {
        return PlayerStatePrivate ? PlayerStatePrivate : (Controller ? Controller->PlayerState : nullptr);
    }
    template <typename T>
    T* GetPlayerState() const { return Cast<T>(GetPlayerState()); }
    FRotator GetControlRotation() const { return Controller ? Controller->GetControlRotation() : GetActorRotation(); }
    virtual FVector GetPawnViewLocation() const { return GetActorLocation() + FVector(0.0, 0.0, BaseEyeHeight); }
    bool IsLocallyControlled() const { return Controller != nullptr; }
    bool IsPlayerControlled() const { return Controller != nullptr; }
    bool IsPawnControlled() const { return Controller != nullptr; }
    void MoveIgnoreActorAdd(AActor* ActorToIgnore) { (void)ActorToIgnore; }
    void MoveIgnoreActorRemove(AActor* ActorToIgnore) { (void)ActorToIgnore; }
    bool TeleportTo(const FVector& DestLocation, const FRotator& DestRotation, bool bIsATest = false, bool bNoCheck = false) {
        (void)bIsATest; (void)bNoCheck;
        SetActorLocationAndRotation(DestLocation, DestRotation);
        return true;
    }

    virtual void PossessedBy(AController* NewController) { Controller = NewController; }
    virtual void UnPossessed() { Controller = nullptr; }
    virtual void SetupPlayerInputComponent(UInputComponent* PlayerInputComponent) { (void)PlayerInputComponent; }

    void AddControllerYawInput(float Val) {
        if (Controller) Controller->ControlRotation.Yaw += Val;
    }
    void AddControllerPitchInput(float Val) {
        if (Controller) Controller->ControlRotation.Pitch += Val;
    }

    void AddMovementInput(const FVector& WorldDirection, float ScaleValue = 1.f) {
        PendingMovementInput += WorldDirection * static_cast<double>(ScaleValue);
    }

    FVector ConsumeMovementInputVector() {
        LastMovementInput = PendingMovementInput;
        PendingMovementInput = FVector::ZeroVector;
        return LastMovementInput;
    }

    FVector GetPendingMovementInputVector() const { return PendingMovementInput; }
};

inline AController* AActor::GetInstigatorController() const {
    return Instigator ? Instigator->GetController() : nullptr;
}

inline bool AController::LineOfSightTo(const AActor* Other, FVector ViewPoint, bool bAlternateChecks) const {
    (void)bAlternateChecks;
    if (!Other) return false;
    UWorld* W = GetWorld();
    if (!W) return true;
    FVector Start = ViewPoint.IsNearlyZero() ? GetActorLocation() : ViewPoint;
    FCollisionQueryParams Params;
    Params.AddIgnoredActor(this);
    Params.AddIgnoredActor(Other);
    if (PawnPrivate) Params.AddIgnoredActor(PawnPrivate);
    return !W->LineTraceTestByChannel(Start, Other->GetActorLocation(), ECC_Visibility, Params);
}
