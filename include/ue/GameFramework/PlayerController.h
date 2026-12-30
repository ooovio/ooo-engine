#pragma once

#include "Engine/World.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/HUD.h"
#include "InputCoreTypes.h"

enum class EMouseLockMode : uint8 {
    DoNotLock = 0,
    LockOnCapture = 1,
    LockAlways = 2,
    LockInFullscreen = 3
};

struct FInputModeDataBase {
    virtual ~FInputModeDataBase() = default;
};

struct FInputModeGameOnly : public FInputModeDataBase {};

struct FInputModeUIOnly : public FInputModeDataBase {
    EMouseLockMode LockMode = EMouseLockMode::DoNotLock;
    FInputModeUIOnly& SetLockMouseToViewportBehavior(EMouseLockMode InMode) {
        LockMode = InMode;
        return *this;
    }
};

struct FInputModeGameAndUI : public FInputModeDataBase {
    EMouseLockMode LockMode = EMouseLockMode::DoNotLock;
    bool bHideCursorDuringCapture = false;

    FInputModeGameAndUI& SetLockMouseToViewportBehavior(EMouseLockMode InMode) {
        LockMode = InMode;
        return *this;
    }
    FInputModeGameAndUI& SetHideCursorDuringCapture(bool InHide) {
        bHideCursorDuringCapture = InHide;
        return *this;
    }
};

class ULocalPlayer : public UObject {
    OOOVIO_DECLARE_CLASS(ULocalPlayer, UObject, Engine)
public:
    FSubsystemCollection SubsystemCollection;

    template <typename T>
    T* GetSubsystem() {
        return SubsystemCollection.GetOrCreateSubsystem<T>(this);
    }

    template <typename T>
    static T* GetSubsystem(const ULocalPlayer* LocalPlayer) {
        return LocalPlayer ? const_cast<ULocalPlayer*>(LocalPlayer)->GetSubsystem<T>() : nullptr;
    }
};

class APlayerCameraManager : public AActor {
    OOOVIO_DECLARE_CLASS(APlayerCameraManager, AActor, Engine)
public:
    FVector GetCameraLocation() const { return GetActorLocation(); }
    FRotator GetCameraRotation() const { return GetActorRotation(); }
    void StartCameraShake(UClass* ShakeClass, float Scale = 1.0f) { (void)ShakeClass; (void)Scale; }
};

class APlayerController : public AController {
    OOOVIO_DECLARE_CLASS(APlayerController, AController, Engine)
public:
    bool bAutoManageActiveCameraTarget = true;
    bool bShowMouseCursor = false;
    AActor* ViewTarget = nullptr;
    AHUD* MyHUD = nullptr;
    ULocalPlayer* LocalPlayerPrivate = nullptr;
    APlayerCameraManager* PlayerCameraManager = nullptr;
    UClass* CheatClass = nullptr;

    int32 ViewportWidth = 1280;
    int32 ViewportHeight = 720;
    float MouseX = 0.f;
    float MouseY = 0.f;
    float MouseDeltaX = 0.f;
    float MouseDeltaY = 0.f;

    TSet<FKey> KeysDown;
    TSet<FKey> KeysJustPressed;
    TSet<FKey> KeysJustReleased;
    TMap<FKey, float> AnalogAxes;

    APlayerController() = default;
    explicit APlayerController(const FObjectInitializer&) {}

    void SetViewTarget(AActor* NewViewTarget) { ViewTarget = NewViewTarget; }
    AActor* GetViewTarget() const { return ViewTarget; }
    void GetPlayerViewPoint(FVector& OutLocation, FRotator& OutRotation) const {
        if (ViewTarget) {
            OutLocation = ViewTarget->GetActorLocation();
            OutRotation = ViewTarget->GetActorRotation();
        } else {
            OutLocation = GetActorLocation();
            OutRotation = ControlRotation;
        }
    }
    void ClientStartCameraShake(UClass* ShakeClass, float Scale = 1.f) {
        if (PlayerCameraManager) PlayerCameraManager->StartCameraShake(ShakeClass, Scale);
    }
    void SetInputMode(const FInputModeDataBase&) {}
    void SetShowMouseCursor(bool bShow) { bShowMouseCursor = bShow; }
    AHUD* GetHUD() const { return MyHUD; }
    template <typename T>
    T* GetHUD() const { return Cast<T>(MyHUD); }
    ULocalPlayer* GetLocalPlayer() const {
        if (!LocalPlayerPrivate) {
            const_cast<APlayerController*>(this)->LocalPlayerPrivate = NewObject<ULocalPlayer>(const_cast<APlayerController*>(this));
        }
        return LocalPlayerPrivate;
    }

    bool IsInputKeyDown(const FKey& Key) const { return KeysDown.Contains(Key); }
    bool WasInputKeyJustPressed(const FKey& Key) const { return KeysJustPressed.Contains(Key); }
    bool WasInputKeyJustReleased(const FKey& Key) const { return KeysJustReleased.Contains(Key); }
    void SetAxisValue(const FKey& AxisKey, float Value) {
        AnalogAxes.Add(AxisKey, FMath::Clamp(Value, -1.0f, 1.0f));
    }
    float GetInputAnalogKeyState(const FKey& AxisKey) const {
        if (const float* v = AnalogAxes.Find(AxisKey)) return *v;
        return KeysDown.Contains(AxisKey) ? 1.0f : 0.0f;
    }
    void GetInputMouseDelta(float& DeltaX, float& DeltaY) const { DeltaX = MouseDeltaX; DeltaY = MouseDeltaY; }
    bool GetMousePosition(float& LocationX, float& LocationY) const {
        LocationX = MouseX;
        LocationY = MouseY;
        return true;
    }
    void GetViewportSize(int32& SizeX, int32& SizeY) const {
        SizeX = ViewportWidth;
        SizeY = ViewportHeight;
    }

    // Engine input pump hooks
    void OnKeyDown(const FKey& Key) {
        if (!KeysDown.Contains(Key)) KeysJustPressed.Add(Key);
        KeysDown.Add(Key);
    }
    void OnKeyUp(const FKey& Key) {
        if (KeysDown.Contains(Key)) KeysJustReleased.Add(Key);
        KeysDown.Remove(Key);
    }
    void EndFrameInput() {
        KeysJustPressed.Reset();
        KeysJustReleased.Reset();
        MouseDeltaX = 0.f;
        MouseDeltaY = 0.f;
        KeysDown.Remove(EKeys::MouseScrollUp);
        KeysDown.Remove(EKeys::MouseScrollDown);
    }
};
