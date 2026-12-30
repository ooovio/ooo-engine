#pragma once

#include "Blueprint/UserWidget.h"
#include "Components/CanvasPanelSlot.h"

#include <cmath>

class UWidgetLayoutLibrary : public UObject {
    OOOVIO_DECLARE_CLASS(UWidgetLayoutLibrary, UObject, UMG)
public:
    static bool ProjectWorldLocationToWidgetPosition(APlayerController* PlayerController,
                                                     FVector WorldLocation,
                                                     FVector2D& ViewportPosition,
                                                     bool bPlayerViewportRelative = false) {
        (void)bPlayerViewportRelative;
        ViewportPosition = FVector2D::ZeroVector;
        if (!PlayerController) return false;

        int32 ViewportW = 0;
        int32 ViewportH = 0;
        PlayerController->GetViewportSize(ViewportW, ViewportH);
        if (ViewportW <= 0 || ViewportH <= 0) return false;

        AActor* ViewTarget = PlayerController->GetViewTarget();
        if (!ViewTarget) ViewTarget = PlayerController;

        const FVector CamOrigin = ViewTarget->GetActorLocation();
        const FRotator CamRot = ViewTarget->GetActorRotation();
        const FQuat CamQuat = CamRot.Quaternion();
        const FVector CamForward = CamQuat.RotateVector(FVector::ForwardVector);
        const FVector CamRight = CamQuat.RotateVector(FVector::RightVector);
        const FVector CamUp = CamQuat.RotateVector(FVector::UpVector);

        const FVector Delta = WorldLocation - CamOrigin;
        const double Depth = FVector::DotProduct(Delta, CamForward);
        if (Depth <= SMALL_NUMBER) return false;

        const double RightCoord = FVector::DotProduct(Delta, CamRight);
        const double UpCoord = FVector::DotProduct(Delta, CamUp);

        const double Aspect = static_cast<double>(ViewportW) / static_cast<double>(ViewportH);
        constexpr double HalfHorizFovRad = 45.0 * (PI / 180.0); // 90 deg horizontal FOV default
        const double TanHalfHoriz = std::tan(HalfHorizFovRad);
        const double TanHalfVert = TanHalfHoriz / Aspect;

        const double NdcX = RightCoord / (Depth * TanHalfHoriz);
        const double NdcY = UpCoord / (Depth * TanHalfVert);

        const double ScreenX = (NdcX * 0.5 + 0.5) * static_cast<double>(ViewportW);
        const double ScreenY = (0.5 - NdcY * 0.5) * static_cast<double>(ViewportH);

        const float Scale = GetViewportScale(PlayerController);
        const double InvScale = Scale > 0.0f ? 1.0 / static_cast<double>(Scale) : 1.0;
        ViewportPosition = FVector2D(ScreenX * InvScale, ScreenY * InvScale);

        return ScreenX >= 0.0 && ScreenX <= static_cast<double>(ViewportW) &&
               ScreenY >= 0.0 && ScreenY <= static_cast<double>(ViewportH);
    }

    static float GetViewportScale(const UObject* WorldContextObject) {
        APlayerController* PC = ResolvePlayerController(WorldContextObject);
        if (!PC) return 1.0f;

        int32 ViewportW = 0;
        int32 ViewportH = 0;
        PC->GetViewportSize(ViewportW, ViewportH);
        if (ViewportH <= 0) return 1.0f;

        return 1.0f;
    }

    static FVector2D GetViewportSize(const UObject* WorldContextObject) {
        if (APlayerController* PC = ResolvePlayerController(WorldContextObject)) {
            int32 W = 0;
            int32 H = 0;
            PC->GetViewportSize(W, H);
            return FVector2D(static_cast<double>(W), static_cast<double>(H));
        }
        return FVector2D(1280.0, 720.0);
    }

    static FGeometry GetViewportWidgetGeometry(const UObject* WorldContextObject) {
        const float Scale = GetViewportScale(WorldContextObject);
        const FVector2D Size = GetViewportSize(WorldContextObject);
        const double InvScale = Scale > 0.0f ? 1.0 / static_cast<double>(Scale) : 1.0;
        return FGeometry(Size * InvScale, FVector2D::ZeroVector, Scale);
    }

    static FGeometry GetPlayerScreenWidgetGeometry(APlayerController* PlayerController) {
        return GetViewportWidgetGeometry(PlayerController);
    }

    static FVector2D GetMousePositionOnViewport(const UObject* WorldContextObject) {
        float X = 0.0f;
        float Y = 0.0f;
        if (APlayerController* PC = ResolvePlayerController(WorldContextObject)) {
            PC->GetMousePosition(X, Y);
            const float Scale = GetViewportScale(PC);
            const float InvScale = Scale > 0.0f ? (1.0f / Scale) : 1.0f;
            return FVector2D(static_cast<double>(X * InvScale), static_cast<double>(Y * InvScale));
        }
        return FVector2D::ZeroVector;
    }

    static bool GetMousePositionScaledByDPI(APlayerController* Player, float& LocationX, float& LocationY) {
        if (!Player) {
            LocationX = 0.0f;
            LocationY = 0.0f;
            return false;
        }
        if (!Player->GetMousePosition(LocationX, LocationY)) {
            return false;
        }
        const float Scale = GetViewportScale(Player);
        if (Scale > 0.0f) {
            LocationX /= Scale;
            LocationY /= Scale;
        }
        return true;
    }

    static UCanvasPanelSlot* SlotAsCanvasSlot(UWidget* Widget) {
        if (!Widget) return nullptr;
        return Cast<UCanvasPanelSlot>(Widget->Slot);
    }

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    static UCanvasPanelSlot* SlotAsCanvasSlot(T* Widget) {
        if (!Widget) return nullptr;
        if constexpr (requires { Widget->Slot; }) {
            return Cast<UCanvasPanelSlot>(Widget->Slot);
        } else {
            return Cast<UCanvasPanelSlot>(::ooovio::ui_detail::GetSlotForObject(Widget));
        }
    }

    static void RemoveAllWidgets(UObject* WorldContextObject) {
        (void)WorldContextObject;
        ooovio::ClearUIViewport();
    }

private:
    static APlayerController* ResolvePlayerController(const UObject* WorldContextObject) {
        for (const UObject* Cur = WorldContextObject; Cur != nullptr; Cur = Cur->GetOuter()) {
            if (const APlayerController* PC = Cast<APlayerController>(Cur)) {
                return const_cast<APlayerController*>(PC);
            }
            if (const UUserWidget* UW = Cast<UUserWidget>(Cur)) {
                if (APlayerController* PC = UW->GetOwningPlayer()) return PC;
            }
            if (const UWorld* W = Cast<UWorld>(Cur)) {
                if (APlayerController* PC = W->GetFirstPlayerController()) return PC;
            }
            if (const AActor* Actor = Cast<AActor>(Cur)) {
                if (UWorld* W = Actor->GetWorld()) {
                    if (APlayerController* PC = W->GetFirstPlayerController()) return PC;
                }
            }
            if (const UActorComponent* Comp = Cast<UActorComponent>(Cur)) {
                if (UWorld* W = Comp->GetWorld()) {
                    if (APlayerController* PC = W->GetFirstPlayerController()) return PC;
                }
            }
        }
        return nullptr;
    }
};
