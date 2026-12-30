#pragma once

#include "Blueprint/UserWidget.h"
#include "Materials/MaterialInterface.h"

class UWidgetBlueprintLibrary : public UObject {
    OOOVIO_DECLARE_CLASS(UWidgetBlueprintLibrary, UObject, UMG)
public:
    static UUserWidget* Create(UObject* WorldContextObject, UClass* WidgetType, APlayerController* OwningPlayer) {
        if (!WidgetType) return nullptr;
        if (OwningPlayer) {
            return CreateWidget<UUserWidget>(OwningPlayer, WidgetType);
        }
        if (UWorld* World = ResolveWorld(WorldContextObject)) {
            return CreateWidget<UUserWidget>(World, WidgetType);
        }
        return CreateWidget<UUserWidget>(WorldContextObject, WidgetType);
    }

    static void SetInputMode_UIOnlyEx(APlayerController* PlayerController,
                                      UWidget* InWidgetToFocus = nullptr,
                                      EMouseLockMode InMouseLockMode = EMouseLockMode::DoNotLock,
                                      bool bFlushInput = false) {
        (void)InWidgetToFocus;
        (void)InMouseLockMode;
        (void)bFlushInput;
        if (!PlayerController) return;
        FInputModeDataBase Mode;
        PlayerController->SetInputMode(Mode);
    }

    static void SetInputMode_GameAndUIEx(APlayerController* PlayerController,
                                         UWidget* InWidgetToFocus = nullptr,
                                         EMouseLockMode InMouseLockMode = EMouseLockMode::DoNotLock,
                                         bool bHideCursorDuringCapture = true,
                                         bool bFlushInput = false) {
        (void)InWidgetToFocus;
        (void)bFlushInput;
        if (!PlayerController) return;
        FInputModeGameAndUI Mode;
        Mode.SetLockMouseToViewportBehavior(InMouseLockMode)
            .SetHideCursorDuringCapture(bHideCursorDuringCapture);
        PlayerController->SetInputMode(Mode);
    }

    static void SetInputMode_GameOnly(APlayerController* PlayerController, bool bFlushInput = false) {
        (void)bFlushInput;
        if (!PlayerController) return;
        PlayerController->SetInputMode(FInputModeGameOnly());
    }

    static void SetFocusToGameViewport() {}

    static void GetAllWidgetsOfClass(UObject* WorldContextObject,
                                     TArray<UUserWidget*>& FoundWidgets,
                                     UClass* WidgetClass,
                                     bool TopLevelOnly = true) {
        (void)WorldContextObject;
        (void)TopLevelOnly;
        FoundWidgets.Empty();
        if (!WidgetClass) return;

        std::vector<UObject*> AllObjects;
        ooovio::ObjectRegistry::Get().GetAllObjects(AllObjects);
        for (UObject* Obj : AllObjects) {
            if (!IsValid(Obj) || !Obj->IsA(WidgetClass)) continue;
            if (UUserWidget* UW = Cast<UUserWidget>(Obj)) {
                FoundWidgets.Add(UW);
            }
        }
    }

    static FSlateBrush MakeBrushFromTexture(UTexture2D* Texture, int32 Width = 0, int32 Height = 0) {
        FSlateBrush Brush;
        Brush.SetResourceObject(Texture);
        if (Texture) {
            const int32 FinalW = Width > 0 ? Width : Texture->GetSizeX();
            const int32 FinalH = Height > 0 ? Height : Texture->GetSizeY();
            if (FinalW > 0 && FinalH > 0) {
                Brush.SetImageSize(FVector2D(static_cast<double>(FinalW), static_cast<double>(FinalH)));
            }
        }
        return Brush;
    }

    static FSlateBrush MakeBrushFromMaterial(UMaterialInterface* Material, int32 Width = 32, int32 Height = 32) {
        FSlateBrush Brush;
        Brush.SetResourceObject(Material);
        Brush.SetImageSize(FVector2D(static_cast<double>(Width), static_cast<double>(Height)));
        return Brush;
    }

    static FSlateBrush NoResourceBrush() {
        return FSlateBrush();
    }

private:
    static UWorld* ResolveWorld(const UObject* WorldContextObject) {
        for (const UObject* Cur = WorldContextObject; Cur != nullptr; Cur = Cur->GetOuter()) {
            if (const UWorld* W = Cast<UWorld>(Cur)) {
                return const_cast<UWorld*>(W);
            }
            if (const AActor* Actor = Cast<AActor>(Cur)) {
                if (Actor->GetWorld()) return Actor->GetWorld();
            }
            if (const UActorComponent* Comp = Cast<UActorComponent>(Cur)) {
                if (Comp->GetWorld()) return Comp->GetWorld();
            }
            if (const UUserWidget* UW = Cast<UUserWidget>(Cur)) {
                if (APlayerController* PC = UW->GetOwningPlayer()) {
                    if (PC->GetWorld()) return PC->GetWorld();
                }
            }
        }
        return nullptr;
    }
};
