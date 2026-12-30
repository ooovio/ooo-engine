#pragma once

#include "Blueprint/UserWidget.h"

struct FUserWidgetPool {
    TArray<UUserWidget*> ActiveWidgets;
    TArray<UUserWidget*> InactiveWidgets;
    UObject* OwningWidget = nullptr;
    UWorld* OwningWorld = nullptr;
    APlayerController* DefaultPlayerController = nullptr;

    FUserWidgetPool() = default;

    explicit FUserWidgetPool(UWidget& InOwningWidget)
        : OwningWidget(&InOwningWidget) {}

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    explicit FUserWidgetPool(T& InOwningWidget)
        : OwningWidget(&InOwningWidget),
          DefaultPlayerController(InOwningWidget.GetOwningPlayer()) {}

    ~FUserWidgetPool() {
        ResetPool();
    }

    void SetWorld(UWorld* InOwningWorld) {
        OwningWorld = InOwningWorld;
    }

    void SetDefaultPlayerController(APlayerController* InDefaultPlayerController) {
        DefaultPlayerController = InDefaultPlayerController;
    }

    bool IsInitialized() const {
        return OwningWorld != nullptr || OwningWidget != nullptr || DefaultPlayerController != nullptr;
    }

    const TArray<UUserWidget*>& GetActiveWidgets() const {
        return ActiveWidgets;
    }

    template <typename UserWidgetT = UUserWidget>
    UserWidgetT* GetOrCreateInstance(UClass* WidgetClass) {
        if (!WidgetClass) return nullptr;

        for (int32 i = InactiveWidgets.Num() - 1; i >= 0; --i) {
            UUserWidget* Candidate = InactiveWidgets[i];
            if (IsValid(Candidate) && Candidate->GetClass() == WidgetClass) {
                InactiveWidgets.RemoveAt(i);
                ActiveWidgets.Add(Candidate);
                return Cast<UserWidgetT>(Candidate);
            }
        }

        UserWidgetT* NewWidget = nullptr;
        if (DefaultPlayerController) {
            NewWidget = CreateWidget<UserWidgetT>(DefaultPlayerController, WidgetClass);
        } else if (OwningWorld) {
            NewWidget = CreateWidget<UserWidgetT>(OwningWorld, WidgetClass);
        } else if (OwningWidget) {
            NewWidget = CreateWidget<UserWidgetT>(OwningWidget, WidgetClass);
        } else {
            NewWidget = CreateWidget<UserWidgetT>(static_cast<UWorld*>(nullptr), WidgetClass);
        }

        if (NewWidget) {
            ActiveWidgets.Add(NewWidget);
        }
        return NewWidget;
    }

    void Release(UUserWidget* Widget, bool bReleaseSlate = false) {
        if (!Widget) return;

        const ooovio::Uuid7 TargetId = Widget->GetObjectId();
        int32 FoundIdx = INDEX_NONE;
        for (int32 i = 0; i < ActiveWidgets.Num(); ++i) {
            if (ActiveWidgets[i] && ActiveWidgets[i]->GetObjectId() == TargetId) {
                FoundIdx = i;
                break;
            }
        }

        if (FoundIdx != INDEX_NONE) {
            ActiveWidgets.RemoveAt(FoundIdx);
        }

        Widget->RemoveFromParent();
        if (bReleaseSlate) {
            ReleaseSlateForWidget(Widget);
        }

        bool bAlreadyInactive = false;
        for (const UUserWidget* Inactive : InactiveWidgets) {
            if (Inactive && Inactive->GetObjectId() == TargetId) {
                bAlreadyInactive = true;
                break;
            }
        }
        if (!bAlreadyInactive) {
            InactiveWidgets.Add(Widget);
        }
    }

    void Release(const TArray<UUserWidget*>& Widgets, bool bReleaseSlate = false) {
        for (UUserWidget* Widget : Widgets) {
            Release(Widget, bReleaseSlate);
        }
    }

    void ReleaseAll(bool bReleaseSlate = false) {
        TArray<UUserWidget*> ToRelease = ActiveWidgets;
        ActiveWidgets.Reset();
        for (UUserWidget* Widget : ToRelease) {
            if (!Widget) continue;
            Widget->RemoveFromParent();
            if (bReleaseSlate) {
                ReleaseSlateForWidget(Widget);
            }
            InactiveWidgets.Add(Widget);
        }
    }

    void ReleaseInactiveSlateResources() {
        for (UUserWidget* Widget : InactiveWidgets) {
            if (Widget) {
                ReleaseSlateForWidget(Widget);
            }
        }
    }

    void ReleaseAllSlateResources() {
        for (UUserWidget* Widget : ActiveWidgets) {
            if (Widget) {
                ReleaseSlateForWidget(Widget);
            }
        }
        ReleaseInactiveSlateResources();
    }

    void ResetPool() {
        ReleaseAll(true);
        InactiveWidgets.Empty();
    }

    void AddReferencedObjects(FReferenceCollector& Collector) {
        for (UUserWidget* Widget : ActiveWidgets) {
            if (Widget) Collector.AddReferencedObject(Widget);
        }
        for (UUserWidget* Widget : InactiveWidgets) {
            if (Widget) Collector.AddReferencedObject(Widget);
        }
    }

private:
    template <typename T>
    static void ReleaseSlateForWidget(T* Widget) {
        if (!Widget) return;
        if constexpr (requires(T* W) { W->ReleaseSlateResources(true); }) {
            Widget->ReleaseSlateResources(true);
        }
    }
};
