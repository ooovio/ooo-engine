#pragma once

#include "UI/UserWidget.h"

#include <concepts>
#include <mutex>
#include <type_traits>
#include <unordered_map>

using FVector2d = FVector2D;

#ifndef OOOVIO_ESLATEVISIBILITY_DEFINED
#define OOOVIO_ESLATEVISIBILITY_DEFINED
enum class ESlateVisibility : uint8 {
    Visible = 0,
    Collapsed = 1,
    Hidden = 2,
    HitTestInvisible = 3,
    SelfHitTestInvisible = 4
};
#endif

inline EWidgetVisibility ToVioWidgetVisibility(ESlateVisibility InVisibility) {
    switch (InVisibility) {
        case ESlateVisibility::Visible:              return EWidgetVisibility::Visible;
        case ESlateVisibility::Collapsed:            return EWidgetVisibility::Collapsed;
        case ESlateVisibility::Hidden:               return EWidgetVisibility::Hidden;
        case ESlateVisibility::HitTestInvisible:     return EWidgetVisibility::HitTestInvisible;
        case ESlateVisibility::SelfHitTestInvisible: return EWidgetVisibility::SelfHitTestInvisible;
    }
    return EWidgetVisibility::Visible;
}

inline ESlateVisibility FromVioWidgetVisibility(EWidgetVisibility InVisibility) {
    switch (InVisibility) {
        case EWidgetVisibility::Visible:              return ESlateVisibility::Visible;
        case EWidgetVisibility::Collapsed:            return ESlateVisibility::Collapsed;
        case EWidgetVisibility::Hidden:               return ESlateVisibility::Hidden;
        case EWidgetVisibility::HitTestInvisible:     return ESlateVisibility::HitTestInvisible;
        case EWidgetVisibility::SelfHitTestInvisible: return ESlateVisibility::SelfHitTestInvisible;
    }
    return ESlateVisibility::Visible;
}

#ifndef OOOVIO_FGEOMETRY_DEFINED
#define OOOVIO_FGEOMETRY_DEFINED
struct FGeometry {
    FVector2D LocalSize = FVector2D::ZeroVector;
    FVector2D AbsolutePosition = FVector2D::ZeroVector;
    float Scale = 1.0f;

    FGeometry() = default;
    FGeometry(const FVector2D& InLocalSize, const FVector2D& InAbsolutePosition, float InScale = 1.0f)
        : LocalSize(InLocalSize), AbsolutePosition(InAbsolutePosition), Scale(InScale) {}

    FVector2D GetLocalSize() const { return LocalSize; }
    FVector2D GetAbsoluteSize() const { return LocalSize * static_cast<double>(Scale); }
    FVector2D GetAbsolutePosition() const { return AbsolutePosition; }

    FVector2D AbsoluteToLocal(const FVector2D& AbsoluteCoordinate) const {
        const double InvScale = Scale > 0.0f ? 1.0 / static_cast<double>(Scale) : 1.0;
        return (AbsoluteCoordinate - AbsolutePosition) * InvScale;
    }

    FVector2D LocalToAbsolute(const FVector2D& LocalCoordinate) const {
        return AbsolutePosition + LocalCoordinate * static_cast<double>(Scale);
    }
};
#endif

#ifndef OOOVIO_FANCHORS_DEFINED
#define OOOVIO_FANCHORS_DEFINED
struct FAnchors {
    FVector2D Minimum = FVector2D(0.0, 0.0);
    FVector2D Maximum = FVector2D(0.0, 0.0);

    FAnchors() = default;
    explicit FAnchors(float UniformAnchors)
        : Minimum(UniformAnchors, UniformAnchors), Maximum(UniformAnchors, UniformAnchors) {}
    FAnchors(float Horizontal, float Vertical)
        : Minimum(Horizontal, Vertical), Maximum(Horizontal, Vertical) {}
    FAnchors(float MinX, float MinY, float MaxX, float MaxY)
        : Minimum(MinX, MinY), Maximum(MaxX, MaxY) {}
    FAnchors(const FVector2D& InMinimum, const FVector2D& InMaximum)
        : Minimum(InMinimum), Maximum(InMaximum) {}

    bool IsStretchedVertical() const { return Minimum.Y != Maximum.Y; }
    bool IsStretchedHorizontal() const { return Minimum.X != Maximum.X; }

    FVioAnchors ToVioAnchors() const {
        return FVioAnchors(Minimum.X, Minimum.Y, Maximum.X, Maximum.Y);
    }

    bool operator==(const FAnchors& Other) const {
        return Minimum.X == Other.Minimum.X && Minimum.Y == Other.Minimum.Y &&
               Maximum.X == Other.Maximum.X && Maximum.Y == Other.Maximum.Y;
    }
    bool operator!=(const FAnchors& Other) const { return !(*this == Other); }
};
#endif

#ifndef OOOVIO_FWIDGETTRANSFORM_DEFINED
#define OOOVIO_FWIDGETTRANSFORM_DEFINED
struct FWidgetTransform {
    FVector2D Translation = FVector2D::ZeroVector;
    FVector2D Scale = FVector2D(1.0, 1.0);
    FVector2D Shear = FVector2D::ZeroVector;
    float Angle = 0.0f;

    FWidgetTransform() = default;
    FWidgetTransform(const FVector2D& InTranslation,
                     const FVector2D& InScale = FVector2D(1.0, 1.0),
                     const FVector2D& InShear = FVector2D::ZeroVector,
                     float InAngle = 0.0f)
        : Translation(InTranslation), Scale(InScale), Shear(InShear), Angle(InAngle) {}
};
#endif

#ifndef OOOVIO_FSLATECOLOR_DEFINED
#define OOOVIO_FSLATECOLOR_DEFINED
struct FSlateColor {
    FLinearColor SpecifiedColor = FLinearColor::White;

    FSlateColor() = default;
    FSlateColor(const FLinearColor& InColor) : SpecifiedColor(InColor) {}
    FSlateColor(const FColor& InColor) : SpecifiedColor(InColor) {}

    FLinearColor GetSpecifiedColor() const { return SpecifiedColor; }

    bool operator==(const FSlateColor& Other) const {
        return SpecifiedColor.R == Other.SpecifiedColor.R &&
               SpecifiedColor.G == Other.SpecifiedColor.G &&
               SpecifiedColor.B == Other.SpecifiedColor.B &&
               SpecifiedColor.A == Other.SpecifiedColor.A;
    }
    bool operator!=(const FSlateColor& Other) const { return !(*this == Other); }
};
#endif

#ifndef OOOVIO_FSLATEBRUSH_DEFINED
#define OOOVIO_FSLATEBRUSH_DEFINED
struct FSlateBrush {
    FVector2D ImageSize = FVector2D(32.0, 32.0);
    FMargin Margin;
    FSlateColor TintColor = FSlateColor(FLinearColor::White);
    UObject* ResourceObject = nullptr;

    UObject* GetResourceObject() const { return ResourceObject; }
    void SetResourceObject(UObject* InResourceObject) { ResourceObject = InResourceObject; }
    const FVector2D& GetImageSize() const { return ImageSize; }
    void SetImageSize(const FVector2D& InImageSize) { ImageSize = InImageSize; }
};
#endif

#ifndef OOOVIO_UMG_BASE_WIDGETS_DEFINED
#define OOOVIO_UMG_BASE_WIDGETS_DEFINED

class UWidget;
class UPanelWidget;
class UPanelSlot;

namespace ooovio::ui_detail {

struct SlotRegistry {
    std::mutex Mutex;
    std::unordered_map<ooovio::Uuid7, UPanelSlot*> SlotsByObjectId;
};

inline SlotRegistry& GetSlotRegistry() {
    static SlotRegistry Registry;
    return Registry;
}

inline void SetSlotForObject(const UObject* Obj, UPanelSlot* InSlot) {
    if (!Obj) return;
    auto& Reg = GetSlotRegistry();
    std::lock_guard<std::mutex> Lock(Reg.Mutex);
    if (InSlot) {
        Reg.SlotsByObjectId[Obj->GetObjectId()] = InSlot;
    } else {
        Reg.SlotsByObjectId.erase(Obj->GetObjectId());
    }
}

inline UPanelSlot* GetSlotForObject(const UObject* Obj) {
    if (!Obj) return nullptr;
    auto& Reg = GetSlotRegistry();
    std::lock_guard<std::mutex> Lock(Reg.Mutex);
    auto It = Reg.SlotsByObjectId.find(Obj->GetObjectId());
    return It != Reg.SlotsByObjectId.end() ? It->second : nullptr;
}

inline void ClearSlotForObject(const UObject* Obj) {
    SetSlotForObject(Obj, nullptr);
}

inline std::shared_ptr<FVioWidget> ExtractVioWidget(UObject* Obj);

} // namespace ooovio::ui_detail

class UPanelSlot : public UObject {
    OOOVIO_DECLARE_CLASS(UPanelSlot, UObject, UMG)
public:
    UPanelWidget* Parent = nullptr;
    UWidget* Content = nullptr;
    UObject* ContentObject = nullptr;

    virtual void SynchronizeProperties() {}
    virtual void ReleaseSlateResources(bool bReleaseChildren) { (void)bReleaseChildren; }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        Super::AddReferencedObjects(Collector);
        if (ContentObject) Collector.AddReferencedObject(ContentObject);
    }
};

class UWidget : public UObject {
    OOOVIO_DECLARE_CLASS(UWidget, UObject, UMG)
public:
    UPanelSlot* Slot = nullptr;
    ESlateVisibility Visibility = ESlateVisibility::Visible;
    FWidgetTransform RenderTransform;
    FVector2D RenderTransformPivot = FVector2D(0.5, 0.5);
    float RenderOpacity = 1.0f;
    bool bIsEnabled = true;
    std::shared_ptr<FVioWidget> BackingWidget;

    virtual std::shared_ptr<FVioWidget> GetVioWidget() const { return BackingWidget; }

    virtual void SetVisibility(ESlateVisibility InVisibility) {
        Visibility = InVisibility;
        if (BackingWidget) {
            BackingWidget->SetVisibility(ToVioWidgetVisibility(InVisibility));
        }
    }

    ESlateVisibility GetVisibility() const { return Visibility; }

    bool IsVisible() const {
        return Visibility == ESlateVisibility::Visible ||
               Visibility == ESlateVisibility::HitTestInvisible ||
               Visibility == ESlateVisibility::SelfHitTestInvisible;
    }

    void SetRenderTranslation(const FVector2D& Translation) {
        RenderTransform.Translation = Translation;
        if (BackingWidget) BackingWidget->RenderTranslation = Translation;
    }

    void SetRenderScale(const FVector2D& Scale) {
        RenderTransform.Scale = Scale;
        if (BackingWidget) BackingWidget->RenderScale = Scale;
    }

    void SetRenderShear(const FVector2D& Shear) {
        RenderTransform.Shear = Shear;
    }

    void SetRenderTransformAngle(float Angle) {
        RenderTransform.Angle = Angle;
        if (BackingWidget) BackingWidget->RenderAngleDeg = Angle;
    }

    void SetRenderTransform(const FWidgetTransform& InTransform) {
        RenderTransform = InTransform;
        if (BackingWidget) {
            BackingWidget->RenderTranslation = InTransform.Translation;
            BackingWidget->RenderScale = InTransform.Scale;
            BackingWidget->RenderAngleDeg = InTransform.Angle;
        }
    }

    const FWidgetTransform& GetRenderTransform() const { return RenderTransform; }

    void SetRenderTransformPivot(const FVector2D& Pivot) {
        RenderTransformPivot = Pivot;
        if (BackingWidget) BackingWidget->RenderPivot = Pivot;
    }

    void SetRenderOpacity(float InOpacity) {
        RenderOpacity = FMath::Clamp(InOpacity, 0.0f, 1.0f);
        if (BackingWidget) BackingWidget->RenderOpacity = RenderOpacity;
    }

    float GetRenderOpacity() const { return RenderOpacity; }

    void SetIsEnabled(bool bInIsEnabled) { bIsEnabled = bInIsEnabled; }
    bool GetIsEnabled() const { return bIsEnabled; }

    UPanelWidget* GetParent() const { return Slot ? Slot->Parent : nullptr; }

    FVector2D GetDesiredSize() const {
        return BackingWidget ? BackingWidget->GetDesiredSize() : FVector2D::ZeroVector;
    }

    virtual void RemoveFromParent();
    virtual void ReleaseSlateResources(bool bReleaseChildren) { (void)bReleaseChildren; }
    virtual void SynchronizeProperties() {}

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        Super::AddReferencedObjects(Collector);
        if (Slot) Collector.AddReferencedObject(Slot);
    }
};

class UPanelWidget : public UWidget {
    OOOVIO_DECLARE_CLASS(UPanelWidget, UWidget, UMG)
public:
    TArray<UPanelSlot*> Slots;

    int32 GetChildrenCount() const { return Slots.Num(); }

    UWidget* GetChildAt(int32 Index) const {
        return Slots.IsValidIndex(Index) ? Slots[Index]->Content : nullptr;
    }

    int32 GetChildIndex(const UWidget* Content) const {
        if (!Content) return INDEX_NONE;
        for (int32 i = 0; i < Slots.Num(); ++i) {
            if (Slots[i] && (Slots[i]->Content == Content || Slots[i]->ContentObject == Content)) {
                return i;
            }
        }
        return INDEX_NONE;
    }

    int32 GetChildIndexByObject(const UObject* ContentObj) const {
        if (!ContentObj) return INDEX_NONE;
        const ooovio::Uuid7 TargetId = ContentObj->GetObjectId();
        for (int32 i = 0; i < Slots.Num(); ++i) {
            if (Slots[i] && Slots[i]->ContentObject &&
                Slots[i]->ContentObject->GetObjectId() == TargetId) {
                return i;
            }
        }
        return INDEX_NONE;
    }

    bool HasChild(UWidget* Content) const { return GetChildIndex(Content) != INDEX_NONE; }
    bool HasAnyChildren() const { return Slots.Num() > 0; }
    const TArray<UPanelSlot*>& GetSlots() const { return Slots; }

    UPanelSlot* AddChild(UWidget* Content) {
        if (!Content) return nullptr;
        Content->RemoveFromParent();

        UPanelSlot* NewSlot = CreateSlotForContent(Content);
        if (!NewSlot) return nullptr;

        NewSlot->Parent = this;
        NewSlot->Content = Content;
        NewSlot->ContentObject = Content;
        Content->Slot = NewSlot;
        ::ooovio::ui_detail::SetSlotForObject(Content, NewSlot);

        Slots.Add(NewSlot);
        OnSlotAdded(NewSlot);
        return NewSlot;
    }

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    UPanelSlot* AddChild(T* Content) {
        if (!Content) return nullptr;
        if (UPanelSlot* ExistingSlot = ::ooovio::ui_detail::GetSlotForObject(Content)) {
            if (ExistingSlot->Parent) {
                ExistingSlot->Parent->RemoveChildObject(Content);
            }
        }

        UPanelSlot* NewSlot = CreateSlotForContent(Content);
        if (!NewSlot) return nullptr;

        NewSlot->Parent = this;
        NewSlot->Content = nullptr;
        NewSlot->ContentObject = Content;
        if constexpr (requires { Content->Slot; }) {
            Content->Slot = NewSlot;
        }
        Content->ParentWidget = this;
        ::ooovio::ui_detail::SetSlotForObject(Content, NewSlot);
        ::ooovio::RegisterChildUserWidget(Content);

        Slots.Add(NewSlot);
        OnSlotAdded(NewSlot);
        return NewSlot;
    }

    bool RemoveChild(UWidget* Content) {
        const int32 Index = GetChildIndex(Content);
        return Index != INDEX_NONE ? RemoveChildAt(Index) : false;
    }

    bool RemoveChildObject(UObject* ContentObj) {
        const int32 Index = GetChildIndexByObject(ContentObj);
        return Index != INDEX_NONE ? RemoveChildAt(Index) : false;
    }

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    bool RemoveChild(T* Content) {
        return RemoveChildObject(Content);
    }

    bool RemoveChildAt(int32 Index) {
        if (!Slots.IsValidIndex(Index)) return false;
        UPanelSlot* SlotToRemove = Slots[Index];
        Slots.RemoveAt(Index);

        if (SlotToRemove) {
            OnSlotRemoved(SlotToRemove);
            if (SlotToRemove->Content) {
                SlotToRemove->Content->Slot = nullptr;
            }
            if (SlotToRemove->ContentObject) {
                if (UUserWidget* ChildUW = Cast<UUserWidget>(SlotToRemove->ContentObject)) {
                    ChildUW->Slot = nullptr;
                    ChildUW->ParentWidget = nullptr;
                    ::ooovio::UnregisterChildUserWidget(ChildUW);
                }
                ::ooovio::ui_detail::ClearSlotForObject(SlotToRemove->ContentObject);
            }
            SlotToRemove->Parent = nullptr;
            SlotToRemove->Content = nullptr;
            SlotToRemove->ContentObject = nullptr;
        }
        return true;
    }

    virtual void ClearChildren() {
        while (Slots.Num() > 0) {
            RemoveChildAt(Slots.Num() - 1);
        }
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        Super::AddReferencedObjects(Collector);
        for (UPanelSlot* ChildSlot : Slots) {
            if (ChildSlot) Collector.AddReferencedObject(ChildSlot);
        }
    }

protected:
    virtual UPanelSlot* CreateSlotForContent(UObject* ContentObj) {
        (void)ContentObj;
        return NewObject<UPanelSlot>(this);
    }

    virtual void OnSlotAdded(UPanelSlot* InSlot) { (void)InSlot; }
    virtual void OnSlotRemoved(UPanelSlot* InSlot) { (void)InSlot; }
};

class UContentWidget : public UPanelWidget {
    OOOVIO_DECLARE_CLASS(UContentWidget, UPanelWidget, UMG)
public:
    UPanelSlot* GetContentSlot() const { return Slots.Num() > 0 ? Slots[0] : nullptr; }

    UPanelSlot* SetContent(UWidget* Content) {
        ClearChildren();
        return AddChild(Content);
    }

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    UPanelSlot* SetContent(T* Content) {
        ClearChildren();
        return AddChild(Content);
    }

    UWidget* GetContent() const { return GetChildAt(0); }
};

inline void UWidget::RemoveFromParent() {
    if (Slot && Slot->Parent) {
        Slot->Parent->RemoveChild(this);
    }
}

namespace ooovio::ui_detail {

inline std::shared_ptr<FVioWidget> ExtractVioWidget(UObject* Obj) {
    if (!Obj) return nullptr;
    if (UWidget* W = Cast<UWidget>(Obj)) {
        return W->GetVioWidget();
    }
    if (UUserWidget* UW = Cast<UUserWidget>(Obj)) {
        return UW->GetRootWidget();
    }
    return nullptr;
}

} // namespace ooovio::ui_detail

#endif // OOOVIO_UMG_BASE_WIDGETS_DEFINED

// 2/3-argument UE-compatible CreateWidget overloads (1-arg versions live in UI/UserWidget.h)
template <typename WidgetT = UUserWidget>
WidgetT* CreateWidget(APlayerController* OwningPlayer, UClass* UserWidgetClass, FName WidgetName = NAME_None) {
    if (!UserWidgetClass) return nullptr;
    WidgetT* Widget = NewObject<WidgetT>(OwningPlayer, UserWidgetClass, WidgetName);
    if (!Widget) return nullptr;
    Widget->OwningPlayer = OwningPlayer;
    Widget->bConstructed = true;
    Widget->ConstructWidgetInternal();
    return Widget;
}

template <typename WidgetT = UUserWidget>
WidgetT* CreateWidget(UWorld* World, UClass* UserWidgetClass, FName WidgetName = NAME_None) {
    if (!UserWidgetClass) return nullptr;
    APlayerController* PC = World ? World->GetFirstPlayerController() : nullptr;
    WidgetT* Widget = NewObject<WidgetT>(World, UserWidgetClass, WidgetName);
    if (!Widget) return nullptr;
    Widget->OwningPlayer = PC;
    Widget->bConstructed = true;
    Widget->ConstructWidgetInternal();
    return Widget;
}

template <typename WidgetT = UUserWidget>
WidgetT* CreateWidget(UObject* OwningObject, UClass* UserWidgetClass, FName WidgetName = NAME_None) {
    if (!UserWidgetClass) return nullptr;
    APlayerController* PC = nullptr;
    if (UUserWidget* OwningUW = Cast<UUserWidget>(OwningObject)) {
        PC = OwningUW->GetOwningPlayer();
    } else if (AActor* OwningActor = Cast<AActor>(OwningObject)) {
        UWorld* W = OwningActor->GetWorld();
        PC = W ? W->GetFirstPlayerController() : nullptr;
    } else if (UActorComponent* OwningComp = Cast<UActorComponent>(OwningObject)) {
        UWorld* W = OwningComp->GetWorld();
        PC = W ? W->GetFirstPlayerController() : nullptr;
    }
    WidgetT* Widget = NewObject<WidgetT>(OwningObject, UserWidgetClass, WidgetName);
    if (!Widget) return nullptr;
    Widget->OwningPlayer = PC;
    Widget->bConstructed = true;
    Widget->ConstructWidgetInternal();
    return Widget;
}
