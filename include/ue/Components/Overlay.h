#pragma once

#include "Blueprint/UserWidget.h"

class UOverlaySlot : public UPanelSlot {
    OOOVIO_DECLARE_CLASS(UOverlaySlot, UPanelSlot, UMG)
public:
    FMargin Padding;
    EHorizontalAlignment HorizontalAlignment = HAlign_Left;
    EVerticalAlignment VerticalAlignment = VAlign_Top;

    FVioOverlay* BackingOverlay = nullptr;
    int32 BackingSlotIndex = INDEX_NONE;

    void SetPadding(const FMargin& InPadding) {
        Padding = InPadding;
        SyncToVioSlot();
    }

    FMargin GetPadding() const { return Padding; }

    void SetHorizontalAlignment(EHorizontalAlignment InHorizontalAlignment) {
        HorizontalAlignment = InHorizontalAlignment;
        SyncToVioSlot();
    }

    EHorizontalAlignment GetHorizontalAlignment() const { return HorizontalAlignment; }

    void SetVerticalAlignment(EVerticalAlignment InVerticalAlignment) {
        VerticalAlignment = InVerticalAlignment;
        SyncToVioSlot();
    }

    EVerticalAlignment GetVerticalAlignment() const { return VerticalAlignment; }

    virtual void SynchronizeProperties() override {
        SyncToVioSlot();
    }

    void SyncToVioSlot() {
        if (!BackingOverlay || !BackingOverlay->Slots.IsValidIndex(BackingSlotIndex)) {
            return;
        }
        FVioOverlay::FSlot& VioSlot = BackingOverlay->Slots[BackingSlotIndex];
        VioSlot.Padding = Padding;
        VioSlot.HAlign = HorizontalAlignment;
        VioSlot.VAlign = VerticalAlignment;
    }
};

class UOverlay : public UPanelWidget {
    OOOVIO_DECLARE_CLASS(UOverlay, UPanelWidget, UMG)
public:
    std::shared_ptr<FVioOverlay> VioOverlay;

    UOverlay() {
        VioOverlay = std::make_shared<FVioOverlay>();
        BackingWidget = VioOverlay;
    }

    std::shared_ptr<FVioOverlay> GetVioOverlay() const { return VioOverlay; }

    UOverlaySlot* AddChildToOverlay(UWidget* Content) {
        return Cast<UOverlaySlot>(AddChild(Content));
    }

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    UOverlaySlot* AddChildToOverlay(T* Content) {
        return Cast<UOverlaySlot>(AddChild(Content));
    }

protected:
    virtual UPanelSlot* CreateSlotForContent(UObject* ContentObj) override {
        UOverlaySlot* OverlaySlot = NewObject<UOverlaySlot>(this);
        if (VioOverlay) {
            std::shared_ptr<FVioWidget> ChildVio = ::ooovio::ui_detail::ExtractVioWidget(ContentObj);
            VioOverlay->AddSlot(std::move(ChildVio),
                                OverlaySlot->Padding,
                                OverlaySlot->HorizontalAlignment,
                                OverlaySlot->VerticalAlignment);
            OverlaySlot->BackingOverlay = VioOverlay.get();
            OverlaySlot->BackingSlotIndex = VioOverlay->Slots.Num() - 1;
        }
        return OverlaySlot;
    }

    virtual void OnSlotRemoved(UPanelSlot* InSlot) override {
        UOverlaySlot* RemovedSlot = Cast<UOverlaySlot>(InSlot);
        if (!RemovedSlot || !VioOverlay) return;

        const int32 RemovedIdx = RemovedSlot->BackingSlotIndex;
        if (VioOverlay->Slots.IsValidIndex(RemovedIdx)) {
            VioOverlay->Slots.RemoveAt(RemovedIdx);
            for (UPanelSlot* Existing : Slots) {
                if (UOverlaySlot* Other = Cast<UOverlaySlot>(Existing)) {
                    if (Other->BackingSlotIndex > RemovedIdx) {
                        --Other->BackingSlotIndex;
                    }
                }
            }
        }
        RemovedSlot->BackingOverlay = nullptr;
        RemovedSlot->BackingSlotIndex = INDEX_NONE;
    }
};
