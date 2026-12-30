#pragma once

#include "Components/CanvasPanelSlot.h"

class UCanvasPanel : public UPanelWidget {
    OOOVIO_DECLARE_CLASS(UCanvasPanel, UPanelWidget, UMG)
public:
    std::shared_ptr<FVioCanvasPanel> VioCanvas;

    UCanvasPanel() {
        VioCanvas = std::make_shared<FVioCanvasPanel>();
        BackingWidget = VioCanvas;
    }

    std::shared_ptr<FVioCanvasPanel> GetVioCanvas() const { return VioCanvas; }

    UCanvasPanelSlot* AddChildToCanvas(UWidget* Content) {
        return Cast<UCanvasPanelSlot>(AddChild(Content));
    }

    template <typename T>
        requires (std::is_base_of_v<UUserWidget, T> && !std::is_base_of_v<UWidget, T>)
    UCanvasPanelSlot* AddChildToCanvas(T* Content) {
        return Cast<UCanvasPanelSlot>(AddChild(Content));
    }

protected:
    virtual UPanelSlot* CreateSlotForContent(UObject* ContentObj) override {
        UCanvasPanelSlot* CanvasSlot = NewObject<UCanvasPanelSlot>(this);
        if (VioCanvas) {
            std::shared_ptr<FVioWidget> ChildVio = ::ooovio::ui_detail::ExtractVioWidget(ContentObj);
            VioCanvas->AddSlot(std::move(ChildVio),
                               CanvasSlot->LayoutData.Anchors.ToVioAnchors(),
                               CanvasSlot->LayoutData.Offsets,
                               CanvasSlot->LayoutData.Alignment,
                               CanvasSlot->ZOrder);
            CanvasSlot->BackingCanvas = VioCanvas.get();
            CanvasSlot->BackingSlotIndex = VioCanvas->Slots.Num() - 1;
        }
        return CanvasSlot;
    }

    virtual void OnSlotRemoved(UPanelSlot* InSlot) override {
        UCanvasPanelSlot* RemovedSlot = Cast<UCanvasPanelSlot>(InSlot);
        if (!RemovedSlot || !VioCanvas) return;

        const int32 RemovedIdx = RemovedSlot->BackingSlotIndex;
        if (VioCanvas->Slots.IsValidIndex(RemovedIdx)) {
            VioCanvas->Slots.RemoveAt(RemovedIdx);
            for (UPanelSlot* Existing : Slots) {
                if (UCanvasPanelSlot* Other = Cast<UCanvasPanelSlot>(Existing)) {
                    if (Other->BackingSlotIndex > RemovedIdx) {
                        --Other->BackingSlotIndex;
                    }
                }
            }
        }
        RemovedSlot->BackingCanvas = nullptr;
        RemovedSlot->BackingSlotIndex = INDEX_NONE;
    }
};
