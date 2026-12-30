#pragma once

#include "Blueprint/UserWidget.h"

struct FAnchorData {
    FMargin Offsets;
    FAnchors Anchors;
    FVector2D Alignment = FVector2D(0.0, 0.0);
};

class UCanvasPanelSlot : public UPanelSlot {
    OOOVIO_DECLARE_CLASS(UCanvasPanelSlot, UPanelSlot, UMG)
public:
    FAnchorData LayoutData;
    bool bAutoSize = false;
    int32 ZOrder = 0;

    FVioCanvasPanel* BackingCanvas = nullptr;
    int32 BackingSlotIndex = INDEX_NONE;

    void SetLayout(const FAnchorData& InLayoutData) {
        LayoutData = InLayoutData;
        SyncToVioSlot();
    }

    FAnchorData GetLayout() const { return LayoutData; }

    void SetPosition(const FVector2D& InPosition) {
        LayoutData.Offsets.Left = static_cast<float>(InPosition.X);
        LayoutData.Offsets.Top = static_cast<float>(InPosition.Y);
        SyncToVioSlot();
    }

    FVector2D GetPosition() const {
        return FVector2D(static_cast<double>(LayoutData.Offsets.Left),
                         static_cast<double>(LayoutData.Offsets.Top));
    }

    void SetSize(const FVector2D& InSize) {
        LayoutData.Offsets.Right = static_cast<float>(InSize.X);
        LayoutData.Offsets.Bottom = static_cast<float>(InSize.Y);
        SyncToVioSlot();
    }

    FVector2D GetSize() const {
        return FVector2D(static_cast<double>(LayoutData.Offsets.Right),
                         static_cast<double>(LayoutData.Offsets.Bottom));
    }

    void SetOffsets(const FMargin& InOffset) {
        LayoutData.Offsets = InOffset;
        SyncToVioSlot();
    }

    FMargin GetOffsets() const { return LayoutData.Offsets; }

    void SetAnchors(const FAnchors& InAnchors) {
        LayoutData.Anchors = InAnchors;
        SyncToVioSlot();
    }

    FAnchors GetAnchors() const { return LayoutData.Anchors; }

    void SetAlignment(const FVector2D& InAlignment) {
        LayoutData.Alignment = InAlignment;
        SyncToVioSlot();
    }

    FVector2D GetAlignment() const { return LayoutData.Alignment; }

    void SetAutoSize(bool InbAutoSize) {
        bAutoSize = InbAutoSize;
        SyncToVioSlot();
    }

    bool GetAutoSize() const { return bAutoSize; }

    void SetZOrder(int32 InZOrder) {
        ZOrder = InZOrder;
        SyncToVioSlot();
    }

    int32 GetZOrder() const { return ZOrder; }

    void SetMinimum(const FVector2D& InMinimumAnchors) {
        LayoutData.Anchors.Minimum = InMinimumAnchors;
        SyncToVioSlot();
    }

    void SetMaximum(const FVector2D& InMaximumAnchors) {
        LayoutData.Anchors.Maximum = InMaximumAnchors;
        SyncToVioSlot();
    }

    virtual void SynchronizeProperties() override {
        SyncToVioSlot();
    }

    void SyncToVioSlot() {
        if (!BackingCanvas || !BackingCanvas->Slots.IsValidIndex(BackingSlotIndex)) {
            return;
        }
        FVioCanvasPanel::FSlot& VioSlot = BackingCanvas->Slots[BackingSlotIndex];
        VioSlot.Anchors = LayoutData.Anchors.ToVioAnchors();
        VioSlot.Offsets = LayoutData.Offsets;
        VioSlot.Alignment = LayoutData.Alignment;
        VioSlot.ZOrder = ZOrder;
        VioSlot.bAutoSize = bAutoSize;
    }
};
