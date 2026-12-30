#pragma once

#include "Blueprint/UserWidget.h"

class USizeBoxSlot : public UPanelSlot {
    OOOVIO_DECLARE_CLASS(USizeBoxSlot, UPanelSlot, UMG)
public:
    FMargin Padding;
    EHorizontalAlignment HorizontalAlignment = HAlign_Fill;
    EVerticalAlignment VerticalAlignment = VAlign_Fill;

    void SetPadding(const FMargin& InPadding) { Padding = InPadding; }
    FMargin GetPadding() const { return Padding; }

    void SetHorizontalAlignment(EHorizontalAlignment InHorizontalAlignment) {
        HorizontalAlignment = InHorizontalAlignment;
    }
    EHorizontalAlignment GetHorizontalAlignment() const { return HorizontalAlignment; }

    void SetVerticalAlignment(EVerticalAlignment InVerticalAlignment) {
        VerticalAlignment = InVerticalAlignment;
    }
    EVerticalAlignment GetVerticalAlignment() const { return VerticalAlignment; }
};

class USizeBox : public UContentWidget {
    OOOVIO_DECLARE_CLASS(USizeBox, UContentWidget, UMG)
public:
    std::shared_ptr<FVioOverlay> VioContainer;

    float WidthOverride = 0.0f;
    float HeightOverride = 0.0f;
    float MinDesiredWidth = 0.0f;
    float MinDesiredHeight = 0.0f;
    float MaxDesiredWidth = 0.0f;
    float MaxDesiredHeight = 0.0f;
    float MinAspectRatio = 1.0f;
    float MaxAspectRatio = 1.0f;

    bool bOverride_WidthOverride = false;
    bool bOverride_HeightOverride = false;
    bool bOverride_MinDesiredWidth = false;
    bool bOverride_MinDesiredHeight = false;
    bool bOverride_MaxDesiredWidth = false;
    bool bOverride_MaxDesiredHeight = false;
    bool bOverride_MinAspectRatio = false;
    bool bOverride_MaxAspectRatio = false;

    USizeBox() {
        VioContainer = std::make_shared<FVioOverlay>();
        BackingWidget = VioContainer;
    }

    void SetWidthOverride(float InWidthOverride) {
        bOverride_WidthOverride = true;
        WidthOverride = InWidthOverride;
        SyncSizeConstraints();
    }

    void ClearWidthOverride() {
        bOverride_WidthOverride = false;
        SyncSizeConstraints();
    }

    void SetHeightOverride(float InHeightOverride) {
        bOverride_HeightOverride = true;
        HeightOverride = InHeightOverride;
        SyncSizeConstraints();
    }

    void ClearHeightOverride() {
        bOverride_HeightOverride = false;
        SyncSizeConstraints();
    }

    void SetMinDesiredWidth(float InMinDesiredWidth) {
        bOverride_MinDesiredWidth = true;
        MinDesiredWidth = InMinDesiredWidth;
        SyncSizeConstraints();
    }

    void ClearMinDesiredWidth() {
        bOverride_MinDesiredWidth = false;
        SyncSizeConstraints();
    }

    void SetMinDesiredHeight(float InMinDesiredHeight) {
        bOverride_MinDesiredHeight = true;
        MinDesiredHeight = InMinDesiredHeight;
        SyncSizeConstraints();
    }

    void ClearMinDesiredHeight() {
        bOverride_MinDesiredHeight = false;
        SyncSizeConstraints();
    }

    void SetMaxDesiredWidth(float InMaxDesiredWidth) {
        bOverride_MaxDesiredWidth = true;
        MaxDesiredWidth = InMaxDesiredWidth;
    }

    void ClearMaxDesiredWidth() {
        bOverride_MaxDesiredWidth = false;
    }

    void SetMaxDesiredHeight(float InMaxDesiredHeight) {
        bOverride_MaxDesiredHeight = true;
        MaxDesiredHeight = InMaxDesiredHeight;
    }

    void ClearMaxDesiredHeight() {
        bOverride_MaxDesiredHeight = false;
    }

    void SetMinAspectRatio(float InMinAspectRatio) {
        bOverride_MinAspectRatio = true;
        MinAspectRatio = InMinAspectRatio;
    }

    void ClearMinAspectRatio() {
        bOverride_MinAspectRatio = false;
    }

    void SetMaxAspectRatio(float InMaxAspectRatio) {
        bOverride_MaxAspectRatio = true;
        MaxAspectRatio = InMaxAspectRatio;
    }

    void ClearMaxAspectRatio() {
        bOverride_MaxAspectRatio = false;
    }

protected:
    void SyncSizeConstraints() {
        if (!VioContainer) return;
        float EffectiveMinW = bOverride_MinDesiredWidth ? MinDesiredWidth : 0.0f;
        float EffectiveMinH = bOverride_MinDesiredHeight ? MinDesiredHeight : 0.0f;
        if (bOverride_WidthOverride) EffectiveMinW = WidthOverride;
        if (bOverride_HeightOverride) EffectiveMinH = HeightOverride;
        VioContainer->MinDesiredWidth = EffectiveMinW;
        VioContainer->MinDesiredHeight = EffectiveMinH;
    }

    virtual UPanelSlot* CreateSlotForContent(UObject* ContentObj) override {
        USizeBoxSlot* BoxSlot = NewObject<USizeBoxSlot>(this);
        if (VioContainer) {
            VioContainer->ClearChildren();
            std::shared_ptr<FVioWidget> ChildVio = ::ooovio::ui_detail::ExtractVioWidget(ContentObj);
            VioContainer->AddSlot(std::move(ChildVio), BoxSlot->Padding,
                                  BoxSlot->HorizontalAlignment, BoxSlot->VerticalAlignment);
        }
        return BoxSlot;
    }

    virtual void OnSlotRemoved(UPanelSlot* InSlot) override {
        (void)InSlot;
        if (VioContainer) {
            VioContainer->ClearChildren();
        }
    }
};
