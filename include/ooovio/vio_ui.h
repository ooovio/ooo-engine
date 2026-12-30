#pragma once

#include "CoreMinimal.h"
#include "Delegates/Delegate.h"
#include "ooovio/rhi.h"
#include "ooovio/uuid7.h"

#include <algorithm>
#include <memory>
#include <vector>

class UTexture2D;

// ============================================================================
// VioUI Core Layout Primitives
// ============================================================================
struct FMargin {
    float Left = 0.0f;
    float Top = 0.0f;
    float Right = 0.0f;
    float Bottom = 0.0f;

    FMargin() = default;
    explicit FMargin(float Uniform) : Left(Uniform), Top(Uniform), Right(Uniform), Bottom(Uniform) {}
    FMargin(float Horizontal, float Vertical) : Left(Horizontal), Top(Vertical), Right(Horizontal), Bottom(Vertical) {}
    FMargin(float InLeft, float InTop, float InRight, float InBottom)
        : Left(InLeft), Top(InTop), Right(InRight), Bottom(InBottom) {}

    float GetTotalSpaceAlongX() const { return Left + Right; }
    float GetTotalSpaceAlongY() const { return Top + Bottom; }
    FVector2D GetDesiredSize() const { return FVector2D(Left + Right, Top + Bottom); }
};

struct FVioRect {
    float Left = 0.0f;
    float Top = 0.0f;
    float Right = 0.0f;
    float Bottom = 0.0f;

    FVioRect() = default;
    FVioRect(float InLeft, float InTop, float InRight, float InBottom)
        : Left(InLeft), Top(InTop), Right(InRight), Bottom(InBottom) {}

    static FVioRect FromPointAndExtent(float X, float Y, float W, float H) {
        return FVioRect(X, Y, X + W, Y + H);
    }

    float GetWidth() const { return std::max(0.0f, Right - Left); }
    float GetHeight() const { return std::max(0.0f, Bottom - Top); }
    FVector2D GetSize() const { return FVector2D(GetWidth(), GetHeight()); }
    FVector2D GetTopLeft() const { return FVector2D(Left, Top); }
    FVector2D GetCenter() const { return FVector2D((Left + Right) * 0.5f, (Top + Bottom) * 0.5f); }
    bool IsValid() const { return Right >= Left && Bottom >= Top; }

    bool ContainsPoint(float X, float Y) const {
        return X >= Left && X <= Right && Y >= Top && Y <= Bottom;
    }

    FVioRect InsetBy(const FMargin& Margin) const {
        float l = Left + Margin.Left;
        float t = Top + Margin.Top;
        float r = std::max(l, Right - Margin.Right);
        float b = std::max(t, Bottom - Margin.Bottom);
        return FVioRect(l, t, r, b);
    }

    FVioRect Intersect(const FVioRect& Other) const {
        float l = std::max(Left, Other.Left);
        float t = std::max(Top, Other.Top);
        float r = std::max(l, std::min(Right, Other.Right));
        float b = std::max(t, std::min(Bottom, Other.Bottom));
        return FVioRect(l, t, r, b);
    }
};

enum EHorizontalAlignment : uint8 {
    HAlign_Fill   = 0,
    HAlign_Left   = 1,
    HAlign_Center = 2,
    HAlign_Right  = 3
};

enum EVerticalAlignment : uint8 {
    VAlign_Fill   = 0,
    VAlign_Top    = 1,
    VAlign_Center = 2,
    VAlign_Bottom = 3
};

enum class EWidgetVisibility : uint8 {
    Visible              = 0,
    Collapsed            = 1,
    Hidden               = 2,
    HitTestInvisible     = 3,
    SelfHitTestInvisible = 4
};

DECLARE_DELEGATE(FOnClicked)

// ============================================================================
// FVioWidget Base
// ============================================================================
class FVioWidget {
public:
    ooovio::Uuid7 WidgetId;
    std::string WidgetName;
    EWidgetVisibility Visibility = EWidgetVisibility::Visible;
    FVioRect ArrangedRect;
    float MinDesiredWidth = 0.0f;
    float MinDesiredHeight = 0.0f;
    FVector2D RenderTranslation = FVector2D::ZeroVector;
    FVector2D RenderScale = FVector2D(1.0, 1.0);
    float RenderAngleDeg = 0.0f;
    FVector2D RenderPivot = FVector2D(0.5, 0.5);
    float RenderOpacity = 1.0f;

    FVioRect ApplyRenderTransform(const FVioRect& BaseRect) const;

    FVioWidget() : WidgetId(ooovio::Uuid7::New()) {}
    virtual ~FVioWidget() = default;

    ooovio::Uuid7 GetWidgetId() const { return WidgetId; }
    const FVioRect& GetArrangedRect() const { return ArrangedRect; }

    void SetVisibility(EWidgetVisibility InVisibility) { Visibility = InVisibility; }
    EWidgetVisibility GetVisibility() const { return Visibility; }

    bool IsCollapsed() const { return Visibility == EWidgetVisibility::Collapsed; }
    bool IsRendered() const {
        return Visibility == EWidgetVisibility::Visible ||
               Visibility == EWidgetVisibility::HitTestInvisible ||
               Visibility == EWidgetVisibility::SelfHitTestInvisible;
    }
    bool IsHitTestVisible() const { return Visibility == EWidgetVisibility::Visible; }
    bool CanChildrenBeHitTested() const {
        return Visibility == EWidgetVisibility::Visible ||
               Visibility == EWidgetVisibility::SelfHitTestInvisible;
    }

    FVector2D GetDesiredSize() const {
        if (IsCollapsed()) return FVector2D::ZeroVector;
        FVector2D sz = ComputeDesiredSize();
        sz.X = std::max(sz.X, static_cast<double>(MinDesiredWidth));
        sz.Y = std::max(sz.Y, static_cast<double>(MinDesiredHeight));
        return sz;
    }

    virtual FVector2D ComputeDesiredSize() const = 0;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry);
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const;

    virtual bool OnMouseMove(float X, float Y);
    virtual bool OnMouseButtonDown(float X, float Y);
    virtual bool OnMouseButtonUp(float X, float Y);
    virtual bool OnMouseWheel(float X, float Y, float WheelDelta);
    virtual bool OnKeyChar(char Ch);
    virtual bool OnKeyDown(int32 KeyCode);
    virtual bool IsFocusable() const { return false; }
    virtual void SetFocused(bool bInFocused) { bIsFocused = bInFocused; }
    bool IsFocused() const { return bIsFocused; }
    virtual bool OnActivateFocused() { return false; }
    virtual FVioWidget* HitTest(float X, float Y);

    bool bIsFocused = false;

protected:
    static FVioRect AlignChildRect(const FVioRect& SlotRect,
                                     const FVector2D& ChildDesired,
                                     EHorizontalAlignment HAlign,
                                     EVerticalAlignment VAlign);
};

// ============================================================================
// Layout Containers: FVioVerticalBox, FVioHorizontalBox, FVioOverlay, FVioBorder
// ============================================================================
class FVioVerticalBox : public FVioWidget {
public:
    struct FSlot {
        std::shared_ptr<FVioWidget> Widget;
        FMargin Padding;
        EHorizontalAlignment HAlign = HAlign_Fill;
        EVerticalAlignment VAlign = VAlign_Fill;
        float FillWeight = 0.0f; // 0 = AutoHeight, >0 = proportional FillHeight
    };

    TArray<FSlot> Slots;

    FSlot& AddSlot(std::shared_ptr<FVioWidget> InWidget,
                   const FMargin& InPadding = FMargin(),
                   EHorizontalAlignment InHAlign = HAlign_Fill,
                   float InFillWeight = 0.0f);
    void ClearChildren() { Slots.Empty(); }
    int32 NumSlots() const { return Slots.Num(); }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

class FVioHorizontalBox : public FVioWidget {
public:
    struct FSlot {
        std::shared_ptr<FVioWidget> Widget;
        FMargin Padding;
        EHorizontalAlignment HAlign = HAlign_Fill;
        EVerticalAlignment VAlign = VAlign_Fill;
        float FillWeight = 0.0f; // 0 = AutoWidth, >0 = proportional FillWidth
    };

    TArray<FSlot> Slots;

    FSlot& AddSlot(std::shared_ptr<FVioWidget> InWidget,
                   const FMargin& InPadding = FMargin(),
                   EVerticalAlignment InVAlign = VAlign_Fill,
                   float InFillWeight = 0.0f);
    void ClearChildren() { Slots.Empty(); }
    int32 NumSlots() const { return Slots.Num(); }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

class FVioOverlay : public FVioWidget {
public:
    struct FSlot {
        std::shared_ptr<FVioWidget> Widget;
        FMargin Padding;
        EHorizontalAlignment HAlign = HAlign_Fill;
        EVerticalAlignment VAlign = VAlign_Fill;
    };

    TArray<FSlot> Slots;

    FSlot& AddSlot(std::shared_ptr<FVioWidget> InWidget,
                   const FMargin& InPadding = FMargin(),
                   EHorizontalAlignment InHAlign = HAlign_Fill,
                   EVerticalAlignment InVAlign = VAlign_Fill);
    void ClearChildren() { Slots.Empty(); }
    int32 NumSlots() const { return Slots.Num(); }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

class FVioBorder : public FVioWidget {
public:
    std::shared_ptr<FVioWidget> Content;
    FMargin Padding = FMargin(4.0f);
    FLinearColor BorderBackgroundColor = FLinearColor(0.1f, 0.1f, 0.12f, 0.85f);
    FLinearColor BorderOutlineColor = FLinearColor(0.3f, 0.35f, 0.45f, 1.0f);
    float BorderThickness = 0.0f;
    EHorizontalAlignment HAlign = HAlign_Fill;
    EVerticalAlignment VAlign = VAlign_Fill;

    void SetContent(std::shared_ptr<FVioWidget> InContent) { Content = std::move(InContent); }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

// ============================================================================
// Leaf & Interactive Widgets: FVioTextBlock, FVioButton, FVioImage, FVioProgressBar
// ============================================================================
class FVioTextBlock : public FVioWidget {
public:
    FString Text;
    float FontScale = 1.0f;
    FLinearColor ColorAndOpacity = FLinearColor::White;

    FVioTextBlock() = default;
    explicit FVioTextBlock(const FString& InText, float InScale = 1.0f,
                        const FLinearColor& InColor = FLinearColor::White)
        : Text(InText), FontScale(InScale), ColorAndOpacity(InColor) {}

    void SetText(const FString& InText) { Text = InText; }
    const FString& GetText() const { return Text; }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
};

class FVioButton : public FVioWidget {
public:
    std::shared_ptr<FVioWidget> Content;
    FMargin ContentPadding = FMargin(12.0f, 6.0f);
    FLinearColor NormalColor  = FLinearColor(0.20f, 0.24f, 0.30f, 1.0f);
    FLinearColor HoveredColor = FLinearColor(0.30f, 0.38f, 0.48f, 1.0f);
    FLinearColor PressedColor = FLinearColor(0.14f, 0.18f, 0.24f, 1.0f);
    EHorizontalAlignment HAlign = HAlign_Center;
    EVerticalAlignment VAlign = VAlign_Center;

    bool bIsHovered = false;
    bool bIsPressed = false;
    bool bIsEnabled = true;

    FOnClicked OnClicked;
    FOnClicked OnPressed;
    FOnClicked OnHovered;
    FOnClicked OnUnhovered;

    void SetContent(std::shared_ptr<FVioWidget> InContent) { Content = std::move(InContent); }
    bool IsHovered() const { return bIsHovered; }
    bool IsPressed() const { return bIsPressed; }

    virtual bool IsFocusable() const override { return bIsEnabled; }
    virtual bool OnActivateFocused() override {
        if (!bIsEnabled) return false;
        OnClicked.ExecuteIfBound();
        return true;
    }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

class FVioImage : public FVioWidget {
public:
    FLinearColor ColorAndOpacity = FLinearColor::White;
    FVector2D ImageSize = FVector2D(32.0, 32.0);
    ooovio::Uuid7 TextureId;
    UTexture2D* TextureAsset = nullptr;
    float U0 = 0.0f, V0 = 0.0f, U1 = 1.0f, V1 = 1.0f;
    float MaterialFillPercent = -1.0f; // When in [0,1], clips horizontal/radial brush fill
    bool bRadialFill = false;

    FVioImage() = default;
    FVioImage(const FVector2D& InSize, const FLinearColor& InColor = FLinearColor::White)
        : ColorAndOpacity(InColor), ImageSize(InSize) {}

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
};

class FVioProgressBar : public FVioWidget {
public:
    float Percent = 0.0f; // [0..1]
    FVector2D BarSize = FVector2D(200.0, 20.0);
    FLinearColor BackgroundColor = FLinearColor(0.12f, 0.12f, 0.15f, 0.9f);
    FLinearColor FillColor       = FLinearColor(0.20f, 0.72f, 0.35f, 1.0f);

    FVioProgressBar() = default;
    explicit FVioProgressBar(float InPercent, const FVector2D& InSize = FVector2D(200.0, 20.0))
        : Percent(FMath::Clamp(InPercent, 0.0f, 1.0f)), BarSize(InSize) {}

    void SetPercent(float InPercent) { Percent = FMath::Clamp(InPercent, 0.0f, 1.0f); }
    float GetPercent() const { return Percent; }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
};

// ============================================================================
// Modern VioUI Widgets: CanvasPanel, ScrollBox, Slider, CheckBox,
// EditableTextBox, RichTextBlock, ListView, NineSliceBox, FocusManager
// ============================================================================
struct FVioAnchors {
    FVector2D Minimum = FVector2D(0.0, 0.0);
    FVector2D Maximum = FVector2D(0.0, 0.0);

    FVioAnchors() = default;
    FVioAnchors(double MinX, double MinY, double MaxX, double MaxY)
        : Minimum(MinX, MinY), Maximum(MaxX, MaxY) {}
};

class FVioCanvasPanel : public FVioWidget {
public:
    struct FSlot {
        std::shared_ptr<FVioWidget> Widget;
        FVioAnchors Anchors;
        FMargin Offsets; // Left=PosX, Top=PosY, Right=SizeX (or RightMargin if stretched), Bottom=SizeY
        FVector2D Alignment = FVector2D(0.0, 0.0);
        int32 ZOrder = 0;
        bool bAutoSize = false;
    };

    TArray<FSlot> Slots;
    float DpiScale = 1.0f;

    FSlot& AddSlot(std::shared_ptr<FVioWidget> InWidget,
                   const FVioAnchors& InAnchors = FVioAnchors(),
                   const FMargin& InOffsets = FMargin(),
                   const FVector2D& InAlignment = FVector2D(0.0, 0.0),
                   int32 InZOrder = 0);
    void ClearChildren() { Slots.Empty(); }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual bool OnMouseWheel(float X, float Y, float WheelDelta) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

class FVioScrollBox : public FVioWidget {
public:
    TArray<std::shared_ptr<FVioWidget>> Children;
    float ScrollOffset = 0.0f;
    float MaxScrollOffset = 0.0f;
    float WheelStepPx = 36.0f;
    float ItemSpacing = 4.0f;
    FVector2D ViewportDesiredSize = FVector2D(300.0, 240.0);
    FLinearColor BackgroundColor = FLinearColor(0.08f, 0.09f, 0.11f, 0.75f);
    FLinearColor ScrollbarColor = FLinearColor(0.45f, 0.52f, 0.62f, 0.85f);

    void AddChild(std::shared_ptr<FVioWidget> Child);
    void SetScrollOffset(float NewOffset);
    float GetScrollOffset() const { return ScrollOffset; }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual bool OnMouseWheel(float X, float Y, float WheelDelta) override;
    virtual FVioWidget* HitTest(float X, float Y) override;
};

class FVioSlider : public FVioWidget {
public:
    float MinValue = 0.0f;
    float MaxValue = 1.0f;
    float Value = 0.5f;
    float StepSize = 0.0f;
    FVector2D SliderSize = FVector2D(200.0, 24.0);
    FLinearColor TrackColor = FLinearColor(0.18f, 0.20f, 0.25f, 1.0f);
    FLinearColor FillColor = FLinearColor(0.24f, 0.58f, 0.92f, 1.0f);
    FLinearColor ThumbColor = FLinearColor(0.92f, 0.95f, 0.98f, 1.0f);
    bool bIsDragging = false;
    std::function<void(float)> OnValueChanged;

    void SetValue(float NewValue, bool bNotify = true);
    float GetValue() const { return Value; }
    float GetNormalizedValue() const;

    virtual bool IsFocusable() const override { return true; }
    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseMove(float X, float Y) override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseButtonUp(float X, float Y) override;
    virtual bool OnKeyDown(int32 KeyCode) override;
};

class FVioCheckBox : public FVioWidget {
public:
    bool bIsChecked = false;
    float BoxSize = 20.0f;
    FString Label;
    float FontScale = 1.0f;
    FLinearColor BoxColor = FLinearColor(0.18f, 0.21f, 0.27f, 1.0f);
    FLinearColor CheckColor = FLinearColor(0.24f, 0.78f, 0.45f, 1.0f);
    FLinearColor LabelColor = FLinearColor::White;
    std::function<void(bool)> OnCheckStateChanged;

    void SetChecked(bool bNewChecked, bool bNotify = true);
    bool IsChecked() const { return bIsChecked; }
    void Toggle();

    virtual bool IsFocusable() const override { return true; }
    virtual bool OnActivateFocused() override { Toggle(); return true; }
    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
};

class FVioEditableTextBox : public FVioWidget {
public:
    FString Text;
    FString HintText;
    int32 CaretIndex = 0;
    float FontScale = 1.0f;
    FVector2D BoxSize = FVector2D(240.0, 28.0);
    FLinearColor BackgroundColor = FLinearColor(0.10f, 0.12f, 0.15f, 0.95f);
    FLinearColor FocusedBorderColor = FLinearColor(0.32f, 0.65f, 0.98f, 1.0f);
    FLinearColor TextColor = FLinearColor::White;
    FLinearColor HintColor = FLinearColor(0.55f, 0.58f, 0.62f, 0.85f);
    std::function<void(const FString&)> OnTextChanged;
    std::function<void(const FString&)> OnTextCommitted;

    void SetText(const FString& InText);
    const FString& GetText() const { return Text; }

    virtual bool IsFocusable() const override { return true; }
    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnKeyChar(char Ch) override;
    virtual bool OnKeyDown(int32 KeyCode) override;
};

struct FVioRichTextSpan {
    FString Text;
    FLinearColor Color = FLinearColor::White;
    float Scale = 1.0f;
};

class FVioRichTextBlock : public FVioWidget {
public:
    FString MarkupText;
    float BaseFontScale = 1.0f;
    FLinearColor DefaultColor = FLinearColor::White;

    FVioRichTextBlock() = default;
    explicit FVioRichTextBlock(const FString& InMarkup, float InScale = 1.0f)
        : MarkupText(InMarkup), BaseFontScale(InScale) {}

    void SetMarkupText(const FString& InMarkup) { MarkupText = InMarkup; }
    std::vector<FVioRichTextSpan> ParseSpans() const;

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
};

class FVioListView : public FVioWidget {
public:
    std::vector<ooovio::Uuid7> ItemIds;
    float ItemHeightPx = 28.0f;
    float ScrollOffset = 0.0f;
    int32 SelectedIndex = -1;
    FVector2D ViewSize = FVector2D(280.0, 200.0);
    FLinearColor BackgroundColor = FLinearColor(0.08f, 0.09f, 0.12f, 0.85f);
    FLinearColor SelectedColor = FLinearColor(0.22f, 0.44f, 0.72f, 0.90f);
    std::function<std::shared_ptr<FVioWidget>(const ooovio::Uuid7&, int32)> OnGenerateRow;
    std::function<void(const ooovio::Uuid7&, int32)> OnSelectionChanged;

    void SetItems(std::vector<ooovio::Uuid7> InItemIds);
    void SetScrollOffset(float Offset);
    void SelectIndex(int32 Index);
    int32 GetVisibleRowCount() const;

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
    virtual bool OnMouseButtonDown(float X, float Y) override;
    virtual bool OnMouseWheel(float X, float Y, float WheelDelta) override;

private:
    std::vector<std::pair<int32, std::shared_ptr<FVioWidget>>> VisibleRows_;
};

class FVioNineSliceBox : public FVioWidget {
public:
    std::shared_ptr<FVioWidget> Content;
    FMargin BorderMargin = FMargin(8.0f);
    FLinearColor TintColor = FLinearColor(0.22f, 0.26f, 0.34f, 0.95f);
    FLinearColor CornerColor = FLinearColor(0.32f, 0.38f, 0.48f, 0.98f);
    FVector2D MinSize = FVector2D(48.0, 32.0);

    void SetContent(std::shared_ptr<FVioWidget> InContent) { Content = std::move(InContent); }

    virtual FVector2D ComputeDesiredSize() const override;
    virtual void ArrangeChildren(const FVioRect& AllottedGeometry) override;
    virtual void EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const override;
};

enum class EVioFocusDirection : uint8 {
    Next = 0,
    Previous = 1,
    Up = 2,
    Down = 3,
    Left = 4,
    Right = 5
};

class FVioFocusManager {
public:
    void RegisterWidget(FVioWidget* Widget);
    void UnregisterWidget(const ooovio::Uuid7& WidgetId);
    void Clear();

    bool SetFocus(const ooovio::Uuid7& WidgetId);
    ooovio::Uuid7 GetFocusedWidgetId() const { return FocusedId_; }
    FVioWidget* GetFocusedWidget() const;

    bool Navigate(EVioFocusDirection Dir);
    bool ActivateFocused();

private:
    std::vector<FVioWidget*> Focusables_;
    ooovio::Uuid7 FocusedId_;
};

// ============================================================================
// UMG Widget Animation Timeline & Sequence Player (UUIDv7-keyed)
// ============================================================================
enum class EVioWidgetAnimProp : uint8 {
    Opacity      = 0,
    TranslationX = 1,
    TranslationY = 2,
    ScaleX       = 3,
    ScaleY       = 4,
    ColorR       = 5,
    ColorG       = 6,
    ColorB       = 7,
    ColorA       = 8
};

struct FVioWidgetAnimKey {
    float Time = 0.0f;
    float Value = 0.0f;
    bool bEaseInOut = false;
};

struct FVioWidgetAnimTrack {
    ooovio::Uuid7 TrackId = ooovio::Uuid7::New();
    ooovio::Uuid7 TargetWidgetId = ooovio::Uuid7::Nil();
    std::string TargetWidgetName;
    EVioWidgetAnimProp Property = EVioWidgetAnimProp::Opacity;
    std::vector<FVioWidgetAnimKey> Keys;

    float Evaluate(float TimeSec) const;
};

struct FVioWidgetAnimation {
    ooovio::Uuid7 AnimationId = ooovio::Uuid7::New();
    std::string Name;
    float Duration = 1.0f;
    std::vector<FVioWidgetAnimTrack> Tracks;
};

struct FVioUMGSequencePlayer {
    ooovio::Uuid7 PlayerId = ooovio::Uuid7::New();
    std::shared_ptr<FVioWidgetAnimation> Animation;
    float CurrentTime = 0.0f;
    float PlaybackSpeed = 1.0f;
    int32 NumLoopsToPlay = 1; // 0 = infinite loop
    int32 LoopsCompleted = 0;
    bool bPlaying = true;
};
