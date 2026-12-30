#include "ue/UI/UserWidget.h"
#include "ue/Blueprint/UserWidget.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ooovio/vio_ui.h"
#include "ooovio/vio_font.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/vio_script_vm.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace {

constexpr float kVioUiGlyphWidth = 10.0f;
constexpr float kVioUiGlyphHeight = 16.0f;

static void ScaleEmittedQuadsOpacity(std::vector<ooovio::GpuHudQuad>& quads, size_t start_idx, float opacity) {
    if (opacity >= 0.999f) return;
    const float clamped = std::clamp(opacity, 0.0f, 1.0f);
    for (size_t i = start_idx; i < quads.size(); ++i) {
        quads[i].a *= clamped;
    }
}

static void EmitSolidQuad(std::vector<ooovio::GpuHudQuad>& out, const FVioRect& r, const FLinearColor& c,
                          float u0 = 0.0f, float v0 = 0.0f, float u1 = 1.0f, float v1 = 1.0f) {
    const float w = r.GetWidth();
    const float h = r.GetHeight();
    if (w <= 0.0f || h <= 0.0f || c.A <= 0.0f) return;
    out.push_back({r.Left, r.Top, w, h, c.R, c.G, c.B, c.A, u0, v0, u1, v1, 0u});
}

static void EmitTextQuads(std::vector<ooovio::GpuHudQuad>& out, const FString& text,
                          float x, float y, float scale, const FLinearColor& color,
                          uint32_t text_mode = 1u) {
    if (text.IsEmpty() || color.A <= 0.0f || scale <= 0.0f) return;
    const auto& atlas = ooovio::FVioFontAtlas::GetDefault();
    const float cell_h = kVioUiGlyphHeight * scale;
    const float cell_w = cell_h;
    float cx = x;
    for (char ch : text) {
        int code = static_cast<unsigned char>(ch);
        if (code < 32 || code > 127) code = 32;
        const ooovio::FVioGlyphMetrics gm = atlas.GetGlyph(code);
        if (code != 32) {
            out.push_back({cx, y, cell_w, cell_h, color.R, color.G, color.B, color.A,
                           gm.u0, gm.v0, gm.u1, gm.v1, text_mode});
        }
        cx += gm.advance_ratio * cell_h;
    }
}

static bool ParseHexColor(const std::string& hex, FLinearColor& out) {
    size_t pos = (!hex.empty() && hex[0] == '#') ? 1 : 0;
    if (hex.size() - pos != 6 && hex.size() - pos != 8) return false;
    auto hexByte = [&](size_t idx) -> int {
        char buf[3] = {hex[idx], hex[idx + 1], '\0'};
        char* endp = nullptr;
        long v = std::strtol(buf, &endp, 16);
        return (endp == buf + 2) ? static_cast<int>(v) : -1;
    };
    int r = hexByte(pos);
    int g = hexByte(pos + 2);
    int b = hexByte(pos + 4);
    int a = (hex.size() - pos == 8) ? hexByte(pos + 6) : 255;
    if (r < 0 || g < 0 || b < 0 || a < 0) return false;
    out = FLinearColor(static_cast<float>(r) / 255.0f,
                       static_cast<float>(g) / 255.0f,
                       static_cast<float>(b) / 255.0f,
                       static_cast<float>(a) / 255.0f);
    return true;
}

struct VioUiViewportEntry {
    ooovio::Uuid7 entry_id;
    UUserWidget* widget = nullptr;
    int32 z_order = 0;
    uint64_t insertion_seq = 0;
};

struct VioUiViewportRegistry {
    std::mutex mutex;
    std::unordered_map<ooovio::Uuid7, VioUiViewportEntry> entries;
    uint64_t next_seq = 1;
};

static VioUiViewportRegistry& GetViewportRegistry() {
    static VioUiViewportRegistry reg;
    return reg;
}

} // namespace

// ============================================================================
// FVioWidget Base
// ============================================================================
FVioRect FVioWidget::AlignChildRect(const FVioRect& SlotRect,
                                   const FVector2D& ChildDesired,
                                   EHorizontalAlignment HAlign,
                                   EVerticalAlignment VAlign) {
    const float slot_w = SlotRect.GetWidth();
    const float slot_h = SlotRect.GetHeight();
    const float des_w = std::min(slot_w, static_cast<float>(ChildDesired.X));
    const float des_h = std::min(slot_h, static_cast<float>(ChildDesired.Y));

    float l = SlotRect.Left;
    float r = SlotRect.Right;
    switch (HAlign) {
        case HAlign_Fill:
            break;
        case HAlign_Left:
            r = l + des_w;
            break;
        case HAlign_Center:
            l = SlotRect.Left + (slot_w - des_w) * 0.5f;
            r = l + des_w;
            break;
        case HAlign_Right:
            l = SlotRect.Right - des_w;
            break;
    }

    float t = SlotRect.Top;
    float b = SlotRect.Bottom;
    switch (VAlign) {
        case VAlign_Fill:
            break;
        case VAlign_Top:
            b = t + des_h;
            break;
        case VAlign_Center:
            t = SlotRect.Top + (slot_h - des_h) * 0.5f;
            b = t + des_h;
            break;
        case VAlign_Bottom:
            t = SlotRect.Bottom - des_h;
            break;
    }

    return FVioRect(l, t, r, b);
}

FVioRect FVioWidget::ApplyRenderTransform(const FVioRect& BaseRect) const {
    const float bw = BaseRect.GetWidth();
    const float bh = BaseRect.GetHeight();
    const float sx = static_cast<float>(RenderScale.X);
    const float sy = static_cast<float>(RenderScale.Y);
    const float px = BaseRect.Left + bw * static_cast<float>(RenderPivot.X);
    const float py = BaseRect.Top + bh * static_cast<float>(RenderPivot.Y);
    const float tx = static_cast<float>(RenderTranslation.X);
    const float ty = static_cast<float>(RenderTranslation.Y);
    const float nw = bw * std::max(0.0f, sx);
    const float nh = bh * std::max(0.0f, sy);
    const float l = px - nw * static_cast<float>(RenderPivot.X) + tx;
    const float t = py - nh * static_cast<float>(RenderPivot.Y) + ty;
    return FVioRect(l, t, l + nw, t + nh);
}

void FVioWidget::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
}

void FVioWidget::EmitQuads(std::vector<ooovio::GpuHudQuad>&) const {}

bool FVioWidget::OnMouseMove(float, float) { return false; }

bool FVioWidget::OnMouseButtonDown(float, float) { return false; }

bool FVioWidget::OnMouseButtonUp(float, float) { return false; }

bool FVioWidget::OnMouseWheel(float, float, float) { return false; }

bool FVioWidget::OnKeyChar(char) { return false; }

bool FVioWidget::OnKeyDown(int32) { return false; }

FVioWidget* FVioWidget::HitTest(float X, float Y) {
    if (!IsHitTestVisible()) return nullptr;
    return ArrangedRect.ContainsPoint(X, Y) ? this : nullptr;
}

// ============================================================================
// FVioVerticalBox
// ============================================================================
FVioVerticalBox::FSlot& FVioVerticalBox::AddSlot(std::shared_ptr<FVioWidget> InWidget,
                                           const FMargin& InPadding,
                                           EHorizontalAlignment InHAlign,
                                           float InFillWeight) {
    FSlot slot;
    slot.Widget = std::move(InWidget);
    slot.Padding = InPadding;
    slot.HAlign = InHAlign;
    slot.FillWeight = std::max(0.0f, InFillWeight);
    int32 idx = Slots.Add(std::move(slot));
    return Slots[idx];
}

FVector2D FVioVerticalBox::ComputeDesiredSize() const {
    double max_w = 0.0;
    double total_h = 0.0;
    for (const auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        FVector2D d = s.Widget->GetDesiredSize();
        max_w = std::max(max_w, d.X + static_cast<double>(s.Padding.GetTotalSpaceAlongX()));
        total_h += d.Y + static_cast<double>(s.Padding.GetTotalSpaceAlongY());
    }
    return FVector2D(max_w, total_h);
}

void FVioVerticalBox::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
    if (IsCollapsed() || Slots.IsEmpty()) return;

    float fixed_h = 0.0f;
    float total_fill_weight = 0.0f;
    for (const auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        if (s.FillWeight > 0.0f) {
            total_fill_weight += s.FillWeight;
            fixed_h += s.Padding.GetTotalSpaceAlongY();
        } else {
            FVector2D d = s.Widget->GetDesiredSize();
            fixed_h += static_cast<float>(d.Y) + s.Padding.GetTotalSpaceAlongY();
        }
    }

    const float avail_fill_h = std::max(0.0f, ArrangedRect.GetHeight() - fixed_h);
    float cursor_y = ArrangedRect.Top;

    for (auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        FVector2D d = s.Widget->GetDesiredSize();
        float content_h = (s.FillWeight > 0.0f && total_fill_weight > 0.0f)
            ? (avail_fill_h * (s.FillWeight / total_fill_weight))
            : static_cast<float>(d.Y);
        float slot_h = content_h + s.Padding.GetTotalSpaceAlongY();
        FVioRect slot_rect(ArrangedRect.Left, cursor_y, ArrangedRect.Right, cursor_y + slot_h);
        FVioRect padded = slot_rect.InsetBy(s.Padding);
        FVioRect child_rect = AlignChildRect(padded, d, s.HAlign, s.VAlign);
        s.Widget->ArrangeChildren(child_rect);
        cursor_y += slot_h;
    }
}

void FVioVerticalBox::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    for (const auto& s : Slots) {
        if (s.Widget && s.Widget->IsRendered()) s.Widget->EmitQuads(OutQuads);
    }
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

bool FVioVerticalBox::OnMouseMove(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (auto& s : Slots) {
        if (s.Widget && s.Widget->OnMouseMove(X, Y)) handled = true;
    }
    return handled;
}

bool FVioVerticalBox::OnMouseButtonDown(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonDown(X, Y)) return true;
    }
    return false;
}

bool FVioVerticalBox::OnMouseButtonUp(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonUp(X, Y)) handled = true;
    }
    return handled;
}

FVioWidget* FVioVerticalBox::HitTest(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget) {
            if (FVioWidget* hit = Slots[i].Widget->HitTest(X, Y)) return hit;
        }
    }
    return IsHitTestVisible() ? this : nullptr;
}

// ============================================================================
// FVioHorizontalBox
// ============================================================================
FVioHorizontalBox::FSlot& FVioHorizontalBox::AddSlot(std::shared_ptr<FVioWidget> InWidget,
                                               const FMargin& InPadding,
                                               EVerticalAlignment InVAlign,
                                               float InFillWeight) {
    FSlot slot;
    slot.Widget = std::move(InWidget);
    slot.Padding = InPadding;
    slot.VAlign = InVAlign;
    slot.FillWeight = std::max(0.0f, InFillWeight);
    int32 idx = Slots.Add(std::move(slot));
    return Slots[idx];
}

FVector2D FVioHorizontalBox::ComputeDesiredSize() const {
    double total_w = 0.0;
    double max_h = 0.0;
    for (const auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        FVector2D d = s.Widget->GetDesiredSize();
        total_w += d.X + static_cast<double>(s.Padding.GetTotalSpaceAlongX());
        max_h = std::max(max_h, d.Y + static_cast<double>(s.Padding.GetTotalSpaceAlongY()));
    }
    return FVector2D(total_w, max_h);
}

void FVioHorizontalBox::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
    if (IsCollapsed() || Slots.IsEmpty()) return;

    float fixed_w = 0.0f;
    float total_fill_weight = 0.0f;
    for (const auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        if (s.FillWeight > 0.0f) {
            total_fill_weight += s.FillWeight;
            fixed_w += s.Padding.GetTotalSpaceAlongX();
        } else {
            FVector2D d = s.Widget->GetDesiredSize();
            fixed_w += static_cast<float>(d.X) + s.Padding.GetTotalSpaceAlongX();
        }
    }

    const float avail_fill_w = std::max(0.0f, ArrangedRect.GetWidth() - fixed_w);
    float cursor_x = ArrangedRect.Left;

    for (auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        FVector2D d = s.Widget->GetDesiredSize();
        float content_w = (s.FillWeight > 0.0f && total_fill_weight > 0.0f)
            ? (avail_fill_w * (s.FillWeight / total_fill_weight))
            : static_cast<float>(d.X);
        float slot_w = content_w + s.Padding.GetTotalSpaceAlongX();
        FVioRect slot_rect(cursor_x, ArrangedRect.Top, cursor_x + slot_w, ArrangedRect.Bottom);
        FVioRect padded = slot_rect.InsetBy(s.Padding);
        FVioRect child_rect = AlignChildRect(padded, d, s.HAlign, s.VAlign);
        s.Widget->ArrangeChildren(child_rect);
        cursor_x += slot_w;
    }
}

void FVioHorizontalBox::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    for (const auto& s : Slots) {
        if (s.Widget && s.Widget->IsRendered()) s.Widget->EmitQuads(OutQuads);
    }
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

bool FVioHorizontalBox::OnMouseMove(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (auto& s : Slots) {
        if (s.Widget && s.Widget->OnMouseMove(X, Y)) handled = true;
    }
    return handled;
}

bool FVioHorizontalBox::OnMouseButtonDown(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonDown(X, Y)) return true;
    }
    return false;
}

bool FVioHorizontalBox::OnMouseButtonUp(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonUp(X, Y)) handled = true;
    }
    return handled;
}

FVioWidget* FVioHorizontalBox::HitTest(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget) {
            if (FVioWidget* hit = Slots[i].Widget->HitTest(X, Y)) return hit;
        }
    }
    return IsHitTestVisible() ? this : nullptr;
}

// ============================================================================
// FVioOverlay
// ============================================================================
FVioOverlay::FSlot& FVioOverlay::AddSlot(std::shared_ptr<FVioWidget> InWidget,
                                   const FMargin& InPadding,
                                   EHorizontalAlignment InHAlign,
                                   EVerticalAlignment InVAlign) {
    FSlot slot;
    slot.Widget = std::move(InWidget);
    slot.Padding = InPadding;
    slot.HAlign = InHAlign;
    slot.VAlign = InVAlign;
    int32 idx = Slots.Add(std::move(slot));
    return Slots[idx];
}

FVector2D FVioOverlay::ComputeDesiredSize() const {
    double max_w = 0.0;
    double max_h = 0.0;
    for (const auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        FVector2D d = s.Widget->GetDesiredSize();
        max_w = std::max(max_w, d.X + static_cast<double>(s.Padding.GetTotalSpaceAlongX()));
        max_h = std::max(max_h, d.Y + static_cast<double>(s.Padding.GetTotalSpaceAlongY()));
    }
    return FVector2D(max_w, max_h);
}

void FVioOverlay::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
    if (IsCollapsed()) return;
    for (auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        FVioRect padded = ArrangedRect.InsetBy(s.Padding);
        FVioRect child_rect = AlignChildRect(padded, s.Widget->GetDesiredSize(), s.HAlign, s.VAlign);
        s.Widget->ArrangeChildren(child_rect);
    }
}

void FVioOverlay::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    for (const auto& s : Slots) {
        if (s.Widget && s.Widget->IsRendered()) s.Widget->EmitQuads(OutQuads);
    }
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

bool FVioOverlay::OnMouseMove(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (auto& s : Slots) {
        if (s.Widget && s.Widget->OnMouseMove(X, Y)) handled = true;
    }
    return handled;
}

bool FVioOverlay::OnMouseButtonDown(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonDown(X, Y)) return true;
    }
    return false;
}

bool FVioOverlay::OnMouseButtonUp(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonUp(X, Y)) handled = true;
    }
    return handled;
}

FVioWidget* FVioOverlay::HitTest(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget) {
            if (FVioWidget* hit = Slots[i].Widget->HitTest(X, Y)) return hit;
        }
    }
    return IsHitTestVisible() ? this : nullptr;
}

// ============================================================================
// FVioBorder
// ============================================================================
FVector2D FVioBorder::ComputeDesiredSize() const {
    FVector2D inner = (Content && !Content->IsCollapsed()) ? Content->GetDesiredSize() : FVector2D::ZeroVector;
    return FVector2D(inner.X + static_cast<double>(Padding.GetTotalSpaceAlongX()),
                     inner.Y + static_cast<double>(Padding.GetTotalSpaceAlongY()));
}

void FVioBorder::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
    if (IsCollapsed() || !Content || Content->IsCollapsed()) return;
    FVioRect padded = ArrangedRect.InsetBy(Padding);
    FVioRect child_rect = AlignChildRect(padded, Content->GetDesiredSize(), HAlign, VAlign);
    Content->ArrangeChildren(child_rect);
}

void FVioBorder::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    EmitSolidQuad(OutQuads, ArrangedRect, BorderBackgroundColor);
    if (BorderThickness > 0.0f && BorderOutlineColor.A > 0.0f) {
        const float t = BorderThickness;
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Left, ArrangedRect.Top, ArrangedRect.Right, ArrangedRect.Top + t), BorderOutlineColor);
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Left, ArrangedRect.Bottom - t, ArrangedRect.Right, ArrangedRect.Bottom), BorderOutlineColor);
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Left, ArrangedRect.Top, ArrangedRect.Left + t, ArrangedRect.Bottom), BorderOutlineColor);
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Right - t, ArrangedRect.Top, ArrangedRect.Right, ArrangedRect.Bottom), BorderOutlineColor);
    }
    if (Content && Content->IsRendered()) Content->EmitQuads(OutQuads);
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

bool FVioBorder::OnMouseMove(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    return Content ? Content->OnMouseMove(X, Y) : false;
}

bool FVioBorder::OnMouseButtonDown(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    return Content ? Content->OnMouseButtonDown(X, Y) : false;
}

bool FVioBorder::OnMouseButtonUp(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    return Content ? Content->OnMouseButtonUp(X, Y) : false;
}

FVioWidget* FVioBorder::HitTest(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    if (Content) {
        if (FVioWidget* hit = Content->HitTest(X, Y)) return hit;
    }
    return IsHitTestVisible() ? this : nullptr;
}

// ============================================================================
// FVioTextBlock
// ============================================================================
FVector2D FVioTextBlock::ComputeDesiredSize() const {
    return FVector2D(static_cast<double>(Text.Len()) * static_cast<double>(kVioUiGlyphWidth * FontScale),
                     static_cast<double>(kVioUiGlyphHeight * FontScale));
}

void FVioTextBlock::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    FLinearColor col = ColorAndOpacity;
    col.A *= std::clamp(RenderOpacity, 0.0f, 1.0f);
    EmitTextQuads(OutQuads, Text, ArrangedRect.Left, ArrangedRect.Top, FontScale, col);
}

// ============================================================================
// FVioButton
// ============================================================================
FVector2D FVioButton::ComputeDesiredSize() const {
    FVector2D inner = (Content && !Content->IsCollapsed()) ? Content->GetDesiredSize() : FVector2D(40.0, 20.0);
    return FVector2D(inner.X + static_cast<double>(ContentPadding.GetTotalSpaceAlongX()),
                     inner.Y + static_cast<double>(ContentPadding.GetTotalSpaceAlongY()));
}

void FVioButton::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
    if (IsCollapsed() || !Content || Content->IsCollapsed()) return;
    FVioRect padded = ArrangedRect.InsetBy(ContentPadding);
    FVioRect child_rect = AlignChildRect(padded, Content->GetDesiredSize(), HAlign, VAlign);
    Content->ArrangeChildren(child_rect);
}

void FVioButton::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    const FLinearColor& bg = bIsPressed ? PressedColor : (bIsHovered ? HoveredColor : NormalColor);
    EmitSolidQuad(OutQuads, ArrangedRect, bg);
    if (Content && Content->IsRendered()) Content->EmitQuads(OutQuads);
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

bool FVioButton::OnMouseMove(float X, float Y) {
    if (!bIsEnabled || !IsHitTestVisible()) {
        if (bIsHovered) {
            bIsHovered = false;
            OnUnhovered.ExecuteIfBound();
        }
        return false;
    }
    const bool inside = ArrangedRect.ContainsPoint(X, Y);
    if (inside && !bIsHovered) {
        bIsHovered = true;
        OnHovered.ExecuteIfBound();
    } else if (!inside && bIsHovered) {
        bIsHovered = false;
        OnUnhovered.ExecuteIfBound();
    }
    if (Content) Content->OnMouseMove(X, Y);
    return inside;
}

bool FVioButton::OnMouseButtonDown(float X, float Y) {
    if (!bIsEnabled || !IsHitTestVisible()) return false;
    if (ArrangedRect.ContainsPoint(X, Y)) {
        bIsHovered = true;
        bIsPressed = true;
        OnPressed.ExecuteIfBound();
        return true;
    }
    return false;
}

bool FVioButton::OnMouseButtonUp(float X, float Y) {
    const bool was_pressed = bIsPressed;
    bIsPressed = false;
    if (!bIsEnabled || !IsHitTestVisible()) return false;
    if (was_pressed && ArrangedRect.ContainsPoint(X, Y)) {
        OnClicked.ExecuteIfBound();
        return true;
    }
    return false;
}

FVioWidget* FVioButton::HitTest(float X, float Y) {
    if (!IsHitTestVisible() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    return this;
}

// ============================================================================
// FVioImage
// ============================================================================
FVector2D FVioImage::ComputeDesiredSize() const {
    return ImageSize;
}

void FVioImage::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const float alpha = ColorAndOpacity.A * std::clamp(RenderOpacity, 0.0f, 1.0f);
    if (alpha <= 0.0f) return;
    FVioRect draw_rect = ArrangedRect;
    float u1 = U1;
    if (MaterialFillPercent >= 0.0f) {
        const float p = std::clamp(MaterialFillPercent, 0.0f, 1.0f);
        if (p <= 0.0001f) return;
        draw_rect.Right = draw_rect.Left + draw_rect.GetWidth() * p;
        u1 = U0 + (U1 - U0) * p;
    }
    const float w = draw_rect.GetWidth();
    const float h = draw_rect.GetHeight();
    if (w <= 0.0f || h <= 0.0f) return;
    ooovio::Uuid7 tid = TextureId;
    if (!tid.IsValid() && TextureAsset) {
        tid = TextureAsset->GpuTextureId.IsValid() ? TextureAsset->GpuTextureId : TextureAsset->ObjectId;
    }
    if (tid.IsValid()) {
        OutQuads.push_back({draw_rect.Left, draw_rect.Top, w, h,
                            ColorAndOpacity.R, ColorAndOpacity.G, ColorAndOpacity.B, alpha,
                            U0, V0, u1, V1, 3u, tid});
    } else {
        FLinearColor col = ColorAndOpacity;
        col.A = alpha;
        EmitSolidQuad(OutQuads, draw_rect, col, U0, V0, u1, V1);
    }
}

// ============================================================================
// FVioProgressBar
// ============================================================================
FVector2D FVioProgressBar::ComputeDesiredSize() const {
    return BarSize;
}

void FVioProgressBar::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    EmitSolidQuad(OutQuads, ArrangedRect, BackgroundColor);
    const float p = FMath::Clamp(Percent, 0.0f, 1.0f);
    if (p > 0.0f) {
        FVioRect fill(ArrangedRect.Left, ArrangedRect.Top,
                        ArrangedRect.Left + ArrangedRect.GetWidth() * p, ArrangedRect.Bottom);
        EmitSolidQuad(OutQuads, fill, FillColor);
    }
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

// ============================================================================
// FVioCanvasPanel
// ============================================================================
FVioCanvasPanel::FSlot& FVioCanvasPanel::AddSlot(std::shared_ptr<FVioWidget> InWidget,
                                                 const FVioAnchors& InAnchors,
                                                 const FMargin& InOffsets,
                                                 const FVector2D& InAlignment,
                                                 int32 InZOrder) {
    FSlot s;
    s.Widget = std::move(InWidget);
    s.Anchors = InAnchors;
    s.Offsets = InOffsets;
    s.Alignment = InAlignment;
    s.ZOrder = InZOrder;
    int32 idx = Slots.Add(std::move(s));
    return Slots[idx];
}

FVector2D FVioCanvasPanel::ComputeDesiredSize() const {
    return FVector2D(1280.0, 720.0);
}

void FVioCanvasPanel::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = ApplyRenderTransform(AllottedGeometry);
    if (IsCollapsed()) return;
    const float pw = ArrangedRect.GetWidth();
    const float ph = ArrangedRect.GetHeight();
    const float dpi = std::max(0.1f, DpiScale);

    for (auto& s : Slots) {
        if (!s.Widget || s.Widget->IsCollapsed()) continue;
        const float ax0 = ArrangedRect.Left + static_cast<float>(s.Anchors.Minimum.X) * pw;
        const float ay0 = ArrangedRect.Top + static_cast<float>(s.Anchors.Minimum.Y) * ph;
        const float ax1 = ArrangedRect.Left + static_cast<float>(s.Anchors.Maximum.X) * pw;
        const float ay1 = ArrangedRect.Top + static_cast<float>(s.Anchors.Maximum.Y) * ph;

        float l = 0.0f, r = 0.0f, t = 0.0f, b = 0.0f;
        const FVector2D desired = s.Widget->GetDesiredSize();
        if (std::fabs(ax1 - ax0) > 1e-3f) {
            l = ax0 + s.Offsets.Left * dpi;
            r = ax1 - s.Offsets.Right * dpi;
        } else {
            float w = s.bAutoSize ? static_cast<float>(desired.X) * dpi : s.Offsets.Right * dpi;
            if (w <= 0.0f) w = static_cast<float>(desired.X) * dpi;
            l = ax0 + s.Offsets.Left * dpi - w * static_cast<float>(s.Alignment.X);
            r = l + w;
        }
        if (std::fabs(ay1 - ay0) > 1e-3f) {
            t = ay0 + s.Offsets.Top * dpi;
            b = ay1 - s.Offsets.Bottom * dpi;
        } else {
            float h = s.bAutoSize ? static_cast<float>(desired.Y) * dpi : s.Offsets.Bottom * dpi;
            if (h <= 0.0f) h = static_cast<float>(desired.Y) * dpi;
            t = ay0 + s.Offsets.Top * dpi - h * static_cast<float>(s.Alignment.Y);
            b = t + h;
        }
        s.Widget->ArrangeChildren(FVioRect(l, t, std::max(l, r), std::max(t, b)));
    }
}

void FVioCanvasPanel::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered() || RenderOpacity <= 0.001f) return;
    const size_t start = OutQuads.size();
    std::vector<int32> order;
    order.reserve(static_cast<size_t>(Slots.Num()));
    for (int32 i = 0; i < Slots.Num(); ++i) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](int32 a, int32 b) {
        return Slots[a].ZOrder < Slots[b].ZOrder;
    });
    for (int32 idx : order) {
        if (Slots[idx].Widget && Slots[idx].Widget->IsRendered()) {
            Slots[idx].Widget->EmitQuads(OutQuads);
        }
    }
    ScaleEmittedQuadsOpacity(OutQuads, start, RenderOpacity);
}

bool FVioCanvasPanel::OnMouseMove(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (auto& s : Slots) {
        if (s.Widget && s.Widget->OnMouseMove(X, Y)) handled = true;
    }
    return handled;
}

bool FVioCanvasPanel::OnMouseButtonDown(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonDown(X, Y)) return true;
    }
    return false;
}

bool FVioCanvasPanel::OnMouseButtonUp(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseButtonUp(X, Y)) handled = true;
    }
    return handled;
}

bool FVioCanvasPanel::OnMouseWheel(float X, float Y, float WheelDelta) {
    if (!CanChildrenBeHitTested()) return false;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget && Slots[i].Widget->OnMouseWheel(X, Y, WheelDelta)) return true;
    }
    return false;
}

FVioWidget* FVioCanvasPanel::HitTest(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    for (int32 i = Slots.Num() - 1; i >= 0; --i) {
        if (Slots[i].Widget) {
            if (FVioWidget* hit = Slots[i].Widget->HitTest(X, Y)) return hit;
        }
    }
    return IsHitTestVisible() ? this : nullptr;
}

// ============================================================================
// FVioScrollBox
// ============================================================================
void FVioScrollBox::AddChild(std::shared_ptr<FVioWidget> Child) {
    if (Child) Children.Add(std::move(Child));
}

void FVioScrollBox::SetScrollOffset(float NewOffset) {
    ScrollOffset = FMath::Clamp(NewOffset, 0.0f, std::max(0.0f, MaxScrollOffset));
}

FVector2D FVioScrollBox::ComputeDesiredSize() const {
    return ViewportDesiredSize;
}

void FVioScrollBox::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = AllottedGeometry;
    if (IsCollapsed()) return;

    float content_h = 0.0f;
    for (int32 i = 0; i < Children.Num(); ++i) {
        if (!Children[i] || Children[i]->IsCollapsed()) continue;
        content_h += static_cast<float>(Children[i]->GetDesiredSize().Y);
        if (i + 1 < Children.Num()) content_h += ItemSpacing;
    }
    MaxScrollOffset = std::max(0.0f, content_h - AllottedGeometry.GetHeight());
    ScrollOffset = FMath::Clamp(ScrollOffset, 0.0f, MaxScrollOffset);

    const float scrollbar_w = (MaxScrollOffset > 0.0f) ? 8.0f : 0.0f;
    float y = AllottedGeometry.Top - ScrollOffset;
    for (auto& child : Children) {
        if (!child || child->IsCollapsed()) continue;
        float ch = static_cast<float>(child->GetDesiredSize().Y);
        FVioRect cr(AllottedGeometry.Left, y, std::max(AllottedGeometry.Left, AllottedGeometry.Right - scrollbar_w), y + ch);
        child->ArrangeChildren(cr);
        y += ch + ItemSpacing;
    }
}

void FVioScrollBox::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    EmitSolidQuad(OutQuads, ArrangedRect, BackgroundColor);
    for (const auto& child : Children) {
        if (!child || !child->IsRendered()) continue;
        const FVioRect& cr = child->GetArrangedRect();
        if (cr.Bottom < ArrangedRect.Top || cr.Top > ArrangedRect.Bottom) continue;
        child->EmitQuads(OutQuads);
    }
    if (MaxScrollOffset > 0.0f && ArrangedRect.GetHeight() > 0.0f) {
        float view_h = ArrangedRect.GetHeight();
        float total_h = view_h + MaxScrollOffset;
        float thumb_h = std::max(16.0f, view_h * (view_h / total_h));
        float ratio = ScrollOffset / MaxScrollOffset;
        float thumb_y = ArrangedRect.Top + (view_h - thumb_h) * ratio;
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Right - 6.0f, thumb_y, ArrangedRect.Right - 1.0f, thumb_y + thumb_h),
                      ScrollbarColor);
    }
}

bool FVioScrollBox::OnMouseMove(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    bool handled = false;
    for (auto& c : Children) {
        if (c && c->OnMouseMove(X, Y)) handled = true;
    }
    return handled;
}

bool FVioScrollBox::OnMouseButtonDown(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    for (int32 i = Children.Num() - 1; i >= 0; --i) {
        if (Children[i] && Children[i]->OnMouseButtonDown(X, Y)) return true;
    }
    return false;
}

bool FVioScrollBox::OnMouseButtonUp(float X, float Y) {
    if (!CanChildrenBeHitTested()) return false;
    bool handled = false;
    for (int32 i = Children.Num() - 1; i >= 0; --i) {
        if (Children[i] && Children[i]->OnMouseButtonUp(X, Y)) handled = true;
    }
    return handled;
}

bool FVioScrollBox::OnMouseWheel(float X, float Y, float WheelDelta) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    SetScrollOffset(ScrollOffset - WheelDelta * WheelStepPx);
    ArrangeChildren(ArrangedRect);
    return true;
}

FVioWidget* FVioScrollBox::HitTest(float X, float Y) {
    if (!CanChildrenBeHitTested() || !ArrangedRect.ContainsPoint(X, Y)) return nullptr;
    for (int32 i = Children.Num() - 1; i >= 0; --i) {
        if (Children[i]) {
            if (FVioWidget* hit = Children[i]->HitTest(X, Y)) return hit;
        }
    }
    return IsHitTestVisible() ? this : nullptr;
}

// ============================================================================
// FVioSlider
// ============================================================================
void FVioSlider::SetValue(float NewValue, bool bNotify) {
    float v = FMath::Clamp(NewValue, MinValue, MaxValue);
    if (StepSize > 0.0f) {
        v = MinValue + std::round((v - MinValue) / StepSize) * StepSize;
        v = FMath::Clamp(v, MinValue, MaxValue);
    }
    const bool changed = std::fabs(v - Value) > 1e-6f;
    Value = v;
    if (changed && bNotify && OnValueChanged) OnValueChanged(Value);
}

float FVioSlider::GetNormalizedValue() const {
    float span = MaxValue - MinValue;
    if (span <= 1e-6f) return 0.0f;
    return FMath::Clamp((Value - MinValue) / span, 0.0f, 1.0f);
}

FVector2D FVioSlider::ComputeDesiredSize() const { return SliderSize; }

void FVioSlider::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    float mid_y = (ArrangedRect.Top + ArrangedRect.Bottom) * 0.5f;
    float track_h = std::max(4.0f, ArrangedRect.GetHeight() * 0.25f);
    FVioRect track(ArrangedRect.Left, mid_y - track_h * 0.5f, ArrangedRect.Right, mid_y + track_h * 0.5f);
    EmitSolidQuad(OutQuads, track, TrackColor);

    float norm = GetNormalizedValue();
    float thumb_x = ArrangedRect.Left + ArrangedRect.GetWidth() * norm;
    EmitSolidQuad(OutQuads, FVioRect(track.Left, track.Top, thumb_x, track.Bottom), FillColor);

    float thumb_r = std::max(6.0f, ArrangedRect.GetHeight() * 0.35f);
    EmitSolidQuad(OutQuads, FVioRect(thumb_x - thumb_r, mid_y - thumb_r, thumb_x + thumb_r, mid_y + thumb_r),
                  ThumbColor);
}

bool FVioSlider::OnMouseMove(float X, float) {
    if (!bIsDragging || !IsHitTestVisible()) return false;
    float w = std::max(1.0f, ArrangedRect.GetWidth());
    float norm = FMath::Clamp((X - ArrangedRect.Left) / w, 0.0f, 1.0f);
    SetValue(MinValue + norm * (MaxValue - MinValue), true);
    return true;
}

bool FVioSlider::OnMouseButtonDown(float X, float Y) {
    if (!IsHitTestVisible() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    bIsDragging = true;
    OnMouseMove(X, Y);
    return true;
}

bool FVioSlider::OnMouseButtonUp(float, float) {
    bool was = bIsDragging;
    bIsDragging = false;
    return was;
}

bool FVioSlider::OnKeyDown(int32 KeyCode) {
    float step = (StepSize > 0.0f) ? StepSize : (MaxValue - MinValue) * 0.05f;
    if (KeyCode == 37) { SetValue(Value - step, true); return true; } // Left
    if (KeyCode == 39) { SetValue(Value + step, true); return true; } // Right
    return false;
}

// ============================================================================
// FVioCheckBox
// ============================================================================
void FVioCheckBox::SetChecked(bool bNewChecked, bool bNotify) {
    bool changed = (bIsChecked != bNewChecked);
    bIsChecked = bNewChecked;
    if (changed && bNotify && OnCheckStateChanged) OnCheckStateChanged(bIsChecked);
}

void FVioCheckBox::Toggle() {
    SetChecked(!bIsChecked, true);
}

FVector2D FVioCheckBox::ComputeDesiredSize() const {
    float text_w = Label.IsEmpty()
        ? 0.0f
        : (8.0f + ooovio::FVioFontAtlas::GetDefault().MeasureTextWidth(Label.Std(), kVioUiGlyphHeight * FontScale));
    return FVector2D(static_cast<double>(BoxSize + text_w),
                     static_cast<double>(std::max(BoxSize, kVioUiGlyphHeight * FontScale)));
}

void FVioCheckBox::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    FVioRect box(ArrangedRect.Left, ArrangedRect.Top, ArrangedRect.Left + BoxSize, ArrangedRect.Top + BoxSize);
    EmitSolidQuad(OutQuads, box, BoxColor);
    if (bIsChecked) {
        EmitSolidQuad(OutQuads, box.InsetBy(FMargin(4.0f)), CheckColor);
    }
    if (!Label.IsEmpty()) {
        EmitTextQuads(OutQuads, Label, box.Right + 8.0f, ArrangedRect.Top + 2.0f, FontScale, LabelColor);
    }
}

bool FVioCheckBox::OnMouseButtonDown(float X, float Y) {
    if (!IsHitTestVisible() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    Toggle();
    return true;
}

// ============================================================================
// FVioEditableTextBox
// ============================================================================
void FVioEditableTextBox::SetText(const FString& InText) {
    Text = InText;
    CaretIndex = FMath::Clamp(CaretIndex, 0, Text.Len());
}

FVector2D FVioEditableTextBox::ComputeDesiredSize() const { return BoxSize; }

void FVioEditableTextBox::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    EmitSolidQuad(OutQuads, ArrangedRect, BackgroundColor);
    if (bIsFocused) {
        const float t = 2.0f;
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Left, ArrangedRect.Top, ArrangedRect.Right, ArrangedRect.Top + t), FocusedBorderColor);
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Left, ArrangedRect.Bottom - t, ArrangedRect.Right, ArrangedRect.Bottom), FocusedBorderColor);
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Left, ArrangedRect.Top, ArrangedRect.Left + t, ArrangedRect.Bottom), FocusedBorderColor);
        EmitSolidQuad(OutQuads, FVioRect(ArrangedRect.Right - t, ArrangedRect.Top, ArrangedRect.Right, ArrangedRect.Bottom), FocusedBorderColor);
    }
    const float tx = ArrangedRect.Left + 6.0f;
    const float ty = ArrangedRect.Top + (ArrangedRect.GetHeight() - kVioUiGlyphHeight * FontScale) * 0.5f;
    if (Text.IsEmpty() && !HintText.IsEmpty()) {
        EmitTextQuads(OutQuads, HintText, tx, ty, FontScale, HintColor);
    } else if (!Text.IsEmpty()) {
        EmitTextQuads(OutQuads, Text, tx, ty, FontScale, TextColor);
    }
    if (bIsFocused) {
        std::string prefix = Text.Std().substr(0, static_cast<size_t>(FMath::Clamp(CaretIndex, 0, Text.Len())));
        float caret_x = tx + ooovio::FVioFontAtlas::GetDefault().MeasureTextWidth(prefix, kVioUiGlyphHeight * FontScale);
        EmitSolidQuad(OutQuads, FVioRect(caret_x, ty, caret_x + 2.0f, ty + kVioUiGlyphHeight * FontScale), TextColor);
    }
}

bool FVioEditableTextBox::OnMouseButtonDown(float X, float Y) {
    if (!IsHitTestVisible()) return false;
    bool inside = ArrangedRect.ContainsPoint(X, Y);
    bIsFocused = inside;
    if (inside) CaretIndex = Text.Len();
    return inside;
}

bool FVioEditableTextBox::OnKeyChar(char Ch) {
    if (!bIsFocused) return false;
    if (Ch < 32 || Ch > 126) return false;
    std::string s = Text.Std();
    int32 pos = FMath::Clamp(CaretIndex, 0, static_cast<int32>(s.size()));
    s.insert(static_cast<size_t>(pos), 1, Ch);
    Text = FString(s);
    CaretIndex = pos + 1;
    if (OnTextChanged) OnTextChanged(Text);
    return true;
}

bool FVioEditableTextBox::OnKeyDown(int32 KeyCode) {
    if (!bIsFocused) return false;
    if (KeyCode == 8) { // Backspace
        std::string s = Text.Std();
        if (CaretIndex > 0 && CaretIndex <= static_cast<int32>(s.size())) {
            s.erase(static_cast<size_t>(CaretIndex - 1), 1);
            Text = FString(s);
            --CaretIndex;
            if (OnTextChanged) OnTextChanged(Text);
        }
        return true;
    }
    if (KeyCode == 13) { // Enter
        if (OnTextCommitted) OnTextCommitted(Text);
        return true;
    }
    if (KeyCode == 37) { CaretIndex = std::max(0, CaretIndex - 1); return true; }
    if (KeyCode == 39) { CaretIndex = std::min(Text.Len(), CaretIndex + 1); return true; }
    return false;
}

// ============================================================================
// FVioRichTextBlock
// ============================================================================
std::vector<FVioRichTextSpan> FVioRichTextBlock::ParseSpans() const {
    std::vector<FVioRichTextSpan> spans;
    const std::string& src = MarkupText.Std();
    FLinearColor cur_col = DefaultColor;
    float cur_scale = BaseFontScale;
    std::vector<FLinearColor> col_stack;
    std::vector<float> scale_stack;

    size_t i = 0;
    std::string accum;
    auto flush = [&]() {
        if (!accum.empty()) {
            spans.push_back({FString(accum), cur_col, cur_scale});
            accum.clear();
        }
    };

    while (i < src.size()) {
        if (src[i] == '<') {
            size_t close = src.find('>', i + 1);
            if (close != std::string::npos) {
                std::string tag = src.substr(i + 1, close - i - 1);
                if (tag == "/") {
                    flush();
                    if (!col_stack.empty()) { cur_col = col_stack.back(); col_stack.pop_back(); }
                    if (!scale_stack.empty()) { cur_scale = scale_stack.back(); scale_stack.pop_back(); }
                    i = close + 1;
                    continue;
                }
                if (tag.rfind("color=", 0) == 0) {
                    FLinearColor parsed;
                    if (ParseHexColor(tag.substr(6), parsed)) {
                        flush();
                        col_stack.push_back(cur_col);
                        scale_stack.push_back(cur_scale);
                        cur_col = parsed;
                        i = close + 1;
                        continue;
                    }
                }
                if (tag.rfind("scale=", 0) == 0) {
                    float sc = std::strtof(tag.substr(6).c_str(), nullptr);
                    if (sc > 0.05f && sc < 16.0f) {
                        flush();
                        col_stack.push_back(cur_col);
                        scale_stack.push_back(cur_scale);
                        cur_scale = BaseFontScale * sc;
                        i = close + 1;
                        continue;
                    }
                }
            }
        }
        accum.push_back(src[i++]);
    }
    flush();
    return spans;
}

FVector2D FVioRichTextBlock::ComputeDesiredSize() const {
    const auto spans = ParseSpans();
    const auto& atlas = ooovio::FVioFontAtlas::GetDefault();
    float w = 0.0f;
    float max_h = kVioUiGlyphHeight * BaseFontScale;
    for (const auto& sp : spans) {
        float h = kVioUiGlyphHeight * sp.Scale;
        w += atlas.MeasureTextWidth(sp.Text.Std(), h);
        max_h = std::max(max_h, h);
    }
    return FVector2D(static_cast<double>(w), static_cast<double>(max_h));
}

void FVioRichTextBlock::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    const auto spans = ParseSpans();
    const auto& atlas = ooovio::FVioFontAtlas::GetDefault();
    float cx = ArrangedRect.Left;
    for (const auto& sp : spans) {
        EmitTextQuads(OutQuads, sp.Text, cx, ArrangedRect.Top, sp.Scale, sp.Color);
        cx += atlas.MeasureTextWidth(sp.Text.Std(), kVioUiGlyphHeight * sp.Scale);
    }
}

// ============================================================================
// FVioListView
// ============================================================================
void FVioListView::SetItems(std::vector<ooovio::Uuid7> InItemIds) {
    ItemIds = std::move(InItemIds);
    if (SelectedIndex >= static_cast<int32>(ItemIds.size())) SelectedIndex = -1;
}

void FVioListView::SetScrollOffset(float Offset) {
    float max_off = std::max(0.0f, static_cast<float>(ItemIds.size()) * ItemHeightPx - ArrangedRect.GetHeight());
    ScrollOffset = FMath::Clamp(Offset, 0.0f, max_off);
}

void FVioListView::SelectIndex(int32 Index) {
    if (Index < 0 || Index >= static_cast<int32>(ItemIds.size())) return;
    SelectedIndex = Index;
    if (OnSelectionChanged) OnSelectionChanged(ItemIds[static_cast<size_t>(Index)], Index);
}

int32 FVioListView::GetVisibleRowCount() const {
    return static_cast<int32>(VisibleRows_.size());
}

FVector2D FVioListView::ComputeDesiredSize() const { return ViewSize; }

void FVioListView::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = AllottedGeometry;
    VisibleRows_.clear();
    if (IsCollapsed() || ItemIds.empty() || ItemHeightPx <= 1.0f) return;

    float max_off = std::max(0.0f, static_cast<float>(ItemIds.size()) * ItemHeightPx - AllottedGeometry.GetHeight());
    ScrollOffset = FMath::Clamp(ScrollOffset, 0.0f, max_off);

    int32 first_idx = std::max(0, static_cast<int32>(std::floor(ScrollOffset / ItemHeightPx)));
    int32 max_vis = static_cast<int32>(std::ceil(AllottedGeometry.GetHeight() / ItemHeightPx)) + 1;
    int32 last_idx = std::min(static_cast<int32>(ItemIds.size()), first_idx + max_vis);

    for (int32 i = first_idx; i < last_idx; ++i) {
        std::shared_ptr<FVioWidget> row = OnGenerateRow ? OnGenerateRow(ItemIds[static_cast<size_t>(i)], i) : nullptr;
        if (!row) continue;
        float top = AllottedGeometry.Top + static_cast<float>(i) * ItemHeightPx - ScrollOffset;
        row->ArrangeChildren(FVioRect(AllottedGeometry.Left, top, AllottedGeometry.Right, top + ItemHeightPx));
        VisibleRows_.emplace_back(i, std::move(row));
    }
}

void FVioListView::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    EmitSolidQuad(OutQuads, ArrangedRect, BackgroundColor);
    for (const auto& [idx, row] : VisibleRows_) {
        if (!row) continue;
        if (idx == SelectedIndex) {
            EmitSolidQuad(OutQuads, row->GetArrangedRect(), SelectedColor);
        }
        row->EmitQuads(OutQuads);
    }
}

bool FVioListView::OnMouseButtonDown(float X, float Y) {
    if (!IsHitTestVisible() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    float local_y = (Y - ArrangedRect.Top) + ScrollOffset;
    int32 idx = static_cast<int32>(std::floor(local_y / std::max(1.0f, ItemHeightPx)));
    if (idx >= 0 && idx < static_cast<int32>(ItemIds.size())) {
        SelectIndex(idx);
        return true;
    }
    return false;
}

bool FVioListView::OnMouseWheel(float X, float Y, float WheelDelta) {
    if (!IsHitTestVisible() || !ArrangedRect.ContainsPoint(X, Y)) return false;
    SetScrollOffset(ScrollOffset - WheelDelta * ItemHeightPx);
    ArrangeChildren(ArrangedRect);
    return true;
}

// ============================================================================
// FVioNineSliceBox
// ============================================================================
FVector2D FVioNineSliceBox::ComputeDesiredSize() const {
    FVector2D inner = (Content && !Content->IsCollapsed()) ? Content->GetDesiredSize() : FVector2D::ZeroVector;
    return FVector2D(std::max(MinSize.X, inner.X + static_cast<double>(BorderMargin.GetTotalSpaceAlongX())),
                     std::max(MinSize.Y, inner.Y + static_cast<double>(BorderMargin.GetTotalSpaceAlongY())));
}

void FVioNineSliceBox::ArrangeChildren(const FVioRect& AllottedGeometry) {
    ArrangedRect = AllottedGeometry;
    if (IsCollapsed() || !Content || Content->IsCollapsed()) return;
    Content->ArrangeChildren(AllottedGeometry.InsetBy(BorderMargin));
}

void FVioNineSliceBox::EmitQuads(std::vector<ooovio::GpuHudQuad>& OutQuads) const {
    if (!IsRendered()) return;
    const float x0 = ArrangedRect.Left;
    const float x1 = std::min(ArrangedRect.Right, ArrangedRect.Left + BorderMargin.Left);
    const float x2 = std::max(x1, ArrangedRect.Right - BorderMargin.Right);
    const float x3 = ArrangedRect.Right;
    const float y0 = ArrangedRect.Top;
    const float y1 = std::min(ArrangedRect.Bottom, ArrangedRect.Top + BorderMargin.Top);
    const float y2 = std::max(y1, ArrangedRect.Bottom - BorderMargin.Bottom);
    const float y3 = ArrangedRect.Bottom;

    // 4 corners + 4 edges + 1 center = 9 slices
    EmitSolidQuad(OutQuads, FVioRect(x0, y0, x1, y1), CornerColor);
    EmitSolidQuad(OutQuads, FVioRect(x1, y0, x2, y1), TintColor);
    EmitSolidQuad(OutQuads, FVioRect(x2, y0, x3, y1), CornerColor);
    EmitSolidQuad(OutQuads, FVioRect(x0, y1, x1, y2), TintColor);
    EmitSolidQuad(OutQuads, FVioRect(x1, y1, x2, y2), TintColor);
    EmitSolidQuad(OutQuads, FVioRect(x2, y1, x3, y2), TintColor);
    EmitSolidQuad(OutQuads, FVioRect(x0, y2, x1, y3), CornerColor);
    EmitSolidQuad(OutQuads, FVioRect(x1, y2, x2, y3), TintColor);
    EmitSolidQuad(OutQuads, FVioRect(x2, y2, x3, y3), CornerColor);
    if (Content && Content->IsRendered()) Content->EmitQuads(OutQuads);
}

// ============================================================================
// FVioFocusManager
// ============================================================================
void FVioFocusManager::RegisterWidget(FVioWidget* Widget) {
    if (!Widget || !Widget->IsFocusable()) return;
    for (FVioWidget* w : Focusables_) {
        if (w && w->GetWidgetId() == Widget->GetWidgetId()) return;
    }
    Focusables_.push_back(Widget);
    if (!FocusedId_.IsValid()) {
        SetFocus(Widget->GetWidgetId());
    }
}

void FVioFocusManager::UnregisterWidget(const ooovio::Uuid7& WidgetId) {
    for (auto it = Focusables_.begin(); it != Focusables_.end(); ++it) {
        if (*it && (*it)->GetWidgetId() == WidgetId) {
            (*it)->SetFocused(false);
            Focusables_.erase(it);
            break;
        }
    }
    if (FocusedId_ == WidgetId) {
        FocusedId_ = ooovio::Uuid7::Nil();
        if (!Focusables_.empty()) SetFocus(Focusables_.front()->GetWidgetId());
    }
}

void FVioFocusManager::Clear() {
    for (FVioWidget* w : Focusables_) {
        if (w) w->SetFocused(false);
    }
    Focusables_.clear();
    FocusedId_ = ooovio::Uuid7::Nil();
}

bool FVioFocusManager::SetFocus(const ooovio::Uuid7& WidgetId) {
    FVioWidget* target = nullptr;
    for (FVioWidget* w : Focusables_) {
        if (!w) continue;
        if (w->GetWidgetId() == WidgetId && w->IsFocusable() && !w->IsCollapsed()) {
            target = w;
        }
    }
    if (!target) return false;
    for (FVioWidget* w : Focusables_) {
        if (w) w->SetFocused(w == target);
    }
    FocusedId_ = WidgetId;
    return true;
}

FVioWidget* FVioFocusManager::GetFocusedWidget() const {
    for (FVioWidget* w : Focusables_) {
        if (w && w->GetWidgetId() == FocusedId_) return w;
    }
    return nullptr;
}

bool FVioFocusManager::Navigate(EVioFocusDirection Dir) {
    if (Focusables_.empty()) return false;
    int cur_idx = -1;
    for (int i = 0; i < static_cast<int>(Focusables_.size()); ++i) {
        if (Focusables_[static_cast<size_t>(i)] && Focusables_[static_cast<size_t>(i)]->GetWidgetId() == FocusedId_) {
            cur_idx = i;
            break;
        }
    }
    if (cur_idx < 0) {
        return SetFocus(Focusables_.front()->GetWidgetId());
    }
    if (Dir == EVioFocusDirection::Next) {
        int next = (cur_idx + 1) % static_cast<int>(Focusables_.size());
        return SetFocus(Focusables_[static_cast<size_t>(next)]->GetWidgetId());
    }
    if (Dir == EVioFocusDirection::Previous) {
        int prev = (cur_idx - 1 + static_cast<int>(Focusables_.size())) % static_cast<int>(Focusables_.size());
        return SetFocus(Focusables_[static_cast<size_t>(prev)]->GetWidgetId());
    }

    // Directional spatial focus traversal using widget center rects
    const FVector2D cur_c = Focusables_[static_cast<size_t>(cur_idx)]->GetArrangedRect().GetCenter();
    FVector2D desired_dir(0.0, 0.0);
    if (Dir == EVioFocusDirection::Up) desired_dir = FVector2D(0.0, -1.0);
    else if (Dir == EVioFocusDirection::Down) desired_dir = FVector2D(0.0, 1.0);
    else if (Dir == EVioFocusDirection::Left) desired_dir = FVector2D(-1.0, 0.0);
    else if (Dir == EVioFocusDirection::Right) desired_dir = FVector2D(1.0, 0.0);

    FVioWidget* best = nullptr;
    double best_score = std::numeric_limits<double>::max();
    for (FVioWidget* cand : Focusables_) {
        if (!cand || cand->GetWidgetId() == FocusedId_ || !cand->IsFocusable() || cand->IsCollapsed()) continue;
        FVector2D delta = cand->GetArrangedRect().GetCenter() - cur_c;
        double along = delta.X * desired_dir.X + delta.Y * desired_dir.Y;
        if (along <= 1.0) continue;
        double perp = std::fabs(delta.X * desired_dir.Y - delta.Y * desired_dir.X);
        double score = along + perp * 2.5;
        if (score < best_score) {
            best_score = score;
            best = cand;
        }
    }
    return best ? SetFocus(best->GetWidgetId()) : false;
}

bool FVioFocusManager::ActivateFocused() {
    FVioWidget* w = GetFocusedWidget();
    return w ? w->OnActivateFocused() : false;
}

// ============================================================================
// UUserWidget & Viewport Registry
// ============================================================================
UUserWidget::~UUserWidget() {
    RemoveFromParent();
}

ooovio::Uuid7 UUserWidget::BindProgressBar(const std::string& WidgetName, std::function<float()> EvalPercent) {
    FVioWidgetBinding b;
    b.BindingId = ooovio::Uuid7::New();
    b.Kind = FVioWidgetBinding::EKind::ProgressBarPercent;
    b.TargetWidgetName = WidgetName;
    b.EvalFloat = std::move(EvalPercent);
    ReactiveBindings.push_back(std::move(b));
    return ReactiveBindings.back().BindingId;
}

ooovio::Uuid7 UUserWidget::BindTextBlock(const std::string& WidgetName, std::function<FString()> EvalText) {
    FVioWidgetBinding b;
    b.BindingId = ooovio::Uuid7::New();
    b.Kind = FVioWidgetBinding::EKind::TextBlockText;
    b.TargetWidgetName = WidgetName;
    b.EvalText = std::move(EvalText);
    ReactiveBindings.push_back(std::move(b));
    return ReactiveBindings.back().BindingId;
}

ooovio::Uuid7 UUserWidget::BindVisibility(const std::string& WidgetName, std::function<EWidgetVisibility()> EvalVis) {
    FVioWidgetBinding b;
    b.BindingId = ooovio::Uuid7::New();
    b.Kind = FVioWidgetBinding::EKind::Visibility;
    b.TargetWidgetName = WidgetName;
    b.EvalVisibility = std::move(EvalVis);
    ReactiveBindings.push_back(std::move(b));
    return ReactiveBindings.back().BindingId;
}

bool UUserWidget::UnbindWidgetBinding(const ooovio::Uuid7& BindingId) {
    for (auto it = ReactiveBindings.begin(); it != ReactiveBindings.end(); ++it) {
        if (it->BindingId == BindingId) {
            ReactiveBindings.erase(it);
            return true;
        }
    }
    return false;
}

void UUserWidget::EvaluateBindings() {
    AutoBindGameplayAttributes();
    for (const auto& b : ReactiveBindings) {
        auto w = FindWidgetByName(b.TargetWidgetName);
        if (!w) continue;
        switch (b.Kind) {
            case FVioWidgetBinding::EKind::ProgressBarPercent:
                if (b.EvalFloat) {
                    if (auto pb = std::dynamic_pointer_cast<FVioProgressBar>(w)) {
                        pb->SetPercent(b.EvalFloat());
                    }
                }
                break;
            case FVioWidgetBinding::EKind::TextBlockText:
                if (b.EvalText) {
                    if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) {
                        tb->SetText(b.EvalText());
                    }
                }
                break;
            case FVioWidgetBinding::EKind::Visibility:
                if (b.EvalVisibility) {
                    w->SetVisibility(b.EvalVisibility());
                }
                break;
        }
    }

    // Evaluate Blueprint VM property delegate bindings (GetPercent_*, GetText_*, GetVisibility_*)
    if (BlueprintAsset && !BlueprintDelegateBindings.empty()) {
        for (const auto& db : BlueprintDelegateBindings) {
            auto w = FindWidgetById(db.TargetWidgetId);
            if (!w) continue;
            auto fit = BlueprintAsset->functions.find(db.FunctionName);
            if (fit == BlueprintAsset->functions.end()) continue;
            ooovio::FVioScriptValue res;
            if (!fit->second.ExecuteOnVM(this, &res)) continue;
            if (db.PropertyName == "Percent") {
                if (auto pb = std::dynamic_pointer_cast<FVioProgressBar>(w)) {
                    pb->SetPercent(static_cast<float>(res.AsDouble()));
                } else if (auto im = std::dynamic_pointer_cast<FVioImage>(w)) {
                    im->MaterialFillPercent = std::clamp(static_cast<float>(res.AsDouble()), 0.0f, 1.0f);
                }
            } else if (db.PropertyName == "Text") {
                if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) {
                    tb->SetText(res.AsString());
                }
            } else if (db.PropertyName == "Visibility") {
                int64_t vi = res.AsInt();
                if (vi >= 0 && vi <= 4) {
                    w->SetVisibility(static_cast<EWidgetVisibility>(vi));
                }
            } else if (db.PropertyName == "Opacity") {
                w->RenderOpacity = std::clamp(static_cast<float>(res.AsDouble()), 0.0f, 1.0f);
            }
        }
    }
}

float FVioWidgetAnimTrack::Evaluate(float TimeSec) const {
    if (Keys.empty()) return 0.0f;
    if (TimeSec <= Keys.front().Time) return Keys.front().Value;
    if (TimeSec >= Keys.back().Time) return Keys.back().Value;
    for (size_t i = 0; i + 1 < Keys.size(); ++i) {
        const auto& a = Keys[i];
        const auto& b = Keys[i + 1];
        if (TimeSec >= a.Time && TimeSec <= b.Time) {
            const float span = std::max(1e-6f, b.Time - a.Time);
            float t = std::clamp((TimeSec - a.Time) / span, 0.0f, 1.0f);
            if (a.bEaseInOut || b.bEaseInOut) {
                t = t * t * (3.0f - 2.0f * t);
            }
            return a.Value + (b.Value - a.Value) * t;
        }
    }
    return Keys.back().Value;
}

ooovio::Uuid7 UUserWidget::BindBlueprintDelegate(const ooovio::Uuid7& TargetWidgetId,
                                                 const std::string& PropertyName,
                                                 const std::string& FunctionName) {
    FVioBlueprintWidgetDelegateBinding b;
    b.BindingId = ooovio::Uuid7::New();
    b.TargetWidgetId = TargetWidgetId;
    b.PropertyName = PropertyName;
    b.FunctionName = FunctionName;
    BlueprintDelegateBindings.push_back(std::move(b));
    return BlueprintDelegateBindings.back().BindingId;
}

void UUserWidget::RegisterBlueprintDelegateBindings() {
    if (bBlueprintDelegatesRegistered || !BlueprintAsset) return;
    bBlueprintDelegatesRegistered = true;
    for (const auto& [fname, prog] : BlueprintAsset->functions) {
        (void)prog;
        std::string prop;
        if (fname.rfind("GetPercent", 0) == 0) prop = "Percent";
        else if (fname.rfind("GetText", 0) == 0) prop = "Text";
        else if (fname.rfind("GetVisibility", 0) == 0) prop = "Visibility";
        else if (fname.rfind("GetOpacity", 0) == 0) prop = "Opacity";
        if (prop.empty()) continue;

        ooovio::Uuid7 best_id = ooovio::Uuid7::Nil();
        for (const auto& [wname, wid] : WidgetNameToId) {
            auto w = FindWidgetById(wid);
            if (!w) continue;
            if (fname.find(wname) != std::string::npos) {
                best_id = wid;
                break;
            }
            if (best_id.IsNil()) {
                if (prop == "Percent" && std::dynamic_pointer_cast<FVioProgressBar>(w)) best_id = wid;
                else if (prop == "Text" && std::dynamic_pointer_cast<FVioTextBlock>(w)) best_id = wid;
            }
        }
        if (best_id.IsValid()) {
            BindBlueprintDelegate(best_id, prop, fname);
        }
    }
}

ooovio::Uuid7 UUserWidget::PlayAnimation(std::shared_ptr<FVioWidgetAnimation> Animation,
                                         float StartAtTime,
                                         int32 NumLoopsToPlay,
                                         float PlaybackSpeed) {
    if (!Animation) return ooovio::Uuid7::Nil();
    FVioUMGSequencePlayer player;
    player.PlayerId = ooovio::Uuid7::New();
    player.Animation = std::move(Animation);
    player.CurrentTime = std::max(0.0f, StartAtTime);
    player.NumLoopsToPlay = NumLoopsToPlay;
    player.PlaybackSpeed = PlaybackSpeed;
    player.bPlaying = true;
    ActiveAnimations.push_back(std::move(player));
    return ActiveAnimations.back().PlayerId;
}

void UUserWidget::StopAnimation(const ooovio::Uuid7& PlayerId) {
    for (auto it = ActiveAnimations.begin(); it != ActiveAnimations.end(); ++it) {
        if (it->PlayerId == PlayerId) {
            ActiveAnimations.erase(it);
            return;
        }
    }
}

void UUserWidget::TickAnimations(float DeltaSeconds) {
    if (ActiveAnimations.empty()) return;
    for (auto it = ActiveAnimations.begin(); it != ActiveAnimations.end(); ) {
        auto& pl = *it;
        if (!pl.bPlaying || !pl.Animation) {
            it = ActiveAnimations.erase(it);
            continue;
        }
        pl.CurrentTime += DeltaSeconds * pl.PlaybackSpeed;
        const float dur = std::max(1e-4f, pl.Animation->Duration);
        bool finished = false;
        if (pl.CurrentTime >= dur) {
            ++pl.LoopsCompleted;
            if (pl.NumLoopsToPlay > 0 && pl.LoopsCompleted >= pl.NumLoopsToPlay) {
                pl.CurrentTime = dur;
                finished = true;
            } else {
                pl.CurrentTime = std::fmod(pl.CurrentTime, dur);
            }
        }
        for (const auto& track : pl.Animation->Tracks) {
            std::shared_ptr<FVioWidget> w = track.TargetWidgetId.IsValid()
                ? FindWidgetById(track.TargetWidgetId)
                : FindWidgetByName(track.TargetWidgetName);
            if (!w) w = RootWidget;
            if (!w) continue;
            const float val = track.Evaluate(pl.CurrentTime);
            switch (track.Property) {
                case EVioWidgetAnimProp::Opacity: w->RenderOpacity = std::clamp(val, 0.0f, 1.0f); break;
                case EVioWidgetAnimProp::TranslationX: w->RenderTranslation.X = val; break;
                case EVioWidgetAnimProp::TranslationY: w->RenderTranslation.Y = val; break;
                case EVioWidgetAnimProp::ScaleX: w->RenderScale.X = val; break;
                case EVioWidgetAnimProp::ScaleY: w->RenderScale.Y = val; break;
                case EVioWidgetAnimProp::ColorR:
                    if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) tb->ColorAndOpacity.R = val;
                    else if (auto im = std::dynamic_pointer_cast<FVioImage>(w)) im->ColorAndOpacity.R = val;
                    break;
                case EVioWidgetAnimProp::ColorG:
                    if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) tb->ColorAndOpacity.G = val;
                    else if (auto im = std::dynamic_pointer_cast<FVioImage>(w)) im->ColorAndOpacity.G = val;
                    break;
                case EVioWidgetAnimProp::ColorB:
                    if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) tb->ColorAndOpacity.B = val;
                    else if (auto im = std::dynamic_pointer_cast<FVioImage>(w)) im->ColorAndOpacity.B = val;
                    break;
                case EVioWidgetAnimProp::ColorA:
                    if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) tb->ColorAndOpacity.A = val;
                    else if (auto im = std::dynamic_pointer_cast<FVioImage>(w)) im->ColorAndOpacity.A = val;
                    break;
            }
        }
        if (finished) {
            pl.bPlaying = false;
            it = ActiveAnimations.erase(it);
        } else {
            ++it;
        }
    }
}

namespace {
std::string LowerAsciiUi(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool TryReadNumericProp(const UObject* obj, const char* prop_name, float& out_val) {
    if (!obj || !obj->GetClass()) return false;
    if (const FProperty* p = obj->GetClass()->FindPropertyByName(FName(prop_name))) {
        if (p->Getter) {
            ooovio::FReflectedPropValue rv;
            if (p->Getter(obj, rv)) {
                if (rv.kind == ooovio::EReflectedValueKind::Float) { out_val = static_cast<float>(rv.double_val); return true; }
                if (rv.kind == ooovio::EReflectedValueKind::Double) { out_val = static_cast<float>(rv.double_val); return true; }
                if (rv.kind == ooovio::EReflectedValueKind::Int) { out_val = static_cast<float>(rv.int_val); return true; }
                if (rv.kind == ooovio::EReflectedValueKind::Map) {
                    auto bit = rv.map_val.find("Base");
                    if (bit != rv.map_val.end()) {
                        double total = (bit->second.kind == ooovio::EReflectedValueKind::Int)
                            ? static_cast<double>(bit->second.int_val) : bit->second.double_val;
                        auto mit = rv.map_val.find("Modifier");
                        if (mit != rv.map_val.end()) {
                            total += (mit->second.kind == ooovio::EReflectedValueKind::Int)
                                ? static_cast<double>(mit->second.int_val) : mit->second.double_val;
                        }
                        out_val = static_cast<float>(total);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool TryQueryGameplayAttribute(APlayerController* pc, const std::string& attr_key, float& out_val) {
    if (!pc) return false;
    APawn* pawn = pc->GetPawn();
    if (pawn) {
        // 1. Check UVioAbilitySystemComponent (GAS)
        for (UActorComponent* comp : pawn->OwnedComponents) {
            if (auto* asc = Cast<UVioAbilitySystemComponent>(comp)) {
                const FName aname(attr_key.c_str());
                if (asc->TryGetNamedAttribute(aname, out_val)) {
                    return true;
                }
            }
        }
        // 2. Check reflected properties on Pawn or its components (e.g., Health, HealthMax, Rage, RageMax)
        if (TryReadNumericProp(pawn, attr_key.c_str(), out_val)) return true;
        for (UActorComponent* comp : pawn->OwnedComponents) {
            if (!comp) continue;
            if (TryReadNumericProp(comp, attr_key.c_str(), out_val)) return true;
            // Also check reflected AttributeSet subobject if present on an ActionComponent
            if (const FProperty* aset_p = comp->GetClass()->FindPropertyByName(FName("AttributeSet"));
                aset_p && aset_p->Getter) {
                ooovio::FReflectedPropValue rv;
                if (aset_p->Getter(comp, rv) && rv.kind == ooovio::EReflectedValueKind::ObjectPtr && rv.obj_val) {
                    if (TryReadNumericProp(rv.obj_val, attr_key.c_str(), out_val)) return true;
                }
            }
        }
    }
    if (pc->PlayerState) {
        if (TryReadNumericProp(pc->PlayerState, attr_key.c_str(), out_val)) return true;
        if (LowerAsciiUi(attr_key) == "score" || LowerAsciiUi(attr_key) == "credits") {
            if (TryReadNumericProp(pc->PlayerState, "Credits", out_val)) return true;
            out_val = pc->PlayerState->Score;
            return true;
        }
    }
    return false;
}

UWorld* ResolveWidgetWorld(const UUserWidget* widget) {
    if (!widget) return nullptr;
    if (widget->OwningPlayer && ::IsValid(widget->OwningPlayer)) {
        if (UWorld* w = widget->OwningPlayer->GetWorld()) return w;
    }
    const UObject* cur = widget->OuterPrivate;
    for (int depth = 0; cur && depth < 8; ++depth) {
        if (auto* w = Cast<UWorld>(const_cast<UObject*>(cur))) return w;
        if (auto* a = Cast<AActor>(const_cast<UObject*>(cur))) {
            if (UWorld* w = a->GetWorld()) return w;
        }
        cur = cur->OuterPrivate;
    }
    return nullptr;
}

AActor* ResolveCropoutGameModeActor(UWorld* world) {
    if (!world) return nullptr;
    if (::IsValid(world->GetAuthGameMode())) return world->GetAuthGameMode();
    for (AActor* a : world->Actors) {
        if (!::IsValid(a)) continue;
        const std::string cname = a->GetClass() ? LowerAsciiUi(a->GetClass()->ClassName.Std()) : std::string();
        const std::string aname = LowerAsciiUi(a->NamePrivate.ToString().Std());
        if (aname.find("bp_gm") != std::string::npos || cname.find("bp_gm") != std::string::npos ||
            aname.find("gamemode") != std::string::npos || cname.find("gamemode") != std::string::npos) {
            return a;
        }
    }
    return nullptr;
}

bool TryReadGameModeResourceInt(AActor* gm, const std::string& key, int64_t& out_val) {
    if (!::IsValid(gm) || key.empty()) return false;
    auto& vm = ooovio::VioScriptVM::Get();
    ooovio::FVioScriptValue sv;
    if (vm.GetDynamicProperty(gm->ObjectId, key, sv)) {
        out_val = sv.AsInt();
        return true;
    }
    if (auto* rt = gm->FindComponentByClass<ooovio::UVioBlueprintRuntimeComponent>()) {
        auto vit = rt->ScriptVariables.find(key);
        if (vit != rt->ScriptVariables.end()) {
            out_val = vit->second.AsInt();
            return true;
        }
    }
    if (vm.GetDynamicProperty(gm->ObjectId, "Resources", sv) && (sv.IsMap() || sv.IsStruct())) {
        ooovio::FVioScriptValue entry;
        if (sv.MapGet(key, entry)) {
            out_val = entry.AsInt();
            return true;
        }
    }
    float fval = 0.0f;
    if (TryReadNumericProp(gm, key.c_str(), fval)) {
        out_val = static_cast<int64_t>(std::llround(fval));
        return true;
    }
    return false;
}

bool TryQueryCropoutResource(const UUserWidget* widget, const std::string& resource_key, int64_t& out_val) {
    UWorld* world = ResolveWidgetWorld(widget);
    AActor* gm = ResolveCropoutGameModeActor(world);
    if (!gm && widget) {
        // Also check if widget itself has a GameModeRef dynamic property (UUIDv7-keyed lookup)
        ooovio::FVioScriptValue gm_prop;
        if (ooovio::VioScriptVM::Get().GetDynamicProperty(widget->ObjectId, "GameMode", gm_prop) && gm_prop.IsObject()) {
            gm = Cast<AActor>(gm_prop.AsObject());
        }
    }
    if (gm) {
        if (TryReadGameModeResourceInt(gm, resource_key, out_val)) return true;
        if (resource_key == "Villagers") {
            if (TryReadGameModeResourceInt(gm, "VillagerCount", out_val)) return true;
            if (TryReadGameModeResourceInt(gm, "VillagerCurrent", out_val)) return true;
            if (TryReadGameModeResourceInt(gm, "Villager", out_val)) return true;
        }
    }
    if (resource_key == "Villagers" && world) {
        int64_t count = 0;
        for (AActor* a : world->Actors) {
            if (!::IsValid(a) || a->bHidden) continue;
            const std::string aname = LowerAsciiUi(a->NamePrivate.ToString().Std());
            const std::string cname = a->GetClass() ? LowerAsciiUi(a->GetClass()->ClassName.Std()) : std::string();
            if (aname.find("villager") != std::string::npos || cname.find("villager") != std::string::npos) {
                ++count;
            }
        }
        out_val = count;
        return true;
    }
    return false;
}

std::string InferCropoutResourceKeyForWidget(const std::string& lower_widget_name, const ooovio::Uuid7& owner_widget_id) {
    if (lower_widget_name.find("food") != std::string::npos) return "Food";
    if (lower_widget_name.find("wood") != std::string::npos) return "Wood";
    if (lower_widget_name.find("stone") != std::string::npos) return "Stone";
    if (lower_widget_name.find("villager") != std::string::npos) return "Villagers";
    if (lower_widget_name.find("resourcevalue") != std::string::npos ||
        lower_widget_name.find("txt_resource") != std::string::npos) {
        ooovio::FVioScriptValue rtype;
        if (ooovio::VioScriptVM::Get().GetDynamicProperty(owner_widget_id, "ResourceType", rtype)) {
            if (rtype.IsInt()) {
                switch (rtype.AsInt()) {
                    case 0: return "Food";
                    case 1: return "Wood";
                    case 2: return "Stone";
                    case 3: return "Villagers";
                    default: break;
                }
            }
            const std::string lr = LowerAsciiUi(rtype.AsString().Std());
            if (lr.find("food") != std::string::npos) return "Food";
            if (lr.find("wood") != std::string::npos) return "Wood";
            if (lr.find("stone") != std::string::npos) return "Stone";
            if (lr.find("villager") != std::string::npos) return "Villagers";
        }
    }
    return {};
}

struct AutoBindCacheState {
    std::mutex mutex;
    std::unordered_map<ooovio::Uuid7, size_t> last_named_count;
};

AutoBindCacheState& GetAutoBindCache() {
    static AutoBindCacheState S;
    return S;
}
} // namespace

void UUserWidget::AutoBindGameplayAttributes() {
    if (WidgetNameToId.empty()) return;
    {
        auto& cache = GetAutoBindCache();
        std::lock_guard<std::mutex> lk(cache.mutex);
        auto it = cache.last_named_count.find(ObjectId);
        if (bAutoAttributeBindingsInitialized && it != cache.last_named_count.end() &&
            it->second == WidgetNameToId.size()) {
            return;
        }
        cache.last_named_count[ObjectId] = WidgetNameToId.size();
    }
    bAutoAttributeBindingsInitialized = true;

    auto alreadyBound = [&](const std::string& wname, FVioWidgetBinding::EKind kind) -> bool {
        for (const auto& b : ReactiveBindings) {
            if (b.Kind == kind && b.TargetWidgetName == wname) return true;
        }
        return false;
    };

    TWeakObjectPtr<APlayerController> weak_pc(OwningPlayer);
    const ooovio::Uuid7 self_id = ObjectId;
    for (const auto& [wname, wid] : WidgetNameToId) {
        auto w = FindWidgetById(wid);
        if (!w) continue;
        const std::string lw = LowerAsciiUi(wname);
        if (std::dynamic_pointer_cast<FVioProgressBar>(w)) {
            if (alreadyBound(wname, FVioWidgetBinding::EKind::ProgressBarPercent)) continue;
            if (lw.find("health") != std::string::npos) {
                BindProgressBar(wname, [weak_pc]() -> float {
                    float cur = 100.0f, mx = 100.0f;
                    if (APlayerController* pc = weak_pc.Get()) {
                        if (TryQueryGameplayAttribute(pc, "Health", cur)) {
                            if (!TryQueryGameplayAttribute(pc, "HealthMax", mx) &&
                                !TryQueryGameplayAttribute(pc, "MaxHealth", mx)) {
                                mx = 100.0f;
                            }
                            return mx > 1e-4f ? std::clamp(cur / mx, 0.0f, 1.0f) : 0.0f;
                        }
                    }
                    return 1.0f;
                });
            } else if (lw.find("rage") != std::string::npos || lw.find("stamina") != std::string::npos ||
                       lw.find("mana") != std::string::npos) {
                std::string key = (lw.find("rage") != std::string::npos) ? "Rage"
                                : (lw.find("stamina") != std::string::npos ? "Stamina" : "Mana");
                std::string mkey = key + "Max";
                BindProgressBar(wname, [weak_pc, key, mkey]() -> float {
                    float cur = 0.0f, mx = 100.0f;
                    if (APlayerController* pc = weak_pc.Get()) {
                        if (TryQueryGameplayAttribute(pc, key, cur)) {
                            if (!TryQueryGameplayAttribute(pc, mkey, mx)) mx = 100.0f;
                            return mx > 1e-4f ? std::clamp(cur / mx, 0.0f, 1.0f) : 0.0f;
                        }
                    }
                    return 0.0f;
                });
            }
        } else if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) {
            if (alreadyBound(wname, FVioWidgetBinding::EKind::TextBlockText)) continue;
            if (lw.find("credit") != std::string::npos) {
                BindTextBlock(wname, [weak_pc]() -> FString {
                    float val = 0.0f;
                    if (APlayerController* pc = weak_pc.Get()) {
                        TryQueryGameplayAttribute(pc, "Credits", val);
                    }
                    return FString::Printf(TEXT("%.0f"), val);
                });
            } else {
                const std::string res_key = InferCropoutResourceKeyForWidget(lw, self_id);
                if (!res_key.empty()) {
                    // Preserve an optional "Label: " prefix if already authored on the text block
                    std::string prefix;
                    const std::string initial_txt = tb->Text.Std();
                    const size_t colon_pos = initial_txt.find(':');
                    if (colon_pos != std::string::npos) {
                        prefix = initial_txt.substr(0, colon_pos + 1u);
                        if (colon_pos + 1u < initial_txt.size() && initial_txt[colon_pos + 1u] == ' ') {
                            prefix.push_back(' ');
                        }
                    }
                    BindTextBlock(wname, [self_id, res_key, prefix]() -> FString {
                        auto* uw = Cast<UUserWidget>(ooovio::ObjectRegistry::Get().FindObjectById(self_id));
                        int64_t val = 0;
                        TryQueryCropoutResource(uw, res_key, val);
                        return FString(prefix + std::to_string(val));
                    });
                }
            }
        }
    }
}

void UUserWidget::AddToViewport(int32 InZOrder) {
    ZOrder = InZOrder;
    AutoBindGameplayAttributes();
    RegisterBlueprintDelegateBindings();
    EvaluateBindings();
    auto& reg = GetViewportRegistry();
    std::lock_guard<std::mutex> lk(reg.mutex);
    if (bIsInViewport && ViewportEntryId.IsValid()) {
        auto it = reg.entries.find(ViewportEntryId);
        if (it != reg.entries.end()) {
            it->second.z_order = InZOrder;
            return;
        }
    }
    ViewportEntryId = ooovio::Uuid7::New();
    reg.entries.emplace(ViewportEntryId, VioUiViewportEntry{ViewportEntryId, this, InZOrder, reg.next_seq++});
    bIsInViewport = true;
}

void UUserWidget::RemoveFromParent() {
    ::ooovio::UnregisterChildUserWidget(this);
    if (Slot && Slot->Parent) {
        Slot->Parent->RemoveChildObject(this);
    }
    if (!bIsInViewport) return;
    {
        auto& reg = GetViewportRegistry();
        std::lock_guard<std::mutex> lk(reg.mutex);
        if (ViewportEntryId.IsValid()) {
            reg.entries.erase(ViewportEntryId);
        }
    }
    ViewportEntryId = ooovio::Uuid7::Nil();
    bIsInViewport = false;
    NativeDestruct();
}

namespace ooovio {

namespace {
struct ChildWidgetRegistry {
    std::mutex mutex;
    std::unordered_map<Uuid7, UUserWidget*> children;
};
ChildWidgetRegistry& GetChildWidgetRegistry() {
    static ChildWidgetRegistry R;
    return R;
}

struct ActiveViewportProjState {
    std::mutex mutex;
    GpuMat4 view_proj{};
    int width = 1280;
    int height = 720;
    bool valid = false;
};
ActiveViewportProjState& GetViewportProjState() {
    static ActiveViewportProjState S;
    return S;
}
} // namespace

void RegisterChildUserWidget(UUserWidget* widget) {
    if (!widget) return;
    widget->AutoBindGameplayAttributes();
    widget->RegisterBlueprintDelegateBindings();
    auto& reg = GetChildWidgetRegistry();
    std::lock_guard<std::mutex> lk(reg.mutex);
    reg.children[widget->ObjectId] = widget;
}

void UnregisterChildUserWidget(UUserWidget* widget) {
    if (!widget) return;
    auto& reg = GetChildWidgetRegistry();
    std::lock_guard<std::mutex> lk(reg.mutex);
    reg.children.erase(widget->ObjectId);
}

void SetActiveViewportProjection(const GpuMat4& view_proj, int width, int height) {
    auto& st = GetViewportProjState();
    std::lock_guard<std::mutex> lk(st.mutex);
    st.view_proj = view_proj;
    st.width = std::max(1, width);
    st.height = std::max(1, height);
    st.valid = true;
}

bool ProjectWorldPointToViewport(const APlayerController* pc,
                                 const FVector& world_pos,
                                 FVector2D& out_screen) {
    GpuMat4 vp{};
    int w = 1280, h = 720;
    bool has_vp = false;
    {
        auto& st = GetViewportProjState();
        std::lock_guard<std::mutex> lk(st.mutex);
        if (st.valid) {
            vp = st.view_proj;
            w = st.width;
            h = st.height;
            has_vp = true;
        }
    }
    if (has_vp) {
        const double x = world_pos.X, y = world_pos.Y, z = world_pos.Z;
        const double cx = vp.m[0] * x + vp.m[4] * y + vp.m[8] * z + vp.m[12];
        const double cy = vp.m[1] * x + vp.m[5] * y + vp.m[9] * z + vp.m[13];
        const double cz = vp.m[2] * x + vp.m[6] * y + vp.m[10] * z + vp.m[14];
        const double cw = vp.m[3] * x + vp.m[7] * y + vp.m[11] * z + vp.m[15];
        if (cw <= 1e-4) {
            out_screen = FVector2D(-1000.0, -1000.0);
            return false;
        }
        const double inv_w = 1.0 / cw;
        const double ndc_x = cx * inv_w;
        const double ndc_y = cy * inv_w;
        const double ndc_z = cz * inv_w;
        const double sx = (ndc_x * 0.5 + 0.5) * static_cast<double>(w);
        const double sy = (0.5 - ndc_y * 0.5) * static_cast<double>(h);
        out_screen = FVector2D(sx, sy);
        return ndc_z >= 0.0 && ndc_z <= 1.0 &&
               sx >= 0.0 && sx <= static_cast<double>(w) &&
               sy >= 0.0 && sy <= static_cast<double>(h);
    }

    // Fallback projection from PlayerController ViewTarget when no renderer frame has run yet
    if (pc) {
        int32 vx = 1280, vy = 720;
        pc->GetViewportSize(vx, vy);
        w = std::max(1, vx);
        h = std::max(1, vy);
        const AActor* vt = pc->GetViewTarget();
        if (!vt) vt = pc;
        const FVector origin = vt->GetActorLocation();
        const FQuat q = vt->GetActorRotation().Quaternion();
        const FVector fwd = q.RotateVector(FVector::ForwardVector);
        const FVector right = q.RotateVector(FVector::RightVector);
        const FVector up = q.RotateVector(FVector::UpVector);
        const FVector d = world_pos - origin;
        const double depth = FVector::DotProduct(d, fwd);
        if (depth <= 1e-4) {
            out_screen = FVector2D(-1000.0, -1000.0);
            return false;
        }
        const double aspect = static_cast<double>(w) / static_cast<double>(h);
        const double tan_h = std::tan(45.0 * (PI / 180.0));
        const double tan_v = tan_h / aspect;
        const double ndc_x = FVector::DotProduct(d, right) / (depth * tan_h);
        const double ndc_y = FVector::DotProduct(d, up) / (depth * tan_v);
        const double sx = (ndc_x * 0.5 + 0.5) * static_cast<double>(w);
        const double sy = (0.5 - ndc_y * 0.5) * static_cast<double>(h);
        out_screen = FVector2D(sx, sy);
        return sx >= 0.0 && sx <= static_cast<double>(w) && sy >= 0.0 && sy <= static_cast<double>(h);
    }
    out_screen = FVector2D(static_cast<double>(w) * 0.5, static_cast<double>(h) * 0.5);
    return true;
}

static std::vector<VioUiViewportEntry> SnapshotSortedViewportEntries() {
    auto& reg = GetViewportRegistry();
    std::lock_guard<std::mutex> lk(reg.mutex);
    std::vector<VioUiViewportEntry> list;
    list.reserve(reg.entries.size());
    for (const auto& [id, e] : reg.entries) {
        if (e.widget && IsValid(e.widget)) {
            list.push_back(e);
        }
    }
    std::sort(list.begin(), list.end(), [](const VioUiViewportEntry& a, const VioUiViewportEntry& b) {
        if (a.z_order != b.z_order) return a.z_order < b.z_order;
        return a.insertion_seq < b.insertion_seq;
    });
    return list;
}

void TickUIWidgets(float delta_seconds) {
    int vw = 1280, vh = 720;
    {
        auto& st = GetViewportProjState();
        std::lock_guard<std::mutex> lk(st.mutex);
        vw = st.width;
        vh = st.height;
    }
    const FGeometry geom(FVector2D(static_cast<double>(vw), static_cast<double>(vh)), FVector2D::ZeroVector, 1.0f);

    auto list = SnapshotSortedViewportEntries();
    for (const auto& e : list) {
        if (e.widget && e.widget->IsInViewport()) {
            e.widget->EvaluateBindings();
            e.widget->TickAnimations(delta_seconds);
            e.widget->NativeTick(geom, delta_seconds);
        }
    }

    // Also tick nested child UUserWidgets mounted inside UPanelWidget slots (e.g., URogueWorldUserWidget)
    std::vector<UUserWidget*> child_list;
    {
        auto& creg = GetChildWidgetRegistry();
        std::lock_guard<std::mutex> lk(creg.mutex);
        child_list.reserve(creg.children.size());
        for (const auto& [cid, cw] : creg.children) {
            if (cw && IsValid(cw) && !cw->IsInViewport()) {
                child_list.push_back(cw);
            }
        }
    }
    for (UUserWidget* cw : child_list) {
        if (cw && IsValid(cw)) {
            cw->EvaluateBindings();
            cw->TickAnimations(delta_seconds);
            cw->NativeTick(geom, delta_seconds);
        }
    }
}

std::vector<FViewportWidgetSummary> GetUIViewportWidgetsSummary() {
    std::vector<FViewportWidgetSummary> out;
    auto list = SnapshotSortedViewportEntries();
    for (const auto& e : list) {
        if (!e.widget) continue;
        FViewportWidgetSummary s{};
        s.widget_id = e.widget->ObjectId;
        s.class_name = e.widget->GetClass() ? e.widget->GetClass()->ClassName.Std() : "UUserWidget";
        s.z_order = e.z_order;
        s.named_widget_count = e.widget->WidgetNameToId.size();
        for (const auto& [name, wid] : e.widget->WidgetNameToId) {
            auto w = e.widget->FindWidgetById(wid);
            if (!w) continue;
            if (auto pb = std::dynamic_pointer_cast<FVioProgressBar>(w)) {
                s.progress_bars.emplace_back(name, pb->Percent);
            } else if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(w)) {
                s.text_blocks.emplace_back(name, tb->Text.Std());
            }
        }
        out.push_back(std::move(s));
    }
    return out;
}

void ClearUIViewport() {
    std::vector<UUserWidget*> to_clear;
    {
        auto& reg = GetViewportRegistry();
        std::lock_guard<std::mutex> lk(reg.mutex);
        for (const auto& [id, e] : reg.entries) {
            if (e.widget) to_clear.push_back(e.widget);
        }
        reg.entries.clear();
    }
    {
        auto& creg = GetChildWidgetRegistry();
        std::lock_guard<std::mutex> lk(creg.mutex);
        creg.children.clear();
    }
    {
        auto& st = GetViewportProjState();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.valid = false;
        st.width = 1280;
        st.height = 720;
    }
    {
        auto& cache = GetAutoBindCache();
        std::lock_guard<std::mutex> lk(cache.mutex);
        cache.last_named_count.clear();
    }
    for (UUserWidget* w : to_clear) {
        w->ViewportEntryId = Uuid7::Nil();
        w->bIsInViewport = false;
    }
}

static void UploadWidgetTreeTextures(FVioWidget* w, const std::function<Uuid7(UTexture2D*)>& upload_fn) {
    if (!w || !upload_fn) return;
    if (auto* img = dynamic_cast<FVioImage*>(w)) {
        if (img->TextureAsset) {
            Uuid7 gpu_id = upload_fn(img->TextureAsset);
            if (gpu_id.IsValid()) img->TextureId = gpu_id;
        }
        return;
    }
    if (auto* cp = dynamic_cast<FVioCanvasPanel*>(w)) {
        for (auto& s : cp->Slots) UploadWidgetTreeTextures(s.Widget.get(), upload_fn);
    } else if (auto* vb = dynamic_cast<FVioVerticalBox*>(w)) {
        for (auto& s : vb->Slots) UploadWidgetTreeTextures(s.Widget.get(), upload_fn);
    } else if (auto* hb = dynamic_cast<FVioHorizontalBox*>(w)) {
        for (auto& s : hb->Slots) UploadWidgetTreeTextures(s.Widget.get(), upload_fn);
    } else if (auto* ov = dynamic_cast<FVioOverlay*>(w)) {
        for (auto& s : ov->Slots) UploadWidgetTreeTextures(s.Widget.get(), upload_fn);
    } else if (auto* bd = dynamic_cast<FVioBorder*>(w)) {
        UploadWidgetTreeTextures(bd->Content.get(), upload_fn);
    } else if (auto* btn = dynamic_cast<FVioButton*>(w)) {
        UploadWidgetTreeTextures(btn->Content.get(), upload_fn);
    } else if (auto* sb = dynamic_cast<FVioScrollBox*>(w)) {
        for (auto& ch : sb->Children) UploadWidgetTreeTextures(ch.get(), upload_fn);
    } else if (auto* ns = dynamic_cast<FVioNineSliceBox*>(w)) {
        UploadWidgetTreeTextures(ns->Content.get(), upload_fn);
    }
}

void PrepareUIViewportTextures(const std::function<Uuid7(UTexture2D*)>& upload_fn) {
    if (!upload_fn) return;
    auto list = SnapshotSortedViewportEntries();
    for (const auto& e : list) {
        if (e.widget && e.widget->RootWidget && !e.widget->RootWidget->IsCollapsed()) {
            UploadWidgetTreeTextures(e.widget->RootWidget.get(), upload_fn);
        }
    }
}

void EmitUIViewportQuads(int width, int height, APlayerController* pc, std::vector<GpuHudQuad>& out_quads) {
    if (width <= 0 || height <= 0) return;
    auto list = SnapshotSortedViewportEntries();
    if (list.empty()) return;

    const FVioRect viewport_rect(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));

    // 1. Measure & Arrange all active widgets in ascending ZOrder
    for (const auto& e : list) {
        if (e.widget && e.widget->RootWidget && !e.widget->RootWidget->IsCollapsed()) {
            e.widget->RootWidget->ArrangeChildren(viewport_rect);
        }
    }

    // 2. Dispatch mouse hover / press / release from APlayerController (top-most ZOrder first)
    if (pc) {
        float mx = 0.0f, my = 0.0f;
        pc->GetMousePosition(mx, my);
        const bool just_pressed = pc->WasInputKeyJustPressed(EKeys::LeftMouseButton);
        const bool just_released = pc->WasInputKeyJustReleased(EKeys::LeftMouseButton);

        for (auto it = list.rbegin(); it != list.rend(); ++it) {
            UUserWidget* uw = it->widget;
            if (!uw || !uw->RootWidget || uw->RootWidget->IsCollapsed()) continue;
            uw->RootWidget->OnMouseMove(mx, my);
        }

        if (just_pressed) {
            for (auto it = list.rbegin(); it != list.rend(); ++it) {
                UUserWidget* uw = it->widget;
                if (!uw || !uw->RootWidget || uw->RootWidget->IsCollapsed()) continue;
                if (uw->RootWidget->OnMouseButtonDown(mx, my)) break;
            }
        }

        if (just_released) {
            for (auto it = list.rbegin(); it != list.rend(); ++it) {
                UUserWidget* uw = it->widget;
                if (!uw || !uw->RootWidget || uw->RootWidget->IsCollapsed()) continue;
                uw->RootWidget->OnMouseButtonUp(mx, my);
            }
        }
    }

    // 3. Emit GPU HUD quads in ascending ZOrder (re-snapshot in case OnClicked removed a widget)
    auto draw_list = SnapshotSortedViewportEntries();
    for (const auto& e : draw_list) {
        if (e.widget && e.widget->RootWidget && e.widget->RootWidget->IsRendered()) {
            e.widget->RootWidget->EmitQuads(out_quads);
        }
    }
}

bool ClickUIViewportWidget(const std::string& widget_name,
                           float x,
                           float y,
                           int viewport_w,
                           int viewport_h,
                           std::string* out_clicked_name) {
    auto list = SnapshotSortedViewportEntries();
    if (list.empty()) return false;

    const FVioRect viewport_rect(0.0f, 0.0f,
                                 static_cast<float>(std::max(1, viewport_w)),
                                 static_cast<float>(std::max(1, viewport_h)));
    for (const auto& e : list) {
        if (e.widget && e.widget->RootWidget && !e.widget->RootWidget->IsCollapsed()) {
            e.widget->RootWidget->ArrangeChildren(viewport_rect);
        }
    }

    if (!widget_name.empty()) {
        for (auto it = list.rbegin(); it != list.rend(); ++it) {
            UUserWidget* uw = it->widget;
            if (!uw) continue;
            auto w = uw->FindWidgetByName(widget_name);
            if (!w || w->IsCollapsed()) continue;
            if (auto* btn = dynamic_cast<FVioButton*>(w.get())) {
                if (!btn->bIsEnabled) return false;
                const FVioRect& r = btn->GetArrangedRect();
                if (r.GetWidth() > 0.0f && r.GetHeight() > 0.0f) {
                    const FVector2D c = r.GetCenter();
                    btn->OnMouseMove(static_cast<float>(c.X), static_cast<float>(c.Y));
                    btn->OnMouseButtonDown(static_cast<float>(c.X), static_cast<float>(c.Y));
                    btn->OnMouseButtonUp(static_cast<float>(c.X), static_cast<float>(c.Y));
                } else {
                    btn->OnPressed.ExecuteIfBound();
                    btn->OnClicked.ExecuteIfBound();
                }
                if (out_clicked_name) *out_clicked_name = widget_name;
                return true;
            }
            if (auto* cb = dynamic_cast<FVioCheckBox*>(w.get())) {
                cb->Toggle();
                if (out_clicked_name) *out_clicked_name = widget_name;
                return true;
            }
            const FVioRect& r = w->GetArrangedRect();
            const FVector2D c = r.GetCenter();
            w->OnMouseMove(static_cast<float>(c.X), static_cast<float>(c.Y));
            bool ok = w->OnMouseButtonDown(static_cast<float>(c.X), static_cast<float>(c.Y));
            w->OnMouseButtonUp(static_cast<float>(c.X), static_cast<float>(c.Y));
            if (ok) {
                if (out_clicked_name) *out_clicked_name = widget_name;
                return true;
            }
        }
        return false;
    }

    // Coordinate click (top-most ZOrder first)
    for (auto it = list.rbegin(); it != list.rend(); ++it) {
        UUserWidget* uw = it->widget;
        if (!uw || !uw->RootWidget || uw->RootWidget->IsCollapsed()) continue;
        FVioWidget* hit = uw->RootWidget->HitTest(x, y);
        uw->RootWidget->OnMouseMove(x, y);
        if (uw->RootWidget->OnMouseButtonDown(x, y)) {
            uw->RootWidget->OnMouseButtonUp(x, y);
            if (out_clicked_name) {
                *out_clicked_name = (hit && !hit->WidgetName.empty()) ? hit->WidgetName : uw->GetName().Std();
            }
            return true;
        }
    }
    return false;
}

} // namespace ooovio
