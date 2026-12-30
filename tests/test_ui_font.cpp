#include "test_framework.h"
#include "ooovio/vio_font.h"
#include "ooovio/vio_ui.h"

OOOVIO_TEST(FontAtlas_SdfProceduralAndTrueType) {
    ooovio::FVioFontAtlas atlas;
    CHECK(atlas.AtlasId().IsValid());
    CHECK_EQ(atlas.Width(), 1024);
    CHECK_EQ(atlas.Height(), 384);
    CHECK_EQ(static_cast<int>(atlas.PixelsR8().size()), 1024 * 384);

    // Procedural SDF must have interior (>128) and exterior (<128) samples in glyph 'A'
    const auto gA = atlas.GetGlyph('A');
    CHECK(gA.has_outline);
    CHECK(gA.u1 > gA.u0);
    CHECK(gA.v1 > gA.v0);

    int col = ('A' - 32) % ooovio::FVioFontAtlas::kCols;
    int row = ('A' - 32) / ooovio::FVioFontAtlas::kCols;
    uint8_t min_v = 255, max_v = 0;
    for (int y = 0; y < ooovio::FVioFontAtlas::kCellSize; ++y) {
        for (int x = 0; x < ooovio::FVioFontAtlas::kCellSize; ++x) {
            uint8_t px = atlas.PixelsR8()[static_cast<size_t>((row * 64 + y) * 1024 + (col * 64 + x))];
            if (px < min_v) min_v = px;
            if (px > max_v) max_v = px;
        }
    }
    CHECK(min_v < 64);
    CHECK(max_v > 180);

    // Measure text width
    float w = atlas.MeasureTextWidth("Hello", 20.0f);
    CHECK(w > 40.0f && w < 120.0f);

#if defined(__APPLE__)
    // Verify clean-room TrueType parser against standard macOS Arial.ttf if present
    ooovio::FVioFontAtlas ttf_atlas;
    if (ttf_atlas.LoadTrueTypeFile("/System/Library/Fonts/Supplemental/Arial.ttf")) {
        CHECK(ttf_atlas.IsTrueTypeLoaded());
        const auto tA = ttf_atlas.GetGlyph('A');
        CHECK(tA.has_outline);
        CHECK(tA.advance_ratio > 0.3f && tA.advance_ratio < 1.0f);
        const auto tI = ttf_atlas.GetGlyph('I');
        const auto tW = ttf_atlas.GetGlyph('W');
        CHECK(tI.advance_ratio > 0.14f && tI.advance_ratio < tW.advance_ratio * 0.5f);
    }
#endif
}

OOOVIO_TEST(VioUI_ModernWidgetsAndFocusNavigation) {
    // CanvasPanel anchors + DPI
    auto canvas = std::make_shared<FVioCanvasPanel>();
    canvas->DpiScale = 1.0f;

    auto slider = std::make_shared<FVioSlider>();
    slider->MinValue = 0.0f;
    slider->MaxValue = 100.0f;
    float last_slider = -1.0f;
    slider->OnValueChanged = [&](float v) { last_slider = v; };
    canvas->AddSlot(slider, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.0f, 20.0f, 200.0f, 24.0f));

    auto cb = std::make_shared<FVioCheckBox>();
    cb->Label = TEXT("Enable GI");
    bool last_checked = false;
    cb->OnCheckStateChanged = [&](bool c) { last_checked = c; };
    canvas->AddSlot(cb, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.0f, 70.0f, 180.0f, 24.0f));

    auto edit = std::make_shared<FVioEditableTextBox>();
    FString committed;
    edit->OnTextCommitted = [&](const FString& s) { committed = s; };
    canvas->AddSlot(edit, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.0f, 120.0f, 220.0f, 28.0f));

    auto rich = std::make_shared<FVioRichTextBlock>(TEXT("HP <color=#FF3322><scale=1.5>95</></> ok"));
    const auto spans = rich->ParseSpans();
    CHECK_EQ(static_cast<int>(spans.size()), 3);
    CHECK(spans[1].Color.R > 0.9f && spans[1].Color.G < 0.3f);
    CHECK_NEAR(spans[1].Scale, 1.5f, 1e-4);
    canvas->AddSlot(rich, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.0f, 170.0f, 300.0f, 30.0f));

    auto nineslice = std::make_shared<FVioNineSliceBox>();
    canvas->AddSlot(nineslice, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(300.0f, 20.0f, 120.0f, 60.0f));

    auto scroll = std::make_shared<FVioScrollBox>();
    for (int i = 0; i < 12; ++i) {
        scroll->AddChild(std::make_shared<FVioTextBlock>(FString::Printf(TEXT("Row %d"), i)));
    }
    canvas->AddSlot(scroll, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(300.0f, 100.0f, 200.0f, 100.0f));

    auto list = std::make_shared<FVioListView>();
    std::vector<ooovio::Uuid7> item_ids;
    for (int i = 0; i < 50; ++i) item_ids.push_back(ooovio::Uuid7::New());
    list->SetItems(item_ids);
    list->OnGenerateRow = [](const ooovio::Uuid7&, int32 idx) {
        return std::make_shared<FVioTextBlock>(FString::Printf(TEXT("Item %d"), idx));
    };
    int selected_row = -1;
    list->OnSelectionChanged = [&](const ooovio::Uuid7&, int32 idx) { selected_row = idx; };
    canvas->AddSlot(list, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(550.0f, 20.0f, 200.0f, 120.0f));

    canvas->ArrangeChildren(FVioRect(0.0f, 0.0f, 1280.0f, 720.0f));

    // Slider drag interaction
    CHECK(canvas->OnMouseButtonDown(170.0f, 32.0f)); // 75% along [20..220]
    CHECK_NEAR(slider->GetValue(), 75.0f, 1.0f);
    CHECK_NEAR(last_slider, 75.0f, 1.0f);
    canvas->OnMouseButtonUp(170.0f, 32.0f);

    // CheckBox toggle
    CHECK(canvas->OnMouseButtonDown(30.0f, 80.0f));
    CHECK(cb->IsChecked());
    CHECK(last_checked);

    // EditableTextBox input + commit
    CHECK(canvas->OnMouseButtonDown(40.0f, 130.0f));
    CHECK(edit->OnKeyChar('V'));
    CHECK(edit->OnKeyChar('i'));
    CHECK(edit->OnKeyChar('o'));
    CHECK(edit->OnKeyChar('X'));
    CHECK(edit->OnKeyDown(8)); // backspace
    CHECK(edit->OnKeyDown(13)); // enter
    CHECK(committed == TEXT("Vio"));

    // ScrollBox wheel scroll & ListView virtualization
    CHECK(canvas->OnMouseWheel(350.0f, 140.0f, -1.0f));
    CHECK(scroll->GetScrollOffset() > 0.0f);
    CHECK(list->GetVisibleRowCount() > 0 && list->GetVisibleRowCount() < 15);
    CHECK(canvas->OnMouseButtonDown(580.0f, 52.0f));
    CHECK_EQ(selected_row, 1);

    // Focus navigation (Down from slider -> checkbox -> activate checkbox toggles it off)
    FVioFocusManager focus;
    focus.RegisterWidget(slider.get());
    focus.RegisterWidget(cb.get());
    focus.RegisterWidget(edit.get());
    CHECK_EQ(focus.GetFocusedWidgetId(), slider->GetWidgetId());
    CHECK(focus.Navigate(EVioFocusDirection::Down));
    CHECK_EQ(focus.GetFocusedWidgetId(), cb->GetWidgetId());
    CHECK(focus.ActivateFocused());
    CHECK(!cb->IsChecked());

    // Emit quads verify nine-slice + text + slider + list quads emitted cleanly
    std::vector<ooovio::GpuHudQuad> quads;
    canvas->EmitQuads(quads);
    CHECK(quads.size() >= 25u);
}
