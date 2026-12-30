#pragma once

#include "ooovio/uuid7.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

struct FVioGlyphMetrics {
    float u0 = 0.0f;
    float v0 = 0.0f;
    float u1 = 1.0f;
    float v1 = 1.0f;
    float advance_ratio = 0.62f;   // advance width relative to cell height
    float bearing_x_ratio = 0.0f;  // horizontal offset relative to cell height
    float bearing_y_ratio = 0.0f;  // vertical offset relative to cell height
    bool  has_outline = false;
};

// Cross-platform clean-room TrueType (.ttf) outline parser + exact Signed Distance Field (SDF)
// glyph atlas generator with built-in procedural vector SDF fallback.
// Atlas layout: 16 columns x 6 rows = 96 printable ASCII glyphs (32..127), 64x64 SDF cell each
// -> 1024 x 384 R8Unorm atlas (0.5 = glyph boundary, >0.5 inside, <0.5 outside).
class FVioFontAtlas {
public:
    static constexpr int kCols = 16;
    static constexpr int kRows = 6;
    static constexpr int kGlyphCount = 96; // ASCII 32..127
    static constexpr int kCellSize = 64;
    static constexpr int kAtlasWidth = kCols * kCellSize;   // 1024
    static constexpr int kAtlasHeight = kRows * kCellSize;  // 384
    static constexpr float kSdfSpreadPx = 10.0f;

    FVioFontAtlas();

    static FVioFontAtlas& GetDefault();

    // Parse a standard TrueType (.ttf) file (head/maxp/cmap/loca/glyf/hhea/hmtx)
    // and rasterize all 96 ASCII glyphs into exact Signed Distance Field cells.
    bool LoadTrueTypeFile(const std::string& file_path);
    bool LoadTrueTypeBytes(const uint8_t* data, size_t size);

    // Build crisp procedural vector-stroke SDF atlas (zero external font dependencies).
    void BuildProceduralVectorAtlas();

    const Uuid7& AtlasId() const { return atlas_id_; }
    uint64_t Revision() const { return revision_; }
    bool IsTrueTypeLoaded() const { return ttf_loaded_; }
    const std::string& LoadedSourceName() const { return source_name_; }

    int Width() const { return kAtlasWidth; }
    int Height() const { return kAtlasHeight; }
    const std::vector<uint8_t>& PixelsR8() const { return pixels_; }

    FVioGlyphMetrics GetGlyph(int ascii_code) const;
    void GetGlyphUV(int ascii_code, float& u0, float& v0, float& u1, float& v1) const;
    float MeasureTextWidth(const std::string& text, float glyph_height_px) const;

private:
    Uuid7 atlas_id_;
    uint64_t revision_ = 1;
    bool ttf_loaded_ = false;
    std::string source_name_;
    std::vector<uint8_t> pixels_;
    FVioGlyphMetrics glyphs_[kGlyphCount];
};

} // namespace ooovio
