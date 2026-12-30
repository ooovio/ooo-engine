#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ooovio {

enum class ECompressedTexFormat : uint8_t {
    Unknown  = 0,
    BC1_DXT1 = 1,
    BC3_DXT5 = 2,
    BC4_ATI1 = 3,
    BC5_ATI2 = 4,
    BC7      = 5,
    ASTC_4x4 = 6,
    ASTC_6x6 = 7,
    ASTC_8x8 = 8
};

struct MipLevelRGBA8 {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // width * height * 4 bytes (RGBA8)
};

struct CompressedMipLevel {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;   // block-compressed bytes for this mip level
};

// Returns the block dimensions (width, height) and bytes per block for a compressed format.
// Returns false for Unknown.
bool GetCompressedFormatBlockInfo(ECompressedTexFormat fmt, int& out_block_w, int& out_block_h, size_t& out_block_bytes);

// Clean-room GPU block-compressed texture decoder -> RGBA8.
// Parallelized across block rows via ooovio::JobSystem::Get().ParallelFor.
bool DecodeCompressedTextureToRGBA8(ECompressedTexFormat fmt,
                                    int width,
                                    int height,
                                    const uint8_t* src,
                                    size_t src_size,
                                    std::vector<uint8_t>& out_rgba8);

// Fast parallel clean-room GPU block-compressed texture encoders (RGBA8 -> BC1 / BC3 / BC7 Mode 6).
bool EncodeRGBA8ToBC1(int width, int height, const uint8_t* rgba8, std::vector<uint8_t>& out_blocks);
bool EncodeRGBA8ToBC3(int width, int height, const uint8_t* rgba8, std::vector<uint8_t>& out_blocks);
bool EncodeRGBA8ToBC7(int width, int height, const uint8_t* rgba8, std::vector<uint8_t>& out_blocks);

// Generates a complete compressed mipmap chain from RGBA8 down to 4x4 (or 1x1 block).
bool BuildCompressedMipChain(ECompressedTexFormat fmt,
                             int width,
                             int height,
                             const uint8_t* base_rgba8,
                             std::vector<CompressedMipLevel>& out_mips);

// Generates a complete 2x2 box-filtered RGBA8 mipmap chain from (width x height) down to (1 x 1).
std::vector<MipLevelRGBA8> GenerateMipChainRGBA8(int width, int height, const uint8_t* base_rgba8);

// Clean-room portable PNG decoder -> RGBA8 (supports color types 0/2/3/4/6, 8/16-bit, multi-IDAT, filters 0..4).
bool DecodePngToRGBA8(const uint8_t* png_bytes,
                      size_t png_size,
                      int& out_width,
                      int& out_height,
                      std::vector<uint8_t>& out_rgba8);

} // namespace ooovio
