#include "ooovio/texture_decode.h"
#include "ooovio/job_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <zlib.h>

namespace ooovio {

namespace {

// ============================================================================
// Little-endian helpers & bitstream reader
// ============================================================================
inline uint16_t ReadU16LE(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t ReadU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint8_t ClampU8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

struct BitReader128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    int pos = 0;

    explicit BitReader128(const uint8_t blk[16]) {
        std::memcpy(&lo, blk, 8);
        std::memcpy(&hi, blk + 8, 8);
        pos = 0;
    }

    uint32_t Read(int count) {
        if (count <= 0) return 0;
        uint32_t val = 0;
        for (int i = 0; i < count; ++i) {
            int bit_idx = pos + i;
            uint32_t b = 0;
            if (bit_idx < 64) {
                b = static_cast<uint32_t>((lo >> bit_idx) & 1ULL);
            } else if (bit_idx < 128) {
                b = static_cast<uint32_t>((hi >> (bit_idx - 64)) & 1ULL);
            }
            val |= (b << i);
        }
        pos += count;
        return val;
    }

    uint32_t PeekAt(int bit_pos, int count) const {
        if (count <= 0) return 0;
        uint32_t val = 0;
        for (int i = 0; i < count; ++i) {
            int bit_idx = bit_pos + i;
            uint32_t b = 0;
            if (bit_idx >= 0 && bit_idx < 64) {
                b = static_cast<uint32_t>((lo >> bit_idx) & 1ULL);
            } else if (bit_idx >= 64 && bit_idx < 128) {
                b = static_cast<uint32_t>((hi >> (bit_idx - 64)) & 1ULL);
            }
            val |= (b << i);
        }
        return val;
    }

    // Read bit-reversed from bit 127 downwards (used by ASTC weight stream)
    uint32_t ReadRevAt(int rev_offset, int count) const {
        if (count <= 0) return 0;
        uint32_t val = 0;
        for (int i = 0; i < count; ++i) {
            int bit_idx = 127 - (rev_offset + i);
            uint32_t b = 0;
            if (bit_idx >= 64 && bit_idx < 128) {
                b = static_cast<uint32_t>((hi >> (bit_idx - 64)) & 1ULL);
            } else if (bit_idx >= 0 && bit_idx < 64) {
                b = static_cast<uint32_t>((lo >> bit_idx) & 1ULL);
            }
            val |= (b << i);
        }
        return val;
    }
};

// ============================================================================
// BC1 / DXT1
// ============================================================================
inline void UnpackRGB565(uint16_t c, uint8_t& r, uint8_t& g, uint8_t& b) {
    uint8_t r5 = static_cast<uint8_t>((c >> 11) & 0x1Fu);
    uint8_t g6 = static_cast<uint8_t>((c >> 5) & 0x3Fu);
    uint8_t b5 = static_cast<uint8_t>(c & 0x1Fu);
    r = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
    g = static_cast<uint8_t>((g6 << 2) | (g6 >> 4));
    b = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
}

void DecodeBC1Block(const uint8_t blk[8], uint8_t out_rgba[64], bool allow_transparent) {
    uint16_t c0 = ReadU16LE(blk);
    uint16_t c1 = ReadU16LE(blk + 2);
    uint32_t bits = ReadU32LE(blk + 4);

    uint8_t pal[4][4];
    UnpackRGB565(c0, pal[0][0], pal[0][1], pal[0][2]);
    pal[0][3] = 255;
    UnpackRGB565(c1, pal[1][0], pal[1][1], pal[1][2]);
    pal[1][3] = 255;

    if (!allow_transparent || c0 > c1) {
        pal[2][0] = static_cast<uint8_t>((2 * pal[0][0] + pal[1][0] + 1) / 3);
        pal[2][1] = static_cast<uint8_t>((2 * pal[0][1] + pal[1][1] + 1) / 3);
        pal[2][2] = static_cast<uint8_t>((2 * pal[0][2] + pal[1][2] + 1) / 3);
        pal[2][3] = 255;

        pal[3][0] = static_cast<uint8_t>((pal[0][0] + 2 * pal[1][0] + 1) / 3);
        pal[3][1] = static_cast<uint8_t>((pal[0][1] + 2 * pal[1][1] + 1) / 3);
        pal[3][2] = static_cast<uint8_t>((pal[0][2] + 2 * pal[1][2] + 1) / 3);
        pal[3][3] = 255;
    } else {
        pal[2][0] = static_cast<uint8_t>((pal[0][0] + pal[1][0]) / 2);
        pal[2][1] = static_cast<uint8_t>((pal[0][1] + pal[1][1]) / 2);
        pal[2][2] = static_cast<uint8_t>((pal[0][2] + pal[1][2]) / 2);
        pal[2][3] = 255;

        pal[3][0] = 0;
        pal[3][1] = 0;
        pal[3][2] = 0;
        pal[3][3] = 0;
    }

    for (int i = 0; i < 16; ++i) {
        uint32_t idx = (bits >> (2 * i)) & 3u;
        out_rgba[i * 4 + 0] = pal[idx][0];
        out_rgba[i * 4 + 1] = pal[idx][1];
        out_rgba[i * 4 + 2] = pal[idx][2];
        out_rgba[i * 4 + 3] = pal[idx][3];
    }
}

// ============================================================================
// BC4 / ATI1 (single-channel 6/8-value endpoint interpolation)
// ============================================================================
void DecodeBC4Channel(const uint8_t blk[8], uint8_t out[16]) {
    uint8_t a0 = blk[0];
    uint8_t a1 = blk[1];
    uint8_t pal[8];
    pal[0] = a0;
    pal[1] = a1;

    if (a0 > a1) {
        pal[2] = static_cast<uint8_t>((6 * a0 + 1 * a1 + 3) / 7);
        pal[3] = static_cast<uint8_t>((5 * a0 + 2 * a1 + 3) / 7);
        pal[4] = static_cast<uint8_t>((4 * a0 + 3 * a1 + 3) / 7);
        pal[5] = static_cast<uint8_t>((3 * a0 + 4 * a1 + 3) / 7);
        pal[6] = static_cast<uint8_t>((2 * a0 + 5 * a1 + 3) / 7);
        pal[7] = static_cast<uint8_t>((1 * a0 + 6 * a1 + 3) / 7);
    } else {
        pal[2] = static_cast<uint8_t>((4 * a0 + 1 * a1 + 2) / 5);
        pal[3] = static_cast<uint8_t>((3 * a0 + 2 * a1 + 2) / 5);
        pal[4] = static_cast<uint8_t>((2 * a0 + 3 * a1 + 2) / 5);
        pal[5] = static_cast<uint8_t>((1 * a0 + 4 * a1 + 2) / 5);
        pal[6] = 0;
        pal[7] = 255;
    }

    uint64_t idx_bits = 0;
    for (int b = 0; b < 6; ++b) {
        idx_bits |= static_cast<uint64_t>(blk[2 + b]) << (8 * b);
    }
    for (int i = 0; i < 16; ++i) {
        out[i] = pal[(idx_bits >> (3 * i)) & 7u];
    }
}

void DecodeBC4Block(const uint8_t blk[8], uint8_t out_rgba[64]) {
    uint8_t ch[16];
    DecodeBC4Channel(blk, ch);
    for (int i = 0; i < 16; ++i) {
        out_rgba[i * 4 + 0] = ch[i];
        out_rgba[i * 4 + 1] = ch[i];
        out_rgba[i * 4 + 2] = ch[i];
        out_rgba[i * 4 + 3] = 255;
    }
}

// ============================================================================
// BC3 / DXT5 (BC4 alpha + BC1 4-color RGB)
// ============================================================================
void DecodeBC3Block(const uint8_t blk[16], uint8_t out_rgba[64]) {
    uint8_t alpha[16];
    DecodeBC4Channel(blk, alpha);
    DecodeBC1Block(blk + 8, out_rgba, false);
    for (int i = 0; i < 16; ++i) {
        out_rgba[i * 4 + 3] = alpha[i];
    }
}

// ============================================================================
// BC5 / ATI2 (2-channel RG + reconstructed tangent-space normal Z)
// ============================================================================
void DecodeBC5Block(const uint8_t blk[16], uint8_t out_rgba[64]) {
    uint8_t r[16];
    uint8_t g[16];
    DecodeBC4Channel(blk, r);
    DecodeBC4Channel(blk + 8, g);

    for (int i = 0; i < 16; ++i) {
        float nx = (static_cast<float>(r[i]) / 255.0f) * 2.0f - 1.0f;
        float ny = (static_cast<float>(g[i]) / 255.0f) * 2.0f - 1.0f;
        float nz_sq = 1.0f - nx * nx - ny * ny;
        float nz = nz_sq > 0.0f ? std::sqrt(nz_sq) : 0.0f;
        int zb = static_cast<int>(std::lround((nz * 0.5f + 0.5f) * 255.0f));
        out_rgba[i * 4 + 0] = r[i];
        out_rgba[i * 4 + 1] = g[i];
        out_rgba[i * 4 + 2] = ClampU8(zb);
        out_rgba[i * 4 + 3] = 255;
    }
}

// ============================================================================
// BC7 (Modes 0..7 full clean-room Khronos/D3D11 decoder)
// ============================================================================
struct BC7ModeInfo {
    uint8_t subsets;
    uint8_t partition_bits;
    uint8_t rotation_bits;
    uint8_t index_sel_bits;
    uint8_t color_bits;
    uint8_t alpha_bits;
    uint8_t ep_pbits;     // per-endpoint p-bits (1)
    uint8_t shared_pbits; // per-subset shared p-bits (1)
    uint8_t idx_bits;     // primary index bits
    uint8_t idx2_bits;    // secondary index bits (0 if none)
};

constexpr BC7ModeInfo kBC7Modes[8] = {
    {3, 4, 0, 0, 4, 0, 1, 0, 3, 0}, // Mode 0
    {2, 6, 0, 0, 6, 0, 0, 1, 3, 0}, // Mode 1
    {3, 6, 0, 0, 5, 0, 0, 0, 2, 0}, // Mode 2
    {2, 6, 0, 0, 7, 0, 1, 0, 2, 0}, // Mode 3
    {1, 0, 2, 1, 5, 6, 0, 0, 2, 3}, // Mode 4
    {1, 0, 2, 0, 7, 8, 0, 0, 2, 2}, // Mode 5
    {1, 0, 0, 0, 7, 7, 1, 0, 4, 0}, // Mode 6
    {2, 6, 0, 0, 5, 5, 1, 0, 2, 0}, // Mode 7
};

constexpr uint8_t kBC7Weights2[4]  = {0, 21, 43, 64};
constexpr uint8_t kBC7Weights3[8]  = {0, 9, 18, 27, 37, 46, 55, 64};
constexpr uint8_t kBC7Weights4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

// 64 2-subset partitions (bit i = subset for pixel i, LSB = pixel 0)
constexpr uint16_t kBC7Part2[64] = {
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u
};

constexpr uint8_t kBC7Anchor2[64] = {
    15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
    15, 2, 8, 2, 2, 8, 8,15,  2, 8, 2, 2, 8, 8, 2, 2,
    15,15, 6, 8, 2, 8,15,15,  2, 8, 2, 2, 2,15,15, 6,
     6, 2, 6, 8,15,15, 2, 2, 15,15,15,15,15, 2, 2,15
};

// 64 3-subset partitions (2 bits per pixel, pixel i at bits [2*i+1 : 2*i])
constexpr uint32_t kBC7Part3[64] = {
    0xAA685050u, 0x6A5A5040u, 0x5A5A4200u, 0x5450A0A8u, 0xA5A50000u, 0xA0A05050u, 0x5555A0A0u, 0x5A5A5050u,
    0xAA550000u, 0xAA555500u, 0xAAAA5500u, 0x90909090u, 0x94949494u, 0xA4A4A4A4u, 0xA9A59450u, 0x2A0A4250u,
    0xA5945040u, 0x0A425054u, 0xA5A5A500u, 0x55A0A0A0u, 0xA8A85454u, 0x6A6A4040u, 0xA4A45000u, 0x1A1A0500u,
    0x0050A4A4u, 0xAAA59090u, 0x14696914u, 0x69691400u, 0xA08585A0u, 0xAA821414u, 0x50A4A450u, 0x6A5A0200u,
    0xA9A58000u, 0x5090A0A8u, 0xA8A09050u, 0x24242424u, 0x00AA5500u, 0x24924924u, 0x24499224u, 0x50A50A50u,
    0x500AA550u, 0xAAAA4444u, 0x66660000u, 0xA5A0A5A0u, 0x50A050A0u, 0x69286928u, 0x44AAAA44u, 0x66666600u,
    0xAA444444u, 0x54A854A8u, 0x95809580u, 0x96969600u, 0xA85454A8u, 0x80959580u, 0xAA141414u, 0x96960000u,
    0xAAAA1414u, 0xA05050A0u, 0xA0A5A5A0u, 0x96000000u, 0x40804080u, 0xA9A8A9A8u, 0xAAAAAA44u, 0x2A4A5254u
};

constexpr uint8_t kBC7Anchor3_2[64] = {
     3, 3,15,15, 8, 3,15,15,  8, 8, 6, 6, 6, 5, 3, 3,
     3, 3, 8,15, 3, 3, 6,10,  5, 8, 8, 6, 8, 5,15,15,
     8,15, 3, 5, 6,10, 8,15, 15, 3,15, 5,15,15,15,15,
     3,15, 5, 5, 5, 8, 5,10,  5,10, 8,13,15,12, 3, 3
};

constexpr uint8_t kBC7Anchor3_3[64] = {
    15, 8, 8, 3,15,15, 3, 8, 15,15,15,15,15,15,15, 8,
    15, 8,15, 3,15, 8,15, 8,  3,15, 6,10,15,15,10, 8,
    15, 3,15,10,10, 8, 9,10,  6,15, 8,15, 3, 6, 6, 8,
    15, 3,15,15,15,15,15,15, 15,15,15,15, 3,15,15, 8
};

inline uint8_t BC7Unquantize(uint32_t val, int bits) {
    if (bits >= 8) return static_cast<uint8_t>(val & 0xFFu);
    return static_cast<uint8_t>((val << (8 - bits)) | (val >> (2 * bits - 8)));
}

inline uint8_t BC7Interp(uint8_t e0, uint8_t e1, uint8_t w) {
    return static_cast<uint8_t>(((64 - w) * e0 + w * e1 + 32) >> 6);
}

void DecodeBC7Block(const uint8_t blk[16], uint8_t out_rgba[64]) {
    if (blk[0] == 0) {
        std::memset(out_rgba, 0, 64);
        return;
    }

    int mode = 0;
    while (mode < 8 && ((blk[0] >> mode) & 1) == 0) {
        ++mode;
    }
    if (mode >= 8) {
        std::memset(out_rgba, 0, 64);
        return;
    }

    BitReader128 br(blk);
    br.Read(mode + 1); // consume mode prefix

    const BC7ModeInfo& info = kBC7Modes[mode];
    uint32_t partition = info.partition_bits ? br.Read(info.partition_bits) : 0;
    uint32_t rotation  = info.rotation_bits  ? br.Read(info.rotation_bits)  : 0;
    uint32_t idx_sel   = info.index_sel_bits ? br.Read(info.index_sel_bits) : 0;

    const int ns = info.subsets;
    const int num_ep = ns * 2;
    uint32_t ep_r[6] = {}, ep_g[6] = {}, ep_b[6] = {}, ep_a[6] = {};

    for (int i = 0; i < num_ep; ++i) ep_r[i] = br.Read(info.color_bits);
    for (int i = 0; i < num_ep; ++i) ep_g[i] = br.Read(info.color_bits);
    for (int i = 0; i < num_ep; ++i) ep_b[i] = br.Read(info.color_bits);
    if (info.alpha_bits > 0) {
        for (int i = 0; i < num_ep; ++i) ep_a[i] = br.Read(info.alpha_bits);
    }

    int c_prec = info.color_bits;
    int a_prec = info.alpha_bits;
    if (info.ep_pbits) {
        for (int i = 0; i < num_ep; ++i) {
            uint32_t p = br.Read(1);
            ep_r[i] = (ep_r[i] << 1) | p;
            ep_g[i] = (ep_g[i] << 1) | p;
            ep_b[i] = (ep_b[i] << 1) | p;
            if (info.alpha_bits > 0) ep_a[i] = (ep_a[i] << 1) | p;
        }
        ++c_prec;
        if (info.alpha_bits > 0) ++a_prec;
    } else if (info.shared_pbits) {
        for (int s = 0; s < ns; ++s) {
            uint32_t p = br.Read(1);
            for (int k = 0; k < 2; ++k) {
                int i = s * 2 + k;
                ep_r[i] = (ep_r[i] << 1) | p;
                ep_g[i] = (ep_g[i] << 1) | p;
                ep_b[i] = (ep_b[i] << 1) | p;
            }
        }
        ++c_prec;
    }

    uint8_t r8[6], g8[6], b8[6], a8[6];
    for (int i = 0; i < num_ep; ++i) {
        r8[i] = BC7Unquantize(ep_r[i], c_prec);
        g8[i] = BC7Unquantize(ep_g[i], c_prec);
        b8[i] = BC7Unquantize(ep_b[i], c_prec);
        a8[i] = (info.alpha_bits > 0) ? BC7Unquantize(ep_a[i], a_prec) : 255;
    }

    uint8_t subset_of[16] = {};
    int anchor1 = -1;
    int anchor2 = -1;
    if (ns == 2) {
        uint16_t mask = kBC7Part2[partition & 63u];
        for (int i = 0; i < 16; ++i) subset_of[i] = static_cast<uint8_t>((mask >> i) & 1u);
        anchor1 = kBC7Anchor2[partition & 63u];
    } else if (ns == 3) {
        uint32_t mask = kBC7Part3[partition & 63u];
        for (int i = 0; i < 16; ++i) subset_of[i] = static_cast<uint8_t>((mask >> (2 * i)) & 3u);
        anchor1 = kBC7Anchor3_2[partition & 63u];
        anchor2 = kBC7Anchor3_3[partition & 63u];
    }

    uint8_t idx1[16] = {};
    uint8_t idx2[16] = {};
    for (int i = 0; i < 16; ++i) {
        bool is_anchor = (i == 0) || (i == anchor1) || (i == anchor2);
        idx1[i] = static_cast<uint8_t>(br.Read(info.idx_bits - (is_anchor ? 1 : 0)));
    }
    if (info.idx2_bits > 0) {
        for (int i = 0; i < 16; ++i) {
            bool is_anchor = (i == 0);
            idx2[i] = static_cast<uint8_t>(br.Read(info.idx2_bits - (is_anchor ? 1 : 0)));
        }
    }

    auto get_weight = [](uint8_t idx, int bits) -> uint8_t {
        if (bits == 2) return kBC7Weights2[idx & 3u];
        if (bits == 3) return kBC7Weights3[idx & 7u];
        return kBC7Weights4[idx & 15u];
    };

    for (int i = 0; i < 16; ++i) {
        int s = subset_of[i];
        if (s >= ns) s = 0;
        int e0 = s * 2;
        int e1 = s * 2 + 1;

        uint8_t wc = 0;
        uint8_t wa = 0;
        if (info.idx2_bits == 0) {
            wc = wa = get_weight(idx1[i], info.idx_bits);
        } else if (idx_sel == 0) {
            wc = get_weight(idx1[i], info.idx_bits);
            wa = get_weight(idx2[i], info.idx2_bits);
        } else {
            wc = get_weight(idx2[i], info.idx2_bits);
            wa = get_weight(idx1[i], info.idx_bits);
        }

        uint8_t cr = BC7Interp(r8[e0], r8[e1], wc);
        uint8_t cg = BC7Interp(g8[e0], g8[e1], wc);
        uint8_t cb = BC7Interp(b8[e0], b8[e1], wc);
        uint8_t ca = (info.alpha_bits > 0) ? BC7Interp(a8[e0], a8[e1], wa) : 255;

        if (rotation == 1) std::swap(ca, cr);
        else if (rotation == 2) std::swap(ca, cg);
        else if (rotation == 3) std::swap(ca, cb);

        out_rgba[i * 4 + 0] = cr;
        out_rgba[i * 4 + 1] = cg;
        out_rgba[i * 4 + 2] = cb;
        out_rgba[i * 4 + 3] = ca;
    }
}

// ============================================================================
// ASTC 2D (4x4, 6x6, 8x8) — Void-Extent + BISE Weight-Grid Endpoint Decoder
// ============================================================================
float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

struct AstcIseSpec {
    int max_val; // range = max_val + 1
    int trits;   // 0 or 1
    int quints;  // 0 or 1
    int bits;    // 0..8
};

// ASTC BISE quantization levels (ranges 1..255)
constexpr AstcIseSpec kAstcIseTable[] = {
    {1, 0, 0, 1},   {2, 1, 0, 0},   {3, 0, 0, 2},   {4, 0, 1, 0},
    {5, 1, 0, 1},   {7, 0, 0, 3},   {9, 0, 1, 1},   {11, 1, 0, 2},
    {15, 0, 0, 4},  {19, 0, 1, 2},  {23, 1, 0, 3},  {31, 0, 0, 5},
    {39, 0, 1, 3},  {47, 1, 0, 4},  {63, 0, 0, 6},  {79, 0, 1, 4},
    {95, 1, 0, 5},  {127, 0, 0, 7}, {159, 0, 1, 5}, {191, 1, 0, 6},
    {255, 0, 0, 8}
};

int AstcIseBitCount(const AstcIseSpec& s, int count) {
    if (s.trits)  return (count * 8 + 4) / 5 + count * s.bits;
    if (s.quints) return (count * 7 + 2) / 3 + count * s.bits;
    return count * s.bits;
}

void DecodeAstcTritBlock(uint32_t T, uint8_t out_t[5]) {
    uint32_t C = 0;
    if (((T >> 2) & 7u) == 7u) {
        C = ((T >> 5) << 2) | (T & 3u);
        out_t[4] = 2;
        out_t[3] = 2;
    } else {
        C = T & 0x1Fu;
        if (((T >> 5) & 3u) == 3u) {
            out_t[4] = 2;
            out_t[3] = static_cast<uint8_t>((T >> 7) & 1u);
        } else {
            out_t[4] = static_cast<uint8_t>((T >> 7) & 1u);
            out_t[3] = static_cast<uint8_t>((T >> 5) & 3u);
        }
    }
    if ((C & 3u) == 3u) {
        out_t[2] = 2;
        out_t[1] = static_cast<uint8_t>((C >> 4) & 1u);
        uint8_t t0 = static_cast<uint8_t>((C >> 2) & 3u);
        out_t[0] = t0 > 2 ? 2 : t0;
    } else if (((C >> 2) & 3u) == 3u) {
        out_t[2] = 2;
        out_t[1] = 2;
        out_t[0] = static_cast<uint8_t>(C & 3u);
    } else {
        out_t[2] = static_cast<uint8_t>((C >> 4) & 1u);
        out_t[1] = static_cast<uint8_t>((C >> 2) & 3u);
        out_t[0] = static_cast<uint8_t>(C & 3u);
    }
}

void DecodeAstcQuintBlock(uint32_t Q, uint8_t out_q[3]) {
    uint32_t C = 0;
    if (((Q >> 1) & 3u) == 3u && ((Q >> 5) & 3u) == 0u) {
        uint8_t q2 = static_cast<uint8_t>(((Q & 1u) << 2) | ((Q >> 3) & 3u));
        out_q[2] = q2 > 4 ? 4 : q2;
        out_q[1] = 4;
        out_q[0] = 4;
        return;
    }
    if (((Q >> 1) & 3u) == 3u) {
        out_q[2] = 4;
        C = (((Q >> 3) & 3u) << 3) | ((~(Q >> 5) & 3u) << 1) | (Q & 1u);
    } else {
        out_q[2] = static_cast<uint8_t>((Q >> 5) & 3u);
        C = Q & 0x1Fu;
    }
    if ((C & 7u) == 5u) {
        out_q[1] = 4;
        out_q[0] = static_cast<uint8_t>((C >> 3) & 3u);
    } else {
        uint8_t q0 = static_cast<uint8_t>(C & 7u);
        out_q[0] = q0 > 4 ? 4 : q0;
        out_q[1] = static_cast<uint8_t>((C >> 3) & 3u);
    }
}

void DecodeAstcIseSequence(const BitReader128& br,
                           int bit_offset,
                           bool reversed,
                           const AstcIseSpec& spec,
                           int count,
                           uint8_t* out) {
    auto read_bits = [&](int off, int n) -> uint32_t {
        return reversed ? br.ReadRevAt(off, n) : br.PeekAt(off, n);
    };

    int pos = bit_offset;
    if (spec.trits == 0 && spec.quints == 0) {
        for (int i = 0; i < count; ++i) {
            out[i] = static_cast<uint8_t>(read_bits(pos, spec.bits));
            pos += spec.bits;
        }
        return;
    }

    if (spec.trits) {
        for (int base = 0; base < count; base += 5) {
            uint8_t m[5] = {};
            uint32_t T = 0;
            m[0] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            T |= read_bits(pos, 2); pos += 2;
            m[1] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            T |= read_bits(pos, 2) << 2; pos += 2;
            m[2] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            T |= read_bits(pos, 1) << 4; pos += 1;
            m[3] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            T |= read_bits(pos, 2) << 5; pos += 2;
            m[4] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            T |= read_bits(pos, 1) << 7; pos += 1;

            uint8_t t[5] = {};
            DecodeAstcTritBlock(T, t);
            for (int k = 0; k < 5 && base + k < count; ++k) {
                out[base + k] = static_cast<uint8_t>((t[k] << spec.bits) | m[k]);
            }
        }
    } else if (spec.quints) {
        for (int base = 0; base < count; base += 3) {
            uint8_t m[3] = {};
            uint32_t Q = 0;
            m[0] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            Q |= read_bits(pos, 3); pos += 3;
            m[1] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            Q |= read_bits(pos, 2) << 3; pos += 2;
            m[2] = static_cast<uint8_t>(read_bits(pos, spec.bits)); pos += spec.bits;
            Q |= read_bits(pos, 2) << 5; pos += 2;

            uint8_t q[3] = {};
            DecodeAstcQuintBlock(Q, q);
            for (int k = 0; k < 3 && base + k < count; ++k) {
                out[base + k] = static_cast<uint8_t>((q[k] << spec.bits) | m[k]);
            }
        }
    }
}

uint8_t AstcUnquantizeWeight(uint8_t val, int max_val) {
    if (max_val <= 0) return 0;
    int v = (static_cast<int>(val) * 64 + max_val / 2) / max_val;
    if (v > 64) v = 64;
    return static_cast<uint8_t>(v);
}

uint8_t AstcUnquantizeColor(uint8_t val, int max_val) {
    if (max_val <= 0) return 0;
    int v = (static_cast<int>(val) * 255 + max_val / 2) / max_val;
    return ClampU8(v);
}

void DecodeAstcEndpoints(int cem, const uint8_t* v, uint8_t e0[4], uint8_t e1[4]) {
    e0[0] = e0[1] = e0[2] = 0; e0[3] = 255;
    e1[0] = e1[1] = e1[2] = 255; e1[3] = 255;
    switch (cem) {
        case 0: // LDR Luminance Direct
            e0[0] = e0[1] = e0[2] = v[0]; e0[3] = 255;
            e1[0] = e1[1] = e1[2] = v[1]; e1[3] = 255;
            break;
        case 1: { // LDR Luminance Base+Offset
            int l0 = (v[0] >> 2) | (v[1] & 0xC0);
            int l1 = l0 + (v[1] & 0x3F);
            e0[0] = e0[1] = e0[2] = ClampU8(l0);
            e1[0] = e1[1] = e1[2] = ClampU8(l1);
            break;
        }
        case 4: // LDR Luminance+Alpha Direct
            e0[0] = e0[1] = e0[2] = v[0]; e0[3] = v[2];
            e1[0] = e1[1] = e1[2] = v[1]; e1[3] = v[3];
            break;
        case 6: { // LDR RGB Base+Scale
            e1[0] = v[0]; e1[1] = v[1]; e1[2] = v[2]; e1[3] = 255;
            e0[0] = static_cast<uint8_t>((v[0] * v[3]) >> 8);
            e0[1] = static_cast<uint8_t>((v[1] * v[3]) >> 8);
            e0[2] = static_cast<uint8_t>((v[2] * v[3]) >> 8);
            e0[3] = 255;
            break;
        }
        case 8: { // LDR RGB Direct
            int s0 = v[0] + v[2] + v[4];
            int s1 = v[1] + v[3] + v[5];
            if (s1 >= s0) {
                e0[0] = v[0]; e0[1] = v[2]; e0[2] = v[4]; e0[3] = 255;
                e1[0] = v[1]; e1[1] = v[3]; e1[2] = v[5]; e1[3] = 255;
            } else {
                e0[0] = static_cast<uint8_t>((v[1] + v[5]) >> 1);
                e0[1] = static_cast<uint8_t>((v[3] + v[5]) >> 1);
                e0[2] = v[5];
                e0[3] = 255;
                e1[0] = static_cast<uint8_t>((v[0] + v[4]) >> 1);
                e1[1] = static_cast<uint8_t>((v[2] + v[4]) >> 1);
                e1[2] = v[4];
                e1[3] = 255;
            }
            break;
        }
        case 10: { // LDR RGB Base+Scale + Two A
            e1[0] = v[0]; e1[1] = v[1]; e1[2] = v[2]; e1[3] = v[5];
            e0[0] = static_cast<uint8_t>((v[0] * v[3]) >> 8);
            e0[1] = static_cast<uint8_t>((v[1] * v[3]) >> 8);
            e0[2] = static_cast<uint8_t>((v[2] * v[3]) >> 8);
            e0[3] = v[4];
            break;
        }
        case 12: // LDR RGBA Direct
        default: {
            int s0 = v[0] + v[2] + v[4];
            int s1 = v[1] + v[3] + v[5];
            if (s1 >= s0) {
                e0[0] = v[0]; e0[1] = v[2]; e0[2] = v[4]; e0[3] = v[6];
                e1[0] = v[1]; e1[1] = v[3]; e1[2] = v[5]; e1[3] = v[7];
            } else {
                e0[0] = static_cast<uint8_t>((v[1] + v[5]) >> 1);
                e0[1] = static_cast<uint8_t>((v[3] + v[5]) >> 1);
                e0[2] = v[5];
                e0[3] = v[7];
                e1[0] = static_cast<uint8_t>((v[0] + v[4]) >> 1);
                e1[1] = static_cast<uint8_t>((v[2] + v[4]) >> 1);
                e1[2] = v[4];
                e1[3] = v[6];
            }
            break;
        }
    }
}

void DecodeAstcBlock(const uint8_t blk[16], int bw, int bh, uint8_t* out_rgba) {
    BitReader128 br(blk);
    uint32_t low9 = br.PeekAt(0, 9);

    // 1. Void-Extent Constant-Color Block (bits[8:0] == 0b111111100 = 0x1FC)
    if (low9 == 0x1FCu) {
        bool is_hdr = (br.PeekAt(9, 1) != 0);
        uint16_t r16 = ReadU16LE(blk + 8);
        uint16_t g16 = ReadU16LE(blk + 10);
        uint16_t b16 = ReadU16LE(blk + 12);
        uint16_t a16 = ReadU16LE(blk + 14);

        uint8_t r8, g8, b8, a8;
        if (!is_hdr) {
            r8 = static_cast<uint8_t>(r16 >> 8);
            g8 = static_cast<uint8_t>(g16 >> 8);
            b8 = static_cast<uint8_t>(b16 >> 8);
            a8 = static_cast<uint8_t>(a16 >> 8);
        } else {
            auto h2u8 = [](uint16_t h) -> uint8_t {
                float f = HalfToFloat(h);
                if (!std::isfinite(f)) return 0;
                return ClampU8(static_cast<int>(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f)));
            };
            r8 = h2u8(r16);
            g8 = h2u8(g16);
            b8 = h2u8(b16);
            a8 = h2u8(a16);
        }

        const int total = bw * bh;
        for (int i = 0; i < total; ++i) {
            out_rgba[i * 4 + 0] = r8;
            out_rgba[i * 4 + 1] = g8;
            out_rgba[i * 4 + 2] = b8;
            out_rgba[i * 4 + 3] = a8;
        }
        return;
    }

    // 2. Weight-Grid Block Mode decoding (bits [10:0])
    uint32_t bm = br.PeekAt(0, 11);
    int grid_w = 0, grid_h = 0;
    int R = 0;
    int H = 0;
    int D = 0;

    if ((bm & 3u) != 0) {
        D = static_cast<int>((bm >> 10) & 1u);
        H = static_cast<int>((bm >> 9) & 1u);
        R = static_cast<int>(((bm & 3u) << 1) | ((bm >> 4) & 1u));
        int A = static_cast<int>((bm >> 5) & 3u);
        int B = static_cast<int>((bm >> 7) & 3u);
        switch ((bm >> 2) & 3u) {
            case 0: grid_w = B + 4; grid_h = A + 2; break;
            case 1: grid_w = B + 8; grid_h = A + 2; break;
            case 2: grid_w = A + 2; grid_h = B + 8; break;
            case 3:
                if ((bm & 0x100u) == 0) {
                    grid_w = A + 2; grid_h = ((bm >> 7) & 1) + 6;
                } else {
                    grid_w = ((bm >> 7) & 1) + 2; grid_h = A + 2;
                }
                break;
        }
    } else {
        uint32_t b32 = (bm >> 2) & 3u;
        uint32_t b87 = (bm >> 7) & 3u;
        if (b32 == 0) {
            // Invalid/reserved block mode -> fill magenta error fallback
            for (int i = 0; i < bw * bh; ++i) {
                out_rgba[i * 4 + 0] = 255; out_rgba[i * 4 + 1] = 0;
                out_rgba[i * 4 + 2] = 255; out_rgba[i * 4 + 3] = 255;
            }
            return;
        }
        R = static_cast<int>((b32 << 1) | ((bm >> 4) & 1u));
        int A = static_cast<int>((bm >> 5) & 3u);
        if (b87 == 0) {
            D = static_cast<int>((bm >> 10) & 1u); H = static_cast<int>((bm >> 9) & 1u);
            grid_w = 12; grid_h = A + 2;
        } else if (b87 == 1) {
            D = static_cast<int>((bm >> 10) & 1u); H = static_cast<int>((bm >> 9) & 1u);
            grid_w = A + 2; grid_h = 12;
        } else if (b87 == 2) {
            int B = static_cast<int>((bm >> 9) & 3u);
            D = 0; H = 0;
            grid_w = A + 6; grid_h = B + 6;
        } else {
            D = static_cast<int>((bm >> 10) & 1u); H = static_cast<int>((bm >> 9) & 1u);
            if (A == 0) { grid_w = 6; grid_h = 10; }
            else if (A == 1) { grid_w = 10; grid_h = 6; }
            else {
                for (int i = 0; i < bw * bh; ++i) {
                    out_rgba[i * 4 + 0] = 255; out_rgba[i * 4 + 1] = 0;
                    out_rgba[i * 4 + 2] = 255; out_rgba[i * 4 + 3] = 255;
                }
                return;
            }
        }
    }

    if (grid_w <= 0 || grid_h <= 0 || grid_w > bw || grid_h > bh || R < 2 || R > 7) {
        for (int i = 0; i < bw * bh; ++i) {
            out_rgba[i * 4 + 0] = 0; out_rgba[i * 4 + 1] = 0;
            out_rgba[i * 4 + 2] = 0; out_rgba[i * 4 + 3] = 255;
        }
        return;
    }

    // Weight BISE spec index: (H * 6 + (R - 2)) indexes directly into kAstcIseTable[0..11]
    const int weight_ise_idx = H * 6 + (R - 2);
    const AstcIseSpec& weight_spec = kAstcIseTable[weight_ise_idx];
    const int num_planes = D ? 2 : 1;
    const int num_weights = grid_w * grid_h * num_planes;
    const int weight_bits = AstcIseBitCount(weight_spec, num_weights);
    if (weight_bits > 96 || num_weights > 64) {
        for (int i = 0; i < bw * bh; ++i) {
            out_rgba[i * 4 + 0] = 0; out_rgba[i * 4 + 1] = 0;
            out_rgba[i * 4 + 2] = 0; out_rgba[i * 4 + 3] = 255;
        }
        return;
    }

    uint8_t raw_weights[64] = {};
    DecodeAstcIseSequence(br, 0, true, weight_spec, num_weights, raw_weights);

    uint8_t grid_w0[64] = {};
    uint8_t grid_w1[64] = {};
    for (int i = 0; i < grid_w * grid_h; ++i) {
        if (D) {
            grid_w0[i] = AstcUnquantizeWeight(raw_weights[i * 2 + 0], weight_spec.max_val);
            grid_w1[i] = AstcUnquantizeWeight(raw_weights[i * 2 + 1], weight_spec.max_val);
        } else {
            grid_w0[i] = AstcUnquantizeWeight(raw_weights[i], weight_spec.max_val);
            grid_w1[i] = grid_w0[i];
        }
    }

    // Partition count & Color Endpoint Mode
    int part_count = static_cast<int>(br.PeekAt(11, 2)) + 1;
    int cem = 0;
    int ep_bit_pos = 13;
    int dual_comp = -1;
    int config_bits = 17;

    if (part_count == 1) {
        cem = static_cast<int>(br.PeekAt(13, 4));
        ep_bit_pos = 17;
        config_bits = 17;
    } else {
        // Multi-partition: 10-bit partition seed + 6-bit CEM
        uint32_t cem_hdr = br.PeekAt(23, 6);
        if ((cem_hdr & 3u) == 0) {
            cem = static_cast<int>((cem_hdr >> 2) & 0xFu);
            ep_bit_pos = 29;
            config_bits = 29;
        } else {
            int base_class = static_cast<int>((cem_hdr & 3u) - 1);
            cem = base_class * 4;
            ep_bit_pos = 29;
            config_bits = 29;
        }
    }
    if (D) {
        dual_comp = static_cast<int>(br.PeekAt(128 - weight_bits - 2, 2));
        config_bits += 2;
    }

    int color_vals_per_part = ((cem >> 2) + 1) * 2;
    int total_color_vals = color_vals_per_part * part_count;
    int avail_color_bits = 128 - weight_bits - config_bits;

    // Pick largest BISE range that fits in avail_color_bits
    int color_ise_idx = 0;
    constexpr int kNumIse = static_cast<int>(sizeof(kAstcIseTable) / sizeof(kAstcIseTable[0]));
    for (int i = kNumIse - 1; i >= 0; --i) {
        if (AstcIseBitCount(kAstcIseTable[i], total_color_vals) <= avail_color_bits) {
            color_ise_idx = i;
            break;
        }
    }

    uint8_t raw_colors[32] = {};
    if (total_color_vals > 0 && total_color_vals <= 32 && avail_color_bits > 0) {
        DecodeAstcIseSequence(br, ep_bit_pos, false, kAstcIseTable[color_ise_idx], total_color_vals, raw_colors);
        for (int i = 0; i < total_color_vals; ++i) {
            raw_colors[i] = AstcUnquantizeColor(raw_colors[i], kAstcIseTable[color_ise_idx].max_val);
        }
    }

    uint8_t ep0[4], ep1[4];
    DecodeAstcEndpoints(cem, raw_colors, ep0, ep1);

    // Bilinear infill of weights from (grid_w x grid_h) to (bw x bh)
    const int Ds = (bw > 1) ? ((1024 + bw / 2) / (bw - 1)) : 0;
    const int Dt = (bh > 1) ? ((1024 + bh / 2) / (bh - 1)) : 0;

    auto sample_grid = [&](const uint8_t* grid, int x, int y) -> uint8_t {
        if (grid_w == bw && grid_h == bh) {
            return grid[y * grid_w + x];
        }
        int cs = Ds * x;
        int ct = Dt * y;
        int gs = (cs * (grid_w - 1) + 32) >> 6;
        int gt = (ct * (grid_h - 1) + 32) >> 6;
        int js = gs >> 4;
        int fs = gs & 15;
        int jt = gt >> 4;
        int ft = gt & 15;

        int js1 = std::min(js + 1, grid_w - 1);
        int jt1 = std::min(jt + 1, grid_h - 1);
        int w11 = (fs * ft + 8) >> 4;
        int w10 = ft - w11;
        int w01 = fs - w11;
        int w00 = 16 - fs - ft + w11;

        int p00 = grid[jt * grid_w + js];
        int p01 = grid[jt * grid_w + js1];
        int p10 = grid[jt1 * grid_w + js];
        int p11 = grid[jt1 * grid_w + js1];
        int val = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
        return static_cast<uint8_t>(std::clamp(val, 0, 64));
    };

    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            uint8_t w0 = sample_grid(grid_w0, x, y);
            uint8_t w1 = D ? sample_grid(grid_w1, x, y) : w0;
            int idx = (y * bw + x) * 4;
            for (int c = 0; c < 4; ++c) {
                uint8_t w = (D && c == dual_comp) ? w1 : w0;
                out_rgba[idx + c] = static_cast<uint8_t>((ep0[c] * (64 - w) + ep1[c] * w + 32) >> 6);
            }
        }
    }
}

} // namespace

bool GetCompressedFormatBlockInfo(ECompressedTexFormat fmt, int& out_block_w, int& out_block_h, size_t& out_block_bytes) {
    switch (fmt) {
        case ECompressedTexFormat::BC1_DXT1: out_block_w = 4; out_block_h = 4; out_block_bytes = 8;  return true;
        case ECompressedTexFormat::BC4_ATI1: out_block_w = 4; out_block_h = 4; out_block_bytes = 8;  return true;
        case ECompressedTexFormat::BC3_DXT5: out_block_w = 4; out_block_h = 4; out_block_bytes = 16; return true;
        case ECompressedTexFormat::BC5_ATI2: out_block_w = 4; out_block_h = 4; out_block_bytes = 16; return true;
        case ECompressedTexFormat::BC7:      out_block_w = 4; out_block_h = 4; out_block_bytes = 16; return true;
        case ECompressedTexFormat::ASTC_4x4: out_block_w = 4; out_block_h = 4; out_block_bytes = 16; return true;
        case ECompressedTexFormat::ASTC_6x6: out_block_w = 6; out_block_h = 6; out_block_bytes = 16; return true;
        case ECompressedTexFormat::ASTC_8x8: out_block_w = 8; out_block_h = 8; out_block_bytes = 16; return true;
        case ECompressedTexFormat::Unknown:
        default:
            out_block_w = 0; out_block_h = 0; out_block_bytes = 0;
            return false;
    }
}

bool DecodeCompressedTextureToRGBA8(ECompressedTexFormat fmt,
                                    int width,
                                    int height,
                                    const uint8_t* src,
                                    size_t src_size,
                                    std::vector<uint8_t>& out_rgba8) {
    if (width <= 0 || height <= 0 || !src) {
        return false;
    }
    int bw = 0, bh = 0;
    size_t block_bytes = 0;
    if (!GetCompressedFormatBlockInfo(fmt, bw, bh, block_bytes)) {
        return false;
    }

    const size_t blocks_x = static_cast<size_t>((width + bw - 1) / bw);
    const size_t blocks_y = static_cast<size_t>((height + bh - 1) / bh);
    const size_t required_bytes = blocks_x * blocks_y * block_bytes;
    if (src_size < required_bytes) {
        return false;
    }

    out_rgba8.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    const size_t stride_bytes = static_cast<size_t>(width) * 4u;
    const size_t grain = std::max<size_t>(1, blocks_y / 16);

    JobSystem::Get().ParallelFor(blocks_y, grain, [&](size_t by_begin, size_t by_end) {
        uint8_t tile[8 * 8 * 4]; // fits up to 8x8 RGBA8 blocks
        for (size_t by = by_begin; by < by_end; ++by) {
            const int dst_y0 = static_cast<int>(by) * bh;
            const int copy_h = std::min(bh, height - dst_y0);

            for (size_t bx = 0; bx < blocks_x; ++bx) {
                const uint8_t* blk = src + (by * blocks_x + bx) * block_bytes;
                switch (fmt) {
                    case ECompressedTexFormat::BC1_DXT1: DecodeBC1Block(blk, tile, true); break;
                    case ECompressedTexFormat::BC3_DXT5: DecodeBC3Block(blk, tile); break;
                    case ECompressedTexFormat::BC4_ATI1: DecodeBC4Block(blk, tile); break;
                    case ECompressedTexFormat::BC5_ATI2: DecodeBC5Block(blk, tile); break;
                    case ECompressedTexFormat::BC7:      DecodeBC7Block(blk, tile); break;
                    case ECompressedTexFormat::ASTC_4x4: DecodeAstcBlock(blk, 4, 4, tile); break;
                    case ECompressedTexFormat::ASTC_6x6: DecodeAstcBlock(blk, 6, 6, tile); break;
                    case ECompressedTexFormat::ASTC_8x8: DecodeAstcBlock(blk, 8, 8, tile); break;
                    default: break;
                }

                const int dst_x0 = static_cast<int>(bx) * bw;
                const int copy_w = std::min(bw, width - dst_x0);
                for (int ty = 0; ty < copy_h; ++ty) {
                    uint8_t* dst_row = out_rgba8.data() + static_cast<size_t>(dst_y0 + ty) * stride_bytes + static_cast<size_t>(dst_x0) * 4u;
                    const uint8_t* src_row = tile + static_cast<size_t>(ty * bw) * 4u;
                    std::memcpy(dst_row, src_row, static_cast<size_t>(copy_w) * 4u);
                }
            }
        }
    });

    return true;
}

std::vector<MipLevelRGBA8> GenerateMipChainRGBA8(int width, int height, const uint8_t* base_rgba8) {
    std::vector<MipLevelRGBA8> chain;
    if (width <= 0 || height <= 0 || !base_rgba8) {
        return chain;
    }

    MipLevelRGBA8 mip0;
    mip0.width = width;
    mip0.height = height;
    mip0.pixels.assign(base_rgba8, base_rgba8 + static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    chain.push_back(std::move(mip0));

    while (chain.back().width > 1 || chain.back().height > 1) {
        const MipLevelRGBA8& prev = chain.back();
        const int pw = prev.width;
        const int ph = prev.height;
        const int nw = std::max(1, pw / 2);
        const int nh = std::max(1, ph / 2);

        MipLevelRGBA8 next;
        next.width = nw;
        next.height = nh;
        next.pixels.resize(static_cast<size_t>(nw) * static_cast<size_t>(nh) * 4u);

        const uint8_t* src = prev.pixels.data();
        uint8_t* dst = next.pixels.data();
        const size_t grain = std::max<size_t>(16, static_cast<size_t>(nh) / 8);

        JobSystem::Get().ParallelFor(static_cast<size_t>(nh), grain, [&](size_t y_begin, size_t y_end) {
            for (size_t y = y_begin; y < y_end; ++y) {
                const int sy0 = std::min(static_cast<int>(y * 2), ph - 1);
                const int sy1 = std::min(static_cast<int>(y * 2 + 1), ph - 1);
                const uint8_t* row0 = src + static_cast<size_t>(sy0) * static_cast<size_t>(pw) * 4u;
                const uint8_t* row1 = src + static_cast<size_t>(sy1) * static_cast<size_t>(pw) * 4u;
                uint8_t* out_row = dst + y * static_cast<size_t>(nw) * 4u;

                for (int x = 0; x < nw; ++x) {
                    const int sx0 = std::min(x * 2, pw - 1);
                    const int sx1 = std::min(x * 2 + 1, pw - 1);
                    const uint8_t* p00 = row0 + static_cast<size_t>(sx0) * 4u;
                    const uint8_t* p01 = row0 + static_cast<size_t>(sx1) * 4u;
                    const uint8_t* p10 = row1 + static_cast<size_t>(sx0) * 4u;
                    const uint8_t* p11 = row1 + static_cast<size_t>(sx1) * 4u;

                    out_row[x * 4 + 0] = static_cast<uint8_t>((p00[0] + p01[0] + p10[0] + p11[0] + 2) >> 2);
                    out_row[x * 4 + 1] = static_cast<uint8_t>((p00[1] + p01[1] + p10[1] + p11[1] + 2) >> 2);
                    out_row[x * 4 + 2] = static_cast<uint8_t>((p00[2] + p01[2] + p10[2] + p11[2] + 2) >> 2);
                    out_row[x * 4 + 3] = static_cast<uint8_t>((p00[3] + p01[3] + p10[3] + p11[3] + 2) >> 2);
                }
            }
        });

        chain.push_back(std::move(next));
    }

    return chain;
}

bool DecodePngToRGBA8(const uint8_t* png_bytes,
                      size_t png_size,
                      int& out_width,
                      int& out_height,
                      std::vector<uint8_t>& out_rgba8) {
    out_width = 0;
    out_height = 0;
    out_rgba8.clear();
    if (!png_bytes || png_size < 33u) return false;

    static constexpr uint8_t kPngSig[8] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    if (std::memcmp(png_bytes, kPngSig, 8) != 0) return false;

    auto readBE32 = [](const uint8_t* p) -> uint32_t {
        return (static_cast<uint32_t>(p[0]) << 24) |
               (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8) |
               static_cast<uint32_t>(p[3]);
    };

    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, comp_method = 0, filter_method = 0, interlace = 0;
    bool got_ihdr = false;
    std::vector<uint8_t> plte;
    std::vector<uint8_t> trns;
    std::vector<uint8_t> idat;
    idat.reserve(png_size);

    size_t pos = 8u;
    while (pos + 12u <= png_size) {
        uint32_t clen = readBE32(png_bytes + pos);
        const uint8_t* ctype = png_bytes + pos + 4u;
        pos += 8u;
        if (clen > png_size - pos || pos + clen + 4u > png_size) break;
        const uint8_t* cdata = png_bytes + pos;

        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (clen < 13u) return false;
            width = readBE32(cdata + 0);
            height = readBE32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            comp_method = cdata[10];
            filter_method = cdata[11];
            interlace = cdata[12];
            got_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            plte.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "tRNS", 4) == 0) {
            trns.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += clen + 4u; // payload + CRC32
    }

    if (!got_ihdr || width == 0 || height == 0 || width > 16384u || height > 16384u) return false;
    if (comp_method != 0 || filter_method != 0 || interlace != 0) return false;
    if (idat.empty()) return false;

    int channels = 0;
    switch (color_type) {
        case 0: channels = 1; break; // Grayscale
        case 2: channels = 3; break; // RGB
        case 3: channels = 1; break; // Indexed
        case 4: channels = 2; break; // Grayscale + Alpha
        case 6: channels = 4; break; // RGBA
        default: return false;
    }
    if (color_type == 3) {
        if (bit_depth != 1 && bit_depth != 2 && bit_depth != 4 && bit_depth != 8) return false;
        if (plte.size() < 3u) return false;
    } else {
        if (bit_depth != 8 && bit_depth != 16) return false;
    }

    const size_t bits_per_pixel = static_cast<size_t>(channels) * static_cast<size_t>(bit_depth);
    const size_t row_bytes = (static_cast<size_t>(width) * bits_per_pixel + 7u) / 8u;
    const size_t filter_bpp = std::max<size_t>(1u, (bits_per_pixel + 7u) / 8u);
    const size_t expected_raw = (row_bytes + 1u) * static_cast<size_t>(height);

    std::vector<uint8_t> raw(expected_raw);
    z_stream zs{};
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(idat.data()));
    zs.avail_in = static_cast<uInt>(idat.size());
    zs.next_out = reinterpret_cast<Bytef*>(raw.data());
    zs.avail_out = static_cast<uInt>(raw.size());

    if (inflateInit(&zs) != Z_OK) return false;
    int zret = Z_OK;
    while (zret == Z_OK) {
        zret = inflate(&zs, Z_NO_FLUSH);
        if (zret == Z_STREAM_END) break;
        if (zret != Z_OK) break;
        if (zs.avail_out == 0) break;
    }
    size_t inflated_len = zs.total_out;
    inflateEnd(&zs);
    if ((zret != Z_STREAM_END && zret != Z_OK) || inflated_len < expected_raw) {
        return false;
    }

    auto paeth = [](int a, int b, int c) -> uint8_t {
        int p = a + b - c;
        int pa = std::abs(p - a);
        int pb = std::abs(p - b);
        int pc = std::abs(p - c);
        if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
        if (pb <= pc) return static_cast<uint8_t>(b);
        return static_cast<uint8_t>(c);
    };

    std::vector<uint8_t> recon(row_bytes * static_cast<size_t>(height));
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src_row = raw.data() + static_cast<size_t>(y) * (row_bytes + 1u);
        uint8_t ftype = src_row[0];
        const uint8_t* in_p = src_row + 1u;
        uint8_t* cur = recon.data() + static_cast<size_t>(y) * row_bytes;
        const uint8_t* prev = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1u) * row_bytes) : nullptr;

        switch (ftype) {
            case 0: // None
                std::memcpy(cur, in_p, row_bytes);
                break;
            case 1: // Sub
                for (size_t x = 0; x < row_bytes; ++x) {
                    uint8_t a = (x >= filter_bpp) ? cur[x - filter_bpp] : 0u;
                    cur[x] = static_cast<uint8_t>(in_p[x] + a);
                }
                break;
            case 2: // Up
                for (size_t x = 0; x < row_bytes; ++x) {
                    uint8_t b = prev ? prev[x] : 0u;
                    cur[x] = static_cast<uint8_t>(in_p[x] + b);
                }
                break;
            case 3: // Average
                for (size_t x = 0; x < row_bytes; ++x) {
                    int a = (x >= filter_bpp) ? cur[x - filter_bpp] : 0;
                    int b = prev ? prev[x] : 0;
                    cur[x] = static_cast<uint8_t>(in_p[x] + ((a + b) >> 1));
                }
                break;
            case 4: // Paeth
                for (size_t x = 0; x < row_bytes; ++x) {
                    int a = (x >= filter_bpp) ? cur[x - filter_bpp] : 0;
                    int b = prev ? prev[x] : 0;
                    int c = (prev && x >= filter_bpp) ? prev[x - filter_bpp] : 0;
                    cur[x] = static_cast<uint8_t>(in_p[x] + paeth(a, b, c));
                }
                break;
            default:
                return false;
        }
    }

    out_rgba8.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    const size_t stride = (bit_depth == 16) ? 2u : 1u;
    const size_t pal_entries = plte.size() / 3u;

    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src = recon.data() + static_cast<size_t>(y) * row_bytes;
        uint8_t* dst = out_rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t r = 0, g = 0, b = 0, a = 255u;
            if (color_type == 0) {
                uint8_t v = src[x * stride];
                r = g = b = v;
                if (trns.size() >= 2u && bit_depth == 8 && v == trns[1]) a = 0u;
            } else if (color_type == 2) {
                const uint8_t* p = src + x * 3u * stride;
                r = p[0];
                g = p[stride];
                b = p[2u * stride];
                if (trns.size() >= 6u && bit_depth == 8 && r == trns[1] && g == trns[3] && b == trns[5]) a = 0u;
            } else if (color_type == 3) {
                uint8_t idx = 0;
                if (bit_depth == 8) {
                    idx = src[x];
                } else {
                    size_t bit_pos = static_cast<size_t>(x) * bit_depth;
                    uint8_t byte_val = src[bit_pos >> 3u];
                    int shift = 8 - static_cast<int>(bit_depth) - static_cast<int>(bit_pos & 7u);
                    idx = static_cast<uint8_t>((byte_val >> shift) & ((1u << bit_depth) - 1u));
                }
                if (idx < pal_entries) {
                    r = plte[idx * 3u + 0u];
                    g = plte[idx * 3u + 1u];
                    b = plte[idx * 3u + 2u];
                    a = (idx < trns.size()) ? trns[idx] : 255u;
                }
            } else if (color_type == 4) {
                const uint8_t* p = src + x * 2u * stride;
                r = g = b = p[0];
                a = p[stride];
            } else if (color_type == 6) {
                const uint8_t* p = src + x * 4u * stride;
                r = p[0];
                g = p[stride];
                b = p[2u * stride];
                a = p[3u * stride];
            }
            dst[x * 4u + 0u] = r;
            dst[x * 4u + 1u] = g;
            dst[x * 4u + 2u] = b;
            dst[x * 4u + 3u] = a;
        }
    }

    out_width = static_cast<int>(width);
    out_height = static_cast<int>(height);
    return true;
}

// ============================================================================
// Fast Parallel GPU Block-Compressed Texture Encoders (BC1 / BC3 / BC7 Mode 6)
// ============================================================================
namespace {

static inline uint16_t PackRGB565(uint8_t r, uint8_t g, uint8_t b) {
    return static_cast<uint16_t>(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
}

static inline void UnpackRGB565(uint16_t c, int& r, int& g, int& b) {
    int r5 = (c >> 11) & 31;
    int g6 = (c >> 5) & 63;
    int b5 = c & 31;
    r = (r5 << 3) | (r5 >> 2);
    g = (g6 << 2) | (g6 >> 4);
    b = (b5 << 3) | (b5 >> 2);
}

static inline void EncodeBC1Block(const uint8_t block_rgba[64], uint8_t out[8]) {
    // Min/max bounding box with 1/16 inset (fast high-quality endpoints)
    int min_r = 255, min_g = 255, min_b = 255;
    int max_r = 0, max_g = 0, max_b = 0;
    for (int i = 0; i < 16; ++i) {
        int r = block_rgba[i * 4 + 0];
        int g = block_rgba[i * 4 + 1];
        int b = block_rgba[i * 4 + 2];
        if (r < min_r) min_r = r; if (r > max_r) max_r = r;
        if (g < min_g) min_g = g; if (g > max_g) max_g = g;
        if (b < min_b) min_b = b; if (b > max_b) max_b = b;
    }
    int dr = (max_r - min_r) >> 4;
    int dg = (max_g - min_g) >> 4;
    int db = (max_b - min_b) >> 4;
    min_r = std::min(255, min_r + dr); max_r = std::max(0, max_r - dr);
    min_g = std::min(255, min_g + dg); max_g = std::max(0, max_g - dg);
    min_b = std::min(255, min_b + db); max_b = std::max(0, max_b - db);

    uint16_t c0 = PackRGB565(static_cast<uint8_t>(max_r), static_cast<uint8_t>(max_g), static_cast<uint8_t>(max_b));
    uint16_t c1 = PackRGB565(static_cast<uint8_t>(min_r), static_cast<uint8_t>(min_g), static_cast<uint8_t>(min_b));
    if (c0 < c1) std::swap(c0, c1);

    int pal[4][3];
    UnpackRGB565(c0, pal[0][0], pal[0][1], pal[0][2]);
    UnpackRGB565(c1, pal[1][0], pal[1][1], pal[1][2]);
    if (c0 == c1) {
        // Constant color block: ensure 4-color mode isn't needed; index 0 for all pixels
        out[0] = static_cast<uint8_t>(c0 & 0xFF);
        out[1] = static_cast<uint8_t>((c0 >> 8) & 0xFF);
        out[2] = static_cast<uint8_t>(c1 & 0xFF);
        out[3] = static_cast<uint8_t>((c1 >> 8) & 0xFF);
        out[4] = out[5] = out[6] = out[7] = 0;
        return;
    }
    for (int k = 0; k < 3; ++k) {
        pal[2][k] = (2 * pal[0][k] + pal[1][k] + 1) / 3;
        pal[3][k] = (pal[0][k] + 2 * pal[1][k] + 1) / 3;
    }

    uint32_t indices = 0;
    for (int i = 0; i < 16; ++i) {
        int r = block_rgba[i * 4 + 0];
        int g = block_rgba[i * 4 + 1];
        int b = block_rgba[i * 4 + 2];
        int best = 0;
        int best_err = 0x7FFFFFFF;
        for (int p = 0; p < 4; ++p) {
            int er = r - pal[p][0], eg = g - pal[p][1], eb = b - pal[p][2];
            int err = er * er + eg * eg + eb * eb;
            if (err < best_err) { best_err = err; best = p; }
        }
        indices |= (static_cast<uint32_t>(best) << (i * 2));
    }
    out[0] = static_cast<uint8_t>(c0 & 0xFF);
    out[1] = static_cast<uint8_t>((c0 >> 8) & 0xFF);
    out[2] = static_cast<uint8_t>(c1 & 0xFF);
    out[3] = static_cast<uint8_t>((c1 >> 8) & 0xFF);
    out[4] = static_cast<uint8_t>((indices >> 0) & 0xFF);
    out[5] = static_cast<uint8_t>((indices >> 8) & 0xFF);
    out[6] = static_cast<uint8_t>((indices >> 16) & 0xFF);
    out[7] = static_cast<uint8_t>((indices >> 24) & 0xFF);
}

static inline void EncodeBC3AlphaBlock(const uint8_t block_rgba[64], uint8_t out[8]) {
    uint8_t min_a = 255, max_a = 0;
    for (int i = 0; i < 16; ++i) {
        uint8_t a = block_rgba[i * 4 + 3];
        if (a < min_a) min_a = a;
        if (a > max_a) max_a = a;
    }
    out[0] = max_a;
    out[1] = min_a;
    if (max_a == min_a) {
        out[2] = out[3] = out[4] = out[5] = out[6] = out[7] = 0;
        return;
    }
    int pal[8];
    pal[0] = max_a;
    pal[1] = min_a;
    for (int k = 1; k <= 6; ++k) {
        pal[k + 1] = ((7 - k) * max_a + k * min_a + 3) / 7;
    }
    uint64_t bits = 0;
    for (int i = 0; i < 16; ++i) {
        int a = block_rgba[i * 4 + 3];
        int best = 0, best_e = 9999;
        for (int p = 0; p < 8; ++p) {
            int e = std::abs(a - pal[p]);
            if (e < best_e) { best_e = e; best = p; }
        }
        bits |= (static_cast<uint64_t>(best) << (i * 3));
    }
    for (int b = 0; b < 6; ++b) {
        out[2 + b] = static_cast<uint8_t>((bits >> (b * 8)) & 0xFFu);
    }
}

// BC7 Mode 6 (1 subset, RGBA 7777 + 1 p-bit per endpoint = 8-bit effective, 4-bit indices!)
static inline void EncodeBC7Mode6Block(const uint8_t block_rgba[64], uint8_t out[16]) {
    int lo[4] = {255, 255, 255, 255};
    int hi[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        for (int c = 0; c < 4; ++c) {
            int v = block_rgba[i * 4 + c];
            if (v < lo[c]) lo[c] = v;
            if (v > hi[c]) hi[c] = v;
        }
    }
    // Quantize endpoints to 7-bit + 1-bit p-bit (total 8 bits -> near-lossless!)
    uint8_t e0[4], e1[4];
    uint8_t p0 = 0, p1 = 1;
    int p0_votes = 0, p1_votes = 0;
    for (int c = 0; c < 4; ++c) {
        e0[c] = static_cast<uint8_t>(lo[c] >> 1);
        e1[c] = static_cast<uint8_t>(hi[c] >> 1);
        p0_votes += (lo[c] & 1);
        p1_votes += (hi[c] & 1);
    }
    p0 = (p0_votes >= 2) ? 1u : 0u;
    p1 = (p1_votes >= 2) ? 1u : 0u;

    int ep0[4], ep1[4];
    for (int c = 0; c < 4; ++c) {
        ep0[c] = (e0[c] << 1) | p0;
        ep1[c] = (e1[c] << 1) | p1;
    }

    static constexpr int kWeights4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    uint8_t idx[16];
    for (int i = 0; i < 16; ++i) {
        int best = 0;
        int best_err = 0x7FFFFFFF;
        for (int k = 0; k < 16; ++k) {
            int w = kWeights4[k];
            int err = 0;
            for (int c = 0; c < 4; ++c) {
                int interp = ((64 - w) * ep0[c] + w * ep1[c] + 32) >> 6;
                int d = static_cast<int>(block_rgba[i * 4 + c]) - interp;
                err += d * d;
            }
            if (err < best_err) { best_err = err; best = k; }
        }
        idx[i] = static_cast<uint8_t>(best);
    }

    // BC7 anchor index 0 must have MSB == 0 (index < 8); swap endpoints & flip indices if needed
    if (idx[0] >= 8u) {
        for (int c = 0; c < 4; ++c) std::swap(e0[c], e1[c]);
        std::swap(p0, p1);
        for (int i = 0; i < 16; ++i) idx[i] = static_cast<uint8_t>(15u - idx[i]);
    }

    // Pack 128-bit BC7 Mode 6 block:
    // bits 0..6: mode 6 = 0b1000000 (6 zeros + 1 one = bit 6 set)
    // bits 7..62: R0(7), R1(7), G0(7), G1(7), B0(7), B1(7), A0(7), A1(7)
    // bits 63..64: p0(1), p1(1)
    // bits 65..127: idx[0](3 bits), idx[1..15](4 bits each = 60 bits) -> total 128 bits!
    uint64_t lo64 = 0, hi64 = 0;
    int bit_pos = 0;
    auto putBits = [&](uint32_t val, int nbits) {
        for (int b = 0; b < nbits; ++b) {
            uint64_t bit = (val >> b) & 1u;
            if (bit_pos < 64) lo64 |= (bit << bit_pos);
            else hi64 |= (bit << (bit_pos - 64));
            bit_pos++;
        }
    };
    putBits(1u << 6, 7); // Mode 6 header
    for (int c = 0; c < 4; ++c) {
        putBits(e0[c], 7);
        putBits(e1[c], 7);
    }
    putBits(p0, 1);
    putBits(p1, 1);
    putBits(idx[0] & 7u, 3);
    for (int i = 1; i < 16; ++i) putBits(idx[i] & 15u, 4);

    std::memcpy(out + 0, &lo64, 8);
    std::memcpy(out + 8, &hi64, 8);
}

static inline void GatherBlock4x4(const uint8_t* rgba8, int w, int h, int bx, int by, uint8_t block[64]) {
    for (int py = 0; py < 4; ++py) {
        int y = std::min(by * 4 + py, h - 1);
        for (int px = 0; px < 4; ++px) {
            int x = std::min(bx * 4 + px, w - 1);
            const uint8_t* s = rgba8 + (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            uint8_t* d = block + (py * 4 + px) * 4;
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        }
    }
}

} // namespace

bool EncodeRGBA8ToBC1(int width, int height, const uint8_t* rgba8, std::vector<uint8_t>& out_blocks) {
    if (!rgba8 || width <= 0 || height <= 0) return false;
    const int bcols = (width + 3) / 4;
    const int brows = (height + 3) / 4;
    out_blocks.resize(static_cast<size_t>(bcols) * static_cast<size_t>(brows) * 8u);
    JobSystem::Get().ParallelFor(static_cast<size_t>(brows), 4, [&](size_t r0, size_t r1) {
        uint8_t blk[64];
        for (size_t by = r0; by < r1; ++by) {
            for (int bx = 0; bx < bcols; ++bx) {
                GatherBlock4x4(rgba8, width, height, bx, static_cast<int>(by), blk);
                EncodeBC1Block(blk, out_blocks.data() + (by * static_cast<size_t>(bcols) + static_cast<size_t>(bx)) * 8u);
            }
        }
    });
    return true;
}

bool EncodeRGBA8ToBC3(int width, int height, const uint8_t* rgba8, std::vector<uint8_t>& out_blocks) {
    if (!rgba8 || width <= 0 || height <= 0) return false;
    const int bcols = (width + 3) / 4;
    const int brows = (height + 3) / 4;
    out_blocks.resize(static_cast<size_t>(bcols) * static_cast<size_t>(brows) * 16u);
    JobSystem::Get().ParallelFor(static_cast<size_t>(brows), 4, [&](size_t r0, size_t r1) {
        uint8_t blk[64];
        for (size_t by = r0; by < r1; ++by) {
            for (int bx = 0; bx < bcols; ++bx) {
                GatherBlock4x4(rgba8, width, height, bx, static_cast<int>(by), blk);
                uint8_t* dst = out_blocks.data() + (by * static_cast<size_t>(bcols) + static_cast<size_t>(bx)) * 16u;
                EncodeBC3AlphaBlock(blk, dst + 0);
                EncodeBC1Block(blk, dst + 8);
            }
        }
    });
    return true;
}

bool EncodeRGBA8ToBC7(int width, int height, const uint8_t* rgba8, std::vector<uint8_t>& out_blocks) {
    if (!rgba8 || width <= 0 || height <= 0) return false;
    const int bcols = (width + 3) / 4;
    const int brows = (height + 3) / 4;
    out_blocks.resize(static_cast<size_t>(bcols) * static_cast<size_t>(brows) * 16u);
    JobSystem::Get().ParallelFor(static_cast<size_t>(brows), 4, [&](size_t r0, size_t r1) {
        uint8_t blk[64];
        for (size_t by = r0; by < r1; ++by) {
            for (int bx = 0; bx < bcols; ++bx) {
                GatherBlock4x4(rgba8, width, height, bx, static_cast<int>(by), blk);
                EncodeBC7Mode6Block(blk, out_blocks.data() + (by * static_cast<size_t>(bcols) + static_cast<size_t>(bx)) * 16u);
            }
        }
    });
    return true;
}

bool BuildCompressedMipChain(ECompressedTexFormat fmt,
                             int width,
                             int height,
                             const uint8_t* base_rgba8,
                             std::vector<CompressedMipLevel>& out_mips) {
    out_mips.clear();
    if (!base_rgba8 || width <= 0 || height <= 0) return false;
    auto rgba_mips = GenerateMipChainRGBA8(width, height, base_rgba8);
    if (rgba_mips.empty()) return false;
    out_mips.reserve(rgba_mips.size());
    for (const auto& m : rgba_mips) {
        CompressedMipLevel cm;
        cm.width = m.width;
        cm.height = m.height;
        bool ok = false;
        if (fmt == ECompressedTexFormat::BC1_DXT1) {
            ok = EncodeRGBA8ToBC1(m.width, m.height, m.pixels.data(), cm.data);
        } else if (fmt == ECompressedTexFormat::BC3_DXT5) {
            ok = EncodeRGBA8ToBC3(m.width, m.height, m.pixels.data(), cm.data);
        } else if (fmt == ECompressedTexFormat::BC7) {
            ok = EncodeRGBA8ToBC7(m.width, m.height, m.pixels.data(), cm.data);
        }
        if (!ok) return false;
        out_mips.push_back(std::move(cm));
    }
    return true;
}

} // namespace ooovio
