// Clean-room C++20 VioLZ decompressor & ooovio FCompressedBuffer decoder.
// Bitstream decoding algorithms ported from MIT-licensed oozextract
// (https://github.com/lvlvllvlvllvlvl/oozextract, MIT License).

#include "ooovio/vio_lz.h"
#include "ooovio/job_system.h"
#include "ue/Hash/Blake3.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace ooovio {
namespace {

constexpr size_t kLargeBlock = 0x40000; // 256 KiB
constexpr size_t kHalfBlock  = 0x20000; // 128 KiB

inline uint32_t LoadBE32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  | static_cast<uint32_t>(p[3]);
}
inline uint64_t LoadBE64(const uint8_t* p) {
    return (static_cast<uint64_t>(LoadBE32(p)) << 32) | static_cast<uint64_t>(LoadBE32(p + 4));
}
inline uint32_t LoadBE24(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 16) | (static_cast<uint32_t>(p[1]) << 8) | static_cast<uint32_t>(p[2]);
}
inline uint32_t LoadBE16(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 8) | static_cast<uint32_t>(p[1]);
}
inline uint32_t LoadLE16(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}
inline uint32_t LoadLE24(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
}
inline uint32_t LoadLE32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint32_t LoadLE32Safe(const uint8_t* p, const uint8_t* end) {
    uint8_t tmp[4] = {0, 0, 0, 0};
    if (p < end) {
        size_t n = std::min<size_t>(4, static_cast<size_t>(end - p));
        std::memcpy(tmp, p, n);
    }
    return LoadLE32(tmp);
}
inline uint32_t LoadBE32Safe(const uint8_t* p, const uint8_t* end) {
    uint8_t tmp[4] = {0, 0, 0, 0};
    if (p < end) {
        size_t n = std::min<size_t>(4, static_cast<size_t>(end - p));
        std::memcpy(tmp, p, n);
    }
    return LoadBE32(tmp);
}
inline uint32_t RotL32(uint32_t v, unsigned n) {
    n &= 31u;
    return n ? ((v << n) | (v >> (32u - n))) : v;
}
inline int Clz32(uint32_t v) { return std::countl_zero(v); }
inline int Ctz32(uint32_t v) { return std::countr_zero(v); }
inline int Ilog2(int v) { return v > 0 ? (31 - std::countl_zero(static_cast<uint32_t>(v))) : 0; }
inline uint64_t Bswap64(uint64_t v) {
#ifdef _MSC_VER
    return _byteswap_uint64(v);
#else
    return __builtin_bswap64(v);
#endif
}

struct BitReader {
    const uint8_t* p = nullptr;
    const uint8_t* p_end = nullptr;
    uint32_t bits = 0;
    int bitpos = 24;

    void Refill() {
        while (bitpos > 0) {
            if (p < p_end) bits |= static_cast<uint32_t>(*p) << bitpos;
            bitpos -= 8;
            p += 1;
        }
    }
    void RefillBackwards() {
        while (bitpos > 0) {
            p -= 1;
            if (p >= p_end) bits |= static_cast<uint32_t>(*p) << bitpos;
            bitpos -= 8;
        }
    }
    bool ReadBit() {
        Refill();
        uint32_t r = bits >> 31;
        bits <<= 1;
        bitpos += 1;
        return r != 0;
    }
    bool ReadBitNoRefill() {
        uint32_t r = bits >> 31;
        bits <<= 1;
        bitpos += 1;
        return r != 0;
    }
    int ReadBitsNoRefill(int n) {
        uint32_t r = bits >> (32 - n);
        bits <<= n;
        bitpos += n;
        return static_cast<int>(r);
    }
    int ReadBitsNoRefillZero(int n) {
        uint32_t r = (bits >> 1) >> (31 - n);
        bits <<= n;
        bitpos += n;
        return static_cast<int>(r);
    }
    int ReadMoreThan24Bits(int n) {
        int rv;
        if (n <= 24) {
            rv = ReadBitsNoRefillZero(n);
        } else {
            rv = ReadBitsNoRefill(24) << (n - 24);
            Refill();
            rv += ReadBitsNoRefill(n - 24);
        }
        Refill();
        return rv;
    }
    int ReadMoreThan24BitsB(int n) {
        int rv;
        if (n <= 24) {
            rv = ReadBitsNoRefillZero(n);
        } else {
            rv = ReadBitsNoRefill(24) << (n - 24);
            RefillBackwards();
            rv += ReadBitsNoRefill(n - 24);
        }
        RefillBackwards();
        return rv;
    }
    int ReadDistance(int v) {
        uint32_t w, m, rv;
        int n;
        if (v < 0xF0) {
            n = (v >> 4) + 4;
            w = RotL32(bits | 1u, static_cast<unsigned>(n));
            bitpos += n;
            m = (2u << n) - 1u;
            bits = w & ~m;
            rv = ((w & m) << 4) + static_cast<uint32_t>(v & 0xF) - 248u;
        } else {
            n = v - 0xF0 + 4;
            w = RotL32(bits | 1u, static_cast<unsigned>(n));
            bitpos += n;
            m = (2u << n) - 1u;
            bits = w & ~m;
            rv = 8322816u + ((w & m) << 12);
            Refill();
            rv += bits >> 20;
            bitpos += 12;
            bits <<= 12;
        }
        Refill();
        return static_cast<int>(rv);
    }
    int ReadDistanceB(int v) {
        uint32_t w, m, rv;
        int n;
        if (v < 0xF0) {
            n = (v >> 4) + 4;
            w = RotL32(bits | 1u, static_cast<unsigned>(n));
            bitpos += n;
            m = (2u << n) - 1u;
            bits = w & ~m;
            rv = ((w & m) << 4) + static_cast<uint32_t>(v & 0xF) - 248u;
        } else {
            n = v - 0xF0 + 4;
            w = RotL32(bits | 1u, static_cast<unsigned>(n));
            bitpos += n;
            m = (2u << n) - 1u;
            bits = w & ~m;
            rv = 8322816u + ((w & m) << 12);
            RefillBackwards();
            rv += bits >> 20;
            bitpos += 12;
            bits <<= 12;
        }
        RefillBackwards();
        return static_cast<int>(rv);
    }
    int ReadLength() {
        int n = Clz32(bits);
        if (n > 12) return -1;
        bitpos += n;
        bits <<= n;
        Refill();
        n += 7;
        bitpos += n;
        uint32_t rv = (bits >> (32 - n)) - 64u;
        bits <<= n;
        Refill();
        return static_cast<int>(rv);
    }
    int ReadLengthB() {
        int n = Clz32(bits);
        if (n > 12) return -1;
        bitpos += n;
        bits <<= n;
        RefillBackwards();
        n += 7;
        bitpos += n;
        uint32_t rv = (bits >> (32 - n)) - 64u;
        bits <<= n;
        RefillBackwards();
        return static_cast<int>(rv);
    }
    size_t ReadFluff(int num_symbols) {
        if (num_symbols == 256) return 0;
        int x = 257 - num_symbols;
        if (x > num_symbols) x = num_symbols;
        x *= 2;
        int y = Ilog2(x - 1) + 1;
        uint32_t v = bits >> (32 - y);
        uint32_t z = (1u << y) - static_cast<uint32_t>(x);
        if ((v >> 1) >= z) {
            bits <<= y;
            bitpos += y;
            return static_cast<size_t>(v - z);
        } else {
            bits <<= (y - 1);
            bitpos += (y - 1);
            return static_cast<size_t>(v >> 1);
        }
    }
};

struct BitReader2 {
    const uint8_t* p = nullptr;
    const uint8_t* p_end = nullptr;
    uint32_t bitpos = 0;
};

struct HuffRange {
    uint16_t symbol = 0;
    uint16_t num = 0;
};

struct HuffRevLut {
    uint8_t bits2len[2048]{};
    uint8_t bits2sym[2048]{};
};

static constexpr size_t kBasePrefix[12] = {
    0x0, 0x0, 0x2, 0x6, 0xE, 0x1E, 0x3E, 0x7E, 0xFE, 0x1FE, 0x2FE, 0x3FE
};

static uint16_t Reverse16(uint16_t v) {
    v = static_cast<uint16_t>(((v & 0xAAAAu) >> 1) | ((v & 0x5555u) << 1));
    v = static_cast<uint16_t>(((v & 0xCCCCu) >> 2) | ((v & 0x3333u) << 2));
    v = static_cast<uint16_t>(((v & 0xF0F0u) >> 4) | ((v & 0x0F0Fu) << 4));
    return static_cast<uint16_t>((v >> 8) | (v << 8));
}

static bool MakeHuffLut(const size_t prefix_cur[12], const uint8_t syms[1280], HuffRevLut& out) {
    uint8_t tmp_len[2048]{};
    uint8_t tmp_sym[2048]{};
    size_t currslot = 0;
    for (int i = 1; i < 11; ++i) {
        size_t start = kBasePrefix[i];
        size_t cur = prefix_cur[i];
        if (cur < start) return false;
        size_t count = cur - start;
        if (count != 0) {
            size_t stepsize = size_t(1) << (11 - i);
            size_t num_to_set = count << (11 - i);
            if (currslot + num_to_set > 2048) return false;
            std::memset(tmp_len + currslot, i, num_to_set);
            for (size_t j = 0; j < count; ++j) {
                std::memset(tmp_sym + currslot + stepsize * j, syms[start + j], stepsize);
            }
            currslot += num_to_set;
        }
    }
    if (prefix_cur[11] < kBasePrefix[11]) return false;
    size_t count11 = prefix_cur[11] - kBasePrefix[11];
    if (currslot + count11 != 2048) return false;
    if (count11) {
        std::memset(tmp_len + currslot, 11, count11);
        std::memcpy(tmp_sym + currslot, syms + kBasePrefix[11], count11);
    }
    for (int i = 0; i < 2048; ++i) {
        size_t rev = static_cast<size_t>(Reverse16(static_cast<uint16_t>(i)) >> 5);
        out.bits2len[i] = tmp_len[rev];
        out.bits2sym[i] = tmp_sym[rev];
    }
    return true;
}

static bool HuffDecodeBytes3(const uint8_t* src, const uint8_t* src_mid, const uint8_t* src_end,
                             uint8_t* dst, uint8_t* dst_end, const HuffRevLut& lut) {
    if (src > src_mid || src_mid > src_end) return false;
    const uint8_t* src_mid_org = src_mid;
    uint32_t src_bits = 0, src_mid_bits = 0, src_end_bits = 0;
    int src_bitpos = 0, src_mid_bitpos = 0, src_end_bitpos = 0;

    if ((src_end - src_mid) >= 4 && (dst_end - dst) >= 6) {
        uint8_t* dst_fast_end = dst_end - 5;
        const uint8_t* src_fast_end = src_end - 4;

        while (dst < dst_fast_end && src <= src_mid && src_mid <= src_fast_end) {
            src_bits |= LoadLE32(src) << src_bitpos;
            src += (31 - src_bitpos) >> 3;

            src_end_bits |= LoadBE32(src_fast_end) << src_end_bitpos;
            src_fast_end -= (31 - src_end_bitpos) >> 3;

            src_mid_bits |= LoadLE32(src_mid) << src_mid_bitpos;
            src_mid += (31 - src_mid_bitpos) >> 3;

            src_bitpos |= 0x18;
            src_end_bitpos |= 0x18;
            src_mid_bitpos |= 0x18;

            size_t k;
            uint8_t n;

            k = src_bits & 0x7FFu; n = lut.bits2len[k]; src_bits >>= n; src_bitpos -= n; dst[0] = lut.bits2sym[k];
            k = src_end_bits & 0x7FFu; n = lut.bits2len[k]; src_end_bits >>= n; src_end_bitpos -= n; dst[1] = lut.bits2sym[k];
            k = src_mid_bits & 0x7FFu; n = lut.bits2len[k]; src_mid_bits >>= n; src_mid_bitpos -= n; dst[2] = lut.bits2sym[k];
            k = src_bits & 0x7FFu; n = lut.bits2len[k]; src_bits >>= n; src_bitpos -= n; dst[3] = lut.bits2sym[k];
            k = src_end_bits & 0x7FFu; n = lut.bits2len[k]; src_end_bits >>= n; src_end_bitpos -= n; dst[4] = lut.bits2sym[k];
            k = src_mid_bits & 0x7FFu; n = lut.bits2len[k]; src_mid_bits >>= n; src_mid_bitpos -= n; dst[5] = lut.bits2sym[k];
            dst += 6;
        }
        src -= (src_bitpos >> 3);
        src_bitpos &= 7;
        src_end = src_fast_end + 4 + (src_end_bitpos >> 3);
        src_end_bitpos &= 7;
        src_mid -= (src_mid_bitpos >> 3);
        src_mid_bitpos &= 7;
    }

    while (dst < dst_end) {
        if ((src_mid - src) <= 1) {
            if ((src_mid - src) == 1) src_bits |= static_cast<uint32_t>(*src) << src_bitpos;
        } else {
            src_bits |= LoadLE16(src) << src_bitpos;
        }
        size_t k = src_bits & 0x7FFu;
        uint8_t n = lut.bits2len[k];
        src_bitpos -= n;
        src_bits >>= n;
        *dst++ = lut.bits2sym[k];
        src += (7 - src_bitpos) >> 3;
        src_bitpos &= 7;

        if (dst < dst_end) {
            if ((src_end - src_mid) <= 1) {
                if ((src_end - src_mid) == 1) {
                    uint32_t mid = *src_mid;
                    src_end_bits |= mid << src_end_bitpos;
                    src_mid_bits |= mid << src_mid_bitpos;
                }
            } else {
                uint32_t v = LoadLE16(src_end - 2);
                src_end_bits |= (((v >> 8) | (v << 8)) & 0xFFFFu) << src_end_bitpos;
                src_mid_bits |= LoadLE16(src_mid) << src_mid_bitpos;
            }
            k = src_end_bits & 0x7FFu;
            *dst++ = lut.bits2sym[k];
            n = lut.bits2len[k];
            src_end_bitpos -= n;
            src_end_bits >>= n;
            src_end -= (7 - src_end_bitpos) >> 3;
            src_end_bitpos &= 7;

            if (dst < dst_end) {
                k = src_mid_bits & 0x7FFu;
                *dst++ = lut.bits2sym[k];
                n = lut.bits2len[k];
                src_mid_bitpos -= n;
                src_mid_bits >>= n;
                src_mid += (7 - src_mid_bitpos) >> 3;
                src_mid_bitpos &= 7;
            }
        }
        if (src > src_mid || src_mid > src_end) return false;
    }
    return src == src_mid_org && src_end == src_mid;
}

static bool DecodeGolombRiceLengths(uint8_t* dst, size_t dst_len, BitReader2& br) {
    static constexpr uint32_t kRiceBits2Val[256] = {
        0x80000000,0x00000007,0x10000006,0x00000006,0x20000005,0x00000105,0x10000005,0x00000005,
        0x30000004,0x00000204,0x10000104,0x00000104,0x20000004,0x00010004,0x10000004,0x00000004,
        0x40000003,0x00000303,0x10000203,0x00000203,0x20000103,0x00010103,0x10000103,0x00000103,
        0x30000003,0x00020003,0x10010003,0x00010003,0x20000003,0x01000003,0x10000003,0x00000003,
        0x50000002,0x00000402,0x10000302,0x00000302,0x20000202,0x00010202,0x10000202,0x00000202,
        0x30000102,0x00020102,0x10010102,0x00010102,0x20000102,0x01000102,0x10000102,0x00000102,
        0x40000002,0x00030002,0x10020002,0x00020002,0x20010002,0x01010002,0x10010002,0x00010002,
        0x30000002,0x02000002,0x11000002,0x01000002,0x20000002,0x00000012,0x10000002,0x00000002,
        0x60000001,0x00000501,0x10000401,0x00000401,0x20000301,0x00010301,0x10000301,0x00000301,
        0x30000201,0x00020201,0x10010201,0x00010201,0x20000201,0x01000201,0x10000201,0x00000201,
        0x40000101,0x00030101,0x10020101,0x00020101,0x20010101,0x01010101,0x10010101,0x00010101,
        0x30000101,0x02000101,0x11000101,0x01000101,0x20000101,0x00000111,0x10000101,0x00000101,
        0x50000001,0x00040001,0x10030001,0x00030001,0x20020001,0x01020001,0x10020001,0x00020001,
        0x30010001,0x02010001,0x11010001,0x01010001,0x20010001,0x00010011,0x10010001,0x00010001,
        0x40000001,0x03000001,0x12000001,0x02000001,0x21000001,0x01000011,0x11000001,0x01000001,
        0x30000001,0x00000021,0x10000011,0x00000011,0x20000001,0x00001001,0x10000001,0x00000001,
        0x70000000,0x00000600,0x10000500,0x00000500,0x20000400,0x00010400,0x10000400,0x00000400,
        0x30000300,0x00020300,0x10010300,0x00010300,0x20000300,0x01000300,0x10000300,0x00000300,
        0x40000200,0x00030200,0x10020200,0x00020200,0x20010200,0x01010200,0x10010200,0x00010200,
        0x30000200,0x02000200,0x11000200,0x01000200,0x20000200,0x00000210,0x10000200,0x00000200,
        0x50000100,0x00040100,0x10030100,0x00030100,0x20020100,0x01020100,0x10020100,0x00020100,
        0x30010100,0x02010100,0x11010100,0x01010100,0x20010100,0x00010110,0x10010100,0x00010100,
        0x40000100,0x03000100,0x12000100,0x02000100,0x21000100,0x01000110,0x11000100,0x01000100,
        0x30000100,0x00000120,0x10000110,0x00000110,0x20000100,0x00001100,0x10000100,0x00000100,
        0x60000000,0x00050000,0x10040000,0x00040000,0x20030000,0x01030000,0x10030000,0x00030000,
        0x30020000,0x02020000,0x11020000,0x01020000,0x20020000,0x00020010,0x10020000,0x00020000,
        0x40010000,0x03010000,0x12010000,0x02010000,0x21010000,0x01010010,0x11010000,0x01010000,
        0x30010000,0x00010020,0x10010010,0x00010010,0x20010000,0x00011000,0x10010000,0x00010000,
        0x50000000,0x04000000,0x13000000,0x03000000,0x22000000,0x02000010,0x12000000,0x02000000,
        0x31000000,0x01000020,0x11000010,0x01000010,0x21000000,0x01001000,0x11000000,0x01000000,
        0x40000000,0x00000030,0x10000020,0x00000020,0x20000010,0x00001010,0x10000010,0x00000010,
        0x30000000,0x00002000,0x10001000,0x00001000,0x20000000,0x00100000,0x10000000,0x00000000,
    };
    static constexpr uint8_t kRiceBits2Len[256] = {
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8,
    };

    const uint8_t* p = br.p;
    const uint8_t* p_end = br.p_end;
    if (p >= p_end) return false;
    int count = -static_cast<int>(br.bitpos);
    uint32_t v = static_cast<uint32_t>(*p++) & (255u >> br.bitpos);
    while (true) {
        if (v == 0) {
            count += 8;
        } else {
            uint32_t x = kRiceBits2Val[v];
            uint32_t lo = static_cast<uint32_t>(count) + (x & 0x0F0F0F0Fu);
            uint8_t lo_bytes[4];
            lo_bytes[0] = static_cast<uint8_t>(lo);
            lo_bytes[1] = static_cast<uint8_t>(lo >> 8);
            lo_bytes[2] = static_cast<uint8_t>(lo >> 16);
            lo_bytes[3] = static_cast<uint8_t>(lo >> 24);
            size_t len = std::min<size_t>(dst_len, 4);
            std::memcpy(dst, lo_bytes, len);
            if (dst_len > 4) {
                uint32_t hi = (x >> 4) & 0x0F0F0F0Fu;
                uint8_t hi_bytes[4] = {
                    static_cast<uint8_t>(hi), static_cast<uint8_t>(hi >> 8),
                    static_cast<uint8_t>(hi >> 16), static_cast<uint8_t>(hi >> 24)
                };
                std::memcpy(dst + 4, hi_bytes, std::min<size_t>(dst_len - 4, 4));
            }
            size_t step = kRiceBits2Len[v];
            if (dst_len <= step) {
                for (size_t k = dst_len; k < step; ++k) v &= (v - 1);
                break;
            }
            dst += step;
            dst_len -= step;
            count = static_cast<int>(x >> 28);
        }
        if (p >= p_end) return false;
        v = *p++;
    }
    uint32_t bitpos = 0;
    if ((v & 1u) == 0) {
        if (v == 0) return false;
        bitpos = 8u - static_cast<uint32_t>(Ctz32(v));
        p -= 1;
    }
    br.p = p;
    br.bitpos = bitpos;
    return true;
}

static bool DecodeGolombRiceBits(uint8_t* dst, size_t dst_len, size_t bitcount, BitReader2& br) {
    if (bitcount == 0) return true;
    const uint8_t* p = br.p;
    uint32_t bitpos = br.bitpos;
    size_t bits_required = static_cast<size_t>(bitpos) + bitcount * dst_len;
    size_t bytes_required = (bits_required + 7) >> 3;
    if (bytes_required >= static_cast<size_t>(br.p_end - p)) return false;

    br.p = p + (bits_required >> 3);
    br.bitpos = static_cast<uint32_t>(bits_required & 7);

    while (dst_len > 0) {
        uint64_t bits = 0;
        if (bitcount == 1) {
            bits = (LoadBE32Safe(p, br.p_end) >> (24 - bitpos)) & 0xFFu;
            p += 1;
            bits = (bits | (bits << 28)) & 0x0000000F0000000FULL;
            bits = (bits | (bits << 14)) & 0x0003000300030003ULL;
            bits = (bits | (bits << 7))  & 0x0101010101010101ULL;
        } else if (bitcount == 2) {
            bits = (LoadBE32Safe(p, br.p_end) >> (16 - bitpos)) & 0xFFFFu;
            p += 2;
            bits = (bits | (bits << 24)) & 0x000000FF000000FFULL;
            bits = (bits | (bits << 12)) & 0x000F000F000F000FULL;
            bits = (bits | (bits << 6))  & 0x0303030303030303ULL;
        } else if (bitcount == 3) {
            bits = (LoadBE32Safe(p, br.p_end) >> (8 - bitpos)) & 0xFFFFFFu;
            p += 3;
            bits = (bits | (bits << 20)) & 0x00000FFF00000FFFULL;
            bits = (bits | (bits << 10)) & 0x003F003F003F003FULL;
            bits = (bits | (bits << 5))  & 0x0707070707070707ULL;
        } else {
            return false;
        }
        uint64_t swapped = Bswap64(bits);
        uint64_t cur = 0;
        size_t len = std::min<size_t>(dst_len, 8);
        std::memcpy(&cur, dst, len);
        uint64_t out_v = (cur << bitcount) + swapped;
        std::memcpy(dst, &out_v, len);
        dst += len;
        dst_len -= len;
    }
    return true;
}

static bool ConvertToRanges(int num_symbols, size_t p, const uint8_t* syms, BitReader& bits,
                            std::vector<HuffRange>& ranges) {
    int sym_idx = 0;
    size_t symlen = static_cast<size_t>(num_symbols);
    if (p & 1) {
        bits.Refill();
        int v = syms[symlen++];
        if (v >= 8) return false;
        sym_idx = bits.ReadBitsNoRefill(v + 1) + (1 << (v + 1)) - 1;
    }
    int syms_used = 0;
    size_t num_ranges = p >> 1;
    ranges.clear();
    ranges.reserve(num_ranges + 1);
    for (size_t i = 0; i < num_ranges; ++i) {
        bits.Refill();
        int v = syms[symlen++];
        if (v >= 9) return false;
        int num = bits.ReadBitsNoRefillZero(v) + (1 << v);
        v = syms[symlen++];
        if (v >= 8) return false;
        int space = bits.ReadBitsNoRefill(v + 1) + (1 << (v + 1)) - 1;
        ranges.push_back({static_cast<uint16_t>(sym_idx), static_cast<uint16_t>(num)});
        syms_used += num;
        sym_idx += num + space;
    }
    if (sym_idx >= 256 || syms_used >= num_symbols || sym_idx + num_symbols - syms_used > 256) return false;
    ranges.push_back({static_cast<uint16_t>(sym_idx), static_cast<uint16_t>(num_symbols - syms_used)});
    return true;
}

static int HuffReadCodeLengthsOld(BitReader& bits, uint8_t syms[1280], size_t code_prefix[12]) {
    if (bits.ReadBitNoRefill()) {
        int sym = 0;
        int num_symbols = 0;
        int avg_bits_x4 = 32;
        int forced_bits = bits.ReadBitsNoRefill(2);
        uint32_t thres = 1u << (31 - (20 >> forced_bits));
        bool skip_initial_zeros = bits.ReadBit();
        while (sym != 256) {
            if (skip_initial_zeros) {
                skip_initial_zeros = false;
            } else {
                if ((bits.bits & 0xFF000000u) == 0) return -1;
                sym += bits.ReadBitsNoRefill(2 * (Clz32(bits.bits) + 1)) - 2 + 1;
                if (sym >= 256) break;
            }
            bits.Refill();
            if ((bits.bits & 0xFF000000u) == 0) return -1;
            int n = bits.ReadBitsNoRefill(2 * (Clz32(bits.bits) + 1)) - 2 + 1;
            if (sym + n > 256) return -1;
            bits.Refill();
            num_symbols += n;
            while (n > 0) {
                if (bits.bits < thres) return -1;
                int lz = Clz32(bits.bits);
                int v = bits.ReadBitsNoRefill(lz + forced_bits + 1) + ((lz - 1) << forced_bits);
                int codelen = (-(v & 1) ^ (v >> 1)) + ((avg_bits_x4 + 2) >> 2);
                if (codelen < 1 || codelen > 11) return -1;
                avg_bits_x4 = codelen + ((3 * avg_bits_x4 + 2) >> 2);
                bits.Refill();
                syms[code_prefix[codelen]++] = static_cast<uint8_t>(sym);
                sym += 1;
                n -= 1;
            }
        }
        if (sym != 256 || num_symbols < 2) return -1;
        return num_symbols;
    } else {
        int num_symbols = bits.ReadBitsNoRefill(8);
        if (num_symbols == 0) return -1;
        if (num_symbols == 1) {
            syms[0] = static_cast<uint8_t>(bits.ReadBitsNoRefill(8));
        } else {
            int codelen_bits = bits.ReadBitsNoRefill(3);
            if (codelen_bits > 4) return -1;
            for (int i = 0; i < num_symbols; ++i) {
                bits.Refill();
                uint8_t sym = static_cast<uint8_t>(bits.ReadBitsNoRefill(8));
                int codelen = bits.ReadBitsNoRefillZero(codelen_bits) + 1;
                if (codelen < 1 || codelen > 11) return -1;
                syms[code_prefix[codelen]++] = sym;
            }
        }
        return num_symbols;
    }
}

static int HuffReadCodeLengthsNew(BitReader& bits, uint8_t syms[1280], size_t code_prefix[12]) {
    int forced_bits = bits.ReadBitsNoRefill(2);
    int num_symbols = bits.ReadBitsNoRefill(8) + 1;
    size_t fluff = bits.ReadFluff(num_symbols);

    uint8_t code_len[512]{};
    BitReader2 br2;
    br2.bitpos = static_cast<uint32_t>((bits.bitpos - 24) & 7);
    br2.p_end = bits.p_end;
    br2.p = bits.p - ((24 - bits.bitpos + 7) >> 3);

    if (!DecodeGolombRiceLengths(code_len, static_cast<size_t>(num_symbols) + fluff, br2)) return -1;
    if (!DecodeGolombRiceBits(code_len, static_cast<size_t>(num_symbols), static_cast<size_t>(forced_bits), br2)) return -1;

    bits.bitpos = 24;
    bits.p = br2.p;
    bits.bits = 0;
    bits.Refill();
    bits.bits <<= br2.bitpos;
    bits.bitpos += static_cast<int>(br2.bitpos);

    int running_sum = 0x1E;
    for (int i = 0; i < num_symbols; ++i) {
        int v = code_len[i];
        v = (~(v & 1) + 1) ^ (v >> 1);
        int cl = v + (running_sum >> 2) + 1;
        if (cl < 1 || cl > 11) return -1;
        code_len[i] = static_cast<uint8_t>(cl);
        running_sum += v;
    }

    std::vector<HuffRange> ranges;
    if (!ConvertToRanges(num_symbols, fluff, code_len, bits, ranges)) return -1;

    size_t cp = 0;
    for (const auto& r : ranges) {
        int sym = r.symbol;
        for (size_t j = 0; j < r.num; ++j) {
            uint8_t cl = code_len[cp++];
            syms[code_prefix[cl]++] = static_cast<uint8_t>(sym++);
        }
    }
    return num_symbols;
}

// tANS decoder
struct TansLutEnt {
    uint32_t x = 0;
    uint8_t bits_x = 0;
    uint8_t symbol = 0;
    uint16_t w = 0;
};

struct TansData {
    uint32_t a_used = 0;
    uint32_t b_used = 0;
    uint8_t a[256]{};
    uint32_t b[256]{};
};

static bool TansDecodeTable(BitReader& bits, int l_bits, TansData& out) {
    out.a_used = 0;
    out.b_used = 0;
    bits.Refill();
    if (bits.ReadBitNoRefill()) {
        int q = bits.ReadBitsNoRefill(3);
        int num_symbols = bits.ReadBitsNoRefill(8) + 1;
        if (num_symbols < 2) return false;
        size_t fluff = bits.ReadFluff(num_symbols);
        uint8_t rice[528]{};

        BitReader2 br2;
        br2.p = bits.p - ((24 - bits.bitpos + 7) >> 3);
        br2.p_end = bits.p_end;
        br2.bitpos = static_cast<uint32_t>((bits.bitpos - 24) & 7);

        if (!DecodeGolombRiceLengths(rice, static_cast<size_t>(num_symbols) + fluff, br2)) return false;

        bits.bitpos = 24;
        bits.p = br2.p;
        bits.bits = 0;
        bits.Refill();
        bits.bits <<= br2.bitpos;
        bits.bitpos += static_cast<int>(br2.bitpos);

        std::vector<HuffRange> ranges;
        if (!ConvertToRanges(num_symbols, fluff, rice, bits, ranges)) return false;

        bits.Refill();
        int l = 1 << l_bits;
        size_t rice_idx = 0;
        int average = 6;
        int somesum = 0;

        for (const auto& ri : ranges) {
            int symbol = ri.symbol;
            for (int j = 0; j < ri.num; ++j) {
                bits.Refill();
                int nextra = rice[rice_idx++] + q;
                if (nextra > 15) return false;
                int v = bits.ReadBitsNoRefillZero(nextra) + (1 << nextra) - (1 << q);
                int avg4 = average >> 2;
                int limit = 2 * avg4;
                if (v <= limit) {
                    v = avg4 + (static_cast<int>(static_cast<uint32_t>(v) >> 1) ^ -(v & 1));
                }
                if (limit > v) limit = v;
                v += 1;
                average += limit - avg4;
                if (v == 1) out.a[out.a_used++] = static_cast<uint8_t>(symbol);
                else if (v >= 2) out.b[out.b_used++] = static_cast<uint32_t>((symbol << 16) + v);
                somesum += v;
                symbol += 1;
            }
        }
        return somesum == l;
    } else {
        bool seen[256]{};
        int l = 1 << l_bits;
        int count = bits.ReadBitsNoRefill(3) + 1;
        int bits_per_sym = Ilog2(l_bits) + 1;
        int max_delta_bits = bits.ReadBitsNoRefill(bits_per_sym);
        if (max_delta_bits == 0 || max_delta_bits > l_bits) return false;

        int weight = 0;
        int total_weights = 0;
        for (int i = 0; i < count; ++i) {
            bits.Refill();
            int sym = bits.ReadBitsNoRefill(8);
            if (seen[sym]) return false;
            int delta = bits.ReadBitsNoRefill(max_delta_bits);
            weight += delta;
            if (weight == 0) return false;
            seen[sym] = true;
            if (weight == 1) out.a[out.a_used++] = static_cast<uint8_t>(sym);
            else out.b[out.b_used++] = static_cast<uint32_t>((sym << 16) + weight);
            total_weights += weight;
        }
        bits.Refill();
        int sym = bits.ReadBitsNoRefill(8);
        if (seen[sym] || (l - total_weights) < weight || (l - total_weights) <= 1) return false;
        out.b[out.b_used++] = static_cast<uint32_t>((sym << 16) + (l - total_weights));

        std::sort(out.a, out.a + out.a_used);
        std::sort(out.b, out.b + out.b_used);
        return true;
    }
}

static std::vector<TansLutEnt> TansInitLut(const TansData& td, int l_bits) {
    size_t l = size_t(1) << l_bits;
    size_t a_used = td.a_used;
    size_t slots_left = l - a_used;
    size_t sa = slots_left >> 2;
    size_t pointers[4] = {0, 0, 0, 0};
    size_t sb = sa + ((slots_left & 3) > 0 ? 1 : 0);
    pointers[1] = sb;
    sb += sa + ((slots_left & 3) > 1 ? 1 : 0);
    pointers[2] = sb;
    sb += sa + ((slots_left & 3) > 2 ? 1 : 0);
    pointers[3] = sb;

    std::vector<TansLutEnt> lut(l);
    for (size_t i = 0; i < a_used; ++i) {
        auto& le = lut[slots_left + i];
        le.w = 0;
        le.bits_x = static_cast<uint8_t>(l_bits);
        le.x = static_cast<uint32_t>((1u << l_bits) - 1u);
        le.symbol = td.a[i];
    }

    int weights_sum = 0;
    for (size_t i = 0; i < td.b_used; ++i) {
        int weight = static_cast<int>(td.b[i] & 0xFFFFu);
        int symbol = static_cast<int>(td.b[i] >> 16);
        if (weight > 4) {
            int sym_bits = Ilog2(weight);
            int z = l_bits - sym_bits;
            TansLutEnt le;
            le.symbol = static_cast<uint8_t>(symbol);
            le.bits_x = static_cast<uint8_t>(z);
            le.x = (1u << z) - 1u;
            le.w = static_cast<uint16_t>((l - 1) & (static_cast<size_t>(weight) << z));

            uint16_t what_to_add = static_cast<uint16_t>(1u << z);
            int x = (1 << (sym_bits + 1)) - weight;

            for (int j = 0; j < 4; ++j) {
                size_t dst = pointers[j];
                int y = (weight + ((weights_sum - j - 1) & 3)) >> 2;
                if (x >= y) {
                    for (int k = 0; k < y; ++k) {
                        lut[dst++] = le;
                        le.w = static_cast<uint16_t>(le.w + what_to_add);
                    }
                    x -= y;
                } else {
                    for (int k = 0; k < x; ++k) {
                        lut[dst++] = le;
                        le.w = static_cast<uint16_t>(le.w + what_to_add);
                    }
                    z -= 1;
                    what_to_add >>= 1;
                    le.bits_x = static_cast<uint8_t>(z);
                    le.w = 0;
                    le.x >>= 1;
                    for (int k = 0; k < y - x; ++k) {
                        lut[dst++] = le;
                        le.w = static_cast<uint16_t>(le.w + what_to_add);
                    }
                    x = weight;
                }
                pointers[j] = dst;
            }
        } else {
            uint32_t bmask = ((1u << weight) - 1u) << (weights_sum & 3);
            bmask |= (bmask >> 4);
            int ww = weight;
            for (int k = 0; k < weight; ++k) {
                int idx = Ctz32(bmask);
                bmask &= (bmask - 1u);
                size_t dst = pointers[idx]++;
                int wb = Ilog2(ww);
                lut[dst].symbol = static_cast<uint8_t>(symbol);
                lut[dst].bits_x = static_cast<uint8_t>(l_bits - wb);
                lut[dst].x = (1u << (l_bits - wb)) - 1u;
                lut[dst].w = static_cast<uint16_t>((l - 1) & (static_cast<size_t>(ww) << (l_bits - wb)));
                ww += 1;
            }
        }
        weights_sum += weight;
    }
    return lut;
}

static bool DecodeTans(const uint8_t* src, size_t src_size, uint8_t* dst, size_t dst_size) {
    if (src_size < 8 || dst_size < 5) return false;
    const uint8_t* src_end = src + src_size;
    BitReader br{src, src_end, 0, 24};
    br.Refill();
    if (br.ReadBitNoRefill()) return false;
    int l_bits = br.ReadBitsNoRefill(2) + 8;

    TansData td;
    if (!TansDecodeTable(br, l_bits, td)) return false;

    src = br.p - ((24 - br.bitpos) / 8);
    if (src >= src_end) return false;

    auto lut = TansInitLut(td, l_bits);
    size_t l_mask = (size_t(1) << l_bits) - 1;
    if (src + 4 > src_end) return false;
    uint64_t bits_f = LoadLE32(src);
    src += 4;
    if (src_end < src + 4) return false;
    src_end -= 4;
    uint64_t bits_b = LoadBE32(src_end);
    int bitpos_f = 32;
    int bitpos_b = 32;

    size_t state[5]{};
    state[0] = bits_f & l_mask; bits_f >>= l_bits; bitpos_f -= l_bits;
    state[1] = bits_b & l_mask; bits_b >>= l_bits; bitpos_b -= l_bits;
    state[2] = bits_f & l_mask; bits_f >>= l_bits; bitpos_f -= l_bits;
    state[3] = bits_b & l_mask; bits_b >>= l_bits; bitpos_b -= l_bits;

    bits_f |= static_cast<uint64_t>(LoadLE32Safe(src, src_end + 4)) << bitpos_f;
    src += (31 - bitpos_f) >> 3;
    bitpos_f |= 24;

    state[4] = bits_f & l_mask; bits_f >>= l_bits; bitpos_f -= l_bits;

    const uint8_t* ptr_f = src - (bitpos_f >> 3);
    bitpos_f &= 7;
    const uint8_t* ptr_b = src_end + (bitpos_b >> 3);
    bitpos_b &= 7;

    if (ptr_f > ptr_b) return false;

    uint8_t* dst_end = dst + dst_size - 5;
    int step = 0;
    while (dst < dst_end) {
        if (step < 5) {
            if ((step & 1) == 0) {
                bits_f |= static_cast<uint64_t>(LoadLE32Safe(ptr_f, src_end + 4)) << bitpos_f;
                ptr_f += (31 - bitpos_f) >> 3;
                bitpos_f |= 24;
            }
            const auto& e = lut[state[step]];
            *dst++ = e.symbol;
            bitpos_f -= e.bits_x;
            state[step] = (bits_f & e.x) + e.w;
            bits_f >>= e.bits_x;
        } else {
            if ((step & 1) == 1) {
                if (ptr_b < br.p - 4) return false;
                bits_b |= static_cast<uint64_t>(LoadBE32(ptr_b - 4)) << bitpos_b;
                ptr_b -= (31 - bitpos_b) >> 3;
                bitpos_b |= 24;
            }
            int i = step - 5;
            const auto& e = lut[state[i]];
            *dst++ = e.symbol;
            bitpos_b -= e.bits_x;
            state[i] = (bits_b & e.x) + e.w;
            bits_b >>= e.bits_x;
        }
        step = (step + 1) % 10;
    }

    if (ptr_b + (bitpos_f >> 3) + (bitpos_b >> 3) != ptr_f) return false;
    for (int i = 0; i < 5; ++i) {
        if (state[i] > 0xFF) return false;
        dst_end[i] = static_cast<uint8_t>(state[i]);
    }
    return true;
}

// Forward declaration for recursive entropy decoders
static int64_t DecodeBytes(const uint8_t** out_ptr, const uint8_t* src, const uint8_t* src_end,
                           size_t* decoded_size, size_t output_size, bool force_copy,
                           uint8_t* dst_buf, std::vector<uint8_t>& temp_storage);

static bool DecodeRleUnpacked(const uint8_t* cmd_ptr, const uint8_t* cmd_end,
                              uint8_t* dst, size_t dst_size) {
    uint8_t* dst_end = dst + dst_size;
    uint8_t rle_byte = 0;
    while (cmd_ptr < cmd_end) {
        uint8_t cmd = *(cmd_end - 1);
        if (cmd == 0 || cmd > 0x2F) {
            cmd_end -= 1;
            size_t copy_n = static_cast<size_t>(~cmd & 0xFu);
            size_t rle_n = static_cast<size_t>(cmd >> 4);
            if (copy_n + rle_n > static_cast<size_t>(dst_end - dst)) return false;
            if (copy_n > static_cast<size_t>(cmd_end - cmd_ptr)) return false;
            if (copy_n) { std::memcpy(dst, cmd_ptr, copy_n); cmd_ptr += copy_n; dst += copy_n; }
            if (rle_n) { std::memset(dst, rle_byte, rle_n); dst += rle_n; }
        } else if (cmd >= 0x10) {
            if (cmd_end - cmd_ptr < 2) return false;
            cmd_end -= 2;
            size_t data = LoadLE16(cmd_end) - 4096;
            size_t copy_n = data & 0x3F;
            size_t rle_n = data >> 6;
            if (copy_n + rle_n > static_cast<size_t>(dst_end - dst)) return false;
            if (copy_n > static_cast<size_t>(cmd_end - cmd_ptr)) return false;
            if (copy_n) { std::memcpy(dst, cmd_ptr, copy_n); cmd_ptr += copy_n; dst += copy_n; }
            if (rle_n) { std::memset(dst, rle_byte, rle_n); dst += rle_n; }
        } else if (cmd == 1) {
            if (cmd_end - cmd_ptr < 2) return false;
            rle_byte = *cmd_ptr++;
            cmd_end -= 1;
        } else if (cmd >= 9) {
            if (cmd_end - cmd_ptr < 2) return false;
            cmd_end -= 2;
            size_t rle_n = (LoadLE16(cmd_end) - 0x8FF) * 128;
            if (rle_n > static_cast<size_t>(dst_end - dst)) return false;
            std::memset(dst, rle_byte, rle_n);
            dst += rle_n;
        } else {
            if (cmd_end - cmd_ptr < 2) return false;
            cmd_end -= 2;
            size_t copy_n = (LoadLE16(cmd_end) - 511) * 64;
            if (copy_n > static_cast<size_t>(cmd_end - cmd_ptr)) return false;
            if (copy_n > static_cast<size_t>(dst_end - dst)) return false;
            std::memcpy(dst, cmd_ptr, copy_n);
            cmd_ptr += copy_n;
            dst += copy_n;
        }
    }
    return cmd_ptr == cmd_end && dst == dst_end;
}

static bool DecodeRle(const uint8_t* src, size_t src_size, uint8_t* dst, size_t dst_size) {
    if (src_size == 0) return false;
    if (src_size == 1) {
        std::memset(dst, src[0], dst_size);
        return true;
    }
    if (src[0] != 0) {
        std::vector<uint8_t> buf(dst_size + src_size + 64);
        const uint8_t* ptr = nullptr;
        size_t dec_size = 0;
        std::vector<uint8_t> sub_tmp;
        int64_t n = DecodeBytes(&ptr, src, src + src_size, &dec_size, buf.size(), true, buf.data(), sub_tmp);
        if (n <= 0 || static_cast<size_t>(n) > src_size) return false;
        size_t tail = src_size - static_cast<size_t>(n);
        if (dec_size + tail > buf.size()) buf.resize(dec_size + tail);
        std::memcpy(buf.data() + dec_size, src + n, tail);
        return DecodeRleUnpacked(buf.data(), buf.data() + dec_size + tail, dst, dst_size);
    } else {
        return DecodeRleUnpacked(src + 1, src + src_size, dst, dst_size);
    }
}

static int64_t GetBlockSize(const uint8_t* src, const uint8_t* src_end, size_t dest_cap) {
    if (src_end - src < 2) return -1;
    uint8_t b0 = src[0];
    int chunk_type = (b0 >> 4) & 7;
    if (chunk_type == 0) {
        size_t sz;
        if (b0 >= 0x80) {
            sz = LoadBE16(src) & 0xFFFu;
            src += 2;
        } else {
            if (src_end - src < 3) return -1;
            sz = LoadBE24(src);
            if (sz & ~size_t(0x3FFFF)) return -1;
            src += 3;
        }
        if (sz > dest_cap || sz > static_cast<size_t>(src_end - src)) return -1;
        return static_cast<int64_t>(sz);
    }
    if (chunk_type >= 6) return -1;
    size_t src_sz, dst_sz;
    if (b0 >= 0x80) {
        if (src_end - src < 3) return -1;
        uint32_t bits = LoadBE24(src);
        src_sz = bits & 0x3FFu;
        dst_sz = src_sz + ((bits >> 10) & 0x3FFu) + 1;
        src += 3;
    } else {
        if (src_end - src < 5) return -1;
        uint32_t bits = LoadBE32(src + 1);
        src_sz = bits & 0x3FFFFu;
        dst_sz = (((bits >> 18) | (static_cast<uint32_t>(b0) << 14)) & 0x3FFFFu) + 1;
        if (src_sz >= dst_sz) return -1;
        src += 5;
    }
    if (src_sz > static_cast<size_t>(src_end - src) || dst_sz > dest_cap) return -1;
    return static_cast<int64_t>(dst_sz);
}

static int64_t DecodeMultiArray(const uint8_t* src_org, const uint8_t* src_end,
                                uint8_t* dst, uint8_t* dst_end,
                                size_t num_out_arrays, size_t* total_size_out) {
    const uint8_t* src = src_org;
    if (src_end - src < 4) return -1;
    uint8_t first = *src++;
    if ((first & 0x80) == 0) return -1;
    size_t num_arrays = first & 0x3F;

    if (num_arrays == 0) {
        size_t total = 0;
        for (size_t i = 0; i < num_out_arrays; ++i) {
            const uint8_t* out_p = nullptr;
            size_t dec_sz = 0;
            std::vector<uint8_t> sub_tmp;
            int64_t n = DecodeBytes(&out_p, src, src_end, &dec_sz, static_cast<size_t>(dst_end - dst), true, dst, sub_tmp);
            if (n < 0) return -1;
            dst += dec_sz;
            src += n;
            total += dec_sz;
        }
        *total_size_out = total;
        return src - src_org;
    }

    std::vector<std::vector<uint8_t>> arrays(num_arrays);
    std::vector<size_t> arr_pos(num_arrays, 0);
    size_t total_size = 0;
    for (size_t i = 0; i < num_arrays; ++i) {
        int64_t cap = GetBlockSize(src, src_end, kLargeBlock);
        if (cap < 0) return -1;
        arrays[i].resize(static_cast<size_t>(cap));
        const uint8_t* out_p = nullptr;
        size_t dec_sz = 0;
        std::vector<uint8_t> sub_tmp;
        int64_t n = DecodeBytes(&out_p, src, src_end, &dec_sz, arrays[i].size(), true, arrays[i].data(), sub_tmp);
        if (n < 0 || dec_sz != arrays[i].size()) return -1;
        src += n;
        total_size += dec_sz;
    }
    *total_size_out = total_size;

    if (src_end - src < 3) return -1;
    uint32_t q = LoadLE16(src);
    src += 2;

    int64_t num_indexes_i64 = GetBlockSize(src, src_end, total_size);
    if (num_indexes_i64 <= 0) return -1;
    size_t num_indexes = static_cast<size_t>(num_indexes_i64);
    if (num_indexes < num_out_arrays) return -1;
    size_t num_lens = num_indexes - num_out_arrays;

    std::vector<uint8_t> interval_indexes(num_indexes);
    std::vector<uint8_t> interval_lenlog2(num_indexes);

    if (q & 0x8000u) {
        const uint8_t* out_p = nullptr;
        size_t sz_out = 0;
        std::vector<uint8_t> sub_tmp;
        int64_t n = DecodeBytes(&out_p, src, src_end, &sz_out, num_indexes, true, interval_indexes.data(), sub_tmp);
        if (n < 0 || sz_out != num_indexes) return -1;
        src += n;
        for (size_t i = 0; i < num_indexes; ++i) {
            uint8_t t = interval_indexes[i];
            interval_lenlog2[i] = t >> 4;
            interval_indexes[i] = t & 0xF;
        }
        num_lens = num_indexes;
    } else {
        size_t lenlog2_sz = num_indexes - num_out_arrays;
        const uint8_t* out_p = nullptr;
        size_t sz_out = 0;
        std::vector<uint8_t> sub_tmp;
        int64_t n = DecodeBytes(&out_p, src, src_end, &sz_out, num_indexes, true, interval_indexes.data(), sub_tmp);
        if (n < 0 || sz_out != num_indexes) return -1;
        src += n;
        n = DecodeBytes(&out_p, src, src_end, &sz_out, lenlog2_sz, true, interval_lenlog2.data(), sub_tmp);
        if (n < 0 || sz_out != lenlog2_sz) return -1;
        src += n;
        for (size_t i = 0; i < lenlog2_sz; ++i) {
            if (interval_lenlog2[i] > 16) return -1;
        }
    }

    size_t varbits_len = q & 0x3FFFu;
    if (varbits_len > static_cast<size_t>(src_end - src)) return -1;

    const uint8_t* f = src;
    const uint8_t* src_end_actual = src + varbits_len;
    const uint8_t* b = src_end_actual;
    uint32_t bits_f = 0, bits_b = 0;
    int bitpos_f = 24, bitpos_b = 24;

    static constexpr uint32_t kBitMasks[32] = {
        0x1,0x3,0x7,0xf,0x1f,0x3f,0x7f,0xff,0x1ff,0x3ff,0x7ff,0xfff,0x1fff,0x3fff,0x7fff,0xffff,
        0x1ffff,0x3ffff,0x7ffff,0xfffff,0x1fffff,0x3fffff,0x7fffff,0xffffff,0x1ffffff,0x3ffffff,
        0x7ffffff,0xfffffff,0x1fffffff,0x3fffffff,0x7fffffff,0xffffffff
    };

    std::vector<uint32_t> decoded_intervals;
    decoded_intervals.reserve(num_lens);

    for (size_t i = 0; i < num_lens / 2; ++i) {
        bits_f |= LoadBE32Safe(f, src_end) >> (24 - bitpos_f);
        f += (bitpos_f + 7) >> 3;

        if (b < src + 4) {
            uint8_t tmp[4] = {0, 0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                const uint8_t* qptr = b - 4 + k;
                if (qptr >= src_org && qptr < src_end) tmp[k] = *qptr;
            }
            bits_b |= LoadLE32(tmp) >> (24 - bitpos_b);
        } else {
            bits_b |= LoadLE32(b - 4) >> (24 - bitpos_b);
        }
        b -= (bitpos_b + 7) >> 3;

        int nf = interval_lenlog2[i * 2];
        int nb = interval_lenlog2[i * 2 + 1];
        bits_f = RotL32(bits_f | 1u, static_cast<unsigned>(nf));
        bitpos_f += nf - 8 * ((bitpos_f + 7) >> 3);

        bits_b = RotL32(bits_b | 1u, static_cast<unsigned>(nb));
        bitpos_b += nb - 8 * ((bitpos_b + 7) >> 3);

        uint32_t vf = bits_f & kBitMasks[nf];
        bits_f &= ~kBitMasks[nf];
        uint32_t vb = bits_b & kBitMasks[nb];
        bits_b &= ~kBitMasks[nb];

        decoded_intervals.push_back(vf);
        decoded_intervals.push_back(vb);
    }
    if (num_lens & 1) {
        bits_f |= LoadBE32Safe(f, src_end) >> (24 - bitpos_f);
        int nf = interval_lenlog2[num_lens - 1];
        bits_f = RotL32(bits_f | 1u, static_cast<unsigned>(nf));
        decoded_intervals.push_back(bits_f & kBitMasks[nf]);
    }

    if (interval_indexes[num_indexes - 1] != 0) return -1;

    size_t indi = 0, leni = 0;
    bool inc_leni = (q & 0x8000u) != 0;
    for (size_t a = 0; a < num_out_arrays; ++a) {
        if (indi >= num_indexes) return -1;
        while (true) {
            size_t source = interval_indexes[indi++];
            if (source == 0) break;
            if (source > num_arrays || leni >= num_lens) return -1;
            size_t cur_len = decoded_intervals[leni++];
            size_t left = arrays[source - 1].size() - arr_pos[source - 1];
            if (cur_len > left || cur_len > static_cast<size_t>(dst_end - dst)) return -1;
            std::memcpy(dst, arrays[source - 1].data() + arr_pos[source - 1], cur_len);
            arr_pos[source - 1] += cur_len;
            dst += cur_len;
        }
        if (inc_leni) leni += 1;
    }
    if (indi != num_indexes || leni != num_lens) return -1;
    for (size_t i = 0; i < num_arrays; ++i) {
        if (arr_pos[i] != arrays[i].size()) return -1;
    }
    return src_end_actual - src_org;
}

static bool DecodeBytesType12(const uint8_t* src, size_t src_size,
                              uint8_t* output, size_t output_size, int chunk_type) {
    const uint8_t* src_end = src + src_size;
    BitReader bits{src, src_end, 0, 24};
    bits.Refill();

    size_t code_prefix[12];
    std::memcpy(code_prefix, kBasePrefix, sizeof(code_prefix));
    uint8_t syms[1280]{};
    int num_syms = -1;
    if (!bits.ReadBitNoRefill()) {
        num_syms = HuffReadCodeLengthsOld(bits, syms, code_prefix);
    } else if (!bits.ReadBitNoRefill()) {
        num_syms = HuffReadCodeLengthsNew(bits, syms, code_prefix);
    } else {
        return false;
    }
    if (num_syms <= 0) return false;

    src = bits.p - ((24 - bits.bitpos) / 8);
    if (num_syms == 1) {
        std::memset(output, syms[0], output_size);
        return true;
    }

    HuffRevLut lut;
    if (!MakeHuffLut(code_prefix, syms, lut)) return false;

    if (chunk_type == 1) {
        if (src_end - src < 3) return false;
        size_t split_mid = LoadLE16(src);
        src += 2;
        if (split_mid > static_cast<size_t>(src_end - src)) return false;
        return HuffDecodeBytes3(src, src + split_mid, src_end, output, output + output_size, lut);
    } else {
        if (src_end - src < 6) return false;
        size_t half = (output_size + 1) >> 1;
        size_t split_mid = LoadLE24(src);
        src += 3;
        if (split_mid > static_cast<size_t>(src_end - src)) return false;
        const uint8_t* src_mid = src + split_mid;
        size_t split_left = LoadLE16(src);
        src += 2;
        if (split_left + 2 > static_cast<size_t>(src_end - src)) return false;
        if (src_end - src_mid < 3) return false;
        size_t split_right = LoadLE16(src_mid);
        if (split_right + 2 > static_cast<size_t>(src_end - (src_mid + 2))) return false;

        if (!HuffDecodeBytes3(src, src + split_left, src_mid, output, output + half, lut)) return false;
        if (!HuffDecodeBytes3(src_mid + 2, src_mid + 2 + split_right, src_end, output + half, output + output_size, lut)) return false;
        return true;
    }
}

static int64_t DecodeBytes(const uint8_t** out_ptr, const uint8_t* src, const uint8_t* src_end,
                           size_t* decoded_size, size_t output_size, bool force_copy,
                           uint8_t* dst_buf, std::vector<uint8_t>& temp_storage) {
    const uint8_t* src_org = src;
    if (src_end - src < 2) return -1;

    uint8_t b0 = src[0];
    int chunk_type = (b0 >> 4) & 7;
    if (chunk_type == 0) {
        size_t src_size;
        if (b0 >= 0x80) {
            src_size = LoadBE16(src) & 0xFFFu;
            src += 2;
        } else {
            if (src_end - src < 3) return -1;
            src_size = LoadBE24(src);
            if (src_size & ~size_t(0x3FFFF)) return -1;
            src += 3;
        }
        if (src_size > output_size || src_size > static_cast<size_t>(src_end - src)) return -1;
        *decoded_size = src_size;
        if (force_copy) {
            std::memcpy(dst_buf, src, src_size);
            *out_ptr = dst_buf;
        } else {
            *out_ptr = src;
        }
        return (src + src_size) - src_org;
    }

    size_t src_size, dst_size;
    if (b0 >= 0x80) {
        if (src_end - src < 3) return -1;
        uint32_t bits = LoadBE24(src);
        src_size = bits & 0x3FFu;
        dst_size = src_size + ((bits >> 10) & 0x3FFu) + 1;
        src += 3;
    } else {
        if (src_end - src < 5) return -1;
        uint32_t bits = LoadBE32(src + 1);
        src_size = bits & 0x3FFFFu;
        dst_size = (((bits >> 18) | (static_cast<uint32_t>(b0) << 14)) & 0x3FFFFu) + 1;
        if (src_size >= dst_size) return -1;
        src += 5;
    }
    if (src_size > static_cast<size_t>(src_end - src) || dst_size > output_size) return -1;

    uint8_t* target = dst_buf;
    if (!target) {
        temp_storage.resize(dst_size);
        target = temp_storage.data();
    }

    bool ok = false;
    switch (chunk_type) {
        case 1:
            ok = DecodeTans(src, src_size, target, dst_size);
            break;
        case 2:
        case 4:
            ok = DecodeBytesType12(src, src_size, target, dst_size, chunk_type >> 1);
            break;
        case 3:
            ok = DecodeRle(src, src_size, target, dst_size);
            break;
        case 5: {
            if (src_size < 6) return -1;
            uint8_t rb = src[0];
            size_t n = rb & 0x7Fu;
            if (n < 2) return -1;
            if ((rb & 0x80u) == 0) {
                const uint8_t* p = src + 1;
                const uint8_t* p_end = src + src_size;
                uint8_t* out_cur = target;
                uint8_t* out_end = target + dst_size;
                ok = true;
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t* dummy = nullptr;
                    size_t ds = 0;
                    std::vector<uint8_t> sub_tmp;
                    int64_t used = DecodeBytes(&dummy, p, p_end, &ds, static_cast<size_t>(out_end - out_cur), true, out_cur, sub_tmp);
                    if (used < 0) { ok = false; break; }
                    out_cur += ds;
                    p += used;
                }
                if (ok && (out_cur != out_end || p != p_end)) ok = false;
            } else {
                size_t total = 0;
                int64_t used = DecodeMultiArray(src, src + src_size, target, target + dst_size, 1, &total);
                ok = (used == static_cast<int64_t>(src_size) && total == dst_size);
            }
            break;
        }
        default:
            return -1;
    }
    if (!ok) return -1;
    *decoded_size = dst_size;
    *out_ptr = target;
    return (src + src_size) - src_org;
}

static bool UnpackOffsets(const uint8_t* src, const uint8_t* src_end,
                          const uint8_t* packed_offs, const uint8_t* packed_offs_extra,
                          int multi_dist_scale, const uint8_t* packed_litlen,
                          std::vector<int32_t>& offs_stream, std::vector<int32_t>& len_stream) {
    BitReader bits_a{src, src_end, 0, 24};
    bits_a.Refill();
    BitReader bits_b{src_end, src, 0, 24};
    bits_b.RefillBackwards();

    if (bits_b.bits < 0x2000u) return false;
    int n = Clz32(bits_b.bits);
    bits_b.bitpos += n;
    bits_b.bits <<= n;
    bits_b.RefillBackwards();
    n += 1;
    size_t u32_len_count = static_cast<size_t>((bits_b.bits >> (32 - n)) - 1u);
    bits_b.bitpos += n;
    bits_b.bits <<= n;
    bits_b.RefillBackwards();

    size_t offs_n = offs_stream.size();
    if (multi_dist_scale == 0) {
        for (size_t i = 0; i < offs_n; i += 2) {
            offs_stream[i] = -bits_a.ReadDistance(*packed_offs++);
            if (i + 1 < offs_n) {
                offs_stream[i + 1] = -bits_b.ReadDistanceB(*packed_offs++);
            }
        }
    } else {
        for (size_t i = 0; i < offs_n; i += 2) {
            int cmd = *packed_offs++;
            if ((cmd >> 3) > 26) return false;
            int offs = ((8 + (cmd & 7)) << (cmd >> 3)) | bits_a.ReadMoreThan24Bits(cmd >> 3);
            offs_stream[i] = 8 - offs;
            if (i + 1 < offs_n) {
                cmd = *packed_offs++;
                if ((cmd >> 3) > 26) return false;
                offs = ((8 + (cmd & 7)) << (cmd >> 3)) | bits_b.ReadMoreThan24BitsB(cmd >> 3);
                offs_stream[i + 1] = 8 - offs;
            }
        }
        if (multi_dist_scale != 1) {
            if (!packed_offs_extra) return false;
            for (size_t i = 0; i < offs_n; ++i) {
                offs_stream[i] = offs_stream[i] * multi_dist_scale - static_cast<int32_t>(*packed_offs_extra++);
            }
        }
    }

    if (u32_len_count > 512) return false;
    uint32_t u32_lens[512];
    for (size_t i = 0; i < u32_len_count; ++i) {
        int val = (i % 2 == 0) ? bits_a.ReadLength() : bits_b.ReadLengthB();
        if (val < 0) return false;
        u32_lens[i] = static_cast<uint32_t>(val);
    }

    bits_a.p -= (24 - bits_a.bitpos) >> 3;
    bits_b.p += (24 - bits_b.bitpos) >> 3;
    if (bits_a.p != bits_b.p) return false;

    size_t u32_idx = 0;
    for (size_t i = 0; i < len_stream.size(); ++i) {
        uint32_t v = *packed_litlen++;
        if (v == 255) {
            if (u32_idx >= u32_len_count) return false;
            v = u32_lens[u32_idx++] + 255u;
        }
        len_stream[i] = static_cast<int32_t>(v + 3u);
    }
    return u32_idx == u32_len_count;
}

static bool ProcessVioLzSubchunk(int mode, const uint8_t* src, size_t src_used,
                                  uint8_t* dst_start, uint8_t* dst, size_t dst_size) {
    if (mode > 1 || src_used < 13) return false;
    const uint8_t* src_end = src + src_used;
    size_t base_offset = static_cast<size_t>(dst - dst_start);
    uint8_t* dst_cur = dst;
    if (base_offset == 0) {
        std::memcpy(dst_cur, src, 8);
        dst_cur += 8;
        src += 8;
    }

    if ((*src & 0x80u) != 0) return false;

    std::vector<uint8_t> lit_buf, cmd_buf, offs_buf, offs_extra_buf, len_buf;
    const uint8_t* lit_stream = nullptr;
    size_t lit_size = 0;
    int64_t n = DecodeBytes(&lit_stream, src, src_end, &lit_size, dst_size, false, nullptr, lit_buf);
    if (n < 0) return false;
    src += n;

    const uint8_t* cmd_stream = nullptr;
    size_t cmd_size = 0;
    n = DecodeBytes(&cmd_stream, src, src_end, &cmd_size, dst_size, false, nullptr, cmd_buf);
    if (n < 0) return false;
    src += n;

    if (src_end - src < 3) return false;
    int offs_scaling = 0;
    const uint8_t* packed_offs = nullptr;
    const uint8_t* packed_offs_extra = nullptr;
    size_t offs_size = 0;

    if ((*src & 0x80u) != 0) {
        offs_scaling = static_cast<int>(*src++) - 127;
        n = DecodeBytes(&packed_offs, src, src_end, &offs_size, cmd_size, false, nullptr, offs_buf);
        if (n < 0) return false;
        src += n;
        if (offs_scaling != 1) {
            size_t extra_sz = 0;
            n = DecodeBytes(&packed_offs_extra, src, src_end, &extra_sz, offs_size, false, nullptr, offs_extra_buf);
            if (n < 0 || extra_sz != offs_size) return false;
            src += n;
        }
    } else {
        n = DecodeBytes(&packed_offs, src, src_end, &offs_size, cmd_size, false, nullptr, offs_buf);
        if (n < 0) return false;
        src += n;
    }

    const uint8_t* packed_len = nullptr;
    size_t len_size = 0;
    n = DecodeBytes(&packed_len, src, src_end, &len_size, dst_size >> 2, false, nullptr, len_buf);
    if (n < 0) return false;
    src += n;

    std::vector<int32_t> offs_stream(offs_size);
    std::vector<int32_t> len_stream(len_size);
    if (!UnpackOffsets(src, src_end, packed_offs, packed_offs_extra, offs_scaling, packed_len, offs_stream, len_stream)) {
        return false;
    }

    // Run LZ stage
    uint8_t* dst_end = dst + dst_size;
    const uint8_t* cmd_end = cmd_stream + cmd_size;
    const uint8_t* lit_end = lit_stream + lit_size;
    size_t len_idx = 0, offs_idx = 0;
    int32_t recent_offs[7] = {0, 0, 0, -8, -8, -8, 0};
    int32_t last_offset = -8;

    while (cmd_stream < cmd_end) {
        uint8_t f = *cmd_stream++;
        size_t litlen = f & 3u;
        size_t offs_index = f >> 6;
        size_t matchlen = (f >> 2) & 0xFu;

        if (litlen == 3) {
            if (len_idx >= len_stream.size()) return false;
            litlen = static_cast<size_t>(len_stream[len_idx++]);
        }
        recent_offs[6] = (offs_idx < offs_stream.size()) ? offs_stream[offs_idx] : 0;

        if (litlen > static_cast<size_t>(lit_end - lit_stream) || litlen > static_cast<size_t>(dst_end - dst_cur)) {
            return false;
        }
        if (mode == 0) {
            if (dst_cur + last_offset < dst_start) return false;
            const uint8_t* ref = dst_cur + last_offset;
            for (size_t i = 0; i < litlen; ++i) {
                dst_cur[i] = static_cast<uint8_t>(lit_stream[i] + ref[i]);
            }
        } else {
            std::memcpy(dst_cur, lit_stream, litlen);
        }
        dst_cur += litlen;
        lit_stream += litlen;

        int32_t offset = recent_offs[offs_index + 3];
        recent_offs[offs_index + 3] = recent_offs[offs_index + 2];
        recent_offs[offs_index + 2] = recent_offs[offs_index + 1];
        recent_offs[offs_index + 1] = recent_offs[offs_index + 0];
        recent_offs[3] = offset;
        last_offset = offset;
        if (offs_index == 3) {
            if (offs_idx >= offs_stream.size()) return false;
            offs_idx++;
        }

        if (matchlen != 15) {
            matchlen += 2;
        } else {
            if (len_idx >= len_stream.size()) return false;
            matchlen = static_cast<size_t>(14 + len_stream[len_idx++]);
        }
        if (offset >= 0 || dst_cur + offset < dst_start || matchlen > static_cast<size_t>(dst_end - dst_cur)) {
            return false;
        }
        const uint8_t* copyfrom = dst_cur + offset;
        for (size_t i = 0; i < matchlen; ++i) {
            dst_cur[i] = copyfrom[i];
        }
        dst_cur += matchlen;
    }

    if (offs_idx != offs_stream.size() || len_idx != len_stream.size()) return false;
    size_t final_len = static_cast<size_t>(dst_end - dst_cur);
    if (final_len != static_cast<size_t>(lit_end - lit_stream)) return false;

    if (mode == 0) {
        if (final_len > 0 && dst_cur + last_offset < dst_start) return false;
        const uint8_t* ref = dst_cur + last_offset;
        for (size_t i = 0; i < final_len; ++i) {
            dst_cur[i] = static_cast<uint8_t>(lit_stream[i] + ref[i]);
        }
    } else if (final_len > 0) {
        std::memcpy(dst_cur, lit_stream, final_len);
    }
    return true;
}

static bool DecodeVioLzQuantum(const uint8_t* src, size_t src_len,
                                uint8_t* dst_start, uint8_t* dst, size_t dst_len) {
    const uint8_t* p = src;
    const uint8_t* p_end = src + src_len;
    uint8_t* out = dst;
    uint8_t* out_end = dst + dst_len;

    while (out < out_end) {
        size_t dst_count = std::min<size_t>(static_cast<size_t>(out_end - out), kHalfBlock);
        if (p_end - p < 4) return false;
        uint32_t chunkhdr = LoadBE24(p);
        size_t src_used = 0;
        if ((chunkhdr & 0x800000u) == 0) {
            const uint8_t* dummy = nullptr;
            size_t written = 0;
            std::vector<uint8_t> sub_tmp;
            int64_t u = DecodeBytes(&dummy, p, p_end, &written, dst_count, true, out, sub_tmp);
            if (u < 0 || written != dst_count) return false;
            src_used = static_cast<size_t>(u);
        } else {
            p += 3;
            src_used = chunkhdr & 0x7FFFFu;
            int mode = static_cast<int>((chunkhdr >> 19) & 0xFu);
            if (src_used > static_cast<size_t>(p_end - p)) return false;
            if (src_used < dst_count) {
                if (!ProcessVioLzSubchunk(mode, p, src_used, dst_start, out, dst_count)) return false;
            } else if (src_used > dst_count || mode != 0) {
                return false;
            } else {
                std::memcpy(out, p, dst_count);
            }
        }
        p += src_used;
        out += dst_count;
    }
    return p == p_end;
}

} // namespace

int64_t VioLzDecompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    if (!src || !dst) return -1;
    const uint8_t* p = src;
    const uint8_t* p_end = src + src_len;
    size_t written = 0;
    size_t output_base = 0;
    bool restart_decoder = false;
    bool uncompressed = false;
    bool use_checksums = false;
    uint8_t decoder_type = 0;

    while (written < dst_len) {
        if ((written & 0x3FFFFu) == 0) {
            if (p_end - p < 2) return -1;
            uint8_t b1 = p[0], b2 = p[1];
            p += 2;
            if ((b1 & 0xFu) != 0xCu || ((b1 >> 4) & 3u) != 0) return -1;
            restart_decoder = ((b1 >> 7) & 1u) != 0;
            uncompressed = ((b1 >> 6) & 1u) != 0;
            decoder_type = b2 & 0x7Fu;
            use_checksums = (b2 >> 7) != 0;
            if (decoder_type != 0x06) return -1; // VioLZ
        }
        if (written == 0 || restart_decoder) {
            output_base = written;
            restart_decoder = false;
        }
        size_t chunk_out = std::min<size_t>(dst_len - written, kLargeBlock);
        if (uncompressed) {
            if (static_cast<size_t>(p_end - p) < chunk_out) return -1;
            std::memcpy(dst + written, p, chunk_out);
            p += chunk_out;
            written += chunk_out;
            continue;
        }

        if (p_end - p < 3) return -1;
        uint32_t v = LoadBE24(p);
        p += 3;
        size_t comp_size = v & 0x3FFFFu;
        if (comp_size == 0x3FFFFu) {
            if ((v >> 18) == 1) {
                if (p >= p_end) return -1;
                uint8_t fill = *p++;
                std::memset(dst + written, fill, chunk_out);
                written += chunk_out;
                continue;
            }
            return -1;
        }
        comp_size += 1;
        if (use_checksums) {
            if (p_end - p < 3) return -1;
            p += 3;
        }
        if (static_cast<size_t>(p_end - p) < comp_size) return -1;
        if (!DecodeVioLzQuantum(p, comp_size, dst + output_base, dst + written, chunk_out)) {
            return -1;
        }
        p += comp_size;
        written += chunk_out;
    }
    return static_cast<int64_t>(written);
}

bool DecompressCompressedBuffer(const uint8_t* data, size_t size,
                                  std::vector<uint8_t>& out_raw,
                                  CompressedBufferInfo* out_info,
                                  bool verify_hash,
                                  std::string* out_error) {
    if (!data || size < 64) {
        if (out_error) *out_error = "Buffer too small for FCompressedBuffer header";
        return false;
    }
    uint32_t magic = LoadBE32(data);
    if (magic != 0xB7756362u) {
        if (out_error) *out_error = "Invalid FCompressedBuffer magic";
        return false;
    }
    CompressedBufferInfo info{};
    info.crc32 = LoadBE32(data + 4);
    info.method = data[8];
    info.level = data[9];
    info.compressor = data[10];
    uint8_t bs_exp = data[11];
    info.block_size = (bs_exp < 31) ? (1u << bs_exp) : 0u;
    info.block_count = LoadBE32(data + 12);
    info.raw_size = LoadBE64(data + 16);
    info.compressed_size = LoadBE64(data + 24);
    std::memcpy(info.raw_hash, data + 32, 32);
    if (out_info) *out_info = info;

    size_t table_end = 64 + static_cast<size_t>(info.block_count) * 4;
    if (table_end > size) {
        if (out_error) *out_error = "Truncated FCompressedBuffer block size table";
        return false;
    }
    out_raw.resize(static_cast<size_t>(info.raw_size));

    struct BlockJob {
        size_t src_off;
        size_t dst_off;
        uint32_t comp_size;
        size_t want_raw;
    };
    std::vector<BlockJob> blocks(info.block_count);
    size_t src_off = table_end;
    size_t dst_off = 0;
    for (uint32_t b = 0; b < info.block_count; ++b) {
        uint32_t bsz = LoadBE32(data + 64 + b * 4);
        size_t want_raw = std::min<size_t>(info.block_size, static_cast<size_t>(info.raw_size) - dst_off);
        if (src_off + bsz > size) {
            if (out_error) *out_error = "Truncated compressed block";
            return false;
        }
        blocks[b] = {src_off, dst_off, bsz, want_raw};
        src_off += bsz;
        dst_off += want_raw;
    }

    auto decodeBlock = [&](uint32_t b) -> bool {
        const auto& bj = blocks[b];
        if (info.method == 0 || (bj.comp_size == bj.want_raw && info.compressor == 0)) {
            std::memcpy(out_raw.data() + bj.dst_off, data + bj.src_off, bj.want_raw);
            return true;
        }
        if (info.method == 3 && info.compressor == 3) {
            int64_t got = VioLzDecompress(data + bj.src_off, bj.comp_size, out_raw.data() + bj.dst_off, bj.want_raw);
            return got == static_cast<int64_t>(bj.want_raw);
        }
        return false;
    };

    if (info.block_count >= 4) {
        std::atomic<bool> failed{false};
        JobSystem::Get().ParallelFor(static_cast<size_t>(info.block_count), 1u, [&](size_t begin, size_t end) {
            for (size_t b = begin; b < end; ++b) {
                if (failed.load(std::memory_order_relaxed)) return;
                if (!decodeBlock(static_cast<uint32_t>(b))) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (failed.load(std::memory_order_relaxed)) {
            if (out_error) *out_error = "VioLzDecompress failed in parallel block decode";
            return false;
        }
    } else {
        for (uint32_t b = 0; b < info.block_count; ++b) {
            if (!decodeBlock(b)) {
                if (out_error) *out_error = "VioLzDecompress failed on block " + std::to_string(b);
                return false;
            }
        }
    }

    if (verify_hash) {
        uint8_t actual[32];
        ooovio_blake3_hash(out_raw.data(), out_raw.size(), actual);
        // ooovio FCompressedBuffer stores FIoHash (first 20 bytes of BLAKE3) or full 32 bytes
        if (std::memcmp(actual, info.raw_hash, 20) != 0) {
            if (out_error) *out_error = "BLAKE3 RawHash mismatch after decompression";
            return false;
        }
    }
    return true;
}

} // namespace ooovio

extern "C" int64_t ooovio_decompress_ue_compressed_buffer_c(const uint8_t* data, size_t size, uint8_t* out, size_t out_cap) {
    std::vector<uint8_t> raw;
    if (!ooovio::DecompressCompressedBuffer(data, size, raw, nullptr, true, nullptr)) return -1;
    if (out && out_cap >= raw.size()) std::memcpy(out, raw.data(), raw.size());
    return static_cast<int64_t>(raw.size());
}
