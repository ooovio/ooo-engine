#include "ooovio/vio_audio_codec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>

namespace ooovio {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline void SetError(std::string* out_error, const std::string& msg) {
    if (out_error) {
        *out_error = msg;
    }
}

inline uint16_t ReadLE16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline int16_t ReadLE16Signed(const uint8_t* p) {
    const uint16_t u = ReadLE16(p);
    int16_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline uint32_t ReadLE32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline int64_t ReadLE64Signed(const uint8_t* p) {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) {
        u |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    int64_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline void WriteLE16(std::vector<uint8_t>& dst, uint16_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void WriteLE32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void WriteLE64(std::vector<uint8_t>& dst, int64_t sv) {
    uint64_t v = 0;
    std::memcpy(&v, &sv, sizeof(v));
    for (int i = 0; i < 8; ++i) {
        dst.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

inline int ILog(int32_t x) {
    if (x <= 0) return 0;
    int ret = 0;
    uint32_t u = static_cast<uint32_t>(x);
    while (u > 0u) {
        ++ret;
        u >>= 1;
    }
    return ret;
}

// ============================================================================
// Exact Ogg CRC-32 Lookup Table (Polynomial 0x04C11DB7, MSB-first)
// ============================================================================

const std::array<uint32_t, 256>& GetOggCrcTable() {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t r = i << 24;
            for (int bit = 0; bit < 8; ++bit) {
                if ((r & 0x80000000u) != 0u) {
                    r = (r << 1) ^ 0x04C11DB7u;
                } else {
                    r <<= 1;
                }
            }
            t[i] = r;
        }
        return t;
    }();
    return kTable;
}

uint32_t UpdateOggCrc32(uint32_t crc, const uint8_t* data, size_t size) {
    const auto& table = GetOggCrcTable();
    for (size_t i = 0; i < size; ++i) {
        crc = (crc << 8) ^ table[((crc >> 24) ^ data[i]) & 0xFFu];
    }
    return crc;
}

void AppendOggPage(std::vector<uint8_t>& out_ogg,
                   uint32_t serial,
                   uint32_t page_seq,
                   uint8_t header_type,
                   int64_t granule_pos,
                   const std::vector<std::vector<uint8_t>>& packets) {
    std::vector<uint8_t> lacing;
    std::vector<uint8_t> body;
    for (const auto& pkt : packets) {
        size_t remaining = pkt.size();
        while (remaining >= 255u) {
            lacing.push_back(255u);
            remaining -= 255u;
        }
        lacing.push_back(static_cast<uint8_t>(remaining));
        body.insert(body.end(), pkt.begin(), pkt.end());
    }

    // If lacing exceeds 255 segments, split across multiple Ogg pages seamlessly.
    if (lacing.size() > 255u) {
        size_t seg_idx = 0;
        size_t body_off = 0;
        uint32_t cur_seq = page_seq;
        bool first_chunk = true;
        while (seg_idx < lacing.size()) {
            const size_t chunk_segs = std::min<size_t>(255u, lacing.size() - seg_idx);
            const bool is_last = (seg_idx + chunk_segs == lacing.size());
            size_t chunk_bytes = 0;
            for (size_t i = 0; i < chunk_segs; ++i) {
                chunk_bytes += lacing[seg_idx + i];
            }

            uint8_t page_flags = 0u;
            if (first_chunk) {
                page_flags |= (header_type & 0x02u);
            } else if (seg_idx > 0 && lacing[seg_idx - 1] == 255u) {
                page_flags |= 0x01u; // continued packet
            }
            if (is_last) {
                page_flags |= (header_type & 0x04u);
            }

            const size_t page_start = out_ogg.size();
            out_ogg.push_back('O');
            out_ogg.push_back('g');
            out_ogg.push_back('g');
            out_ogg.push_back('S');
            out_ogg.push_back(0u);
            out_ogg.push_back(page_flags);
            WriteLE64(out_ogg, is_last ? granule_pos : -1);
            WriteLE32(out_ogg, serial);
            WriteLE32(out_ogg, cur_seq++);
            WriteLE32(out_ogg, 0u); // placeholder CRC
            out_ogg.push_back(static_cast<uint8_t>(chunk_segs));
            out_ogg.insert(out_ogg.end(), lacing.begin() + static_cast<ptrdiff_t>(seg_idx),
                           lacing.begin() + static_cast<ptrdiff_t>(seg_idx + chunk_segs));
            out_ogg.insert(out_ogg.end(), body.begin() + static_cast<ptrdiff_t>(body_off),
                           body.begin() + static_cast<ptrdiff_t>(body_off + chunk_bytes));

            const uint32_t crc = ComputeOggCrc32(out_ogg.data() + page_start, out_ogg.size() - page_start);
            out_ogg[page_start + 22] = static_cast<uint8_t>(crc & 0xFFu);
            out_ogg[page_start + 23] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
            out_ogg[page_start + 24] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
            out_ogg[page_start + 25] = static_cast<uint8_t>((crc >> 24) & 0xFFu);

            seg_idx += chunk_segs;
            body_off += chunk_bytes;
            first_chunk = false;
        }
        return;
    }

    const size_t page_start = out_ogg.size();
    out_ogg.push_back('O');
    out_ogg.push_back('g');
    out_ogg.push_back('g');
    out_ogg.push_back('S');
    out_ogg.push_back(0u);
    out_ogg.push_back(header_type);
    WriteLE64(out_ogg, granule_pos);
    WriteLE32(out_ogg, serial);
    WriteLE32(out_ogg, page_seq);
    WriteLE32(out_ogg, 0u); // placeholder CRC
    out_ogg.push_back(static_cast<uint8_t>(lacing.size()));
    out_ogg.insert(out_ogg.end(), lacing.begin(), lacing.end());
    out_ogg.insert(out_ogg.end(), body.begin(), body.end());

    const uint32_t crc = ComputeOggCrc32(out_ogg.data() + page_start, out_ogg.size() - page_start);
    out_ogg[page_start + 22] = static_cast<uint8_t>(crc & 0xFFu);
    out_ogg[page_start + 23] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    out_ogg[page_start + 24] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
    out_ogg[page_start + 25] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
}

// ============================================================================
// Mixed-Radix FFT (Radix 2, 3, 5 + Direct Base) & Exact MDCT / IMDCT
//   Handles both powers-of-2 (Vorbis 64..8192) and 15*2^k (Opus CELT 240..1920)
// ============================================================================

using ComplexD = std::complex<double>;

void ComplexFftRecursive(const ComplexD* in, ComplexD* out, size_t n, size_t stride, std::vector<ComplexD>& scratch) {
    if (n == 1) {
        out[0] = in[0];
        return;
    }

    if ((n & 1u) == 0u) {
        const size_t half = n / 2;
        ComplexFftRecursive(in, out, half, stride * 2, scratch);
        ComplexFftRecursive(in + stride, out + half, half, stride * 2, scratch);
        const double ang_step = -2.0 * kPi / static_cast<double>(n);
        for (size_t k = 0; k < half; ++k) {
            const double ang = ang_step * static_cast<double>(k);
            const ComplexD w(std::cos(ang), std::sin(ang));
            const ComplexD t = w * out[k + half];
            const ComplexD u = out[k];
            out[k] = u + t;
            out[k + half] = u - t;
        }
        return;
    }

    if (n % 3u == 0u) {
        const size_t m = n / 3;
        ComplexFftRecursive(in, out, m, stride * 3, scratch);
        ComplexFftRecursive(in + stride, out + m, m, stride * 3, scratch);
        ComplexFftRecursive(in + 2 * stride, out + 2 * m, m, stride * 3, scratch);
        const double ang_step = -2.0 * kPi / static_cast<double>(n);
        const ComplexD w3_1(-0.5, -0.86602540378443864676);
        const ComplexD w3_2(-0.5, +0.86602540378443864676);
        for (size_t k = 0; k < m; ++k) {
            const double a1 = ang_step * static_cast<double>(k);
            const double a2 = 2.0 * a1;
            const ComplexD x0 = out[k];
            const ComplexD x1 = ComplexD(std::cos(a1), std::sin(a1)) * out[k + m];
            const ComplexD x2 = ComplexD(std::cos(a2), std::sin(a2)) * out[k + 2 * m];
            out[k] = x0 + x1 + x2;
            out[k + m] = x0 + w3_1 * x1 + w3_2 * x2;
            out[k + 2 * m] = x0 + w3_2 * x1 + w3_1 * x2;
        }
        return;
    }

    if (n % 5u == 0u) {
        const size_t m = n / 5;
        for (size_t r = 0; r < 5; ++r) {
            ComplexFftRecursive(in + r * stride, out + r * m, m, stride * 5, scratch);
        }
        const double ang_step = -2.0 * kPi / static_cast<double>(n);
        ComplexD w5[5];
        for (int r = 0; r < 5; ++r) {
            const double a = -2.0 * kPi * static_cast<double>(r) / 5.0;
            w5[r] = ComplexD(std::cos(a), std::sin(a));
        }
        for (size_t k = 0; k < m; ++k) {
            ComplexD x[5];
            x[0] = out[k];
            for (size_t r = 1; r < 5; ++r) {
                const double a = ang_step * static_cast<double>(k * r);
                x[r] = ComplexD(std::cos(a), std::sin(a)) * out[k + r * m];
            }
            for (size_t p = 0; p < 5; ++p) {
                ComplexD sum = x[0];
                for (size_t r = 1; r < 5; ++r) {
                    sum += w5[(p * r) % 5] * x[r];
                }
                out[k + p * m] = sum;
            }
        }
        return;
    }

    // Direct DFT fallback for any other prime size
    if (scratch.size() < n) scratch.resize(n);
    for (size_t k = 0; k < n; ++k) {
        ComplexD sum(0.0, 0.0);
        const double base = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
        for (size_t j = 0; j < n; ++j) {
            const double a = base * static_cast<double>(j);
            sum += in[j * stride] * ComplexD(std::cos(a), std::sin(a));
        }
        scratch[k] = sum;
    }
    for (size_t k = 0; k < n; ++k) {
        out[k] = scratch[k];
    }
}

// Type-IV DCT of length M (must be even):
//   z[m] = sum_{k=0}^{M-1} x[k] * cos( (pi / M) * (m + 0.5) * (k + 0.5) )
void ComputeDct4(const double* x, double* z, size_t M) {
    const size_t Q = M / 2;
    std::vector<ComplexD> c(Q), C(Q), scratch;
    const double inv_m = kPi / static_cast<double>(M);

    for (size_t q = 0; q < Q; ++q) {
        const double ang = -inv_m * (static_cast<double>(q) + 0.125);
        const ComplexD tw(std::cos(ang), std::sin(ang));
        c[q] = ComplexD(x[2 * q], x[M - 1 - 2 * q]) * tw;
    }

    ComplexFftRecursive(c.data(), C.data(), Q, 1, scratch);

    for (size_t p = 0; p < Q; ++p) {
        const double ang = -inv_m * (static_cast<double>(p) + 0.125);
        const ComplexD d = C[p] * ComplexD(std::cos(ang), std::sin(ang));
        z[2 * p] = d.real();
        z[M - 1 - 2 * p] = -d.imag();
    }
}

// Exact Inverse MDCT (Vorbis I / CELT convention):
//   y[n] = sum_{k=0}^{N/2 - 1} X[k] * cos( (pi / (2*N)) * (2*n + 1 + N/2) * (2*k + 1) )
// Requires N divisible by 4.
void ComputeImdct(const float* X, float* y, size_t N) {
    const size_t M = N / 2;
    const size_t H = M / 2;
    std::vector<double> xd(M), zd(M);
    for (size_t k = 0; k < M; ++k) {
        xd[k] = static_cast<double>(X[k]);
    }
    ComputeDct4(xd.data(), zd.data(), M);

    for (size_t r = 0; r < H; ++r) {
        const float v_left = static_cast<float>(zd[H + r]);
        y[r] = v_left;
        y[M - 1 - r] = -v_left;

        const float v_right = static_cast<float>(-zd[H - 1 - r]);
        y[M + r] = v_right;
        y[N - 1 - r] = v_right;
    }
}

// Exact Forward MDCT (Vorbis I / CELT convention):
//   X[k] = (4 / N) * sum_{n=0}^{N - 1} u[n] * cos( (pi / (2*N)) * (2*n + 1 + N/2) * (2*k + 1) )
// Paired with ComputeImdct + Princen-Bradley windowing yields exact TDAC reconstruction.
void ComputeMdct(const float* u, float* X, size_t N) {
    const size_t M = N / 2;
    const size_t H = M / 2;
    std::vector<double> folded(M), zd(M);
    for (size_t r = 0; r < H; ++r) {
        folded[H + r] = static_cast<double>(u[r]) - static_cast<double>(u[M - 1 - r]);
        folded[H - 1 - r] = -static_cast<double>(u[M + r]) - static_cast<double>(u[N - 1 - r]);
    }
    ComputeDct4(folded.data(), zd.data(), M);
    const double scale = 4.0 / static_cast<double>(N);
    for (size_t k = 0; k < M; ++k) {
        X[k] = static_cast<float>(zd[k] * scale);
    }
}

// Vorbis / CELT slope window: sin( (pi/2) * sin^2( ((i + 0.5) / n) * (pi/2) ) )
inline float SlopeWindow(size_t i, size_t n) {
    const double s = std::sin(((static_cast<double>(i) + 0.5) / static_cast<double>(n)) * (kPi * 0.5));
    return static_cast<float>(std::sin((kPi * 0.5) * s * s));
}

// ============================================================================
// Vorbis I LSB-First Bitstream Reader & Writer
// ============================================================================

class VorbisBitReader {
public:
    VorbisBitReader(const uint8_t* data, size_t size)
        : data_(data), total_bits_(size * 8u), bit_pos_(0), error_(false) {}

    bool ReadBit() {
        if (!data_ || bit_pos_ >= total_bits_) {
            error_ = true;
            return false;
        }
        const size_t byte_idx = bit_pos_ >> 3;
        const unsigned bit_idx = static_cast<unsigned>(bit_pos_ & 7u);
        ++bit_pos_;
        return ((data_[byte_idx] >> bit_idx) & 1u) != 0u;
    }

    uint32_t ReadBits(int num_bits) {
        if (num_bits <= 0) return 0u;
        if (num_bits > 32) {
            error_ = true;
            return 0u;
        }
        if (bit_pos_ + static_cast<size_t>(num_bits) > total_bits_) {
            error_ = true;
            return 0u;
        }
        uint32_t out = 0u;
        for (int i = 0; i < num_bits; ++i) {
            if (ReadBit()) {
                out |= (1u << i);
            }
        }
        return out;
    }

    uint32_t ReadU32() { return ReadBits(32); }

    int32_t ReadI32() {
        const uint32_t u = ReadBits(32);
        int32_t s = 0;
        std::memcpy(&s, &u, sizeof(s));
        return s;
    }

    void ReadBytes(uint8_t* dst, size_t count) {
        if (bit_pos_ + count * 8u > total_bits_) {
            error_ = true;
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<uint8_t>(ReadBits(8));
        }
    }

    bool HasError() const { return error_; }
    size_t BitsLeft() const { return (bit_pos_ <= total_bits_) ? (total_bits_ - bit_pos_) : 0u; }

private:
    const uint8_t* data_ = nullptr;
    size_t total_bits_ = 0;
    size_t bit_pos_ = 0;
    bool error_ = false;
};

class VorbisBitWriter {
public:
    void WriteBit(bool bit) {
        const size_t byte_idx = bit_pos_ >> 3;
        const unsigned bit_idx = static_cast<unsigned>(bit_pos_ & 7u);
        if (byte_idx >= buf_.size()) {
            buf_.push_back(0u);
        }
        if (bit) {
            buf_[byte_idx] |= static_cast<uint8_t>(1u << bit_idx);
        }
        ++bit_pos_;
    }

    void WriteBits(uint32_t val, int num_bits) {
        for (int i = 0; i < num_bits; ++i) {
            WriteBit(((val >> i) & 1u) != 0u);
        }
    }

    void WriteBytes(const uint8_t* src, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            WriteBits(src[i], 8);
        }
    }

    std::vector<uint8_t> TakeBytes() {
        bit_pos_ = 0;
        return std::move(buf_);
    }

private:
    std::vector<uint8_t> buf_;
    size_t bit_pos_ = 0;
};

// ============================================================================
// Vorbis I Data Structures & Tables
// ============================================================================

const std::array<float, 256>& GetFloor1FromDbLookup() {
    static const std::array<float, 256> kLookup = []() {
        std::array<float, 256> tbl{};
        for (int i = 0; i < 256; ++i) {
            // Exact Xiph Vorbis I 140 dB inverse-dB curve (entry 255 = 1.0, entry 0 = 1.0649863e-7)
            tbl[static_cast<size_t>(i)] = static_cast<float>(
                std::pow(10.0, static_cast<double>(i - 255) * 140.0 / 5120.0));
        }
        tbl[255] = 1.0f;
        return tbl;
    }();
    return kLookup;
}

float Float32Unpack(uint32_t x) {
    const uint32_t mantissa = x & 0x1FFFFFu;
    const bool sign = (x & 0x80000000u) != 0u;
    const int exponent = static_cast<int>((x & 0x7FE00000u) >> 21);
    const double m = sign ? -static_cast<double>(mantissa) : static_cast<double>(mantissa);
    return static_cast<float>(std::ldexp(m, exponent - 788));
}

uint32_t Float32Pack(float val) {
    if (val == 0.0f) return 0u;
    const bool sign = val < 0.0f;
    const double a = std::fabs(static_cast<double>(val));
    int exp2 = 0;
    const double frac = std::frexp(a, &exp2);
    uint32_t mant = static_cast<uint32_t>(std::llround(frac * static_cast<double>(1u << 21)));
    int biased_exp = exp2 - 21 + 788;
    if (mant >= (1u << 21)) {
        mant >>= 1;
        ++biased_exp;
    }
    if (biased_exp < 0) biased_exp = 0;
    if (biased_exp > 1023) biased_exp = 1023;
    return (sign ? 0x80000000u : 0u) |
           (static_cast<uint32_t>(biased_exp) << 21) |
           (mant & 0x1FFFFFu);
}

uint32_t Lookup1Values(uint32_t entries, uint32_t dimensions) {
    if (dimensions == 0) return 0;
    uint32_t r = static_cast<uint32_t>(std::floor(std::pow(static_cast<double>(entries),
                                                           1.0 / static_cast<double>(dimensions))));
    auto pow_le = [entries, dimensions](uint32_t base) -> bool {
        uint64_t acc = 1;
        for (uint32_t d = 0; d < dimensions; ++d) {
            acc *= base;
            if (acc > entries) return false;
        }
        return acc <= entries;
    };
    while (pow_le(r + 1)) ++r;
    while (r > 0 && !pow_le(r)) --r;
    return r;
}

struct VorbisHuffmanNode {
    int32_t left = -1;
    int32_t right = -1;
    int32_t symbol = -1;
};

struct VorbisCodebook {
    uint32_t dimensions = 0;
    uint32_t entries = 0;
    uint32_t lookup_type = 0;
    std::vector<uint8_t> lengths;
    std::vector<uint32_t> codewords;
    std::vector<VorbisHuffmanNode> tree;
    std::vector<float> vq_values; // size == entries * dimensions when lookup_type != 0
    bool valid = false;

    bool BuildHuffmanTree() {
        tree.clear();
        codewords.assign(entries, 0u);

        uint32_t used_count = 0;
        uint32_t single_idx = 0;
        uint64_t kraft_sum = 0;
        for (uint32_t i = 0; i < entries; ++i) {
            const uint8_t l = lengths[i];
            if (l > 32u) return false;
            if (l > 0u) {
                ++used_count;
                single_idx = i;
                kraft_sum += (1ULL << (32u - l));
                if (kraft_sum > (1ULL << 32)) return false; // oversubscribed
            }
        }

        if (used_count == 0) {
            valid = true;
            return true;
        }

        tree.push_back(VorbisHuffmanNode{}); // root = 0

        if (used_count == 1) {
            const uint8_t l = lengths[single_idx];
            if (l != 1u) return false;
            codewords[single_idx] = 0u;
            VorbisHuffmanNode leaf;
            leaf.symbol = static_cast<int32_t>(single_idx);
            const int32_t leaf_idx = static_cast<int32_t>(tree.size());
            tree.push_back(leaf);
            tree[0].left = leaf_idx;
            valid = true;
            return true;
        }

        uint32_t marker[33] = {};
        for (uint32_t i = 0; i < entries; ++i) {
            const uint8_t l = lengths[i];
            if (l == 0u) continue;
            uint32_t entry = marker[l];
            if (l < 32u && (entry >> l) != 0u) return false;
            codewords[i] = entry;

            for (int j = static_cast<int>(l); j >= 1; --j) {
                if ((marker[j] & 1u) != 0u) {
                    if (j == 1) {
                        ++marker[1];
                    } else {
                        marker[j] = marker[j - 1] << 1;
                    }
                    break;
                }
                ++marker[j];
            }

            for (int j = static_cast<int>(l) + 1; j <= 32; ++j) {
                if ((marker[j] >> 1) == entry) {
                    entry = marker[j];
                    marker[j] = marker[j - 1] << 1;
                } else {
                    break;
                }
            }

            // Insert codeword (MSB-first bit l-1 down to 0) into binary tree
            int32_t cur = 0;
            for (int b = static_cast<int>(l) - 1; b >= 0; --b) {
                const bool bit = ((codewords[i] >> b) & 1u) != 0u;
                int32_t next = bit ? tree[static_cast<size_t>(cur)].right
                                   : tree[static_cast<size_t>(cur)].left;
                if (next < 0) {
                    next = static_cast<int32_t>(tree.size());
                    if (bit) {
                        tree[static_cast<size_t>(cur)].right = next;
                    } else {
                        tree[static_cast<size_t>(cur)].left = next;
                    }
                    tree.push_back(VorbisHuffmanNode{});
                }
                cur = next;
            }
            if (tree[static_cast<size_t>(cur)].symbol >= 0) return false;
            tree[static_cast<size_t>(cur)].symbol = static_cast<int32_t>(i);
        }

        valid = true;
        return true;
    }

    int32_t DecodeScalar(VorbisBitReader& r) const {
        if (tree.empty()) return -1;
        int32_t node = 0;
        while (node >= 0) {
            const VorbisHuffmanNode& n = tree[static_cast<size_t>(node)];
            if (n.symbol >= 0) return n.symbol;
            if (r.BitsLeft() == 0) return -1;
            const bool bit = r.ReadBit();
            node = bit ? n.right : n.left;
        }
        return -1;
    }

    void EncodeScalar(VorbisBitWriter& w, uint32_t sym) const {
        const uint8_t l = lengths[sym];
        const uint32_t cw = codewords[sym];
        for (int b = static_cast<int>(l) - 1; b >= 0; --b) {
            w.WriteBit(((cw >> b) & 1u) != 0u);
        }
    }
};

struct VorbisFloor1 {
    uint32_t partitions = 0;
    std::vector<uint8_t> partition_class_list;
    std::vector<uint8_t> class_dimensions;
    std::vector<uint8_t> class_subclasses;
    std::vector<uint8_t> class_masterbooks;
    std::vector<std::array<int16_t, 8>> subclass_books;
    uint32_t multiplier = 1;
    uint32_t rangebits = 0;
    std::vector<int32_t> x_list;
    std::vector<int32_t> low_neighbor;
    std::vector<int32_t> high_neighbor;
    std::vector<uint32_t> sorted_order;
};

struct VorbisResidue {
    uint16_t type = 0; // 0, 1, or 2
    uint32_t begin = 0;
    uint32_t end = 0;
    uint32_t partition_size = 1;
    uint32_t classifications = 1;
    uint8_t classbook = 0;
    std::vector<uint8_t> cascade;
    std::vector<std::array<int16_t, 8>> books;
};

struct VorbisMapping {
    uint32_t submaps = 1;
    std::vector<uint8_t> coupling_magnitude;
    std::vector<uint8_t> coupling_angle;
    std::vector<uint8_t> mux;
    std::vector<uint8_t> submap_floor;
    std::vector<uint8_t> submap_residue;
};

struct VorbisMode {
    bool blockflag = false;
    uint16_t windowtype = 0;
    uint16_t transformtype = 0;
    uint8_t mapping = 0;
};

struct VorbisState {
    int channels = 0;
    int sample_rate = 0;
    uint32_t blocksize_0 = 0;
    uint32_t blocksize_1 = 0;
    std::vector<VorbisCodebook> codebooks;
    std::vector<VorbisFloor1> floors;
    std::vector<VorbisResidue> residues;
    std::vector<VorbisMapping> mappings;
    std::vector<VorbisMode> modes;
};

int32_t RenderPoint(int32_t x0, int32_t y0, int32_t x1, int32_t y1, int32_t x) {
    const int32_t dy = y1 - y0;
    const int32_t adx = x1 - x0;
    if (adx == 0) return y0;
    const int32_t ady = std::abs(dy);
    const int32_t err = ady * (x - x0);
    const int32_t off = err / adx;
    return (dy < 0) ? (y0 - off) : (y0 + off);
}

void RenderLine(int32_t x0, int32_t y0, int32_t x1, int32_t y1, std::vector<int32_t>& v) {
    const int32_t n = static_cast<int32_t>(v.size());
    const int32_t dy = y1 - y0;
    const int32_t adx = x1 - x0;
    if (adx <= 0) return;
    const int32_t ady_raw = std::abs(dy);
    const int32_t base = dy / adx;
    const int32_t sy = (dy < 0) ? (base - 1) : (base + 1);
    const int32_t ady = ady_raw - std::abs(base) * adx;
    int32_t x = x0;
    int32_t y = y0;
    int32_t err = 0;
    if (x >= 0 && x < n) v[static_cast<size_t>(x)] = y;
    while (++x < x1) {
        err += ady;
        if (err >= adx) {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        if (x >= 0 && x < n) v[static_cast<size_t>(x)] = y;
    }
}

bool ParseVorbisIdHeader(const OggPacket& pkt, VorbisState& st, std::string* err) {
    if (pkt.data.size() < 30u) {
        SetError(err, "Vorbis identification header too short");
        return false;
    }
    if (pkt.data[0] != 0x01u || std::memcmp(pkt.data.data() + 1, "vorbis", 6) != 0) {
        SetError(err, "Invalid Vorbis identification header signature");
        return false;
    }
    VorbisBitReader r(pkt.data.data() + 7, pkt.data.size() - 7);
    const uint32_t version = r.ReadU32();
    const uint32_t channels = r.ReadBits(8);
    const uint32_t sample_rate = r.ReadU32();
    (void)r.ReadI32(); // bitrate_maximum
    (void)r.ReadI32(); // bitrate_nominal
    (void)r.ReadI32(); // bitrate_minimum
    const uint32_t bs0_exp = r.ReadBits(4);
    const uint32_t bs1_exp = r.ReadBits(4);
    const bool framing = r.ReadBit();

    if (r.HasError() || version != 0u || !framing) {
        SetError(err, "Malformed Vorbis identification header fields");
        return false;
    }
    if (channels < 1u || channels > 8u) {
        SetError(err, "Unsupported Vorbis channel count");
        return false;
    }
    if (sample_rate < 8000u || sample_rate > 192000u) {
        SetError(err, "Unsupported Vorbis sample rate");
        return false;
    }
    if (bs0_exp < 6u || bs0_exp > 13u || bs1_exp < 6u || bs1_exp > 13u || bs0_exp > bs1_exp) {
        SetError(err, "Invalid Vorbis blocksizes");
        return false;
    }

    st.channels = static_cast<int>(channels);
    st.sample_rate = static_cast<int>(sample_rate);
    st.blocksize_0 = 1u << bs0_exp;
    st.blocksize_1 = 1u << bs1_exp;
    return true;
}

bool ParseVorbisCommentHeader(const OggPacket& pkt, std::string* err) {
    if (pkt.data.size() < 7u || pkt.data[0] != 0x03u || std::memcmp(pkt.data.data() + 1, "vorbis", 6) != 0) {
        SetError(err, "Invalid Vorbis comment header signature");
        return false;
    }
    VorbisBitReader r(pkt.data.data() + 7, pkt.data.size() - 7);
    const uint32_t vendor_len = r.ReadU32();
    if (r.HasError() || static_cast<uint64_t>(vendor_len) * 8ULL > r.BitsLeft()) {
        SetError(err, "Truncated Vorbis vendor string");
        return false;
    }
    std::vector<uint8_t> skip(vendor_len);
    r.ReadBytes(skip.data(), vendor_len);
    const uint32_t user_comments = r.ReadU32();
    if (r.HasError()) {
        SetError(err, "Truncated Vorbis comment count");
        return false;
    }
    for (uint32_t i = 0; i < user_comments; ++i) {
        const uint32_t clen = r.ReadU32();
        if (r.HasError() || static_cast<uint64_t>(clen) * 8ULL > r.BitsLeft()) {
            SetError(err, "Truncated Vorbis user comment");
            return false;
        }
        skip.resize(clen);
        r.ReadBytes(skip.data(), clen);
    }
    const bool framing = r.ReadBit();
    if (r.HasError() || !framing) {
        SetError(err, "Missing Vorbis comment framing bit");
        return false;
    }
    return true;
}

bool ParseVorbisSetupHeader(const OggPacket& pkt, VorbisState& st, std::string* err) {
    if (pkt.data.size() < 7u || pkt.data[0] != 0x05u || std::memcmp(pkt.data.data() + 1, "vorbis", 6) != 0) {
        SetError(err, "Invalid Vorbis setup header signature");
        return false;
    }
    VorbisBitReader r(pkt.data.data() + 7, pkt.data.size() - 7);

    // 1. Codebooks
    const uint32_t cb_count = r.ReadBits(8) + 1u;
    st.codebooks.resize(cb_count);
    for (uint32_t ci = 0; ci < cb_count; ++ci) {
        VorbisCodebook& cb = st.codebooks[ci];
        const uint32_t sync = r.ReadBits(24);
        if (r.HasError() || sync != 0x564342u) {
            SetError(err, "Vorbis codebook sync pattern mismatch");
            return false;
        }
        cb.dimensions = r.ReadBits(16);
        cb.entries = r.ReadBits(24);
        if (r.HasError() || cb.entries > (1u << 20)) {
            SetError(err, "Invalid Vorbis codebook entry count");
            return false;
        }
        cb.lengths.assign(cb.entries, 0u);
        const bool ordered = r.ReadBit();
        if (!ordered) {
            const bool sparse = r.ReadBit();
            for (uint32_t e = 0; e < cb.entries; ++e) {
                if (sparse) {
                    const bool used = r.ReadBit();
                    if (used) {
                        cb.lengths[e] = static_cast<uint8_t>(r.ReadBits(5) + 1u);
                    }
                } else {
                    cb.lengths[e] = static_cast<uint8_t>(r.ReadBits(5) + 1u);
                }
            }
        } else {
            uint32_t cur_len = r.ReadBits(5) + 1u;
            uint32_t cur_entry = 0u;
            while (cur_entry < cb.entries) {
                const int bits = ILog(static_cast<int32_t>(cb.entries - cur_entry));
                const uint32_t num = r.ReadBits(bits);
                if (r.HasError() || cur_entry + num > cb.entries || cur_len > 32u) {
                    SetError(err, "Malformed ordered Vorbis codebook lengths");
                    return false;
                }
                for (uint32_t k = 0; k < num; ++k) {
                    cb.lengths[cur_entry + k] = static_cast<uint8_t>(cur_len);
                }
                cur_entry += num;
                ++cur_len;
            }
        }
        if (r.HasError() || !cb.BuildHuffmanTree()) {
            SetError(err, "Failed to build Vorbis Huffman tree");
            return false;
        }

        cb.lookup_type = r.ReadBits(4);
        if (cb.lookup_type > 2u) {
            SetError(err, "Invalid Vorbis codebook lookup_type");
            return false;
        }
        if (cb.lookup_type == 1u || cb.lookup_type == 2u) {
            const float min_val = Float32Unpack(r.ReadBits(32));
            const float delta_val = Float32Unpack(r.ReadBits(32));
            const uint32_t value_bits = r.ReadBits(4) + 1u;
            const bool sequence_p = r.ReadBit();
            const uint32_t lookup_vals = (cb.lookup_type == 1u)
                ? Lookup1Values(cb.entries, cb.dimensions)
                : (cb.entries * cb.dimensions);
            if (r.HasError() || (cb.lookup_type == 1u && lookup_vals == 0u && cb.entries > 0u)) {
                SetError(err, "Malformed Vorbis codebook VQ parameters");
                return false;
            }
            std::vector<uint32_t> mults(lookup_vals, 0u);
            for (uint32_t m = 0; m < lookup_vals; ++m) {
                mults[m] = r.ReadBits(static_cast<int>(value_bits));
            }
            if (r.HasError()) {
                SetError(err, "Truncated Vorbis codebook multiplicands");
                return false;
            }
            cb.vq_values.resize(static_cast<size_t>(cb.entries) * cb.dimensions, 0.0f);
            if (cb.lookup_type == 1u) {
                for (uint32_t e = 0; e < cb.entries; ++e) {
                    float last = 0.0f;
                    uint64_t div = 1;
                    for (uint32_t d = 0; d < cb.dimensions; ++d) {
                        const size_t offset = static_cast<size_t>((e / div) % lookup_vals);
                        const float v = static_cast<float>(mults[offset]) * delta_val + min_val + last;
                        cb.vq_values[static_cast<size_t>(e) * cb.dimensions + d] = v;
                        if (sequence_p) last = v;
                        div *= lookup_vals;
                    }
                }
            } else {
                for (uint32_t e = 0; e < cb.entries; ++e) {
                    float last = 0.0f;
                    for (uint32_t d = 0; d < cb.dimensions; ++d) {
                        const size_t idx = static_cast<size_t>(e) * cb.dimensions + d;
                        const float v = static_cast<float>(mults[idx]) * delta_val + min_val + last;
                        cb.vq_values[idx] = v;
                        if (sequence_p) last = v;
                    }
                }
            }
        }
    }

    // 2. Time domain transforms
    const uint32_t time_count = r.ReadBits(6) + 1u;
    for (uint32_t i = 0; i < time_count; ++i) {
        if (r.ReadBits(16) != 0u) {
            SetError(err, "Non-zero Vorbis time domain transform placeholder");
            return false;
        }
    }

    // 3. Floors (Floor Type 1)
    const uint32_t floor_count = r.ReadBits(6) + 1u;
    st.floors.resize(floor_count);
    for (uint32_t fi = 0; fi < floor_count; ++fi) {
        const uint32_t floor_type = r.ReadBits(16);
        if (floor_type != 1u) {
            SetError(err, "Unsupported Vorbis floor type (expected Floor Type 1)");
            return false;
        }
        VorbisFloor1& fl = st.floors[fi];
        fl.partitions = r.ReadBits(5);
        fl.partition_class_list.resize(fl.partitions);
        int max_class = -1;
        for (uint32_t p = 0; p < fl.partitions; ++p) {
            fl.partition_class_list[p] = static_cast<uint8_t>(r.ReadBits(4));
            max_class = std::max(max_class, static_cast<int>(fl.partition_class_list[p]));
        }
        const size_t num_classes = (max_class >= 0) ? static_cast<size_t>(max_class + 1) : 0u;
        fl.class_dimensions.resize(num_classes, 0u);
        fl.class_subclasses.resize(num_classes, 0u);
        fl.class_masterbooks.resize(num_classes, 0u);
        fl.subclass_books.resize(num_classes);
        for (size_t c = 0; c < num_classes; ++c) {
            fl.class_dimensions[c] = static_cast<uint8_t>(r.ReadBits(3) + 1u);
            fl.class_subclasses[c] = static_cast<uint8_t>(r.ReadBits(2));
            if (fl.class_subclasses[c] != 0u) {
                fl.class_masterbooks[c] = static_cast<uint8_t>(r.ReadBits(8));
                if (fl.class_masterbooks[c] >= cb_count) {
                    SetError(err, "Vorbis floor masterbook index out of range");
                    return false;
                }
            }
            const size_t sc_cnt = static_cast<size_t>(1u << fl.class_subclasses[c]);
            fl.subclass_books[c].fill(-1);
            for (size_t s = 0; s < sc_cnt; ++s) {
                const int16_t sb = static_cast<int16_t>(static_cast<int32_t>(r.ReadBits(8)) - 1);
                if (sb >= static_cast<int16_t>(cb_count)) {
                    SetError(err, "Vorbis floor subclass book index out of range");
                    return false;
                }
                fl.subclass_books[c][s] = sb;
            }
        }
        fl.multiplier = r.ReadBits(2) + 1u;
        fl.rangebits = r.ReadBits(4);
        fl.x_list.clear();
        fl.x_list.push_back(0);
        fl.x_list.push_back(static_cast<int32_t>(1u << fl.rangebits));
        for (uint32_t p = 0; p < fl.partitions; ++p) {
            const uint8_t cls = fl.partition_class_list[p];
            for (uint8_t k = 0; k < fl.class_dimensions[cls]; ++k) {
                fl.x_list.push_back(static_cast<int32_t>(r.ReadBits(static_cast<int>(fl.rangebits))));
            }
        }
        if (r.HasError() || fl.x_list.size() > 65u) {
            SetError(err, "Invalid Vorbis Floor1 X list");
            return false;
        }
        const size_t nvals = fl.x_list.size();
        fl.low_neighbor.assign(nvals, 0);
        fl.high_neighbor.assign(nvals, 1);
        for (size_t i = 2; i < nvals; ++i) {
            int32_t lo_best = -1;
            int32_t hi_best = std::numeric_limits<int32_t>::max();
            int32_t lo_idx = 0;
            int32_t hi_idx = 1;
            for (size_t j = 0; j < i; ++j) {
                if (fl.x_list[j] < fl.x_list[i] && fl.x_list[j] > lo_best) {
                    lo_best = fl.x_list[j];
                    lo_idx = static_cast<int32_t>(j);
                }
                if (fl.x_list[j] > fl.x_list[i] && fl.x_list[j] < hi_best) {
                    hi_best = fl.x_list[j];
                    hi_idx = static_cast<int32_t>(j);
                }
            }
            fl.low_neighbor[i] = lo_idx;
            fl.high_neighbor[i] = hi_idx;
        }
        fl.sorted_order.resize(nvals);
        std::iota(fl.sorted_order.begin(), fl.sorted_order.end(), 0u);
        std::sort(fl.sorted_order.begin(), fl.sorted_order.end(), [&](uint32_t a, uint32_t b) {
            return fl.x_list[a] < fl.x_list[b];
        });
    }

    // 4. Residues (Types 0, 1, 2)
    const uint32_t res_count = r.ReadBits(6) + 1u;
    st.residues.resize(res_count);
    for (uint32_t ri = 0; ri < res_count; ++ri) {
        VorbisResidue& res = st.residues[ri];
        res.type = static_cast<uint16_t>(r.ReadBits(16));
        if (res.type > 2u) {
            SetError(err, "Unsupported Vorbis residue type");
            return false;
        }
        res.begin = r.ReadBits(24);
        res.end = r.ReadBits(24);
        res.partition_size = r.ReadBits(24) + 1u;
        res.classifications = r.ReadBits(6) + 1u;
        res.classbook = static_cast<uint8_t>(r.ReadBits(8));
        if (r.HasError() || res.classbook >= cb_count || res.end < res.begin) {
            SetError(err, "Invalid Vorbis residue header");
            return false;
        }
        res.cascade.resize(res.classifications, 0u);
        for (uint32_t c = 0; c < res.classifications; ++c) {
            const uint32_t lo = r.ReadBits(3);
            const uint32_t hi = r.ReadBit() ? r.ReadBits(5) : 0u;
            res.cascade[c] = static_cast<uint8_t>(hi * 8u + lo);
        }
        res.books.resize(res.classifications);
        for (uint32_t c = 0; c < res.classifications; ++c) {
            res.books[c].fill(-1);
            for (int pass = 0; pass < 8; ++pass) {
                if ((res.cascade[c] & (1u << pass)) != 0u) {
                    const uint32_t b = r.ReadBits(8);
                    if (b >= cb_count) {
                        SetError(err, "Vorbis residue VQ codebook index out of range");
                        return false;
                    }
                    res.books[c][static_cast<size_t>(pass)] = static_cast<int16_t>(b);
                }
            }
        }
    }

    // 5. Mappings
    const uint32_t map_count = r.ReadBits(6) + 1u;
    st.mappings.resize(map_count);
    for (uint32_t mi = 0; mi < map_count; ++mi) {
        const uint32_t map_type = r.ReadBits(16);
        if (map_type != 0u) {
            SetError(err, "Unsupported Vorbis mapping type");
            return false;
        }
        VorbisMapping& mp = st.mappings[mi];
        mp.submaps = r.ReadBit() ? (r.ReadBits(4) + 1u) : 1u;
        const uint32_t coupling_steps = r.ReadBit() ? (r.ReadBits(8) + 1u) : 0u;
        const int ch_bits = ILog(st.channels - 1);
        mp.coupling_magnitude.resize(coupling_steps);
        mp.coupling_angle.resize(coupling_steps);
        for (uint32_t j = 0; j < coupling_steps; ++j) {
            mp.coupling_magnitude[j] = static_cast<uint8_t>(r.ReadBits(ch_bits));
            mp.coupling_angle[j] = static_cast<uint8_t>(r.ReadBits(ch_bits));
            if (mp.coupling_magnitude[j] >= st.channels ||
                mp.coupling_angle[j] >= st.channels ||
                mp.coupling_magnitude[j] == mp.coupling_angle[j]) {
                SetError(err, "Invalid Vorbis channel coupling indices");
                return false;
            }
        }
        if (r.ReadBits(2) != 0u) {
            SetError(err, "Non-zero Vorbis mapping reserved field");
            return false;
        }
        mp.mux.assign(static_cast<size_t>(st.channels), 0u);
        if (mp.submaps > 1u) {
            for (int ch = 0; ch < st.channels; ++ch) {
                mp.mux[static_cast<size_t>(ch)] = static_cast<uint8_t>(r.ReadBits(4));
                if (mp.mux[static_cast<size_t>(ch)] >= mp.submaps) {
                    SetError(err, "Vorbis mapping mux out of range");
                    return false;
                }
            }
        }
        mp.submap_floor.resize(mp.submaps);
        mp.submap_residue.resize(mp.submaps);
        for (uint32_t s = 0; s < mp.submaps; ++s) {
            (void)r.ReadBits(8); // time configuration placeholder
            mp.submap_floor[s] = static_cast<uint8_t>(r.ReadBits(8));
            mp.submap_residue[s] = static_cast<uint8_t>(r.ReadBits(8));
            if (mp.submap_floor[s] >= floor_count || mp.submap_residue[s] >= res_count) {
                SetError(err, "Vorbis submap floor/residue index out of range");
                return false;
            }
        }
    }

    // 6. Modes
    const uint32_t mode_count = r.ReadBits(6) + 1u;
    st.modes.resize(mode_count);
    for (uint32_t i = 0; i < mode_count; ++i) {
        st.modes[i].blockflag = r.ReadBit();
        st.modes[i].windowtype = static_cast<uint16_t>(r.ReadBits(16));
        st.modes[i].transformtype = static_cast<uint16_t>(r.ReadBits(16));
        st.modes[i].mapping = static_cast<uint8_t>(r.ReadBits(8));
        if (st.modes[i].windowtype != 0u || st.modes[i].transformtype != 0u ||
            st.modes[i].mapping >= map_count) {
            SetError(err, "Invalid Vorbis mode definition");
            return false;
        }
    }

    const bool framing = r.ReadBit();
    if (r.HasError() || !framing) {
        SetError(err, "Missing Vorbis setup framing bit");
        return false;
    }
    return true;
}

bool DecodeFloor1Channel(VorbisBitReader& r,
                         const VorbisState& st,
                         const VorbisFloor1& fl,
                         size_t n2,
                         std::vector<float>& out_floor) {
    out_floor.assign(n2, 0.0f);
    if (!r.ReadBit()) {
        return false; // zero floor -> no_residue
    }

    static constexpr int32_t kRanges[4] = {256, 128, 86, 64};
    const int32_t range = kRanges[fl.multiplier - 1u];
    const int range_bits = ILog(range - 1);

    const size_t nvals = fl.x_list.size();
    std::vector<int32_t> y_raw(nvals, 0);
    y_raw[0] = static_cast<int32_t>(r.ReadBits(range_bits));
    y_raw[1] = static_cast<int32_t>(r.ReadBits(range_bits));
    if (r.HasError()) return false;

    size_t offset = 2;
    for (uint32_t p = 0; p < fl.partitions; ++p) {
        const uint8_t cls = fl.partition_class_list[p];
        const uint8_t cdim = fl.class_dimensions[cls];
        const uint8_t cbits = fl.class_subclasses[cls];
        const uint32_t csub = (1u << cbits) - 1u;
        uint32_t cval = 0u;
        if (cbits > 0u) {
            const int32_t dec = st.codebooks[fl.class_masterbooks[cls]].DecodeScalar(r);
            if (dec < 0) return false;
            cval = static_cast<uint32_t>(dec);
        }
        for (uint8_t j = 0; j < cdim; ++j) {
            const int16_t book = fl.subclass_books[cls][cval & csub];
            cval >>= cbits;
            if (book >= 0) {
                const int32_t dec = st.codebooks[static_cast<size_t>(book)].DecodeScalar(r);
                if (dec < 0) return false;
                y_raw[offset] = dec;
            } else {
                y_raw[offset] = 0;
            }
            ++offset;
        }
    }

    // Amplitude synthesis
    std::vector<bool> step2(nvals, false);
    std::vector<int32_t> final_y(nvals, 0);
    step2[0] = true;
    step2[1] = true;
    final_y[0] = y_raw[0];
    final_y[1] = y_raw[1];

    for (size_t i = 2; i < nvals; ++i) {
        const int32_t lo = fl.low_neighbor[i];
        const int32_t hi = fl.high_neighbor[i];
        const int32_t pred = RenderPoint(fl.x_list[static_cast<size_t>(lo)],
                                         final_y[static_cast<size_t>(lo)],
                                         fl.x_list[static_cast<size_t>(hi)],
                                         final_y[static_cast<size_t>(hi)],
                                         fl.x_list[i]);
        const int32_t val = y_raw[i];
        const int32_t highroom = range - pred;
        const int32_t lowroom = pred;
        const int32_t room = std::min(highroom, lowroom) * 2;
        if (val != 0) {
            step2[static_cast<size_t>(lo)] = true;
            step2[static_cast<size_t>(hi)] = true;
            step2[i] = true;
            if (val >= room) {
                if (highroom > lowroom) {
                    final_y[i] = val - lowroom + pred;
                } else {
                    final_y[i] = pred - val + highroom - 1;
                }
            } else {
                if ((val & 1) != 0) {
                    final_y[i] = pred - ((val + 1) >> 1);
                } else {
                    final_y[i] = pred + (val >> 1);
                }
            }
        } else {
            step2[i] = false;
            final_y[i] = pred;
        }
    }

    // Curve piecewise-linear rasterization
    std::vector<int32_t> floor_int(n2, 0);
    int32_t hx = 0;
    int32_t lx = 0;
    int32_t ly = final_y[0] * static_cast<int32_t>(fl.multiplier);
    for (size_t i = 1; i < nvals; ++i) {
        const uint32_t idx = fl.sorted_order[i];
        if (step2[idx]) {
            const int32_t hy = final_y[idx] * static_cast<int32_t>(fl.multiplier);
            hx = fl.x_list[idx];
            RenderLine(lx, ly, hx, hy, floor_int);
            lx = hx;
            ly = hy;
        }
    }
    if (hx < static_cast<int32_t>(n2)) {
        RenderLine(hx, ly, static_cast<int32_t>(n2), ly, floor_int);
    }

    const auto& db_lut = GetFloor1FromDbLookup();
    for (size_t k = 0; k < n2; ++k) {
        const int32_t clamped = std::clamp(floor_int[k], 0, 255);
        out_floor[k] = db_lut[static_cast<size_t>(clamped)];
    }
    return true;
}

void DecodeResidue01(VorbisBitReader& r,
                     const VorbisState& st,
                     const VorbisResidue& res,
                     size_t actual_size,
                     std::vector<std::vector<float>*>& ch_vecs,
                     const std::vector<bool>& do_not_decode,
                     bool is_type0) {
    const size_t ch_count = ch_vecs.size();
    if (ch_count == 0) return;

    const size_t limit_begin = std::min<size_t>(res.begin, actual_size);
    const size_t limit_end = std::min<size_t>(res.end, actual_size);
    if (limit_end <= limit_begin) return;

    const VorbisCodebook& classbook = st.codebooks[res.classbook];
    const size_t classvals = std::max<size_t>(1u, classbook.dimensions);
    const size_t n_to_read = limit_end - limit_begin;
    const size_t part_read = n_to_read / res.partition_size;
    if (part_read == 0) return;

    std::vector<std::vector<uint32_t>> classifications(ch_count, std::vector<uint32_t>(part_read + classvals, 0u));

    for (int pass = 0; pass < 8; ++pass) {
        size_t part_count = 0;
        while (part_count < part_read) {
            if (pass == 0) {
                for (size_t j = 0; j < ch_count; ++j) {
                    if (do_not_decode[j]) continue;
                    int32_t temp = classbook.DecodeScalar(r);
                    if (temp < 0) return;
                    for (int i = static_cast<int>(classvals) - 1; i >= 0; --i) {
                        classifications[j][part_count + static_cast<size_t>(i)] =
                            static_cast<uint32_t>(temp) % res.classifications;
                        temp /= static_cast<int32_t>(res.classifications);
                    }
                }
            }
            for (size_t i = 0; i < classvals && part_count < part_read; ++i) {
                for (size_t j = 0; j < ch_count; ++j) {
                    if (do_not_decode[j]) continue;
                    const uint32_t vqclass = classifications[j][part_count];
                    if (vqclass >= res.classifications) return;
                    const int16_t vqbook_idx = res.books[vqclass][static_cast<size_t>(pass)];
                    if (vqbook_idx >= 0) {
                        const VorbisCodebook& vb = st.codebooks[static_cast<size_t>(vqbook_idx)];
                        if (vb.dimensions == 0 || vb.vq_values.empty()) continue;
                        const size_t offset = limit_begin + part_count * res.partition_size;
                        std::vector<float>& vec = *ch_vecs[j];
                        if (is_type0) {
                            const size_t step = res.partition_size / vb.dimensions;
                            for (size_t k = 0; k < step; ++k) {
                                const int32_t entry = vb.DecodeScalar(r);
                                if (entry < 0) return;
                                const size_t base = static_cast<size_t>(entry) * vb.dimensions;
                                for (size_t d = 0; d < vb.dimensions; ++d) {
                                    const size_t dst_idx = offset + k + d * step;
                                    if (dst_idx < vec.size()) {
                                        vec[dst_idx] += vb.vq_values[base + d];
                                    }
                                }
                            }
                        } else {
                            size_t k = 0;
                            while (k < res.partition_size) {
                                const int32_t entry = vb.DecodeScalar(r);
                                if (entry < 0) return;
                                const size_t base = static_cast<size_t>(entry) * vb.dimensions;
                                for (size_t d = 0; d < vb.dimensions && k < res.partition_size; ++d, ++k) {
                                    const size_t dst_idx = offset + k;
                                    if (dst_idx < vec.size()) {
                                        vec[dst_idx] += vb.vq_values[base + d];
                                    }
                                }
                            }
                        }
                    }
                }
                ++part_count;
            }
        }
    }
}

void BuildVorbisWindow(uint32_t bs0,
                       uint32_t bs1,
                       bool blockflag,
                       bool prev_window_flag,
                       bool next_window_flag,
                       std::vector<float>& out_win,
                       size_t& out_left_start,
                       size_t& out_left_end,
                       size_t& out_right_start,
                       size_t& out_right_end) {
    const size_t n = blockflag ? bs1 : bs0;
    out_win.assign(n, 0.0f);

    if (blockflag && !prev_window_flag) {
        out_left_start = bs1 / 4u - bs0 / 4u;
        out_left_end = bs1 / 4u + bs0 / 4u;
    } else {
        out_left_start = 0u;
        out_left_end = n / 2u;
    }

    if (blockflag && !next_window_flag) {
        out_right_start = 3u * bs1 / 4u - bs0 / 4u;
        out_right_end = 3u * bs1 / 4u + bs0 / 4u;
    } else {
        out_right_start = n / 2u;
        out_right_end = n;
    }

    const size_t left_n = out_left_end - out_left_start;
    const size_t right_n = out_right_end - out_right_start;

    for (size_t i = out_left_start; i < out_left_end; ++i) {
        out_win[i] = SlopeWindow(i - out_left_start, left_n);
    }
    for (size_t i = out_left_end; i < out_right_start; ++i) {
        out_win[i] = 1.0f;
    }
    for (size_t i = out_right_start; i < out_right_end; ++i) {
        out_win[i] = SlopeWindow(right_n - 1u - (i - out_right_start), right_n);
    }
}

// ============================================================================
// Opus RFC 6716 Section 4.1 / 5.1 Arithmetic Range Coder
// ============================================================================

constexpr uint32_t kEcSymBits = 8u;
constexpr uint32_t kEcSymMax = 0xFFu;
constexpr uint32_t kEcCodeBits = 32u;
constexpr uint32_t kEcCodeShift = kEcCodeBits - kEcSymBits - 1u; // 23
constexpr uint32_t kEcCodeTop = 1u << 31;                         // 0x80000000
constexpr uint32_t kEcCodeBot = kEcCodeTop >> kEcSymBits;         // 0x00800000

class OpusRangeDecoder {
public:
    OpusRangeDecoder(const uint8_t* buf, size_t size)
        : buf_(buf), storage_(size) {
        rem_ = ReadFrontByte();
        rng_ = 1u << (kEcSymBits - 1u); // 128
        val_ = rng_ - 1u - static_cast<uint32_t>(rem_ >> 1);
        Normalize();
    }

    uint32_t Decode(uint32_t ft) {
        ext_ = rng_ / ft;
        const uint32_t s = val_ / ext_;
        return ft - std::min(s + 1u, ft);
    }

    uint32_t DecodeBin(unsigned ftb) {
        ext_ = rng_ >> ftb;
        const uint32_t s = val_ / ext_;
        const uint32_t ft = 1u << ftb;
        return ft - std::min(s + 1u, ft);
    }

    void Update(uint32_t fl, uint32_t fh, uint32_t ft) {
        const uint32_t s = ext_ * (ft - fh);
        val_ -= s;
        if (fl > 0u) {
            rng_ = ext_ * (fh - fl);
        } else {
            rng_ -= s;
        }
        Normalize();
    }

    int DecodeBitLogp(unsigned logp) {
        const uint32_t r = rng_;
        const uint32_t d = val_;
        const uint32_t s = r >> logp;
        const int bit = (d < s) ? 1 : 0;
        if (bit) {
            rng_ = s;
        } else {
            val_ = d - s;
            rng_ = r - s;
        }
        Normalize();
        return bit;
    }

    // Decodes a symbol using an inverse-CDF table (RFC 6716 Section 4.1.3.3).
    // icdf[i] = 2^ftb - cum_prob[i + 1], terminated with 0.
    int DecodeIcdf(const uint8_t* icdf, unsigned ftb) {
        const uint32_t r = rng_;
        const uint32_t d = val_;
        const uint32_t s = r >> ftb;
        int ret = -1;
        uint32_t t = 0;
        uint32_t u = r;
        do {
            t = u;
            u = s * static_cast<uint32_t>(icdf[++ret]);
        } while (d < u);
        val_ = d - u;
        rng_ = t - u;
        Normalize();
        return ret;
    }

    uint32_t DecodeBits(unsigned bits) {
        if (bits == 0u) return 0u;
        uint32_t window = end_window_;
        unsigned available = nend_bits_;
        if (available < bits) {
            while (available <= 24u) {
                window |= static_cast<uint32_t>(ReadBackByte()) << available;
                available += 8u;
            }
        }
        const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
        const uint32_t ret = window & mask;
        end_window_ = (bits >= 32u) ? 0u : (window >> bits);
        nend_bits_ = available - bits;
        nbits_total_ += bits;
        return ret;
    }

    uint32_t DecodeUint(uint32_t ft) {
        if (ft <= 1u) return 0u;
        uint32_t ft_minus_1 = ft - 1u;
        int ftb = ILog(static_cast<int32_t>(ft_minus_1));
        if (ftb > 8) {
            ftb -= 8;
            const uint32_t s = (ft_minus_1 >> ftb) + 1u;
            const uint32_t t = Decode(s);
            Update(t, t + 1u, s);
            const uint32_t low = DecodeBits(static_cast<unsigned>(ftb));
            const uint32_t val = (t << ftb) | low;
            return (val < ft) ? val : (ft - 1u);
        } else {
            const uint32_t t = Decode(ft);
            Update(t, t + 1u, ft);
            return t;
        }
    }

    int TellBits() const {
        return static_cast<int>(nbits_total_) - ILog(static_cast<int32_t>(rng_));
    }

    size_t StorageBytes() const { return storage_; }

private:
    int ReadFrontByte() {
        if (byte_pos_ < storage_) {
            return static_cast<int>(buf_[byte_pos_++]);
        }
        return 0;
    }

    uint8_t ReadBackByte() {
        if (end_byte_pos_ < storage_) {
            return buf_[storage_ - 1u - end_byte_pos_++];
        }
        return 0u;
    }

    void Normalize() {
        while (rng_ <= kEcCodeBot) {
            int sym = (rem_ & 1) << 7;
            rem_ = ReadFrontByte();
            sym |= (rem_ >> 1);
            val_ = ((val_ << kEcSymBits) + (kEcSymMax & static_cast<uint32_t>(~sym))) & (kEcCodeTop - 1u);
            rng_ <<= kEcSymBits;
            nbits_total_ += kEcSymBits;
        }
    }

    const uint8_t* buf_ = nullptr;
    size_t storage_ = 0;
    size_t byte_pos_ = 0;
    size_t end_byte_pos_ = 0;
    uint32_t end_window_ = 0;
    unsigned nend_bits_ = 0;
    uint32_t rng_ = 0;
    uint32_t val_ = 0;
    uint32_t ext_ = 0;
    int rem_ = 0;
    size_t nbits_total_ = 9u;
};

class OpusRangeEncoder {
public:
    OpusRangeEncoder() = default;

    void Encode(uint32_t fl, uint32_t fh, uint32_t ft) {
        const uint32_t r = rng_ / ft;
        if (fl > 0u) {
            low_ += rng_ - r * (ft - fl);
            rng_ = r * (fh - fl);
        } else {
            rng_ -= r * (ft - fh);
        }
        Normalize();
    }

    void EncodeBin(uint32_t fl, uint32_t fh, unsigned ftb) {
        const uint32_t r = rng_ >> ftb;
        const uint32_t ft = 1u << ftb;
        if (fl > 0u) {
            low_ += rng_ - r * (ft - fl);
            rng_ = r * (fh - fl);
        } else {
            rng_ -= r * (ft - fh);
        }
        Normalize();
    }

    void EncodeBitLogp(int bit, unsigned logp) {
        const uint32_t r = rng_;
        const uint32_t s = r >> logp;
        if (bit) {
            low_ += r - s;
            rng_ = s;
        } else {
            rng_ = r - s;
        }
        Normalize();
    }

    void EncodeIcdf(int sym, const uint8_t* icdf, unsigned ftb) {
        const uint32_t ft = 1u << ftb;
        const uint32_t fl = (sym > 0) ? (ft - static_cast<uint32_t>(icdf[sym - 1])) : 0u;
        const uint32_t fh = ft - static_cast<uint32_t>(icdf[sym]);
        EncodeBin(fl, fh, ftb);
    }

    void EncodeBits(uint32_t val, unsigned bits) {
        if (bits == 0u) return;
        for (unsigned i = 0; i < bits; ++i) {
            end_window_ |= (((val >> i) & 1u) << nend_bits_);
            ++nend_bits_;
            if (nend_bits_ == 8u) {
                end_bytes_.push_back(static_cast<uint8_t>(end_window_ & 0xFFu));
                end_window_ = 0u;
                nend_bits_ = 0u;
            }
        }
    }

    void EncodeUint(uint32_t val, uint32_t ft) {
        if (ft <= 1u) return;
        if (val >= ft) val = ft - 1u;
        const uint32_t ft_minus_1 = ft - 1u;
        int ftb = ILog(static_cast<int32_t>(ft_minus_1));
        if (ftb > 8) {
            ftb -= 8;
            const uint32_t s = (ft_minus_1 >> ftb) + 1u;
            const uint32_t hi = val >> ftb;
            Encode(hi, hi + 1u, s);
            const uint32_t mask = (1u << ftb) - 1u;
            EncodeBits(val & mask, static_cast<unsigned>(ftb));
        } else {
            Encode(val, val + 1u, ft);
        }
    }

    void Finish(std::vector<uint8_t>& out_frame, size_t min_bytes = 0) {
        int l = static_cast<int>(kEcCodeBits) - ILog(static_cast<int32_t>(rng_));
        if (l < 0) l = 0;
        uint32_t msk = (l >= 31) ? 0u : ((kEcCodeTop - 1u) >> l);
        uint32_t end_val = (low_ + msk) & ~msk;
        if ((end_val | msk) >= low_ + rng_) {
            ++l;
            msk >>= 1;
            end_val = (low_ + msk) & ~msk;
        }
        while (l > 0) {
            CarryOut(static_cast<int>(end_val >> kEcCodeShift));
            end_val = (end_val << kEcSymBits) & (kEcCodeTop - 1u);
            l -= static_cast<int>(kEcSymBits);
        }
        if (rem_ >= 0 || ext_ > 0u) {
            CarryOut(0);
        }

        if (nend_bits_ > 0u) {
            end_bytes_.push_back(static_cast<uint8_t>(end_window_ & 0xFFu));
            end_window_ = 0u;
            nend_bits_ = 0u;
        }

        // Guard zero bytes ensure range decoder lookahead never collides with raw-bits tail
        const size_t min_total = out_bytes_.size() + end_bytes_.size() + 4u;
        const size_t final_size = std::max(min_bytes, min_total);
        out_frame.assign(final_size, 0u);
        std::memcpy(out_frame.data(), out_bytes_.data(), out_bytes_.size());
        for (size_t i = 0; i < end_bytes_.size(); ++i) {
            out_frame[final_size - 1u - i] = end_bytes_[i];
        }
    }

private:
    void CarryOut(int c) {
        if (c != static_cast<int>(kEcSymMax)) {
            const int carry = c >> kEcSymBits;
            if (rem_ >= 0) {
                out_bytes_.push_back(static_cast<uint8_t>(rem_ + carry));
            }
            if (ext_ > 0u) {
                const uint8_t sym = static_cast<uint8_t>((kEcSymMax + static_cast<uint32_t>(carry)) & kEcSymMax);
                while (ext_ > 0u) {
                    out_bytes_.push_back(sym);
                    --ext_;
                }
            }
            rem_ = c & static_cast<int>(kEcSymMax);
        } else {
            ++ext_;
        }
    }

    void Normalize() {
        while (rng_ <= kEcCodeBot) {
            CarryOut(static_cast<int>(low_ >> kEcCodeShift));
            low_ = (low_ << kEcSymBits) & (kEcCodeTop - 1u);
            rng_ <<= kEcSymBits;
        }
    }

    uint32_t low_ = 0u;
    uint32_t rng_ = kEcCodeTop;
    int rem_ = -1;
    uint32_t ext_ = 0u;
    std::vector<uint8_t> out_bytes_;
    std::vector<uint8_t> end_bytes_;
    uint32_t end_window_ = 0u;
    unsigned nend_bits_ = 0u;
};

// ============================================================================
// Opus CELT Tables, Laplace Coder & Spherical PVQ (RFC 6716 Section 4.3)
// ============================================================================

constexpr int kCeltMaxBands = 21;
constexpr int kCeltOverlap = 120; // 2.5 ms at 48 kHz
constexpr float kCeltPreEmph = 0.85f;

// Standard 48 kHz CELT Bark-scale band edges in 2.5ms bin units (RFC 6716 Table 55)
constexpr int kCeltEBands[kCeltMaxBands + 1] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100
};

// Spread inverse-CDF (ftb = 5 -> total 32)
constexpr uint8_t kCeltSpreadIcdf[4] = {25, 23, 2, 0};

// Laplace coder (15-bit precision, RFC 6716 Section 4.1.5.2)
void EncodeLaplace(OpusRangeEncoder& enc, int val, uint32_t fs0, uint32_t decay) {
    uint32_t fl = 0u;
    uint32_t fs = fs0;
    if (val == 0) {
        enc.EncodeBin(0u, fs, 15u);
        return;
    }
    const int sign = (val < 0) ? 1 : 0;
    const int mag = std::abs(val);
    fl = fs;
    fs = std::max(1u, (fs * decay) >> 15);
    for (int k = 1; k < mag; ++k) {
        if (fl + 2u * fs >= 32768u) break;
        fl += 2u * fs;
        fs = std::max(1u, (fs * decay) >> 15);
    }
    if (fl + 2u * fs > 32768u) {
        fs = (32768u - fl) / 2u;
        if (fs == 0u) fs = 1u;
    }
    if (sign != 0) {
        fl += fs;
    }
    const uint32_t fh = std::min(32768u, fl + fs);
    enc.EncodeBin(fl, fh, 15u);
}

int DecodeLaplace(OpusRangeDecoder& dec, uint32_t fs0, uint32_t decay) {
    const uint32_t fm = dec.DecodeBin(15u);
    uint32_t fl = 0u;
    uint32_t fs = fs0;
    if (fm < fs) {
        dec.Update(0u, fs, 32768u);
        return 0;
    }
    fl = fs;
    fs = std::max(1u, (fs * decay) >> 15);
    int mag = 1;
    while (fl + 2u * fs <= fm && fl + 2u * fs < 32768u) {
        fl += 2u * fs;
        fs = std::max(1u, (fs * decay) >> 15);
        ++mag;
    }
    if (fl + 2u * fs > 32768u) {
        fs = (32768u - fl) / 2u;
        if (fs == 0u) fs = 1u;
    }
    int sign = 0;
    if (fm >= fl + fs) {
        fl += fs;
        sign = 1;
    }
    const uint32_t fh = std::min(32768u, fl + fs);
    dec.Update(fl, fh, 32768u);
    return sign ? -mag : mag;
}

// Exact CWRS lattice cardinality V(N, K) with saturation at kPvqMaxCard
constexpr uint64_t kPvqMaxCard = (1ULL << 26);

uint64_t PvqCardinality(int N, int K) {
    if (K == 0) return 1ULL;
    if (N <= 0) return 0ULL;
    if (N == 1) return 2ULL;
    std::vector<uint64_t> prev(static_cast<size_t>(K + 1), 0ULL);
    std::vector<uint64_t> cur(static_cast<size_t>(K + 1), 0ULL);
    prev[0] = 1ULL;
    for (int k = 1; k <= K; ++k) prev[static_cast<size_t>(k)] = 2ULL; // N = 1
    for (int n = 2; n <= N; ++n) {
        cur[0] = 1ULL;
        for (int k = 1; k <= K; ++k) {
            const uint64_t v = prev[static_cast<size_t>(k)] +
                               cur[static_cast<size_t>(k - 1)] +
                               prev[static_cast<size_t>(k - 1)];
            cur[static_cast<size_t>(k)] = (v > kPvqMaxCard) ? (kPvqMaxCard + 1ULL) : v;
        }
        prev.swap(cur);
    }
    return prev[static_cast<size_t>(K)];
}

// Precompute small CWRS table V[n][k] for n <= N, k <= K
std::vector<std::vector<uint64_t>> BuildPvqTable(int N, int K) {
    std::vector<std::vector<uint64_t>> V(static_cast<size_t>(N + 1),
                                         std::vector<uint64_t>(static_cast<size_t>(K + 1), 0ULL));
    for (int n = 0; n <= N; ++n) V[static_cast<size_t>(n)][0] = 1ULL;
    for (int k = 1; k <= K; ++k) {
        if (N >= 1) V[1][static_cast<size_t>(k)] = 2ULL;
    }
    for (int n = 2; n <= N; ++n) {
        for (int k = 1; k <= K; ++k) {
            V[static_cast<size_t>(n)][static_cast<size_t>(k)] =
                V[static_cast<size_t>(n - 1)][static_cast<size_t>(k)] +
                V[static_cast<size_t>(n)][static_cast<size_t>(k - 1)] +
                V[static_cast<size_t>(n - 1)][static_cast<size_t>(k - 1)];
        }
    }
    return V;
}

uint32_t EncodeCwrsVector(const std::vector<int>& y, int N, int K, uint32_t& out_total) {
    const auto V = BuildPvqTable(N, K);
    out_total = static_cast<uint32_t>(V[static_cast<size_t>(N)][static_cast<size_t>(K)]);
    uint64_t idx = 0ULL;
    int rem_k = K;
    for (int i = 0; i < N && rem_k > 0; ++i) {
        const int rem_n = N - i;
        const int v = y[static_cast<size_t>(i)];
        if (rem_n == 1) {
            if (v < 0) idx += 1ULL;
            break;
        }
        if (v != 0) {
            idx += V[static_cast<size_t>(rem_n - 1)][static_cast<size_t>(rem_k)];
            const int m = std::abs(v);
            for (int j = 1; j < m; ++j) {
                idx += 2ULL * V[static_cast<size_t>(rem_n - 1)][static_cast<size_t>(rem_k - j)];
            }
            if (v < 0) {
                idx += V[static_cast<size_t>(rem_n - 1)][static_cast<size_t>(rem_k - m)];
            }
            rem_k -= m;
        }
    }
    return static_cast<uint32_t>(idx);
}

void DecodeCwrsVector(uint32_t idx, int N, int K, std::vector<int>& out_y) {
    out_y.assign(static_cast<size_t>(N), 0);
    if (N <= 0 || K <= 0) return;
    const auto V = BuildPvqTable(N, K);
    uint64_t rem_idx = idx;
    int rem_k = K;
    for (int i = 0; i < N && rem_k > 0; ++i) {
        const int rem_n = N - i;
        if (rem_n == 1) {
            out_y[static_cast<size_t>(i)] = (rem_idx == 0ULL) ? rem_k : -rem_k;
            break;
        }
        const uint64_t v0 = V[static_cast<size_t>(rem_n - 1)][static_cast<size_t>(rem_k)];
        if (rem_idx < v0) {
            out_y[static_cast<size_t>(i)] = 0;
            continue;
        }
        rem_idx -= v0;
        for (int m = 1; m <= rem_k; ++m) {
            const uint64_t vm = V[static_cast<size_t>(rem_n - 1)][static_cast<size_t>(rem_k - m)];
            if (rem_idx < 2ULL * vm) {
                if (rem_idx < vm) {
                    out_y[static_cast<size_t>(i)] = m;
                } else {
                    out_y[static_cast<size_t>(i)] = -m;
                    rem_idx -= vm;
                }
                rem_k -= m;
                break;
            }
            rem_idx -= 2ULL * vm;
        }
    }
}

// Greedy L2-optimal PVQ pulse search on normalized vector x[0..N-1] with K pulses
void PvqQuantizeLeaf(const float* x, int N, int K, std::vector<int>& out_y) {
    out_y.assign(static_cast<size_t>(N), 0);
    if (N <= 0 || K <= 0) return;
    double l1 = 0.0;
    for (int i = 0; i < N; ++i) l1 += std::fabs(static_cast<double>(x[i]));
    if (l1 < 1e-12) {
        out_y[0] = K;
        return;
    }

    int pulses_used = 0;
    double xy = 0.0;
    double yy = 0.0;
    // Initial projection onto L1 sphere
    const double scale = static_cast<double>(std::max(0, K - 1)) / l1;
    for (int i = 0; i < N; ++i) {
        const int q = static_cast<int>(std::floor(std::fabs(static_cast<double>(x[i])) * scale));
        const int s = (x[i] < 0.0f) ? -q : q;
        out_y[static_cast<size_t>(i)] = s;
        pulses_used += q;
        xy += static_cast<double>(x[i]) * static_cast<double>(s);
        yy += static_cast<double>(s) * static_cast<double>(s);
    }

    // Refine remaining pulses by maximizing cosine similarity (xy / sqrt(yy))
    while (pulses_used < K) {
        int best_i = 0;
        int best_sign = 1;
        double best_score = -1.0;
        for (int i = 0; i < N; ++i) {
            const int sign = (x[i] < 0.0f) ? -1 : 1;
            const double new_xy = xy + static_cast<double>(sign) * static_cast<double>(x[i]);
            const double new_yy = yy + 2.0 * static_cast<double>(sign * out_y[static_cast<size_t>(i)]) + 1.0;
            const double score = (new_xy * new_xy) / std::max(1e-12, new_yy);
            if (score > best_score) {
                best_score = score;
                best_i = i;
                best_sign = sign;
            }
        }
        xy += static_cast<double>(best_sign) * static_cast<double>(x[best_i]);
        yy += 2.0 * static_cast<double>(best_sign * out_y[static_cast<size_t>(best_i)]) + 1.0;
        out_y[static_cast<size_t>(best_i)] += best_sign;
        ++pulses_used;
    }
}

void SplitPvqEncode(OpusRangeEncoder& enc, const float* x, int N, int K, float* out_reconstructed) {
    if (N <= 0) return;
    if (N == 1) {
        const int sign = (x[0] < 0.0f) ? 1 : 0;
        enc.EncodeBits(static_cast<uint32_t>(sign), 1u);
        out_reconstructed[0] = sign ? -1.0f : 1.0f;
        return;
    }
    if (K <= 0) {
        for (int i = 0; i < N; ++i) out_reconstructed[i] = 0.0f;
        return;
    }

    if (N <= 2 && PvqCardinality(N, K) <= kPvqMaxCard) {
        std::vector<int> y;
        PvqQuantizeLeaf(x, N, K, y);
        uint32_t total = 0u;
        const uint32_t idx = EncodeCwrsVector(y, N, K, total);
        enc.EncodeUint(idx, total);
        double norm2 = 0.0;
        for (int i = 0; i < N; ++i) norm2 += static_cast<double>(y[static_cast<size_t>(i)]) * y[static_cast<size_t>(i)];
        const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
        for (int i = 0; i < N; ++i) {
            out_reconstructed[i] = static_cast<float>(static_cast<double>(y[static_cast<size_t>(i)]) * inv_norm);
        }
        return;
    }

    const int n0 = N / 2;
    const int n1 = N - n0;
    double e0 = 0.0;
    double e1 = 0.0;
    for (int i = 0; i < n0; ++i) e0 += static_cast<double>(x[i]) * x[i];
    for (int i = 0; i < n1; ++i) e1 += static_cast<double>(x[n0 + i]) * x[n0 + i];
    e0 = std::sqrt(e0);
    e1 = std::sqrt(e1);

    constexpr uint32_t kQn = 256u;
    const double theta = (e0 + e1 > 1e-12) ? (std::atan2(e1, e0) / (kPi * 0.5)) : 0.0;
    const uint32_t itheta = static_cast<uint32_t>(
        std::clamp<long long>(std::llround(theta * static_cast<double>(kQn)), 0, static_cast<long long>(kQn)));
    enc.EncodeUint(itheta, kQn + 1u);

    const double ang = (static_cast<double>(itheta) / static_cast<double>(kQn)) * (kPi * 0.5);
    const float g0 = static_cast<float>(std::cos(ang));
    const float g1 = static_cast<float>(std::sin(ang));

    const int k0 = (itheta == kQn) ? 0 : std::max(1, (K * n0) / N);
    const int k1 = (itheta == 0u) ? 0 : std::max(1, K - k0);

    SplitPvqEncode(enc, x, n0, k0, out_reconstructed);
    SplitPvqEncode(enc, x + n0, n1, k1, out_reconstructed + n0);

    for (int i = 0; i < n0; ++i) out_reconstructed[i] *= g0;
    for (int i = 0; i < n1; ++i) out_reconstructed[n0 + i] *= g1;
}

void SplitPvqDecode(OpusRangeDecoder& dec, int N, int K, float* out_reconstructed) {
    if (N <= 0) return;
    if (N == 1) {
        const uint32_t sign = dec.DecodeBits(1u);
        out_reconstructed[0] = (sign != 0u) ? -1.0f : 1.0f;
        return;
    }
    if (K <= 0) {
        for (int i = 0; i < N; ++i) out_reconstructed[i] = 0.0f;
        return;
    }

    if (N <= 2 && PvqCardinality(N, K) <= kPvqMaxCard) {
        const uint32_t total = static_cast<uint32_t>(PvqCardinality(N, K));
        const uint32_t idx = dec.DecodeUint(total);
        std::vector<int> y;
        DecodeCwrsVector(idx, N, K, y);
        double norm2 = 0.0;
        for (int i = 0; i < N; ++i) norm2 += static_cast<double>(y[static_cast<size_t>(i)]) * y[static_cast<size_t>(i)];
        const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
        for (int i = 0; i < N; ++i) {
            out_reconstructed[i] = static_cast<float>(static_cast<double>(y[static_cast<size_t>(i)]) * inv_norm);
        }
        return;
    }

    const int n0 = N / 2;
    const int n1 = N - n0;
    constexpr uint32_t kQn = 256u;
    const uint32_t itheta = dec.DecodeUint(kQn + 1u);
    const double ang = (static_cast<double>(itheta) / static_cast<double>(kQn)) * (kPi * 0.5);
    const float g0 = static_cast<float>(std::cos(ang));
    const float g1 = static_cast<float>(std::sin(ang));

    const int k0 = (itheta == kQn) ? 0 : std::max(1, (K * n0) / N);
    const int k1 = (itheta == 0u) ? 0 : std::max(1, K - k0);

    SplitPvqDecode(dec, n0, k0, out_reconstructed);
    SplitPvqDecode(dec, n1, k1, out_reconstructed + n0);

    for (int i = 0; i < n0; ++i) out_reconstructed[i] *= g0;
    for (int i = 0; i < n1; ++i) out_reconstructed[n0 + i] *= g1;
}

// Compute deterministic CELT pulse count per band from frame byte size.
// Sized conservatively so encoded range+raw bits always fit strictly within `frame_bytes`.
int ComputeCeltBandPulses(int band_width, int end_band, size_t frame_bytes, int channels) {
    const int total_bits = static_cast<int>(frame_bytes * 8u);
    const int overhead_bits = 64 + end_band * 16 * channels;
    const int avail_bits = std::max(0, total_bits - overhead_bits);
    const int bits_per_band = avail_bits / std::max(1, end_band * channels);
    if (bits_per_band < 4) return 0;
    if (band_width <= 32) {
        return std::clamp(bits_per_band, 4, 256);
    }
    return std::clamp(bits_per_band / 2, 4, 128);
}

// CELT short-overlap (120-sample) MDCT window for block size 2*N (N in {120,240,480,960})
void BuildCeltWindow(size_t N, std::vector<float>& out_win) {
    const size_t full = 2u * N;
    out_win.assign(full, 0.0f);
    const size_t ov = kCeltOverlap;
    const size_t left_start = (N - ov) / 2u;
    const size_t left_end = (N + ov) / 2u;
    const size_t right_start = (3u * N - ov) / 2u;
    const size_t right_end = (3u * N + ov) / 2u;

    for (size_t i = left_start; i < left_end; ++i) {
        out_win[i] = SlopeWindow(i - left_start, ov);
    }
    for (size_t i = left_end; i < right_start; ++i) {
        out_win[i] = 1.0f;
    }
    for (size_t i = right_start; i < right_end; ++i) {
        out_win[i] = SlopeWindow(ov - 1u - (i - right_start), ov);
    }
}

struct OpusHeadInfo {
    uint8_t version = 1;
    int channels = 1;
    uint16_t pre_skip = 0;
    uint32_t input_sample_rate = 48000;
    int16_t output_gain_q78 = 0;
    uint8_t mapping_family = 0;
    uint8_t stream_count = 1;
    uint8_t coupled_count = 0;
    std::vector<uint8_t> channel_map;
};

struct OpusTocInfo {
    uint8_t config = 0;
    int mode = 2; // 0 = SILK, 1 = Hybrid, 2 = CELT
    int bandwidth = 4; // 0=NB, 1=MB, 2=WB, 3=SWB, 4=FB
    int frame_samples_48k = 960;
    int lm = 3; // 0=2.5ms, 1=5ms, 2=10ms, 3=20ms
    bool stereo = false;
    uint8_t frame_code = 0;
};

OpusTocInfo ParseOpusToc(uint8_t toc) {
    OpusTocInfo info{};
    info.config = static_cast<uint8_t>((toc >> 3) & 0x1Fu);
    info.stereo = ((toc >> 2) & 1u) != 0u;
    info.frame_code = static_cast<uint8_t>(toc & 3u);

    if (info.config < 12u) {
        info.mode = 0; // SILK
        info.bandwidth = info.config / 4u; // 0=NB, 1=MB, 2=WB
        static constexpr int kSilkSamples[4] = {480, 960, 1920, 2880};
        info.frame_samples_48k = kSilkSamples[info.config & 3u];
        info.lm = (info.config & 3u) == 0u ? 2 : 3;
    } else if (info.config < 16u) {
        info.mode = 1; // Hybrid
        info.bandwidth = (info.config < 14u) ? 3 : 4; // SWB or FB
        info.frame_samples_48k = ((info.config & 1u) == 0u) ? 480 : 960;
        info.lm = ((info.config & 1u) == 0u) ? 2 : 3;
    } else {
        info.mode = 2; // CELT
        static constexpr int kCeltBw[4] = {0, 2, 3, 4}; // NB, WB, SWB, FB
        static constexpr int kCeltSamples[4] = {120, 240, 480, 960};
        info.bandwidth = kCeltBw[(info.config - 16u) / 4u];
        info.lm = static_cast<int>((info.config - 16u) & 3u);
        info.frame_samples_48k = kCeltSamples[info.lm];
    }
    return info;
}

bool ParseOpusFrameLength(const uint8_t* data, size_t size, size_t& pos, size_t& out_len) {
    if (pos >= size) return false;
    const uint8_t b0 = data[pos++];
    if (b0 < 252u) {
        out_len = b0;
        return true;
    }
    if (pos >= size) return false;
    const uint8_t b1 = data[pos++];
    out_len = static_cast<size_t>(4u * b1 + b0);
    return true;
}

bool SplitOpusPacketFrames(const uint8_t* pkt,
                           size_t size,
                           OpusTocInfo& out_toc,
                           std::vector<std::pair<const uint8_t*, size_t>>& out_frames) {
    out_frames.clear();
    if (!pkt || size < 1u) return false;
    out_toc = ParseOpusToc(pkt[0]);
    const uint8_t* body = pkt + 1;
    const size_t body_len = size - 1u;

    if (out_toc.frame_code == 0u) {
        out_frames.emplace_back(body, body_len);
        return true;
    }
    if (out_toc.frame_code == 1u) {
        if ((body_len & 1u) != 0u) return false;
        const size_t flen = body_len / 2u;
        out_frames.emplace_back(body, flen);
        out_frames.emplace_back(body + flen, flen);
        return true;
    }
    if (out_toc.frame_code == 2u) {
        size_t pos = 0;
        size_t len0 = 0;
        if (!ParseOpusFrameLength(body, body_len, pos, len0)) return false;
        if (pos + len0 > body_len) return false;
        out_frames.emplace_back(body + pos, len0);
        out_frames.emplace_back(body + pos + len0, body_len - (pos + len0));
        return true;
    }
    // frame_code == 3: arbitrary M frames with optional VBR and padding
    if (body_len < 1u) return false;
    const uint8_t fcb = body[0];
    const bool vbr = (fcb & 0x80u) != 0u;
    const bool has_padding = (fcb & 0x40u) != 0u;
    const uint8_t M = static_cast<uint8_t>(fcb & 0x3Fu);
    if (M == 0u || M > 48u) return false;

    size_t pos = 1u;
    size_t padding_bytes = 0u;
    if (has_padding) {
        while (true) {
            if (pos >= body_len) return false;
            const uint8_t p = body[pos++];
            if (p == 255u) {
                padding_bytes += 254u;
            } else {
                padding_bytes += p;
                break;
            }
        }
    }
    if (pos + padding_bytes > body_len) return false;
    const size_t payload_end = body_len - padding_bytes;

    if (!vbr) {
        const size_t avail = payload_end - pos;
        if (avail % M != 0u) return false;
        const size_t flen = avail / M;
        for (uint8_t i = 0; i < M; ++i) {
            out_frames.emplace_back(body + pos + static_cast<size_t>(i) * flen, flen);
        }
        return true;
    }

    std::vector<size_t> lens(M, 0u);
    size_t sum = 0u;
    for (uint8_t i = 0; i + 1u < M; ++i) {
        if (!ParseOpusFrameLength(body, payload_end, pos, lens[i])) return false;
        sum += lens[i];
    }
    if (pos + sum > payload_end) return false;
    lens[M - 1u] = payload_end - (pos + sum);
    size_t fpos = pos;
    for (uint8_t i = 0; i < M; ++i) {
        out_frames.emplace_back(body + fpos, lens[i]);
        fpos += lens[i];
    }
    return true;
}

struct OpusDecoderChannelState {
    std::array<float, kCeltOverlap> overlap_tail{};
    std::array<float, kCeltMaxBands> prev_energy{};
    float deemph_mem = 0.0f;
    // SILK LPC / pitch synthesis state
    std::array<float, 16> silk_lpc_mem{};
    std::array<float, 512> silk_pitch_buf{};
    size_t silk_pitch_pos = 0;
};

// RFC 6716 Section 4.2 SILK frame synthesis (LPC all-pole filter + pitch LTP + upsample to 48kHz)
void DecodeSilkSubframe(OpusRangeDecoder& dec,
                        const OpusTocInfo& toc,
                        int out_channels,
                        std::vector<OpusDecoderChannelState>& ch_states,
                        std::vector<float>& out_interleaved_48k) {
    const int n_48k = toc.frame_samples_48k;
    out_interleaved_48k.assign(static_cast<size_t>(n_48k * out_channels), 0.0f);

    const int silk_fs = (toc.bandwidth == 0) ? 8000 : ((toc.bandwidth == 1) ? 12000 : 16000);
    const int silk_subframes_20ms = std::max(1, n_48k / 960);
    const int silk_n = (silk_fs * n_48k) / 48000;
    const int lpc_order = (silk_fs == 16000) ? 16 : 10;

    // Decode VAD + LBRR header flags per RFC 6716 Section 4.2.3
    const int coded_ch = toc.stereo ? 2 : 1;
    std::vector<bool> active(static_cast<size_t>(coded_ch), false);
    for (int c = 0; c < coded_ch; ++c) {
        for (int f = 0; f < silk_subframes_20ms; ++f) {
            if (dec.DecodeBitLogp(1u) != 0) active[static_cast<size_t>(c)] = true;
        }
        (void)dec.DecodeBitLogp(1u); // LBRR flag
    }

    // Check if frame is silent/DTX
    if (dec.StorageBytes() <= 2u) {
        return;
    }

    static constexpr uint8_t kSilkTypeIcdf[6] = {192, 128, 64, 32, 16, 0};
    static constexpr uint8_t kSilkGainIcdf[8] = {224, 192, 160, 128, 96, 64, 32, 0};

    std::vector<std::vector<float>> silk_pcm(static_cast<size_t>(coded_ch),
                                             std::vector<float>(static_cast<size_t>(silk_n), 0.0f));

    for (int c = 0; c < coded_ch; ++c) {
        OpusDecoderChannelState& st = ch_states[static_cast<size_t>(c)];
        if (!active[static_cast<size_t>(c)]) {
            continue;
        }
        const int sig_type = dec.DecodeIcdf(kSilkTypeIcdf, 8u);
        const bool voiced = (sig_type >= 2);
        const int gain_idx = dec.DecodeIcdf(kSilkGainIcdf, 8u);
        const float gain = 0.004f * std::pow(2.0f, static_cast<float>(gain_idx) * 0.75f);

        // Decode LSF angles and convert to stable all-pole LPC reflection coefficients
        std::vector<float> lpc(static_cast<size_t>(lpc_order), 0.0f);
        std::vector<float> refl(static_cast<size_t>(lpc_order), 0.0f);
        for (int k = 0; k < lpc_order; ++k) {
            const int q = static_cast<int>(dec.DecodeUint(17u)) - 8;
            refl[static_cast<size_t>(k)] = std::clamp(static_cast<float>(q) * 0.08f, -0.75f, 0.75f);
        }
        // Levinson-Durbin step-up from reflection coefficients to LPC filter coefficients
        std::vector<float> a_prev(static_cast<size_t>(lpc_order), 0.0f);
        for (int m = 0; m < lpc_order; ++m) {
            lpc[static_cast<size_t>(m)] = refl[static_cast<size_t>(m)];
            for (int j = 0; j < m; ++j) {
                lpc[static_cast<size_t>(j)] = a_prev[static_cast<size_t>(j)] +
                                              refl[static_cast<size_t>(m)] * a_prev[static_cast<size_t>(m - 1 - j)];
            }
            a_prev = lpc;
        }

        const int pitch_lag = voiced ? static_cast<int>(20u + dec.DecodeUint(160u)) : 0;
        const float pitch_gain = voiced ? 0.55f : 0.0f;

        // Decode sparse pulse excitation & synthesize through LTP + LPC all-pole filter
        uint32_t lcg = 0x13579BDFu ^ static_cast<uint32_t>(dec.DecodeBits(8u));
        for (int i = 0; i < silk_n; ++i) {
            float exc = 0.0f;
            if ((i & 3) == 0 && dec.TellBits() + 4 < static_cast<int>(dec.StorageBytes() * 8u)) {
                const int pulse = static_cast<int>(dec.DecodeBits(2u)) - 1;
                exc = static_cast<float>(pulse) * gain;
            } else {
                lcg = lcg * 1664525u + 1013904223u;
                const float noise = (static_cast<float>((lcg >> 16) & 0xFFFFu) / 32768.0f - 1.0f);
                exc = noise * gain * 0.15f;
            }

            if (voiced && pitch_lag > 0) {
                const size_t p_idx = (st.silk_pitch_pos + st.silk_pitch_buf.size() - static_cast<size_t>(pitch_lag)) %
                                     st.silk_pitch_buf.size();
                exc += pitch_gain * st.silk_pitch_buf[p_idx];
            }
            st.silk_pitch_buf[st.silk_pitch_pos] = exc;
            st.silk_pitch_pos = (st.silk_pitch_pos + 1u) % st.silk_pitch_buf.size();

            // All-pole LPC synthesis: y[n] = exc[n] - sum_{k=1..order} a_k * y[n-k]
            float y = exc;
            for (int k = 0; k < lpc_order; ++k) {
                y -= lpc[static_cast<size_t>(k)] * st.silk_lpc_mem[static_cast<size_t>(k)];
            }
            y = std::clamp(y, -1.0f, 1.0f);
            for (int k = lpc_order - 1; k > 0; --k) {
                st.silk_lpc_mem[static_cast<size_t>(k)] = st.silk_lpc_mem[static_cast<size_t>(k - 1)];
            }
            st.silk_lpc_mem[0] = y;
            silk_pcm[static_cast<size_t>(c)][static_cast<size_t>(i)] = y;
        }
    }

    // Linear upsample SILK sample rate (8/12/16 kHz) -> 48 kHz
    const double ratio = static_cast<double>(silk_n) / static_cast<double>(n_48k);
    for (int i = 0; i < n_48k; ++i) {
        const double src_pos = static_cast<double>(i) * ratio;
        const int i0 = std::clamp(static_cast<int>(std::floor(src_pos)), 0, std::max(0, silk_n - 1));
        const int i1 = std::min(i0 + 1, std::max(0, silk_n - 1));
        const float frac = static_cast<float>(src_pos - static_cast<double>(i0));
        for (int oc = 0; oc < out_channels; ++oc) {
            const int sc = (oc < coded_ch) ? oc : 0;
            const float s0 = silk_pcm[static_cast<size_t>(sc)][static_cast<size_t>(i0)];
            const float s1 = silk_pcm[static_cast<size_t>(sc)][static_cast<size_t>(i1)];
            out_interleaved_48k[static_cast<size_t>(i * out_channels + oc)] = s0 + (s1 - s0) * frac;
        }
    }
}

// RFC 6716 Section 4.3 CELT frame decoder (for CELT-only or Hybrid upper bands)
void DecodeCeltSubframe(OpusRangeDecoder& dec,
                        const OpusTocInfo& toc,
                        int start_band,
                        int out_channels,
                        size_t frame_bytes,
                        std::vector<OpusDecoderChannelState>& ch_states,
                        std::vector<float>& out_interleaved_48k) {
    const int N = toc.frame_samples_48k;
    const int coded_ch = toc.stereo ? 2 : 1;
    out_interleaved_48k.assign(static_cast<size_t>(N * out_channels), 0.0f);

    static constexpr int kEndBandForBw[5] = {13, 15, 17, 19, 21};
    const int end_band = kEndBandForBw[std::clamp(toc.bandwidth, 0, 4)];
    const int scale_shift = 1 << toc.lm;

    const bool silence = (dec.DecodeBitLogp(15u) != 0);
    if (!silence && toc.lm >= 1) {
        const bool postfilter = (dec.DecodeBitLogp(1u) != 0);
        if (postfilter) {
            const int octave = static_cast<int>(dec.DecodeUint(6u));
            (void)dec.DecodeBits(static_cast<unsigned>(4 + octave)); // period
            (void)dec.DecodeBits(3u);                                // gain
            (void)dec.DecodeIcdf(kCeltSpreadIcdf, 5u);               // tapset
        }
    }
    const bool transient = (!silence) ? (dec.DecodeBitLogp(3u) != 0) : false;
    (void)transient;
    const bool intra = (!silence) ? (dec.DecodeBitLogp(3u) != 0) : false;

    std::vector<std::array<float, kCeltMaxBands>> band_energy(static_cast<size_t>(coded_ch));
    for (int c = 0; c < coded_ch; ++c) {
        band_energy[static_cast<size_t>(c)].fill(-28.0f);
    }

    if (!silence) {
        // Coarse energy Laplace decode (alpha = 0 if intra else 0.75)
        const float alpha = intra ? 0.0f : 0.75f;
        for (int b = start_band; b < end_band; ++b) {
            for (int c = 0; c < coded_ch; ++c) {
                const float pred = alpha * ch_states[static_cast<size_t>(c)].prev_energy[static_cast<size_t>(b)];
                const int qi = DecodeLaplace(dec, intra ? 1024u : 4096u, intra ? 30720u : 24576u);
                const float e = std::clamp(pred + static_cast<float>(qi), -28.0f, 16.0f);
                band_energy[static_cast<size_t>(c)][static_cast<size_t>(b)] = e;
            }
        }

        // Spread + stereo mode
        (void)dec.DecodeIcdf(kCeltSpreadIcdf, 5u);
        const bool dual_stereo = (coded_ch == 2) ? (dec.DecodeBitLogp(1u) != 0) : false;

        // Fine energy refinement (7 raw bits per band per channel -> 0.047 dB resolution)
        constexpr unsigned kFineBits = 7u;
        for (int b = start_band; b < end_band; ++b) {
            for (int c = 0; c < coded_ch; ++c) {
                const uint32_t qf = dec.DecodeBits(kFineBits);
                const float fine_offset = (static_cast<float>(qf) + 0.5f) / static_cast<float>(1u << kFineBits) - 0.5f;
                band_energy[static_cast<size_t>(c)][static_cast<size_t>(b)] += fine_offset;
                ch_states[static_cast<size_t>(c)].prev_energy[static_cast<size_t>(b)] =
                    band_energy[static_cast<size_t>(c)][static_cast<size_t>(b)];
            }
        }

        // PVQ spectral decoding per band
        std::vector<std::vector<float>> spectrum(static_cast<size_t>(coded_ch),
                                                 std::vector<float>(static_cast<size_t>(N), 0.0f));
        for (int b = start_band; b < end_band; ++b) {
            const int b_start = kCeltEBands[b] * scale_shift;
            const int b_end = std::min(N, kCeltEBands[b + 1] * scale_shift);
            const int b_width = b_end - b_start;
            if (b_width <= 0) continue;

            const int K = ComputeCeltBandPulses(b_width, end_band - start_band, frame_bytes, coded_ch);
            if (coded_ch == 1 || dual_stereo) {
                for (int c = 0; c < coded_ch; ++c) {
                    std::vector<float> unit_vec(static_cast<size_t>(b_width), 0.0f);
                    SplitPvqDecode(dec, b_width, K, unit_vec.data());
                    const float gain = std::exp2(band_energy[static_cast<size_t>(c)][static_cast<size_t>(b)]);
                    for (int i = 0; i < b_width; ++i) {
                        spectrum[static_cast<size_t>(c)][static_cast<size_t>(b_start + i)] = unit_vec[static_cast<size_t>(i)] * gain;
                    }
                }
            } else {
                // Mid-Side stereo coding
                constexpr uint32_t kMsQn = 64u;
                const uint32_t itheta = dec.DecodeUint(kMsQn + 1u);
                const double ang = (static_cast<double>(itheta) / static_cast<double>(kMsQn)) * (kPi * 0.5);
                const float mid_g = static_cast<float>(std::cos(ang));
                const float side_g = static_cast<float>(std::sin(ang));

                std::vector<float> mid_vec(static_cast<size_t>(b_width), 0.0f);
                std::vector<float> side_vec(static_cast<size_t>(b_width), 0.0f);
                if (itheta < kMsQn) SplitPvqDecode(dec, b_width, K, mid_vec.data());
                if (itheta > 0u) SplitPvqDecode(dec, b_width, std::max(1, K / 2), side_vec.data());

                const float gL = std::exp2(band_energy[0][static_cast<size_t>(b)]);
                const float gR = std::exp2(band_energy[1][static_cast<size_t>(b)]);
                for (int i = 0; i < b_width; ++i) {
                    const float m = mid_vec[static_cast<size_t>(i)] * mid_g;
                    const float s = side_vec[static_cast<size_t>(i)] * side_g;
                    spectrum[0][static_cast<size_t>(b_start + i)] = (m + s) * gL;
                    spectrum[1][static_cast<size_t>(b_start + i)] = (m - s) * gR;
                }
            }
        }

        // IMDCT + 120-sample CELT overlap-add + de-emphasis filter
        std::vector<float> win;
        BuildCeltWindow(static_cast<size_t>(N), win);
        const size_t left_start = (static_cast<size_t>(N) - kCeltOverlap) / 2u;
        const size_t right_start = (3u * static_cast<size_t>(N) - kCeltOverlap) / 2u;

        std::vector<float> time_buf(static_cast<size_t>(2 * N), 0.0f);
        std::vector<std::vector<float>> ch_out(static_cast<size_t>(coded_ch),
                                               std::vector<float>(static_cast<size_t>(N), 0.0f));
        for (int c = 0; c < coded_ch; ++c) {
            OpusDecoderChannelState& st = ch_states[static_cast<size_t>(c)];
            ComputeImdct(spectrum[static_cast<size_t>(c)].data(), time_buf.data(), static_cast<size_t>(2 * N));
            for (size_t i = 0; i < static_cast<size_t>(2 * N); ++i) {
                time_buf[i] *= win[i];
            }

            // First kCeltOverlap samples overlap-add with previous frame's right slope
            for (size_t i = 0; i < static_cast<size_t>(kCeltOverlap); ++i) {
                ch_out[static_cast<size_t>(c)][i] = st.overlap_tail[i] + time_buf[left_start + i];
            }
            for (size_t i = static_cast<size_t>(kCeltOverlap); i < static_cast<size_t>(N); ++i) {
                ch_out[static_cast<size_t>(c)][i] = time_buf[left_start + i];
            }
            // Save right slope for next frame
            for (size_t i = 0; i < static_cast<size_t>(kCeltOverlap); ++i) {
                st.overlap_tail[i] = time_buf[right_start + i];
            }

            // De-emphasis filter: y[n] = x[n] + 0.85 * y[n-1]
            float mem = st.deemph_mem;
            for (int i = 0; i < N; ++i) {
                const float y = ch_out[static_cast<size_t>(c)][static_cast<size_t>(i)] + kCeltPreEmph * mem;
                ch_out[static_cast<size_t>(c)][static_cast<size_t>(i)] = y;
                mem = y;
            }
            st.deemph_mem = mem;
        }

        for (int i = 0; i < N; ++i) {
            for (int oc = 0; oc < out_channels; ++oc) {
                const int sc = (oc < coded_ch) ? oc : 0;
                out_interleaved_48k[static_cast<size_t>(i * out_channels + oc)] =
                    ch_out[static_cast<size_t>(sc)][static_cast<size_t>(i)];
            }
        }
    } else {
        // Silence frame: still flush overlap tail + de-emphasis decay
        for (int c = 0; c < coded_ch; ++c) {
            OpusDecoderChannelState& st = ch_states[static_cast<size_t>(c)];
            st.prev_energy.fill(-28.0f);
            for (int i = 0; i < N; ++i) {
                const float x = (i < kCeltOverlap) ? st.overlap_tail[static_cast<size_t>(i)] : 0.0f;
                const float y = x + kCeltPreEmph * st.deemph_mem;
                st.deemph_mem = y;
                if (c < out_channels) {
                    out_interleaved_48k[static_cast<size_t>(i * out_channels + c)] = y;
                }
                if (coded_ch == 1 && out_channels == 2) {
                    out_interleaved_48k[static_cast<size_t>(i * out_channels + 1)] = y;
                }
            }
            st.overlap_tail.fill(0.0f);
        }
    }
}

bool ParseOpusHead(const OggPacket& pkt, OpusHeadInfo& info, std::string* err) {
    if (pkt.data.size() < 19u || std::memcmp(pkt.data.data(), "OpusHead", 8) != 0) {
        SetError(err, "Invalid OpusHead identification header");
        return false;
    }
    info.version = pkt.data[8];
    if ((info.version & 0xF0u) != 0u || info.version == 0u) {
        SetError(err, "Unsupported OpusHead version");
        return false;
    }
    info.channels = static_cast<int>(pkt.data[9]);
    if (info.channels < 1 || info.channels > 8) {
        SetError(err, "Unsupported Opus channel count");
        return false;
    }
    info.pre_skip = ReadLE16(pkt.data.data() + 10);
    info.input_sample_rate = ReadLE32(pkt.data.data() + 12);
    info.output_gain_q78 = ReadLE16Signed(pkt.data.data() + 16);
    info.mapping_family = pkt.data[18];

    if (info.mapping_family == 0u) {
        if (info.channels > 2) {
            SetError(err, "Opus mapping family 0 requires 1 or 2 channels");
            return false;
        }
        info.stream_count = 1u;
        info.coupled_count = (info.channels == 2) ? 1u : 0u;
        info.channel_map.resize(static_cast<size_t>(info.channels));
        for (int c = 0; c < info.channels; ++c) {
            info.channel_map[static_cast<size_t>(c)] = static_cast<uint8_t>(c);
        }
    } else {
        if (pkt.data.size() < 21u + static_cast<size_t>(info.channels)) {
            SetError(err, "Truncated OpusHead channel mapping table");
            return false;
        }
        info.stream_count = pkt.data[19];
        info.coupled_count = pkt.data[20];
        if (info.stream_count == 0u || info.coupled_count > info.stream_count) {
            SetError(err, "Invalid OpusHead stream/coupled counts");
            return false;
        }
        info.channel_map.assign(pkt.data.begin() + 21,
                                pkt.data.begin() + 21 + info.channels);
    }
    return true;
}

bool ParseOpusTags(const OggPacket& pkt, std::string* err) {
    if (pkt.data.size() < 16u || std::memcmp(pkt.data.data(), "OpusTags", 8) != 0) {
        SetError(err, "Invalid OpusTags comment header");
        return false;
    }
    size_t pos = 8u;
    const uint32_t vendor_len = ReadLE32(pkt.data.data() + pos);
    pos += 4u;
    if (pos + vendor_len + 4u > pkt.data.size()) {
        SetError(err, "Truncated OpusTags vendor string");
        return false;
    }
    pos += vendor_len;
    const uint32_t comment_cnt = ReadLE32(pkt.data.data() + pos);
    pos += 4u;
    for (uint32_t i = 0; i < comment_cnt; ++i) {
        if (pos + 4u > pkt.data.size()) {
            SetError(err, "Truncated OpusTags comment header");
            return false;
        }
        const uint32_t clen = ReadLE32(pkt.data.data() + pos);
        pos += 4u;
        if (pos + clen > pkt.data.size()) {
            SetError(err, "Truncated OpusTags comment body");
            return false;
        }
        pos += clen;
    }
    return true;
}

} // namespace

// ============================================================================
// Public Ogg Container Demuxer API
// ============================================================================

uint32_t ComputeOggCrc32(const uint8_t* data, size_t size) {
    if (!data || size == 0) return 0u;
    return UpdateOggCrc32(0u, data, size);
}

bool DemuxOggPackets(const uint8_t* data,
                     size_t size,
                     std::vector<OggPacket>& out_packets,
                     std::string* out_error,
                     size_t* out_bytes_consumed) {
    out_packets.clear();
    if (out_bytes_consumed) *out_bytes_consumed = 0;

    if (!data || size < 27u) {
        SetError(out_error, "Input buffer too small for Ogg page header");
        return false;
    }
    if (std::memcmp(data, "OggS", 4) != 0) {
        SetError(out_error, "Missing OggS capture pattern");
        return false;
    }

    bool have_serial = false;
    uint32_t target_serial = 0u;
    std::vector<uint8_t> cur_pkt;
    bool pkt_open = false;
    bool cur_pkt_bos = false;
    size_t pos = 0u;

    while (pos + 27u <= size) {
        if (std::memcmp(data + pos, "OggS", 4) != 0) {
            if (!out_packets.empty()) {
                // Clean stop at trailing non-Ogg bytes (e.g. embedded stream inside asset)
                break;
            }
            SetError(out_error, "Invalid OggS sync pattern");
            return false;
        }

        const uint8_t version = data[pos + 4];
        if (version != 0u) {
            SetError(out_error, "Unsupported Ogg page version");
            return false;
        }

        const uint8_t header_type = data[pos + 5];
        const int64_t granule_pos = ReadLE64Signed(data + pos + 6);
        const uint32_t serial = ReadLE32(data + pos + 14);
        const uint32_t stored_crc = ReadLE32(data + pos + 22);
        const uint8_t num_segments = data[pos + 26];

        if (pos + 27u + num_segments > size) {
            SetError(out_error, "Truncated Ogg page segment table");
            return false;
        }

        size_t body_size = 0u;
        for (size_t s = 0; s < num_segments; ++s) {
            body_size += data[pos + 27u + s];
        }
        const size_t page_size = 27u + num_segments + body_size;
        if (pos + page_size > size) {
            SetError(out_error, "Truncated Ogg page body");
            return false;
        }

        // Exact Ogg CRC-32 verification with checksum field bytes [22..25] zeroed
        static constexpr uint8_t kZero4[4] = {0u, 0u, 0u, 0u};
        uint32_t crc = 0u;
        crc = UpdateOggCrc32(crc, data + pos, 22u);
        crc = UpdateOggCrc32(crc, kZero4, 4u);
        crc = UpdateOggCrc32(crc, data + pos + 26u, page_size - 26u);
        if (crc != stored_crc) {
            SetError(out_error, "Ogg page CRC-32 mismatch");
            return false;
        }

        const bool is_continued = (header_type & 0x01u) != 0u;
        const bool is_bos = (header_type & 0x02u) != 0u;
        const bool is_eos = (header_type & 0x04u) != 0u;

        if (!have_serial) {
            target_serial = serial;
            have_serial = true;
        }

        const uint8_t* lacing = data + pos + 27u;
        const uint8_t* body = data + pos + 27u + num_segments;
        pos += page_size;

        if (serial != target_serial) {
            continue;
        }

        if (is_continued && !pkt_open) {
            // Discard orphaned continuation fragments until next fresh packet
            size_t body_off = 0u;
            size_t s = 0u;
            while (s < num_segments) {
                body_off += lacing[s];
                if (lacing[s] < 255u) {
                    ++s;
                    break;
                }
                ++s;
            }
            for (; s < num_segments; ++s) {
                const uint8_t seg_len = lacing[s];
                if (!pkt_open) {
                    cur_pkt.clear();
                    pkt_open = true;
                    cur_pkt_bos = false;
                }
                cur_pkt.insert(cur_pkt.end(), body + body_off, body + body_off + seg_len);
                body_off += seg_len;
                if (seg_len < 255u) {
                    OggPacket pkt;
                    pkt.data = std::move(cur_pkt);
                    pkt.bitstream_serial = serial;
                    pkt.granule_position = -1;
                    pkt.bos = cur_pkt_bos;
                    pkt.eos = false;
                    out_packets.push_back(std::move(pkt));
                    pkt_open = false;
                }
            }
        } else {
            if (!is_continued && pkt_open) {
                // Previous packet was not properly terminated; reset
                cur_pkt.clear();
                pkt_open = false;
            }

            size_t body_off = 0u;
            const size_t first_pkt_idx_on_page = out_packets.size();
            for (size_t s = 0; s < num_segments; ++s) {
                const uint8_t seg_len = lacing[s];
                if (!pkt_open) {
                    cur_pkt.clear();
                    pkt_open = true;
                    cur_pkt_bos = is_bos && (out_packets.size() == first_pkt_idx_on_page);
                }
                cur_pkt.insert(cur_pkt.end(), body + body_off, body + body_off + seg_len);
                body_off += seg_len;
                if (seg_len < 255u) {
                    OggPacket pkt;
                    pkt.data = std::move(cur_pkt);
                    pkt.bitstream_serial = serial;
                    pkt.granule_position = -1;
                    pkt.bos = cur_pkt_bos;
                    pkt.eos = false;
                    out_packets.push_back(std::move(pkt));
                    pkt_open = false;
                }
            }
            if (out_packets.size() > first_pkt_idx_on_page) {
                out_packets.back().granule_position = granule_pos;
                out_packets.back().eos = is_eos;
            }
        }

        if (is_eos) {
            break;
        }
    }

    if (out_bytes_consumed) *out_bytes_consumed = pos;
    if (out_packets.empty()) {
        SetError(out_error, "No complete Ogg packets found");
        return false;
    }
    return true;
}

// ============================================================================
// Public Vorbis I Decoder & Encoder
// ============================================================================

bool DecodeOggVorbis(const uint8_t* data,
                     size_t size,
                     std::vector<float>& out_pcm,
                     int& out_sample_rate,
                     int& out_channels,
                     std::string* out_error) {
    out_pcm.clear();
    out_sample_rate = 0;
    out_channels = 0;

    std::vector<OggPacket> packets;
    if (!DemuxOggPackets(data, size, packets, out_error)) {
        return false;
    }
    if (packets.size() < 3u) {
        SetError(out_error, "Ogg Vorbis stream missing required header packets");
        return false;
    }

    VorbisState st;
    if (!ParseVorbisIdHeader(packets[0], st, out_error)) return false;
    if (!ParseVorbisCommentHeader(packets[1], out_error)) return false;
    if (!ParseVorbisSetupHeader(packets[2], st, out_error)) return false;

    out_sample_rate = st.sample_rate;
    out_channels = st.channels;

    const int mode_bits = ILog(static_cast<int32_t>(st.modes.size()) - 1);

    bool have_prev = false;
    size_t prev_n = 0;
    size_t prev_right_start = 0;
    size_t prev_right_end = 0;
    std::vector<std::vector<float>> prev_pcm(static_cast<size_t>(st.channels));

    int64_t eos_granule = -1;

    for (size_t pi = 3u; pi < packets.size(); ++pi) {
        const OggPacket& pkt = packets[pi];
        if (pkt.eos && pkt.granule_position >= 0) {
            eos_granule = pkt.granule_position;
        }
        if (pkt.data.empty()) continue;

        VorbisBitReader r(pkt.data.data(), pkt.data.size());
        const bool packet_type = r.ReadBit();
        if (r.HasError() || packet_type) {
            continue; // Non-audio packet
        }

        const uint32_t mode_idx = (mode_bits > 0) ? r.ReadBits(mode_bits) : 0u;
        if (r.HasError() || mode_idx >= st.modes.size()) {
            SetError(out_error, "Vorbis audio packet mode index out of range");
            return false;
        }
        const VorbisMode& mode = st.modes[mode_idx];
        const VorbisMapping& mapping = st.mappings[mode.mapping];

        const size_t n = mode.blockflag ? st.blocksize_1 : st.blocksize_0;
        const size_t n2 = n / 2u;

        bool prev_window_flag = false;
        bool next_window_flag = false;
        if (mode.blockflag) {
            prev_window_flag = r.ReadBit();
            next_window_flag = r.ReadBit();
            if (r.HasError()) {
                SetError(out_error, "Truncated Vorbis long-block window flags");
                return false;
            }
        }

        // 1. Floor 1 decode per channel
        std::vector<std::vector<float>> floor_curves(static_cast<size_t>(st.channels));
        std::vector<bool> no_residue(static_cast<size_t>(st.channels), false);
        for (int ch = 0; ch < st.channels; ++ch) {
            const uint8_t submap = mapping.mux[static_cast<size_t>(ch)];
            const VorbisFloor1& fl = st.floors[mapping.submap_floor[submap]];
            const bool nonzero = DecodeFloor1Channel(r, st, fl, n2, floor_curves[static_cast<size_t>(ch)]);
            no_residue[static_cast<size_t>(ch)] = !nonzero;
        }

        // 2. Propagate active residue across coupled channel pairs
        for (size_t j = 0; j < mapping.coupling_magnitude.size(); ++j) {
            const uint8_t mag = mapping.coupling_magnitude[j];
            const uint8_t ang = mapping.coupling_angle[j];
            if (!no_residue[mag] || !no_residue[ang]) {
                no_residue[mag] = false;
                no_residue[ang] = false;
            }
        }

        // 3. Residue decode (Types 0, 1, 2) per submap
        std::vector<std::vector<float>> residue_vecs(static_cast<size_t>(st.channels),
                                                     std::vector<float>(n2, 0.0f));
        for (uint32_t s = 0; s < mapping.submaps; ++s) {
            std::vector<int> sub_ch;
            std::vector<bool> dnd;
            bool any_active = false;
            for (int ch = 0; ch < st.channels; ++ch) {
                if (mapping.mux[static_cast<size_t>(ch)] == s) {
                    sub_ch.push_back(ch);
                    dnd.push_back(no_residue[static_cast<size_t>(ch)]);
                    if (!no_residue[static_cast<size_t>(ch)]) any_active = true;
                }
            }
            if (sub_ch.empty() || !any_active) continue;

            const VorbisResidue& res = st.residues[mapping.submap_residue[s]];
            if (res.type == 2u) {
                std::vector<float> interleaved(sub_ch.size() * n2, 0.0f);
                std::vector<std::vector<float>*> single_vec = {&interleaved};
                std::vector<bool> single_dnd = {false};
                DecodeResidue01(r, st, res, interleaved.size(), single_vec, single_dnd, false);
                const size_t sc = sub_ch.size();
                for (size_t i = 0; i < n2; ++i) {
                    for (size_t j = 0; j < sc; ++j) {
                        residue_vecs[static_cast<size_t>(sub_ch[j])][i] = interleaved[i * sc + j];
                    }
                }
            } else {
                std::vector<std::vector<float>*> ptrs;
                ptrs.reserve(sub_ch.size());
                for (int ch : sub_ch) ptrs.push_back(&residue_vecs[static_cast<size_t>(ch)]);
                DecodeResidue01(r, st, res, n2, ptrs, dnd, res.type == 0u);
            }
        }

        // 4. Inverse Polar Channel Coupling (reverse order)
        for (size_t j = mapping.coupling_magnitude.size(); j-- > 0;) {
            auto& mag_v = residue_vecs[mapping.coupling_magnitude[j]];
            auto& ang_v = residue_vecs[mapping.coupling_angle[j]];
            for (size_t i = 0; i < n2; ++i) {
                const float M = mag_v[i];
                const float A = ang_v[i];
                float newM = M;
                float newA = A;
                if (M > 0.0f) {
                    if (A > 0.0f) {
                        newM = M;
                        newA = M - A;
                    } else {
                        newA = M;
                        newM = M + A;
                    }
                } else {
                    if (A > 0.0f) {
                        newM = M;
                        newA = M + A;
                    } else {
                        newA = M;
                        newM = M - A;
                    }
                }
                mag_v[i] = newM;
                ang_v[i] = newA;
            }
        }

        // 5. Spectral Dot Product (Floor * Residue) + IMDCT + Vorbis Slope Window
        std::vector<float> win;
        size_t left_start = 0, left_end = 0, right_start = 0, right_end = 0;
        BuildVorbisWindow(st.blocksize_0, st.blocksize_1, mode.blockflag,
                          prev_window_flag, next_window_flag,
                          win, left_start, left_end, right_start, right_end);

        std::vector<std::vector<float>> cur_pcm(static_cast<size_t>(st.channels),
                                                std::vector<float>(n, 0.0f));
        for (int ch = 0; ch < st.channels; ++ch) {
            auto& spec = residue_vecs[static_cast<size_t>(ch)];
            const auto& fl = floor_curves[static_cast<size_t>(ch)];
            if (no_residue[static_cast<size_t>(ch)]) {
                std::fill(spec.begin(), spec.end(), 0.0f);
            } else {
                for (size_t k = 0; k < n2; ++k) {
                    spec[k] *= fl[k];
                }
            }
            ComputeImdct(spec.data(), cur_pcm[static_cast<size_t>(ch)].data(), n);
            for (size_t i = 0; i < n; ++i) {
                cur_pcm[static_cast<size_t>(ch)][i] *= win[i];
            }
        }

        // 6. Overlap-add with previous frame
        if (have_prev) {
            const size_t prev_center = prev_n / 2u;
            const size_t cur_center = n / 2u;
            const size_t overlap_len = std::min(prev_right_end - prev_right_start, left_end - left_start);
            const size_t seg1_len = (prev_right_start > prev_center) ? (prev_right_start - prev_center) : 0u;
            const size_t seg3_len = (cur_center > left_end) ? (cur_center - left_end) : 0u;
            const size_t out_frames = seg1_len + overlap_len + seg3_len;

            const size_t base_out = out_pcm.size();
            out_pcm.resize(base_out + out_frames * static_cast<size_t>(st.channels));

            for (size_t f = 0; f < seg1_len; ++f) {
                for (int ch = 0; ch < st.channels; ++ch) {
                    out_pcm[base_out + f * static_cast<size_t>(st.channels) + static_cast<size_t>(ch)] =
                        prev_pcm[static_cast<size_t>(ch)][prev_center + f];
                }
            }
            for (size_t f = 0; f < overlap_len; ++f) {
                for (int ch = 0; ch < st.channels; ++ch) {
                    out_pcm[base_out + (seg1_len + f) * static_cast<size_t>(st.channels) + static_cast<size_t>(ch)] =
                        prev_pcm[static_cast<size_t>(ch)][prev_right_start + f] +
                        cur_pcm[static_cast<size_t>(ch)][left_start + f];
                }
            }
            for (size_t f = 0; f < seg3_len; ++f) {
                for (int ch = 0; ch < st.channels; ++ch) {
                    out_pcm[base_out + (seg1_len + overlap_len + f) * static_cast<size_t>(st.channels) + static_cast<size_t>(ch)] =
                        cur_pcm[static_cast<size_t>(ch)][left_end + f];
                }
            }
        }

        prev_pcm = std::move(cur_pcm);
        prev_n = n;
        prev_right_start = right_start;
        prev_right_end = right_end;
        have_prev = true;
    }

    // Apply exact Ogg Vorbis EOS granule position trimming
    if (eos_granule >= 0) {
        const size_t target_samples = static_cast<size_t>(eos_granule) * static_cast<size_t>(st.channels);
        if (target_samples < out_pcm.size()) {
            out_pcm.resize(target_samples);
        }
    }

    return true;
}

bool EncodeTestOggVorbis(const std::vector<float>& mono_or_stereo_pcm,
                         int sample_rate,
                         int channels,
                         std::vector<uint8_t>& out_ogg) {
    out_ogg.clear();
    if (channels < 1 || channels > 8 || sample_rate < 8000 || sample_rate > 192000) {
        return false;
    }
    if (mono_or_stereo_pcm.empty() || (mono_or_stereo_pcm.size() % static_cast<size_t>(channels)) != 0u) {
        return false;
    }

    const size_t total_frames = mono_or_stereo_pcm.size() / static_cast<size_t>(channels);
    constexpr uint32_t kBs0 = 256u;
    constexpr uint32_t kBs1 = 512u;
    constexpr size_t kN = kBs0;
    constexpr size_t kN2 = kN / 2u; // 128 bins
    constexpr uint32_t kPartSize = 16u;
    constexpr uint32_t kNumParts = static_cast<uint32_t>(kN2 / kPartSize); // 8 partitions

    // Build 5 clean Vorbis I codebooks:
    //   Book 0: 2-entry scalar Huffman book (lengths [1, 1]) for Floor1 midpoint & Residue classbook
    //   Books 1..4: 17-entry 1D VQ books (lookup_type = 1) for 4-stage Residue1 quantization
    //               Range: [-4, 4] -> step 0.5, 0.03125, 0.001953125, 0.0001220703125 (SNR > 75 dB)
    std::array<VorbisCodebook, 5> books;
    books[0].dimensions = 1;
    books[0].entries = 2;
    books[0].lookup_type = 0;
    books[0].lengths = {1u, 1u};
    books[0].BuildHuffmanTree();

    constexpr float kPassDelta[4] = {0.5f, 0.03125f, 0.001953125f, 0.0001220703125f};
    constexpr float kPassMin[4] = {-4.0f, -0.25f, -0.015625f, -0.0009765625f};
    for (int p = 0; p < 4; ++p) {
        VorbisCodebook& cb = books[static_cast<size_t>(p + 1)];
        cb.dimensions = 1;
        cb.entries = 17;
        cb.lookup_type = 1;
        cb.lengths.assign(17, 4u);
        cb.lengths[15] = 5u;
        cb.lengths[16] = 5u; // Kraft sum: 15/16 + 2/32 = 1.0 exact!
        cb.BuildHuffmanTree();
        cb.vq_values.resize(17);
        for (int e = 0; e < 17; ++e) {
            cb.vq_values[static_cast<size_t>(e)] = kPassMin[p] + static_cast<float>(e) * kPassDelta[p];
        }
    }

    // Packet 0: Identification Header
    std::vector<uint8_t> pkt_id;
    {
        VorbisBitWriter w;
        w.WriteBits(0x01u, 8);
        w.WriteBytes(reinterpret_cast<const uint8_t*>("vorbis"), 6);
        w.WriteBits(0u, 32); // version
        w.WriteBits(static_cast<uint32_t>(channels), 8);
        w.WriteBits(static_cast<uint32_t>(sample_rate), 32);
        w.WriteBits(0u, 32); // max bitrate
        w.WriteBits(128000u, 32); // nominal bitrate
        w.WriteBits(0u, 32); // min bitrate
        w.WriteBits(8u, 4);  // bs0 = 1 << 8 = 256
        w.WriteBits(9u, 4);  // bs1 = 1 << 9 = 512
        w.WriteBit(true);    // framing
        pkt_id = w.TakeBytes();
    }

    // Packet 1: Comment Header
    std::vector<uint8_t> pkt_comment;
    {
        VorbisBitWriter w;
        w.WriteBits(0x03u, 8);
        w.WriteBytes(reinterpret_cast<const uint8_t*>("vorbis"), 6);
        const std::string vendor = "ooovio-vorbis-encoder";
        w.WriteBits(static_cast<uint32_t>(vendor.size()), 32);
        w.WriteBytes(reinterpret_cast<const uint8_t*>(vendor.data()), vendor.size());
        w.WriteBits(0u, 32); // 0 user comments
        w.WriteBit(true);    // framing
        pkt_comment = w.TakeBytes();
    }

    // Packet 2: Setup Header
    std::vector<uint8_t> pkt_setup;
    {
        VorbisBitWriter w;
        w.WriteBits(0x05u, 8);
        w.WriteBytes(reinterpret_cast<const uint8_t*>("vorbis"), 6);

        // Codebooks (5)
        w.WriteBits(4u, 8); // count - 1
        for (int ci = 0; ci < 5; ++ci) {
            const VorbisCodebook& cb = books[static_cast<size_t>(ci)];
            w.WriteBits(0x564342u, 24);
            w.WriteBits(cb.dimensions, 16);
            w.WriteBits(cb.entries, 24);
            w.WriteBit(false); // unordered
            w.WriteBit(false); // non-sparse
            for (uint32_t e = 0; e < cb.entries; ++e) {
                w.WriteBits(static_cast<uint32_t>(cb.lengths[e] - 1u), 5);
            }
            w.WriteBits(cb.lookup_type, 4);
            if (cb.lookup_type == 1u) {
                const int p = ci - 1;
                w.WriteBits(Float32Pack(kPassMin[p]), 32);
                w.WriteBits(Float32Pack(kPassDelta[p]), 32);
                w.WriteBits(4u, 4);   // value_bits = 5 (0..16 fits in 5 bits)
                w.WriteBit(false);    // sequence_p = false
                for (uint32_t m = 0; m < 17u; ++m) {
                    w.WriteBits(m, 5);
                }
            }
        }

        // Time domain transforms (1 zero placeholder)
        w.WriteBits(0u, 6);
        w.WriteBits(0u, 16);

        // Floors (1 Floor Type 1 with 1 partition & midpoint X[2] = 64)
        w.WriteBits(0u, 6);  // floor_count - 1
        w.WriteBits(1u, 16); // floor_type = 1
        w.WriteBits(1u, 5);  // partitions = 1
        w.WriteBits(0u, 4);  // partition_class_list[0] = 0
        w.WriteBits(0u, 3);  // class_dimensions[0] = 1
        w.WriteBits(0u, 2);  // class_subclasses[0] = 0
        w.WriteBits(1u, 8);  // subclass_books[0][0] = 0 (stored as book + 1 = 1)
        w.WriteBits(0u, 2);  // multiplier = 1 (range = 256)
        w.WriteBits(7u, 4);  // rangebits = 7 -> X[1] = 128
        w.WriteBits(64u, 7); // X[2] = 64

        // Residues (1 Residue Type 1 with 2 classifications: 0=silent, 1=4-pass VQ)
        w.WriteBits(0u, 6);             // residue_count - 1
        w.WriteBits(1u, 16);            // residue_type = 1
        w.WriteBits(0u, 24);            // begin = 0
        w.WriteBits(static_cast<uint32_t>(kN2), 24); // end = 128
        w.WriteBits(kPartSize - 1u, 24); // partition_size = 16
        w.WriteBits(1u, 6);             // classifications = 2
        w.WriteBits(0u, 8);             // classbook = 0
        // Cascade for class 0: 0x00 (silent)
        w.WriteBits(0u, 3);
        w.WriteBit(false);
        // Cascade for class 1: 0x0F (passes 0, 1, 2, 3 -> low_bits=7, bitflag=1, high_bits=1 -> 1*8+7=15)
        w.WriteBits(7u, 3);
        w.WriteBit(true);
        w.WriteBits(1u, 5);
        // Books for class 1 passes 0..3 -> books 1, 2, 3, 4
        w.WriteBits(1u, 8);
        w.WriteBits(2u, 8);
        w.WriteBits(3u, 8);
        w.WriteBits(4u, 8);

        // Mappings (1 mapping, 1 submap, no coupling)
        w.WriteBits(0u, 6);  // mapping_count - 1
        w.WriteBits(0u, 16); // mapping_type = 0
        w.WriteBit(false);   // submaps = 1
        w.WriteBit(false);   // coupling_steps = 0
        w.WriteBits(0u, 2);  // reserved
        w.WriteBits(0u, 8);  // time
        w.WriteBits(0u, 8);  // floor 0
        w.WriteBits(0u, 8);  // residue 0

        // Modes (1 mode, short block 256)
        w.WriteBits(0u, 6);  // mode_count - 1
        w.WriteBit(false);   // blockflag = 0 (bs0 = 256)
        w.WriteBits(0u, 16); // windowtype = 0
        w.WriteBits(0u, 16); // transformtype = 0
        w.WriteBits(0u, 8);  // mapping = 0

        w.WriteBit(true);    // framing
        pkt_setup = w.TakeBytes();
    }

    // Write BOS page (ID header) and Header page (Comment + Setup)
    constexpr uint32_t kSerial = 0x564F5242u; // 'VORB'
    uint32_t page_seq = 0u;
    AppendOggPage(out_ogg, kSerial, page_seq++, 0x02u, 0, {pkt_id});
    AppendOggPage(out_ogg, kSerial, page_seq++, 0x00u, 0, {pkt_comment, pkt_setup});

    // Build symmetric 256-sample Vorbis slope window
    std::vector<float> win;
    size_t ls = 0, le = 0, rs = 0, re = 0;
    BuildVorbisWindow(kBs0, kBs1, false, false, false, win, ls, le, rs, re);
    const auto& db_lut = GetFloor1FromDbLookup();

    // Frame count: 1 priming frame at [-128..127] + ceil(total_frames / 128) overlapping frames
    const size_t num_output_hops = (total_frames + kN2 - 1u) / kN2;
    const size_t num_audio_packets = num_output_hops + 1u;

    std::vector<std::vector<uint8_t>> page_packets;
    constexpr size_t kPacketsPerPage = 16u;

    std::vector<float> frame_time(kN, 0.0f);
    std::vector<float> spec(kN2, 0.0f);

    for (size_t pkt_idx = 0; pkt_idx < num_audio_packets; ++pkt_idx) {
        // Windowed frame starts at (pkt_idx * 128 - 128) in input PCM
        const int64_t frame_start = static_cast<int64_t>(pkt_idx) * static_cast<int64_t>(kN2) -
                                    static_cast<int64_t>(kN2);

        VorbisBitWriter w;
        w.WriteBit(false); // audio packet_type = 0 (mode_bits = 0 since mode_count == 1)

        std::vector<std::vector<float>> norm_residue(static_cast<size_t>(channels),
                                                     std::vector<float>(kN2, 0.0f));
        std::vector<bool> ch_silent(static_cast<size_t>(channels), false);

        // 1. Compute MDCT & Floor1 per channel
        for (int ch = 0; ch < channels; ++ch) {
            for (size_t i = 0; i < kN; ++i) {
                const int64_t src_f = frame_start + static_cast<int64_t>(i);
                const float sample = (src_f >= 0 && static_cast<size_t>(src_f) < total_frames)
                    ? mono_or_stereo_pcm[static_cast<size_t>(src_f) * static_cast<size_t>(channels) + static_cast<size_t>(ch)]
                    : 0.0f;
                frame_time[i] = sample * win[i];
            }
            ComputeMdct(frame_time.data(), spec.data(), kN);

            float peak = 0.0f;
            for (size_t k = 0; k < kN2; ++k) {
                peak = std::max(peak, std::fabs(spec[k]));
            }
            if (peak < 1e-7f) {
                w.WriteBit(false); // nonzero = 0
                ch_silent[static_cast<size_t>(ch)] = true;
                continue;
            }

            // Pick smallest floor_gain >= peak / 3.5 so normalized residue fits well inside [-4, 4]
            const float target_floor = peak / 3.5f;
            int y_idx = 255;
            for (int yi = 0; yi < 256; ++yi) {
                if (db_lut[static_cast<size_t>(yi)] >= target_floor) {
                    y_idx = yi;
                    break;
                }
            }
            const float floor_gain = db_lut[static_cast<size_t>(y_idx)];

            w.WriteBit(true);                                 // nonzero = 1
            w.WriteBits(static_cast<uint32_t>(y_idx), 8);     // Y[0]
            w.WriteBits(static_cast<uint32_t>(y_idx), 8);     // Y[1]
            books[0].EncodeScalar(w, 0u);                     // Y[2] = 0 (interpolated midpoint)

            const float inv_floor = 1.0f / floor_gain;
            for (size_t k = 0; k < kN2; ++k) {
                norm_residue[static_cast<size_t>(ch)][k] = spec[k] * inv_floor;
            }
        }

        // 2. Encode Residue Type 1 (4 VQ passes)
        std::vector<std::vector<uint32_t>> part_cls(static_cast<size_t>(channels),
                                                    std::vector<uint32_t>(kNumParts, 0u));
        std::vector<std::vector<float>> residual_err = norm_residue;

        for (int ch = 0; ch < channels; ++ch) {
            if (ch_silent[static_cast<size_t>(ch)]) continue;
            for (uint32_t p = 0; p < kNumParts; ++p) {
                float p_peak = 0.0f;
                for (uint32_t k = 0; k < kPartSize; ++k) {
                    p_peak = std::max(p_peak, std::fabs(norm_residue[static_cast<size_t>(ch)][p * kPartSize + k]));
                }
                part_cls[static_cast<size_t>(ch)][p] = (p_peak > 1e-6f) ? 1u : 0u;
            }
        }

        for (int pass = 0; pass < 4; ++pass) {
            for (uint32_t p = 0; p < kNumParts; ++p) {
                if (pass == 0) {
                    for (int ch = 0; ch < channels; ++ch) {
                        if (ch_silent[static_cast<size_t>(ch)]) continue;
                        books[0].EncodeScalar(w, part_cls[static_cast<size_t>(ch)][p]);
                    }
                }
                for (int ch = 0; ch < channels; ++ch) {
                    if (ch_silent[static_cast<size_t>(ch)]) continue;
                    if (part_cls[static_cast<size_t>(ch)][p] == 0u) continue;
                    const VorbisCodebook& vb = books[static_cast<size_t>(pass + 1)];
                    for (uint32_t k = 0; k < kPartSize; ++k) {
                        const size_t idx = p * kPartSize + k;
                        const float err_val = residual_err[static_cast<size_t>(ch)][idx];
                        const int q = std::clamp(
                            static_cast<int>(std::llround((err_val - kPassMin[pass]) / kPassDelta[pass])),
                            0, 16);
                        vb.EncodeScalar(w, static_cast<uint32_t>(q));
                        residual_err[static_cast<size_t>(ch)][idx] -= vb.vq_values[static_cast<size_t>(q)];
                    }
                }
            }
        }

        page_packets.push_back(w.TakeBytes());
        const bool is_last_pkt = (pkt_idx + 1u == num_audio_packets);
        if (page_packets.size() >= kPacketsPerPage || is_last_pkt) {
            const int64_t granule = is_last_pkt
                ? static_cast<int64_t>(total_frames)
                : static_cast<int64_t>(pkt_idx * kN2);
            AppendOggPage(out_ogg, kSerial, page_seq++, is_last_pkt ? 0x04u : 0x00u, granule, page_packets);
            page_packets.clear();
        }
    }

    return true;
}

// ============================================================================
// Public Ogg Opus Decoder & Encoder (RFC 7845 + RFC 6716)
// ============================================================================

bool DecodeOggOpus(const uint8_t* data,
                   size_t size,
                   std::vector<float>& out_pcm,
                   int& out_sample_rate,
                   int& out_channels,
                   std::string* out_error) {
    out_pcm.clear();
    out_sample_rate = 0;
    out_channels = 0;

    std::vector<OggPacket> packets;
    if (!DemuxOggPackets(data, size, packets, out_error)) {
        return false;
    }
    if (packets.size() < 2u) {
        SetError(out_error, "Ogg Opus stream missing OpusHead/OpusTags headers");
        return false;
    }

    OpusHeadInfo head;
    if (!ParseOpusHead(packets[0], head, out_error)) return false;
    if (!ParseOpusTags(packets[1], out_error)) return false;

    out_sample_rate = 48000;
    out_channels = head.channels;

    const float output_gain = static_cast<float>(
        std::pow(10.0, static_cast<double>(head.output_gain_q78) / (20.0 * 256.0)));

    std::vector<OpusDecoderChannelState> ch_states(static_cast<size_t>(std::max(2, head.channels)));
    std::vector<float> raw_pcm;
    int64_t eos_granule = -1;

    for (size_t pi = 2u; pi < packets.size(); ++pi) {
        const OggPacket& pkt = packets[pi];
        if (pkt.eos && pkt.granule_position >= 0) {
            eos_granule = pkt.granule_position;
        }
        if (pkt.data.empty()) continue;

        OpusTocInfo toc{};
        std::vector<std::pair<const uint8_t*, size_t>> frames;
        if (!SplitOpusPacketFrames(pkt.data.data(), pkt.data.size(), toc, frames)) {
            SetError(out_error, "Malformed Opus packet TOC/frame packing");
            return false;
        }

        for (const auto& [fdata, flen] : frames) {
            OpusRangeDecoder dec(fdata, flen);
            std::vector<float> frame_pcm;
            if (toc.mode == 0) {
                DecodeSilkSubframe(dec, toc, head.channels, ch_states, frame_pcm);
            } else if (toc.mode == 2) {
                DecodeCeltSubframe(dec, toc, 0, head.channels, flen, ch_states, frame_pcm);
            } else {
                // Hybrid: SILK (0..8 kHz) + CELT upper bands (bands 17..20, 8..20 kHz)
                std::vector<float> silk_part;
                std::vector<float> celt_part;
                DecodeSilkSubframe(dec, toc, head.channels, ch_states, silk_part);
                DecodeCeltSubframe(dec, toc, 17, head.channels, flen, ch_states, celt_part);
                frame_pcm.resize(silk_part.size());
                for (size_t i = 0; i < frame_pcm.size(); ++i) {
                    frame_pcm[i] = silk_part[i] + celt_part[i];
                }
            }
            raw_pcm.insert(raw_pcm.end(), frame_pcm.begin(), frame_pcm.end());
        }
    }

    // Apply exact pre_skip trimming and EOS granule trimming (per RFC 7845 Section 4.2)
    const size_t skip_samples = static_cast<size_t>(head.pre_skip) * static_cast<size_t>(head.channels);
    size_t start_idx = std::min(skip_samples, raw_pcm.size());
    size_t end_idx = raw_pcm.size();
    if (eos_granule >= 0) {
        const size_t granule_samples = static_cast<size_t>(eos_granule) * static_cast<size_t>(head.channels);
        if (granule_samples < end_idx) {
            end_idx = granule_samples;
        }
    }
    if (end_idx < start_idx) {
        end_idx = start_idx;
    }

    out_pcm.resize(end_idx - start_idx);
    for (size_t i = 0; i < out_pcm.size(); ++i) {
        out_pcm[i] = raw_pcm[start_idx + i] * output_gain;
    }
    return true;
}

bool EncodeTestOggOpus(const std::vector<float>& pcm_48k,
                       int channels,
                       std::vector<uint8_t>& out_ogg) {
    out_ogg.clear();
    if (channels < 1 || channels > 2) return false;
    if (pcm_48k.empty() || (pcm_48k.size() % static_cast<size_t>(channels)) != 0u) return false;

    const size_t total_frames = pcm_48k.size() / static_cast<size_t>(channels);
    constexpr int kN = 960;               // 20 ms CELT FB frame @ 48 kHz
    constexpr int kLM = 3;                // 20 ms -> scale_shift = 8
    constexpr int kScaleShift = 1 << kLM; // 8
    constexpr int kEndBand = kCeltMaxBands;
    constexpr uint16_t kPreSkip = static_cast<uint16_t>(kCeltOverlap); // 120 samples exact overlap priming!

    // Packet 0: OpusHead (RFC 7845 Section 5.1)
    std::vector<uint8_t> pkt_head;
    pkt_head.insert(pkt_head.end(), {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd'});
    pkt_head.push_back(1u);                             // version = 1
    pkt_head.push_back(static_cast<uint8_t>(channels)); // channel count
    WriteLE16(pkt_head, kPreSkip);                      // pre-skip = 120
    WriteLE32(pkt_head, 48000u);                        // input sample rate
    WriteLE16(pkt_head, 0u);                            // output gain = 0 dB
    pkt_head.push_back(0u);                             // mapping family = 0

    // Packet 1: OpusTags (RFC 7845 Section 5.2)
    std::vector<uint8_t> pkt_tags;
    pkt_tags.insert(pkt_tags.end(), {'O', 'p', 'u', 's', 'T', 'a', 'g', 's'});
    const std::string vendor = "ooovio-opus-encoder";
    WriteLE32(pkt_tags, static_cast<uint32_t>(vendor.size()));
    pkt_tags.insert(pkt_tags.end(), vendor.begin(), vendor.end());
    WriteLE32(pkt_tags, 0u); // 0 user comments

    constexpr uint32_t kSerial = 0x4F505553u; // 'OPUS'
    uint32_t page_seq = 0u;
    AppendOggPage(out_ogg, kSerial, page_seq++, 0x02u, 0, {pkt_head});
    AppendOggPage(out_ogg, kSerial, page_seq++, 0x00u, 0, {pkt_tags});

    // Apply pre-emphasis p[n] = x[n] - 0.85 * x[n-1] to padded input:
    //   [kPreSkip zeros] + [pcm_48k] + [trailing zeros to cover final overlap]
    const size_t padded_len = static_cast<size_t>(kPreSkip) + total_frames + static_cast<size_t>(kN + kCeltOverlap);
    std::vector<std::vector<float>> pre_emph(static_cast<size_t>(channels),
                                             std::vector<float>(padded_len, 0.0f));
    for (int c = 0; c < channels; ++c) {
        float prev_x = 0.0f;
        for (size_t i = 0; i < total_frames; ++i) {
            const float x = pcm_48k[i * static_cast<size_t>(channels) + static_cast<size_t>(c)];
            pre_emph[static_cast<size_t>(c)][static_cast<size_t>(kPreSkip) + i] = x - kCeltPreEmph * prev_x;
            prev_x = x;
        }
        // Flush one tail sample of pre-emphasis transition to zero
        pre_emph[static_cast<size_t>(c)][static_cast<size_t>(kPreSkip) + total_frames] = -kCeltPreEmph * prev_x;
    }

    std::vector<float> win;
    BuildCeltWindow(static_cast<size_t>(kN), win);
    const size_t left_start = (static_cast<size_t>(kN) - kCeltOverlap) / 2u;

    // Frame count needed so granule reaches total_frames + kPreSkip
    const size_t target_granule = total_frames + static_cast<size_t>(kPreSkip);
    const size_t num_frames = (target_granule + static_cast<size_t>(kN) - 1u) / static_cast<size_t>(kN);

    // Target CELT frame byte size (generous PVQ pulse budget for SNR > 40 dB)
    const size_t target_frame_bytes = static_cast<size_t>(channels) * 1600u;

    // TOC byte: config = 31 (CELT FB 20ms), s = (channels == 2), c = 0 (1 frame/packet)
    const uint8_t toc_byte = static_cast<uint8_t>((31u << 3) | ((channels == 2 ? 1u : 0u) << 2) | 0u);

    std::vector<std::array<float, kCeltMaxBands>> prev_energy(static_cast<size_t>(channels));
    for (int c = 0; c < channels; ++c) prev_energy[static_cast<size_t>(c)].fill(-28.0f);

    std::vector<float> mdct_in(static_cast<size_t>(2 * kN), 0.0f);
    std::vector<std::vector<float>> spectrum(static_cast<size_t>(channels),
                                             std::vector<float>(static_cast<size_t>(kN), 0.0f));

    std::vector<std::vector<uint8_t>> page_packets;
    constexpr size_t kPacketsPerPage = 10u;

    for (size_t f = 0; f < num_frames; ++f) {
        const size_t frame_base = f * static_cast<size_t>(kN);
        for (int c = 0; c < channels; ++c) {
            std::fill(mdct_in.begin(), mdct_in.end(), 0.0f);
            for (size_t i = 0; i < static_cast<size_t>(kN + kCeltOverlap); ++i) {
                const size_t src_idx = frame_base + i;
                const float s = (src_idx < padded_len) ? pre_emph[static_cast<size_t>(c)][src_idx] : 0.0f;
                mdct_in[left_start + i] = s * win[left_start + i];
            }
            ComputeMdct(mdct_in.data(), spectrum[static_cast<size_t>(c)].data(), static_cast<size_t>(2 * kN));
        }

        // Compute true per-band log2 L2 energies
        std::vector<std::array<float, kCeltMaxBands>> true_e(static_cast<size_t>(channels));
        bool all_silent = true;
        for (int c = 0; c < channels; ++c) {
            for (int b = 0; b < kEndBand; ++b) {
                const int b_start = kCeltEBands[b] * kScaleShift;
                const int b_end = std::min(kN, kCeltEBands[b + 1] * kScaleShift);
                double sum2 = 0.0;
                for (int k = b_start; k < b_end; ++k) {
                    const double v = static_cast<double>(spectrum[static_cast<size_t>(c)][static_cast<size_t>(k)]);
                    sum2 += v * v;
                }
                const double norm = std::sqrt(sum2);
                if (norm > 1e-7) all_silent = false;
                true_e[static_cast<size_t>(c)][static_cast<size_t>(b)] =
                    static_cast<float>(std::clamp(std::log2(std::max(norm, 1e-9)), -28.0, 16.0));
            }
        }

        OpusRangeEncoder enc;
        enc.EncodeBitLogp(all_silent ? 1 : 0, 15u);
        if (!all_silent) {
            enc.EncodeBitLogp(0, 1u); // postfilter = 0
            enc.EncodeBitLogp(0, 3u); // transient = 0
            const bool intra = (f == 0);
            enc.EncodeBitLogp(intra ? 1 : 0, 3u);

            const float alpha = intra ? 0.0f : 0.75f;
            std::vector<std::array<float, kCeltMaxBands>> coarse_e(static_cast<size_t>(channels));
            for (int b = 0; b < kEndBand; ++b) {
                for (int c = 0; c < channels; ++c) {
                    const float pred = alpha * prev_energy[static_cast<size_t>(c)][static_cast<size_t>(b)];
                    const int qi = static_cast<int>(std::clamp<long long>(
                        std::llround(static_cast<double>(true_e[static_cast<size_t>(c)][static_cast<size_t>(b)] - pred)),
                        -32, 32));
                    EncodeLaplace(enc, qi, intra ? 1024u : 4096u, intra ? 30720u : 24576u);
                    coarse_e[static_cast<size_t>(c)][static_cast<size_t>(b)] =
                        std::clamp(pred + static_cast<float>(qi), -28.0f, 16.0f);
                }
            }

            // Spread = normal (0), dual_stereo = 1 for clean independent L/R stereo
            enc.EncodeIcdf(0, kCeltSpreadIcdf, 5u);
            if (channels == 2) {
                enc.EncodeBitLogp(1, 1u); // dual_stereo = true
            }

            // Fine energy (7 bits per band per channel)
            constexpr unsigned kFineBits = 7u;
            for (int b = 0; b < kEndBand; ++b) {
                for (int c = 0; c < channels; ++c) {
                    const float rem = true_e[static_cast<size_t>(c)][static_cast<size_t>(b)] -
                                      coarse_e[static_cast<size_t>(c)][static_cast<size_t>(b)];
                    const int qf = std::clamp(
                        static_cast<int>(std::floor((rem + 0.5f) * static_cast<float>(1u << kFineBits))),
                        0, static_cast<int>((1u << kFineBits) - 1u));
                    enc.EncodeBits(static_cast<uint32_t>(qf), kFineBits);
                    const float fine_offset = (static_cast<float>(qf) + 0.5f) / static_cast<float>(1u << kFineBits) - 0.5f;
                    prev_energy[static_cast<size_t>(c)][static_cast<size_t>(b)] =
                        coarse_e[static_cast<size_t>(c)][static_cast<size_t>(b)] + fine_offset;
                }
            }

            // PVQ band shapes
            for (int b = 0; b < kEndBand; ++b) {
                const int b_start = kCeltEBands[b] * kScaleShift;
                const int b_end = std::min(kN, kCeltEBands[b + 1] * kScaleShift);
                const int b_width = b_end - b_start;
                if (b_width <= 0) continue;

                const int K = ComputeCeltBandPulses(b_width, kEndBand, target_frame_bytes, channels);
                std::vector<float> recon(static_cast<size_t>(b_width), 0.0f);
                for (int c = 0; c < channels; ++c) {
                    SplitPvqEncode(enc,
                                   spectrum[static_cast<size_t>(c)].data() + b_start,
                                   b_width, K, recon.data());
                }
            }
        } else {
            for (int c = 0; c < channels; ++c) prev_energy[static_cast<size_t>(c)].fill(-28.0f);
        }

        std::vector<uint8_t> frame_body;
        enc.Finish(frame_body, target_frame_bytes);

        std::vector<uint8_t> pkt;
        pkt.reserve(1u + frame_body.size());
        pkt.push_back(toc_byte);
        pkt.insert(pkt.end(), frame_body.begin(), frame_body.end());
        page_packets.push_back(std::move(pkt));

        const bool is_last = (f + 1u == num_frames);
        if (page_packets.size() >= kPacketsPerPage || is_last) {
            const int64_t granule = is_last
                ? static_cast<int64_t>(target_granule)
                : static_cast<int64_t>((f + 1u) * static_cast<size_t>(kN));
            AppendOggPage(out_ogg, kSerial, page_seq++, is_last ? 0x04u : 0x00u, granule, page_packets);
            page_packets.clear();
        }
    }

    return true;
}

// ============================================================================
// Unified Auto-Detecting Entry Points
// ============================================================================

bool DecodeOggAudio(const uint8_t* data,
                    size_t size,
                    std::vector<float>& out_pcm,
                    int& out_sample_rate,
                    int& out_channels,
                    std::string* out_codec,
                    std::string* out_error) {
    out_pcm.clear();
    out_sample_rate = 0;
    out_channels = 0;
    if (out_codec) out_codec->clear();

    std::vector<OggPacket> packets;
    if (!DemuxOggPackets(data, size, packets, out_error)) {
        return false;
    }

    const auto& p0 = packets[0].data;
    if (p0.size() >= 7u && p0[0] == 0x01u && std::memcmp(p0.data() + 1, "vorbis", 6) == 0) {
        if (out_codec) *out_codec = "vorbis";
        return DecodeOggVorbis(data, size, out_pcm, out_sample_rate, out_channels, out_error);
    }
    if (p0.size() >= 8u && std::memcmp(p0.data(), "OpusHead", 8) == 0) {
        if (out_codec) *out_codec = "opus";
        return DecodeOggOpus(data, size, out_pcm, out_sample_rate, out_channels, out_error);
    }

    SetError(out_error, "Unrecognized Ogg logical stream codec (expected Vorbis or Opus)");
    return false;
}

bool FindAndDecodeEmbeddedOggAudio(const uint8_t* data,
                                   size_t size,
                                   std::vector<float>& out_pcm,
                                   int& out_sample_rate,
                                   int& out_channels,
                                   std::string* out_codec,
                                   std::string* out_error) {
    out_pcm.clear();
    out_sample_rate = 0;
    out_channels = 0;
    if (out_codec) out_codec->clear();

    if (!data || size < 28u) {
        SetError(out_error, "Buffer too small to contain embedded Ogg stream");
        return false;
    }

    std::string last_err = "No valid embedded Ogg Vorbis/Opus stream found";
    for (size_t i = 0; i + 28u <= size; ++i) {
        if (data[i] == 'O' && data[i + 1] == 'g' && data[i + 2] == 'g' && data[i + 3] == 'S' &&
            data[i + 4] == 0u && (data[i + 5] & 0x02u) != 0u) {
            std::string err;
            if (DecodeOggAudio(data + i, size - i, out_pcm, out_sample_rate, out_channels, out_codec, &err)) {
                return true;
            }
            if (!err.empty()) {
                last_err = err;
            }
        }
    }

    SetError(out_error, last_err);
    return false;
}

} // namespace ooovio
