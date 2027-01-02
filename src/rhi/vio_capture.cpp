#include "ooo/vio_capture.h"
#include "ooo/job_system.h"
#include "ooo/renderer.h"
#include "ue/Engine/Engine.h"
#include "ue/Engine/World.h"

#include <zlib.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>

namespace fs = std::filesystem;

namespace ooo {

namespace {

static inline void WriteBE32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

static inline void WriteLE32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void WriteLE64(uint8_t* p, uint64_t v) {
    WriteLE32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    WriteLE32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}

static inline uint32_t ReadLE32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static inline uint64_t ReadLE64(const uint8_t* p) {
    return static_cast<uint64_t>(ReadLE32(p)) |
           (static_cast<uint64_t>(ReadLE32(p + 4)) << 32);
}

static uint32_t Crc32UpdateChunked(uLong crc, const uint8_t* data, size_t size) {
    size_t offset = 0u;
    while (offset < size) {
        const size_t step = std::min<size_t>(size - offset, 0x40000000u);
        crc = crc32(crc, reinterpret_cast<const Bytef*>(data + offset), static_cast<uInt>(step));
        offset += step;
    }
    return static_cast<uint32_t>(crc);
}

static std::string FormatSeqFilename(const std::string& dir, uint32_t seq_index, const char* ext) {
    char name_buf[64];
    std::snprintf(name_buf, sizeof(name_buf), "frame_%06u%s", seq_index, ext);
    if (dir.empty()) return std::string(name_buf);
    return (fs::path(dir) / name_buf).string();
}

} // namespace

const char* CaptureFormatName(EVioCaptureFormat fmt) {
    switch (fmt) {
        case EVioCaptureFormat::Png:       return "png";
        case EVioCaptureFormat::RawRgba8:  return "raw_rgba8";
        case EVioCaptureFormat::RawFramed: return "raw_framed";
    }
    return "png";
}

bool ParseCaptureFormat(const std::string& name, EVioCaptureFormat& out_fmt) {
    std::string low;
    low.reserve(name.size());
    for (char c : name) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (low.empty() || low == "png") {
        out_fmt = EVioCaptureFormat::Png;
        return true;
    }
    if (low == "raw_rgba8") {
        out_fmt = EVioCaptureFormat::RawRgba8;
        return true;
    }
    if (low == "raw_framed") {
        out_fmt = EVioCaptureFormat::RawFramed;
        return true;
    }
    return false;
}

const char* CaptureFrameStatusName(EVioCaptureFrameStatus st) {
    switch (st) {
        case EVioCaptureFrameStatus::Pending:   return "pending";
        case EVioCaptureFrameStatus::Completed: return "completed";
        case EVioCaptureFrameStatus::Failed:    return "failed";
        case EVioCaptureFrameStatus::Cancelled: return "cancelled";
    }
    return "unknown";
}

const char* CaptureRtPinModeName(EVioCaptureRtPinMode mode) {
    switch (mode) {
        case EVioCaptureRtPinMode::None:   return "";
        case EVioCaptureRtPinMode::Auto:   return "auto";
        case EVioCaptureRtPinMode::Off:    return "off";
        case EVioCaptureRtPinMode::Low:    return "low";
        case EVioCaptureRtPinMode::Medium: return "medium";
        case EVioCaptureRtPinMode::High:   return "high";
    }
    return "";
}

bool ParseCaptureRtPinModeString(const std::string& name, EVioCaptureRtPinMode& out_mode) {
    std::string low;
    low.reserve(name.size());
    for (char c : name) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (low == "auto")   { out_mode = EVioCaptureRtPinMode::Auto;   return true; }
    if (low == "off")    { out_mode = EVioCaptureRtPinMode::Off;    return true; }
    if (low == "low")    { out_mode = EVioCaptureRtPinMode::Low;    return true; }
    if (low == "medium") { out_mode = EVioCaptureRtPinMode::Medium; return true; }
    if (low == "high")   { out_mode = EVioCaptureRtPinMode::High;   return true; }
    return false;
}

bool ParseCaptureRtPinModeInt(int value, EVioCaptureRtPinMode& out_mode) {
    switch (value) {
        case -1: out_mode = EVioCaptureRtPinMode::Auto;   return true;
        case 0:  out_mode = EVioCaptureRtPinMode::Off;    return true;
        case 1:  out_mode = EVioCaptureRtPinMode::Low;    return true;
        case 2:  out_mode = EVioCaptureRtPinMode::Medium; return true;
        case 3:  out_mode = EVioCaptureRtPinMode::High;   return true;
        default: return false;
    }
}

FVioCaptureRtMetadata BuildCaptureRtMetadata(const GpuRtBudget& rt_budget,
                                             int rt_mode,
                                             int rt_quality_cvar,
                                             bool allow_multibounce,
                                             const GpuRayTracingCapabilities& rt_cap,
                                             bool pass_ran,
                                             bool has_tlas,
                                             uint32_t actual_rt_w,
                                             uint32_t actual_rt_h) {
    FVioCaptureRtMetadata m{};
    m.valid = true;
    m.acceleration_tier = RayTracingAccelerationTierName(rt_cap.acceleration_tier);

    bool is_explicit_fixed = false;
    ERayTracingQualityTier requested_fixed_tier = ERayTracingQualityTier::Off;
    if (rt_mode <= 0 || rt_quality_cvar == 0) {
        m.policy = "fixed_off";
        m.requested_tier = "off";
        is_explicit_fixed = true;
        requested_fixed_tier = ERayTracingQualityTier::Off;
    } else if (rt_quality_cvar == 1) {
        m.policy = "fixed_low";
        m.requested_tier = "low";
        is_explicit_fixed = true;
        requested_fixed_tier = ERayTracingQualityTier::Low;
    } else if (rt_quality_cvar == 2) {
        m.policy = "fixed_medium";
        m.requested_tier = "medium";
        is_explicit_fixed = true;
        requested_fixed_tier = ERayTracingQualityTier::Medium;
    } else if (rt_quality_cvar == 3) {
        m.policy = "fixed_high";
        m.requested_tier = "high";
        is_explicit_fixed = true;
        requested_fixed_tier = ERayTracingQualityTier::High;
    } else if (rt_mode >= 2) {
        requested_fixed_tier = allow_multibounce ? ERayTracingQualityTier::High : ERayTracingQualityTier::Medium;
        m.policy = (requested_fixed_tier == ERayTracingQualityTier::High) ? "fixed_high" : "fixed_medium";
        m.requested_tier = RayTracingQualityTierName(requested_fixed_tier);
        is_explicit_fixed = true;
    } else {
        m.policy = "auto";
        m.requested_tier = "auto";
    }

    ERayTracingQualityTier eff_tier = ERayTracingQualityTier::Off;
    if (pass_ran && rt_budget.tier != ERayTracingQualityTier::Off) {
        eff_tier = rt_budget.tier;
        m.selection_reason = rt_budget.selection_reason;
        m.resolution_divisor = rt_budget.resolution_divisor;
        m.internal_width = (actual_rt_w > 0u) ? actual_rt_w : rt_budget.internal_width;
        m.internal_height = (actual_rt_h > 0u) ? actual_rt_h : rt_budget.internal_height;
    } else {
        eff_tier = ERayTracingQualityTier::Off;
        if (rt_budget.tier == ERayTracingQualityTier::Off) {
            m.selection_reason = rt_budget.selection_reason;
        } else if (!has_tlas) {
            m.selection_reason = "no_live_tlas_geometry";
        } else {
            m.selection_reason = "rt_pipeline_unavailable";
        }
        m.resolution_divisor = 0u;
        m.internal_width = 0u;
        m.internal_height = 0u;
    }
    m.effective_tier = RayTracingQualityTierName(eff_tier);

    const bool requested_rt_active = (!is_explicit_fixed) || (requested_fixed_tier != ERayTracingQualityTier::Off);
    const bool device_lacks_rt = (!rt_cap.api_supported) ||
                                 (rt_cap.acceleration_tier == ERayTracingAccelerationTier::Unsupported);
    const bool pipeline_unavailable = (rt_budget.tier != ERayTracingQualityTier::Off && !pass_ran && has_tlas);
    const bool fixed_tier_demoted_by_cap =
        is_explicit_fixed &&
        requested_fixed_tier != ERayTracingQualityTier::Off &&
        (static_cast<uint8_t>(eff_tier) < static_cast<uint8_t>(requested_fixed_tier)) &&
        (m.selection_reason != "no_live_tlas_geometry");
    m.capability_fallback = (requested_rt_active && (device_lacks_rt || pipeline_unavailable)) ||
                            fixed_tier_demoted_by_cap;
    return m;
}

FVioCaptureRtMetadata PreviewCaptureRtMetadata(const GpuRtBudgetInput& budget_in) {
    const GpuRtBudget b = SelectRayTracingBudget(budget_in);
    return BuildCaptureRtMetadata(b,
                                  budget_in.rt_cvar_mode,
                                  budget_in.quality_override,
                                  budget_in.allow_multibounce,
                                  budget_in.caps,
                                  b.tier != ERayTracingQualityTier::Off,
                                  true,
                                  b.internal_width,
                                  b.internal_height);
}

bool FVioScopedRtPolicyPin::Apply(EVioCaptureRtPinMode pin_mode) {
    Restore();
    mode_ = EVioCaptureRtPinMode::None;
    applied_ = false;
    active_ = false;
    restored_ = false;
    if (pin_mode == EVioCaptureRtPinMode::None) {
        return false;
    }
    auto& cm = IConsoleManager::Get();
    IConsoleVariable* cv_rt = cm.FindConsoleVariable(TEXT("r.RayTracing"));
    IConsoleVariable* cv_q  = cm.FindConsoleVariable(TEXT("r.RayTracing.Quality"));
    saved_rt_mode_ = cv_rt ? cv_rt->GetInt() : 1;
    saved_rt_quality_ = cv_q ? cv_q->GetInt() : -1;

    int target_rt = 1;
    int target_q = -1;
    switch (pin_mode) {
        case EVioCaptureRtPinMode::Auto:   target_rt = 1; target_q = -1; break;
        case EVioCaptureRtPinMode::Off:    target_rt = 0; target_q = 0;  break;
        case EVioCaptureRtPinMode::Low:    target_rt = 1; target_q = 1;  break;
        case EVioCaptureRtPinMode::Medium: target_rt = 1; target_q = 2;  break;
        case EVioCaptureRtPinMode::High:   target_rt = 1; target_q = 3;  break;
        case EVioCaptureRtPinMode::None:   return false;
    }
    if (cv_rt) cv_rt->Set(target_rt, ECVF_SetByCode);
    if (cv_q)  cv_q->Set(target_q, ECVF_SetByCode);

    mode_ = pin_mode;
    applied_ = true;
    active_ = true;
    restored_ = false;
    return true;
}

bool FVioScopedRtPolicyPin::Restore() {
    if (!active_) return false;
    auto& cm = IConsoleManager::Get();
    if (IConsoleVariable* cv_rt = cm.FindConsoleVariable(TEXT("r.RayTracing"))) {
        cv_rt->Set(saved_rt_mode_, ECVF_SetByCode);
    }
    if (IConsoleVariable* cv_q = cm.FindConsoleVariable(TEXT("r.RayTracing.Quality"))) {
        cv_q->Set(saved_rt_quality_, ECVF_SetByCode);
    }
    active_ = false;
    restored_ = true;
    return true;
}

void ConvertBgraToRgbaRow(const uint8_t* src_bgra, uint8_t* dst_rgba, int width) {
    if (!src_bgra || !dst_rgba || width <= 0) return;
    int x = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (; x + 16 <= width; x += 16) {
        const size_t off = static_cast<size_t>(x) * 4u;
        uint8x16x4_t px = vld4q_u8(src_bgra + off);
        uint8x16_t tmp = px.val[0];
        px.val[0] = px.val[2];
        px.val[2] = tmp;
        vst4q_u8(dst_rgba + off, px);
    }
    for (; x + 8 <= width; x += 8) {
        const size_t off = static_cast<size_t>(x) * 4u;
        uint8x8x4_t px = vld4_u8(src_bgra + off);
        uint8x8_t tmp = px.val[0];
        px.val[0] = px.val[2];
        px.val[2] = tmp;
        vst4_u8(dst_rgba + off, px);
    }
#endif
    for (; x < width; ++x) {
        const size_t off = static_cast<size_t>(x) * 4u;
        const uint8_t b = src_bgra[off + 0u];
        const uint8_t g = src_bgra[off + 1u];
        const uint8_t r = src_bgra[off + 2u];
        const uint8_t a = src_bgra[off + 3u];
        dst_rgba[off + 0u] = r;
        dst_rgba[off + 1u] = g;
        dst_rgba[off + 2u] = b;
        dst_rgba[off + 3u] = a;
    }
}

void ConvertBgraToRgbaRows(const uint8_t* src_bgra, size_t src_row_stride,
                           uint8_t* dst_rgba, size_t dst_row_stride,
                           int width, int height) {
    if (!src_bgra || !dst_rgba || width <= 0 || height <= 0) return;
    if (height >= 256 && static_cast<size_t>(width) * static_cast<size_t>(height) >= 262144u) {
        const size_t grain = std::max<size_t>(32u, static_cast<size_t>(height) / 8u);
        JobSystem::Get().ParallelFor(static_cast<size_t>(height), grain,
                                     [=](size_t y0, size_t y1) {
            for (size_t y = y0; y < y1; ++y) {
                ConvertBgraToRgbaRow(src_bgra + y * src_row_stride,
                                     dst_rgba + y * dst_row_stride,
                                     width);
            }
        });
        return;
    }
    for (int y = 0; y < height; ++y) {
        ConvertBgraToRgbaRow(src_bgra + static_cast<size_t>(y) * src_row_stride,
                             dst_rgba + static_cast<size_t>(y) * dst_row_stride,
                             width);
    }
}

uint32_t ComputeCrc32(const uint8_t* data, size_t size) {
    uLong crc = crc32(0L, Z_NULL, 0);
    if (!data || size == 0u) return static_cast<uint32_t>(crc);
    return Crc32UpdateChunked(crc, data, size);
}

bool EncodeRGBA8ToPngBytes(const uint8_t* rgba8,
                           int width,
                           int height,
                           std::vector<uint8_t>& out_png,
                           int compression_level) {
    out_png.clear();
    if (!rgba8 || width <= 0 || height <= 0) return false;
    if (static_cast<uint64_t>(width) > 0x1FFFFFFFULL) return false;
    const int level = std::clamp(compression_level, 0, 9);

    const uint64_t row_bytes64 = static_cast<uint64_t>(width) * 4ULL;
    const uint64_t scanline_bytes64 = row_bytes64 + 1ULL;
    if (static_cast<uint64_t>(height) > 0x7FFFFFFFULL / scanline_bytes64) return false;
    const size_t row_bytes = static_cast<size_t>(row_bytes64);
    const size_t scanline_bytes = static_cast<size_t>(scanline_bytes64);
    const size_t raw_total = static_cast<size_t>(scanline_bytes64 * static_cast<uint64_t>(height));

    // 1. PNG Signature (RFC 2083) + IHDR chunk (8-bit RGBA color_type=6)
    static const uint8_t kSig[8] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    uint8_t ihdr_chunk[25]{};
    WriteBE32(ihdr_chunk + 0u, 13u);
    ihdr_chunk[4u] = 'I'; ihdr_chunk[5u] = 'H'; ihdr_chunk[6u] = 'D'; ihdr_chunk[7u] = 'R';
    WriteBE32(ihdr_chunk + 8u, static_cast<uint32_t>(width));
    WriteBE32(ihdr_chunk + 12u, static_cast<uint32_t>(height));
    ihdr_chunk[16u] = 8u; // bit depth
    ihdr_chunk[17u] = 6u; // RGBA
    ihdr_chunk[18u] = 0u; // deflate
    ihdr_chunk[19u] = 0u; // adaptive filter method 0
    ihdr_chunk[20u] = 0u; // no interlace
    WriteBE32(ihdr_chunk + 21u, ComputeCrc32(ihdr_chunk + 4u, 17u));

    // Deterministic fixed-slice parallel RFC 1950/2083 deflate for larger frames (bit-identical across runs & cores!)
    constexpr int kParallelSlices = 8;
    if (height >= 128 && raw_total >= 262144u) {
        struct SliceOut {
            std::vector<uint8_t> compressed;
            uLong adler = 1UL;
            size_t raw_bytes = 0u;
            uLong crc = 0UL;
            bool ok = false;
        };
        std::vector<SliceOut> slices(kParallelSlices);

        JobSystem::Get().ParallelFor(static_cast<size_t>(kParallelSlices), 1u,
                                     [&](size_t s0, size_t s1) {
            for (size_t s = s0; s < s1; ++s) {
                const int y_start = static_cast<int>((static_cast<int64_t>(s) * height) / kParallelSlices);
                const int y_end   = static_cast<int>((static_cast<int64_t>(s + 1u) * height) / kParallelSlices);
                const int rows = y_end - y_start;
                if (rows <= 0) {
                    slices[s].ok = true;
                    continue;
                }
                const bool is_last = (s + 1u == static_cast<size_t>(kParallelSlices));
                const size_t slice_raw = static_cast<size_t>(rows) * scanline_bytes;
                slices[s].raw_bytes = slice_raw;

                z_stream zs{};
                // Raw deflate (-15) so independent Z_FULL_FLUSH slices concatenate cleanly on byte boundaries!
                if (deflateInit2(&zs, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
                    slices[s].ok = false;
                    continue;
                }

                auto& dst_comp = slices[s].compressed;
                const size_t init_cap = (level == 0) ? (slice_raw + 1024u) : std::max<size_t>(32768u, slice_raw / 3u);
                dst_comp.resize(init_cap);

                const size_t rows_per_batch = std::max<size_t>(1u, 131072u / scanline_bytes);
                std::vector<uint8_t> batch_buf;
                batch_buf.reserve(std::min<size_t>(static_cast<size_t>(rows), rows_per_batch) * scanline_bytes);

                uLong adler = adler32(0L, Z_NULL, 0);
                size_t write_pos = 0u;
                bool ok = true;

                for (int y = y_start; y < y_end && ok; ) {
                    const int batch_rows = std::min<int>(y_end - y, static_cast<int>(rows_per_batch));
                    const size_t in_bytes = static_cast<size_t>(batch_rows) * scanline_bytes;
                    batch_buf.resize(in_bytes);
                    uint8_t* dst = batch_buf.data();
                    for (int r = 0; r < batch_rows; ++r) {
                        *dst++ = 0u; // Filter type 0 (None)
                        std::memcpy(dst, rgba8 + static_cast<size_t>(y + r) * row_bytes, row_bytes);
                        dst += row_bytes;
                    }
                    adler = adler32(adler, batch_buf.data(), static_cast<uInt>(in_bytes));
                    y += batch_rows;
                    const int flush = (y >= y_end) ? (is_last ? Z_FINISH : Z_FULL_FLUSH) : Z_NO_FLUSH;

                    zs.next_in = batch_buf.data();
                    zs.avail_in = static_cast<uInt>(in_bytes);
                    while (true) {
                        if (dst_comp.size() - write_pos < 32768u) {
                            dst_comp.resize(write_pos + std::max<size_t>(32768u, slice_raw / 4u));
                        }
                        const size_t avail_before = std::min<size_t>(dst_comp.size() - write_pos, 0x40000000u);
                        zs.next_out = dst_comp.data() + write_pos;
                        zs.avail_out = static_cast<uInt>(avail_before);
                        const int ret = deflate(&zs, flush);
                        write_pos += (avail_before - static_cast<size_t>(zs.avail_out));
                        if (flush == Z_FINISH) {
                            if (ret == Z_STREAM_END) break;
                            if (ret != Z_OK && ret != Z_BUF_ERROR) { ok = false; break; }
                            if (ret == Z_BUF_ERROR && zs.avail_out > 0u) { ok = false; break; }
                        } else if (flush == Z_FULL_FLUSH) {
                            if (ret != Z_OK && ret != Z_BUF_ERROR) { ok = false; break; }
                            if (zs.avail_in == 0u && zs.avail_out > 0u) break;
                        } else {
                            if (ret != Z_OK && ret != Z_BUF_ERROR) { ok = false; break; }
                            if (zs.avail_in == 0u) break;
                        }
                    }
                }

                deflateEnd(&zs);
                if (!ok) {
                    dst_comp.clear();
                    slices[s].ok = false;
                    continue;
                }
                dst_comp.resize(write_pos);
                slices[s].adler = adler;
                slices[s].crc = Crc32UpdateChunked(crc32(0L, Z_NULL, 0), dst_comp.data(), dst_comp.size());
                slices[s].ok = true;
            }
        });

        size_t total_comp_bytes = 0u;
        for (const auto& sl : slices) {
            if (!sl.ok) {
                out_png.clear();
                return false;
            }
            total_comp_bytes += sl.compressed.size();
        }
        // RFC 1950 zlib stream = 2-byte header + concatenated raw deflate slices + 4-byte BE adler32
        const size_t idat_size = 2u + total_comp_bytes + 4u;
        if (idat_size > 0x7FFFFFFFu) {
            out_png.clear();
            return false;
        }

        // RFC 1950 CMF/FLG header (CMF=0x78 deflate 32K window, FLG check bits exact multiple of 31)
        uint8_t zlib_hdr[2] = {0x78u, 0x01u};
        if (level >= 7) { zlib_hdr[1] = 0xDAu; }
        else if (level == 6) { zlib_hdr[1] = 0x9Cu; }
        else if (level >= 2) { zlib_hdr[1] = 0x5Eu; }

        uLong combined_adler = slices[0].adler;
        for (int s = 1; s < kParallelSlices; ++s) {
            if (slices[s].raw_bytes > 0u) {
                combined_adler = adler32_combine(combined_adler, slices[s].adler,
                                                 static_cast<z_off_t>(slices[s].raw_bytes));
            }
        }
        uint8_t adler_be[4];
        WriteBE32(adler_be, static_cast<uint32_t>(combined_adler));

        // Combine IDAT CRC32 in O(kParallelSlices) using crc32_combine!
        uint8_t idat_prefix[6] = {'I', 'D', 'A', 'T', zlib_hdr[0], zlib_hdr[1]};
        uLong idat_crc = crc32(0L, Z_NULL, 0);
        idat_crc = crc32(idat_crc, idat_prefix, 6u);
        for (const auto& sl : slices) {
            if (!sl.compressed.empty()) {
                idat_crc = crc32_combine(idat_crc, sl.crc, static_cast<z_off_t>(sl.compressed.size()));
            }
        }
        idat_crc = crc32(idat_crc, adler_be, 4u);

        out_png.resize(8u + 25u + 8u + idat_size + 4u + 12u);
        uint8_t* p = out_png.data();
        std::memcpy(p, kSig, 8u); p += 8u;
        std::memcpy(p, ihdr_chunk, 25u); p += 25u;
        WriteBE32(p, static_cast<uint32_t>(idat_size)); p += 4u;
        p[0] = 'I'; p[1] = 'D'; p[2] = 'A'; p[3] = 'T'; p += 4u;
        p[0] = zlib_hdr[0]; p[1] = zlib_hdr[1]; p += 2u;
        for (const auto& sl : slices) {
            if (!sl.compressed.empty()) {
                std::memcpy(p, sl.compressed.data(), sl.compressed.size());
                p += sl.compressed.size();
            }
        }
        std::memcpy(p, adler_be, 4u); p += 4u;
        WriteBE32(p, static_cast<uint32_t>(idat_crc)); p += 4u;
        static const uint8_t kIend[12] = {0u, 0u, 0u, 0u, 'I', 'E', 'N', 'D', 0xAEu, 0x42u, 0x60u, 0x82u};
        std::memcpy(p, kIend, 12u);
        return true;
    }

    // Small-frame single-threaded streaming path (zero parallel overhead on tiny images)
    const size_t est_idat = (level == 0) ? (raw_total + 4096u) : std::max<size_t>(16384u, raw_total / 3u);
    out_png.reserve(8u + 25u + 8u + est_idat + 16u);
    out_png.insert(out_png.end(), kSig, kSig + 8u);
    out_png.insert(out_png.end(), ihdr_chunk, ihdr_chunk + 25u);

    const size_t idat_len_pos = out_png.size();
    const uint8_t idat_hdr[8] = {0u, 0u, 0u, 0u, 'I', 'D', 'A', 'T'};
    out_png.insert(out_png.end(), idat_hdr, idat_hdr + 8u);
    const size_t idat_data_pos = out_png.size();

    z_stream zs{};
    if (deflateInit(&zs, level) != Z_OK) {
        out_png.clear();
        return false;
    }

    const size_t rows_per_batch = std::max<size_t>(1u, 262144u / scanline_bytes);
    std::vector<uint8_t> batch_buf;
    batch_buf.reserve(std::min<size_t>(static_cast<size_t>(height), rows_per_batch) * scanline_bytes);

    size_t write_pos = idat_data_pos;
    out_png.resize(idat_data_pos + est_idat);

    bool ok = true;
    for (int y = 0; y < height && ok; ) {
        const int batch_rows = std::min<int>(height - y, static_cast<int>(rows_per_batch));
        const size_t in_bytes = static_cast<size_t>(batch_rows) * scanline_bytes;
        batch_buf.resize(in_bytes);
        uint8_t* dst = batch_buf.data();
        for (int r = 0; r < batch_rows; ++r) {
            *dst++ = 0u; // PNG filter type 0 (None)
            std::memcpy(dst, rgba8 + static_cast<size_t>(y + r) * row_bytes, row_bytes);
            dst += row_bytes;
        }
        y += batch_rows;
        const int flush = (y >= height) ? Z_FINISH : Z_NO_FLUSH;

        size_t in_off = 0u;
        while (ok) {
            const size_t in_rem = in_bytes - in_off;
            const size_t in_step = std::min<size_t>(in_rem, 0x40000000u);
            const int step_flush = (in_off + in_step >= in_bytes) ? flush : Z_NO_FLUSH;
            zs.next_in = batch_buf.data() + in_off;
            zs.avail_in = static_cast<uInt>(in_step);

            while (true) {
                if (out_png.size() - write_pos < 65536u) {
                    const size_t grow = std::max<size_t>(65536u, raw_total / 4u);
                    out_png.resize(write_pos + grow);
                }
                const size_t avail_before = std::min<size_t>(out_png.size() - write_pos, 0x40000000u);
                zs.next_out = out_png.data() + write_pos;
                zs.avail_out = static_cast<uInt>(avail_before);

                const int ret = deflate(&zs, step_flush);
                write_pos += (avail_before - static_cast<size_t>(zs.avail_out));

                if (ret == Z_STREAM_END) {
                    break;
                }
                if (ret != Z_OK && ret != Z_BUF_ERROR) {
                    ok = false;
                    break;
                }
                if (step_flush == Z_NO_FLUSH && zs.avail_in == 0u) {
                    break;
                }
                if (step_flush == Z_FINISH && zs.avail_out > 0u && ret == Z_BUF_ERROR) {
                    ok = false;
                    break;
                }
            }
            in_off += in_step;
            if (in_off >= in_bytes) break;
        }
    }

    deflateEnd(&zs);
    if (!ok) {
        out_png.clear();
        return false;
    }

    const size_t idat_size = write_pos - idat_data_pos;
    if (idat_size > 0x7FFFFFFFu) {
        out_png.clear();
        return false;
    }
    out_png.resize(write_pos);
    WriteBE32(out_png.data() + idat_len_pos, static_cast<uint32_t>(idat_size));

    const uint32_t idat_crc = ComputeCrc32(out_png.data() + idat_len_pos + 4u, 4u + idat_size);
    uint8_t tail[16]{};
    WriteBE32(tail + 0u, idat_crc);
    tail[4u] = 0u; tail[5u] = 0u; tail[6u] = 0u; tail[7u] = 0u;
    tail[8u] = 'I'; tail[9u] = 'E'; tail[10u] = 'N'; tail[11u] = 'D';
    tail[12u] = 0xAEu; tail[13u] = 0x42u; tail[14u] = 0x60u; tail[15u] = 0x82u;
    out_png.insert(out_png.end(), tail, tail + 16u);
    return true;
}

bool WriteBytesToFile(const std::string& file_path,
                      const uint8_t* data,
                      size_t size,
                      std::string* out_error) {
    if (file_path.empty()) {
        if (out_error) *out_error = "Output path is empty";
        return false;
    }
    std::error_code ec;
    fs::path p(file_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            if (out_error) *out_error = "Failed to create parent directory: " + ec.message();
            return false;
        }
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (out_error) *out_error = "Failed to open output file for writing: " + file_path;
        return false;
    }
    if (size > 0u && data) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    out.flush();
    if (!out.good()) {
        if (out_error) *out_error = "Failed while writing output file: " + file_path;
        return false;
    }
    return true;
}

bool SaveRGBA8ToPngFile(const std::string& file_path,
                        const uint8_t* rgba8,
                        int width,
                        int height,
                        int compression_level,
                        std::string* out_error) {
    std::vector<uint8_t> png;
    if (!EncodeRGBA8ToPngBytes(rgba8, width, height, png, compression_level)) {
        if (out_error) *out_error = "Failed to encode RGBA8 frame to PNG";
        return false;
    }
    return WriteBytesToFile(file_path, png.data(), png.size(), out_error);
}

void SerializeRawFramedHeader(const FVioRawFramedHeader& hdr, uint8_t out_bytes[kRawFramedHeaderBytes]) {
    std::memcpy(out_bytes + 0u, kRawFramedMagic, 8u);
    WriteLE32(out_bytes + 8u, hdr.seq_index);
    WriteLE32(out_bytes + 12u, hdr.width);
    WriteLE32(out_bytes + 16u, hdr.height);
    WriteLE64(out_bytes + 20u, hdr.frame_id);
    WriteLE64(out_bytes + 28u, hdr.tick_id);
    WriteLE32(out_bytes + 36u, hdr.crc32);
    WriteLE32(out_bytes + 40u, hdr.reserved);
}

bool DeserializeRawFramedHeader(const uint8_t in_bytes[kRawFramedHeaderBytes], FVioRawFramedHeader& out_hdr) {
    if (!in_bytes || std::memcmp(in_bytes, kRawFramedMagic, 8u) != 0) return false;
    out_hdr.seq_index = ReadLE32(in_bytes + 8u);
    out_hdr.width     = ReadLE32(in_bytes + 12u);
    out_hdr.height    = ReadLE32(in_bytes + 16u);
    out_hdr.frame_id  = ReadLE64(in_bytes + 20u);
    out_hdr.tick_id   = ReadLE64(in_bytes + 28u);
    out_hdr.crc32     = ReadLE32(in_bytes + 36u);
    out_hdr.reserved  = ReadLE32(in_bytes + 40u);
    return true;
}

bool WriteRawFramedSingleFile(const std::string& file_path,
                              const FVioRawFramedHeader& hdr,
                              const uint8_t* rgba8,
                              size_t rgba_bytes,
                              std::string* out_error) {
    if (file_path.empty()) {
        if (out_error) *out_error = "Output path is empty";
        return false;
    }
    std::error_code ec;
    fs::path p(file_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            if (out_error) *out_error = "Failed to create parent directory: " + ec.message();
            return false;
        }
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (out_error) *out_error = "Failed to open output file for writing: " + file_path;
        return false;
    }
    uint8_t hbytes[kRawFramedHeaderBytes];
    SerializeRawFramedHeader(hdr, hbytes);
    out.write(reinterpret_cast<const char*>(hbytes), static_cast<std::streamsize>(kRawFramedHeaderBytes));
    if (rgba_bytes > 0u && rgba8) {
        out.write(reinterpret_cast<const char*>(rgba8), static_cast<std::streamsize>(rgba_bytes));
    }
    out.flush();
    if (!out.good()) {
        if (out_error) *out_error = "Failed while writing raw_framed file: " + file_path;
        return false;
    }
    return true;
}

bool ReadRawFramedStreamFile(const std::string& stream_path,
                             std::vector<FVioRawFramedReadFrame>& out_frames,
                             std::string* out_error) {
    out_frames.clear();
    std::ifstream in(stream_path, std::ios::binary);
    if (!in) {
        if (out_error) *out_error = "Failed to open raw_framed stream: " + stream_path;
        return false;
    }
    while (true) {
        uint8_t hbytes[kRawFramedHeaderBytes];
        in.read(reinterpret_cast<char*>(hbytes), static_cast<std::streamsize>(kRawFramedHeaderBytes));
        const std::streamsize got = in.gcount();
        if (got == 0) break; // clean EOF
        if (got != static_cast<std::streamsize>(kRawFramedHeaderBytes)) {
            if (out_error) *out_error = "Truncated raw_framed header";
            return false;
        }
        FVioRawFramedReadFrame rf{};
        if (!DeserializeRawFramedHeader(hbytes, rf.header)) {
            if (out_error) *out_error = "Invalid raw_framed magic header";
            return false;
        }
        if (rf.header.width == 0u || rf.header.height == 0u) {
            if (out_error) *out_error = "Invalid zero frame dimensions in raw_framed header";
            return false;
        }
        if (rf.header.width > 65536u || rf.header.height > 65536u) {
            if (out_error) *out_error = "Frame dimensions exceed safety limit";
            return false;
        }
        const uint64_t payload_bytes = static_cast<uint64_t>(rf.header.width) *
                                       static_cast<uint64_t>(rf.header.height) * 4ULL;
        if (payload_bytes > (2ULL << 30)) {
            if (out_error) *out_error = "Frame payload exceeds safety limit";
            return false;
        }
        rf.rgba8.resize(static_cast<size_t>(payload_bytes));
        in.read(reinterpret_cast<char*>(rf.rgba8.data()), static_cast<std::streamsize>(payload_bytes));
        if (in.gcount() != static_cast<std::streamsize>(payload_bytes)) {
            if (out_error) *out_error = "Truncated raw_framed pixel payload";
            return false;
        }
        const uint32_t actual_crc = ComputeCrc32(rf.rgba8.data(), rf.rgba8.size());
        if (actual_crc != rf.header.crc32) {
            if (out_error) *out_error = "CRC32 mismatch on raw_framed frame " + std::to_string(rf.header.seq_index);
            return false;
        }
        out_frames.push_back(std::move(rf));
    }
    return true;
}

FVioCaptureTimingStats ComputeCaptureTimingStats(const std::vector<double>& samples) {
    FVioCaptureTimingStats st{};
    if (samples.empty()) return st;
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double v : sorted) sum += v;
    const size_t n = sorted.size();
    st.count = n;
    st.avg_ms = sum / static_cast<double>(n);
    st.p50_ms = (n % 2u == 1u)
        ? sorted[n / 2u]
        : 0.5 * (sorted[n / 2u - 1u] + sorted[n / 2u]);
    const size_t p95_idx = std::min<size_t>(n - 1u, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1u);
    st.p95_ms = sorted[p95_idx];
    st.max_ms = sorted.back();
    return st;
}

// ============================================================================
// FVioCaptureSequenceManager
// ============================================================================

FVioCaptureSequenceManager::~FVioCaptureSequenceManager() {
    Cancel();
}

bool FVioCaptureSequenceManager::Start(IRHIDevice* device,
                                       const FVioCaptureSequenceConfig& cfg,
                                       std::string* out_error) {
    if (active_) {
        if (out_error) *out_error = "A capture sequence is already active; call finish or cancel first";
        return false;
    }
    if (!device) {
        if (out_error) *out_error = "RHI device is not initialized";
        return false;
    }

    // Ensure any previous worker pool is completely torn down
    JoinWorkersAndCloseStream();

    // Validate and prepare destination resources into locals BEFORE mutating state (atomic Start on failure)
    const Uuid7 new_seq_id = Uuid7::New();
    FVioCaptureSequenceConfig new_cfg = cfg;
    new_cfg.compression_level = std::clamp(cfg.compression_level, 0, 9);
    new_cfg.max_staging_buffers = std::clamp<uint32_t>(cfg.max_staging_buffers, 1u, 16u);
    new_cfg.max_encode_queue = std::clamp<uint32_t>(cfg.max_encode_queue, 1u, 32u);
    new_cfg.worker_threads = std::clamp<uint32_t>(cfg.worker_threads, 1u, 8u);
    new_cfg.write_delay_ms = std::max(0.0, cfg.write_delay_ms);

    std::error_code ec;
    const std::string new_fallback_temp_dir =
        (fs::temp_directory_path(ec) / ("ooo_capture_" + new_seq_id.ToString())).string();

    const bool new_stream_mode = (new_cfg.format == EVioCaptureFormat::RawFramed) ||
                                 (new_cfg.format == EVioCaptureFormat::RawRgba8 && !new_cfg.stream_path.empty());

    if (new_cfg.format == EVioCaptureFormat::RawFramed && new_cfg.stream_path.empty()) {
        if (!new_cfg.output_dir.empty()) {
            new_cfg.stream_path = (fs::path(new_cfg.output_dir) / "capture_stream.oooraw").string();
        } else {
            new_cfg.stream_path = (fs::path(new_fallback_temp_dir) / "capture_stream.oooraw").string();
        }
    }

    std::ofstream new_stream_file;
    if (new_stream_mode) {
        fs::path sp(new_cfg.stream_path);
        if (sp.has_parent_path()) {
            fs::create_directories(sp.parent_path(), ec);
            if (ec) {
                if (out_error) *out_error = "Failed to create stream parent directory: " + ec.message();
                return false;
            }
        }
        new_stream_file.open(sp, std::ios::binary | std::ios::trunc);
        if (!new_stream_file) {
            if (out_error) *out_error = "Failed to open capture stream file: " + new_cfg.stream_path;
            return false;
        }
    } else if (!new_cfg.output_dir.empty()) {
        fs::create_directories(fs::path(new_cfg.output_dir), ec);
        if (ec) {
            if (out_error) *out_error = "Failed to create capture output_dir: " + ec.message();
            return false;
        }
    }

    device_ = device;
    sequence_id_ = new_seq_id;
    config_ = std::move(new_cfg);
    fallback_temp_dir_ = new_fallback_temp_dir;
    stream_mode_ = new_stream_mode;
    stream_file_ = std::move(new_stream_file);

    gpu_in_flight_.clear();
    peak_staging_in_flight_ = 0u;
    next_seq_index_ = 0u;
    next_handle_ = 1u;
    has_first_capture_ = false;
    first_capture_start_s_ = 0.0;
    end_time_s_ = 0.0;

    {
        std::lock_guard<std::mutex> lk(mtx_);
        encode_queue_.clear();
        encode_in_flight_ = 0u;
        peak_encode_queue_depth_ = 0u;
        backpressure_waits_ = 0u;
        next_stream_write_seq_ = 0u;
        finish_requested_ = false;
        cancel_requested_ = false;
        cancelled_ = false;
        frames_.clear();
        start_rt_metadata_ = FVioCaptureRtMetadata{};
    }

    rt_policy_pin_.Apply(config_.pin_rt_tier);

    active_ = true;
    finished_ = false;

    workers_.reserve(config_.worker_threads);
    for (uint32_t i = 0u; i < config_.worker_threads; ++i) {
        workers_.emplace_back([this]() { WorkerLoop(); });
    }
    return true;
}

void FVioCaptureSequenceManager::SetStartRtMetadata(const FVioCaptureRtMetadata& meta) {
    std::lock_guard<std::mutex> lk(mtx_);
    start_rt_metadata_ = meta;
}

void FVioCaptureSequenceManager::EnqueueEncodeJobBounded(EncodeJob&& job,
                                                         double& io_wait_ms,
                                                         bool& io_backpressure_waited) {
    std::unique_lock<std::mutex> lk(mtx_);
    if (encode_in_flight_ >= config_.max_encode_queue && !cancel_requested_) {
        io_backpressure_waited = true;
        ++backpressure_waits_;
        const double tw0 = FPlatformTime::Seconds();
        cv_not_full_.wait(lk, [&]() {
            return encode_in_flight_ < config_.max_encode_queue || cancel_requested_;
        });
        io_wait_ms += (FPlatformTime::Seconds() - tw0) * 1000.0;
    }
    if (cancel_requested_) {
        if (job.seq_index < frames_.size() && frames_[job.seq_index].status == EVioCaptureFrameStatus::Pending) {
            frames_[job.seq_index].status = EVioCaptureFrameStatus::Cancelled;
            frames_[job.seq_index].error = "cancelled";
        }
        return;
    }
    encode_queue_.push_back(std::move(job));
    ++encode_in_flight_;
    peak_encode_queue_depth_ = std::max(peak_encode_queue_depth_, encode_in_flight_);
    lk.unlock();
    cv_not_empty_.notify_one();
}

void FVioCaptureSequenceManager::ResolveAndEnqueueOldestGpuSlot(bool wait_if_pending,
                                                                double& io_wait_ms,
                                                                bool& io_backpressure_waited) {
    if (gpu_in_flight_.empty() || !device_) return;
    const PendingGpuSlot slot = gpu_in_flight_.front();
    const bool already_ready = device_->IsAsyncCaptureReady(slot.handle);
    if (!already_ready && !wait_if_pending) return;

    if (!already_ready) {
        io_backpressure_waited = true;
        std::lock_guard<std::mutex> lk(mtx_);
        ++backpressure_waits_;
    }

    GpuAsyncCaptureReadback rb{};
    const bool resolved = device_->ResolveAsyncFrameCapture(slot.handle, wait_if_pending, rb);
    if (!resolved && !wait_if_pending && !already_ready) {
        return;
    }
    gpu_in_flight_.pop_front();
    io_wait_ms += rb.wait_ms;

    EncodeJob job{};
    job.seq_index = slot.seq_index;
    job.frame_id = slot.frame_id;
    job.tick_id = slot.tick_id;
    job.width = (resolved && rb.width > 0) ? rb.width : slot.width;
    job.height = (resolved && rb.height > 0) ? rb.height : slot.height;
    job.submit_ms = slot.submit_ms;
    job.wait_ms = rb.wait_ms;
    job.readback_ms = rb.readback_ms;
    job.output_path = slot.output_path;
    job.rt_metadata = slot.rt_metadata;
    if (resolved && rb.ok && !rb.rgba8.empty()) {
        job.rgba8 = std::move(rb.rgba8);
    } else {
        job.readback_failed = true;
        job.readback_error = "GPU async staging readback failed";
    }
    EnqueueEncodeJobBounded(std::move(job), io_wait_ms, io_backpressure_waited);
}

void FVioCaptureSequenceManager::DrainReadyGpuSlotsNonBlocking() {
    if (!device_) return;
    while (!gpu_in_flight_.empty()) {
        // Never block opportunistically when the encode queue is full; keep completed slots in the
        // GPU ring until either a worker frees encode space or a new capture needs a staging slot.
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (encode_in_flight_ >= config_.max_encode_queue || cancel_requested_) break;
        }
        if (!device_->IsAsyncCaptureReady(gpu_in_flight_.front().handle)) break;
        double dummy_wait = 0.0;
        bool dummy_bp = false;
        ResolveAndEnqueueOldestGpuSlot(false, dummy_wait, dummy_bp);
    }
}

bool FVioCaptureSequenceManager::CaptureFrame(Renderer* renderer,
                                              UWorld* world,
                                              AHUD* hud,
                                              void* drawable_layer,
                                              FrameMetrics& out_metrics,
                                              const FVioCaptureFrameRequest& req,
                                              FVioCaptureStepResult& out_step) {
    out_step = FVioCaptureStepResult{};
    if (!active_ || !renderer || !renderer->Device()) {
        out_step.error = "No active capture sequence or renderer not ready";
        return false;
    }
    if (renderer->Device() != device_) {
        out_step.error = "Renderer RHI device changed during active capture sequence";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (cancel_requested_ || finish_requested_) {
            out_step.error = "Capture sequence is already finishing or cancelled";
            return false;
        }
    }

    const int req_w = (req.width > 0) ? req.width
                                      : ((config_.default_width > 0) ? config_.default_width : renderer->Width());
    const int req_h = (req.height > 0) ? req.height
                                       : ((config_.default_height > 0) ? config_.default_height : renderer->Height());

    // Non-blockingly move completed GPU captures into the encode queue when encode capacity is available
    DrainReadyGpuSlotsNonBlocking();

    if (req_w > 0 && req_h > 0 && (req_w != renderer->Width() || req_h != renderer->Height())) {
        renderer->Resize(req_w, req_h);
    }

    double step_wait_ms = 0.0;
    bool step_bp_waited = false;
    const bool use_async_gpu = device_->SupportsAsyncFrameCapture();

    // Enforce bounded GPU staging ring before arming a new slot
    if (use_async_gpu) {
        while (gpu_in_flight_.size() >= config_.max_staging_buffers) {
            ResolveAndEnqueueOldestGpuSlot(true, step_wait_ms, step_bp_waited);
        }
    }

    const uint32_t seq_index = next_seq_index_;
    std::string frame_out_path;
    if (stream_mode_) {
        frame_out_path = config_.stream_path;
    } else if (!req.output_path.empty()) {
        frame_out_path = req.output_path;
    } else {
        const std::string& dir = !config_.output_dir.empty() ? config_.output_dir : fallback_temp_dir_;
        const char* ext = (config_.format == EVioCaptureFormat::Png) ? ".png" : ".rgba";
        frame_out_path = FormatSeqFilename(dir, seq_index, ext);
    }

    const uint64_t tick_id = world ? world->TickCount : 0u;
    const uint64_t expected_frame_id = renderer->CurrentFrameId() + 1u;

    if (use_async_gpu) {
        const uint64_t handle = next_handle_++;
        if (!device_->ArmAsyncFrameCapture(handle, expected_frame_id, tick_id, config_.max_staging_buffers)) {
            out_step.error = "Failed to arm GPU async capture staging slot";
            return false;
        }
        const double t_sub0 = FPlatformTime::Seconds();
        const bool ok_render = renderer->RenderWorld(world, hud, drawable_layer, out_metrics);
        const double submit_ms = (FPlatformTime::Seconds() - t_sub0) * 1000.0;
        if (!ok_render) {
            device_->DiscardAsyncFrameCapture(handle);
            out_step.error = "RenderWorld failed during capture_sequence";
            return false;
        }
        if (!has_first_capture_) {
            first_capture_start_s_ = t_sub0;
            has_first_capture_ = true;
        }

        const uint64_t actual_frame_id = renderer->CurrentFrameId();
        const int actual_w = renderer->Width();
        const int actual_h = renderer->Height();
        const FVioCaptureRtMetadata rt_meta = renderer->LastSubmittedRtMetadata();

        ++next_seq_index_;

        PendingGpuSlot slot{};
        slot.handle = handle;
        slot.seq_index = seq_index;
        slot.frame_id = actual_frame_id;
        slot.tick_id = tick_id;
        slot.width = actual_w;
        slot.height = actual_h;
        slot.submit_ms = submit_ms;
        slot.output_path = frame_out_path;
        slot.rt_metadata = rt_meta;
        gpu_in_flight_.push_back(slot);
        peak_staging_in_flight_ = std::max(peak_staging_in_flight_, static_cast<uint32_t>(gpu_in_flight_.size()));

        {
            std::lock_guard<std::mutex> lk(mtx_);
            FVioCaptureFrameResult fr{};
            fr.seq_index = seq_index;
            fr.frame_id = actual_frame_id;
            fr.tick_id = tick_id;
            fr.width = actual_w;
            fr.height = actual_h;
            fr.output_path = frame_out_path;
            fr.submit_ms = submit_ms;
            fr.status = EVioCaptureFrameStatus::Pending;
            fr.rt_metadata = rt_meta;
            frames_.push_back(std::move(fr));
        }

        // Opportunistically feed encode workers if the oldest GPU capture already completed
        DrainReadyGpuSlotsNonBlocking();

        out_step.ok = true;
        out_step.seq_index = seq_index;
        out_step.frame_id = actual_frame_id;
        out_step.tick_id = tick_id;
        out_step.width = actual_w;
        out_step.height = actual_h;
        out_step.output_path = frame_out_path;
        out_step.submit_ms = submit_ms;
        out_step.wait_ms = step_wait_ms;
        out_step.staging_in_flight = static_cast<uint32_t>(gpu_in_flight_.size());
        out_step.backpressure_waited = step_bp_waited;
        out_step.rt_metadata = rt_meta;
    } else {
        // Portable fallback for backends without GPU async staging ring (still uses bounded encode queue!)
        const double t_sub0 = FPlatformTime::Seconds();
        const bool ok_render = renderer->RenderWorld(world, hud, drawable_layer, out_metrics);
        const double submit_ms = (FPlatformTime::Seconds() - t_sub0) * 1000.0;
        if (!ok_render) {
            out_step.error = "RenderWorld failed during capture_sequence";
            return false;
        }
        if (!has_first_capture_) {
            first_capture_start_s_ = t_sub0;
            has_first_capture_ = true;
        }
        const uint64_t actual_frame_id = renderer->CurrentFrameId();
        const FVioCaptureRtMetadata rt_meta = renderer->LastSubmittedRtMetadata();
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        double rb_wait_ms = 0.0, rb_ms = 0.0;
        const bool rb_ok = renderer->ReadbackRGBA8Timed(rgba, rw, rh, rb_wait_ms, rb_ms);
        step_wait_ms += rb_wait_ms;

        ++next_seq_index_;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            FVioCaptureFrameResult fr{};
            fr.seq_index = seq_index;
            fr.frame_id = actual_frame_id;
            fr.tick_id = tick_id;
            fr.width = rb_ok ? rw : renderer->Width();
            fr.height = rb_ok ? rh : renderer->Height();
            fr.output_path = frame_out_path;
            fr.submit_ms = submit_ms;
            fr.wait_ms = rb_wait_ms;
            fr.readback_ms = rb_ms;
            fr.status = EVioCaptureFrameStatus::Pending;
            fr.rt_metadata = rt_meta;
            frames_.push_back(std::move(fr));
        }

        EncodeJob job{};
        job.seq_index = seq_index;
        job.frame_id = actual_frame_id;
        job.tick_id = tick_id;
        job.width = rb_ok ? rw : renderer->Width();
        job.height = rb_ok ? rh : renderer->Height();
        job.submit_ms = submit_ms;
        job.wait_ms = rb_wait_ms;
        job.readback_ms = rb_ms;
        job.output_path = frame_out_path;
        job.rt_metadata = rt_meta;
        if (rb_ok && !rgba.empty()) {
            job.rgba8 = std::move(rgba);
        } else {
            job.readback_failed = true;
            job.readback_error = "Synchronous fallback RGBA8 readback failed";
        }
        EnqueueEncodeJobBounded(std::move(job), step_wait_ms, step_bp_waited);

        out_step.ok = true;
        out_step.seq_index = seq_index;
        out_step.frame_id = actual_frame_id;
        out_step.tick_id = tick_id;
        out_step.width = rb_ok ? rw : renderer->Width();
        out_step.height = rb_ok ? rh : renderer->Height();
        out_step.output_path = frame_out_path;
        out_step.submit_ms = submit_ms;
        out_step.wait_ms = step_wait_ms;
        out_step.staging_in_flight = 0u;
        out_step.backpressure_waited = step_bp_waited;
        out_step.rt_metadata = rt_meta;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        out_step.encode_queue_depth = encode_in_flight_;
        uint32_t comp = 0u, fail = 0u;
        for (const auto& f : frames_) {
            if (f.status == EVioCaptureFrameStatus::Completed) ++comp;
            else if (f.status == EVioCaptureFrameStatus::Failed) ++fail;
        }
        out_step.completed_frames = comp;
        out_step.failed_frames = fail;
    }
    return true;
}

void FVioCaptureSequenceManager::WorkerLoop() {
    while (true) {
        EncodeJob job{};
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_not_empty_.wait(lk, [&]() {
                return !encode_queue_.empty() || finish_requested_ || cancel_requested_;
            });
            if (cancel_requested_) {
                return;
            }
            if (encode_queue_.empty()) {
                if (finish_requested_) return;
                continue;
            }
            job = std::move(encode_queue_.front());
            encode_queue_.pop_front();
        }

        bool ok = !job.readback_failed;
        std::string err = job.readback_error;
        double encode_ms = 0.0;
        double write_ms = 0.0;
        uint64_t bytes_written = 0u;
        bool was_cancelled = false;

        std::vector<uint8_t> encoded_png;
        uint8_t raw_hdr_bytes[kRawFramedHeaderBytes]{};

        // 1. Encode stage (runs concurrently across all worker threads)
        if (ok) {
            if (config_.format == EVioCaptureFormat::Png) {
                const double te0 = FPlatformTime::Seconds();
                if (!EncodeRGBA8ToPngBytes(job.rgba8.data(), job.width, job.height, encoded_png, config_.compression_level)) {
                    ok = false;
                    err = "PNG encode failed";
                }
                encode_ms = (FPlatformTime::Seconds() - te0) * 1000.0;
            } else if (config_.format == EVioCaptureFormat::RawFramed) {
                const double te0 = FPlatformTime::Seconds();
                FVioRawFramedHeader hdr{};
                hdr.seq_index = job.seq_index;
                hdr.width = static_cast<uint32_t>(job.width);
                hdr.height = static_cast<uint32_t>(job.height);
                hdr.frame_id = job.frame_id;
                hdr.tick_id = job.tick_id;
                hdr.crc32 = ComputeCrc32(job.rgba8.data(), job.rgba8.size());
                hdr.reserved = 0u;
                SerializeRawFramedHeader(hdr, raw_hdr_bytes);
                encode_ms = (FPlatformTime::Seconds() - te0) * 1000.0;
            }
        }

        // 2. Write stage (strictly ordered for single-stream mode without holding mtx_ during disk I/O;
        //    concurrent per-frame files otherwise)
        if (stream_mode_) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_stream_order_.wait(lk, [&]() {
                return next_stream_write_seq_ == job.seq_index || cancel_requested_;
            });
            if (cancel_requested_) {
                was_cancelled = true;
            } else {
                const double tw0 = FPlatformTime::Seconds();
                if (config_.write_delay_ms > 0.0) {
                    cv_cancel_.wait_for(lk,
                                        std::chrono::duration<double, std::milli>(config_.write_delay_ms),
                                        [&]() { return cancel_requested_; });
                    if (cancel_requested_) was_cancelled = true;
                }
                // Release mtx_ across blocking disk write: next_stream_write_seq_ == job.seq_index
                // guarantees exclusive ownership of stream_file_ until we advance next_stream_write_seq_.
                lk.unlock();
                if (!was_cancelled && ok) {
                    if (!stream_file_.is_open() || !stream_file_.good()) {
                        ok = false;
                        err = "Capture stream file is not writable";
                    } else if (config_.format == EVioCaptureFormat::RawFramed) {
                        stream_file_.write(reinterpret_cast<const char*>(raw_hdr_bytes),
                                           static_cast<std::streamsize>(kRawFramedHeaderBytes));
                        stream_file_.write(reinterpret_cast<const char*>(job.rgba8.data()),
                                           static_cast<std::streamsize>(job.rgba8.size()));
                        if (!stream_file_.good()) {
                            ok = false;
                            err = "Failed writing raw_framed frame to stream: " + job.output_path;
                        } else {
                            bytes_written = kRawFramedHeaderBytes + static_cast<uint64_t>(job.rgba8.size());
                        }
                    } else {
                        // RawRgba8 continuous stream
                        stream_file_.write(reinterpret_cast<const char*>(job.rgba8.data()),
                                           static_cast<std::streamsize>(job.rgba8.size()));
                        if (!stream_file_.good()) {
                            ok = false;
                            err = "Failed writing raw_rgba8 frame to stream: " + job.output_path;
                        } else {
                            bytes_written = static_cast<uint64_t>(job.rgba8.size());
                        }
                    }
                }
                write_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
                lk.lock();
                ++next_stream_write_seq_;
                lk.unlock();
                cv_stream_order_.notify_all();
            }
        } else {
            const double tw0 = FPlatformTime::Seconds();
            if (config_.write_delay_ms > 0.0) {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_cancel_.wait_for(lk,
                                    std::chrono::duration<double, std::milli>(config_.write_delay_ms),
                                    [&]() { return cancel_requested_; });
                if (cancel_requested_) was_cancelled = true;
            } else {
                std::lock_guard<std::mutex> lk(mtx_);
                if (cancel_requested_) was_cancelled = true;
            }
            if (!was_cancelled && ok) {
                if (config_.format == EVioCaptureFormat::Png) {
                    if (WriteBytesToFile(job.output_path, encoded_png.data(), encoded_png.size(), &err)) {
                        bytes_written = static_cast<uint64_t>(encoded_png.size());
                    } else {
                        ok = false;
                    }
                } else {
                    // Per-frame raw_rgba8 file
                    if (WriteBytesToFile(job.output_path, job.rgba8.data(), job.rgba8.size(), &err)) {
                        bytes_written = static_cast<uint64_t>(job.rgba8.size());
                    } else {
                        ok = false;
                    }
                }
            }
            write_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
        }

        // Release large pixel buffers immediately before notifying cv_not_full_
        job.rgba8.clear();
        job.rgba8.shrink_to_fit();
        encoded_png.clear();
        encoded_png.shrink_to_fit();

        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (job.seq_index < frames_.size()) {
                auto& fr = frames_[job.seq_index];
                fr.width = job.width;
                fr.height = job.height;
                fr.wait_ms = job.wait_ms;
                fr.readback_ms = job.readback_ms;
                fr.encode_ms = encode_ms;
                fr.write_ms = write_ms;
                fr.total_ms = fr.submit_ms + fr.wait_ms + fr.readback_ms + fr.encode_ms + fr.write_ms;
                fr.bytes_written = bytes_written;
                if (job.rt_metadata.valid) {
                    fr.rt_metadata = job.rt_metadata;
                }
                if (was_cancelled) {
                    fr.status = EVioCaptureFrameStatus::Cancelled;
                    fr.error = "cancelled";
                } else if (ok) {
                    fr.status = EVioCaptureFrameStatus::Completed;
                    fr.error.clear();
                } else {
                    fr.status = EVioCaptureFrameStatus::Failed;
                    fr.error = err.empty() ? "Capture write failed" : err;
                }
            }
            if (encode_in_flight_ > 0u) --encode_in_flight_;
        }
        cv_not_full_.notify_all();
    }
}

bool FVioCaptureSequenceManager::JoinWorkersAndCloseStream() {
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    bool flush_ok = true;
    if (stream_file_.is_open()) {
        stream_file_.flush();
        flush_ok = stream_file_.good();
        stream_file_.close();
    }
    return flush_ok;
}

bool FVioCaptureSequenceManager::PollStatus(FVioCaptureSequenceSummary& out_summary) {
    if (active_) {
        DrainReadyGpuSlotsNonBlocking();
    }
    BuildSummary(out_summary);
    return active_ || finished_;
}

bool FVioCaptureSequenceManager::Finish(FVioCaptureSequenceSummary& out_summary) {
    if (!active_) {
        BuildSummary(out_summary);
        return false;
    }

    // 1. Drain all remaining GPU staging captures in exact FIFO order into the bounded encode queue
    double drain_wait = 0.0;
    bool drain_bp = false;
    while (!gpu_in_flight_.empty()) {
        ResolveAndEnqueueOldestGpuSlot(true, drain_wait, drain_bp);
    }

    // 2. Signal workers that no more frames will arrive and wait for clean completion
    {
        std::lock_guard<std::mutex> lk(mtx_);
        finish_requested_ = true;
    }
    cv_not_empty_.notify_all();
    const bool stream_flush_ok = JoinWorkersAndCloseStream();
    if (!stream_flush_ok) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
            if (it->status == EVioCaptureFrameStatus::Completed) {
                it->status = EVioCaptureFrameStatus::Failed;
                it->error = "Failed flushing capture stream file: " + config_.stream_path;
                break;
            }
        }
    }

    // Release GPU staging ring allocations so VRAM returns cleanly to baseline after Finish()
    if (device_) {
        device_->DiscardAllAsyncFrameCaptures();
    }

    rt_policy_pin_.Restore();

    end_time_s_ = FPlatformTime::Seconds();
    active_ = false;
    finished_ = true;

    BuildSummary(out_summary);
    return true;
}

bool FVioCaptureSequenceManager::Cancel(FVioCaptureSequenceSummary& out_summary) {
    if (!active_) {
        BuildSummary(out_summary);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        cancel_requested_ = true;
        cancelled_ = true;
        while (!encode_queue_.empty()) {
            const uint32_t idx = encode_queue_.front().seq_index;
            encode_queue_.pop_front();
            if (idx < frames_.size() && frames_[idx].status == EVioCaptureFrameStatus::Pending) {
                frames_[idx].status = EVioCaptureFrameStatus::Cancelled;
                frames_[idx].error = "cancelled";
            }
            if (encode_in_flight_ > 0u) --encode_in_flight_;
        }
    }
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
    cv_stream_order_.notify_all();
    cv_cancel_.notify_all();

    JoinWorkersAndCloseStream();

    // Discard all remaining GPU staging slots and release staging ring buffers cleanly on the render thread
    while (!gpu_in_flight_.empty()) {
        const PendingGpuSlot slot = gpu_in_flight_.front();
        gpu_in_flight_.pop_front();
        if (device_) {
            device_->DiscardAsyncFrameCapture(slot.handle);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        if (slot.seq_index < frames_.size() && frames_[slot.seq_index].status == EVioCaptureFrameStatus::Pending) {
            frames_[slot.seq_index].status = EVioCaptureFrameStatus::Cancelled;
            frames_[slot.seq_index].error = "cancelled";
        }
    }
    if (device_) {
        device_->DiscardAllAsyncFrameCaptures();
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto& fr : frames_) {
            if (fr.status == EVioCaptureFrameStatus::Pending) {
                fr.status = EVioCaptureFrameStatus::Cancelled;
                fr.error = "cancelled";
            }
        }
        encode_in_flight_ = 0u;
    }

    rt_policy_pin_.Restore();

    end_time_s_ = FPlatformTime::Seconds();
    active_ = false;
    finished_ = true;

    BuildSummary(out_summary);
    return true;
}

void FVioCaptureSequenceManager::Cancel() {
    if (!active_) return;
    FVioCaptureSequenceSummary ignored{};
    Cancel(ignored);
}

void FVioCaptureSequenceManager::BuildSummary(FVioCaptureSequenceSummary& out) const {
    out = FVioCaptureSequenceSummary{};
    std::lock_guard<std::mutex> lk(mtx_);

    out.active = active_;
    out.finished = finished_;
    out.cancelled = cancelled_;
    out.sequence_id = sequence_id_;
    out.format = config_.format;
    out.output_dir = config_.output_dir;
    out.stream_path = config_.stream_path;
    out.compression_level = config_.compression_level;
    out.max_staging_buffers = config_.max_staging_buffers;
    out.max_encode_queue = config_.max_encode_queue;
    out.worker_threads = config_.worker_threads;

    out.submitted_frames = static_cast<uint32_t>(frames_.size());
    out.staging_in_flight = static_cast<uint32_t>(gpu_in_flight_.size());
    out.encode_queue_depth = encode_in_flight_;
    out.peak_staging_in_flight = peak_staging_in_flight_;
    out.peak_encode_queue_depth = peak_encode_queue_depth_;
    out.backpressure_waits = backpressure_waits_;
    out.frames = frames_;

    std::vector<double> submit_v, wait_v, readback_v, encode_v, write_v, total_v;
    submit_v.reserve(frames_.size());
    wait_v.reserve(frames_.size());
    readback_v.reserve(frames_.size());
    encode_v.reserve(frames_.size());
    write_v.reserve(frames_.size());
    total_v.reserve(frames_.size());

    double total_submit_ms = 0.0;
    bool has_prev_rt_tier = false;
    std::string prev_rt_tier;
    bool any_cap_fallback = start_rt_metadata_.valid && start_rt_metadata_.capability_fallback;
    for (const auto& f : frames_) {
        submit_v.push_back(f.submit_ms);
        total_submit_ms += f.submit_ms;
        if (f.rt_metadata.valid) {
            if (has_prev_rt_tier && f.rt_metadata.effective_tier != prev_rt_tier) {
                ++out.rt_tier_transitions;
            }
            prev_rt_tier = f.rt_metadata.effective_tier;
            has_prev_rt_tier = true;
            if (f.rt_metadata.capability_fallback) {
                any_cap_fallback = true;
            }
            out.last_rt_metadata = f.rt_metadata;
        }
        if (f.status == EVioCaptureFrameStatus::Completed) {
            ++out.completed_frames;
            out.total_bytes_written += f.bytes_written;
            wait_v.push_back(f.wait_ms);
            readback_v.push_back(f.readback_ms);
            encode_v.push_back(f.encode_ms);
            write_v.push_back(f.write_ms);
            total_v.push_back(f.total_ms);
        } else if (f.status == EVioCaptureFrameStatus::Failed) {
            ++out.failed_frames;
            out.missing_frame_indices.push_back(f.seq_index);
            out.failures.push_back(FVioCaptureFailure{f.seq_index, f.frame_id, f.tick_id, f.output_path, f.error});
        } else if (f.status == EVioCaptureFrameStatus::Cancelled) {
            ++out.cancelled_frames;
            out.missing_frame_indices.push_back(f.seq_index);
        } else {
            // Pending while sequence is still active
            if (!active_) {
                out.missing_frame_indices.push_back(f.seq_index);
            }
        }
    }

    if (has_first_capture_) {
        const double now_s = active_ ? FPlatformTime::Seconds() : end_time_s_;
        out.wall_elapsed_ms = std::max(0.0, (now_s - first_capture_start_s_) * 1000.0);
    }
    if (total_submit_ms > 1e-6 && out.submitted_frames > 0u) {
        out.render_fps = 1000.0 * static_cast<double>(out.submitted_frames) / total_submit_ms;
    }
    if (out.wall_elapsed_ms > 1e-6 && out.completed_frames > 0u) {
        out.end_to_end_fps = 1000.0 * static_cast<double>(out.completed_frames) / out.wall_elapsed_ms;
    }

    out.submit_ms = ComputeCaptureTimingStats(submit_v);
    out.wait_ms = ComputeCaptureTimingStats(wait_v);
    out.readback_ms = ComputeCaptureTimingStats(readback_v);
    out.encode_ms = ComputeCaptureTimingStats(encode_v);
    out.write_ms = ComputeCaptureTimingStats(write_v);
    out.total_ms = ComputeCaptureTimingStats(total_v);

    out.pinned_rt_tier = CaptureRtPinModeName(rt_policy_pin_.Mode());
    out.capability_fallback = any_cap_fallback;
    out.rt_policy_restored = rt_policy_pin_.WasRestored();

    out.ok = (!out.cancelled && out.failed_frames == 0u && out.missing_frame_indices.empty());
}

} // namespace ooo
