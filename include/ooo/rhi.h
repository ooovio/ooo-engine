#pragma once

#include "ooo/uuid7.h"
#include "ooo/texture_decode.h"
#include "ue/CoreMinimal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ooo {

class FVioGlobalSDF;
class FVioSparseSdfBrickGrid;
class FVioRadianceCache;
struct FVioSHIrradiance;
struct FVioMeshletMesh;

// Compact cache-line GPU POD layouts — bit-identical across Metal 3 (.metal), DirectX 12 (.hlsl), CUDA (.cu), and C++ host!

inline int16_t PackSNorm16(float v) {
    float c = std::clamp(v, -1.f, 1.f);
    return static_cast<int16_t>(std::lrint(c * 32767.f));
}

inline float UnpackSNorm16(int16_t v) {
    return std::max(-1.f, static_cast<float>(v) * (1.f / 32767.f));
}

inline uint8_t PackUNorm8(float v) {
    float c = std::clamp(v, 0.f, 1.f);
    return static_cast<uint8_t>(std::lrint(c * 255.f));
}

// Zero-byte per-vertex tangent packing into GpuVertex::normal[3] (15-bit angle in N's tangent plane + 1-bit sign).
// 0 means no explicit vertex tangent (shaders fall back to screen-space cotangent TBN).
inline int16_t PackTangentAngleSNorm16(float nx, float ny, float nz,
                                       float tx, float ty, float tz,
                                       float bitangent_sign = 1.0f) {
    float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen < 1e-6f) return 0;
    nx /= nlen; ny /= nlen; nz /= nlen;

    // Orthogonalize tangent against N
    float ndt = nx * tx + ny * ty + nz * tz;
    tx -= nx * ndt; ty -= ny * ndt; tz -= nz * ndt;
    float tlen = std::sqrt(tx * tx + ty * ty + tz * tz);
    if (tlen < 1e-6f) return 0;
    tx /= tlen; ty /= tlen; tz /= tlen;

    // Canonical orthonormal basis (T0, B0) around N (bit-identical to MSL/HLSL/CUDA!)
    float ux = (std::fabs(nz) < 0.999f) ? 0.0f : 1.0f;
    float uy = 0.0f;
    float uz = (std::fabs(nz) < 0.999f) ? 1.0f : 0.0f;
    float t0x = uy * nz - uz * ny;
    float t0y = uz * nx - ux * nz;
    float t0z = ux * ny - uy * nx;
    float t0len = std::sqrt(t0x * t0x + t0y * t0y + t0z * t0z);
    if (t0len < 1e-6f) return 0;
    t0x /= t0len; t0y /= t0len; t0z /= t0len;
    float b0x = ny * t0z - nz * t0y;
    float b0y = nz * t0x - nx * t0z;
    float b0z = nx * t0y - ny * t0x;

    float ca = tx * t0x + ty * t0y + tz * t0z;
    float sa = tx * b0x + ty * b0y + tz * b0z;
    float ang = std::atan2(sa, ca); // [-pi, pi]
    float norm01 = ang * (1.0f / 6.28318530718f) + 0.5f;
    int q = std::clamp(1 + static_cast<int>(std::lrint(norm01 * 32765.0f)), 1, 32766);
    uint16_t code = static_cast<uint16_t>((static_cast<uint32_t>(q) << 1u) | (bitangent_sign < 0.0f ? 1u : 0u));
    return static_cast<int16_t>(code);
}

inline bool UnpackTangentAngleSNorm16(float nx, float ny, float nz, int16_t packed_t,
                                      float& out_tx, float& out_ty, float& out_tz, float& out_sign) {
    uint16_t code = static_cast<uint16_t>(packed_t);
    if (code == 0u) {
        out_tx = out_ty = out_tz = out_sign = 0.0f;
        return false;
    }
    float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen < 1e-6f) { out_tx = 1.f; out_ty = 0.f; out_tz = 0.f; out_sign = 1.f; return false; }
    nx /= nlen; ny /= nlen; nz /= nlen;

    float ux = (std::fabs(nz) < 0.999f) ? 0.0f : 1.0f;
    float uy = 0.0f;
    float uz = (std::fabs(nz) < 0.999f) ? 1.0f : 0.0f;
    float t0x = uy * nz - uz * ny;
    float t0y = uz * nx - ux * nz;
    float t0z = ux * ny - uy * nx;
    float t0len = std::sqrt(t0x * t0x + t0y * t0y + t0z * t0z);
    if (t0len < 1e-6f) { out_tx = 1.f; out_ty = 0.f; out_tz = 0.f; out_sign = 1.f; return false; }
    t0x /= t0len; t0y /= t0len; t0z /= t0len;
    float b0x = ny * t0z - nz * t0y;
    float b0y = nz * t0x - nx * t0z;
    float b0z = nx * t0y - ny * t0x;

    out_sign = (code & 1u) ? -1.0f : 1.0f;
    uint32_t q = static_cast<uint32_t>(code >> 1u);
    float ang = (static_cast<float>(q - 1u) * (1.0f / 32765.0f) - 0.5f) * 6.28318530718f;
    float c = std::cos(ang);
    float s = std::sin(ang);
    out_tx = t0x * c + b0x * s;
    out_ty = t0y * c + b0y * s;
    out_tz = t0z * c + b0z * s;
    return true;
}

// 32-byte compact vertex (33% smaller than 48B float vertex -> higher GPU cache hit rate & lower VRAM!)
struct alignas(16) GpuVertex {
    float    pos[3];    // 0..11  (12B)
    float    u;         // 12..15 (4B)
    int16_t  normal[4]; // 16..23 (8B, SNORM16 xyz + pad)
    float    v;         // 24..27 (4B)
    uint8_t  color[4];  // 28..31 (4B, UNORM8 RGBA)
};
static_assert(sizeof(GpuVertex) == 32, "GpuVertex must be 32 bytes");

// 64-byte exact single cache-line skinning vertex (43% smaller than 112B!)
struct alignas(16) GpuSkinVertex {
    float    pos[3];           // 0..11  (12B)
    uint32_t source_vertex_id; // 12..15 (4B)
    int16_t  normal[4];        // 16..23 (8B, SNORM16 xyz + pad)
    float    u;                // 24..27 (4B)
    float    v;                // 28..31 (4B)
    uint8_t  color[4];         // 32..35 (4B, UNORM8 RGBA)
    uint32_t pad;              // 36..39 (4B)
    uint16_t bone_indices[8];  // 40..55 (16B)
    uint8_t  bone_weights[8];  // 56..63 (8B, UNORM8 weights)
};
static_assert(sizeof(GpuSkinVertex) == 64, "GpuSkinVertex must be 64 bytes");

struct alignas(16) GpuMorphDelta {
    float    pos_delta[3];
    uint32_t source_vertex_id;
    float    norm_delta[3];
    float    weight;
};
static_assert(sizeof(GpuMorphDelta) == 32, "GpuMorphDelta must be 32 bytes");

struct alignas(16) GpuMat4 {
    float m[16]; // column-major 4x4 matrix
};

struct alignas(16) GpuPointLight {
    float pos_radius[4];   // xyz = world pos (cm), w = attenuation radius
    float color_inten[4];  // rgb = color, w = intensity
};

struct alignas(16) GpuSpotLight {
    float pos_radius[4];    // xyz = world pos (cm), w = attenuation radius
    float dir_cos_outer[4]; // xyz = unit light direction, w = cos(outer_angle)
    float color_inten[4];   // rgb = color, w = intensity
    float cos_inner_pad[4]; // x = cos(inner_angle), y = shadow_slot (-1 or 0..3), zw = pad
};

struct alignas(16) GpuRectLight {
    float pos_radius[4];    // xyz = world pos (cm), w = attenuation radius
    float right_width[4];   // xyz = unit right axis, w = half width (cm)
    float up_height[4];     // xyz = unit up axis, w = half height (cm)
    float color_inten[4];   // rgb = color, w = intensity
};

struct alignas(16) GpuFrameConstants {
    GpuMat4       view_proj;
    GpuMat4       inv_view_proj;
    GpuMat4       prev_view_proj;
    GpuMat4       cascade_view_proj[3]; // 3-Cascade Directional CSM (near 30m, mid 120m, far 450m)
    float         cascade_splits[4];    // x=near_cm, y=mid_cm, z=far_cm, w=spot_light_count
    float         camera_pos[4];        // xyz = world pos (cm), w = time_seconds
    float         sun_dir[4];           // xyz = unit direction toward sun, w = sun intensity
    float         sun_color[4];         // rgb = sun color, w = sky intensity
    float         sky_color[4];         // rgb = sky light color, w = exposure_bias
    float         post_params[4];       // x = vignette, y = bloom, z = near_clip, w = point_light_count
    float         scene_tint[4];        // rgb = scene color tint, w = 1.0
    float         shadow_params[4];     // x = enabled(0/1), y = bias, z = inv_shadow_res, w = shadow_radius_cm
    float         jitter_params[4];     // x = jitter_x_ndc, y = jitter_y_ndc, z = taa_blend, w = aaa_flags_bitmask
    GpuPointLight point_lights[16];
    GpuSpotLight  spot_lights[8];
    GpuRectLight  rect_lights[4];
    GpuMat4       spot_shadow_vp[4];    // 4-slot 512x512 local spot light shadow projections
    float         fog_params[4];        // x = density (0=default), y = height_falloff, z = max_opacity, w = start_dist_cm
    float         fog_color[4];         // rgb = inscattering color, w = rect_light_count
    float         pp_dof_mb[4];         // x = focal_dist_cm, y = focal_region_cm, z = dof_strength, w = motion_blur
    float         pp_grade[4];          // x = chrom_aberration, y = saturation (1=neutral), z = contrast (1=neutral), w = film_grain
    float         pp_fade_sss[4];       // x = fade_alpha, y = sss_strength, z = gi_probe_intensity, w = spot_shadow_count
    float         pp_fade_color[4];     // rgb = camera fade color, w = reflection_brightness
    float         reflection_probe[4];  // rgb = local reflection capture tint, w = reflection_weight
    float         gi_sh[4][4];          // L1 world-space SH irradiance bounce (DC, X, Y, Z)
    // Issue #106: Camera-relative translated world projection + prior-eye history (exact 256B D3D12 CB multiple)
    float         prev_camera_pos[4];   // xyz = prior camera eye (cm), w = mode (0=unset, 1=prev_eye_set, 2=authoritative)
    float         proj_depth_params[4]; // x = curr_sz, y = curr_near_eq, z = prev_sz, w = prev_near_eq (0 = use eye_clip)
    float         curr_eye_clip[4];     // exact view_proj * float4(camera_pos.xyz, 1.0)
    float         prev_eye_clip[4];     // exact prev_view_proj * float4(prev_camera_pos.xyz, 1.0)
};
static_assert(sizeof(GpuFrameConstants) == 2304, "GpuFrameConstants layout must match Metal and HLSL shaders");

// Issue #106: Double-precision camera-relative projection parameter derivation.
// Keeps small rotated local offsets separate from large absolute coordinates and derives either
// exact perspective eye-depth clip Z = (clip.w - near_eq) * sz (covering standard forward-Z,
// custom near/far, asymmetric/off-center frustums, and finite reverse-Z) or exact eye_clip
// offset (covering orthographic, oblique near-plane, infinite reverse-Z, and arbitrary matrices).
inline void DeriveCameraRelativeProjParams(const GpuMat4& vp,
                                           const double eye[3],
                                           const GpuMat4* exact_proj,
                                           float& out_sz,
                                           float& out_near_eq,
                                           float out_eye_clip[4]) {
    auto M = [&](int r, int c) -> double { return static_cast<double>(vp.m[c * 4 + r]); };
    const double r0[3] = {M(0, 0), M(0, 1), M(0, 2)};
    const double r1[3] = {M(1, 0), M(1, 1), M(1, 2)};
    const double r2[3] = {M(2, 0), M(2, 1), M(2, 2)};
    const double r3[3] = {M(3, 0), M(3, 1), M(3, 2)};

    double ec[4];
    if (exact_proj != nullptr) {
        // V * (eye, 1)^T = (0, 0, 0, 1)^T identically, so VP * (eye, 1)^T = Column 3 of P.
        ec[0] = static_cast<double>(exact_proj->m[12]);
        ec[1] = static_cast<double>(exact_proj->m[13]);
        ec[2] = static_cast<double>(exact_proj->m[14]);
        ec[3] = static_cast<double>(exact_proj->m[15]);
    } else {
        ec[0] = r0[0] * eye[0] + r0[1] * eye[1] + r0[2] * eye[2] + M(0, 3);
        ec[1] = r1[0] * eye[0] + r1[1] * eye[1] + r1[2] * eye[2] + M(1, 3);
        ec[2] = r2[0] * eye[0] + r2[1] * eye[1] + r2[2] * eye[2] + M(2, 3);
        ec[3] = r3[0] * eye[0] + r3[1] * eye[1] + r3[2] * eye[2] + M(3, 3);
    }

    const double r3_len2 = r3[0] * r3[0] + r3[1] * r3[1] + r3[2] * r3[2];
    const double r2_len2 = r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2];
    bool use_eye_depth_z = false;
    double sz = 0.0;
    double near_eq = 0.0;

    if (r3_len2 > 0.25 && r2_len2 > 1e-12) {
        const double cx = r2[1] * r3[2] - r2[2] * r3[1];
        const double cy = r2[2] * r3[0] - r2[0] * r3[2];
        const double cz = r2[0] * r3[1] - r2[1] * r3[0];
        const double cross_len2 = cx * cx + cy * cy + cz * cz;
        if (cross_len2 <= 1e-8 * r2_len2 * r3_len2) {
            const double eye_norm = std::sqrt(eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]);
            const double r0_len = std::sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
            const double r1_len = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
            const double r3_len = std::sqrt(r3_len2);
            const double tol_x = exact_proj ? 1e-6 : std::max(1e-3, 1e-4 * r0_len * eye_norm);
            const double tol_y = exact_proj ? 1e-6 : std::max(1e-3, 1e-4 * r1_len * eye_norm);
            const double tol_w = exact_proj ? 1e-6 : std::max(1e-3, 1e-4 * r3_len * eye_norm);
            if (std::fabs(ec[0]) <= tol_x && std::fabs(ec[1]) <= tol_y && std::fabs(ec[3]) <= tol_w) {
                sz = (r2[0] * r3[0] + r2[1] * r3[1] + r2[2] * r3[2]) / r3_len2;
                const double tz = exact_proj ? static_cast<double>(exact_proj->m[14]) : (M(2, 3) - sz * M(3, 3));
                if (std::fabs(sz) > 1e-6) {
                    near_eq = -tz / sz;
                    use_eye_depth_z = true;
                    ec[0] = 0.0;
                    ec[1] = 0.0;
                    ec[2] = tz;
                    ec[3] = 0.0;
                }
            }
        }
    }

    out_sz = use_eye_depth_z ? static_cast<float>(sz) : 0.0f;
    out_near_eq = use_eye_depth_z ? static_cast<float>(near_eq) : 0.0f;
    out_eye_clip[0] = static_cast<float>(ec[0]);
    out_eye_clip[1] = static_cast<float>(ec[1]);
    out_eye_clip[2] = static_cast<float>(ec[2]);
    out_eye_clip[3] = static_cast<float>(ec[3]);
}

inline void SetFrameCameraRelativeProjection(GpuFrameConstants& frame,
                                             const GpuMat4& curr_proj,
                                             const double curr_eye[3],
                                             const GpuMat4& prev_proj,
                                             const double prev_eye[3]) {
    frame.prev_camera_pos[0] = static_cast<float>(prev_eye[0]);
    frame.prev_camera_pos[1] = static_cast<float>(prev_eye[1]);
    frame.prev_camera_pos[2] = static_cast<float>(prev_eye[2]);
    frame.prev_camera_pos[3] = 2.0f;
    DeriveCameraRelativeProjParams(frame.view_proj, curr_eye, &curr_proj,
                                   frame.proj_depth_params[0], frame.proj_depth_params[1], frame.curr_eye_clip);
    DeriveCameraRelativeProjParams(frame.prev_view_proj, prev_eye, &prev_proj,
                                   frame.proj_depth_params[2], frame.proj_depth_params[3], frame.prev_eye_clip);
}

inline void FinalizeFrameCameraRelativeProjection(GpuFrameConstants& frame) {
    if (frame.prev_camera_pos[3] >= 1.5f) return;
    const double curr_eye[3] = {
        static_cast<double>(frame.camera_pos[0]),
        static_cast<double>(frame.camera_pos[1]),
        static_cast<double>(frame.camera_pos[2])
    };
    DeriveCameraRelativeProjParams(frame.view_proj, curr_eye, nullptr,
                                   frame.proj_depth_params[0], frame.proj_depth_params[1], frame.curr_eye_clip);
    if (frame.prev_camera_pos[3] >= 0.5f) {
        const double prev_eye[3] = {
            static_cast<double>(frame.prev_camera_pos[0]),
            static_cast<double>(frame.prev_camera_pos[1]),
            static_cast<double>(frame.prev_camera_pos[2])
        };
        DeriveCameraRelativeProjParams(frame.prev_view_proj, prev_eye, nullptr,
                                       frame.proj_depth_params[2], frame.proj_depth_params[3], frame.prev_eye_clip);
    } else if (std::memcmp(&frame.prev_view_proj, &frame.view_proj, sizeof(GpuMat4)) == 0) {
        frame.prev_camera_pos[0] = frame.camera_pos[0];
        frame.prev_camera_pos[1] = frame.camera_pos[1];
        frame.prev_camera_pos[2] = frame.camera_pos[2];
        frame.proj_depth_params[2] = frame.proj_depth_params[0];
        frame.proj_depth_params[3] = frame.proj_depth_params[1];
        for (int i = 0; i < 4; ++i) frame.prev_eye_clip[i] = frame.curr_eye_clip[i];
    } else {
        frame.prev_camera_pos[0] = 0.0f;
        frame.prev_camera_pos[1] = 0.0f;
        frame.prev_camera_pos[2] = 0.0f;
        frame.proj_depth_params[2] = 0.0f;
        frame.proj_depth_params[3] = 0.0f;
        for (int i = 0; i < 4; ++i) frame.prev_eye_clip[i] = frame.prev_view_proj.m[12 + i];
    }
    frame.prev_camera_pos[3] = 2.0f;
}

// Diagnostic AAA flag bit (stored in GpuFrameConstants::jitter_params[3]):
// When set, PBR graphics (direct/indirect) and VisBuf resolve output pre-lighting decoded material
// values directly to hdr_color as linear float4(roughness, metallic, mat_ao, 1.0) without lighting.
static constexpr uint32_t kRhiAaaFlagDebugMaterialDecode = 32768u;
static constexpr uint32_t kRhiAaaFlagRtSoftShadows       = 65536u;
static constexpr uint32_t kRhiAaaFlagRtRestirDI          = 131072u;
static constexpr uint32_t kRhiAaaFlagCameraCut           = 262144u; // Bit 18 (exact in float32 jitter_params[3])
static constexpr uint32_t kRhiAaaFlagSpecularAA          = 524288u; // Bit 19 (exact in float32 jitter_params[3])
static constexpr uint32_t kRhiAaaFlagRtDiffuseFillPreserve = 1048576u; // Bit 20 (exact in float32 jitter_params[3])

struct GpuSkyAtmosphereLutSnapshot {
    bool               valid = false;
    uint32_t           trans_w = 0u, trans_h = 0u;
    uint32_t           ms_w = 0u, ms_h = 0u;
    uint32_t           aerial_w = 0u, aerial_h = 0u, aerial_d = 0u;
    std::vector<float> transmittance_rgba;
    std::vector<float> multiscatter_rgba;
    std::vector<float> aerial_rgba;
};

struct alignas(16) GpuDecalUniforms {
    GpuMat4 inv_model;     // world -> decal unit box [-1,1]^3
    float   color_tint[4]; // rgb = tint, a = opacity
    float   params[4];     // x = roughness, y = metallic, z = has_tex (0/1), w = blend_mode
};

struct GpuDecalItem {
    GpuDecalUniforms uniforms{};
    GpuMat4          model{};
    Uuid7            texture_id;
};

enum class EGpuPassTimingSource : uint8_t {
    Unavailable = 0,
    HardwareStageCounters = 1,
    HardwarePassTimestamps = 2,
    CpuDerivedEstimate = 3,
    NoGpuWork = 4
};

inline const char* GpuPassTimingSourceName(EGpuPassTimingSource src) {
    switch (src) {
        case EGpuPassTimingSource::HardwareStageCounters:  return "hardware_stage_counters";
        case EGpuPassTimingSource::HardwarePassTimestamps: return "hardware_pass_timestamps";
        case EGpuPassTimingSource::CpuDerivedEstimate:     return "cpu_derived_estimate";
        case EGpuPassTimingSource::NoGpuWork:              return "no_gpu_work";
        case EGpuPassTimingSource::Unavailable:
        default:                                           return "unavailable";
    }
}

enum class EGpuPassTimingCoverage : uint8_t {
    None = 0,
    Partial = 1,
    Full = 2
};

inline const char* GpuPassTimingCoverageName(EGpuPassTimingCoverage cov) {
    switch (cov) {
        case EGpuPassTimingCoverage::Full:    return "full";
        case EGpuPassTimingCoverage::Partial: return "partial";
        case EGpuPassTimingCoverage::None:
        default:                              return "none";
    }
}

enum class EGpuEncoderKind : uint8_t {
    Render = 0,
    Compute = 1,
    Blit = 2
};

inline const char* GpuEncoderKindName(EGpuEncoderKind kind) {
    switch (kind) {
        case EGpuEncoderKind::Render:  return "render";
        case EGpuEncoderKind::Compute: return "compute";
        case EGpuEncoderKind::Blit:    return "blit";
        default:                       return "unknown";
    }
}

struct GpuClockCalibration {
    std::string method = "none";
    bool        valid = false;
    double      ns_per_gpu_tick = 0.0;
    uint64_t    cpu_start_ns = 0u;
    uint64_t    cpu_end_ns = 0u;
    uint64_t    gpu_start_ticks = 0u;
    uint64_t    gpu_end_ticks = 0u;
};

struct PassEncoderTiming {
    EGpuEncoderKind        kind = EGpuEncoderKind::Render;
    uint32_t               encoder_index = 0u;
    EGpuPassTimingCoverage coverage = EGpuPassTimingCoverage::None;
    uint32_t               missing_samples = 0u;

    bool   has_vertex = false;
    double vertex_start_ms = 0.0;
    double vertex_end_ms = 0.0;
    double vertex_ms = 0.0;

    bool   has_fragment = false;
    double fragment_start_ms = 0.0;
    double fragment_end_ms = 0.0;
    double fragment_ms = 0.0;

    bool   has_stage_gap = false;
    double stage_gap_ms = 0.0;
    double stage_overlap_ms = 0.0;

    bool   has_compute = false;
    double compute_start_ms = 0.0;
    double compute_end_ms = 0.0;
    double compute_ms = 0.0;

    bool   has_span = false;
    double span_start_ms = 0.0;
    double span_end_ms = 0.0;
    double span_ms = 0.0;

    bool   has_active = false;
    double active_ms = 0.0;
};

struct PassTimingEntry {
    std::string name;
    double      cpu_ms = 0.0;
    double      gpu_ms = 0.0; // Measured active GPU ms when has_measured_gpu==true; serialized as JSON null otherwise

    EGpuPassTimingSource   source = EGpuPassTimingSource::Unavailable;
    EGpuPassTimingCoverage coverage = EGpuPassTimingCoverage::None;

    bool   has_measured_gpu = false;
    bool   has_span = false;
    bool   has_stage_breakdown = false;
    bool   has_estimated_gpu = false;

    double gpu_active_ms = 0.0;
    double gpu_span_ms = 0.0;
    double span_start_ms = 0.0;
    double span_end_ms = 0.0;

    bool   has_vertex_ms = false;
    double vertex_ms = 0.0;
    bool   has_fragment_ms = false;
    double fragment_ms = 0.0;
    bool   has_compute_ms = false;
    double compute_ms = 0.0;

    bool   has_stage_gap_ms = false;
    double stage_gap_ms = 0.0;
    double intra_pass_overlap_ms = 0.0;

    bool   has_overlap_metrics = false;
    double overlap_with_other_passes_ms = 0.0;
    double span_overlap_with_other_passes_ms = 0.0;

    double estimated_gpu_ms = 0.0;

    uint32_t encoders_total = 0u;
    uint32_t encoders_sampled = 0u;
    uint32_t encoders_complete = 0u;
    uint32_t render_encoders = 0u;
    uint32_t compute_encoders = 0u;
    uint32_t missing_sample_count = 0u;

    std::vector<PassEncoderTiming> encoders;
};

struct GpuFrameTimingSummary {
    uint64_t               frame_sequence = 0u;
    EGpuPassTimingSource   source = EGpuPassTimingSource::Unavailable;
    EGpuPassTimingCoverage coverage = EGpuPassTimingCoverage::None;
    bool                   explicit_profiling_active = false;
    bool                   stage_boundary_counters_supported = false;
    bool                   stage_boundary_counters_enabled = false;
    bool                   pending_gpu_completion = false;

    bool   has_command_buffer_gpu_ms = false;
    double command_buffer_gpu_ms = 0.0;

    bool   has_timeline_metrics = false;
    double sampled_timeline_span_ms = 0.0;
    double sampled_active_union_ms = 0.0;
    double sum_pass_active_ms = 0.0;
    double sum_pass_span_ms = 0.0;
    double total_inter_pass_overlap_ms = 0.0;
    double total_timeline_gap_ms = 0.0;

    uint32_t encoders_total = 0u;
    uint32_t encoders_sampled = 0u;
    uint32_t encoders_complete = 0u;
    uint32_t missing_sample_count = 0u;

    GpuClockCalibration clock_calibration{};
};

static constexpr uint32_t kInvalidCounterSampleIndex = 0xFFFFFFFFu;
static constexpr uint64_t kGpuCounterErrorValue = ~0ULL;

struct GpuRawEncoderSampleSpec {
    EGpuEncoderKind kind = EGpuEncoderKind::Render;
    uint32_t s0 = kInvalidCounterSampleIndex;
    uint32_t s1 = kInvalidCounterSampleIndex;
    uint32_t s2 = kInvalidCounterSampleIndex;
    uint32_t s3 = kInvalidCounterSampleIndex;
};

struct GpuRawPassTimingSpec {
    std::string name;
    double      cpu_ms = 0.0;
    std::vector<GpuRawEncoderSampleSpec> encoders;
};

struct GpuStageTimingResolveInput {
    uint64_t frame_sequence = 0u;
    bool     stage_counters_supported = false;
    bool     stage_counters_enabled = false;
    bool     explicit_profiling_active = false;
    bool     has_command_buffer_gpu_ms = false;
    double   command_buffer_gpu_ms = 0.0;

    uint64_t cpu_start_ns = 0u;
    uint64_t cpu_end_ns = 0u;
    uint64_t gpu_start_ticks = 0u;
    uint64_t gpu_end_ticks = 0u;

    const uint64_t* raw_timestamps = nullptr;
    uint32_t        raw_timestamp_count = 0u;

    std::vector<GpuRawPassTimingSpec> passes;
};

void ResolveGpuStagePassTimings(const GpuStageTimingResolveInput& in,
                                std::vector<PassTimingEntry>& out_passes,
                                GpuFrameTimingSummary& out_summary);

struct GpuMemoryEntry {
    Uuid7       id;
    std::string category;
    uint64_t    bytes = 0;
};

struct alignas(16) GpuClusteredLight {
    float pos_radius[4];    // xyz = world pos (cm), w = radius (cm)
    float color_inten[4];   // rgb = color, w = intensity
    float dir_cos_outer[4]; // xyz = unit dir (spot), w = cos(outer)
    float type_cos_inner[4];// x = type (0=Point, 1=Spot), y = cos(inner), zw = pad
};
static_assert(sizeof(GpuClusteredLight) == 64, "GpuClusteredLight must be 64 bytes");

struct alignas(16) GpuIndirectDrawRecord {
    GpuMat4  model;
    float    bound_center_radius[4]; // xyz = local center, w = local radius
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    uint32_t base_vertex = 0;
    uint32_t mesh_slot = 0;
};

// 64-byte cache-line aligned GPU compute particle state (bit-identical across Metal 3, DX12 HLSL & CUDA!)
struct alignas(16) GpuParticleState {
    float pos_age[4];    // xyz = world position (cm), w = age (sec)
    float vel_life[4];   // xyz = velocity (cm/s), w = lifetime (sec; <=0 means dead)
    float color[4];      // rgba
    float size_flags[4]; // x = size (cm), y = start_size, z = end_size, w = seed/flags
};
static_assert(sizeof(GpuParticleState) == 64, "GpuParticleState must be 64 bytes");

struct alignas(16) GpuParticleSimParams {
    float    gravity_dt[4];     // xyz = gravity (cm/s^2), w = dt (sec)
    float    drag_curl[4];      // x = drag (1/s), y = curl_strength, z = curl_freq, w = time_s
    float    start_color[4];    // rgba
    float    end_color[4];      // rgba
    uint32_t count = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(GpuParticleSimParams) == 80, "GpuParticleSimParams must be 80 bytes");

struct alignas(16) GpuRtInstanceMeta {
    float albedo_rough[4]   = {0.8f, 0.8f, 0.8f, 0.5f}; // rgb = linear albedo, w = roughness
    float emissive_flags[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // rgb = linear emissive radiance, w = flags
};
static_assert(sizeof(GpuRtInstanceMeta) == 32, "GpuRtInstanceMeta must be 32 bytes");

struct RtInstanceDesc {
    Uuid7    mesh_id;
    GpuMat4  transform;
    uint32_t mask = 0xFF;
    float    albedo[3]     = {0.8f, 0.8f, 0.8f};
    float    roughness     = 0.5f;
    float    emissive[3]   = {0.0f, 0.0f, 0.0f};
    // Optional bindless per-texel RT hit-shading descriptor (nil texture_id gracefully falls back to albedo[])
    Uuid7    texture_id;
    float    tint_color[3] = {1.0f, 1.0f, 1.0f};
    uint32_t first_index   = 0u;
    uint32_t index_count   = 0u;
    bool     tex_is_srgb   = false;
};

struct alignas(16) GpuPointShadowInfo {
    float   pos_radius[4][4];   // xyz = shadowed point light world pos (cm), w = radius (cm)
    float   near_far_cnt[4];    // x = near_cm (10), y = bias, z = active_shadow_count (0..4), w = pad
    int32_t light_to_slot[16];  // maps frame.point_lights[0..15] -> shadow cube slot (-1 or 0..3)
};
static_assert(sizeof(GpuPointShadowInfo) == 144, "GpuPointShadowInfo layout must match shaders");

struct alignas(16) GpuPointShadowFaceMatrices {
    GpuMat4 face_vp[4][6];      // 4 point lights x 6 cube faces (+X,-X,+Y,-Y,+Z,-Z)
};

// Live Material Parameter Collection (MPC) uniform block (64 vec4 slots = 1024 bytes, buffer(10) MSL / register(b4) HLSL)
struct alignas(16) GpuMpcUniforms {
    float slots[64][4] = {};
};
static_assert(sizeof(GpuMpcUniforms) == 1024, "GpuMpcUniforms must stay 1024 bytes");

// Per-draw MaterialInstance parameter override block (31 vec4 slots + slots[31].x active flag = 512 bytes, buffer(11) MSL)
struct alignas(16) GpuCustomMaterialParams {
    float slots[32][4] = {};
};
static_assert(sizeof(GpuCustomMaterialParams) == 512, "GpuCustomMaterialParams must stay 512 bytes");

struct alignas(16) GpuDrawUniforms {
    GpuMat4 model;
    float   base_color[4];       // linear rgb tint multiplier + opacity alpha
    float   material_params[4];  // x = roughness, y = metallic, z = wet, w = has_albedo_tex (0/1)
    float   material_flags[4];   // x = has_normal_tex (0/1), y = has_rough_tex (0/1/2), z = mat_type (0=std,1=water,2=hair,3=foliage), w = vcol_mode
    float   extra_params[4];     // x = opacity_mask_clip (>0 when BLEND_Masked), y = per_instance_random, zw = pad
};
static_assert(sizeof(GpuDrawUniforms) == 128, "GpuDrawUniforms must be 128 bytes");

struct GpuHudQuad {
    float    x, y, w, h;
    float    r, g, b, a;
    float    u0, v0, u1, v1;
    uint32_t is_text;      // 0=solid, 1=SDF text, 2=outlined SDF text, 3=textured UI image
    Uuid7    texture_id{}; // optional GPU texture handle when is_text == 3
};

struct GpuSkinDispatchItem {
    Uuid7                asset_id;
    Uuid7                instance_mesh_id;
    uint32_t             vertex_count = 0;
    const GpuMat4*       bone_matrices = nullptr;
    const GpuMat4*       prev_bone_matrices = nullptr; // optional previous-frame bone palette for per-bone motion vectors
    uint32_t             bone_count = 0;
    const GpuMorphDelta* morph_deltas = nullptr;
    uint32_t             morph_delta_count = 0;
    bool                 reset_motion_history = false;
};

struct RenderDrawItem {
    static constexpr uint32_t kMaxCustomMaterialTextures = 8;

    Uuid7            mesh_id;
    Uuid7            meshlet_id;         // optional meshlet cache override (defaults to mesh_id when nil)
    Uuid7            texture_id;
    Uuid7            normal_texture_id;
    Uuid7            roughness_texture_id;
    Uuid7            custom_shader_id;   // optional live-compiled custom material shader PSO
    Uuid7            custom_texture_ids[kMaxCustomMaterialTextures]{};
    const GpuVertex* vertices = nullptr; // optional fallback if not pre-uploaded via UploadStaticMesh
    uint32_t         vertex_count = 0;
    const uint32_t*  indices = nullptr;
    uint32_t         first_index = 0;    // submesh index offset for multi-material rendering
    uint32_t         index_count = 0;
    GpuDrawUniforms  uniforms{};
    GpuMat4          prev_model{};       // previous-frame model matrix for exact per-object motion vectors
    bool             has_prev_model = false;
    bool             has_skinned_prev_pos = false; // true when per-vertex previous-frame skinned positions exist on GPU
    uint32_t         actor_pick_id = 0;  // 1-based semantic Actor UUID pick ID for R32Uint AI-vision segmentation
    GpuCustomMaterialParams custom_mat_params{};
    bool             has_custom_mat_params = false;
    const GpuMat4*   instance_models = nullptr; // hardware instancing (optional)
    uint32_t         instance_count = 1;
    bool             translucent = false;
    bool             masked = false;
    float            opacity_mask_clip = 0.3333f;
    bool             cast_shadow = true;
    bool             shadow_only = false;
    bool             in_shadow_range = true;
    bool             use_meshlet_shader = false;
    float            camera_dist_sq = 0.f;
    float            bound_origin[3] = {0.f, 0.f, 0.f};
    float            bound_radius = 0.f;
    uint64_t         geometry_revision = 0;
};

struct alignas(16) GpuRvtUniforms {
    float    world_min_inv_size[4] = {-5000.f, -5000.f, 0.0001f, 0.0001f}; // xy = world min, zw = 1 / world span
    uint32_t dims_enabled[4]       = {1u, 1u, 1u, 0u};                     // x=pt_w, y=pt_h, z=phys_tiles_x, w=enabled(0/1)
};
static_assert(sizeof(GpuRvtUniforms) == 32, "GpuRvtUniforms must be 32 bytes");

struct alignas(16) GpuFluidVolumeUniforms {
    float bounds_min[4] = {-160.f, -160.f, 0.f, 0.f};   // xyz = world min, w = enabled (0/1)
    float bounds_max[4] = {160.f, 160.f, 380.f, 2.6f};  // xyz = world max, w = density_scale
    float params[4]     = {6.5f, 4.2f, 1.8f, 32.f};     // x=fire_intensity, y=buoyancy, z=vorticity, w=grid_dim
};
static_assert(sizeof(GpuFluidVolumeUniforms) == 48, "GpuFluidVolumeUniforms must be 48 bytes");

struct alignas(16) GpuCloudUniforms {
    float altitude_coverage[4] = {120000.f, 320000.f, 0.56f, 0.f}; // x=base_alt, y=top_alt, z=coverage, w=enabled
    float scattering_wind[4]   = {0.78f, -0.25f, 0.f, 0.72f};      // x=g_fwd, y=g_back, z=wind_offset, w=shadow_strength
};
static_assert(sizeof(GpuCloudUniforms) == 32, "GpuCloudUniforms must be 32 bytes");

struct alignas(16) GpuOceanComputeParams {
    uint32_t grid_size = 64u;
    float    patch_size_cm = 4000.f;
    float    wind_speed_mps = 14.f;
    float    time_s = 0.f;
    float    wind_dir[2] = {0.85f, 0.52f};
    float    choppiness = 1.15f;
    float    foam_threshold = 0.35f;
};
static_assert(sizeof(GpuOceanComputeParams) == 32, "GpuOceanComputeParams must be 32 bytes");

struct alignas(16) GpuFluidStepParams {
    uint32_t dims[4]       = {32u, 32u, 48u, 12u};          // x=nx, y=ny, z=nz, w=jacobi_iters
    float    sim_params[4] = {0.033f, 4.2f, 1.8f, 0.992f};  // x=dt, y=buoyancy, z=vorticity, w=dissipation
    float    inj_pos_r[4]  = {0.5f, 0.5f, 0.14f, 0.14f};    // xyz=uvw center, w=radius
    float    inj_val[4]    = {1.2f, 2.8f, 0.2f, 2.4f};      // x=density, y=temp, z=vel_x, w=vel_z
};
static_assert(sizeof(GpuFluidStepParams) == 64, "GpuFluidStepParams must be 64 bytes");

struct alignas(16) GpuOceanFftParams {
    uint32_t grid_size = 64u;        // power-of-2 (32, 64, 128)
    float    patch_size_cm = 4000.f;
    float    wind_speed_mps = 16.f;
    float    time_s = 0.f;
    float    wind_dir[2] = {0.85f, 0.52f};
    float    choppiness = 1.25f;
    float    foam_threshold = 0.32f;
};
static_assert(sizeof(GpuOceanFftParams) == 32, "GpuOceanFftParams must be 32 bytes");

// Wave 7 Track 2: GPU-Resident Sparse 3D Brick SDF & World-Space Radiance Cache PODs
struct alignas(16) GpuSparseSdfHeader {
    float    grid_min_voxel[4]  = {0.f, 0.f, 0.f, 25.f}; // xyz = min_bx/by/bz world origin, w = voxel_size_cm
    int32_t  brick_min_cnt[4]   = {0, 0, 0, 0};          // xyz = min_bx, min_by, min_bz, w = active_brick_count
    uint32_t brick_grid_dims[4] = {0u, 0u, 0u, 0u};      // xyz = nx_b, ny_b, nz_b, w = sdf_enabled (0/1)
    float    probe_params[4]    = {50.f, 0.f, 0.f, 0.f}; // x = cell_size_cm, y = probe_count, z = table_mask, w = cache_enabled (0/1)
};
static_assert(sizeof(GpuSparseSdfHeader) == 64, "GpuSparseSdfHeader must be 64 bytes");

struct alignas(16) GpuRadianceProbe {
    float pos_conf[4]    = {0.f, 0.f, 0.f, 0.f}; // xyz = world pos (cm), w = confidence
    float normal_oct[4]  = {0.f, 0.f, 1.f, 0.f}; // xyz = unit surface normal, w = octant
    float sh_l0[4]       = {0.f, 0.f, 0.f, 0.f}; // rgb = L0 ambient irradiance, w = pad
    float sh_l1_dir[4]   = {0.f, 0.f, 0.f, 0.f}; // xyz = directional tint/axis, w = pad
};
static_assert(sizeof(GpuRadianceProbe) == 64, "GpuRadianceProbe must be 64 bytes");

struct alignas(8) GpuProbeHashCell {
    uint32_t start = 0u;
    uint32_t count = 0u;
};
static_assert(sizeof(GpuProbeHashCell) == 8, "GpuProbeHashCell must be 8 bytes");

inline uint32_t HashProbeCell3D(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    const uint32_t h = (static_cast<uint32_t>(cx) * 73856093u) ^
                       (static_cast<uint32_t>(cy) * 19349663u) ^
                       (static_cast<uint32_t>(cz) * 83492791u);
    return h & mask;
}

// Wave 7/8 Track 3: Hardware Visibility Buffer, Tile Classification & Compute Micro-Triangle Rasterizer Stats
struct GpuVisBufStats {
    uint32_t visbuf_passes               = 0;
    uint32_t meshlets_hw                 = 0;
    uint32_t meshlets_sw                 = 0;
    uint32_t sw_tris_rasterized          = 0;
    uint32_t visbuf_pixels_shaded        = 0;
    uint32_t tiles_classified            = 0;
    uint32_t material_buckets_active     = 0;
    uint32_t sw_depth_resolved           = 0;
    uint32_t tasks_culled                = 0;
    uint32_t tasks_capacity              = 0;
    uint32_t tasks_accepted_meshlets     = 0;
    uint32_t tasks_hw_requested          = 0;
    uint32_t tasks_sw_requested          = 0;
    uint32_t tasks_hw_emitted            = 0;
    uint32_t tasks_sw_emitted            = 0;
    uint32_t tasks_dropped_overflow      = 0;
    uint32_t draws_rerouted_overflow     = 0;
    uint32_t meshlets_rerouted_overflow  = 0;
    uint32_t persistent_pool_meshes      = 0;
    uint32_t transient_allocs_last_frame = 0;
    uint32_t binned_tile_count           = 0;
    uint32_t empty_tile_count            = 0;
    uint32_t bindless_texture_count      = 0;
    uint32_t culled_cluster_count        = 0;
    uint32_t lod_selected_cluster_count  = 0;
    uint32_t pool_compactions            = 0;
    bool     sm66_bindless_active        = false;
    bool     gpu_indirect_tasks          = false;
};

struct GpuSceneRingStats {
    uint32_t capacity_instances      = 0;
    uint32_t active_instances        = 0;
    uint32_t last_dirty_ranges       = 0;
    uint32_t last_dirty_instances    = 0;
    uint64_t total_dirty_uploads     = 0;
    uint64_t ring_bytes_uploaded     = 0;
    uint32_t ring_wraps              = 0;
    uint32_t srv_descriptor_index    = 0;
};

class FVioGpuSceneBuffer;

// Wave 7 Track 5: GPU Compute XPBD Cloth & Groom Hair Solver PODs
struct alignas(16) GpuClothParticle {
    float pos_invmass[4]  = {0.f, 0.f, 0.f, 1.f}; // xyz = pos (cm), w = inv_mass (0 = pinned)
    float prev_pos_pad[4] = {0.f, 0.f, 0.f, 0.f}; // xyz = prev_pos (cm), w = damping
};
static_assert(sizeof(GpuClothParticle) == 32, "GpuClothParticle must be 32 bytes");

struct alignas(16) GpuClothConstraint {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    float    rest_len = 0.f;
    float    compliance = 1e-5f;
};
static_assert(sizeof(GpuClothConstraint) == 16, "GpuClothConstraint must be 16 bytes");

struct alignas(16) GpuClothStepParams {
    float    gravity_dt[4] = {0.f, 0.f, -980.f, 1.f / 60.f}; // xyz = gravity, w = dt
    float    wind_turb[4]  = {0.f, 0.f, 0.f, 0.f};           // xyz = wind (cm/s), w = time_s
    float    sphere_col[4] = {0.f, 0.f, 0.f, 0.f};           // xyz = sphere center, w = radius (<=0 disables)
    uint32_t counts[4]     = {0u, 0u, 4u, 1u};               // x = num_particles, y = num_constraints, z = iters, w = flags (bit0=floor z=0)
};
static_assert(sizeof(GpuClothStepParams) == 64, "GpuClothStepParams must be 64 bytes");

struct alignas(16) GpuHairPoint {
    float pos_invmass[4]      = {0.f, 0.f, 0.f, 1.f}; // xyz = pos (cm), w = inv_mass (0 = root pinned)
    float prev_pos_restlen[4] = {0.f, 0.f, 0.f, 2.f}; // xyz = prev_pos (cm), w = rest_segment_len to parent
};
static_assert(sizeof(GpuHairPoint) == 32, "GpuHairPoint must be 32 bytes");

struct alignas(16) GpuHairStepParams {
    float    gravity_dt[4] = {0.f, 0.f, -980.f, 1.f / 60.f}; // xyz = gravity, w = dt
    float    wind_stiff[4] = {0.f, 0.f, 0.f, 0.22f};         // xyz = wind (cm/s), w = rest_stiffness
    float    sphere_col[4] = {0.f, 0.f, 0.f, 0.f};           // xyz = head sphere center, w = radius (<=0 disables)
    uint32_t counts[4]     = {0u, 0u, 4u, 0u};               // x = num_strands, y = pts_per_strand, z = iters, w = time_bits_or_flags
};
static_assert(sizeof(GpuHairStepParams) == 64, "GpuHairStepParams must be 64 bytes");

struct GpuIndirectStats {
    uint32_t direct_submitted = 0;
    uint32_t indirect_submitted = 0;
    uint32_t indirect_visible = 0;
    uint32_t indirect_culled = 0;
    uint32_t indirect_buckets = 0;
    uint32_t persistent_scene_slots = 0;
    uint32_t vsm_draws_submitted = 0;
    uint32_t vsm_draws_culled = 0;
    uint32_t two_phase_retested = 0;
    uint32_t two_phase_rescued = 0;
    uint32_t meshlet_draws_submitted = 0;
    uint32_t meshlet_custom_pso_draws = 0;
    uint32_t meshlet_groups_tested = 0;
    uint32_t meshlet_indirect_dispatches = 0;
    uint32_t meshlet_direct_draws = 0;
    uint32_t meshlet_budget_fallback_draws = 0;
    uint32_t async_compute_dispatches = 0;
    bool     async_compute_active = false;
};

enum class ERayTracingAccelerationTier : uint8_t {
    Unsupported       = 0,
    ShaderEmulated    = 1,
    DedicatedHardware = 2,
    Unknown           = 3
};

enum class ERayTracingQualityTier : uint8_t {
    Off    = 0,
    Low    = 1,
    Medium = 2,
    High   = 3
};

inline const char* RayTracingAccelerationTierName(ERayTracingAccelerationTier tier) {
    switch (tier) {
        case ERayTracingAccelerationTier::Unsupported:       return "unsupported";
        case ERayTracingAccelerationTier::ShaderEmulated:    return "shader_emulated";
        case ERayTracingAccelerationTier::DedicatedHardware: return "dedicated_hardware";
        case ERayTracingAccelerationTier::Unknown:           return "unknown";
    }
    return "unknown";
}

inline const char* RayTracingQualityTierName(ERayTracingQualityTier tier) {
    switch (tier) {
        case ERayTracingQualityTier::Off:    return "off";
        case ERayTracingQualityTier::Low:    return "low";
        case ERayTracingQualityTier::Medium: return "medium";
        case ERayTracingQualityTier::High:   return "high";
    }
    return "off";
}

struct GpuRayTracingCapabilities {
    bool                        api_supported       = false;
    ERayTracingAccelerationTier acceleration_tier   = ERayTracingAccelerationTier::Unsupported;
    std::string                 api_name            = "none";
    std::string                 acceleration_reason = "unsupported";

    bool HasDedicatedAcceleration() const {
        return acceleration_tier == ERayTracingAccelerationTier::DedicatedHardware;
    }
};

struct GpuRtDispatchLimits {
    uint32_t max_reflection_bounces   = 1u; // Explicit specular reflection bounce cap (0..2)
    uint32_t gi_candidates_per_sample = 0u; // Explicit diffuse GI candidate count (0..2), independent of reflection depth
};

struct GpuRtDiagnosticQueryCounts {
    bool     valid                      = false;
    bool     used_multibounce_kernel    = false;
    uint32_t dispatch_width             = 0u;
    uint32_t dispatch_height            = 0u;
    uint32_t active_surface_samples     = 0u;
    uint32_t sky_vis_queries            = 0u;
    uint32_t short_ao_queries           = 0u;
    uint32_t refl_primary_queries       = 0u;
    uint32_t refl_second_bounce_queries = 0u;
    uint32_t gi_candidate_queries       = 0u;
    uint32_t secondary_vis_queries      = 0u;
    uint32_t max_queries_single_sample  = 0u;

    uint64_t TotalQueries() const {
        return static_cast<uint64_t>(sky_vis_queries) +
               static_cast<uint64_t>(short_ao_queries) +
               static_cast<uint64_t>(refl_primary_queries) +
               static_cast<uint64_t>(refl_second_bounce_queries) +
               static_cast<uint64_t>(gi_candidate_queries) +
               static_cast<uint64_t>(secondary_vis_queries);
    }
};

struct GpuRtStats {
    GpuRayTracingCapabilities capabilities{};
    uint32_t               blas_built_total = 0;
    uint32_t               blas_built_this_frame = 0;
    uint32_t               tlas_instances = 0;
    bool                   has_tlas = false;
    bool                   pass_enabled = false;
    bool                   rt_active = false;
    ERayTracingQualityTier quality_tier = ERayTracingQualityTier::Off;
    std::string            selection_reason = "no_frame_rendered_yet";
    uint32_t               resolution_divisor = 0u;
    uint32_t               internal_width = 0u;
    uint32_t               internal_height = 0u;
    uint32_t               display_width = 0u;
    uint32_t               display_height = 0u;
    uint32_t               sky_visibility_rays_per_sample = 0u;
    uint32_t               short_ao_rays_per_sample = 0u;
    uint32_t               shadow_rays_per_pixel = 0u;
    uint32_t               reflection_rays_per_pixel = 0u;
    uint32_t               max_reflection_bounces = 0u;
    uint32_t               gi_candidates_per_pixel = 0u;
    uint32_t               secondary_visibility_rays_per_sample = 0u;
    uint32_t               max_rays_per_internal_sample = 0u;
    uint32_t               max_rays_per_pixel = 0u;
    double                 max_rays_per_display_pixel_avg = 0.0;
    uint32_t               max_bounces = 0u;
    bool                   multibounce_enabled = false;
    bool                   restir_enabled = false;
    bool                   denoise_enabled = false;
    double                 measured_gpu_ms = 0.0;
    uint64_t               quality_transition_count = 0u;
    uint64_t               auto_transition_count = 0u;
    uint64_t               grid_resize_count = 0u;
    std::string            last_transition_reason = "initial";
    double                 rejected_higher_tier_cost_ms = 0.0;
};

struct GpuVtFeedbackEntry {
    uint32_t mip = 0;
    uint32_t tile_x = 0;
    uint32_t tile_y = 0;
    uint32_t count = 0;
};

struct GpuRvtStats {
    uint32_t gpu_feedback_entries = 0;
    uint32_t tiles_requested = 0;
    uint32_t tiles_baked = 0;
    uint32_t tiles_resident = 0;
    uint32_t tiles_evicted = 0;
};

inline bool IsSphereInsideFrustumPlanes(const float planes[6][4], const float origin[3], float radius) {
    if (radius <= 0.0f) return true;
    for (int p = 0; p < 6; ++p) {
        const float d = planes[p][0] * origin[0] + planes[p][1] * origin[1] + planes[p][2] * origin[2] + planes[p][3];
        if (d < -radius) return false;
    }
    return true;
}

struct HiZPyramidCpu {
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::vector<uint32_t> mip_w;
    std::vector<uint32_t> mip_h;
    std::vector<std::vector<float>> mips;

    void BuildFromDepthMip0(uint32_t w, uint32_t h, const std::vector<float>& mip0, uint32_t max_mips = 0u);
};

bool TestProjectedRectHiZOccludedCpu(const HiZPyramidCpu& pyr,
                                     float px_min_x, float px_min_y,
                                     float px_max_x, float px_max_y,
                                     float min_ndc_z,
                                     float depth_bias = 0.0025f,
                                     uint32_t* out_mip = nullptr,
                                     uint32_t* out_cells_read = nullptr);

enum class RHIBackendType : uint8_t {
    Metal3    = 0,
    CUDA      = 1,
    DirectX12 = 2,
    Vulkan    = 3
};

enum class RHIBackendPreference : uint8_t {
    Auto      = 0,
    Metal3    = 1,
    DirectX12 = 2,
    CUDA      = 3,
    Vulkan    = 4
};

struct GpuRayTracingProbeInput {
    RHIBackendType backend              = RHIBackendType::Metal3;
    std::string    device_name;
    bool           available            = false;
    bool           is_paravirtual       = false;
    bool           api_supported        = false;
    bool           supports_apple9_plus = false;
    bool           is_apple_gpu         = false;
    uint32_t       dxr_tier             = 0u; // 0=none, 10=DXR 1.0, 11=DXR 1.1
    uint32_t       vendor_id            = 0u; // PCI vendor ID (0x10DE=NVIDIA, 0x1002=AMD, 0x8086=Intel)
    bool           is_software_adapter  = false;
};

struct GpuRtBudgetInput {
    GpuRayTracingCapabilities caps{};
    int      rt_cvar_mode         = 1;     // r.RayTracing: 0=off, 1=auto, >=2=force on
    int      quality_override     = -1;    // r.RayTracing.Quality: -1=auto, 0=off, 1=low, 2=medium, 3=high
    bool     allow_multibounce    = true;
    bool     allow_restir         = true;
    bool     allow_denoise        = true;
    uint32_t render_width         = 1280u;
    uint32_t render_height        = 720u;
    double   measured_gpu_ms      = 0.0;
    double   target_frame_ms      = 16.6;
};

struct GpuRtBudget {
    ERayTracingQualityTier tier                                 = ERayTracingQualityTier::Off;
    uint32_t               resolution_divisor                   = 2u;
    uint32_t               internal_width                       = 0u;
    uint32_t               internal_height                      = 0u;
    uint32_t               sky_visibility_rays_per_sample       = 0u;
    uint32_t               short_ao_rays_per_sample             = 0u;
    uint32_t               shadow_rays_per_px                   = 0u;
    uint32_t               refl_rays_per_px                     = 0u;
    uint32_t               max_reflection_bounces               = 0u;
    uint32_t               gi_candidates_per_px                 = 0u;
    uint32_t               secondary_visibility_rays_per_sample = 0u;
    uint32_t               max_rays_per_internal_sample         = 0u;
    uint32_t               max_rays_per_pixel                   = 0u;
    double                 max_rays_per_display_pixel_avg       = 0.0;
    uint32_t               max_bounces                          = 0u;
    bool                   multibounce_enabled                  = false;
    bool                   restir_enabled                       = false;
    bool                   denoise_enabled                      = false;
    std::string            selection_reason;
};

struct GpuRtQualityControllerState {
    bool                   initialized = false;
    ERayTracingQualityTier current_tier = ERayTracingQualityTier::Off;
    bool                   current_is_auto = false;
    uint32_t               last_resolution_divisor = 0u;

    uint32_t               over_budget_streak = 0u;
    uint32_t               headroom_streak = 0u;
    uint32_t               settle_frames_remaining = 0u;

    double                 last_auto_switch_time_s = -1e9;
    uint64_t               frames_since_auto_switch = 0u;
    uint64_t               frame_index = 0u;

    bool                   tier_rejected[4] = {false, false, false, false};
    double                 rejected_tier_cost_ms[4] = {0.0, 0.0, 0.0, 0.0};
    double                 rejected_tier_lower_baseline_ms[4] = {0.0, 0.0, 0.0, 0.0};
    bool                   rejected_tier_lower_baseline_captured[4] = {false, false, false, false};
    double                 rejected_tier_time_s[4] = {-1e9, -1e9, -1e9, -1e9};
    uint32_t               lower_settle_frames[4] = {0u, 0u, 0u, 0u};

    double                 last_target_frame_ms = 16.6;
    uint32_t               last_render_width = 0u;
    uint32_t               last_render_height = 0u;

    uint64_t               total_transitions = 0u;
    uint64_t               auto_transitions = 0u;
    uint64_t               grid_resize_transitions = 0u;
    std::string            last_transition_reason = "initial";
    bool                   tier_changed_this_frame = false;
};

GpuRayTracingCapabilities ClassifyRayTracingCapabilities(const GpuRayTracingProbeInput& in);
GpuRtBudget SelectRayTracingBudget(const GpuRtBudgetInput& in);
GpuRtBudget SelectRayTracingBudgetAdaptive(const GpuRtBudgetInput& in,
                                           double now_s,
                                           GpuRtQualityControllerState& state);

// Issue #153: Disjoint 256-byte-aligned scratch layout planner for batched BLAS refits
struct GpuBlasRefitScratchAssignment {
    size_t op_index     = 0u;
    size_t batch_index  = 0u;
    size_t offset       = 0u;
    size_t aligned_size = 0u;
};

struct GpuBlasRefitScratchPlan {
    std::vector<GpuBlasRefitScratchAssignment> assignments;
    std::vector<size_t>                        batch_totals;
    size_t                                     max_batch_bytes = 0u;
    size_t                                     overlap_count   = 0u;
};

inline bool PlanBlasRefitScratchBatches(const std::vector<size_t>& scratch_sizes,
                                        size_t max_buffer_length,
                                        GpuBlasRefitScratchPlan& out_plan,
                                        size_t alignment = 256u) {
    out_plan = {};
    if (scratch_sizes.empty()) return true;
    const size_t align = std::max<size_t>(alignment, 1u);
    if ((align & (align - 1u)) != 0u) return false;
    if (max_buffer_length < align) return false;

    auto align_up = [align](size_t raw, size_t& out) -> bool {
        const size_t clamped = std::max<size_t>(raw, align);
        if (clamped > (std::numeric_limits<size_t>::max() - (align - 1u))) return false;
        out = (clamped + (align - 1u)) & ~(align - 1u);
        return true;
    };

    out_plan.assignments.reserve(scratch_sizes.size());
    size_t cur_batch = 0u;
    size_t cur_total = 0u;
    for (size_t i = 0u; i < scratch_sizes.size(); ++i) {
        size_t amount = 0u;
        if (!align_up(scratch_sizes[i], amount) || amount > max_buffer_length) {
            out_plan = {};
            return false;
        }
        if (cur_total > 0u && amount > (max_buffer_length - cur_total)) {
            out_plan.batch_totals.push_back(cur_total);
            out_plan.max_batch_bytes = std::max(out_plan.max_batch_bytes, cur_total);
            ++cur_batch;
            cur_total = 0u;
        }
        GpuBlasRefitScratchAssignment a{};
        a.op_index     = i;
        a.batch_index  = cur_batch;
        a.offset       = cur_total;
        a.aligned_size = amount;
        out_plan.assignments.push_back(a);
        cur_total += amount;
    }
    if (cur_total > 0u) {
        out_plan.batch_totals.push_back(cur_total);
        out_plan.max_batch_bytes = std::max(out_plan.max_batch_bytes, cur_total);
    }

    size_t overlaps = 0u;
    for (size_t i = 0u; i < out_plan.assignments.size(); ++i) {
        const auto& a = out_plan.assignments[i];
        const size_t a_end = a.offset + a.aligned_size;
        for (size_t j = i + 1u; j < out_plan.assignments.size(); ++j) {
            const auto& b = out_plan.assignments[j];
            if (a.batch_index != b.batch_index) continue;
            const size_t b_end = b.offset + b.aligned_size;
            if (a.offset < b_end && b.offset < a_end) ++overlaps;
        }
    }
    out_plan.overlap_count = overlaps;
    return overlaps == 0u;
}

struct GpuBlasRefitStats {
    uint32_t op_count           = 0u;
    uint32_t batch_count        = 0u;
    uint32_t overlap_count      = 0u;
    uint64_t scratch_bytes      = 0u;
    uint64_t completed_cb_count = 0u;
    uint64_t error_cb_count     = 0u;
};

struct GpuDeviceCapabilitySummary {
    std::string                 device_name;
    std::string                 backend_name;
    bool                        available                              = false;
    bool                        is_paravirtual                         = false;
    bool                        supports_metal3                        = false;
    bool                        supports_raytracing_api                = false;
    bool                        supports_dedicated_raytracing_hardware = false;
    ERayTracingAccelerationTier raytracing_acceleration_tier           = ERayTracingAccelerationTier::Unsupported;
    std::string                 raytracing_api_name                    = "none";
    std::string                 raytracing_acceleration_reason         = "unsupported";
    bool                        supports_indirect_draw                 = false;
    bool                        supports_mesh_shaders                  = false;
    bool                        supports_visibility_buffer             = false;
    bool                        supports_temporal_upscaler             = false;
    bool                        supports_binary_archive                = false;
    bool                        supports_async_compute                 = false;
};

// Issue #155: Async GPU staging-ring frame capture readback result
struct GpuAsyncCaptureReadback {
    uint64_t handle = 0u;
    uint64_t frame_id = 0u;
    uint64_t tick_id = 0u;
    int width = 0;
    int height = 0;
    double wait_ms = 0.0;
    double readback_ms = 0.0;
    bool ok = false;
    std::vector<uint8_t> rgba8;
};

class IRHIDevice {
public:
    virtual ~IRHIDevice() = default;

    virtual RHIBackendType BackendType() const = 0;
    virtual std::string DeviceName() const = 0;

    virtual GpuDeviceCapabilitySummary GetCapabilitySummary() const {
        GpuDeviceCapabilitySummary cap{};
        cap.device_name = DeviceName();
        switch (BackendType()) {
            case RHIBackendType::Metal3:    cap.backend_name = "Metal 3"; break;
            case RHIBackendType::CUDA:      cap.backend_name = "CUDA"; break;
            case RHIBackendType::DirectX12: cap.backend_name = "DirectX 12"; break;
            case RHIBackendType::Vulkan:    cap.backend_name = "Vulkan 1.3"; break;
        }
        cap.available = !cap.device_name.empty() && cap.device_name != "Unavailable";
        const GpuRayTracingCapabilities rt_cap = GetRayTracingCapabilities();
        cap.supports_raytracing_api = rt_cap.api_supported;
        cap.supports_dedicated_raytracing_hardware = rt_cap.HasDedicatedAcceleration();
        cap.raytracing_acceleration_tier = rt_cap.acceleration_tier;
        cap.raytracing_api_name = rt_cap.api_name;
        cap.raytracing_acceleration_reason = rt_cap.acceleration_reason;
        cap.supports_indirect_draw = SupportsIndirectDraw();
        cap.supports_mesh_shaders = SupportsMeshShaders();
        cap.supports_visibility_buffer = SupportsVisibilityBuffer();
        cap.supports_temporal_upscaler = SupportsTemporalUpscaler();
        cap.supports_async_compute = SupportsAsyncCompute();
        return cap;
    }

    virtual bool Initialize(int width, int height, bool headless, void* native_layer_or_window) = 0;
    virtual std::string LastInitError() const { return {}; }
    virtual void Resize(int width, int height) = 0;
    virtual void Shutdown() = 0;

    // Upload or update RGBA8 or GPU block-compressed texture keyed by UUIDv7
    virtual bool UploadTextureRGBA8(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8) = 0;
    virtual bool UploadTextureRGBA8Ex(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8, bool is_srgb) {
        (void)is_srgb;
        return UploadTextureRGBA8(texture_id, width, height, rgba8);
    }
    virtual bool UploadTextureCompressed(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                         int width, int height, const std::vector<CompressedMipLevel>& mips) {
        (void)texture_id; (void)fmt; (void)width; (void)height; (void)mips;
        return false;
    }
    virtual bool UploadTextureCompressedEx(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                           int width, int height, const std::vector<CompressedMipLevel>& mips, bool is_srgb) {
        (void)is_srgb;
        return UploadTextureCompressed(texture_id, fmt, width, height, mips);
    }
    virtual void ReleaseTexture(const Uuid7& texture_id) { (void)texture_id; }
    virtual bool TrimTextureTopMips(const Uuid7& texture_id, uint32_t drop_mip_levels,
                                    uint64_t* out_new_gpu_bytes = nullptr) {
        (void)texture_id; (void)drop_mip_levels; (void)out_new_gpu_bytes; return false;
    }
    virtual uint32_t GetTextureResidentMipCount(const Uuid7& texture_id) const {
        (void)texture_id; return 0u;
    }
    virtual bool SupportsAsyncCompute() const { return false; }

    // Persistent GPU-resident mesh & skinned asset upload (zero duplicate CPU buffers!)
    virtual bool HasStaticMesh(const Uuid7& mesh_id, uint64_t revision) const {
        (void)mesh_id; (void)revision; return false;
    }
    virtual bool UploadStaticMesh(const Uuid7& mesh_id, const GpuVertex* vertices, uint32_t vertex_count,
                                  const uint32_t* indices, uint32_t index_count, uint64_t revision) {
        (void)mesh_id; (void)vertices; (void)vertex_count; (void)indices; (void)index_count; (void)revision;
        return false;
    }
    virtual bool HasSkinnedAsset(const Uuid7& asset_id) const { (void)asset_id; return false; }
    virtual bool UploadSkinnedAsset(const Uuid7& asset_id, const GpuSkinVertex* base_verts, uint32_t vertex_count,
                                    const uint32_t* indices, uint32_t index_count) {
        (void)asset_id; (void)base_verts; (void)vertex_count; (void)indices; (void)index_count;
        return false;
    }
    virtual void ReleaseMeshBuffer(const Uuid7& mesh_id) { (void)mesh_id; }

    // Direct GPU compute skeletal skinning + morph blending (with CPU readback, used by unit tests/tools)
    virtual bool ComputeSkinAndMorph(const GpuSkinVertex* in_verts, uint32_t vertex_count,
                                     const GpuMat4* bone_matrices, uint32_t bone_count,
                                     const GpuMorphDelta* morph_deltas, uint32_t morph_delta_count,
                                     GpuVertex* out_verts) = 0;

    // Render complete frame (SkyAtmosphere + Shadow + Opaque PBR + Translucent PBR + 2D HUD)
    virtual bool RenderFrame(const GpuFrameConstants& frame,
                             const std::vector<RenderDrawItem>& draws,
                             const std::vector<GpuHudQuad>& hud_quads,
                             void* drawable_layer) = 0;

    // Zero-copy GPU-resident batched compute skinning + Shadow + PBR + HUD in ONE command buffer!
    virtual bool RenderFrameEx(const GpuFrameConstants& frame,
                               const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                               const std::vector<RenderDrawItem>& draws,
                               const std::vector<GpuHudQuad>& hud_quads,
                               void* drawable_layer) {
        (void)skin_dispatches;
        return RenderFrame(frame, draws, hud_quads, drawable_layer);
    }

    // Full Hybrid AAA Pipeline: Batched Skinning + 3-Cascade CSM + HDR MRT + Deferred Decals + GTAO + VioGI + Dual-Kawase Bloom + VioTAA + Post-TAA HUD
    virtual bool RenderFrameAAA(const GpuFrameConstants& frame,
                                const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                                const std::vector<RenderDrawItem>& draws,
                                const std::vector<GpuDecalItem>& decals,
                                const std::vector<GpuHudQuad>& hud_quads,
                                void* drawable_layer) {
        (void)decals;
        return RenderFrameEx(frame, skin_dispatches, draws, hud_quads, drawable_layer);
    }

    // Live-compile a material graph shader into a backend PSO keyed by material UUIDv7
    virtual bool CompileCustomMaterialShader(const Uuid7& material_id,
                                             const std::string& shader_source,
                                             bool translucent = false) {
        (void)material_id; (void)shader_source; (void)translucent;
        return false;
    }

    // Fast O(1) check whether a custom material shader already has an in-memory PSO or persistent DDC binary
    virtual bool HasCachedCustomMaterialShader(const std::string& shader_source,
                                               bool translucent = false) const {
        (void)shader_source; (void)translucent;
        return false;
    }

    virtual std::vector<PassTimingEntry> LastPassTimings() const { return {}; }
    virtual GpuFrameTimingSummary LastFrameTimingSummary() const { return GpuFrameTimingSummary{}; }
    virtual void SetGpuTimestampCountersEnabled(bool enabled) { (void)enabled; }
    virtual bool AreGpuTimestampCountersEnabled() const { return false; }
    virtual void SetExplicitGpuProfiling(bool enabled) { (void)enabled; }
    virtual bool IsExplicitGpuProfilingEnabled() const { return false; }
    virtual void WaitForGpuPassTimings() {}

    virtual uint64_t AllocatedGpuBytes() const { return 0; }

    // Ray Tracing capabilities (API support vs dedicated intersection hardware vs active pass state)
    virtual GpuRayTracingCapabilities GetRayTracingCapabilities() const { return GpuRayTracingCapabilities{}; }
    bool SupportsRayTracingApi() const { return GetRayTracingCapabilities().api_supported; }
    bool SupportsDedicatedRayTracingHardware() const { return GetRayTracingCapabilities().HasDedicatedAcceleration(); }
    virtual void SetRayTracingResolutionDivisor(uint32_t divisor) { (void)divisor; }
    virtual void SetRayTracingDispatchLimits(const GpuRtDispatchLimits& limits) { (void)limits; }
    virtual void SetRayTracingDiagnosticsEnabled(bool enabled) { (void)enabled; }
    virtual bool IsRayTracingDiagnosticsEnabled() const { return false; }
    virtual GpuRtDiagnosticQueryCounts LastRayTracingDiagnosticQueryCounts() const { return {}; }
    virtual void GetLastRayTracingPassInfo(bool& out_pass_enabled, uint32_t& out_internal_w, uint32_t& out_internal_h) const {
        out_pass_enabled = false;
        out_internal_w = 0u;
        out_internal_h = 0u;
    }
    virtual bool BuildRayTracingBLAS(const Uuid7& mesh_id) { (void)mesh_id; return false; }
    virtual uint32_t BuildRayTracingBLASBatch(const std::vector<Uuid7>& mesh_ids,
                                              double max_ms,
                                              std::vector<Uuid7>* out_built = nullptr) {
        uint32_t built = 0u;
        const double t0 = FPlatformTime::Seconds();
        for (const auto& id : mesh_ids) {
            if (built > 0u && max_ms > 0.0 && ((FPlatformTime::Seconds() - t0) * 1000.0) >= max_ms) break;
            if (BuildRayTracingBLAS(id)) {
                built++;
                if (out_built) out_built->push_back(id);
            }
        }
        return built;
    }
    virtual bool RefitRayTracingBLAS(const Uuid7& mesh_id) { (void)mesh_id; return false; }
    virtual GpuBlasRefitStats LastBlasRefitStats() const { return {}; }
    virtual void SetRayTracingRefitScratchBudgetCap(size_t max_bytes) { (void)max_bytes; }
    virtual bool BuildRayTracingTLAS(const std::vector<RtInstanceDesc>& instances) { (void)instances; return false; }
    virtual bool HasRayTracingTLAS() const { return false; }
    virtual void SetRayTracingSunAngularRadius(float tan_half_angle) { (void)tan_half_angle; }

    // Persistent Disk Shader/PSO Binary Cache, Live Shader Reload & Hardware GPU Timestamps
    virtual void SetShaderCachePath(const std::string& path) { (void)path; }
    virtual bool FlushShaderCache() { return false; }
    virtual bool WasLastShaderCacheHit() const { return false; }
    virtual bool ReloadShaders() { return false; }
    virtual double LastFrameGpuMs() const { return 0.0; }
    virtual uint64_t SubmittedFrameSequence() const { return 0; }
    virtual bool CollectCompletedGpuFrameTimes(uint64_t first_seq_inclusive,
                                               uint64_t last_seq_inclusive,
                                               std::vector<double>& out_gpu_ms) {
        (void)first_seq_inclusive; (void)last_seq_inclusive; (void)out_gpu_ms;
        return false;
    }
    virtual std::vector<GpuMemoryEntry> GetGpuMemoryBreakdown() const { return {}; }

    // 3D Clustered Forward+ Dynamic Lights (up to 1024 lights) & GPU-Driven Indirect Culling
    virtual bool UploadClusteredLights(const std::vector<GpuClusteredLight>& lights) { (void)lights; return false; }
    virtual bool UploadRestirLights(const std::vector<GpuClusteredLight>& lights) { (void)lights; return false; }
    virtual bool SupportsIndirectDraw() const { return false; }
    virtual bool ExecuteIndirectCullAndCount(const GpuFrameConstants& frame,
                                             const std::vector<GpuIndirectDrawRecord>& records,
                                             uint32_t& out_visible_count) {
        (void)frame; (void)records; (void)out_visible_count;
        return false;
    }
    virtual GpuIndirectStats LastGpuDrivenStats() const { return {}; }

    // Hardware Temporal Upscaling (MetalFX / FSR-style TAAU) & Dynamic Resolution
    virtual bool SupportsTemporalUpscaler() const { return false; }
    virtual void SetRenderScale(float scale) { (void)scale; }
    virtual float GetRenderScale() const { return 1.0f; }
    virtual void SetNativeTemporalAAEnabled(bool enabled) { (void)enabled; }
    virtual bool IsNativeTemporalAAEnabled() const { return false; }
    virtual bool ReadbackSkyAtmosphereLuts(GpuSkyAtmosphereLutSnapshot& out_luts) {
        out_luts = {};
        return false;
    }
    virtual float GetMaxSamplerAnisotropy() const { return 1.0f; }

    // Dynamic GPU 3D Global SDF Upload, 3D Surface-Cache GI Probes & Point-Light Shadow Cubemaps
    virtual bool UploadGlobalSDF(const FVioGlobalSDF& sdf) { (void)sdf; return false; }
    virtual bool UploadSurfaceCacheProbes(const FVector& bounds_min,
                                          const FVector& bounds_max,
                                          int nx, int ny, int nz,
                                          const std::vector<FVioSHIrradiance>& probes,
                                          float sky_occ_strength = 0.85f) {
        (void)bounds_min; (void)bounds_max; (void)nx; (void)ny; (void)nz; (void)probes; (void)sky_occ_strength;
        return false;
    }
    virtual bool UploadPointShadowInfo(const GpuPointShadowInfo& info,
                                       const GpuPointShadowFaceMatrices& mats) {
        (void)info; (void)mats; return false;
    }
    virtual bool UploadMpcUniforms(const GpuMpcUniforms& mpc) {
        (void)mpc; return false;
    }
    virtual bool UploadRuntimeVirtualTexture(const uint32_t* page_table_rgba8,
                                             uint32_t pt_w, uint32_t pt_h,
                                             const uint8_t* phys_atlas_rgba8,
                                             uint32_t atlas_w, uint32_t atlas_h,
                                             const GpuRvtUniforms& rvt_u) {
        (void)page_table_rgba8; (void)pt_w; (void)pt_h;
        (void)phys_atlas_rgba8; (void)atlas_w; (void)atlas_h; (void)rvt_u;
        return false;
    }
    virtual bool ConsumeVirtualTextureFeedback(std::vector<GpuVtFeedbackEntry>& out_entries) {
        out_entries.clear();
        return false;
    }
    virtual bool UpdateDynamicGIProbes(const GpuFrameConstants& frame,
                                       const FVector& bounds_min,
                                       const FVector& bounds_max,
                                       int nx, int ny, int nz,
                                       std::vector<FVioSHIrradiance>* out_probes = nullptr) {
        (void)frame; (void)bounds_min; (void)bounds_max; (void)nx; (void)ny; (void)nz; (void)out_probes;
        return false;
    }

    // Hardware Mesh Shaders (Metal 3 [[object]]/[[mesh]] / DX12 SM 6.5) & GPU-Resident Meshlet Buffers
    virtual bool SupportsMeshShaders() const { return false; }
    virtual bool HasMeshletMesh(const Uuid7& mesh_id) const { (void)mesh_id; return false; }
    virtual bool UploadMeshletMesh(const Uuid7& mesh_id, const FVioMeshletMesh& meshlet_mesh) {
        (void)mesh_id; (void)meshlet_mesh; return false;
    }

    // Metal 3 / DX12 / CUDA / Vulkan GPU Compute Particle Simulation (bit-accurate with CpuReferenceParticleSim)
    virtual bool SimulateGpuParticles(const GpuParticleSimParams& params,
                                      std::vector<GpuParticleState>& io_particles) {
        (void)params; (void)io_particles; return false;
    }

    // Wave 5: 3D Volumetric Fluid, GPU Ocean Wave Compute, 3D Clouds, Per-Object Velocity & Semantic Actor Pick Readback
    virtual bool UploadFluidVolume3D(int nx, int ny, int nz, const float* rgba32f,
                                     const GpuFluidVolumeUniforms& uniforms) {
        (void)nx; (void)ny; (void)nz; (void)rgba32f; (void)uniforms; return false;
    }
    virtual bool ConfigureVolumetricClouds(const GpuCloudUniforms& uniforms) {
        (void)uniforms; return false;
    }
    virtual bool StepOceanWaveComputeGpu(const GpuOceanComputeParams& params,
                                         std::vector<float>& out_height_foam_rgba) {
        (void)params; out_height_foam_rgba.clear(); return false;
    }
    // Wave 6: Pure-GPU 3D Compute Navier-Stokes Fluid & True 2D Radix-2 FFT Ocean Compute
    virtual bool StepFluidSim3DGpu(const GpuFluidStepParams& step,
                                   const GpuFluidVolumeUniforms& uniforms,
                                   bool reset = false) {
        (void)step; (void)uniforms; (void)reset; return false;
    }
    virtual bool StepOceanFftGpu(const GpuOceanFftParams& params,
                                 std::vector<float>& out_height_foam_rgba) {
        (void)params; out_height_foam_rgba.clear(); return false;
    }
    virtual bool ReadbackVelocityBufferRG16F(std::vector<float>& out_rg, int& out_w, int& out_h) {
        out_rg.clear(); out_w = 0; out_h = 0; return false;
    }
    virtual bool ReadbackActorPickIds(std::vector<uint32_t>& out_ids, int& out_w, int& out_h) {
        out_ids.clear(); out_w = 0; out_h = 0; return false;
    }
    // Readback pre-tonemap linear HDR color target (RGBA16F unpacked to float4 RGBA) via on-demand blit.
    virtual bool ReadbackHdrColorRGBA16F(std::vector<float>& out_rgba, int& out_w, int& out_h) {
        out_rgba.clear(); out_w = 0; out_h = 0; return false;
    }
    // Issue #87: Readback hardware scene depth buffer (R32F NDC depth in [0, 1]) via on-demand blit.
    virtual bool SupportsSceneDepthReadback() const { return false; }
    virtual bool ReadbackSceneDepthR32F(std::vector<float>& out_depth, int& out_w, int& out_h) {
        out_depth.clear(); out_w = 0; out_h = 0; return false;
    }

    // Wave 7 Track 2: GPU-Resident Sparse 3D Brick SDF & World-Space Radiance Cache
    virtual bool UploadSparseSdfAndRadianceCache(const FVioSparseSdfBrickGrid& sdf,
                                                 const FVioRadianceCache& cache) {
        (void)sdf; (void)cache; return false;
    }

    // Wave 7/8 Track 3: Hardware Visibility Buffer, Tile Classification & Compute Micro-Triangle Rasterizer
    virtual bool SupportsVisibilityBuffer() const { return false; }
    virtual void SetVisibilityBufferEnabled(bool enabled) { (void)enabled; }
    virtual bool IsVisibilityBufferEnabled() const { return false; }
    virtual void SetVisBufTileClassificationEnabled(bool enabled) { (void)enabled; }
    virtual bool IsVisBufTileClassificationEnabled() const { return false; }
    virtual void SetVisBufDepthResolveEnabled(bool enabled) { (void)enabled; }
    virtual bool IsVisBufDepthResolveEnabled() const { return false; }
    virtual GpuVisBufStats LastVisBufStats() const { return {}; }
    virtual bool SupportsVisBufBindlessSm66() const { return false; }
    virtual void SetVisBufBindlessSm66Enabled(bool enabled) { (void)enabled; }
    virtual bool IsVisBufBindlessSm66Enabled() const { return false; }

    // Wave 8 Track 5: Persistent GPU-Resident FVioGpuScene Upload-Heap Ring Streaming
    virtual bool SyncGpuSceneBuffer(FVioGpuSceneBuffer& gpu_scene) { (void)gpu_scene; return false; }
    virtual GpuSceneRingStats LastGpuSceneRingStats() const { return {}; }

    // Wave 7/8 Track 5 + Issue #136: Resident Batched Async GPU Compute XPBD Cloth & Groom Hair Solver
    struct GpuClothHairSimDiagnostics {
        uint64_t batched_dispatches = 0;
        uint64_t cloth_steps = 0;
        uint64_t groom_steps = 0;
        uint32_t resident_cloth_count = 0;
        uint32_t resident_groom_count = 0;
        uint64_t resident_gpu_bytes = 0;
        double   total_solver_gpu_ms = 0.0;
        double   last_solver_gpu_ms = 0.0;
        double   total_cpu_wait_ms = 0.0;
        double   last_cpu_wait_ms = 0.0;
        uint64_t total_bytes_uploaded = 0;
        uint64_t total_bytes_downloaded = 0;
        const char* offscreen_policy = "deterministic_world_tick";
    };

    struct GpuResidentClothStepItem {
        Uuid7 object_id;
        uint64_t cpu_state_revision = 0;
        GpuClothStepParams params{};
        const GpuClothConstraint* constraints = nullptr;
        uint32_t constraint_count = 0;
        const GpuClothParticle* initial_particles = nullptr;
        uint32_t particle_count = 0;
    };

    struct GpuResidentGroomStepItem {
        Uuid7 object_id;
        uint64_t cpu_state_revision = 0;
        GpuHairStepParams params{};
        const GpuHairPoint* rest_points = nullptr;
        const GpuHairPoint* initial_points = nullptr;
        uint32_t total_points = 0;
    };

    virtual bool SupportsGpuClothAndHair() const { return false; }
    virtual bool StepClothXpbdGpu(const GpuClothStepParams& params,
                                  const std::vector<GpuClothConstraint>& constraints,
                                  std::vector<GpuClothParticle>& io_particles) {
        (void)params; (void)constraints; (void)io_particles; return false;
    }
    virtual bool StepGroomHairGpu(const GpuHairStepParams& params,
                                  const std::vector<GpuHairPoint>& rest_points,
                                  std::vector<GpuHairPoint>& io_points) {
        (void)params; (void)rest_points; (void)io_points; return false;
    }
    virtual bool StepClothAndGroomBatchResidentGpu(const std::vector<GpuResidentClothStepItem>& cloths,
                                                   const std::vector<GpuResidentGroomStepItem>& grooms) {
        (void)cloths; (void)grooms; return false;
    }
    virtual bool ReadbackResidentClothGpu(const Uuid7& object_id,
                                          std::vector<GpuClothParticle>& out_particles) {
        (void)object_id; out_particles.clear(); return false;
    }
    virtual bool ReadbackResidentGroomGpu(const Uuid7& object_id,
                                          std::vector<GpuHairPoint>& out_points) {
        (void)object_id; out_points.clear(); return false;
    }
    virtual void ReleaseResidentClothGroomGpu(const Uuid7& object_id) { (void)object_id; }
    virtual GpuClothHairSimDiagnostics GetGpuClothHairDiagnostics() const { return {}; }

    // Wave 7 Track 8: 2x2 Diagnostic G-Buffer Contact Sheet (Color / Normals / Depth / Velocity)
    virtual bool ReadbackGBufferContactSheetRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) {
        out_rgba8.clear(); out_w = 0; out_h = 0; return false;
    }

    // Issue #155: Bounded GPU staging-ring async capture hooks + timed readback
    virtual bool SupportsAsyncFrameCapture() const { return false; }
    virtual bool ArmAsyncFrameCapture(uint64_t handle, uint64_t frame_id, uint64_t tick_id, uint32_t max_ring_slots) {
        (void)handle; (void)frame_id; (void)tick_id; (void)max_ring_slots;
        return false;
    }
    virtual bool IsAsyncCaptureReady(uint64_t handle) const {
        (void)handle;
        return false;
    }
    virtual bool ResolveAsyncFrameCapture(uint64_t handle, bool wait_if_pending, GpuAsyncCaptureReadback& out) {
        (void)handle; (void)wait_if_pending;
        out = GpuAsyncCaptureReadback{};
        return false;
    }
    virtual void DiscardAsyncFrameCapture(uint64_t handle) { (void)handle; }
    virtual void DiscardAllAsyncFrameCaptures() {}

    virtual bool ReadbackColorRGBA8Timed(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h,
                                         double& out_wait_ms, double& out_readback_ms) {
        out_wait_ms = 0.0;
        const double t0 = FPlatformTime::Seconds();
        const bool ok = ReadbackColorRGBA8(out_rgba8, out_w, out_h);
        out_readback_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
        return ok;
    }

    // Readback last rendered frame to RGBA8 and/or write PNG file
    virtual bool ReadbackColorRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) = 0;
    virtual bool SaveLastFramePNG(const std::string& file_path) = 0;
};

// Math helpers for building column-major matrices from UE LH Z-up transforms
GpuMat4 MakeModelMatrix(const FTransform& xf);
GpuMat4 MakeViewMatrixZUp(const FVector& eye, const FRotator& rot);
GpuMat4 MakePerspectiveMatrixZUp(float fov_deg, float aspect, float near_z, float far_z);
GpuMat4 MakeOrthoMatrixZUp(float half_extent, float near_z, float far_z);
GpuMat4 MakeLookAtMatrixZUp(const FVector& eye, const FVector& target, const FVector& up);
GpuMat4 MultiplyMat4(const GpuMat4& a, const GpuMat4& b);
GpuMat4 InvertMat4(const GpuMat4& m);

// Reference CPU skinning+morph (for exact parity unit tests against Metal 3, DirectX 12 & CUDA!)
void CpuReferenceSkinAndMorph(const GpuSkinVertex* in_verts, uint32_t vertex_count,
                              const GpuMat4* bone_matrices, uint32_t bone_count,
                              const GpuMorphDelta* morph_deltas, uint32_t morph_delta_count,
                              GpuVertex* out_verts);

// Lightweight Metal device capability probe (detects paravirtual VM GPUs and Metal 3 support
// without allocating Metal 3-only resources). Returns available=false on non-Apple platforms.
#if defined(__APPLE__)
GpuDeviceCapabilitySummary ProbeMetalDeviceCapabilities();
#else
inline GpuDeviceCapabilitySummary ProbeMetalDeviceCapabilities() {
    GpuDeviceCapabilitySummary cap{};
    cap.device_name = "Unavailable";
    cap.backend_name = "Unavailable";
    return cap;
}
#endif

} // namespace ooo
