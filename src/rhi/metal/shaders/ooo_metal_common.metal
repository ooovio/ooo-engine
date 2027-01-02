#ifndef OOO_METAL_COMMON_INCLUDED
#define OOO_METAL_COMMON_INCLUDED

#include <metal_stdlib>
using namespace metal;

// Nearest-neighbor sampler strictly required for MTLPixelFormatDepth32Float reads (Issue #60)
constexpr sampler kDepthNearestSamp(coord::normalized, address::clamp_to_edge, filter::nearest);

// 32-byte compact vertex (bit-identical with include/ooo/rhi.h)
struct GpuVertex {
    packed_float3 pos;
    float u;
    short4 normal; // SNORM16 xyz + packed tangent angle/sign in w
    float v;
    uchar4 color;  // UNORM8 RGBA
};

struct GpuPointLight {
    float4 pos_radius;
    float4 color_inten;
};

struct GpuSpotLight {
    float4 pos_radius;
    float4 dir_cos_outer;
    float4 color_inten;
    float4 cos_inner_pad; // x=cos_inner, y=shadow_slot (-1 or 0..3)
};

struct GpuRectLight {
    float4 pos_radius;
    float4 right_width;
    float4 up_height;
    float4 color_inten;
};

struct GpuClusteredLight {
    float4 pos_radius;
    float4 color_inten;
    float4 dir_cos_outer;
    float4 type_cos_inner; // x = 0 point / 1 spot, y = cos_inner
};

struct VsmGpuUniforms {
    float4x4 clipmap_vp[4];
    float4   clipmap_extents;
    uint4    params; // x=enabled(0/1), y=pages_per_axis(128), z=phys_pages_per_axis(32), w=flags (bit0=csm_near_skipped)
};

struct GpuFrameConstants {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4x4 cascade_view_proj[3];
    float4 cascade_splits; // x=near_cm, y=mid_cm, z=far_cm, w=spot_light_count
    float4 camera_pos;     // xyz=world pos (cm), w=time_seconds
    float4 sun_dir;        // xyz=unit dir toward sun, w=sun intensity
    float4 sun_color;      // rgb=sun color, w=sky intensity
    float4 sky_color;      // rgb=sky color, w=exposure_bias
    float4 post_params;    // x=vignette, y=bloom, z=near_clip, w=point_light_count
    float4 scene_tint;     // rgb=scene tint, w=1.0
    float4 shadow_params;  // x=enabled, y=bias, z=inv_res, w=radius_cm
    float4 jitter_params;  // x=jitter_x_ndc, y=jitter_y_ndc, z=taa_blend, w=aaa_flags_bitmask
    GpuPointLight point_lights[16];
    GpuSpotLight  spot_lights[8];
    GpuRectLight  rect_lights[4];
    float4x4      spot_shadow_vp[4];
    float4        fog_params;       // x=density, y=height_falloff, z=max_opacity, w=start_dist_cm
    float4        fog_color;        // rgb=inscattering color, w=rect_light_count
    float4        pp_dof_mb;        // x=focal_dist_cm, y=focal_region_cm, z=dof_strength, w=motion_blur
    float4        pp_grade;         // x=chrom_aberration, y=saturation, z=contrast, w=film_grain
    float4        pp_fade_sss;      // x=fade_alpha, y=sss_strength, z=gi_probe_intensity, w=spot_shadow_count
    float4        pp_fade_color;    // rgb=fade color, w=reflection_brightness
    float4        reflection_probe;  // rgb=local reflection tint, w=reflection_weight
    float4        gi_sh[4];          // L1 world-space SH irradiance bounce
    float4        prev_camera_pos;   // xyz=prior camera eye (cm), w=mode
    float4        proj_depth_params; // x=curr_sz, y=curr_near_eq, z=prev_sz, w=prev_near_eq
    float4        curr_eye_clip;     // exact view_proj * float4(camera_pos.xyz, 1.0)
    float4        prev_eye_clip;     // exact prev_view_proj * float4(prev_camera_pos.xyz, 1.0)
};

// Issue #106: Camera-relative translated world projection + exact eye-depth clip Z.
// Keeps object translation minus camera eye separate from small rotated local offsets
// and projects via view_proj direction columns (w=0) so large world offsets never
// introduce catastrophic float32 cancellation.
static inline float4 ProjectCameraRelativeOffset(float3 rel_pos, float4x4 vp,
                                                 float sz, float near_eq, float4 eye_clip) {
    float4 rel_clip = vp[0] * rel_pos.x + vp[1] * rel_pos.y + vp[2] * rel_pos.z;
    if (abs(sz) > 1e-6f) {
        return float4(rel_clip.x, rel_clip.y, (rel_clip.w - near_eq) * sz, rel_clip.w);
    }
    return rel_clip + eye_clip;
}

static inline float3 ComputeModelVertexCameraRelative(float4x4 model, float3 local_pos, float3 eye) {
    float3 origin_rel = model[3].xyz - eye;
    float3 local_off  = model[0].xyz * local_pos.x + model[1].xyz * local_pos.y + model[2].xyz * local_pos.z;
    return origin_rel + local_off;
}

static inline float4 ProjectModelVertexCurrCameraRelative(float4x4 model, float3 local_pos,
                                                          constant GpuFrameConstants& frame) {
    float3 rel_pos = ComputeModelVertexCameraRelative(model, local_pos, frame.camera_pos.xyz);
    return ProjectCameraRelativeOffset(rel_pos, frame.view_proj,
                                       frame.proj_depth_params.x, frame.proj_depth_params.y, frame.curr_eye_clip);
}

static inline float4 ProjectModelVertexPrevCameraRelative(float4x4 model, float3 local_pos,
                                                          constant GpuFrameConstants& frame) {
    float3 rel_pos = ComputeModelVertexCameraRelative(model, local_pos, frame.prev_camera_pos.xyz);
    return ProjectCameraRelativeOffset(rel_pos, frame.prev_view_proj,
                                       frame.proj_depth_params.z, frame.proj_depth_params.w, frame.prev_eye_clip);
}

static inline float4 ProjectWorldPosPrevCameraRelative(float3 wp, constant GpuFrameConstants& frame) {
    float3 rel_pos = wp - frame.prev_camera_pos.xyz;
    return ProjectCameraRelativeOffset(rel_pos, frame.prev_view_proj,
                                       frame.proj_depth_params.z, frame.proj_depth_params.w, frame.prev_eye_clip);
}

struct GpuDrawUniforms {
    float4x4 model;
    float4 base_color;      // linear rgb tint multiplier + opacity alpha
    float4 material_params; // x=roughness, y=metallic, z=wet, w=has_albedo_tex (0=none, 1=unorm, 2=hw_srgb)
    float4 material_flags;  // x=has_normal_tex, y=has_rough_tex, z=mat_type, w=vcol_mode
    float4 extra_params;    // x=opacity_mask_clip (>0 when BLEND_Masked), y=per_instance_random, z=emissive_strength, w=emissive_rgb_packed
};

struct PointShadowGpuUniforms {
    float4 pos_radius[4];
    float4 near_far_cnt;    // x=near_cm, y=bias, z=active_count, w=pad
    int4   light_to_slot[4];
};

struct SurfaceCacheGpuUniforms {
    float4 bounds_min;      // w=enabled (0/1)
    float4 bounds_max;      // w=sky_occ_strength
    uint4  grid_dims;
};

#ifndef OOO_GPU_MPC_UNIFORMS_DEFINED
#define OOO_GPU_MPC_UNIFORMS_DEFINED 1
struct GpuMpcUniforms {
    float4 slots[64];
};
#endif

#ifndef OOO_GPU_RVT_UNIFORMS_DEFINED
#define OOO_GPU_RVT_UNIFORMS_DEFINED 1
#ifdef OOO_CUSTOM_RVT_UNIFORMS_DEFINED
using GpuRvtUniforms = CustomGpuRvtUniforms;
#else
struct GpuRvtUniforms {
    float4 world_min_inv_size;
    uint4  dims_enabled;
};
#endif
#endif

struct GpuCustomMatParamBlock {
    float4 slots[32];
};

struct GpuIndirectTexRef {
    texture2d<float> tex;
};

struct GpuIndirectTexIndices {
    uint albedo_idx;
    uint normal_idx;
    uint rough_idx;
    uint flags;
    uint custom_tex[8];
};

struct IndirectSceneArgs {
    device const GpuClusteredLight*      clustered_lights;
    device const uint2*                  cluster_grid;
    device const uint*                   cluster_indices;
    device const uint*                   vsm_page_table;
    device const GpuIndirectTexRef*      bindless_tex;
    device const GpuIndirectTexIndices*  tex_indices;
    constant GpuCustomMatParamBlock*     custom_params;
    constant GpuMpcUniforms*             mpc_ptr;
    depth2d_array<float>                 shadow_arr;
    depth2d_array<float>                 local_shadow_arr;
    texture2d<float>                     scene_color_tex;
    depth2d<float>                       scene_depth_tex;
    depth2d<float>                       vsm_atlas_tex;
    texturecube<float>                   sky_ibl_cubemap;
    texture2d<float>                     brdf_lut;
    depthcube_array<float>               point_shadow_arr;
    texture3d<float>                     probe_sh0_tex;
    texture3d<float>                     probe_sh1_tex;
    texture3d<float>                     probe_sh2_tex;
    texture3d<float>                     probe_sh3_tex;
    texture2d<uint>                      rvt_page_table_tex;
    texture2d<float>                     rvt_physical_atlas_tex;
    texture3d<float>                     sky_aerial_lut;
    texture2d<float>                     sky_trans_lut;
    uint4                                cluster_info;
    VsmGpuUniforms                       vsm_u;
    PointShadowGpuUniforms               point_shadow_u;
    SurfaceCacheGpuUniforms              surface_cache_u;
    GpuRvtUniforms                       rvt_u;
};

struct PbrVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float4 world_tangent;
    float2 uv;
    float4 color;
};

struct PbrIndirectVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float4 world_tangent;
    float2 uv;
    float4 color;
    uint   draw_id [[flat]];
};

struct PbrMRTOut {
    float4 hdr_color     [[color(0)]];
    float4 normal_rough  [[color(1)]];
    float2 rt_recv       [[color(2)]];
    float4 sun_direct    [[color(3)]];
};

// Issue #93: Compact 16-bit (2 B/px RG8Unorm) sqrt-encoded RGB565 packing for intrinsic linear
// RT indirect receiver response. Always point-sample packed bytes (never bilinearly filter).
static inline float2 PackRecvRgb565ToRG8(float3 linear_recv) {
    float3 s = sqrt(clamp(linear_recv, float3(0.0f), float3(1.0f)));
    uint r5 = min(31u, uint(round(s.r * 31.0f)));
    uint g6 = min(63u, uint(round(s.g * 63.0f)));
    uint b5 = min(31u, uint(round(s.b * 31.0f)));
    uint w16 = (r5 << 11u) | (g6 << 5u) | b5;
    return float2(float(w16 & 0xFFu) * (1.0f / 255.0f),
                  float((w16 >> 8u) & 0xFFu) * (1.0f / 255.0f));
}

static inline float3 UnpackRecvRgb565FromRG8(float2 rg) {
    uint lo = min(255u, uint(round(clamp(rg.x, 0.0f, 1.0f) * 255.0f)));
    uint hi = min(255u, uint(round(clamp(rg.y, 0.0f, 1.0f) * 255.0f)));
    uint w16 = lo | (hi << 8u);
    float3 s = float3(float((w16 >> 11u) & 31u) * (1.0f / 31.0f),
                      float((w16 >> 5u)  & 63u) * (1.0f / 63.0f),
                      float(w16          & 31u) * (1.0f / 31.0f));
    return s * s;
}

// Energy-conserving intrinsic receiving-surface response for indirect/RT light, independent of ambient/direct radiance.
static inline float3 ComputeIntrinsicRtReceiverResponse(float3 albedo, float metallic, float rough,
                                                        float mat_ao, float ndv, half2 brdf, half3 F_ibl) {
    (void)ndv;
    half3 albedo_h = half3(clamp(albedo, float3(0.0f), float3(1.0f)));
    half metallic_h = half(clamp(metallic, 0.0f, 1.0f));
    half3 F0_h = mix(half3(0.04h), albedo_h, metallic_h);
    half3 F90_spec = mix(half3(saturate(50.0h * F0_h.g)), F0_h, metallic_h);
    float3 spec_resp = float3(F0_h * brdf.x + F90_spec * brdf.y);
    half3 kD_ibl = (1.0h - F_ibl) * (1.0h - metallic_h);
    float3 diff_resp = float3(kD_ibl) * clamp(albedo, float3(0.0f), float3(1.0f)) * mix(0.55f, 1.0f, clamp(mat_ao, 0.0f, 1.0f));
    float diff_share = clamp(rough * 0.85f, 0.15f, 0.90f);
    float spec_share = 1.0f - diff_share;
    float3 recv_dielectric = diff_resp * diff_share + spec_resp * spec_share;
    float3 recv_conductor  = spec_resp;
    return clamp(mix(recv_dielectric, recv_conductor, clamp(metallic, 0.0f, 1.0f)), float3(0.0f), float3(1.0f));
}

// Physical decoupled RT receiver packing in compact 16-bit RG8Unorm (R5G5B5 sqrt-reflectance + 1-bit conductor flag):
// - Dielectric (M=0): pure linear diffuse receiver response (1 - F_ibl) * (1 - metallic) * albedo * ao_recv;
//   glossy dielectric specular Fresnel is reconstructed physically from (N, V, rough) with F0=0.04 (zero diffuse tinting!).
// - Conductor  (M=1): exact metallic split-sum reflectance F0 * brdf.x + F90 * brdf.y (exact 0 for black conductors!).
static inline float2 PackRtReceiverRG8(float3 linear_recv, bool is_conductor) {
    float3 s = sqrt(clamp(linear_recv, float3(0.0f), float3(1.0f)));
    uint r5 = min(31u, uint(round(s.r * 31.0f)));
    uint g5 = min(31u, uint(round(s.g * 31.0f)));
    uint b5 = min(31u, uint(round(s.b * 31.0f)));
    uint w16 = (r5 << 11u) | (g5 << 6u) | (b5 << 1u) | (is_conductor ? 1u : 0u);
    return float2(float(w16 & 0xFFu) * (1.0f / 255.0f),
                  float((w16 >> 8u) & 0xFFu) * (1.0f / 255.0f));
}

static inline float3 UnpackRtReceiverRG8(float2 rg, thread bool& out_is_conductor) {
    uint lo = min(255u, uint(round(clamp(rg.x, 0.0f, 1.0f) * 255.0f)));
    uint hi = min(255u, uint(round(clamp(rg.y, 0.0f, 1.0f) * 255.0f)));
    uint w16 = lo | (hi << 8u);
    out_is_conductor = ((w16 & 1u) != 0u);
    float3 s = float3(float((w16 >> 11u) & 31u) * (1.0f / 31.0f),
                      float((w16 >> 6u)  & 31u) * (1.0f / 31.0f),
                      float((w16 >> 1u)  & 31u) * (1.0f / 31.0f));
    return s * s;
}

static inline float2 ComputeAndPackRtReceiverRG8(float3 albedo, float metallic, float mat_ao, half2 brdf, half3 F_ibl) {
    half3 albedo_h = half3(clamp(albedo, float3(0.0f), float3(1.0f)));
    half metallic_h = half(clamp(metallic, 0.0f, 1.0f));
    bool is_conductor = (metallic >= 0.5f);
    if (is_conductor) {
        half3 F0_h = mix(half3(0.04h), albedo_h, metallic_h);
        half3 F90_spec = mix(half3(saturate(50.0h * F0_h.g)), F0_h, metallic_h);
        float3 spec_resp = float3(F0_h * brdf.x + F90_spec * brdf.y);
        return PackRtReceiverRG8(spec_resp, true);
    }
    half3 kD_ibl = (1.0h - F_ibl) * (1.0h - metallic_h);
    float3 diff_resp = float3(kD_ibl) * clamp(albedo, float3(0.0f), float3(1.0f)) * mix(0.55f, 1.0f, clamp(mat_ao, 0.0f, 1.0f));
    return PackRtReceiverRG8(diff_resp, false);
}

// Exact 3x3 cofactor/adjugate normal matrix (handles non-uniform scale & mirroring cleanly, Issue #65)
static inline float3x3 ComputeNormalMatrix(float4x4 m, thread float& out_det_sign) {
    float3 c0 = m[0].xyz;
    float3 c1 = m[1].xyz;
    float3 c2 = m[2].xyz;
    float3 r0 = cross(c1, c2);
    float3 r1 = cross(c2, c0);
    float3 r2 = cross(c0, c1);
    float det = dot(c0, r0);
    out_det_sign = (det < 0.0f) ? -1.0f : 1.0f;
    return (abs(det) > 1e-12f)
        ? float3x3(r0 * out_det_sign, r1 * out_det_sign, r2 * out_det_sign)
        : float3x3(c0, c1, c2);
}

static inline float3x3 ComputeNormalMatrix(float4x4 m) {
    float det_sign = 1.0f;
    return ComputeNormalMatrix(m, det_sign);
}

static inline float3 UnpackNormal(short4 n) {
    return float3(n.xyz) * (1.0f / 32767.0f);
}

static inline short4 PackNormal(float3 n) {
    float3 c = clamp(n, -1.0f, 1.0f) * 32767.0f;
    return short4(short(round(c.x)), short(round(c.y)), short(round(c.z)), 0);
}

static inline float4 UnpackTangentFromNormal(float3 N, short packed_t) {
    ushort code = as_type<ushort>(packed_t);
    if (code == 0u) return float4(0.0f);
    float3 up = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T0 = normalize(cross(up, N));
    float3 B0 = cross(N, T0);
    float sign = ((code & 1u) != 0u) ? -1.0f : 1.0f;
    uint q = uint(code >> 1u);
    float ang = (float(q - 1u) * (1.0f / 32765.0f) - 0.5f) * 6.2831853f;
    return float4(T0 * cos(ang) + B0 * sin(ang), sign);
}

static inline short PackTangentIntoNormal(float3 N, float3 T, float sign) {
    float3 t_orth = T - N * dot(T, N);
    float tlen2 = dot(t_orth, t_orth);
    if (tlen2 < 1e-10f) return short(0);
    t_orth *= rsqrt(tlen2);
    float3 up = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T0 = normalize(cross(up, N));
    float3 B0 = cross(N, T0);
    float ang = atan2(dot(t_orth, B0), dot(t_orth, T0));
    float norm01 = ang * (1.0f / 6.2831853f) + 0.5f;
    uint q = uint(clamp(int(round(norm01 * 32765.0f)) + 1, 1, 32766));
    ushort code = ushort((q << 1u) | ((sign < 0.0f) ? 1u : 0u));
    return as_type<short>(code);
}

static inline float3 LinearToSRGB(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(1e-6f)), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= float3(0.0031308f));
}

static inline float3 SRGBToLinear(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c * (1.0f / 12.92f);
    float3 hi = pow(max((c + 0.055f) * (1.0f / 1.055f), float3(1e-6f)), float3(2.4f));
    return select(hi, lo, c <= float3(0.04045f));
}

static inline float D_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.005f);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / max(3.14159265f * d * d, 1e-12f);
}

static inline float G_Smith(float ndv, float ndl, float rough) {
    float r = rough + 1.0f;
    float k = (r * r) * 0.125f;
    float gv = ndv / max(ndv * (1.0f - k) + k, 1e-5f);
    float gl = ndl / max(ndl * (1.0f - k) + k, 1e-5f);
    return gv * gl;
}

static inline half3 FresnelSchlickRoughness(half cosTheta, half3 F0, half rough) {
    half f = clamp(1.0h - cosTheta, 0.0h, 1.0h);
    half f2 = f * f;
    half f5 = f2 * f2 * f;
    return F0 + (max(half3(1.0h - rough), F0) - F0) * f5;
}

// Phase 2: Kaplanyan-Hill Geometric Specular Antialiasing (normal-variance roughness)
// Zero change on flat/analytic planes (kappa == 0 -> exact bit-parity for Issue #93!).
static inline float ApplyGeometricSpecularAA(float3 N, float rough, bool enabled) {
    if (!enabled) return rough;
    float3 dNdx = dfdx(N);
    float3 dNdy = dfdy(N);
    float kappa = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    float var = min(0.18f, kappa * 0.25f);
    if (var <= 1e-7f) return rough;
    return max(rough, sqrt(clamp(rough * rough + var, 0.0009f, 0.96f)));
}

static inline float ApplyGeometricSpecularAAAnalytic(float3 dNdx, float3 dNdy, float rough, bool enabled) {
    if (!enabled) return rough;
    float kappa = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    float var = min(0.18f, kappa * 0.25f);
    if (var <= 1e-7f) return rough;
    return max(rough, sqrt(clamp(rough * rough + var, 0.0009f, 0.96f)));
}

static inline float3 PerturbNormalScreenSpace(float3 N, float3 wp, float2 uv, float3 map_n) {
    float3 dp1 = dfdx(wp);
    float3 dp2 = dfdy(wp);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float max_tb = max(dot(T, T), dot(B, B));
    if (max_tb < 1e-10f) return N;
    float invmax = rsqrt(max_tb);
    float3x3 TBN = float3x3(T * invmax, B * invmax, N);
    float3 res = TBN * map_n;
    float rlen = dot(res, res);
    return (rlen > 1e-8f) ? (res * rsqrt(rlen)) : N;
}

static inline float SampleVirtualShadowMap(depth2d<float> vsm_atlas,
                                           device const uint* page_table,
                                           VsmGpuUniforms vsm_u,
                                           float3 world_pos,
                                           float ndl,
                                           float2 frag_xy,
                                           thread bool& out_hit,
                                           float3 world_normal = float3(0.0f),
                                           float dist_cm = -1.0f) {
    out_hit = false;
    if (vsm_u.params.x == 0u) return 1.0f;
    uint pages_per_axis = max(vsm_u.params.y, 1u);
    uint phys_per_axis = max(vsm_u.params.z, 1u);
    uint pages_per_clipmap = pages_per_axis * pages_per_axis;

    uint start_lvl = 0u;
    if (dist_cm >= 0.0f) {
        if (dist_cm < 600.0f) start_lvl = 0u;
        else if (dist_cm < 1900.0f) start_lvl = 1u;
        else if (dist_cm < 6600.0f) start_lvl = 2u;
        else start_lvl = 3u;
    }

    const float kVsmNormalOff[4] = {0.38f, 1.05f, 2.8f, 7.5f};
    const float ndl_c = clamp(ndl, 0.0f, 1.0f);
    const float slope_f = 0.45f + 1.55f * (1.0f - ndl_c) * (1.0f - ndl_c);
    for (uint lvl = start_lvl; lvl < 4u; ++lvl) {
        float3 biased_wp = world_pos + world_normal * (kVsmNormalOff[lvl] * slope_f);
        float4 sc = vsm_u.clipmap_vp[lvl] * float4(biased_wp, 1.0f);
        if (abs(sc.w) < 1e-5f) continue;
        float3 ndc = sc.xyz / sc.w;
        float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (suv.x <= 0.002f || suv.x >= 0.998f || suv.y <= 0.002f || suv.y >= 0.998f ||
            ndc.z <= 0.0f || ndc.z >= 1.0f) {
            continue;
        }
        float2 page_f = suv * float(pages_per_axis);
        uint vx = min(pages_per_axis - 1u, uint(floor(page_f.x)));
        uint vy = min(pages_per_axis - 1u, uint(floor(page_f.y)));
        uint entry = page_table[lvl * pages_per_clipmap + vy * pages_per_axis + vx];
        // Issue #133: Require Resident (0x10000) AND NOT Dirty (0x20000); revoked/dirty pages fall back cleanly to CSM.
        if ((entry & 0x00030000u) != 0x00010000u) {
            if (dist_cm >= 0.0f) return 1.0f; // Fall back cleanly to CSM when target clipmap page isn't resident/clean yet
            continue;
        }
        uint phys_x = entry & 0xFFu;
        uint phys_y = (entry >> 8u) & 0xFFu;
        float inv_phys = 1.0f / float(phys_per_axis);
        float2 frac_p = fract(page_f);
        float2 atlas_uv = (float2(float(phys_x), float(phys_y)) + frac_p) * inv_phys;

        float tile_pad = 1.5f / float(max(vsm_atlas.get_width(), 1u));
        float2 tile_min = float2(float(phys_x), float(phys_y)) * inv_phys + tile_pad;
        float2 tile_max = float2(float(phys_x + 1u), float(phys_y + 1u)) * inv_phys - tile_pad;

        constexpr sampler vsm_samp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
        float bias = 0.00010f * (1.0f + float(lvl) * 0.25f);
        float z = ndc.z - bias;
        float texel = 1.0f / float(max(vsm_atlas.get_width(), 1u));
        float filter_r = texel * (0.85f + float(lvl) * 0.20f);
        float ang = fract(52.9829189f * fract(dot(floor(frag_xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
        float ca = cos(ang), sa = sin(ang);
        const float2 pcf9[9] = {
            float2( 0.0f,  0.0f),
            float2(-1.0f, -1.0f), float2( 1.0f, -1.0f),
            float2(-1.0f,  1.0f), float2( 1.0f,  1.0f),
            float2( 0.0f, -1.0f), float2(-1.0f,  0.0f),
            float2( 1.0f,  0.0f), float2( 0.0f,  1.0f)
        };
        float vis = 0.0f;
        for (int i = 0; i < 5; ++i) {
            float2 o = pcf9[i] * filter_r;
            float2 rot = float2(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
            float2 tuv = clamp(atlas_uv + rot, tile_min, tile_max);
            vis += vsm_atlas.sample_compare(vsm_samp, tuv, z);
        }
        out_hit = true;
        if (vis <= 0.001f) return 0.0f;
        if (vis >= 4.999f) return 1.0f;
        for (int i = 5; i < 9; ++i) {
            float2 o = pcf9[i] * filter_r;
            float2 rot = float2(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
            float2 tuv = clamp(atlas_uv + rot, tile_min, tile_max);
            vis += vsm_atlas.sample_compare(vsm_samp, tuv, z);
        }
        return vis * (1.0f / 9.0f);
    }
    return 1.0f;
}

static inline float SampleCascadeShadowPCF(depth2d_array<float> shadow_arr,
                                           constant GpuFrameConstants& frame,
                                           float3 world_pos, float3 world_normal,
                                           float dist_cm, float ndl, float2 frag_xy,
                                           uint min_cascade = 0u) {
    if (frame.shadow_params.x < 0.5f) return 1.0f;
    uint cidx = 2u;
    if (dist_cm < frame.cascade_splits.x) cidx = 0u;
    else if (dist_cm < frame.cascade_splits.y) cidx = 1u;
    cidx = max(cidx, min_cascade);

    float texel_cm = (cidx == 0u) ? 2.5f : ((cidx == 1u) ? 9.5f : 32.0f);
    float slope_n = 0.45f + 0.85f * (1.0f - clamp(ndl, 0.0f, 1.0f));
    float3 biased_wp = world_pos + world_normal * (texel_cm * slope_n);
    float4 sc = frame.cascade_view_proj[cidx] * float4(biased_wp, 1.0f);
    float3 ndc = sc.xyz / max(abs(sc.w), 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        if (cidx < 2u) {
            cidx++;
            texel_cm = (cidx == 1u) ? 9.5f : 32.0f;
            biased_wp = world_pos + world_normal * (texel_cm * slope_n);
            sc = frame.cascade_view_proj[cidx] * float4(biased_wp, 1.0f);
            ndc = sc.xyz / max(abs(sc.w), 1e-5f);
            uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
            if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
                return 1.0f;
            }
        } else {
            return 1.0f;
        }
    }
    constexpr sampler shadow_samp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float bias = (0.00018f + (1.0f - clamp(ndl, 0.0f, 1.0f)) * 0.00025f) * ((cidx == 2u) ? 1.25f : 1.0f);
    float z = ndc.z - bias;
    float radius = frame.shadow_params.z * ((cidx == 0u) ? 1.40f : ((cidx == 1u) ? 1.25f : 1.10f));
    float ang = fract(52.9829189f * fract(dot(floor(frag_xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
    float ca = cos(ang), sa = sin(ang);
    const float2 poisson[16] = {
        float2(-0.94201624f, -0.39906216f), float2( 0.94558609f, -0.76890725f),
        float2(-0.81409955f,  0.91437590f), float2( 0.97484398f,  0.75648379f),
        float2(-0.09418410f, -0.92938870f), float2( 0.34495938f,  0.29387760f),
        float2(-0.91588581f,  0.45771432f), float2(-0.81544232f, -0.87912464f),
        float2(-0.38277543f,  0.27676845f), float2( 0.44323325f, -0.97511554f),
        float2( 0.53742981f, -0.47373420f), float2(-0.26496911f, -0.41893023f),
        float2( 0.79197514f,  0.19090188f), float2(-0.24188840f,  0.99706507f),
        float2( 0.19984126f,  0.78641367f), float2( 0.14383161f, -0.14100790f)
    };
    float vis = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float2 p = poisson[i];
        float2 rot = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        vis += shadow_arr.sample_compare(shadow_samp, uv + rot * radius, cidx, z);
    }
    if (vis <= 0.001f) return 0.0f;
    if (vis >= 3.999f) return 1.0f;
    for (int i = 4; i < 16; ++i) {
        float2 p = poisson[i];
        float2 rot = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        vis += shadow_arr.sample_compare(shadow_samp, uv + rot * radius, cidx, z);
    }
    return vis * (1.0f / 16.0f);
}

// Fast 1-tap hardware bilinear PCF shadow lookup for 3D volumetric froxel fog (16x faster, Issue #70)
static inline float SampleCascadeShadow1Tap(depth2d_array<float> shadow_arr,
                                            constant GpuFrameConstants& frame,
                                            float3 world_pos, float dist_cm) {
    if (frame.shadow_params.x < 0.5f) return 1.0f;
    uint min_c = ((uint(frame.jitter_params.w) & 16384u) != 0u) ? 2u : 0u;
    uint cidx = (dist_cm < frame.cascade_splits.x) ? 0u : ((dist_cm < frame.cascade_splits.y) ? 1u : 2u);
    cidx = max(cidx, min_c);
    float4 sc = frame.cascade_view_proj[cidx] * float4(world_pos, 1.0f);
    float3 ndc = sc.xyz / max(abs(sc.w), 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        if (cidx < 2u) {
            cidx++;
            sc = frame.cascade_view_proj[cidx] * float4(world_pos, 1.0f);
            ndc = sc.xyz / max(abs(sc.w), 1e-5f);
            uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
            if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
                return 1.0f;
            }
        } else {
            return 1.0f;
        }
    }
    constexpr sampler shadow_samp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float bias = frame.shadow_params.y * ((cidx == 0u) ? 1.0f : ((cidx == 1u) ? 1.5f : 2.2f));
    return shadow_arr.sample_compare(shadow_samp, uv, cidx, ndc.z - bias);
}

static inline float SampleLocalSpotShadowPCF(depth2d_array<float> local_shadow_arr,
                                             constant GpuFrameConstants& frame,
                                             uint slot, float3 world_pos, float ndl) {
    if (slot >= 4u) return 1.0f;
    float4 sc = frame.spot_shadow_vp[slot] * float4(world_pos, 1.0f);
    if (sc.w <= 1e-4f) return 1.0f;
    float3 ndc = sc.xyz / sc.w;
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 1.0f;
    }
    constexpr sampler lsamp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float bias = 0.0012f + (1.0f - clamp(ndl, 0.0f, 1.0f)) * 0.0025f;
    float z = ndc.z - bias;
    float texel = 1.0f / 512.0f;
    float vis = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            vis += local_shadow_arr.sample_compare(lsamp, uv + float2(dx, dy) * texel, slot, z);
        }
    }
    return vis * (1.0f / 9.0f);
}

static inline float SamplePointShadowPCF(depthcube_array<float> point_shadow_arr,
                                         PointShadowGpuUniforms psu,
                                         uint slot, float3 world_pos, float3 light_pos, float radius) {
    if (slot >= 4u) return 1.0f;
    float3 dvec = world_pos - light_pos;
    float3 ad = abs(dvec);
    float z_eye = max(ad.x, max(ad.y, ad.z));
    float near_z = max(psu.near_far_cnt.x, 1.0f);
    float far_z = max(radius, near_z + 1.0f);
    if (z_eye <= near_z || z_eye >= far_z) return 1.0f;
    float bias_scale = (psu.near_far_cnt.y > 1e-5f) ? psu.near_far_cnt.y : 0.004f;
    float z_biased = max(near_z + 0.1f, z_eye - max(1.5f, z_eye * bias_scale));
    float z_cmp = clamp((far_z / (far_z - near_z)) - (far_z * near_z / (far_z - near_z)) / z_biased, 0.0f, 1.0f);
    constexpr sampler psamp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float spread = z_eye * 0.0028f;
    const float3 offs[8] = {
        float3( 1, 1, 1), float3(-1, 1, 1), float3( 1,-1, 1), float3(-1,-1, 1),
        float3( 1, 1,-1), float3(-1, 1,-1), float3( 1,-1,-1), float3(-1,-1,-1)
    };
    float vis = 0.0f;
    for (int i = 0; i < 8; ++i) {
        vis += point_shadow_arr.sample_compare(psamp, dvec + offs[i] * spread, slot, z_cmp);
    }
    return vis * 0.125f;
}

static inline float LtcIntegrateEdge(float3 v1, float3 v2) {
    float x = clamp(dot(v1, v2), -0.9999f, 0.9999f);
    float theta = acos(x);
    float sin_t = max(sqrt(max(1.0f - x * x, 1e-6f)), 1e-4f);
    return (cross(v1, v2).z) * (theta / sin_t);
}

static inline float EvaluateLtcPolygonFormFactor(float3 L0, float3 L1, float3 L2, float3 L3, float3x3 Minv) {
    float3 p[5];
    p[0] = Minv * L0;
    p[1] = Minv * L1;
    p[2] = Minv * L2;
    p[3] = Minv * L3;
    float3 clipped[5];
    int n = 0;
    for (int i = 0; i < 4; ++i) {
        float3 a = p[i];
        float3 b = p[(i + 1) & 3];
        bool a_in = (a.z >= 0.0f);
        bool b_in = (b.z >= 0.0f);
        if (a_in && n < 5) clipped[n++] = a;
        if (a_in != b_in && n < 5) {
            float t = a.z / max(a.z - b.z, 1e-5f);
            clipped[n++] = mix(a, b, clamp(t, 0.0f, 1.0f));
        }
    }
    if (n < 3) return 0.0f;
    for (int i = 0; i < n; ++i) clipped[i] = normalize(clipped[i]);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += LtcIntegrateEdge(clipped[i], clipped[(i + 1) % n]);
    }
    return abs(sum) * (1.0f / (2.0f * 3.14159265f));
}

static inline float3 EvaluateRectLightLTC(float3 P, float3 N, float3 V, float rough, float3 albedo, float3 F0, float metallic,
                                          GpuRectLight rect) {
    float3 lp = rect.pos_radius.xyz;
    float rad = max(rect.pos_radius.w, 1.0f);
    float dist_c = length(lp - P);
    if (dist_c >= rad * 1.4f) return float3(0.0f);
    float3 r_ax = rect.right_width.xyz;
    float hw = max(rect.right_width.w, 1.0f);
    float3 u_ax = rect.up_height.xyz;
    float hh = max(rect.up_height.w, 1.0f);
    float3 l_fwd = normalize(cross(r_ax, u_ax));
    if (dot(P - lp, l_fwd) < -hw - hh) return float3(0.0f);

    float3 T1 = V - N * dot(V, N);
    float t1_l2 = dot(T1, T1);
    T1 = (t1_l2 > 1e-6f) ? (T1 * rsqrt(t1_l2))
                         : normalize(cross((abs(N.z) < 0.99f) ? float3(0,0,1) : float3(1,0,0), N));
    float3 T2 = cross(N, T1);
    float3x3 basis_T = transpose(float3x3(T1, T2, N));

    float3 c0 = basis_T * ((lp - r_ax * hw - u_ax * hh) - P);
    float3 c1 = basis_T * ((lp + r_ax * hw - u_ax * hh) - P);
    float3 c2 = basis_T * ((lp + r_ax * hw + u_ax * hh) - P);
    float3 c3 = basis_T * ((lp - r_ax * hw + u_ax * hh) - P);

    float3x3 I3 = float3x3(float3(1,0,0), float3(0,1,0), float3(0,0,1));
    float diff_ff = EvaluateLtcPolygonFormFactor(c0, c1, c2, c3, I3);

    float ndv = clamp(dot(N, V), 0.02f, 1.0f);
    float a = clamp(rough * rough, 0.02f, 0.98f);
    float inv_a = 1.0f / max(a, 0.08f);
    float shear = (1.0f - ndv) * (1.0f - rough) * 0.65f;
    float3x3 Minv_spec = float3x3(
        float3(inv_a, 0.0f,  0.0f),
        float3(0.0f,  inv_a, 0.0f),
        float3(-shear * inv_a, 0.0f, 1.0f));
    float spec_ff = EvaluateLtcPolygonFormFactor(c0, c1, c2, c3, Minv_spec);

    float att = clamp(1.0f - (dist_c / (rad * 1.4f)), 0.0f, 1.0f);
    att *= att;
    float3 F = F0 + (1.0f - F0) * pow(1.0f - ndv, 5.0f);
    float3 kD = (1.0f - F) * (1.0f - metallic);
    float3 rad_col = rect.color_inten.rgb * (rect.color_inten.w * 0.0012f * att);
    return (kD * albedo * diff_ff + F * spec_ff * mix(1.0f, 0.35f, rough)) * rad_col;
}

// Shared roughness/metallic/AO packing decoder used by Metal graphics (direct/indirect) and VisBuf resolve.
// Texture sampling (filtering, explicit gradients, color-space) stays in each caller so texture-read count is unchanged.
struct DecodedRoughMetal {
    float roughness;
    float metallic;
    float mat_ao;
};

static inline DecodedRoughMetal DecodePackedRoughMetal(
    float4 tex_sample,
    float pack_flag,
    float scalar_rough,
    float scalar_metallic,
    float wet,
    bool is_water)
{
    DecodedRoughMetal out_m;
    float base_rough = scalar_rough;
    float metallic = clamp(scalar_metallic, 0.0f, 1.0f);
    float mat_ao = 1.0f;
    if (pack_flag > 4.5f) {
        // Mode 4: glTF 2.0 metallicRoughnessTexture (G=Roughness*roughnessFactor, B=Metallic*metallicFactor, R/A unused, AO=1.0)
        base_rough = clamp(tex_sample.g * max(base_rough, 0.03f), 0.03f, 0.98f);
        metallic = clamp(tex_sample.b * metallic, 0.0f, 0.98f);
    } else if (pack_flag > 3.5f) {
        // Mode 3: Packed RM (R=Roughness, G=Metallic)
        base_rough = clamp(tex_sample.r, 0.20f, 0.98f);
        metallic = clamp(tex_sample.g, 0.0f, 0.90f);
    } else if (pack_flag > 2.5f) {
        // Mode 2: Packed ORM (R=AO, G=Roughness, B=Metallic)
        mat_ao = clamp(tex_sample.r, 0.15f, 1.0f);
        base_rough = clamp(tex_sample.g, 0.20f, 0.98f);
        metallic = clamp(tex_sample.b, 0.0f, 0.90f);
    } else if (pack_flag > 1.5f) {
        // Mode 1: Packed MRA (R=Metallic, G=Roughness, B=AO); brushed satin finish avoiding mirror-chrome artifacts
        float met_scale = (scalar_metallic > 0.01f) ? scalar_metallic : 0.38f;
        metallic = clamp(tex_sample.r * met_scale, 0.0f, 0.55f);
        base_rough = clamp(max(tex_sample.g, 0.36f), 0.36f, 0.98f);
        mat_ao = clamp(tex_sample.b, 0.15f, 1.0f);
    } else if (pack_flag > 0.5f) {
        // Mode 0: Standalone roughness map in G
        base_rough = clamp(tex_sample.g, 0.16f, 0.98f);
    }
    out_m.roughness = clamp(mix(base_rough, 0.14f, is_water ? 0.92f : wet), 0.03f, 0.98f);
    out_m.metallic = metallic;
    out_m.mat_ao = mat_ao;
    return out_m;
}

#endif // OOO_METAL_COMMON_INCLUDED
