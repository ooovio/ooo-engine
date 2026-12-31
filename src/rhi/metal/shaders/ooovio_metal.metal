#include <metal_stdlib>
#if __METAL_VERSION__ >= 300
#include <metal_raytracing>
#endif
using namespace metal;

// 32-byte compact vertex (bit-identical with include/ooovio/rhi.h!)
struct GpuVertex {
    packed_float3 pos;
    float u;
    short4 normal; // SNORM16 xyz + pad
    float v;
    uchar4 color;  // UNORM8 RGBA
};

// 64-byte single-cache-line skinning vertex (bit-identical with include/ooovio/rhi.h!)
struct GpuSkinVertex {
    packed_float3 pos;
    uint source_vertex_id;
    short4 normal;
    float u;
    float v;
    uchar4 color;
    uint pad;
    ushort bone_indices[8];
    uchar bone_weights[8];
};

struct GpuMorphDelta {
    packed_float3 pos_delta;
    uint source_vertex_id;
    packed_float3 norm_delta;
    float weight;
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

struct GpuIndirectDrawRecord {
    float4x4 model;
    float4   bound_center_radius;
    uint     first_index;
    uint     index_count;
    uint     base_vertex;
    uint     mesh_slot;
};

// 64-byte cache-line aligned GPU compute particle state (bit-identical with include/ooovio/rhi.h)
struct GpuParticleState {
    float4 pos_age;    // xyz = world position (cm), w = age (sec)
    float4 vel_life;   // xyz = velocity (cm/s), w = lifetime (sec; <=0 means dead)
    float4 color;      // rgba
    float4 size_flags; // x = size (cm), y = start_size, z = end_size, w = seed/flags
};

// 80-byte GPU compute particle simulation parameters (bit-identical with include/ooovio/rhi.h)
struct GpuParticleSimParams {
    float4 gravity_dt;  // xyz = gravity (cm/s^2), w = dt (sec)
    float4 drag_curl;   // x = drag (1/s), y = curl_strength, z = curl_freq, w = time_s
    float4 start_color; // rgba
    float4 end_color;   // rgba
    uint   count;
    uint   pad0;
    uint   pad1;
    uint   pad2;
};

struct VsmGpuUniforms {
    float4x4 clipmap_vp[4];
    float4   clipmap_extents;
    uint4    params; // x=enabled(0/1), y=pages_per_axis(128), z=phys_pages_per_axis(32), w=0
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
    float4        reflection_probe; // rgb=local reflection tint, w=reflection_weight
    float4        gi_sh[4];         // L1 world-space SH irradiance bounce
};

// Exact 64-byte VioMeshlet GPU descriptor (bit-identical with include/ooovio/vio_meshlet.h)
struct GpuMeshlet {
    uint vertex_offset;
    uint vertex_count;
    uint triangle_offset;
    uint triangle_count;
    packed_float3 bound_center;
    float bound_radius;
    packed_float3 cone_axis;
    float cone_cutoff;
    float lod_error;
    float parent_error;
    ushort lod_level;
    ushort material_index;
    uint group_id;
};

struct MeshletCullParams {
    float4x4 model;
    float4 frustum_planes[6];
    float4 camera_pos_scale; // xyz=cam_pos, w=max_scale
    float4 lod_params;       // x=screen_err_px, y=proj_scale, z=meshlet_count, w=0
};

kernel void meshlet_cull_kernel(
    device const GpuMeshlet* meshlets  [[buffer(0)]],
    constant MeshletCullParams& params [[buffer(1)]],
    device uint* out_visible_flags     [[buffer(2)]],
    uint mid [[thread_position_in_grid]])
{
    uint count = uint(params.lod_params.z);
    if (mid >= count) return;
    GpuMeshlet m = meshlets[mid];
    float3 world_c = (params.model * float4(float3(m.bound_center), 1.0f)).xyz;
    float world_r = m.bound_radius * params.camera_pos_scale.w;

    // 6-plane frustum sphere test
    for (int i = 0; i < 6; ++i) {
        float d = dot(params.frustum_planes[i].xyz, world_c) + params.frustum_planes[i].w;
        if (d < -world_r) {
            out_visible_flags[mid] = 0u;
            return;
        }
    }

    // Screen-space LOD DAG cut
    float dist = max(length(world_c - params.camera_pos_scale.xyz) - world_r, 1.0f);
    float proj = params.lod_params.y;
    float err_px = (m.lod_error * params.camera_pos_scale.w * proj) / dist;
    float parent_px = (m.parent_error >= 1e20f) ? 1e30f : ((m.parent_error * params.camera_pos_scale.w * proj) / dist);
    float thresh = params.lod_params.x;
    if (!(err_px <= thresh && parent_px > thresh)) {
        out_visible_flags[mid] = 0u;
        return;
    }

    // Normal-cone backface culling
    if (m.cone_cutoff < 0.999f) {
        float3x3 nmat = float3x3(params.model[0].xyz, params.model[1].xyz, params.model[2].xyz);
        float3 axis = normalize(nmat * float3(m.cone_axis));
        float3 to_c = world_c - params.camera_pos_scale.xyz;
        float dlen = length(to_c);
        if (dlen > world_r && dot(to_c, axis) >= m.cone_cutoff * dlen + world_r) {
            out_visible_flags[mid] = 0u;
            return;
        }
    }

    out_visible_flags[mid] = 1u;
}

struct GpuDrawUniforms {
    float4x4 model;
    float4 base_color;      // linear rgb tint multiplier + opacity alpha
    float4 material_params; // x=roughness, y=metallic, z=wet, w=has_albedo_tex
    float4 material_flags;  // x=has_normal_tex, y=has_rough_tex, z=mat_type, w=vcol_mode
    float4 extra_params;    // x=opacity_mask_clip (>0 when BLEND_Masked), y=per_instance_random, zw=pad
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

struct GpuDecalUniforms {
    float4x4 inv_model;
    float4 color_tint;
    float4 params; // x=roughness, y=metallic, z=has_tex, w=blend_mode
};

struct SkinParams {
    uint vertex_count;
    uint bone_count;
    uint morph_delta_count;
    uint pad;
};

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

// ============================================================================
// Pass 0: GPU Compute Skeletal Skinning (up to 8 bones) + O(1) Morph Blending
// ============================================================================
kernel void skin_and_morph_kernel(
    device const GpuSkinVertex* in_verts  [[buffer(0)]],
    device const float4x4* bones          [[buffer(1)]],
    device const GpuMorphDelta* deltas    [[buffer(2)]],
    device GpuVertex* out_verts           [[buffer(3)]],
    constant SkinParams& params           [[buffer(4)]],
    device const float4x4* prev_bones     [[buffer(5)]],
    device float4* out_prev_pos           [[buffer(6)]],
    uint vid [[thread_position_in_grid]])
{
    if (vid >= params.vertex_count) return;
    GpuSkinVertex sv = in_verts[vid];
    float3 base_p = float3(sv.pos);
    float3 p = base_p;
    float3 n = normalize(UnpackNormal(sv.normal));
    float4 tan_s = UnpackTangentFromNormal(n, sv.normal.w);
    bool has_tan = (abs(tan_s.w) > 0.5f);
    float3 t_vec = tan_s.xyz;

    if (sv.source_vertex_id < params.morph_delta_count) {
        GpuMorphDelta d = deltas[sv.source_vertex_id];
        p += float3(d.pos_delta);
        n += float3(d.norm_delta);
    }

    const bool do_prev = (params.pad != 0u);
    float3 skinned_p = float3(0.0);
    float3 prev_skinned_p = float3(0.0);
    float3 skinned_n = float3(0.0);
    float3 skinned_t = float3(0.0);
    float total_w = 0.0;
    for (uint k = 0; k < 8; ++k) {
        float w = float(sv.bone_weights[k]) * (1.0f / 255.0f);
        if (w <= 0.0f) continue;
        uint bi = sv.bone_indices[k];
        if (bi < params.bone_count) {
            float4x4 m = bones[bi];
            float3x3 rm = float3x3(m[0].xyz, m[1].xyz, m[2].xyz);
            skinned_p += (m * float4(p, 1.0)).xyz * w;
            if (do_prev) {
                float4x4 pm = prev_bones[bi];
                prev_skinned_p += (pm * float4(p, 1.0)).xyz * w;
            }
            skinned_n += (rm * n) * w;
            if (has_tan) skinned_t += (rm * t_vec) * w;
            total_w += w;
        }
    }
    float3 final_prev_p = p;
    if (total_w > 1e-5) {
        float inv_w = 1.0 / total_w;
        p = skinned_p * inv_w;
        final_prev_p = do_prev ? (prev_skinned_p * inv_w) : p;
        n = normalize(skinned_n * inv_w);
        if (has_tan) t_vec = skinned_t * inv_w;
    } else {
        final_prev_p = p;
        n = normalize(n);
    }

    GpuVertex ov;
    ov.pos = p;
    ov.u = sv.u;
    ov.normal = PackNormal(n);
    ov.normal.w = has_tan ? PackTangentIntoNormal(n, t_vec, tan_s.w) : short(0);
    ov.v = sv.v;
    ov.color = sv.color;
    out_verts[vid] = ov;
    if (do_prev) {
        out_prev_pos[vid] = float4(final_prev_p, 1.0f);
    }
}

// ============================================================================
// Pass 1: 3-Cascade Directional Shadow Map Depth Pass (2048x2048x3 Depth32Float)
// ============================================================================
struct ShadowVSOut {
    float4 position [[position]];
};

vertex ShadowVSOut shadow_vs(device const GpuVertex* verts [[buffer(0)]],
                             constant GpuFrameConstants& frame [[buffer(1)]],
                             constant GpuDrawUniforms& draw [[buffer(2)]],
                             constant uint& cascade_idx [[buffer(3)]],
                             uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0);
    ShadowVSOut o;
    o.position = frame.cascade_view_proj[min(cascade_idx, 2u)] * wp;
    return o;
}

vertex ShadowVSOut local_shadow_vs(device const GpuVertex* verts [[buffer(0)]],
                                   constant GpuFrameConstants& frame [[buffer(1)]],
                                   constant GpuDrawUniforms& draw [[buffer(2)]],
                                   constant uint& spot_slot [[buffer(3)]],
                                   uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0);
    ShadowVSOut o;
    o.position = frame.spot_shadow_vp[min(spot_slot, 3u)] * wp;
    return o;
}

// ============================================================================
// Virtual Shadow Maps (VSM): Page Depth Rasterizer, Tile Clear & Page Marking
// ============================================================================
vertex ShadowVSOut vsm_page_depth_vs(device const GpuVertex* verts [[buffer(0)]],
                                     constant float4x4& page_vp [[buffer(1)]],
                                     constant GpuDrawUniforms& draw [[buffer(2)]],
                                     uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    ShadowVSOut o;
    o.position = page_vp * wp;
    return o;
}

struct ShadowMaskedVSOut {
    float4 position [[position]];
    float2 uv;
};

vertex ShadowMaskedVSOut shadow_masked_vs(device const GpuVertex* verts [[buffer(0)]],
                                          constant GpuFrameConstants& frame [[buffer(1)]],
                                          constant GpuDrawUniforms& draw [[buffer(2)]],
                                          constant uint& cascade_idx [[buffer(3)]],
                                          uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    ShadowMaskedVSOut o;
    o.position = frame.cascade_view_proj[min(cascade_idx, 2u)] * wp;
    o.uv = float2(v.u, v.v);
    return o;
}

vertex ShadowMaskedVSOut local_shadow_masked_vs(device const GpuVertex* verts [[buffer(0)]],
                                                constant GpuFrameConstants& frame [[buffer(1)]],
                                                constant GpuDrawUniforms& draw [[buffer(2)]],
                                                constant uint& spot_slot [[buffer(3)]],
                                                uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    ShadowMaskedVSOut o;
    o.position = frame.spot_shadow_vp[min(spot_slot, 3u)] * wp;
    o.uv = float2(v.u, v.v);
    return o;
}

vertex ShadowVSOut point_shadow_vs(device const GpuVertex* verts [[buffer(0)]],
                                   constant float4x4& face_vp [[buffer(1)]],
                                   constant GpuDrawUniforms& draw [[buffer(2)]],
                                   uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    ShadowVSOut o;
    o.position = face_vp * wp;
    return o;
}

vertex ShadowMaskedVSOut point_shadow_masked_vs(device const GpuVertex* verts [[buffer(0)]],
                                                constant float4x4& face_vp [[buffer(1)]],
                                                constant GpuDrawUniforms& draw [[buffer(2)]],
                                                uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    ShadowMaskedVSOut o;
    o.position = face_vp * wp;
    o.uv = float2(v.u, v.v);
    return o;
}

fragment void shadow_masked_fs(ShadowMaskedVSOut in [[stage_in]],
                               constant GpuDrawUniforms& draw [[buffer(1)]],
                               texture2d<float> albedo_tex [[texture(0)]],
                               sampler linear_samp [[sampler(0)]]) {
    float clip_v = max(draw.extra_params.x, 0.01f);
    float a = (draw.material_params.w > 0.5f) ? albedo_tex.sample(linear_samp, in.uv).a : 1.0f;
    if (a < clip_v) discard_fragment();
}

vertex ShadowVSOut vsm_clear_tile_vs(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    ShadowVSOut o;
    o.position = float4(pos[vid], 1.0f, 1.0f);
    return o;
}

static inline float SampleVirtualShadowMap(depth2d<float> vsm_atlas,
                                           device const uint* page_table,
                                           constant VsmGpuUniforms& vsm_u,
                                           float3 world_pos,
                                           float ndl,
                                           float2 frag_xy,
                                           thread bool& out_hit) {
    out_hit = false;
    if (vsm_u.params.x == 0u) return 1.0f;
    uint pages_per_axis = max(vsm_u.params.y, 1u);
    uint phys_per_axis = max(vsm_u.params.z, 1u);
    uint pages_per_clipmap = pages_per_axis * pages_per_axis;

    for (uint lvl = 0u; lvl < 4u; ++lvl) {
        float4 sc = vsm_u.clipmap_vp[lvl] * float4(world_pos, 1.0f);
        if (abs(sc.w) < 1e-5f) continue;
        float3 ndc = sc.xyz / sc.w;
        float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (suv.x <= 0.01f || suv.x >= 0.99f || suv.y <= 0.01f || suv.y >= 0.99f ||
            ndc.z <= 0.0f || ndc.z >= 1.0f) {
            continue;
        }
        float2 page_f = suv * float(pages_per_axis);
        uint vx = min(pages_per_axis - 1u, uint(floor(page_f.x)));
        uint vy = min(pages_per_axis - 1u, uint(floor(page_f.y)));
        uint entry = page_table[lvl * pages_per_clipmap + vy * pages_per_axis + vx];
        if ((entry & 0x00010000u) == 0u) {
            continue;
        }
        uint phys_x = entry & 0xFFu;
        uint phys_y = (entry >> 8u) & 0xFFu;
        float inv_phys = 1.0f / float(phys_per_axis);
        float2 frac_p = fract(page_f);
        float2 atlas_uv = (float2(float(phys_x), float(phys_y)) + frac_p) * inv_phys;

        float tile_pad = 0.5f / float(max(vsm_atlas.get_width(), 1u));
        float2 tile_min = float2(float(phys_x), float(phys_y)) * inv_phys + tile_pad;
        float2 tile_max = float2(float(phys_x + 1u), float(phys_y + 1u)) * inv_phys - tile_pad;

        constexpr sampler vsm_samp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
        float lvl_bias = 0.00045f * (1.0f + float(lvl) * 0.45f);
        float bias = lvl_bias + (1.0f - clamp(ndl, 0.0f, 1.0f)) * lvl_bias * 2.2f;
        float z = ndc.z - bias;
        float texel = 1.0f / float(max(vsm_atlas.get_width(), 1u));
        float ang = fract(52.9829189f * fract(dot(floor(frag_xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
        float ca = cos(ang), sa = sin(ang);
        const float2 pcf9[9] = {
            float2( 0.0f,  0.0f),
            float2(-1.0f, -1.0f), float2( 0.0f, -1.0f), float2( 1.0f, -1.0f),
            float2(-1.0f,  0.0f),                       float2( 1.0f,  0.0f),
            float2(-1.0f,  1.0f), float2( 0.0f,  1.0f), float2( 1.0f,  1.0f)
        };
        float vis = 0.0f;
        for (int i = 0; i < 9; ++i) {
            float2 o = pcf9[i] * (texel * 1.25f);
            float2 rot = float2(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
            float2 tuv = clamp(atlas_uv + rot, tile_min, tile_max);
            vis += vsm_atlas.sample_compare(vsm_samp, tuv, z);
        }
        out_hit = true;
        return vis * (1.0f / 9.0f);
    }
    return 1.0f;
}

// ============================================================================
// Shared Fullscreen Triangle & Color Space Utilities
// ============================================================================
struct FullscreenVSOut {
    float4 position [[position]];
    float2 uv;
    float2 ndc;
};

vertex FullscreenVSOut fullscreen_vs(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    FullscreenVSOut o;
    o.position = float4(pos[vid], 0.9999f, 1.0f);
    o.ndc = pos[vid];
    o.uv = float2(pos[vid].x * 0.5f + 0.5f, 0.5f - pos[vid].y * 0.5f);
    return o;
}

static inline float3 SRGBToLinear(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c * (1.0f / 12.92f);
    float3 hi = pow(max((c + 0.055f) * (1.0f / 1.055f), float3(1e-6f)), float3(2.4f));
    return select(hi, lo, c <= float3(0.04045f));
}

static inline float3 ACESFilm(float3 color) {
    // Exact UE 5.9 PostProcessCombineLUTs.usf ExpandGamut=1.0 + BlueCorrection=0.6 + FilmToneMap
    // (TonemapCommon.ush + Scene.cpp defaults: Slope=0.88, Toe=0.55, Shoulder=0.26, BlackClip=0.0, WhiteClip=0.04)
    // Explicit row dot products avoid MSL column-major matrix construction pitfalls.
    const float3 ap1_rgb2y = float3(0.2722287168f, 0.6740817658f, 0.0536895174f);
    float3 c = max(color, float3(0.0f));
    float3 ap1 = max(float3(
        dot(float3(0.6130974f, 0.3395231f, 0.0473795f), c),
        dot(float3(0.0701937f, 0.9163539f, 0.0134524f), c),
        dot(float3(0.0206156f, 0.1095698f, 0.8698146f), c)
    ), float3(0.0f));
    float luma_ap1 = dot(ap1, ap1_rgb2y);
    if (luma_ap1 > 1e-5f) {
        float3 ch_ap1 = ap1 / luma_ap1;
        float cd2 = dot(ch_ap1 - 1.0f, ch_ap1 - 1.0f);
        float ea = (1.0f - exp2(-4.0f * cd2)) * (1.0f - exp2(-4.0f * luma_ap1 * luma_ap1));
        float3 ap1_exp = float3(
            dot(float3( 1.3704124f, -0.3292922f, -0.0636831f), ap1),
            dot(float3(-0.0834335f,  1.0970927f, -0.0108614f), ap1),
            dot(float3(-0.0257933f, -0.0986258f,  1.2036950f), ap1)
        );
        ap1 = mix(ap1, ap1_exp, ea);
    }
    ap1 = max(float3(
        dot(float3(0.9631836f, 0.0f,       0.0368164f), ap1),
        dot(float3(0.0f,       0.8984765f, 0.1015235f), ap1),
        dot(float3(0.0f,       0.0f,       1.0f),       ap1)
    ), float3(0.0f));
    float3 ap0 = max(float3(
        dot(float3( 0.6954522414f, 0.1406786965f, 0.1638690622f), ap1),
        dot(float3( 0.0447945634f, 0.8596711185f, 0.0955343182f), ap1),
        dot(float3(-0.0055258826f, 0.0040252103f, 1.0015006723f), ap1)
    ), float3(0.0f));

    // RRT Glow module (RRT_GLOW_GAIN = 0.05, RRT_GLOW_MID = 0.08)
    float mx = max(ap0.r, max(ap0.g, ap0.b));
    float mn = min(ap0.r, min(ap0.g, ap0.b));
    float sat = (max(mx, 1e-10f) - max(mn, 1e-10f)) / max(mx, 1e-2f);
    float chroma = sqrt(max(0.0f, ap0.b * (ap0.b - ap0.g) + ap0.g * (ap0.g - ap0.r) + ap0.r * (ap0.r - ap0.b)));
    float yc = (ap0.b + ap0.g + ap0.r + 1.75f * chroma) / 3.0f;
    float sx = (sat - 0.4f) / 0.2f;
    float st = max(1.0f - abs(0.5f * sx), 0.0f);
    float s_glow = 0.5f * (1.0f + sign(sx) * (1.0f - st * st));
    float glow_gain = 0.05f * s_glow;
    float added_glow = (yc <= (2.0f / 3.0f) * 0.08f) ? glow_gain : ((yc >= 2.0f * 0.08f) ? 0.0f : glow_gain * (0.08f / max(yc, 1e-5f) - 0.5f));
    ap0 *= (1.0f + added_glow);

    // Exact UE 5.9 Red Modifier (RRT_RED_SCALE = 0.82, RRT_RED_PIVOT = 0.03, RRT_RED_WIDTH = 135.0)
    float hue = (ap0.r == ap0.g && ap0.g == ap0.b) ? 0.0f : (57.2957795f * atan2(1.7320508f * (ap0.g - ap0.b), 2.0f * ap0.r - ap0.g - ap0.b));
    if (hue < 0.0f) hue += 360.0f;
    float ch = (hue > 180.0f) ? (hue - 360.0f) : hue;
    float hw_t = smoothstep(0.0f, 1.0f, 1.0f - abs(2.0f * ch / 135.0f));
    ap0.r += (hw_t * hw_t) * sat * (0.03f - ap0.r) * (1.0f - 0.82f);

    // AP1 working space + Pre-desaturate (0.96)
    float3 v = max(float3(
        dot(float3( 1.4514393161f, -0.2365107469f, -0.2149285693f), ap0),
        dot(float3(-0.0765537734f,  1.1762296998f, -0.0996759264f), ap0),
        dot(float3( 0.0083161484f, -0.0060324498f,  0.9977163014f), ap0)
    ), float3(0.0f));
    float y_rrt = dot(v, ap1_rgb2y);
    v = max(mix(float3(y_rrt), v, 0.96f), float3(1e-6f));

    // UE 5.9 log10 sigmoid film curve (anchored at InMatch=0.18 -> OutMatch=0.18)
    const float kFilmSlope = 0.88f;
    const float kFilmToe = 0.55f;
    const float kFilmShoulder = 0.26f;
    const float kFilmWhiteClip = 0.04f;
    const float kToeScale = 1.0f - kFilmToe; // 0.45
    const float kShoulderScale = 1.0f + kFilmWhiteClip - kFilmShoulder; // 0.78
    const float kToeMatch = -0.39051212f;
    const float kStraightMatch = (1.0f - kFilmToe) / kFilmSlope - kToeMatch; // 0.90187576
    const float kShoulderMatch = kFilmShoulder / kFilmSlope - kStraightMatch; // -0.60642121

    float3 lc = log10(v);
    float3 sc = kFilmSlope * (lc + kStraightMatch);
    float3 tc = (2.0f * kToeScale) / (1.0f + exp((-2.0f * kFilmSlope / kToeScale) * (lc - kToeMatch)));
    float3 shc = (1.0f + kFilmWhiteClip) - (2.0f * kShoulderScale) / (1.0f + exp((2.0f * kFilmSlope / kShoulderScale) * (lc - kShoulderMatch)));
    tc = select(sc, tc, lc < kToeMatch);
    shc = select(sc, shc, lc > kShoulderMatch);
    float3 t = saturate((lc - kToeMatch) / (kShoulderMatch - kToeMatch));
    // ShoulderMatch (-0.6064) < ToeMatch (-0.3905), so invert t per TonemapCommon.ush line 216
    t = 1.0f - t;
    t = (3.0f - 2.0f * t) * t * t;
    float3 tone = mix(tc, shc, t);

    // Post-desaturate (0.93) + uncorrect blue + AP1 -> sRGB
    float y_odt = dot(tone, ap1_rgb2y);
    tone = max(mix(float3(y_odt), tone, 0.93f), float3(0.0f));
    tone = max(float3(
        dot(float3( 1.0392249f,  0.0000009f, -0.0392226f), tone),
        dot(float3(-0.0000002f,  1.1221981f, -0.1222006f), tone),
        dot(float3( 0.0f,        0.0f,        0.9999998f), tone)
    ), float3(0.0f));
    return clamp(float3(
        dot(float3( 1.7050510f, -0.6217921f, -0.0832589f), tone),
        dot(float3(-0.1302564f,  1.1408047f, -0.0105483f), tone),
        dot(float3(-0.0240034f, -0.1289690f,  1.1529723f), tone)
    ), 0.0f, 1.0f);
}

static inline float3 ReconstructWorldPos(float2 uv, float depth, constant GpuFrameConstants& frame) {
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 clip = float4(ndc, depth, 1.0f);
    float4 wp = frame.inv_view_proj * clip;
    return wp.xyz / max(abs(wp.w), 1e-5f);
}

static inline float3 RgbToYCoCg(float3 c) {
    float y  =  0.25f * c.r + 0.5f * c.g + 0.25f * c.b;
    float co =  0.5f  * c.r              - 0.5f  * c.b;
    float cg = -0.25f * c.r + 0.5f * c.g - 0.25f * c.b;
    return float3(y, co, cg);
}

static inline float3 YCoCgToRgb(float3 ycc) {
    float t = ycc.x - ycc.z;
    return float3(t + ycc.y, ycc.x + ycc.z, t - ycc.y);
}

// ============================================================================
// Pass 2: Hybrid HDR MRT Geometry Pass (Sky + PBR + Custom Materials)
//   RT0 (RGBA16Float): Linear HDR radiance
//   RT1 (RGBA8Unorm):  World normal * 0.5 + 0.5 (xyz) + roughness (w); 0 = sky
//   (Motion vectors are computed once/pixel via exact Depth32Float reprojection in Pass 6!)
// ============================================================================
struct PbrMRTOut {
    float4 hdr_color    [[color(0)]];
    float4 normal_rough [[color(1)]];
};

static inline float CloudHash2(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

static inline float CloudValueNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = CloudHash2(i);
    float b = CloudHash2(i + float2(1.0f, 0.0f));
    float c = CloudHash2(i + float2(0.0f, 1.0f));
    float d = CloudHash2(i + float2(1.0f, 1.0f));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

static inline float CloudFbm(float2 uv) {
    float v = 0.0f;
    float amp = 0.52f;
    for (int o = 0; o < 4; ++o) {
        v += amp * CloudValueNoise(uv);
        uv = uv * 2.07f + float2(13.7f, 7.3f);
        amp *= 0.48f;
    }
    return v;
}

static inline float3 EvaluatePhysicalSkyRadiance(float3 dir,
                                                 constant GpuFrameConstants& frame,
                                                 bool include_clouds,
                                                 bool include_sun_disk) {
    float3 sun_dir = normalize(frame.sun_dir.xyz);
    float sun_elev = clamp(sun_dir.z, -0.15f, 1.0f);
    float view_elev = max(dir.z, 0.0f);

    // Physical single-scattering Rayleigh + Henyey-Greenstein Mie SkyAtmosphere
    const float3 beta_R = float3(5.8e-3f, 13.5e-3f, 33.1e-3f);
    const float  beta_M = 21.0e-3f;
    float opt_view = 1.0f / (view_elev + 0.085f);
    float opt_sun  = 1.0f / (max(sun_elev, 0.03f) + 0.14f);

    float cos_theta = dot(dir, sun_dir);
    float rayleigh_phase = 0.75f * (1.0f + cos_theta * cos_theta);
    const float g = 0.78f;
    float g2 = g * g;
    float mie_phase = (1.0f - g2) / max(4.0f * 3.14159265f * pow(max(1.0f + g2 - 2.0f * g * cos_theta, 1e-3f), 1.5f), 1e-4f);

    float3 tau_sun = exp(-(beta_R * 22.0f + float3(beta_M * 6.0f)) * opt_sun);
    float3 tau_view = exp(-(beta_R * 18.0f + float3(beta_M * 4.5f)) * opt_view);
    float3 scatter_R = beta_R * 26.0f * rayleigh_phase * (1.0f - tau_view);
    float3 scatter_M = float3(beta_M * 2.4f) * (0.35f + mie_phase * 2.2f) * (1.0f - exp(-beta_M * 6.5f * opt_view));

    float3 sun_radiance = frame.sun_color.rgb * mix(float3(1.15f, 0.65f, 0.35f), float3(1.0f), smoothstep(0.0f, 0.35f, sun_elev));
    float3 sky = (scatter_R + scatter_M) * tau_sun * sun_radiance * 1.15f;
    // Soft horizon luminance floor + sky tint
    float horizon_haze = pow(1.0f - view_elev, 4.5f);
    sky += frame.sky_color.rgb * (0.14f + 0.28f * horizon_haze) * max(sun_elev + 0.22f, 0.12f);

    // Crisp solar disk + Mie aureole
    if (include_sun_disk) {
        float sun_cos = max(cos_theta, 0.0f);
        float aureole = pow(sun_cos, 16.0f) * 0.18f + pow(sun_cos, 512.0f) * 3.8f;
        sky += sun_radiance * tau_sun * aureole * smoothstep(-0.04f, 0.04f, dir.z);
    }

    // Procedural Ray-Marched 3D FBM Volumetric Clouds (r.VolumetricClouds=1, bit 8 = 256u)
    if (include_clouds && (uint(frame.jitter_params.w) & 256u) != 0u && dir.z > 0.045f) {
        float cloud_t = 180000.0f / max(dir.z, 0.06f);
        float2 wind = float2(frame.camera_pos.w * 0.008f, frame.camera_pos.w * 0.003f);
        float2 base_uv = (frame.camera_pos.xy + dir.xy * cloud_t) * 0.0000038f + wind;
        float accum_a = 0.0f;
        float3 accum_c = float3(0.0f);
        for (int s = 0; s < 4; ++s) {
            float layer_scale = 1.0f + float(s) * 0.12f;
            float n = CloudFbm(base_uv * layer_scale + float2(float(s) * 0.19f, float(s) * 0.11f));
            float dens = smoothstep(0.54f, 0.78f, n) * 0.34f;
            if (dens > 0.002f) {
                float sun_n = CloudFbm(base_uv * layer_scale + sun_dir.xy * 0.08f);
                float light_t = exp(-smoothstep(0.45f, 0.80f, sun_n) * 1.4f);
                float powder = 1.0f - exp(-dens * 4.5f);
                float hg = 0.35f + 0.65f * pow(max(cos_theta, 0.0f), 6.0f);
                float3 c_lit = mix(frame.sky_color.rgb * 0.52f, sun_radiance * (0.95f + 0.35f * hg), light_t * (0.55f + 0.45f * powder));
                accum_c += (1.0f - accum_a) * c_lit * dens;
                accum_a += (1.0f - accum_a) * dens;
            }
        }
        float horizon_fade = smoothstep(0.045f, 0.24f, dir.z);
        sky = mix(sky, accum_c / max(accum_a, 1e-3f), clamp(accum_a * horizon_fade * 0.65f, 0.0f, 0.68f));
    }

    if (dir.z < 0.0f) {
        float3 warm_ground = float3(0.26f, 0.26f, 0.22f) + sun_radiance * (max(sun_elev, 0.0f) * 0.16f);
        float3 deep_ground = float3(0.11f, 0.13f, 0.12f);
        float3 ground_col = mix(warm_ground, deep_ground, clamp(-dir.z * 2.5f, 0.0f, 1.0f));
        sky = mix(sky, ground_col, smoothstep(0.0f, -0.14f, dir.z));
    }
    return max(sky, float3(0.0f));
}

static inline float3 CubemapFaceDir(uint face, float2 uv) {
    if (face == 0u) return normalize(float3( 1.0f, -uv.y, -uv.x));
    if (face == 1u) return normalize(float3(-1.0f, -uv.y,  uv.x));
    if (face == 2u) return normalize(float3( uv.x,  1.0f,  uv.y));
    if (face == 3u) return normalize(float3( uv.x, -1.0f, -uv.y));
    if (face == 4u) return normalize(float3( uv.x, -uv.y,  1.0f));
    return normalize(float3(-uv.x, -uv.y, -1.0f));
}

static inline float2 Hammersley2D(uint i, uint N) {
    return float2(float(i) / float(N), float(reverse_bits(i)) * 2.3283064365386963e-10f);
}

static inline float3 ImportanceSampleGGX(float2 xi, float3 N, float rough) {
    float a = rough * rough;
    float phi = 6.2831853f * xi.x;
    float cosTheta = sqrt(clamp((1.0f - xi.y) / max(1.0f + (a * a - 1.0f) * xi.y, 1e-5f), 0.0f, 1.0f));
    float sinTheta = sqrt(max(1.0f - cosTheta * cosTheta, 0.0f));
    float3 H_tan = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    float3 up = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    return normalize(T * H_tan.x + B * H_tan.y + N * H_tan.z);
}

static inline float G_SmithIBL(float ndv, float ndl, float rough) {
    float a = rough;
    float k = (a * a) * 0.5f;
    float gv = ndv / max(ndv * (1.0f - k) + k, 1e-5f);
    float gl = ndl / max(ndl * (1.0f - k) + k, 1e-5f);
    return gv * gl;
}

static inline float3 FresnelSchlickRoughness(float cosTheta, float3 F0, float rough) {
    return F0 + (max(float3(1.0f - rough), F0) - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

static inline float3 MultiBounceAO(float ao, float3 albedo) {
    float3 a =  2.0404f * albedo - 0.3324f;
    float3 b = -4.7951f * albedo + 0.6417f;
    float3 c =  2.7552f * albedo + 0.6903f;
    return max(float3(ao), ((ao * a + b) * ao + c) * ao);
}

kernel void generate_brdf_lut_kernel(
    texture2d<float, access::write> out_lut [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_lut.get_width();
    uint h = out_lut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float ndv = max((float(gid.x) + 0.5f) / float(w), 0.01f);
    float rough = max((float(gid.y) + 0.5f) / float(h), 0.02f);
    float3 V = float3(sqrt(max(1.0f - ndv * ndv, 0.0f)), 0.0f, ndv);
    float3 N = float3(0.0f, 0.0f, 1.0f);
    float A = 0.0f;
    float B = 0.0f;
    const uint kSamples = 64u;
    for (uint i = 0u; i < kSamples; ++i) {
        float2 xi = Hammersley2D(i, kSamples);
        float3 H = ImportanceSampleGGX(xi, N, rough);
        float3 L = normalize(2.0f * dot(V, H) * H - V);
        float ndl = max(L.z, 0.0f);
        float ndh = max(H.z, 0.0f);
        float vdh = max(dot(V, H), 0.0f);
        if (ndl > 0.0f) {
            float G = G_SmithIBL(ndv, ndl, rough);
            float G_vis = (G * vdh) / max(ndh * ndv, 1e-4f);
            float Fc = pow(1.0f - vdh, 5.0f);
            A += (1.0f - Fc) * G_vis;
            B += Fc * G_vis;
        }
    }
    A *= (1.0f / float(kSamples));
    B *= (1.0f / float(kSamples));
    out_lut.write(float4(A, B, 0.0f, 1.0f), gid);
}

kernel void bake_sky_cubemap_mip0_kernel(
    constant GpuFrameConstants& frame [[buffer(0)]],
    texture2d_array<float, access::write> out_cube [[texture(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint w = out_cube.get_width();
    uint h = out_cube.get_height();
    if (gid.x >= w || gid.y >= h || gid.z >= 6u) return;
    float2 uv = (float2(gid.xy) + 0.5f) / float2(float(w), float(h)) * 2.0f - 1.0f;
    float3 dir = CubemapFaceDir(gid.z, uv);
    float3 rad = min(EvaluatePhysicalSkyRadiance(dir, frame, true, false), float3(6.0f));
    out_cube.write(float4(rad, 1.0f), gid.xy, gid.z);
}

kernel void prefilter_ibl_cubemap_kernel(
    texturecube<float, access::sample> src_cube [[texture(0)]],
    texture2d_array<float, access::write> dst_mip [[texture(1)]],
    constant float4& prefilter_params [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint w = dst_mip.get_width();
    uint h = dst_mip.get_height();
    if (gid.x >= w || gid.y >= h || gid.z >= 6u) return;
    float2 uv = (float2(gid.xy) + 0.5f) / float2(float(w), float(h)) * 2.0f - 1.0f;
    float3 N = CubemapFaceDir(gid.z, uv);
    float3 R = N;
    float3 V = R;
    float rough = clamp(prefilter_params.x, 0.04f, 1.0f);
    constexpr sampler cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    float3 accum = float3(0.0f);
    float total_w = 0.0f;
    const uint kSamples = 32u;
    for (uint i = 0u; i < kSamples; ++i) {
        float2 xi = Hammersley2D(i, kSamples);
        float3 H = ImportanceSampleGGX(xi, N, rough);
        float3 L = normalize(2.0f * dot(V, H) * H - V);
        float ndl = max(dot(N, L), 0.0f);
        if (ndl > 0.0f) {
            accum += src_cube.sample(cube_samp, L, level(0.0f)).rgb * ndl;
            total_w += ndl;
        }
    }
    float3 col = (total_w > 1e-4f) ? (accum / total_w) : src_cube.sample(cube_samp, N, level(0.0f)).rgb;
    dst_mip.write(float4(col, 1.0f), gid.xy, gid.z);
}

fragment PbrMRTOut sky_atmosphere_fs(FullscreenVSOut in [[stage_in]],
                                     constant GpuFrameConstants& frame [[buffer(0)]]) {
    float4 far_p = frame.inv_view_proj * float4(in.ndc, 1.0f, 1.0f);
    float3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5f);
    float3 dir = normalize(world_far - frame.camera_pos.xyz);

    float3 sky = EvaluatePhysicalSkyRadiance(dir, frame, true, true);
    float sky_exp_adj = exp2(-clamp(frame.sky_color.w, -2.0f, 2.0f) * 0.45f);
    PbrMRTOut o;
    o.hdr_color = float4(max(sky * sky_exp_adj, float3(0.0f)), 1.0f);
    o.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
    return o;
}

struct PbrVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float4 world_tangent;
    float2 uv;
    float4 color;
};

vertex PbrVSOut pbr_vs(device const GpuVertex* verts [[buffer(0)]],
                       constant GpuFrameConstants& frame [[buffer(1)]],
                       constant GpuDrawUniforms& draw [[buffer(2)]],
                       uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    float3x3 nmat = float3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);
    float3 ln = normalize(UnpackNormal(v.normal));
    float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
    float4 clip = frame.view_proj * wp;
    PbrVSOut o;
    o.position = clip;
    o.position.xy += frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = normalize(nmat * ln);
    o.world_tangent = (abs(lt.w) > 0.5f) ? float4(normalize(nmat * lt.xyz), lt.w) : float4(0.0f);
    o.uv = float2(v.u, v.v);
    o.color = float4(v.color) * (1.0f / 255.0f);
    return o;
}

vertex PbrVSOut pbr_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                 constant GpuFrameConstants& frame [[buffer(1)]],
                                 constant GpuDrawUniforms& draw [[buffer(2)]],
                                 device const float4x4* instance_models [[buffer(3)]],
                                 uint vid [[vertex_id]],
                                 uint iid [[instance_id]]) {
    GpuVertex v = verts[vid];
    float4x4 m = instance_models[iid];
    float4 wp = m * float4(float3(v.pos), 1.0f);
    float3x3 nmat = float3x3(m[0].xyz, m[1].xyz, m[2].xyz);
    float3 ln = normalize(UnpackNormal(v.normal));
    float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
    float4 clip = frame.view_proj * wp;
    PbrVSOut o;
    o.position = clip;
    o.position.xy += frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = normalize(nmat * ln);
    o.world_tangent = (abs(lt.w) > 0.5f) ? float4(normalize(nmat * lt.xyz), lt.w) : float4(0.0f);
    o.uv = float2(v.u, v.v);
    o.color = float4(v.color) * (1.0f / 255.0f);
    return o;
}

static inline float D_GGX(float ndh, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / max(3.14159265f * d * d, 1e-5f);
}

static inline float G_Smith(float ndv, float ndl, float rough) {
    float r = rough + 1.0f;
    float k = (r * r) * 0.125f;
    float gv = ndv / max(ndv * (1.0f - k) + k, 1e-5f);
    float gl = ndl / max(ndl * (1.0f - k) + k, 1e-5f);
    return gv * gl;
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

static inline float SampleCascadeShadowPCF(depth2d_array<float> shadow_arr,
                                           constant GpuFrameConstants& frame,
                                           float3 world_pos, float3 world_normal, float dist_cm, float ndl, float2 frag_xy) {
    if (frame.shadow_params.x < 0.5f) return 1.0f;
    uint cidx = 2u;
    if (dist_cm < frame.cascade_splits.x) cidx = 0u;
    else if (dist_cm < frame.cascade_splits.y) cidx = 1u;

    // Slope-scaled normal-offset shadow bias eliminates grazing-angle moire on large flat water/terrain planes
    float texel_cm = (cidx == 0u) ? 2.5f : ((cidx == 1u) ? 9.5f : 32.0f);
    float slope_n = 0.75f + 1.5f * (1.0f - clamp(ndl, 0.0f, 1.0f));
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
    float cascade_bias_scale = (cidx == 0u) ? 0.55f : ((cidx == 1u) ? 0.85f : 1.35f);
    float bias = (frame.shadow_params.y + (1.0f - clamp(ndl, 0.0f, 1.0f)) * frame.shadow_params.y * 1.8f) * cascade_bias_scale;
    float z = ndc.z - bias;
    float radius = frame.shadow_params.z * ((cidx == 0u) ? 2.4f : ((cidx == 1u) ? 2.0f : 1.6f));
    float ang = fract(52.9829189f * fract(dot(floor(frag_xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
    float ca = cos(ang), sa = sin(ang);
    const float2 poisson[16] = {
        float2(-0.94201624f, -0.39906216f), float2( 0.94558609f, -0.76890725f),
        float2(-0.09418410f, -0.92938870f), float2( 0.34495938f,  0.29387760f),
        float2(-0.91588581f,  0.45771432f), float2(-0.81544232f, -0.87912464f),
        float2(-0.38277543f,  0.27676845f), float2( 0.97484398f,  0.75648379f),
        float2( 0.44323325f, -0.97511554f), float2( 0.53742981f, -0.47373420f),
        float2(-0.26496911f, -0.41893023f), float2( 0.79197514f,  0.19090188f),
        float2(-0.24188840f,  0.99706507f), float2(-0.81409955f,  0.91437590f),
        float2( 0.19984126f,  0.78641367f), float2( 0.14383161f, -0.14100790f)
    };
    float vis = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float2 p = poisson[i];
        float2 rot = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        vis += shadow_arr.sample_compare(shadow_samp, uv + rot * radius, cidx, z);
    }
    return vis * (1.0f / 16.0f);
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
                                         constant PointShadowGpuUniforms& psu,
                                         uint slot, float3 world_pos, float3 light_pos, float radius) {
    if (slot >= 4u) return 1.0f;
    float3 dvec = world_pos - light_pos;
    float3 ad = abs(dvec);
    float z_eye = max(ad.x, max(ad.y, ad.z));
    float near_z = max(psu.near_far_cnt.x, 1.0f);
    float far_z = max(radius, near_z + 1.0f);
    if (z_eye <= near_z || z_eye >= far_z) return 1.0f;
    float z_ndc = (far_z / (far_z - near_z)) - (far_z * near_z / (far_z - near_z)) / z_eye;
    float z_cmp = clamp(z_ndc - psu.near_far_cnt.y, 0.0f, 1.0f);
    constexpr sampler psamp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float spread = z_eye * 0.008f;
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
    // Clip quad to upper hemisphere z >= 0 (max 5 output vertices)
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

    // Orthonormal tangent basis aligned to V projected onto N's plane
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

    // Analytical GGX LTC inverse transform fit (Hill/Heitz grazing shear + roughness dilation)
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

static inline PbrMRTOut EvaluatePbrShading(
    PbrVSOut in,
    constant GpuFrameConstants& frame,
    constant GpuDrawUniforms& draw,
    device const GpuClusteredLight* clustered_lights,
    device const uint2* cluster_grid,
    device const uint* cluster_indices,
    uint4 cluster_info,
    device const uint* vsm_page_table,
    constant VsmGpuUniforms& vsm_u,
    constant PointShadowGpuUniforms& point_shadow_u,
    constant SurfaceCacheGpuUniforms& surface_cache_u,
    texture2d<float> albedo_tex,
    depth2d_array<float> shadow_arr,
    texture2d<float> normal_tex,
    texture2d<float> rough_tex,
    depth2d_array<float> local_shadow_arr,
    texture2d<float> scene_color_tex,
    depth2d<float> scene_depth_tex,
    depth2d<float> vsm_atlas_tex,
    texturecube<float> sky_ibl_cubemap,
    texture2d<float> brdf_lut,
    depthcube_array<float> point_shadow_arr,
    texture3d<float> probe_sh0_tex,
    texture3d<float> probe_sh1_tex,
    texture3d<float> probe_sh2_tex,
    texture3d<float> probe_sh3_tex,
    sampler linear_samp) {
    float3 to_cam = frame.camera_pos.xyz - in.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4f);

    bool is_particle = (draw.material_flags.z > 3.5f);
    bool is_foliage = (draw.material_flags.z > 2.5f && draw.material_flags.z < 3.5f);
    bool is_hair = (draw.material_flags.z > 1.5f && draw.material_flags.z < 2.5f);
    bool is_water = (draw.material_flags.z > 0.5f && draw.material_flags.z < 1.5f);

    float3 T_hair = normalize(in.world_normal);
    float3 N = T_hair;
    if (is_hair) {
        // Construct view-facing cylindrical strand normal perpendicular to strand tangent
        float3 n_perp = V - T_hair * dot(V, T_hair);
        float n_len2 = dot(n_perp, n_perp);
        N = (n_len2 > 1e-6f) ? (n_perp * rsqrt(n_len2)) : float3(0.0f, 0.0f, 1.0f);
    } else {
        if (dot(N, V) < -0.05f) N = -N;
        if (draw.material_flags.x > 0.5f) {
            float3 nm = normal_tex.sample(linear_samp, in.uv).xyz * 2.0f - 1.0f;
            if (dot(nm, nm) > 1e-4f) {
                if (abs(in.world_tangent.w) > 0.5f) {
                    float3 T = in.world_tangent.xyz - N * dot(in.world_tangent.xyz, N);
                    float tlen = dot(T, T);
                    if (tlen > 1e-8f) {
                        T *= rsqrt(tlen);
                        float3 B = cross(N, T) * in.world_tangent.w;
                        N = normalize(T * nm.x + B * nm.y + N * nm.z);
                    } else {
                        N = PerturbNormalScreenSpace(N, in.world_pos, in.uv, nm);
                    }
                } else {
                    N = PerturbNormalScreenSpace(N, in.world_pos, in.uv, nm);
                }
            }
        }
        if (is_water) {
            float t = frame.camera_pos.w;
            float2 wp2 = in.world_pos.xy;
            float w1 = sin(wp2.x * 0.032f + t * 1.9f) * cos(wp2.y * 0.027f - t * 1.4f);
            float w2 = sin((wp2.x * 0.8f + wp2.y * 0.6f) * 0.075f - t * 2.8f);
            float w3 = cos((wp2.x * 0.5f - wp2.y * 0.9f) * 0.16f + t * 3.9f);
            float w4 = sin((wp2.x + wp2.y * 1.3f) * 0.34f - t * 5.2f);
            float nx = w1 * 0.028f + w2 * 0.018f + w3 * 0.011f + w4 * 0.006f;
            float ny = (w1 - w2) * 0.022f - w3 * 0.012f + w4 * 0.006f;
            N = normalize(N + float3(nx, ny, 0.0f));
        }
    }

    float ndv = max(dot(N, V), 0.001f);

    float4 tex_c = (draw.material_params.w > 0.5f) ? albedo_tex.sample(linear_samp, in.uv) : float4(1.0f);
    if (draw.extra_params.x > 0.0f && tex_c.a < draw.extra_params.x) discard_fragment();
    float3 tex_lin = SRGBToLinear(tex_c.rgb);
    float3 vcol_lin = SRGBToLinear(in.color.rgb);
    float3 tint_col = clamp(draw.base_color.rgb, 0.0f, 3.5f);
    float3 albedo;
    if (draw.material_flags.w < 0.5f) {
        // Material does NOT read VertexColor (e.g. M_RGB, M_Normal_RGB, M_Height_RGB_Rough, M_Solid)
        albedo = tex_lin * tint_col;
    } else if (draw.material_flags.w > 1.5f && draw.material_params.w > 0.5f) {
        // Detail-modulator ground/course material: preserves vertex color and modulates crisp texture contrast around 1.0
        float tlum = dot(tex_c.rgb, float3(0.2126f, 0.7152f, 0.0722f));
        float mod_f = clamp(1.0f + (tlum - 0.45f) * 0.65f, 0.68f, 1.32f);
        float3 chroma = clamp(tex_c.rgb / max(tlum, 0.08f), float3(0.75f), float3(1.25f));
        albedo = vcol_lin * mix(float3(1.0f), chroma, 0.25f) * mod_f * tint_col;
    } else if (draw.material_flags.w > 1.5f) {
        // Custom resident vertex-color curve (matches M_Resident pow(Tint, 2.15) on sRGB-authored vertex colors)
        albedo = pow(vcol_lin, float3(2.0f)) * tint_col;
    } else {
        // Standard VertexColor * Texture * BaseColor (includes WarmBalance on Velvet/Pelage coats)
        albedo = vcol_lin * tex_lin * tint_col;
    }
    float alpha = (draw.base_color.a > 0.99f) ? 1.0f : clamp(tex_c.a * draw.base_color.a, 0.0f, 1.0f);

    // Soft radial / textured HDR emissive particle sprite & ribbon with soft-particle depth fade
    if (is_particle) {
        float rad = length(in.uv * 2.0f - 1.0f);
        float radial_soft = smoothstep(1.0f, 0.12f, rad);
        float soft = (draw.material_params.w > 0.5f) ? clamp(tex_c.a * mix(0.65f, 1.0f, radial_soft), 0.0f, 1.0f) : radial_soft;
        float depth_fade = 1.0f;
        float fade_cm = draw.material_params.z;
        if (fade_cm > 0.5f && scene_depth_tex.get_width() > 1u) {
            float2 sdims = float2(scene_depth_tex.get_width(), scene_depth_tex.get_height());
            float2 suv = clamp(in.position.xy / max(sdims, float2(1.0f)), float2(0.001f), float2(0.999f));
            float scene_d = scene_depth_tex.sample(linear_samp, suv);
            if (scene_d < 0.9999f) {
                float2 ndc_xy = float2(suv.x * 2.0f - 1.0f, 1.0f - suv.y * 2.0f);
                float4 s_clip = frame.inv_view_proj * float4(ndc_xy, scene_d, 1.0f);
                float3 s_world = s_clip.xyz / max(abs(s_clip.w), 1e-6f);
                float scene_dist = length(s_world - frame.camera_pos.xyz);
                depth_fade = clamp((scene_dist - dist_cm) / fade_cm, 0.0f, 1.0f);
            }
        }
        float out_alpha = clamp(in.color.a * draw.base_color.a * soft * depth_fade, 0.0f, 1.0f);
        if (out_alpha <= 0.01f) discard_fragment();
        PbrMRTOut po;
        po.hdr_color = float4(albedo * (1.8f + 1.4f * soft), out_alpha);
        po.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return po;
    }

    // Anti-reflective clear viewing glass: single front face only, crisp refraction + HDR sky cubemap Fresnel glint
    if (!is_water && !is_hair && !is_foliage && draw.base_color.a < 0.30f) {
        if (dot(N, V) < 0.0f) discard_fragment();
        float fresnel = pow(1.0f - ndv, 5.0f);
        constexpr sampler glass_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        float3 glass_refl = min(sky_ibl_cubemap.sample(glass_cube_samp, reflect(-V, N), level(0.5f)).rgb, float3(1.8f)) * 0.52f;
        if (scene_color_tex.get_width() > 1u) {
            float2 sdims = float2(scene_color_tex.get_width(), scene_color_tex.get_height());
            float2 suv = in.position.xy / max(sdims, float2(1.0f));
            float2 refr_off = clamp(N.xy * 0.004f * (1.0f - ndv), float2(-0.01f), float2(0.01f));
            float2 ruv = clamp(suv + refr_off, float2(0.001f), float2(0.999f));
            float rdepth = scene_depth_tex.sample(linear_samp, ruv);
            if (rdepth < in.position.z) ruv = clamp(suv, float2(0.001f), float2(0.999f));
            float3 refr_col = scene_color_tex.sample(linear_samp, ruv).rgb;
            float3 glass_tint = mix(float3(1.0f), clamp(albedo, float3(0.85f), float3(1.0f)), 0.05f);
            float refl_w = clamp(0.02f + fresnel * 0.26f, 0.015f, 0.28f);
            PbrMRTOut go;
            go.hdr_color = float4(mix(refr_col * glass_tint, glass_refl, refl_w), 1.0f);
            go.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return go;
        }
        PbrMRTOut go;
        go.hdr_color = float4(glass_refl * (0.28f + 0.55f * fresnel), clamp(alpha * 0.30f + fresnel * 0.22f, 0.008f, 0.24f));
        go.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return go;
    }

    float wet = clamp(draw.material_params.z, 0.0f, 1.0f);
    float base_rough = draw.material_params.x;
    float metallic = clamp(draw.material_params.y, 0.0f, 1.0f);
    float mat_ao = 1.0f;
    if (draw.material_flags.y > 3.5f) {
        // Packed RM (R=Roughness, G=Metallic)
        float2 rm = rough_tex.sample(linear_samp, in.uv).rg;
        base_rough = clamp(rm.r, 0.20f, 0.98f);
        metallic = clamp(rm.g, 0.0f, 0.90f);
    } else if (draw.material_flags.y > 2.5f) {
        // Packed ORM (R=AO, G=Roughness, B=Metallic)
        float3 orm = rough_tex.sample(linear_samp, in.uv).rgb;
        mat_ao = clamp(orm.r, 0.15f, 1.0f);
        base_rough = clamp(orm.g, 0.20f, 0.98f);
        metallic = clamp(orm.b, 0.0f, 0.90f);
    } else if (draw.material_flags.y > 1.5f) {
        // Packed MRA (R=Metallic, G=Roughness, B=AO); brushed satin finish avoiding mirror-chrome artifacts
        float3 mra = rough_tex.sample(linear_samp, in.uv).rgb;
        float met_scale = (draw.material_params.y > 0.01f) ? draw.material_params.y : 0.38f;
        metallic = clamp(mra.r * met_scale, 0.0f, 0.55f);
        base_rough = clamp(max(mra.g, 0.36f), 0.36f, 0.98f);
        mat_ao = clamp(mra.b, 0.15f, 1.0f);
    } else if (draw.material_flags.y > 0.5f) {
        base_rough = clamp(rough_tex.sample(linear_samp, in.uv).g, 0.16f, 0.98f);
    }
    albedo *= mix(1.0f, mat_ao, 0.55f);
    float rough = clamp(mix(base_rough, 0.14f, is_water ? 0.92f : wet), 0.05f, 0.98f);
    float3 F0 = mix(float3(0.04f), albedo, metallic);

    // Directional Sun Light + VSM / 3-Cascade PCF soft shadows
    float3 L = normalize(frame.sun_dir.xyz);
    float3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0f);
    float ndh = max(dot(N, H), 0.0f);
    float vdh = max(dot(V, H), 0.0f);
    float3 F = F0 + (1.0f - F0) * pow(1.0f - vdh, 5.0f);
    float D = D_GGX(ndh, rough);
    float G = G_Smith(ndv, ndl, rough);
    float3 spec = (D * G * F) / max(4.0f * ndv * ndl, 0.001f);
    // Kulla-Conty Multi-Scattering GGX energy compensation (prevents dark rough metals)
    float2 brdf_ms = brdf_lut.sample(linear_samp, float2(clamp(ndv, 0.01f, 0.99f), clamp(rough, 0.02f, 0.99f))).rg;
    float Ess = clamp(brdf_ms.x + brdf_ms.y, 0.05f, 1.0f);
    float Ems = max(1.0f - Ess, 0.0f);
    float3 Favg = F0 + (1.0f - F0) / 21.0f;
    float3 FmsEms = (Ems * Favg) / max(float3(1.0f) - Favg * Ems, float3(0.05f));
    spec *= (1.0f + FmsEms);
    float3 kD = (1.0f - F) * (1.0f - metallic);
    // Optional energy-conserving Clear-Coat BRDF lobe driven by wet / clearcoat parameter
    float3 coat_spec = float3(0.0f);
    float coat_trans = 1.0f;
    if (!is_water && !is_hair && wet > 0.02f) {
        float coat_rough = clamp(mix(0.22f, 0.05f, wet), 0.04f, 0.35f);
        float F_coat = (0.04f + 0.96f * pow(1.0f - vdh, 5.0f)) * wet;
        float D_coat = D_GGX(ndh, coat_rough);
        float G_coat = G_Smith(ndv, ndl, coat_rough);
        coat_spec = float3((D_coat * G_coat * F_coat) / max(4.0f * ndv * ndl, 0.001f));
        coat_trans = 1.0f - F_coat;
    }
    float3 radiance = frame.sun_color.rgb * frame.sun_dir.w * 1.35f;
    float shadow = 1.0f;
    bool vsm_hit = false;
    if (vsm_u.params.x != 0u && frame.shadow_params.x > 0.5f) {
        shadow = SampleVirtualShadowMap(vsm_atlas_tex, vsm_page_table, vsm_u, in.world_pos, ndl, in.position.xy, vsm_hit);
    }
    if (!vsm_hit) {
        shadow = SampleCascadeShadowPCF(shadow_arr, frame, in.world_pos, N, dist_cm, ndl, in.position.xy);
    }
    float3 color;
    if (is_hair) {
        // Kajiya-Kay / Marschner Dual-Highlight Hair Strand BSDF:
        // R (primary specular shifted +0.06 along T), TRT (colored shifted -0.10 along T), TT backlit transmission
        float3 T_r = normalize(T_hair + N * 0.06f);
        float3 T_trt = normalize(T_hair - N * 0.10f);
        float dot_th_r = clamp(dot(T_r, H), -1.0f, 1.0f);
        float dot_th_trt = clamp(dot(T_trt, H), -1.0f, 1.0f);
        float sin_th_r = sqrt(max(1.0f - dot_th_r * dot_th_r, 1e-4f));
        float sin_th_trt = sqrt(max(1.0f - dot_th_trt * dot_th_trt, 1e-4f));
        float sin_tl = sqrt(max(1.0f - clamp(dot(T_hair, L), -1.0f, 1.0f) * clamp(dot(T_hair, L), -1.0f, 1.0f), 1e-4f));

        float3 lobe_R = float3(pow(sin_th_r, mix(88.0f, 18.0f, rough)) * 0.55f);
        float3 lobe_TRT = albedo * (pow(sin_th_trt, mix(36.0f, 8.0f, rough)) * 0.85f);
        float back_tt = pow(clamp(dot(V, -L), 0.0f, 1.0f), 4.0f) * sin_tl;
        float3 lobe_TT = sqrt(max(albedo, float3(0.01f))) * (back_tt * 0.35f);
        float3 hair_diff = albedo * ((sin_tl * 0.65f + 0.15f) / 3.14159265f);
        color = (hair_diff + lobe_R + lobe_TRT + lobe_TT) * radiance * mix(0.06f, 1.0f, shadow);
    } else {
        color = ((kD * albedo / 3.14159265f + spec) * coat_trans + coat_spec) * radiance * ndl * shadow;
    }

    // Point Lights (with optional 512x512x6 omnidirectional shadow cubemaps)
    uint pl_cnt = (cluster_info.x == 0u) ? min(uint(frame.post_params.w), 16u) : 0u;
    uint pt_shadow_cnt = min(uint(point_shadow_u.near_far_cnt.z), 4u);
    for (uint i = 0; i < pl_cnt; ++i) {
        float3 to_l = frame.point_lights[i].pos_radius.xyz - in.world_pos;
        float dist = length(to_l);
        float radius = max(frame.point_lights[i].pos_radius.w, 1.0f);
        if (dist < radius) {
            float3 pl = to_l / max(dist, 1e-4f);
            float att = clamp(1.0f - (dist / radius), 0.0f, 1.0f);
            att *= att;
            float p_ndl = max(dot(N, pl), 0.0f);
            float p_vis = 1.0f;
            if (pt_shadow_cnt > 0u) {
                int4 sv = point_shadow_u.light_to_slot[i >> 2u];
                int pslot = (i & 3u) == 0u ? sv.x : ((i & 3u) == 1u ? sv.y : ((i & 3u) == 2u ? sv.z : sv.w));
                if (pslot >= 0 && uint(pslot) < pt_shadow_cnt) {
                    p_vis = SamplePointShadowPCF(point_shadow_arr, point_shadow_u, uint(pslot),
                                                 in.world_pos, frame.point_lights[i].pos_radius.xyz, radius);
                }
            }
            color += (albedo / 3.14159265f) * frame.point_lights[i].color_inten.rgb * (frame.point_lights[i].color_inten.w * 0.0005f * att) * p_ndl * p_vis;
        }
    }

    // Spot Lights (with optional 512x512x4 PCF local shadow maps)
    uint sl_cnt = min(uint(frame.cascade_splits.w), 8u);
    uint local_shadow_cnt = min(uint(frame.pp_fade_sss.w), 4u);
    for (uint i = 0; i < sl_cnt; ++i) {
        float3 to_l = frame.spot_lights[i].pos_radius.xyz - in.world_pos;
        float dist = length(to_l);
        float radius = max(frame.spot_lights[i].pos_radius.w, 1.0f);
        if (dist < radius) {
            float3 sl = to_l / max(dist, 1e-4f);
            float cos_theta = dot(-sl, normalize(frame.spot_lights[i].dir_cos_outer.xyz));
            float cos_outer = frame.spot_lights[i].dir_cos_outer.w;
            float cos_inner = max(frame.spot_lights[i].cos_inner_pad.x, cos_outer + 0.001f);
            float cone = clamp((cos_theta - cos_outer) / (cos_inner - cos_outer), 0.0f, 1.0f);
            if (cone > 0.0f) {
                float att = clamp(1.0f - (dist / radius), 0.0f, 1.0f);
                att = att * att * cone * cone;
                float s_ndl = max(dot(N, sl), 0.0f);
                float s_vis = 1.0f;
                int shadow_slot = int(round(frame.spot_lights[i].cos_inner_pad.y));
                if (shadow_slot >= 0 && uint(shadow_slot) < local_shadow_cnt) {
                    s_vis = SampleLocalSpotShadowPCF(local_shadow_arr, frame, uint(shadow_slot), in.world_pos, s_ndl);
                }
                color += (albedo / 3.14159265f) * frame.spot_lights[i].color_inten.rgb * (frame.spot_lights[i].color_inten.w * 0.0008f * att) * s_ndl * s_vis;
            }
        }
    }

    // Rect Area Lights (Analytical Horizon-Clipped Linearly Transformed Cosines — LTC)
    uint rl_cnt = min(uint(frame.fog_color.w), 4u);
    for (uint i = 0; i < rl_cnt; ++i) {
        color += EvaluateRectLightLTC(in.world_pos, N, V, rough, albedo, F0, metallic, frame.rect_lights[i]);
    }

    // 3D Clustered Forward+ Dynamic Lights (up to 1,024 lights via 16x9x24 cluster grid)
    if (cluster_info.x > 0u) {
        uint cx = min(15u, uint(in.position.x / max(float(cluster_info.y) / 16.0f, 1.0f)));
        uint cy = min(8u,  uint(in.position.y / max(float(cluster_info.z) / 9.0f,  1.0f)));
        float z_norm = clamp(log2(max(dist_cm * 0.01f, 0.5f) / 0.5f) / log2(500.0f / 0.5f), 0.0f, 0.999f);
        uint cz = min(23u, uint(z_norm * 24.0f));
        uint cidx = (cz * 9u + cy) * 16u + cx;
        uint2 span = cluster_grid[cidx];
        uint lcnt = min(span.y, 32u);
        for (uint ci = 0u; ci < lcnt; ++ci) {
            uint li = cluster_indices[span.x + ci];
            if (li >= cluster_info.x) continue;
            GpuClusteredLight cl = clustered_lights[li];
            float3 to_l = cl.pos_radius.xyz - in.world_pos;
            float dist = length(to_l);
            float radius = max(cl.pos_radius.w, 1.0f);
            if (dist < radius) {
                float3 ldir = to_l / max(dist, 1e-4f);
                float att = clamp(1.0f - dist / radius, 0.0f, 1.0f);
                att *= att;
                if (cl.type_cos_inner.x > 0.5f) {
                    float ct = dot(-ldir, normalize(cl.dir_cos_outer.xyz));
                    float cone = clamp((ct - cl.dir_cos_outer.w) / max(cl.type_cos_inner.y - cl.dir_cos_outer.w, 1e-3f), 0.0f, 1.0f);
                    att *= cone * cone;
                }
                float lndl = max(dot(N, ldir), 0.0f);
                if (lndl > 0.0f && att > 1e-5f) {
                    float3 cH = normalize(V + ldir);
                    float cspec = D_GGX(max(dot(N, cH), 0.0f), max(rough, 0.12f)) * 0.25f;
                    float3 crad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005f * att);
                    color += (kD * albedo / 3.14159265f + F0 * cspec) * crad * lndl;
                }
            }
        }
    }

    // Two-Sided Subsurface Scattering (SSS) for Foliage & PostProcess Volume SSS
    if (is_foliage) {
        float back_lit = pow(clamp(dot(V, -L + N * 0.30f), 0.0f, 1.0f), 3.0f);
        float wrap_ndl = clamp((dot(-N, L) + 0.35f) / 1.35f, 0.0f, 1.0f);
        float3 leaf_sss_tint = albedo * float3(1.18f, 1.12f, 0.72f);
        color += leaf_sss_tint * radiance * (back_lit * 0.42f * mix(0.20f, 1.0f, shadow) + wrap_ndl * 0.14f * mix(0.25f, 1.0f, shadow));
    }
    float sss_str = clamp(frame.pp_fade_sss.y, 0.0f, 1.0f);
    if (sss_str > 0.001f) {
        float back_lit = pow(clamp(dot(V, -L + N * 0.35f), 0.0f, 1.0f), 3.0f);
        float wrap_ndl = clamp((dot(-N, L) + 0.4f) / 1.4f, 0.0f, 1.0f);
        color += albedo * frame.sun_color.rgb * (back_lit * 0.45f + wrap_ndl * 0.18f) * sss_str;
    }

    // Physically-Based Split-Sum HDR Sky Cubemap IBL + 3D World-Space Surface-Cache GI & Indoor Sky Occlusion
    constexpr sampler ibl_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    constexpr sampler brdf_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float sky_occ = 1.0f;
    float3 sc_bounce = float3(0.0f);
    if (surface_cache_u.bounds_min.w > 0.5f) {
        float3 sc_ext = max(surface_cache_u.bounds_max.xyz - surface_cache_u.bounds_min.xyz, float3(1.0f));
        float3 sc_uvw = (in.world_pos - surface_cache_u.bounds_min.xyz) / sc_ext;
        if (all(sc_uvw >= float3(0.0f)) && all(sc_uvw <= float3(1.0f))) {
            float3 cuv = clamp(sc_uvw, float3(0.01f), float3(0.99f));
            float4 sh0 = probe_sh0_tex.sample(brdf_samp, cuv);
            float4 sh1 = probe_sh1_tex.sample(brdf_samp, cuv);
            float4 sh2 = probe_sh2_tex.sample(brdf_samp, cuv);
            float4 sh3 = probe_sh3_tex.sample(brdf_samp, cuv);
            sky_occ = mix(1.0f, clamp(sh0.a, 0.08f, 1.0f), clamp(surface_cache_u.bounds_max.w, 0.0f, 1.0f));
            sc_bounce = max(sh0.rgb + sh1.rgb * N.x + sh2.rgb * N.y + sh3.rgb * N.z, float3(0.0f));
        }
    }
    float sky_i = clamp(frame.sun_color.w, 0.35f, 4.0f);
    float sky_diff_scale = mix(0.32f, 0.50f, clamp((sky_i - 1.0f) / 3.0f, 0.0f, 1.0f));
    float sky_spec_scale = mix(0.22f, 0.34f, clamp((sky_i - 1.0f) / 3.0f, 0.0f, 1.0f));
    float3 R_env = reflect(-V, N);
    float3 sky_irrad = sky_ibl_cubemap.sample(ibl_cube_samp, N, level(4.0f)).rgb;
    float3 spec_env = sky_ibl_cubemap.sample(ibl_cube_samp, R_env, level(rough * 4.0f)).rgb;
    if (frame.reflection_probe.w > 0.001f) {
        spec_env = mix(spec_env, frame.reflection_probe.rgb * frame.pp_fade_color.w, clamp(frame.reflection_probe.w, 0.0f, 1.0f));
    }
    float2 brdf = brdf_lut.sample(brdf_samp, float2(clamp(ndv, 0.01f, 0.99f), clamp(rough, 0.02f, 0.99f))).rg;
    float3 F_ibl = FresnelSchlickRoughness(ndv, F0, rough);
    float3 kD_ibl = (1.0f - F_ibl) * (1.0f - metallic);
    float3 diffuse_ibl = kD_ibl * albedo * sky_irrad * sky_diff_scale * sky_occ;
    float3 F90_ibl = mix(float3(saturate(50.0f * F0.g)), max(F0 * 1.5f, float3(0.08f)), metallic * saturate(rough * 1.4f));
    float rough_spec_occ = mix(1.0f, 0.14f, rough * rough);
    float3 specular_ibl = spec_env * (F0 * brdf.x + F90_ibl * brdf.y * (1.0f - rough * 0.80f)) * rough_spec_occ * sky_spec_scale * mix(0.25f, 1.0f, sky_occ);
    color += diffuse_ibl + specular_ibl + albedo * (1.0f - metallic * 0.65f) * sc_bounce * 0.24f;

    if (surface_cache_u.bounds_min.w <= 0.5f && frame.pp_fade_sss.z > 0.001f) {
        float3 sh_irrad = max(frame.gi_sh[0].rgb + frame.gi_sh[1].rgb * N.x + frame.gi_sh[2].rgb * N.y + frame.gi_sh[3].rgb * N.z, float3(0.0f));
        color += albedo * (1.0f - metallic * 0.65f) * sh_irrad * frame.pp_fade_sss.z;
    }

    if (is_water) {
        float fresnel = 0.02f + 0.98f * pow(1.0f - ndv, 5.0f);
        float3 sky_refl = sky_ibl_cubemap.sample(ibl_cube_samp, R_env, level(0.4f)).rgb;
        float sun_glint = pow(max(dot(R_env, L), 0.0f), 192.0f) * shadow;
        color = mix(color, sky_refl, clamp(fresnel * 0.72f, 0.06f, 0.82f)) + radiance * sun_glint * 0.85f;
    }

    // Screen-Space Translucent Refraction + Beer-Lambert Depth Absorption for Water & Translucent Surfaces
    if ((is_water || (!is_hair && !is_foliage && draw.base_color.a < 0.99f)) && scene_color_tex.get_width() > 1u) {
        float2 sdims = float2(scene_color_tex.get_width(), scene_color_tex.get_height());
        float2 suv = in.position.xy / max(sdims, float2(1.0f));
        float refr_scale = is_water ? 0.020f : 0.012f;
        float2 refr_off = clamp(N.xy * refr_scale, float2(-0.03f), float2(0.03f));
        float2 ruv = clamp(suv + refr_off, float2(0.001f), float2(0.999f));
        float rdepth = scene_depth_tex.sample(linear_samp, ruv);
        if (rdepth < in.position.z) {
            ruv = clamp(suv, float2(0.001f), float2(0.999f));
            rdepth = scene_depth_tex.sample(linear_samp, ruv);
        }
        float3 bg_refr = scene_color_tex.sample(linear_samp, ruv).rgb;
        float fres = 0.02f + 0.98f * pow(1.0f - ndv, 5.0f);
        if (is_water) {
            float water_depth_m = 1.5f;
            if (rdepth < 0.9998f) {
                float3 bg_wp = ReconstructWorldPos(ruv, rdepth, frame);
                water_depth_m = clamp(length(bg_wp - in.world_pos) * 0.01f, 0.0f, 12.0f);
            }
            float3 beer = exp(-water_depth_m * float3(0.45f, 0.16f, 0.11f));
            float3 deep_scatter = clamp(albedo, float3(0.04f, 0.12f, 0.15f), float3(0.35f, 0.55f, 0.62f)) * sky_irrad * sky_diff_scale;
            float3 refr_lit = bg_refr * beer + deep_scatter * (1.0f - beer);
            float surf_w = clamp(fres * 0.78f + alpha * 0.20f, 0.08f, 0.92f);
            color = mix(refr_lit, color, surf_w);
            alpha = 1.0f;
        } else {
            float surf_w = clamp(alpha + fres * 0.25f, 0.05f, 0.96f);
            color = mix(bg_refr * mix(float3(1.0f), clamp(albedo, float3(0.25f), float3(1.0f)), 0.35f), color, surf_w);
            alpha = 1.0f;
        }
    }

    // Physical Atmospheric Aerial Perspective & Volumetric Height Fog (Rayleigh + Mie horizon match)
    if ((uint(frame.jitter_params.w) & 16u) != 0u) {
        float start_dist_cm = frame.fog_params.w;
        float eff_dist_m = max(dist_cm - start_dist_cm, 0.0f) * 0.01f;
        float fog_density = (frame.fog_params.x > 1e-5f) ? frame.fog_params.x : 0.00011f;
        float fog_hfalloff = (frame.fog_params.y > 1e-5f) ? frame.fog_params.y : 0.00022f;
        float fog_max_op = (frame.fog_params.z > 1e-4f) ? frame.fog_params.z : 0.32f;
        float height_falloff = exp(-max(in.world_pos.z, 0.0f) * fog_hfalloff);
        float fog = 1.0f - exp(-eff_dist_m * (fog_density + fog_density * 0.5f * height_falloff));
        float3 view_ray = -V;
        float3 aerial_sky = EvaluatePhysicalSkyRadiance(float3(view_ray.xy, max(view_ray.z, 0.02f)), frame, false, false);
        float mie_phase = pow(max(dot(view_ray, L), 0.0f), 8.0f);
        float3 fog_col = (frame.fog_params.x > 1e-5f)
            ? mix(frame.fog_color.rgb, aerial_sky, 0.45f)
            : mix(aerial_sky, frame.sun_color.rgb * 0.95f, mie_phase * 0.22f);
        color = mix(color, fog_col, clamp(fog, 0.0f, fog_max_op));
    }

    PbrMRTOut o;
    o.hdr_color = float4(color, alpha);
    o.normal_rough = float4(N * 0.5f + 0.5f, rough);
    return o;
}

fragment PbrMRTOut pbr_fs(PbrVSOut in [[stage_in]],
                          constant GpuFrameConstants& frame [[buffer(0)]],
                          constant GpuDrawUniforms& draw [[buffer(1)]],
                          device const GpuClusteredLight* clustered_lights [[buffer(2)]],
                          device const uint2* cluster_grid [[buffer(3)]],
                          device const uint* cluster_indices [[buffer(4)]],
                          constant uint4& cluster_info [[buffer(5)]],
                          device const uint* vsm_page_table [[buffer(6)]],
                          constant VsmGpuUniforms& vsm_u [[buffer(7)]],
                          constant PointShadowGpuUniforms& point_shadow_u [[buffer(8)]],
                          constant SurfaceCacheGpuUniforms& surface_cache_u [[buffer(9)]],
                          texture2d<float> albedo_tex [[texture(0)]],
                          depth2d_array<float> shadow_arr [[texture(1)]],
                          texture2d<float> normal_tex [[texture(2)]],
                          texture2d<float> rough_tex [[texture(3)]],
                          depth2d_array<float> local_shadow_arr [[texture(4)]],
                          texture2d<float> scene_color_tex [[texture(5)]],
                          depth2d<float> scene_depth_tex [[texture(6)]],
                          depth2d<float> vsm_atlas_tex [[texture(7)]],
                          texturecube<float> sky_ibl_cubemap [[texture(8)]],
                          texture2d<float> brdf_lut [[texture(9)]],
                          depthcube_array<float> point_shadow_arr [[texture(17)]],
                          texture3d<float> probe_sh0_tex [[texture(18)]],
                          texture3d<float> probe_sh1_tex [[texture(19)]],
                          texture3d<float> probe_sh2_tex [[texture(20)]],
                          texture3d<float> probe_sh3_tex [[texture(21)]],
                          sampler linear_samp [[sampler(0)]]) {
    return EvaluatePbrShading(
        in, frame, draw, clustered_lights, cluster_grid, cluster_indices, cluster_info,
        vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
        albedo_tex, shadow_arr, normal_tex, rough_tex, local_shadow_arr,
        scene_color_tex, scene_depth_tex, vsm_atlas_tex, sky_ibl_cubemap, brdf_lut,
        point_shadow_arr, probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, linear_samp);
}

// ============================================================================
// Metal 3 GPU-Driven Indirect PBR Path (MTLIndirectCommandBuffer + Bindless Textures)
// ============================================================================
struct GpuIndirectMeshRef {
    device const GpuVertex* vbuf;
    device const uint*      ibuf32;
    device const ushort*    ibuf16;
    uint                    use_16bit;
    uint                    pad0;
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

struct GpuRvtUniforms {
    float4 world_min_inv_size;
    uint4  dims_enabled;
};

struct GpuMpcUniforms {
    float4 slots[64];
};

struct GpuCustomMatParamBlock {
    float4 slots[32];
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
    uint4                                cluster_info;
    VsmGpuUniforms                       vsm_u;
    PointShadowGpuUniforms               point_shadow_u;
    SurfaceCacheGpuUniforms              surface_cache_u;
    GpuRvtUniforms                       rvt_u;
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

vertex PbrIndirectVSOut pbr_indirect_vs(device const GpuVertex* verts [[buffer(0)]],
                                        constant GpuFrameConstants& frame [[buffer(1)]],
                                        constant GpuDrawUniforms& draw [[buffer(2)]],
                                        uint vid [[vertex_id]],
                                        uint base_inst [[base_instance]]) {
    GpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    float3x3 nmat = float3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);
    float3 ln = normalize(UnpackNormal(v.normal));
    float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
    float4 clip = frame.view_proj * wp;
    PbrIndirectVSOut o;
    o.position = clip;
    o.position.xy += frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = normalize(nmat * ln);
    o.world_tangent = (abs(lt.w) > 0.5f) ? float4(normalize(nmat * lt.xyz), lt.w) : float4(0.0f);
    o.uv = float2(v.u, v.v);
    o.color = float4(v.color) * (1.0f / 255.0f);
    o.draw_id = base_inst;
    return o;
}

fragment PbrMRTOut pbr_indirect_fs(PbrIndirectVSOut in [[stage_in]],
                                   constant GpuFrameConstants& frame [[buffer(0)]],
                                   constant GpuDrawUniforms& draw [[buffer(1)]],
                                   constant IndirectSceneArgs& scene [[buffer(2)]]) {
    constexpr sampler linear_samp(filter::linear, mip_filter::linear, max_anisotropy(4), address::repeat);
    GpuIndirectTexIndices ti = scene.tex_indices[in.draw_id];
    PbrVSOut base_in;
    base_in.position = in.position;
    base_in.world_pos = in.world_pos;
    base_in.world_normal = in.world_normal;
    base_in.world_tangent = in.world_tangent;
    base_in.uv = in.uv;
    base_in.color = in.color;
    return EvaluatePbrShading(
        base_in, frame, draw,
        scene.clustered_lights, scene.cluster_grid, scene.cluster_indices, scene.cluster_info,
        scene.vsm_page_table, scene.vsm_u, scene.point_shadow_u, scene.surface_cache_u,
        scene.bindless_tex[ti.albedo_idx].tex, scene.shadow_arr,
        scene.bindless_tex[ti.normal_idx].tex, scene.bindless_tex[ti.rough_idx].tex,
        scene.local_shadow_arr, scene.scene_color_tex, scene.scene_depth_tex, scene.vsm_atlas_tex,
        scene.sky_ibl_cubemap, scene.brdf_lut, scene.point_shadow_arr,
        scene.probe_sh0_tex, scene.probe_sh1_tex, scene.probe_sh2_tex, scene.probe_sh3_tex, linear_samp);
}

// ============================================================================
// Pass 2b: Deferred Decals (reconstructs world pos from Depth32Float)
// ============================================================================
struct DecalVSOut {
    float4 position [[position]];
};

vertex DecalVSOut decal_vs(device const packed_float3* cube_verts [[buffer(0)]],
                           constant GpuFrameConstants& frame [[buffer(1)]],
                           constant float4x4& decal_model [[buffer(2)]],
                           uint vid [[vertex_id]]) {
    float4 wp = decal_model * float4(float3(cube_verts[vid]), 1.0f);
    DecalVSOut o;
    o.position = frame.view_proj * wp;
    return o;
}

fragment float4 decal_fs(DecalVSOut in [[stage_in]],
                         constant GpuFrameConstants& frame [[buffer(0)]],
                         constant GpuDecalUniforms& decal [[buffer(1)]],
                         depth2d<float> depth_tex [[texture(0)]],
                         texture2d<float> decal_tex [[texture(1)]],
                         sampler linear_samp [[sampler(0)]]) {
    float2 dims = float2(depth_tex.get_width(), depth_tex.get_height());
    float2 uv = in.position.xy / max(dims, float2(1.0f));
    float d = depth_tex.sample(linear_samp, uv);
    if (d >= 0.9999f) discard_fragment();

    float3 wp = ReconstructWorldPos(uv, d, frame);
    float3 lp = (decal.inv_model * float4(wp, 1.0f)).xyz;
    if (abs(lp.x) > 1.0f || abs(lp.y) > 1.0f || abs(lp.z) > 1.0f) discard_fragment();

    float2 duv = lp.xy * 0.5f + 0.5f;
    float4 tc = (decal.params.z > 0.5f) ? decal_tex.sample(linear_samp, duv) : float4(1.0f);
    float edge_fade = clamp(1.0f - max(abs(lp.x), max(abs(lp.y), abs(lp.z))), 0.0f, 1.0f);
    edge_fade = smoothstep(0.0f, 0.15f, edge_fade);
    float3 col = pow(clamp(tc.rgb, 0.0f, 1.0f), float3(2.2f)) * decal.color_tint.rgb;
    float alpha = clamp(tc.a * decal.color_tint.a * edge_fade, 0.0f, 1.0f);
    if (alpha < 0.004f) discard_fragment();
    return float4(col * 0.65f, alpha);
}

// ============================================================================
// Pass 3: Half-Resolution Ground-Truth Ambient Occlusion (GTAO) + Bilateral Blur
// ============================================================================
fragment float gtao_fs(FullscreenVSOut in [[stage_in]],
                       constant GpuFrameConstants& frame [[buffer(0)]],
                       depth2d<float> depth_tex [[texture(0)]],
                       texture2d<float> normal_rough_tex [[texture(1)]],
                       sampler nearest_samp [[sampler(0)]]) {
    float d = depth_tex.sample(nearest_samp, in.uv);
    float4 nr = normal_rough_tex.sample(nearest_samp, in.uv);
    if (d >= 0.9998f || nr.a <= 0.001f) return 1.0f;

    float3 P = ReconstructWorldPos(in.uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float dist = length(frame.camera_pos.xyz - P);
    float2 texel = 1.0f / max(float2(depth_tex.get_width(), depth_tex.get_height()), float2(1.0f));
    float radius_px = clamp(420.0f / max(dist * 0.01f, 2.0f), 3.0f, 18.0f);

    // Interleaved spatial rotation (4 directions x 2 steps = 8 fast taps)
    float angle0 = fract(sin(dot(floor(in.position.xy), float2(12.9898f, 78.233f))) * 43758.5453f) * 6.2831853f;
    float occ = 0.0f;
    const float kInvSamples = 1.0f / 8.0f;
    for (int dir_i = 0; dir_i < 4; ++dir_i) {
        float ang = angle0 + float(dir_i) * 1.5707963f;
        float2 dir2 = float2(cos(ang), sin(ang));
        for (int step_i = 1; step_i <= 2; ++step_i) {
            float frac = float(step_i) * 0.5f;
            float2 suv = clamp(in.uv + dir2 * (radius_px * frac) * texel, float2(0.001f), float2(0.999f));
            float sd = depth_tex.sample(nearest_samp, suv);
            if (sd >= 0.9998f) continue;
            float3 SP = ReconstructWorldPos(suv, sd, frame);
            float3 diff = SP - P;
            float dlen = length(diff);
            if (dlen > 2.0f && dlen < 220.0f) {
                float nd = dot(N, diff / dlen);
                float falloff = clamp(1.0f - dlen / 220.0f, 0.0f, 1.0f);
                occ += clamp(nd - 0.14f, 0.0f, 1.0f) * falloff;
            }
        }
    }
    return clamp(1.0f - occ * kInvSamples * 1.45f, 0.42f, 1.0f);
}

fragment float gtao_blur_fs(FullscreenVSOut in [[stage_in]],
                            texture2d<float> gtao_tex [[texture(0)]],
                            depth2d<float> depth_tex [[texture(1)]],
                            sampler linear_samp [[sampler(0)]]) {
    float2 texel = 1.0f / max(float2(gtao_tex.get_width(), gtao_tex.get_height()), float2(1.0f));
    float center_ao = gtao_tex.sample(linear_samp, in.uv).r;
    float center_d = depth_tex.sample(linear_samp, in.uv);
    if (center_d >= 0.9998f) return 1.0f;

    float2 offsets[4] = {
        float2(-1.5f, 0.0f), float2(1.5f, 0.0f),
        float2(0.0f, -1.5f), float2(0.0f, 1.5f)
    };
    float sum = center_ao * 2.0f;
    float wsum = 2.0f;
    for (int i = 0; i < 4; ++i) {
        float2 suv = clamp(in.uv + offsets[i] * texel, float2(0.001f), float2(0.999f));
        float sd = depth_tex.sample(linear_samp, suv);
        float w = exp(-abs(sd - center_d) * 350.0f);
        sum += gtao_tex.sample(linear_samp, suv).r * w;
        wsum += w;
    }
    return sum / max(wsum, 1e-4f);
}

// ============================================================================
// Pass 4: VioGI Screen-Space Indirect Bounce + GPU SDF DFAO + Glossy SSR + GTAO Composite
// ============================================================================
struct SdfGiUniforms {
    float4 bounds_min;       // xyz = SDF min cm, w = has_sdf (0/1)
    float4 bounds_max;       // xyz = SDF max cm, w = pad
    float4 probe_bounds_min; // xyz = probe grid min cm, w = pad
    float4 probe_bounds_max; // xyz = probe grid max cm, w = pad
    uint4  grid_dims;        // xyz = (nx, ny, nz), w = total_probes
};

static inline float SampleGlobalSDF(texture3d<float, access::sample> sdf_tex,
                                    sampler linear_samp,
                                    constant SdfGiUniforms& sdf_u,
                                    float3 world_pos) {
    float3 ext = max(sdf_u.bounds_max.xyz - sdf_u.bounds_min.xyz, float3(1.0f));
    float3 uvw = (world_pos - sdf_u.bounds_min.xyz) / ext;
    if (any(uvw < float3(0.0f)) || any(uvw > float3(1.0f))) return 1000.0f;
    return sdf_tex.sample(linear_samp, clamp(uvw, float3(0.001f), float3(0.999f))).r;
}

fragment float4 viogi_composite_fs(FullscreenVSOut in [[stage_in]],
                                   constant GpuFrameConstants& frame [[buffer(0)]],
                                   constant SdfGiUniforms& sdf_u [[buffer(1)]],
                                   texture2d<float> hdr_tex [[texture(0)]],
                                   texture2d<float> normal_rough_tex [[texture(1)]],
                                   depth2d<float> depth_tex [[texture(2)]],
                                   texture2d<float> gtao_tex [[texture(3)]],
                                   texture3d<float> sdf_tex [[texture(4)]],
                                   texture2d<float> rt_tex [[texture(5)]],
                                   texture3d<float> froxel_accum_tex [[texture(6)]],
                                   sampler linear_samp [[sampler(0)]]) {
    float4 hdr = hdr_tex.sample(linear_samp, in.uv);
    float4 nr = normal_rough_tex.sample(linear_samp, in.uv);
    float d = depth_tex.sample(linear_samp, in.uv);
    uint flags = uint(frame.jitter_params.w);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        if ((flags & 128u) != 0u) {
            float4 fog_far = froxel_accum_tex.sample(linear_samp, float3(in.uv, 0.98f));
            return float4(hdr.rgb * fog_far.a + fog_far.rgb, hdr.a);
        }
        return hdr;
    }

    float3 col = hdr.rgb;
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float rough = clamp(nr.a, 0.05f, 0.98f);

    // Multi-Bounce Colored GTAO crevice grounding (Jimenez approximation prevents muddy grey shadows)
    if ((flags & 1u) != 0u) {
        float ao = gtao_tex.sample(linear_samp, in.uv).r;
        float eff_ao = mix(1.0f, ao, 0.68f);
        float3 approx_albedo = clamp(col / max(max(col.r, max(col.g, col.b)), 0.05f), float3(0.12f), float3(1.0f));
        col *= MultiBounceAO(eff_ao, approx_albedo);
    }

    // 8-Step Jittered Linear-Depth Screen-Space Contact Shadows toward Sun (gated by r.ContactShadows bit 4096)
    if ((flags & 4096u) != 0u && frame.shadow_params.x > 0.5f) {
        float3 L_sun = normalize(frame.sun_dir.xyz);
        if (dot(N, L_sun) > 0.05f) {
            float3 P_cs = ReconstructWorldPos(in.uv, d, frame);
            float cam_d = length(P_cs - frame.camera_pos.xyz);
            if (cam_d < 3200.0f) {
                float step_cm = 2.5f;
                float ign = fract(52.9829189f * fract(dot(floor(in.position.xy), float2(0.06711056f, 0.00583715f))));
                float contact_occ = 0.0f;
                for (int cs_i = 0; cs_i < 8; ++cs_i) {
                    float t_cm = (float(cs_i) + 0.5f + ign) * step_cm;
                    float3 sp = P_cs + N * 1.0f + L_sun * t_cm;
                    float4 sc = frame.view_proj * float4(sp, 1.0f);
                    if (sc.w <= 1e-3f) break;
                    float3 sndc = sc.xyz / sc.w;
                    float2 suv = float2(sndc.x * 0.5f + 0.5f, 0.5f - sndc.y * 0.5f);
                    if (suv.x < 0.005f || suv.x > 0.995f || suv.y < 0.005f || suv.y > 0.995f) break;
                    float sd = depth_tex.sample(linear_samp, suv);
                    if (sd >= 0.9998f) continue;
                    float3 scene_p = ReconstructWorldPos(suv, sd, frame);
                    float ray_dist = length(sp - frame.camera_pos.xyz);
                    float scene_dist = length(scene_p - frame.camera_pos.xyz);
                    float delta_cm = ray_dist - scene_dist;
                    if (delta_cm > 1.0f && delta_cm < 14.0f) {
                        float fade = 1.0f - (float(cs_i) / 8.0f);
                        contact_occ = max(contact_occ, fade);
                    }
                }
                float dist_fade = 1.0f - smoothstep(1800.0f, 3200.0f, cam_d);
                col *= mix(1.0f, 0.58f, contact_occ * dist_fade);
            }
        }
    }

    // World-space GPU 3D Global SDF cone-marched DFAO when a scene SDF volume is uploaded
    if ((flags & 2u) != 0u && sdf_u.bounds_min.w > 0.5f) {
        float3 P_sdf = ReconstructWorldPos(in.uv, d, frame);
        float dfao = 1.0f;
        const float steps_cm[4] = {28.0f, 64.0f, 115.0f, 180.0f};
        for (int s = 0; s < 4; ++s) {
            float t = steps_cm[s];
            float dist = SampleGlobalSDF(sdf_tex, linear_samp, sdf_u, P_sdf + N * t);
            float cone_r = t * 0.55f;
            float occ = clamp(dist / max(cone_r, 1.0f), 0.25f, 1.0f);
            dfao = min(dfao, occ);
        }
        col *= mix(1.0f, dfao, 0.22f);
    }

    // VioGI: 12-tap 3-ring depth-aware multi-bounce diffuse GI + glossy SSR
    if ((flags & 2u) != 0u) {
        float2 texel = 1.0f / max(float2(hdr_tex.get_width(), hdr_tex.get_height()), float2(1.0f));
        float3 P = ReconstructWorldPos(in.uv, d, frame);
        float ang0 = fract(52.9829189f * fract(dot(floor(in.position.xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
        const float ring_radii[3] = {16.0f, 44.0f, 96.0f};
        const float ring_weights[3] = {1.0f, 0.72f, 0.45f};
        float3 bounce = float3(0.0f);
        float bw = 0.0f;
        for (int r = 0; r < 3; ++r) {
            float rad = ring_radii[r];
            float rw = ring_weights[r];
            for (int k = 0; k < 4; ++k) {
                float ang = ang0 + float(k) * 1.5707963f + float(r) * 0.5235988f;
                float rad_jit = mix(0.65f, 1.35f, fract(ang0 * 2.7182818f + float(k) * 0.37f + float(r) * 0.19f));
                float2 suv = clamp(in.uv + float2(cos(ang), sin(ang)) * (rad * rad_jit) * texel, float2(0.002f), float2(0.998f));
                float sd = depth_tex.sample(linear_samp, suv);
                if (sd >= 0.9998f) continue;
                float4 snr = normal_rough_tex.sample(linear_samp, suv);
                if (snr.a <= 0.001f) continue;
                float3 sp = ReconstructWorldPos(suv, sd, frame);
                float3 diff = sp - P;
                float dlen = length(diff);
                if (dlen < 1.0f || dlen > 1400.0f) continue;
                float3 sn = normalize(snr.xyz * 2.0f - 1.0f);
                float3 dir = diff / dlen;
                float facing = clamp(dot(N, dir) * 0.65f + 0.35f, 0.05f, 1.0f);
                float anti_par = clamp(1.0f - max(dot(N, sn), 0.0f) * 0.45f, 0.25f, 1.0f);
                float dist_att = clamp(1.0f - dlen / 1400.0f, 0.0f, 1.0f);
                float w = rw * facing * anti_par * (0.35f + 0.65f * dist_att);
                bounce += min(hdr_tex.sample(linear_samp, suv).rgb, float3(1.6f)) * w;
                bw += w;
            }
        }
        if (bw > 0.01f) {
            col += (bounce / bw) * 0.11f;
        }

        // Short-range Screen-Space Reflections on truly glossy/wet surfaces (water/mirrors only; avoids coarse blotches on satin armor)
        if (rough < 0.26f) {
            float3 V = normalize(frame.camera_pos.xyz - P);
            float3 R = reflect(-V, N);
            float fresnel = 0.04f + 0.96f * pow(1.0f - max(dot(N, V), 0.0f), 5.0f);
            float rf = 1.0f - rough / 0.26f;
            float gloss = rf * rf * fresnel;
            if (gloss > 0.02f) {
                float step_cm = 28.0f;
                for (int s = 1; s <= 10; ++s) {
                    float3 sp = P + R * (step_cm * float(s));
                    float4 sc = frame.view_proj * float4(sp, 1.0f);
                    if (sc.w <= 1e-3f) break;
                    float3 sndc = sc.xyz / sc.w;
                    float2 suv = float2(sndc.x * 0.5f + 0.5f, 0.5f - sndc.y * 0.5f);
                    if (suv.x < 0.02f || suv.x > 0.98f || suv.y < 0.02f || suv.y > 0.98f) break;
                    float sd = depth_tex.sample(linear_samp, suv);
                    float dz = sndc.z - sd;
                    if (dz > 0.0f && dz < 0.004f) {
                        float th_fade = clamp(1.0f - dz / 0.004f, 0.0f, 1.0f);
                        float3 hit_col = min(hdr_tex.sample(linear_samp, suv).rgb, float3(4.0f));
                        col = mix(col, hit_col, clamp(gloss * th_fade * 0.32f, 0.0f, 0.28f));
                        break;
                    }
                }
            }
        }
    }

    // Hardware Ray Tracing (Metal 3 TLAS inline RayQuery) multi-bounce GI, reflections & contact shadow composite
    if ((flags & 64u) != 0u && sdf_u.bounds_max.w > 0.5f) {
        float4 rt = rt_tex.sample(linear_samp, in.uv);
        col *= mix(0.65f, 1.0f, clamp(rt.a, 0.0f, 1.0f));
        float rt_w = ((flags & 512u) != 0u) ? clamp(mix(0.45f, 0.22f, rough), 0.14f, 0.45f)
                                           : clamp((1.0f - rough) * 0.45f, 0.04f, 0.42f);
        col += max(rt.rgb, float3(0.0f)) * rt_w;
    }

    // 3D Froxel Volumetric Fog (Light Shafts / God Rays, r.VolumetricFog.Froxels=1)
    if ((flags & 128u) != 0u) {
        float3 P_fog = ReconstructWorldPos(in.uv, d, frame);
        float dist_m = length(P_fog - frame.camera_pos.xyz) * 0.01f;
        float z_slice = clamp(log2(max(dist_m, 0.5f) / 0.5f) / log2(200.0f / 0.5f), 0.01f, 0.99f);
        float4 fv = froxel_accum_tex.sample(linear_samp, float3(in.uv, z_slice));
        col = col * clamp(fv.a, 0.15f, 1.0f) + max(fv.rgb, float3(0.0f));
    }

    return float4(col, hdr.a);
}

// ============================================================================
// Pass 4b: GPU Luminance Histogram Auto-Exposure (Eye Adaptation)
// ============================================================================
kernel void auto_exposure_histogram_kernel(
    texture2d<float, access::read> hdr_tex [[texture(0)]],
    texture2d<float, access::read> nr_tex  [[texture(1)]],
    device atomic_uint* global_hist        [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint local_hist[64];
    if (tid < 64u) {
        atomic_store_explicit(&local_hist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Subsample 2x2 pixels per thread for ultra-fast (<0.03ms) full-frame luminance sampling
    uint2 px = gid * 2u;
    uint w = hdr_tex.get_width();
    uint h = hdr_tex.get_height();
    if (px.x < w && px.y < h) {
        float3 c = max(hdr_tex.read(px).rgb, float3(0.0f));
        float4 nr = nr_tex.read(px);
        float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        float log2_l = clamp(log2(max(luma, 1e-4f)), -6.0f, 6.0f);
        uint bin = min(63u, uint(floor((log2_l + 6.0f) * (63.0f / 12.0f))));
        // Weight scene geometry 4x vs sky pixels so outdoor gameplay surfaces drive exposure
        uint weight = (nr.a > 0.001f) ? 4u : 1u;
        atomic_fetch_add_explicit(&local_hist[bin], weight, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint val = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
        if (val > 0u) {
            atomic_fetch_add_explicit(&global_hist[tid], val, memory_order_relaxed);
        }
    }
}

kernel void auto_exposure_adapt_kernel(
    device atomic_uint* global_hist        [[buffer(0)]],
    device float4* exposure_state          [[buffer(1)]],
    constant GpuFrameConstants& frame      [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint bins[64];
    if (tid < 64u) {
        bins[tid] = atomic_exchange_explicit(&global_hist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < 64u; ++i) total += bins[i];
        float prev_exp = exposure_state[0].x;
        if (!(prev_exp > 0.1f && prev_exp < 10.0f)) prev_exp = 1.0f;

        if (total > 0u) {
            uint lo_cut = uint(float(total) * 0.20f);
            uint hi_cut = uint(float(total) * 0.85f);
            uint accum = 0u;
            float w_sum = 0.0f;
            float l_sum = 0.0f;
            for (uint i = 0u; i < 64u; ++i) {
                uint c = bins[i];
                uint s0 = max(accum, lo_cut);
                uint s1 = min(accum + c, hi_cut);
                if (s1 > s0) {
                    float cnt = float(s1 - s0);
                    float bin_log2 = -6.0f + (float(i) + 0.5f) * (12.0f / 64.0f);
                    l_sum += bin_log2 * cnt;
                    w_sum += cnt;
                }
                accum += c;
            }
            float avg_log2 = (w_sum > 0.0f) ? (l_sum / w_sum) : -1.5f;
            float avg_luma = exp2(avg_log2);
            const float target_key = 0.25f;
            float target_exp = clamp(target_key / max(avg_luma, 0.04f), 0.60f, 1.85f);
            bool snap = (frame.jitter_params.z < 0.01f);
            float adapted = snap ? target_exp : mix(prev_exp, target_exp, 0.16f);
            exposure_state[0] = float4(adapted, avg_luma, target_exp, float(total));
        } else {
            exposure_state[0] = float4(prev_exp, 0.26f, prev_exp, 0.0f);
        }
    }
}

// ============================================================================
// Pass 5: Multi-Pass Dual-Kawase HDR Bloom (Threshold + Downsample + Upsample)
// ============================================================================
fragment float4 bloom_threshold_fs(FullscreenVSOut in [[stage_in]],
                                   constant GpuFrameConstants& frame [[buffer(0)]],
                                   device const float4* exposure_buf [[buffer(1)]],
                                   texture2d<float> hdr_tex [[texture(0)]],
                                   sampler linear_samp [[sampler(0)]]) {
    uint flags = uint(frame.jitter_params.w);
    float auto_exp = ((flags & 32u) != 0u) ? clamp(exposure_buf[0].x, 0.5f, 3.0f) : 1.0f;
    float exp_mul = exp2(frame.sky_color.w) * auto_exp;
    float3 c = hdr_tex.sample(linear_samp, in.uv).rgb * exp_mul;
    float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    float threshold = 1.05f;
    float soft = clamp((luma - threshold + 0.35f) / 0.70f, 0.0f, 1.0f);
    float contrib = max(luma - threshold, 0.0f) + soft * soft * 0.15f;
    return float4(c * (contrib / max(luma, 1e-4f)), 1.0f);
}

fragment float4 bloom_down_fs(FullscreenVSOut in [[stage_in]],
                              texture2d<float> src_tex [[texture(0)]],
                              sampler linear_samp [[sampler(0)]]) {
    float2 hp = 0.5f / max(float2(src_tex.get_width(), src_tex.get_height()), float2(1.0f));
    float3 sum = src_tex.sample(linear_samp, in.uv).rgb * 4.0f;
    sum += src_tex.sample(linear_samp, in.uv - hp).rgb;
    sum += src_tex.sample(linear_samp, in.uv + hp).rgb;
    sum += src_tex.sample(linear_samp, in.uv + float2(hp.x, -hp.y)).rgb;
    sum += src_tex.sample(linear_samp, in.uv - float2(hp.x, -hp.y)).rgb;
    return float4(sum * (1.0f / 8.0f), 1.0f);
}

fragment float4 bloom_up_fs(FullscreenVSOut in [[stage_in]],
                            texture2d<float> lo_tex [[texture(0)]],
                            texture2d<float> hi_tex [[texture(1)]],
                            sampler linear_samp [[sampler(0)]]) {
    float2 hp = 0.5f / max(float2(lo_tex.get_width(), lo_tex.get_height()), float2(1.0f));
    float3 sum = lo_tex.sample(linear_samp, in.uv + float2(-hp.x * 2.0f, 0.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(-hp.x, hp.y)).rgb * 2.0f;
    sum += lo_tex.sample(linear_samp, in.uv + float2(0.0f, hp.y * 2.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(hp.x, hp.y)).rgb * 2.0f;
    sum += lo_tex.sample(linear_samp, in.uv + float2(hp.x * 2.0f, 0.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(hp.x, -hp.y)).rgb * 2.0f;
    sum += lo_tex.sample(linear_samp, in.uv + float2(0.0f, -hp.y * 2.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(-hp.x, -hp.y)).rgb * 2.0f;
    float3 hi = hi_tex.sample(linear_samp, in.uv).rgb;
    return float4(sum * (1.0f / 12.0f) + hi * 0.5f, 1.0f);
}

// ============================================================================
// Pass 6: VioTAA (YCoCg Variance Clamp) + Bloom + Exposure + ACES + Vignette + Gamma
//   RT0 (BGRA8Unorm):  Display / Capture output
//   RT1 (RGBA16Float): Resolved Linear HDR history for next frame
// ============================================================================
struct TaaTonemapOut {
    float4 display_srgb [[color(0)]];
    float4 taa_history  [[color(1)]];
};

fragment TaaTonemapOut taa_tonemap_fs(FullscreenVSOut in [[stage_in]],
                                      constant GpuFrameConstants& frame [[buffer(0)]],
                                      device const float4* exposure_buf [[buffer(1)]],
                                      texture2d<float> cur_hdr_tex [[texture(0)]],
                                      texture2d<float> hist_hdr_tex [[texture(1)]],
                                      depth2d<float> depth_tex [[texture(2)]],
                                      texture2d<float> bloom_tex [[texture(3)]],
                                      sampler linear_samp [[sampler(0)]]) {
    float3 cur = cur_hdr_tex.sample(linear_samp, in.uv).rgb;
    float3 resolved = cur;
    float2 texel = 1.0f / max(float2(cur_hdr_tex.get_width(), cur_hdr_tex.get_height()), float2(1.0f));
    float d = depth_tex.sample(linear_samp, in.uv);
    float2 prev_uv = in.uv;
    float reproj_d = d;
    if (d < 0.9998f) {
        float3 wp = ReconstructWorldPos(in.uv, d, frame);
        float4 prev_clip = frame.prev_view_proj * float4(wp, 1.0f);
        float inv_w = 1.0f / max(abs(prev_clip.w), 1e-4f);
        prev_uv = prev_clip.xy * inv_w * float2(0.5f, -0.5f) + 0.5f;
        reproj_d = prev_clip.z * inv_w;
    }
    float2 mv = in.uv - prev_uv;

    uint flags = uint(frame.jitter_params.w);
    float taa_blend = ((flags & 8u) != 0u) ? clamp(frame.jitter_params.z, 0.0f, 0.90f) : 0.0f;
    if (taa_blend > 0.01f) {
        if (prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
            float3 m1 = float3(0.0f);
            float3 m2 = float3(0.0f);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float3 s = RgbToYCoCg(cur_hdr_tex.sample(linear_samp, clamp(in.uv + float2(dx, dy) * texel, float2(0.001f), float2(0.999f))).rgb);
                    m1 += s;
                    m2 += s * s;
                }
            }
            float3 mu = m1 * (1.0f / 9.0f);
            float3 sigma = sqrt(max(m2 * (1.0f / 9.0f) - mu * mu, float3(0.0f)));
            float3 min_c = mu - sigma * 0.90f;
            float3 max_c = mu + sigma * 0.90f;

            float4 hist_sample = hist_hdr_tex.sample(linear_samp, prev_uv);
            float prev_d = hist_sample.a;
            float depth_diff = abs(prev_d - reproj_d);
            // Reject stale TAA history on depth disocclusions (vanished/collapsed/swapped dynamic actors)
            float disocc_weight = (depth_diff > 0.0020f) ? 0.0f : (1.0f - smoothstep(0.0005f, 0.0020f, depth_diff));

            float3 hist_ycc = RgbToYCoCg(hist_sample.rgb);
            float3 clamped_hist = max(YCoCgToRgb(clamp(hist_ycc, min_c, max_c)), float3(0.0f));
            // Reduce history weight under fast camera/object motion or disocclusion to eliminate ghosting
            float mv_len = length(mv);
            float eff_blend = taa_blend * disocc_weight * clamp(1.0f - mv_len * 18.0f, 0.15f, 1.0f);
            resolved = mix(cur, clamped_hist, eff_blend);
        }
    }

    // Optional Bokeh Depth-of-Field (zero-cost skip when disabled)
    if (frame.pp_dof_mb.z > 0.001f && frame.pp_dof_mb.x > 1.0f && d < 0.9998f) {
        float3 wp = ReconstructWorldPos(in.uv, d, frame);
        float cam_dist = length(wp - frame.camera_pos.xyz);
        float region = max(frame.pp_dof_mb.y, 10.0f);
        float coc = clamp((abs(cam_dist - frame.pp_dof_mb.x) - region * 0.25f) / region, 0.0f, 1.0f) * frame.pp_dof_mb.z;
        if (coc > 0.02f) {
            float rad_px = coc * 7.0f;
            float2 taps[8] = {
                float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
                float2(0.707f, 0.707f), float2(-0.707f, 0.707f), float2(0.707f, -0.707f), float2(-0.707f, -0.707f)
            };
            float3 accum = resolved;
            for (int i = 0; i < 8; ++i) {
                float2 suv = clamp(in.uv + taps[i] * rad_px * texel, float2(0.001f), float2(0.999f));
                accum += cur_hdr_tex.sample(linear_samp, suv).rgb;
            }
            resolved = accum * (1.0f / 9.0f);
        }
    }

    // Optional Depth-Reprojected Camera Motion Blur (zero-cost skip when disabled)
    if (frame.pp_dof_mb.w > 0.001f && length(mv) > 0.0005f) {
        float2 blur_v = clamp(mv * frame.pp_dof_mb.w, float2(-0.04f), float2(0.04f));
        float3 mb = resolved;
        for (int i = 1; i <= 3; ++i) {
            float2 suv = clamp(in.uv - blur_v * (float(i) * 0.333f), float2(0.001f), float2(0.999f));
            mb += cur_hdr_tex.sample(linear_samp, suv).rgb;
        }
        resolved = mb * 0.25f;
    }

    // Optional Radial Chromatic Aberration (zero-cost skip when disabled)
    if (frame.pp_grade.x > 0.001f) {
        float2 ca_off = in.ndc * frame.pp_grade.x * 0.006f;
        float r_ch = cur_hdr_tex.sample(linear_samp, clamp(in.uv + ca_off, float2(0.001f), float2(0.999f))).r;
        float b_ch = cur_hdr_tex.sample(linear_samp, clamp(in.uv - ca_off, float2(0.001f), float2(0.999f))).b;
        resolved = float3(mix(resolved.r, r_ch, 0.65f), resolved.g, mix(resolved.b, b_ch, 0.65f));
    }

    float auto_exp = ((flags & 32u) != 0u) ? clamp(exposure_buf[0].x, 0.5f, 3.0f) : 1.0f;
    float exp_mul = exp2(clamp(frame.sky_color.w, -2.0f, 2.0f) * 0.65f) * auto_exp;
    float3 lit = resolved * exp_mul;

    float bloom_amt = clamp(frame.post_params.y, 0.0f, 1.5f);
    if (((flags & 4u) != 0u) && bloom_amt > 1e-3f) {
        float3 bloom = bloom_tex.sample(linear_samp, in.uv).rgb;
        lit += bloom * (bloom_amt * 0.22f);
    }

    float3 col = ACESFilm(lit) * frame.scene_tint.rgb;

    // Color Grading: Saturation & Contrast (exact no-op when default 1.0)
    float sat = (frame.pp_grade.y > 0.001f) ? frame.pp_grade.y : 1.0f;
    float contrast = (frame.pp_grade.z > 0.001f) ? frame.pp_grade.z : 1.0f;
    if (abs(sat - 1.0f) > 1e-3f) {
        float luma = dot(col, float3(0.2126f, 0.7152f, 0.0722f));
        col = mix(float3(luma), col, sat);
    }
    if (abs(contrast - 1.0f) > 1e-3f) {
        col = clamp((col - 0.5f) * contrast + 0.5f, 0.0f, 1.0f);
    }

    float vig_strength = clamp(frame.post_params.x, 0.0f, 0.65f);
    if (vig_strength > 1e-3f) {
        float r2 = dot(in.ndc, in.ndc);
        col *= clamp(1.0f - r2 * vig_strength * 0.28f, 0.45f, 1.0f);
    }

    // Optional Film Grain
    if (frame.pp_grade.w > 0.001f) {
        float n = fract(sin(dot(in.position.xy + frame.camera_pos.w * 60.0f, float2(12.9898f, 78.233f))) * 43758.5453f);
        col = clamp(col + (n - 0.5f) * frame.pp_grade.w * 0.08f, 0.0f, 1.0f);
    }

    // Optional Camera Fade
    if (frame.pp_fade_sss.x > 0.001f) {
        col = mix(col, frame.pp_fade_color.rgb, clamp(frame.pp_fade_sss.x, 0.0f, 1.0f));
    }

    TaaTonemapOut o;
    o.display_srgb = float4(pow(clamp(col, 0.0f, 1.0f), float3(1.0f / 2.2f)), 1.0f);
    o.taa_history = float4(resolved, d);
    return o;
}

// ============================================================================
// Pass 7: Post-TAA 2D HUD & VioUI Canvas Pass (Smooth SDF Vector Typography)
// ============================================================================
struct HudVertex {
    float2 pos;
    float2 uv;
    float4 color;
    uint is_text;
};

struct HudVSOut {
    float4 position [[position]];
    float2 uv;
    float4 color;
    uint is_text;
};

vertex HudVSOut hud_vs(device const HudVertex* verts [[buffer(0)]],
                       uint vid [[vertex_id]]) {
    HudVertex v = verts[vid];
    HudVSOut o;
    o.position = float4(v.pos, 0.0f, 1.0f);
    o.uv = v.uv;
    o.color = v.color;
    o.is_text = v.is_text;
    return o;
}

fragment float4 hud_fs(HudVSOut in [[stage_in]],
                       texture2d<float> font_tex [[texture(0)]],
                       texture2d<float> hud_img_tex [[texture(1)]],
                       sampler linear_samp [[sampler(0)]]) {
    if (in.is_text == 3u) {
        return hud_img_tex.sample(linear_samp, in.uv) * in.color;
    }
    if (in.is_text != 0u) {
        float sdf = font_tex.sample(linear_samp, in.uv).r;
        float w = clamp(fwidth(sdf) * 0.75f, 0.025f, 0.12f);
        float a = smoothstep(0.50f - w, 0.50f + w, sdf);
        if (in.is_text == 2u) {
            // Crisp dark outline around glyph for high-contrast HUD readability
            float outline = smoothstep(0.36f - w, 0.36f + w, sdf);
            float3 rgb = mix(float3(0.02f, 0.02f, 0.03f), in.color.rgb, a);
            return float4(rgb, in.color.a * max(a, outline * 0.75f));
        }
        return float4(in.color.rgb, in.color.a * a);
    }
    return in.color;
}

// ============================================================================
// Dynamic GPU Compute 3D Global SDF Probe Ray-Marching (L1 SH Irradiance)
// ============================================================================
kernel void sdf_gi_probe_trace_kernel(
    constant GpuFrameConstants& frame            [[buffer(0)]],
    constant SdfGiUniforms& gi                   [[buffer(1)]],
    texture3d<float, access::sample> sdf_tex     [[texture(0)]],
    sampler linear_samp                          [[sampler(0)]],
    device float4* out_sh_probes                 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = gi.grid_dims.w;
    if (gid >= total) return;
    uint nx = max(gi.grid_dims.x, 1u);
    uint ny = max(gi.grid_dims.y, 1u);
    uint nz = max(gi.grid_dims.z, 1u);
    uint iz = gid / (nx * ny);
    uint rem = gid - iz * (nx * ny);
    uint iy = rem / nx;
    uint ix = rem - iy * nx;

    float3 frac = float3(
        (nx > 1u) ? (float(ix) / float(nx - 1u)) : 0.5f,
        (ny > 1u) ? (float(iy) / float(ny - 1u)) : 0.5f,
        (nz > 1u) ? (float(iz) / float(nz - 1u)) : 0.5f);
    float3 probe_pos = mix(gi.probe_bounds_min.xyz, gi.probe_bounds_max.xyz, frac);

    float3 L_sun = normalize(frame.sun_dir.xyz);
    float3 sun_rad = frame.sun_color.rgb * clamp(frame.sun_dir.w * 0.28f, 0.25f, 2.2f);
    float3 sky_rad = frame.sky_color.rgb * clamp(frame.sun_color.w * 0.35f, 0.20f, 1.8f);
    float3 bounce_albedo = float3(0.32f, 0.33f, 0.35f);

    float3 sh0 = float3(0.0f);
    float3 shx = float3(0.0f);
    float3 shy = float3(0.0f);
    float3 shz = float3(0.0f);
    float sky_hits = 0.0f;

    constexpr uint kNumRays = 24u;
    const float kGoldenAngle = 2.39996323f;
    uint pl_cnt = min(uint(frame.post_params.w), 16u);
    float3 ext = max(gi.bounds_max.xyz - gi.bounds_min.xyz, float3(1.0f));

    for (uint r = 0u; r < kNumRays; ++r) {
        float z = 1.0f - 2.0f * (float(r) + 0.5f) / float(kNumRays);
        float rad = sqrt(max(1.0f - z * z, 0.0f));
        float phi = kGoldenAngle * float(r);
        float3 dir = float3(cos(phi) * rad, sin(phi) * rad, z);

        float t = 18.0f;
        bool hit = false;
        float3 hit_p = probe_pos;
        if (gi.bounds_min.w > 0.5f) {
            for (int step = 0; step < 24; ++step) {
                hit_p = probe_pos + dir * t;
                float3 uvw = (hit_p - gi.bounds_min.xyz) / ext;
                if (any(uvw < float3(0.0f)) || any(uvw > float3(1.0f))) break;
                float d = sdf_tex.sample(linear_samp, clamp(uvw, float3(0.001f), float3(0.999f))).r;
                if (d < 14.0f) { hit = true; break; }
                t += max(d * 0.85f, 12.0f);
                if (t > 1800.0f) break;
            }
        }

        float3 L_in = float3(0.0f);
        if (hit) {
            // 4-tap tetrahedron SDF normal gradient
            const float eps = 12.0f;
            float d1 = SampleGlobalSDF(sdf_tex, linear_samp, gi, hit_p + float3( eps, -eps, -eps));
            float d2 = SampleGlobalSDF(sdf_tex, linear_samp, gi, hit_p + float3(-eps, -eps,  eps));
            float d3 = SampleGlobalSDF(sdf_tex, linear_samp, gi, hit_p + float3(-eps,  eps, -eps));
            float d4 = SampleGlobalSDF(sdf_tex, linear_samp, gi, hit_p + float3( eps,  eps,  eps));
            float3 n = normalize(float3(d1 - d2 - d3 + d4, -d1 - d2 + d3 + d4, -d1 + d2 - d3 + d4) + float3(0.0f, 0.0f, 1e-4f));
            float ndl = max(dot(n, L_sun), 0.0f);
            float hemi = n.z * 0.5f + 0.5f;
            L_in = bounce_albedo * (sun_rad * ndl + sky_rad * (0.25f + 0.35f * hemi));
            // Dynamic point light bounce
            for (uint li = 0u; li < pl_cnt; ++li) {
                float3 lp = frame.point_lights[li].pos_radius.xyz;
                float lrad = max(frame.point_lights[li].pos_radius.w, 1.0f);
                float3 ld = lp - hit_p;
                float ldist = length(ld);
                if (ldist < lrad && ldist > 1.0f) {
                    float att = clamp(1.0f - ldist / lrad, 0.0f, 1.0f);
                    float lndl = max(dot(n, ld / ldist), 0.0f);
                    L_in += bounce_albedo * frame.point_lights[li].color_inten.rgb *
                            (frame.point_lights[li].color_inten.w * 0.0004f * att * att * lndl);
                }
            }
        } else {
            // Unoccluded sky / ground dome
            sky_hits += 1.0f;
            L_in = EvaluatePhysicalSkyRadiance(dir, frame, false, false) * 0.55f;
        }

        const float w = 1.0f / float(kNumRays);
        sh0 += L_in * w;
        shx += L_in * (dir.x * w * 1.5f);
        shy += L_in * (dir.y * w * 1.5f);
        shz += L_in * (dir.z * w * 1.5f);
    }

    float sky_vis = sky_hits * (1.0f / float(kNumRays));
    uint base = gid * 4u;
    out_sh_probes[base + 0u] = float4(sh0, sky_vis);
    out_sh_probes[base + 1u] = float4(shx, 0.0f);
    out_sh_probes[base + 2u] = float4(shy, 0.0f);
    out_sh_probes[base + 3u] = float4(shz, 0.0f);
}

// ============================================================================
// 2-Pass Hi-Z Depth Pyramid Build (Conservative Max-Z for Standard [0..1] Z)
// ============================================================================
kernel void hiz_build_mip0_kernel(
    depth2d<float, access::read> depth_tex    [[texture(0)]],
    texture2d<float, access::write> hiz_mip0  [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = hiz_mip0.get_width();
    uint h = hiz_mip0.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float d = depth_tex.read(gid);
    hiz_mip0.write(float4(d, 0.0f, 0.0f, 0.0f), gid);
}

kernel void hiz_downsample_kernel(
    texture2d<float, access::read> src_mip    [[texture(0)]],
    texture2d<float, access::write> dst_mip   [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint dw = dst_mip.get_width();
    uint dh = dst_mip.get_height();
    if (gid.x >= dw || gid.y >= dh) return;
    uint sw = src_mip.get_width();
    uint sh = src_mip.get_height();
    uint2 p00 = uint2(min(gid.x * 2u, sw - 1u),      min(gid.y * 2u, sh - 1u));
    uint2 p10 = uint2(min(gid.x * 2u + 1u, sw - 1u), min(gid.y * 2u, sh - 1u));
    uint2 p01 = uint2(min(gid.x * 2u, sw - 1u),      min(gid.y * 2u + 1u, sh - 1u));
    uint2 p11 = uint2(min(gid.x * 2u + 1u, sw - 1u), min(gid.y * 2u + 1u, sh - 1u));
    float d0 = src_mip.read(p00).r;
    float d1 = src_mip.read(p10).r;
    float d2 = src_mip.read(p01).r;
    float d3 = src_mip.read(p11).r;
    float max_d = max(max(d0, d1), max(d2, d3));
    dst_mip.write(float4(max_d, 0.0f, 0.0f, 0.0f), gid);
}

// ============================================================================
// Metal 3 Hardware Mesh Shaders ([[object]] + [[mesh]]) with Hi-Z + DAG + Cone Culling
// ============================================================================
#if __METAL_VERSION__ >= 300

struct MeshletObjPayload {
    uint visible_meshlet_ids[32];
    uint visible_count;
};

struct GpuMeshletGroup {
    packed_float3 parent_bound_center;
    float         parent_bound_radius;
    float         group_error;
    float         parent_error;
    uint          first_meshlet;
    uint          meshlet_count;
};

struct GpuMeshletDrawParams {
    float4 frustum_planes[6];
    float4 lod_params;     // x=screen_err_px, y=proj_scale, z=viewport_h, w=max_scale
    float4 object_bound;   // xyz=world center, w=world radius (watertight LOD DAG cut)
    uint   meshlet_count;
    uint   hiz_enabled;
    uint   hiz_mip_count;
    uint   cull_flags;     // bit0=single-sided backface cone cull, bit1=use compacted visible_meshlet_ids
    uint   group_count;
    uint   max_visible_meshlets;
    uint   pad1;
    uint   pad2;
};

// GPU Compute Hierarchical Cluster-Group Meshlet Culler & Compactor -> MTLDispatchThreadgroupsIndirectArguments
kernel void meshlet_cull_compact_kernel(
    device const GpuMeshlet*        meshlets          [[buffer(0)]],
    device const GpuMeshletGroup*   groups            [[buffer(1)]],
    constant GpuFrameConstants&     frame             [[buffer(2)]],
    constant GpuDrawUniforms&       draw              [[buffer(3)]],
    constant GpuMeshletDrawParams&  mparams           [[buffer(4)]],
    device uint*                    visible_ids       [[buffer(5)]],
    device atomic_uint*             visible_count_buf [[buffer(6)]], // [0]=vis_count, [1..3]=MTLDispatchThreadgroupsIndirectArguments (x,y,z)
    texture2d<float>                hiz_tex           [[texture(0)]],
    sampler                         nearest_samp      [[sampler(0)]],
    uint mid [[thread_position_in_grid]])
{
    if (mid >= mparams.meshlet_count) return;
    GpuMeshlet m = meshlets[mid];
    float max_s = mparams.lod_params.w;
    float3 world_c = (draw.model * float4(float3(m.bound_center), 1.0f)).xyz;
    float world_r = m.bound_radius * max_s;

    // 1. 6-plane frustum sphere cull
    for (int p = 0; p < 6; ++p) {
        if (dot(mparams.frustum_planes[p].xyz, world_c) + mparams.frustum_planes[p].w < -world_r) return;
    }

    // 2. Watertight Cluster-Group LOD DAG cut (uses shared parent_bound sphere of sibling group!)
    float g_err = m.lod_error;
    float p_err = m.parent_error;
    float lod_dist = max(length(world_c - frame.camera_pos.xyz) - world_r, 1.0f);
    if (mparams.group_count > 0u && m.group_id < mparams.group_count) {
        GpuMeshletGroup grp = groups[m.group_id];
        float3 gw_c = (draw.model * float4(float3(grp.parent_bound_center), 1.0f)).xyz;
        float gw_r = grp.parent_bound_radius * max_s;
        lod_dist = max(length(gw_c - frame.camera_pos.xyz) - gw_r, 1.0f);
        g_err = grp.group_error;
        p_err = grp.parent_error;
    } else if (mparams.object_bound.w > 0.0f && mparams.object_bound.w < 2500.0f) {
        lod_dist = max(length(mparams.object_bound.xyz - frame.camera_pos.xyz) - mparams.object_bound.w, 1.0f);
    }
    float proj = mparams.lod_params.y;
    float err_px = (g_err * max_s * proj) / lod_dist;
    float parent_px = (p_err >= 1e20f) ? 1e30f : ((p_err * max_s * proj) / lod_dist);
    float thresh = mparams.lod_params.x;
    if (!(err_px <= thresh && parent_px > thresh)) return;

    // 3. Conservative Hi-Z Occlusion Cull against previous frame depth pyramid
    if (mparams.hiz_enabled != 0u) {
        float3 to_cam = normalize(frame.camera_pos.xyz - world_c);
        float3 front_pt = world_c + to_cam * world_r;
        float4 clip_front = frame.prev_view_proj * float4(front_pt, 1.0f);
        if (clip_front.w > 1.0f) {
            float3 ndc = clip_front.xyz / clip_front.w;
            float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
            if (uv.x > 0.02f && uv.x < 0.98f && uv.y > 0.02f && uv.y < 0.98f && ndc.z > 0.0f && ndc.z < 1.0f) {
                float dist_cam = max(length(world_c - frame.camera_pos.xyz), 1.0f);
                float screen_diam = (world_r * 2.0f * proj) / dist_cam;
                float mip = clamp(ceil(log2(max(screen_diam, 1.0f))), 0.0f, float(max(mparams.hiz_mip_count, 1u) - 1u));
                float hiz_max_z = hiz_tex.sample(nearest_samp, uv, level(mip)).r;
                if (ndc.z > hiz_max_z + 0.004f) return;
            }
        }
    }

    // 4. Compact visible meshlet ID and atomically grow indirect object-threadgroup count
    uint slot = atomic_fetch_add_explicit(&visible_count_buf[0], 1u, memory_order_relaxed);
    if (slot < mparams.max_visible_meshlets) {
        visible_ids[slot] = mid;
        uint needed_groups = (slot + 32u) / 32u;
        atomic_fetch_max_explicit(&visible_count_buf[1], needed_groups, memory_order_relaxed);
    }
}

[[object]] void meshlet_object_stage(
    object_data MeshletObjPayload& payload  [[payload]],
    mesh_grid_properties mgp,
    device const GpuMeshlet* meshlets       [[buffer(0)]],
    constant GpuFrameConstants& frame       [[buffer(1)]],
    constant GpuDrawUniforms& draw          [[buffer(2)]],
    constant GpuMeshletDrawParams& mparams  [[buffer(3)]],
    device const uint* compacted_vis_ids    [[buffer(4)]],
    device const uint* compacted_vis_count  [[buffer(5)]],
    texture2d<float> hiz_tex                [[texture(0)]],
    sampler nearest_samp                    [[sampler(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_count;
    if (tid == 0u) atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fast path: consume pre-compacted visible meshlet IDs from meshlet_cull_compact_kernel (drawMeshThreadgroupsWithIndirectBuffer)
    if ((mparams.cull_flags & 2u) != 0u) {
        uint vis_total = min(compacted_vis_count[0], mparams.max_visible_meshlets);
        uint idx = tg_id * 32u + tid;
        if (idx < vis_total) {
            uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
            if (slot < 32u) {
                payload.visible_meshlet_ids[slot] = compacted_vis_ids[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cnt = min(atomic_load_explicit(&tg_count, memory_order_relaxed), 32u);
            payload.visible_count = cnt;
            mgp.set_threadgroups_per_grid(uint3(cnt, 1u, 1u));
        }
        return;
    }

    uint mid = tg_id * 32u + tid;
    bool visible = false;
    if (mid < mparams.meshlet_count) {
        GpuMeshlet m = meshlets[mid];
        float3 world_c = (draw.model * float4(float3(m.bound_center), 1.0f)).xyz;
        float max_s = mparams.lod_params.w;
        float world_r = m.bound_radius * max_s;
        visible = true;

        // 1. 6-plane frustum sphere cull
        for (int p = 0; p < 6; ++p) {
            if (dot(mparams.frustum_planes[p].xyz, world_c) + mparams.frustum_planes[p].w < -world_r) {
                visible = false;
                break;
            }
        }

        // 2. Watertight Screen-space LOD DAG cut (object-level distance for compact actors; per-meshlet for world-spanning mega-meshes)
        if (visible) {
            float lod_dist = (mparams.object_bound.w > 0.0f && mparams.object_bound.w < 2500.0f)
                ? max(length(mparams.object_bound.xyz - frame.camera_pos.xyz) - mparams.object_bound.w, 1.0f)
                : max(length(world_c - frame.camera_pos.xyz) - world_r, 1.0f);
            float proj = mparams.lod_params.y;
            float err_px = (m.lod_error * max_s * proj) / lod_dist;
            float parent_px = (m.parent_error >= 1e20f) ? 1e30f : ((m.parent_error * max_s * proj) / lod_dist);
            float thresh = mparams.lod_params.x;
            if (!(err_px <= thresh && parent_px > thresh)) visible = false;
        }

        // 3. Normal-cone backface cull (only when single-sided backface culling is active)
        if (visible && ((mparams.cull_flags & 1u) != 0u) && m.cone_cutoff < 0.999f) {
            float3x3 nmat = float3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);
            float3 axis = normalize(nmat * float3(m.cone_axis));
            float3 to_c = world_c - frame.camera_pos.xyz;
            float dlen = length(to_c);
            if (dlen > world_r && dot(to_c, axis) >= m.cone_cutoff * dlen + world_r) {
                visible = false;
            }
        }

        // 4. Conservative Hi-Z Occlusion Cull against previous frame depth pyramid
        if (visible && mparams.hiz_enabled != 0u) {
            float3 to_cam = normalize(frame.camera_pos.xyz - world_c);
            float3 front_pt = world_c + to_cam * world_r;
            float4 clip_front = frame.prev_view_proj * float4(front_pt, 1.0f);
            if (clip_front.w > 1.0f) {
                float3 ndc = clip_front.xyz / clip_front.w;
                float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
                if (uv.x > 0.02f && uv.x < 0.98f && uv.y > 0.02f && uv.y < 0.98f && ndc.z > 0.0f && ndc.z < 1.0f) {
                    float dist_cam = max(length(world_c - frame.camera_pos.xyz), 1.0f);
                    float screen_diam = (world_r * 2.0f * mparams.lod_params.y) / dist_cam;
                    float mip = clamp(ceil(log2(max(screen_diam, 1.0f))), 0.0f, float(max(mparams.hiz_mip_count, 1u) - 1u));
                    float hiz_max_z = hiz_tex.sample(nearest_samp, uv, level(mip)).r;
                    if (ndc.z > hiz_max_z + 0.004f) {
                        visible = false;
                    }
                }
            }
        }
    }

    if (visible) {
        uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
        if (slot < 32u) {
            payload.visible_meshlet_ids[slot] = mid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cnt = min(atomic_load_explicit(&tg_count, memory_order_relaxed), 32u);
        payload.visible_count = cnt;
        mgp.set_threadgroups_per_grid(uint3(cnt, 1u, 1u));
    }
}

using VioMeshOutputType = metal::mesh<PbrVSOut, void, 64, 128, metal::topology::triangle>;

[[mesh]] void meshlet_mesh_stage(
    VioMeshOutputType out_mesh,
    const object_data MeshletObjPayload& payload [[payload]],
    device const GpuVertex* vertices             [[buffer(0)]],
    device const GpuMeshlet* meshlets            [[buffer(1)]],
    device const uint* meshlet_vertices          [[buffer(2)]],
    device const uchar* meshlet_triangles        [[buffer(3)]],
    constant GpuFrameConstants& frame            [[buffer(4)]],
    constant GpuDrawUniforms& draw               [[buffer(5)]],
    uint mg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (mg_id >= payload.visible_count) {
        if (tid == 0u) out_mesh.set_primitive_count(0u);
        return;
    }
    GpuMeshlet m = meshlets[payload.visible_meshlet_ids[mg_id]];
    uint vcnt = min(m.vertex_count, 64u);
    uint tcnt = min(m.triangle_count, 128u);

    float3x3 nmat = float3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);
    if (tid < vcnt) {
        uint global_vi = meshlet_vertices[m.vertex_offset + tid];
        GpuVertex v = vertices[global_vi];
        float4 wp = draw.model * float4(float3(v.pos), 1.0f);
        float4 clip = frame.view_proj * wp;
        float3 ln = normalize(UnpackNormal(v.normal));
        float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
        PbrVSOut vo;
        vo.position = clip;
        vo.position.xy += frame.jitter_params.xy * clip.w;
        vo.world_pos = wp.xyz;
        vo.world_normal = normalize(nmat * ln);
        vo.world_tangent = (abs(lt.w) > 0.5f) ? float4(normalize(nmat * lt.xyz), lt.w) : float4(0.0f);
        vo.uv = float2(v.u, v.v);
        vo.color = float4(v.color) * (1.0f / 255.0f);
        out_mesh.set_vertex(tid, vo);
    }

    for (uint t = tid; t < tcnt; t += 64u) {
        uint toff = m.triangle_offset + t * 3u;
        out_mesh.set_index(t * 3u + 0u, meshlet_triangles[toff + 0u]);
        out_mesh.set_index(t * 3u + 1u, meshlet_triangles[toff + 1u]);
        out_mesh.set_index(t * 3u + 2u, meshlet_triangles[toff + 2u]);
    }
    if (tid == 0u) {
        out_mesh.set_primitive_count(tcnt);
    }
}

#endif

// ============================================================================
// 3D Clustered Forward+ Dynamic Light Culling (16x9x24 clusters, up to 1,024 lights)
// ============================================================================
kernel void clustered_light_cull_kernel(
    constant GpuFrameConstants& frame            [[buffer(0)]],
    device const GpuClusteredLight* lights       [[buffer(1)]],
    constant uint4& light_info                   [[buffer(2)]], // x = light_count
    device uint2* out_cluster_grid               [[buffer(3)]],
    device uint* out_cluster_indices             [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= 16u || gid.y >= 9u || gid.z >= 24u) return;
    uint cidx = (gid.z * 9u + gid.y) * 16u + gid.x;
    uint base_off = cidx * 32u;
    uint lcnt = min(light_info.x, 1024u);

    // Compute world-space cluster bounding sphere via inverse view_proj at cluster center
    float2 uv0 = float2(float(gid.x) / 16.0f, float(gid.y) / 9.0f);
    float2 uv1 = float2(float(gid.x + 1u) / 16.0f, float(gid.y + 1u) / 9.0f);
    float2 uv_c = (uv0 + uv1) * 0.5f;
    float d0_m = 0.5f * pow(500.0f / 0.5f, float(gid.z) / 24.0f);
    float d1_m = 0.5f * pow(500.0f / 0.5f, float(gid.z + 1u) / 24.0f);
    float d_mid_cm = (d0_m + d1_m) * 50.0f;
    float d_half_cm = max((d1_m - d0_m) * 50.0f, 50.0f);

    float3 far_w = ReconstructWorldPos(uv_c, 0.999f, frame);
    float3 ray_d = normalize(far_w - frame.camera_pos.xyz);
    float3 cluster_center = frame.camera_pos.xyz + ray_d * d_mid_cm;
    float cluster_rad = length(float2(d_mid_cm * 0.16f, d_half_cm)) + 80.0f;

    uint found = 0u;
    for (uint i = 0u; i < lcnt && found < 32u; ++i) {
        float3 lp = lights[i].pos_radius.xyz;
        float lr = max(lights[i].pos_radius.w, 1.0f);
        float d2 = length_squared(lp - cluster_center);
        float rsum = lr + cluster_rad;
        if (d2 <= rsum * rsum) {
            out_cluster_indices[base_off + found] = i;
            found++;
        }
    }
    out_cluster_grid[cidx] = uint2(base_off, found);
}

// ============================================================================
// GPU-Driven Indirect Draw Culling (MTLIndirectCommandBuffer + Frustum/Hi-Z)
// ============================================================================
struct IndirectCullUniforms {
    float4 frustum_planes[6];
    uint   record_count;
    uint   hiz_enabled;
    uint   pad0;
    uint   pad1;
};

struct IndirectArgBuf {
    command_buffer icb [[id(0)]];
};

kernel void indirect_draw_cull_kernel(
    device const GpuIndirectDrawRecord* records  [[buffer(0)]],
    constant IndirectCullUniforms& cu            [[buffer(1)]],
    constant GpuFrameConstants& frame            [[buffer(2)]],
    device atomic_uint* out_vis_count            [[buffer(3)]],
    constant IndirectArgBuf& icb_arg             [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cu.record_count) return;
    GpuIndirectDrawRecord rec = records[gid];
    float3 wc = (rec.model * float4(rec.bound_center_radius.xyz, 1.0f)).xyz;
    float sx = length(rec.model[0].xyz);
    float sy = length(rec.model[1].xyz);
    float sz = length(rec.model[2].xyz);
    float wr = rec.bound_center_radius.w * max(sx, max(sy, sz));

    for (int p = 0; p < 6; ++p) {
        if (dot(cu.frustum_planes[p].xyz, wc) + cu.frustum_planes[p].w < -wr) {
            return;
        }
    }

    uint slot = atomic_fetch_add_explicit(out_vis_count, 1u, memory_order_relaxed);
    render_command cmd(icb_arg.icb, slot);
    (void)cmd;
    (void)frame;
}

struct IndirectCullUniformsEx {
    float4   frustum_planes[6];
    float4x4 view_proj;
    float4   screen_dims; // x=w, y=h, z=hiz_mip_count, w=0
    uint     record_count;
    uint     hiz_enabled;
    uint     pad0;
    uint     pad1;
};

static inline bool TestSphereHiZOccluded(float3 wc, float wr,
                                         constant IndirectCullUniformsEx& cu,
                                         device const GpuFrameConstants* frame_ptr,
                                         texture2d<float, access::sample> hiz_tex,
                                         sampler hiz_samp) {
    float d_cam = length(wc - frame_ptr->camera_pos.xyz);
    if (d_cam <= wr * 1.6f) return false;
    float2 uv_min = float2(1.0f, 1.0f);
    float2 uv_max = float2(0.0f, 0.0f);
    float min_ndc_z = 1.0f;
    for (int ci = 0; ci < 8; ++ci) {
        float3 corner = wc + float3(
            (ci & 1) ? wr : -wr,
            (ci & 2) ? wr : -wr,
            (ci & 4) ? wr : -wr);
        float4 cl = cu.view_proj * float4(corner, 1.0f);
        if (cl.w <= 0.1f) return false;
        float inv_w = 1.0f / cl.w;
        float3 ndc = cl.xyz * inv_w;
        float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        min_ndc_z = min(min_ndc_z, ndc.z);
    }
    if (min_ndc_z <= 0.0f || min_ndc_z >= 1.0f) return false;
    uv_min = clamp(uv_min, float2(0.0f), float2(1.0f));
    uv_max = clamp(uv_max, float2(0.0f), float2(1.0f));
    float span_px = max((uv_max.x - uv_min.x) * cu.screen_dims.x,
                        (uv_max.y - uv_min.y) * cu.screen_dims.y);
    float max_mip = max(cu.screen_dims.z - 1.0f, 0.0f);
    float mip = clamp(ceil(log2(max(span_px * 0.5f, 1.0f))), 0.0f, max_mip);
    float d00 = hiz_tex.sample(hiz_samp, float2(uv_min.x, uv_min.y), level(mip)).r;
    float d10 = hiz_tex.sample(hiz_samp, float2(uv_max.x, uv_min.y), level(mip)).r;
    float d01 = hiz_tex.sample(hiz_samp, float2(uv_min.x, uv_max.y), level(mip)).r;
    float d11 = hiz_tex.sample(hiz_samp, float2(uv_max.x, uv_max.y), level(mip)).r;
    float max_hiz = max(max(d00, d10), max(d01, d11));
    return (max_hiz < 0.9995f && min_ndc_z > max_hiz + 0.0025f);
}

kernel void indirect_encode_pbr_kernel(
    device const GpuIndirectDrawRecord* records          [[buffer(0)]],
    device const GpuIndirectMeshRef*    mesh_refs        [[buffer(1)]],
    device const GpuDrawUniforms*       draw_unifs       [[buffer(2)]],
    constant IndirectCullUniformsEx&    cu               [[buffer(3)]],
    device const GpuFrameConstants*     frame_ptr        [[buffer(4)]],
    device const IndirectSceneArgs*     scene_ptr        [[buffer(5)]],
    device atomic_uint*                 out_counts       [[buffer(6)]],
    constant IndirectArgBuf&            icb_arg          [[buffer(7)]],
    device uint*                        occluded_indices [[buffer(8)]],
    device atomic_uint*                 occluded_count   [[buffer(9)]],
    texture2d<float, access::sample>    hiz_tex          [[texture(0)]],
    sampler                             hiz_samp         [[sampler(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cu.record_count) return;
    GpuIndirectDrawRecord rec = records[gid];
    float3 wc = rec.bound_center_radius.xyz;
    float wr = rec.bound_center_radius.w;

    if (wr > 0.0f) {
        // 1. GPU 6-plane Frustum Culling
        for (int p = 0; p < 6; ++p) {
            if (dot(cu.frustum_planes[p].xyz, wc) + cu.frustum_planes[p].w < -wr) {
                atomic_fetch_add_explicit(&out_counts[1], 1u, memory_order_relaxed);
                return;
            }
        }
        // 2. Phase-1 GPU Hi-Z Occlusion Culling (prev-frame depth pyramid); append rejected candidates for Phase-2 retry!
        if (cu.hiz_enabled != 0u && TestSphereHiZOccluded(wc, wr, cu, frame_ptr, hiz_tex, hiz_samp)) {
            uint slot = atomic_fetch_add_explicit(occluded_count, 1u, memory_order_relaxed);
            if (slot < cu.record_count) {
                occluded_indices[slot] = gid;
            }
            atomic_fetch_add_explicit(&out_counts[1], 1u, memory_order_relaxed);
            return;
        }
    }

    atomic_fetch_add_explicit(&out_counts[0], 1u, memory_order_relaxed);
    GpuIndirectMeshRef mref = mesh_refs[gid];
    render_command cmd(icb_arg.icb, gid);
    cmd.set_vertex_buffer(mref.vbuf, 0);
    cmd.set_vertex_buffer(frame_ptr, 1);
    cmd.set_vertex_buffer(&draw_unifs[gid], 2);
    cmd.set_fragment_buffer(frame_ptr, 0);
    cmd.set_fragment_buffer(&draw_unifs[gid], 1);
    cmd.set_fragment_buffer(scene_ptr, 2);
    if (mref.use_16bit != 0u) {
        cmd.draw_indexed_primitives(primitive_type::triangle, rec.index_count,
                                    mref.ibuf16 + rec.first_index, 1u, 0, gid);
    } else {
        cmd.draw_indexed_primitives(primitive_type::triangle, rec.index_count,
                                    mref.ibuf32 + rec.first_index, 1u, 0, gid);
    }
}

// Phase-2 Two-Phase Hi-Z Occlusion Re-Test Kernel: re-tests ONLY Phase-1 Hi-Z-rejected draws
// against the newly built current-frame Hi-Z pyramid, rescuing disoccluded draws with zero 1-frame pop!
kernel void indirect_encode_pbr_phase2_kernel(
    device const GpuIndirectDrawRecord* records          [[buffer(0)]],
    device const GpuIndirectMeshRef*    mesh_refs        [[buffer(1)]],
    device const GpuDrawUniforms*       draw_unifs       [[buffer(2)]],
    constant IndirectCullUniformsEx&    cu               [[buffer(3)]],
    device const GpuFrameConstants*     frame_ptr        [[buffer(4)]],
    device const IndirectSceneArgs*     scene_ptr        [[buffer(5)]],
    device atomic_uint*                 out_counts       [[buffer(6)]],
    constant IndirectArgBuf&            icb_arg          [[buffer(7)]],
    device const uint*                  occluded_indices [[buffer(8)]],
    device const atomic_uint*           occluded_count   [[buffer(9)]],
    texture2d<float, access::sample>    hiz_tex          [[texture(0)]],
    sampler                             hiz_samp         [[sampler(0)]],
    uint tid [[thread_position_in_grid]])
{
    uint occ_n = min(atomic_load_explicit(occluded_count, memory_order_relaxed), cu.record_count);
    if (tid >= occ_n) return;
    uint gid = occluded_indices[tid];
    if (gid >= cu.record_count) return;
    atomic_fetch_add_explicit(&out_counts[3], 1u, memory_order_relaxed);

    GpuIndirectDrawRecord rec = records[gid];
    float3 wc = rec.bound_center_radius.xyz;
    float wr = rec.bound_center_radius.w;
    if (wr > 0.0f && cu.hiz_enabled != 0u && TestSphereHiZOccluded(wc, wr, cu, frame_ptr, hiz_tex, hiz_samp)) {
        return; // Still truly occluded in current frame
    }

    // Rescued! Newly disoccluded draw — encode into Phase-2 ICB
    atomic_fetch_add_explicit(&out_counts[2], 1u, memory_order_relaxed);
    GpuIndirectMeshRef mref = mesh_refs[gid];
    render_command cmd(icb_arg.icb, gid);
    cmd.set_vertex_buffer(mref.vbuf, 0);
    cmd.set_vertex_buffer(frame_ptr, 1);
    cmd.set_vertex_buffer(&draw_unifs[gid], 2);
    cmd.set_fragment_buffer(frame_ptr, 0);
    cmd.set_fragment_buffer(&draw_unifs[gid], 1);
    cmd.set_fragment_buffer(scene_ptr, 2);
    if (mref.use_16bit != 0u) {
        cmd.draw_indexed_primitives(primitive_type::triangle, rec.index_count,
                                    mref.ibuf16 + rec.first_index, 1u, 0, gid);
    } else {
        cmd.draw_indexed_primitives(primitive_type::triangle, rec.index_count,
                                    mref.ibuf32 + rec.first_index, 1u, 0, gid);
    }
}

// ============================================================================
// GPU-Feedback Runtime Virtual Texturing (RVT / SVT) Tile Request Kernel
// ============================================================================
kernel void rvt_feedback_kernel(
    constant GpuFrameConstants&   frame           [[buffer(0)]],
    constant GpuRvtUniforms&      rvt_u           [[buffer(1)]],
    device atomic_uint*           feedback_counts [[buffer(2)]],
    depth2d<float, access::read>  depth_tex       [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (rvt_u.dims_enabled.w == 0u) return;
    uint w = depth_tex.get_width();
    uint h = depth_tex.get_height();
    uint2 px = gid * 8u + uint2(4u, 4u);
    if (px.x >= w || px.y >= h) return;
    float d = depth_tex.read(px);
    if (d <= 0.0f || d >= 0.9998f) return;

    float2 uv = (float2(px) + 0.5f) / float2(float(w), float(h));
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 wpos = frame.inv_view_proj * float4(ndc, d, 1.0f);
    if (abs(wpos.w) < 1e-5f) return;
    float3 wp = wpos.xyz / wpos.w;

    float2 vuv = (wp.xy - rvt_u.world_min_inv_size.xy) * rvt_u.world_min_inv_size.zw;
    if (any(vuv < float2(0.0f)) || any(vuv > float2(1.0f))) return;

    float dist = length(wp - frame.camera_pos.xyz);
    uint mip = clamp(uint(floor(log2(max(dist / 600.0f, 1.0f)))), 0u, 3u);
    uint pt_w = max(rvt_u.dims_enabled.x, 1u);
    uint pt_h = max(rvt_u.dims_enabled.y, 1u);
    uint gw = max(min(pt_w >> mip, 8u), 1u);
    uint gh = max(min(pt_h >> mip, 8u), 1u);
    uint tx = min(uint(vuv.x * float(gw)), gw - 1u);
    uint ty = min(uint(vuv.y * float(gh)), gh - 1u);
    atomic_fetch_add_explicit(&feedback_counts[mip * 64u + ty * 8u + tx], 1u, memory_order_relaxed);
}

// ============================================================================
// Screen-Space Motion Vectors Kernel (Per-Object Velocity + Camera Reprojection for MetalFX)
// ============================================================================
kernel void compute_motion_vectors_kernel(
    constant GpuFrameConstants& frame              [[buffer(0)]],
    depth2d<float, access::read> depth_tex         [[texture(0)]],
    texture2d<float, access::write> motion_tex     [[texture(1)]],
    texture2d<float, access::read> object_vel_tex  [[texture(2)]],
    texture2d<uint, access::read> actor_id_tex     [[texture(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = motion_tex.get_width();
    uint h = motion_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 dims = float2(float(w), float(h));
    uint pick = actor_id_tex.read(gid).r;
    if (pick != 0u) {
        float2 obj_uv_delta = object_vel_tex.read(gid).xy;
        motion_tex.write(float4(obj_uv_delta * dims, 0.0f, 0.0f), gid);
        return;
    }
    float d = depth_tex.read(gid);
    if (d >= 0.9998f) {
        motion_tex.write(float4(0.0f), gid);
        return;
    }
    float2 uv = (float2(gid) + 0.5f) / dims;
    float3 wp = ReconstructWorldPos(uv, d, frame);
    float4 prev_clip = frame.prev_view_proj * float4(wp, 1.0f);
    float2 prev_uv = prev_clip.xy / max(abs(prev_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
    float2 mv_px = (prev_uv - uv) * dims;
    motion_tex.write(float4(mv_px, 0.0f, 0.0f), gid);
}

// ============================================================================
// 3D Froxel Volumetric Fog (Light Shafts / God Rays: Inject + Beer-Lambert Integrate)
// ============================================================================
kernel void volumetric_fog_inject_kernel(
    constant GpuFrameConstants& frame                  [[buffer(0)]],
    depth2d_array<float, access::sample> shadow_arr    [[texture(0)]],
    texture3d<float, access::write> out_scatter_tex    [[texture(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint w = out_scatter_tex.get_width();
    uint h = out_scatter_tex.get_height();
    uint d_slices = out_scatter_tex.get_depth();
    if (gid.x >= w || gid.y >= h || gid.z >= d_slices) return;

    float2 uv = (float2(gid.xy) + 0.5f) / float2(float(w), float(h));
    float z_frac = (float(gid.z) + 0.5f) / float(d_slices);
    float dist_m = 0.5f * pow(200.0f / 0.5f, z_frac);
    float3 far_w = ReconstructWorldPos(uv, 0.999f, frame);
    float3 ray_d = normalize(far_w - frame.camera_pos.xyz);
    float3 wp = frame.camera_pos.xyz + ray_d * (dist_m * 100.0f);

    float base_dens = (frame.fog_params.x > 1e-5f) ? (frame.fog_params.x * 12.0f) : 0.0022f;
    float h_fall = (frame.fog_params.y > 1e-5f) ? frame.fog_params.y : 0.0005f;
    float sigma_t = base_dens * exp(-max(wp.z, 0.0f) * h_fall);

    float3 L = normalize(frame.sun_dir.xyz);
    float cos_t = dot(ray_d, L);
    float g = 0.65f;
    float phase = (1.0f - g * g) / max(4.0f * 3.14159265f * pow(max(1.0f + g * g - 2.0f * g * cos_t, 0.05f), 1.5f), 1e-3f);
    float shadow = SampleCascadeShadowPCF(shadow_arr, frame, wp, float3(0.0f), dist_m * 100.0f, 0.5f, float2(gid.xy));

    float3 fog_tint = (frame.fog_params.x > 1e-5f) ? frame.fog_color.rgb : float3(0.62f, 0.74f, 0.88f);
    float3 in_scatter = (frame.sun_color.rgb * shadow * phase * 0.95f + frame.sky_color.rgb * 0.18f) * fog_tint * sigma_t;
    out_scatter_tex.write(float4(in_scatter, sigma_t), gid);
}

kernel void volumetric_fog_integrate_kernel(
    texture3d<float, access::read> scatter_tex       [[texture(0)]],
    texture3d<float, access::write> out_accum_tex    [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_accum_tex.get_width();
    uint h = out_accum_tex.get_height();
    uint d_slices = out_accum_tex.get_depth();
    if (gid.x >= w || gid.y >= h) return;

    float3 accum_light = float3(0.0f);
    float transmittance = 1.0f;
    float prev_m = 0.5f;
    for (uint z = 0u; z < d_slices; ++z) {
        float next_m = 0.5f * pow(200.0f / 0.5f, float(z + 1u) / float(d_slices));
        float step_m = max(next_m - prev_m, 0.05f);
        prev_m = next_m;

        float4 s = scatter_tex.read(uint3(gid, z));
        float slice_trans = exp(-s.a * step_m);
        float3 slice_int = (s.rgb * (1.0f - slice_trans)) / max(s.a, 1e-5f);
        accum_light += transmittance * slice_int;
        transmittance *= slice_trans;
        out_accum_tex.write(float4(accum_light, transmittance), uint3(gid, z));
    }
}

// ============================================================================
// Live Metal 3 Hardware Ray Tracing (Inline RayQuery against Scene TLAS)
// ============================================================================
#if __METAL_VERSION__ >= 300
kernel void rt_shadows_reflections_gi_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> hdr_tex                   [[texture(2)]],
    texture2d<float, access::write> out_rt_tex                 [[texture(3)]],
    sampler nearest_samp                                       [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_rt_tex.get_width();
    uint h = out_rt_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = depth_tex.sample(nearest_samp, uv);
    float4 nr = normal_rough_tex.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_rt_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float3 P = ReconstructWorldPos(uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float3 V = normalize(frame.camera_pos.xyz - P);
    float3 L = normalize(frame.sun_dir.xyz);

    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);

    // 1. Hardware RT sun shadow ray
    float shadow_vis = 1.0f;
    if (dot(N, L) > 0.01f) {
        raytracing::ray sray;
        sray.origin = P + N * 6.0f;
        sray.direction = L;
        sray.min_distance = 2.0f;
        sray.max_distance = 12000.0f;
        isect.accept_any_intersection(true);
        auto hit = isect.intersect(sray, tlas);
        shadow_vis = (hit.type == raytracing::intersection_type::none) ? 1.0f : 0.15f;
    }

    // 2. Hardware RT specular reflection ray
    float3 refl_col = float3(0.0f);
    float3 R = reflect(-V, N);
    {
        raytracing::ray rray;
        rray.origin = P + N * 6.0f;
        rray.direction = R;
        rray.min_distance = 4.0f;
        rray.max_distance = 8000.0f;
        isect.accept_any_intersection(false);
        auto rhit = isect.intersect(rray, tlas);
        if (rhit.type == raytracing::intersection_type::triangle) {
            float3 hp = rray.origin + rray.direction * rhit.distance;
            float4 hclip = frame.view_proj * float4(hp, 1.0f);
            float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
            if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                refl_col = min(hdr_tex.sample(nearest_samp, huv).rgb, float3(4.0f));
            } else {
                refl_col = frame.sky_color.rgb * 0.35f + frame.sun_color.rgb * 0.20f;
            }
        } else {
            float up = clamp(R.z, 0.0f, 1.0f);
            refl_col = mix(frame.sky_color.rgb * 0.45f, frame.sky_color.rgb * 0.95f, up);
        }
    }

    out_rt_tex.write(float4(refl_col, shadow_vis), gid);
}

static inline float RtHash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

static inline float RtLuminance(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

static inline float3 FireflySoftClamp(float3 rgb, float knee, float cap) {
    float l = RtLuminance(rgb);
    if (l <= knee) return rgb;
    float span = max(cap - knee, 1e-3f);
    float mapped = knee + span * (1.0f - exp(-(l - knee) / span));
    return rgb * (mapped / max(l, 1e-5f));
}

static inline float RestirTargetPdf(float3 rgb) {
    return max(RtLuminance(rgb), 0.01f);
}

struct GpuRtInstanceMeta {
    float4 albedo_rough;   // rgb = linear albedo, w = roughness
    float4 emissive_flags; // rgb = linear emissive radiance, w = flags
};

kernel void rt_multi_bounce_gi_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& rt_params                                  [[buffer(2)]], // x = frame_counter, y = meta_count
    device const GpuRtInstanceMeta* inst_meta                  [[buffer(3)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> hdr_tex                   [[texture(2)]],
    texture2d<float, access::write> out_rt_tex                 [[texture(3)]],
    texture2d<float, access::write> out_res_rad                [[texture(4)]],
    texture2d<float, access::write> out_res_meta               [[texture(5)]],
    sampler nearest_samp                                       [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_rt_tex.get_width();
    uint h = out_rt_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = depth_tex.sample(nearest_samp, uv);
    float4 nr = normal_rough_tex.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_rt_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        out_res_rad.write(float4(0.0f), gid);
        out_res_meta.write(float4(0.0f), gid);
        return;
    }

    float3 P = ReconstructWorldPos(uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float rough = clamp(nr.a, 0.05f, 0.98f);
    float3 V = normalize(frame.camera_pos.xyz - P);
    float3 L = normalize(frame.sun_dir.xyz);
    uint meta_cnt = rt_params.y;
    bool use_restir = ((uint(frame.jitter_params.w) & 8192u) != 0u);

    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);

    // 1. Hardware RT area soft sun shadow ray (jittered solar disc cone -> SVGF soft penumbra)
    float shadow_vis = 1.0f;
    if (dot(N, L) > 0.01f) {
        float3 s_up = (abs(L.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 s_t = normalize(cross(s_up, L));
        float3 s_b = cross(L, s_t);
        float s_seed = float(rt_params.x & 255u) * 1.6180339f;
        float su1 = RtHash12(float2(gid) + float2(s_seed * 13.7f, 7.3f));
        float su2 = RtHash12(float2(gid) + float2(19.1f, s_seed * 29.3f));
        float s_ang = 6.2831853f * su1;
        float s_rad = 0.028f * sqrt(clamp(su2, 0.0f, 1.0f));
        float3 L_soft = normalize(L + s_t * (cos(s_ang) * s_rad) + s_b * (sin(s_ang) * s_rad));
        raytracing::ray sray;
        sray.origin = P + N * 6.0f;
        sray.direction = L_soft;
        sray.min_distance = 2.0f;
        sray.max_distance = 12000.0f;
        isect.accept_any_intersection(true);
        auto hit = isect.intersect(sray, tlas);
        shadow_vis = (hit.type == raytracing::intersection_type::none) ? 1.0f : 0.15f;
    }

    // 2. True 2-Bounce Hardware RT GGX Glossy Specular Reflection (with per-instance albedo + emissive + glossy 2nd bounce)
    float3 refl_col = float3(0.0f);
    float3 R_perf = reflect(-V, N);
    float3 R = R_perf;
    if (rough > 0.08f) {
        float3 r_up = (abs(R_perf.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 r_t = normalize(cross(r_up, R_perf));
        float3 r_b = cross(R_perf, r_t);
        float r_seed = float(rt_params.x & 255u) * 2.137f;
        float ru1 = RtHash12(float2(gid) + float2(r_seed * 23.1f, 3.7f));
        float ru2 = RtHash12(float2(gid) + float2(11.3f, r_seed * 37.9f));
        float ggx_a = clamp(rough * rough, 0.006f, 0.65f);
        float r_phi = 6.2831853f * ru1;
        float r_cone = ggx_a * sqrt(clamp(ru2, 0.0f, 0.98f)) * 0.45f;
        float3 R_jit = normalize(R_perf + r_t * (cos(r_phi) * r_cone) + r_b * (sin(r_phi) * r_cone));
        if (dot(R_jit, N) > 0.02f) R = R_jit;
    }
    {
        raytracing::ray rray;
        rray.origin = P + N * 6.0f;
        rray.direction = R;
        rray.min_distance = 4.0f;
        rray.max_distance = 8000.0f;
        isect.accept_any_intersection(false);
        auto rhit = isect.intersect(rray, tlas);
        if (rhit.type == raytracing::intersection_type::triangle) {
            float3 hit_albedo = float3(0.8f);
            float hit_rough = 0.5f;
            float3 hit_emissive = float3(0.0f);
            if (meta_cnt > 0u) {
                uint midx = min(rhit.instance_id, meta_cnt - 1u);
                hit_albedo = inst_meta[midx].albedo_rough.rgb;
                hit_rough = clamp(inst_meta[midx].albedo_rough.a, 0.05f, 0.98f);
                hit_emissive = inst_meta[midx].emissive_flags.rgb;
            }
            float3 hp = rray.origin + rray.direction * rhit.distance;
            float4 hclip = frame.view_proj * float4(hp, 1.0f);
            float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
            bool hit_on_screen = (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f);
            if (hit_on_screen) {
                refl_col = FireflySoftClamp(hdr_tex.sample(nearest_samp, huv).rgb + hit_emissive, 2.5f, 5.5f);
            } else {
                refl_col = hit_albedo * (frame.sky_color.rgb * 0.35f + frame.sun_color.rgb * 0.25f) + hit_emissive;
            }

            // Second specular bounce for glossy/metallic hit surfaces (mirrors & metals reflecting emissives/sky)
            if (hit_rough < 0.45f) {
                float3 hit_N = normalize(-rray.direction + float3(0.0f, 0.0f, 0.35f));
                if (hit_on_screen) {
                    float4 hnr = normal_rough_tex.sample(nearest_samp, huv);
                    if (hnr.a > 0.001f) {
                        hit_N = normalize(hnr.xyz * 2.0f - 1.0f);
                    }
                }
                float3 R2 = reflect(rray.direction, hit_N);
                raytracing::ray rray2;
                rray2.origin = hp + hit_N * 6.0f;
                rray2.direction = R2;
                rray2.min_distance = 4.0f;
                rray2.max_distance = 6000.0f;
                isect.accept_any_intersection(false);
                auto rhit2 = isect.intersect(rray2, tlas);
                float3 bounce2 = float3(0.0f);
                if (rhit2.type == raytracing::intersection_type::triangle) {
                    float3 a2 = float3(0.75f);
                    float3 e2 = float3(0.0f);
                    if (meta_cnt > 0u) {
                        uint midx2 = min(rhit2.instance_id, meta_cnt - 1u);
                        a2 = inst_meta[midx2].albedo_rough.rgb;
                        e2 = inst_meta[midx2].emissive_flags.rgb;
                    }
                    float3 hp2 = rray2.origin + rray2.direction * rhit2.distance;
                    float4 hc2 = frame.view_proj * float4(hp2, 1.0f);
                    float2 huv2 = hc2.xy / max(abs(hc2.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                    if (hc2.w > 0.1f && huv2.x > 0.01f && huv2.x < 0.99f && huv2.y > 0.01f && huv2.y < 0.99f) {
                        bounce2 = FireflySoftClamp(hdr_tex.sample(nearest_samp, huv2).rgb + e2, 2.0f, 4.5f);
                    } else {
                        bounce2 = a2 * (frame.sky_color.rgb * 0.30f + frame.sun_color.rgb * 0.22f) + e2;
                    }
                } else {
                    bounce2 = EvaluatePhysicalSkyRadiance(R2, frame, false, false) * 0.55f;
                }
                float b2_w = (1.0f - hit_rough / 0.45f) * 0.45f;
                refl_col = mix(refl_col, hit_albedo * bounce2 + hit_emissive, b2_w);
            }
        } else {
            refl_col = EvaluatePhysicalSkyRadiance(R, frame, false, false) * 0.65f;
        }
    }

    // 3. Multi-Bounce Diffuse GI with 2-Candidate RIS + Energy-Preserving Firefly Clamp -> ReSTIR Reservoir
    float3 res_rad = float3(0.0f);
    float3 res_dir = N;
    float res_W = 0.0f;
    float res_M = 0.0f;
    float3 out_rgb = refl_col;

    if ((uint(frame.jitter_params.w) & 512u) != 0u) {
        float3 ref_up = (abs(N.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 T = normalize(cross(ref_up, N));
        float3 B = cross(N, T);

        float wsum = 0.0f;
        float selected_p = 0.01f;
        const uint cand_count = use_restir ? 2u : 1u;

        for (uint ci = 0u; ci < cand_count; ++ci) {
            float fseed = float((rt_params.x * 2u + ci) & 255u) * 1.6180339f;
            float u1 = RtHash12(float2(gid) + float2(fseed * 17.3f + float(ci) * 11.1f, fseed * 31.7f));
            float u2 = RtHash12(float2(gid) + float2(fseed * 43.1f + 7.1f, fseed * 19.9f + 13.7f + float(ci) * 5.3f));
            float u_sel = RtHash12(float2(gid) + float2(fseed * 23.7f + 3.9f, fseed * 53.3f + float(ci) * 17.0f));
            float phi = 6.2831853f * u1;
            float r_disk = sqrt(clamp(u2, 0.0f, 0.9999f));
            float z_hemi = sqrt(max(1.0f - u2, 0.0f));
            float3 gi_dir = normalize(T * (cos(phi) * r_disk) + B * (sin(phi) * r_disk) + N * z_hemi);

            raytracing::ray gray;
            gray.origin = P + N * 6.0f;
            gray.direction = gi_dir;
            gray.min_distance = 6.0f;
            gray.max_distance = 6000.0f;
            isect.accept_any_intersection(false);
            auto ghit = isect.intersect(gray, tlas);

            float3 gi_col = float3(0.0f);
            if (ghit.type == raytracing::intersection_type::triangle) {
                float3 hit_albedo = float3(0.8f);
                float3 hit_emissive = float3(0.0f);
                if (meta_cnt > 0u) {
                    uint midx = min(ghit.instance_id, meta_cnt - 1u);
                    hit_albedo = inst_meta[midx].albedo_rough.rgb;
                    hit_emissive = inst_meta[midx].emissive_flags.rgb;
                }
                float3 hp = gray.origin + gray.direction * ghit.distance;
                float4 hclip = frame.view_proj * float4(hp, 1.0f);
                float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                    gi_col = hdr_tex.sample(nearest_samp, huv).rgb * 0.65f + hit_emissive * 0.85f;
                } else {
                    float sun_up = max(L.z, 0.05f);
                    float3 direct_approx = frame.sun_color.rgb * sun_up * 0.45f
                                         + EvaluatePhysicalSkyRadiance(float3(0.0f, 0.0f, 1.0f), frame, false, false) * 0.25f;
                    gi_col = hit_albedo * direct_approx * 0.65f + hit_emissive * 0.85f;
                }
            } else {
                gi_col = EvaluatePhysicalSkyRadiance(gi_dir, frame, false, false) * 0.45f;
            }
            gi_col = FireflySoftClamp(gi_col, 1.6f, 3.6f);

            float p_hat = RestirTargetPdf(gi_col);
            wsum += p_hat;
            res_M += 1.0f;
            if (ci == 0u || u_sel * wsum < p_hat) {
                res_rad = gi_col;
                res_dir = gi_dir;
                selected_p = p_hat;
            }
        }
        res_W = (wsum > 1e-5f && res_M > 0.0f) ? clamp((wsum / res_M) / max(selected_p, 1e-4f), 0.0f, 4.0f) : 0.0f;

        if (!use_restir) {
            float3 gi_eval = FireflySoftClamp(res_rad * res_W, 1.6f, 3.6f);
            out_rgb = mix(refl_col, gi_eval, clamp(rough * 0.85f, 0.15f, 0.90f));
        }
    }

    out_rt_tex.write(float4(out_rgb, shadow_vis), gid);
    out_res_rad.write(float4(res_rad, res_W), gid);
    out_res_meta.write(float4(res_dir, res_M), gid);
}

kernel void rt_restir_temporal_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant uint4& restir_params                     [[buffer(1)]], // x = reset_history (0/1), y = frame_counter
    texture2d<float, access::sample> cur_res_rad      [[texture(0)]],
    texture2d<float, access::sample> cur_res_meta     [[texture(1)]],
    texture2d<float, access::sample> prev_res_rad     [[texture(2)]],
    texture2d<float, access::sample> prev_res_meta    [[texture(3)]],
    depth2d<float, access::sample> cur_depth_tex      [[texture(4)]],
    texture2d<float, access::sample> cur_normal_tex   [[texture(5)]],
    texture2d<float, access::sample> prev_depth_tex   [[texture(6)]],
    texture2d<float, access::sample> prev_normal_tex  [[texture(7)]],
    texture2d<float, access::write> out_res_rad       [[texture(8)]],
    texture2d<float, access::write> out_res_meta      [[texture(9)]],
    sampler nearest_samp                              [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_res_rad.get_width();
    uint h = out_res_rad.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = cur_depth_tex.sample(nearest_samp, uv);
    float4 nr = cur_normal_tex.sample(nearest_samp, uv);
    float4 c_rad = cur_res_rad.sample(nearest_samp, uv);
    float4 c_meta = cur_res_meta.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_res_rad.write(float4(0.0f), gid);
        out_res_meta.write(float4(0.0f), gid);
        return;
    }

    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float3 wp = ReconstructWorldPos(uv, d, frame);
    float4 prev_clip = frame.prev_view_proj * float4(wp, 1.0f);
    float2 prev_uv = prev_clip.xy / max(abs(prev_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;

    float3 out_r = c_rad.rgb;
    float3 out_dir = c_meta.xyz;
    float p_cur = RestirTargetPdf(c_rad.rgb);
    float wsum = p_cur * c_rad.a * max(c_meta.a, 1.0f);
    float total_M = max(c_meta.a, 1.0f);
    float sel_p = p_cur;

    if (restir_params.x == 0u && prev_clip.w > 0.01f &&
        prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
        float prev_d = prev_depth_tex.sample(nearest_samp, prev_uv).r;
        float4 prev_nr = prev_normal_tex.sample(nearest_samp, prev_uv);
        if (prev_nr.a > 0.001f && abs(d - prev_d) < 0.015f) {
            float3 prev_N = normalize(prev_nr.xyz * 2.0f - 1.0f);
            if (dot(N, prev_N) > 0.85f) {
                float4 p_rad = prev_res_rad.sample(nearest_samp, prev_uv);
                float4 p_meta = prev_res_meta.sample(nearest_samp, prev_uv);
                float prev_M = min(p_meta.a, 20.0f);
                if (prev_M > 0.5f) {
                    float p_prev = RestirTargetPdf(p_rad.rgb);
                    float w_prev = p_prev * p_rad.a * prev_M;
                    wsum += w_prev;
                    total_M += prev_M;
                    float u = RtHash12(float2(gid) + float2(float(restir_params.y & 255u) * 13.7f, 29.3f));
                    if (u * wsum < w_prev) {
                        out_r = p_rad.rgb;
                        out_dir = p_meta.xyz;
                        sel_p = p_prev;
                    }
                }
            }
        }
    }

    float out_W = (wsum > 1e-5f && total_M > 0.0f) ? clamp((wsum / total_M) / max(sel_p, 1e-4f), 0.0f, 4.0f) : 0.0f;
    out_res_rad.write(float4(out_r, out_W), gid);
    out_res_meta.write(float4(out_dir, min(total_M, 24.0f)), gid);
}

kernel void rt_restir_spatial_kernel(
    constant uint4& restir_params                     [[buffer(0)]], // x = frame_counter, y = radius_px
    texture2d<float, access::sample> cur_refl_tex     [[texture(0)]],
    texture2d<float, access::sample> src_res_rad      [[texture(1)]],
    texture2d<float, access::sample> src_res_meta     [[texture(2)]],
    depth2d<float, access::sample> depth_tex          [[texture(3)]],
    texture2d<float, access::sample> normal_rough_tex [[texture(4)]],
    texture2d<float, access::write> out_rt_tex        [[texture(5)]],
    texture2d<float, access::write> out_res_rad       [[texture(6)]],
    texture2d<float, access::write> out_res_meta      [[texture(7)]],
    sampler nearest_samp                              [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_rt_tex.get_width();
    uint h = out_rt_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 texel = 1.0f / float2(float(w), float(h));
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float4 refl_sh = cur_refl_tex.sample(nearest_samp, uv);
    float c_d = depth_tex.sample(nearest_samp, uv);
    float4 c_nr = normal_rough_tex.sample(nearest_samp, uv);
    float4 c_rad = src_res_rad.sample(nearest_samp, uv);
    float4 c_meta = src_res_meta.sample(nearest_samp, uv);
    if (c_d >= 0.9998f || c_nr.a <= 0.001f) {
        out_rt_tex.write(refl_sh, gid);
        out_res_rad.write(float4(0.0f), gid);
        out_res_meta.write(float4(0.0f), gid);
        return;
    }

    float3 c_N = normalize(c_nr.xyz * 2.0f - 1.0f);
    float c_rough = clamp(c_nr.a, 0.05f, 0.98f);

    // Combine center reservoir + 6 spatial neighbors in a temporally rotated Vogel disk
    float3 out_r = c_rad.rgb;
    float3 out_dir = c_meta.xyz;
    float p_c = RestirTargetPdf(c_rad.rgb);
    float c_M = max(c_meta.a, 1.0f);
    float wsum = p_c * c_rad.a * c_M;
    float total_M = c_M;
    float sel_p = p_c;

    // Also maintain a bilateral spatial mean estimate to completely eliminate residual firefly variance
    float3 mean_gi = FireflySoftClamp(c_rad.rgb * c_rad.a, 1.6f, 3.6f);
    float mean_w = 1.0f;

    float base_ang = RtHash12(float2(gid) + float2(float(restir_params.x & 255u) * 7.31f, 19.13f)) * 6.2831853f;
    float rad_px = float(max(restir_params.y, 6u));
    const int kSpatialCount = 6;

    for (int s = 0; s < kSpatialCount; ++s) {
        float frac = (float(s) + 0.5f) / float(kSpatialCount);
        float r_off = sqrt(frac) * rad_px;
        float ang = base_ang + float(s) * 2.3999632f;
        float2 suv = clamp(uv + float2(cos(ang), sin(ang)) * r_off * texel, float2(0.001f), float2(0.999f));

        float q_d = depth_tex.sample(nearest_samp, suv);
        float4 q_nr = normal_rough_tex.sample(nearest_samp, suv);
        if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
        if (abs(c_d - q_d) > 0.015f) continue;
        float3 q_N = normalize(q_nr.xyz * 2.0f - 1.0f);
        float ndot = dot(c_N, q_N);
        if (ndot < 0.85f) continue;
        float q_rough = clamp(q_nr.a, 0.05f, 0.98f);
        if (abs(c_rough - q_rough) > 0.30f) continue;

        float4 q_rad = src_res_rad.sample(nearest_samp, suv);
        float4 q_meta = src_res_meta.sample(nearest_samp, suv);
        float q_M = min(q_meta.a, 24.0f);
        if (q_M <= 0.5f) continue;

        // Cosine hemisphere visibility alignment for neighbor's GI sample direction
        float dir_cos = max(dot(c_N, normalize(q_meta.xyz + float3(1e-5f))), 0.0f);
        float p_q = RestirTargetPdf(q_rad.rgb) * (0.25f + 0.75f * dir_cos);
        float w_q = p_q * q_rad.a * q_M;
        wsum += w_q;
        total_M += q_M;

        float u = RtHash12(float2(gid) + float2(float(s) * 19.7f + float(restir_params.x & 63u) * 3.7f, 41.9f));
        if (u * wsum < w_q) {
            out_r = q_rad.rgb;
            out_dir = q_meta.xyz;
            sel_p = max(p_q, 0.01f);
        }

        float bw = pow(ndot, 12.0f) * exp(-abs(c_d - q_d) * 120.0f);
        mean_gi += FireflySoftClamp(q_rad.rgb * q_rad.a, 1.6f, 3.6f) * bw;
        mean_w += bw;
    }

    float out_W = (wsum > 1e-5f && total_M > 0.0f) ? clamp((wsum / total_M) / max(sel_p, 1e-4f), 0.0f, 3.5f) : 0.0f;
    float3 res_gi = FireflySoftClamp(out_r * out_W, 1.6f, 3.6f);
    float3 smooth_gi = mean_gi / max(mean_w, 1e-4f);
    float3 gi_final = mix(res_gi, smooth_gi, 0.65f);

    float3 combined = mix(refl_sh.rgb, gi_final, clamp(c_rough * 0.88f, 0.12f, 0.92f));
    out_rt_tex.write(float4(combined, refl_sh.a), gid);
    out_res_rad.write(float4(out_r, out_W), gid);
    out_res_meta.write(float4(out_dir, min(total_M, 24.0f)), gid);
}

kernel void rt_svgf_temporal_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant uint4& svgf_params                       [[buffer(1)]], // x = reset_history (0/1)
    texture2d<float, access::sample> cur_rt_tex       [[texture(0)]],
    texture2d<float, access::sample> prev_hist_tex    [[texture(1)]],
    texture2d<float, access::sample> prev_moments_tex [[texture(2)]],
    depth2d<float, access::sample> cur_depth_tex      [[texture(3)]],
    texture2d<float, access::sample> cur_normal_tex   [[texture(4)]],
    texture2d<float, access::sample> prev_depth_tex   [[texture(5)]],
    texture2d<float, access::sample> prev_normal_tex  [[texture(6)]],
    texture2d<float, access::write> out_hist_tex      [[texture(7)]],
    texture2d<float, access::write> out_moments_tex   [[texture(8)]],
    sampler linear_samp                               [[sampler(0)]],
    sampler nearest_samp                              [[sampler(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_hist_tex.get_width();
    uint h = out_hist_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float4 cur = cur_rt_tex.sample(nearest_samp, uv);
    float d = cur_depth_tex.sample(nearest_samp, uv);
    float4 nr = cur_normal_tex.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_hist_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        out_moments_tex.write(float4(0.0f), gid);
        return;
    }

    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float3 wp = ReconstructWorldPos(uv, d, frame);
    float4 prev_clip = frame.prev_view_proj * float4(wp, 1.0f);
    float2 prev_uv = prev_clip.xy / max(abs(prev_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;

    bool valid = false;
    if (svgf_params.x == 0u && prev_clip.w > 0.01f &&
        prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
        float prev_d = prev_depth_tex.sample(nearest_samp, prev_uv).r;
        float4 prev_nr = prev_normal_tex.sample(nearest_samp, prev_uv);
        if (prev_nr.a > 0.001f && abs(d - prev_d) < 0.015f) {
            float3 prev_N = normalize(prev_nr.xyz * 2.0f - 1.0f);
            if (dot(N, prev_N) > 0.85f) {
                valid = true;
            }
        }
    }

    float alpha = valid ? 0.12f : 1.0f;
    float4 prev_hist = valid ? prev_hist_tex.sample(linear_samp, prev_uv) : cur;
    float4 prev_mom = valid ? prev_moments_tex.sample(linear_samp, prev_uv) : float4(0.0f);

    float4 filtered = mix(prev_hist, cur, alpha);
    float luma = dot(cur.rgb, float3(0.2126f, 0.7152f, 0.0722f));
    float m1 = mix(prev_mom.x, luma, alpha);
    float m2 = mix(prev_mom.y, luma * luma, alpha);
    float variance = max(m2 - m1 * m1, 0.0f);
    float hist_len = valid ? min(prev_mom.w + 1.0f, 32.0f) : 1.0f;

    out_hist_tex.write(filtered, gid);
    out_moments_tex.write(float4(m1, m2, variance, hist_len), gid);
}

kernel void rt_svgf_atrous_kernel(
    constant uint4& step_info                         [[buffer(0)]], // x = step_size (1, 2, 4)
    texture2d<float, access::sample> src_rt_tex       [[texture(0)]],
    texture2d<float, access::sample> moments_tex      [[texture(1)]],
    depth2d<float, access::sample> depth_tex          [[texture(2)]],
    texture2d<float, access::sample> normal_rough_tex [[texture(3)]],
    texture2d<float, access::write> dst_rt_tex        [[texture(4)]],
    sampler nearest_samp                              [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dst_rt_tex.get_width();
    uint h = dst_rt_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 texel = 1.0f / float2(float(w), float(h));
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float4 c_rt = src_rt_tex.sample(nearest_samp, uv);
    float c_d = depth_tex.sample(nearest_samp, uv);
    float4 c_nr = normal_rough_tex.sample(nearest_samp, uv);
    if (c_d >= 0.9998f || c_nr.a <= 0.001f) {
        dst_rt_tex.write(c_rt, gid);
        return;
    }

    float3 c_N = normalize(c_nr.xyz * 2.0f - 1.0f);
    float c_rough = clamp(c_nr.a, 0.05f, 0.98f);
    float c_luma = dot(c_rt.rgb, float3(0.2126f, 0.7152f, 0.0722f));
    float4 c_mom = moments_tex.sample(nearest_samp, uv);
    float variance = max(c_mom.z, 1e-4f);
    float step_f = float(max(step_info.x, 1u));
    // Wave 6 Track 3: Split Diffuse/Specular edge-stopping (crisp mirror/glossy specular vs wide diffuse GI)
    float spec_mask = 1.0f - smoothstep(0.12f, 0.42f, c_rough);
    float rough_guide = mix(1.40f, 0.36f, spec_mask);
    float sigma_l = 4.0f * sqrt(variance) * rough_guide + mix(0.065f, 0.028f, spec_mask);
    float sigma_z = (0.012f * mix(1.15f, 0.65f, spec_mask)) * step_f + 1e-4f;
    float normal_pow = mix(18.0f, 96.0f, spec_mask);
    float rough_stop = mix(3.5f, 10.0f, spec_mask);

    const float kGauss[3] = { 1.0f, 0.6666667f, 0.1666667f };
    float4 sum = float4(0.0f);
    float wsum = 0.0f;
    float3 nb_min = c_rt.rgb;
    float3 nb_max = c_rt.rgb;
    float nb_luma_sum = c_luma;
    float nb_luma_sq = c_luma * c_luma;
    float nb_luma_cnt = 1.0f;
    float nb_luma_max1 = 0.0f;
    float nb_luma_max2 = 0.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float2 suv = clamp(uv + float2(float(dx), float(dy)) * step_f * texel, float2(0.001f), float2(0.999f));
            float4 q_rt = src_rt_tex.sample(nearest_samp, suv);
            if (dx == 0 && dy == 0) {
                sum += q_rt;
                wsum += 1.0f;
                continue;
            }
            float q_d = depth_tex.sample(nearest_samp, suv);
            float4 q_nr = normal_rough_tex.sample(nearest_samp, suv);
            if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
            float3 q_N = normalize(q_nr.xyz * 2.0f - 1.0f);
            float q_luma = dot(q_rt.rgb, float3(0.2126f, 0.7152f, 0.0722f));

            float w_g = kGauss[abs(dx)] * kGauss[abs(dy)];
            float w_n = pow(max(dot(c_N, q_N), 0.0f), normal_pow);
            float w_z = exp(-abs(c_d - q_d) / sigma_z);
            float w_l = exp(-abs(c_luma - q_luma) / sigma_l);
            float w_r = exp(-abs(c_rough - clamp(q_nr.a, 0.05f, 0.98f)) * rough_stop);
            float weight = w_g * w_n * w_z * w_l * w_r;
            if (abs(dx) <= 1 && abs(dy) <= 1) {
                nb_min = min(nb_min, q_rt.rgb);
                nb_max = max(nb_max, q_rt.rgb);
                nb_luma_sum += q_luma;
                nb_luma_sq += q_luma * q_luma;
                nb_luma_cnt += 1.0f;
                if (w_n > 0.35f && w_z > 0.35f) {
                    if (q_luma > nb_luma_max1) {
                        nb_luma_max2 = nb_luma_max1;
                        nb_luma_max1 = q_luma;
                    } else if (q_luma > nb_luma_max2) {
                        nb_luma_max2 = q_luma;
                    }
                }
            }
            sum += q_rt * weight;
            wsum += weight;
        }
    }

    float4 filtered = sum / max(wsum, 1e-5f);
    // Wave 6 Track 3: 3x3 local luminance mean/variance + 2nd-order firefly outlier clamping on pass 0
    if (step_info.x == 1u) {
        float fluma = dot(filtered.rgb, float3(0.2126f, 0.7152f, 0.0722f));
        float nb_mu = nb_luma_sum / max(nb_luma_cnt, 1.0f);
        float nb_sig = sqrt(max(nb_luma_sq / max(nb_luma_cnt, 1.0f) - nb_mu * nb_mu, 0.0f));
        float var_cap = nb_mu + 2.25f * nb_sig + 0.14f;
        float ord_cap = (nb_luma_max2 > 0.0f) ? (nb_luma_max2 * 1.35f + 0.12f) : var_cap;
        float cap_luma = min(var_cap, ord_cap);
        if (fluma > cap_luma) {
            filtered.rgb *= (cap_luma / max(fluma, 1e-5f));
        }
    }
    // Clamp glossy reflection shimmer strictly inside the local 3x3 neighborhood envelope
    float clamp_strength = 1.0f - smoothstep(0.08f, 0.45f, c_rough);
    filtered.rgb = mix(filtered.rgb, clamp(filtered.rgb, nb_min, nb_max), clamp_strength * 0.65f);
    dst_rt_tex.write(filtered, gid);
}

kernel void rt_copy_gbuffer_history_kernel(
    depth2d<float, access::sample> cur_depth_tex     [[texture(0)]],
    texture2d<float, access::sample> cur_normal_tex  [[texture(1)]],
    texture2d<float, access::write> out_prev_depth   [[texture(2)]],
    texture2d<float, access::write> out_prev_normal  [[texture(3)]],
    sampler nearest_samp                             [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_prev_depth.get_width();
    uint h = out_prev_depth.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = cur_depth_tex.sample(nearest_samp, uv);
    float4 nr = cur_normal_tex.sample(nearest_samp, uv);
    out_prev_depth.write(float4(d, 0.0f, 0.0f, 0.0f), gid);
    out_prev_normal.write(nr, gid);
}
#endif

// ============================================================================
// VSM GPU Page Marking Compute Kernel
// ============================================================================
kernel void vsm_mark_pages_kernel(
    constant GpuFrameConstants& frame      [[buffer(0)]],
    constant VsmGpuUniforms& vsm_u         [[buffer(1)]],
    depth2d<float, access::read> depth_tex [[texture(0)]],
    device atomic_uint* page_req_buf       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (vsm_u.params.x == 0u) return;
    uint w = depth_tex.get_width();
    uint h = depth_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float d = depth_tex.read(gid);
    if (d >= 0.9998f) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 wp = ReconstructWorldPos(uv, d, frame);
    uint pages_per_axis = max(vsm_u.params.y, 1u);
    uint pages_per_clipmap = pages_per_axis * pages_per_axis;

    for (uint lvl = 0u; lvl < 4u; ++lvl) {
        float4 sc = vsm_u.clipmap_vp[lvl] * float4(wp, 1.0f);
        if (abs(sc.w) < 1e-5f) continue;
        float3 ndc = sc.xyz / sc.w;
        float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (suv.x >= 0.01f && suv.x <= 0.99f && suv.y >= 0.01f && suv.y <= 0.99f &&
            ndc.z > 0.0f && ndc.z < 1.0f) {
            uint vx = min(pages_per_axis - 1u, uint(floor(suv.x * float(pages_per_axis))));
            uint vy = min(pages_per_axis - 1u, uint(floor(suv.y * float(pages_per_axis))));
            uint flat_idx = lvl * pages_per_clipmap + vy * pages_per_axis + vx;
            atomic_store_explicit(&page_req_buf[flat_idx], 1u, memory_order_relaxed);
            return;
        }
    }
}

// ============================================================================
// GPU Compute Particle Simulation & Billboard Shaders
// ============================================================================
static inline float3 ComputeParticleCurl(float3 pos, float freq, float time_s) {
    float fx = pos.x * freq;
    float fy = pos.y * freq;
    float fz = pos.z * freq;
    float t = time_s * 1.7f;

    float dpsi_z_dy = -sin(fy - t);
    float dpsi_y_dz =  cos(fz + t);

    float dpsi_x_dz = -sin(fz - t);
    float dpsi_z_dx =  cos(fx + t);

    float dpsi_y_dx = -sin(fx - t);
    float dpsi_x_dy =  cos(fy + t);

    return float3(dpsi_z_dy - dpsi_y_dz,
                  dpsi_x_dz - dpsi_z_dx,
                  dpsi_y_dx - dpsi_x_dy);
}

kernel void particle_sim_kernel(
    device GpuParticleState* particles    [[buffer(0)]],
    constant GpuParticleSimParams& params [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.count) return;
    GpuParticleState p = particles[gid];
    float life = p.vel_life.w;
    float dt = params.gravity_dt.w;
    if (life <= 0.0f) return;
    float new_age = p.pos_age.w + dt;
    if (new_age >= life) {
        p.pos_age.w = life;
        p.vel_life.w = 0.0f;
        p.color.w = 0.0f;
        p.size_flags.x = 0.0f;
        particles[gid] = p;
        return;
    }
    p.pos_age.w = new_age;

    float3 acc = params.gravity_dt.xyz;
    float curl_str = params.drag_curl.y;
    if (abs(curl_str) > 1e-6f) {
        acc += ComputeParticleCurl(p.pos_age.xyz, params.drag_curl.z, params.drag_curl.w) * curl_str;
    }

    float drag = params.drag_curl.x;
    float drag_factor = (drag > 0.0f) ? max(0.0f, 1.0f - drag * dt) : 1.0f;
    float3 vel = (p.vel_life.xyz + acc * dt) * drag_factor;
    p.vel_life.xyz = vel;
    p.pos_age.xyz += vel * dt;

    float alpha = clamp(new_age / life, 0.0f, 1.0f);
    p.size_flags.x = mix(p.size_flags.y, p.size_flags.z, alpha);
    p.color = mix(params.start_color, params.end_color, alpha);
    particles[gid] = p;
}

struct ParticleBillboardVSOut {
    float4 position [[position]];
    float2 uv;
    float4 color;
};

struct ParticleBillboardUniforms {
    float4 cam_right;
    float4 cam_up;
};

vertex ParticleBillboardVSOut particle_billboard_vs(
    device const GpuParticleState* particles [[buffer(0)]],
    constant GpuFrameConstants& frame        [[buffer(1)]],
    constant ParticleBillboardUniforms& pbu  [[buffer(2)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]])
{
    GpuParticleState p = particles[iid];
    ParticleBillboardVSOut o;
    if (p.vel_life.w <= 0.0f) {
        o.position = float4(0.0f, 0.0f, 2.0f, 1.0f);
        o.uv = float2(0.0f);
        o.color = float4(0.0f);
        return o;
    }
    const float2 corners[6] = {
        float2(-0.5f, -0.5f), float2( 0.5f, -0.5f), float2( 0.5f,  0.5f),
        float2(-0.5f, -0.5f), float2( 0.5f,  0.5f), float2(-0.5f,  0.5f)
    };
    float2 c = corners[vid % 6u];
    float sz = max(p.size_flags.x, 0.01f);
    float3 wp = p.pos_age.xyz + pbu.cam_right.xyz * (c.x * sz) + pbu.cam_up.xyz * (c.y * sz);
    o.position = frame.view_proj * float4(wp, 1.0f);
    o.uv = c + 0.5f;
    o.color = p.color;
    return o;
}

fragment PbrMRTOut particle_billboard_fs(ParticleBillboardVSOut in [[stage_in]]) {
    float2 d = in.uv * 2.0f - 1.0f;
    float r2 = dot(d, d);
    if (r2 > 1.0f) discard_fragment();
    float soft = clamp(1.0f - r2, 0.0f, 1.0f);
    float a = in.color.a * soft * soft;
    if (a < 0.004f) discard_fragment();
    PbrMRTOut o;
    o.hdr_color = float4(in.color.rgb, a);
    o.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
    return o;
}

// ============================================================================
// Wave 5 Track 3 & 5: Per-Object Motion Vectors (RG16F) + Semantic Actor Pick ID (R32Uint)
// ============================================================================
struct ObjectVelPickUniforms {
    float4x4 model;
    float4x4 prev_model;
    uint4    id_flags; // x = actor_pick_id
};

struct ObjectVelPickVSOut {
    float4 position  [[position]];
    float4 curr_clip;
    float4 prev_clip;
    uint   actor_pick_id [[flat]];
};

struct ObjectVelPickMRTOut {
    float2 velocity      [[color(0)]];
    uint   actor_pick_id [[color(1)]];
};

vertex ObjectVelPickVSOut object_vel_pick_vs(
    device const GpuVertex* verts              [[buffer(0)]],
    constant GpuFrameConstants& frame          [[buffer(1)]],
    constant ObjectVelPickUniforms& obj        [[buffer(2)]],
    device const float4* prev_skinned_pos      [[buffer(3)]],
    uint vid [[vertex_id]])
{
    GpuVertex v = verts[vid];
    float4 curr_local = float4(float3(v.pos), 1.0f);
    float4 prev_local = (obj.id_flags.y != 0u) ? float4(prev_skinned_pos[vid].xyz, 1.0f) : curr_local;
    float4 curr_w = obj.model * curr_local;
    float4 prev_w = obj.prev_model * prev_local;
    ObjectVelPickVSOut o;
    o.curr_clip = frame.view_proj * curr_w;
    o.prev_clip = frame.prev_view_proj * prev_w;
    o.position = o.curr_clip;
    o.actor_pick_id = obj.id_flags.x;
    return o;
}

fragment ObjectVelPickMRTOut object_vel_pick_fs(ObjectVelPickVSOut in [[stage_in]]) {
    float2 curr_uv = in.curr_clip.xy / max(abs(in.curr_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
    float2 prev_uv = in.prev_clip.xy / max(abs(in.prev_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
    ObjectVelPickMRTOut o;
    o.velocity = prev_uv - curr_uv;
    o.actor_pick_id = in.actor_pick_id;
    return o;
}

// ============================================================================
// Wave 5 Track 2: 3D Perlin-Worley Volumetric Cloud Noise Generator & Ray-Marcher
// ============================================================================
struct GpuCloudUniformsMsl {
    float4 altitude_coverage; // x=base_alt, y=top_alt, z=coverage, w=enabled
    float4 scattering_wind;   // x=g_fwd, y=g_back, z=wind_offset, w=shadow_strength
};

static inline float CloudHash31(float3 p) {
    p = fract(p * 0.1031f);
    p += dot(p, p.yzx + 33.33f);
    return fract((p.x + p.y) * p.z);
}

static inline float CloudValueNoise3D(float3 p, float period) {
    float3 i = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0f - 2.0f * f);
    float3 i0 = fmod(i + period * 16.0f, period);
    float3 i1 = fmod(i0 + 1.0f, period);
    float c000 = CloudHash31(float3(i0.x, i0.y, i0.z));
    float c100 = CloudHash31(float3(i1.x, i0.y, i0.z));
    float c010 = CloudHash31(float3(i0.x, i1.y, i0.z));
    float c110 = CloudHash31(float3(i1.x, i1.y, i0.z));
    float c001 = CloudHash31(float3(i0.x, i0.y, i1.z));
    float c101 = CloudHash31(float3(i1.x, i0.y, i1.z));
    float c011 = CloudHash31(float3(i0.x, i1.y, i1.z));
    float c111 = CloudHash31(float3(i1.x, i1.y, i1.z));
    return mix(mix(mix(c000, c100, u.x), mix(c010, c110, u.x), u.y),
               mix(mix(c001, c101, u.x), mix(c011, c111, u.x), u.y), u.z);
}

static inline float CloudWorley3D(float3 p, float period) {
    float3 c = floor(p);
    float min_d2 = 9.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                float3 cell = c + float3(float(dx), float(dy), float(dz));
                float3 wc = fmod(cell + period * 16.0f, period);
                float3 jitter = float3(CloudHash31(wc + 1.3f), CloudHash31(wc + 7.1f), CloudHash31(wc + 13.7f));
                float3 d = (cell + jitter) - p;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return clamp(1.0f - sqrt(min_d2), 0.0f, 1.0f);
}

kernel void cloud_noise_3d_kernel(
    texture3d<float, access::write> out_noise [[texture(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint w = out_noise.get_width();
    uint h = out_noise.get_height();
    uint d = out_noise.get_depth();
    if (gid.x >= w || gid.y >= h || gid.z >= d) return;
    float3 uvw = (float3(gid) + 0.5f) / float3(float(w), float(h), float(d));
    float p0 = CloudValueNoise3D(uvw * 4.0f, 4.0f);
    float p1 = CloudValueNoise3D(uvw * 8.0f, 8.0f);
    float w0 = CloudWorley3D(uvw * 4.0f, 4.0f);
    float w1 = CloudWorley3D(uvw * 8.0f, 8.0f);
    float base_shape = clamp((p0 * 0.65f + p1 * 0.35f) * 0.55f + (w0 * 0.70f + w1 * 0.30f) * 0.45f, 0.0f, 1.0f);
    float detail = clamp(w1 * 0.75f + p1 * 0.25f, 0.0f, 1.0f);
    out_noise.write(float4(base_shape, detail, w0, 1.0f), gid);
}

static inline float HGPhaseCloud(float cos_t, float g) {
    float g2 = g * g;
    return (1.0f - g2) / max(4.0f * 3.14159265f * pow(max(1.0f + g2 - 2.0f * g * cos_t, 0.04f), 1.5f), 1e-3f);
}

static inline float SampleCloudDensity3D(float3 wp, constant GpuCloudUniformsMsl& cu,
                                         texture3d<float, access::sample> noise3d, sampler samp) {
    float base_z = cu.altitude_coverage.x;
    float top_z = max(cu.altitude_coverage.y, base_z + 10000.0f);
    float h = clamp((wp.z - base_z) / (top_z - base_z), 0.0f, 1.0f);
    float height_grad = smoothstep(0.0f, 0.18f, h) * smoothstep(1.0f, 0.62f, h);
    if (height_grad <= 0.001f) return 0.0f;
    float3 uvw = float3((wp.x + cu.scattering_wind.z) * 0.0000028f, wp.y * 0.0000028f, h);
    float4 ns = noise3d.sample(samp, uvw);
    float eroded = ns.r - (1.0f - ns.g) * 0.22f;
    float cov = clamp(cu.altitude_coverage.z, 0.15f, 0.92f);
    return clamp((eroded - (1.0f - cov)) / max(cov, 0.1f), 0.0f, 1.0f) * height_grad;
}

fragment float4 volumetric_clouds_3d_fs(
    FullscreenVSOut in [[stage_in]],
    constant GpuFrameConstants& frame             [[buffer(0)]],
    constant GpuCloudUniformsMsl& cu              [[buffer(1)]],
    texture2d<float, access::sample> hdr_in       [[texture(0)]],
    depth2d<float, access::sample> depth_tex      [[texture(1)]],
    texture3d<float, access::sample> cloud_noise  [[texture(2)]],
    sampler clamp_samp                            [[sampler(0)]],
    sampler wrap_samp                             [[sampler(1)]])
{
    float4 base_col = hdr_in.sample(clamp_samp, in.uv);
    if (cu.altitude_coverage.w < 0.5f) return base_col;

    float d = depth_tex.sample(clamp_samp, in.uv);
    float3 L = normalize(frame.sun_dir.xyz);
    if (d < 0.9998f) {
        // Project volumetric cloud shadows onto world terrain & actors
        float3 wp = ReconstructWorldPos(in.uv, d, frame);
        float mid_z = 0.5f * (cu.altitude_coverage.x + cu.altitude_coverage.y);
        float t_sh = max((mid_z - wp.z) / max(abs(L.z), 0.15f), 0.0f);
        float3 sp = wp + L * t_sh;
        float cd = SampleCloudDensity3D(sp, cu, cloud_noise, wrap_samp);
        float sh_trans = mix(1.0f, exp(-cd * 2.8f), clamp(cu.scattering_wind.w, 0.0f, 1.0f));
        return float4(base_col.rgb * clamp(sh_trans, 0.30f, 1.0f), base_col.a);
    }

    float3 far_w = ReconstructWorldPos(in.uv, 0.9995f, frame);
    float3 rd = normalize(far_w - frame.camera_pos.xyz);
    if (rd.z < 0.025f) return base_col;

    float base_z = cu.altitude_coverage.x;
    float top_z = max(cu.altitude_coverage.y, base_z + 10000.0f);
    float t0 = max((base_z - frame.camera_pos.z) / rd.z, 0.0f);
    float t1 = max((top_z - frame.camera_pos.z) / rd.z, t0 + 1000.0f);
    t1 = min(t1, t0 + 1400000.0f);

    const int kSteps = 28;
    float step_len = (t1 - t0) / float(kSteps);
    float cos_t = dot(rd, L);
    float phase = mix(HGPhaseCloud(cos_t, cu.scattering_wind.x), HGPhaseCloud(cos_t, cu.scattering_wind.y), 0.30f);

    float trans = 1.0f;
    float3 light_accum = float3(0.0f);
    for (int i = 0; i < kSteps; ++i) {
        if (trans < 0.02f) break;
        float t = t0 + (float(i) + 0.5f) * step_len;
        float3 p = frame.camera_pos.xyz + rd * t;
        float dens = SampleCloudDensity3D(p, cu, cloud_noise, wrap_samp);
        if (dens > 0.004f) {
            // 3-step sun light march for Beer-Powder multiple scattering & dark cloud bottoms
            float sun_od = 0.0f;
            float sun_step = (top_z - base_z) * 0.16f;
            for (int j = 0; j < 3; ++j) {
                sun_od += SampleCloudDensity3D(p + L * (sun_step * (float(j) + 0.6f)), cu, cloud_noise, wrap_samp);
            }
            float beer = exp(-sun_od * 1.45f);
            float powder = 1.0f - exp(-sun_od * 2.8f);
            float scatter = max(beer, 0.28f * exp(-sun_od * 0.35f)) * mix(0.65f, 1.35f, powder);
            float3 sun_lit = frame.sun_color.rgb * (2.6f * scatter * (0.45f + phase * 1.8f));
            float3 amb_lit = mix(frame.sky_color.rgb * 0.42f, frame.sky_color.rgb * 0.85f, clamp((p.z - base_z) / (top_z - base_z), 0.0f, 1.0f));
            float sigma = dens * 0.000018f * step_len;
            float step_trans = exp(-sigma);
            light_accum += trans * (sun_lit + amb_lit) * (1.0f - step_trans);
            trans *= step_trans;
        }
    }
    float horizon_fade = smoothstep(0.025f, 0.14f, rd.z);
    float3 final_col = mix(base_col.rgb, base_col.rgb * trans + light_accum, horizon_fade);
    return float4(final_col, base_col.a);
}

// ============================================================================
// Wave 5 Track 2: 3D Eulerian Navier-Stokes Smoke & Fire Volumetric Ray-Marcher
// ============================================================================
struct GpuFluidVolumeUniformsMsl {
    float4 bounds_min; // xyz = world min, w = enabled
    float4 bounds_max; // xyz = world max, w = density_scale
    float4 params;     // x = fire_intensity, y = buoyancy, z = vorticity, w = grid_dim
};

static inline float3 FireBlackbodyRamp(float temp) {
    float t = clamp(temp, 0.0f, 3.0f);
    float3 c0 = float3(0.0f, 0.0f, 0.0f);
    float3 c1 = float3(1.1f, 0.12f, 0.01f);
    float3 c2 = float3(2.4f, 0.82f, 0.08f);
    float3 c3 = float3(4.2f, 3.4f, 1.9f);
    if (t < 0.6f) return mix(c0, c1, t / 0.6f);
    if (t < 1.5f) return mix(c1, c2, (t - 0.6f) / 0.9f);
    return mix(c2, c3, clamp((t - 1.5f) / 1.5f, 0.0f, 1.0f));
}

fragment float4 fluid3d_raymarch_fs(
    FullscreenVSOut in [[stage_in]],
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant GpuFluidVolumeUniformsMsl& fu            [[buffer(1)]],
    depth2d<float, access::sample> depth_tex          [[texture(0)]],
    texture3d<float, access::sample> fluid_vol_tex    [[texture(1)]],
    sampler clamp_samp                                [[sampler(0)]])
{
    if (fu.bounds_min.w < 0.5f) discard_fragment();

    float d = depth_tex.sample(clamp_samp, in.uv);
    float3 far_w = ReconstructWorldPos(in.uv, 0.9995f, frame);
    float3 ro = frame.camera_pos.xyz;
    float3 rd = normalize(far_w - ro);
    float max_scene_t = 1e6f;
    if (d < 0.9998f) {
        float3 hit_w = ReconstructWorldPos(in.uv, d, frame);
        max_scene_t = length(hit_w - ro);
    }

    float3 bmin = fu.bounds_min.xyz;
    float3 bmax = fu.bounds_max.xyz;
    float3 inv_rd = 1.0f / select(rd, float3(1e-5f), abs(rd) < float3(1e-5f));
    float3 tbot = (bmin - ro) * inv_rd;
    float3 ttop = (bmax - ro) * inv_rd;
    float3 tmin_v = min(tbot, ttop);
    float3 tmax_v = max(tbot, ttop);
    float t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0f));
    float t_exit = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, max_scene_t));
    if (t_exit <= t_enter + 0.5f) discard_fragment();

    const int kSteps = 48;
    float step_len = (t_exit - t_enter) / float(kSteps);
    float3 inv_span = 1.0f / max(bmax - bmin, float3(1.0f));
    float3 L = normalize(frame.sun_dir.xyz);
    float dens_scale = max(fu.bounds_max.w, 0.1f);
    float fire_int = max(fu.params.x, 0.1f);

    float trans = 1.0f;
    float3 accum = float3(0.0f);
    for (int i = 0; i < kSteps; ++i) {
        if (trans < 0.015f) break;
        float t = t_enter + (float(i) + 0.5f) * step_len;
        float3 wp = ro + rd * t;
        float3 uvw = (wp - bmin) * inv_span;
        float4 cell = fluid_vol_tex.sample(clamp_samp, uvw);
        float dens = max(cell.r, 0.0f) * dens_scale;
        float temp = max(cell.g, 0.0f);
        if (dens > 0.004f || temp > 0.04f) {
            // Directional smoke self-shadowing
            float3 suvw = clamp(uvw + L * 0.12f, float3(0.0f), float3(1.0f));
            float s_dens = max(fluid_vol_tex.sample(clamp_samp, suvw).r, 0.0f) * dens_scale;
            float smoke_shadow = exp(-s_dens * 1.6f);
            float3 smoke_col = (frame.sun_color.rgb * (0.95f * smoke_shadow) + frame.sky_color.rgb * 0.32f) * float3(0.45f, 0.43f, 0.42f);
            float3 fire_emit = FireBlackbodyRamp(temp) * fire_int;
            float sigma = (dens * 0.018f + temp * 0.006f) * step_len;
            float step_t = exp(-sigma);
            accum += trans * (smoke_col * (1.0f - step_t) + fire_emit * (step_len * 0.0055f));
            trans *= step_t;
        }
    }
    float alpha = clamp(1.0f - trans, 0.0f, 1.0f);
    if (alpha < 0.003f && dot(accum, float3(1.0f)) < 0.003f) discard_fragment();
    return float4(accum, alpha);
}

// ============================================================================
// Wave 5 Track 2: Live Metal 3 GPU Compute Ocean Spectral Wave & Jacobian Foam Kernel
// ============================================================================
struct GpuOceanComputeParamsMsl {
    uint  grid_size;
    float patch_size_cm;
    float wind_speed_mps;
    float time_s;
    float2 wind_dir;
    float choppiness;
    float foam_threshold;
};

kernel void ocean_wave_compute_kernel(
    constant GpuOceanComputeParamsMsl& op  [[buffer(0)]],
    device float4* out_height_foam         [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint N = max(op.grid_size, 1u);
    if (gid.x >= N || gid.y >= N) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(N));
    float2 pos_m = uv * (op.patch_size_cm * 0.01f);
    float2 wdir = normalize(op.wind_dir + float2(1e-5f, 0.0f));

    float h_m = 0.0f;
    float2 disp_m = float2(0.0f);
    float j_xx = 1.0f, j_yy = 1.0f, j_xy = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float fk = float(k);
        float ang = (fk - 3.5f) * 0.34f;
        float ca = cos(ang), sa = sin(ang);
        float2 d = normalize(float2(wdir.x * ca - wdir.y * sa, wdir.x * sa + wdir.y * ca));
        float wl = max(3.5f, 36.0f / pow(1.45f, fk));
        float k_num = 6.2831853f / wl;
        float w_freq = sqrt(9.81f * k_num);
        float amp = (0.28f * (op.wind_speed_mps / 14.0f)) / pow(1.42f, fk);
        float phase = dot(d, pos_m) * k_num - w_freq * op.time_s + fk * 1.71f;
        float sp = sin(phase), cp = cos(phase);
        h_m += amp * sp;
        disp_m += d * (amp * op.choppiness * cp);
        float qk = amp * op.choppiness * k_num * sp;
        j_xx -= d.x * d.x * qk;
        j_yy -= d.y * d.y * qk;
        j_xy -= d.x * d.y * qk;
    }
    float J = j_xx * j_yy - j_xy * j_xy;
    float foam = clamp((1.0f - J) * 1.25f - op.foam_threshold, 0.0f, 1.0f);
    out_height_foam[gid.y * N + gid.x] = float4(h_m * 100.0f, disp_m.x * 100.0f, disp_m.y * 100.0f, foam);
}

// ============================================================================
// Wave 6 Track 2a: Pure-GPU 3D Compute Eulerian Navier-Stokes Fluid Solver
// (5 Metal 3 3D compute kernels: inject+buoyancy+curl, vorticity+advect, divergence, Jacobi pressure, project)
// ============================================================================
struct GpuFluidStepParamsMsl {
    uint4  dims;       // x=nx, y=ny, z=nz, w=jacobi_iters
    float4 sim_params; // x=dt, y=buoyancy, z=vorticity, w=dissipation
    float4 inj_pos_r;  // xyz=uvw center, w=radius
    float4 inj_val;    // x=density, y=temp, z=vel_x, w=vel_z
};

kernel void fluid3d_inject_buoyancy_curl_kernel(
    constant GpuFluidStepParamsMsl& fp          [[buffer(0)]],
    texture3d<float, access::read>  vel_src     [[texture(0)]],
    texture3d<float, access::read>  scalar_src  [[texture(1)]],
    texture3d<float, access::write> vel_mid     [[texture(2)]],
    texture3d<float, access::write> scalar_mid  [[texture(3)]],
    texture3d<float, access::write> curl_tex    [[texture(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint3 dim = fp.dims.xyz;
    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    float3 uvw = (float3(gid) + 0.5f) / float3(dim);
    float4 v = vel_src.read(gid);
    float4 sc = scalar_src.read(gid);
    float dt = fp.sim_params.x;

    // Spherical smoke/fire/velocity emitter injection
    float rad = max(fp.inj_pos_r.w, 1e-3f);
    float dist = length(uvw - fp.inj_pos_r.xyz);
    if (dist < rad) {
        float w = 1.0f - (dist / rad);
        float s = w * w;
        sc.x = min(sc.x + fp.inj_val.x * s, 4.0f);
        sc.y = min(sc.y + fp.inj_val.y * s, 4.0f);
        sc.z = min(sc.z + s, 2.0f);
        v.x += fp.inj_val.z * s;
        v.z += fp.inj_val.w * s;
    }

    // Thermal buoyancy (hot smoke rises along +Z, dense cool smoke sinks slightly)
    v.z += (fp.sim_params.y * sc.y - 0.18f * sc.x) * dt;
    vel_mid.write(float4(v.xyz, 0.0f), gid);
    scalar_mid.write(float4(sc.x, sc.y, sc.z, 1.0f), gid);

    // 3D Curl omega = curl(u) for vorticity confinement
    uint3 xm = uint3(gid.x > 0u ? gid.x - 1u : 0u, gid.y, gid.z);
    uint3 xp = uint3(min(gid.x + 1u, dim.x - 1u), gid.y, gid.z);
    uint3 ym = uint3(gid.x, gid.y > 0u ? gid.y - 1u : 0u, gid.z);
    uint3 yp = uint3(gid.x, min(gid.y + 1u, dim.y - 1u), gid.z);
    uint3 zm = uint3(gid.x, gid.y, gid.z > 0u ? gid.z - 1u : 0u);
    uint3 zp = uint3(gid.x, gid.y, min(gid.z + 1u, dim.z - 1u));
    float3 vx_m = vel_src.read(xm).xyz, vx_p = vel_src.read(xp).xyz;
    float3 vy_m = vel_src.read(ym).xyz, vy_p = vel_src.read(yp).xyz;
    float3 vz_m = vel_src.read(zm).xyz, vz_p = vel_src.read(zp).xyz;
    float3 omega = 0.5f * float3(
        (vy_p.z - vy_m.z) - (vz_p.y - vz_m.y),
        (vz_p.x - vz_m.x) - (vx_p.z - vx_m.z),
        (vx_p.y - vx_m.y) - (vy_p.x - vy_m.x));
    curl_tex.write(float4(omega, length(omega)), gid);
}

kernel void fluid3d_vorticity_advect_kernel(
    constant GpuFluidStepParamsMsl& fp            [[buffer(0)]],
    texture3d<float, access::sample> vel_mid      [[texture(0)]],
    texture3d<float, access::sample> scalar_mid   [[texture(1)]],
    texture3d<float, access::read>   curl_tex     [[texture(2)]],
    texture3d<float, access::write>  vel_adv      [[texture(3)]],
    texture3d<float, access::write>  scalar_dst   [[texture(4)]],
    sampler clamp_samp                            [[sampler(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint3 dim = fp.dims.xyz;
    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    float3 fdim = float3(dim);
    float3 uvw = (float3(gid) + 0.5f) / fdim;
    float dt = fp.sim_params.x;

    // Vorticity confinement force
    uint3 xm = uint3(gid.x > 0u ? gid.x - 1u : 0u, gid.y, gid.z);
    uint3 xp = uint3(min(gid.x + 1u, dim.x - 1u), gid.y, gid.z);
    uint3 ym = uint3(gid.x, gid.y > 0u ? gid.y - 1u : 0u, gid.z);
    uint3 yp = uint3(gid.x, min(gid.y + 1u, dim.y - 1u), gid.z);
    uint3 zm = uint3(gid.x, gid.y, gid.z > 0u ? gid.z - 1u : 0u);
    uint3 zp = uint3(gid.x, gid.y, min(gid.z + 1u, dim.z - 1u));
    float3 grad_m = 0.5f * float3(
        curl_tex.read(xp).w - curl_tex.read(xm).w,
        curl_tex.read(yp).w - curl_tex.read(ym).w,
        curl_tex.read(zp).w - curl_tex.read(zm).w);
    float glen = length(grad_m);
    float3 omega = curl_tex.read(gid).xyz;
    float3 vort_f = (glen > 1e-5f) ? cross(grad_m / glen, omega) * fp.sim_params.z : float3(0.0f);

    float3 cur_v = vel_mid.sample(clamp_samp, uvw).xyz + vort_f * dt;
    float3 back_uvw = clamp(uvw - (cur_v * dt) / fdim * 6.0f, float3(0.001f), float3(0.999f));

    float3 adv_v = vel_mid.sample(clamp_samp, back_uvw).xyz + vort_f * dt;
    float4 adv_s = scalar_mid.sample(clamp_samp, back_uvw);
    float diss = clamp(fp.sim_params.w, 0.85f, 0.999f);
    adv_v *= clamp(diss, 0.92f, 0.998f);
    adv_s.x *= diss;
    adv_s.y *= max(diss - 0.032f, 0.80f); // temperature cools faster than smoke density
    adv_s.z *= max(diss - 0.045f, 0.78f);

    // Zero normal velocity at outer walls
    if (gid.x == 0u || gid.x + 1u == dim.x) adv_v.x = 0.0f;
    if (gid.y == 0u || gid.y + 1u == dim.y) adv_v.y = 0.0f;
    if (gid.z == 0u || gid.z + 1u == dim.z) adv_v.z = 0.0f;

    vel_adv.write(float4(adv_v, 0.0f), gid);
    scalar_dst.write(float4(adv_s.x, adv_s.y, adv_s.z, 1.0f), gid);
}

kernel void fluid3d_divergence_kernel(
    constant GpuFluidStepParamsMsl& fp          [[buffer(0)]],
    texture3d<float, access::read>  vel_adv     [[texture(0)]],
    texture3d<float, access::write> div_tex     [[texture(1)]],
    texture3d<float, access::write> press_init  [[texture(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint3 dim = fp.dims.xyz;
    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    uint3 xm = uint3(gid.x > 0u ? gid.x - 1u : 0u, gid.y, gid.z);
    uint3 xp = uint3(min(gid.x + 1u, dim.x - 1u), gid.y, gid.z);
    uint3 ym = uint3(gid.x, gid.y > 0u ? gid.y - 1u : 0u, gid.z);
    uint3 yp = uint3(gid.x, min(gid.y + 1u, dim.y - 1u), gid.z);
    uint3 zm = uint3(gid.x, gid.y, gid.z > 0u ? gid.z - 1u : 0u);
    uint3 zp = uint3(gid.x, gid.y, min(gid.z + 1u, dim.z - 1u));
    float div = 0.5f * ((vel_adv.read(xp).x - vel_adv.read(xm).x) +
                        (vel_adv.read(yp).y - vel_adv.read(ym).y) +
                        (vel_adv.read(zp).z - vel_adv.read(zm).z));
    div_tex.write(float4(div, 0.0f, 0.0f, 0.0f), gid);
    press_init.write(float4(0.0f), gid);
}

kernel void fluid3d_jacobi_pressure_kernel(
    constant GpuFluidStepParamsMsl& fp          [[buffer(0)]],
    texture3d<float, access::read>  press_src   [[texture(0)]],
    texture3d<float, access::read>  div_tex     [[texture(1)]],
    texture3d<float, access::write> press_dst   [[texture(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint3 dim = fp.dims.xyz;
    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    uint3 xm = uint3(gid.x > 0u ? gid.x - 1u : 0u, gid.y, gid.z);
    uint3 xp = uint3(min(gid.x + 1u, dim.x - 1u), gid.y, gid.z);
    uint3 ym = uint3(gid.x, gid.y > 0u ? gid.y - 1u : 0u, gid.z);
    uint3 yp = uint3(gid.x, min(gid.y + 1u, dim.y - 1u), gid.z);
    uint3 zm = uint3(gid.x, gid.y, gid.z > 0u ? gid.z - 1u : 0u);
    uint3 zp = uint3(gid.x, gid.y, min(gid.z + 1u, dim.z - 1u));
    float p_sum = press_src.read(xm).r + press_src.read(xp).r +
                  press_src.read(ym).r + press_src.read(yp).r +
                  press_src.read(zm).r + press_src.read(zp).r;
    float d = div_tex.read(gid).r;
    press_dst.write(float4((p_sum - d) * (1.0f / 6.0f), 0.0f, 0.0f, 0.0f), gid);
}

kernel void fluid3d_project_kernel(
    constant GpuFluidStepParamsMsl& fp          [[buffer(0)]],
    texture3d<float, access::read>  vel_adv     [[texture(0)]],
    texture3d<float, access::read>  press_tex   [[texture(1)]],
    texture3d<float, access::write> vel_dst     [[texture(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint3 dim = fp.dims.xyz;
    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    uint3 xm = uint3(gid.x > 0u ? gid.x - 1u : 0u, gid.y, gid.z);
    uint3 xp = uint3(min(gid.x + 1u, dim.x - 1u), gid.y, gid.z);
    uint3 ym = uint3(gid.x, gid.y > 0u ? gid.y - 1u : 0u, gid.z);
    uint3 yp = uint3(gid.x, min(gid.y + 1u, dim.y - 1u), gid.z);
    uint3 zm = uint3(gid.x, gid.y, gid.z > 0u ? gid.z - 1u : 0u);
    uint3 zp = uint3(gid.x, gid.y, min(gid.z + 1u, dim.z - 1u));
    float3 grad_p = 0.5f * float3(
        press_tex.read(xp).r - press_tex.read(xm).r,
        press_tex.read(yp).r - press_tex.read(ym).r,
        press_tex.read(zp).r - press_tex.read(zm).r);
    float3 v = vel_adv.read(gid).xyz - grad_p;
    if (gid.x == 0u || gid.x + 1u == dim.x) v.x = 0.0f;
    if (gid.y == 0u || gid.y + 1u == dim.y) v.y = 0.0f;
    if (gid.z == 0u || gid.z + 1u == dim.z) v.z = 0.0f;
    vel_dst.write(float4(v, 0.0f), gid);
}

// ============================================================================
// Wave 6 Track 2b: True GPU Stockham 2D Radix-2 FFT Phillips-Spectrum Ocean Compute
// (3 Metal 3 compute kernels: Phillips spectrum h_tilde/dx/dy, Stockham Radix-2 butterfly, Jacobian finalize)
// ============================================================================
struct GpuOceanFftParamsMsl {
    uint   grid_size;
    float  patch_size_cm;
    float  wind_speed_mps;
    float  time_s;
    float2 wind_dir;
    float  choppiness;
    float  foam_threshold;
};

struct GpuOceanFftPassPushMsl {
    uint grid_size;
    uint stage;      // 0 .. log2(N)-1
    uint horizontal; // 1=rows, 0=columns
    uint pad;
};

static inline float2 OceanHash2(uint2 p, uint salt) {
    uint h1 = (p.x * 73856093u) ^ (p.y * 19349663u) ^ (salt * 83492791u) ^ 0x9E3779B9u;
    h1 ^= (h1 >> 16u); h1 *= 0x85EBCA6Bu; h1 ^= (h1 >> 13u);
    uint h2 = (p.x * 2654435761u) ^ (p.y * 2246822519u) ^ ((salt + 17u) * 3266489917u);
    h2 ^= (h2 >> 16u); h2 *= 0xC2B2AE35u; h2 ^= (h2 >> 13u);
    return float2(max(float(h1 & 0xFFFFFFu) / 16777216.0f, 1e-5f),
                  float(h2 & 0xFFFFFFu) / 16777216.0f);
}

static inline float2 OceanGauss(uint2 p, uint salt) {
    float2 u = OceanHash2(p, salt);
    float r = sqrt(-2.0f * log(u.x));
    float theta = 6.2831853f * u.y;
    return float2(r * cos(theta), r * sin(theta));
}

static inline float PhillipsSpectrum(float2 k, float wind_speed, float2 wind_dir) {
    float k_len = length(k);
    if (k_len < 1e-4f) return 0.0f;
    float k2 = k_len * k_len;
    float k4 = k2 * k2;
    float L = (wind_speed * wind_speed) / 9.81f;
    float kL = k_len * L;
    float kw = dot(k / k_len, wind_dir);
    float damp = exp(-k2 * 0.0004f);
    return 0.018f * (exp(-1.0f / max(kL * kL, 1e-6f)) / k4) * (kw * kw) * damp;
}

static inline float2 CplxMul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

kernel void ocean_fft_spectrum_kernel(
    constant GpuOceanFftParamsMsl& op [[buffer(0)]],
    device float2* h_spec             [[buffer(1)]],
    device float2* dx_spec            [[buffer(2)]],
    device float2* dy_spec            [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint N = max(op.grid_size, 1u);
    if (gid.x >= N || gid.y >= N) return;
    float L_m = max(op.patch_size_cm * 0.01f, 1.0f);
    int nx = int(gid.x) - int(N / 2u);
    int ny = int(gid.y) - int(N / 2u);
    float2 k = (6.2831853f / L_m) * float2(float(nx), float(ny));
    float2 wdir = normalize(op.wind_dir + float2(1e-5f, 0.0f));
    float w_spd = max(op.wind_speed_mps, 1.0f);

    float ph_p = PhillipsSpectrum(k, w_spd, wdir);
    float ph_m = PhillipsSpectrum(-k, w_spd, wdir);
    float2 h0_p = OceanGauss(gid, 1u) * (sqrt(ph_p) * 0.70710678f);
    uint2 neg_id = uint2((N - gid.x) % N, (N - gid.y) % N);
    float2 h0_m = OceanGauss(neg_id, 1u) * (sqrt(ph_m) * 0.70710678f);
    float2 h0_m_conj = float2(h0_m.x, -h0_m.y);

    float k_len = length(k);
    float omega = sqrt(9.81f * k_len);
    float c = cos(omega * op.time_s);
    float s = sin(omega * op.time_s);
    float2 ht = CplxMul(h0_p, float2(c, s)) + CplxMul(h0_m_conj, float2(c, -s));

    // Horizontal chop spectra: -i * (k / |k|) * h_tilde
    float2 k_hat = (k_len > 1e-5f) ? (k / k_len) : float2(0.0f);
    float2 minus_i_ht = float2(ht.y, -ht.x);
    uint idx = gid.y * N + gid.x;
    h_spec[idx] = ht;
    dx_spec[idx] = minus_i_ht * k_hat.x;
    dy_spec[idx] = minus_i_ht * k_hat.y;
}

kernel void ocean_fft_radix2_pass_kernel(
    constant GpuOceanFftPassPushMsl& pp [[buffer(0)]],
    device const float2* in_h           [[buffer(1)]],
    device const float2* in_dx          [[buffer(2)]],
    device const float2* in_dy          [[buffer(3)]],
    device float2* out_h                [[buffer(4)]],
    device float2* out_dx               [[buffer(5)]],
    device float2* out_dy               [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint N = max(pp.grid_size, 2u);
    if (gid.x >= N || gid.y >= N) return;
    uint half_N = N >> 1u;
    uint sub_len = 1u << pp.stage;
    uint pos = (pp.horizontal != 0u) ? gid.x : gid.y;
    uint ortho = (pp.horizontal != 0u) ? gid.y : gid.x;

    uint j = pos & (sub_len - 1u);
    uint blk = pos >> pp.stage;
    uint src0 = (blk >> 1u) * sub_len + j;
    uint src1 = src0 + half_N;
    bool upper = ((blk & 1u) != 0u);

    // Inverse 2D FFT twiddle factor: exp(+2*pi*i * j / (2*sub_len))
    float angle = 3.14159265f * float(j) / float(sub_len);
    float2 tw = float2(cos(angle), sin(angle));
    if (upper) tw = -tw;

    uint idx0 = (pp.horizontal != 0u) ? (ortho * N + src0) : (src0 * N + ortho);
    uint idx1 = (pp.horizontal != 0u) ? (ortho * N + src1) : (src1 * N + ortho);
    uint dst  = gid.y * N + gid.x;

    out_h[dst]  = in_h[idx0]  + CplxMul(tw, in_h[idx1]);
    out_dx[dst] = in_dx[idx0] + CplxMul(tw, in_dx[idx1]);
    out_dy[dst] = in_dy[idx0] + CplxMul(tw, in_dy[idx1]);
}

kernel void ocean_fft_finalize_kernel(
    constant GpuOceanFftParamsMsl& op  [[buffer(0)]],
    device const float2* h_spatial     [[buffer(1)]],
    device const float2* dx_spatial    [[buffer(2)]],
    device const float2* dy_spatial    [[buffer(3)]],
    device float4* out_height_foam     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint N = max(op.grid_size, 2u);
    if (gid.x >= N || gid.y >= N) return;
    float sign = (((gid.x + gid.y) & 1u) != 0u) ? -1.0f : 1.0f;
    float scale = 1.0f / float(N);
    uint idx = gid.y * N + gid.x;
    float h_m = h_spatial[idx].x * sign * scale;
    float dx_m = dx_spatial[idx].x * sign * scale * op.choppiness;
    float dy_m = dy_spatial[idx].x * sign * scale * op.choppiness;

    // Finite-difference horizontal displacement Jacobian for whitecap foam crests
    uint xm = (gid.x + N - 1u) % N, xp = (gid.x + 1u) % N;
    uint ym = (gid.y + N - 1u) % N, yp = (gid.y + 1u) % N;
    float s_xm = (((xm + gid.y) & 1u) != 0u) ? -1.0f : 1.0f;
    float s_xp = (((xp + gid.y) & 1u) != 0u) ? -1.0f : 1.0f;
    float s_ym = (((gid.x + ym) & 1u) != 0u) ? -1.0f : 1.0f;
    float s_yp = (((gid.x + yp) & 1u) != 0u) ? -1.0f : 1.0f;
    float cell_m = max((op.patch_size_cm * 0.01f) / float(N), 0.05f);
    float inv_2c = 0.5f / cell_m;
    float dDx_dx = (dx_spatial[gid.y * N + xp].x * s_xp - dx_spatial[gid.y * N + xm].x * s_xm) * scale * op.choppiness * inv_2c;
    float dDy_dy = (dy_spatial[yp * N + gid.x].x * s_yp - dy_spatial[ym * N + gid.x].x * s_ym) * scale * op.choppiness * inv_2c;
    float dDx_dy = (dx_spatial[yp * N + gid.x].x * s_yp - dx_spatial[ym * N + gid.x].x * s_ym) * scale * op.choppiness * inv_2c;
    float dDy_dx = (dy_spatial[gid.y * N + xp].x * s_xp - dy_spatial[gid.y * N + xm].x * s_xm) * scale * op.choppiness * inv_2c;
    float J = (1.0f + dDx_dx) * (1.0f + dDy_dy) - dDx_dy * dDy_dx;
    float foam = clamp((1.0f - J) * 1.15f - op.foam_threshold, 0.0f, 1.0f);
    out_height_foam[idx] = float4(h_m * 100.0f, dx_m * 100.0f, dy_m * 100.0f, foam);
}

// ============================================================================
// WAVE 7 TRACK 2: GPU-Resident Sparse 3D Brick SDF & World-Space Radiance Cache
// ============================================================================
struct GpuSparseSdfHeaderMsl {
    float4 grid_min_voxel;   // xyz = world origin of (min_bx, min_by, min_bz), w = voxel_size_cm
    int4   brick_min_cnt;    // xyz = min_bx, min_by, min_bz, w = active_brick_count
    uint4  brick_grid_dims;  // xyz = nx_b, ny_b, nz_b, w = sdf_enabled
    float4 probe_params;     // x = cell_size_cm, y = probe_count, z = table_mask, w = cache_enabled
};

struct GpuRadianceProbeMsl {
    float4 pos_conf;    // xyz = world pos (cm), w = confidence
    float4 normal_oct;  // xyz = unit surface normal, w = octant
    float4 sh_l0;       // rgb = L0 ambient irradiance
    float4 sh_l1_dir;   // xyz = directional irradiance tint
};

static inline float SampleSparseBrickSdf(float3 world_pos,
                                         constant GpuSparseSdfHeaderMsl& hdr,
                                         device const uint* brick_index_table,
                                         device const float* brick_pool)
{
    float vsz = max(hdr.grid_min_voxel.w, 1.0f);
    float3 gv = (world_pos - hdr.grid_min_voxel.xyz) / vsz;
    int3 bi = int3(floor(gv * 0.125f));
    if (bi.x < 0 || bi.y < 0 || bi.z < 0 ||
        uint(bi.x) >= hdr.brick_grid_dims.x ||
        uint(bi.y) >= hdr.brick_grid_dims.y ||
        uint(bi.z) >= hdr.brick_grid_dims.z) {
        return vsz * 8.0f;
    }
    uint bflat = (uint(bi.z) * hdr.brick_grid_dims.y + uint(bi.y)) * hdr.brick_grid_dims.x + uint(bi.x);
    uint slot = brick_index_table[bflat];
    if (slot == 0xFFFFFFFFu) {
        return vsz * 8.0f;
    }
    float3 lf = clamp(gv - float3(bi) * 8.0f, float3(0.0f), float3(6.999f));
    uint3 l0 = uint3(lf);
    uint3 l1 = min(l0 + uint3(1u), uint3(7u));
    float3 f = fract(lf);
    uint base = slot * 512u;
    float c000 = brick_pool[base + (l0.z * 64u + l0.y * 8u + l0.x)];
    float c100 = brick_pool[base + (l0.z * 64u + l0.y * 8u + l1.x)];
    float c010 = brick_pool[base + (l0.z * 64u + l1.y * 8u + l0.x)];
    float c110 = brick_pool[base + (l0.z * 64u + l1.y * 8u + l1.x)];
    float c001 = brick_pool[base + (l1.z * 64u + l0.y * 8u + l0.x)];
    float c101 = brick_pool[base + (l1.z * 64u + l0.y * 8u + l1.x)];
    float c011 = brick_pool[base + (l1.z * 64u + l1.y * 8u + l0.x)];
    float c111 = brick_pool[base + (l1.z * 64u + l1.y * 8u + l1.x)];
    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

struct GpuProbeHashCellMsl {
    uint start;
    uint count;
};

static inline uint HashProbeCell3DMsl(int3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u);
    return h & mask;
}

static inline float TraceSparseBrickSdfSoftVisibility(float3 p0,
                                                      float3 p1,
                                                      constant GpuSparseSdfHeaderMsl& hdr,
                                                      device const uint* brick_index_table,
                                                      device const float* brick_pool)
{
    if (hdr.brick_grid_dims.w == 0u) return 1.0f;
    float3 delta = p1 - p0;
    float dist = length(delta);
    float vsz = max(hdr.grid_min_voxel.w, 1.0f);
    if (dist <= vsz * 0.75f) return 1.0f;
    float3 dir = delta / dist;
    float t = vsz * 0.55f;
    float t_end = dist - vsz * 0.45f;
    float soft_vis = 1.0f;
    for (int step = 0; step < 18; ++step) {
        if (t >= t_end) break;
        float d = SampleSparseBrickSdf(p0 + dir * t, hdr, brick_index_table, brick_pool);
        if (d < -vsz * 0.25f) return 0.0f;
        // Soft cone penumbra ratio eliminates stair-stepping along brick edges
        float penumbra = clamp((d + vsz * 0.25f) / max(t * 0.22f + vsz * 0.65f, 1e-3f), 0.0f, 1.0f);
        soft_vis = min(soft_vis, penumbra * penumbra * (3.0f - 2.0f * penumbra));
        if (soft_vis <= 0.01f) return 0.0f;
        t += max(d * 0.85f, vsz * 0.55f);
    }
    return soft_vis;
}

kernel void sparse_gi_gather_kernel(
    constant GpuFrameConstants& frame             [[buffer(0)]],
    constant GpuSparseSdfHeaderMsl& hdr           [[buffer(1)]],
    device const uint* brick_index_table          [[buffer(2)]],
    device const float* brick_pool                [[buffer(3)]],
    device const GpuRadianceProbeMsl* probes      [[buffer(4)]],
    device const GpuProbeHashCellMsl* probe_hash  [[buffer(5)]],
    texture2d<float, access::read> normal_rough   [[texture(0)]],
    texture2d<float, access::read> depth_tex      [[texture(1)]],
    texture2d<float, access::write> gi_raw_out    [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = depth_tex.get_width();
    uint h = depth_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float depth = depth_tex.read(gid).r;
    if (depth >= 0.9999f || (hdr.brick_grid_dims.w == 0u && hdr.probe_params.w < 0.5f)) {
        gi_raw_out.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float4 ndc = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, depth, 1.0f);
    float4 wp4 = frame.inv_view_proj * ndc;
    float3 world_pos = wp4.xyz / max(abs(wp4.w), 1e-6f);

    float4 nr = normal_rough.read(gid);
    float3 world_n = normalize(nr.xyz * 2.0f - 1.0f + float3(0.0f, 0.0f, 1e-5f));

    // Smooth 4-tap cone-marched Distance-Field Ambient Occlusion (DFAO)
    float dfao = 1.0f;
    if (hdr.brick_grid_dims.w != 0u) {
        float vsz = max(hdr.grid_min_voxel.w, 5.0f);
        float occ = 0.0f;
        float offs[4] = {vsz * 0.9f, vsz * 2.0f, vsz * 3.8f, vsz * 6.4f};
        float wts[4]  = {0.35f, 0.30f, 0.22f, 0.13f};
        for (int k = 0; k < 4; ++k) {
            float d = SampleSparseBrickSdf(world_pos + world_n * offs[k], hdr, brick_index_table, brick_pool);
            float ratio = smoothstep(-vsz * 0.2f, offs[k], d);
            occ += (1.0f - ratio) * wts[k];
        }
        dfao = clamp(1.0f - occ * 0.52f, 0.38f, 1.0f);
    }

    // O(1) GPU Spatial-Hashed World-Space Radiance Cache with C1 smooth cubic window (zero ring cutoff!)
    float3 gi_bounce = float3(0.0f);
    if (hdr.probe_params.w > 0.5f) {
        float cell = max(hdr.probe_params.x, 10.0f);
        uint pcount = uint(hdr.probe_params.y);
        uint hash_mask = uint(hdr.probe_params.z);
        float max_r = cell * 3.25f;
        float max_r2 = max_r * max_r;
        float inv_2s2 = 1.0f / (2.0f * (cell * 1.45f) * (cell * 1.45f));
        float w_sum = 0.0f;
        float3 rad_sum = float3(0.0f);

        if (hash_mask > 0u) {
            int3 base_c = int3(floor(world_pos / cell));
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        uint slot = HashProbeCell3DMsl(base_c + int3(dx, dy, dz), hash_mask);
                        GpuProbeHashCellMsl hc = probe_hash[slot];
                        uint cnt = min(hc.count, 24u);
                        for (uint k = 0u; k < cnt; ++k) {
                            uint pidx = hc.start + k;
                            if (pidx >= pcount) break;
                            GpuRadianceProbeMsl pr = probes[pidx];
                            float3 diff = world_pos - pr.pos_conf.xyz;
                            float d2 = dot(diff, diff);
                            if (d2 >= max_r2) continue;
                            float d = sqrt(d2);
                            float u = clamp(1.0f - d / max_r, 0.0f, 1.0f);
                            float smooth_win = u * u * (3.0f - 2.0f * u);
                            float ndot = dot(world_n, pr.normal_oct.xyz);
                            float n_w = smoothstep(0.05f, 0.45f, ndot);
                            if (n_w <= 1e-4f) continue;
                            float plane_d = dot(diff, pr.normal_oct.xyz);
                            float plane_w = smoothstep(-cell * 0.65f, cell * 0.15f, plane_d);
                            if (plane_w <= 1e-4f) continue;
                            float vis = TraceSparseBrickSdfSoftVisibility(
                                world_pos + world_n * 6.0f,
                                pr.pos_conf.xyz + pr.normal_oct.xyz * 6.0f,
                                hdr, brick_index_table, brick_pool);
                            if (vis <= 0.01f) continue;
                            float wt = exp(-d2 * inv_2s2) * smooth_win * n_w * plane_w * vis * max(pr.pos_conf.w, 0.1f);
                            float3 p_irrad = max(pr.sh_l0.rgb + pr.sh_l1_dir.rgb * max(0.0f, ndot) * 0.3f, float3(0.0f));
                            rad_sum += p_irrad * wt;
                            w_sum += wt;
                        }
                    }
                }
            }
        } else {
            uint lim = min(pcount, 512u);
            for (uint i = 0u; i < lim; ++i) {
                GpuRadianceProbeMsl pr = probes[i];
                float3 diff = world_pos - pr.pos_conf.xyz;
                float d2 = dot(diff, diff);
                if (d2 >= max_r2) continue;
                float d = sqrt(d2);
                float u = clamp(1.0f - d / max_r, 0.0f, 1.0f);
                float smooth_win = u * u * (3.0f - 2.0f * u);
                float ndot = dot(world_n, pr.normal_oct.xyz);
                float n_w = smoothstep(0.05f, 0.45f, ndot);
                if (n_w <= 1e-4f) continue;
                float plane_d = dot(diff, pr.normal_oct.xyz);
                float plane_w = smoothstep(-cell * 0.65f, cell * 0.15f, plane_d);
                if (plane_w <= 1e-4f) continue;
                float vis = TraceSparseBrickSdfSoftVisibility(
                    world_pos + world_n * 6.0f,
                    pr.pos_conf.xyz + pr.normal_oct.xyz * 6.0f,
                    hdr, brick_index_table, brick_pool);
                if (vis <= 0.01f) continue;
                float wt = exp(-d2 * inv_2s2) * smooth_win * n_w * plane_w * vis * max(pr.pos_conf.w, 0.1f);
                float3 p_irrad = max(pr.sh_l0.rgb + pr.sh_l1_dir.rgb * max(0.0f, ndot) * 0.3f, float3(0.0f));
                rad_sum += p_irrad * wt;
                w_sum += wt;
            }
        }
        if (w_sum > 1e-5f) {
            // Smoothly ramp out near zero total weight so outer boundary fades smoothly to 0 instead of hard-dividing
            float fade_in = smoothstep(0.0f, 0.06f, w_sum);
            gi_bounce = (rad_sum / max(w_sum, 0.04f)) * fade_in;
        }
    }

    gi_raw_out.write(float4(gi_bounce, dfao), gid);
}

kernel void sparse_gi_bilateral_compose_kernel(
    texture2d<float, access::read> hdr_in         [[texture(0)]],
    texture2d<float, access::read> gi_raw_in      [[texture(1)]],
    texture2d<float, access::read> normal_rough   [[texture(2)]],
    texture2d<float, access::read> depth_tex      [[texture(3)]],
    texture2d<float, access::write> hdr_out       [[texture(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = hdr_in.get_width();
    uint h = hdr_in.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 col = hdr_in.read(gid);
    float d0 = depth_tex.read(gid).r;
    if (d0 >= 0.9999f) {
        hdr_out.write(col, gid);
        return;
    }

    float3 n0 = normalize(normal_rough.read(gid).xyz * 2.0f - 1.0f + float3(0.0f, 0.0f, 1e-5f));
    // 5x5 À-Trous edge-stopping bilateral filter (step=2 covers 9x9 support cleanly!)
    const float kGauss[3] = {0.375f, 0.25f, 0.0625f};
    float4 accum = float4(0.0f);
    float w_tot = 0.0f;
    for (int oy = -2; oy <= 2; ++oy) {
        int py = clamp(int(gid.y) + oy * 2, 0, int(h) - 1);
        float wy = kGauss[abs(oy)];
        for (int ox = -2; ox <= 2; ++ox) {
            int px = clamp(int(gid.x) + ox * 2, 0, int(w) - 1);
            uint2 sc = uint2(uint(px), uint(py));
            float ds = depth_tex.read(sc).r;
            if (ds >= 0.9999f) continue;
            float3 ns = normalize(normal_rough.read(sc).xyz * 2.0f - 1.0f + float3(0.0f, 0.0f, 1e-5f));
            float nw = pow(max(dot(n0, ns), 0.0f), 8.0f);
            float dz = abs(ds - d0) / max(1.0f - d0, 0.002f);
            float dw = exp(-dz * 18.0f);
            float wt = wy * kGauss[abs(ox)] * nw * dw;
            accum += gi_raw_in.read(sc) * wt;
            w_tot += wt;
        }
    }
    float4 gi_dfao = (w_tot > 1e-5f) ? (accum / w_tot) : gi_raw_in.read(gid);
    float dfao = clamp(gi_dfao.a, 0.35f, 1.0f);
    float3 out_rgb = col.rgb * dfao + gi_dfao.rgb * (0.42f * dfao);
    hdr_out.write(float4(out_rgb, col.a), gid);
}

// ============================================================================
// WAVE 7/8 TRACK 3: Zero-Stutter Uber-Material Visibility Buffer + Tile Classification + Depth Resolve
// ============================================================================
struct GpuVisBufDrawDescMsl {
    float4x4 model;
    float4   base_color;    // rgb=albedo, a=opacity
    float4   mat_params;    // x=metallic, y=roughness, z=emissive, w=actor_pick_id
    uint4    mesh_offsets;  // x=vert_offset, y=meshlet_offset, z=meshlet_vert_offset, w=meshlet_tri_offset
    uint4    tex_indices;   // x=albedo_tex_slot (0=none), y=normal_slot, z=mra_slot, w=material_class_id
};

struct VisBufBindlessTextures {
    array<texture2d<float>, 32> textures [[id(0)]];
};

struct GpuVisBufSwTaskMsl {
    uint draw_idx;
    uint local_meshlet_idx;
    uint global_meshlet_idx;
    uint pad;
};

struct GpuVisBufParamsMsl {
    uint width;
    uint height;
    uint sw_task_count;
    uint draw_count;
    uint cluster_light_count;
    uint tiles_x;
    uint tiles_y;
    uint flags; // bit0=tile_classify, bit1=resolve_depth
};

struct VisBufHwOut {
    float4 pos [[position]];
    uint   draw_meshlet_hi [[flat]];
};

struct VisBufHwPushMsl {
    float4x4 model;
    uint     draw_idx;
    uint     local_meshlet_idx;
    uint     pad0;
    uint     pad1;
};

vertex VisBufHwOut visbuf_hw_vs(
    device const GpuVertex* verts            [[buffer(0)]],
    constant GpuFrameConstants& frame        [[buffer(1)]],
    constant VisBufHwPushMsl& push           [[buffer(2)]],
    uint vid [[vertex_id]])
{
    GpuVertex v = verts[vid];
    float4 wp = push.model * float4(float3(v.pos), 1.0f);
    VisBufHwOut o;
    o.pos = frame.view_proj * wp;
    o.draw_meshlet_hi = ((push.draw_idx + 1u) << 18u) | ((push.local_meshlet_idx & 0x7FFu) << 7u);
    return o;
}

fragment uint visbuf_hw_fs(
    VisBufHwOut in [[stage_in]],
    uint prim_id [[primitive_id]])
{
    return in.draw_meshlet_hi | (prim_id & 0x7Fu);
}

kernel void visbuf_clear_kernel(
    constant GpuVisBufParamsMsl& vp [[buffer(0)]],
    device uint* sw_depth_buf       [[buffer(1)]],
    device uint* sw_vis_buf         [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= vp.width || gid.y >= vp.height) return;
    uint pix = gid.y * vp.width + gid.x;
    sw_depth_buf[pix] = 0xFFFFFFFFu;
    sw_vis_buf[pix] = 0u;
}

static inline float VisEdgeFn(float2 a, float2 b, float2 c) {
    return (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x);
}

kernel void visbuf_sw_raster_kernel(
    constant GpuFrameConstants& frame           [[buffer(0)]],
    constant GpuVisBufParamsMsl& vp             [[buffer(1)]],
    device const GpuVisBufDrawDescMsl* draws    [[buffer(2)]],
    device const GpuVisBufSwTaskMsl* sw_tasks   [[buffer(3)]],
    device const GpuMeshlet* all_meshlets       [[buffer(4)]],
    device const uint* all_meshlet_verts        [[buffer(5)]],
    device const uchar* all_meshlet_tris        [[buffer(6)]],
    device const GpuVertex* all_verts           [[buffer(7)]],
    device atomic_uint* sw_depth_buf            [[buffer(8)]],
    device uint* sw_vis_buf                     [[buffer(9)]],
    device atomic_uint* vis_stats_buf           [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tg_id >= vp.sw_task_count) return;
    GpuVisBufSwTaskMsl task = sw_tasks[tg_id];
    GpuVisBufDrawDescMsl d = draws[task.draw_idx];
    GpuMeshlet m = all_meshlets[task.global_meshlet_idx];
    float2 dim = float2(float(vp.width), float(vp.height));

    for (uint tri = tid; tri < m.triangle_count; tri += 64u) {
        uint tri_base = d.mesh_offsets.w + m.triangle_offset + tri * 3u;
        uint i0 = uint(all_meshlet_tris[tri_base + 0u]);
        uint i1 = uint(all_meshlet_tris[tri_base + 1u]);
        uint i2 = uint(all_meshlet_tris[tri_base + 2u]);

        uint v0_idx = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i0];
        uint v1_idx = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i1];
        uint v2_idx = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i2];

        float3 wp0 = (d.model * float4(float3(all_verts[v0_idx].pos), 1.0f)).xyz;
        float3 wp1 = (d.model * float4(float3(all_verts[v1_idx].pos), 1.0f)).xyz;
        float3 wp2 = (d.model * float4(float3(all_verts[v2_idx].pos), 1.0f)).xyz;

        // World-space backface culling eliminates front/back atomic write races on curved geometry
        float3 face_n = cross(wp1 - wp0, wp2 - wp0);
        if (dot(face_n, frame.camera_pos.xyz - wp0) <= 0.0f) continue;

        float4 c0 = frame.view_proj * float4(wp0, 1.0f);
        float4 c1 = frame.view_proj * float4(wp1, 1.0f);
        float4 c2 = frame.view_proj * float4(wp2, 1.0f);
        if (c0.w <= 1e-4f || c1.w <= 1e-4f || c2.w <= 1e-4f) continue;

        float3 ndc0 = c0.xyz / c0.w;
        float3 ndc1 = c1.xyz / c1.w;
        float3 ndc2 = c2.xyz / c2.w;

        float2 s0 = float2((ndc0.x * 0.5f + 0.5f) * dim.x, (0.5f - ndc0.y * 0.5f) * dim.y);
        float2 s1 = float2((ndc1.x * 0.5f + 0.5f) * dim.x, (0.5f - ndc1.y * 0.5f) * dim.y);
        float2 s2 = float2((ndc2.x * 0.5f + 0.5f) * dim.x, (0.5f - ndc2.y * 0.5f) * dim.y);

        float area = VisEdgeFn(s0, s1, s2);
        if (abs(area) < 1e-5f) continue;
        float inv_area = 1.0f / area;

        int min_x = max(0, int(floor(min(s0.x, min(s1.x, s2.x)))));
        int max_x = min(int(vp.width) - 1, int(ceil(max(s0.x, max(s1.x, s2.x)))));
        int min_y = max(0, int(floor(min(s0.y, min(s1.y, s2.y)))));
        int max_y = min(int(vp.height) - 1, int(ceil(max(s0.y, max(s1.y, s2.y)))));
        if (min_x > max_x || min_y > max_y) continue;

        max_x = min(max_x, min_x + 63);
        max_y = min(max_y, min_y + 63);

        uint vis_id = ((task.draw_idx + 1u) << 18u) | ((task.local_meshlet_idx & 0x7FFu) << 7u) | (tri & 0x7Fu);
        bool wrote_any = false;

        for (int py = min_y; py <= max_y; ++py) {
            for (int px = min_x; px <= max_x; ++px) {
                float2 p = float2(float(px) + 0.5f, float(py) + 0.5f);
                float w0 = VisEdgeFn(s1, s2, p) * inv_area;
                float w1 = VisEdgeFn(s2, s0, p) * inv_area;
                float w2 = VisEdgeFn(s0, s1, p) * inv_area;
                if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                    float z = w0 * ndc0.z + w1 * ndc1.z + w2 * ndc2.z;
                    if (z >= 0.0f && z <= 1.0f) {
                        uint depth_u = uint(z * 16777215.0f);
                        uint pix = uint(py) * vp.width + uint(px);
                        uint prev = atomic_fetch_min_explicit(&sw_depth_buf[pix], depth_u, memory_order_relaxed);
                        if (depth_u < prev) {
                            sw_vis_buf[pix] = vis_id;
                            wrote_any = true;
                        }
                    }
                }
            }
        }
        if (wrote_any) {
            atomic_fetch_add_explicit(&vis_stats_buf[0], 1u, memory_order_relaxed);
        }
    }
}

kernel void visbuf_classify_tiles_kernel(
    constant GpuVisBufParamsMsl& vp             [[buffer(0)]],
    device const GpuVisBufDrawDescMsl* draws    [[buffer(1)]],
    device const uint* sw_depth_buf             [[buffer(2)]],
    device const uint* sw_vis_buf               [[buffer(3)]],
    device uint* tile_class_masks               [[buffer(4)]],
    device atomic_uint* vis_stats_buf           [[buffer(5)]],
    texture2d<uint, access::read> hw_vis_tex    [[texture(0)]],
    texture2d<float, access::read> hw_depth_tex [[texture(1)]],
    uint2 gid  [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lidx  [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_mask;
    if (lidx == 0u) {
        atomic_store_explicit(&tg_mask, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x < vp.width && gid.y < vp.height) {
        uint pix = gid.y * vp.width + gid.x;
        uint hw_vis = hw_vis_tex.read(gid).r;
        float hw_d = hw_depth_tex.read(gid).r;
        uint sw_vis = sw_vis_buf[pix];
        float sw_d = (sw_vis != 0u) ? (float(sw_depth_buf[pix]) / 16777215.0f) : 2.0f;
        uint vis_id = (sw_vis != 0u && (hw_vis == 0u || sw_d <= hw_d)) ? sw_vis : hw_vis;
        if (vis_id != 0u) {
            uint draw_idx = (vis_id >> 18u) - 1u;
            if (draw_idx < vp.draw_count) {
                uint mclass = draws[draw_idx].tex_indices.w & 31u;
                atomic_fetch_or_explicit(&tg_mask, (1u << mclass), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lidx == 0u && tgid.x < vp.tiles_x && tgid.y < vp.tiles_y) {
        uint m = atomic_load_explicit(&tg_mask, memory_order_relaxed);
        tile_class_masks[tgid.y * vp.tiles_x + tgid.x] = m;
        if (m != 0u) {
            atomic_fetch_add_explicit(&vis_stats_buf[2], 1u, memory_order_relaxed);
            atomic_fetch_or_explicit(&vis_stats_buf[3], m, memory_order_relaxed);
        }
    }
}

static inline float SampleVisBufCsmShadow(depth2d_array<float, access::sample> csm_tex,
                                          constant GpuFrameConstants& frame,
                                          float3 world_pos,
                                          float ndl,
                                          float view_dist)
{
    if (frame.shadow_params.x < 0.5f) return 1.0f;
    uint ci = (view_dist < frame.cascade_splits.x) ? 0u : ((view_dist < frame.cascade_splits.y) ? 1u : 2u);
    float4 lp = frame.cascade_view_proj[ci] * float4(world_pos, 1.0f);
    if (abs(lp.w) < 1e-5f) return 1.0f;
    float3 ndc = lp.xyz / lp.w;
    float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (suv.x <= 0.002f || suv.x >= 0.998f || suv.y <= 0.002f || suv.y >= 0.998f ||
        ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 1.0f;
    }
    constexpr sampler csm_s(coord::normalized, address::clamp_to_edge, filter::nearest);
    float texel = max(frame.shadow_params.z, 1.0f / 2048.0f);
    float bias = frame.shadow_params.y * (1.0f + float(ci) * 0.55f) + (1.0f - clamp(ndl, 0.0f, 1.0f)) * frame.shadow_params.y * 2.0f;
    float z = ndc.z - bias;
    float vis = 0.0f;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            float d = csm_tex.sample(csm_s, suv + float2(float(ox), float(oy)) * texel * 1.35f, ci);
            vis += (d >= z) ? 1.0f : 0.0f;
        }
    }
    return vis * (1.0f / 9.0f);
}

kernel void visbuf_shade_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant GpuVisBufParamsMsl& vp                   [[buffer(1)]],
    device const GpuVisBufDrawDescMsl* draws          [[buffer(2)]],
    device const GpuMeshlet* all_meshlets             [[buffer(3)]],
    device const uint* all_meshlet_verts              [[buffer(4)]],
    device const uchar* all_meshlet_tris              [[buffer(5)]],
    device const GpuVertex* all_verts                 [[buffer(6)]],
    device const uint* sw_depth_buf                   [[buffer(7)]],
    device const uint* sw_vis_buf                     [[buffer(8)]],
    device atomic_uint* vis_stats_buf                 [[buffer(9)]],
    constant VisBufBindlessTextures& tex_table        [[buffer(10)]],
    device const GpuClusteredLight* clustered_lights  [[buffer(11)]],
    device const uint2* cluster_grid                  [[buffer(12)]],
    device const uint* cluster_indices                [[buffer(13)]],
    texture2d<uint, access::read> hw_vis_tex          [[texture(0)]],
    texture2d<float, access::read> hw_depth_tex       [[texture(1)]],
    texture2d<float, access::write> hdr_out           [[texture(2)]],
    texture2d<float, access::write> norm_out          [[texture(3)]],
    texture2d<float, access::write> resolved_depth_out [[texture(4)]],
    depth2d_array<float, access::sample> csm_tex      [[texture(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= vp.width || gid.y >= vp.height) return;
    uint pix = gid.y * vp.width + gid.x;
    uint hw_vis = hw_vis_tex.read(gid).r;
    float hw_d = hw_depth_tex.read(gid).r;
    uint sw_vis = sw_vis_buf[pix];
    uint sw_du = sw_depth_buf[pix];
    float sw_d = (sw_vis != 0u) ? (float(sw_du) / 16777215.0f) : 2.0f;

    uint vis_id = 0u;
    float final_d = hw_d;
    if (sw_vis != 0u && (hw_vis == 0u || sw_d <= hw_d)) {
        vis_id = sw_vis;
        final_d = sw_d;
    } else if (hw_vis != 0u) {
        vis_id = hw_vis;
        final_d = hw_d;
    }
    resolved_depth_out.write(float4(final_d, 0.0f, 0.0f, 1.0f), gid);
    if (vis_id == 0u) return;

    uint draw_idx = (vis_id >> 18u) - 1u;
    uint local_mid = (vis_id >> 7u) & 0x7FFu;
    uint tri_idx = vis_id & 0x7Fu;
    if (draw_idx >= vp.draw_count) return;

    GpuVisBufDrawDescMsl d = draws[draw_idx];
    GpuMeshlet m = all_meshlets[d.mesh_offsets.y + local_mid];
    if (tri_idx >= m.triangle_count) return;

    uint tri_base = d.mesh_offsets.w + m.triangle_offset + tri_idx * 3u;
    uint i0 = uint(all_meshlet_tris[tri_base + 0u]);
    uint i1 = uint(all_meshlet_tris[tri_base + 1u]);
    uint i2 = uint(all_meshlet_tris[tri_base + 2u]);

    GpuVertex gv0 = all_verts[d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i0]];
    GpuVertex gv1 = all_verts[d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i1]];
    GpuVertex gv2 = all_verts[d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i2]];

    float3 wp0 = (d.model * float4(float3(gv0.pos), 1.0f)).xyz;
    float3 wp1 = (d.model * float4(float3(gv1.pos), 1.0f)).xyz;
    float3 wp2 = (d.model * float4(float3(gv2.pos), 1.0f)).xyz;

    float4 c0 = frame.view_proj * float4(wp0, 1.0f);
    float4 c1 = frame.view_proj * float4(wp1, 1.0f);
    float4 c2 = frame.view_proj * float4(wp2, 1.0f);

    float2 dim = float2(float(vp.width), float(vp.height));
    float2 s0 = float2((c0.x / max(c0.w, 1e-4f) * 0.5f + 0.5f) * dim.x, (0.5f - c0.y / max(c0.w, 1e-4f) * 0.5f) * dim.y);
    float2 s1 = float2((c1.x / max(c1.w, 1e-4f) * 0.5f + 0.5f) * dim.x, (0.5f - c1.y / max(c1.w, 1e-4f) * 0.5f) * dim.y);
    float2 s2 = float2((c2.x / max(c2.w, 1e-4f) * 0.5f + 0.5f) * dim.x, (0.5f - c2.y / max(c2.w, 1e-4f) * 0.5f) * dim.y);

    float2 p = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float2 uv0 = float2(gv0.u, gv0.v);
    float2 uv1 = float2(gv1.u, gv1.v);
    float2 uv2 = float2(gv2.u, gv2.v);
    float3 bary = float3(0.3333f);
    if (c0.w > 0.2f && c1.w > 0.2f && c2.w > 0.2f) {
        float area = VisEdgeFn(s0, s1, s2);
        if (abs(area) > 1e-5f) {
            float inv_a = 1.0f / area;
            float b0 = clamp(VisEdgeFn(s1, s2, p) * inv_a, 0.0f, 1.0f);
            float b1 = clamp(VisEdgeFn(s2, s0, p) * inv_a, 0.0f, 1.0f);
            float b2 = clamp(VisEdgeFn(s0, s1, p) * inv_a, 0.0f, 1.0f);
            float inv_w0 = b0 / c0.w;
            float inv_w1 = b1 / c1.w;
            float inv_w2 = b2 / c2.w;
            float inv_ws = max(inv_w0 + inv_w1 + inv_w2, 1e-6f);
            bary = float3(inv_w0, inv_w1, inv_w2) / inv_ws;
        }
    } else {
        // Near-plane clipped triangle: exact world-space ray-triangle barycentrics
        float2 puv = p / dim;
        float4 pclip = float4(puv.x * 2.0f - 1.0f, 1.0f - puv.y * 2.0f, final_d, 1.0f);
        float4 pwh = frame.inv_view_proj * pclip;
        float3 pw = pwh.xyz / max(abs(pwh.w), 1e-6f);
        float3 e0 = wp1 - wp0;
        float3 e1 = wp2 - wp0;
        float3 e2 = pw - wp0;
        float d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1);
        float d20 = dot(e2, e0), d21 = dot(e2, e1);
        float denom_b = d00 * d11 - d01 * d01;
        if (abs(denom_b) > 1e-6f) {
            float v_b = clamp((d11 * d20 - d01 * d21) / denom_b, 0.0f, 1.0f);
            float w_b = clamp((d00 * d21 - d01 * d20) / denom_b, 0.0f, 1.0f);
            float u_b = clamp(1.0f - v_b - w_b, 0.0f, 1.0f);
            bary = float3(u_b, v_b, w_b);
        }
    }

    float2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    float3 wp = wp0 * bary.x + wp1 * bary.y + wp2 * bary.z;
    float3 n0 = float3(gv0.normal.xyz) / 32767.0f;
    float3 n1 = float3(gv1.normal.xyz) / 32767.0f;
    float3 n2 = float3(gv2.normal.xyz) / 32767.0f;
    float3 ln = normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z + float3(0.0f, 0.0f, 1e-5f));
    float3 wn = normalize((d.model * float4(ln, 0.0f)).xyz + float3(0.0f, 0.0f, 1e-5f));

    constexpr sampler vb_samp(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    float3 tex_albedo = float3(1.0f);
    if (d.tex_indices.x > 0u && d.tex_indices.x < 32u) {
        float4 ts = tex_table.textures[d.tex_indices.x].sample(vb_samp, uv, level(0.0f));
        tex_albedo = pow(clamp(ts.rgb, 0.0f, 1.0f), float3(2.2f));
    }

    float metallic = clamp(d.mat_params.x, 0.0f, 1.0f);
    float roughness = clamp(d.mat_params.y, 0.05f, 1.0f);
    if (d.tex_indices.z > 0u && d.tex_indices.z < 32u) {
        float4 mra = tex_table.textures[d.tex_indices.z].sample(vb_samp, uv, level(0.0f));
        roughness = clamp(roughness * mra.g, 0.05f, 1.0f);
    }

    float3 vc0 = float3(gv0.color.rgb) / 255.0f;
    float3 vc1 = float3(gv1.color.rgb) / 255.0f;
    float3 vc2 = float3(gv2.color.rgb) / 255.0f;
    float3 vcol_lin = pow(clamp(vc0 * bary.x + vc1 * bary.y + vc2 * bary.z, 0.0f, 1.0f), float3(2.2f));
    float3 albedo = d.base_color.rgb * vcol_lin * tex_albedo;

    float3 to_cam = frame.camera_pos.xyz - wp;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4f);
    float3 L = normalize(frame.sun_dir.xyz);
    float3 H = normalize(V + L);
    float NdotL = max(dot(wn, L), 0.0f);
    float NdotV = max(dot(wn, V), 1e-4f);
    float NdotH = max(dot(wn, H), 0.0f);
    float VdotH = max(dot(V, H), 0.0f);

    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float3 F = F0 + (1.0f - F0) * pow(1.0f - VdotH, 5.0f);
    float a2 = roughness * roughness * roughness * roughness;
    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(3.14159265f * denom * denom, 1e-5f);
    float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
    float G = (NdotV / (NdotV * (1.0f - k) + k)) * (NdotL / (NdotL * (1.0f - k) + k));
    float3 spec = (D * G * F) / max(4.0f * NdotV * NdotL, 1e-4f);
    float3 kD = (1.0f - F) * (1.0f - metallic);

    float csm_vis = SampleVisBufCsmShadow(csm_tex, frame, wp, NdotL, dist_cm);
    float3 direct = (kD * albedo / 3.14159265f + spec) * frame.sun_color.rgb * frame.sun_dir.w * NdotL * csm_vis;

    // Evaluate clustered Forward+ dynamic lights inside Uber-Material VisBuf shade
    if (vp.cluster_light_count > 0u) {
        uint cx = min(15u, uint(float(gid.x) / max(float(vp.width) / 16.0f, 1.0f)));
        uint cy = min(8u,  uint(float(gid.y) / max(float(vp.height) / 9.0f, 1.0f)));
        float z_norm = clamp(log2(max(dist_cm * 0.01f, 0.5f) / 0.5f) / log2(500.0f / 0.5f), 0.0f, 0.999f);
        uint cz = min(23u, uint(z_norm * 24.0f));
        uint cidx = (cz * 9u + cy) * 16u + cx;
        uint2 span = cluster_grid[cidx];
        uint lcnt = min(span.y, 32u);
        for (uint ci = 0u; ci < lcnt; ++ci) {
            uint li = cluster_indices[span.x + ci];
            if (li >= vp.cluster_light_count) continue;
            GpuClusteredLight cl = clustered_lights[li];
            float3 to_l = cl.pos_radius.xyz - wp;
            float ldist = length(to_l);
            float rad = max(cl.pos_radius.w, 1.0f);
            if (ldist < rad) {
                float3 ldir = to_l / max(ldist, 1e-4f);
                float att = clamp(1.0f - ldist / rad, 0.0f, 1.0f);
                att *= att;
                float lndl = max(dot(wn, ldir), 0.0f);
                if (lndl > 0.0f && att > 1e-5f) {
                    float3 cH = normalize(V + ldir);
                    float cNdotH = max(dot(wn, cH), 0.0f);
                    float cden = cNdotH * cNdotH * (a2 - 1.0f) + 1.0f;
                    float cspec = (a2 / max(3.14159265f * cden * cden, 1e-5f)) * 0.25f;
                    float3 crad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005f * att);
                    direct += (kD * albedo / 3.14159265f + F0 * cspec) * crad * lndl;
                }
            }
        }
    }

    float hemi = wn.z * 0.5f + 0.5f;
    float3 amb = mix(float3(0.14f, 0.12f, 0.10f), frame.sky_color.rgb * frame.sun_color.w * 0.55f, hemi) * albedo;
    float3 lit = (direct + amb + albedo * d.mat_params.z) * frame.scene_tint.rgb;

    hdr_out.write(float4(lit, 1.0f), gid);
    norm_out.write(float4(wn * 0.5f + 0.5f, roughness), gid);
    atomic_fetch_add_explicit(&vis_stats_buf[1], 1u, memory_order_relaxed);
}

struct VisBufDepthResolveVSOut {
    float4 position [[position]];
};

struct VisBufDepthResolveFSOut {
    float depth [[depth(any)]];
};

vertex VisBufDepthResolveVSOut visbuf_depth_resolve_vs(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    VisBufDepthResolveVSOut o;
    o.position = float4(pos[vid], 0.0f, 1.0f);
    return o;
}

fragment VisBufDepthResolveFSOut visbuf_depth_resolve_fs(
    VisBufDepthResolveVSOut in [[stage_in]],
    texture2d<float, access::read> resolved_depth_tex [[texture(0)]])
{
    uint2 pix = uint2(in.position.xy);
    uint2 lim = uint2(max(resolved_depth_tex.get_width(), 1u) - 1u, max(resolved_depth_tex.get_height(), 1u) - 1u);
    VisBufDepthResolveFSOut o;
    o.depth = resolved_depth_tex.read(min(pix, lim)).r;
    return o;
}

// ============================================================================
// WAVE 7 TRACK 5: GPU Compute XPBD Cloth & Groom Hair Solver
// ============================================================================
struct GpuClothParticleMsl {
    float4 pos_invmass;   // xyz = pos (cm), w = inv_mass (0 = pinned)
    float4 prev_pos_pad;  // xyz = prev_pos (cm), w = damping
};

struct GpuClothConstraintMsl {
    uint  i0;
    uint  i1;
    float rest_len;
    float compliance;
};

struct GpuClothStepParamsMsl {
    float4 gravity_dt;  // xyz = gravity, w = dt
    float4 wind_turb;   // xyz = wind (cm/s), w = time_s
    float4 sphere_col;  // xyz = sphere center, w = radius (<=0 disables)
    uint4  counts;      // x = num_particles, y = num_constraints, z = iters, w = flags
};

kernel void cloth_xpbd_predict_kernel(
    constant GpuClothStepParamsMsl& cp       [[buffer(0)]],
    device GpuClothParticleMsl* particles    [[buffer(1)]],
    device int* corr_accum                   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cp.counts.x) return;
    corr_accum[gid * 4u + 0u] = 0;
    corr_accum[gid * 4u + 1u] = 0;
    corr_accum[gid * 4u + 2u] = 0;
    corr_accum[gid * 4u + 3u] = 0;

    GpuClothParticleMsl p = particles[gid];
    float inv_m = p.pos_invmass.w;
    if (inv_m <= 0.0f) return;

    float dt = max(cp.gravity_dt.w, 1e-4f);
    float3 pos = p.pos_invmass.xyz;
    float3 prev = p.prev_pos_pad.xyz;
    float damp = clamp(1.0f - max(p.prev_pos_pad.w, 0.005f), 0.90f, 0.999f);
    float3 vel = (pos - prev) * damp;

    float t = cp.wind_turb.w;
    float gust = 0.75f + 0.35f * sin(t * 3.1f + pos.x * 0.04f + pos.z * 0.03f);
    float3 wind_acc = cp.wind_turb.xyz * gust;
    float3 next_pos = pos + vel + (cp.gravity_dt.xyz + wind_acc) * (dt * dt);

    p.prev_pos_pad.xyz = pos;
    p.pos_invmass.xyz = next_pos;
    particles[gid] = p;
}

kernel void cloth_xpbd_solve_kernel(
    constant GpuClothStepParamsMsl& cp            [[buffer(0)]],
    device const GpuClothParticleMsl* particles   [[buffer(1)]],
    device const GpuClothConstraintMsl* constrs   [[buffer(2)]],
    device atomic_int* corr_accum                 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cp.counts.y) return;
    GpuClothConstraintMsl c = constrs[gid];
    if (c.i0 >= cp.counts.x || c.i1 >= cp.counts.x) return;

    float4 p0 = particles[c.i0].pos_invmass;
    float4 p1 = particles[c.i1].pos_invmass;
    float w0 = p0.w;
    float w1 = p1.w;
    float wsum = w0 + w1;
    if (wsum <= 1e-8f) return;

    float3 diff = p0.xyz - p1.xyz;
    float len = length(diff);
    if (len <= 1e-6f) return;

    float dt = max(cp.gravity_dt.w, 1e-4f);
    float alpha = c.compliance / (dt * dt);
    float C = len - c.rest_len;
    float dlambda = -C / (wsum + alpha);
    float3 dir = diff / len;
    float3 dp0 = dir * (dlambda * w0);
    float3 dp1 = -dir * (dlambda * w1);

    constexpr float kFix = 1024.0f;
    if (w0 > 0.0f) {
        atomic_fetch_add_explicit(&corr_accum[c.i0 * 4u + 0u], int(round(dp0.x * kFix)), memory_order_relaxed);
        atomic_fetch_add_explicit(&corr_accum[c.i0 * 4u + 1u], int(round(dp0.y * kFix)), memory_order_relaxed);
        atomic_fetch_add_explicit(&corr_accum[c.i0 * 4u + 2u], int(round(dp0.z * kFix)), memory_order_relaxed);
        atomic_fetch_add_explicit(&corr_accum[c.i0 * 4u + 3u], 1, memory_order_relaxed);
    }
    if (w1 > 0.0f) {
        atomic_fetch_add_explicit(&corr_accum[c.i1 * 4u + 0u], int(round(dp1.x * kFix)), memory_order_relaxed);
        atomic_fetch_add_explicit(&corr_accum[c.i1 * 4u + 1u], int(round(dp1.y * kFix)), memory_order_relaxed);
        atomic_fetch_add_explicit(&corr_accum[c.i1 * 4u + 2u], int(round(dp1.z * kFix)), memory_order_relaxed);
        atomic_fetch_add_explicit(&corr_accum[c.i1 * 4u + 3u], 1, memory_order_relaxed);
    }
}

kernel void cloth_xpbd_apply_kernel(
    constant GpuClothStepParamsMsl& cp       [[buffer(0)]],
    device GpuClothParticleMsl* particles    [[buffer(1)]],
    device int* corr_accum                   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cp.counts.x) return;
    int cx = corr_accum[gid * 4u + 0u];
    int cy = corr_accum[gid * 4u + 1u];
    int cz = corr_accum[gid * 4u + 2u];
    int cnt = corr_accum[gid * 4u + 3u];
    corr_accum[gid * 4u + 0u] = 0;
    corr_accum[gid * 4u + 1u] = 0;
    corr_accum[gid * 4u + 2u] = 0;
    corr_accum[gid * 4u + 3u] = 0;

    GpuClothParticleMsl p = particles[gid];
    if (p.pos_invmass.w <= 0.0f) return;

    float3 pos = p.pos_invmass.xyz;
    if (cnt > 0) {
        float inv_scale = 1.0f / (1024.0f * float(cnt));
        pos += float3(float(cx), float(cy), float(cz)) * inv_scale;
    }

    // Sphere collider pushout
    if (cp.sphere_col.w > 0.0f) {
        float3 to_p = pos - cp.sphere_col.xyz;
        float dist = length(to_p);
        float min_r = cp.sphere_col.w + 0.25f;
        if (dist < min_r) {
            float3 n = (dist > 1e-5f) ? (to_p / dist) : float3(0.0f, 0.0f, 1.0f);
            pos = cp.sphere_col.xyz + n * min_r;
        }
    }
    // Optional floor plane (z >= 0)
    if ((cp.counts.w & 1u) != 0u && pos.z < 0.0f) {
        pos.z = 0.0f;
    }
    p.pos_invmass.xyz = pos;
    particles[gid] = p;
}

struct GpuHairPointMsl {
    float4 pos_invmass;       // xyz = pos (cm), w = inv_mass (0 = root pinned)
    float4 prev_pos_restlen;  // xyz = prev_pos (cm), w = rest_segment_len to parent
};

struct GpuHairStepParamsMsl {
    float4 gravity_dt;  // xyz = gravity, w = dt
    float4 wind_stiff;  // xyz = wind (cm/s), w = rest_stiffness
    float4 sphere_col;  // xyz = head sphere center, w = radius (<=0 disables)
    uint4  counts;      // x = num_strands, y = pts_per_strand, z = iters, w = frame_or_time_ms
};

kernel void groom_hair_sim_kernel(
    constant GpuHairStepParamsMsl& hp          [[buffer(0)]],
    device const GpuHairPointMsl* rest_points  [[buffer(1)]],
    device GpuHairPointMsl* points             [[buffer(2)]],
    uint sid [[thread_position_in_grid]])
{
    if (sid >= hp.counts.x) return;
    uint pps = hp.counts.y;
    if (pps < 2u) return;
    uint base = sid * pps;
    float dt = max(hp.gravity_dt.w, 1e-4f);
    float t = float(hp.counts.w) * 0.001f;
    float rest_stiff = clamp(hp.wind_stiff.w, 0.0f, 0.85f);

    // Pin root strictly to rest pose
    points[base].pos_invmass.xyz = rest_points[base].pos_invmass.xyz;
    points[base].prev_pos_restlen.xyz = rest_points[base].pos_invmass.xyz;

    // 1. Verlet integration + curl wind + rest-shape spring
    for (uint j = 1u; j < pps; ++j) {
        GpuHairPointMsl p = points[base + j];
        if (p.pos_invmass.w <= 0.0f) continue;
        float3 pos = p.pos_invmass.xyz;
        float3 prev = p.prev_pos_restlen.xyz;
        float3 rest = rest_points[base + j].pos_invmass.xyz;
        float3 vel = (pos - prev) * 0.96f;
        float phase = t * 4.0f + float(sid) * 0.37f + float(j) * 0.5f;
        float3 wind_f = hp.wind_stiff.xyz * (0.75f + 0.35f * sin(phase));
        float3 next_p = pos + vel + (hp.gravity_dt.xyz + wind_f) * (dt * dt);
        next_p = mix(next_p, rest, rest_stiff * 0.12f);
        p.prev_pos_restlen.xyz = pos;
        p.pos_invmass.xyz = next_p;
        points[base + j] = p;
    }

    // 2. Iterative segment length constraints + head sphere collider
    uint iters = clamp(hp.counts.z, 1u, 16u);
    for (uint it = 0u; it < iters; ++it) {
        for (uint j = 1u; j < pps; ++j) {
            float3 p_prev = points[base + j - 1u].pos_invmass.xyz;
            float3 p_cur  = points[base + j].pos_invmass.xyz;
            float rest_len = max(points[base + j].prev_pos_restlen.w, 0.25f);
            float3 d = p_cur - p_prev;
            float len = length(d);
            if (len > 1e-5f) {
                p_cur = p_prev + d * (rest_len / len);
            } else {
                p_cur = p_prev + float3(0.0f, 0.0f, -rest_len);
            }
            if (hp.sphere_col.w > 0.0f) {
                float3 to_p = p_cur - hp.sphere_col.xyz;
                float dist = length(to_p);
                float min_r = hp.sphere_col.w + 0.2f;
                if (dist < min_r) {
                    float3 n = (dist > 1e-5f) ? (to_p / dist) : float3(0.0f, 0.0f, 1.0f);
                    p_cur = hp.sphere_col.xyz + n * min_r;
                }
            }
            points[base + j].pos_invmass.xyz = p_cur;
        }
    }
}

// ============================================================================
// WAVE 7 TRACK 8: 2x2 Diagnostic G-Buffer Contact Sheet
// Top-Left: Color | Top-Right: Normals | Bottom-Left: Depth | Bottom-Right: Velocity
// ============================================================================
kernel void gbuffer_contact_sheet_kernel(
    texture2d<float, access::sample> color_tex   [[texture(0)]],
    texture2d<float, access::sample> normal_tex  [[texture(1)]],
    texture2d<float, access::sample> depth_tex   [[texture(2)]],
    texture2d<float, access::sample> vel_tex     [[texture(3)]],
    texture2d<float, access::write>  out_tex     [[texture(4)]],
    sampler samp                                 [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_tex.get_width();
    uint h = out_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    uint hw = w / 2u;
    uint hh = h / 2u;
    // Crisp 2px dark divider cross between quadrants
    if (abs(int(gid.x) - int(hw)) <= 1 || abs(int(gid.y) - int(hh)) <= 1) {
        out_tex.write(float4(0.06f, 0.07f, 0.09f, 1.0f), gid);
        return;
    }

    bool right = (gid.x >= hw);
    bool bottom = (gid.y >= hh);
    float2 q_uv = float2(
        float(right ? (gid.x - hw) : gid.x) / max(float(hw), 1.0f),
        float(bottom ? (gid.y - hh) : gid.y) / max(float(hh), 1.0f)
    );

    float3 rgb = float3(0.0f);
    if (!right && !bottom) {
        // Top-Left: Final Color (BGRA8Unorm read as RGBA in Metal)
        rgb = color_tex.sample(samp, q_uv).rgb;
    } else if (right && !bottom) {
        // Top-Right: Colorized World Normals
        float4 nr = normal_tex.sample(samp, q_uv);
        rgb = clamp(nr.rgb, 0.0f, 1.0f);
    } else if (!right && bottom) {
        // Bottom-Left: Linearized Depth Heatmap
        float d = depth_tex.sample(samp, q_uv).r;
        if (d >= 0.9999f) {
            rgb = float3(0.05f, 0.08f, 0.16f);
        } else {
            float lin = 10.0f / max(1.0f - d, 1e-4f);
            float t = clamp(1.0f - log2(1.0f + lin * 0.0025f) * 0.25f, 0.0f, 1.0f);
            float3 c0 = float3(0.08f, 0.18f, 0.45f);
            float3 c1 = float3(0.10f, 0.72f, 0.78f);
            float3 c2 = float3(0.98f, 0.85f, 0.28f);
            rgb = (t < 0.5f) ? mix(c0, c1, t * 2.0f) : mix(c1, c2, (t - 0.5f) * 2.0f);
        }
    } else {
        // Bottom-Right: Amplified Per-Object Motion Vectors
        float2 vel = vel_tex.sample(samp, q_uv).rg * 45.0f;
        float mag = clamp(length(vel), 0.0f, 1.0f);
        float3 base_bg = float3(0.08f, 0.09f, 0.13f);
        float3 vcol = float3(clamp(vel.x * 0.5f + 0.5f, 0.0f, 1.0f),
                             clamp(vel.y * 0.5f + 0.5f, 0.0f, 1.0f),
                             clamp(0.25f + mag * 0.75f, 0.0f, 1.0f));
        rgb = mix(base_bg, vcol, clamp(mag * 1.8f + 0.15f, 0.0f, 1.0f));
    }

    out_tex.write(float4(clamp(rgb, 0.0f, 1.0f), 1.0f), gid);
}
