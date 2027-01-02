#include "ooo_metal_common.metal"
#if __METAL_VERSION__ >= 300
#include <metal_raytracing>
#endif

// 64-byte single-cache-line skinning vertex (bit-identical with include/ooo/rhi.h!)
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

struct GpuIndirectDrawRecord {
    float4x4 model;
    float4   bound_center_radius;
    uint     first_index;
    uint     index_count;
    uint     base_vertex;
    uint     mesh_slot;
};

// 64-byte cache-line aligned GPU compute particle state (bit-identical with include/ooo/rhi.h)
struct GpuParticleState {
    float4 pos_age;    // xyz = world position (cm), w = age (sec)
    float4 vel_life;   // xyz = velocity (cm/s), w = lifetime (sec; <=0 means dead)
    float4 color;      // rgba
    float4 size_flags; // x = size (cm), y = start_size, z = end_size, w = seed/flags
};

// 80-byte GPU compute particle simulation parameters (bit-identical with include/ooo/rhi.h)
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

// Exact 64-byte VioMeshlet GPU descriptor (bit-identical with include/ooo/vio_meshlet.h)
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
    // Issue #131: params.pad encodes prev_mode:
    //   0 = reset/no prior pose (out_prev_pos = current deformed p)
    //   1 = explicit prev_bones mode (single-frame synthetic bone velocity when no retained prior pose)
    //   2 = retain previous deformed local position from out_verts[vid].pos before overwriting (morph + bone parity)
    const uint prev_mode = params.pad;
    const float3 retained_prev_p = (prev_mode == 2u) ? float3(out_verts[vid].pos) : float3(0.0f);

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

    const bool eval_prev_bones = (prev_mode == 1u);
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
            if (eval_prev_bones) {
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
        if (prev_mode == 2u) {
            final_prev_p = retained_prev_p;
        } else if (eval_prev_bones) {
            final_prev_p = prev_skinned_p * inv_w;
        } else {
            final_prev_p = p;
        }
        n = normalize(skinned_n * inv_w);
        if (has_tan) t_vec = skinned_t * inv_w;
    } else {
        final_prev_p = (prev_mode == 2u) ? retained_prev_p : p;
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
    if (prev_mode != 0u) {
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

vertex ShadowVSOut shadow_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                       constant GpuFrameConstants& frame [[buffer(1)]],
                                       constant GpuDrawUniforms& draw [[buffer(2)]],
                                       constant uint& cascade_idx [[buffer(3)]],
                                       device const float4x4* instance_models [[buffer(4)]],
                                       uint vid [[vertex_id]],
                                       uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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

vertex ShadowVSOut local_shadow_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                             constant GpuFrameConstants& frame [[buffer(1)]],
                                             constant GpuDrawUniforms& draw [[buffer(2)]],
                                             constant uint& spot_slot [[buffer(3)]],
                                             device const float4x4* instance_models [[buffer(4)]],
                                             uint vid [[vertex_id]],
                                             uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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

vertex ShadowVSOut vsm_page_depth_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                               constant float4x4& page_vp [[buffer(1)]],
                                               constant GpuDrawUniforms& draw [[buffer(2)]],
                                               device const float4x4* instance_models [[buffer(3)]],
                                               uint vid [[vertex_id]],
                                               uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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

vertex ShadowMaskedVSOut shadow_masked_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                                    constant GpuFrameConstants& frame [[buffer(1)]],
                                                    constant GpuDrawUniforms& draw [[buffer(2)]],
                                                    constant uint& cascade_idx [[buffer(3)]],
                                                    device const float4x4* instance_models [[buffer(4)]],
                                                    uint vid [[vertex_id]],
                                                    uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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

vertex ShadowMaskedVSOut local_shadow_masked_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                                          constant GpuFrameConstants& frame [[buffer(1)]],
                                                          constant GpuDrawUniforms& draw [[buffer(2)]],
                                                          constant uint& spot_slot [[buffer(3)]],
                                                          device const float4x4* instance_models [[buffer(4)]],
                                                          uint vid [[vertex_id]],
                                                          uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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

vertex ShadowVSOut point_shadow_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                             constant float4x4& face_vp [[buffer(1)]],
                                             constant GpuDrawUniforms& draw [[buffer(2)]],
                                             device const float4x4* instance_models [[buffer(3)]],
                                             uint vid [[vertex_id]],
                                             uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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

vertex ShadowMaskedVSOut point_shadow_masked_instanced_vs(device const GpuVertex* verts [[buffer(0)]],
                                                          constant float4x4& face_vp [[buffer(1)]],
                                                          constant GpuDrawUniforms& draw [[buffer(2)]],
                                                          device const float4x4* instance_models [[buffer(3)]],
                                                          uint vid [[vertex_id]],
                                                          uint iid [[instance_id]]) {
    (void)draw;
    GpuVertex v = verts[vid];
    float4 wp = instance_models[iid] * float4(float3(v.pos), 1.0f);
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
    float a = ((draw.material_params.w > 0.5f) ? albedo_tex.sample(linear_samp, in.uv, level(0.0f)).a : 1.0f) * draw.base_color.a;
    if (a < clip_v) discard_fragment();
}

vertex ShadowVSOut vsm_clear_tile_vs(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    ShadowVSOut o;
    o.position = float4(pos[vid], 1.0f, 1.0f);
    return o;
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

// Exact world-space surface reconstruction from a TAA-jittered depth buffer:
// vertex shaders offset clip.xy by +jitter_params.xy * clip.w, so removing jitter_params.xy
// before inv_view_proj recovers the exact unjittered TLAS surface point with zero sub-pixel bias.
static inline float3 ReconstructWorldPosUnjittered(float2 uv, float depth, constant GpuFrameConstants& frame) {
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f) - frame.jitter_params.xy;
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

// ============================================================================
// Phase 2: GPU-Precomputed Physical Sky Atmosphere LUT Stack (Hillaire 2020)
//   - 256x64    Transmittance LUT     (RGBA16F: Rayleigh + Mie + Ozone curved-Earth optical depth)
//   - 32x32     Multi-Scattering LUT  (RGBA16F: infinite-order isotropic scattering psi_ms)
//   - 32x32x32  Aerial Perspective 3D (RGBA16F: camera-frustum in-scattering + transmittance)
// ============================================================================
constant float  kAtmoBottomKmMsl       = 6360.0f;
constant float  kAtmoTopKmMsl          = 6460.0f;
constant float  kAtmoAerialMaxDistKmMsl = 32.0f;
constant float3 kAtmoRayleighScatMsl   = float3(5.802e-3f, 13.558e-3f, 33.1e-3f);
constant float3 kAtmoMieScatMsl        = float3(3.996e-3f);
constant float3 kAtmoMieExtMsl         = float3(4.440e-3f);
constant float3 kAtmoOzoneAbsMsl       = float3(0.650e-3f, 1.881e-3f, 0.085e-3f);

static inline float AtmoRaySphereNearestMsl(float r, float mu, float radius) {
    float disc = r * r * (mu * mu - 1.0f) + radius * radius;
    if (disc < 0.0f) return -1.0f;
    float s = sqrt(disc);
    float t0 = -r * mu - s;
    float t1 = -r * mu + s;
    return (t0 >= 0.0f) ? t0 : ((t1 >= 0.0f) ? t1 : -1.0f);
}

static inline bool AtmoRayIntersectsGroundMsl(float r, float mu) {
    return (mu < 0.0f) && ((r * r * (mu * mu - 1.0f) + kAtmoBottomKmMsl * kAtmoBottomKmMsl) >= 0.0f);
}

static inline void AtmoSampleMediumMsl(float h_km,
                                       thread float3& out_scat_r,
                                       thread float3& out_scat_m,
                                       thread float3& out_ext) {
    float h = max(h_km, 0.0f);
    float rho_r = exp(-h * (1.0f / 8.0f));
    float rho_m = exp(-h * (1.0f / 1.2f));
    float rho_o = max(0.0f, 1.0f - abs(h - 25.0f) * (1.0f / 15.0f));
    out_scat_r = kAtmoRayleighScatMsl * rho_r;
    out_scat_m = kAtmoMieScatMsl * rho_m;
    out_ext = out_scat_r + kAtmoMieExtMsl * rho_m + kAtmoOzoneAbsMsl * rho_o;
}

static inline float2 AtmoTransmittanceUvFromRMuMsl(float r, float mu) {
    float r_c = clamp(r, kAtmoBottomKmMsl, kAtmoTopKmMsl);
    float H = sqrt(max(kAtmoTopKmMsl * kAtmoTopKmMsl - kAtmoBottomKmMsl * kAtmoBottomKmMsl, 1e-4f));
    float rho = sqrt(max(r_c * r_c - kAtmoBottomKmMsl * kAtmoBottomKmMsl, 0.0f));
    float disc = r_c * r_c * (mu * mu - 1.0f) + kAtmoTopKmMsl * kAtmoTopKmMsl;
    float d = max(0.0f, -r_c * mu + sqrt(max(disc, 0.0f)));
    float d_min = kAtmoTopKmMsl - r_c;
    float d_max = rho + H;
    float x_mu = clamp((d - d_min) / max(d_max - d_min, 1e-5f), 0.0f, 1.0f);
    float x_r = clamp(rho / H, 0.0f, 1.0f);
    return float2(x_mu, x_r);
}

static inline void AtmoRMuFromTransmittanceUvMsl(float2 uv, thread float& out_r, thread float& out_mu) {
    float H = sqrt(max(kAtmoTopKmMsl * kAtmoTopKmMsl - kAtmoBottomKmMsl * kAtmoBottomKmMsl, 1e-4f));
    float rho = H * clamp(uv.y, 0.0f, 1.0f);
    out_r = sqrt(rho * rho + kAtmoBottomKmMsl * kAtmoBottomKmMsl);
    float d_min = kAtmoTopKmMsl - out_r;
    float d_max = rho + H;
    float d = d_min + clamp(uv.x, 0.0f, 1.0f) * (d_max - d_min);
    out_mu = (d <= 1e-5f) ? 1.0f : clamp((H * H - rho * rho - d * d) / max(2.0f * out_r * d, 1e-5f), -1.0f, 1.0f);
}

static inline float3 SampleTransmittanceLutMsl(texture2d<float> trans_lut, float r, float mu) {
    constexpr sampler lut_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = AtmoTransmittanceUvFromRMuMsl(r, mu);
    return clamp(trans_lut.sample(lut_samp, uv, level(0.0f)).rgb, float3(0.0f), float3(1.0f));
}

static inline float3 SampleMultiScatterLutMsl(texture2d<float> ms_lut, float r, float mu_s) {
    constexpr sampler lut_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float u = clamp(mu_s * 0.5f + 0.5f, 0.0f, 1.0f);
    float v = clamp((r - kAtmoBottomKmMsl) / (kAtmoTopKmMsl - kAtmoBottomKmMsl), 0.0f, 1.0f);
    return max(ms_lut.sample(lut_samp, float2(u, v), level(0.0f)).rgb, float3(0.0f));
}

static inline float AtmoRayleighPhaseMsl(float cos_theta) {
    return (3.0f / (16.0f * 3.14159265f)) * (1.0f + cos_theta * cos_theta);
}

static inline float AtmoMiePhaseMsl(float cos_theta, float g) {
    float g2 = g * g;
    return (1.0f - g2) / max(4.0f * 3.14159265f * pow(max(1.0f + g2 - 2.0f * g * cos_theta, 1e-3f), 1.5f), 1e-4f);
}

kernel void sky_transmittance_lut_kernel(
    texture2d<float, access::write> out_lut [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_lut.get_width();
    uint h = out_lut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float r = kAtmoBottomKmMsl, mu = 1.0f;
    AtmoRMuFromTransmittanceUvMsl(uv, r, mu);
    float d_top = AtmoRaySphereNearestMsl(r, mu, kAtmoTopKmMsl);
    if (d_top <= 0.0f) {
        out_lut.write(float4(1.0f, 1.0f, 1.0f, 1.0f), gid);
        return;
    }
    const uint kSteps = 40u;
    float dt = d_top / float(kSteps);
    float3 od = float3(0.0f);
    for (uint i = 0u; i < kSteps; ++i) {
        float t = (float(i) + 0.5f) * dt;
        float ri = sqrt(max(r * r + t * t + 2.0f * r * t * mu, kAtmoBottomKmMsl * kAtmoBottomKmMsl));
        float3 sr, sm, ext;
        AtmoSampleMediumMsl(ri - kAtmoBottomKmMsl, sr, sm, ext);
        od += ext * dt;
    }
    out_lut.write(float4(exp(-od), 1.0f), gid);
}

kernel void sky_multiscatter_lut_kernel(
    texture2d<float> trans_lut [[texture(0)]],
    texture2d<float, access::write> out_lut [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_lut.get_width();
    uint h = out_lut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float u = (float(gid.x) + 0.5f) / float(w);
    float v = (float(gid.y) + 0.5f) / float(h);
    float mu_s = clamp(u * 2.0f - 1.0f, -1.0f, 1.0f);
    float r0 = kAtmoBottomKmMsl + clamp(v, 0.0f, 1.0f) * (kAtmoTopKmMsl - kAtmoBottomKmMsl);
    float3 sun_dir = float3(sqrt(max(1.0f - mu_s * mu_s, 0.0f)), 0.0f, mu_s);

    const uint kDirs = 64u;
    const uint kSteps = 20u;
    const float kIsoPhase = 1.0f / (4.0f * 3.14159265f);
    const float3 kGroundAlbedo = float3(0.28f, 0.27f, 0.24f);
    float3 L_2nd = float3(0.0f);
    float3 f_ms = float3(0.0f);

    for (uint di = 0u; di < kDirs; ++di) {
        float fi = (float(di) + 0.5f) / float(kDirs);
        float z = 1.0f - 2.0f * fi;
        float rad = sqrt(max(1.0f - z * z, 0.0f));
        float phi = 2.39996323f * float(di); // golden angle
        float3 wdir = float3(cos(phi) * rad, sin(phi) * rad, z);

        float d_top = AtmoRaySphereNearestMsl(r0, wdir.z, kAtmoTopKmMsl);
        float d_gnd = AtmoRayIntersectsGroundMsl(r0, wdir.z) ? AtmoRaySphereNearestMsl(r0, wdir.z, kAtmoBottomKmMsl) : -1.0f;
        bool hit_gnd = (d_gnd > 0.0f);
        float t_max = hit_gnd ? min(d_gnd, d_top) : d_top;
        if (t_max <= 0.0f) continue;

        float dt = t_max / float(kSteps);
        float3 thru = float3(1.0f);
        float3 ray_L = float3(0.0f);
        float3 ray_f = float3(0.0f);
        for (uint si = 0u; si < kSteps; ++si) {
            float t = (float(si) + 0.5f) * dt;
            float3 pos = float3(0.0f, 0.0f, r0) + wdir * t;
            float ri = length(pos);
            float3 up = pos / max(ri, 1e-4f);
            float mu_si = dot(up, sun_dir);
            float3 sr, sm, ext;
            AtmoSampleMediumMsl(ri - kAtmoBottomKmMsl, sr, sm, ext);
            float3 scat = sr + sm;
            float3 step_tr = exp(-ext * dt);
            float3 int_factor = (float3(1.0f) - step_tr) / max(ext, float3(1e-6f));
            float3 g_vis = AtmoRayIntersectsGroundMsl(ri, mu_si) ? float3(0.0f) : float3(1.0f);
            float3 T_sun = SampleTransmittanceLutMsl(trans_lut, ri, mu_si);
            ray_L += thru * scat * kIsoPhase * T_sun * g_vis * int_factor;
            ray_f += thru * scat * int_factor;
            thru *= step_tr;
        }
        if (hit_gnd) {
            float3 gpos = float3(0.0f, 0.0f, r0) + wdir * t_max;
            float3 gup = normalize(gpos);
            float g_mus = max(dot(gup, sun_dir), 0.0f);
            if (g_mus > 0.0f) {
                float3 T_g = SampleTransmittanceLutMsl(trans_lut, kAtmoBottomKmMsl + 0.001f, g_mus);
                ray_L += thru * (kGroundAlbedo * (1.0f / 3.14159265f)) * g_mus * T_g;
            }
        }
        L_2nd += ray_L;
        f_ms += ray_f;
    }
    L_2nd *= (1.0f / float(kDirs));
    f_ms *= (1.0f / float(kDirs));
    // Subtle twilight multi-scatter residual floor (> 0 everywhere in LUT) prevents dark single-scatter bands
    float3 psi_ms = L_2nd / max(float3(1.0f) - f_ms, float3(0.05f));
    psi_ms = max(psi_ms, float3(1.5e-4f, 2.0e-4f, 3.0e-4f));
    out_lut.write(float4(psi_ms, 1.0f), gid);
}

kernel void sky_aerial_lut_kernel(
    constant GpuFrameConstants& frame [[buffer(0)]],
    texture2d<float> trans_lut [[texture(0)]],
    texture2d<float> ms_lut [[texture(1)]],
    texture3d<float, access::write> out_aerial [[texture(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint w = out_aerial.get_width();
    uint h = out_aerial.get_height();
    uint d_slices = out_aerial.get_depth();
    if (gid.x >= w || gid.y >= h || gid.z >= d_slices) return;

    float2 uv = (float2(gid.xy) + 0.5f) / float2(float(w), float(h));
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 far_p = frame.inv_view_proj * float4(ndc, 1.0f, 1.0f);
    float3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5f);
    float3 dir = normalize(world_far - frame.camera_pos.xyz);

    float z_frac = (float(gid.z) + 0.5f) / float(d_slices);
    float dist_km = z_frac * z_frac * kAtmoAerialMaxDistKmMsl;

    float3 sun_dir = normalize(frame.sun_dir.xyz);
    float cos_theta = dot(dir, sun_dir);
    float p_r = AtmoRayleighPhaseMsl(cos_theta);
    float p_m = AtmoMiePhaseMsl(cos_theta, 0.78f);

    float sky_norm = max(frame.sun_color.w, 0.0f) * (1.0f / 1.8f);
    float fog_sky_w = clamp(sky_norm, 0.0f, 1.0f);
    float fog_sun_w = (frame.sun_dir.w > 1e-4f) ? 1.0f : 0.0f;
    float sun_illum = clamp(frame.sun_dir.w * 2.2f, 0.0f, 12.0f) * fog_sun_w;

    float r0 = kAtmoBottomKmMsl + clamp(max(frame.camera_pos.z * 1e-5f, 0.01f), 0.01f, 80.0f);
    const uint kSteps = 16u;
    float dt = max(dist_km, 1e-4f) / float(kSteps);
    float3 thru = float3(1.0f);
    float3 in_scat = float3(0.0f);

    for (uint i = 0u; i < kSteps; ++i) {
        float t = (float(i) + 0.5f) * dt;
        float3 pos = float3(0.0f, 0.0f, r0) + dir * t;
        float ri = max(length(pos), kAtmoBottomKmMsl + 0.001f);
        float3 up = pos / ri;
        float mu_s = dot(up, sun_dir);
        float3 sr, sm, ext;
        AtmoSampleMediumMsl(ri - kAtmoBottomKmMsl, sr, sm, ext);
        float3 step_tr = exp(-ext * dt);
        float3 int_factor = (float3(1.0f) - step_tr) / max(ext, float3(1e-6f));
        if (fog_sun_w > 0.0f || fog_sky_w > 0.0f) {
            float3 g_vis = AtmoRayIntersectsGroundMsl(ri, mu_s) ? float3(0.0f) : float3(1.0f);
            float3 T_sun = SampleTransmittanceLutMsl(trans_lut, ri, mu_s);
            float3 psi_ms = SampleMultiScatterLutMsl(ms_lut, ri, mu_s);
            float3 S_sun = (T_sun * g_vis * (sr * p_r + sm * p_m) + psi_ms * (sr + sm)) * (frame.sun_color.rgb * sun_illum);
            float3 S_sky = (sr + sm) * frame.sky_color.rgb * (0.28f * fog_sky_w);
            in_scat += thru * (S_sun + S_sky) * int_factor;
        }
        thru *= step_tr;
    }
    // Strictly zero in-scattering when both sun and sky are disabled (Issue #147 invariant)
    if (fog_sun_w <= 0.0f && fog_sky_w <= 0.0f) {
        in_scat = float3(0.0f);
    }
    float avg_trans = clamp(dot(thru, float3(1.0f / 3.0f)), 0.0f, 1.0f);
    out_aerial.write(float4(max(in_scat, float3(0.0f)), avg_trans), gid);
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
        float env_energy = clamp(max(max(frame.sky_color.r, max(frame.sky_color.g, frame.sky_color.b)),
                                     max(sun_radiance.r, max(sun_radiance.g, sun_radiance.b))) * 4.0f, 0.0f, 1.0f);
        float3 warm_ground = (float3(0.26f, 0.26f, 0.22f) * env_energy) + sun_radiance * (max(sun_elev, 0.0f) * 0.16f);
        float3 deep_ground = float3(0.11f, 0.13f, 0.12f) * env_energy;
        float3 ground_col = mix(warm_ground, deep_ground, clamp(-dir.z * 2.5f, 0.0f, 1.0f));
        sky = mix(sky, ground_col, smoothstep(0.0f, -0.14f, dir.z));
    }
    return max(sky, float3(0.0f));
}

// Phase 2: Hillaire 2020 LUT-backed Physical Sky Radiance (Transmittance + Multi-Scattering LUTs)
// Calibrated cleanly at midday golden-hour (sun_pitch=-52 deg) while delivering film-grade sunset/twilight multi-scattering.
static inline float3 EvaluatePhysicalSkyRadianceLut(float3 dir,
                                                    constant GpuFrameConstants& frame,
                                                    bool include_clouds,
                                                    bool include_sun_disk,
                                                    texture2d<float> trans_lut,
                                                    texture2d<float> ms_lut) {
    if (trans_lut.get_width() <= 1u || ms_lut.get_width() <= 1u) {
        return EvaluatePhysicalSkyRadiance(dir, frame, include_clouds, include_sun_disk);
    }
    float3 sun_dir = normalize(frame.sun_dir.xyz);
    float sun_elev = clamp(sun_dir.z, -0.18f, 1.0f);
    float cos_theta = dot(dir, sun_dir);
    float p_r = AtmoRayleighPhaseMsl(cos_theta);
    float p_m = AtmoMiePhaseMsl(cos_theta, 0.78f);

    float r0 = kAtmoBottomKmMsl + clamp(max(frame.camera_pos.z * 1e-5f, 0.01f), 0.01f, 80.0f);
    float3 ray_dir = normalize(float3(dir.xy, max(dir.z, 0.002f)));
    float d_top = AtmoRaySphereNearestMsl(r0, ray_dir.z, kAtmoTopKmMsl);
    const uint kSteps = 16u;
    float dt = max(d_top, 0.1f) / float(kSteps);
    float3 thru = float3(1.0f);
    float3 L_phys = float3(0.0f);
    for (uint i = 0u; i < kSteps; ++i) {
        float t = (float(i) + 0.5f) * dt;
        float3 pos = float3(0.0f, 0.0f, r0) + ray_dir * t;
        float ri = max(length(pos), kAtmoBottomKmMsl + 0.001f);
        float3 up = pos / ri;
        float mu_s = dot(up, sun_dir);
        float3 sr, sm, ext;
        AtmoSampleMediumMsl(ri - kAtmoBottomKmMsl, sr, sm, ext);
        float3 step_tr = exp(-ext * dt);
        float3 int_factor = (float3(1.0f) - step_tr) / max(ext, float3(1e-6f));
        float3 g_vis = AtmoRayIntersectsGroundMsl(ri, mu_s) ? float3(0.0f) : float3(1.0f);
        float3 T_sun = SampleTransmittanceLutMsl(trans_lut, ri, mu_s);
        float3 psi_ms = SampleMultiScatterLutMsl(ms_lut, ri, mu_s);
        float3 S = T_sun * g_vis * (sr * p_r + sm * p_m) + psi_ms * (sr + sm) * 1.15f;
        L_phys += thru * S * int_factor;
        thru *= step_tr;
    }

    // Calibrated solar illuminance preserving midday Bistro sky luminance & chromaticity while letting sunset/twilight shine
    float3 sky_tint_rel = clamp(frame.sky_color.rgb / float3(0.72f, 0.85f, 1.0f), float3(0.25f), float3(2.2f));
    float3 sun_col = frame.sun_color.rgb;
    float midday_w = smoothstep(0.15f, 0.65f, sun_elev);
    float3 tint_mix = mix(float3(1.0f), sky_tint_rel, midday_w * 0.65f);
    float3 sky = L_phys * sun_col * tint_mix * mix(8.6f, 7.6f, midday_w);

    float view_elev = max(dir.z, 0.0f);
    float horizon_haze = pow(1.0f - view_elev, 4.5f);
    // Subtle sky-dome artistic horizon fill (vanishes smoothly below twilight)
    sky += frame.sky_color.rgb * (0.075f + 0.14f * horizon_haze) * smoothstep(-0.08f, 0.45f, sun_elev) * midday_w;

    float3 T_sun_cam = SampleTransmittanceLutMsl(trans_lut, r0, max(sun_elev, -0.05f));
    if (include_sun_disk) {
        float sun_cos = max(cos_theta, 0.0f);
        float aureole = pow(sun_cos, 16.0f) * 0.16f + pow(sun_cos, 512.0f) * 3.8f;
        sky += sun_col * T_sun_cam * aureole * smoothstep(-0.04f, 0.04f, dir.z);
    }

    // Procedural Ray-Marched 3D FBM Volumetric Clouds (r.VolumetricClouds=1, bit 8 = 256u)
    float3 sun_radiance = sun_col * mix(float3(1.15f, 0.65f, 0.35f), float3(1.0f), smoothstep(0.0f, 0.35f, sun_elev));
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
        float env_energy = clamp(max(max(frame.sky_color.r, max(frame.sky_color.g, frame.sky_color.b)),
                                     max(sun_radiance.r, max(sun_radiance.g, sun_radiance.b))) * 4.0f, 0.0f, 1.0f);
        float3 warm_ground = (float3(0.26f, 0.26f, 0.22f) * env_energy) + sun_radiance * (max(sun_elev, 0.0f) * 0.16f);
        float3 deep_ground = float3(0.11f, 0.13f, 0.12f) * env_energy;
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

static inline half3 MultiBounceAO(half ao, half3 albedo) {
    half3 a =  2.0404h * albedo - 0.3324h;
    half3 b = -4.7951h * albedo + 0.6417h;
    half3 c =  2.7552h * albedo + 0.6903h;
    return max(half3(ao), ((ao * a + b) * ao + c) * ao);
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
    texture2d<float> sky_trans_lut [[texture(1)]],
    texture2d<float> sky_ms_lut [[texture(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint w = out_cube.get_width();
    uint h = out_cube.get_height();
    if (gid.x >= w || gid.y >= h || gid.z >= 6u) return;
    float2 uv = (float2(gid.xy) + 0.5f) / float2(float(w), float(h)) * 2.0f - 1.0f;
    float3 dir = CubemapFaceDir(gid.z, uv);
    float3 rad = min(EvaluatePhysicalSkyRadianceLut(dir, frame, true, false, sky_trans_lut, sky_ms_lut), float3(6.0f));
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

struct GpuRtInstanceMeta {
    float4 albedo_rough;   // rgb = linear albedo, w = roughness
    float4 emissive_flags; // rgb = linear emissive radiance, w = flags
};

// Phase 1: 64-byte Metal 3 bindless per-TLAS-instance geometry & albedo texture descriptor
// (references already-resident mesh vertex/index buffers and GPU textures with zero duplication)
struct GpuRtInstanceGeom {
    device const GpuVertex* vbuf;       // offset 0
    device const uint*      ibuf32;     // offset 8
    device const ushort*    ibuf16;     // offset 16
    texture2d<float>        albedo_tex; // offset 24
    float4                  tint_scale; // offset 32: rgb = linear base_color tint, w = approx instance world scale
    uint4                   geom_info;  // offset 48: x=first_index, y=index_end, z=vertex_count, w=flags (bit0=has_tex, bit1=use_16bit, bit2=is_hw_srgb, bit3=valid_geom)
};

#if __METAL_VERSION__ >= 300
static inline float3 SampleRtHitAlbedoMsl(
    uint instance_id,
    uint primitive_id,
    float2 bary,
    float hit_dist_cm,
    float ray_roughness,
    device const GpuRtInstanceMeta* inst_meta,
    device const GpuRtInstanceGeom* inst_geom,
    uint meta_cnt,
    float3 default_albedo = float3(0.75f))
{
    if (meta_cnt == 0u) return default_albedo;
    uint midx = min(instance_id, meta_cnt - 1u);
    float3 fallback_albedo = inst_meta[midx].albedo_rough.rgb;
    if (!inst_geom) return fallback_albedo;
    GpuRtInstanceGeom g = inst_geom[midx];
    uint flags = g.geom_info.w;
    if ((flags & 1u) == 0u || (flags & 8u) == 0u || g.geom_info.z == 0u) {
        return fallback_albedo;
    }
    uint base_idx = g.geom_info.x + primitive_id * 3u;
    if (base_idx + 2u >= g.geom_info.y) {
        return fallback_albedo;
    }
    uint i0, i1, i2;
    if ((flags & 2u) != 0u) {
        i0 = uint(g.ibuf16[base_idx + 0u]);
        i1 = uint(g.ibuf16[base_idx + 1u]);
        i2 = uint(g.ibuf16[base_idx + 2u]);
    } else {
        i0 = g.ibuf32[base_idx + 0u];
        i1 = g.ibuf32[base_idx + 1u];
        i2 = g.ibuf32[base_idx + 2u];
    }
    uint vcnt = g.geom_info.z;
    if (i0 >= vcnt || i1 >= vcnt || i2 >= vcnt) {
        return fallback_albedo;
    }
    GpuVertex v0 = g.vbuf[i0];
    GpuVertex v1 = g.vbuf[i1];
    GpuVertex v2 = g.vbuf[i2];
    float b0 = clamp(1.0f - bary.x - bary.y, 0.0f, 1.0f);
    float b1 = clamp(bary.x, 0.0f, 1.0f);
    float b2 = clamp(bary.y, 0.0f, 1.0f);
    float2 uv0 = float2(v0.u, v0.v);
    float2 uv1 = float2(v1.u, v1.v);
    float2 uv2 = float2(v2.u, v2.v);
    float2 hit_uv = uv0 * b0 + uv1 * b1 + uv2 * b2;

    // Ray-cone mip LOD from hit-triangle world-space texel density & ray spread
    float2 duv1 = uv1 - uv0;
    float2 duv2 = uv2 - uv0;
    float uv_area = abs(duv1.x * duv2.y - duv1.y * duv2.x);
    float3 dp1 = float3(v1.pos) - float3(v0.pos);
    float3 dp2 = float3(v2.pos) - float3(v0.pos);
    float pos_area = length(cross(dp1, dp2));
    float inst_scale = max(g.tint_scale.w, 1e-3f);
    float lod = clamp(log2(max(hit_dist_cm * 0.01f, 1.0f)) + ray_roughness * 4.0f, 0.0f, 8.0f);
    if (pos_area > 1e-4f && uv_area > 1e-8f) {
        float tex_w = float(max(g.albedo_tex.get_width(), 1u));
        float tex_h = float(max(g.albedo_tex.get_height(), 1u));
        float cone_w = max(hit_dist_cm * (0.0018f + ray_roughness * 0.055f), 0.25f);
        float texel_density = sqrt(max(uv_area * tex_w * tex_h, 1.0f) / max(pos_area * inst_scale * inst_scale, 1.0f));
        lod = clamp(log2(max(cone_w * texel_density, 1.0f)), 0.0f, 8.0f);
    }
    constexpr sampler rt_tex_samp(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    float3 ts = g.albedo_tex.sample(rt_tex_samp, hit_uv, level(lod)).rgb;
    float3 tex_lin = ((flags & 4u) != 0u) ? ts : SRGBToLinear(ts);
    return clamp(tex_lin * g.tint_scale.rgb, float3(0.0f), float3(1.0f));
}

// Phase 1: Bindless per-texel alpha query for exact alpha-cutout foliage RT shadow rays
static inline float SampleRtHitAlphaMsl(
    GpuRtInstanceGeom g,
    uint primitive_id,
    float2 bary,
    float hit_dist_cm)
{
    uint flags = g.geom_info.w;
    if ((flags & 1u) == 0u || (flags & 8u) == 0u || g.geom_info.z == 0u) {
        return 1.0f;
    }
    uint base_idx = g.geom_info.x + primitive_id * 3u;
    if (base_idx + 2u >= g.geom_info.y) {
        return 1.0f;
    }
    uint i0, i1, i2;
    if ((flags & 2u) != 0u) {
        i0 = uint(g.ibuf16[base_idx + 0u]);
        i1 = uint(g.ibuf16[base_idx + 1u]);
        i2 = uint(g.ibuf16[base_idx + 2u]);
    } else {
        i0 = g.ibuf32[base_idx + 0u];
        i1 = g.ibuf32[base_idx + 1u];
        i2 = g.ibuf32[base_idx + 2u];
    }
    uint vcnt = g.geom_info.z;
    if (i0 >= vcnt || i1 >= vcnt || i2 >= vcnt) {
        return 1.0f;
    }
    GpuVertex v0 = g.vbuf[i0];
    GpuVertex v1 = g.vbuf[i1];
    GpuVertex v2 = g.vbuf[i2];
    float b0 = clamp(1.0f - bary.x - bary.y, 0.0f, 1.0f);
    float b1 = clamp(bary.x, 0.0f, 1.0f);
    float b2 = clamp(bary.y, 0.0f, 1.0f);
    float2 hit_uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2;
    float lod = clamp(log2(max(hit_dist_cm * 0.008f, 1.0f)), 0.0f, 4.0f);
    constexpr sampler rt_alpha_samp(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    return g.albedo_tex.sample(rt_alpha_samp, hit_uv, level(lod)).a;
}

static inline float3 TraceSharpSpecularReflectionMsl(
    float3 P,
    float3 N,
    float3 R,
    float rough,
    constant GpuFrameConstants& frame,
    raytracing::instance_acceleration_structure tlas,
    device const GpuRtInstanceMeta* inst_meta,
    device const GpuRtInstanceGeom* inst_geom,
    uint meta_cnt,
    texture2d<float> hdr_tex,
    depth2d<float> depth_tex,
    depth2d_array<float> shadow_arr,
    texturecube<float> sky_ibl_cubemap,
    sampler linear_samp,
    bool exact_shadow_ray,
    uint max_refl_bounces = 1u)
{
    constexpr sampler ibl_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    float3 L = normalize(frame.sun_dir.xyz);
    float sun_elev = clamp(L.z, 0.0f, 1.0f);
    float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
    float sky_i = max(frame.sun_color.w, 0.0f);
    float sky_norm = sky_i * (1.0f / 1.8f);
    float sky_s = sky_i * 0.38f;
    float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
    float3 env_ground = (sun_trans * (0.66f * sun_elev) + frame.sky_color.rgb * 0.10f) * float3(1.14f, 0.99f, 0.68f);
    float3 ibl_sky = min(sky_ibl_cubemap.sample(ibl_samp, R, level(clamp(rough * 5.0f, 0.0f, 4.0f))).rgb, float3(2.4f));
    float3 env_refl = mix(env_ground * 0.45f, ibl_sky, smoothstep(-0.18f, 0.22f, R.z)) * sky_norm;

    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);
    isect.accept_any_intersection(false);

    raytracing::ray rray;
    rray.origin = P + N * 4.0f;
    rray.direction = R;
    rray.min_distance = 3.0f;
    rray.max_distance = 8000.0f;
    // Mask 0x0Du sees opaque (0x01) + non-shadow opaque (0x04) + emissive lamp bulbs (0x08), skipping masked foliage quads (0x02)!
    auto rhit = isect.intersect(rray, tlas, 0x0Du);
    if (rhit.type != raytracing::intersection_type::triangle) {
        return env_refl;
    }

    float3 hit_albedo = SampleRtHitAlbedoMsl(
        rhit.instance_id, rhit.primitive_id, rhit.triangle_barycentric_coord,
        rhit.distance, rough, inst_meta, inst_geom, meta_cnt, float3(0.75f));
    float hit_rough = 0.5f;
    float3 hit_emissive = float3(0.0f);
    if (meta_cnt > 0u) {
        uint midx = min(rhit.instance_id, meta_cnt - 1u);
        hit_rough = clamp(inst_meta[midx].albedo_rough.a, 0.05f, 0.98f);
        hit_emissive = inst_meta[midx].emissive_flags.rgb;
    }
    float3 hp = rray.origin + rray.direction * rhit.distance;
    float4 hclip = frame.view_proj * float4(hp, 1.0f);
    float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
    float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
    float3 refl_col = float3(0.0f);
    bool used_screen = false;
    if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
        float scene_d = depth_tex.sample(kDepthNearestSamp, huv);
        if (abs(hit_ndc_z - scene_d) < 0.012f) {
            refl_col = min(hdr_tex.sample(linear_samp, huv).rgb + hit_emissive * 0.85f, float3(4.0f));
            used_screen = true;
        }
    }
    if (!used_screen) {
        float hit_sun_vis = 1.0f;
        if (exact_shadow_ray) {
            // Exact any-hit shadow ray for clear viewing glass & mirrors (off-screen hits behind camera fall outside CSM C0/C1)
            raytracing::ray hsray;
            hsray.origin = hp - rray.direction * 4.0f + L * 4.0f;
            hsray.direction = L;
            hsray.min_distance = 4.0f;
            hsray.max_distance = 8000.0f;
            isect.accept_any_intersection(true);
            if (isect.intersect(hsray, tlas, 0xFFu).type == raytracing::intersection_type::triangle) hit_sun_vis = 0.0f;
        } else {
            float3 shadow_p = hp - rray.direction * 18.0f + L * 24.0f;
            hit_sun_vis = SampleCascadeShadow1Tap(shadow_arr, frame, shadow_p, length(hp - frame.camera_pos.xyz));
        }
        float3 hit_lit = hit_albedo * (sun_trans * (frame.sun_dir.w * (0.22f * hit_sun_vis + 0.035f * sun_elev))
                                       + sky_atmo * (sky_s * ((hit_sun_vis > 0.5f) ? 0.95f : 1.25f))) + hit_emissive * 1.15f;
        refl_col = min(hit_lit, float3(3.5f));
    }

    // Optional 2nd specular bounce strictly gated by max_refl_bounces >= 2 on glossy hit surfaces (Issue #123 parity)
    if (max_refl_bounces >= 2u && hit_rough < 0.45f) {
        float3 hit_N = normalize(-rray.direction + float3(0.0f, 0.0f, 0.35f));
        float3 R2 = reflect(rray.direction, hit_N);
        raytracing::ray rray2;
        rray2.origin = hp + hit_N * 5.0f;
        rray2.direction = R2;
        rray2.min_distance = 4.0f;
        rray2.max_distance = 6000.0f;
        isect.accept_any_intersection(false);
        auto rhit2 = isect.intersect(rray2, tlas, 0x0Du);
        float3 bounce2 = float3(0.0f);
        if (rhit2.type == raytracing::intersection_type::triangle) {
            float3 a2 = SampleRtHitAlbedoMsl(
                rhit2.instance_id, rhit2.primitive_id, rhit2.triangle_barycentric_coord,
                rhit.distance + rhit2.distance, hit_rough, inst_meta, inst_geom, meta_cnt, float3(0.75f));
            float3 e2 = float3(0.0f);
            if (meta_cnt > 0u) {
                uint midx2 = min(rhit2.instance_id, meta_cnt - 1u);
                e2 = inst_meta[midx2].emissive_flags.rgb;
            }
            float3 hp2 = rray2.origin + rray2.direction * rhit2.distance;
            float4 hc2 = frame.view_proj * float4(hp2, 1.0f);
            float2 huv2 = hc2.xy / max(abs(hc2.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
            if (hc2.w > 0.1f && huv2.x > 0.01f && huv2.x < 0.99f && huv2.y > 0.01f && huv2.y < 0.99f) {
                bounce2 = min(hdr_tex.sample(linear_samp, huv2).rgb + e2 * 0.85f, float3(4.0f));
            } else {
                bounce2 = a2 * (sky_atmo * (sky_s * 0.45f) + sun_trans * (frame.sun_dir.w * 0.08f)) + e2;
            }
        } else {
            bounce2 = min(sky_ibl_cubemap.sample(ibl_samp, R2, level(clamp(hit_rough * 5.0f, 0.0f, 4.0f))).rgb, float3(2.4f)) * (0.75f * sky_norm);
        }
        float b2_w = (1.0f - hit_rough / 0.45f) * 0.45f;
        refl_col = mix(refl_col, hit_albedo * bounce2 + hit_emissive, b2_w);
    }
    return refl_col;
}

// Phase 2: Hardware RT Water & Glass Refraction Ray with Phase 1 Bindless Per-Texel Hit Shading
static inline bool TraceRefractedRayMsl(
    float3 P,
    float3 N,
    float3 T_ray,
    float rough,
    constant GpuFrameConstants& frame,
    raytracing::instance_acceleration_structure tlas,
    device const GpuRtInstanceMeta* inst_meta,
    device const GpuRtInstanceGeom* inst_geom,
    uint meta_cnt,
    texture2d<float> scene_color_tex,
    depth2d<float> scene_depth_tex,
    depth2d_array<float> shadow_arr,
    sampler linear_samp,
    thread float3& out_radiance,
    thread float& out_depth_m,
    thread float3& out_hit_wp)
{
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);
    isect.accept_any_intersection(false);

    raytracing::ray rray;
    rray.origin = P - N * 0.5f + T_ray * 0.5f;
    rray.direction = T_ray;
    rray.min_distance = 0.25f;
    rray.max_distance = 8000.0f;
    // Mask 0x0Du hits opaque + emissive geometry (skips masked foliage quads & translucent water slabs)
    auto rhit = isect.intersect(rray, tlas, 0x0Du);
    if (rhit.type != raytracing::intersection_type::triangle) {
        return false;
    }

    out_depth_m = clamp(rhit.distance * 0.01f, 0.005f, 20.0f);
    out_hit_wp = rray.origin + T_ray * rhit.distance;

    float3 hit_albedo = SampleRtHitAlbedoMsl(
        rhit.instance_id, rhit.primitive_id, rhit.triangle_barycentric_coord,
        rhit.distance, rough, inst_meta, inst_geom, meta_cnt, float3(0.75f));
    float3 hit_emissive = float3(0.0f);
    if (meta_cnt > 0u) {
        uint midx = min(rhit.instance_id, meta_cnt - 1u);
        hit_emissive = inst_meta[midx].emissive_flags.rgb;
    }

    // Prefer exact screen-space HDR radiance when the refracted hit is visible in scene_color_tex
    if (scene_color_tex.get_width() > 1u) {
        float4 hclip = frame.view_proj * float4(out_hit_wp, 1.0f);
        float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
        float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
        if (hclip.w > 0.1f && huv.x > 0.005f && huv.x < 0.995f && huv.y > 0.005f && huv.y < 0.995f) {
            float scene_d = scene_depth_tex.sample(kDepthNearestSamp, huv);
            if (abs(hit_ndc_z - scene_d) < 0.015f) {
                // scene_color_tex already includes the underwater surface's emissive radiance
                out_radiance = min(scene_color_tex.sample(linear_samp, huv).rgb, float3(8.0f));
                return true;
            }
        }
    }

    // Off-screen or refracted-occluded hit: full bindless per-texel direct sun + sky shading
    float3 L = normalize(frame.sun_dir.xyz);
    float sun_elev = clamp(L.z, 0.0f, 1.0f);
    float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
    float sky_i = max(frame.sun_color.w, 0.0f);
    float sky_norm = sky_i * (1.0f / 1.8f);
    float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
    float hit_sun_vis = SampleCascadeShadow1Tap(shadow_arr, frame, out_hit_wp - T_ray * 8.0f + L * 12.0f,
                                                length(out_hit_wp - frame.camera_pos.xyz));
    float ndl_approx = clamp(max(dot(-T_ray, L), sun_elev), 0.15f, 1.0f);
    float3 hit_lit = hit_albedo * (sun_trans * (frame.sun_dir.w * (1.24f / 3.14159265f) * ndl_approx * hit_sun_vis)
                                   + sky_atmo * (0.28f * sky_norm)) + hit_emissive;
    out_radiance = min(max(hit_lit, float3(0.0f)), float3(8.0f));
    return true;
}
#endif

fragment PbrMRTOut sky_atmosphere_fs(FullscreenVSOut in [[stage_in]],
                                     constant GpuFrameConstants& frame [[buffer(0)]],
                                     texture2d<float> sky_trans_lut [[texture(0)]],
                                     texture2d<float> sky_ms_lut [[texture(1)]]) {
    float4 far_p = frame.inv_view_proj * float4(in.ndc, 1.0f, 1.0f);
    float3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5f);
    float3 dir = normalize(world_far - frame.camera_pos.xyz);

    float3 sky = EvaluatePhysicalSkyRadianceLut(dir, frame, true, true, sky_trans_lut, sky_ms_lut);
    float sky_exp_adj = exp2(-clamp(frame.sky_color.w, -2.0f, 2.0f) * 0.35f);
    PbrMRTOut o;
    o.hdr_color = float4(max(sky * sky_exp_adj, float3(0.0f)), 1.0f);
    o.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
    o.rt_recv = float2(0.0f, 0.0f);
    o.sun_direct = float4(0.0f);
    return o;
}

vertex PbrVSOut pbr_vs(device const GpuVertex* verts [[buffer(0)]],
                       constant GpuFrameConstants& frame [[buffer(1)]],
                       constant GpuDrawUniforms& draw [[buffer(2)]],
                       uint vid [[vertex_id]]) {
    GpuVertex v = verts[vid];
    float3 local_pos = float3(v.pos);
    float4 wp = draw.model * float4(local_pos, 1.0f);
    float3x3 nmat = ComputeNormalMatrix(draw.model);
    float3 ln = normalize(UnpackNormal(v.normal));
    float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
    float4 clip = ProjectModelVertexCurrCameraRelative(draw.model, local_pos, frame);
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
    (void)draw;
    GpuVertex v = verts[vid];
    float3 local_pos = float3(v.pos);
    float4x4 m = instance_models[iid];
    float4 wp = m * float4(local_pos, 1.0f);
    float3x3 nmat = ComputeNormalMatrix(m);
    float3 ln = normalize(UnpackNormal(v.normal));
    float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
    float4 clip = ProjectModelVertexCurrCameraRelative(m, local_pos, frame);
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

struct OpaquePbrLitOut {
    float3 color;
    float  amb_ratio;
    float3 sky_irrad;
    float  sky_diff_scale;
    float2 rt_recv_packed;
    float3 sun_direct;
};

// 6-Octave Golden-Angle Trochoidal Water Wave Normal Perturbation + Dual-Octave Caustic Filaments
static inline float3 PerturbTrochoidalWaterNormalMsl(float3 base_n, float2 wp2, float t) {
    // 6 non-axis-aligned wave directions (golden-angle spaced) eliminate grid tiling & deliver crisp studio ocean ripples
    const float2 dirs[6] = {
        float2( 0.88f,  0.47f), float2(-0.42f,  0.91f), float2( 0.96f, -0.28f),
        float2(-0.83f, -0.56f), float2( 0.24f, -0.97f), float2(-0.67f,  0.74f)
    };
    const float freqs[6]  = {0.026f, 0.054f, 0.112f, 0.215f, 0.390f, 0.680f};
    const float speeds[6] = {1.55f,  2.25f,  3.10f,  4.20f,  5.60f,  7.40f};
    const float amps[6]   = {0.028f, 0.022f, 0.015f, 0.010f, 0.006f, 0.004f};
    float2 grad = float2(0.0f);
    for (int i = 0; i < 6; ++i) {
        float ph = dot(wp2, dirs[i]) * freqs[i] - t * speeds[i];
        float s = sin(ph);
        float c = cos(ph);
        // Trochoidal sharpening: steeper crests, broader troughs
        float sharp = c * (1.0f + 0.35f * s);
        grad += dirs[i] * (sharp * amps[i]);
    }
    return normalize(base_n + float3(grad.x, grad.y, 0.0f));
}

static inline float EvaluateWaterCausticsMsl(float2 wp2, float t) {
    float2 p1 = wp2 * 0.042f + float2(t * 0.55f, -t * 0.41f);
    float2 p2 = float2(wp2.x * 0.058f - wp2.y * 0.036f, wp2.x * 0.036f + wp2.y * 0.058f) + float2(-t * 0.48f, t * 0.62f);
    float c1 = sin(p1.x + sin(p1.y * 1.3f + t * 0.7f)) * cos(p1.y + cos(p1.x * 1.1f - t * 0.6f));
    float c2 = sin(p2.x - cos(p2.y * 1.2f - t * 0.8f)) * cos(p2.y + sin(p2.x * 1.4f + t * 0.5f));
    float ridge = 1.0f - abs(c1 + c2) * 0.65f;
    return pow(clamp(ridge, 0.0f, 1.0f), 5.0f);
}

// Shared direct + Kulla-Conty GGX multi-scattering + Split-Sum IBL + Surface-Cache GI + aerial perspective
// lighting core used by BOTH Metal graphics PBR (direct/indirect) and Metal Visibility Buffer resolve (Issue #121).
static inline OpaquePbrLitOut EvaluateOpaquePbrLighting(
    float3 world_pos,
    float3 N,
    float3 V,
    float dist_cm,
    float2 frag_xy,
    float3 albedo,
    float rough,
    float metallic,
    float mat_ao,
    float wet,
    float emissive_strength,
    float emissive_packed_bits,
    bool is_water,
    bool is_hair,
    bool is_foliage,
    float3 T_hair,
    constant GpuFrameConstants& frame,
    device const GpuClusteredLight* clustered_lights,
    device const uint2* cluster_grid,
    device const uint* cluster_indices,
    uint4 cluster_info,
    device const uint* vsm_page_table,
    constant VsmGpuUniforms& vsm_u,
    constant PointShadowGpuUniforms& point_shadow_u,
    constant SurfaceCacheGpuUniforms& surface_cache_u,
    depth2d_array<float> shadow_arr,
    depth2d_array<float> local_shadow_arr,
    depth2d<float> vsm_atlas_tex,
    texturecube<float> sky_ibl_cubemap,
    texture2d<float> brdf_lut,
    depthcube_array<float> point_shadow_arr,
    texture3d<float> probe_sh0_tex,
    texture3d<float> probe_sh1_tex,
    texture3d<float> probe_sh2_tex,
    texture3d<float> probe_sh3_tex,
    texture3d<float> sky_aerial_lut)
{
    float ndv = max(dot(N, V), 0.001f);
    half3 albedo_h = half3(albedo);
    half rough_h = half(rough);
    half metallic_h = half(metallic);
    half3 F0_h = mix(half3(0.04h), albedo_h, metallic_h);
    float3 F0 = float3(F0_h);

    // Single clamped BRDF LUT fetch reused by Kulla-Conty GGX & Split-Sum IBL (Issue #65)
    constexpr sampler brdf_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    half2 brdf = half2(brdf_lut.sample(brdf_samp, float2(clamp(ndv, 0.01f, 0.99f), clamp(rough, 0.02f, 0.99f))).rg);

    // Directional Sun Light + VSM / 3-Cascade PCF soft shadows
    float3 L = normalize(frame.sun_dir.xyz);
    float3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0f);
    float ndh = max(dot(N, H), 0.0f);
    float vdh = max(dot(V, H), 0.0f);
    half f_vdh = clamp(1.0h - half(vdh), 0.0h, 1.0h);
    half f_vdh2 = f_vdh * f_vdh;
    half3 F_h = F0_h + (1.0h - F0_h) * (f_vdh2 * f_vdh2 * f_vdh);
    float D = D_GGX(ndh, rough);
    float G = G_Smith(ndv, ndl, rough);
    half3 spec_h = half3(min((D * G) / max(4.0f * ndv * ndl, 0.001f), 4000.0f)) * F_h;
    // Kulla-Conty Multi-Scattering GGX energy compensation (prevents dark rough metals)
    half Ess = clamp(brdf.x + brdf.y, 0.05h, 1.0h);
    half Ems = max(1.0h - Ess, 0.0h);
    half3 Favg = F0_h + (1.0h - F0_h) * (1.0h / 21.0h);
    half3 FmsEms = (Ems * Favg) / max(half3(1.0h) - Favg * Ems, half3(0.05h));
    spec_h *= (1.0h + FmsEms);
    half3 kD_h = (1.0h - F_h) * (1.0h - metallic_h);
    // Optional energy-conserving Clear-Coat BRDF lobe driven by wet / clearcoat parameter
    half3 coat_spec_h = half3(0.0h);
    half coat_trans_h = 1.0h;
    if (!is_water && !is_hair && wet > 0.02f) {
        float coat_rough = clamp(mix(0.22f, 0.05f, wet), 0.04f, 0.35f);
        half F_coat = (0.04h + 0.96h * (f_vdh2 * f_vdh2 * f_vdh)) * half(wet);
        float D_coat = D_GGX(ndh, coat_rough);
        float G_coat = G_Smith(ndv, ndl, coat_rough);
        coat_spec_h = half3((D_coat * G_coat * float(F_coat)) / max(4.0f * ndv * ndl, 0.001f));
        coat_trans_h = 1.0h - F_coat;
    }
    float sun_elev = clamp(L.z, 0.0f, 1.0f);
    float3 rayleigh_sun = exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
    float3 sun_trans = frame.sun_color.rgb * rayleigh_sun;
    float3 radiance = sun_trans * (frame.sun_dir.w * 1.24f);
    const bool defer_rt_sun = ((cluster_info.w & 4u) != 0u) && (frame.shadow_params.x > 0.5f) && (dist_cm < 17500.0f);
    const bool defer_restir_di = ((cluster_info.w & 8u) != 0u);
    float shadow = 1.0f;
    bool vsm_hit = false;
    if (!defer_rt_sun && (ndl > 0.0001f || is_hair || is_foliage)) {
        if (vsm_u.params.x != 0u && frame.shadow_params.x > 0.5f) {
            shadow = SampleVirtualShadowMap(vsm_atlas_tex, vsm_page_table, vsm_u, world_pos, ndl, frag_xy, vsm_hit, N, dist_cm);
        }
        if (!vsm_hit) {
            uint min_csm = ((vsm_u.params.w & 1u) != 0u) ? 2u : 0u;
            shadow = SampleCascadeShadowPCF(shadow_arr, frame, world_pos, N, dist_cm, ndl, frag_xy, min_csm);
        }
    }
    float3 direct_col = float3(0.0f);
    float3 sun_direct_unshadowed = float3(0.0f);
    if (is_hair) {
        // Marschner + Dual-Scattering Physical Hair/Fur Strand BSDF (keratin IOR=1.55, F0=0.046, R/TT/TRT cuticle lobes)
        float sin_th_l = clamp(dot(T_hair, L), -0.999f, 0.999f);
        float sin_th_v = clamp(dot(T_hair, V), -0.999f, 0.999f);
        float cos_th_l = sqrt(max(1.0f - sin_th_l * sin_th_l, 1e-4f));
        float th_l = asin(sin_th_l);
        float th_v = asin(sin_th_v);
        float th_h = 0.5f * (th_l + th_v);
        float th_d = 0.5f * (th_l - th_v);
        float cos_th_d = max(cos(th_d), 0.05f);

        // Azimuthal projection perpendicular to strand tangent
        float3 L_perp = L - T_hair * sin_th_l;
        float3 V_perp = V - T_hair * sin_th_v;
        float cos_phi = clamp(dot(L_perp, V_perp) * rsqrt(max(dot(L_perp, L_perp) * dot(V_perp, V_perp), 1e-6f)), -1.0f, 1.0f);
        float half_cos_phi = sqrt(max(0.5f + 0.5f * cos_phi, 0.0f));

        // Cuticle scale tilt alpha (~3.5 deg): shifts R (+alpha), TT (-alpha/2), TRT (-1.5*alpha)
        constexpr float kAlphaR = 0.061f;
        float beta_r = clamp(mix(0.14f, 0.42f, rough), 0.10f, 0.50f);
        float beta_tt = beta_r * 0.55f;
        float beta_trt = beta_r * 1.95f;
        float inv_2br2 = 0.5f / (beta_r * beta_r);
        float inv_2btt2 = 0.5f / (beta_tt * beta_tt);
        float inv_2btrt2 = 0.5f / (beta_trt * beta_trt);

        float M_R   = exp(-((th_h - kAlphaR) * (th_h - kAlphaR)) * inv_2br2);
        float M_TT  = exp(-((th_h + 0.5f * kAlphaR) * (th_h + 0.5f * kAlphaR)) * inv_2btt2);
        float M_TRT = exp(-((th_h + 1.5f * kAlphaR) * (th_h + 1.5f * kAlphaR)) * inv_2btrt2);

        // Physical keratin Fresnel (IOR 1.55 -> F0 = 0.046) & Beer-Lambert melanin absorption
        float F_hair = 0.046f + 0.954f * pow(1.0f - clamp(cos_th_d * half_cos_phi, 0.0f, 1.0f), 5.0f);
        float3 A_tt = pow(max(albedo, float3(0.01f)), float3(0.55f));
        float3 A_trt = max(albedo, float3(0.01f));

        float3 lobe_R   = float3(M_R * F_hair * (0.45f + 0.85f * half_cos_phi) * 1.65f);
        float  N_TT     = pow(max(0.5f - 0.5f * cos_phi, 0.0f), 3.0f);
        float3 lobe_TT  = A_tt * (M_TT * N_TT * (1.0f - F_hair) * 1.20f);
        float  N_TRT    = 0.35f + 0.65f * pow(max(cos_phi, 0.0f), 4.0f);
        float3 lobe_TRT = A_trt * (M_TRT * N_TRT * (1.0f - F_hair) * 0.95f);
        // Dual-scattering multi-bounce fiber volume diffuse
        float3 hair_diff = albedo * ((cos_th_l * 0.62f + 0.22f) / 3.14159265f);
        float3 hair_sun_total = (hair_diff + lobe_R + lobe_TRT + lobe_TT) * radiance;
        direct_col = hair_sun_total * 0.08f;
        sun_direct_unshadowed = hair_sun_total * 0.92f;
    } else {
        half3 sun_brdf = (kD_h * albedo_h * half(1.0f / 3.14159265f) + spec_h) * coat_trans_h + coat_spec_h;
        sun_direct_unshadowed = float3(sun_brdf) * radiance * ndl;
    }
    if (is_foliage) {
        float back_ndl = clamp(dot(-N, L), 0.0f, 1.0f);
        float view_sss = pow(clamp(dot(V, -L + N * 0.35f), 0.0f, 1.0f), 3.0f);
        sun_direct_unshadowed += albedo * float3(1.08f, 1.04f, 0.72f) * radiance * (back_ndl * 0.08f + view_sss * 0.14f);
    }
    if (!defer_rt_sun) {
        direct_col += sun_direct_unshadowed * shadow;
        sun_direct_unshadowed = float3(0.0f);
    }

    // Point Lights (inverse-square UE5 falloff + optional 512x512x6 omnidirectional shadow cubemaps; skipped when ReSTIR DI handles local lights)
    uint pl_cnt = (!defer_restir_di && cluster_info.x == 0u) ? min(uint(frame.post_params.w), 16u) : 0u;
    uint pt_shadow_cnt = min(uint(point_shadow_u.near_far_cnt.z), 4u);
    for (uint i = 0; i < pl_cnt; ++i) {
        float3 to_l = frame.point_lights[i].pos_radius.xyz - world_pos;
        float dist = length(to_l);
        float radius = max(frame.point_lights[i].pos_radius.w, 1.0f);
        if (dist < radius) {
            float3 pl = to_l / max(dist, 1e-4f);
            float p_ndl = max(dot(N, pl), 0.0f);
            if (p_ndl > 0.0f) {
                float ratio = dist / radius;
                float r2 = ratio * ratio;
                float win = clamp(1.0f - r2 * r2, 0.0f, 1.0f);
                float dist_m = dist * 0.01f;
                float att = (win * win) / (dist_m * dist_m + 0.35f * 0.35f);
                float p_vis = 1.0f;
                if (pt_shadow_cnt > 0u) {
                    int4 sv = point_shadow_u.light_to_slot[i >> 2u];
                    int pslot = (i & 3u) == 0u ? sv.x : ((i & 3u) == 1u ? sv.y : ((i & 3u) == 2u ? sv.z : sv.w));
                    if (pslot >= 0 && uint(pslot) < pt_shadow_cnt) {
                        p_vis = SamplePointShadowPCF(point_shadow_arr, point_shadow_u, uint(pslot),
                                                     world_pos, frame.point_lights[i].pos_radius.xyz, radius);
                    }
                }
                float3 p_rad = frame.point_lights[i].color_inten.rgb * (frame.point_lights[i].color_inten.w * 0.0005f * att);
                float3 pH = normalize(V + pl);
                float p_ndh = max(dot(N, pH), 0.0f);
                float p_vdh = max(dot(V, pH), 0.0f);
                float3 pF = F0 + (1.0f - F0) * pow(1.0f - p_vdh, 5.0f);
                float pD = D_GGX(p_ndh, rough);
                float pG = G_Smith(ndv, p_ndl, rough);
                float3 pSpec = min((pD * pG * pF) / max(4.0f * ndv * p_ndl, 0.001f), float3(1.4f));
                float3 pKd = (1.0f - pF) * (1.0f - metallic);
                direct_col += (pKd * albedo / 3.14159265f + pSpec) * p_rad * p_ndl * p_vis;
            }
        }
    }

    // Spot Lights (with optional 512x512x4 PCF local shadow maps; skipped when ReSTIR DI active)
    uint sl_cnt = (!defer_restir_di) ? min(uint(frame.cascade_splits.w), 8u) : 0u;
    uint local_shadow_cnt = min(uint(frame.pp_fade_sss.w), 4u);
    for (uint i = 0; i < sl_cnt; ++i) {
        float3 to_l = frame.spot_lights[i].pos_radius.xyz - world_pos;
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
                    s_vis = SampleLocalSpotShadowPCF(local_shadow_arr, frame, uint(shadow_slot), world_pos, s_ndl);
                }
                direct_col += (albedo / 3.14159265f) * frame.spot_lights[i].color_inten.rgb * (frame.spot_lights[i].color_inten.w * 0.0008f * att) * s_ndl * s_vis;
            }
        }
    }

    // Rect Area Lights (Analytical Horizon-Clipped Linearly Transformed Cosines — LTC; skipped when ReSTIR DI active)
    uint rl_cnt = (!defer_restir_di) ? min(uint(frame.fog_color.w), 4u) : 0u;
    for (uint i = 0; i < rl_cnt; ++i) {
        direct_col += EvaluateRectLightLTC(world_pos, N, V, rough, albedo, F0, metallic, frame.rect_lights[i]);
    }

    // 3D Clustered Forward+ Dynamic Lights (up to 1,024 lights via 16x9x24 cluster grid; skipped when ReSTIR DI active)
    if (!defer_restir_di && cluster_info.x > 0u) {
        uint cx = min(15u, uint(frag_xy.x / max(float(cluster_info.y) / 16.0f, 1.0f)));
        uint cy = min(8u,  uint(frag_xy.y / max(float(cluster_info.z) / 9.0f,  1.0f)));
        float z_norm = clamp(log2(max(dist_cm * 0.01f, 0.5f) / 0.5f) / log2(500.0f / 0.5f), 0.0f, 0.999f);
        uint cz = min(23u, uint(z_norm * 24.0f));
        uint cidx = (cz * 9u + cy) * 16u + cx;
        uint2 span = cluster_grid[cidx];
        uint lcnt = min(span.y, 32u);
        for (uint ci = 0u; ci < lcnt; ++ci) {
            uint li = cluster_indices[span.x + ci];
            if (li >= cluster_info.x) continue;
            GpuClusteredLight cl = clustered_lights[li];
            float3 to_l = cl.pos_radius.xyz - world_pos;
            float dist = length(to_l);
            float radius = max(cl.pos_radius.w, 1.0f);
            if (dist < radius) {
                float3 ldir = to_l / max(dist, 1e-4f);
                float lndl = max(dot(N, ldir), 0.0f);
                if (lndl > 0.0f) {
                    if (cl.type_cos_inner.x < 0.5f) {
                        float ratio = dist / radius;
                        float r2 = ratio * ratio;
                        float win = clamp(1.0f - r2 * r2, 0.0f, 1.0f);
                        float dist_m = dist * 0.01f;
                        float att = (win * win) / (dist_m * dist_m + 0.35f * 0.35f);
                        float pvis = 1.0f;
                        for (uint ps = 0u; ps < pt_shadow_cnt; ++ps) {
                            float3 dpos = point_shadow_u.pos_radius[ps].xyz - cl.pos_radius.xyz;
                            if (dot(dpos, dpos) < 1.0f) {
                                pvis = SamplePointShadowPCF(point_shadow_arr, point_shadow_u, ps,
                                                            world_pos, cl.pos_radius.xyz, radius);
                                break;
                            }
                        }
                        float3 p_rad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005f * att);
                        float3 pH = normalize(V + ldir);
                        float p_ndh = max(dot(N, pH), 0.0f);
                        float p_vdh = max(dot(V, pH), 0.0f);
                        float3 pF = F0 + (1.0f - F0) * pow(1.0f - p_vdh, 5.0f);
                        float pD = D_GGX(p_ndh, rough);
                        float pG = G_Smith(ndv, lndl, rough);
                        float3 pSpec = min((pD * pG * pF) / max(4.0f * ndv * lndl, 0.001f), float3(1.4f));
                        float3 pKd = (1.0f - pF) * (1.0f - metallic);
                        direct_col += (pKd * albedo / 3.14159265f + pSpec) * p_rad * lndl * pvis;
                    } else {
                        float ct = dot(-ldir, normalize(cl.dir_cos_outer.xyz));
                        float cone = clamp((ct - cl.dir_cos_outer.w) / max(cl.type_cos_inner.y - cl.dir_cos_outer.w, 1e-3f), 0.0f, 1.0f);
                        if (cone > 0.0f) {
                            float att = clamp(1.0f - dist / radius, 0.0f, 1.0f);
                            att = att * att * cone * cone;
                            direct_col += (albedo / 3.14159265f) * cl.color_inten.rgb * (cl.color_inten.w * 0.0008f * att) * lndl;
                        }
                    }
                }
            }
        }
    }

    // PostProcess Volume SSS
    float sss_str = clamp(frame.pp_fade_sss.y, 0.0f, 1.0f);
    if (sss_str > 0.001f) {
        float back_lit = pow(clamp(dot(V, -L + N * 0.35f), 0.0f, 1.0f), 3.0f);
        direct_col += albedo * frame.sun_color.rgb * (back_lit * 0.45f) * sss_str;
    }

    // Packed emissive radiance (emissive_strength > 0, emissive_packed_bits = 0x3FRRGGBB)
    if (emissive_strength > 0.01f) {
        uint em_pk = as_type<uint>(emissive_packed_bits);
        if ((em_pk >> 24u) == 0x3Fu) {
            float3 em_col = float3(float((em_pk >> 16u) & 0xFFu),
                                   float((em_pk >> 8u) & 0xFFu),
                                   float(em_pk & 0xFFu)) * (1.0f / 255.0f);
            direct_col += em_col * emissive_strength;
        } else {
            direct_col += albedo * emissive_strength;
        }
    }

    // Photometric warm daylight hemisphere Sky IBL + sunlit ground/wall bounce + 3D Surface-Cache GI
    constexpr sampler ibl_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    float sc_sky_vis = 1.0f;
    float3 sc_bounce = float3(0.0f);
    if (surface_cache_u.bounds_min.w > 0.5f) {
        float3 sc_ext = max(surface_cache_u.bounds_max.xyz - surface_cache_u.bounds_min.xyz, float3(1.0f));
        float3 sc_sample_wp = world_pos + N * clamp(length(sc_ext) * 0.015f, 35.0f, 180.0f);
        float3 sc_uvw = (sc_sample_wp - surface_cache_u.bounds_min.xyz) / sc_ext;
        if (all(sc_uvw >= float3(0.0f)) && all(sc_uvw <= float3(1.0f))) {
            float3 cuv = clamp(sc_uvw, float3(0.01f), float3(0.99f));
            half4 sh0 = half4(probe_sh0_tex.sample(brdf_samp, cuv));
            half4 sh1 = half4(probe_sh1_tex.sample(brdf_samp, cuv));
            half4 sh2 = half4(probe_sh2_tex.sample(brdf_samp, cuv));
            half4 sh3 = half4(probe_sh3_tex.sample(brdf_samp, cuv));
            sc_sky_vis = clamp(float(sh0.a), 0.0f, 1.0f);
            sc_bounce = float3(max(sh0.rgb + sh1.rgb * half(N.x) + sh2.rgb * half(N.y) + sh3.rgb * half(N.z), half3(0.0h)));
        }
    }
    const bool rt_active = ((cluster_info.w & 1u) != 0u);
    float sky_i = max(frame.sun_color.w, 0.0f);
    float sky_norm = sky_i * (1.0f / 1.8f);
    float sky_diff_scale = (rt_active ? 0.26666667f : 0.27666667f) * sky_norm;
    float sky_spec_scale = 0.65866667f * sky_norm;
    float sky_occ_floor = rt_active ? 0.78f : 0.28f;
    float sky_occ = mix(1.0f, mix(sky_occ_floor, 1.0f, sc_sky_vis), clamp(surface_cache_u.bounds_max.w, 0.0f, 1.0f) * step(0.5f, surface_cache_u.bounds_min.w));
    float sun_bounce_i = clamp(frame.sun_dir.w * 0.15f, 0.22f, 2.5f);
    float hemi = N.z * 0.5f + 0.5f;
    float3 sky_atmo_tint = mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
    float3 sky_zenith = mix(frame.sky_color.rgb * sky_atmo_tint, sun_trans, mix(0.46f, 0.30f, sun_elev)) * mix(0.38f, 0.85f, sun_elev);
    float3 env_ground = (sun_trans * (0.66f * sun_elev) + frame.sky_color.rgb * 0.10f) * float3(1.14f, 0.99f, 0.68f);
    float3 ground_bounce = (sun_trans * (0.66f * sun_elev * sun_bounce_i) + frame.sky_color.rgb * 0.08f) * float3(1.16f, 0.99f, 0.64f);
    float3 sky_irrad = mix(ground_bounce, sky_zenith, hemi);
    float bounce_w = clamp(dot(N, normalize(float3(-L.x, -L.y, 0.30f))), 0.0f, 1.0f) * sun_elev;
    sky_irrad += sun_trans * float3(1.10f, 1.00f, 0.74f) * (bounce_w * (rt_active ? 0.26f : 0.22f) * sun_bounce_i);

    float3 R_env = reflect(-V, N);
    float3 ibl_cubemap = min(sky_ibl_cubemap.sample(ibl_cube_samp, R_env, level(rough * 4.0f)).rgb, float3(1.25f));
    float3 env_ground_neutral = mix(env_ground * 0.48f, sky_irrad * 0.62f, 0.55f);
    float3 prefiltered_env = mix(env_ground_neutral, ibl_cubemap, smoothstep(-0.20f, 0.25f, R_env.z));
    prefiltered_env = mix(prefiltered_env, sky_irrad * 0.58f, rough * rough * 0.45f);
    if (frame.reflection_probe.w > 0.001f) {
        prefiltered_env = mix(prefiltered_env, frame.reflection_probe.rgb * frame.pp_fade_color.w, clamp(frame.reflection_probe.w, 0.0f, 1.0f));
    }
    half3 F_ibl = FresnelSchlickRoughness(half(ndv), F0_h, rough_h);
    half graze_occ = mix(0.18h, 1.0h, half(ndv));
    half3 F90_ibl = mix(half3(saturate(50.0h * F0_h.g) * graze_occ), F0_h, metallic_h);
    half3 env_brdf = F0_h * brdf.x + F90_ibl * brdf.y;
    half3 kD_ibl = (1.0h - F_ibl) * (1.0h - metallic_h);
    float3 mb_ao = float3(MultiBounceAO(half(mat_ao), albedo_h));
    float3 ambient_col = float3(kD_ibl) * albedo * sky_irrad * mb_ao * (sky_diff_scale * sky_occ);
    // Energy-conserving specular handoff: when decoupled HW RT replaces specular on glossy/mirror surfaces (rough < 0.35),
    // smoothly fade out cubemap IBL specular so (1 - gloss_w) * IBL + gloss_w * RT_Refl = 1.0 (applied to both Raster & VisBuf!)
    float ibl_spec_keep = ((cluster_info.w & 2u) != 0u) ? smoothstep(0.06f, 0.35f, rough) : 1.0f;
    ambient_col += prefiltered_env * float3(env_brdf) * (sky_spec_scale * sky_occ * mix(1.0f, mat_ao, 0.75f) * ibl_spec_keep);
    if (surface_cache_u.bounds_min.w > 0.5f) {
        float sc_w = rt_active ? 0.13f : 0.18f;
        ambient_col += float3(kD_ibl) * albedo * sc_bounce * sc_w;
    } else if (frame.pp_fade_sss.z > 0.001f) {
        float3 sh_irrad = max(frame.gi_sh[0].rgb + frame.gi_sh[1].rgb * N.x + frame.gi_sh[2].rgb * N.y + frame.gi_sh[3].rgb * N.z, float3(0.0f));
        ambient_col += float3(kD_ibl) * albedo * sh_irrad * mb_ao * (frame.pp_fade_sss.z * 0.60f);
    }
    float3 color = direct_col + ambient_col;

    // Physical Atmospheric Aerial Perspective (Hillaire 2020 3D Aerial LUT + height fog; only when 3D Froxel Fog is NOT active)
    if ((uint(frame.jitter_params.w) & 16u) != 0u && (uint(frame.jitter_params.w) & 128u) == 0u) {
        float dist_m = dist_cm * 0.01f;
        float height_falloff = exp(-max(world_pos.z, 0.0f) * 0.00022f);
        float fog_k = (frame.fog_params.x > 1e-6f) ? (frame.fog_params.x * 16.0f) : 0.00015f;
        float fog = 1.0f - exp(-dist_m * (fog_k + fog_k * 0.5f * height_falloff));
        float mie_phase = pow(max(dot(-V, L), 0.0f), 8.0f);
        float fog_sky_w = clamp(sky_norm, 0.0f, 1.0f);
        float fog_sun_w = (frame.sun_dir.w > 1e-4f) ? 1.0f : 0.0f;
        float3 base_fog = (dot(frame.fog_color.rgb, frame.fog_color.rgb) > 1e-4f)
            ? (frame.fog_color.rgb * fog_sky_w) : (frame.sky_color.rgb * (0.85f * fog_sky_w));
        float3 fog_col = mix(base_fog, frame.sun_color.rgb * (0.95f * fog_sun_w), mie_phase * 0.30f);
        color = mix(color, fog_col, clamp(fog, 0.0f, 0.26f));
        if (sky_aerial_lut.get_depth() > 1u && (fog_sun_w > 0.0f || fog_sky_w > 0.0f)) {
            constexpr sampler aerial_samp(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 screen_uv = clamp(frag_xy / max(float2(float(cluster_info.y), float(cluster_info.z)), float2(1.0f)),
                                     float2(0.001f), float2(0.999f));
            float z_slice = sqrt(clamp((dist_m * 0.001f) / kAtmoAerialMaxDistKmMsl, 0.0f, 1.0f));
            float4 aerial = sky_aerial_lut.sample(aerial_samp, float3(screen_uv, z_slice), level(0.0f));
            // Smoothly engage physical aerial perspective beyond close foreground (<120m stays calibrated for street scenes)
            float aerial_w = smoothstep(120.0f, 450.0f, dist_m);
            color = color * mix(1.0f, clamp(aerial.a, 0.05f, 1.0f), aerial_w) + max(aerial.rgb, float3(0.0f)) * aerial_w;
        }
    }

    float amb_luma = dot(ambient_col, float3(0.2126f, 0.7152f, 0.0722f));
    float tot_luma = dot(direct_col + ambient_col, float3(0.2126f, 0.7152f, 0.0722f));
    OpaquePbrLitOut out_lit;
    out_lit.color = color;
    out_lit.amb_ratio = (defer_rt_sun || defer_restir_di)
        ? (2.0f + max(amb_luma, 0.0f))
        : clamp(amb_luma / max(tot_luma, 1e-4f), 0.0f, 1.0f);
    out_lit.sky_irrad = sky_irrad;
    out_lit.sky_diff_scale = sky_diff_scale;
    out_lit.rt_recv_packed = ComputeAndPackRtReceiverRG8(albedo, metallic, mat_ao, brdf, F_ibl);
    out_lit.sun_direct = max(sun_direct_unshadowed, float3(0.0f));
    return out_lit;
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
    texture3d<float> sky_aerial_lut,
    sampler linear_samp,
    bool rt_refr_hit = false,
    float3 rt_refr_col = float3(0.0f),
    float rt_depth_m = 0.0f,
    float3 rt_hit_wp = float3(0.0f),
    bool rt_refl_hit = false,
    float3 rt_refl_col = float3(0.0f)) {
    float3 to_cam = frame.camera_pos.xyz - in.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4f);

    bool is_particle = (draw.material_flags.z > 3.5f);
    bool is_foliage = (draw.material_flags.z > 2.5f && draw.material_flags.z < 3.5f);
    bool is_hair = (draw.material_flags.z > 1.5f && draw.material_flags.z < 2.5f);
    bool is_water = (draw.material_flags.z > 0.5f && draw.material_flags.z < 1.5f);

    const float taa_mip_bias = (((uint(frame.jitter_params.w) & 8u) != 0u) && frame.jitter_params.z > 0.01f) ? -0.5f : 0.0f;

    float3 T_hair = normalize(in.world_normal);
    float3 N = T_hair;
    const bool is_backface = (dot(N, V) < -0.05f);
    if (is_hair) {
        // Construct view-facing cylindrical strand normal perpendicular to strand tangent
        float3 n_perp = V - T_hair * dot(V, T_hair);
        float n_len2 = dot(n_perp, n_perp);
        N = (n_len2 > 1e-6f) ? (n_perp * rsqrt(n_len2)) : float3(0.0f, 0.0f, 1.0f);
    } else {
        if (is_backface) N = -N;
        if (draw.material_flags.x > 0.5f) {
            float3 raw_n = normal_tex.sample(linear_samp, in.uv, bias(taa_mip_bias)).xyz;
            float3 nm = raw_n * 2.0f - 1.0f;
            if (raw_n.z < 0.05f) nm.z = sqrt(clamp(1.0f - dot(nm.xy, nm.xy), 0.0f, 1.0f));
            nm.z = max(nm.z, 0.15f);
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
            N = PerturbTrochoidalWaterNormalMsl(N, in.world_pos.xy, frame.camera_pos.w);
        }
    }

    float ndv = max(dot(N, V), 0.001f);

    float4 tex_c = (draw.material_params.w > 0.5f) ? albedo_tex.sample(linear_samp, in.uv, bias(taa_mip_bias)) : float4(1.0f);
    if (draw.extra_params.x > 0.0f && (tex_c.a * draw.base_color.a) < draw.extra_params.x) discard_fragment();
    // Issue #72: material_params.w > 1.5 indicates hardware _sRGB decode already linearized tex_c.rgb
    float3 tex_lin = (draw.material_params.w > 1.5f) ? tex_c.rgb : SRGBToLinear(tex_c.rgb);
    float3 vcol_lin = SRGBToLinear(in.color.rgb);
    float3 tint_col = clamp(draw.base_color.rgb, 0.0f, 3.5f);
    float3 albedo;
    if (draw.material_flags.w < 0.5f) {
        // Material does NOT read VertexColor (e.g. M_RGB, M_Normal_RGB, M_Height_RGB_Rough, M_Solid)
        albedo = tex_lin * tint_col;
    } else if (draw.material_flags.w > 1.5f && draw.material_params.w > 0.5f) {
        // Detail-modulator ground/course material: preserves vertex color and modulates crisp texture contrast around 1.0
        float3 tex_srgb_approx = (draw.material_params.w > 1.5f) ? pow(clamp(tex_c.rgb, 0.0f, 1.0f), float3(1.0f / 2.2f)) : tex_c.rgb;
        float tlum = dot(tex_srgb_approx, float3(0.2126f, 0.7152f, 0.0722f));
        float mod_f = clamp(1.0f + (tlum - 0.45f) * 0.65f, 0.68f, 1.32f);
        float3 chroma = clamp(tex_srgb_approx / max(tlum, 0.08f), float3(0.75f), float3(1.25f));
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
            float scene_d = scene_depth_tex.sample(kDepthNearestSamp, suv);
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
        po.rt_recv = float2(0.0f, 0.0f);
        po.sun_direct = float4(0.0f, 0.0f, 0.0f, out_alpha);
        return po;
    }

    // Anti-reflective clear viewing glass: single front face only (Issue #65: check pre-flip is_backface!)
    if (!is_water && !is_hair && !is_foliage && draw.extra_params.x <= 0.0f && draw.base_color.a < 0.30f) {
        if (is_backface) discard_fragment();
        float g_rough = clamp(draw.material_params.x, 0.04f, 0.48f);
        if (draw.material_flags.y > 4.5f) {
            float g_mr = rough_tex.sample(linear_samp, in.uv).g;
            g_rough = clamp(g_mr * max(draw.material_params.x, 0.04f), 0.04f, 0.48f);
        } else if (draw.material_flags.y > 3.5f) {
            g_rough = clamp(rough_tex.sample(linear_samp, in.uv).r, 0.04f, 0.48f);
        } else if (draw.material_flags.y > 0.5f) {
            g_rough = clamp(rough_tex.sample(linear_samp, in.uv).g, 0.04f, 0.48f);
        }
        g_rough = clamp(ApplyGeometricSpecularAA(N, g_rough, ((uint(frame.jitter_params.w) & 524288u) != 0u)), 0.04f, 0.65f);
        float fresnel = float(FresnelSchlickRoughness(half(ndv), half3(0.04h), half(g_rough)).x);
        float3 R_g = reflect(-V, N);
        float3 L_g = normalize(frame.sun_dir.xyz);
        float sun_el = clamp(L_g.z, 0.0f, 1.0f);
        float3 r_sun = exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_el, 0.22f));
        float3 s_trans = frame.sun_color.rgb * r_sun;
        float g_sky_i = max(frame.sun_color.w, 0.0f);
        float g_sky_norm = g_sky_i * (1.0f / 1.8f);
        float g_sky_spec_s = 0.16666667f;
        float g_sky_occ = 1.0f;
        if (surface_cache_u.bounds_min.w > 0.5f) {
            float3 sc_ext = max(surface_cache_u.bounds_max.xyz - surface_cache_u.bounds_min.xyz, float3(1.0f));
            float3 g_sample_wp = in.world_pos + N * clamp(length(sc_ext) * 0.015f, 35.0f, 180.0f);
            float3 sc_uvw = (g_sample_wp - surface_cache_u.bounds_min.xyz) / sc_ext;
            if (all(sc_uvw >= float3(0.0f)) && all(sc_uvw <= float3(1.0f))) {
                constexpr sampler g_sc_samp(coord::normalized, address::clamp_to_edge, filter::linear);
                float g_sc_vis = clamp(probe_sh0_tex.sample(g_sc_samp, clamp(sc_uvw, float3(0.01f), float3(0.99f))).a, 0.0f, 1.0f);
                g_sky_occ = mix(1.0f, mix(0.55f, 1.0f, g_sc_vis), clamp(surface_cache_u.bounds_max.w, 0.0f, 1.0f));
            }
        }
        constexpr sampler glass_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        float3 g_env_ground = (s_trans * (0.66f * sun_el) + frame.sky_color.rgb * 0.10f) * float3(1.14f, 0.99f, 0.68f);
        float3 g_ibl = sky_ibl_cubemap.sample(glass_cube_samp, R_g, level(clamp(g_rough * 5.0f, 0.8f, 4.0f))).rgb;
        float3 g_env = mix(g_env_ground * 0.42f, min(g_ibl, float3(1.5f)), smoothstep(-0.15f, 0.25f, R_g.z)) * g_sky_norm;
        // Adaptive exponential + binary-refined screen-space scene reflection on clear glass (zero fragment-RT VRAM overhead!)
        if (scene_color_tex.get_width() > 1u && g_rough < 0.32f) {
            constexpr sampler ssr_clamp_samp(coord::normalized, address::clamp_to_edge, filter::linear);
            float t_prev = 0.0f;
            float t_cur = 18.0f;
            bool ssr_hit = false;
            float2 hit_uv = float2(0.5f);
            float hit_dz = 1.0f;
            for (int gs = 0; gs < 12; ++gs) {
                float3 sp = in.world_pos + R_g * t_cur;
                float4 sc = frame.view_proj * float4(sp, 1.0f);
                if (sc.w <= 1e-3f) break;
                float3 sndc = sc.xyz / sc.w;
                float2 suv = float2(sndc.x * 0.5f + 0.5f, 0.5f - sndc.y * 0.5f);
                if (suv.x < 0.015f || suv.x > 0.985f || suv.y < 0.015f || suv.y > 0.985f) break;
                float sd = scene_depth_tex.sample(kDepthNearestSamp, suv);
                float dz = sndc.z - sd;
                if (dz > 0.0f && dz < 0.012f) {
                    float lo = t_prev, hi = t_cur;
                    for (int bi = 0; bi < 3; ++bi) {
                        float mid = 0.5f * (lo + hi);
                        float4 mc = frame.view_proj * float4(in.world_pos + R_g * mid, 1.0f);
                        float3 mndc = mc.xyz / max(abs(mc.w), 1e-4f);
                        float2 muv = float2(mndc.x * 0.5f + 0.5f, 0.5f - mndc.y * 0.5f);
                        float md = scene_depth_tex.sample(kDepthNearestSamp, clamp(muv, float2(0.005f), float2(0.995f)));
                        if (mndc.z > md) { hi = mid; hit_uv = muv; hit_dz = mndc.z - md; }
                        else { lo = mid; }
                    }
                    ssr_hit = true;
                    break;
                }
                t_prev = t_cur;
                t_cur = t_cur * 1.38f + 16.0f;
            }
            if (ssr_hit) {
                float2 ef = smoothstep(float2(0.015f), float2(0.09f), hit_uv) * smoothstep(float2(0.015f), float2(0.09f), 1.0f - hit_uv);
                float edge_fade = ef.x * ef.y * clamp(1.0f - hit_dz / 0.012f, 0.0f, 1.0f) * (1.0f - g_rough / 0.32f);
                float3 ssr_c = min(scene_color_tex.sample(ssr_clamp_samp, clamp(hit_uv, float2(0.005f), float2(0.995f))).rgb, float3(4.0f));
                g_env = mix(g_env, ssr_c, edge_fade * 0.90f);
            }
        }
        float3 glass_refl = g_env * (g_sky_spec_s * g_sky_occ * 0.85f);
        float3 H_g = normalize(V + L_g);
        float g_ndl = max(dot(N, L_g), 0.0f);
        float g_ndh = max(dot(N, H_g), 0.0f);
        float3 glass_spec = s_trans * (frame.sun_dir.w * 1.32f) * D_GGX(g_ndh, g_rough) * G_Smith(ndv, g_ndl, g_rough) * fresnel / max(4.0f * ndv * g_ndl, 0.001f) * g_ndl;
        glass_spec = min(glass_spec, float3(8.0f));
        float eff_alpha = clamp(alpha + fresnel * (1.0f - alpha), 0.0f, 1.0f);
        float3 glass_out = (glass_refl * fresnel + glass_spec + albedo * alpha * 0.14f) / max(eff_alpha, 0.01f);
        PbrMRTOut go;
        go.hdr_color = float4(glass_out, eff_alpha);
        go.normal_rough = float4(0.0f, 0.0f, 0.0f, 0.0f);
        go.rt_recv = float2(0.0f, 0.0f);
        go.sun_direct = float4(0.0f, 0.0f, 0.0f, eff_alpha);
        return go;
    }

    float wet = clamp(draw.material_params.z, 0.0f, 1.0f);
    float pack_flag = draw.material_flags.y;
    float4 packed_sample = float4(1.0f);
    if (pack_flag > 0.5f) {
        packed_sample = rough_tex.sample(linear_samp, in.uv);
    }
    DecodedRoughMetal decoded_rm = DecodePackedRoughMetal(
        packed_sample, pack_flag, draw.material_params.x, draw.material_params.y, wet, is_water);
    float rough = decoded_rm.roughness;
    float metallic = decoded_rm.metallic;
    float mat_ao = decoded_rm.mat_ao;
    if ((uint(frame.jitter_params.w) & 32768u) != 0u) {
        PbrMRTOut dbg;
        dbg.hdr_color = float4(rough, metallic, mat_ao, 1.0f);
        dbg.normal_rough = float4(N * 0.5f + 0.5f, rough);
        dbg.rt_recv = float2(0.0f, 0.0f);
        dbg.sun_direct = float4(0.0f);
        return dbg;
    }
    rough = ApplyGeometricSpecularAA(N, rough, ((uint(frame.jitter_params.w) & 524288u) != 0u));
    albedo *= mix(1.0f, mat_ao, 0.55f);
    uint4 eff_cluster_info = cluster_info;
    if (is_water || (!is_hair && !is_foliage && draw.base_color.a < 0.99f)) {
        eff_cluster_info.w &= ~12u;
    }
    OpaquePbrLitOut lit_out = EvaluateOpaquePbrLighting(
        in.world_pos, N, V, dist_cm, in.position.xy,
        albedo, rough, metallic, mat_ao, wet,
        draw.extra_params.z, draw.extra_params.w,
        is_water, is_hair, is_foliage, T_hair,
        frame, clustered_lights, cluster_grid, cluster_indices, eff_cluster_info,
        vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
        shadow_arr, local_shadow_arr, vsm_atlas_tex,
        sky_ibl_cubemap, brdf_lut, point_shadow_arr,
        probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, sky_aerial_lut);
    float3 color = lit_out.color;

    // Phase 2: Physical RT + Screen-Space Water & Thick Glass Refraction + Beer-Lambert Exponential Depth Absorption
    const bool is_refractive_trans = is_water || (!is_hair && !is_foliage && draw.base_color.a < 0.99f);
    bool precomposited_trans = false;
    if (is_refractive_trans && (rt_refr_hit || scene_color_tex.get_width() > 1u)) {
        constexpr sampler water_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        const float ior = is_water ? 1.333f : 1.5f;
        const float F0_diel = is_water ? 0.02f : 0.04f;
        float3 T_ray = refract(-V, N, 1.0f / ior);
        bool tir = (dot(T_ray, T_ray) < 1e-4f);
        float F_phys = tir ? 1.0f : (F0_diel + (1.0f - F0_diel) * pow(clamp(1.0f - ndv, 0.0f, 1.0f), 5.0f));

        // Reflected radiance: HW RT reflection when active, else prefiltered Sky IBL cubemap
        float3 R_env = reflect(-V, N);
        float w_sky_norm = max(frame.sun_color.w, 0.0f) * (1.0f / 1.8f);
        float3 refl_col = rt_refl_hit
            ? rt_refl_col
            : (min(sky_ibl_cubemap.sample(water_cube_samp, R_env, level(clamp(rough * 3.5f, 0.15f, 3.5f))).rgb, float3(2.6f)) * w_sky_norm);

        // Refracted radiance + exact depth_m: HW RT refraction ray (Phase 1 bindless) with seamless depth-buffer fallback
        float depth_m = is_water ? 1.5f : 0.05f;
        float3 hit_wp = in.world_pos;
        float3 bg_refr = float3(0.0f);
        if (rt_refr_hit) {
            depth_m = rt_depth_m;
            hit_wp = rt_hit_wp;
            bg_refr = rt_refr_col;
        } else if (scene_color_tex.get_width() > 1u) {
            float2 sdims = float2(scene_color_tex.get_width(), scene_color_tex.get_height());
            float2 suv = clamp(in.position.xy / max(sdims, float2(1.0f)), float2(0.001f), float2(0.999f));
            float base_d = scene_depth_tex.sample(kDepthNearestSamp, suv);
            float est_dist_cm = is_water ? 60.0f : 15.0f;
            if (base_d < 0.9998f) {
                float3 base_wp = ReconstructWorldPos(suv, base_d, frame);
                est_dist_cm = clamp(length(base_wp - in.world_pos), 1.0f, 600.0f);
            }
            float3 refr_probe_wp = in.world_pos + (tir ? R_env : T_ray) * min(est_dist_cm, 240.0f);
            float4 rclip = frame.view_proj * float4(refr_probe_wp, 1.0f);
            float2 ruv = (rclip.w > 1e-3f)
                ? (rclip.xy / rclip.w * float2(0.5f, -0.5f) + 0.5f)
                : (suv + clamp(N.xy * (is_water ? 0.022f : 0.012f), float2(-0.03f), float2(0.03f)));
            // Clamp refraction UV displacement cleanly to stay in-screen and behind the water/glass surface
            ruv = clamp(suv + clamp(ruv - suv, float2(-0.06f), float2(0.06f)), float2(0.001f), float2(0.999f));
            float rdepth = scene_depth_tex.sample(kDepthNearestSamp, ruv);
            if (rdepth < in.position.z) {
                ruv = suv;
                rdepth = base_d;
            }
            bg_refr = scene_color_tex.sample(linear_samp, ruv).rgb;
            if (rdepth < 0.9998f) {
                hit_wp = ReconstructWorldPos(ruv, rdepth, frame);
                depth_m = clamp(length(hit_wp - in.world_pos) * 0.01f, 0.005f, 15.0f);
            }
        }

        // Direct solar specular glint on refractive interface (F0 = 0.02 water / 0.04 glass)
        float3 L_r = normalize(frame.sun_dir.xyz);
        float3 H_r = normalize(V + L_r);
        float r_ndl = max(dot(N, L_r), 0.0f);
        float r_ndh = max(dot(N, H_r), 0.0f);
        float r_vdh = max(dot(V, H_r), 0.0f);
        float sun_el_r = clamp(L_r.z, 0.0f, 1.0f);
        float3 sun_trans_r = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_el_r, 0.22f));
        float r_F = F0_diel + (1.0f - F0_diel) * pow(1.0f - r_vdh, 5.0f);
        float r_rough = is_water ? clamp(rough, 0.04f, 0.30f) : clamp(rough, 0.04f, 0.45f);
        float3 surf_sun_spec = min(sun_trans_r * (frame.sun_dir.w * 1.24f) * D_GGX(r_ndh, r_rough) * G_Smith(ndv, r_ndl, r_rough) * r_F
                                   / max(4.0f * ndv * r_ndl, 0.001f) * r_ndl, float3(8.0f));

        if (is_water) {
            // Physical Beer-Lambert spectral depth absorption (red absorbs fastest: 0.42, green 0.14, blue 0.06 / m)
            const float3 sigma_a_water = float3(0.42f, 0.14f, 0.06f);
            float3 transmittance = exp(-sigma_a_water * depth_m);
            // Refracted underwater caustics at exact refracted hit position, attenuated by transmittance
            float caustic = EvaluateWaterCausticsMsl(hit_wp.xy, frame.camera_pos.w);
            float caustic_vis = exp(-depth_m * 0.45f) * smoothstep(0.03f, 0.22f, depth_m);
            float3 bg_caustic = bg_refr + frame.sun_color.rgb * (caustic * caustic_vis * clamp(frame.sun_dir.w * 0.14f, 0.0f, 0.65f));
            float3 deep_scatter = clamp(albedo, float3(0.015f, 0.075f, 0.11f), float3(0.18f, 0.34f, 0.42f)) * lit_out.sky_irrad * lit_out.sky_diff_scale;
            float3 refr_lit = bg_caustic * transmittance + deep_scatter * (1.0f - transmittance);
            float crest_sss = pow(clamp(dot(V, -L_r + N * 0.45f), 0.0f, 1.0f), 4.0f) * clamp(frame.sun_dir.w * 0.18f, 0.0f, 1.5f);
            float3 sss_col = float3(0.05f, 0.42f, 0.38f) * frame.sun_color.rgb * crest_sss;
            // Energy-conserving Fresnel split: F reflected + (1 - F) refracted transmission + direct sun glint
            color = refl_col * F_phys + (refr_lit + sss_col * 0.45f) * (1.0f - F_phys) + surf_sun_spec;
            // Shoreline / obstacle contact foam (< 0.28m depth) modulated by cellular wave froth
            float foam_mask = (1.0f - smoothstep(0.02f, 0.28f, depth_m));
            if (foam_mask > 0.01f && !rt_refr_hit) {
                float foam_noise = 0.55f + 0.45f * sin(in.world_pos.x * 0.18f + frame.camera_pos.w * 2.4f)
                                                 * cos(in.world_pos.y * 0.21f - frame.camera_pos.w * 1.9f);
                float foam_amt = clamp(foam_mask * foam_noise * 0.55f, 0.0f, 0.65f);
                float3 foam_col = (lit_out.sky_irrad * lit_out.sky_diff_scale + frame.sun_color.rgb * clamp(frame.sun_dir.w * 0.16f, 0.0f, 0.9f)) * 0.92f;
                color = mix(color, foam_col, foam_amt);
            }
            alpha = 1.0f;
            precomposited_trans = true;
        } else {
            // Thick / tinted translucent glass slab: physical IOR 1.5 Fresnel split + Beer-Lambert surface tint absorption
            float3 sigma_a_glass = max(-log(clamp(albedo, float3(0.04f), float3(0.995f))), float3(0.015f)) * 0.85f;
            float3 transmittance = exp(-sigma_a_glass * depth_m);
            float3 refr_lit = bg_refr * transmittance;
            float3 glass_phys = refl_col * F_phys + refr_lit * (1.0f - F_phys) + surf_sun_spec;
            // Blend smoothly toward opaque tinted surface as authored opacity approaches 1.0
            float body_w = smoothstep(0.55f, 0.98f, alpha);
            color = mix(glass_phys, color, body_w);
            alpha = 1.0f;
            precomposited_trans = true;
        }
    } else if (is_water) {
        constexpr sampler water_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        float3 R_env = reflect(-V, N);
        float3 L_w = normalize(frame.sun_dir.xyz);
        float fresnel = 0.02f + 0.98f * pow(1.0f - ndv, 5.0f);
        float w_sky_norm = max(frame.sun_color.w, 0.0f) * (1.0f / 1.8f);
        float3 sky_refl = min(sky_ibl_cubemap.sample(water_cube_samp, R_env, level(0.35f)).rgb, float3(2.6f)) * w_sky_norm;
        float crest_sss = pow(clamp(dot(V, -L_w + N * 0.45f), 0.0f, 1.0f), 4.0f) * clamp(frame.sun_dir.w * 0.18f, 0.0f, 1.5f);
        float3 sss_col = float3(0.05f, 0.42f, 0.38f) * frame.sun_color.rgb * crest_sss;
        color = mix(color + sss_col, sky_refl * 0.92f, clamp(fresnel * 0.85f, 0.02f, 0.92f));
    }

    PbrMRTOut o;
    o.hdr_color = float4(color, precomposited_trans ? 1.0f : ((alpha > 0.99f) ? lit_out.amb_ratio : alpha));
    o.normal_rough = float4(N * 0.5f + 0.5f, rough);
    o.rt_recv = lit_out.rt_recv_packed;
    o.sun_direct = float4((!precomposited_trans && alpha > 0.99f) ? lit_out.sun_direct : float3(0.0f), (!precomposited_trans && alpha > 0.99f) ? 0.0f : alpha);
    return o;
}

// Zero-discard opaque PBR path enabling Apple Silicon hardware Hidden Surface Removal (HSR) & early_fragment_tests!
static inline PbrMRTOut EvaluateOpaqueOnlyPbrShading(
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
    depth2d<float> vsm_atlas_tex,
    texturecube<float> sky_ibl_cubemap,
    texture2d<float> brdf_lut,
    depthcube_array<float> point_shadow_arr,
    texture3d<float> probe_sh0_tex,
    texture3d<float> probe_sh1_tex,
    texture3d<float> probe_sh2_tex,
    texture3d<float> probe_sh3_tex,
    texture3d<float> sky_aerial_lut,
    sampler linear_samp) {
    float3 to_cam = frame.camera_pos.xyz - in.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4f);
    bool is_foliage = (draw.material_flags.z > 2.5f && draw.material_flags.z < 3.5f);
    bool is_hair = (draw.material_flags.z > 1.5f && draw.material_flags.z < 2.5f);
    bool is_water = (draw.material_flags.z > 0.5f && draw.material_flags.z < 1.5f);
    const float taa_mip_bias = (((uint(frame.jitter_params.w) & 8u) != 0u) && frame.jitter_params.z > 0.01f) ? -0.5f : 0.0f;

    float3 T_hair = normalize(in.world_normal);
    float3 N = T_hair;
    const bool is_backface = (dot(N, V) < -0.05f);
    if (is_hair) {
        float3 n_perp = V - T_hair * dot(V, T_hair);
        float n_len2 = dot(n_perp, n_perp);
        N = (n_len2 > 1e-6f) ? (n_perp * rsqrt(n_len2)) : float3(0.0f, 0.0f, 1.0f);
    } else {
        if (is_backface) N = -N;
        if (draw.material_flags.x > 0.5f) {
            float3 raw_n = normal_tex.sample(linear_samp, in.uv, bias(taa_mip_bias)).xyz;
            float3 nm = raw_n * 2.0f - 1.0f;
            if (raw_n.z < 0.05f) nm.z = sqrt(clamp(1.0f - dot(nm.xy, nm.xy), 0.0f, 1.0f));
            nm.z = max(nm.z, 0.15f);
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
            N = PerturbTrochoidalWaterNormalMsl(N, in.world_pos.xy, frame.camera_pos.w);
        }
    }

    float ndv = max(dot(N, V), 0.001f);
    float4 tex_c = (draw.material_params.w > 0.5f) ? albedo_tex.sample(linear_samp, in.uv, bias(taa_mip_bias)) : float4(1.0f);
    float3 tex_lin = (draw.material_params.w > 1.5f) ? tex_c.rgb : SRGBToLinear(tex_c.rgb);
    float3 vcol_lin = SRGBToLinear(in.color.rgb);
    float3 tint_col = clamp(draw.base_color.rgb, 0.0f, 3.5f);
    float3 albedo;
    if (draw.material_flags.w < 0.5f) {
        albedo = tex_lin * tint_col;
    } else if (draw.material_flags.w > 1.5f && draw.material_params.w > 0.5f) {
        float3 tex_srgb_approx = (draw.material_params.w > 1.5f) ? pow(clamp(tex_c.rgb, 0.0f, 1.0f), float3(1.0f / 2.2f)) : tex_c.rgb;
        float tlum = dot(tex_srgb_approx, float3(0.2126f, 0.7152f, 0.0722f));
        float mod_f = clamp(1.0f + (tlum - 0.45f) * 0.65f, 0.68f, 1.32f);
        float3 chroma = clamp(tex_srgb_approx / max(tlum, 0.08f), float3(0.75f), float3(1.25f));
        albedo = vcol_lin * mix(float3(1.0f), chroma, 0.25f) * mod_f * tint_col;
    } else if (draw.material_flags.w > 1.5f) {
        albedo = pow(vcol_lin, float3(2.0f)) * tint_col;
    } else {
        albedo = vcol_lin * tex_lin * tint_col;
    }

    float wet = clamp(draw.material_params.z, 0.0f, 1.0f);
    float pack_flag = draw.material_flags.y;
    float4 packed_sample = (pack_flag > 0.5f) ? rough_tex.sample(linear_samp, in.uv) : float4(1.0f);
    DecodedRoughMetal decoded_rm = DecodePackedRoughMetal(
        packed_sample, pack_flag, draw.material_params.x, draw.material_params.y, wet, is_water);
    float rough = decoded_rm.roughness;
    float metallic = decoded_rm.metallic;
    float mat_ao = decoded_rm.mat_ao;
    if ((uint(frame.jitter_params.w) & 32768u) != 0u) {
        PbrMRTOut dbg;
        dbg.hdr_color = float4(rough, metallic, mat_ao, 1.0f);
        dbg.normal_rough = float4(N * 0.5f + 0.5f, rough);
        dbg.rt_recv = float2(0.0f, 0.0f);
        dbg.sun_direct = float4(0.0f);
        return dbg;
    }
    rough = ApplyGeometricSpecularAA(N, rough, ((uint(frame.jitter_params.w) & 524288u) != 0u));
    albedo *= mix(1.0f, mat_ao, 0.55f);
    uint4 eff_cluster_info = cluster_info;
    if (is_water) eff_cluster_info.w &= ~12u;
    OpaquePbrLitOut lit_out = EvaluateOpaquePbrLighting(
        in.world_pos, N, V, dist_cm, in.position.xy,
        albedo, rough, metallic, mat_ao, wet,
        draw.extra_params.z, draw.extra_params.w,
        is_water, is_hair, is_foliage, T_hair,
        frame, clustered_lights, cluster_grid, cluster_indices, eff_cluster_info,
        vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
        shadow_arr, local_shadow_arr, vsm_atlas_tex,
        sky_ibl_cubemap, brdf_lut, point_shadow_arr,
        probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, sky_aerial_lut);
    float3 color = lit_out.color;
    if (is_water) {
        constexpr sampler water_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        float3 R_env = reflect(-V, N);
        float3 L_w = normalize(frame.sun_dir.xyz);
        float fresnel = 0.02f + 0.98f * pow(1.0f - ndv, 5.0f);
        float w_sky_norm = max(frame.sun_color.w, 0.0f) * (1.0f / 1.8f);
        float3 sky_refl = min(sky_ibl_cubemap.sample(water_cube_samp, R_env, level(0.35f)).rgb, float3(2.6f)) * w_sky_norm;
        float crest_sss = pow(clamp(dot(V, -L_w + N * 0.45f), 0.0f, 1.0f), 4.0f) * clamp(frame.sun_dir.w * 0.18f, 0.0f, 1.5f);
        float3 sss_col = float3(0.05f, 0.42f, 0.38f) * frame.sun_color.rgb * crest_sss;
        color = mix(color + sss_col, sky_refl * 0.92f, clamp(fresnel * 0.85f, 0.02f, 0.92f));
    }

    PbrMRTOut o;
    o.hdr_color = float4(color, lit_out.amb_ratio);
    o.normal_rough = float4(N * 0.5f + 0.5f, rough);
    o.rt_recv = lit_out.rt_recv_packed;
    o.sun_direct = float4(lit_out.sun_direct, 0.0f);
    return o;
}

[[early_fragment_tests]]
fragment PbrMRTOut pbr_opaque_fs(PbrVSOut in [[stage_in]],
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
                                 depth2d<float> vsm_atlas_tex [[texture(7)]],
                                 texturecube<float> sky_ibl_cubemap [[texture(8)]],
                                 texture2d<float> brdf_lut [[texture(9)]],
                                 depthcube_array<float> point_shadow_arr [[texture(17)]],
                                 texture3d<float> probe_sh0_tex [[texture(18)]],
                                 texture3d<float> probe_sh1_tex [[texture(19)]],
                                 texture3d<float> probe_sh2_tex [[texture(20)]],
                                 texture3d<float> probe_sh3_tex [[texture(21)]],
                                 texture3d<float> sky_aerial_lut [[texture(24)]],
                                 sampler linear_samp [[sampler(0)]]) {
    return EvaluateOpaqueOnlyPbrShading(
        in, frame, draw, clustered_lights, cluster_grid, cluster_indices, cluster_info,
        vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
        albedo_tex, shadow_arr, normal_tex, rough_tex, local_shadow_arr,
        vsm_atlas_tex, sky_ibl_cubemap, brdf_lut,
        point_shadow_arr, probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, sky_aerial_lut, linear_samp);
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
                          texture3d<float> sky_aerial_lut [[texture(24)]],
                          sampler linear_samp [[sampler(0)]]) {
    return EvaluatePbrShading(
        in, frame, draw, clustered_lights, cluster_grid, cluster_indices, cluster_info,
        vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
        albedo_tex, shadow_arr, normal_tex, rough_tex, local_shadow_arr,
        scene_color_tex, scene_depth_tex, vsm_atlas_tex, sky_ibl_cubemap, brdf_lut,
        point_shadow_arr, probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, sky_aerial_lut, linear_samp);
}

#if __METAL_VERSION__ >= 300
// Phase 2: Hardware RT Translucent Water & Thick Glass Refraction + Bindless Per-Texel Hit Shading
fragment PbrMRTOut pbr_translucent_rt_fs(
    PbrVSOut in [[stage_in]],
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
    raytracing::instance_acceleration_structure rt_tlas [[buffer(13)]],
    device const GpuRtInstanceMeta* rt_inst_meta [[buffer(14)]],
    device const GpuRtInstanceGeom* rt_inst_geom [[buffer(15)]],
    constant uint4& rt_trans_info [[buffer(16)]],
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
    texture3d<float> sky_aerial_lut [[texture(24)]],
    sampler linear_samp [[sampler(0)]])
{
    bool is_particle = (draw.material_flags.z > 3.5f);
    bool is_foliage = (draw.material_flags.z > 2.5f && draw.material_flags.z < 3.5f);
    bool is_hair = (draw.material_flags.z > 1.5f && draw.material_flags.z < 2.5f);
    bool is_water = (draw.material_flags.z > 0.5f && draw.material_flags.z < 1.5f);
    bool want_rt_refract = ((rt_trans_info.y & 1u) != 0u) &&
                           (is_water || (!is_particle && !is_foliage && !is_hair && draw.extra_params.x <= 0.0f &&
                                         draw.base_color.a >= 0.30f && draw.base_color.a < 0.99f));

    bool rt_refr_hit = false;
    float3 rt_refr_col = float3(0.0f);
    float rt_depth_m = 0.0f;
    float3 rt_hit_wp = in.world_pos;
    bool rt_refl_hit = false;
    float3 rt_refl_col = float3(0.0f);

    if (want_rt_refract) {
        float3 to_cam = frame.camera_pos.xyz - in.world_pos;
        float3 V = to_cam / max(length(to_cam), 1e-4f);
        float3 N = normalize(in.world_normal);
        if (dot(N, V) < -0.05f) N = -N;
        const float taa_mip_bias = (((uint(frame.jitter_params.w) & 8u) != 0u) && frame.jitter_params.z > 0.01f) ? -0.5f : 0.0f;
        if (draw.material_flags.x > 0.5f) {
            float3 raw_n = normal_tex.sample(linear_samp, in.uv, bias(taa_mip_bias)).xyz;
            float3 nm = raw_n * 2.0f - 1.0f;
            if (raw_n.z < 0.05f) nm.z = sqrt(clamp(1.0f - dot(nm.xy, nm.xy), 0.0f, 1.0f));
            nm.z = max(nm.z, 0.15f);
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
            N = PerturbTrochoidalWaterNormalMsl(N, in.world_pos.xy, frame.camera_pos.w);
        }
        const float ior = is_water ? 1.333f : 1.5f;
        const float r_rough = is_water ? 0.06f : clamp(draw.material_params.x, 0.04f, 0.35f);
        float3 T_ray = refract(-V, N, 1.0f / ior);
        if (dot(T_ray, T_ray) > 1e-4f) {
            rt_refr_hit = TraceRefractedRayMsl(
                in.world_pos, N, normalize(T_ray), r_rough, frame,
                rt_tlas, rt_inst_meta, rt_inst_geom, rt_trans_info.x,
                scene_color_tex, scene_depth_tex, shadow_arr, linear_samp,
                rt_refr_col, rt_depth_m, rt_hit_wp);
        }
        float3 R_ray = reflect(-V, N);
        rt_refl_col = TraceSharpSpecularReflectionMsl(
            in.world_pos, N, R_ray, r_rough, frame,
            rt_tlas, rt_inst_meta, rt_inst_geom, rt_trans_info.x,
            scene_color_tex, scene_depth_tex, shadow_arr, sky_ibl_cubemap, linear_samp, false, 1u);
        rt_refl_hit = true;
    }

    return EvaluatePbrShading(
        in, frame, draw, clustered_lights, cluster_grid, cluster_indices, cluster_info,
        vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
        albedo_tex, shadow_arr, normal_tex, rough_tex, local_shadow_arr,
        scene_color_tex, scene_depth_tex, vsm_atlas_tex, sky_ibl_cubemap, brdf_lut,
        point_shadow_arr, probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, sky_aerial_lut, linear_samp,
        rt_refr_hit, rt_refr_col, rt_depth_m, rt_hit_wp, rt_refl_hit, rt_refl_col);
}
#endif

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

vertex PbrIndirectVSOut pbr_indirect_vs(device const GpuVertex* verts [[buffer(0)]],
                                        constant GpuFrameConstants& frame [[buffer(1)]],
                                        constant GpuDrawUniforms& draw [[buffer(2)]],
                                        uint vid [[vertex_id]],
                                        uint base_inst [[base_instance]]) {
    GpuVertex v = verts[vid];
    float3 local_pos = float3(v.pos);
    float4 wp = draw.model * float4(local_pos, 1.0f);
    float3x3 nmat = ComputeNormalMatrix(draw.model);
    float3 ln = normalize(UnpackNormal(v.normal));
    float4 lt = UnpackTangentFromNormal(ln, v.normal.w);
    float4 clip = ProjectModelVertexCurrCameraRelative(draw.model, local_pos, frame);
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

[[early_fragment_tests]]
fragment PbrMRTOut pbr_indirect_opaque_fs(PbrIndirectVSOut in [[stage_in]],
                                          constant GpuFrameConstants& frame [[buffer(0)]],
                                          constant GpuDrawUniforms& draw [[buffer(1)]],
                                          constant IndirectSceneArgs& scene [[buffer(2)]]) {
    constexpr sampler linear_samp(filter::linear, mip_filter::linear, max_anisotropy(16), address::repeat);
    GpuIndirectTexIndices ti = scene.tex_indices[in.draw_id];
    PbrVSOut base_in;
    base_in.position = in.position;
    base_in.world_pos = in.world_pos;
    base_in.world_normal = in.world_normal;
    base_in.world_tangent = in.world_tangent;
    base_in.uv = in.uv;
    base_in.color = in.color;
    return EvaluateOpaqueOnlyPbrShading(
        base_in, frame, draw,
        scene.clustered_lights, scene.cluster_grid, scene.cluster_indices, scene.cluster_info,
        scene.vsm_page_table, scene.vsm_u, scene.point_shadow_u, scene.surface_cache_u,
        scene.bindless_tex[ti.albedo_idx].tex, scene.shadow_arr,
        scene.bindless_tex[ti.normal_idx].tex, scene.bindless_tex[ti.rough_idx].tex,
        scene.local_shadow_arr, scene.vsm_atlas_tex,
        scene.sky_ibl_cubemap, scene.brdf_lut, scene.point_shadow_arr,
        scene.probe_sh0_tex, scene.probe_sh1_tex, scene.probe_sh2_tex, scene.probe_sh3_tex, scene.sky_aerial_lut, linear_samp);
}

fragment PbrMRTOut pbr_indirect_fs(PbrIndirectVSOut in [[stage_in]],
                                   constant GpuFrameConstants& frame [[buffer(0)]],
                                   constant GpuDrawUniforms& draw [[buffer(1)]],
                                   constant IndirectSceneArgs& scene [[buffer(2)]]) {
    constexpr sampler linear_samp(filter::linear, mip_filter::linear, max_anisotropy(16), address::repeat);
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
        scene.probe_sh0_tex, scene.probe_sh1_tex, scene.probe_sh2_tex, scene.probe_sh3_tex, scene.sky_aerial_lut, linear_samp);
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
    DecalVSOut o;
    o.position = ProjectModelVertexCurrCameraRelative(decal_model, float3(cube_verts[vid]), frame);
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
    float d = depth_tex.sample(kDepthNearestSamp, uv);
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

    // Precompute screen-UV to clip-space inverse VP basis (avoids full 4x4 matrix multiply inside 8-tap loop)
    float4 ivp_x = frame.inv_view_proj[0] * 2.0f;
    float4 ivp_y = frame.inv_view_proj[1] * -2.0f;
    float4 ivp_z = frame.inv_view_proj[2];
    float4 ivp_b = frame.inv_view_proj[3] - frame.inv_view_proj[0] + frame.inv_view_proj[1];
    float4 p4 = ivp_b + ivp_x * in.uv.x + ivp_y * in.uv.y + ivp_z * d;
    float3 P = p4.xyz / max(abs(p4.w), 1e-5f);
    half3 N = half3(normalize(nr.xyz * 2.0f - 1.0f));
    float dist = length(frame.camera_pos.xyz - P);
    float2 texel = 1.0f / max(float2(depth_tex.get_width(), depth_tex.get_height()), float2(1.0f));
    float radius_px = clamp(420.0f / max(dist * 0.01f, 2.0f), 3.0f, 18.0f);

    // Interleaved Gradient Noise rotation + incremental 90-degree step (1 cos/sin instead of 4!)
    float angle0 = fract(52.9829189f * fract(dot(floor(in.position.xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
    float2 dir2 = float2(cos(angle0), sin(angle0));
    half occ = 0.0h;
    const half kInvSamples = 0.125h;
    for (int dir_i = 0; dir_i < 4; ++dir_i) {
        float2 step_uv = dir2 * (radius_px * 0.5f) * texel;
        for (int step_i = 1; step_i <= 2; ++step_i) {
            float2 suv = clamp(in.uv + step_uv * float(step_i), float2(0.001f), float2(0.999f));
            float sd = depth_tex.sample(nearest_samp, suv);
            if (sd >= 0.9998f) continue;
            float4 sp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
            float3 diff = sp4.xyz / max(abs(sp4.w), 1e-5f) - P;
            float dlen2 = dot(diff, diff);
            if (dlen2 > 4.0f && dlen2 < 48400.0f) {
                float inv_d = rsqrt(dlen2);
                half nd = dot(N, half3(diff * inv_d));
                half falloff = clamp(1.0h - half(dlen2 * inv_d * (1.0f / 220.0f)), 0.0h, 1.0h);
                occ += clamp(nd - 0.14h, 0.0h, 1.0h) * falloff;
            }
        }
        dir2 = float2(-dir2.y, dir2.x);
    }
    return float(clamp(1.0h - occ * kInvSamples * 1.45h, 0.42h, 1.0h));
}

fragment half gtao_blur_fs(FullscreenVSOut in [[stage_in]],
                           texture2d<half> gtao_tex [[texture(0)]],
                           depth2d<float> depth_tex [[texture(1)]],
                           sampler linear_samp [[sampler(0)]]) {
    float2 texel = 1.0f / max(float2(gtao_tex.get_width(), gtao_tex.get_height()), float2(1.0f));
    half center_ao = gtao_tex.sample(linear_samp, in.uv).r;
    float center_d = depth_tex.sample(kDepthNearestSamp, in.uv);
    if (center_d >= 0.9998f) return 1.0h;

    const float2 offsets[4] = {
        float2(-1.5f, 0.0f), float2(1.5f, 0.0f),
        float2(0.0f, -1.5f), float2(0.0f, 1.5f)
    };
    half sum = center_ao * 2.0h;
    half wsum = 2.0h;
    for (int i = 0; i < 4; ++i) {
        float2 suv = clamp(in.uv + offsets[i] * texel, float2(0.001f), float2(0.999f));
        float sd = depth_tex.sample(kDepthNearestSamp, suv);
        half w = half(exp(-abs(sd - center_d) * 350.0f));
        sum += gtao_tex.sample(linear_samp, suv).r * w;
        wsum += w;
    }
    return sum / max(wsum, 1e-4h);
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

static inline float4 EvaluateVioGiCompositeCore(
    float2 uv,
    float2 frag_xy,
    constant GpuFrameConstants& frame,
    constant SdfGiUniforms& sdf_u,
    texture2d<float> hdr_tex,
    texture2d<float> normal_rough_tex,
    depth2d<float> depth_tex,
    texture2d<float> gtao_tex,
    texture3d<float> sdf_tex,
    texture2d<float> rt_tex,
    texture3d<float> froxel_accum_tex,
    texture2d<float> rt_recv_tex,
    texture2d<float> rt_refl_ao_tex,
    sampler linear_samp,
    bool has_mirror_override,
    float3 mirror_override_rgb)
{
    float4 hdr = hdr_tex.sample(linear_samp, uv);
    float4 nr = normal_rough_tex.sample(linear_samp, uv);
    float d = depth_tex.sample(kDepthNearestSamp, uv);
    uint flags = uint(frame.jitter_params.w);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        return hdr;
    }

    // Precompute screen-UV linear basis of inv_view_proj (replaces up to 13 full 4x4 mat4 multiplies per 1080p pixel!)
    float4 ivp_x = frame.inv_view_proj[0] * 2.0f;
    float4 ivp_y = frame.inv_view_proj[1] * -2.0f;
    float4 ivp_z = frame.inv_view_proj[2];
    float4 ivp_b = frame.inv_view_proj[3] - frame.inv_view_proj[0] + frame.inv_view_proj[1];
    float4 p4 = ivp_b + ivp_x * uv.x + ivp_y * uv.y + ivp_z * d;
    float3 P = p4.xyz / max(abs(p4.w), 1e-5f);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float rough = clamp(nr.a, 0.03f, 0.98f);
    float3 to_cam = frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float3 V = to_cam / max(cam_d, 1e-4f);
    float ndv = max(dot(N, V), 0.001f);

    float amb_ratio = clamp(hdr.a, 0.0f, 1.0f);
    float3 direct_part = hdr.rgb * (1.0f - amb_ratio);
    float3 amb_part = hdr.rgb * amb_ratio;
    float ao = ((flags & 1u) != 0u) ? gtao_tex.sample(linear_samp, uv).r : 1.0f;
    const bool rt_on = ((flags & 64u) != 0u && sdf_u.bounds_max.w > 0.5f);
    const bool rt_decoupled = (sdf_u.bounds_max.w > 1.5f);
    float4 rt_legacy = (rt_on && !rt_decoupled) ? rt_tex.sample(linear_samp, uv) : float4(0.0f, 0.0f, 0.0f, 1.0f);
    float4 ra = (rt_on && rt_decoupled) ? rt_refl_ao_tex.sample(linear_samp, uv) : float4(0.0f, 0.0f, 0.0f, 1.0f);
    float rt_ao_raw = rt_decoupled ? ra.a : rt_legacy.a;
    float sky_occ_rt = rt_on ? mix(0.42f, 1.0f, clamp(rt_ao_raw, 0.0f, 1.0f)) : 1.0f;
    float direct_cav = rt_on ? smoothstep(0.0f, 0.45f, clamp(rt_ao_raw, 0.0f, 1.0f)) : 1.0f;

    // 8-Step Jittered Linear-Depth Screen-Space Contact Shadows toward Sun (skip when pixel is already shadowed or HW RT Soft Sun Shadows is active!)
    float contact_mul = 1.0f;
    if ((flags & 4096u) != 0u && ((flags & 65536u) == 0u || !rt_on) && frame.shadow_params.x > 0.5f && dot(direct_part, float3(1.0f)) > 1e-3f) {
        float3 L_sun = normalize(frame.sun_dir.xyz);
        if (dot(N, L_sun) > 0.05f && cam_d < 3200.0f) {
            float contact_occ = 0.0f;
            for (int cs_i = 0; cs_i < 8; ++cs_i) {
                float t_cm = (float(cs_i) + 0.5f) * 1.8f;
                float3 sp = P + N * 1.0f + L_sun * t_cm;
                float4 sc = frame.view_proj * float4(sp, 1.0f);
                if (sc.w <= 1e-3f) break;
                float3 sndc = sc.xyz / sc.w;
                float2 suv = float2(sndc.x * 0.5f + 0.5f, 0.5f - sndc.y * 0.5f);
                if (suv.x < 0.005f || suv.x > 0.995f || suv.y < 0.005f || suv.y > 0.995f) break;
                float sd = depth_tex.sample(kDepthNearestSamp, suv);
                if (sd >= 0.9998f) continue;
                float4 sp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                float3 scene_p = sp4.xyz / max(abs(sp4.w), 1e-5f);
                float delta_cm = length(sp - frame.camera_pos.xyz) - length(scene_p - frame.camera_pos.xyz);
                if (delta_cm > 0.6f && delta_cm < 12.0f) {
                    contact_occ = max(contact_occ, 1.0f - (float(cs_i) / 8.0f));
                }
            }
            float dist_fade = 1.0f - smoothstep(1800.0f, 3200.0f, cam_d);
            contact_mul = mix(1.0f, 0.58f, contact_occ * dist_fade);
        }
    }

    float3 col = direct_part * mix(0.90f, 1.0f, direct_cav) * contact_mul + amb_part * sky_occ_rt * mix(1.0f, ao, 0.68f);
    // Issue #93: Point-sample packed RG8Unorm (R5G5B5 sqrt-reflectance + 1-bit conductor flag) — never bilinearly filter!
    bool is_conductor = false;
    float3 rt_recv = UnpackRtReceiverRG8(rt_recv_tex.sample(kDepthNearestSamp, uv).rg, is_conductor);
    float3 diel_fresnel = float3(FresnelSchlickRoughness(half(ndv), half3(0.04h), half(rough)));

    // World-space GPU 3D Global SDF cone-marched DFAO when a scene SDF volume is uploaded
    if ((flags & 2u) != 0u && sdf_u.bounds_min.w > 0.5f) {
        float dfao = 1.0f;
        const float steps_cm[4] = {28.0f, 64.0f, 115.0f, 180.0f};
        for (int s = 0; s < 4; ++s) {
            float t = steps_cm[s];
            float dist = SampleGlobalSDF(sdf_tex, linear_samp, sdf_u, P + N * t);
            float cone_r = t * 0.55f;
            float occ = clamp(dist / max(cone_r, 1.0f), 0.25f, 1.0f);
            dfao = min(dfao, occ);
        }
        col *= mix(1.0f, dfao, 0.05f);
    }

    // VioGI: depth-aware multi-bounce diffuse GI + SSR fallback (modulated by linear intrinsic rt_recv #93!)
    if ((flags & 2u) != 0u) {
        float ang0 = fract(52.9829189f * fract(dot(floor(frag_xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
        float3 bounce = float3(0.0f);
        float bw = 0.0f;
        if (rt_on) {
            float2 bdir = float2(cos(ang0), sin(ang0));
            for (int k = 0; k < 4; ++k) {
                float2 suv = clamp(uv + bdir * 0.018f, float2(0.002f), float2(0.998f));
                bdir = float2(-bdir.y, bdir.x);
                float sd = depth_tex.sample(kDepthNearestSamp, suv);
                if (sd >= 0.9998f) continue;
                float4 bp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                float3 diff = bp4.xyz / max(abs(bp4.w), 1e-5f) - P;
                float dlen2 = dot(diff, diff);
                if (dlen2 < 1.0f || dlen2 > 360000.0f) continue;
                float inv_dl = rsqrt(dlen2);
                float dlen = dlen2 * inv_dl;
                float facing = clamp(dot(N, diff * inv_dl) * 0.65f + 0.35f, 0.05f, 1.0f);
                float w = facing * (0.35f + 0.65f * clamp(1.0f - dlen * (1.0f / 600.0f), 0.0f, 1.0f));
                float3 s_rad = max(hdr_tex.sample(linear_samp, suv).rgb, float3(0.0f));
                float s_lum = dot(s_rad, float3(0.2126f, 0.7152f, 0.0722f));
                s_rad *= min(s_lum, 0.85f) / max(s_lum, 1e-4f);
                bounce += s_rad * w;
                bw += w;
            }
            if (bw > 0.01f) {
                col += (bounce / bw) * rt_recv * 0.055f;
            }
        } else {
            const float ring_radii[3] = {0.012f, 0.032f, 0.070f};
            const float ring_weights[3] = {1.0f, 0.72f, 0.45f};
            for (int r = 0; r < 3; ++r) {
                float r_ang = ang0 + float(r) * 0.5235988f;
                float2 bdir = float2(cos(r_ang), sin(r_ang));
                for (int k = 0; k < 4; ++k) {
                    float2 suv = clamp(uv + bdir * ring_radii[r], float2(0.002f), float2(0.998f));
                    bdir = float2(-bdir.y, bdir.x);
                    float sd = depth_tex.sample(kDepthNearestSamp, suv);
                    if (sd >= 0.9998f) continue;
                    float4 bp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                    float3 diff = bp4.xyz / max(abs(bp4.w), 1e-5f) - P;
                    float dlen2 = dot(diff, diff);
                    if (dlen2 < 1.0f || dlen2 > 1960000.0f) continue;
                    float inv_dl = rsqrt(dlen2);
                    float dlen = dlen2 * inv_dl;
                    float facing = clamp(dot(N, diff * inv_dl) * 0.65f + 0.35f, 0.05f, 1.0f);
                    float w = ring_weights[r] * facing * (0.35f + 0.65f * clamp(1.0f - dlen * (1.0f / 1400.0f), 0.0f, 1.0f));
                    float3 s_rad = max(hdr_tex.sample(linear_samp, suv).rgb, float3(0.0f));
                    float s_lum = dot(s_rad, float3(0.2126f, 0.7152f, 0.0722f));
                    s_rad *= min(s_lum, 0.85f) / max(s_lum, 1e-4f);
                    bounce += s_rad * w;
                    bw += w;
                }
            }
            if (bw > 0.01f) {
                col += (bounce / bw) * rt_recv * 0.14f;
            }
        }

        // Short-range Screen-Space Reflections when HW RT is inactive
        if (!rt_on && rough < 0.26f) {
            float3 R = reflect(-V, N);
            float fresnel = 0.04f + 0.96f * pow(1.0f - ndv, 5.0f);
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
                    float sd = depth_tex.sample(kDepthNearestSamp, suv);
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

    // Hardware Ray Tracing (Metal 3 TLAS inline RayQuery): decoupled linear multi-bounce diffuse GI + physical Fresnel specular
    if (rt_on) {
        if (rt_decoupled) {
            if (((flags & 512u) != 0u) || ((flags & 1048576u) != 0u)) {
                float3 rt_gi_rad = max(rt_tex.sample(linear_samp, uv).rgb, float3(0.0f));
                // Strictly physical linear multi-bounce GI + energy-conserving rough-dielectric local specular (#93):
                // - Conductors have ZERO Lambertian diffuse bounce: only rough conductors (rough >= 0.35) receive
                //   energy-conserving rough-specular RT reflection (exact 0 for black metal, zero double-count on glossy metal!).
                // - Dielectrics use pure linear Lambertian reflectance rt_recv (L_o = rho * E_i, zero chroma distortion!)
                //   plus Karis GGX hemisphere rough-dielectric Fresnel reflection of local bounce radiance (complementary
                //   to sky_occ_rt so occluded shaded surfaces replace missing sky IBL with local bounced reflections!).
                if (is_conductor) {
                    float cond_rough_w = smoothstep(0.06f, 0.35f, rough) * 0.17f * mix(0.55f, 1.0f, ao) * mix(0.65f, 1.0f, clamp(rt_ao_raw, 0.0f, 1.0f));
                    col += rt_gi_rad * rt_recv * cond_rough_w;
                } else {
                    float rt_ao_c = clamp(rt_ao_raw, 0.0f, 1.0f);
                    // Multi-bounce visibility: sideways bounce under awnings/archways while keeping tight crevices grounded
                    float cavity_vis = smoothstep(0.0f, 0.48f, rt_ao_c);
                    float occ_local = clamp(1.0f - sky_occ_rt, 0.0f, 1.0f);
                    // Physical GGX rough-dielectric specular handoff (exact complement to gloss_w=1-smoothstep(0.06,0.35,rough)):
                    // satin/painted surfaces reflect warm local bounce; dead-matte plaster/stone decays smoothly with roughness!
                    float rough_handoff = smoothstep(0.06f, 0.35f, rough);
                    float matte_atten = clamp(1.0f - 0.55f * rough, 0.35f, 1.0f);
                    // Energy-conserving linear Lambertian diffuse GI: refracted fraction (1 - F) * rho * E_i (zero chroma shift!)
                    float bounce_gain = 0.23f * mix(0.62f, 1.0f, ao) * mix(0.42f, 1.0f, cavity_vis);
                    col += rt_gi_rad * rt_recv * ((float3(1.0f) - diel_fresnel) * bounce_gain);
                    // Microfacet grazing self-occlusion G1(v) prevents bright grazing cornice streaks while keeping shaded contrast crisp
                    float rough_spec_w = rough_handoff * matte_atten * mix(0.24f, 1.0f, ndv)
                                       * mix(0.26f, 1.0f, cavity_vis) * (0.15f + 2.15f * occ_local) * mix(0.58f, 1.0f, ao);
                    col += rt_gi_rad * diel_fresnel * rough_spec_w;
                }
            }
            float gloss_w = 1.0f - smoothstep(0.06f, 0.35f, rough);
            if (gloss_w > 0.001f) {
                float3 spec_refl = has_mirror_override ? mirror_override_rgb : max(ra.rgb, float3(0.0f));
                // Physical specular reflectance: conductors tint by metallic F0*brdf (exact 0 for black metal);
                // dielectrics use achromatic Schlick-roughness Fresnel F0=0.04 (zero diffuse albedo tinting or dark-dielectric dimming!)
                float3 spec_recv = is_conductor ? rt_recv : diel_fresnel;
                // Keep RT specular scale constant on lit geometry hits; sky-miss radiance scales linearly by sky_norm.
                const float rt_spec_scale = 0.65866667f;
                col += spec_refl * spec_recv * (gloss_w * rt_spec_scale * mix(0.75f, 1.0f, sky_occ_rt));
            }
        } else {
            float3 legacy_recv = is_conductor ? rt_recv : mix(diel_fresnel, rt_recv, clamp(rough * 0.85f, 0.15f, 0.90f));
            float rt_scale = (((flags & 512u) != 0u) || ((flags & 1048576u) != 0u))
                ? (0.46f * mix(0.55f, 1.0f, ao) * mix(0.55f, 1.0f, sky_occ_rt))
                : clamp((1.0f - rough) * 0.42f, 0.04f, 0.36f);
            col += max(rt_legacy.rgb, float3(0.0f)) * legacy_recv * rt_scale;
        }
    }

    // 3D Froxel Volumetric Fog (Light Shafts / God Rays, r.VolumetricFog.Froxels=1)
    if ((flags & 128u) != 0u) {
        float dist_m = clamp(cam_d * 0.01f, 0.5f, 200.0f);
        float z_slice = clamp(log2(dist_m / 0.5f) / log2(200.0f / 0.5f), 0.01f, 0.99f);
        float4 fv = froxel_accum_tex.sample(linear_samp, float3(uv, z_slice));
        col = col * mix(1.0f, clamp(fv.a, 0.0f, 1.0f), 0.62f) + max(fv.rgb, float3(0.0f)) * 0.62f;
    }

    return float4(col, hdr.a);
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
                                   texture2d<float> rt_recv_tex [[texture(7)]],
                                   texture2d<float> rt_refl_ao_tex [[texture(8)]],
                                   sampler linear_samp [[sampler(0)]]) {
    return EvaluateVioGiCompositeCore(in.uv, in.position.xy, frame, sdf_u, hdr_tex, normal_rough_tex, depth_tex,
                                      gtao_tex, sdf_tex, rt_tex, froxel_accum_tex, rt_recv_tex,
                                      rt_refl_ao_tex, linear_samp, false, float3(0.0f));
}

// Compute-stage VioGI + RT composite: shares Apple Silicon's compute RT stack pool (avoids +1.18 GB fragment RT pool!)
// and writes directly to hdr_lit_tex_ without render-pass tile setup overhead.
kernel void viogi_composite_kernel(
    constant GpuFrameConstants& frame             [[buffer(0)]],
    constant SdfGiUniforms& sdf_u                 [[buffer(1)]],
    texture2d<float, access::sample> hdr_tex      [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex [[texture(1)]],
    depth2d<float, access::sample> depth_tex      [[texture(2)]],
    texture2d<float, access::sample> gtao_tex     [[texture(3)]],
    texture3d<float, access::sample> sdf_tex      [[texture(4)]],
    texture2d<float, access::sample> rt_tex       [[texture(5)]],
    texture3d<float, access::sample> froxel_accum_tex [[texture(6)]],
    texture2d<float, access::sample> rt_recv_tex  [[texture(7)]],
    texture2d<float, access::sample> rt_refl_ao_tex [[texture(8)]],
    texture2d<float, access::write> out_hdr_lit   [[texture(11)]],
    sampler linear_samp                           [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_hdr_lit.get_width();
    uint h = out_hdr_lit.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 frag_xy = float2(gid) + 0.5f;
    float2 uv = frag_xy / float2(float(w), float(h));
    float4 res = EvaluateVioGiCompositeCore(uv, frag_xy, frame, sdf_u, hdr_tex, normal_rough_tex, depth_tex,
                                            gtao_tex, sdf_tex, rt_tex, froxel_accum_tex, rt_recv_tex,
                                            rt_refl_ao_tex, linear_samp, false, float3(0.0f));
    out_hdr_lit.write(res, gid);
}

#if __METAL_VERSION__ >= 300
kernel void viogi_composite_rt_kernel(
    constant GpuFrameConstants& frame                         [[buffer(0)]],
    constant SdfGiUniforms& sdf_u                             [[buffer(1)]],
    constant uint4& rt_meta_info                              [[buffer(2)]], // x = meta_cnt, y = max_refl_bounces
    raytracing::instance_acceleration_structure rt_tlas       [[buffer(3)]],
    device const GpuRtInstanceMeta* rt_inst_meta              [[buffer(4)]],
    device const GpuRtInstanceGeom* rt_inst_geom              [[buffer(5)]],
    texture2d<float, access::sample> hdr_tex                  [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex         [[texture(1)]],
    depth2d<float, access::sample> depth_tex                  [[texture(2)]],
    texture2d<float, access::sample> gtao_tex                 [[texture(3)]],
    texture3d<float, access::sample> sdf_tex                  [[texture(4)]],
    texture2d<float, access::sample> rt_tex                   [[texture(5)]],
    texture3d<float, access::sample> froxel_accum_tex         [[texture(6)]],
    texture2d<float, access::sample> rt_recv_tex              [[texture(7)]],
    texture2d<float, access::sample> rt_refl_ao_tex           [[texture(8)]],
    depth2d_array<float, access::sample> shadow_arr           [[texture(9)]],
    texturecube<float, access::sample> sky_ibl_cubemap        [[texture(10)]],
    texture2d<float, access::write> out_hdr_lit               [[texture(11)]],
    sampler linear_samp                                       [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_hdr_lit.get_width();
    uint h = out_hdr_lit.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 frag_xy = float2(gid) + 0.5f;
    float2 uv = frag_xy / float2(float(w), float(h));
    bool has_mirror = false;
    float3 mirror_rgb = float3(0.0f);
    float d = depth_tex.sample(kDepthNearestSamp, uv);
    float4 nr = normal_rough_tex.sample(linear_samp, uv);
    if (d < 0.9998f && nr.a > 0.001f && nr.a < 0.06f && sdf_u.bounds_max.w > 1.5f) {
        float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
        float3 N = normalize(nr.xyz * 2.0f - 1.0f);
        float3 V = normalize(frame.camera_pos.xyz - P);
        float3 R = reflect(-V, N);
        mirror_rgb = TraceSharpSpecularReflectionMsl(
            P, N, R, nr.a, frame, rt_tlas, rt_inst_meta, rt_inst_geom, rt_meta_info.x,
            hdr_tex, depth_tex, shadow_arr, sky_ibl_cubemap, linear_samp, true, max(rt_meta_info.y, 1u));
        has_mirror = true;
    }
    float4 res = EvaluateVioGiCompositeCore(uv, frag_xy, frame, sdf_u, hdr_tex, normal_rough_tex, depth_tex,
                                            gtao_tex, sdf_tex, rt_tex, froxel_accum_tex, rt_recv_tex,
                                            rt_refl_ao_tex, linear_samp, has_mirror, mirror_rgb);
    out_hdr_lit.write(res, gid);
}
#endif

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
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]])
{
    // SIMD-parallel prefix sum & reduction across 64 histogram bins (Issue #69)
    threadgroup uint sg_totals[4];
    threadgroup float sg_lsum[4];
    threadgroup float sg_wsum[4];
    if (tid < 4u) {
        sg_totals[tid] = 0u;
        sg_lsum[tid] = 0.0f;
        sg_wsum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < 64u) ? atomic_exchange_explicit(&global_hist[tid], 0u, memory_order_relaxed) : 0u;
    uint local_pref = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    if (simd_is_first() && simd_gid < 4u) {
        sg_totals[simd_gid] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_cnt = min(max(num_sg, 1u), 4u);
    uint prev_sg = 0u;
    for (uint s = 0u; s < simd_gid; ++s) prev_sg += sg_totals[s];
    uint total = 0u;
    for (uint s = 0u; s < sg_cnt; ++s) total += sg_totals[s];
    uint accum = prev_sg + local_pref;

    float my_l = 0.0f;
    float my_w = 0.0f;
    if (tid < 64u && total > 0u) {
        uint lo_cut = uint(float(total) * 0.20f);
        uint hi_cut = uint(float(total) * 0.88f);
        uint s0 = max(accum, lo_cut);
        uint s1 = min(accum + c, hi_cut);
        if (s1 > s0) {
            float cnt = float(s1 - s0);
            float bin_log2 = -6.0f + (float(tid) + 0.5f) * (12.0f / 64.0f);
            my_l = bin_log2 * cnt;
            my_w = cnt;
        }
    }
    float sg_l = simd_sum(my_l);
    float sg_w = simd_sum(my_w);
    if (simd_is_first() && simd_gid < 4u) {
        sg_lsum[simd_gid] = sg_l;
        sg_wsum[simd_gid] = sg_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float prev_exp = exposure_state[0].x;
        if (!(prev_exp > 0.1f && prev_exp < 10.0f)) prev_exp = 1.0f;
        if (total > 0u) {
            float l_sum = 0.0f;
            float w_sum = 0.0f;
            for (uint s = 0u; s < sg_cnt; ++s) {
                l_sum += sg_lsum[s];
                w_sum += sg_wsum[s];
            }
            float avg_log2 = (w_sum > 0.0f) ? (l_sum / w_sum) : -1.5f;
            float avg_luma = exp2(avg_log2);
            const float target_key = 0.233f;
            // Stevens psychophysical partial eye adaptation (0.72 exponent): sunlit vistas remain naturally brighter
            // than shaded alleys instead of flattening every scene to an identical mean grey.
            float target_exp = clamp(pow(target_key / max(avg_luma, 0.031f), 0.72f), 0.45f, 3.20f);
            bool snap = ((uint(frame.jitter_params.w) & 262144u) != 0u) || (exposure_state[0].w < 0.5f);
            float dt = (frame.gi_sh[0].w > 1e-4f) ? clamp(frame.gi_sh[0].w, 1.0f / 240.0f, 0.25f) : (1.0f / 60.0f);
            float alpha = snap ? 1.0f : (1.0f - exp(-dt * 25.846974f));
            float adapted = mix(prev_exp, target_exp, alpha);
            exposure_state[0] = float4(adapted, avg_luma, target_exp, float(total));
        } else {
            exposure_state[0] = float4(prev_exp, 0.194f, prev_exp, 0.0f);
        }
    }
}

// ============================================================================
// Pass 5: Multi-Pass Dual-Kawase HDR Bloom (fp16 ALU for Apple Silicon, Issue #69)
// ============================================================================
fragment half4 bloom_threshold_fs(FullscreenVSOut in [[stage_in]],
                                  constant GpuFrameConstants& frame [[buffer(0)]],
                                  device const float4* exposure_buf [[buffer(1)]],
                                  texture2d<half> hdr_tex [[texture(0)]],
                                  sampler linear_samp [[sampler(0)]]) {
    uint flags = uint(frame.jitter_params.w);
    half auto_exp = ((flags & 32u) != 0u) ? half(clamp(exposure_buf[0].x, 0.40f, 3.58f)) : 1.0h;
    half exp_mul = half(exp2(clamp(frame.sky_color.w, -2.0f, 2.5f) * 0.65f)) * auto_exp;
    half3 c = hdr_tex.sample(linear_samp, in.uv).rgb * exp_mul;
    half luma = dot(c, half3(0.2126h, 0.7152h, 0.0722h));
    half contrib = max(luma - 1.15h, 0.0h);
    return half4(c * (contrib / max(luma, 1e-4h)), 1.0h);
}

static inline half KarisWeightMsl(half3 c) {
    half l = dot(c, half3(0.2126h, 0.7152h, 0.0722h));
    return 1.0h / (1.0h + l);
}

fragment half4 bloom_down_fs(FullscreenVSOut in [[stage_in]],
                             texture2d<half> src_tex [[texture(0)]],
                             sampler linear_samp [[sampler(0)]]) {
    float2 hp = 0.5f / max(float2(src_tex.get_width(), src_tex.get_height()), float2(1.0f));
    half3 c0 = src_tex.sample(linear_samp, in.uv).rgb;
    half3 c1 = src_tex.sample(linear_samp, in.uv - hp).rgb;
    half3 c2 = src_tex.sample(linear_samp, in.uv + hp).rgb;
    half3 c3 = src_tex.sample(linear_samp, in.uv + float2(hp.x, -hp.y)).rgb;
    half3 c4 = src_tex.sample(linear_samp, in.uv - float2(hp.x, -hp.y)).rgb;
    half w0 = KarisWeightMsl(c0) * 4.0h;
    half w1 = KarisWeightMsl(c1);
    half w2 = KarisWeightMsl(c2);
    half w3 = KarisWeightMsl(c3);
    half w4 = KarisWeightMsl(c4);
    half3 sum = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4;
    half wsum = max(w0 + w1 + w2 + w3 + w4, 1e-4h);
    return half4(sum / wsum, 1.0h);
}

fragment half4 bloom_up_fs(FullscreenVSOut in [[stage_in]],
                           texture2d<half> lo_tex [[texture(0)]],
                           texture2d<half> hi_tex [[texture(1)]],
                           sampler linear_samp [[sampler(0)]]) {
    float2 hp = 0.5f / max(float2(lo_tex.get_width(), lo_tex.get_height()), float2(1.0f));
    half3 sum = lo_tex.sample(linear_samp, in.uv + float2(-hp.x * 2.0f, 0.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(-hp.x, hp.y)).rgb * 2.0h;
    sum += lo_tex.sample(linear_samp, in.uv + float2(0.0f, hp.y * 2.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(hp.x, hp.y)).rgb * 2.0h;
    sum += lo_tex.sample(linear_samp, in.uv + float2(hp.x * 2.0f, 0.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(hp.x, -hp.y)).rgb * 2.0h;
    sum += lo_tex.sample(linear_samp, in.uv + float2(0.0f, -hp.y * 2.0f)).rgb;
    sum += lo_tex.sample(linear_samp, in.uv + float2(-hp.x, -hp.y)).rgb * 2.0h;
    half3 hi = hi_tex.sample(linear_samp, in.uv).rgb;
    return half4(mix(hi, sum * half(1.0f / 12.0f), 0.55h), 1.0h);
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

static inline float4 EvaluatePostAndTonemap(
    float3 resolved,
    float2 uv,
    float2 ndc,
    float2 frag_xy,
    float d,
    float2 mv,
    float2 texel,
    constant GpuFrameConstants& frame,
    device const float4* exposure_buf,
    texture2d<float> cur_hdr_tex,
    texture2d<float> bloom_tex,
    sampler linear_samp)
{
    uint flags = uint(frame.jitter_params.w);

    // Optional Bokeh Depth-of-Field (zero-cost skip when disabled)
    if (frame.pp_dof_mb.z > 0.001f && frame.pp_dof_mb.x > 1.0f && d < 0.9998f) {
        float3 wp = ReconstructWorldPos(uv, d, frame);
        float cam_dist = length(wp - frame.camera_pos.xyz);
        float region = max(frame.pp_dof_mb.y, 10.0f);
        float coc = clamp((abs(cam_dist - frame.pp_dof_mb.x) - region * 0.25f) / region, 0.0f, 1.0f) * frame.pp_dof_mb.z;
        if (coc > 0.02f) {
            float rad_px = coc * 7.0f;
            const float2 taps[8] = {
                float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
                float2(0.707f, 0.707f), float2(-0.707f, 0.707f), float2(0.707f, -0.707f), float2(-0.707f, -0.707f)
            };
            float3 accum = resolved;
            for (int i = 0; i < 8; ++i) {
                float2 suv = clamp(uv + taps[i] * rad_px * texel, float2(0.001f), float2(0.999f));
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
            float2 suv = clamp(uv - blur_v * (float(i) * 0.333f), float2(0.001f), float2(0.999f));
            mb += cur_hdr_tex.sample(linear_samp, suv).rgb;
        }
        resolved = mb * 0.25f;
    }

    // Optional Radial Chromatic Aberration (zero-cost skip when disabled)
    if (frame.pp_grade.x > 0.001f) {
        float2 ca_off = ndc * frame.pp_grade.x * 0.006f;
        float r_ch = cur_hdr_tex.sample(linear_samp, clamp(uv + ca_off, float2(0.001f), float2(0.999f))).r;
        float b_ch = cur_hdr_tex.sample(linear_samp, clamp(uv - ca_off, float2(0.001f), float2(0.999f))).b;
        resolved = float3(mix(resolved.r, r_ch, 0.65f), resolved.g, mix(resolved.b, b_ch, 0.65f));
    }

    float auto_exp = ((flags & 32u) != 0u) ? clamp(exposure_buf[0].x, 0.40f, 3.58f) : 1.0f;
    float exp_mul = exp2(clamp(frame.sky_color.w, -2.0f, 2.5f) * 0.65f) * auto_exp;
    float3 lit = resolved * exp_mul;

    float bloom_amt = clamp(frame.post_params.y, 0.0f, 1.5f);
    if (((flags & 4u) != 0u) && bloom_amt > 1e-3f) {
        float3 bloom = bloom_tex.sample(linear_samp, uv).rgb;
        lit += bloom * (bloom_amt * 0.16f);
    }

    half3 col = half3(ACESFilm(lit) * frame.scene_tint.rgb);

    // Color Grading: Saturation & Contrast (exact no-op when default 1.0)
    half sat = (frame.pp_grade.y > 0.001f) ? half(frame.pp_grade.y) : 1.0h;
    half contrast = (frame.pp_grade.z > 0.001f) ? half(frame.pp_grade.z) : 1.0h;
    if (abs(sat - 1.0h) > 1e-3h) {
        half luma = dot(col, half3(0.2126h, 0.7152h, 0.0722h));
        col = mix(half3(luma), col, sat);
    }
    if (abs(contrast - 1.0h) > 1e-3h) {
        col = clamp((col - 0.5h) * contrast + 0.5h, 0.0h, 1.0h);
    }

    half vig_strength = half(clamp(frame.post_params.x, 0.0f, 0.65f));
    if (vig_strength > 1e-3h) {
        half r2 = half(dot(ndc, ndc));
        col *= clamp(1.0h - r2 * vig_strength * 0.28h, 0.45h, 1.0h);
    }

    // Optional Film Grain
    if (frame.pp_grade.w > 0.001f) {
        half n = half(fract(sin(dot(frag_xy + frame.camera_pos.w * 60.0f, float2(12.9898f, 78.233f))) * 43758.5453f));
        col = clamp(col + (n - 0.5h) * half(frame.pp_grade.w * 0.08f), 0.0h, 1.0h);
    }

    // Optional Camera Fade
    if (frame.pp_fade_sss.x > 0.001f) {
        col = mix(col, half3(frame.pp_fade_color.rgb), half(clamp(frame.pp_fade_sss.x, 0.0f, 1.0f)));
    }

    return float4(LinearToSRGB(float3(col)), 1.0f);
}

// 5-Tap Catmull-Rom Bicubic TAA History Filter (eliminates bilinear generational blur during camera motion)
static inline float3 SampleTextureCatmullRom(texture2d<float> tex, sampler linear_samp, float2 uv, float2 tex_size) {
    float2 inv_size = 1.0f / max(tex_size, float2(1.0f));
    float2 pos = uv * tex_size;
    float2 tc1 = floor(pos - 0.5f) + 0.5f;
    float2 f = pos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 off12 = w2 / max(w12, float2(1e-4f));

    float2 tc0 = clamp((tc1 - 1.0f) * inv_size, float2(0.0005f), float2(0.9995f));
    float2 tc3 = clamp((tc1 + 2.0f) * inv_size, float2(0.0005f), float2(0.9995f));
    float2 tc12 = clamp((tc1 + off12) * inv_size, float2(0.0005f), float2(0.9995f));

    float3 s0 = tex.sample(linear_samp, float2(tc12.x, tc0.y)).rgb * (w12.x * w0.y);
    float3 s1 = tex.sample(linear_samp, float2(tc0.x,  tc12.y)).rgb * (w0.x  * w12.y);
    float3 s2 = tex.sample(linear_samp, float2(tc12.x, tc12.y)).rgb * (w12.x * w12.y);
    float3 s3 = tex.sample(linear_samp, float2(tc3.x,  tc12.y)).rgb * (w3.x  * w12.y);
    float3 s4 = tex.sample(linear_samp, float2(tc12.x, tc3.y)).rgb * (w12.x * w3.y);
    float wnorm = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max((s0 + s1 + s2 + s3 + s4) / max(wnorm, 1e-4f), float3(0.0f));
}

static inline float3 ClipToYCoCgAABB(float3 aabb_min, float3 aabb_max, float3 center, float3 q) {
    float3 dir = q - center;
    float3 extents = max(0.5f * (aabb_max - aabb_min), float3(1e-5f));
    float3 t = abs(dir) / extents;
    float max_t = max(t.x, max(t.y, t.z));
    return (max_t > 1.0f) ? (center + dir / max_t) : q;
}

static inline float3 KarisToneMapMsl(float3 c) {
    float3 cc = max(c, float3(0.0f));
    float luma = dot(cc, float3(0.2126f, 0.7152f, 0.0722f));
    return cc / (1.0f + luma);
}

static inline float3 KarisInvToneMapMsl(float3 c) {
    float3 cc = max(c, float3(0.0f));
    float luma = dot(cc, float3(0.2126f, 0.7152f, 0.0722f));
    return cc / max(1.0f - luma, 1e-4f);
}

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
    float2 tex_size = max(float2(cur_hdr_tex.get_width(), cur_hdr_tex.get_height()), float2(1.0f));
    float2 texel = 1.0f / tex_size;
    float d = depth_tex.sample(kDepthNearestSamp, in.uv);
    // Phase 2 TSR-Class VioTAA: 3x3 closest-depth velocity dilation + depth-edge detection
    float d_min = d;
    float d_max = d;
    float2 best_uv = in.uv;
    float d_l = d, d_r = d, d_u = d, d_dn = d;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 nuv = clamp(in.uv + float2(dx, dy) * texel, float2(0.001f), float2(0.999f));
            float nd = depth_tex.sample(kDepthNearestSamp, nuv);
            if (nd < d_min) { d_min = nd; best_uv = nuv; }
            d_max = max(d_max, nd);
            if (dx == -1 && dy == 0) d_l = nd;
            if (dx ==  1 && dy == 0) d_r = nd;
            if (dx ==  0 && dy == -1) d_u = nd;
            if (dx ==  0 && dy ==  1) d_dn = nd;
        }
    }
    // Second-order depth Laplacian: ~0 on smooth tilted planes, high on true thin-edge silhouettes!
    float d_lap = abs(d_l + d_r - 2.0f * d) + abs(d_u + d_dn - 2.0f * d);
    float depth_edge = smoothstep(0.0008f, 0.0055f, d_lap);
    float2 prev_uv = in.uv;
    float reproj_d = d;
    if (d_min < 0.9998f) {
        float3 wp = ReconstructWorldPos(best_uv, d_min, frame);
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp, frame);
        float inv_w = 1.0f / max(abs(prev_clip.w), 1e-4f);
        float2 prev_best_uv = prev_clip.xy * inv_w * float2(0.5f, -0.5f) + 0.5f;
        prev_uv = in.uv + (prev_best_uv - best_uv);
        if (d < 0.9998f) {
            float4 c_prev_clip = ProjectWorldPosPrevCameraRelative(ReconstructWorldPos(in.uv, d, frame), frame);
            reproj_d = c_prev_clip.z / max(abs(c_prev_clip.w), 1e-4f);
        } else {
            reproj_d = prev_clip.z * inv_w;
        }
    }
    float2 mv = in.uv - prev_uv;

    uint flags = uint(frame.jitter_params.w);
    float taa_blend = ((flags & 8u) != 0u && ((flags & 262144u) == 0u)) ? clamp(frame.jitter_params.z, 0.0f, 0.90f) : 0.0f;
    if (taa_blend > 0.01f) {
        if (prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
            float3 cur_tm = KarisToneMapMsl(cur);
            float3 cur_ycc = RgbToYCoCg(cur_tm);
            // Anti-flicker Karis luminance-weighted 3x3 neighborhood moments
            float3 m1 = float3(0.0f);
            float3 m2 = float3(0.0f);
            float w_sum = 0.0f;
            float3 cross_sum = float3(0.0f);
            float3 min_tm = cur_tm;
            float3 max_tm = cur_tm;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float3 rgb = (dx == 0 && dy == 0)
                        ? cur
                        : cur_hdr_tex.sample(linear_samp, clamp(in.uv + float2(dx, dy) * texel, float2(0.001f), float2(0.999f))).rgb;
                    float3 tm = KarisToneMapMsl(rgb);
                    min_tm = min(min_tm, tm);
                    max_tm = max(max_tm, tm);
                    if ((abs(dx) + abs(dy)) == 1) cross_sum += tm;
                    float luma = dot(max(rgb, float3(0.0f)), float3(0.2126f, 0.7152f, 0.0722f));
                    float w = 1.0f / (1.0f + max(luma - 1.0f, 0.0f) * 0.65f);
                    float3 s = RgbToYCoCg(tm);
                    m1 += s * w;
                    m2 += (s * s) * w;
                    w_sum += w;
                }
            }
            float inv_wsum = 1.0f / max(w_sum, 1e-4f);
            float3 mu = m1 * inv_wsum;
            float3 sigma = sqrt(max(m2 * inv_wsum - mu * mu, float3(0.0f)));

            float mv_px = length(mv * tex_size);
            float motion_f = smoothstep(0.15f, 2.5f, mv_px);
            // Generous variance AABB when stationary for jitter supersampling; tight on moving thin edges to kill ghost trails
            float aabb_gamma = mix(1.40f, 0.80f, motion_f * max(depth_edge, 0.35f));
            float3 min_c = mu - sigma * aabb_gamma;
            float3 max_c = mu + sigma * aabb_gamma;

            // Nearest depth fetch + slope-aware disocclusion threshold (prevents false disocclusion on jittered foreground floors!)
            float prev_d = hist_hdr_tex.sample(kDepthNearestSamp, prev_uv).a;
            float depth_diff = abs(prev_d - reproj_d);
            float d_slope = max(abs(d_r - d_l), abs(d_dn - d_u));
            float disocc_hi = max(0.0022f, d_slope * 1.75f);
            float disocc_lo = disocc_hi * 0.30f;
            float disocc_weight = (depth_diff > disocc_hi) ? 0.0f : (1.0f - smoothstep(disocc_lo, disocc_hi, depth_diff));

            float3 hist_rgb = SampleTextureCatmullRom(hist_hdr_tex, linear_samp, prev_uv, tex_size);
            float3 hist_ycc = RgbToYCoCg(KarisToneMapMsl(hist_rgb));
            float3 clipped_tm = max(YCoCgToRgb(ClipToYCoCgAABB(min_c, max_c, mu, hist_ycc)), float3(0.0f));
            // Subtle anti-ringing CAS detail restore in Karis space (bounded by [min_tm, max_tm] -> 0 halos!)
            float cas_amt = mix(0.14f, 0.06f, depth_edge);
            float3 cur_sharp_tm = clamp(cur_tm + (cur_tm - cross_sum * 0.25f) * cas_amt, min_tm, max_tm);
            float vel_clamp = clamp(1.0f - mv_px * 0.045f, 0.14f, 1.0f);
            float hist_luma_diff = abs(hist_ycc.x - cur_ycc.x);
            float reactive = clamp(depth_edge * motion_f * 0.55f + smoothstep(0.18f, 0.55f, hist_luma_diff) * smoothstep(0.5f, 3.0f, mv_px) * 0.40f, 0.0f, 0.80f);
            float eff_blend = taa_blend * disocc_weight * vel_clamp * (1.0f - reactive);
            resolved = KarisInvToneMapMsl(mix(cur_sharp_tm, clipped_tm, eff_blend));
        }
    }

    TaaTonemapOut o;
    o.display_srgb = EvaluatePostAndTonemap(resolved, in.uv, in.ndc, in.position.xy, d, mv, texel,
                                            frame, exposure_buf, cur_hdr_tex, bloom_tex, linear_samp);
    o.taa_history = float4(resolved, d);
    return o;
}

// Single-RT tonemap entry point used when MetalFX Temporal Scaler handles TAA (Issue #72: skips allocating taa_hist_tex_)
fragment float4 tonemap_only_fs(FullscreenVSOut in [[stage_in]],
                                constant GpuFrameConstants& frame [[buffer(0)]],
                                device const float4* exposure_buf [[buffer(1)]],
                                texture2d<float> cur_hdr_tex [[texture(0)]],
                                depth2d<float> depth_tex [[texture(2)]],
                                texture2d<float> bloom_tex [[texture(3)]],
                                sampler linear_samp [[sampler(0)]]) {
    float3 cur = cur_hdr_tex.sample(linear_samp, in.uv).rgb;
    float2 texel = 1.0f / max(float2(cur_hdr_tex.get_width(), cur_hdr_tex.get_height()), float2(1.0f));
    float d = depth_tex.sample(kDepthNearestSamp, in.uv);
    float2 mv = float2(0.0f);
    if (d < 0.9998f && frame.pp_dof_mb.w > 0.001f) {
        float3 wp = ReconstructWorldPos(in.uv, d, frame);
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp, frame);
        float inv_w = 1.0f / max(abs(prev_clip.w), 1e-4f);
        float2 prev_uv = prev_clip.xy * inv_w * float2(0.5f, -0.5f) + 0.5f;
        mv = in.uv - prev_uv;
    }
    return EvaluatePostAndTonemap(cur, in.uv, in.ndc, in.position.xy, d, mv, texel,
                                  frame, exposure_buf, cur_hdr_tex, bloom_tex, linear_samp);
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
    texture3d<half, access::write> out_sh0       [[texture(1)]],
    texture3d<half, access::write> out_sh1       [[texture(2)]],
    texture3d<half, access::write> out_sh2       [[texture(3)]],
    texture3d<half, access::write> out_sh3       [[texture(4)]],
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
    if (gi.bounds_min.w > 0.5f) {
        float d0 = SampleGlobalSDF(sdf_tex, linear_samp, gi, probe_pos);
        if (d0 < 24.0f) {
            const float eps = 16.0f;
            float d1 = SampleGlobalSDF(sdf_tex, linear_samp, gi, probe_pos + float3( eps, -eps, -eps));
            float d2 = SampleGlobalSDF(sdf_tex, linear_samp, gi, probe_pos + float3(-eps, -eps,  eps));
            float d3 = SampleGlobalSDF(sdf_tex, linear_samp, gi, probe_pos + float3(-eps,  eps, -eps));
            float d4 = SampleGlobalSDF(sdf_tex, linear_samp, gi, probe_pos + float3( eps,  eps,  eps));
            float3 g = float3(d1 - d2 - d3 + d4, -d1 - d2 + d3 + d4, -d1 + d2 - d3 + d4);
            float glen = length(g);
            if (glen > 1e-4f) probe_pos += (g / glen) * clamp(24.0f - d0, 0.0f, 220.0f);
        }
    }

    float3 L_sun = normalize(frame.sun_dir.xyz);
    float sun_el_gi = clamp(L_sun.z, 0.0f, 1.0f);
    float3 sun_trans_gi = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_el_gi, 0.22f));
    float sky_i_gi = max(frame.sun_color.w, 0.0f);
    float sky_norm_gi = sky_i_gi * (1.0f / 1.8f);
    float3 sun_rad = sun_trans_gi * clamp(frame.sun_dir.w * 0.30f, 0.0f, 2.5f);
    float3 sky_rad = frame.sky_color.rgb * (sky_i_gi * 0.38f);
    float3 bounce_albedo = float3(0.36f, 0.37f, 0.38f);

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
                    float ratio = ldist / lrad;
                    float r2 = ratio * ratio;
                    float win = clamp(1.0f - r2 * r2, 0.0f, 1.0f);
                    float dist_m = ldist * 0.01f;
                    float att = (win * win) / (dist_m * dist_m + 0.35f * 0.35f);
                    float lndl = max(dot(n, ld / ldist), 0.0f);
                    float3 pl_b = bounce_albedo * frame.point_lights[li].color_inten.rgb *
                                  ((frame.point_lights[li].color_inten.w * 0.0005f) * att * lndl);
                    L_in += min(pl_b, float3(2.5f));
                }
            }
        } else {
            // Unoccluded sky / ground dome
            sky_hits += 1.0f;
            L_in = EvaluatePhysicalSkyRadiance(dir, frame, false, false) * (0.55f * sky_norm_gi);
        }

        const float w = 1.0f / float(kNumRays);
        sh0 += L_in * w;
        shx += L_in * (dir.x * w * 1.5f);
        shy += L_in * (dir.y * w * 1.5f);
        shz += L_in * (dir.z * w * 1.5f);
    }

    float sky_vis = sky_hits * (1.0f / float(kNumRays));
    uint3 tc = uint3(ix, iy, iz);
    out_sh0.write(half4(half3(sh0), half(sky_vis)), tc);
    out_sh1.write(half4(half3(shx), 0.0h), tc);
    out_sh2.write(half4(half3(shy), 0.0h), tc);
    out_sh3.write(half4(half3(shz), 0.0h), tc);
    if (gi.bounds_max.w > 0.5f) {
        uint base = gid * 4u;
        out_sh_probes[base + 0u] = float4(sh0, sky_vis);
        out_sh_probes[base + 1u] = float4(shx, 0.0f);
        out_sh_probes[base + 2u] = float4(shy, 0.0f);
        out_sh_probes[base + 3u] = float4(shz, 0.0f);
    }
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
    uint x0 = min(gid.x * 2u, sw - 1u);
    uint x1 = min(gid.x * 2u + 1u, sw - 1u);
    uint y0 = min(gid.y * 2u, sh - 1u);
    uint y1 = min(gid.y * 2u + 1u, sh - 1u);
    float d0 = src_mip.read(uint2(x0, y0)).r;
    float d1 = src_mip.read(uint2(x1, y0)).r;
    float d2 = src_mip.read(uint2(x0, y1)).r;
    float d3 = src_mip.read(uint2(x1, y1)).r;
    float max_d = max(max(d0, d1), max(d2, d3));
    // Issue #61: Conservative odd-dimension reduction covers the extra trailing row/column
    bool odd_x = ((sw & 1u) != 0u) && (gid.x + 1u == dw) && (sw > 1u);
    bool odd_y = ((sh & 1u) != 0u) && (gid.y + 1u == dh) && (sh > 1u);
    uint x2 = min(gid.x * 2u + 2u, sw - 1u);
    uint y2 = min(gid.y * 2u + 2u, sh - 1u);
    if (odd_x) {
        max_d = max(max_d, max(src_mip.read(uint2(x2, y0)).r, src_mip.read(uint2(x2, y1)).r));
    }
    if (odd_y) {
        max_d = max(max_d, max(src_mip.read(uint2(x0, y2)).r, src_mip.read(uint2(x1, y2)).r));
    }
    if (odd_x && odd_y) {
        max_d = max(max_d, src_mip.read(uint2(x2, y2)).r);
    }
    dst_mip.write(float4(max_d, 0.0f, 0.0f, 0.0f), gid);
}

// Issue #116: Conservative integer-cell Hi-Z occlusion test with explicit mip reads.
// Matches hiz_downsample_kernel's exact odd trailing row/column reduction (min(coord >> 1, dim_next - 1))
// and covers every intersecting depth cell (never skipping middle columns/rows between corners).
static inline bool TestSphereHiZOccludedMipReads(float3 wc, float wr,
                                                 float4x4 view_proj,
                                                 float3 camera_pos,
                                                 uint mip_count,
                                                 float depth_bias,
                                                 texture2d<float> hiz_tex) {
    float d_cam = length(wc - camera_pos);
    if (d_cam <= wr * 1.6f) return false;
    uint w0 = hiz_tex.get_width(0);
    uint h0 = hiz_tex.get_height(0);
    if (w0 == 0u || h0 == 0u) return false;

    float2 uv_min = float2(1e9f, 1e9f);
    float2 uv_max = float2(-1e9f, -1e9f);
    float min_ndc_z = 1.0f;
    for (int ci = 0; ci < 8; ++ci) {
        float3 corner = wc + float3(
            (ci & 1) ? wr : -wr,
            (ci & 2) ? wr : -wr,
            (ci & 4) ? wr : -wr);
        float4 cl = view_proj * float4(corner, 1.0f);
        if (cl.w <= 0.1f) return false;
        float inv_w = 1.0f / cl.w;
        float3 ndc = cl.xyz * inv_w;
        float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        min_ndc_z = min(min_ndc_z, ndc.z);
    }
    if (min_ndc_z <= 0.0f || min_ndc_z >= 1.0f) return false;
    if (uv_max.x < 0.0f || uv_min.x > 1.0f || uv_max.y < 0.0f || uv_min.y > 1.0f) return false;

    uv_min = clamp(uv_min, float2(0.0f), float2(1.0f));
    uv_max = clamp(uv_max, float2(0.0f), float2(1.0f));

    uint x0 = uint(clamp(int(floor(uv_min.x * float(w0))), 0, int(w0) - 1));
    uint y0 = uint(clamp(int(floor(uv_min.y * float(h0))), 0, int(h0) - 1));
    uint x1 = uint(clamp(int(floor(uv_max.x * float(w0))), 0, int(w0) - 1));
    uint y1 = uint(clamp(int(floor(uv_max.y * float(h0))), 0, int(h0) - 1));

    uint tex_mips = max(hiz_tex.get_num_mip_levels(), 1u);
    uint max_mip = min(max(mip_count, 1u), tex_mips) - 1u;
    uint mw = w0;
    uint mh = h0;
    uint mip = 0u;
    while ((x1 - x0 > 1u || y1 - y0 > 1u) && mip < max_mip) {
        ++mip;
        mw = max(1u, mw >> 1u);
        mh = max(1u, mh >> 1u);
        x0 = min(x0 >> 1u, mw - 1u);
        x1 = min(x1 >> 1u, mw - 1u);
        y0 = min(y0 >> 1u, mh - 1u);
        y1 = min(y1 >> 1u, mh - 1u);
    }

    float max_hiz = 0.0f;
    for (uint cy = y0; cy <= y1; ++cy) {
        for (uint cx = x0; cx <= x1; ++cx) {
            float d = hiz_tex.read(uint2(cx, cy), mip).r;
            if (d >= 0.9995f || min_ndc_z <= d + depth_bias) {
                return false;
            }
            max_hiz = max(max_hiz, d);
        }
    }
    return (max_hiz < 0.9995f && min_ndc_z > max_hiz + depth_bias);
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
    bool vis = false;
    if (mid < mparams.meshlet_count) {
        GpuMeshlet m = meshlets[mid];
        float max_s = mparams.lod_params.w;
        float3 world_c = (draw.model * float4(float3(m.bound_center), 1.0f)).xyz;
        float world_r = m.bound_radius * max_s;
        vis = true;

        // 1. 6-plane frustum sphere cull
        for (int p = 0; p < 6; ++p) {
            if (dot(mparams.frustum_planes[p].xyz, world_c) + mparams.frustum_planes[p].w < -world_r) {
                vis = false;
                break;
            }
        }

        // 2. Watertight Cluster-Group LOD DAG cut (or forced complete single LOD when cull_flags bit 2 is set)
        if (vis) {
            if ((mparams.cull_flags & 4u) != 0u) {
                if (uint(m.lod_level) != mparams.pad1) vis = false;
            } else {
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
                if (!(err_px <= thresh && parent_px > thresh)) vis = false;
            }
        }

        // 3. Normal-cone backface cull (Issue #71: wired when cull_flags bit 0 is set and det > 0)
        if (vis && ((mparams.cull_flags & 1u) != 0u) && m.cone_cutoff < 0.999f) {
            float det_sign = 1.0f;
            float3x3 nmat = ComputeNormalMatrix(draw.model, det_sign);
            if (det_sign > 0.0f) {
                float3 axis = normalize(nmat * float3(m.cone_axis));
                float3 to_c = world_c - frame.camera_pos.xyz;
                float dlen = length(to_c);
                if (dlen > world_r && dot(to_c, axis) >= m.cone_cutoff * dlen + world_r) {
                    vis = false;
                }
            }
        }

        // 4. Conservative Hi-Z Occlusion Cull against previous frame depth pyramid
        (void)nearest_samp;
        if (vis && mparams.hiz_enabled != 0u) {
            if (TestSphereHiZOccludedMipReads(world_c, world_r, frame.prev_view_proj,
                                              frame.camera_pos.xyz, mparams.hiz_mip_count,
                                              0.004f, hiz_tex)) {
                vis = false;
            }
        }
    }

    // 5. Lock-free SIMD-ballot compaction (1 global atomic per 32-lane SIMD group, Issue #69)
    uint v_u = vis ? 1u : 0u;
    uint lane_off = simd_prefix_exclusive_sum(v_u);
    uint simd_cnt = simd_sum(v_u);
    uint base_slot = 0u;
    if (simd_is_first() && simd_cnt > 0u) {
        base_slot = atomic_fetch_add_explicit(&visible_count_buf[0], simd_cnt, memory_order_relaxed);
        uint end_cnt = min(base_slot + simd_cnt, mparams.max_visible_meshlets);
        if (end_cnt > 0u) {
            atomic_fetch_max_explicit(&visible_count_buf[1], (end_cnt + 31u) >> 5u, memory_order_relaxed);
        }
    }
    base_slot = simd_broadcast_first(base_slot);
    if (vis) {
        uint slot = base_slot + lane_off;
        if (slot < mparams.max_visible_meshlets) {
            visible_ids[slot] = mid;
        }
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
    // Lock-free SIMD object stage (32 threads = 1 SIMD group on Apple Silicon, Issue #69)
    if ((mparams.cull_flags & 2u) != 0u) {
        uint vis_total = min(compacted_vis_count[0], mparams.max_visible_meshlets);
        uint idx = tg_id * 32u + tid;
        bool active = (idx < vis_total);
        uint slot = simd_prefix_exclusive_sum(active ? 1u : 0u);
        uint cnt = min(simd_sum(active ? 1u : 0u), 32u);
        if (active && slot < 32u) {
            payload.visible_meshlet_ids[slot] = compacted_vis_ids[idx];
        }
        if (simd_is_first()) {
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

        // 2. Watertight Screen-space LOD DAG cut (or forced complete single LOD when cull_flags bit 2 is set)
        if (visible) {
            if ((mparams.cull_flags & 4u) != 0u) {
                if (uint(m.lod_level) != mparams.pad1) visible = false;
            } else {
                float lod_dist = (mparams.object_bound.w > 0.0f && mparams.object_bound.w < 2500.0f)
                    ? max(length(mparams.object_bound.xyz - frame.camera_pos.xyz) - mparams.object_bound.w, 1.0f)
                    : max(length(world_c - frame.camera_pos.xyz) - world_r, 1.0f);
                float proj = mparams.lod_params.y;
                float err_px = (m.lod_error * max_s * proj) / lod_dist;
                float parent_px = (m.parent_error >= 1e20f) ? 1e30f : ((m.parent_error * max_s * proj) / lod_dist);
                float thresh = mparams.lod_params.x;
                if (!(err_px <= thresh && parent_px > thresh)) visible = false;
            }
        }

        // 3. Normal-cone backface cull (only when single-sided and positive determinant)
        if (visible && ((mparams.cull_flags & 1u) != 0u) && m.cone_cutoff < 0.999f) {
            float det_sign = 1.0f;
            float3x3 nmat = ComputeNormalMatrix(draw.model, det_sign);
            if (det_sign > 0.0f) {
                float3 axis = normalize(nmat * float3(m.cone_axis));
                float3 to_c = world_c - frame.camera_pos.xyz;
                float dlen = length(to_c);
                if (dlen > world_r && dot(to_c, axis) >= m.cone_cutoff * dlen + world_r) {
                    visible = false;
                }
            }
        }

        // 4. Conservative Hi-Z Occlusion Cull against previous frame depth pyramid
        (void)nearest_samp;
        if (visible && mparams.hiz_enabled != 0u) {
            if (TestSphereHiZOccludedMipReads(world_c, world_r, frame.prev_view_proj,
                                              frame.camera_pos.xyz, mparams.hiz_mip_count,
                                              0.004f, hiz_tex)) {
                visible = false;
            }
        }
    }

    uint slot = simd_prefix_exclusive_sum(visible ? 1u : 0u);
    uint cnt = min(simd_sum(visible ? 1u : 0u), 32u);
    if (visible && slot < 32u) {
        payload.visible_meshlet_ids[slot] = mid;
    }
    if (simd_is_first()) {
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

    float3x3 nmat = ComputeNormalMatrix(draw.model);
    if (tid < vcnt) {
        uint global_vi = meshlet_vertices[m.vertex_offset + tid];
        GpuVertex v = vertices[global_vi];
        float3 local_pos = float3(v.pos);
        float4 wp = draw.model * float4(local_pos, 1.0f);
        float4 clip = ProjectModelVertexCurrCameraRelative(draw.model, local_pos, frame);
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
// Issues #65 & #69: Exact 8-corner world AABB + 4x4x4=64 threadgroup light staging
// ============================================================================
kernel void clustered_light_cull_kernel(
    constant GpuFrameConstants& frame            [[buffer(0)]],
    device const GpuClusteredLight* lights       [[buffer(1)]],
    constant uint4& light_info                   [[buffer(2)]], // x = light_count
    device uint2* out_cluster_grid               [[buffer(3)]],
    device uint* out_cluster_indices             [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const bool in_bounds = (gid.x < 16u && gid.y < 9u && gid.z < 24u);
    uint cidx = in_bounds ? ((gid.z * 9u + gid.y) * 16u + gid.x) : 0u;
    uint base_off = cidx * 32u;
    uint lcnt = min(light_info.x, 1024u);

    // Exact 8-corner world-space AABB from all 4 tile frustum corner rays at [d0_cm, d1_cm]
    float3 aabb_min = float3( 1e30f);
    float3 aabb_max = float3(-1e30f);
    if (in_bounds) {
        float2 uv0 = float2(float(gid.x) / 16.0f, float(gid.y) / 9.0f);
        float2 uv1 = float2(float(gid.x + 1u) / 16.0f, float(gid.y + 1u) / 9.0f);
        float d0_cm = 50.0f * pow(1000.0f, float(gid.z) / 24.0f);
        float d1_cm = 50.0f * pow(1000.0f, float(gid.z + 1u) / 24.0f);
        const float2 corners[4] = {
            float2(uv0.x, uv0.y), float2(uv1.x, uv0.y),
            float2(uv0.x, uv1.y), float2(uv1.x, uv1.y)
        };
        for (int ci = 0; ci < 4; ++ci) {
            float3 far_w = ReconstructWorldPos(corners[ci], 0.999f, frame);
            float3 ray_d = normalize(far_w - frame.camera_pos.xyz);
            float3 p0 = frame.camera_pos.xyz + ray_d * d0_cm;
            float3 p1 = frame.camera_pos.xyz + ray_d * d1_cm;
            aabb_min = min(aabb_min, min(p0, p1));
            aabb_max = max(aabb_max, max(p0, p1));
        }
    }

    // Cooperative 64-light threadgroup staging (4x4x4 = 64 threads/tg) cuts global bandwidth 64x
    threadgroup float4 tg_pos_rad[64];
    uint found = 0u;
    for (uint batch = 0u; batch < lcnt; batch += 64u) {
        uint li = batch + tid;
        if (tid < 64u) {
            tg_pos_rad[tid] = (li < lcnt) ? lights[li].pos_radius : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (in_bounds && found < 32u) {
            uint b_end = min(64u, lcnt - batch);
            for (uint j = 0u; j < b_end && found < 32u; ++j) {
                float4 pr = tg_pos_rad[j];
                float lr = max(pr.w, 1.0f);
                float3 closest = clamp(pr.xyz, aabb_min, aabb_max);
                float d2 = length_squared(pr.xyz - closest);
                if (d2 <= lr * lr) {
                    out_cluster_indices[base_off + found] = batch + j;
                    found++;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (in_bounds) {
        out_cluster_grid[cidx] = uint2(base_off, found);
    }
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

// Issue #66 & #69: Clean frustum-cull visibility counter (no no-op ICB) with SIMD aggregation
kernel void indirect_draw_cull_kernel(
    device const GpuIndirectDrawRecord* records  [[buffer(0)]],
    constant IndirectCullUniforms& cu            [[buffer(1)]],
    device atomic_uint* out_vis_count            [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    bool vis = false;
    if (gid < cu.record_count) {
        GpuIndirectDrawRecord rec = records[gid];
        float3 wc = (rec.model * float4(rec.bound_center_radius.xyz, 1.0f)).xyz;
        float sx = length(rec.model[0].xyz);
        float sy = length(rec.model[1].xyz);
        float sz = length(rec.model[2].xyz);
        float wr = rec.bound_center_radius.w * max(sx, max(sy, sz));
        vis = true;
        for (int p = 0; p < 6; ++p) {
            if (dot(cu.frustum_planes[p].xyz, wc) + cu.frustum_planes[p].w < -wr) {
                vis = false;
                break;
            }
        }
    }
    uint simd_vis = simd_sum(vis ? 1u : 0u);
    if (simd_is_first() && simd_vis > 0u) {
        atomic_fetch_add_explicit(out_vis_count, simd_vis, memory_order_relaxed);
    }
}

struct IndirectCullUniformsEx {
    float4   frustum_planes[6];
    float4x4 view_proj;
    float4   screen_dims; // x=w, y=h, z=hiz_mip_count, w=0
    uint     record_count;
    uint     hiz_enabled;
    uint     pad0; // hiz_refresh_groups_x for Phase-2 conditional Hi-Z rebuild
    uint     pad1; // hiz_refresh_groups_y for Phase-2 conditional Hi-Z rebuild
};

static inline bool TestSphereHiZOccluded(float3 wc, float wr,
                                         constant IndirectCullUniformsEx& cu,
                                         device const GpuFrameConstants* frame_ptr,
                                         texture2d<float, access::sample> hiz_tex,
                                         sampler hiz_samp) {
    (void)hiz_samp;
    return TestSphereHiZOccludedMipReads(wc, wr, cu.view_proj, frame_ptr->camera_pos.xyz,
                                         uint(max(cu.screen_dims.z, 1.0f)), 0.0025f, hiz_tex);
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
    device atomic_uint*                 phase2_args      [[buffer(10)]], // MTLDispatchThreadgroupsIndirectArguments
    texture2d<float, access::sample>    hiz_tex          [[texture(0)]],
    sampler                             hiz_samp         [[sampler(0)]],
    uint gid [[thread_position_in_grid]])
{
    bool in_range = (gid < cu.record_count);
    bool culled = false;
    bool hiz_occ = false;
    GpuIndirectDrawRecord rec;
    if (in_range) {
        rec = records[gid];
        float3 wc = rec.bound_center_radius.xyz;
        float wr = rec.bound_center_radius.w;
        if (wr > 0.0f) {
            for (int p = 0; p < 6; ++p) {
                if (dot(cu.frustum_planes[p].xyz, wc) + cu.frustum_planes[p].w < -wr) {
                    culled = true;
                    break;
                }
            }
            if (!culled && cu.hiz_enabled != 0u && TestSphereHiZOccluded(wc, wr, cu, frame_ptr, hiz_tex, hiz_samp)) {
                culled = true;
                hiz_occ = true;
            }
        }
    }

    // SIMD-ballot compaction for counters & Phase-2 occluded queue + indirect dispatch args (Issues #61 & #69)
    bool emitted = in_range && !culled;
    uint simd_emit = simd_sum(emitted ? 1u : 0u);
    uint simd_cull = simd_sum((in_range && culled) ? 1u : 0u);
    uint occ_lane_off = simd_prefix_exclusive_sum(hiz_occ ? 1u : 0u);
    uint simd_occ = simd_sum(hiz_occ ? 1u : 0u);
    uint occ_base = 0u;
    if (simd_is_first()) {
        if (simd_emit > 0u) atomic_fetch_add_explicit(&out_counts[0], simd_emit, memory_order_relaxed);
        if (simd_cull > 0u) atomic_fetch_add_explicit(&out_counts[1], simd_cull, memory_order_relaxed);
        if (simd_occ > 0u) {
            occ_base = atomic_fetch_add_explicit(occluded_count, simd_occ, memory_order_relaxed);
            uint end_occ = min(occ_base + simd_occ, cu.record_count);
            if (end_occ > 0u) {
                atomic_fetch_max_explicit(&phase2_args[0], (end_occ + 63u) >> 6u, memory_order_relaxed);
                atomic_store_explicit(&phase2_args[1], 1u, memory_order_relaxed);
                atomic_store_explicit(&phase2_args[2], 1u, memory_order_relaxed);
            }
        }
    }
    occ_base = simd_broadcast_first(occ_base);
    if (hiz_occ) {
        uint slot = occ_base + occ_lane_off;
        if (slot < cu.record_count) occluded_indices[slot] = gid;
    }

    if (emitted) {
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
}

// Phase-2 Two-Phase Hi-Z Occlusion Re-Test Kernel: dispatched indirectly with phase2_args (0 threadgroups if no draws occluded!)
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
    device atomic_uint*                 hiz_refresh_args [[buffer(10)]], // Conditional 2nd Hi-Z mip0 refresh indirect args
    texture2d<float, access::sample>    hiz_tex          [[texture(0)]],
    sampler                             hiz_samp         [[sampler(0)]],
    uint tid [[thread_position_in_grid]])
{
    uint occ_n = min(atomic_load_explicit(occluded_count, memory_order_relaxed), cu.record_count);
    bool tested = false;
    bool rescued = false;
    uint gid = 0u;
    GpuIndirectDrawRecord rec;
    if (tid < occ_n) {
        gid = occluded_indices[tid];
        if (gid < cu.record_count) {
            tested = true;
            rec = records[gid];
            float3 wc = rec.bound_center_radius.xyz;
            float wr = rec.bound_center_radius.w;
            if (!(wr > 0.0f && cu.hiz_enabled != 0u && TestSphereHiZOccluded(wc, wr, cu, frame_ptr, hiz_tex, hiz_samp))) {
                rescued = true;
            }
        }
    }

    uint simd_tested = simd_sum(tested ? 1u : 0u);
    uint simd_rescued = simd_sum(rescued ? 1u : 0u);
    if (simd_is_first()) {
        if (simd_tested > 0u) atomic_fetch_add_explicit(&out_counts[3], simd_tested, memory_order_relaxed);
        if (simd_rescued > 0u) {
            atomic_fetch_add_explicit(&out_counts[2], simd_rescued, memory_order_relaxed);
            uint mw = uint(max(cu.screen_dims.x, 1.0f));
            uint mh = uint(max(cu.screen_dims.y, 1.0f));
            uint mip_cnt = min(uint(max(cu.screen_dims.z, 1.0f)), 16u);
            for (uint m = 0u; m < mip_cnt; ++m) {
                uint base = m * 3u;
                atomic_store_explicit(&hiz_refresh_args[base + 0u], (mw + 15u) >> 4u, memory_order_relaxed);
                atomic_store_explicit(&hiz_refresh_args[base + 1u], (mh + 15u) >> 4u, memory_order_relaxed);
                atomic_store_explicit(&hiz_refresh_args[base + 2u], 1u, memory_order_relaxed);
                mw = max(1u, mw >> 1u);
                mh = max(1u, mh >> 1u);
            }
        }
    }

    if (rescued) {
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
// Screen-Space Motion Vectors + MetalFX Reactive Mask Kernel (Per-Object Velocity + Camera Reprojection)
// ============================================================================
kernel void compute_motion_vectors_kernel(
    constant GpuFrameConstants& frame              [[buffer(0)]],
    constant uint4& mv_flags                       [[buffer(1)]], // x = has_object_vel_pass, y = write_reactive_mask
    depth2d<float, access::read> depth_tex         [[texture(0)]],
    texture2d<float, access::write> motion_tex     [[texture(1)]],
    texture2d<float, access::read> object_vel_tex  [[texture(2)]],
    texture2d<uint, access::read> actor_id_tex     [[texture(3)]],
    texture2d<float, access::write> reactive_tex   [[texture(4)]],
    texture2d<float, access::read> normal_rough_tex [[texture(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    (void)actor_id_tex;
    uint w = motion_tex.get_width();
    uint h = motion_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 dims = float2(float(w), float(h));
    float d = depth_tex.read(gid);

    // Optional MetalFX reactive mask (thin foreground depth edges + translucent glass/particles -> prevents ghosting)
    if (mv_flags.y != 0u) {
        float reactive = 0.0f;
        if (d < 0.9998f) {
            uint2 lim = uint2(w - 1u, h - 1u);
            float dl = depth_tex.read(uint2(gid.x > 0u ? gid.x - 1u : 0u, gid.y));
            float dr = depth_tex.read(uint2(min(gid.x + 1u, lim.x), gid.y));
            float du = depth_tex.read(uint2(gid.x, gid.y > 0u ? gid.y - 1u : 0u));
            float dd = depth_tex.read(uint2(gid.x, min(gid.y + 1u, lim.y)));
            float d_grad = max(max(abs(d - dl), abs(d - dr)), max(abs(d - du), abs(d - dd)));
            reactive = smoothstep(0.0015f, 0.0085f, d_grad) * 0.45f;
            float4 nr = normal_rough_tex.read(gid);
            // Clear glass / translucent particles zero out normal_rough while depth < 1.0 -> mark reactive
            if (nr.a < 0.005f && dot(nr.xyz, nr.xyz) < 0.01f) {
                reactive = max(reactive, 0.75f);
            }
        }
        reactive_tex.write(float4(clamp(reactive, 0.0f, 0.85f), 0.0f, 0.0f, 1.0f), gid);
    }

    // Issue #64: Check valid-velocity flag in object_vel_tex.z (works even when actor_pick_id == 0!)
    if (mv_flags.x != 0u) {
        float4 ov = object_vel_tex.read(gid);
        if (ov.z > 0.5f) {
            motion_tex.write(float4(ov.xy * dims, 0.0f, 0.0f), gid);
            return;
        }
    }
    if (d >= 0.9998f) {
        motion_tex.write(float4(0.0f), gid);
        return;
    }
    float2 uv = (float2(gid) + 0.5f) / dims;
    float3 wp = ReconstructWorldPos(uv, d, frame);
    float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp, frame);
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

    float base_dens = (frame.fog_params.x > 1e-5f) ? (frame.fog_params.x * 5.0f) : 0.0009f;
    float h_fall = (frame.fog_params.y > 1e-5f) ? frame.fog_params.y : 0.0005f;
    float start_m = max(frame.fog_params.w * 0.01f, 0.0f);
    float near_fade = smoothstep(max(start_m, 1.5f), max(start_m + 4.5f, 6.0f), dist_m);
    float sigma_t = base_dens * exp(-max(wp.z, 0.0f) * h_fall) * near_fade;

    float3 L = normalize(frame.sun_dir.xyz);
    float sun_elev = clamp(L.z, 0.0f, 1.0f);
    float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
    float cos_t = dot(ray_d, L);
    float g = 0.65f;
    float phase = (1.0f - g * g) / max(4.0f * 3.14159265f * pow(max(1.0f + g * g - 2.0f * g * cos_t, 0.05f), 1.5f), 1e-3f);
    // Issue #70: 1-tap hardware bilinear PCF shadow lookup (16x faster for 3D volumetric froxels)
    float shadow = SampleCascadeShadow1Tap(shadow_arr, frame, wp, dist_m * 100.0f);

    float3 base_fog = (dot(frame.fog_color.rgb, frame.fog_color.rgb) > 1e-4f) ? frame.fog_color.rgb : frame.sky_color.rgb;
    float fog_sun_w = (frame.sun_dir.w > 1e-4f) ? 1.0f : 0.0f;
    float fog_sky_w = clamp(max(frame.sun_color.w, 0.0f) * (1.0f / 1.8f), 0.0f, 1.0f);
    float3 in_scatter = (sun_trans * (mix(0.25f, 1.0f, shadow) * clamp(phase, 0.0f, 2.5f) * 0.42f * fog_sun_w) + base_fog * (0.22f * fog_sky_w)) * sigma_t;
    if (wp.z < 1600.0f && dist_m < 90.0f) {
        uint pl_cnt = min(uint(frame.post_params.w), 16u);
        for (uint pi = 0u; pi < pl_cnt; ++pi) {
            float3 to_l = frame.point_lights[pi].pos_radius.xyz - wp;
            float dist2 = dot(to_l, to_l);
            float rad = max(frame.point_lights[pi].pos_radius.w, 1.0f);
            if (dist2 < rad * rad) {
                float dist = sqrt(dist2);
                float ratio = dist / rad;
                float r2 = ratio * ratio;
                float win = clamp(1.0f - r2 * r2, 0.0f, 1.0f);
                float dm = dist * 0.01f;
                float att = (win * win) / (dm * dm + 0.35f * 0.35f);
                in_scatter += frame.point_lights[pi].color_inten.rgb * ((frame.point_lights[pi].color_inten.w * 0.0005f) * 0.0018f * att) * sigma_t;
            }
        }
    }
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
static inline float RtHash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

static inline float3 CosineSampleHemisphereMsl(float3 N, float u1, float u2) {
    float3 ref_up = (abs(N.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(ref_up, N));
    float3 B = cross(N, T);
    float phi = 6.2831853f * u1;
    float r = sqrt(clamp(u2, 0.0f, 0.9999f));
    float z = sqrt(max(1.0f - u2, 0.0f));
    return normalize(T * (cos(phi) * r) + B * (sin(phi) * r) + N * z);
}

#ifdef OOO_RT_DIAG_COUNTERS
struct GpuRtDiagCounters {
    atomic_uint active_surface_samples;      // [0] threads that passed sky/depth check
    atomic_uint sky_vis_queries;             // [1] 35 m sky visibility queries (sray)
    atomic_uint short_ao_queries;            // [2] 1.4 m cavity AO queries (cray)
    atomic_uint refl_primary_queries;        // [3] primary specular reflection queries (rray)
    atomic_uint refl_second_bounce_queries;  // [4] second specular bounce queries (rray2)
    atomic_uint gi_candidate_queries;        // [5] diffuse GI candidate queries (gray)
    atomic_uint secondary_vis_queries;       // [6] offscreen sun visibility queries (rsray + hsray)
    atomic_uint max_queries_single_sample;   // [7] max total queries executed by any single active sample
};
#endif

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

kernel void rt_shadows_reflections_gi_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
#ifdef OOO_RT_DIAG_COUNTERS
    device GpuRtDiagCounters* diag_counts                      [[buffer(2)]],
#endif
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> hdr_tex                   [[texture(2)]],
    texture2d<float, access::write> out_rt_tex                 [[texture(3)]],
    sampler nearest_samp                                       [[sampler(0)]],
#ifdef OOO_RT_DIAG_COUNTERS
    uint lidx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]],
#endif
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_rt_tex.get_width();
    uint h = out_rt_tex.get_height();
#ifdef OOO_RT_DIAG_COUNTERS
    uint d_active = 0u, d_sky = 0u, d_ao = 0u, d_r1 = 0u;
#endif
    bool active_surface = false;
    float2 uv = float2(0.0f);
    float d = 1.0f;
    float4 nr = float4(0.0f);
    if (gid.x < w && gid.y < h) {
        uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
        d = depth_tex.sample(nearest_samp, uv);
        nr = normal_rough_tex.sample(nearest_samp, uv);
        if (d >= 0.9998f || nr.a <= 0.001f) {
            out_rt_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        } else {
            active_surface = true;
        }
    }
#ifndef OOO_RT_DIAG_COUNTERS
    if (!active_surface) return;
#endif

    if (active_surface) {
#ifdef OOO_RT_DIAG_COUNTERS
        d_active = 1u;
#endif
        float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
        float3 N = normalize(nr.xyz * 2.0f - 1.0f);
        float3 V = normalize(frame.camera_pos.xyz - P);

        raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
        isect.assume_geometry_type(raytracing::geometry_type::triangle);

        // 1. 2-Ray Hemisphere Sky Visibility (35 m) + Near-Field Cavity AO (1.4 m) — matches DX12 rt_refl_ao_cs
        float u1 = RtHash12(float2(gid) + float2(13.71f, 7.19f));
        float u2 = RtHash12(float2(gid) + float2(5.31f, 19.83f));
        float u3 = RtHash12(float2(gid) + float2(29.11f, 3.43f));
        float u4 = RtHash12(float2(gid) + float2(11.47f, 41.29f));
        const bool preserve_low_gi = ((uint(frame.jitter_params.w) & 1048576u) != 0u);

        float vis_long = 1.0f;
        float3 low_gi_col = float3(0.0f);
        {
            raytracing::ray sray;
            sray.origin = P + N * 2.0f;
            sray.direction = CosineSampleHemisphereMsl(N, u1, u2);
            sray.min_distance = 1.5f;
            sray.max_distance = 3500.0f;
            isect.accept_any_intersection(!preserve_low_gi);
            auto hit = isect.intersect(sray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
            d_sky += 1u;
#endif
            if (hit.type == raytracing::intersection_type::triangle) {
                vis_long = 0.0f;
                if (preserve_low_gi) {
                    float3 hp = sray.origin + sray.direction * hit.distance;
                    float4 hclip = frame.view_proj * float4(hp, 1.0f);
                    float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                    float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
                    bool used_screen = false;
                    if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                        float scene_d = depth_tex.sample(nearest_samp, huv);
                        if (abs(hit_ndc_z - scene_d) < 0.010f) {
                            low_gi_col = min(hdr_tex.sample(nearest_samp, huv).rgb, float3(3.0f));
                            used_screen = true;
                        }
                    }
                    if (!used_screen) {
                        float3 L = normalize(frame.sun_dir.xyz);
                        float sun_elev = clamp(L.z, 0.0f, 1.0f);
                        float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
                        float sky_s = max(frame.sun_color.w, 0.0f) * 0.38f;
                        float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
                        low_gi_col = float3(0.55f) * (sun_trans * (frame.sun_dir.w * (0.18f * sun_elev + 0.03f * sun_elev)) + sky_atmo * (sky_s * 1.15f));
                    }
                }
            } else if (preserve_low_gi) {
                float3 L = normalize(frame.sun_dir.xyz);
                float sun_elev = clamp(L.z, 0.0f, 1.0f);
                float sky_s = max(frame.sun_color.w, 0.0f) * 0.38f;
                float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
                low_gi_col = sky_atmo * (sky_s * 0.65f);
            }
            if (preserve_low_gi) {
                low_gi_col = FireflySoftClamp(low_gi_col, 1.55f, 3.30f);
            }
        }
        float vis_short = 1.0f;
        {
            raytracing::ray cray;
            cray.origin = P + N * 0.8f;
            cray.direction = CosineSampleHemisphereMsl(N, u3, u4);
            cray.min_distance = 0.6f;
            cray.max_distance = 140.0f;
            isect.accept_any_intersection(false);
            auto chit = isect.intersect(cray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
            d_ao += 1u;
#endif
            if (chit.type == raytracing::intersection_type::triangle) {
                vis_short = clamp(chit.distance / 140.0f, 0.0f, 1.0f);
            }
        }
        float sky_vis = clamp(vis_long * 0.55f + vis_short * 0.45f, 0.0f, 1.0f);

        // 2. Hardware RT specular reflection ray (single bounce)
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
#ifdef OOO_RT_DIAG_COUNTERS
            d_r1 += 1u;
#endif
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

        float3 out_rgb = preserve_low_gi
            ? mix(refl_col, low_gi_col, clamp(clamp(nr.a, 0.05f, 0.98f) * 0.85f, 0.15f, 0.90f))
            : refl_col;
        out_rt_tex.write(float4(out_rgb, sky_vis), gid);
    }

#ifdef OOO_RT_DIAG_COUNTERS
    {
        uint d_total = d_sky + d_ao + d_r1;
        uint s_active = simd_sum(d_active);
        uint s_sky    = simd_sum(d_sky);
        uint s_ao     = simd_sum(d_ao);
        uint s_r1     = simd_sum(d_r1);
        uint s_max    = simd_max(d_total);

        threadgroup uint tg_vals[8][5];
        if (simd_lane == 0u && simd_id < 8u) {
            tg_vals[simd_id][0] = s_active;
            tg_vals[simd_id][1] = s_sky;
            tg_vals[simd_id][2] = s_ao;
            tg_vals[simd_id][3] = s_r1;
            tg_vals[simd_id][4] = s_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lidx == 0u) {
            uint g_active = 0u, g_sky = 0u, g_ao = 0u, g_r1 = 0u, g_max = 0u;
            uint sg_cnt = min(num_simds, 8u);
            for (uint si = 0u; si < sg_cnt; ++si) {
                g_active += tg_vals[si][0];
                g_sky    += tg_vals[si][1];
                g_ao     += tg_vals[si][2];
                g_r1     += tg_vals[si][3];
                g_max     = max(g_max, tg_vals[si][4]);
            }
            if (g_active) atomic_fetch_add_explicit(&diag_counts->active_surface_samples, g_active, memory_order_relaxed);
            if (g_sky)    atomic_fetch_add_explicit(&diag_counts->sky_vis_queries,        g_sky,    memory_order_relaxed);
            if (g_ao)     atomic_fetch_add_explicit(&diag_counts->short_ao_queries,       g_ao,     memory_order_relaxed);
            if (g_r1)     atomic_fetch_add_explicit(&diag_counts->refl_primary_queries,   g_r1,     memory_order_relaxed);
            if (g_max)    atomic_fetch_max_explicit(&diag_counts->max_queries_single_sample, g_max, memory_order_relaxed);
        }
    }
#endif
}

static inline float RestirTargetPdf(float3 rgb) {
    return max(RtLuminance(rgb), 0.01f);
}

static inline float RtIgnNoise(float2 p, uint frame_idx) {
    float2 q = p + float2(float(frame_idx & 63u) * 5.588238f, float(frame_idx & 63u) * 3.719147f);
    return fract(52.9829189f * fract(dot(q, float2(0.06711056f, 0.00583715f))));
}

// Unbiased 2D low-discrepancy blue-noise pair: orthogonal IGN spatial dithering + R2 plastic temporal sequence
// (avoids collapsing CosineSampleHemisphere into a 1D spiral across frames!).
static inline float2 RtIgnPair2D(float2 p, uint frame_idx) {
    float s1 = fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
    float s2 = fract(52.9829189f * fract(dot(p.yx + float2(17.3f, 31.7f), float2(0.06711056f, 0.00583715f))));
    float f = float(frame_idx & 255u);
    return fract(float2(s1 + f * 0.7548776662f, s2 + f * 0.5698402910f));
}

// Quarter-Res Decoupled Infinite-Bounce Diffuse RTGI (IGN ray + previous-frame multi-bounce radiosity feedback +
// off-screen 3D Surface Cache irradiance + exact any-hit sun shadow ray -> ReSTIR + 2-pass 3x3 SVGF)
// Sharp glossy/mirror reflections & 2-ray Sky/Cavity AO run decoupled in rt_refl_ao_kernel (zero diffuse blur smearing!)
kernel void rt_diffuse_gi_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& rt_params                                  [[buffer(2)]], // x = frame_counter, y = meta_count, z = max_refl, w = gi_cands | (prev_lit_valid << 16)
    device const GpuRtInstanceMeta* inst_meta                  [[buffer(3)]],
    constant SurfaceCacheGpuUniforms& surface_cache_u          [[buffer(4)]],
    device const GpuRtInstanceGeom* inst_geom                  [[buffer(5)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> hdr_tex                   [[texture(2)]],
    texture2d<float, access::write> out_rt_tex                 [[texture(3)]],
    texture2d<float, access::write> out_res_rad                [[texture(4)]],
    texture2d<float, access::write> out_res_meta               [[texture(5)]],
    texture2d<float, access::sample> prev_lit_tex              [[texture(6)]],
    texture3d<float, access::sample> probe_sh0_tex             [[texture(7)]],
    texture3d<float, access::sample> probe_sh1_tex             [[texture(8)]],
    texture3d<float, access::sample> probe_sh2_tex             [[texture(9)]],
    texture3d<float, access::sample> probe_sh3_tex             [[texture(10)]],
    sampler nearest_samp                                       [[sampler(0)]],
    sampler linear_samp                                        [[sampler(1)]],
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

    float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float3 L = normalize(frame.sun_dir.xyz);
    uint meta_cnt = rt_params.y;
    (void)prev_lit_tex;

    float sun_elev = clamp(L.z, 0.0f, 1.0f);
    float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
    float sky_s = max(frame.sun_color.w, 0.0f) * 0.38f;
    float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
    float3 warm_bounce_sky = mix(sky_atmo * sky_s,
                                 sun_trans * clamp(frame.sun_dir.w * 0.34f, 0.0f, 2.5f) * float3(1.16f, 0.98f, 0.65f), 0.58f);
    float3 open_sky_rad = mix(sky_atmo, sun_trans * float3(1.14f, 1.00f, 0.72f), 0.44f) * (sky_s * 0.24f);

    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);

    uint gi_cands = clamp(rt_params.w & 0xFFFFu, 1u, 2u);
    float2 base_u = RtIgnPair2D(float2(gid), rt_params.x);
    float base_u1 = base_u.x;
    float base_u2 = base_u.y;

    float3 res_rad = float3(0.0f);
    float3 res_dir = N;
    float wsum = 0.0f;
    float selected_p = 0.01f;
    float res_M = 0.0f;

    for (uint ci = 0u; ci < gi_cands; ++ci) {
        // Stratified antipodal hemisphere sampling across candidates (dramatically reduces sunlit-bounce variance!)
        float u1 = fract(base_u1 + float(ci) * 0.5f);
        float u2 = fract(base_u2 + float(ci) * 0.6180339f);
        float u_sel = RtIgnNoise(float2(gid) + float2(float(ci) * 23.7f + 3.9f, 53.3f), rt_params.x + 29u);
        float3 gi_dir = CosineSampleHemisphereMsl(N, u1, u2);

        raytracing::ray gray;
        gray.origin = P + N * 5.0f;
        gray.direction = gi_dir;
        gray.min_distance = 4.0f;
        gray.max_distance = 5500.0f;
        isect.accept_any_intersection(false);
        // Mask 0x0Du sees opaque + non-shadow opaque + emissive bulbs, skipping masked foliage quads (0x02u)!
        auto ghit = isect.intersect(gray, tlas, 0x0Du);

        float3 gi_col = float3(0.0f);
        if (ghit.type == raytracing::intersection_type::triangle) {
            float3 hit_albedo = SampleRtHitAlbedoMsl(
                ghit.instance_id, ghit.primitive_id, ghit.triangle_barycentric_coord,
                ghit.distance, 0.65f, inst_meta, inst_geom, meta_cnt, float3(0.75f));
            float3 hit_emissive = float3(0.0f);
            if (meta_cnt > 0u) {
                uint midx = min(ghit.instance_id, meta_cnt - 1u);
                hit_emissive = inst_meta[midx].emissive_flags.rgb;
            }
            float3 hp = gray.origin + gray.direction * ghit.distance;
            bool used_screen = false;
            // 1. Sample current-frame direct+IBL+SurfaceCache screen buffer (zero feedback runaway in high-albedo white alcoves!)
            {
                float4 hclip = frame.view_proj * float4(hp, 1.0f);
                float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
                if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                    float scene_d = depth_tex.sample(nearest_samp, huv);
                    if (abs(hit_ndc_z - scene_d) < 0.010f) {
                        gi_col = FireflySoftClamp(max(hdr_tex.sample(nearest_samp, huv).rgb, float3(0.0f)) * 1.00f + hit_emissive * 1.00f, 1.95f, 3.60f);
                        used_screen = true;
                    }
                }
            }
            // 2. Off-screen hit: exact any-hit sun shadow ray + 3D world-space Surface Cache SH multi-bounce irradiance!
            if (!used_screen) {
                float hit_sun = 1.0f;
                {
                    raytracing::ray hsray;
                    hsray.origin = hp - gray.direction * 6.0f + L * 4.0f;
                    hsray.direction = L;
                    hsray.min_distance = 4.0f;
                    hsray.max_distance = 6000.0f;
                    isect.accept_any_intersection(true);
                    if (isect.intersect(hsray, tlas, 0xFFu).type == raytracing::intersection_type::triangle) hit_sun = 0.0f;
                }
                float3 sc_irrad = float3(0.0f);
                if (surface_cache_u.bounds_min.w > 0.5f) {
                    float3 sc_ext = max(surface_cache_u.bounds_max.xyz - surface_cache_u.bounds_min.xyz, float3(1.0f));
                    float3 hit_n_approx = normalize(-gray.direction);
                    float3 sc_uvw = (hp + hit_n_approx * 45.0f - surface_cache_u.bounds_min.xyz) / sc_ext;
                    if (all(sc_uvw >= float3(0.0f)) && all(sc_uvw <= float3(1.0f))) {
                        float3 cuv = clamp(sc_uvw, float3(0.01f), float3(0.99f));
                        float3 sh0 = probe_sh0_tex.sample(linear_samp, cuv).rgb;
                        float3 sh1 = probe_sh1_tex.sample(linear_samp, cuv).rgb;
                        float3 sh2 = probe_sh2_tex.sample(linear_samp, cuv).rgb;
                        float3 sh3 = probe_sh3_tex.sample(linear_samp, cuv).rgb;
                        sc_irrad = max(sh0 + sh1 * hit_n_approx.x + sh2 * hit_n_approx.y + sh3 * hit_n_approx.z, float3(0.0f));
                    }
                }
                float3 direct_hit = sun_trans * (frame.sun_dir.w * (0.42f * hit_sun + 0.060f * sun_elev));
                float3 indirect_hit = warm_bounce_sky * ((hit_sun > 0.5f) ? 1.06f : 1.34f) + sc_irrad * 0.50f;
                gi_col = hit_albedo * (direct_hit + indirect_hit) + hit_emissive * 1.05f;
            }
        } else {
            // Open sky miss: physical daylight atmosphere hemisphere radiance (unbiased ReSTIR!)
            gi_col = open_sky_rad;
        }
        gi_col = FireflySoftClamp(gi_col, 1.75f, 3.45f);

        float p_hat = RestirTargetPdf(gi_col);
        wsum += p_hat;
        res_M += 1.0f;
        if (ci == 0u || u_sel * wsum < p_hat) {
            res_rad = gi_col;
            res_dir = gi_dir;
            selected_p = p_hat;
        }
    }
    float res_W = (wsum > 1e-5f && res_M > 0.0f) ? clamp((wsum / res_M) / max(selected_p, 1e-4f), 0.0f, 3.5f) : 0.0f;
    float3 gi_out = FireflySoftClamp(res_rad * res_W, 1.85f, 3.80f);
    out_rt_tex.write(float4(gi_out, 1.0f), gid);
    out_res_rad.write(float4(res_rad, res_W), gid);
    out_res_meta.write(float4(res_dir, res_M), gid);
}

// Half-Res (1/div) Sharp Glossy Reflections (0.06 <= rough < 0.35) + 2-Ray IGN Sky Visibility / Cavity AO
// Issue #152: On Low (eff_gi_cands == 0 with MultiBounce requested, rt_params.w != 0), reuses the already-traced
// hemisphere sky visibility ray (ZERO extra RT rays, ZERO secondary RT rays!) to populate out_low_gi_tex with
// energy-matched diffuse bounce fill so Low <-> Medium transitions preserve shadow brightness seamlessly.
kernel void rt_refl_ao_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& rt_params                                  [[buffer(2)]], // x = frame_counter, y = meta_count, z = max_refl_bounces, w = preserve_low_gi (0/1)
    device const GpuRtInstanceMeta* inst_meta                  [[buffer(3)]],
    device const GpuRtInstanceGeom* inst_geom                  [[buffer(4)]],
    constant SurfaceCacheGpuUniforms& surface_cache_u          [[buffer(5)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> hdr_tex                   [[texture(2)]],
    depth2d_array<float, access::sample> shadow_arr            [[texture(3)]],
    texturecube<float, access::sample> sky_ibl_cubemap         [[texture(4)]],
    texture2d<float, access::write> out_refl_ao_tex            [[texture(5)]],
    texture2d<float, access::write> out_low_gi_tex             [[texture(6)]],
    texture3d<float, access::sample> probe_sh0_tex             [[texture(7)]],
    texture3d<float, access::sample> probe_sh1_tex             [[texture(8)]],
    texture3d<float, access::sample> probe_sh2_tex             [[texture(9)]],
    texture3d<float, access::sample> probe_sh3_tex             [[texture(10)]],
    sampler nearest_samp                                       [[sampler(0)]],
    sampler linear_samp                                        [[sampler(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_refl_ao_tex.get_width();
    uint h = out_refl_ao_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    const bool preserve_low_gi = (rt_params.w != 0u);
    const uint gi_w = out_low_gi_tex.get_width();
    const uint gi_h = out_low_gi_tex.get_height();
    const bool same_gi_dim = (w == gi_w && h == gi_h);
    const bool write_low_gi = preserve_low_gi &&
                              (same_gi_dim ||
                               (((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u) && ((gid.x >> 1) < gi_w) && ((gid.y >> 1) < gi_h)));
    const uint2 gi_coord = same_gi_dim ? gid : (gid >> 1);

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = depth_tex.sample(nearest_samp, uv);
    float4 nr = normal_rough_tex.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_refl_ao_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        if (write_low_gi) {
            out_low_gi_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gi_coord);
        }
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float rough = clamp(nr.a, 0.02f, 0.98f);
    float3 V = normalize(frame.camera_pos.xyz - P);

    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);

    // IGN-dithered 2-Ray Hemisphere Sky Visibility (35m) + Near-Field Cavity AO (1.4m)
    // Uses the exact same unbiased 2D R2-IGN sampler as rt_diffuse_gi_kernel so Low <-> Medium match in expectation!
    float2 su_long  = RtIgnPair2D(float2(gid), rt_params.x);
    float2 su_short = RtIgnPair2D(float2(gid) + float2(29.3f, 5.9f), rt_params.x + 19u);
    float su1 = su_long.x;
    float su2 = su_long.y;
    float su3 = su_short.x;
    float su4 = su_short.y;

    float vis_long = 1.0f;
    float3 low_gi_col = float3(0.0f);
    {
        raytracing::ray sray;
        sray.origin = P + N * 2.0f;
        sray.direction = CosineSampleHemisphereMsl(N, su1, su2);
        sray.min_distance = 1.5f;
        sray.max_distance = 3500.0f;
        isect.accept_any_intersection(!write_low_gi);
        auto shit = isect.intersect(sray, tlas);
        if (shit.type == raytracing::intersection_type::triangle) {
            vis_long = 0.0f;
            if (write_low_gi) {
                float3 L = normalize(frame.sun_dir.xyz);
                float sun_elev = clamp(L.z, 0.0f, 1.0f);
                float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
                float sky_s = max(frame.sun_color.w, 0.0f) * 0.38f;
                float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
                float3 warm_bounce_sky = mix(sky_atmo * sky_s,
                                             sun_trans * clamp(frame.sun_dir.w * 0.34f, 0.0f, 2.5f) * float3(1.16f, 0.98f, 0.65f), 0.58f);

                uint meta_cnt = rt_params.y;
                float3 hit_albedo = SampleRtHitAlbedoMsl(
                    shit.instance_id, shit.primitive_id, shit.triangle_barycentric_coord,
                    shit.distance, 0.65f, inst_meta, inst_geom, meta_cnt, float3(0.75f));
                float3 hit_emissive = float3(0.0f);
                if (meta_cnt > 0u) {
                    uint midx = min(shit.instance_id, meta_cnt - 1u);
                    hit_emissive = inst_meta[midx].emissive_flags.rgb;
                }
                float3 hp = sray.origin + sray.direction * shit.distance;
                bool used_screen = false;
                {
                    float4 hclip = frame.view_proj * float4(hp, 1.0f);
                    float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                    float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
                    if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                        float scene_d = depth_tex.sample(nearest_samp, huv);
                        if (abs(hit_ndc_z - scene_d) < 0.010f) {
                            low_gi_col = FireflySoftClamp(max(hdr_tex.sample(nearest_samp, huv).rgb, float3(0.0f)) * 1.00f + hit_emissive * 1.00f, 1.95f, 3.60f);
                            used_screen = true;
                        }
                    }
                }
                if (!used_screen) {
                    // ZERO secondary RT rays: evaluate already-bound CSM shadow_arr + 3D Surface Cache SH at hp!
                    float3 shadow_p = hp - sray.direction * 2.0f + L * 4.0f;
                    float hit_sun = SampleCascadeShadow1Tap(shadow_arr, frame, shadow_p, length(hp - frame.camera_pos.xyz));
                    float3 sc_irrad = float3(0.0f);
                    if (surface_cache_u.bounds_min.w > 0.5f) {
                        float3 sc_ext = max(surface_cache_u.bounds_max.xyz - surface_cache_u.bounds_min.xyz, float3(1.0f));
                        float3 hit_n_approx = normalize(-sray.direction);
                        float3 sc_uvw = (hp + hit_n_approx * 45.0f - surface_cache_u.bounds_min.xyz) / sc_ext;
                        if (all(sc_uvw >= float3(0.0f)) && all(sc_uvw <= float3(1.0f))) {
                            float3 cuv = clamp(sc_uvw, float3(0.01f), float3(0.99f));
                            float3 sh0 = probe_sh0_tex.sample(linear_samp, cuv).rgb;
                            float3 sh1 = probe_sh1_tex.sample(linear_samp, cuv).rgb;
                            float3 sh2 = probe_sh2_tex.sample(linear_samp, cuv).rgb;
                            float3 sh3 = probe_sh3_tex.sample(linear_samp, cuv).rgb;
                            sc_irrad = max(sh0 + sh1 * hit_n_approx.x + sh2 * hit_n_approx.y + sh3 * hit_n_approx.z, float3(0.0f));
                        }
                    }
                    float3 direct_hit = sun_trans * (frame.sun_dir.w * (0.42f * hit_sun + 0.060f * sun_elev));
                    float3 indirect_hit = warm_bounce_sky * ((hit_sun > 0.5f) ? 1.06f : 1.34f) + sc_irrad * 0.50f;
                    low_gi_col = hit_albedo * (direct_hit + indirect_hit) + hit_emissive * 1.05f;
                }
            }
        } else if (write_low_gi) {
            float3 L = normalize(frame.sun_dir.xyz);
            float sun_elev = clamp(L.z, 0.0f, 1.0f);
            float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
            float sky_s = max(frame.sun_color.w, 0.0f) * 0.38f;
            float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);
            low_gi_col = mix(sky_atmo, sun_trans * float3(1.14f, 1.00f, 0.72f), 0.44f) * (sky_s * 0.24f);
        }
        if (write_low_gi) {
            low_gi_col = FireflySoftClamp(low_gi_col, 1.75f, 3.45f);
            out_low_gi_tex.write(float4(low_gi_col, 1.0f), gi_coord);
        }
    }
    float vis_short = 1.0f;
    {
        raytracing::ray cray;
        cray.origin = P + N * 0.8f;
        cray.direction = CosineSampleHemisphereMsl(N, su3, su4);
        cray.min_distance = 0.6f;
        cray.max_distance = 140.0f;
        isect.accept_any_intersection(false);
        auto chit = isect.intersect(cray, tlas);
        if (chit.type == raytracing::intersection_type::triangle) {
            vis_short = clamp(chit.distance / 140.0f, 0.0f, 1.0f);
        }
    }
    float sky_vis = clamp(vis_long * 0.55f + vis_short * 0.45f, 0.0f, 1.0f);

    // Conditional sharp glossy RT specular reflection when 0.06 <= rough < 0.35 (mirrors <0.06 trace full-res!)
    float3 refl_rgb = float3(0.0f);
    if (rt_params.z >= 1u && rough >= 0.06f && rough < 0.35f) {
        float3 R = reflect(-V, N);
        refl_rgb = TraceSharpSpecularReflectionMsl(
            P, N, R, rough, frame, tlas, inst_meta, inst_geom, rt_params.y,
            hdr_tex, depth_tex, shadow_arr, sky_ibl_cubemap, linear_samp, false, rt_params.z);
    }

    out_refl_ao_tex.write(float4(refl_rgb, sky_vis), gid);
}

// Single-Pass 3x3 Edge-Stopping Bilateral + Camera-Relative Reprojected Temporal Denoiser for Sharp Reflections & Blotch-Free Sky AO
kernel void rt_refl_ao_denoise_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant uint4& denoise_params                    [[buffer(1)]], // x = reset_history (0/1)
    texture2d<float, access::sample> raw_refl_ao      [[texture(0)]],
    texture2d<float, access::sample> prev_refl_ao     [[texture(1)]],
    depth2d<float, access::sample> cur_depth_tex      [[texture(2)]],
    texture2d<float, access::sample> cur_normal_tex   [[texture(3)]],
    texture2d<float, access::sample> prev_depth_tex   [[texture(4)]],
    texture2d<float, access::sample> prev_normal_tex  [[texture(5)]],
    texture2d<float, access::write> out_refl_ao       [[texture(6)]],
    sampler linear_samp                               [[sampler(0)]],
    sampler nearest_samp                              [[sampler(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_refl_ao.get_width();
    uint h = out_refl_ao.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 texel = 1.0f / float2(float(w), float(h));
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float c_d = cur_depth_tex.sample(nearest_samp, uv);
    float4 c_nr = cur_normal_tex.sample(nearest_samp, uv);
    float4 c_val = raw_refl_ao.sample(nearest_samp, uv);
    if (c_d >= 0.9998f || c_nr.a <= 0.001f) {
        out_refl_ao.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    half3 c_n = half3(normalize(c_nr.xyz * 2.0f - 1.0f));
    half c_rough = half(clamp(c_nr.a, 0.02f, 0.98f));
    bool need_refl = (c_rough < 0.35h);
    half ao_sum = half(c_val.a);
    half ao_w = 1.0h;
    half3 refl_sum = need_refl ? half3(c_val.rgb) : half3(0.0h);
    half refl_w = 1.0h;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 suv = clamp(uv + float2(float(dx), float(dy)) * texel, float2(0.001f), float2(0.999f));
            float q_d = cur_depth_tex.sample(nearest_samp, suv);
            float4 q_nr = cur_normal_tex.sample(nearest_samp, suv);
            if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
            half3 q_n = half3(normalize(q_nr.xyz * 2.0f - 1.0f));
            half nd = max(0.0h, dot(c_n, q_n));
            half nd2 = nd * nd;
            half nd4 = nd2 * nd2;
            half nd8 = nd4 * nd4;
            half wn = nd8 * nd8;
            half wd = half(exp(-abs(c_d - q_d) * 180.0f));
            half wt = wn * wd;
            float4 q_val = raw_refl_ao.sample(nearest_samp, suv);
            ao_sum += half(q_val.a) * wt;
            ao_w += wt;
            if (need_refl) {
                half wr = wt * exp(-abs(c_rough - half(q_nr.a)) * 16.0h);
                refl_sum += half3(q_val.rgb) * wr;
                refl_w += wr;
            }
        }
    }
    float cur_ao = float(ao_sum / max(ao_w, 1e-4h));
    float3 cur_refl = need_refl ? float3(refl_sum / max(refl_w, 1e-4h)) : float3(0.0f);

    float out_ao = cur_ao;
    float3 out_refl = cur_refl;
    if (denoise_params.x == 0u) {
        float3 wp = ReconstructWorldPos(uv, c_d, frame);
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp, frame);
        float inv_pw = 1.0f / max(abs(prev_clip.w), 1e-4f);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5f, -0.5f) + 0.5f;
        float reproj_d = prev_clip.z * inv_pw;
        if (prev_clip.w > 0.01f && prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
            float prev_d = prev_depth_tex.sample(nearest_samp, prev_uv).r;
            float4 prev_nr = prev_normal_tex.sample(nearest_samp, prev_uv);
            if (prev_nr.a > 0.001f && abs(reproj_d - prev_d) < 0.012f) {
                half3 prev_n = half3(normalize(prev_nr.xyz * 2.0f - 1.0f));
                if (dot(c_n, prev_n) > 0.85h) {
                    float4 hist = prev_refl_ao.sample(linear_samp, prev_uv);
                    out_ao = mix(hist.a, cur_ao, 0.14f);
                    out_refl = mix(hist.rgb, cur_refl, (c_rough <= 0.10h) ? 0.35f : 0.22f);
                }
            }
        }
    }
    out_refl_ao.write(float4(out_refl, out_ao), gid);
}

kernel void rt_multi_bounce_gi_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& rt_params                                  [[buffer(2)]], // x = frame_counter, y = meta_count, z = max_reflection_bounces, w = gi_candidates_per_sample
    device const GpuRtInstanceMeta* inst_meta                  [[buffer(3)]],
#ifdef OOO_RT_DIAG_COUNTERS
    device GpuRtDiagCounters* diag_counts                      [[buffer(4)]],
#endif
    device const GpuRtInstanceGeom* inst_geom                  [[buffer(5)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> hdr_tex                   [[texture(2)]],
    texture2d<float, access::write> out_rt_tex                 [[texture(3)]],
    texture2d<float, access::write> out_res_rad                [[texture(4)]],
    texture2d<float, access::write> out_res_meta               [[texture(5)]],
    sampler nearest_samp                                       [[sampler(0)]],
#ifdef OOO_RT_DIAG_COUNTERS
    uint lidx [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]],
#endif
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_rt_tex.get_width();
    uint h = out_rt_tex.get_height();
#ifdef OOO_RT_DIAG_COUNTERS
    uint d_active = 0u, d_sky = 0u, d_ao = 0u, d_r1 = 0u, d_r2 = 0u, d_gi = 0u, d_sec = 0u;
#endif
    bool active_surface = false;
    float2 uv = float2(0.0f);
    float d = 1.0f;
    float4 nr = float4(0.0f);
    if (gid.x < w && gid.y < h) {
        uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
        d = depth_tex.sample(nearest_samp, uv);
        nr = normal_rough_tex.sample(nearest_samp, uv);
        if (d >= 0.9998f || nr.a <= 0.001f) {
            out_rt_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
            out_res_rad.write(float4(0.0f), gid);
            out_res_meta.write(float4(0.0f), gid);
        } else {
            active_surface = true;
        }
    }
#ifndef OOO_RT_DIAG_COUNTERS
    if (!active_surface) return;
#endif

    if (active_surface) {
#ifdef OOO_RT_DIAG_COUNTERS
        d_active = 1u;
#endif
        float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
        float3 N = normalize(nr.xyz * 2.0f - 1.0f);
        float rough = clamp(nr.a, 0.05f, 0.98f);
        float3 V = normalize(frame.camera_pos.xyz - P);
        float3 L = normalize(frame.sun_dir.xyz);
        uint meta_cnt = rt_params.y;
        uint max_refl_bounces = rt_params.z;
        uint gi_cand_count = rt_params.w;
        bool use_restir = ((uint(frame.jitter_params.w) & 8192u) != 0u);

        raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
        isect.assume_geometry_type(raytracing::geometry_type::triangle);

        // 1. 2-Ray Hardware RT Hemisphere Sky Visibility (35 m) + Near-Field Cavity AO (1.4 m) — matches DX12 rt_refl_ao_cs
        const bool preserve_low_gi = (gi_cand_count == 0u) && ((uint(frame.jitter_params.w) & 1048576u) != 0u);
        float sky_vis = 1.0f;
        float3 low_gi_dir = N;
        float3 low_gi_col = float3(0.0f);
        bool low_gi_hit = false;
        uint low_gi_inst = 0u;
        uint low_gi_prim = 0u;
        float2 low_gi_bary = float2(0.0f);
        float low_gi_dist = 0.0f;
        float3 low_gi_origin = P + N * 2.0f;
        {
            float s_seed = float(rt_params.x & 255u);
            float su1 = RtHash12(float2(gid) + float2(s_seed * 13.71f, s_seed * 7.19f));
            float su2 = RtHash12(float2(gid) + float2(s_seed * 5.31f, s_seed * 19.83f));
            float su3 = RtHash12(float2(gid) + float2(s_seed * 29.11f, s_seed * 3.43f));
            float su4 = RtHash12(float2(gid) + float2(s_seed * 11.47f, s_seed * 41.29f));

            float vis_long = 1.0f;
            {
                raytracing::ray sray;
                sray.origin = low_gi_origin;
                sray.direction = CosineSampleHemisphereMsl(N, su1, su2);
                low_gi_dir = sray.direction;
                sray.min_distance = 1.5f;
                sray.max_distance = 3500.0f;
                isect.accept_any_intersection(!preserve_low_gi);
                auto hit = isect.intersect(sray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
                d_sky += 1u;
#endif
                if (hit.type == raytracing::intersection_type::triangle) {
                    vis_long = 0.0f;
                    if (preserve_low_gi) {
                        low_gi_hit = true;
                        low_gi_inst = hit.instance_id;
                        low_gi_prim = hit.primitive_id;
                        low_gi_bary = hit.triangle_barycentric_coord;
                        low_gi_dist = hit.distance;
                    }
                }
            }
            float vis_short = 1.0f;
            {
                raytracing::ray cray;
                cray.origin = P + N * 0.8f;
                cray.direction = CosineSampleHemisphereMsl(N, su3, su4);
                cray.min_distance = 0.6f;
                cray.max_distance = 140.0f;
                isect.accept_any_intersection(false);
                auto chit = isect.intersect(cray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
                d_ao += 1u;
#endif
                if (chit.type == raytracing::intersection_type::triangle) {
                    vis_short = clamp(chit.distance / 140.0f, 0.0f, 1.0f);
                }
            }
            sky_vis = clamp(vis_long * 0.55f + vis_short * 0.45f, 0.0f, 1.0f);
        }

        float sun_elev = clamp(L.z, 0.0f, 1.0f);
        float3 sun_trans = frame.sun_color.rgb * exp(-float3(0.022f, 0.115f, 0.340f) / max(sun_elev, 0.22f));
        float sky_i = max(frame.sun_color.w, 0.0f);
        float sky_norm = sky_i * (1.0f / 1.8f);
        float sky_s = sky_i * 0.38f;
        float3 sky_atmo = frame.sky_color.rgb * mix(float3(0.95f, 0.97f, 1.02f), float3(0.86f, 0.94f, 1.06f), sun_elev);

        // 2. Hardware RT GGX Glossy Specular Reflection gated explicitly by max_refl_bounces (independent of GI candidates)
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
        if (max_refl_bounces >= 1u) {
            raytracing::ray rray;
            rray.origin = P + N * 6.0f;
            rray.direction = R;
            rray.min_distance = 4.0f;
            rray.max_distance = 8000.0f;
            isect.accept_any_intersection(false);
            auto rhit = isect.intersect(rray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
            d_r1 += 1u;
#endif
            if (rhit.type == raytracing::intersection_type::triangle) {
                float3 hit_albedo = SampleRtHitAlbedoMsl(
                    rhit.instance_id, rhit.primitive_id, rhit.triangle_barycentric_coord,
                    rhit.distance, rough, inst_meta, inst_geom, meta_cnt, float3(0.8f));
                float hit_rough = 0.5f;
                float3 hit_emissive = float3(0.0f);
                if (meta_cnt > 0u) {
                    uint midx = min(rhit.instance_id, meta_cnt - 1u);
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
                    float refl_sun = 1.0f;
                    {
                        raytracing::ray rsray;
                        rsray.origin = hp - rray.direction * 6.0f + L * 4.0f;
                        rsray.direction = L;
                        rsray.min_distance = 4.0f;
                        rsray.max_distance = 6000.0f;
                        isect.accept_any_intersection(true);
                        auto rsh = isect.intersect(rsray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
                        d_sec += 1u;
#endif
                        if (rsh.type == raytracing::intersection_type::triangle) refl_sun = 0.0f;
                    }
                    refl_col = hit_albedo * (sky_atmo * (sky_s * 1.25f) + sun_trans * (frame.sun_dir.w * (0.14f * refl_sun + 0.025f * sun_elev))) + hit_emissive;
                }

                // Second specular bounce strictly gated by max_refl_bounces >= 2 (honors Medium's 1-bounce cap!)
                if (max_refl_bounces >= 2u && hit_rough < 0.45f) {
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
#ifdef OOO_RT_DIAG_COUNTERS
                    d_r2 += 1u;
#endif
                    float3 bounce2 = float3(0.0f);
                    if (rhit2.type == raytracing::intersection_type::triangle) {
                        float3 a2 = SampleRtHitAlbedoMsl(
                            rhit2.instance_id, rhit2.primitive_id, rhit2.triangle_barycentric_coord,
                            rhit.distance + rhit2.distance, hit_rough, inst_meta, inst_geom, meta_cnt, float3(0.75f));
                        float3 e2 = float3(0.0f);
                        if (meta_cnt > 0u) {
                            uint midx2 = min(rhit2.instance_id, meta_cnt - 1u);
                            e2 = inst_meta[midx2].emissive_flags.rgb;
                        }
                        float3 hp2 = rray2.origin + rray2.direction * rhit2.distance;
                        float4 hc2 = frame.view_proj * float4(hp2, 1.0f);
                        float2 huv2 = hc2.xy / max(abs(hc2.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                        if (hc2.w > 0.1f && huv2.x > 0.01f && huv2.x < 0.99f && huv2.y > 0.01f && huv2.y < 0.99f) {
                            bounce2 = FireflySoftClamp(hdr_tex.sample(nearest_samp, huv2).rgb + e2, 2.0f, 4.5f);
                        } else {
                            bounce2 = a2 * (sky_atmo * (sky_s * 0.95f) + sun_trans * (frame.sun_dir.w * 0.08f)) + e2;
                        }
                    } else {
                        bounce2 = EvaluatePhysicalSkyRadiance(R2, frame, false, false) * (0.55f * sky_norm);
                    }
                    float b2_w = (1.0f - hit_rough / 0.45f) * 0.45f;
                    refl_col = mix(refl_col, hit_albedo * bounce2 + hit_emissive, b2_w);
                }
            } else {
                refl_col = EvaluatePhysicalSkyRadiance(R, frame, false, false) * (0.78f * sky_norm);
            }
        } else {
            refl_col = EvaluatePhysicalSkyRadiance(R, frame, false, false) * (0.78f * sky_norm);
        }

        // 3. Multi-Bounce Diffuse GI gated independently by gi_cand_count (rt_params.w) -> ReSTIR Reservoir
        float3 res_rad = float3(0.0f);
        float3 res_dir = N;
        float res_W = 0.0f;
        float res_M = 0.0f;
        float3 out_rgb = refl_col;

        if (gi_cand_count > 0u) {
            float3 ref_up = (abs(N.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
            float3 T = normalize(cross(ref_up, N));
            float3 B = cross(N, T);

            float wsum = 0.0f;
            float selected_p = 0.01f;

            for (uint ci = 0u; ci < gi_cand_count; ++ci) {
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
#ifdef OOO_RT_DIAG_COUNTERS
                d_gi += 1u;
#endif

                float3 gi_col = float3(0.0f);
                if (ghit.type == raytracing::intersection_type::triangle) {
                    float3 hit_albedo = SampleRtHitAlbedoMsl(
                        ghit.instance_id, ghit.primitive_id, ghit.triangle_barycentric_coord,
                        ghit.distance, 0.65f, inst_meta, inst_geom, meta_cnt, float3(0.75f));
                    float3 hit_emissive = float3(0.0f);
                    if (meta_cnt > 0u) {
                        uint midx = min(ghit.instance_id, meta_cnt - 1u);
                        hit_emissive = inst_meta[midx].emissive_flags.rgb;
                    }
                    float3 hp = gray.origin + gray.direction * ghit.distance;
                    float4 hclip = frame.view_proj * float4(hp, 1.0f);
                    float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                    float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
                    bool used_screen = false;
                    if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                        float scene_d = depth_tex.sample(nearest_samp, huv);
                        if (abs(hit_ndc_z - scene_d) < 0.010f) {
                            gi_col = min(hdr_tex.sample(nearest_samp, huv).rgb + hit_emissive * 0.85f, float3(3.0f));
                            used_screen = true;
                        }
                    }
                    if (!used_screen) {
                        float hit_sun = 1.0f;
                        {
                            raytracing::ray hsray;
                            hsray.origin = hp - gray.direction * 6.0f + L * 4.0f;
                            hsray.direction = L;
                            hsray.min_distance = 4.0f;
                            hsray.max_distance = 6000.0f;
                            isect.accept_any_intersection(true);
                            auto hsh = isect.intersect(hsray, tlas);
#ifdef OOO_RT_DIAG_COUNTERS
                            d_sec += 1u;
#endif
                            if (hsh.type == raytracing::intersection_type::triangle) hit_sun = 0.0f;
                        }
                        gi_col = hit_albedo * (sun_trans * (frame.sun_dir.w * (0.18f * hit_sun + 0.03f * sun_elev)) + sky_atmo * (sky_s * ((hit_sun > 0.5f) ? 1.05f : 1.35f))) + hit_emissive * 0.95f;
                    }
                } else {
                    gi_col = sky_atmo * (sky_s * 0.65f);
                }
                gi_col = FireflySoftClamp(gi_col, 1.55f, 3.30f);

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
        } else if (preserve_low_gi) {
            // Issue #152: Zero-extra-ray Low diffuse fill from already-traced sray (d_gi == 0, d_sec == 0!)
            if (low_gi_hit) {
                float3 hit_albedo = SampleRtHitAlbedoMsl(
                    low_gi_inst, low_gi_prim, low_gi_bary,
                    low_gi_dist, 0.65f, inst_meta, inst_geom, meta_cnt, float3(0.75f));
                float3 hit_emissive = float3(0.0f);
                if (meta_cnt > 0u) {
                    uint midx = min(low_gi_inst, meta_cnt - 1u);
                    hit_emissive = inst_meta[midx].emissive_flags.rgb;
                }
                float3 hp = low_gi_origin + low_gi_dir * low_gi_dist;
                float4 hclip = frame.view_proj * float4(hp, 1.0f);
                float2 huv = hclip.xy / max(abs(hclip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
                float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4f);
                bool used_screen = false;
                if (hclip.w > 0.1f && huv.x > 0.01f && huv.x < 0.99f && huv.y > 0.01f && huv.y < 0.99f) {
                    float scene_d = depth_tex.sample(nearest_samp, huv);
                    if (abs(hit_ndc_z - scene_d) < 0.010f) {
                        low_gi_col = min(hdr_tex.sample(nearest_samp, huv).rgb + hit_emissive * 0.85f, float3(3.0f));
                        used_screen = true;
                    }
                }
                if (!used_screen) {
                    float hit_sun = clamp(sky_vis * 0.55f + sun_elev * 0.45f, 0.0f, 1.0f);
                    low_gi_col = hit_albedo * (sun_trans * (frame.sun_dir.w * (0.18f * hit_sun + 0.03f * sun_elev)) + sky_atmo * (sky_s * ((hit_sun > 0.5f) ? 1.05f : 1.35f))) + hit_emissive * 0.95f;
                }
            } else {
                low_gi_col = sky_atmo * (sky_s * 0.65f);
            }
            low_gi_col = FireflySoftClamp(low_gi_col, 1.55f, 3.30f);
            res_rad = low_gi_col;
            res_dir = low_gi_dir;
            res_W = 1.0f;
            res_M = 1.0f;
            if (!use_restir) {
                out_rgb = mix(refl_col, low_gi_col, clamp(rough * 0.85f, 0.15f, 0.90f));
            }
        }

        out_rt_tex.write(float4(out_rgb, sky_vis), gid);
        out_res_rad.write(float4(res_rad, res_W), gid);
        out_res_meta.write(float4(res_dir, res_M), gid);
    }

#ifdef OOO_RT_DIAG_COUNTERS
    {
        uint d_total = d_sky + d_ao + d_r1 + d_r2 + d_gi + d_sec;
        uint s_active = simd_sum(d_active);
        uint s_sky    = simd_sum(d_sky);
        uint s_ao     = simd_sum(d_ao);
        uint s_r1     = simd_sum(d_r1);
        uint s_r2     = simd_sum(d_r2);
        uint s_gi     = simd_sum(d_gi);
        uint s_sec    = simd_sum(d_sec);
        uint s_max    = simd_max(d_total);

        threadgroup uint tg_vals[8][8];
        if (simd_lane == 0u && simd_id < 8u) {
            tg_vals[simd_id][0] = s_active;
            tg_vals[simd_id][1] = s_sky;
            tg_vals[simd_id][2] = s_ao;
            tg_vals[simd_id][3] = s_r1;
            tg_vals[simd_id][4] = s_r2;
            tg_vals[simd_id][5] = s_gi;
            tg_vals[simd_id][6] = s_sec;
            tg_vals[simd_id][7] = s_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lidx == 0u) {
            uint g_active = 0u, g_sky = 0u, g_ao = 0u, g_r1 = 0u, g_r2 = 0u, g_gi = 0u, g_sec = 0u, g_max = 0u;
            uint sg_cnt = min(num_simds, 8u);
            for (uint si = 0u; si < sg_cnt; ++si) {
                g_active += tg_vals[si][0];
                g_sky    += tg_vals[si][1];
                g_ao     += tg_vals[si][2];
                g_r1     += tg_vals[si][3];
                g_r2     += tg_vals[si][4];
                g_gi     += tg_vals[si][5];
                g_sec    += tg_vals[si][6];
                g_max     = max(g_max, tg_vals[si][7]);
            }
            if (g_active) atomic_fetch_add_explicit(&diag_counts->active_surface_samples,     g_active, memory_order_relaxed);
            if (g_sky)    atomic_fetch_add_explicit(&diag_counts->sky_vis_queries,            g_sky,    memory_order_relaxed);
            if (g_ao)     atomic_fetch_add_explicit(&diag_counts->short_ao_queries,           g_ao,     memory_order_relaxed);
            if (g_r1)     atomic_fetch_add_explicit(&diag_counts->refl_primary_queries,       g_r1,     memory_order_relaxed);
            if (g_r2)     atomic_fetch_add_explicit(&diag_counts->refl_second_bounce_queries, g_r2,     memory_order_relaxed);
            if (g_gi)     atomic_fetch_add_explicit(&diag_counts->gi_candidate_queries,       g_gi,     memory_order_relaxed);
            if (g_sec)    atomic_fetch_add_explicit(&diag_counts->secondary_vis_queries,      g_sec,    memory_order_relaxed);
            if (g_max)    atomic_fetch_max_explicit(&diag_counts->max_queries_single_sample,  g_max,    memory_order_relaxed);
        }
    }
#endif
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
    float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp, frame);
    float inv_pw = 1.0f / max(abs(prev_clip.w), 1e-4f);
    float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5f, -0.5f) + 0.5f;
    float reproj_d = prev_clip.z * inv_pw;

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
        // Issue #64: Compare reprojected previous-frame depth (reproj_d) against prev_d
        if (prev_nr.a > 0.001f && abs(reproj_d - prev_d) < 0.015f) {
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

    float3 combined = (restir_params.z != 0u) ? gi_final : mix(refl_sh.rgb, gi_final, clamp(c_rough * 0.88f, 0.12f, 0.92f));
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
    float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp, frame);
    float inv_pw = 1.0f / max(abs(prev_clip.w), 1e-4f);
    float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5f, -0.5f) + 0.5f;
    float reproj_d = prev_clip.z * inv_pw;

    bool valid = false;
    if (svgf_params.x == 0u && prev_clip.w > 0.01f &&
        prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
        float prev_d = prev_depth_tex.sample(nearest_samp, prev_uv).r;
        float4 prev_nr = prev_normal_tex.sample(nearest_samp, prev_uv);
        // Issue #64: Compare reprojected previous-frame depth (reproj_d) against prev_d
        if (prev_nr.a > 0.001f && abs(reproj_d - prev_d) < 0.015f) {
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

    half3 c_N = half3(normalize(c_nr.xyz * 2.0f - 1.0f));
    half c_rough = half(clamp(c_nr.a, 0.05f, 0.98f));
    half c_luma = dot(half3(c_rt.rgb), half3(0.2126h, 0.7152h, 0.0722h));
    float4 c_mom = moments_tex.sample(nearest_samp, uv);
    float variance = max(c_mom.z, 1e-4f);
    float step_f = float(max(step_info.x, 1u));
    // Wave 6 Track 3: Split Diffuse/Specular edge-stopping (fp16 inner loop for Apple Silicon, Issue #69)
    half spec_mask = 1.0h - smoothstep(0.12h, 0.42h, c_rough);
    half rough_guide = mix(1.40h, 0.36h, spec_mask);
    half sigma_l = half(4.0f * sqrt(variance)) * rough_guide + mix(0.065h, 0.028h, spec_mask);
    float sigma_z = (0.012f * mix(1.15f, 0.65f, float(spec_mask))) * step_f + 1e-4f;
    half normal_pow = mix(18.0h, 96.0h, spec_mask);
    half rough_stop = mix(3.5h, 10.0h, spec_mask);

    const half kGauss[2] = { 1.0h, 0.5h };
    half4 sum = half4(0.0h);
    half wsum = 0.0h;
    half3 nb_min = half3(c_rt.rgb);
    half3 nb_max = half3(c_rt.rgb);
    float nb_luma_sum = float(c_luma);
    float nb_luma_sq = float(c_luma) * float(c_luma);
    float nb_luma_cnt = 1.0f;
    half nb_luma_max1 = 0.0h;
    half nb_luma_max2 = 0.0h;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = clamp(uv + float2(float(dx), float(dy)) * step_f * texel, float2(0.001f), float2(0.999f));
            half4 q_rt = half4(src_rt_tex.sample(nearest_samp, suv));
            if (dx == 0 && dy == 0) {
                sum += q_rt;
                wsum += 1.0h;
                continue;
            }
            float q_d = depth_tex.sample(nearest_samp, suv);
            float4 q_nr = normal_rough_tex.sample(nearest_samp, suv);
            if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
            half3 q_N = half3(normalize(q_nr.xyz * 2.0f - 1.0f));
            half q_luma = dot(q_rt.rgb, half3(0.2126h, 0.7152h, 0.0722h));

            half w_g = kGauss[abs(dx)] * kGauss[abs(dy)];
            half w_n = pow(max(dot(c_N, q_N), 0.0h), normal_pow);
            half w_z = half(exp(-abs(c_d - q_d) / sigma_z));
            half w_l = exp(-abs(c_luma - q_luma) / max(sigma_l, 1e-4h));
            half w_r = exp(-abs(c_rough - half(clamp(q_nr.a, 0.05f, 0.98f))) * rough_stop);
            half weight = w_g * w_n * w_z * w_l * w_r;
            nb_min = min(nb_min, q_rt.rgb);
            nb_max = max(nb_max, q_rt.rgb);
            nb_luma_sum += float(q_luma);
            nb_luma_sq += float(q_luma) * float(q_luma);
            nb_luma_cnt += 1.0f;
            if (w_n > 0.35h && w_z > 0.35h) {
                if (q_luma > nb_luma_max1) {
                    nb_luma_max2 = nb_luma_max1;
                    nb_luma_max1 = q_luma;
                } else if (q_luma > nb_luma_max2) {
                    nb_luma_max2 = q_luma;
                }
            }
            sum += q_rt * weight;
            wsum += weight;
        }
    }

    half4 filtered = sum / max(wsum, 1e-4h);
    if (step_info.x == 1u) {
        float fluma = float(dot(filtered.rgb, half3(0.2126h, 0.7152h, 0.0722h)));
        float nb_mu = nb_luma_sum / max(nb_luma_cnt, 1.0f);
        float nb_sig = sqrt(max(nb_luma_sq / max(nb_luma_cnt, 1.0f) - nb_mu * nb_mu, 0.0f));
        float var_cap = nb_mu + 2.25f * nb_sig + 0.14f;
        float ord_cap = (nb_luma_max2 > 0.0h) ? (float(nb_luma_max2) * 1.35f + 0.12f) : var_cap;
        float cap_luma = min(var_cap, ord_cap);
        if (fluma > cap_luma) {
            filtered.rgb *= half(cap_luma / max(fluma, 1e-5f));
        }
    }
    half clamp_strength = 1.0h - smoothstep(0.08h, 0.45h, c_rough);
    filtered.rgb = mix(filtered.rgb, clamp(filtered.rgb, nb_min, nb_max), clamp_strength * 0.65h);
    dst_rt_tex.write(float4(filtered), gid);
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

// ============================================================================
// Phase 1: Hardware Ray-Traced Soft Area Sun Shadows (Cone-Sampled Sun Disc +
// Blocker-Distance-Adaptive Contact Hardening + Camera-Relative Temporal Denoise)
// ============================================================================
kernel void rt_soft_sun_shadow_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& shadow_u                                   [[buffer(2)]], // x=frame_counter, y=as_uint(tan_half_angle), z=flags(bit0=has_masked, bit1=vsm_on, bit2=csm_min_c2, bit3=temporal_on), w=inst_count
    device const uint* vsm_page_table                          [[buffer(3)]],
    constant VsmGpuUniforms& vsm_u                             [[buffer(4)]],
    device const GpuRtInstanceGeom* inst_geom                  [[buffer(5)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::read> sun_direct_tex              [[texture(2)]],
    depth2d_array<float, access::sample> shadow_arr            [[texture(3)]],
    depth2d<float, access::sample> vsm_atlas_tex               [[texture(4)]],
    texture2d<float, access::write> out_raw_shadow             [[texture(5)]],
    sampler nearest_samp                                       [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_raw_shadow.get_width();
    uint h = out_raw_shadow.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float3 sun_dir_rad = sun_direct_tex.read(gid).rgb;
    if (dot(sun_dir_rad, float3(1.0f)) <= 1e-5f) {
        // Non-sunlit / backfacing sentinel (-2.0): prevents bilateral denoise taps from bleeding lit=1.0 into shadowed terminators!
        out_raw_shadow.write(float4(-2.0f, 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    // 2x1 Checkerboard Interleaved Tracing when temporal reuse is active: cuts 1080p RT sun rays in HALF (2.0x faster!)
    // while single-frame / non-temporal paths trace 100% of pixels. Odd pixels reconstruct from 4 immediate +/-1px traced neighbors.
    bool temporal_on = ((shadow_u.z & 8u) != 0u);
    uint seed_frame = temporal_on ? shadow_u.x : 0u;
    if (temporal_on && (((gid.x + gid.y + seed_frame) & 1u) != 0u)) {
        out_raw_shadow.write(float4(-1.0f, -2.0f, 0.0f, 0.0f), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = depth_tex.sample(nearest_samp, uv);
    float4 nr = normal_rough_tex.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_raw_shadow.write(float4(-2.0f, 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float3 L = normalize(frame.sun_dir.xyz);
    float cam_d = length(frame.camera_pos.xyz - P);
    float raw_ndl = dot(N, L);
    float ndl = max(raw_ndl, 0.0f);

    // Orthonormal tangent basis around sun direction L
    float3 s_up = (abs(L.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T_sun = normalize(cross(s_up, L));
    float3 B_sun = cross(L, T_sun);

    float sun_tan_half = clamp(as_type<float>(shadow_u.y), 0.001f, 0.08f);
    float u1 = RtIgnNoise(float2(gid), seed_frame);
    float u2 = RtIgnNoise(float2(gid) + float2(17.31f, 43.19f), seed_frame + 11u);
    float r_disc = sqrt(clamp(u1, 0.0f, 0.9999f)) * sun_tan_half;
    float phi = 6.2831853f * u2;
    float3 L_cone = normalize(L + T_sun * (cos(phi) * r_disc) + B_sun * (sin(phi) * r_disc));
    if (raw_ndl > 0.02f && dot(L_cone, N) < 0.015f) {
        L_cone = L;
    }

    // Grazing-safe tight normal bias: preserves sub-cm architectural moldings & brick relief while preventing grazing acne;
    // back-lit hair & two-sided SSS foliage (raw_ndl <= 0.02) bias along L instead of +N so rays don't self-intersect!
    float normal_bias = clamp(0.09f + cam_d * 0.00025f + (1.0f - ndl) * 0.50f, 0.10f, 2.2f);
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);
    isect.accept_any_intersection(false);

    raytracing::ray sray;
    sray.origin = (raw_ndl > 0.02f) ? (P + N * normal_bias) : (P + L * max(normal_bias, 1.5f));
    sray.direction = L_cone;
    sray.min_distance = (raw_ndl > 0.02f) ? 0.18f : 1.5f;
    sray.max_distance = 18000.0f;

    // Single-ray traversal against solid (0x01) + emissive bulbs (0x08) + optional masked foliage (0x02):
    // keeps zero bindless texture/geom state live across the sun ray (maximal Metal RT warp occupancy!),
    // while masked foliage hits resolve cleanly via VSM/CSM alpha-tested shadow maps!
    uint trace_mask = ((shadow_u.z & 1u) != 0u) ? 0x0Bu : 0x09u;
    auto hit = isect.intersect(sray, tlas, trace_mask);
    float vis = 1.0f;
    float blocker_dist = 0.0f;
    if (hit.type == raytracing::intersection_type::triangle) {
        bool hit_masked = false;
        if ((shadow_u.z & 1u) != 0u && shadow_u.w > 0u) {
            uint iid = min(hit.instance_id, shadow_u.w - 1u);
            hit_masked = ((inst_geom[iid].geom_info.w & 16u) != 0u);
        }
        if (hit_masked) {
            bool vsm_hit = false;
            float fv = 1.0f;
            if ((shadow_u.z & 2u) != 0u && vsm_u.params.x != 0u) {
                fv = SampleVirtualShadowMap(vsm_atlas_tex, vsm_page_table, vsm_u, P, ndl, float2(gid) + 0.5f, vsm_hit, N, cam_d);
            }
            if (!vsm_hit) {
                uint min_c = ((shadow_u.z & 4u) != 0u) ? 2u : 0u;
                fv = SampleCascadeShadowPCF(shadow_arr, frame, P, N, cam_d, ndl, float2(gid) + 0.5f, min_c);
            }
            vis = fv;
            blocker_dist = -1.0f; // sentinel: already PCF-filtered foliage shadow
        } else {
            vis = 0.0f;
            blocker_dist = hit.distance;
        }
    }

    // Smooth handoff to VSM/CSM near the outer boundary of RT TLAS coverage
    if (cam_d > 13500.0f) {
        float fade = smoothstep(13500.0f, 17500.0f, cam_d);
        bool vsm_hit = false;
        float far_v = 1.0f;
        if ((shadow_u.z & 2u) != 0u && vsm_u.params.x != 0u) {
            far_v = SampleVirtualShadowMap(vsm_atlas_tex, vsm_page_table, vsm_u, P, ndl, float2(gid) + 0.5f, vsm_hit, N, cam_d);
        }
        if (!vsm_hit) {
            uint min_c = ((shadow_u.z & 4u) != 0u) ? 2u : 0u;
            far_v = SampleCascadeShadowPCF(shadow_arr, frame, P, N, cam_d, ndl, float2(gid) + 0.5f, min_c);
        }
        vis = mix(vis, far_v, fade);
    }

    out_raw_shadow.write(float4(vis, blocker_dist, 0.0f, 0.0f), gid);
}

kernel void rt_soft_sun_shadow_denoise_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant uint4& denoise_u                         [[buffer(1)]], // x=reset_history(0/1), y=as_uint(tan_half_angle), z=frame_counter
    texture2d<float, access::sample> raw_shadow_tex   [[texture(0)]],
    texture2d<float, access::sample> prev_shadow_tex  [[texture(1)]],
    depth2d<float, access::sample> cur_depth_tex      [[texture(2)]],
    texture2d<float, access::sample> cur_normal_tex   [[texture(3)]],
    texture2d<float, access::sample> prev_depth_tex   [[texture(4)]],
    texture2d<float, access::sample> prev_normal_tex  [[texture(5)]],
    texture2d<float, access::read> sun_direct_tex     [[texture(6)]],
    texture2d<float, access::write> out_shadow_tex    [[texture(7)]],
    sampler linear_samp                               [[sampler(0)]],
    sampler nearest_samp                              [[sampler(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_shadow_tex.get_width();
    uint h = out_shadow_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    if (dot(sun_direct_tex.read(gid).rgb, float3(1.0f)) <= 1e-5f) {
        out_shadow_tex.write(float4(1.0f, 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    float2 texel = 1.0f / float2(float(w), float(h));
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float c_d = cur_depth_tex.sample(nearest_samp, uv);
    float4 c_nr = cur_normal_tex.sample(nearest_samp, uv);
    float2 c_raw = raw_shadow_tex.sample(nearest_samp, uv).rg;
    if (c_d >= 0.9998f || c_nr.a <= 0.001f) {
        out_shadow_tex.write(float4(1.0f, 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    float3 c_N = normalize(c_nr.xyz * 2.0f - 1.0f);
    float4 ivp_x = frame.inv_view_proj[0] * 2.0f;
    float4 ivp_y = frame.inv_view_proj[1] * -2.0f;
    float4 ivp_z = frame.inv_view_proj[2];
    float4 ivp_b = frame.inv_view_proj[3] - frame.inv_view_proj[0] * (1.0f + frame.jitter_params.x)
                 + frame.inv_view_proj[1] * (1.0f - frame.jitter_params.y);
    float4 p4 = ivp_b + ivp_x * uv.x + ivp_y * uv.y + ivp_z * c_d;
    float3 P = p4.xyz / max(abs(p4.w), 1e-5f);
    float4 px4 = p4 + ivp_x * texel.x;
    float3 Px = px4.xyz / max(abs(px4.w), 1e-5f);
    float world_px_cm = max(length(Px - P), 0.02f);
    float cur_dist_m = clamp(length(frame.camera_pos.xyz - P) * 0.01f, 0.01f, 4096.0f);

    // Foliage PCF shadow pixels (raw.x >= 0 && blocker_dist < -0.5) are already clean — write directly with zero spatial blur!
    if (c_raw.x >= -0.5f && c_raw.y < -0.5f) {
        out_shadow_tex.write(float4(c_raw.x, cur_dist_m, 0.0f, 0.0f), gid);
        return;
    }

    half3 c_Nh = half3(c_N);
    bool checker_on = ((denoise_u.w & 1u) != 0u);
    float center_vis = c_raw.x;
    float min_blocker = (c_raw.x >= -0.5f && c_raw.y > 0.01f) ? c_raw.y : 1e9f;
    float any_shadow = (c_raw.x >= -0.5f && c_raw.x < 0.99f) ? 1.0f : 0.0f;
    half nb_min = (c_raw.x >= -0.5f) ? half(c_raw.x) : 1.0h;
    half nb_max = (c_raw.x >= -0.5f) ? half(c_raw.x) : 0.0h;

    bool checker_isolated = false;
    if (c_raw.x < -0.5f) {
        // Untraced checkerboard pixel: reconstruct directly from its 4 immediate +/-1px freshly-traced orthogonal neighbors!
        const float2 ortho[4] = {
            float2( 1.0f,  0.0f), float2(-1.0f,  0.0f), float2( 0.0f,  1.0f), float2( 0.0f, -1.0f)
        };
        half rv_sum = 0.0h;
        half rw_sum = 0.0h;
        half rel_v_sum = 0.0h;
        half rel_w_sum = 0.0h;
        bool any_foliage = false;
        for (int oi = 0; oi < 4; ++oi) {
            float2 suv = clamp(uv + ortho[oi] * texel, float2(0.001f), float2(0.999f));
            float2 q_raw = raw_shadow_tex.sample(nearest_samp, suv).rg;
            if (q_raw.x < -0.5f) continue;
            float q_d = cur_depth_tex.sample(nearest_samp, suv);
            float4 q_nr = cur_normal_tex.sample(nearest_samp, suv);
            if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
            half3 q_N = half3(normalize(q_nr.xyz * 2.0f - 1.0f));
            half nd = max(dot(c_Nh, q_N), 0.0h);
            half nd2 = nd * nd; half nd4 = nd2 * nd2; half nd8 = nd4 * nd4;
            half wt = nd8 * nd8 * nd8 * half(exp(-abs(c_d - q_d) * 360.0f));
            half qv = half(q_raw.x);
            if (wt > 1e-4h) {
                rv_sum += qv * wt;
                rw_sum += wt;
                nb_min = min(nb_min, qv);
                nb_max = max(nb_max, qv);
                if (q_raw.x < 0.99f) any_shadow = 1.0f;
                if (q_raw.y > 0.01f) min_blocker = min(min_blocker, q_raw.y);
                else if (q_raw.y < -0.5f) any_foliage = true;
            } else {
                half rel_w = nd4 * half(exp(-abs(c_d - q_d) * 60.0f));
                if (rel_w > 1e-3h) {
                    rel_v_sum += qv * rel_w;
                    rel_w_sum += rel_w;
                }
            }
        }
        if (rw_sum > 1e-4h) {
            center_vis = clamp(float(rv_sum / rw_sum), 0.0f, 1.0f);
        } else if (rel_w_sum > 1e-3h) {
            center_vis = clamp(float(rel_v_sum / rel_w_sum), 0.0f, 1.0f);
            nb_min = 0.0h; nb_max = 1.0h;
            checker_isolated = true;
        } else {
            // Isolated 1px thin geometry (iron railing/wire/mullion): defer cleanly to temporal history (zero 30Hz flicker!)
            center_vis = 1.0f;
            nb_min = 0.0h; nb_max = 1.0h;
            checker_isolated = true;
        }
        if (any_foliage && min_blocker > 1e8f) {
            out_shadow_tex.write(float4(center_vis, cur_dist_m, 0.0f, 0.0f), gid);
            return;
        }
    } else {
        // Traced pixel: 4-tap +/-2px blocker search (same checkerboard parity -> 100% traced!)
        const float2 search_offs[4] = {
            float2( 2.0f,  0.0f), float2(-2.0f,  0.0f), float2( 0.0f,  2.0f), float2( 0.0f, -2.0f)
        };
        for (int si = 0; si < 4; ++si) {
            float2 suv = clamp(uv + search_offs[si] * texel, float2(0.001f), float2(0.999f));
            float q_d = cur_depth_tex.sample(nearest_samp, suv);
            if (abs(c_d - q_d) > 0.006f) continue;
            float2 q_raw = raw_shadow_tex.sample(nearest_samp, suv).rg;
            if (q_raw.x < -0.5f) continue;
            half qv = half(q_raw.x);
            nb_min = min(nb_min, qv);
            nb_max = max(nb_max, qv);
            if (q_raw.x < 0.99f) any_shadow = 1.0f;
            if (q_raw.y > 0.01f) min_blocker = min(min_blocker, q_raw.y);
        }
    }

    // Fast early-out for wide-open sunlit regions (zero shadow taps anywhere nearby; never skip isolated thin edges!)
    if (!checker_isolated && any_shadow < 0.5f && min_blocker > 1e8f) {
        out_shadow_tex.write(float4(1.0f, cur_dist_m, 0.0f, 0.0f), gid);
        return;
    }

    float sun_tan_half = clamp(as_type<float>(denoise_u.y), 0.001f, 0.08f);
    float penumbra_world_cm = (min_blocker < 1e8f) ? (min_blocker * sun_tan_half * 1.35f) : 0.0f;
    float filter_rad_px = clamp(penumbra_world_cm / world_px_cm, 0.0f, 5.0f);

    half vis_sum = half(center_vis);
    half w_sum = 1.0h;

    if (filter_rad_px > 0.35f) {
        float base_ang = RtIgnNoise(float2(gid), (denoise_u.x == 0u) ? denoise_u.z : 0u) * 6.2831853f;
        int tap_cnt = (filter_rad_px > 1.35f) ? 8 : 4;
        float inv_r2 = 1.0f / max(filter_rad_px * filter_rad_px * 0.45f, 0.15f);
        int parity_f = int(denoise_u.z & 1u);
        for (int ti = 0; ti < tap_cnt; ++ti) {
            float r = sqrt((float(ti) + 0.5f) / float(tap_cnt)) * filter_rad_px;
            float ang = base_ang + float(ti) * 2.3999632f;
            int dx = int(round(cos(ang) * r));
            int dy = int(round(sin(ang) * r));
            if (checker_on && (((int(gid.x) + dx + int(gid.y) + dy + parity_f) & 1) != 0)) {
                dx += (dx >= 0) ? 1 : -1;
            }
            float2 suv = clamp((float2(int2(gid) + int2(dx, dy)) + 0.5f) * texel, float2(0.001f), float2(0.999f));
            float2 q_raw = raw_shadow_tex.sample(nearest_samp, suv).rg;
            if (q_raw.x < -0.5f) continue;
            float q_d = cur_depth_tex.sample(nearest_samp, suv);
            float4 q_nr = cur_normal_tex.sample(nearest_samp, suv);
            if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
            half3 q_N = half3(normalize(q_nr.xyz * 2.0f - 1.0f));
            half nd = max(dot(c_Nh, q_N), 0.0h);
            half nd2 = nd * nd; half nd4 = nd2 * nd2; half nd8 = nd4 * nd4;
            half wn = nd8 * nd8 * nd8;
            half wd = half(exp(-abs(c_d - q_d) * 320.0f));
            half wg = half(exp(-0.5f * float(dx * dx + dy * dy) * inv_r2));
            half wt = wn * wd * wg;
            if (wt > 1e-4h) {
                half q_v = half(q_raw.x);
                vis_sum += q_v * wt;
                w_sum += wt;
                nb_min = min(nb_min, q_v);
                nb_max = max(nb_max, q_v);
            }
        }
    }
    float cur_vis = clamp(float(vis_sum / max(w_sum, 1e-4h)), 0.0f, 1.0f);
    float out_vis = cur_vis;

    // Issue #106 Full-Res Camera-Relative Temporal Reprojection using exact full-res linear distance in prev_shadow.g!
    if (denoise_u.x == 0u) {
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(P, frame);
        float inv_pw = 1.0f / max(abs(prev_clip.w), 1e-4f);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5f, -0.5f) + 0.5f;
        if (prev_clip.w > 0.01f && prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
            float prev_dist_m = length(frame.prev_camera_pos.xyz - P) * 0.01f;
            float2 prev_s = prev_shadow_tex.sample(nearest_samp, prev_uv).rg;
            if (prev_s.y > 0.005f && abs(prev_s.y - prev_dist_m) < max(0.08f, prev_dist_m * 0.025f)) {
                if (checker_isolated) {
                    out_vis = clamp(prev_s.x, 0.0f, 1.0f);
                } else {
                    float hist_v = clamp(prev_shadow_tex.sample(linear_samp, prev_uv).r, float(nb_min), float(nb_max));
                    float alpha_t = (c_raw.x < -0.5f) ? 0.18f : ((filter_rad_px > 0.6f) ? 0.14f : 0.26f);
                    out_vis = mix(hist_v, cur_vis, alpha_t);
                }
            }
        }
    }
    out_shadow_tex.write(float4(out_vis, cur_dist_m, 0.0f, 0.0f), gid);
}

// ============================================================================
// Phase 1: ReSTIR Direct Illumination (DI) — Unlimited Local Light RT Shadows
// (Point, Spot, Rect, Emissive; Initial RIS + Temporal + Spatial Reuse + RT Vis)
// ============================================================================
struct RestirDiEvalOut {
    float3 radiance;
    float  target_pdf;
    float3 sample_pos;
    float  clearance_cm;
};

static inline RestirDiEvalOut EvaluateRestirDiLightMsl(
    float3 P,
    float3 N,
    float3 V,
    float rough,
    float3 recv_col,
    bool is_conductor,
    GpuClusteredLight cl,
    constant GpuFrameConstants& frame,
    float2 area_u)
{
    RestirDiEvalOut o;
    o.radiance = float3(0.0f);
    o.target_pdf = 0.0f;
    o.sample_pos = cl.pos_radius.xyz;
    o.clearance_cm = 15.0f;

    float ndv = max(dot(N, V), 0.001f);
    // Recover true linear albedo/F0 from rt_recv without double-Fresnel attenuation (strictly preserves 0.0 black conductors!)
    float3 albedo = recv_col;
    float3 F0 = float3(0.04f);
    if (is_conductor) {
        F0 = clamp(recv_col / max(1.0f - 0.25f * rough, 0.70f), float3(0.0f), float3(1.0f));
        albedo = F0;
    } else {
        float3 F_ibl_d = float3(FresnelSchlickRoughness(half(ndv), half3(0.04h), half(rough)));
        albedo = clamp(recv_col / max(float3(1.0f) - F_ibl_d, float3(0.35f)), float3(0.0f), float3(1.0f));
    }
    float metallic = is_conductor ? 1.0f : 0.0f;
    float ltype = cl.type_cos_inner.x;
    float radius = max(cl.pos_radius.w, 1.0f);

    if (ltype < 0.5f) {
        // Point Light (exact UE5 inverse-square windowed attenuation matching EvaluateOpaquePbrLighting)
        float3 to_l = cl.pos_radius.xyz - P;
        float dist = length(to_l);
        if (dist >= radius) return o;
        float3 pl = to_l / max(dist, 1e-4f);
        float p_ndl = max(dot(N, pl), 0.0f);
        if (p_ndl <= 0.0f) return o;
        float ratio = dist / radius;
        float r2 = ratio * ratio;
        float win = clamp(1.0f - r2 * r2, 0.0f, 1.0f);
        float dist_m = dist * 0.01f;
        float att = (win * win) / (dist_m * dist_m + 0.35f * 0.35f);
        float3 p_rad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005f * att);
        float3 pH = normalize(V + pl);
        float p_ndh = max(dot(N, pH), 0.0f);
        float p_vdh = max(dot(V, pH), 0.0f);
        float3 pF = F0 + (1.0f - F0) * pow(1.0f - p_vdh, 5.0f);
        float pD = D_GGX(p_ndh, rough);
        float pG = G_Smith(ndv, p_ndl, rough);
        float3 pSpec = min((pD * pG * pF) / max(4.0f * ndv * p_ndl, 0.001f), float3(1.4f));
        float3 pKd = (1.0f - pF) * (1.0f - metallic);
        o.radiance = (pKd * albedo * (1.0f / 3.14159265f) + pSpec) * p_rad * p_ndl;
        float src_r = clamp(cl.type_cos_inner.w, 0.0f, min(dist * 0.18f, 35.0f));
        if (src_r > 0.25f) {
            float3 t_up = (abs(pl.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
            float3 t_a = normalize(cross(t_up, pl));
            float3 t_b = cross(pl, t_a);
            float a_r = sqrt(clamp(area_u.x, 0.0f, 0.9999f)) * src_r;
            float a_phi = 6.2831853f * area_u.y;
            o.sample_pos = cl.pos_radius.xyz + t_a * (cos(a_phi) * a_r) + t_b * (sin(a_phi) * a_r);
        } else {
            o.sample_pos = cl.pos_radius.xyz;
        }
        o.clearance_cm = max(src_r + 8.0f, 20.0f);
    } else if (ltype < 1.5f) {
        // Spot Light
        float3 to_l = cl.pos_radius.xyz - P;
        float dist = length(to_l);
        if (dist >= radius) return o;
        float3 sl = to_l / max(dist, 1e-4f);
        float s_ndl = max(dot(N, sl), 0.0f);
        if (s_ndl <= 0.0f) return o;
        float ct = dot(-sl, normalize(cl.dir_cos_outer.xyz));
        float cos_outer = cl.dir_cos_outer.w;
        float cos_inner = max(cl.type_cos_inner.y, cos_outer + 0.001f);
        float cone = clamp((ct - cos_outer) / (cos_inner - cos_outer), 0.0f, 1.0f);
        if (cone <= 0.0f) return o;
        float att = clamp(1.0f - (dist / radius), 0.0f, 1.0f);
        att = att * att * cone * cone;
        float3 s_rad = cl.color_inten.rgb * (cl.color_inten.w * 0.0008f * att);
        float3 sH = normalize(V + sl);
        float s_ndh = max(dot(N, sH), 0.0f);
        float s_vdh = max(dot(V, sH), 0.0f);
        float3 sF = F0 + (1.0f - F0) * pow(1.0f - s_vdh, 5.0f);
        float sD = D_GGX(s_ndh, rough);
        float sG = G_Smith(ndv, s_ndl, rough);
        float3 sSpec = min((sD * sG * sF) / max(4.0f * ndv * s_ndl, 0.001f), float3(1.4f));
        float3 sKd = (1.0f - sF) * (1.0f - metallic);
        o.radiance = (sKd * albedo * (1.0f / 3.14159265f) + sSpec) * s_rad * s_ndl;
        o.clearance_cm = max(cl.type_cos_inner.w, 12.0f);
    } else if (ltype < 2.5f) {
        // Rect Area Light (LTC when in frame.rect_lights[0..3], else analytical area falloff)
        int ridx = int(round(cl.type_cos_inner.w));
        if (ridx >= 0 && ridx < 4) {
            GpuRectLight rl = frame.rect_lights[uint(ridx)];
            o.radiance = EvaluateRectLightLTC(P, N, V, rough, albedo, F0, metallic, rl);
            float2 jitter = (area_u * 2.0f - 1.0f);
            o.sample_pos = rl.pos_radius.xyz + rl.right_width.xyz * (jitter.x * rl.right_width.w)
                         + rl.up_height.xyz * (jitter.y * rl.up_height.w);
            o.clearance_cm = 12.0f;
        } else {
            float3 to_l = cl.pos_radius.xyz - P;
            float dist = length(to_l);
            if (dist >= radius * 1.4f) return o;
            float3 rl_dir = to_l / max(dist, 1e-4f);
            float r_ndl = max(dot(N, rl_dir), 0.0f);
            float front = max(dot(-rl_dir, normalize(cl.dir_cos_outer.xyz)), 0.0f);
            if (r_ndl <= 0.0f || front <= 0.0f) return o;
            float att = clamp(1.0f - dist / (radius * 1.4f), 0.0f, 1.0f);
            att *= att;
            float area_m2 = max(cl.dir_cos_outer.w * cl.type_cos_inner.y * 4.0f * 0.0001f, 0.05f);
            float dist_m = dist * 0.01f;
            float form = (area_m2 * front) / (dist_m * dist_m + area_m2 + 0.15f);
            o.radiance = (albedo * (1.0f - metallic) * (1.0f / 3.14159265f)) * cl.color_inten.rgb * (cl.color_inten.w * 0.0006f * form * att) * r_ndl;
            o.clearance_cm = 12.0f;
        }
    } else {
        // Standalone Emissive Area Light (physical spherical solid-angle irradiance)
        float3 to_l = cl.pos_radius.xyz - P;
        float dist = length(to_l);
        if (dist >= radius || dist < 1.0f) return o;
        float3 el = to_l / dist;
        float e_ndl = max(dot(N, el), 0.0f);
        if (e_ndl <= 0.0f) return o;
        float ratio = dist / radius;
        float r2 = ratio * ratio;
        float win = clamp(1.0f - r2 * r2, 0.0f, 1.0f);
        float src_r = max(cl.type_cos_inner.w, 4.0f);
        float src_m = src_r * 0.01f;
        float dist_m = dist * 0.01f;
        float solid_att = (src_m * src_m * win * win) / (dist_m * dist_m + src_m * src_m + 0.04f);
        float3 e_rad = cl.color_inten.rgb * (solid_att * 0.35f);
        o.radiance = (albedo * (1.0f - metallic) * (1.0f / 3.14159265f)) * e_rad * e_ndl;
        o.clearance_cm = max(src_r + 6.0f, 12.0f);
    }

    o.radiance = max(o.radiance, float3(0.0f));
    o.target_pdf = RtLuminance(o.radiance);
    return o;
}

static inline bool TraceRestirDiVisibilityMsl(
    float3 P,
    float3 N,
    float3 V,
    float cam_d,
    float3 sample_pos,
    float clearance_cm,
    raytracing::instance_acceleration_structure tlas,
    device const GpuRtInstanceGeom* inst_geom,
    uint inst_count,
    bool has_masked)
{
    float3 to_l = sample_pos - P;
    float dist = length(to_l);
    if (dist <= clearance_cm + 2.0f) return true;
    float3 dir = to_l / dist;
    float ndl = max(dot(N, dir), 0.0f);
    if (ndl <= 1e-4f) return false;
    // Camera-facing view offset + shading-normal bias prevents grazing normal-mapped slat/bevel self-shadow acne
    // while keeping tight min_t so close foliage leaves & tabletop props still cast crisp local shadows!
    float normal_bias = clamp(0.55f + dist * 0.0008f + (1.0f - ndl) * 1.50f, 0.55f, 3.5f);
    float view_bias   = clamp(0.65f + cam_d * 0.0010f, 0.65f, 3.0f);
    float min_t       = 1.6f;
    float max_t       = max(dist - clearance_cm, min_t + 0.5f);
    if (max_t <= min_t + 0.5f) return true;

    raytracing::ray lray;
    lray.origin = P + N * normal_bias + V * view_bias;
    lray.direction = dir;
    lray.min_distance = min_t;
    lray.max_distance = max_t;
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> isect;
    isect.assume_geometry_type(raytracing::geometry_type::triangle);
    if (!has_masked || !inst_geom || inst_count == 0u) {
        isect.accept_any_intersection(true);
        return (isect.intersect(lray, tlas, 0x01u).type != raytracing::intersection_type::triangle);
    }
    // Single-traversal solid (0x01) + bindless alpha-tested foliage (0x02): never traverses the TLAS twice on open rays!
    isect.accept_any_intersection(false);
    for (int step = 0; step < 3; ++step) {
        auto hit = isect.intersect(lray, tlas, 0x03u);
        if (hit.type != raytracing::intersection_type::triangle) {
            return true;
        }
        uint iid = min(hit.instance_id, inst_count - 1u);
        GpuRtInstanceGeom g = inst_geom[iid];
        if ((g.geom_info.w & 16u) == 0u) {
            return false; // Solid opaque occluder
        }
        float hit_alpha = SampleRtHitAlphaMsl(g, hit.primitive_id, hit.triangle_barycentric_coord, hit.distance);
        if (hit_alpha >= 0.40f) {
            return false; // Solid foliage leaf occludes local light
        }
        float next_t = hit.distance + 0.5f;
        if (next_t >= lray.max_distance) return true;
        lray.min_distance = next_t;
    }
    return true;
}

// ReSTIR DI Pass 1: Fused Initial RIS (exact enumeration <=16 lights, 16-cand stratified >16) +
// Initial HW RT Visibility Ray + Camera-Relative Temporal Reservoir Reuse
kernel void rt_restir_di_temporal_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& di_params                                  [[buffer(2)]], // x=frame_counter, y=light_count, z=reset_history(0/1), w=(has_masked<<31)|inst_count
    device const GpuClusteredLight* restir_lights              [[buffer(3)]],
    device const GpuRtInstanceGeom* inst_geom                  [[buffer(4)]],
    depth2d<float, access::sample> depth_tex                   [[texture(0)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(1)]],
    texture2d<float, access::sample> rt_recv_tex               [[texture(2)]],
    texture2d<float, access::sample> prev_depth_tex            [[texture(3)]],
    texture2d<float, access::sample> prev_normal_tex           [[texture(4)]],
    texture2d<float, access::sample> prev_res_tex              [[texture(5)]],
    texture2d<float, access::write> out_res_tex                [[texture(6)]],
    sampler nearest_samp                                       [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_res_tex.get_width();
    uint h = out_res_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    const uint kInvalidLight = 0xFFFFFFFFu;
    uint light_cnt = di_params.y;
    if (light_cnt == 0u) {
        out_res_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float d = depth_tex.sample(nearest_samp, uv);
    float4 nr = normal_rough_tex.sample(nearest_samp, uv);
    if (d >= 0.9998f || nr.a <= 0.001f) {
        out_res_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d, frame);
    float3 N = normalize(nr.xyz * 2.0f - 1.0f);
    float rough = clamp(nr.a, 0.04f, 0.98f);
    float3 to_cam = frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float3 V = to_cam / max(cam_d, 1e-4f);
    bool is_conductor = false;
    float3 recv_col = UnpackRtReceiverRG8(rt_recv_tex.sample(nearest_samp, uv).rg, is_conductor);

    uint seed_f = di_params.x;
    float2 area_u = float2(RtIgnNoise(float2(gid), seed_f + 3u),
                           RtIgnNoise(float2(gid) + float2(19.7f, 7.3f), seed_f + 17u));

    // Initial RIS candidate selection over local scene lights
    uint sel_idx = kInvalidLight;
    float sel_pdf = 0.0f;
    float3 sel_pos = P;
    float sel_clear = 15.0f;
    float wsum = 0.0f;

    const bool exact_enum = (light_cnt <= 20u);
    uint cand_cnt = exact_enum ? light_cnt : 16u;
    float inv_src_pdf = exact_enum ? 1.0f : (float(light_cnt) / float(cand_cnt));

    for (uint ci = 0u; ci < cand_cnt; ++ci) {
        uint li = ci;
        if (!exact_enum) {
            float u_pick = RtHash12(float2(gid) + float2(float(ci) * 13.71f + float(seed_f & 255u) * 3.17f,
                                                         float(ci) * 29.13f + 7.91f));
            li = min(uint(u_pick * float(light_cnt)), light_cnt - 1u);
        }
        GpuClusteredLight cand_l = restir_lights[li];
        float3 d_cull = cand_l.pos_radius.xyz - P;
        float r_cull = max(cand_l.pos_radius.w, 1.0f) * ((cand_l.type_cos_inner.x > 1.5f && cand_l.type_cos_inner.x < 2.5f) ? 1.4f : 1.0f);
        if (dot(d_cull, d_cull) >= r_cull * r_cull) continue;
        RestirDiEvalOut ev = EvaluateRestirDiLightMsl(P, N, V, rough, recv_col, is_conductor,
                                                      cand_l, frame, area_u);
        if (ev.target_pdf > 1e-6f) {
            float wi = ev.target_pdf * inv_src_pdf;
            wsum += wi;
            float u_sel = RtHash12(float2(gid) + float2(float(ci) * 37.3f + float(seed_f & 255u) * 11.3f, 53.7f));
            if (sel_idx == kInvalidLight || u_sel * wsum < wi) {
                sel_idx = li;
                sel_pdf = ev.target_pdf;
                sel_pos = ev.sample_pos;
                sel_clear = ev.clearance_cm;
            }
        }
    }

    float cur_W = (sel_idx != kInvalidLight && sel_pdf > 1e-6f) ? (wsum / sel_pdf) : 0.0f;
    float cur_M = (sel_idx != kInvalidLight) ? 1.0f : 0.0f;

    // Initial Hardware RT Visibility Ray (solid 0x01u any-hit fast path; spatial_shade performs final foliage-tested ray!)
    uint di_inst_cnt   = (di_params.w & 0x7FFFFFFFu);
    if (sel_idx != kInvalidLight && cur_W > 0.0f && restir_lights[sel_idx].type_cos_inner.z > 0.5f) {
        if (!TraceRestirDiVisibilityMsl(P, N, V, cam_d, sel_pos, sel_clear, tlas, inst_geom, di_inst_cnt, false)) {
            cur_W = 0.0f;
        }
    }

    // Temporal Reservoir Reuse with Issue #106 Camera-Relative Reprojection
    uint out_idx = sel_idx;
    float out_pdf = sel_pdf;
    float comb_wsum = (sel_idx != kInvalidLight) ? (sel_pdf * cur_W * cur_M) : 0.0f;
    float comb_M = cur_M;

    if (di_params.z == 0u) {
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(P, frame);
        float inv_pw = 1.0f / max(abs(prev_clip.w), 1e-4f);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5f, -0.5f) + 0.5f;
        if (prev_clip.w > 0.01f && prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
            float4 pres = prev_res_tex.sample(nearest_samp, prev_uv);
            float prev_dist_m = length(frame.prev_camera_pos.xyz - P) * 0.01f;
            float4 prev_nr = prev_normal_tex.sample(nearest_samp, prev_uv);
            bool dist_ok = (pres.w > 0.005f && abs(pres.w - prev_dist_m) < max(0.12f, prev_dist_m * 0.035f));
            bool norm_ok = (prev_nr.a <= 0.001f) || (dot(N, normalize(prev_nr.xyz * 2.0f - 1.0f)) > 0.65f);
            if (dist_ok && norm_ok) {
                uint p_idx = as_type<uint>(pres.x);
                float p_W = isfinite(pres.y) ? clamp(pres.y, 0.0f, 32.0f) : 0.0f;
                float p_M = clamp(pres.z, 0.0f, 16.0f);
                if (p_idx < light_cnt && p_M > 0.5f) {
                    RestirDiEvalOut pev = EvaluateRestirDiLightMsl(P, N, V, rough, recv_col, is_conductor,
                                                                   restir_lights[p_idx], frame, area_u);
                    float w_prev = pev.target_pdf * p_W * p_M;
                    comb_wsum += w_prev;
                    comb_M += p_M;
                    float u_t = RtHash12(float2(gid) + float2(float(seed_f & 255u) * 19.3f, 67.1f));
                    if (w_prev > 0.0f && (out_idx == kInvalidLight || u_t * comb_wsum < w_prev)) {
                        out_idx = p_idx;
                        out_pdf = pev.target_pdf;
                    }
                }
            }
        }
    }
    (void)prev_depth_tex;

    float out_W = (out_idx != kInvalidLight && out_pdf > 1e-6f && comb_M > 0.0f)
        ? clamp((comb_wsum / comb_M) / out_pdf, 0.0f, 32.0f) : 0.0f;
    if (!isfinite(out_W)) out_W = 0.0f;
    float cur_dist_m = clamp(cam_d * 0.01f, 0.01f, 4096.0f);
    out_res_tex.write(float4(as_type<float>(out_idx), out_W, min(comb_M, 16.0f), cur_dist_m), gid);
}

// ReSTIR DI Pass 2: 5-Tap Edge-Stopping Spatial Reuse (Unbiased MIS Z_mis) + Final RT Visibility + PBR Shade
kernel void rt_restir_di_spatial_shade_kernel(
    constant GpuFrameConstants& frame                          [[buffer(0)]],
    raytracing::instance_acceleration_structure tlas           [[buffer(1)]],
    constant uint4& di_params                                  [[buffer(2)]], // x=frame_counter, y=light_count, z=spatial_radius_px, w=(has_masked<<31)|inst_count
    device const GpuClusteredLight* restir_lights              [[buffer(3)]],
    device const GpuRtInstanceGeom* inst_geom                  [[buffer(4)]],
    texture2d<float, access::sample> src_res_tex               [[texture(0)]],
    depth2d<float, access::sample> depth_tex                   [[texture(1)]],
    texture2d<float, access::sample> normal_rough_tex          [[texture(2)]],
    texture2d<float, access::sample> rt_recv_tex               [[texture(3)]],
    texture2d<float, access::write> out_di_raw_tex             [[texture(4)]],
    sampler nearest_samp                                       [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_di_raw_tex.get_width();
    uint h = out_di_raw_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    const uint kInvalidLight = 0xFFFFFFFFu;
    uint light_cnt = di_params.y;
    if (light_cnt == 0u) {
        out_di_raw_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, 1.0f, 0.0f), gid);
        return;
    }

    float2 src_texel = 1.0f / float2(float(max(src_res_tex.get_width(), 1u)), float(max(src_res_tex.get_height(), 1u)));
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float c_d = depth_tex.sample(nearest_samp, uv);
    float4 c_nr = normal_rough_tex.sample(nearest_samp, uv);
    if (c_d >= 0.9998f || c_nr.a <= 0.001f) {
        out_di_raw_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, 1.0f, 0.0f), gid);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, c_d, frame);
    float3 c_N = normalize(c_nr.xyz * 2.0f - 1.0f);
    float c_rough = clamp(c_nr.a, 0.04f, 0.98f);
    float3 to_cam = frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float3 V = to_cam / max(cam_d, 1e-4f);
    bool is_conductor = false;
    float3 recv_col = UnpackRtReceiverRG8(rt_recv_tex.sample(nearest_samp, uv).rg, is_conductor);

    uint seed_f = di_params.x;
    float2 area_u = float2(RtIgnNoise(float2(gid), seed_f + 23u),
                           RtIgnNoise(float2(gid) + float2(31.1f, 11.9f), seed_f + 37u));

    float4 cres = src_res_tex.sample(nearest_samp, uv);
    uint c_idx = as_type<uint>(cres.x);
    float c_W = isfinite(cres.y) ? clamp(cres.y, 0.0f, 32.0f) : 0.0f;
    float c_M = clamp(cres.z, 0.0f, 20.0f);

    uint out_idx = kInvalidLight;
    float out_pdf = 0.0f;
    float wsum = 0.0f;
    if (c_idx < light_cnt && c_W > 0.0f && c_M > 0.5f) {
        RestirDiEvalOut cev = EvaluateRestirDiLightMsl(P, c_N, V, c_rough, recv_col, is_conductor,
                                                       restir_lights[c_idx], frame, area_u);
        if (cev.target_pdf > 1e-6f) {
            out_idx = c_idx;
            out_pdf = cev.target_pdf;
            wsum = cev.target_pdf * c_W * c_M;
        }
    }

    float3 nb_P[5];
    float3 nb_N[5];
    float  nb_M[5];
    uint   nb_idx[5];
    bool   nb_zero_w[5];
    int nb_cnt = 0;

    float base_ang = RtIgnNoise(float2(gid), seed_f + 41u) * 6.2831853f;
    float rad_px = float(max(di_params.z, 5u));
    for (int s = 0; s < 5; ++s) {
        float r_off = sqrt((float(s) + 0.5f) / 5.0f) * rad_px;
        float ang = base_ang + float(s) * 2.3999632f;
        float2 suv = clamp(uv + float2(cos(ang), sin(ang)) * r_off * src_texel, float2(0.001f), float2(0.999f));
        float q_d = depth_tex.sample(nearest_samp, suv);
        float4 q_nr = normal_rough_tex.sample(nearest_samp, suv);
        if (q_d >= 0.9998f || q_nr.a <= 0.001f) continue;
        if (abs(c_d - q_d) > max(0.003f, (1.0f - min(c_d, q_d)) * 0.16f)) continue;
        float3 q_N = normalize(q_nr.xyz * 2.0f - 1.0f);
        if (dot(c_N, q_N) < 0.72f) continue;

        float4 qres = src_res_tex.sample(nearest_samp, suv);
        uint q_idx = as_type<uint>(qres.x);
        float q_W = isfinite(qres.y) ? clamp(qres.y, 0.0f, 32.0f) : 0.0f;
        float q_M = clamp(qres.z, 0.0f, 20.0f);
        if (q_M <= 0.5f || q_idx >= light_cnt) continue;

        // Track ALL geometrically compatible neighbors (including occluded q_W==0 reservoirs!) so Z_mis
        // stays strictly energy-conserving on multi-light scenes while excluding known-shadowed boundary neighbors!
        nb_P[nb_cnt] = ReconstructWorldPosUnjittered(suv, q_d, frame);
        nb_N[nb_cnt] = q_N;
        nb_M[nb_cnt] = q_M;
        nb_idx[nb_cnt] = q_idx;
        nb_zero_w[nb_cnt] = (q_W <= 0.0f);
        nb_cnt++;

        if (q_W > 0.0f) {
            RestirDiEvalOut qev = EvaluateRestirDiLightMsl(P, c_N, V, c_rough, recv_col, is_conductor,
                                                           restir_lights[q_idx], frame, area_u);
            float w_q = qev.target_pdf * q_W * q_M;
            wsum += w_q;
            float u_s = RtHash12(float2(gid) + float2(float(s) * 23.1f + float(seed_f & 255u) * 5.7f, 89.3f));
            if (w_q > 0.0f && (out_idx == kInvalidLight || u_s * wsum < w_q)) {
                out_idx = q_idx;
                out_pdf = qev.target_pdf;
            }
        }
    }

    if (out_idx == kInvalidLight || out_pdf <= 1e-6f || wsum <= 1e-6f) {
        out_di_raw_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, c_d, 0.0f), gid);
        return;
    }

    // Energy-conserving visibility-aware MIS denominator Z_mis:
    // - Center P's own c_M ALWAYS counts (win_l is verified visible at P right below, so P's RIS domain produced it!)
    // - Neighbor i counts if win_l is in range & front-facing at nb_P[i], EXCEPT when nb_zero_w[i] && nb_idx[i] == out_idx
    //   (proving for free that win_l is occluded across a shadow boundary at nb_P[i]!)
    GpuClusteredLight win_l = restir_lights[out_idx];
    float Z_mis = (c_M > 0.5f) ? c_M : 0.0f;
    float win_rad = max(win_l.pos_radius.w, 1.0f);
    float win_rad2 = win_rad * win_rad * ((win_l.type_cos_inner.x > 1.5f && win_l.type_cos_inner.x < 2.5f) ? 1.96f : 1.0f);
    for (int i = 0; i < nb_cnt; ++i) {
        if (nb_zero_w[i] && nb_idx[i] == out_idx) continue;
        float3 dvec = win_l.pos_radius.xyz - nb_P[i];
        if (dot(dvec, dvec) < win_rad2 && dot(nb_N[i], dvec) > 0.0f) {
            Z_mis += nb_M[i];
        }
    }

    float W_final = clamp((wsum / max(Z_mis, 1.0f)) / out_pdf, 0.0f, 16.0f);
    if (!isfinite(W_final) || W_final <= 1e-6f) {
        out_di_raw_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, c_d, 0.0f), gid);
        return;
    }

    RestirDiEvalOut fev = EvaluateRestirDiLightMsl(P, c_N, V, c_rough, recv_col, is_conductor, win_l, frame, area_u);
    if (fev.target_pdf <= 1e-6f) {
        out_di_raw_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, c_d, 0.0f), gid);
        return;
    }

    // Final Hardware RT Visibility Ray for the selected light at the exact receiver pixel P
    bool di_has_masked = ((di_params.w & 0x80000000u) != 0u);
    uint di_inst_cnt   = (di_params.w & 0x7FFFFFFFu);
    if (win_l.type_cos_inner.z > 0.5f) {
        if (!TraceRestirDiVisibilityMsl(P, c_N, V, cam_d, fev.sample_pos, fev.clearance_cm, tlas, inst_geom, di_inst_cnt, di_has_masked)) {
            out_di_raw_tex.write(float4(as_type<float>(kInvalidLight), 0.0f, c_d, 0.0f), gid);
            return;
        }
    }

    // Output validated visible reservoir (light_idx, W_final, depth, valid=1) for exact full-res 1080p BRDF shading!
    out_di_raw_tex.write(float4(as_type<float>(out_idx), W_final, c_d, 1.0f), gid);
}

// ReSTIR DI Pass 3: Full-Res Depth-Aware PBR Shade from Validated Half-Res Reservoirs + Camera-Relative Temporal EMA
// Preserves 100% of full-res 1080p normal-map bump & GGX specular detail with zero extra RT rays!
kernel void rt_restir_di_denoise_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant uint4& denoise_u                         [[buffer(1)]], // x=reset_history(0/1), y=light_count, z=frame_counter
    device const GpuClusteredLight* restir_lights     [[buffer(2)]],
    texture2d<float, access::sample> raw_res_tex      [[texture(0)]],
    texture2d<float, access::sample> prev_di_tex      [[texture(1)]],
    depth2d<float, access::sample> cur_depth_tex      [[texture(2)]],
    texture2d<float, access::sample> cur_normal_tex   [[texture(3)]],
    texture2d<float, access::sample> prev_depth_tex   [[texture(4)]],
    texture2d<float, access::sample> prev_normal_tex  [[texture(5)]],
    texture2d<float, access::write> out_di_tex        [[texture(6)]],
    texture2d<float, access::read> rt_recv_tex        [[texture(7)]],
    sampler linear_samp                               [[sampler(0)]],
    sampler nearest_samp                              [[sampler(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = out_di_tex.get_width();
    uint h = out_di_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    const uint kInvalidLight = 0xFFFFFFFFu;
    uint light_cnt = denoise_u.y;
    if (light_cnt == 0u) {
        out_di_tex.write(float4(0.0f), gid);
        return;
    }

    uint sw = max(raw_res_tex.get_width(), 1u);
    uint sh = max(raw_res_tex.get_height(), 1u);
    float2 sr_texel = 1.0f / float2(float(sw), float(sh));
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));

    // Fast 5-tap center+cross probe first: pixels far from all local lights exit immediately!
    // When active, gather a depth-aware 3x3 half-res neighborhood of validated reservoirs and shade EVERY
    // light at exact full-res (P, c_N, V, c_rough, albedo) — 3x-4x lower multi-light variance with ZERO extra RT rays
    // and 100% crisp full-res normal-map bump & GGX specular!
    bool full_res_res = (sw == w && sh == h);
    float2 base_uv = uv;
    if (!full_res_res) {
        float2 lr_pos = uv * float2(float(sw), float(sh));
        base_uv = (floor(lr_pos) + 0.5f) * sr_texel;
    }
    float4 rc = raw_res_tex.sample(nearest_samp, clamp(base_uv, float2(0.001f), float2(0.999f)));
    float4 rl = raw_res_tex.sample(nearest_samp, clamp(base_uv + float2(-sr_texel.x, 0.0f), float2(0.001f), float2(0.999f)));
    float4 rr = raw_res_tex.sample(nearest_samp, clamp(base_uv + float2( sr_texel.x, 0.0f), float2(0.001f), float2(0.999f)));
    float4 ru = raw_res_tex.sample(nearest_samp, clamp(base_uv + float2(0.0f, -sr_texel.y), float2(0.001f), float2(0.999f)));
    float4 rd = raw_res_tex.sample(nearest_samp, clamp(base_uv + float2(0.0f,  sr_texel.y), float2(0.001f), float2(0.999f)));
    const bool has_cur_tap = (rc.w + rl.w + rr.w + ru.w + rd.w >= 0.5f);
    if (!has_cur_tap && denoise_u.x != 0u) {
        out_di_tex.write(float4(0.0f), gid);
        return;
    }

    float c_d = cur_depth_tex.sample(nearest_samp, uv);
    float4 c_nr = cur_normal_tex.sample(nearest_samp, uv);
    if (c_d >= 0.9998f || c_nr.a <= 0.001f) {
        out_di_tex.write(float4(0.0f), gid);
        return;
    }

    // Exact full-res 1080p surface shading with zero dynamically-indexed arrays (zero register spill on Apple GPU!)
    float3 P = ReconstructWorldPosUnjittered(uv, c_d, frame);
    float3 to_cam = frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float cur_dist_m = clamp(cam_d * 0.01f, 0.01f, 4096.0f);
    float3 c_N = normalize(c_nr.xyz * 2.0f - 1.0f);

    float3 cur_filtered = float3(0.0f);
    float3 nb_min = float3(1e9f);
    float3 nb_max = float3(0.0f);
    if (has_cur_tap) {
        float c_rough = clamp(c_nr.a, 0.04f, 0.98f);
        float3 V = to_cam / max(cam_d, 1e-4f);
        bool is_conductor = false;
        float3 recv_col = UnpackRtReceiverRG8(rt_recv_tex.read(gid).rg, is_conductor);
        float2 area_u = float2(RtIgnNoise(float2(gid), denoise_u.z + 23u),
                               RtIgnNoise(float2(gid) + float2(31.1f, 11.9f), denoise_u.z + 37u));
        float d_scale = 3.6f / max(0.0022f, (1.0f - c_d) * 0.12f);

        // 5-tap depth-aware cross gather reuses rc/rl/rr/ru/rd ALREADY fetched above (zero extra reservoir reads,
        // 44% less bandwidth + lower register pressure + full 3x3-wide half-res coverage & crisp 1080p normal/GGX BRDF!)
        uint cached_li = kInvalidLight;
        float3 cached_rad = float3(0.0f);
        float3 sum_rad = float3(0.0f);
        float tot_bw = 0.0f;

        for (int ti = 0; ti < 5; ++ti) {
            float4 r = (ti == 0) ? rc : ((ti == 1) ? rl : ((ti == 2) ? rr : ((ti == 3) ? ru : rd)));
            float b = (ti == 0) ? 1.0f : 0.55f;
            float dw = (ti == 0 && full_res_res) ? 1.0f : exp(-abs(c_d - r.z) * d_scale);
            float wt = b * (dw + 1e-4f);
            tot_bw += wt;
            float3 t_rad = float3(0.0f);
            if (r.w > 0.5f) {
                uint li = as_type<uint>(r.x);
                float lw = (li < light_cnt && isfinite(r.y) && r.y > 0.0f) ? clamp(r.y, 0.0f, 16.0f) : 0.0f;
                if (lw > 0.0f) {
                    if (li != cached_li) {
                        cached_li = li;
                        cached_rad = EvaluateRestirDiLightMsl(P, c_N, V, c_rough, recv_col, is_conductor,
                                                              restir_lights[li], frame, area_u).radiance;
                    }
                    t_rad = FireflySoftClamp(cached_rad * lw, 14.0f, 36.0f);
                }
            }
            sum_rad += t_rad * wt;
            nb_min = min(nb_min, t_rad);
            nb_max = max(nb_max, t_rad);
        }
        if (nb_min.x > 1e8f) nb_min = float3(0.0f);
        cur_filtered = sum_rad / max(tot_bw, 1e-4f);
    } else {
        nb_min = float3(0.0f);
    }
    float3 out_di = cur_filtered;

    // Issue #106 Full-Res Camera-Relative Temporal EMA using exact full-res linear distance in prev_di_tex.a!
    // Never slams converged history to 0.0 on a stochastic zero-tap frame (smooth temporal decay instead!).
    if (denoise_u.x == 0u) {
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(P, frame);
        float inv_pw = 1.0f / max(abs(prev_clip.w), 1e-4f);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5f, -0.5f) + 0.5f;
        if (prev_clip.w > 0.01f && prev_uv.x >= 0.001f && prev_uv.x <= 0.999f && prev_uv.y >= 0.001f && prev_uv.y <= 0.999f) {
            float prev_dist_m = length(frame.prev_camera_pos.xyz - P) * 0.01f;
            float4 prev_n = prev_di_tex.sample(nearest_samp, prev_uv);
            // Validate strictly on exact full-res linear distance (prev_n.a) + neighborhood clamping —
            // avoids rejecting bumpy normal-mapped surfaces due to half-res prev_normal_tex mismatch!
            if (prev_n.a > 0.005f && abs(prev_n.a - prev_dist_m) < max(0.08f, prev_dist_m * 0.025f)) {
                float3 raw_hist = max(prev_di_tex.sample(linear_samp, prev_uv).rgb, float3(0.0f));
                if (has_cur_tap) {
                    float3 hist = clamp(raw_hist, nb_min * 0.50f, nb_max * 1.65f + float3(0.04f));
                    out_di = mix(hist, cur_filtered, 0.14f);
                } else if (dot(raw_hist, float3(1.0f)) > 1e-5f) {
                    out_di = raw_hist * 0.86f;
                }
            }
        }
    }
    (void)prev_depth_tex;
    (void)prev_normal_tex;
    if (!all(isfinite(out_di))) out_di = float3(0.0f);
    out_di_tex.write(float4(max(out_di, float3(0.0f)), cur_dist_m), gid);
}

// Phase 1 Direct Resolve: Full-Res In-Place Read/Write Resolve of RT Soft Sun Shadows + ReSTIR DI into hdr_color_tex_
kernel void rt_direct_resolve_kernel(
    constant GpuFrameConstants& frame                      [[buffer(0)]],
    constant uint4& resolve_u                              [[buffer(1)]], // x=sun_shadow_on, y=restir_di_on
    texture2d<float, access::read_write> hdr_color_tex     [[texture(0)]],
    texture2d<float, access::read> sun_direct_tex          [[texture(1)]],
    texture2d<float, access::read> rt_sun_shadow_tex       [[texture(2)]],
    texture2d<float, access::sample> restir_di_tex         [[texture(3)]],
    depth2d<float, access::sample> depth_tex               [[texture(4)]],
    texture2d<float, access::sample> normal_rough_tex      [[texture(5)]],
    texture2d<float, access::read> rt_recv_tex             [[texture(6)]],
    sampler linear_samp                                    [[sampler(0)]],
    sampler nearest_samp                                   [[sampler(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = hdr_color_tex.get_width();
    uint h = hdr_color_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 hdr = hdr_color_tex.read(gid);
    if (hdr.a < 1.5f) return; // Non-deferred pixel (sky, custom material, translucent, debug)

    float amb_luma = max(hdr.a - 2.0f, 0.0f);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 add_rad = float3(0.0f);

    if (resolve_u.x != 0u) {
        float3 sun_dir_rad = max(sun_direct_tex.read(gid).rgb, float3(0.0f));
        float sun_vis = clamp(rt_sun_shadow_tex.read(gid).r, 0.0f, 1.0f);
        add_rad += sun_dir_rad * sun_vis;
    }

    if (resolve_u.y != 0u) {
        // ReSTIR DI Pass 3 already shaded exact full-res 1080p PBR BRDF (albedo, normal-map, GGX spec) into RG11B10F!
        add_rad += max(restir_di_tex.sample(nearest_samp, uv).rgb, float3(0.0f));
    }
    (void)normal_rough_tex;
    (void)rt_recv_tex;
    (void)linear_samp;

    // Exact algebraic aerial-perspective fog attenuation matching EvaluateOpaquePbrLighting
    float fog_w = 0.0f;
    uint flags = uint(frame.jitter_params.w);
    if ((flags & 16u) != 0u && (flags & 128u) == 0u) {
        float d = depth_tex.sample(nearest_samp, uv);
        if (d < 0.9998f) {
            float3 wp = ReconstructWorldPosUnjittered(uv, d, frame);
            float dist_m = length(frame.camera_pos.xyz - wp) * 0.01f;
            float height_falloff = exp(-max(wp.z, 0.0f) * 0.00022f);
            float fog_k = (frame.fog_params.x > 1e-6f) ? (frame.fog_params.x * 16.0f) : 0.00015f;
            fog_w = clamp(1.0f - exp(-dist_m * (fog_k + fog_k * 0.5f * height_falloff)), 0.0f, 0.26f);
        }
    }

    float3 final_col = hdr.rgb + add_rad * (1.0f - fog_w);
    if (!all(isfinite(final_col))) final_col = hdr.rgb;
    float tot_luma = dot(final_col, float3(0.2126f, 0.7152f, 0.0722f));
    float amb_ratio = clamp(amb_luma / max(tot_luma, 1e-4f), 0.0f, 1.0f);
    hdr_color_tex.write(float4(final_col, amb_ratio), gid);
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
    uint2 px_sc = gid * 2u;
    if (px_sc.x >= w || px_sc.y >= h) return;
    float d = depth_tex.read(px_sc);
    if (d >= 0.9998f || d <= 0.0f) return;

    float2 uv = (float2(px_sc) + 0.5f) / float2(float(w), float(h));
    float3 wp = ReconstructWorldPos(uv, d, frame);
    float cam_dist = length(wp - frame.camera_pos.xyz);
    uint pages_per_axis = max(vsm_u.params.y, 1u);
    uint pages_per_clipmap = pages_per_axis * pages_per_axis;

    uint lvl = 3u;
    if (cam_dist < 600.0f) lvl = 0u;
    else if (cam_dist < 1900.0f) lvl = 1u;
    else if (cam_dist < 6600.0f) lvl = 2u;

    float4 sc = vsm_u.clipmap_vp[lvl] * float4(wp, 1.0f);
    if (abs(sc.w) < 1e-5f) return;
    float3 ndc = sc.xyz / sc.w;
    float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (suv.x >= 0.002f && suv.x <= 0.998f && suv.y >= 0.002f && suv.y <= 0.998f &&
        ndc.z > 0.0f && ndc.z < 1.0f) {
        uint vx = min(pages_per_axis - 1u, uint(floor(suv.x * float(pages_per_axis))));
        uint vy = min(pages_per_axis - 1u, uint(floor(suv.y * float(pages_per_axis))));
        uint flat_idx = lvl * pages_per_clipmap + vy * pages_per_axis + vx;
        atomic_store_explicit(&page_req_buf[flat_idx], 1u, memory_order_relaxed);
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

// ============================================================================
// Wave 5 Track 3 & 5: Per-Object Motion Vectors (RGBA16F: xy=vel, z=valid) + Semantic Actor Pick ID (R32Uint)
// Issues #64 & #65: Halton-jittered raster position, unjittered velocity, hardware instancing
// ============================================================================
struct ObjectVelPickUniforms {
    float4x4 model;
    float4x4 prev_model;
    uint4    id_flags; // x = actor_pick_id, y = has_prev_skinned_pos
};

struct ObjectVelPickVSOut {
    float4 position  [[position]];
    float4 curr_clip;
    float4 prev_clip;
    uint   actor_pick_id [[flat]];
};

struct ObjectVelPickMRTOut {
    float4 velocity      [[color(0)]];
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
    float3 curr_local = float3(v.pos);
    float3 prev_local = (obj.id_flags.y != 0u) ? prev_skinned_pos[vid].xyz : curr_local;
    ObjectVelPickVSOut o;
    o.curr_clip = ProjectModelVertexCurrCameraRelative(obj.model, curr_local, frame);
    o.prev_clip = ProjectModelVertexPrevCameraRelative(obj.prev_model, prev_local, frame);
    o.position = o.curr_clip;
    o.position.xy += frame.jitter_params.xy * o.curr_clip.w;
    o.actor_pick_id = obj.id_flags.x;
    return o;
}

vertex ObjectVelPickVSOut object_vel_pick_instanced_vs(
    device const GpuVertex* verts              [[buffer(0)]],
    constant GpuFrameConstants& frame          [[buffer(1)]],
    constant ObjectVelPickUniforms& obj        [[buffer(2)]],
    device const float4* prev_skinned_pos      [[buffer(3)]],
    device const float4x4* instance_models     [[buffer(4)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]])
{
    (void)prev_skinned_pos;
    GpuVertex v = verts[vid];
    float3 local_p = float3(v.pos);
    float4x4 m = instance_models[iid];
    ObjectVelPickVSOut o;
    o.curr_clip = ProjectModelVertexCurrCameraRelative(m, local_p, frame);
    o.prev_clip = ProjectModelVertexPrevCameraRelative(m, local_p, frame);
    o.position = o.curr_clip;
    o.position.xy += frame.jitter_params.xy * o.curr_clip.w;
    o.actor_pick_id = obj.id_flags.x;
    return o;
}

fragment ObjectVelPickMRTOut object_vel_pick_fs(ObjectVelPickVSOut in [[stage_in]]) {
    float2 curr_uv = in.curr_clip.xy / max(abs(in.curr_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
    float2 prev_uv = in.prev_clip.xy / max(abs(in.prev_clip.w), 1e-4f) * float2(0.5f, -0.5f) + 0.5f;
    ObjectVelPickMRTOut o;
    o.velocity = float4(prev_uv - curr_uv, 1.0f, 0.0f);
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

    float d = depth_tex.sample(kDepthNearestSamp, in.uv);
    float3 L = normalize(frame.sun_dir.xyz);
    if (d < 0.9998f) {
        // Project volumetric cloud shadows onto world terrain & actors
        float3 wp = ReconstructWorldPos(in.uv, d, frame);
        float mid_z = 0.5f * (cu.altitude_coverage.x + cu.altitude_coverage.y);
        float t_sh = max((mid_z - wp.z) / max(abs(L.z), 0.15f), 0.0f);
        float3 sp = wp + L * t_sh;
        float cd = SampleCloudDensity3D(sp, cu, cloud_noise, wrap_samp);
        half sh_trans = half(mix(1.0f, exp(-cd * 2.8f), clamp(cu.scattering_wind.w, 0.0f, 1.0f)));
        return float4(float3(half3(base_col.rgb) * clamp(sh_trans, 0.30h, 1.0h)), base_col.a);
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
    half phase = half(mix(HGPhaseCloud(cos_t, cu.scattering_wind.x), HGPhaseCloud(cos_t, cu.scattering_wind.y), 0.30f));
    half3 sun_col_h = half3(frame.sun_color.rgb);
    half3 sky_col_h = half3(frame.sky_color.rgb);

    half trans = 1.0h;
    half3 light_accum = half3(0.0h);
    for (int i = 0; i < kSteps; ++i) {
        if (trans < 0.02h) break;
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
            half beer = half(exp(-sun_od * 1.45f));
            half powder = 1.0h - half(exp(-sun_od * 2.8f));
            half scatter = max(beer, 0.28h * half(exp(-sun_od * 0.35f))) * mix(0.65h, 1.35h, powder);
            half3 sun_lit = sun_col_h * (2.6h * scatter * (0.45h + phase * 1.8h));
            half h_frac = half(clamp((p.z - base_z) / (top_z - base_z), 0.0f, 1.0f));
            half3 amb_lit = mix(sky_col_h * 0.42h, sky_col_h * 0.85h, h_frac);
            half step_trans = half(exp(-dens * 0.000018f * step_len));
            light_accum += trans * (sun_lit + amb_lit) * (1.0h - step_trans);
            trans *= step_trans;
        }
    }
    half horizon_fade = half(smoothstep(0.025f, 0.14f, rd.z));
    half3 base_h = half3(base_col.rgb);
    half3 final_col = mix(base_h, base_h * trans + light_accum, horizon_fade);
    return float4(float3(final_col), base_col.a);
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

    float d = depth_tex.sample(kDepthNearestSamp, in.uv);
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
    // IGN ray-start jitter eliminates 48-step volumetric slice banding on fireballs & explosions
    float jitter = fract(52.9829189f * fract(dot(floor(in.position.xy), float2(0.06711056f, 0.00583715f))));
    // Henyey-Greenstein forward scattering phase (g = 0.42) for realistic sunlit smoke silver-lining
    float cos_th = dot(rd, L);
    float hg_g = 0.42f;
    float hg_denom = max(1.0f + hg_g * hg_g - 2.0f * hg_g * cos_th, 0.15f);
    float hg_phase = clamp((1.0f - hg_g * hg_g) / (hg_denom * sqrt(hg_denom)), 0.55f, 2.25f);

    float trans = 1.0f;
    float3 accum = float3(0.0f);
    for (int i = 0; i < kSteps; ++i) {
        if (trans < 0.015f) break;
        float t = t_enter + (float(i) + jitter) * step_len;
        float3 wp = ro + rd * t;
        float3 uvw = (wp - bmin) * inv_span;
        float4 cell = fluid_vol_tex.sample(clamp_samp, uvw);
        float dens = max(cell.r, 0.0f) * dens_scale;
        float temp = max(cell.g, 0.0f);
        if (dens > 0.004f || temp > 0.04f) {
            // Directional smoke self-shadowing + internal fire-core glow illuminating nearby billowing smoke
            float3 suvw = clamp(uvw + L * 0.12f, float3(0.0f), float3(1.0f));
            float4 s_cell = fluid_vol_tex.sample(clamp_samp, suvw);
            float s_dens = max(s_cell.r, 0.0f) * dens_scale;
            float smoke_shadow = exp(-s_dens * 1.6f);
            float near_fire = max(temp, max(s_cell.g, fluid_vol_tex.sample(clamp_samp, clamp(uvw - float3(0.0f, 0.0f, 0.08f), float3(0.0f), float3(1.0f))).g));
            float3 fire_scatter = FireBlackbodyRamp(near_fire * 0.72f) * (fire_int * 0.14f);
            float3 smoke_col = (frame.sun_color.rgb * (0.90f * smoke_shadow * hg_phase) + frame.sky_color.rgb * 0.32f + fire_scatter) * float3(0.45f, 0.43f, 0.42f);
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
    // 2nd-Order RK2 Midpoint + Exact Sub-Voxel Taylor Trilinear-Diffusion Cancellation (O(h^3), 0 error on integer shifts!)
    float3 step_uvw = (cur_v * dt) / fdim * 6.0f;
    float3 mid_uvw = clamp(uvw - 0.5f * step_uvw, float3(0.001f), float3(0.999f));
    float3 mid_v = vel_mid.sample(clamp_samp, mid_uvw).xyz + vort_f * dt;
    float3 back_uvw = clamp(uvw - (mid_v * dt) / fdim * 6.0f, float3(0.001f), float3(0.999f));
    float3 inv_fdim = 1.0f / max(fdim, float3(1.0f));

    float3 adv_v = vel_mid.sample(clamp_samp, back_uvw).xyz + vort_f * dt;
    float4 adv_s = scalar_mid.sample(clamp_samp, back_uvw);
    float3 bf = fract(max(back_uvw * fdim - 0.5f, float3(0.0f)));
    float3 wt = 0.5f * bf * (1.0f - bf);
    float4 s_xm = scalar_mid.sample(clamp_samp, clamp(back_uvw - float3(inv_fdim.x, 0.0f, 0.0f), float3(0.001f), float3(0.999f)));
    float4 s_xp = scalar_mid.sample(clamp_samp, clamp(back_uvw + float3(inv_fdim.x, 0.0f, 0.0f), float3(0.001f), float3(0.999f)));
    float4 s_ym = scalar_mid.sample(clamp_samp, clamp(back_uvw - float3(0.0f, inv_fdim.y, 0.0f), float3(0.001f), float3(0.999f)));
    float4 s_yp = scalar_mid.sample(clamp_samp, clamp(back_uvw + float3(0.0f, inv_fdim.y, 0.0f), float3(0.001f), float3(0.999f)));
    float4 s_zm = scalar_mid.sample(clamp_samp, clamp(back_uvw - float3(0.0f, 0.0f, inv_fdim.z), float3(0.001f), float3(0.999f)));
    float4 s_zp = scalar_mid.sample(clamp_samp, clamp(back_uvw + float3(0.0f, 0.0f, inv_fdim.z), float3(0.001f), float3(0.999f)));
    float4 d2 = wt.x * (s_xp + s_xm - 2.0f * adv_s)
              + wt.y * (s_yp + s_ym - 2.0f * adv_s)
              + wt.z * (s_zp + s_zm - 2.0f * adv_s);
    float4 s_min = min(adv_s, min(min(min(s_xm, s_xp), min(s_ym, s_yp)), min(s_zm, s_zp)));
    float4 s_max = max(adv_s, max(max(max(s_xm, s_xp), max(s_ym, s_yp)), max(s_zm, s_zp)));
    adv_s = clamp(adv_s - d2, s_min, s_max);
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

// Issue #68: 4x4x4 threadgroup shared-memory halo caching cuts global 3D reads by ~3x
kernel void fluid3d_jacobi_pressure_kernel(
    constant GpuFluidStepParamsMsl& fp          [[buffer(0)]],
    texture3d<float, access::read>  press_src   [[texture(0)]],
    texture3d<float, access::read>  div_tex     [[texture(1)]],
    texture3d<float, access::write> press_dst   [[texture(2)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    uint3 dim = fp.dims.xyz;
    uint3 lim = uint3(max(dim.x, 1u) - 1u, max(dim.y, 1u) - 1u, max(dim.z, 1u) - 1u);
    threadgroup float tg_p[6][6][6];

    uint3 cg = min(gid, lim);
    uint lx = lid.x + 1u;
    uint ly = lid.y + 1u;
    uint lz = lid.z + 1u;
    tg_p[lz][ly][lx] = press_src.read(cg).r;

    if (lid.x == 0u) tg_p[lz][ly][0u] = press_src.read(uint3(cg.x > 0u ? cg.x - 1u : 0u, cg.y, cg.z)).r;
    if (lid.x == 3u) tg_p[lz][ly][5u] = press_src.read(uint3(min(cg.x + 1u, lim.x), cg.y, cg.z)).r;
    if (lid.y == 0u) tg_p[lz][0u][lx] = press_src.read(uint3(cg.x, cg.y > 0u ? cg.y - 1u : 0u, cg.z)).r;
    if (lid.y == 3u) tg_p[lz][5u][lx] = press_src.read(uint3(cg.x, min(cg.y + 1u, lim.y), cg.z)).r;
    if (lid.z == 0u) tg_p[0u][ly][lx] = press_src.read(uint3(cg.x, cg.y, cg.z > 0u ? cg.z - 1u : 0u)).r;
    if (lid.z == 3u) tg_p[5u][ly][lx] = press_src.read(uint3(cg.x, cg.y, min(cg.z + 1u, lim.z))).r;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    float p_sum = tg_p[lz][ly][lx - 1u] + tg_p[lz][ly][lx + 1u] +
                  tg_p[lz][ly - 1u][lx] + tg_p[lz][ly + 1u][lx] +
                  tg_p[lz - 1u][ly][lx] + tg_p[lz + 1u][ly][lx];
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

// Issue #68: Single-dispatch on-chip threadgroup-memory 1D Stockham FFT for N <= 256
// Collapses 2*log2(N) global passes into just 2 passes (1 horizontal + 1 vertical)
kernel void ocean_fft_tg_1d_kernel(
    constant GpuOceanFftPassPushMsl& pp [[buffer(0)]],
    device const float2* in_h           [[buffer(1)]],
    device const float2* in_dx          [[buffer(2)]],
    device const float2* in_dy          [[buffer(3)]],
    device float2* out_h                [[buffer(4)]],
    device float2* out_dx               [[buffer(5)]],
    device float2* out_dy               [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    uint N = max(pp.grid_size, 2u);
    if (tgid >= N || tid >= N || N > 256u) return;
    threadgroup float2 tg_h[2][256];
    threadgroup float2 tg_dx[2][256];
    threadgroup float2 tg_dy[2][256];

    uint idx = (pp.horizontal != 0u) ? (tgid * N + tid) : (tid * N + tgid);
    tg_h[0][tid] = in_h[idx];
    tg_dx[0][tid] = in_dx[idx];
    tg_dy[0][tid] = in_dy[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stages = pp.stage; // total log2(N) stages
    uint half_N = N >> 1u;
    uint cur = 0u;
    for (uint s = 0u; s < stages; ++s) {
        uint nxt = cur ^ 1u;
        uint sub_len = 1u << s;
        uint j = tid & (sub_len - 1u);
        uint blk = tid >> s;
        uint src0 = (blk >> 1u) * sub_len + j;
        uint src1 = src0 + half_N;
        bool upper = ((blk & 1u) != 0u);
        float angle = 3.14159265f * float(j) / float(sub_len);
        float2 tw = float2(cos(angle), sin(angle));
        if (upper) tw = -tw;

        tg_h[nxt][tid]  = tg_h[cur][src0]  + CplxMul(tw, tg_h[cur][src1]);
        tg_dx[nxt][tid] = tg_dx[cur][src0] + CplxMul(tw, tg_dx[cur][src1]);
        tg_dy[nxt][tid] = tg_dy[cur][src0] + CplxMul(tw, tg_dy[cur][src1]);
        cur = nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    out_h[idx]  = tg_h[cur][tid];
    out_dx[idx] = tg_dx[cur][tid];
    out_dy[idx] = tg_dy[cur][tid];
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

// Issue #73: Hardware 3D R16Float brick atlas lookup (1 trilinear tap vs 8 buffer loads)
static inline float SampleSparseBrickSdf(float3 world_pos,
                                         constant GpuSparseSdfHeaderMsl& hdr,
                                         device const uint* brick_index_table,
                                         texture3d<float, access::sample> brick_atlas)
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
    constexpr sampler atlas_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    uint aw = max(brick_atlas.get_width(), 8u);
    uint ah = max(brick_atlas.get_height(), 8u);
    uint ad = max(brick_atlas.get_depth(), 8u);
    uint cols = aw >> 3u;
    uint rows = ah >> 3u;
    uint bx = slot % cols;
    uint by = (slot / cols) % rows;
    uint bz = slot / (cols * rows);
    float3 local_v = clamp(gv - float3(bi) * 8.0f + 0.5f, float3(0.5f), float3(7.5f));
    float3 uvw = (float3(float(bx * 8u), float(by * 8u), float(bz * 8u)) + local_v) / float3(float(aw), float(ah), float(ad));
    return brick_atlas.sample(atlas_samp, uvw).r;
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
                                                      texture3d<float, access::sample> brick_atlas)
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
        float d = SampleSparseBrickSdf(p0 + dir * t, hdr, brick_index_table, brick_atlas);
        if (d < -vsz * 0.25f) return 0.0f;
        float penumbra = clamp((d + vsz * 0.25f) / max(t * 0.22f + vsz * 0.65f, 1e-3f), 0.0f, 1.0f);
        soft_vis = min(soft_vis, penumbra * penumbra * (3.0f - 2.0f * penumbra));
        if (soft_vis <= 0.01f) return 0.0f;
        t += max(d * 0.85f, vsz * 0.55f);
    }
    return soft_vis;
}

// Issues #60 & #73: Half-resolution gather + depth2d + 3D R16Float brick atlas + max-16 probe trace cap
kernel void sparse_gi_gather_kernel(
    constant GpuFrameConstants& frame             [[buffer(0)]],
    constant GpuSparseSdfHeaderMsl& hdr           [[buffer(1)]],
    device const uint* brick_index_table          [[buffer(2)]],
    device const GpuRadianceProbeMsl* probes      [[buffer(3)]],
    device const GpuProbeHashCellMsl* probe_hash  [[buffer(4)]],
    texture2d<float, access::read> normal_rough   [[texture(0)]],
    depth2d<float, access::read> depth_tex        [[texture(1)]],
    texture2d<float, access::write> gi_raw_out    [[texture(2)]],
    texture3d<float, access::sample> brick_atlas  [[texture(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint gw = gi_raw_out.get_width();
    uint gh = gi_raw_out.get_height();
    if (gid.x >= gw || gid.y >= gh) return;
    uint dw = depth_tex.get_width();
    uint dh = depth_tex.get_height();
    uint2 scale = uint2(max(dw / max(gw, 1u), 1u), max(dh / max(gh, 1u), 1u));
    uint2 full_px = min(gid * scale, uint2(max(dw, 1u) - 1u, max(dh, 1u) - 1u));

    float depth = depth_tex.read(full_px);
    if (depth >= 0.9999f || (hdr.brick_grid_dims.w == 0u && hdr.probe_params.w < 0.5f)) {
        gi_raw_out.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float2 uv = (float2(full_px) + 0.5f) / float2(float(dw), float(dh));
    float4 ndc = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, depth, 1.0f);
    float4 wp4 = frame.inv_view_proj * ndc;
    float3 world_pos = wp4.xyz / max(abs(wp4.w), 1e-6f);

    float4 nr = normal_rough.read(full_px);
    float3 world_n = normalize(nr.xyz * 2.0f - 1.0f + float3(0.0f, 0.0f, 1e-5f));

    // Smooth 4-tap cone-marched Distance-Field Ambient Occlusion (DFAO)
    float dfao = 1.0f;
    if (hdr.brick_grid_dims.w != 0u) {
        float vsz = max(hdr.grid_min_voxel.w, 5.0f);
        float occ = 0.0f;
        const float offs[4] = {vsz * 0.9f, vsz * 2.0f, vsz * 3.8f, vsz * 6.4f};
        const float wts[4]  = {0.35f, 0.30f, 0.22f, 0.13f};
        for (int k = 0; k < 4; ++k) {
            float d = SampleSparseBrickSdf(world_pos + world_n * offs[k], hdr, brick_index_table, brick_atlas);
            float ratio = smoothstep(-vsz * 0.2f, offs[k], d);
            occ += (1.0f - ratio) * wts[k];
        }
        dfao = clamp(1.0f - occ * 0.52f, 0.38f, 1.0f);
    }

    // O(1) GPU Spatial-Hashed World-Space Radiance Cache with bounded visibility trace budget (<= 16 traces/pixel)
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
        uint traces_used = 0u;
        constexpr uint kMaxTracesPerPixel = 16u;

        if (hash_mask > 0u) {
            int3 base_c = int3(floor(world_pos / cell));
            for (int dz = -1; dz <= 1 && traces_used < kMaxTracesPerPixel; ++dz) {
                for (int dy = -1; dy <= 1 && traces_used < kMaxTracesPerPixel; ++dy) {
                    for (int dx = -1; dx <= 1 && traces_used < kMaxTracesPerPixel; ++dx) {
                        uint slot = HashProbeCell3DMsl(base_c + int3(dx, dy, dz), hash_mask);
                        GpuProbeHashCellMsl hc = probe_hash[slot];
                        uint cnt = min(hc.count, 12u);
                        for (uint k = 0u; k < cnt && traces_used < kMaxTracesPerPixel; ++k) {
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
                            traces_used++;
                            float vis = TraceSparseBrickSdfSoftVisibility(
                                world_pos + world_n * 6.0f,
                                pr.pos_conf.xyz + pr.normal_oct.xyz * 6.0f,
                                hdr, brick_index_table, brick_atlas);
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
            uint lim = min(pcount, 256u);
            for (uint i = 0u; i < lim && traces_used < kMaxTracesPerPixel; ++i) {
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
                traces_used++;
                float vis = TraceSparseBrickSdfSoftVisibility(
                    world_pos + world_n * 6.0f,
                    pr.pos_conf.xyz + pr.normal_oct.xyz * 6.0f,
                    hdr, brick_index_table, brick_atlas);
                if (vis <= 0.01f) continue;
                float wt = exp(-d2 * inv_2s2) * smooth_win * n_w * plane_w * vis * max(pr.pos_conf.w, 0.1f);
                float3 p_irrad = max(pr.sh_l0.rgb + pr.sh_l1_dir.rgb * max(0.0f, ndot) * 0.3f, float3(0.0f));
                rad_sum += p_irrad * wt;
                w_sum += wt;
            }
        }
        if (w_sum > 1e-5f) {
            float fade_in = smoothstep(0.0f, 0.06f, w_sum);
            gi_bounce = (rad_sum / max(w_sum, 0.04f)) * fade_in;
        }
    }

    gi_raw_out.write(float4(gi_bounce, dfao), gid);
}

// Issues #60 & #73: Full-resolution 5x5 joint bilateral upsample from half-res gi_raw_in
kernel void sparse_gi_bilateral_compose_kernel(
    texture2d<float, access::read> hdr_in         [[texture(0)]],
    texture2d<float, access::read> gi_raw_in      [[texture(1)]],
    texture2d<float, access::read> normal_rough   [[texture(2)]],
    depth2d<float, access::read> depth_tex        [[texture(3)]],
    texture2d<float, access::write> hdr_out       [[texture(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = hdr_in.get_width();
    uint h = hdr_in.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 col = hdr_in.read(gid);
    float d0 = depth_tex.read(gid);
    if (d0 >= 0.9999f) {
        hdr_out.write(col, gid);
        return;
    }

    uint gw = max(gi_raw_in.get_width(), 1u);
    uint gh = max(gi_raw_in.get_height(), 1u);
    uint2 scale = uint2(max(w / gw, 1u), max(h / gh, 1u));
    int2 base_g = int2(gid / scale);
    uint2 full_lim = uint2(w - 1u, h - 1u);

    float3 n0 = normalize(normal_rough.read(gid).xyz * 2.0f - 1.0f + float3(0.0f, 0.0f, 1e-5f));
    const float kGauss[3] = {0.375f, 0.25f, 0.0625f};
    float4 accum = float4(0.0f);
    float w_tot = 0.0f;
    for (int oy = -2; oy <= 2; ++oy) {
        int gy = clamp(base_g.y + oy, 0, int(gh) - 1);
        float wy = kGauss[abs(oy)];
        for (int ox = -2; ox <= 2; ++ox) {
            int gx = clamp(base_g.x + ox, 0, int(gw) - 1);
            uint2 gc = uint2(uint(gx), uint(gy));
            uint2 fc = min(gc * scale, full_lim);
            float ds = depth_tex.read(fc);
            if (ds >= 0.9999f) continue;
            float3 ns = normalize(normal_rough.read(fc).xyz * 2.0f - 1.0f + float3(0.0f, 0.0f, 1e-5f));
            float nw = pow(max(dot(n0, ns), 0.0f), 8.0f);
            float dz = abs(ds - d0) / max(1.0f - d0, 0.002f);
            float dw = exp(-dz * 18.0f);
            float wt = wy * kGauss[abs(ox)] * nw * dw;
            accum += gi_raw_in.read(gc) * wt;
            w_tot += wt;
        }
    }
    uint2 center_g = uint2(clamp(base_g.x, 0, int(gw) - 1), clamp(base_g.y, 0, int(gh) - 1));
    float4 gi_dfao = (w_tot > 1e-5f) ? (accum / w_tot) : gi_raw_in.read(center_g);
    float dfao = clamp(gi_dfao.a, 0.35f, 1.0f);
    float3 out_rgb = col.rgb * dfao + gi_dfao.rgb * (0.42f * dfao);
    hdr_out.write(float4(out_rgb, col.a), gid);
}

// ============================================================================
// WAVE 7/8 TRACK 3 + Issues #59/#60/#65/#69/#70/#71:
// GPU-Driven Zero-Stutter Uber-Material Visibility Buffer (64-bit Atomic SW Raster,
// GPU Task Builder + HW ICB + SW Indirect Dispatch, Analytic UV/Normal Gradients,
// Tile Classification Early-Out, Hardware Bilinear PCF CSM)
// ============================================================================
struct GpuVisBufDrawDescMsl {
    float4x4 model;
    float4   base_color;          // rgb=albedo tint, a=opacity
    float4   mat_params;          // x=roughness, y=metallic, z=wet, w=actor_pick_id
    float4   emissive_params;     // x=emissive_strength, y=packed_emissive_rgb_bits, z=vcol_mode, w=hw_srgb_flag
    float4   bound_center_radius; // xyz=world bound center, w=world bound radius (<=0 falls back to meshlet sphere)
    uint4    mesh_offsets;        // x=vert_offset, y=meshlet_offset, z=meshlet_vert_offset, w=meshlet_tri_offset
    uint4    tex_indices;         // x=albedo_tex_slot (0=none), y=normal_slot, z=mra_slot, w=material_feature_bitmask
    uint4    meshlet_range;       // x=meshlet_count, y=first_task_base, z=rough_pack_mode (0=none,1=standalone,2=MRA,3=ORM,4=RM,5=glTF), w=lod_count
};

constant constexpr uint kVisBufMaxBindlessTextures = 1024u;

struct VisBufBindlessTextures {
    array<texture2d<float>, 1024> textures [[id(0)]];
};

struct GpuVisBufTaskMsl {
    uint draw_idx;
    uint local_meshlet_idx;
    uint global_meshlet_idx;
    uint pad;
};

struct GpuVisBufParamsMsl {
    float4 frustum_planes[6];
    uint   width;
    uint   height;
    uint   total_meshlets;
    uint   draw_count;
    uint   cluster_light_count;
    uint   tiles_x;
    uint   tiles_y;
    uint   flags; // bit0=tile_classify, bit1=resolve_depth, bit2=use_hw_icb, bit3=sky_aerial_active, bit4=surface_cache_active
    uint   max_tasks;
    float  proj_scale;
    float  sw_px_threshold;
    uint   rt_flags;
    float  cluster_error_px;
    uint   pad0;
    uint   pad1;
    uint   pad2;
};

struct VisBufHwOut {
    float4 pos [[position]];
    uint   task_id_hi [[flat]];
};

// Issue #71 + Phase 4A: GPU-driven VisBuf task builder (watertight cluster LOD error cut + frustum cull + SW/HW split + HW ICB encode + SW indirect dispatch)
kernel void visbuf_build_tasks_kernel(
    device const GpuFrameConstants*     frame              [[buffer(0)]],
    constant GpuVisBufParamsMsl&        vp                 [[buffer(1)]],
    device const GpuVisBufDrawDescMsl*  draws              [[buffer(2)]],
    device const GpuMeshlet*            all_meshlets       [[buffer(3)]],
    device const uint*                  all_meshlet_verts  [[buffer(4)]],
    device const uchar*                 all_meshlet_tris   [[buffer(5)]],
    device const GpuVertex*             all_verts          [[buffer(6)]],
    device GpuVisBufTaskMsl*            hw_tasks_out       [[buffer(7)]],
    device GpuVisBufTaskMsl*            sw_tasks_out       [[buffer(8)]],
    device atomic_uint*                 task_counters      [[buffer(9)]],  // [0]=hw_req, [1]=sw_req, [2]=hw_emit, [3]=sw_emit, [4]=culled_clusters, [5]=lod_selected_clusters
    device atomic_uint*                 sw_dispatch_args   [[buffer(10)]], // MTLDispatchThreadgroupsIndirectArguments
    constant IndirectArgBuf&            hw_icb_arg         [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    bool is_hw = false;
    bool is_sw = false;
    bool is_culled = false;
    bool is_lod_sel = false;
    uint draw_idx = 0u;
    uint local_mid = 0u;
    uint global_mid = 0u;
    uint tri_count = 0u;

    if (gid < vp.total_meshlets && vp.draw_count > 0u) {
        // O(log(draw_count)) binary search on prefix-summed meshlet_range.y
        uint lo = 0u;
        uint hi = vp.draw_count - 1u;
        while (lo < hi) {
            uint mid = (lo + hi + 1u) >> 1u;
            if (draws[mid].meshlet_range.y <= gid) lo = mid;
            else hi = mid - 1u;
        }
        draw_idx = lo;
        GpuVisBufDrawDescMsl d = draws[draw_idx];
        local_mid = gid - d.meshlet_range.y;
        if (local_mid < d.meshlet_range.x) {
            global_mid = d.mesh_offsets.y + local_mid;
            GpuMeshlet m = all_meshlets[global_mid];
            if (m.triangle_count > 0u) {
                float3 wc = (d.model * float4(float3(m.bound_center), 1.0f)).xyz;
                float sx = length(d.model[0].xyz);
                float sy = length(d.model[1].xyz);
                float sz = length(d.model[2].xyz);
                float max_s = max(0.001f, max(sx, max(sy, sz)));
                float wr = max(m.bound_radius * max_s, 1.0f);

                bool lod_selected = true;
                if (d.meshlet_range.w > 1u) {
                    float lod_dist = (d.bound_center_radius.w > 0.0f)
                        ? max(length(d.bound_center_radius.xyz - frame->camera_pos.xyz) - d.bound_center_radius.w, 1.0f)
                        : max(length(wc - frame->camera_pos.xyz) - wr, 1.0f);
                    float err_px = (m.lod_error * max_s * vp.proj_scale) / lod_dist;
                    float parent_px = (m.parent_error >= 1e20f) ? 1e30f : ((m.parent_error * max_s * vp.proj_scale) / lod_dist);
                    lod_selected = (err_px <= vp.cluster_error_px && parent_px > vp.cluster_error_px);
                } else {
                    lod_selected = (m.lod_level == 0u);
                }

                if (lod_selected) {
                    is_lod_sel = true;
                    bool in_frustum = true;
                    for (int p = 0; p < 6; ++p) {
                        if (dot(vp.frustum_planes[p].xyz, wc) + vp.frustum_planes[p].w < -wr) {
                            in_frustum = false;
                            break;
                        }
                    }
                    if (in_frustum) {
                        tri_count = m.triangle_count;
                        float dist = max(length(wc - frame->camera_pos.xyz), 1.0f);
                        float screen_diam_px = (wr * 2.0f * vp.proj_scale) / dist;
                        float avg_tri_px = screen_diam_px / max(1.0f, sqrt(float(tri_count)));
                        bool small_sw = (avg_tri_px < 10.0f || screen_diam_px < vp.sw_px_threshold) &&
                                        (dist > wr * 1.4f) && (tri_count <= 128u);
                        if (small_sw) is_sw = true;
                        else is_hw = true;
                    } else {
                        is_culled = true;
                    }
                } else {
                    is_culled = true;
                }
            }
        }
    }

    // SIMD-ballot compaction for HW and SW task queues (Issue #69) + Phase 4A cluster LOD/cull stats
    uint hw_lane = simd_prefix_exclusive_sum(is_hw ? 1u : 0u);
    uint hw_simd = simd_sum(is_hw ? 1u : 0u);
    uint sw_lane = simd_prefix_exclusive_sum(is_sw ? 1u : 0u);
    uint sw_simd = simd_sum(is_sw ? 1u : 0u);
    uint cull_simd = simd_sum(is_culled ? 1u : 0u);
    uint lod_simd = simd_sum(is_lod_sel ? 1u : 0u);
    uint hw_base = 0u;
    uint sw_base = 0u;
    if (simd_is_first()) {
        if (hw_simd > 0u) {
            hw_base = atomic_fetch_add_explicit(&task_counters[0], hw_simd, memory_order_relaxed);
            uint hw_emit = (hw_base < vp.max_tasks) ? min(hw_simd, vp.max_tasks - hw_base) : 0u;
            if (hw_emit > 0u) {
                atomic_fetch_add_explicit(&task_counters[2], hw_emit, memory_order_relaxed);
            }
        }
        if (sw_simd > 0u) {
            sw_base = atomic_fetch_add_explicit(&task_counters[1], sw_simd, memory_order_relaxed);
            uint sw_emit = (sw_base < vp.max_tasks) ? min(sw_simd, vp.max_tasks - sw_base) : 0u;
            if (sw_emit > 0u) {
                atomic_fetch_add_explicit(&task_counters[3], sw_emit, memory_order_relaxed);
            }
            uint sw_end = min(sw_base + sw_simd, vp.max_tasks);
            atomic_fetch_max_explicit(&sw_dispatch_args[0], sw_end, memory_order_relaxed);
            atomic_store_explicit(&sw_dispatch_args[1], 1u, memory_order_relaxed);
            atomic_store_explicit(&sw_dispatch_args[2], 1u, memory_order_relaxed);
        }
        if (cull_simd > 0u) {
            atomic_fetch_add_explicit(&task_counters[4], cull_simd, memory_order_relaxed);
        }
        if (lod_simd > 0u) {
            atomic_fetch_add_explicit(&task_counters[5], lod_simd, memory_order_relaxed);
        }
    }
    hw_base = simd_broadcast_first(hw_base);
    sw_base = simd_broadcast_first(sw_base);

    if (is_hw) {
        uint slot = hw_base + hw_lane;
        if (slot < vp.max_tasks) {
            hw_tasks_out[slot] = { draw_idx, local_mid, global_mid, 0u };
            render_command cmd(hw_icb_arg.icb, slot);
            cmd.set_vertex_buffer(all_verts, 0);
            cmd.set_vertex_buffer(frame, 1);
            cmd.set_vertex_buffer(draws, 2);
            cmd.set_vertex_buffer(hw_tasks_out, 3);
            cmd.set_vertex_buffer(all_meshlets, 4);
            cmd.set_vertex_buffer(all_meshlet_verts, 5);
            cmd.set_vertex_buffer(all_meshlet_tris, 6);
            cmd.draw_primitives(primitive_type::triangle, 0u, tri_count * 3u, 1u, slot);
        }
    } else if (is_sw) {
        uint slot = sw_base + sw_lane;
        if (slot < vp.max_tasks) {
            sw_tasks_out[slot] = { draw_idx, local_mid, global_mid, 0u };
        }
    }
}

// Issue #59: Unbounded 24-bit task index via base_instance + exact Halton TAA jitter
vertex VisBufHwOut visbuf_hw_vs(
    device const GpuVertex*            all_verts          [[buffer(0)]],
    constant GpuFrameConstants&        frame              [[buffer(1)]],
    device const GpuVisBufDrawDescMsl* draws              [[buffer(2)]],
    device const GpuVisBufTaskMsl*     hw_tasks           [[buffer(3)]],
    device const GpuMeshlet*           all_meshlets       [[buffer(4)]],
    device const uint*                 all_meshlet_verts  [[buffer(5)]],
    device const uchar*                all_meshlet_tris   [[buffer(6)]],
    uint vid       [[vertex_id]],
    uint base_inst [[base_instance]])
{
    GpuVisBufTaskMsl task = hw_tasks[base_inst];
    GpuVisBufDrawDescMsl d = draws[task.draw_idx];
    GpuMeshlet m = all_meshlets[task.global_meshlet_idx];
    uint local_vi = uint(all_meshlet_tris[d.mesh_offsets.w + m.triangle_offset + vid]);
    uint global_vi = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + local_vi];
    GpuVertex v = all_verts[global_vi];
    float4 clip = ProjectModelVertexCurrCameraRelative(d.model, float3(v.pos), frame);
    VisBufHwOut o;
    o.pos = clip;
    o.pos.xy += frame.jitter_params.xy * clip.w;
    o.task_id_hi = ((base_inst + 1u) << 7u);
    return o;
}

fragment uint visbuf_hw_fs(
    VisBufHwOut in [[stage_in]],
    uint prim_id [[primitive_id]])
{
    return in.task_id_hi | (prim_id & 0x7Fu);
}

// Issue #59 + Phase 4A: Single 64-bit packed depth|vis_id buffer + clear resolved_depth_out to 1.0
// so compacted active-tile shade dispatch skips 100% of empty sky tiles with zero stale depth!
kernel void visbuf_clear_kernel(
    constant GpuVisBufParamsMsl& vp                   [[buffer(0)]],
    device ulong* sw_vis64_buf                        [[buffer(1)]],
    texture2d<float, access::write> resolved_depth_out [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= vp.width || gid.y >= vp.height) return;
    sw_vis64_buf[gid.y * vp.width + gid.x] = 0xFFFFFFFF00000000UL;
    resolved_depth_out.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
}

static inline float VisEdgeFn(float2 a, float2 b, float2 c) {
    return (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x);
}

// Issue #59: Race-free 64-bit atomic_min SW rasterizer with Halton TAA jitter, no 64x64 truncation, double-sided safe
kernel void visbuf_sw_raster_kernel(
    constant GpuFrameConstants& frame           [[buffer(0)]],
    constant GpuVisBufParamsMsl& vp             [[buffer(1)]],
    device const GpuVisBufDrawDescMsl* draws    [[buffer(2)]],
    device const GpuVisBufTaskMsl* sw_tasks     [[buffer(3)]],
    device const GpuMeshlet* all_meshlets       [[buffer(4)]],
    device const uint* all_meshlet_verts        [[buffer(5)]],
    device const uchar* all_meshlet_tris        [[buffer(6)]],
    device const GpuVertex* all_verts           [[buffer(7)]],
    device atomic_ulong* sw_vis64_buf           [[buffer(8)]],
    device atomic_uint* vis_stats_buf           [[buffer(9)]],
    device const uint* task_counters            [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sw_total = min(task_counters[3], vp.max_tasks);
    if (tg_id >= sw_total) return;
    GpuVisBufTaskMsl task = sw_tasks[tg_id];
    GpuVisBufDrawDescMsl d = draws[task.draw_idx];
    GpuMeshlet m = all_meshlets[task.global_meshlet_idx];
    float2 dim = float2(float(vp.width), float(vp.height));

    uint tri_written = 0u;
    for (uint tri = tid; tri < m.triangle_count; tri += 64u) {
        uint tri_base = d.mesh_offsets.w + m.triangle_offset + tri * 3u;
        uint i0 = uint(all_meshlet_tris[tri_base + 0u]);
        uint i1 = uint(all_meshlet_tris[tri_base + 1u]);
        uint i2 = uint(all_meshlet_tris[tri_base + 2u]);

        uint v0_idx = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i0];
        uint v1_idx = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i1];
        uint v2_idx = d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i2];

        float4 c0 = ProjectModelVertexCurrCameraRelative(d.model, float3(all_verts[v0_idx].pos), frame);
        float4 c1 = ProjectModelVertexCurrCameraRelative(d.model, float3(all_verts[v1_idx].pos), frame);
        float4 c2 = ProjectModelVertexCurrCameraRelative(d.model, float3(all_verts[v2_idx].pos), frame);
        if (c0.w <= 1e-4f || c1.w <= 1e-4f || c2.w <= 1e-4f) continue;

        // Match hardware rasterizer TAA jitter
        c0.xy += frame.jitter_params.xy * c0.w;
        c1.xy += frame.jitter_params.xy * c1.w;
        c2.xy += frame.jitter_params.xy * c2.w;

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

        // Bit 31 tags SW task queue; bits [30..7] hold 24-bit (sw_task_id + 1); bits [6..0] hold triangle index
        uint vis_id = 0x80000000u | ((tg_id + 1u) << 7u) | (tri & 0x7Fu);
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
                        // Issue #125: Exact IEEE-754 float32 order-preserving bit packing in upper 32 bits
                        // eliminates 24-bit truncation drift against Depth32Float scene depth at boundaries.
                        float z_canon = (z == 0.0f) ? 0.0f : z;
                        uint depth_u = as_type<uint>(z_canon);
                        ulong packed = (ulong(depth_u) << 32) | ulong(vis_id);
                        uint pix = uint(py) * vp.width + uint(px);
                        atomic_min_explicit(&sw_vis64_buf[pix], packed, memory_order_relaxed);
                        wrote_any = true;
                    }
                }
            }
        }
        if (wrote_any) tri_written++;
    }
    uint sg_tris = simd_sum(tri_written);
    if (simd_is_first() && sg_tris > 0u) {
        atomic_fetch_add_explicit(&vis_stats_buf[0], sg_tris, memory_order_relaxed);
    }
}

struct VisBufDepthWinner {
    uint  vis_id;
    float depth;
    bool  sw_won;
};

// Issue #125: Single authoritative depth-winner decision shared by visbuf_classify_tiles_kernel and visbuf_shade_kernel.
// Always compares SW candidate depth against actual shared scene depth_tex (hw_d), even when hw_vis == 0u
// (conventional opaque draws write scene depth < 1.0 without writing visbuf_hw_id_tex_).
// Uses exact float32 SW depth bits: SW wins when strictly nearer (sw_d < hw_d) or against clear depth
// (hw_vis == 0u && hw_d >= 1.0f && sw_d <= 1.0f); exact ties against rendered opaque surfaces preserve the foreground.
static inline VisBufDepthWinner ResolveVisBufPixelWinner(uint hw_vis, float hw_d, ulong sw_packed) {
    VisBufDepthWinner w;
    w.vis_id = hw_vis;
    w.depth  = hw_d;
    w.sw_won = false;
    uint sw_vis = uint(sw_packed & 0xFFFFFFFFUL);
    if (sw_vis != 0u) {
        float sw_d = as_type<float>(uint(sw_packed >> 32));
        if ((sw_d < hw_d) || (hw_vis == 0u && hw_d >= 1.0f && sw_d <= 1.0f)) {
            w.vis_id = sw_vis;
            w.depth  = sw_d;
            w.sw_won = true;
        }
    }
    return w;
}

// Issues #60, #69, #125 + Phase 4A: Per-tile material feature bitmask binning & compact non-empty tile worklist
// Feature bitmask: bit0=standard_opaque, bit1=albedo_tex, bit2=normal_map, bit3=emissive,
//                  bit4=metallic/clearcoat, bit5=sky_aerial_lut, bit6=surface_cache_gi
kernel void visbuf_classify_tiles_kernel(
    constant GpuVisBufParamsMsl& vp             [[buffer(0)]],
    device const GpuVisBufDrawDescMsl* draws    [[buffer(1)]],
    device const ulong* sw_vis64_buf            [[buffer(2)]],
    device const GpuVisBufTaskMsl* hw_tasks     [[buffer(3)]],
    device const GpuVisBufTaskMsl* sw_tasks     [[buffer(4)]],
    device uint* tile_class_masks               [[buffer(5)]],
    device atomic_uint* vis_stats_buf           [[buffer(6)]], // [0]=sw_tris,[1]=shaded_px,[2]=binned_tiles,[3]=global_feat_mask,[4]=empty_tiles
    device uint* active_tile_list               [[buffer(7)]], // compacted (tx | (ty << 16)) worklist for shade indirect dispatch
    device atomic_uint* shade_dispatch_args     [[buffer(8)]], // MTLDispatchThreadgroupsIndirectArguments
    texture2d<uint, access::read> hw_vis_tex    [[texture(0)]],
    depth2d<float, access::read> hw_depth_tex   [[texture(1)]],
    uint2 gid  [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lidx  [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_mask;
    if (lidx == 0u) {
        atomic_store_explicit(&tg_mask, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane_mask = 0u;
    if (gid.x < vp.width && gid.y < vp.height) {
        uint pix = gid.y * vp.width + gid.x;
        uint hw_vis = hw_vis_tex.read(gid).r;
        float hw_d = hw_depth_tex.read(gid);
        ulong packed = sw_vis64_buf[pix];
        VisBufDepthWinner winner = ResolveVisBufPixelWinner(hw_vis, hw_d, packed);
        uint vis_id = winner.vis_id;
        if (vis_id != 0u) {
            bool is_sw = ((vis_id & 0x80000000u) != 0u);
            uint task_idx = ((vis_id & 0x7FFFFFFFu) >> 7u) - 1u;
            if (task_idx < vp.max_tasks) {
                uint draw_idx = is_sw ? sw_tasks[task_idx].draw_idx : hw_tasks[task_idx].draw_idx;
                if (draw_idx < vp.draw_count) {
                    uint feat = draws[draw_idx].tex_indices.w | 1u;
                    if ((vp.flags & 8u) != 0u)  feat |= (1u << 5u); // Sky Aerial Perspective LUT active
                    if ((vp.flags & 16u) != 0u) feat |= (1u << 6u); // SurfaceCache GI active
                    lane_mask = feat;
                }
            }
        }
    }
    uint sg_mask = simd_or(lane_mask);
    if (simd_is_first() && sg_mask != 0u) {
        atomic_fetch_or_explicit(&tg_mask, sg_mask, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lidx == 0u && tgid.x < vp.tiles_x && tgid.y < vp.tiles_y) {
        uint m = atomic_load_explicit(&tg_mask, memory_order_relaxed);
        tile_class_masks[tgid.y * vp.tiles_x + tgid.x] = m;
        if (m != 0u) {
            uint slot = atomic_fetch_add_explicit(&shade_dispatch_args[0], 1u, memory_order_relaxed);
            active_tile_list[slot] = (tgid.x & 0xFFFFu) | ((tgid.y & 0xFFFFu) << 16u);
            atomic_store_explicit(&shade_dispatch_args[1], 1u, memory_order_relaxed);
            atomic_store_explicit(&shade_dispatch_args[2], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&vis_stats_buf[2], 1u, memory_order_relaxed);
            atomic_fetch_or_explicit(&vis_stats_buf[3], m, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&vis_stats_buf[4], 1u, memory_order_relaxed);
        }
    }
}

// Issues #59/#60/#65/#66/#69/#70/#118/#121 + Phase 4A: 1024-slot Bindless Compact-Tile Uber-Material VisBuf Shade
// sharing EvaluateOpaquePbrLighting with Metal graphics PBR (identical GGX, Specular AA, normal maps, IBL, probes, shadows, aerial LUT)
kernel void visbuf_shade_kernel(
    constant GpuFrameConstants& frame                 [[buffer(0)]],
    constant GpuVisBufParamsMsl& vp                   [[buffer(1)]],
    device const GpuVisBufDrawDescMsl* draws          [[buffer(2)]],
    device const GpuMeshlet* all_meshlets             [[buffer(3)]],
    device const uint* all_meshlet_verts              [[buffer(4)]],
    device const uchar* all_meshlet_tris              [[buffer(5)]],
    device const GpuVertex* all_verts                 [[buffer(6)]],
    device const ulong* sw_vis64_buf                  [[buffer(7)]],
    device const GpuVisBufTaskMsl* hw_tasks           [[buffer(8)]],
    device const GpuVisBufTaskMsl* sw_tasks           [[buffer(9)]],
    device const uint* tile_class_masks               [[buffer(10)]],
    device atomic_uint* vis_stats_buf                 [[buffer(11)]],
    constant VisBufBindlessTextures& tex_table        [[buffer(12)]],
    device const GpuClusteredLight* clustered_lights  [[buffer(13)]],
    device const uint2* cluster_grid                  [[buffer(14)]],
    device const uint* cluster_indices                [[buffer(15)]],
    device const uint* vsm_page_table                 [[buffer(16)]],
    constant VsmGpuUniforms& vsm_u                    [[buffer(17)]],
    constant PointShadowGpuUniforms& point_shadow_u   [[buffer(18)]],
    constant SurfaceCacheGpuUniforms& surface_cache_u [[buffer(19)]],
    device const uint* active_tile_list               [[buffer(20)]],
    texture2d<uint, access::read> hw_vis_tex          [[texture(0)]],
    depth2d<float, access::read> hw_depth_tex         [[texture(1)]],
    texture2d<float, access::write> hdr_out           [[texture(2)]],
    texture2d<float, access::write> norm_out          [[texture(3)]],
    texture2d<float, access::write> resolved_depth_out [[texture(4)]],
    depth2d_array<float, access::sample> csm_tex      [[texture(5)]],
    texturecube<float> sky_ibl_cubemap                [[texture(6)]],
    texture2d<float> brdf_lut                         [[texture(7)]],
    depth2d<float> vsm_atlas_tex                      [[texture(8)]],
    depth2d_array<float> local_shadow_arr             [[texture(9)]],
    depthcube_array<float> point_shadow_arr           [[texture(10)]],
    texture3d<float> probe_sh0_tex                    [[texture(11)]],
    texture3d<float> probe_sh1_tex                    [[texture(12)]],
    texture3d<float> probe_sh2_tex                    [[texture(13)]],
    texture3d<float> probe_sh3_tex                    [[texture(14)]],
    texture2d<float, access::write> rt_recv_out       [[texture(15)]],
    texture2d<float, access::write> sun_direct_out    [[texture(16)]],
    texture3d<float> sky_aerial_lut                   [[texture(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]])
{
    uint2 gid;
    if ((vp.flags & 1u) != 0u) {
        uint packed_tile = active_tile_list[tgid.x];
        uint tx = packed_tile & 0xFFFFu;
        uint ty = packed_tile >> 16u;
        gid = uint2(tx * 16u + lid.x, ty * 16u + lid.y);
    } else {
        gid = tgid * 16u + lid;
    }

    bool shaded = false;
    bool in_bounds = (gid.x < vp.width && gid.y < vp.height);

    // Defensive check in case full-screen dispatch was forced with tile classification masks present
    bool tile_active = true;
    if (in_bounds && ((vp.flags & 1u) != 0u)) {
        uint tx = min(gid.x >> 4u, max(vp.tiles_x, 1u) - 1u);
        uint ty = min(gid.y >> 4u, max(vp.tiles_y, 1u) - 1u);
        if (tile_class_masks[ty * vp.tiles_x + tx] == 0u) {
            tile_active = false;
        }
    }

    if (in_bounds && tile_active) {
        uint pix = gid.y * vp.width + gid.x;
        uint hw_vis = hw_vis_tex.read(gid).r;
        float hw_d = hw_depth_tex.read(gid);
        ulong packed = sw_vis64_buf[pix];
        VisBufDepthWinner winner = ResolveVisBufPixelWinner(hw_vis, hw_d, packed);
        uint vis_id = winner.vis_id;
        float final_d = winner.depth;
        // Write winning SW depth only when SW actually beat scene depth; otherwise write 1.0f so Pass 7 (LessEqual)
        // never disturbs conventional or HW VisBuf depth.
        resolved_depth_out.write(float4(winner.sw_won ? winner.depth : 1.0f, 0.0f, 0.0f, 1.0f), gid);

        if (vis_id != 0u) {
            bool is_sw = ((vis_id & 0x80000000u) != 0u);
            uint task_idx = ((vis_id & 0x7FFFFFFFu) >> 7u) - 1u;
            uint tri_idx = vis_id & 0x7Fu;
            if (task_idx < vp.max_tasks) {
                GpuVisBufTaskMsl task = is_sw ? sw_tasks[task_idx] : hw_tasks[task_idx];
                if (task.draw_idx < vp.draw_count) {
                    GpuVisBufDrawDescMsl d = draws[task.draw_idx];
                    GpuMeshlet m = all_meshlets[task.global_meshlet_idx];
                    if (tri_idx < m.triangle_count) {
                        uint tri_base = d.mesh_offsets.w + m.triangle_offset + tri_idx * 3u;
                        uint i0 = uint(all_meshlet_tris[tri_base + 0u]);
                        uint i1 = uint(all_meshlet_tris[tri_base + 1u]);
                        uint i2 = uint(all_meshlet_tris[tri_base + 2u]);

                        GpuVertex gv0 = all_verts[d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i0]];
                        GpuVertex gv1 = all_verts[d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i1]];
                        GpuVertex gv2 = all_verts[d.mesh_offsets.x + all_meshlet_verts[d.mesh_offsets.z + m.vertex_offset + i2]];

                        float3 rel0 = ComputeModelVertexCameraRelative(d.model, float3(gv0.pos), frame.camera_pos.xyz);
                        float3 rel1 = ComputeModelVertexCameraRelative(d.model, float3(gv1.pos), frame.camera_pos.xyz);
                        float3 rel2 = ComputeModelVertexCameraRelative(d.model, float3(gv2.pos), frame.camera_pos.xyz);

                        float4 c0 = ProjectCameraRelativeOffset(rel0, frame.view_proj,
                                                                frame.proj_depth_params.x, frame.proj_depth_params.y, frame.curr_eye_clip);
                        float4 c1 = ProjectCameraRelativeOffset(rel1, frame.view_proj,
                                                                frame.proj_depth_params.x, frame.proj_depth_params.y, frame.curr_eye_clip);
                        float4 c2 = ProjectCameraRelativeOffset(rel2, frame.view_proj,
                                                                frame.proj_depth_params.x, frame.proj_depth_params.y, frame.curr_eye_clip);
                        // Apply identical Halton TAA jitter so barycentrics align with rasterized pixels
                        c0.xy += frame.jitter_params.xy * c0.w;
                        c1.xy += frame.jitter_params.xy * c1.w;
                        c2.xy += frame.jitter_params.xy * c2.w;

                        float2 dim = float2(float(vp.width), float(vp.height));
                        float2 s0 = float2((c0.x / max(c0.w, 1e-4f) * 0.5f + 0.5f) * dim.x, (0.5f - c0.y / max(c0.w, 1e-4f) * 0.5f) * dim.y);
                        float2 s1 = float2((c1.x / max(c1.w, 1e-4f) * 0.5f + 0.5f) * dim.x, (0.5f - c1.y / max(c1.w, 1e-4f) * 0.5f) * dim.y);
                        float2 s2 = float2((c2.x / max(c2.w, 1e-4f) * 0.5f + 0.5f) * dim.x, (0.5f - c2.y / max(c2.w, 1e-4f) * 0.5f) * dim.y);

                        float2 p = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
                        float2 uv0 = float2(gv0.u, gv0.v);
                        float2 uv1 = float2(gv1.u, gv1.v);
                        float2 uv2 = float2(gv2.u, gv2.v);
                        float3 bary = float3(0.3333f);
                        float3 dbary_dx = float3(0.0f);
                        float3 dbary_dy = float3(0.0f);

                        if (c0.w > 0.2f && c1.w > 0.2f && c2.w > 0.2f) {
                            float area = VisEdgeFn(s0, s1, s2);
                            if (abs(area) > 1e-5f) {
                                float inv_a = 1.0f / area;
                                float b0 = clamp(VisEdgeFn(s1, s2, p) * inv_a, 0.0f, 1.0f);
                                float b1 = clamp(VisEdgeFn(s2, s0, p) * inv_a, 0.0f, 1.0f);
                                float b2 = clamp(VisEdgeFn(s0, s1, p) * inv_a, 0.0f, 1.0f);
                                float rw0 = 1.0f / c0.w;
                                float rw1 = 1.0f / c1.w;
                                float rw2 = 1.0f / c2.w;
                                float3 iw = float3(b0 * rw0, b1 * rw1, b2 * rw2);
                                float inv_ws = 1.0f / max(iw.x + iw.y + iw.z, 1e-6f);
                                bary = iw * inv_ws;

                                // Analytic perspective-correct screen-space partial derivatives (Issue #59)
                                float3 db_dx_s = float3(s2.y - s1.y, s0.y - s2.y, s1.y - s0.y) * inv_a;
                                float3 db_dy_s = float3(s1.x - s2.x, s2.x - s0.x, s0.x - s1.x) * inv_a;
                                float3 diw_dx = float3(db_dx_s.x * rw0, db_dx_s.y * rw1, db_dx_s.z * rw2);
                                float3 diw_dy = float3(db_dy_s.x * rw0, db_dy_s.y * rw1, db_dy_s.z * rw2);
                                float dsum_dx = diw_dx.x + diw_dx.y + diw_dx.z;
                                float dsum_dy = diw_dy.x + diw_dy.y + diw_dy.z;
                                dbary_dx = (diw_dx - bary * dsum_dx) * inv_ws;
                                dbary_dy = (diw_dy - bary * dsum_dy) * inv_ws;
                            }
                        } else {
                            // Near-plane clipped triangle: camera-relative ray-triangle barycentrics
                            float2 puv = p / dim;
                            float4 pclip = float4(puv.x * 2.0f - 1.0f, 1.0f - puv.y * 2.0f, final_d, 1.0f);
                            pclip.xy -= frame.jitter_params.xy;
                            float4 pwh = frame.inv_view_proj * pclip;
                            float3 pw = pwh.xyz / max(abs(pwh.w), 1e-6f);
                            float3 p_rel = pw - frame.camera_pos.xyz;
                            float3 e0 = rel1 - rel0;
                            float3 e1 = rel2 - rel0;
                            float3 e2 = p_rel - rel0;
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
                        float2 duv_dx = uv0 * dbary_dx.x + uv1 * dbary_dx.y + uv2 * dbary_dx.z;
                        float2 duv_dy = uv0 * dbary_dy.x + uv1 * dbary_dy.y + uv2 * dbary_dy.z;
                        float3 rel_p = rel0 * bary.x + rel1 * bary.y + rel2 * bary.z;
                        float3 wp = frame.camera_pos.xyz + rel_p;
                        float3 dwp_dx = rel0 * dbary_dx.x + rel1 * dbary_dx.y + rel2 * dbary_dx.z;
                        float3 dwp_dy = rel0 * dbary_dy.x + rel1 * dbary_dy.y + rel2 * dbary_dy.z;

                        float3 n0 = float3(gv0.normal.xyz) / 32767.0f;
                        float3 n1 = float3(gv1.normal.xyz) / 32767.0f;
                        float3 n2 = float3(gv2.normal.xyz) / 32767.0f;
                        float3 ln_raw = n0 * bary.x + n1 * bary.y + n2 * bary.z + float3(0.0f, 0.0f, 1e-5f);
                        float3 ln = normalize(ln_raw);
                        float3x3 nmat = ComputeNormalMatrix(d.model);
                        float3 wn_raw = nmat * ln + float3(0.0f, 0.0f, 1e-5f);
                        float wn_len = max(length(wn_raw), 1e-5f);
                        float3 wn = wn_raw / wn_len;
                        // Analytic screen-space normal derivatives (exact 0 on flat planes -> Issue #93 bit-parity!)
                        float3 dwn_dx = (nmat * (n0 * dbary_dx.x + n1 * dbary_dx.y + n2 * dbary_dx.z)) / wn_len;
                        float3 dwn_dy = (nmat * (n0 * dbary_dy.x + n1 * dbary_dy.y + n2 * dbary_dy.z)) / wn_len;
                        dwn_dx -= wn * dot(dwn_dx, wn);
                        dwn_dy -= wn * dot(dwn_dy, wn);

                        float3 to_cam = -rel_p;
                        float dist_cm = length(to_cam);
                        float3 V = to_cam / max(dist_cm, 1e-4f);
                        if (dot(wn, V) < -0.05f) { wn = -wn; dwn_dx = -dwn_dx; dwn_dy = -dwn_dy; }

                        constexpr sampler vb_samp(coord::normalized, address::repeat, filter::linear, mip_filter::linear, max_anisotropy(16));
                        const float taa_mip_scale = (((uint(frame.jitter_params.w) & 8u) != 0u) && frame.jitter_params.z > 0.01f) ? 0.70710678f : 1.0f;
                        const float2 duv_dx_m = duv_dx * taa_mip_scale;
                        const float2 duv_dy_m = duv_dy * taa_mip_scale;

                        // Analytic tangent-space normal map perturbation (exact parity with pbr_mrt_fs: BC5 Z reconstruct,
                        // explicit vertex tangent when packed in normal.w, cotangent TBN fallback, SpecularAA finite-diff)
                        if (d.tex_indices.y > 0u && d.tex_indices.y < kVisBufMaxBindlessTextures) {
                            float3 raw_n = tex_table.textures[d.tex_indices.y].sample(vb_samp, uv, gradient2d(duv_dx_m, duv_dy_m)).xyz;
                            float3 map_n = raw_n * 2.0f - 1.0f;
                            if (raw_n.z < 0.05f) map_n.z = sqrt(clamp(1.0f - dot(map_n.xy, map_n.xy), 0.0f, 1.0f));
                            map_n.z = max(map_n.z, 0.15f);
                            if (dot(map_n, map_n) > 1e-4f) {
                                float3 Tn = float3(0.0f), Bn = float3(0.0f);
                                bool have_tb = false;
                                if (gv0.normal.w != 0 && gv1.normal.w != 0 && gv2.normal.w != 0) {
                                    float4 t0 = UnpackTangentFromNormal(normalize(n0 + float3(0.0f, 0.0f, 1e-5f)), gv0.normal.w);
                                    float4 t1 = UnpackTangentFromNormal(normalize(n1 + float3(0.0f, 0.0f, 1e-5f)), gv1.normal.w);
                                    float4 t2 = UnpackTangentFromNormal(normalize(n2 + float3(0.0f, 0.0f, 1e-5f)), gv2.normal.w);
                                    if (abs(t0.w) > 0.5f) {
                                        float3 wt = nmat * (t0.xyz * bary.x + t1.xyz * bary.y + t2.xyz * bary.z);
                                        wt -= wn * dot(wt, wn);
                                        float tlen = dot(wt, wt);
                                        if (tlen > 1e-8f) {
                                            Tn = wt * rsqrt(tlen);
                                            Bn = cross(wn, Tn) * t0.w;
                                            have_tb = true;
                                        }
                                    }
                                }
                                if (!have_tb) {
                                    float3 dp2perp = cross(dwp_dy, wn);
                                    float3 dp1perp = cross(wn, dwp_dx);
                                    float3 T = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
                                    float3 B = dp2perp * duv_dx.y + dp1perp * duv_dy.y;
                                    float max_tb = max(dot(T, T), dot(B, B));
                                    if (max_tb > 1e-10f) {
                                        float invmax = rsqrt(max_tb);
                                        Tn = T * invmax;
                                        Bn = B * invmax;
                                        have_tb = true;
                                    }
                                }
                                if (have_tb) {
                                    float3 res = Tn * map_n.x + Bn * map_n.y + wn * map_n.z;
                                    float rlen = dot(res, res);
                                    if (rlen > 1e-8f) {
                                        float3 wn_p = res * rsqrt(rlen);
                                        if ((uint(frame.jitter_params.w) & 524288u) != 0u) {
                                            float3 raw_nx = tex_table.textures[d.tex_indices.y].sample(vb_samp, uv + duv_dx, gradient2d(duv_dx_m, duv_dy_m)).xyz;
                                            float3 map_nx = raw_nx * 2.0f - 1.0f;
                                            if (raw_nx.z < 0.05f) map_nx.z = sqrt(clamp(1.0f - dot(map_nx.xy, map_nx.xy), 0.0f, 1.0f));
                                            map_nx.z = max(map_nx.z, 0.15f);
                                            float3 raw_ny = tex_table.textures[d.tex_indices.y].sample(vb_samp, uv + duv_dy, gradient2d(duv_dx_m, duv_dy_m)).xyz;
                                            float3 map_ny = raw_ny * 2.0f - 1.0f;
                                            if (raw_ny.z < 0.05f) map_ny.z = sqrt(clamp(1.0f - dot(map_ny.xy, map_ny.xy), 0.0f, 1.0f));
                                            map_ny.z = max(map_ny.z, 0.15f);
                                            float3 wnx = normalize(Tn * map_nx.x + Bn * map_nx.y + wn * map_nx.z);
                                            float3 wny = normalize(Tn * map_ny.x + Bn * map_ny.y + wn * map_ny.z);
                                            dwn_dx += (wnx - wn_p);
                                            dwn_dy += (wny - wn_p);
                                        }
                                        wn = wn_p;
                                    }
                                }
                            }
                        }

                        float3 tex_albedo = float3(1.0f);
                        if (d.tex_indices.x > 0u && d.tex_indices.x < kVisBufMaxBindlessTextures) {
                            float4 ts = tex_table.textures[d.tex_indices.x].sample(vb_samp, uv, gradient2d(duv_dx_m, duv_dy_m));
                            tex_albedo = (d.emissive_params.w > 0.5f) ? ts.rgb : SRGBToLinear(ts.rgb);
                        }

                        // Shared roughness/metallic/AO packing decoder (Issue #118); keeps single explicit-gradient sample
                        float wet = clamp(d.mat_params.z, 0.0f, 1.0f);
                        bool has_mra_tex = (d.tex_indices.z > 0u && d.tex_indices.z < kVisBufMaxBindlessTextures && d.meshlet_range.z > 0u);
                        float pack_flag = has_mra_tex ? float(d.meshlet_range.z) : 0.0f;
                        float4 packed_sample = float4(1.0f);
                        if (has_mra_tex) {
                            packed_sample = tex_table.textures[d.tex_indices.z].sample(vb_samp, uv, gradient2d(duv_dx_m, duv_dy_m));
                        }
                        DecodedRoughMetal decoded_rm = DecodePackedRoughMetal(
                            packed_sample, pack_flag, d.mat_params.x, d.mat_params.y, wet, false);
                        float roughness = decoded_rm.roughness;
                        float metallic = decoded_rm.metallic;
                        float mat_ao = decoded_rm.mat_ao;

                        if ((uint(frame.jitter_params.w) & 32768u) != 0u) {
                            hdr_out.write(float4(roughness, metallic, mat_ao, 1.0f), gid);
                            norm_out.write(float4(wn * 0.5f + 0.5f, roughness), gid);
                            rt_recv_out.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
                            sun_direct_out.write(float4(0.0f), gid);
                            shaded = true;
                        } else {
                        roughness = ApplyGeometricSpecularAAAnalytic(dwn_dx, dwn_dy, roughness, ((uint(frame.jitter_params.w) & 524288u) != 0u));
                        float3 vc0 = float3(gv0.color.rgb) / 255.0f;
                        float3 vc1 = float3(gv1.color.rgb) / 255.0f;
                        float3 vc2 = float3(gv2.color.rgb) / 255.0f;
                        float3 vcol_lin = SRGBToLinear(vc0 * bary.x + vc1 * bary.y + vc2 * bary.z);
                        float3 tint_col = clamp(d.base_color.rgb, 0.0f, 3.5f);
                        float3 albedo = (d.emissive_params.z < 0.5f)
                            ? (tex_albedo * tint_col)
                            : (vcol_lin * tex_albedo * tint_col);
                        albedo *= mix(1.0f, mat_ao, 0.55f);

                        uint4 cluster_info = uint4(vp.cluster_light_count, vp.width, vp.height, vp.rt_flags);
                        float2 frag_xy = float2(gid) + 0.5f;
                        OpaquePbrLitOut lit_out = EvaluateOpaquePbrLighting(
                            wp, wn, V, dist_cm, frag_xy,
                            albedo, roughness, metallic, mat_ao, wet,
                            d.emissive_params.x, d.emissive_params.y,
                            false, false, false, wn,
                            frame, clustered_lights, cluster_grid, cluster_indices, cluster_info,
                            vsm_page_table, vsm_u, point_shadow_u, surface_cache_u,
                            csm_tex, local_shadow_arr, vsm_atlas_tex,
                            sky_ibl_cubemap, brdf_lut, point_shadow_arr,
                            probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, sky_aerial_lut);

                        hdr_out.write(float4(lit_out.color, lit_out.amb_ratio), gid);
                        norm_out.write(float4(wn * 0.5f + 0.5f, roughness), gid);
                        rt_recv_out.write(float4(lit_out.rt_recv_packed, 0.0f, 1.0f), gid);
                        sun_direct_out.write(float4(lit_out.sun_direct, 0.0f), gid);
                        shaded = true;
                        }
                    }
                }
            }
        }
    }

    // Issue #69: SIMD-aggregated pixel counter (32x fewer global atomics!)
    uint sg_shaded = simd_sum(shaded ? 1u : 0u);
    if (simd_is_first() && sg_shaded > 0u) {
        atomic_fetch_add_explicit(&vis_stats_buf[1], sg_shaded, memory_order_relaxed);
    }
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
    float wmag = length(cp.wind_turb.xyz);
    float gust = 0.78f + 0.32f * sin(t * 3.1f + pos.x * 0.04f + pos.z * 0.03f);
    // 3D divergence-free curl turbulence for realistic cloth billowing ripples
    float3 curl_w = float3(
        cos(t * 3.7f + pos.y * 0.055f),
        sin(t * 2.9f + pos.z * 0.055f),
        sin(t * 4.1f + pos.x * 0.045f) * 0.5f) * (wmag * 0.22f);
    float3 wind_acc = cp.wind_turb.xyz * gust + curl_w;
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
    float3 prev = p.prev_pos_pad.xyz;
    if (cnt > 0) {
        // Over-relaxed Jacobi XPBD (omega=1.42) converges ~2x faster per iteration with zero extra passes!
        float inv_scale = 1.42f / (1024.0f * float(cnt));
        pos += float3(float(cx), float(cy), float(cz)) * inv_scale;
    }

    // Sphere collider pushout + Coulomb tangential surface friction (natural draping!)
    if (cp.sphere_col.w > 0.0f) {
        float3 to_p = pos - cp.sphere_col.xyz;
        float dist = length(to_p);
        float min_r = cp.sphere_col.w + 0.25f;
        if (dist < min_r) {
            float3 n = (dist > 1e-5f) ? (to_p / dist) : float3(0.0f, 0.0f, 1.0f);
            float pen = min_r - dist;
            pos = cp.sphere_col.xyz + n * min_r;
            float3 disp = pos - prev;
            float3 tang = disp - n * dot(disp, n);
            float tlen = length(tang);
            if (tlen > 1e-5f) {
                pos -= tang * min(1.0f, (0.35f * pen) / tlen);
            }
        }
    }
    // Optional floor plane (z >= 0) with Coulomb friction
    if ((cp.counts.w & 1u) != 0u && pos.z < 0.0f) {
        float pen = -pos.z;
        pos.z = 0.0f;
        float2 tang = pos.xy - prev.xy;
        float tlen = length(tang);
        if (tlen > 1e-5f) {
            pos.xy -= tang * min(1.0f, (0.35f * pen) / tlen);
        }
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

    // 1. Verlet integration + 3D divergence-free curl wind + rest-shape elasticity
    float wind_mag = length(hp.wind_stiff.xyz);
    float inv_pps = 1.0f / max(float(pps - 1u), 1.0f);
    for (uint j = 1u; j < pps; ++j) {
        GpuHairPointMsl p = points[base + j];
        if (p.pos_invmass.w <= 0.0f) continue;
        float3 pos = p.pos_invmass.xyz;
        float3 prev = p.prev_pos_restlen.xyz;
        float3 rest = rest_points[base + j].pos_invmass.xyz;
        float frac = float(j) * inv_pps;
        float3 vel = (pos - prev) * 0.96f;
        float phase = t * 4.2f + float(sid) * 0.37f + float(j) * 0.5f;
        float3 curl_w = float3(
            cos(phase * 1.13f + pos.y * 0.06f),
            sin(phase * 0.91f + pos.z * 0.06f),
            sin(phase * 1.37f + pos.x * 0.05f) * 0.45f) * (wind_mag * 0.20f * frac);
        float3 wind_f = hp.wind_stiff.xyz * (0.78f + 0.30f * sin(phase)) + curl_w;
        float3 next_p = pos + vel + (hp.gravity_dt.xyz + wind_f) * (dt * dt);
        next_p = mix(next_p, rest, rest_stiff * (1.0f - 0.55f * frac) * 0.14f);
        p.prev_pos_restlen.xyz = pos;
        p.pos_invmass.xyz = next_p;
        points[base + j] = p;
    }

    // 2. Dynamic Follow-The-Leader (FTL) with Müller velocity correction damping + local curvature + head-sphere friction
    // Single root-to-tip pass guarantees exact rest inextensibility (with 1 extra pass only if sphere collider is active!)
    uint ftl_passes = (hp.sphere_col.w > 0.0f) ? 2u : 1u;
    float bend_alpha = clamp(rest_stiff * 0.20f, 0.0f, 0.20f);
    for (uint pass = 0u; pass < ftl_passes; ++pass) {
        for (uint j = 1u; j < pps; ++j) {
            float3 p_prev = points[base + j - 1u].pos_invmass.xyz;
            float3 p_old  = points[base + j].pos_invmass.xyz;
            float rest_len = max(points[base + j].prev_pos_restlen.w, 0.25f);
            float3 d = p_old - p_prev;
            if (pass == 0u && bend_alpha > 1e-4f) {
                float3 rd = rest_points[base + j].pos_invmass.xyz - rest_points[base + j - 1u].pos_invmass.xyz;
                d = mix(d, rd, bend_alpha * (1.0f - 0.5f * float(j) * inv_pps));
            }
            float len = length(d);
            float3 p_ftl = (len > 1e-5f) ? (p_prev + d * (rest_len / len)) : (p_prev + float3(0.0f, 0.0f, -rest_len));
            float3 p_cur = p_ftl;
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
            if (pass == 0u && j > 1u) {
                points[base + j - 1u].prev_pos_restlen.xyz += (p_ftl - p_old) * 0.70f;
            }
        }
    }
}

// ============================================================================
// WAVE 7 TRACK 8: 2x2 Diagnostic G-Buffer Contact Sheet
// Top-Left: Color | Top-Right: Normals | Bottom-Left: Depth | Bottom-Right: Velocity
// ============================================================================
// Issue #60: depth_tex uses depth2d<float, access::sample> + kDepthNearestSamp
kernel void gbuffer_contact_sheet_kernel(
    texture2d<float, access::sample> color_tex   [[texture(0)]],
    texture2d<float, access::sample> normal_tex  [[texture(1)]],
    depth2d<float, access::sample> depth_tex     [[texture(2)]],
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
        float d = depth_tex.sample(kDepthNearestSamp, q_uv);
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
