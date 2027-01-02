// ooo-engine DirectX 12 HLSL Shader Suite (Shader Model 5.1 / 6.x / D3D12)
// Bit-identical compact POD layouts & Hybrid AAA pipeline parity with ooo_metal.metal!

#pragma pack_matrix(column_major)

// 32-byte compact vertex
struct GpuVertex {
    float3 pos;
    float  u;
    uint2  normal_packed; // 4 x int16 SNORM16 packed into uint2
    float  v;
    uint   color_rgba8;   // 4 x uint8 UNORM8 packed into uint
};

// 64-byte single-cache-line skinning vertex
struct GpuSkinVertex {
    float3 pos;
    uint   source_vertex_id;
    uint2  normal_packed;       // 4 x int16 SNORM16
    float  u;
    float  v;
    uint   color_rgba8;         // 4 x uint8 UNORM8
    uint   pad;
    uint4  bone_indices_packed; // 8 x uint16
    uint2  bone_weights_packed; // 8 x uint8 UNORM8
};

struct GpuMorphDelta {
    float3 pos_delta;
    uint   source_vertex_id;
    float3 norm_delta;
    float  weight;
};

struct GpuPointLight {
    float4 pos_radius;
    float4 color_inten;
};

struct GpuSpotLight {
    float4 pos_radius;
    float4 dir_cos_outer;
    float4 color_inten;
    float4 cos_inner_pad;
};

struct GpuRectLight {
    float4 pos_radius;
    float4 right_width;
    float4 up_height;
    float4 color_inten;
};

struct GpuFrameConstants {
    float4x4      view_proj;
    float4x4      inv_view_proj;
    float4x4      prev_view_proj;
    float4x4      cascade_view_proj[3];
    float4        cascade_splits; // x=near_cm, y=mid_cm, z=far_cm, w=spot_light_count
    float4        camera_pos;
    float4        sun_dir;
    float4        sun_color;
    float4        sky_color;
    float4        post_params;    // x=vignette, y=bloom, z=near_clip, w=point_light_count
    float4        scene_tint;
    float4        shadow_params;  // x=enabled, y=bias, z=inv_res, w=radius_cm
    float4        jitter_params;  // x=jitter_x_ndc, y=jitter_y_ndc, z=taa_blend, w=aaa_flags
    GpuPointLight point_lights[16];
    GpuSpotLight  spot_lights[8];
    GpuRectLight  rect_lights[4];
    float4x4      spot_shadow_vp[4];
    float4        fog_params;
    float4        fog_color;
    float4        pp_dof_mb;
    float4        pp_grade;
    float4        pp_fade_sss;
    float4        pp_fade_color;
    float4        reflection_probe;
    float4        gi_sh[4];
    float4        prev_camera_pos;
    float4        proj_depth_params;
    float4        curr_eye_clip;
    float4        prev_eye_clip;
};

struct GpuDrawUniforms {
    float4x4 model;
    float4   base_color;      // linear rgb tint multiplier + opacity alpha
    float4   material_params; // x=roughness, y=metallic, z=wet, w=has_albedo_tex
    float4   material_flags;  // x=has_normal_tex, y=has_rough_tex, z=mat_type, w=vcol_mode
    float4   extra_params;    // x=opacity_mask_clip (>0 when BLEND_Masked), y=per_instance_random, zw=pad
};

struct GpuDecalUniforms {
    float4x4 inv_model;
    float4   color_tint;
    float4   params;
};

struct GpuHudQuad {
    float x, y, w, h;
    float r, g, b, a;
    float u0, v0, u1, v1;
    uint  is_text;
};

static float3 UnpackNormalSNorm16(uint2 pk) {
    int nx = (int)(pk.x << 16) >> 16;
    int ny = (int)pk.x >> 16;
    int nz = (int)(pk.y << 16) >> 16;
    return float3(nx, ny, nz) * (1.0 / 32767.0);
}

static uint2 PackNormalSNorm16(float3 n) {
    float3 c = clamp(n, -1.0, 1.0) * 32767.0;
    int nx = (int)round(c.x);
    int ny = (int)round(c.y);
    int nz = (int)round(c.z);
    return uint2(((uint)(ny & 0xFFFF) << 16) | (uint)(nx & 0xFFFF), (uint)(nz & 0xFFFF));
}

static float4 UnpackTangentFromNormal(float3 N, uint packed_t16) {
    uint code = packed_t16 & 0xFFFFu;
    if (code == 0u) return float4(0.0, 0.0, 0.0, 0.0);
    float3 up = (abs(N.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 T0 = normalize(cross(up, N));
    float3 B0 = cross(N, T0);
    float sign_v = ((code & 1u) != 0u) ? -1.0 : 1.0;
    uint q = code >> 1u;
    float ang = ((float)(q - 1u) * (1.0 / 32765.0) - 0.5) * 6.2831853;
    return float4(T0 * cos(ang) + B0 * sin(ang), sign_v);
}

static uint PackTangentIntoNormal(float3 N, float3 T, float sign_v) {
    float3 Tp = T - N * dot(T, N);
    float tlen2 = dot(Tp, Tp);
    if (tlen2 < 1e-8) return 0u;
    Tp *= rsqrt(tlen2);
    float3 up = (abs(N.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 T0 = normalize(cross(up, N));
    float3 B0 = cross(N, T0);
    float ang = atan2(dot(Tp, B0), dot(Tp, T0));
    float norm = ang * (1.0 / 6.2831853) + 0.5;
    uint q = (uint)clamp(round(norm * 32765.0), 0.0, 32765.0) + 1u;
    return ((q << 1u) | ((sign_v < 0.0) ? 1u : 0u)) & 0xFFFFu;
}

// ============================================================================
// Compute Shader: GPU Skeletal Skinning (up to 8 bones) + O(1) Morph Blending
// ============================================================================
cbuffer SkinParams : register(b15) {
    uint g_vertex_count;
    uint g_bone_count;
    uint g_morph_delta_count;
    uint g_skin_pad;
};

StructuredBuffer<GpuSkinVertex> g_in_skin_verts : register(t0);
StructuredBuffer<float4x4>      g_bones         : register(t1);
StructuredBuffer<GpuMorphDelta> g_morph_deltas  : register(t2);
RWStructuredBuffer<GpuVertex>   g_out_verts     : register(u0);

[numthreads(256, 1, 1)]
void skin_and_morph_cs(uint3 tid : SV_DispatchThreadID) {
    uint vid = tid.x;
    if (vid >= g_vertex_count) return;

    GpuSkinVertex sv = g_in_skin_verts[vid];
    float3 p = sv.pos;
    float3 n = UnpackNormalSNorm16(sv.normal_packed);
    float3 n0 = normalize(n);
    float4 tan_s = UnpackTangentFromNormal(n0, sv.normal_packed.y >> 16u);
    bool has_tan = (abs(tan_s.w) > 0.5);
    float3 t_vec = tan_s.xyz;

    if (sv.source_vertex_id < g_morph_delta_count) {
        GpuMorphDelta d = g_morph_deltas[sv.source_vertex_id];
        p += d.pos_delta;
        n += d.norm_delta;
    }

    uint bone_idx[8] = {
        sv.bone_indices_packed.x & 0xFFFFu, sv.bone_indices_packed.x >> 16u,
        sv.bone_indices_packed.y & 0xFFFFu, sv.bone_indices_packed.y >> 16u,
        sv.bone_indices_packed.z & 0xFFFFu, sv.bone_indices_packed.z >> 16u,
        sv.bone_indices_packed.w & 0xFFFFu, sv.bone_indices_packed.w >> 16u
    };
    float bone_w[8] = {
        ((sv.bone_weights_packed.x >>  0u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.x >>  8u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.x >> 16u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.x >> 24u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.y >>  0u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.y >>  8u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.y >> 16u) & 0xFFu) * (1.0 / 255.0),
        ((sv.bone_weights_packed.y >> 24u) & 0xFFu) * (1.0 / 255.0)
    };

    float3 skinned_p = float3(0.0, 0.0, 0.0);
    float3 skinned_n = float3(0.0, 0.0, 0.0);
    float3 skinned_t = float3(0.0, 0.0, 0.0);
    float total_w = 0.0;

    [unroll]
    for (uint k = 0; k < 8; ++k) {
        float w = bone_w[k];
        if (w <= 0.0) continue;
        uint bi = bone_idx[k];
        if (bi < g_bone_count) {
            float4x4 m = g_bones[bi];
            skinned_p += mul(m, float4(p, 1.0)).xyz * w;
            skinned_n += mul((float3x3)m, n) * w;
            if (has_tan) skinned_t += mul((float3x3)m, t_vec) * w;
            total_w += w;
        }
    }

    if (total_w > 1e-5) {
        float inv_w = 1.0 / total_w;
        p = skinned_p * inv_w;
        n = normalize(skinned_n * inv_w);
        if (has_tan) t_vec = skinned_t * inv_w;
    } else {
        n = normalize(n);
    }

    GpuVertex ov;
    ov.pos = p;
    ov.u = sv.u;
    ov.normal_packed = PackNormalSNorm16(n);
    if (has_tan) {
        ov.normal_packed.y = (ov.normal_packed.y & 0xFFFFu) | (PackTangentIntoNormal(n, t_vec, tan_s.w) << 16u);
    }
    ov.v = sv.v;
    ov.color_rgba8 = sv.color_rgba8;
    g_out_verts[vid] = ov;
}

// ============================================================================
// Graphics Pass Constants & Helpers
// ============================================================================
ConstantBuffer<GpuFrameConstants> g_frame : register(b0);
ConstantBuffer<GpuDrawUniforms>   g_draw  : register(b1);

cbuffer ShadowCascadeCB : register(b2) {
    uint g_cascade_idx;
    uint3 g_cascade_pad;
};

ConstantBuffer<GpuDecalUniforms> g_decal : register(b3);

cbuffer PointShadowCB : register(b10) {
    float4 g_pt_shadow_pos_radius[4];
    float4 g_pt_shadow_near_far_cnt;
    int4   g_pt_shadow_light_to_slot[4];
};

cbuffer SurfaceCacheCB : register(b11) {
    float4 g_sc_bounds_min; // w = enabled (0/1)
    float4 g_sc_bounds_max; // w = sky_occ_strength
    uint4  g_sc_grid_dims;
};

cbuffer SdfGiCB : register(b4) {
    float4 g_sdf_bmin;        // xyz = global SDF min cm, w = has_sdf (0/1)
    float4 g_sdf_bmax;        // xyz = global SDF max cm, w = write_probes_uav (0/1)
    float4 g_sdf_probe_bmin;  // xyz = probe grid min cm, w = pad
    float4 g_sdf_probe_bmax;  // xyz = probe grid max cm, w = pad
    uint4  g_sdf_dims;        // nx, ny, nz, total
};

cbuffer PointShadowFaceCB : register(b12) {
    float4x4 g_pt_face_vp;
};

cbuffer IblPrefilterCB : register(b13) {
    float4 g_ibl_prefilter_params; // x = roughness
};

cbuffer MpcConstants : register(b14) {
    float4 g_mpc_slots[64];
};

cbuffer ClusterInfoCB : register(b27) {
    uint4 g_cluster_info; // x=light_count, y=enabled, z=width, w=height
};

cbuffer PostExtraCB : register(b28) {
    float4 g_post_ext; // xy=inv_src_wh, z=rt_gi_weight, w=sparse_gi_weight
};

struct GpuClusteredLightDX12 {
    float4 pos_radius;
    float4 color_inten;
    float4 dir_cos_outer;
    float4 type_cos_inner;
};

struct GpuRtInstanceMeta {
    float4 albedo_rough;
    float4 emissive_flags;
};

// Phase 1: 48-byte DX12 SM 6.6 bindless per-TLAS-instance geometry & albedo texture descriptor
struct GpuRtInstanceGeom {
    uint4  buf_srv_indices; // x=vbuf_srv_idx, y=ibuf_srv_idx, z=tex_srv_idx, w=first_index
    uint4  geom_flags;      // x=index_end, y=vertex_count, z=flags(bit0=has_tex, bit1=use_16bit, bit2=is_hw_srgb, bit3=valid_geom), w=pad
    float4 tint_scale;      // rgb=linear base_color tint, w=approx instance world scale
};

cbuffer VsmClipmapCB : register(b7) {
    float4x4 g_vsm_clipmap_vp[4];
    float4   g_vsm_clipmap_dists; // x,y,z,w = max world distance (cm) for clipmap 0..3
    float4   g_vsm_atlas_params;  // x=virtual_pages(128), y=physical_pages(32), z=inv_atlas_res(1/4096), w=bias
};

Texture2D<float4>          g_albedo_tex        : register(t0);
Texture2D<float>           g_font_tex          : register(t0);
Texture2DArray<float>      g_shadow_arr        : register(t1);
Texture2D<float4>          g_normal_tex        : register(t2);
Texture2D<float4>          g_rough_tex         : register(t3);
StructuredBuffer<float4x4> g_instance_models   : register(t4);
Texture2D<float4>          g_hdr_tex           : register(t5);
Texture2D<float4>          g_normal_rough      : register(t6);
Texture2D<float>           g_depth_tex         : register(t7);
Texture2D<float>           g_gtao_tex          : register(t8);
Texture2D<float4>          g_hist_tex          : register(t9);
Texture2D<float2>          g_motion_tex        : register(t10);
Texture2D<float4>          g_bloom_tex         : register(t11);
StructuredBuffer<GpuClusteredLightDX12> g_clustered_lights_srv : register(t18);
Texture2D<uint>            g_vsm_page_table    : register(t22);
Texture2D<float>           g_vsm_physical_atlas : register(t23);
TextureCube<float4>        g_sky_ibl_cubemap   : register(t29);
Texture2D<float2>          g_brdf_lut          : register(t30);
TextureCubeArray<float>    g_point_shadow_arr  : register(t31);
Texture3D<float4>          g_probe_sh0_tex     : register(t32);
Texture3D<float4>          g_probe_sh1_tex     : register(t33);
Texture3D<float4>          g_probe_sh2_tex     : register(t34);
Texture3D<float4>          g_probe_sh3_tex     : register(t35);
Texture2D<float4>          g_hud_img_tex       : register(t36);
StructuredBuffer<GpuRtInstanceMeta> g_rt_inst_meta : register(t37);
Texture2D<float4>          g_sa_gi_in_tex      : register(t50);
StructuredBuffer<float4>   g_ae_state_srv      : register(t60);
Texture3D<float4>          g_froxel_accum_srv  : register(t61);
Texture2D<float4>          g_rt_gi_tex         : register(t62);
Texture2D<float4>          g_rt_refl_ao_tex    : register(t58);
Texture2D<float4>          g_albedo_metal_tex  : register(t59);
StructuredBuffer<uint2>    g_cluster_grid_srv  : register(t63);
StructuredBuffer<uint>     g_cluster_indices_srv : register(t64);
StructuredBuffer<GpuRtInstanceGeom> g_rt_inst_geom : register(t65);
StructuredBuffer<GpuClusteredLightDX12> g_restir_lights_srv : register(t66);
Texture2D<float4>          g_sun_direct_srv    : register(t67);
Texture2D<float2>          g_rt_sun_shadow_srv : register(t68);
Texture2D<float4>          g_restir_di_res_srv : register(t69);
Texture2D<float4>          g_restir_di_tex_srv : register(t70);
Texture2D<float4>          g_sky_trans_lut     : register(t71);
Texture2D<float4>          g_sky_ms_lut        : register(t72);
Texture3D<float4>          g_sky_aerial_lut    : register(t73);
Texture3D<float>           g_global_sdf_tex    : register(t12);
Texture2D<float>           g_rt_prev_depth_tex : register(t74);
Texture2D<float4>          g_rt_prev_normal_tex : register(t75);
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
RaytracingAccelerationStructure g_rt_tlas      : register(t28);
#endif

RWTexture2D<float2>        g_brdf_lut_uav      : register(u16);
RWTexture2DArray<float4>   g_sky_ibl_dst_uav   : register(u17);
RWTexture2D<float4>        g_sky_trans_uav     : register(u44);
RWTexture2D<float4>        g_sky_ms_uav        : register(u45);
RWTexture3D<float4>        g_sky_aerial_uav    : register(u46);
RWTexture3D<float4>        g_probe_sh0_uav     : register(u47);
RWTexture3D<float4>        g_probe_sh1_uav     : register(u48);
RWTexture3D<float4>        g_probe_sh2_uav     : register(u49);
RWTexture3D<float4>        g_probe_sh3_uav     : register(u50);
RWTexture2D<float>         g_rt_prev_depth_uav : register(u51);
RWTexture2D<float4>        g_rt_prev_normal_uav : register(u52);

SamplerState g_linear_samp       : register(s0);
SamplerState g_nearest_samp      : register(s1);
SamplerState g_clamp_linear_samp : register(s2);

static float3 LinearToSRGB(float3 c) {
    c = saturate(c);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(1e-6, 1e-6, 1e-6)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return lerp(hi, lo, step(c, float3(0.0031308, 0.0031308, 0.0031308)));
}

static float3 SRGBToLinear(float3 c) {
    c = saturate(c);
    float3 lo = c * (1.0 / 12.92);
    float3 hi = pow(max((c + 0.055) * (1.0 / 1.055), float3(1e-6, 1e-6, 1e-6)), float3(2.4, 2.4, 2.4));
    return lerp(hi, lo, step(c, float3(0.04045, 0.04045, 0.04045)));
}

static float3 SampleRtHitAlbedoDX12(uint inst_id, uint prim_id, float2 bary, float hit_dist_cm,
                                    float ray_roughness, float3 default_albedo) {
    uint meta_cnt = 0u, meta_stride = 0u;
    g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
    if (meta_cnt == 0u) return default_albedo;
    uint midx = min(inst_id, meta_cnt - 1u);
    float3 fallback_albedo = g_rt_inst_meta[midx].albedo_rough.rgb;
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 6)
    uint geom_cnt = 0u, geom_stride = 0u;
    g_rt_inst_geom.GetDimensions(geom_cnt, geom_stride);
    if (midx >= geom_cnt) return fallback_albedo;
    GpuRtInstanceGeom g = g_rt_inst_geom[midx];
    uint flags = g.geom_flags.z;
    if ((flags & 1u) == 0u || (flags & 8u) == 0u || g.geom_flags.y == 0u) {
        return fallback_albedo;
    }
    uint base_idx = g.buf_srv_indices.w + prim_id * 3u;
    if (base_idx + 2u >= g.geom_flags.x) return fallback_albedo;

    ByteAddressBuffer ibuf = ResourceDescriptorHeap[NonUniformResourceIndex(g.buf_srv_indices.y)];
    uint i0, i1, i2;
    if ((flags & 2u) != 0u) {
        uint byte_off0 = base_idx * 2u;
        uint w0 = ibuf.Load(byte_off0 & ~3u);
        uint w1 = ibuf.Load((byte_off0 + 2u) & ~3u);
        uint w2 = ibuf.Load((byte_off0 + 4u) & ~3u);
        i0 = ((byte_off0 & 2u) != 0u) ? (w0 >> 16u) : (w0 & 0xFFFFu);
        i1 = (((byte_off0 + 2u) & 2u) != 0u) ? (w1 >> 16u) : (w1 & 0xFFFFu);
        i2 = (((byte_off0 + 4u) & 2u) != 0u) ? (w2 >> 16u) : (w2 & 0xFFFFu);
    } else {
        i0 = ibuf.Load((base_idx + 0u) * 4u);
        i1 = ibuf.Load((base_idx + 1u) * 4u);
        i2 = ibuf.Load((base_idx + 2u) * 4u);
    }
    uint vcnt = g.geom_flags.y;
    if (i0 >= vcnt || i1 >= vcnt || i2 >= vcnt) return fallback_albedo;

    StructuredBuffer<GpuVertex> vbuf = ResourceDescriptorHeap[NonUniformResourceIndex(g.buf_srv_indices.x)];
    GpuVertex v0 = vbuf[i0];
    GpuVertex v1 = vbuf[i1];
    GpuVertex v2 = vbuf[i2];
    float b0 = saturate(1.0 - bary.x - bary.y);
    float b1 = saturate(bary.x);
    float b2 = saturate(bary.y);
    float2 uv0 = float2(v0.u, v0.v);
    float2 uv1 = float2(v1.u, v1.v);
    float2 uv2 = float2(v2.u, v2.v);
    float2 hit_uv = uv0 * b0 + uv1 * b1 + uv2 * b2;

    Texture2D<float4> albedo_tex = ResourceDescriptorHeap[NonUniformResourceIndex(g.buf_srv_indices.z)];
    uint tw = 1u, th = 1u;
    albedo_tex.GetDimensions(tw, th);
    float2 duv1 = uv1 - uv0;
    float2 duv2 = uv2 - uv0;
    float uv_area = abs(duv1.x * duv2.y - duv1.y * duv2.x);
    float pos_area = length(cross(v1.pos - v0.pos, v2.pos - v0.pos));
    float inst_scale = max(g.tint_scale.w, 1e-3);
    float lod = clamp(log2(max(hit_dist_cm * 0.01, 1.0)) + ray_roughness * 4.0, 0.0, 8.0);
    if (pos_area > 1e-4 && uv_area > 1e-8) {
        float cone_w = max(hit_dist_cm * (0.0018 + ray_roughness * 0.055), 0.25);
        float texel_density = sqrt(max(uv_area * float(tw) * float(th), 1.0) / max(pos_area * inst_scale * inst_scale, 1.0));
        lod = clamp(log2(max(cone_w * texel_density, 1.0)), 0.0, 8.0);
    }
    float3 ts = albedo_tex.SampleLevel(g_linear_samp, hit_uv, lod).rgb;
    float3 tex_lin = ((flags & 4u) != 0u) ? ts : SRGBToLinear(ts);
    return saturate(tex_lin * g.tint_scale.rgb);
#else
    (void)prim_id; (void)bary; (void)hit_dist_cm; (void)ray_roughness;
    return fallback_albedo;
#endif
}

static float SampleRtHitAlphaDX12(uint inst_id, uint prim_id, float2 bary, float hit_dist_cm) {
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 6)
    uint geom_cnt = 0u, geom_stride = 0u;
    g_rt_inst_geom.GetDimensions(geom_cnt, geom_stride);
    if (geom_cnt == 0u) return 1.0;
    uint midx = min(inst_id, geom_cnt - 1u);
    GpuRtInstanceGeom g = g_rt_inst_geom[midx];
    uint flags = g.geom_flags.z;
    if ((flags & 1u) == 0u || (flags & 8u) == 0u || g.geom_flags.y == 0u) return 1.0;
    uint base_idx = g.buf_srv_indices.w + prim_id * 3u;
    if (base_idx + 2u >= g.geom_flags.x) return 1.0;
    ByteAddressBuffer ibuf = ResourceDescriptorHeap[NonUniformResourceIndex(g.buf_srv_indices.y)];
    uint i0, i1, i2;
    if ((flags & 2u) != 0u) {
        uint byte_off0 = base_idx * 2u;
        uint w0 = ibuf.Load(byte_off0 & ~3u);
        uint w1 = ibuf.Load((byte_off0 + 2u) & ~3u);
        uint w2 = ibuf.Load((byte_off0 + 4u) & ~3u);
        i0 = ((byte_off0 & 2u) != 0u) ? (w0 >> 16u) : (w0 & 0xFFFFu);
        i1 = (((byte_off0 + 2u) & 2u) != 0u) ? (w1 >> 16u) : (w1 & 0xFFFFu);
        i2 = (((byte_off0 + 4u) & 2u) != 0u) ? (w2 >> 16u) : (w2 & 0xFFFFu);
    } else {
        i0 = ibuf.Load((base_idx + 0u) * 4u);
        i1 = ibuf.Load((base_idx + 1u) * 4u);
        i2 = ibuf.Load((base_idx + 2u) * 4u);
    }
    uint vcnt = g.geom_flags.y;
    if (i0 >= vcnt || i1 >= vcnt || i2 >= vcnt) return 1.0;
    StructuredBuffer<GpuVertex> vbuf = ResourceDescriptorHeap[NonUniformResourceIndex(g.buf_srv_indices.x)];
    GpuVertex v0 = vbuf[i0]; GpuVertex v1 = vbuf[i1]; GpuVertex v2 = vbuf[i2];
    float b0 = saturate(1.0 - bary.x - bary.y);
    float2 hit_uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * saturate(bary.x) + float2(v2.u, v2.v) * saturate(bary.y);
    Texture2D<float4> albedo_tex = ResourceDescriptorHeap[NonUniformResourceIndex(g.buf_srv_indices.z)];
    float lod = clamp(log2(max(hit_dist_cm * 0.008, 1.0)), 0.0, 4.0);
    return albedo_tex.SampleLevel(g_linear_samp, hit_uv, lod).a;
#else
    (void)inst_id; (void)prim_id; (void)bary; (void)hit_dist_cm;
    return 1.0;
#endif
}

static float3 ACESFilm(float3 color) {
    // Exact UE 5.9 PostProcessCombineLUTs.usf ExpandGamut=1.0 + BlueCorrection=0.6 + FilmToneMap
    // (TonemapCommon.ush + Scene.cpp defaults: Slope=0.88, Toe=0.55, Shoulder=0.26, BlackClip=0.0, WhiteClip=0.04)
    static const float3x3 sRGB_2_AP1 = float3x3(
        0.6130974,  0.3395231,  0.0473795,
        0.0701937,  0.9163539,  0.0134524,
        0.0206156,  0.1095698,  0.8698146
    );
    static const float3x3 ExpandMat = float3x3(
         1.3704124, -0.3292922, -0.0636831,
        -0.0834335,  1.0970927, -0.0108614,
        -0.0257933, -0.0986258,  1.2036950
    );
    static const float3x3 BC60_AP1 = float3x3(
        0.9631836, 0.0,       0.0368164,
        0.0,       0.8984765, 0.1015235,
        0.0,       0.0,       1.0
    );
    static const float3x3 AP1_2_AP0 = float3x3(
         0.6954522414, 0.1406786965, 0.1638690622,
         0.0447945634, 0.8596711185, 0.0955343182,
        -0.0055258826, 0.0040252103, 1.0015006723
    );
    static const float3x3 AP0_2_AP1 = float3x3(
         1.4514393161, -0.2365107469, -0.2149285693,
        -0.0765537734,  1.1762296998, -0.0996759264,
         0.0083161484, -0.0060324498,  0.9977163014
    );
    static const float3x3 BC60Inv_AP1 = float3x3(
         1.0392249,  0.0000009, -0.0392226,
        -0.0000002,  1.1221981, -0.1222006,
         0.0,        0.0,        0.9999998
    );
    static const float3x3 AP1_2_sRGB = float3x3(
         1.7050510, -0.6217921, -0.0832589,
        -0.1302564,  1.1408047, -0.0105483,
        -0.0240034, -0.1289690,  1.1529723
    );
    static const float3 AP1_RGB2Y = float3(0.2722287168, 0.6740817658, 0.0536895174);

    float3 ap1 = max(mul(sRGB_2_AP1, max(color, float3(0.0, 0.0, 0.0))), float3(0.0, 0.0, 0.0));
    float luma_ap1 = dot(ap1, AP1_RGB2Y);
    if (luma_ap1 > 1e-5) {
        float3 ch_ap1 = ap1 / luma_ap1;
        float cd2 = dot(ch_ap1 - 1.0, ch_ap1 - 1.0);
        float ea = (1.0 - exp2(-4.0 * cd2)) * (1.0 - exp2(-4.0 * luma_ap1 * luma_ap1));
        ap1 = lerp(ap1, mul(ExpandMat, ap1), ea);
    }
    ap1 = max(mul(BC60_AP1, ap1), float3(0.0, 0.0, 0.0));
    float3 ap0 = max(mul(AP1_2_AP0, ap1), float3(0.0, 0.0, 0.0));

    // RRT Glow module (RRT_GLOW_GAIN = 0.05, RRT_GLOW_MID = 0.08)
    float mx = max(ap0.r, max(ap0.g, ap0.b));
    float mn = min(ap0.r, min(ap0.g, ap0.b));
    float sat = (max(mx, 1e-10) - max(mn, 1e-10)) / max(mx, 1e-2);
    float chroma = sqrt(max(0.0, ap0.b * (ap0.b - ap0.g) + ap0.g * (ap0.g - ap0.r) + ap0.r * (ap0.r - ap0.b)));
    float yc = (ap0.b + ap0.g + ap0.r + 1.75 * chroma) / 3.0;
    float sx = (sat - 0.4) / 0.2;
    float st = max(1.0 - abs(0.5 * sx), 0.0);
    float s_glow = 0.5 * (1.0 + sign(sx) * (1.0 - st * st));
    float glow_gain = 0.05 * s_glow;
    float added_glow = (yc <= (2.0 / 3.0) * 0.08) ? glow_gain : ((yc >= 2.0 * 0.08) ? 0.0 : glow_gain * (0.08 / max(yc, 1e-5) - 0.5));
    ap0 *= (1.0 + added_glow);

    // Exact UE 5.9 Red Modifier (RRT_RED_SCALE = 0.82, RRT_RED_PIVOT = 0.03, RRT_RED_WIDTH = 135.0)
    float hue = (ap0.r == ap0.g && ap0.g == ap0.b) ? 0.0 : (57.2957795 * atan2(1.7320508 * (ap0.g - ap0.b), 2.0 * ap0.r - ap0.g - ap0.b));
    if (hue < 0.0) hue += 360.0;
    float ch = (hue > 180.0) ? (hue - 360.0) : hue;
    float hw_t = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * ch / 135.0));
    ap0.r += (hw_t * hw_t) * sat * (0.03 - ap0.r) * (1.0 - 0.82);

    // AP1 working space + Pre-desaturate (0.96)
    float3 v = max(mul(AP0_2_AP1, ap0), float3(0.0, 0.0, 0.0));
    float y_rrt = dot(v, AP1_RGB2Y);
    v = max(lerp(float3(y_rrt, y_rrt, y_rrt), v, 0.96), float3(1e-6, 1e-6, 1e-6));

    // UE 5.9 log10 sigmoid film curve (anchored at InMatch=0.18 -> OutMatch=0.18)
    const float kFilmSlope = 0.88;
    const float kFilmToe = 0.55;
    const float kFilmShoulder = 0.26;
    const float kFilmWhiteClip = 0.04;
    const float kToeScale = 1.0 - kFilmToe; // 0.45
    const float kShoulderScale = 1.0 + kFilmWhiteClip - kFilmShoulder; // 0.78
    const float kToeMatch = -0.39051212;
    const float kStraightMatch = (1.0 - kFilmToe) / kFilmSlope - kToeMatch; // 0.90187576
    const float kShoulderMatch = kFilmShoulder / kFilmSlope - kStraightMatch; // -0.60642121

    float3 lc = log10(v);
    float3 sc = kFilmSlope * (lc + kStraightMatch);
    float3 tc = (2.0 * kToeScale) / (1.0 + exp((-2.0 * kFilmSlope / kToeScale) * (lc - kToeMatch)));
    float3 shc = (1.0 + kFilmWhiteClip) - (2.0 * kShoulderScale) / (1.0 + exp((2.0 * kFilmSlope / kShoulderScale) * (lc - kShoulderMatch)));
    tc = lerp(sc, tc, step(lc, float3(kToeMatch, kToeMatch, kToeMatch)));
    shc = lerp(sc, shc, step(float3(kShoulderMatch, kShoulderMatch, kShoulderMatch), lc));
    float3 t = saturate((lc - kToeMatch) / (kShoulderMatch - kToeMatch));
    // ShoulderMatch (-0.6064) < ToeMatch (-0.3905), so invert t per TonemapCommon.ush line 216
    t = 1.0 - t;
    t = (3.0 - 2.0 * t) * t * t;
    float3 tone = lerp(tc, shc, t);

    // Post-desaturate (0.93) + uncorrect blue + AP1 -> sRGB
    float y_odt = dot(tone, AP1_RGB2Y);
    tone = lerp(float3(y_odt, y_odt, y_odt), tone, 0.93);
    tone = max(mul(BC60Inv_AP1, max(tone, float3(0.0, 0.0, 0.0))), float3(0.0, 0.0, 0.0));
    return saturate(mul(AP1_2_sRGB, tone));
}

static float3 ReconstructWorldPos(float2 uv, float depth) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 wp = mul(g_frame.inv_view_proj, float4(ndc, depth, 1.0));
    return wp.xyz / max(abs(wp.w), 1e-5);
}

// Exact world-space surface reconstruction from a TAA-jittered depth buffer (syncs Metal 3):
// vertex shaders shift clip.xy by +jitter_params.xy * clip.w, so removing jitter_params.xy
// before inv_view_proj recovers the exact unjittered TLAS surface point with zero sub-pixel offset.
static float3 ReconstructWorldPosUnjittered(float2 uv, float depth) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - g_frame.jitter_params.xy;
    float4 wp = mul(g_frame.inv_view_proj, float4(ndc, depth, 1.0));
    return wp.xyz / max(abs(wp.w), 1e-5);
}

// Issue #106: Camera-relative translated world projection + exact eye-depth clip Z (DX12 HLSL parity with Metal).
// Under #pragma pack_matrix(column_major), HLSL matrix indexing m[row][col] is still row-indexed, so
// column 3 (world translation) is float3(model[0][3], model[1][3], model[2][3]).
static float4 ProjectCameraRelativeOffset(float3 rel_pos, float4x4 vp,
                                          float sz, float near_eq, float4 eye_clip) {
    float4 rel_clip = mul(vp, float4(rel_pos, 0.0));
    if (abs(sz) > 1e-6) {
        return float4(rel_clip.x, rel_clip.y, (rel_clip.w - near_eq) * sz, rel_clip.w);
    }
    return rel_clip + eye_clip;
}

static float3 ComputeModelVertexCameraRelative(float4x4 model, float3 local_pos, float3 eye) {
    float3 origin_rel = float3(model[0][3], model[1][3], model[2][3]) - eye;
    float3 local_off  = mul((float3x3)model, local_pos);
    return origin_rel + local_off;
}

// Exact 3x3 cofactor/adjugate normal transform (handles non-uniform scale & mirrored negative-det meshes, Metal 3 parity)
static float3 TransformNormalCofactor(float4x4 m, float3 n) {
    float3 c0 = float3(m[0][0], m[1][0], m[2][0]);
    float3 c1 = float3(m[0][1], m[1][1], m[2][1]);
    float3 c2 = float3(m[0][2], m[1][2], m[2][2]);
    float3 r0 = cross(c1, c2);
    float3 r1 = cross(c2, c0);
    float3 r2 = cross(c0, c1);
    float det = dot(c0, r0);
    if (abs(det) > 1e-12) {
        float s = (det < 0.0) ? -1.0 : 1.0;
        return r0 * (n.x * s) + r1 * (n.y * s) + r2 * (n.z * s);
    }
    return mul((float3x3)m, n);
}

static float SampleGlobalSdfHlsl(float3 world_pos) {
    float3 ext = max(g_sdf_bmax.xyz - g_sdf_bmin.xyz, float3(1.0, 1.0, 1.0));
    float3 uvw = (world_pos - g_sdf_bmin.xyz) / ext;
    if (any(uvw < 0.0) || any(uvw > 1.0)) return 1000.0;
    return g_global_sdf_tex.SampleLevel(g_clamp_linear_samp, clamp(uvw, float3(0.001, 0.001, 0.001), float3(0.999, 0.999, 0.999)), 0.0);
}

static float4 ProjectModelVertexCurrCameraRelative(float4x4 model, float3 local_pos) {
    float3 rel_pos = ComputeModelVertexCameraRelative(model, local_pos, g_frame.camera_pos.xyz);
    return ProjectCameraRelativeOffset(rel_pos, g_frame.view_proj,
                                       g_frame.proj_depth_params.x, g_frame.proj_depth_params.y, g_frame.curr_eye_clip);
}

static float4 ProjectModelVertexPrevCameraRelative(float4x4 model, float3 local_pos) {
    float3 rel_pos = ComputeModelVertexCameraRelative(model, local_pos, g_frame.prev_camera_pos.xyz);
    return ProjectCameraRelativeOffset(rel_pos, g_frame.prev_view_proj,
                                       g_frame.proj_depth_params.z, g_frame.proj_depth_params.w, g_frame.prev_eye_clip);
}

static float4 ProjectWorldPosPrevCameraRelative(float3 wp) {
    float3 rel_pos = wp - g_frame.prev_camera_pos.xyz;
    return ProjectCameraRelativeOffset(rel_pos, g_frame.prev_view_proj,
                                       g_frame.proj_depth_params.z, g_frame.proj_depth_params.w, g_frame.prev_eye_clip);
}

static float3 RgbToYCoCg(float3 c) {
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
                  0.5 * c.r - 0.5 * c.b,
                  -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

static float3 YCoCgToRgb(float3 ycc) {
    float t = ycc.x - ycc.z;
    return float3(t + ycc.y, ycc.x + ycc.z, t - ycc.y);
}

static float D_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.005);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-12);
}

static float G_Smith(float ndv, float ndl, float rough) {
    float r = rough + 1.0;
    float k = (r * r) * 0.125;
    float gv = ndv / max(ndv * (1.0 - k) + k, 1e-5);
    float gl = ndl / max(ndl * (1.0 - k) + k, 1e-5);
    return gv * gl;
}

static float3 PerturbNormalScreenSpace(float3 N, float3 wp, float2 uv, float3 map_n) {
    float3 dp1 = ddx(wp);
    float3 dp2 = ddy(wp);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float max_tb = max(dot(T, T), dot(B, B));
    if (max_tb < 1e-10) return N;
    float invmax = rsqrt(max_tb);
    float3x3 TBN = float3x3(T * invmax, B * invmax, N);
    float3 res = mul(map_n, TBN);
    float rlen = dot(res, res);
    return (rlen > 1e-8) ? (res * rsqrt(rlen)) : N;
}

// ============================================================================
// 3-Cascade Directional Shadow Map Depth Pass
// ============================================================================
struct ShadowVSIn {
    float3 pos : POSITION;
};

struct ShadowMaskedVSIn {
    float3 pos : POSITION;
    float  u   : TEXCOORD0;
    float4 nrm : NORMAL;
    float  v   : TEXCOORD1;
};

struct ShadowMaskedVSOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float4 shadow_vs(ShadowVSIn input) : SV_Position {
    float4 wp = mul(g_draw.model, float4(input.pos, 1.0));
    return mul(g_frame.cascade_view_proj[min(g_cascade_idx, 2u)], wp);
}

ShadowMaskedVSOut shadow_masked_vs(ShadowMaskedVSIn input) {
    float4 wp = mul(g_draw.model, float4(input.pos, 1.0));
    ShadowMaskedVSOut o;
    o.position = mul(g_frame.cascade_view_proj[min(g_cascade_idx, 2u)], wp);
    o.uv = float2(input.u, input.v);
    return o;
}

float4 point_shadow_vs(ShadowVSIn input) : SV_Position {
    float4 wp = mul(g_draw.model, float4(input.pos, 1.0));
    return mul(g_pt_face_vp, wp);
}

ShadowMaskedVSOut point_shadow_masked_vs(ShadowMaskedVSIn input) {
    float4 wp = mul(g_draw.model, float4(input.pos, 1.0));
    ShadowMaskedVSOut o;
    o.position = mul(g_pt_face_vp, wp);
    o.uv = float2(input.u, input.v);
    return o;
}

void shadow_masked_ps(ShadowMaskedVSOut input) {
    float clip_v = max(g_draw.extra_params.x, 0.01);
    float a = ((g_draw.material_params.w > 0.5) ? g_albedo_tex.SampleLevel(g_linear_samp, input.uv, 0.0).a : 1.0) * g_draw.base_color.a;
    if (a < clip_v) discard;
}

// ============================================================================
// Phase 2: Kaplanyan-Hill Geometric Specular Antialiasing + Hillaire 2020 Sky Atmosphere LUTs
// ============================================================================
static float ApplyGeometricSpecularAA(float3 N, float rough, bool enabled) {
    if (!enabled) return rough;
    float3 dNdx = ddx(N);
    float3 dNdy = ddy(N);
    float kappa = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    float var = min(0.18, kappa * 0.25);
    if (var <= 1e-7) return rough;
    return max(rough, sqrt(clamp(rough * rough + var, 0.0009, 0.96)));
}

static float ApplyGeometricSpecularAAAnalytic(float3 dNdx, float3 dNdy, float rough, bool enabled) {
    if (!enabled) return rough;
    float kappa = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    float var = min(0.18, kappa * 0.25);
    if (var <= 1e-7) return rough;
    return max(rough, sqrt(clamp(rough * rough + var, 0.0009, 0.96)));
}

static const float  kAtmoBottomKmDX       = 6360.0;
static const float  kAtmoTopKmDX          = 6460.0;
static const float  kAtmoAerialMaxDistKmDX = 32.0;
static const float3 kAtmoRayleighScatDX   = float3(5.802e-3, 13.558e-3, 33.1e-3);
static const float3 kAtmoMieScatDX        = float3(3.996e-3, 3.996e-3, 3.996e-3);
static const float3 kAtmoMieExtDX         = float3(4.440e-3, 4.440e-3, 4.440e-3);
static const float3 kAtmoOzoneAbsDX       = float3(0.650e-3, 1.881e-3, 0.085e-3);

static float AtmoRaySphereNearestDX(float r, float mu, float radius) {
    float disc = r * r * (mu * mu - 1.0) + radius * radius;
    if (disc < 0.0) return -1.0;
    float s = sqrt(disc);
    float t0 = -r * mu - s;
    float t1 = -r * mu + s;
    return (t0 >= 0.0) ? t0 : ((t1 >= 0.0) ? t1 : -1.0);
}

static bool AtmoRayIntersectsGroundDX(float r, float mu) {
    return (mu < 0.0) && ((r * r * (mu * mu - 1.0) + kAtmoBottomKmDX * kAtmoBottomKmDX) >= 0.0);
}

static void AtmoSampleMediumDX(float h_km, out float3 out_sr, out float3 out_sm, out float3 out_ext) {
    float h = max(h_km, 0.0);
    float rho_r = exp(-h * (1.0 / 8.0));
    float rho_m = exp(-h * (1.0 / 1.2));
    float rho_o = max(0.0, 1.0 - abs(h - 25.0) * (1.0 / 15.0));
    out_sr = kAtmoRayleighScatDX * rho_r;
    out_sm = kAtmoMieScatDX * rho_m;
    out_ext = out_sr + kAtmoMieExtDX * rho_m + kAtmoOzoneAbsDX * rho_o;
}

static float2 AtmoTransmittanceUvFromRMuDX(float r, float mu) {
    float r_c = clamp(r, kAtmoBottomKmDX, kAtmoTopKmDX);
    float H = sqrt(max(kAtmoTopKmDX * kAtmoTopKmDX - kAtmoBottomKmDX * kAtmoBottomKmDX, 1e-4));
    float rho = sqrt(max(r_c * r_c - kAtmoBottomKmDX * kAtmoBottomKmDX, 0.0));
    float disc = r_c * r_c * (mu * mu - 1.0) + kAtmoTopKmDX * kAtmoTopKmDX;
    float d = max(0.0, -r_c * mu + sqrt(max(disc, 0.0)));
    float d_min = kAtmoTopKmDX - r_c;
    float d_max = rho + H;
    float x_mu = saturate((d - d_min) / max(d_max - d_min, 1e-5));
    float x_r = saturate(rho / H);
    return float2(x_mu, x_r);
}

static void AtmoRMuFromTransmittanceUvDX(float2 uv, out float out_r, out float out_mu) {
    float H = sqrt(max(kAtmoTopKmDX * kAtmoTopKmDX - kAtmoBottomKmDX * kAtmoBottomKmDX, 1e-4));
    float rho = H * saturate(uv.y);
    out_r = sqrt(rho * rho + kAtmoBottomKmDX * kAtmoBottomKmDX);
    float d_min = kAtmoTopKmDX - out_r;
    float d_max = rho + H;
    float d = d_min + saturate(uv.x) * (d_max - d_min);
    out_mu = (d <= 1e-5) ? 1.0 : clamp((H * H - rho * rho - d * d) / max(2.0 * out_r * d, 1e-5), -1.0, 1.0);
}

static float3 SampleTransmittanceLutDX(float r, float mu) {
    float2 uv = AtmoTransmittanceUvFromRMuDX(r, mu);
    return saturate(g_sky_trans_lut.SampleLevel(g_clamp_linear_samp, uv, 0.0).rgb);
}

static float3 SampleMultiScatterLutDX(float r, float mu_s) {
    float u = saturate(mu_s * 0.5 + 0.5);
    float v = saturate((r - kAtmoBottomKmDX) / (kAtmoTopKmDX - kAtmoBottomKmDX));
    return max(g_sky_ms_lut.SampleLevel(g_clamp_linear_samp, float2(u, v), 0.0).rgb, float3(0.0, 0.0, 0.0));
}

static float AtmoRayleighPhaseDX(float cos_theta) {
    return (3.0 / (16.0 * 3.14159265)) * (1.0 + cos_theta * cos_theta);
}

static float AtmoMiePhaseDX(float cos_theta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3), 1.5), 1e-4);
}

[numthreads(8, 8, 1)]
void sky_transmittance_lut_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_sky_trans_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = ((float2)gid.xy + 0.5) / float2((float)w, (float)h);
    float r = kAtmoBottomKmDX, mu = 1.0;
    AtmoRMuFromTransmittanceUvDX(uv, r, mu);
    float d_top = AtmoRaySphereNearestDX(r, mu, kAtmoTopKmDX);
    if (d_top <= 0.0) {
        g_sky_trans_uav[gid.xy] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }
    const uint kSteps = 40u;
    float dt = d_top / (float)kSteps;
    float3 od = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < kSteps; ++i) {
        float t = ((float)i + 0.5) * dt;
        float ri = sqrt(max(r * r + t * t + 2.0 * r * t * mu, kAtmoBottomKmDX * kAtmoBottomKmDX));
        float3 sr, sm, ext;
        AtmoSampleMediumDX(ri - kAtmoBottomKmDX, sr, sm, ext);
        od += ext * dt;
    }
    g_sky_trans_uav[gid.xy] = float4(exp(-od), 1.0);
}

[numthreads(8, 8, 1)]
void sky_multiscatter_lut_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_sky_ms_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    float u = ((float)gid.x + 0.5) / (float)w;
    float v = ((float)gid.y + 0.5) / (float)h;
    float mu_s = clamp(u * 2.0 - 1.0, -1.0, 1.0);
    float r0 = kAtmoBottomKmDX + saturate(v) * (kAtmoTopKmDX - kAtmoBottomKmDX);
    float3 sun_dir = float3(sqrt(max(1.0 - mu_s * mu_s, 0.0)), 0.0, mu_s);

    const uint kDirs = 64u;
    const uint kSteps = 20u;
    const float kIsoPhase = 1.0 / (4.0 * 3.14159265);
    const float3 kGroundAlbedo = float3(0.28, 0.27, 0.24);
    float3 L_2nd = float3(0.0, 0.0, 0.0);
    float3 f_ms = float3(0.0, 0.0, 0.0);

    for (uint di = 0u; di < kDirs; ++di) {
        float fi = ((float)di + 0.5) / (float)kDirs;
        float z = 1.0 - 2.0 * fi;
        float rad = sqrt(max(1.0 - z * z, 0.0));
        float phi = 2.39996323 * (float)di;
        float3 wdir = float3(cos(phi) * rad, sin(phi) * rad, z);

        float d_top = AtmoRaySphereNearestDX(r0, wdir.z, kAtmoTopKmDX);
        float d_gnd = AtmoRayIntersectsGroundDX(r0, wdir.z) ? AtmoRaySphereNearestDX(r0, wdir.z, kAtmoBottomKmDX) : -1.0;
        bool hit_gnd = (d_gnd > 0.0);
        float t_max = hit_gnd ? min(d_gnd, d_top) : d_top;
        if (t_max <= 0.0) continue;

        float dt = t_max / (float)kSteps;
        float3 thru = float3(1.0, 1.0, 1.0);
        float3 ray_L = float3(0.0, 0.0, 0.0);
        float3 ray_f = float3(0.0, 0.0, 0.0);
        for (uint si = 0u; si < kSteps; ++si) {
            float t = ((float)si + 0.5) * dt;
            float3 pos = float3(0.0, 0.0, r0) + wdir * t;
            float ri = length(pos);
            float3 up = pos / max(ri, 1e-4);
            float mu_si = dot(up, sun_dir);
            float3 sr, sm, ext;
            AtmoSampleMediumDX(ri - kAtmoBottomKmDX, sr, sm, ext);
            float3 scat = sr + sm;
            float3 step_tr = exp(-ext * dt);
            float3 int_factor = (float3(1.0, 1.0, 1.0) - step_tr) / max(ext, float3(1e-6, 1e-6, 1e-6));
            float3 g_vis = AtmoRayIntersectsGroundDX(ri, mu_si) ? float3(0.0, 0.0, 0.0) : float3(1.0, 1.0, 1.0);
            float3 T_sun = SampleTransmittanceLutDX(ri, mu_si);
            ray_L += thru * scat * kIsoPhase * T_sun * g_vis * int_factor;
            ray_f += thru * scat * int_factor;
            thru *= step_tr;
        }
        if (hit_gnd) {
            float3 gpos = float3(0.0, 0.0, r0) + wdir * t_max;
            float3 gup = normalize(gpos);
            float g_mus = max(dot(gup, sun_dir), 0.0);
            if (g_mus > 0.0) {
                float3 T_g = SampleTransmittanceLutDX(kAtmoBottomKmDX + 0.001, g_mus);
                ray_L += thru * (kGroundAlbedo * (1.0 / 3.14159265)) * g_mus * T_g;
            }
        }
        L_2nd += ray_L;
        f_ms += ray_f;
    }
    L_2nd *= (1.0 / (float)kDirs);
    f_ms *= (1.0 / (float)kDirs);
    float3 psi_ms = L_2nd / max(float3(1.0, 1.0, 1.0) - f_ms, float3(0.05, 0.05, 0.05));
    psi_ms = max(psi_ms, float3(1.5e-4, 2.0e-4, 3.0e-4));
    g_sky_ms_uav[gid.xy] = float4(psi_ms, 1.0);
}

[numthreads(4, 4, 4)]
void sky_aerial_lut_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u, d_slices = 0u;
    g_sky_aerial_uav.GetDimensions(w, h, d_slices);
    if (gid.x >= w || gid.y >= h || gid.z >= d_slices) return;

    float2 uv = ((float2)gid.xy + 0.5) / float2((float)w, (float)h);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 far_p = mul(g_frame.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5);
    float3 dir = normalize(world_far - g_frame.camera_pos.xyz);

    float z_frac = ((float)gid.z + 0.5) / (float)d_slices;
    float dist_km = z_frac * z_frac * kAtmoAerialMaxDistKmDX;

    float3 sun_dir = normalize(g_frame.sun_dir.xyz);
    float cos_theta = dot(dir, sun_dir);
    float p_r = AtmoRayleighPhaseDX(cos_theta);
    float p_m = AtmoMiePhaseDX(cos_theta, 0.78);

    float sky_norm = max(g_frame.sun_color.w, 0.0) * (1.0 / 1.8);
    float fog_sky_w = saturate(sky_norm);
    float fog_sun_w = (g_frame.sun_dir.w > 1e-4) ? 1.0 : 0.0;
    float sun_illum = clamp(g_frame.sun_dir.w * 2.2, 0.0, 12.0) * fog_sun_w;

    float r0 = kAtmoBottomKmDX + clamp(max(g_frame.camera_pos.z * 1e-5, 0.01), 0.01, 80.0);
    const uint kSteps = 16u;
    float dt = max(dist_km, 1e-4) / (float)kSteps;
    float3 thru = float3(1.0, 1.0, 1.0);
    float3 in_scat = float3(0.0, 0.0, 0.0);

    for (uint i = 0u; i < kSteps; ++i) {
        float t = ((float)i + 0.5) * dt;
        float3 pos = float3(0.0, 0.0, r0) + dir * t;
        float ri = max(length(pos), kAtmoBottomKmDX + 0.001);
        float3 up = pos / ri;
        float mu_s = dot(up, sun_dir);
        float3 sr, sm, ext;
        AtmoSampleMediumDX(ri - kAtmoBottomKmDX, sr, sm, ext);
        float3 step_tr = exp(-ext * dt);
        float3 int_factor = (float3(1.0, 1.0, 1.0) - step_tr) / max(ext, float3(1e-6, 1e-6, 1e-6));
        if (fog_sun_w > 0.0 || fog_sky_w > 0.0) {
            float3 g_vis = AtmoRayIntersectsGroundDX(ri, mu_s) ? float3(0.0, 0.0, 0.0) : float3(1.0, 1.0, 1.0);
            float3 T_sun = SampleTransmittanceLutDX(ri, mu_s);
            float3 psi_ms = SampleMultiScatterLutDX(ri, mu_s);
            float3 S_sun = (T_sun * g_vis * (sr * p_r + sm * p_m) + psi_ms * (sr + sm)) * (g_frame.sun_color.rgb * sun_illum);
            float3 S_sky = (sr + sm) * g_frame.sky_color.rgb * (0.28 * fog_sky_w);
            in_scat += thru * (S_sun + S_sky) * int_factor;
        }
        thru *= step_tr;
    }
    if (fog_sun_w <= 0.0 && fog_sky_w <= 0.0) {
        in_scat = float3(0.0, 0.0, 0.0);
    }
    float avg_trans = saturate(dot(thru, float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)));
    g_sky_aerial_uav[gid] = float4(max(in_scat, float3(0.0, 0.0, 0.0)), avg_trans);
}

// ============================================================================
// Physical Sky Radiance + GPU Prefiltered HDR Sky Cubemap IBL & GGX BRDF LUT
// ============================================================================
static float3 EvaluatePhysicalSkyRadiance(float3 dir, bool include_sun_disk) {
    float3 sun_dir = normalize(g_frame.sun_dir.xyz);
    float cos_theta = dot(dir, sun_dir);
    float sun_elev = clamp(sun_dir.z, -0.1, 1.0);
    float view_elev = max(dir.z, 0.0);

    float opt_view = 1.0 / (view_elev + 0.15 * pow(max(view_elev * 57.2958 + 3.885, 0.5), -1.253));
    float opt_sun  = 1.0 / (max(sun_elev, 0.0) + 0.15 * pow(max(max(sun_elev, 0.0) * 57.2958 + 3.885, 0.5), -1.253));
    float3 beta_R = float3(0.058, 0.135, 0.331);
    float beta_M = 0.021;
    float3 tau_sun = exp(-(beta_R * 2.2 + float3(beta_M * 3.0, beta_M * 3.0, beta_M * 3.0)) * min(opt_sun, 12.0));

    float rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    float g = 0.76;
    float mie_phase = (1.0 - g * g) / (4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * cos_theta, 0.04), 1.5));
    float3 scatter_R = beta_R * rayleigh_phase * (1.0 - exp(-beta_R * 5.0 * opt_view)) * 3.6;
    float3 scatter_M = float3(beta_M * 2.4, beta_M * 2.4, beta_M * 2.4) * (0.35 + mie_phase * 2.2) * (1.0 - exp(-beta_M * 6.5 * opt_view));

    float3 sun_radiance = g_frame.sun_color.rgb * lerp(float3(1.15, 0.65, 0.35), float3(1.0, 1.0, 1.0), smoothstep(0.0, 0.35, sun_elev));
    float3 sky = (scatter_R + scatter_M) * tau_sun * sun_radiance * 1.15;
    float horizon_haze = pow(1.0 - view_elev, 4.5);
    sky += g_frame.sky_color.rgb * (0.14 + 0.28 * horizon_haze) * max(sun_elev + 0.22, 0.12);
    float ms_horizon = pow(1.0 - view_elev, 2.2);
    float3 multi_scatter = (sun_radiance * 0.65 + g_frame.sky_color.rgb * 0.42) * max(sun_elev + 0.22, 0.12);
    sky = lerp(sky, multi_scatter, ms_horizon * 0.68);
    if (include_sun_disk) {
        float sun_cos = max(cos_theta, 0.0);
        float aureole = pow(sun_cos, 16.0) * 0.18 + pow(sun_cos, 512.0) * 3.8;
        sky += sun_radiance * tau_sun * aureole * smoothstep(-0.04, 0.04, dir.z);
    }
    if (dir.z < 0.0) {
        float env_energy = saturate(max(max(g_frame.sky_color.r, max(g_frame.sky_color.g, g_frame.sky_color.b)),
                                        max(sun_radiance.r, max(sun_radiance.g, sun_radiance.b))) * 4.0);
        float3 warm_ground = float3(0.26, 0.26, 0.22) * env_energy + sun_radiance * (max(sun_elev, 0.0) * 0.16);
        float3 deep_ground = float3(0.11, 0.13, 0.12) * env_energy;
        float3 ground_col = lerp(warm_ground, deep_ground, saturate(-dir.z * 2.5));
        sky = lerp(sky, ground_col, smoothstep(0.0, -0.14, dir.z));
    }
    return max(sky, float3(0.0, 0.0, 0.0));
}

static float3 EvaluatePhysicalSkyRadianceLut(float3 dir, bool include_sun_disk) {
    uint tw = 0u, th = 0u, mw = 0u, mh = 0u;
    g_sky_trans_lut.GetDimensions(tw, th);
    g_sky_ms_lut.GetDimensions(mw, mh);
    if (tw <= 1u || mw <= 1u) {
        return EvaluatePhysicalSkyRadiance(dir, include_sun_disk);
    }
    float3 sun_dir = normalize(g_frame.sun_dir.xyz);
    float sun_elev = clamp(sun_dir.z, -0.18, 1.0);
    float cos_theta = dot(dir, sun_dir);
    float p_r = AtmoRayleighPhaseDX(cos_theta);
    float p_m = AtmoMiePhaseDX(cos_theta, 0.78);

    float r0 = kAtmoBottomKmDX + clamp(max(g_frame.camera_pos.z * 1e-5, 0.01), 0.01, 80.0);
    float3 ray_dir = normalize(float3(dir.xy, max(dir.z, 0.002)));
    float d_top = AtmoRaySphereNearestDX(r0, ray_dir.z, kAtmoTopKmDX);
    const uint kSteps = 16u;
    float dt = max(d_top, 0.1) / (float)kSteps;
    float3 thru = float3(1.0, 1.0, 1.0);
    float3 L_phys = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < kSteps; ++i) {
        float t = ((float)i + 0.5) * dt;
        float3 pos = float3(0.0, 0.0, r0) + ray_dir * t;
        float ri = max(length(pos), kAtmoBottomKmDX + 0.001);
        float3 up = pos / ri;
        float mu_s = dot(up, sun_dir);
        float3 sr, sm, ext;
        AtmoSampleMediumDX(ri - kAtmoBottomKmDX, sr, sm, ext);
        float3 step_tr = exp(-ext * dt);
        float3 int_factor = (float3(1.0, 1.0, 1.0) - step_tr) / max(ext, float3(1e-6, 1e-6, 1e-6));
        float3 g_vis = AtmoRayIntersectsGroundDX(ri, mu_s) ? float3(0.0, 0.0, 0.0) : float3(1.0, 1.0, 1.0);
        float3 T_sun = SampleTransmittanceLutDX(ri, mu_s);
        float3 psi_ms = SampleMultiScatterLutDX(ri, mu_s);
        float3 S = T_sun * g_vis * (sr * p_r + sm * p_m) + psi_ms * (sr + sm) * 1.15;
        L_phys += thru * S * int_factor;
        thru *= step_tr;
    }
    float3 sky_tint_rel = clamp(g_frame.sky_color.rgb / float3(0.72, 0.85, 1.0), float3(0.25, 0.25, 0.25), float3(2.2, 2.2, 2.2));
    float midday_w = smoothstep(0.15, 0.65, sun_elev);
    float3 tint_mix = lerp(float3(1.0, 1.0, 1.0), sky_tint_rel, midday_w * 0.65);
    float3 sky = L_phys * g_frame.sun_color.rgb * tint_mix * lerp(8.6, 7.6, midday_w);
    float view_elev = max(dir.z, 0.0);
    float horizon_haze = pow(1.0 - view_elev, 4.5);
    sky += g_frame.sky_color.rgb * (0.075 + 0.14 * horizon_haze) * smoothstep(-0.08, 0.45, sun_elev) * midday_w;
    float3 T_sun_cam = SampleTransmittanceLutDX(r0, max(sun_elev, -0.05));
    if (include_sun_disk) {
        float sun_cos = max(cos_theta, 0.0);
        float aureole = pow(sun_cos, 16.0) * 0.16 + pow(sun_cos, 512.0) * 3.8;
        sky += g_frame.sun_color.rgb * T_sun_cam * aureole * smoothstep(-0.04, 0.04, dir.z);
    }
    float3 sun_radiance = g_frame.sun_color.rgb * lerp(float3(1.15, 0.65, 0.35), float3(1.0, 1.0, 1.0), smoothstep(0.0, 0.35, sun_elev));
    if (dir.z < 0.0) {
        float env_energy = saturate(max(max(g_frame.sky_color.r, max(g_frame.sky_color.g, g_frame.sky_color.b)),
                                        max(sun_radiance.r, max(sun_radiance.g, sun_radiance.b))) * 4.0);
        float3 warm_ground = float3(0.26, 0.26, 0.22) * env_energy + sun_radiance * (max(sun_elev, 0.0) * 0.16);
        float3 deep_ground = float3(0.11, 0.13, 0.12) * env_energy;
        float3 ground_col = lerp(warm_ground, deep_ground, saturate(-dir.z * 2.5));
        sky = lerp(sky, ground_col, smoothstep(0.0, -0.14, dir.z));
    }
    return max(sky, float3(0.0, 0.0, 0.0));
}

static float3 CubemapFaceDir(uint face, float2 uv) {
    if (face == 0u) return normalize(float3( 1.0, -uv.y, -uv.x));
    if (face == 1u) return normalize(float3(-1.0, -uv.y,  uv.x));
    if (face == 2u) return normalize(float3( uv.x,  1.0,  uv.y));
    if (face == 3u) return normalize(float3( uv.x, -1.0, -uv.y));
    if (face == 4u) return normalize(float3( uv.x, -uv.y,  1.0));
    return normalize(float3(-uv.x, -uv.y, -1.0));
}

static float2 Hammersley2D(uint i, uint N) {
    return float2((float)i / (float)N, (float)reversebits(i) * 2.3283064365386963e-10);
}

static float3 ImportanceSampleGGX(float2 xi, float3 N, float rough) {
    float a = rough * rough;
    float phi = 6.2831853 * xi.x;
    float cosTheta = sqrt(saturate((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-5)));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float3 H_tan = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    float3 up = (abs(N.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    return normalize(T * H_tan.x + B * H_tan.y + N * H_tan.z);
}

static float G_SmithIBL(float ndv, float ndl, float rough) {
    float k = (rough * rough) * 0.5;
    float gv = ndv / max(ndv * (1.0 - k) + k, 1e-5);
    float gl = ndl / max(ndl * (1.0 - k) + k, 1e-5);
    return gv * gl;
}

static float3 FresnelSchlickRoughness(float cosTheta, float3 F0, float rough) {
    return F0 + (max(float3(1.0 - rough, 1.0 - rough, 1.0 - rough), F0) - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

static float3 MultiBounceAO(float ao, float3 albedo) {
    float3 a =  2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c =  2.7552 * albedo + 0.6903;
    return max(float3(ao, ao, ao), ((ao * a + b) * ao + c) * ao);
}

[numthreads(8, 8, 1)]
void generate_brdf_lut_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_brdf_lut_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    float ndv = max(((float)gid.x + 0.5) / (float)w, 0.01);
    float rough = max(((float)gid.y + 0.5) / (float)h, 0.02);
    float3 V = float3(sqrt(max(1.0 - ndv * ndv, 0.0)), 0.0, ndv);
    float3 N = float3(0.0, 0.0, 1.0);
    float A = 0.0, B = 0.0;
    for (uint i = 0u; i < 64u; ++i) {
        float2 xi = Hammersley2D(i, 64u);
        float3 H = ImportanceSampleGGX(xi, N, rough);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float ndl = max(L.z, 0.0);
        float ndh = max(H.z, 0.0);
        float vdh = max(dot(V, H), 0.0);
        if (ndl > 0.0) {
            float G = G_SmithIBL(ndv, ndl, rough);
            float G_vis = (G * vdh) / max(ndh * ndv, 1e-4);
            float Fc = pow(1.0 - vdh, 5.0);
            A += (1.0 - Fc) * G_vis;
            B += Fc * G_vis;
        }
    }
    g_brdf_lut_uav[gid.xy] = float2(A * (1.0 / 64.0), B * (1.0 / 64.0));
}

[numthreads(8, 8, 1)]
void bake_sky_cubemap_mip0_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u, slices = 0u;
    g_sky_ibl_dst_uav.GetDimensions(w, h, slices);
    if (gid.x >= w || gid.y >= h || gid.z >= 6u) return;
    float2 uv = ((float2)gid.xy + 0.5) / float2((float)w, (float)h) * 2.0 - 1.0;
    float3 dir = CubemapFaceDir(gid.z, uv);
    float3 rad = min(EvaluatePhysicalSkyRadianceLut(dir, false), float3(6.0, 6.0, 6.0));
    g_sky_ibl_dst_uav[gid] = float4(rad, 1.0);
}

[numthreads(8, 8, 1)]
void prefilter_ibl_cubemap_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u, slices = 0u;
    g_sky_ibl_dst_uav.GetDimensions(w, h, slices);
    if (gid.x >= w || gid.y >= h || gid.z >= 6u) return;
    float2 uv = ((float2)gid.xy + 0.5) / float2((float)w, (float)h) * 2.0 - 1.0;
    float3 N = CubemapFaceDir(gid.z, uv);
    float3 V = N;
    float rough = clamp(g_ibl_prefilter_params.x, 0.04, 1.0);
    float3 accum = float3(0.0, 0.0, 0.0);
    float total_w = 0.0;
    for (uint i = 0u; i < 32u; ++i) {
        float2 xi = Hammersley2D(i, 32u);
        float3 H = ImportanceSampleGGX(xi, N, rough);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float ndl = max(dot(N, L), 0.0);
        if (ndl > 0.0) {
            accum += g_sky_ibl_cubemap.SampleLevel(g_linear_samp, L, 0.0).rgb * ndl;
            total_w += ndl;
        }
    }
    float3 col = (total_w > 1e-4) ? (accum / total_w) : g_sky_ibl_cubemap.SampleLevel(g_linear_samp, N, 0.0).rgb;
    g_sky_ibl_dst_uav[gid] = float4(col, 1.0);
}

// ============================================================================
// SkyAtmosphere & Fullscreen Triangle Pass
// ============================================================================
struct SkyVSOut {
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
    float2 uv       : TEXCOORD1;
};

SkyVSOut sky_atmosphere_vs(uint vid : SV_VertexID) {
    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    SkyVSOut o;
    o.position = float4(pos[vid], 0.9999, 1.0);
    o.ndc = pos[vid];
    o.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
    return o;
}

struct PbrMRTOut {
    float4 hdr_color    : SV_Target0;
    float4 normal_rough : SV_Target1;
    float4 albedo_metal : SV_Target2;
    float4 sun_direct   : SV_Target3;
};

PbrMRTOut sky_atmosphere_mrt_ps(SkyVSOut input) {
    float4 far_p = mul(g_frame.inv_view_proj, float4(input.ndc, 1.0, 1.0));
    float3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5);
    float3 dir = normalize(world_far - g_frame.camera_pos.xyz);

    float3 sky = EvaluatePhysicalSkyRadianceLut(dir, true);
    float sky_exp_adj = exp2(-clamp(g_frame.sky_color.w, -2.0, 2.0) * 0.35);
    PbrMRTOut o;
    o.hdr_color = float4(max(sky, float3(0.0, 0.0, 0.0)) * sky_exp_adj, 1.0);
    o.normal_rough = float4(0.0, 0.0, 0.0, 0.0);
    o.albedo_metal = float4(0.0, 0.0, 0.0, 0.0);
    o.sun_direct = float4(0.0, 0.0, 0.0, 0.0);
    return o;
}

float4 sky_atmosphere_ps(SkyVSOut input) : SV_Target {
    float4 far_p = mul(g_frame.inv_view_proj, float4(input.ndc, 0.999, 1.0));
    float3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5);
    float3 dir = normalize(world_far - g_frame.camera_pos.xyz);

    float3 sky = EvaluatePhysicalSkyRadianceLut(dir, true);

    float exposure = exp2(clamp(g_frame.sky_color.w, -2.0, 2.0) * 0.65);
    float3 col = ACESFilm(max(sky, float3(0.0, 0.0, 0.0)) * exposure) * g_frame.scene_tint.rgb;
    float vig_strength = clamp(g_frame.post_params.x, 0.0, 0.65);
    if (vig_strength > 1e-3) {
        float r2 = dot(input.ndc, input.ndc);
        col *= clamp(1.0 - r2 * vig_strength * 0.28, 0.45, 1.0);
    }
    return float4(LinearToSRGB(col), 1.0);
}

// ============================================================================
// Cook-Torrance GGX PBR Pass (Hybrid HDR MRT + 3-Cascade CSM + Volumetric Fog)
// ============================================================================
struct PbrVSIn {
    float3 pos    : POSITION;
    float  u      : TEXCOORD0;
    float4 normal : NORMAL;
    float  v      : TEXCOORD1;
    float4 color  : COLOR0;
};

struct PbrVSOut {
    float4 position      : SV_Position;
    float3 world_pos     : TEXCOORD0;
    float3 world_normal  : TEXCOORD1;
    float4 world_tangent : TANGENT0;
    float2 uv            : TEXCOORD2;
    float4 color         : COLOR0;
    float4 cur_clip      : TEXCOORD3;
    float4 prev_clip     : TEXCOORD4;
};

PbrVSOut pbr_vs(PbrVSIn input) {
    float4 wp = mul(g_draw.model, float4(input.pos, 1.0));
    float4 clip = ProjectModelVertexCurrCameraRelative(g_draw.model, input.pos);
    float3 ln = normalize(input.normal.xyz);
    uint pt = (uint)((int)round(input.normal.w * 32767.0) & 0xFFFF);
    float4 lt = UnpackTangentFromNormal(ln, pt);
    PbrVSOut o;
    o.position = clip;
    o.position.xy += g_frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = normalize(TransformNormalCofactor(g_draw.model, ln));
    o.world_tangent = (abs(lt.w) > 0.5) ? float4(normalize(TransformNormalCofactor(g_draw.model, lt.xyz)), lt.w) : float4(0.0, 0.0, 0.0, 0.0);
    o.uv = float2(input.u, input.v);
    o.color = input.color;
    o.cur_clip = clip;
    o.prev_clip = ProjectModelVertexPrevCameraRelative(g_draw.model, input.pos);
    return o;
}

PbrVSOut pbr_instanced_vs(PbrVSIn input, uint iid : SV_InstanceID) {
    float4x4 m = g_instance_models[iid];
    float4 wp = mul(m, float4(input.pos, 1.0));
    float4 clip = ProjectModelVertexCurrCameraRelative(m, input.pos);
    float3 ln = normalize(input.normal.xyz);
    uint pt = (uint)((int)round(input.normal.w * 32767.0) & 0xFFFF);
    float4 lt = UnpackTangentFromNormal(ln, pt);
    PbrVSOut o;
    o.position = clip;
    o.position.xy += g_frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = normalize(TransformNormalCofactor(m, ln));
    o.world_tangent = (abs(lt.w) > 0.5) ? float4(normalize(TransformNormalCofactor(m, lt.xyz)), lt.w) : float4(0.0, 0.0, 0.0, 0.0);
    o.uv = float2(input.u, input.v);
    o.color = input.color;
    o.cur_clip = clip;
    o.prev_clip = ProjectModelVertexPrevCameraRelative(m, input.pos);
    return o;
}

static float SampleCascadeShadowPCF(float3 world_pos, float3 world_normal, float dist_cm, float ndl) {
    if (g_frame.shadow_params.x < 0.5) return 1.0;
    uint cidx = 2u;
    if (dist_cm < g_frame.cascade_splits.x) cidx = 0u;
    else if (dist_cm < g_frame.cascade_splits.y) cidx = 1u;

    static const float kCsmNormalOff[3] = {2.5, 9.0, 32.0};
    float3 spos = world_pos + world_normal * (kCsmNormalOff[cidx] * (0.45 + 0.85 * (1.0 - saturate(ndl))));
    float4 sc = mul(g_frame.cascade_view_proj[cidx], float4(spos, 1.0));
    float3 ndc = sc.xyz / max(abs(sc.w), 1e-5);
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        if (cidx < 2u) {
            cidx++;
            spos = world_pos + world_normal * (kCsmNormalOff[cidx] * (0.45 + 0.85 * (1.0 - saturate(ndl))));
            sc = mul(g_frame.cascade_view_proj[cidx], float4(spos, 1.0));
            ndc = sc.xyz / max(abs(sc.w), 1e-5);
            uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
                return 1.0;
            }
        } else {
            return 1.0;
        }
    }
    float bias = 0.00018 + (1.0 - saturate(ndl)) * 0.00025;
    float z = ndc.z - bias;
    float radius = g_frame.shadow_params.z * ((cidx == 0u) ? 1.5 : ((cidx == 1u) ? 1.3 : 1.1));
    static const float2 poisson16[16] = {
        float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
        float2(-0.81409955,  0.91437590), float2( 0.97484398,  0.75648379),
        float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
        float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
        float2(-0.38277543,  0.27676845), float2( 0.44323325, -0.97511554),
        float2( 0.53742981, -0.47373420), float2(-0.26496911, -0.41893023),
        float2( 0.79197514,  0.19090188), float2(-0.24188840,  0.99706507),
        float2( 0.19984126,  0.78641367), float2( 0.14383161, -0.14100790)
    };
    float vis = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float d = g_shadow_arr.SampleLevel(g_nearest_samp, float3(uv + poisson16[i] * radius, (float)cidx), 0.0);
        vis += (z <= d) ? 1.0 : 0.0;
    }
    if (vis <= 0.001) return 0.0;
    if (vis >= 3.999) return 1.0;
    [unroll]
    for (int j = 4; j < 16; ++j) {
        float d = g_shadow_arr.SampleLevel(g_nearest_samp, float3(uv + poisson16[j] * radius, (float)cidx), 0.0);
        vis += (z <= d) ? 1.0 : 0.0;
    }
    return vis * (1.0 / 16.0);
}

static float SamplePointShadowPCF(uint slot, float3 world_pos, float3 light_pos, float radius) {
    if (slot >= 4u) return 1.0;
    float3 dvec = world_pos - light_pos;
    float3 ad = abs(dvec);
    float z_eye = max(ad.x, max(ad.y, ad.z));
    float near_z = max(g_pt_shadow_near_far_cnt.x, 1.0);
    float far_z = max(radius, near_z + 1.0);
    if (z_eye <= near_z || z_eye >= far_z) return 1.0;
    float bias_scale = (g_pt_shadow_near_far_cnt.y > 1e-5) ? g_pt_shadow_near_far_cnt.y : 0.004;
    float z_biased = max(near_z + 0.1, z_eye - max(1.5, z_eye * bias_scale));
    float z_cmp = saturate((far_z / (far_z - near_z)) - (far_z * near_z / (far_z - near_z)) / z_biased);
    float spread = z_eye * 0.0028;
    static const float3 offs[8] = {
        float3( 1, 1, 1), float3(-1, 1, 1), float3( 1,-1, 1), float3(-1,-1, 1),
        float3( 1, 1,-1), float3(-1, 1,-1), float3( 1,-1,-1), float3(-1,-1,-1)
    };
    float vis = 0.0;
    [unroll]
    for (int i = 0; i < 8; ++i) {
        float sd = g_point_shadow_arr.SampleLevel(g_nearest_samp, float4(dvec + offs[i] * spread, (float)slot), 0.0);
        vis += (z_cmp <= sd) ? 1.0 : 0.0;
    }
    return vis * 0.125;
}

static float LtcIntegrateEdge(float3 v1, float3 v2) {
    float x = clamp(dot(v1, v2), -0.9999, 0.9999);
    float theta = acos(x);
    float sin_t = max(sqrt(max(1.0 - x * x, 1e-6)), 1e-4);
    return cross(v1, v2).z * (theta / sin_t);
}

static float EvaluateLtcPolygonFormFactor(float3 L0, float3 L1, float3 L2, float3 L3, float3x3 Minv) {
    float3 p[5];
    p[0] = mul(Minv, L0);
    p[1] = mul(Minv, L1);
    p[2] = mul(Minv, L2);
    p[3] = mul(Minv, L3);
    p[4] = float3(0, 0, 0);
    float3 clipped[5];
    int n = 0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 a = p[i];
        float3 b = p[(i + 1) & 3];
        bool a_in = (a.z >= 0.0);
        bool b_in = (b.z >= 0.0);
        if (a_in && n < 5) clipped[n++] = a;
        if (a_in != b_in && n < 5) {
            float t = a.z / max(a.z - b.z, 1e-5);
            clipped[n++] = lerp(a, b, saturate(t));
        }
    }
    if (n < 3) return 0.0;
    for (int i = 0; i < n; ++i) clipped[i] = normalize(clipped[i]);
    float sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += LtcIntegrateEdge(clipped[i], clipped[(i + 1) % n]);
    }
    return abs(sum) * (1.0 / 6.2831853);
}

static float3 EvaluateRectLightLTC(GpuRectLight rect, float3 P, float3 N, float3 V,
                                   float3 albedo, float3 F0, float rough, float metallic) {
    float3 lp = rect.pos_radius.xyz;
    float rad = max(rect.pos_radius.w, 1.0);
    float3 r_axis = rect.right_width.xyz;
    float hw = max(rect.right_width.w, 1.0);
    float3 u_axis = rect.up_height.xyz;
    float hh = max(rect.up_height.w, 1.0);
    float dist_c = length(lp - P);
    if (dist_c > rad + hw + hh) return float3(0.0, 0.0, 0.0);

    float3 T1 = V - N * dot(V, N);
    float t1_len = dot(T1, T1);
    if (t1_len > 1e-6) T1 *= rsqrt(t1_len);
    else T1 = normalize(cross((abs(N.z) < 0.99) ? float3(0, 0, 1) : float3(1, 0, 0), N));
    float3 T2 = cross(N, T1);
    float3x3 basis = float3x3(T1, T2, N);

    float3 L0 = mul(basis, (lp - r_axis * hw - u_axis * hh) - P);
    float3 L1 = mul(basis, (lp + r_axis * hw - u_axis * hh) - P);
    float3 L2 = mul(basis, (lp + r_axis * hw + u_axis * hh) - P);
    float3 L3 = mul(basis, (lp - r_axis * hw + u_axis * hh) - P);

    float3x3 I3 = float3x3(float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1));
    float diff_ff = EvaluateLtcPolygonFormFactor(L0, L1, L2, L3, I3);

    float ndv = saturate(dot(N, V));
    float inv_a = 1.0 / max(rough * rough, 0.035);
    float skew = (1.0 - ndv) * (1.0 - rough) * 0.45;
    float3x3 Mspec = float3x3(float3(inv_a, 0.0, -skew), float3(0.0, inv_a, 0.0), float3(0.0, 0.0, 1.0));
    float spec_ff = EvaluateLtcPolygonFormFactor(L0, L1, L2, L3, Mspec);

    float att = saturate(1.0 - dist_c / max(rad, 1.0));
    att *= att;
    float3 F = F0 + (1.0 - F0) * pow(1.0 - ndv, 5.0);
    float3 kD = (1.0 - F) * (1.0 - metallic);
    float3 rad_col = rect.color_inten.rgb * (rect.color_inten.w * 0.0012 * att);
    return (kD * albedo * diff_ff + F * spec_ff * lerp(1.0, 0.35, rough)) * rad_col;
}

static float3 SampleSurfaceCacheGI(float3 world_pos, float3 N, out float out_sky_vis) {
    out_sky_vis = 1.0;
    if (g_sc_bounds_min.w < 0.5) return float3(0.0, 0.0, 0.0);
    float3 ext = max(g_sc_bounds_max.xyz - g_sc_bounds_min.xyz, float3(1.0, 1.0, 1.0));
    float3 sample_wp = world_pos + N * clamp(length(ext) * 0.015, 35.0, 180.0);
    float3 uvw = (sample_wp - g_sc_bounds_min.xyz) / ext;
    if (any(uvw < 0.0) || any(uvw > 1.0)) return float3(0.0, 0.0, 0.0);
    float3 cuv = clamp(uvw, float3(0.01, 0.01, 0.01), float3(0.99, 0.99, 0.99));
    float4 sh0 = g_probe_sh0_tex.SampleLevel(g_clamp_linear_samp, cuv, 0.0);
    float4 sh1 = g_probe_sh1_tex.SampleLevel(g_clamp_linear_samp, cuv, 0.0);
    float4 sh2 = g_probe_sh2_tex.SampleLevel(g_clamp_linear_samp, cuv, 0.0);
    float4 sh3 = g_probe_sh3_tex.SampleLevel(g_clamp_linear_samp, cuv, 0.0);
    out_sky_vis = saturate(sh0.a);
    return max(sh0.rgb + sh1.rgb * N.x + sh2.rgb * N.y + sh3.rgb * N.z, float3(0.0, 0.0, 0.0));
}

static float SampleVirtualShadowMap(float3 world_pos, float3 world_normal, float dist_cm, float ndl);

static float3 PerturbTrochoidalWaterNormalHlsl(float3 base_n, float2 wp2, float t) {
    static const float2 dirs[6] = {
        float2( 0.88,  0.47), float2(-0.42,  0.91), float2( 0.96, -0.28),
        float2(-0.83, -0.56), float2( 0.24, -0.97), float2(-0.67,  0.74)
    };
    static const float freqs[6]  = {0.026, 0.054, 0.112, 0.215, 0.390, 0.680};
    static const float speeds[6] = {1.55,  2.25,  3.10,  4.20,  5.60,  7.40};
    static const float amps[6]   = {0.028, 0.022, 0.015, 0.010, 0.006, 0.004};
    float2 grad = float2(0.0, 0.0);
    [unroll]
    for (int i = 0; i < 6; ++i) {
        float ph = dot(wp2, dirs[i]) * freqs[i] - t * speeds[i];
        float s = sin(ph);
        float c = cos(ph);
        grad += dirs[i] * (c * (1.0 + 0.35 * s) * amps[i]);
    }
    return normalize(base_n + float3(grad.x, grad.y, 0.0));
}

static PbrMRTOut EvaluatePbrMrtImpl(PbrVSOut input, bool is_front, const bool allow_discard) {
    float3 T_hair = normalize(input.world_normal);
    float3 N = T_hair;
    float3 to_cam = g_frame.camera_pos.xyz - input.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4);
    bool is_water = (g_draw.material_flags.z > 0.5 && g_draw.material_flags.z < 1.5);
    bool is_hair  = (g_draw.material_flags.z > 1.5 && g_draw.material_flags.z < 2.5);
    if (is_hair) {
        float3 n_perp = V - T_hair * dot(V, T_hair);
        float n_len2 = dot(n_perp, n_perp);
        N = (n_len2 > 1e-6) ? (n_perp * rsqrt(n_len2)) : float3(0.0, 0.0, 1.0);
    } else if (dot(N, V) < -0.05) {
        N = -N;
    }

    const float taa_mip_bias = ((((uint)g_frame.jitter_params.w) & 8u) != 0u && g_frame.jitter_params.z > 0.01) ? -0.5 : 0.0;
    if (!is_hair && g_draw.material_flags.x > 0.5) {
        float3 raw_n = g_normal_tex.SampleBias(g_linear_samp, input.uv, taa_mip_bias).xyz;
        float3 nm = raw_n * 2.0 - 1.0;
        if (raw_n.z < 0.05) nm.z = sqrt(saturate(1.0 - dot(nm.xy, nm.xy)));
        nm.z = max(nm.z, 0.15);
        if (dot(nm, nm) > 1e-4) {
            if (abs(input.world_tangent.w) > 0.5) {
                float3 T = input.world_tangent.xyz - N * dot(input.world_tangent.xyz, N);
                float tlen2 = dot(T, T);
                if (tlen2 > 1e-8) {
                    T *= rsqrt(tlen2);
                    float3 B = cross(N, T) * input.world_tangent.w;
                    N = normalize(T * nm.x + B * nm.y + N * nm.z);
                } else {
                    N = PerturbNormalScreenSpace(N, input.world_pos, input.uv, nm);
                }
            } else {
                N = PerturbNormalScreenSpace(N, input.world_pos, input.uv, nm);
            }
        }
    }

    if (is_water) {
        N = PerturbTrochoidalWaterNormalHlsl(N, input.world_pos.xy, g_frame.camera_pos.w);
    }

    float ndv = max(dot(N, V), 0.001);
    float4 tex_c = (g_draw.material_params.w > 0.5) ? g_albedo_tex.SampleBias(g_linear_samp, input.uv, taa_mip_bias) : float4(1.0, 1.0, 1.0, 1.0);
    if (allow_discard && g_draw.extra_params.x > 0.0 && (tex_c.a * g_draw.base_color.a) < g_draw.extra_params.x) discard;
    float3 tex_lin = (g_draw.material_params.w > 1.5) ? tex_c.rgb : SRGBToLinear(tex_c.rgb);
    float3 tint_col = clamp(g_draw.base_color.rgb, 0.0, 3.5);
    float3 albedo;
    if (g_draw.material_flags.w < 0.5) {
        albedo = tex_lin * tint_col;
    } else {
        float3 vcol_lin = SRGBToLinear(input.color.rgb);
        if (g_draw.material_flags.w > 1.5 && g_draw.material_params.w > 0.5) {
            float3 tex_srgb_approx = (g_draw.material_params.w > 1.5)
                ? pow(saturate(tex_c.rgb), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2))
                : tex_c.rgb;
            float tlum = dot(tex_srgb_approx, float3(0.2126, 0.7152, 0.0722));
            float mod_f = clamp(1.0 + (tlum - 0.45) * 0.65, 0.68, 1.32);
            float3 chroma = clamp(tex_srgb_approx / max(tlum, 0.08), float3(0.75, 0.75, 0.75), float3(1.25, 1.25, 1.25));
            albedo = vcol_lin * lerp(float3(1.0, 1.0, 1.0), chroma, 0.25) * mod_f * tint_col;
        } else if (g_draw.material_flags.w > 1.5) {
            albedo = pow(vcol_lin, float3(2.0, 2.0, 2.0)) * tint_col;
        } else {
            albedo = vcol_lin * tex_lin * tint_col;
        }
    }
    float alpha = (g_draw.base_color.a > 0.99) ? 1.0 : saturate(tex_c.a * g_draw.base_color.a);

    if (allow_discard && g_draw.material_flags.z > 3.5) {
        float rad = length(input.uv * 2.0 - 1.0);
        float radial_soft = smoothstep(1.0, 0.12, rad);
        float soft = (g_draw.material_params.w > 0.5) ? saturate(tex_c.a * lerp(0.65, 1.0, radial_soft)) : radial_soft;
        float depth_fade = 1.0;
        float fade_cm = g_draw.material_params.z;
        if (fade_cm > 0.5) {
            uint dw = 0, dh = 0;
            g_depth_tex.GetDimensions(dw, dh);
            if (dw > 1u) {
                float2 suv = clamp(input.position.xy / float2((float)dw, (float)dh), float2(0.001, 0.001), float2(0.999, 0.999));
                float scene_d = g_depth_tex.Sample(g_linear_samp, suv);
                if (scene_d < 0.9999) {
                    float3 s_world = ReconstructWorldPos(suv, scene_d);
                    float scene_dist = length(s_world - g_frame.camera_pos.xyz);
                    depth_fade = saturate((scene_dist - dist_cm) / fade_cm);
                }
            }
        }
        float out_alpha = saturate(input.color.a * g_draw.base_color.a * soft * depth_fade);
        if (out_alpha <= 0.01) discard;
        PbrMRTOut po;
        po.hdr_color = float4(albedo * (1.8 + 1.4 * soft), out_alpha);
        po.normal_rough = float4(0.0, 0.0, 0.0, 0.0);
        po.albedo_metal = float4(0.0, 0.0, 0.0, 0.0);
        po.sun_direct = float4(0.0, 0.0, 0.0, 0.0);
        return po;
    }

    if (allow_discard && !is_water && g_draw.extra_params.x <= 0.0 && g_draw.base_color.a < 0.30) {
        if (dot(N, V) < 0.0) discard;
        float g_rough = clamp(g_draw.material_params.x, 0.04, 0.48);
        if (g_draw.material_flags.y > 4.5) {
            float g_mr = g_rough_tex.Sample(g_linear_samp, input.uv).g;
            g_rough = clamp(g_mr * max(g_draw.material_params.x, 0.04), 0.04, 0.48);
        } else if (g_draw.material_flags.y > 3.5) {
            g_rough = clamp(g_rough_tex.Sample(g_linear_samp, input.uv).r, 0.04, 0.48);
        } else if (g_draw.material_flags.y > 2.5) {
            g_rough = clamp(g_rough_tex.Sample(g_linear_samp, input.uv).g, 0.04, 0.48);
        } else if (g_draw.material_flags.y > 1.5) {
            g_rough = clamp(g_rough_tex.Sample(g_linear_samp, input.uv).g, 0.04, 0.48);
        } else if (g_draw.material_flags.y > 0.5) {
            g_rough = clamp(g_rough_tex.Sample(g_linear_samp, input.uv).g, 0.04, 0.48);
        }
        g_rough = clamp(ApplyGeometricSpecularAA(N, g_rough, ((((uint)g_frame.jitter_params.w) & 524288u) != 0u)), 0.04, 0.65);
        float fresnel = FresnelSchlickRoughness(ndv, float3(0.04, 0.04, 0.04), g_rough).x;
        float3 R_g = reflect(-V, N);
        float3 L_g = normalize(g_frame.sun_dir.xyz);
        float sun_el = saturate(L_g.z);
        float3 r_sun = exp(-float3(0.022, 0.115, 0.340) / max(sun_el, 0.22));
        float3 s_trans = g_frame.sun_color.rgb * r_sun;
        float g_sky_i = max(g_frame.sun_color.w, 0.0);
        float g_sky_norm = g_sky_i * (1.0 / 1.8);
        float g_sky_spec_s = 0.16666667;
        float3 warm_sky = lerp(g_frame.sky_color.rgb * 0.35, s_trans * float3(1.10, 0.96, 0.74) * 0.30, 0.45) * g_sky_norm;
        float g_sc_sky_vis = 1.0;
        SampleSurfaceCacheGI(input.world_pos, N, g_sc_sky_vis);
        float g_sky_occ = lerp(1.0, lerp(0.55, 1.0, g_sc_sky_vis), saturate(g_sc_bounds_max.w) * step(0.5, g_sc_bounds_min.w));
        float3 g_env_ground = (s_trans * (0.66 * sun_el) + g_frame.sky_color.rgb * 0.10) * float3(1.14, 0.99, 0.68);
        float3 g_ibl = g_sky_ibl_cubemap.SampleLevel(g_clamp_linear_samp, R_g, clamp(g_rough * 5.0, 0.8, 4.0)).rgb;
        float3 g_env = lerp(g_env_ground * 0.42, min(g_ibl, float3(1.5, 1.5, 1.5)), smoothstep(-0.15, 0.25, R_g.z)) * g_sky_norm;
        float3 glass_refl = g_env * (g_sky_spec_s * g_sky_occ * 0.85);
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
        if ((g_cluster_info.y & 2u) != 0u) {
            RayDesc gray;
            gray.Origin = input.world_pos + N * 2.5;
            gray.Direction = R_g;
            gray.TMin = 2.0;
            gray.TMax = 12000.0;
            RayQuery<RAY_FLAG_NONE> rq;
            rq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0x0D, gray);
            rq.Proceed();
            if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                uint meta_cnt = 0u, meta_stride = 0u;
                g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
                float3 hit_albedo = SampleRtHitAlbedoDX12(
                    rq.CommittedInstanceIndex(), rq.CommittedPrimitiveIndex(),
                    rq.CommittedTriangleBarycentrics(), rq.CommittedRayT(), g_rough, float3(0.45, 0.42, 0.38));
                float3 hit_emissive = float3(0.0, 0.0, 0.0);
                if (meta_cnt > 0u) {
                    uint midx = min(rq.CommittedInstanceIndex(), meta_cnt - 1u);
                    hit_emissive = g_rt_inst_meta[midx].emissive_flags.rgb;
                }
                float3 hp = gray.Origin + gray.Direction * rq.CommittedRayT();
                float hit_sun_vis = 1.0;
                RayDesc hsray;
                hsray.Origin = hp - R_g * 4.0;
                hsray.Direction = L_g;
                hsray.TMin = 4.0;
                hsray.TMax = 8000.0;
                RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> hsq;
                hsq.TraceRayInline(g_rt_tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, hsray);
                hsq.Proceed();
                if (hsq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) hit_sun_vis = 0.0;
                float hit_sc_vis = 1.0;
                float3 hit_sc_irrad = SampleSurfaceCacheGI(hp, -R_g, hit_sc_vis);
                float3 rt_hit_col = hit_albedo * (s_trans * (g_frame.sun_dir.w * (0.22 * hit_sun_vis + 0.035 * sun_el)) + warm_sky * 0.36 + hit_sc_irrad * 0.22) + hit_emissive * 1.15;
                glass_refl = min(rt_hit_col, float3(3.5, 3.5, 3.5)) * (g_sky_spec_s * g_sky_occ * 0.85);
            }
        }
#endif
        float3 H_g = normalize(V + L_g);
        float g_ndl = max(dot(N, L_g), 0.0);
        float g_ndh = max(dot(N, H_g), 0.0);
        float3 glass_spec = s_trans * (g_frame.sun_dir.w * 1.32) * D_GGX(g_ndh, g_rough) * G_Smith(ndv, g_ndl, g_rough) * fresnel / max(4.0 * ndv * g_ndl, 0.001) * g_ndl;
        glass_spec = min(glass_spec, float3(8.0, 8.0, 8.0));
        float eff_alpha = saturate(alpha + fresnel * (1.0 - alpha));
        float3 glass_out = (glass_refl * fresnel + glass_spec + albedo * alpha * 0.14) / max(eff_alpha, 0.01);
        PbrMRTOut go;
        go.hdr_color = float4(glass_out, eff_alpha);
        go.normal_rough = float4(0.0, 0.0, 0.0, 0.0);
        go.albedo_metal = float4(0.0, 0.0, 0.0, 0.0);
        go.sun_direct = float4(0.0, 0.0, 0.0, 0.0);
        return go;
    }

    float wet = saturate(g_draw.material_params.z);
    float base_rough = g_draw.material_params.x;
    float metallic = saturate(g_draw.material_params.y);
    float mat_ao = 1.0;
    if (g_draw.material_flags.y > 4.5) {
        // glTF 2.0 MetallicRoughnessTexture: G=Roughness * RoughnessFactor, B=Metallic * MetallicFactor, R=unused (AO=1.0)
        float2 gm = g_rough_tex.Sample(g_linear_samp, input.uv).gb;
        base_rough = clamp(gm.x * max(base_rough, 0.03), 0.03, 0.98);
        metallic = clamp(gm.y * metallic, 0.0, 0.98);
    } else if (g_draw.material_flags.y > 3.5) {
        float2 rm = g_rough_tex.Sample(g_linear_samp, input.uv).rg;
        base_rough = clamp(rm.r, 0.20, 0.98);
        metallic = clamp(rm.g, 0.0, 0.90);
    } else if (g_draw.material_flags.y > 2.5) {
        float3 orm = g_rough_tex.Sample(g_linear_samp, input.uv).rgb;
        mat_ao = clamp(orm.r, 0.15, 1.0);
        base_rough = clamp(orm.g, 0.20, 0.98);
        metallic = clamp(orm.b, 0.0, 0.90);
    } else if (g_draw.material_flags.y > 1.5) {
        float3 mra = g_rough_tex.Sample(g_linear_samp, input.uv).rgb;
        float met_scale = (g_draw.material_params.y > 0.01) ? g_draw.material_params.y : 0.38;
        metallic = clamp(mra.r * met_scale, 0.0, 0.55);
        base_rough = clamp(max(mra.g, 0.36), 0.36, 0.98);
        mat_ao = clamp(mra.b, 0.15, 1.0);
    } else if (g_draw.material_flags.y > 0.5) {
        base_rough = clamp(g_rough_tex.Sample(g_linear_samp, input.uv).g, 0.16, 0.98);
    }
    float rough = clamp(lerp(base_rough, 0.14, is_water ? 0.92 : wet), 0.03, 0.98);
    if ((((uint)g_frame.jitter_params.w) & 32768u) != 0u) {
        PbrMRTOut dbg;
        dbg.hdr_color = float4(rough, metallic, mat_ao, 1.0);
        dbg.normal_rough = float4(N * 0.5 + 0.5, rough);
        dbg.albedo_metal = float4(sqrt(saturate(albedo)), metallic);
        dbg.sun_direct = float4(0.0, 0.0, 0.0, 0.0);
        return dbg;
    }
    rough = ApplyGeometricSpecularAA(N, rough, ((((uint)g_frame.jitter_params.w) & 524288u) != 0u));
    albedo *= lerp(1.0, mat_ao, 0.55);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    float3 L = normalize(g_frame.sun_dir.xyz);
    float3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float D = D_GGX(ndh, rough);
    float G = G_Smith(ndv, ndl, rough);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    // Kulla-Conty Multi-Scattering GGX energy compensation
    float2 brdf_ms = g_brdf_lut.SampleLevel(g_clamp_linear_samp, float2(clamp(ndv, 0.01, 0.99), clamp(rough, 0.02, 0.99)), 0.0);
    float Ess = clamp(brdf_ms.x + brdf_ms.y, 0.05, 1.0);
    float Ems = max(1.0 - Ess, 0.0);
    float3 Favg = F0 + (1.0 - F0) / 21.0;
    float3 FmsEms = (Ems * Favg) / max(float3(1.0, 1.0, 1.0) - Favg * Ems, float3(0.05, 0.05, 0.05));
    spec *= (1.0 + FmsEms);
    float3 kD = (1.0 - F) * (1.0 - metallic);
    // Energy-conserving Clear-Coat BRDF lobe driven by wet/clearcoat
    float3 coat_spec = float3(0.0, 0.0, 0.0);
    float coat_trans = 1.0;
    if (!is_water && !is_hair && wet > 0.02) {
        float coat_rough = clamp(lerp(0.22, 0.05, wet), 0.04, 0.35);
        float F_coat = (0.04 + 0.96 * pow(1.0 - vdh, 5.0)) * wet;
        float D_coat = D_GGX(ndh, coat_rough);
        float G_coat = G_Smith(ndv, ndl, coat_rough);
        coat_spec = float3(1.0, 1.0, 1.0) * ((D_coat * G_coat * F_coat) / max(4.0 * ndv * ndl, 0.001));
        coat_trans = 1.0 - F_coat;
    }
    float sun_elev = saturate(L.z);
    float3 rayleigh_sun = exp(-float3(0.022, 0.115, 0.340) / max(sun_elev, 0.22));
    float3 sun_trans = g_frame.sun_color.rgb * rayleigh_sun;
    float3 radiance = sun_trans * (g_frame.sun_dir.w * 1.24);
    bool is_foliage_mat = (g_draw.material_flags.z > 2.5 && g_draw.material_flags.z < 3.5);
    const bool defer_rt_sun = ((g_cluster_info.y & 4u) != 0u) && (g_frame.shadow_params.x > 0.5) && (alpha > 0.99) && !is_water && (dist_cm < 17500.0);
    const bool defer_restir_di = ((g_cluster_info.y & 8u) != 0u) && (alpha > 0.99) && !is_water;
    float shadow = 1.0;
    if (!defer_rt_sun && (ndl > 0.0001 || is_foliage_mat || is_hair)) {
        shadow = ((((uint)g_frame.jitter_params.w) & 2048u) != 0u && g_vsm_atlas_params.x > 0.5)
            ? SampleVirtualShadowMap(input.world_pos, N, dist_cm, ndl)
            : SampleCascadeShadowPCF(input.world_pos, N, dist_cm, ndl);
    }
    float3 sun_unshadowed = float3(0.0, 0.0, 0.0);
    float3 direct_col = float3(0.0, 0.0, 0.0);
    if (is_hair) {
        // Marschner + Dual-Scattering Physical Hair/Fur BSDF (keratin IOR=1.55, F0=0.046, R/TT/TRT cuticle lobes)
        float sin_th_l = clamp(dot(T_hair, L), -0.999, 0.999);
        float sin_th_v = clamp(dot(T_hair, V), -0.999, 0.999);
        float cos_th_l = sqrt(max(1.0 - sin_th_l * sin_th_l, 1e-4));
        float th_l = asin(sin_th_l);
        float th_v = asin(sin_th_v);
        float th_h = 0.5 * (th_l + th_v);
        float th_d = 0.5 * (th_l - th_v);
        float cos_th_d = max(cos(th_d), 0.05);
        float3 L_perp = L - T_hair * sin_th_l;
        float3 V_perp = V - T_hair * sin_th_v;
        float cos_phi = clamp(dot(L_perp, V_perp) * rsqrt(max(dot(L_perp, L_perp) * dot(V_perp, V_perp), 1e-6)), -1.0, 1.0);
        float half_cos_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
        const float kAlphaR = 0.061;
        float beta_r = clamp(lerp(0.14, 0.42, rough), 0.10, 0.50);
        float beta_tt = beta_r * 0.55;
        float beta_trt = beta_r * 1.95;
        float M_R   = exp(-((th_h - kAlphaR) * (th_h - kAlphaR)) / (2.0 * beta_r * beta_r));
        float M_TT  = exp(-((th_h + 0.5 * kAlphaR) * (th_h + 0.5 * kAlphaR)) / (2.0 * beta_tt * beta_tt));
        float M_TRT = exp(-((th_h + 1.5 * kAlphaR) * (th_h + 1.5 * kAlphaR)) / (2.0 * beta_trt * beta_trt));
        float F_hair = 0.046 + 0.954 * pow(1.0 - saturate(cos_th_d * half_cos_phi), 5.0);
        float3 A_tt = pow(max(albedo, float3(0.01, 0.01, 0.01)), float3(0.55, 0.55, 0.55));
        float3 lobe_R   = float3(1.0, 1.0, 1.0) * (M_R * F_hair * (0.45 + 0.85 * half_cos_phi) * 1.65);
        float3 lobe_TT  = A_tt * (M_TT * pow(max(0.5 - 0.5 * cos_phi, 0.0), 3.0) * (1.0 - F_hair) * 1.20);
        float3 lobe_TRT = max(albedo, float3(0.01, 0.01, 0.01)) * (M_TRT * (0.35 + 0.65 * pow(max(cos_phi, 0.0), 4.0)) * (1.0 - F_hair) * 0.95);
        float3 hair_diff = albedo * ((cos_th_l * 0.62 + 0.22) / 3.14159265);
        float3 hair_rad = (hair_diff + lobe_R + lobe_TRT + lobe_TT) * radiance;
        if (defer_rt_sun) {
            direct_col = hair_rad * 0.08;
            sun_unshadowed = hair_rad * 0.92;
        } else {
            direct_col = hair_rad * lerp(0.08, 1.0, shadow);
        }
    } else {
        sun_unshadowed = ((kD * albedo / 3.14159265 + spec) * coat_trans + coat_spec) * radiance * ndl;
        if (!defer_rt_sun) direct_col = sun_unshadowed * shadow;
    }
    if (is_foliage_mat) {
        float back_ndl = saturate(dot(-N, L));
        float view_sss = pow(saturate(dot(V, -L + N * 0.35)), 3.0);
        float3 fol_rad = albedo * float3(1.08, 1.04, 0.72) * radiance * (back_ndl * 0.08 + view_sss * 0.14);
        if (defer_rt_sun) sun_unshadowed += fol_rad;
        else direct_col += fol_rad * shadow;
    }

    // 3D Clustered Forward+ Dynamic Point & Spot Lights (skipped when Phase 1 ReSTIR DI resolves opaque local lights)
    if (!defer_restir_di) {
    if ((g_cluster_info.y & 1u) != 0u && g_cluster_info.x > 0u) {
        float2 cl_uv = (input.cur_clip.xy / max(abs(input.cur_clip.w), 1e-4)) * float2(0.5, -0.5) + 0.5;
        uint cx = min((uint)(saturate(cl_uv.x) * 16.0), 15u);
        uint cy = min((uint)(saturate(cl_uv.y) * 9.0), 8u);
        float z_frac = log(clamp(dist_cm, 2.0, 250000.0) / 2.0) / log(250000.0 / 2.0);
        uint cz = min((uint)(saturate(z_frac) * 24.0), 23u);
        uint cid = (cz * 9u + cy) * 16u + cx;
        uint2 span = g_cluster_grid_srv[cid];
        uint lim = min(span.y, 64u);
        uint pt_scnt = min((uint)g_pt_shadow_near_far_cnt.z, 4u);
        for (uint k = 0u; k < lim; ++k) {
            uint li = g_cluster_indices_srv[span.x + k];
            if (li >= g_cluster_info.x) continue;
            GpuClusteredLightDX12 cl = g_clustered_lights_srv[li];
            float3 to_l = cl.pos_radius.xyz - input.world_pos;
            float dist = length(to_l);
            float radius = max(cl.pos_radius.w, 1.0);
            if (dist < radius) {
                float3 pl = to_l / max(dist, 1e-4);
                float p_ndl = max(dot(N, pl), 0.0);
                if (p_ndl > 0.0) {
                    float att = 0.0;
                    if (cl.type_cos_inner.x < 0.5) {
                        float ratio = dist / radius;
                        float r2 = ratio * ratio;
                        float win = saturate(1.0 - r2 * r2);
                        float dist_m = dist * 0.01;
                        att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
                        float pvis = 1.0;
                        for (uint ps = 0u; ps < pt_scnt; ++ps) {
                            float3 dpos = g_pt_shadow_pos_radius[ps].xyz - cl.pos_radius.xyz;
                            if (dot(dpos, dpos) < 1.0) {
                                pvis = SamplePointShadowPCF(ps, input.world_pos, cl.pos_radius.xyz, radius);
                                break;
                            }
                        }
                        float3 p_rad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005 * att);
                        float3 pH = normalize(V + pl);
                        float p_ndh = max(dot(N, pH), 0.0);
                        float p_vdh = max(dot(V, pH), 0.0);
                        float3 pF = F0 + (1.0 - F0) * pow(1.0 - p_vdh, 5.0);
                        float pD = D_GGX(p_ndh, rough);
                        float pG = G_Smith(ndv, p_ndl, rough);
                        float3 pSpec = min((pD * pG * pF) / max(4.0 * ndv * p_ndl, 0.001), float3(1.4, 1.4, 1.4));
                        float3 pKd = (1.0 - pF) * (1.0 - metallic);
                        direct_col += (pKd * albedo / 3.14159265 + pSpec) * p_rad * p_ndl * pvis;
                    } else {
                        float cos_theta = dot(-pl, normalize(cl.dir_cos_outer.xyz));
                        float cos_outer = cl.dir_cos_outer.w;
                        float cos_inner = max(cl.type_cos_inner.y, cos_outer + 0.001);
                        float cone = saturate((cos_theta - cos_outer) / (cos_inner - cos_outer));
                        if (cone > 0.0) {
                            att = saturate(1.0 - (dist / radius));
                            att = att * att * cone * cone;
                            direct_col += (albedo / 3.14159265) * cl.color_inten.rgb * (cl.color_inten.w * 0.0008 * att) * p_ndl;
                        }
                    }
                }
            }
        }
    } else {
        uint pl_cnt = min((uint)g_frame.post_params.w, 16u);
        for (uint i = 0; i < pl_cnt; ++i) {
            float3 to_l = g_frame.point_lights[i].pos_radius.xyz - input.world_pos;
            float dist = length(to_l);
            float radius = max(g_frame.point_lights[i].pos_radius.w, 1.0);
            if (dist < radius) {
                float3 pl = to_l / max(dist, 1e-4);
                float p_ndl = max(dot(N, pl), 0.0);
                if (p_ndl > 0.0) {
                    float ratio = dist / radius;
                    float r2 = ratio * ratio;
                    float win = saturate(1.0 - r2 * r2);
                    float dist_m = dist * 0.01;
                    float att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
                    int pslot = g_pt_shadow_light_to_slot[i >> 2u][i & 3u];
                    float pvis = (pslot >= 0) ? SamplePointShadowPCF((uint)pslot, input.world_pos, g_frame.point_lights[i].pos_radius.xyz, radius) : 1.0;
                    float3 p_rad = g_frame.point_lights[i].color_inten.rgb * (g_frame.point_lights[i].color_inten.w * 0.0005 * att);
                    float3 pH = normalize(V + pl);
                    float p_ndh = max(dot(N, pH), 0.0);
                    float p_vdh = max(dot(V, pH), 0.0);
                    float3 pF = F0 + (1.0 - F0) * pow(1.0 - p_vdh, 5.0);
                    float pD = D_GGX(p_ndh, rough);
                    float pG = G_Smith(ndv, p_ndl, rough);
                    float3 pSpec = min((pD * pG * pF) / max(4.0 * ndv * p_ndl, 0.001), float3(1.4, 1.4, 1.4));
                    float3 pKd = (1.0 - pF) * (1.0 - metallic);
                    direct_col += (pKd * albedo / 3.14159265 + pSpec) * p_rad * p_ndl * pvis;
                }
            }
        }
    }

    uint sl_cnt = min((uint)g_frame.cascade_splits.w, 8u);
    for (uint i = 0; i < sl_cnt; ++i) {
        float3 to_l = g_frame.spot_lights[i].pos_radius.xyz - input.world_pos;
        float dist = length(to_l);
        float radius = max(g_frame.spot_lights[i].pos_radius.w, 1.0);
        if (dist < radius) {
            float3 sl = to_l / max(dist, 1e-4);
            float cos_theta = dot(-sl, normalize(g_frame.spot_lights[i].dir_cos_outer.xyz));
            float cos_outer = g_frame.spot_lights[i].dir_cos_outer.w;
            float cos_inner = max(g_frame.spot_lights[i].cos_inner_pad.x, cos_outer + 0.001);
            float cone = saturate((cos_theta - cos_outer) / (cos_inner - cos_outer));
            if (cone > 0.0) {
                float att = saturate(1.0 - (dist / radius));
                att = att * att * cone * cone;
                float s_ndl = max(dot(N, sl), 0.0);
                direct_col += (albedo / 3.14159265) * g_frame.spot_lights[i].color_inten.rgb
                         * (g_frame.spot_lights[i].color_inten.w * 0.0008 * att) * s_ndl;
            }
        }
    }

    uint rl_cnt = min((uint)g_frame.fog_color.w, 4u);
    for (uint i = 0; i < rl_cnt; ++i) {
        direct_col += EvaluateRectLightLTC(g_frame.rect_lights[i], input.world_pos, N, V, albedo, F0, rough, metallic);
    }
    } // !defer_restir_di

    float sss_str = saturate(g_frame.pp_fade_sss.y);
    if (sss_str > 0.001) {
        float back_lit = pow(saturate(dot(V, -L + N * 0.35)), 3.0);
        direct_col += albedo * g_frame.sun_color.rgb * (back_lit * 0.45) * sss_str;
    }

    if (g_draw.extra_params.z > 0.01) {
        uint em_pk = asuint(g_draw.extra_params.w);
        if ((em_pk >> 24u) == 0x3Fu) {
            float3 em_col = float3((float)((em_pk >> 16u) & 0xFFu),
                                   (float)((em_pk >> 8u) & 0xFFu),
                                   (float)(em_pk & 0xFFu)) * (1.0 / 255.0);
            direct_col += em_col * g_draw.extra_params.z;
        } else {
            direct_col += albedo * g_draw.extra_params.z;
        }
    }

    // Photometric warm daylight hemisphere Sky IBL + sunlit ground/wall bounce + 3D Surface-Cache GI (synced to Metal 3, #145/#147)
    const bool rt_active = ((g_cluster_info.y & 2u) != 0u);
    const bool rt_refl_active = ((g_cluster_info.y & 16u) != 0u) || (rt_active && ((g_cluster_info.y & 32u) == 0u));
    float sky_i = max(g_frame.sun_color.w, 0.0);
    float sky_norm = sky_i * (1.0 / 1.8);
    float sky_diff_scale = (rt_active ? 0.26666667 : 0.27666667) * sky_norm;
    float sky_spec_scale = 0.65866667 * sky_norm;
    float3 R_env = reflect(-V, N);
    float sc_sky_vis = 1.0;
    float3 sc_irrad = SampleSurfaceCacheGI(input.world_pos, N, sc_sky_vis);
    float sky_occ_floor = rt_active ? 0.78 : 0.28;
    float sky_occ = lerp(1.0, lerp(sky_occ_floor, 1.0, sc_sky_vis), saturate(g_sc_bounds_max.w) * step(0.5, g_sc_bounds_min.w));
    float sun_bounce_i = clamp(g_frame.sun_dir.w * 0.15, 0.22, 2.5);
    float hemi = N.z * 0.5 + 0.5;
    float3 sky_atmo_tint = lerp(float3(0.95, 0.97, 1.02), float3(0.86, 0.94, 1.06), sun_elev);
    float3 sky_zenith = lerp(g_frame.sky_color.rgb * sky_atmo_tint, sun_trans, lerp(0.46, 0.30, sun_elev)) * lerp(0.38, 0.85, sun_elev);
    float3 env_ground = (sun_trans * (0.66 * sun_elev) + g_frame.sky_color.rgb * 0.10) * float3(1.14, 0.99, 0.68);
    float3 ground_bounce = (sun_trans * (0.66 * sun_elev * sun_bounce_i) + g_frame.sky_color.rgb * 0.08) * float3(1.16, 0.99, 0.64);
    float3 sky_irrad = lerp(ground_bounce, sky_zenith, hemi);
    float bounce_w = saturate(dot(N, normalize(float3(-L.x, -L.y, 0.30)))) * sun_elev;
    sky_irrad += sun_trans * float3(1.10, 1.00, 0.74) * (bounce_w * (rt_active ? 0.26 : 0.22) * sun_bounce_i);
    float3 ibl_cubemap = min(g_sky_ibl_cubemap.SampleLevel(g_clamp_linear_samp, R_env, rough * 4.0).rgb, float3(1.25, 1.25, 1.25));
    float3 env_ground_neutral = lerp(env_ground * 0.48, sky_irrad * 0.62, 0.55);
    float3 prefiltered_env = lerp(env_ground_neutral, ibl_cubemap, smoothstep(-0.20, 0.25, R_env.z));
    prefiltered_env = lerp(prefiltered_env, sky_irrad * 0.58, rough * rough * 0.45);
    if (g_frame.reflection_probe.w > 0.001) {
        prefiltered_env = lerp(prefiltered_env, g_frame.reflection_probe.rgb * g_frame.pp_fade_color.w, saturate(g_frame.reflection_probe.w));
    }
    float2 brdf = g_brdf_lut.SampleLevel(g_clamp_linear_samp, float2(saturate(ndv), rough), 0.0);
    float3 F_ibl = FresnelSchlickRoughness(ndv, F0, rough);
    float graze_occ = lerp(0.18, 1.0, ndv);
    float f90_s = saturate(50.0 * F0.g) * graze_occ;
    float3 F90_ibl = lerp(float3(f90_s, f90_s, f90_s), F0, metallic);
    float3 kD_ibl = (1.0 - F_ibl) * (1.0 - metallic);
    float3 mb_ao = MultiBounceAO(mat_ao, albedo);
    float spec_rt_fade = rt_refl_active ? smoothstep(0.06, 0.35, rough) : 1.0;
    float3 ambient_col = kD_ibl * albedo * sky_irrad * mb_ao * (sky_diff_scale * sky_occ);
    ambient_col += prefiltered_env * (F0 * brdf.x + F90_ibl * brdf.y) * (sky_spec_scale * sky_occ * lerp(1.0, mat_ao, 0.75) * spec_rt_fade);
    if (g_sc_bounds_min.w > 0.5) {
        float sc_w = rt_active ? 0.13 : 0.18;
        ambient_col += kD_ibl * albedo * sc_irrad * sc_w;
    } else if (g_frame.pp_fade_sss.z > 0.001) {
        float3 sh_irrad = max(g_frame.gi_sh[0].rgb + g_frame.gi_sh[1].rgb * N.x + g_frame.gi_sh[2].rgb * N.y + g_frame.gi_sh[3].rgb * N.z, float3(0, 0, 0));
        ambient_col += kD_ibl * albedo * sh_irrad * mb_ao * (g_frame.pp_fade_sss.z * 0.60);
    }
    float3 color = direct_col + ambient_col;
    // Phase 2: Ray-Traced + Screen-Space Water & Thick Glass Refraction + Physical Beer-Lambert Depth Absorption
    const bool is_refractive_trans = is_water || (allow_discard && !is_hair && !is_foliage_mat && g_draw.base_color.a < 0.99);
    bool precomposited_trans = false;
    if (is_refractive_trans) {
        const float ior = is_water ? 1.333 : 1.5;
        const float F0_diel = is_water ? 0.02 : 0.04;
        float3 T_ray = refract(-V, N, 1.0 / ior);
        bool tir = (dot(T_ray, T_ray) < 1e-4);
        float F_phys = tir ? 1.0 : (F0_diel + (1.0 - F0_diel) * pow(saturate(1.0 - ndv), 5.0));
        float3 refl_col = min(g_sky_ibl_cubemap.SampleLevel(g_clamp_linear_samp, R_env, clamp(rough * 3.5, 0.15, 3.5)).rgb, float3(2.6, 2.6, 2.6)) * sky_norm;

        bool rt_refr_hit = false;
        float depth_m = is_water ? 1.5 : 0.05;
        float3 hit_wp = input.world_pos;
        float3 bg_refr = float3(0.0, 0.0, 0.0);
        uint sw = 0u, sh = 0u;
        g_hdr_tex.GetDimensions(sw, sh);
        bool has_scene_copy = (sw > 1u && sh > 1u);

#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
        if (rt_active && !tir) {
            float3 T_dir = normalize(T_ray);
            RayDesc rray;
            rray.Origin = input.world_pos - N * 0.5 + T_dir * 0.5;
            rray.Direction = T_dir;
            rray.TMin = 0.25;
            rray.TMax = 8000.0;
            RayQuery<RAY_FLAG_NONE> rq;
            rq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0x0D, rray);
            rq.Proceed();
            if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                rt_refr_hit = true;
                depth_m = clamp(rq.CommittedRayT() * 0.01, 0.005, 20.0);
                hit_wp = rray.Origin + T_dir * rq.CommittedRayT();
                float3 hit_albedo = SampleRtHitAlbedoDX12(
                    rq.CommittedInstanceIndex(), rq.CommittedPrimitiveIndex(),
                    rq.CommittedTriangleBarycentrics(), rq.CommittedRayT(), rough, float3(0.75, 0.75, 0.75));
                uint meta_cnt = 0u, meta_stride = 0u;
                g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
                float3 hit_emissive = float3(0.0, 0.0, 0.0);
                if (meta_cnt > 0u) {
                    uint midx = min(rq.CommittedInstanceIndex(), meta_cnt - 1u);
                    hit_emissive = g_rt_inst_meta[midx].emissive_flags.rgb;
                }
                bool used_sc = false;
                if (has_scene_copy) {
                    float4 hc = mul(g_frame.view_proj, float4(hit_wp, 1.0));
                    float2 huv = hc.xy / max(abs(hc.w), 1e-4) * float2(0.5, -0.5) + 0.5;
                    float hndc_z = hc.z / max(abs(hc.w), 1e-4);
                    if (hc.w > 0.1 && huv.x > 0.005 && huv.x < 0.995 && huv.y > 0.005 && huv.y < 0.995) {
                        float sd = g_depth_tex.SampleLevel(g_nearest_samp, huv, 0);
                        if (abs(hndc_z - sd) < 0.015) {
                            // g_hdr_tex already contains the underwater surface's emissive radiance
                            bg_refr = min(g_hdr_tex.SampleLevel(g_clamp_linear_samp, huv, 0).rgb, float3(8.0, 8.0, 8.0));
                            used_sc = true;
                        }
                    }
                }
                if (!used_sc) {
                    float hit_sun_vis = SampleCascadeShadowPCF(hit_wp - T_dir * 8.0 + L * 12.0, -T_dir, length(hit_wp - g_frame.camera_pos.xyz), max(dot(-T_dir, L), 0.15));
                    float ndl_h = clamp(max(dot(-T_dir, L), sun_elev), 0.15, 1.0);
                    bg_refr = min(max(hit_albedo * (sun_trans * (g_frame.sun_dir.w * (1.24 / 3.14159265) * ndl_h * hit_sun_vis)
                                                    + g_frame.sky_color.rgb * (0.28 * sky_norm)) + hit_emissive,
                                      float3(0.0, 0.0, 0.0)), float3(8.0, 8.0, 8.0));
                }
            }
            // Hardware RT sharp water/glass reflection
            RayDesc rf_ray;
            rf_ray.Origin = input.world_pos + N * 3.0;
            rf_ray.Direction = R_env;
            rf_ray.TMin = 2.0;
            rf_ray.TMax = 8000.0;
            RayQuery<RAY_FLAG_NONE> rfq;
            rfq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0x0D, rf_ray);
            rfq.Proceed();
            if (rfq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                float3 ra = SampleRtHitAlbedoDX12(
                    rfq.CommittedInstanceIndex(), rfq.CommittedPrimitiveIndex(),
                    rfq.CommittedTriangleBarycentrics(), rfq.CommittedRayT(), rough, float3(0.65, 0.65, 0.65));
                uint mc2 = 0u, ms2 = 0u;
                g_rt_inst_meta.GetDimensions(mc2, ms2);
                float3 re = float3(0.0, 0.0, 0.0);
                if (mc2 > 0u) re = g_rt_inst_meta[min(rfq.CommittedInstanceIndex(), mc2 - 1u)].emissive_flags.rgb;
                float3 rhp = rf_ray.Origin + R_env * rfq.CommittedRayT();
                float rsv = SampleCascadeShadowPCF(rhp - R_env * 8.0 + L * 12.0, -R_env, length(rhp - g_frame.camera_pos.xyz), max(sun_elev, 0.15));
                refl_col = min(ra * (sun_trans * (g_frame.sun_dir.w * (0.22 * rsv + 0.035 * sun_elev)) + g_frame.sky_color.rgb * (0.36 * sky_norm)) + re * 1.15, float3(3.5, 3.5, 3.5));
            }
        }
#endif
        if (!rt_refr_hit && has_scene_copy) {
            float2 suv = clamp(input.position.xy / float2((float)sw, (float)sh), float2(0.001, 0.001), float2(0.999, 0.999));
            float base_d = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0);
            float est_dist_cm = is_water ? 60.0 : 15.0;
            if (base_d < 0.9998) {
                float3 base_wp = ReconstructWorldPos(suv, base_d);
                est_dist_cm = clamp(length(base_wp - input.world_pos), 1.0, 600.0);
            }
            float3 refr_probe_wp = input.world_pos + (tir ? R_env : T_ray) * min(est_dist_cm, 240.0);
            float4 rc = mul(g_frame.view_proj, float4(refr_probe_wp, 1.0));
            float2 ruv = (rc.w > 1e-3) ? (rc.xy / rc.w * float2(0.5, -0.5) + 0.5)
                                       : (suv + clamp(N.xy * (is_water ? 0.022 : 0.012), float2(-0.03, -0.03), float2(0.03, 0.03)));
            ruv = clamp(suv + clamp(ruv - suv, float2(-0.06, -0.06), float2(0.06, 0.06)), float2(0.001, 0.001), float2(0.999, 0.999));
            float rdepth = g_depth_tex.SampleLevel(g_nearest_samp, ruv, 0);
            if (rdepth < input.position.z) {
                ruv = suv;
                rdepth = base_d;
            }
            bg_refr = g_hdr_tex.SampleLevel(g_clamp_linear_samp, ruv, 0).rgb;
            if (rdepth < 0.9998) {
                hit_wp = ReconstructWorldPos(ruv, rdepth);
                depth_m = clamp(length(hit_wp - input.world_pos) * 0.01, 0.005, 15.0);
            }
        }

        if (rt_refr_hit || has_scene_copy) {
            float r_F = F0_diel + (1.0 - F0_diel) * pow(1.0 - vdh, 5.0);
            float r_rough = is_water ? clamp(rough, 0.04, 0.30) : clamp(rough, 0.04, 0.45);
            float3 surf_sun_spec = min(sun_trans * (g_frame.sun_dir.w * 1.24) * D_GGX(ndh, r_rough) * G_Smith(ndv, ndl, r_rough) * r_F
                                       / max(4.0 * ndv * ndl, 0.001) * ndl, float3(8.0, 8.0, 8.0));
            if (is_water) {
                const float3 sigma_a_water = float3(0.42, 0.14, 0.06);
                float3 transmittance = exp(-sigma_a_water * depth_m);
                float2 p1 = hit_wp.xy * 0.042 + float2(g_frame.camera_pos.w * 0.55, -g_frame.camera_pos.w * 0.41);
                float2 p2 = float2(hit_wp.x * 0.058 - hit_wp.y * 0.036, hit_wp.x * 0.036 + hit_wp.y * 0.058) + float2(-g_frame.camera_pos.w * 0.48, g_frame.camera_pos.w * 0.62);
                float c1 = sin(p1.x + sin(p1.y * 1.3 + g_frame.camera_pos.w * 0.7)) * cos(p1.y + cos(p1.x * 1.1 - g_frame.camera_pos.w * 0.6));
                float c2 = sin(p2.x - cos(p2.y * 1.2 - g_frame.camera_pos.w * 0.8)) * cos(p2.y + sin(p2.x * 1.4 + g_frame.camera_pos.w * 0.5));
                float caustic = pow(saturate(1.0 - abs(c1 + c2) * 0.65), 5.0);
                float caustic_vis = exp(-depth_m * 0.45) * smoothstep(0.03, 0.22, depth_m);
                float3 bg_caustic = bg_refr + g_frame.sun_color.rgb * (caustic * caustic_vis * clamp(g_frame.sun_dir.w * 0.14, 0.0, 0.65));
                float3 deep_scatter = clamp(albedo, float3(0.015, 0.075, 0.11), float3(0.18, 0.34, 0.42)) * sky_irrad * sky_diff_scale;
                float3 refr_lit = bg_caustic * transmittance + deep_scatter * (1.0 - transmittance);
                float crest_sss = pow(saturate(dot(V, -L + N * 0.45)), 4.0) * clamp(g_frame.sun_dir.w * 0.18, 0.0, 1.5);
                float3 sss_col = float3(0.05, 0.42, 0.38) * g_frame.sun_color.rgb * crest_sss;
                color = refl_col * F_phys + (refr_lit + sss_col * 0.45) * (1.0 - F_phys) + surf_sun_spec;
                alpha = 1.0;
                precomposited_trans = true;
            } else {
                float3 sigma_a_glass = max(-log(clamp(albedo, float3(0.04, 0.04, 0.04), float3(0.995, 0.995, 0.995))), float3(0.015, 0.015, 0.015)) * 0.85;
                float3 transmittance = exp(-sigma_a_glass * depth_m);
                float3 glass_phys = refl_col * F_phys + (bg_refr * transmittance) * (1.0 - F_phys) + surf_sun_spec;
                color = lerp(glass_phys, color, smoothstep(0.55, 0.98, alpha));
                alpha = 1.0;
                precomposited_trans = true;
            }
        } else if (is_water) {
            float crest_sss = pow(saturate(dot(V, -L + N * 0.45)), 4.0) * clamp(g_frame.sun_dir.w * 0.18, 0.0, 1.5);
            float3 sss_col = float3(0.05, 0.42, 0.38) * g_frame.sun_color.rgb * crest_sss;
            color = lerp(color + sss_col, refl_col * 0.92, clamp(F_phys * 0.85, 0.02, 0.92));
        }
    }

    float fog_w = 0.0;
    if (((uint)g_frame.jitter_params.w & 16u) != 0u && ((uint)g_frame.jitter_params.w & 128u) == 0u) {
        float dist_m = dist_cm * 0.01;
        float height_falloff = exp(-max(input.world_pos.z, 0.0) * 0.00022);
        float fog_k = (g_frame.fog_params.x > 1e-6) ? (g_frame.fog_params.x * 16.0) : 0.00015;
        float fog = 1.0 - exp(-dist_m * (fog_k + fog_k * 0.5 * height_falloff));
        float mie_phase = pow(max(dot(-V, L), 0.0), 8.0);
        float fog_sky_w = clamp(sky_norm, 0.0, 1.0);
        float fog_sun_w = (g_frame.sun_dir.w > 1e-4) ? 1.0 : 0.0;
        float3 base_fog = (dot(g_frame.fog_color.rgb, g_frame.fog_color.rgb) > 1e-4)
            ? (g_frame.fog_color.rgb * fog_sky_w) : (g_frame.sky_color.rgb * (0.85 * fog_sky_w));
        float3 fog_col = lerp(base_fog, g_frame.sun_color.rgb * (0.95 * fog_sun_w), mie_phase * 0.30);
        fog_w = clamp(fog, 0.0, 0.26);
        color = lerp(color, fog_col, fog_w);
        uint aw = 0u, ah = 0u, ad = 0u;
        g_sky_aerial_lut.GetDimensions(aw, ah, ad);
        if (ad > 1u && (fog_sun_w > 0.0 || fog_sky_w > 0.0)) {
            float2 screen_uv = saturate((input.cur_clip.xy / max(abs(input.cur_clip.w), 1e-4)) * float2(0.5, -0.5) + 0.5);
            float z_slice = sqrt(saturate((dist_m * 0.001) / kAtmoAerialMaxDistKmDX));
            float4 aerial = g_sky_aerial_lut.SampleLevel(g_clamp_linear_samp, float3(screen_uv, z_slice), 0.0);
            float aerial_w = smoothstep(120.0, 450.0, dist_m);
            color = color * lerp(1.0, clamp(aerial.a, 0.05, 1.0), aerial_w) + max(aerial.rgb, float3(0.0, 0.0, 0.0)) * aerial_w;
        }
    }

    float amb_luma = dot(ambient_col, float3(0.2126, 0.7152, 0.0722));
    float tot_luma = dot(direct_col + ambient_col, float3(0.2126, 0.7152, 0.0722));
    float amb_ratio = saturate(amb_luma / max(tot_luma, 1e-4));
    PbrMRTOut o;
    const bool defer_any = !precomposited_trans && (defer_rt_sun || defer_restir_di);
    // Store un-fogged amb_luma and un-fogged sun_unshadowed (syncs Metal 3): rt_direct_resolve_cs applies (1 - fog_w) ONCE!
    o.hdr_color = float4(color, precomposited_trans ? 1.0 : (defer_any ? (2.0 + max(amb_luma, 0.0)) : ((alpha > 0.99) ? amb_ratio : alpha)));
    o.normal_rough = float4(N * 0.5 + 0.5, rough);
    o.albedo_metal = float4(sqrt(saturate(albedo)), metallic);
    o.sun_direct = float4((!precomposited_trans && defer_rt_sun) ? max(sun_unshadowed, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0), 0.0);
    return o;
}

PbrMRTOut pbr_mrt_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) {
    return EvaluatePbrMrtImpl(input, is_front, true);
}

// Zero-discard Early-Z opaque PBR pixel shader for non-masked opaque geometry on DX12!
[earlydepthstencil]
PbrMRTOut pbr_mrt_opaque_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) {
    return EvaluatePbrMrtImpl(input, is_front, false);
}

float4 pbr_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) : SV_Target {
    PbrMRTOut mrt = pbr_mrt_ps(input, is_front);
    uint flags = (uint)g_frame.jitter_params.w;
    float ae_boost = ((flags & 32u) != 0u) ? 0.52 : 0.0;
    float exp_mul = exp2(clamp(g_frame.sky_color.w, -2.0, 2.5) * 0.75 + ae_boost);
    float3 lit = mrt.hdr_color.rgb * exp_mul;
    float3 col = ACESFilm(lit) * g_frame.scene_tint.rgb;
    float vig_strength = clamp(g_frame.post_params.x, 0.0, 0.65);
    if (vig_strength > 1e-3) {
        float2 ndc = input.cur_clip.xy / max(abs(input.cur_clip.w), 1e-4);
        col *= clamp(1.0 - dot(ndc, ndc) * vig_strength * 0.28, 0.45, 1.0);
    }
    return float4(LinearToSRGB(col), mrt.hdr_color.a);
}

// ============================================================================
// AAA Post-Processing Passes: Deferred Decals, GTAO, VioGI, Bloom, VioTAA
// ============================================================================
float4 decal_ps(SkyVSOut input) : SV_Target {
    float d = g_depth_tex.Sample(g_nearest_samp, input.uv);
    if (d >= 0.9999) discard;
    float3 wp = ReconstructWorldPos(input.uv, d);
    float3 lp = mul(g_decal.inv_model, float4(wp, 1.0)).xyz;
    if (abs(lp.x) > 1.0 || abs(lp.y) > 1.0 || abs(lp.z) > 1.0) discard;
    float2 duv = lp.xy * 0.5 + 0.5;
    float4 tc = (g_decal.params.z > 0.5) ? g_albedo_tex.Sample(g_linear_samp, duv) : float4(1.0, 1.0, 1.0, 1.0);
    float edge_fade = saturate(1.0 - abs(lp.z) * 0.35);
    float alpha = saturate(tc.a * g_decal.color_tint.a * edge_fade);
    if (alpha < 0.01) discard;
    float3 tc_lin = (g_decal.params.z > 1.5) ? tc.rgb : SRGBToLinear(tc.rgb);
    float3 col = ACESFilm(tc_lin * g_decal.color_tint.rgb * exp2(clamp(g_frame.sky_color.w, -2.0, 2.0) * 0.65));
    return float4(LinearToSRGB(col), alpha);
}

float gtao_ps(SkyVSOut input) : SV_Target {
    float d = g_depth_tex.Sample(g_nearest_samp, input.uv);
    float4 nr = g_normal_rough.Sample(g_nearest_samp, input.uv);
    if (d >= 0.9998 || nr.a <= 0.001) return 1.0;
    // Precompute screen-UV linear basis of inv_view_proj (replaces full 4x4 matrix multiplies with FMA, Metal 3 parity #145)
    float4 c0 = mul(g_frame.inv_view_proj, float4(1.0, 0.0, 0.0, 0.0));
    float4 c1 = mul(g_frame.inv_view_proj, float4(0.0, 1.0, 0.0, 0.0));
    float4 ivp_z = mul(g_frame.inv_view_proj, float4(0.0, 0.0, 1.0, 0.0));
    float4 c3 = mul(g_frame.inv_view_proj, float4(0.0, 0.0, 0.0, 1.0));
    float4 ivp_x = c0 * 2.0;
    float4 ivp_y = c1 * (-2.0);
    float4 ivp_b = c3 - c0 + c1;

    float4 p4 = ivp_b + ivp_x * input.uv.x + ivp_y * input.uv.y + ivp_z * d;
    float3 P = p4.xyz / max(abs(p4.w), 1e-5);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float dist = length(g_frame.camera_pos.xyz - P);
    uint dw = 1u, dh = 1u;
    g_depth_tex.GetDimensions(dw, dh);
    float2 texel = 1.0 / max(float2((float)dw, (float)dh), float2(1.0, 1.0));
    float radius_px = clamp(420.0 / max(dist * 0.01, 2.0), 3.0, 18.0);

    float ang0 = frac(52.9829189 * frac(dot(floor(input.position.xy), float2(0.06711056, 0.00583715)))) * 6.2831853;
    float2 dir2 = float2(cos(ang0), sin(ang0));
    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float2 step_uv = dir2 * (radius_px * 0.5) * texel;
        [unroll]
        for (int s = 1; s <= 2; ++s) {
            float2 suv = clamp(input.uv + step_uv * (float)s, float2(0.001, 0.001), float2(0.999, 0.999));
            float sd = g_depth_tex.Sample(g_nearest_samp, suv);
            if (sd >= 0.9998) continue;
            float4 sp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
            float3 diff = sp4.xyz / max(abs(sp4.w), 1e-5) - P;
            float dlen2 = dot(diff, diff);
            if (dlen2 > 4.0 && dlen2 < 48400.0) {
                float inv_d = rsqrt(dlen2);
                occ += saturate(dot(N, diff * inv_d) - 0.14) * saturate(1.0 - (dlen2 * inv_d) * (1.0 / 220.0));
            }
        }
        dir2 = float2(-dir2.y, dir2.x);
    }
    return clamp(1.0 - occ * (1.45 / 8.0), 0.42, 1.0);
}

float gtao_blur_ps(SkyVSOut input) : SV_Target {
    uint gw = 1u, gh = 1u;
    g_gtao_tex.GetDimensions(gw, gh);
    float2 texel = 1.0 / max(float2((float)gw, (float)gh), float2(1.0, 1.0));
    float center_ao = g_gtao_tex.Sample(g_clamp_linear_samp, input.uv);
    float center_d = g_depth_tex.Sample(g_nearest_samp, input.uv);
    if (center_d >= 0.9998) return 1.0;
    static const float2 offs[4] = {
        float2(-1.5, 0.0), float2(1.5, 0.0),
        float2(0.0, -1.5), float2(0.0, 1.5)
    };
    float sum = center_ao * 2.0;
    float wsum = 2.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float2 suv = clamp(input.uv + offs[i] * texel, float2(0.001, 0.001), float2(0.999, 0.999));
        float sd = g_depth_tex.Sample(g_nearest_samp, suv);
        float w = exp(-abs(sd - center_d) * 350.0);
        sum += g_gtao_tex.Sample(g_clamp_linear_samp, suv) * w;
        wsum += w;
    }
    return sum / max(wsum, 1e-4);
}

static float3 TraceSharpSpecularReflection(float3 P, float3 N, float3 R, float rough) {
    float3 L = normalize(g_frame.sun_dir.xyz);
    float sun_elev = saturate(L.z);
    float3 rayleigh_sun = exp(-float3(0.022, 0.115, 0.340) / max(sun_elev, 0.22));
    float3 sun_trans = g_frame.sun_color.rgb * rayleigh_sun;
    float sky_i = max(g_frame.sun_color.w, 0.0);
    float sky_norm = sky_i * (1.0 / 1.8);
    float sky_s = sky_i * 0.38;
    float3 sky_atmo = g_frame.sky_color.rgb * lerp(float3(0.95, 0.97, 1.02), float3(0.86, 0.94, 1.06), sun_elev);
    float3 env_ground = (sun_trans * (0.66 * sun_elev) + g_frame.sky_color.rgb * 0.10) * float3(1.14, 0.99, 0.68);
    float3 ibl_sky = min(g_sky_ibl_cubemap.SampleLevel(g_clamp_linear_samp, R, clamp(rough * 5.0, 0.0, 4.0)).rgb, float3(2.4, 2.4, 2.4));
    float3 env_refl = lerp(env_ground * 0.45, ibl_sky, smoothstep(-0.18, 0.22, R.z)) * sky_norm;
    float3 refl_rgb = env_refl;
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
    RayDesc rray;
    rray.Origin = P + N * 4.0;
    rray.Direction = R;
    rray.TMin = 3.0;
    rray.TMax = 8000.0;
    RayQuery<RAY_FLAG_NONE> rq;
    rq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0x0D, rray);
    rq.Proceed();
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint meta_cnt = 0u, meta_stride = 0u;
        g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
        float3 hit_albedo = SampleRtHitAlbedoDX12(
            rq.CommittedInstanceIndex(), rq.CommittedPrimitiveIndex(),
            rq.CommittedTriangleBarycentrics(), rq.CommittedRayT(), rough, float3(0.75, 0.75, 0.75));
        float3 hit_emissive = float3(0.0, 0.0, 0.0);
        if (meta_cnt > 0u) {
            uint midx = min(rq.CommittedInstanceIndex(), meta_cnt - 1u);
            hit_emissive = g_rt_inst_meta[midx].emissive_flags.rgb;
        }
        float3 hp = rray.Origin + rray.Direction * rq.CommittedRayT();
        float4 hclip = mul(g_frame.view_proj, float4(hp, 1.0));
        float2 huv = (hclip.xy / max(abs(hclip.w), 1e-4)) * float2(0.5, -0.5) + 0.5;
        float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4);
        bool used_screen = false;
        if (hclip.w > 0.1 && huv.x > 0.01 && huv.x < 0.99 && huv.y > 0.01 && huv.y < 0.99) {
            float scene_d = g_depth_tex.SampleLevel(g_nearest_samp, huv, 0);
            if (abs(hit_ndc_z - scene_d) < 0.012) {
                refl_rgb = min(g_hdr_tex.SampleLevel(g_clamp_linear_samp, huv, 0).rgb + hit_emissive * 0.85, float3(4.0, 4.0, 4.0));
                used_screen = true;
            }
        }
        if (!used_screen) {
            float hit_sun_vis = 1.0;
            RayDesc hsray;
            hsray.Origin = hp - R * 4.0 + L * 4.0;
            hsray.Direction = L;
            hsray.TMin = 4.0;
            hsray.TMax = 8000.0;
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> hsq;
            hsq.TraceRayInline(g_rt_tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, hsray);
            hsq.Proceed();
            if (hsq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) hit_sun_vis = 0.0;
            float3 hit_lit = hit_albedo * (sun_trans * (g_frame.sun_dir.w * (0.22 * hit_sun_vis + 0.035 * sun_elev))
                                           + sky_atmo * (sky_s * ((hit_sun_vis > 0.5) ? 0.95 : 1.25))) + hit_emissive * 1.15;
            refl_rgb = min(hit_lit, float3(3.5, 3.5, 3.5));
        }
    }
#endif
    return refl_rgb;
}

float4 viogi_composite_ps(SkyVSOut input) : SV_Target {
    float4 hdr = g_hdr_tex.Sample(g_linear_samp, input.uv);
    float4 nr = g_normal_rough.Sample(g_linear_samp, input.uv);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, input.uv, 0.0);
    if (d >= 0.9998 || nr.a <= 0.001) return hdr;
    float4 am = g_albedo_metal_tex.SampleLevel(g_nearest_samp, input.uv, 0);
    float3 surf_albedo = am.rgb * am.rgb;
    float surf_metal = am.a;
    float3 surf_diff = surf_albedo * (1.0 - surf_metal);
    uint flags = (uint)g_frame.jitter_params.w;
    // Precompute screen-UV linear basis of inv_view_proj (replaces up to 13 full 4x4 mat4 multiplies per 1080p pixel!)
    float4 c0 = mul(g_frame.inv_view_proj, float4(1.0, 0.0, 0.0, 0.0));
    float4 c1 = mul(g_frame.inv_view_proj, float4(0.0, 1.0, 0.0, 0.0));
    float4 ivp_z = mul(g_frame.inv_view_proj, float4(0.0, 0.0, 1.0, 0.0));
    float4 c3 = mul(g_frame.inv_view_proj, float4(0.0, 0.0, 0.0, 1.0));
    float4 ivp_x = c0 * 2.0;
    float4 ivp_y = c1 * (-2.0);
    float4 ivp_b = c3 - c0 + c1;

    float4 p4 = ivp_b + ivp_x * input.uv.x + ivp_y * input.uv.y + ivp_z * d;
    float3 P = p4.xyz / max(abs(p4.w), 1e-5);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float3 to_cam = g_frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float3 V = to_cam / max(cam_d, 1e-4);
    float ndv = max(dot(N, V), 0.001);
    float rough = clamp(nr.a, 0.02, 0.98);
    float3 diel_fresnel = FresnelSchlickRoughness(ndv, float3(0.04, 0.04, 0.04), rough);
    bool is_conductor = (surf_metal > 0.5);

    float amb_ratio = saturate(hdr.a);
    float3 direct_part = hdr.rgb * (1.0 - amb_ratio);
    float3 amb_part = hdr.rgb * amb_ratio;
    float ao = ((flags & 1u) != 0u) ? g_gtao_tex.Sample(g_linear_samp, input.uv) : 1.0;
    float4 ra = (g_post_ext.z > 0.01) ? g_rt_refl_ao_tex.SampleLevel(g_clamp_linear_samp, input.uv, 0) : float4(0.0, 0.0, 0.0, 1.0);
    float rt_ao_c = saturate(ra.a);
    float sky_occ_rt = lerp(0.42, 1.0, rt_ao_c);
    float direct_cav = smoothstep(0.0, 0.45, rt_ao_c);
    // 8-Step Screen-Space Contact Micro-Shadows (skipped when Phase 1 HW RT Soft Sun Shadows handle exact contact shadows)
    float contact_mul = 1.0;
    if ((flags & 4096u) != 0u && (flags & 65536u) == 0u && g_frame.shadow_params.x > 0.5 && dot(direct_part, float3(1.0, 1.0, 1.0)) > 1e-3) {
        float3 L_sun = normalize(g_frame.sun_dir.xyz);
        if (dot(N, L_sun) > 0.05 && cam_d < 3200.0) {
            float contact_occ = 0.0;
            [unroll]
            for (int cs_i = 0; cs_i < 8; ++cs_i) {
                float t_cm = ((float)cs_i + 0.5) * 1.8;
                float3 sp = P + N * 1.0 + L_sun * t_cm;
                float4 sc = mul(g_frame.view_proj, float4(sp, 1.0));
                if (sc.w <= 1e-3) break;
                float3 sndc = sc.xyz / sc.w;
                float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
                if (suv.x < 0.005 || suv.x > 0.995 || suv.y < 0.005 || suv.y > 0.995) break;
                float sd = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0.0);
                if (sd >= 0.9998) continue;
                float4 sp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                float3 scene_p = sp4.xyz / max(abs(sp4.w), 1e-5);
                float delta_cm = length(sp - g_frame.camera_pos.xyz) - length(scene_p - g_frame.camera_pos.xyz);
                if (delta_cm > 0.6 && delta_cm < 12.0) {
                    contact_occ = max(contact_occ, 1.0 - ((float)cs_i / 8.0));
                }
            }
            float dist_fade = 1.0 - smoothstep(1800.0, 3200.0, cam_d);
            contact_mul = lerp(1.0, 0.58, contact_occ * dist_fade);
        }
    }
    float3 col = direct_part * lerp(0.90, 1.0, direct_cav) * contact_mul + amb_part * sky_occ_rt * lerp(1.0, ao, 0.68);
    // World-space GPU 3D Global SDF cone-marched DFAO (exact Metal 3 parity, #145)
    if ((flags & 2u) != 0u && g_sdf_bmin.w > 0.5) {
        float dfao = 1.0;
        static const float kDfaoSteps[4] = { 28.0, 64.0, 115.0, 180.0 };
        [unroll]
        for (int s = 0; s < 4; ++s) {
            float t = kDfaoSteps[s];
            float sd = SampleGlobalSdfHlsl(P + N * t);
            float occ = clamp(sd / max(t * 0.55, 1.0), 0.25, 1.0);
            dfao = min(dfao, occ);
        }
        col *= lerp(1.0, dfao, 0.05);
    }
    float3 surf_diff_recv = surf_diff * (1.0 - diel_fresnel);
    if ((flags & 2u) != 0u) {
        float3 bounce = float3(0.0, 0.0, 0.0);
        float bw = 0.0;
        float rot = frac(52.9829189 * frac(dot(floor(input.position.xy), float2(0.06711056, 0.00583715)))) * 6.2831853;
        if (g_post_ext.z > 0.5) {
            // Near-field 4-tap contact bounce only when DXR multi-bounce GI drives global indirect light
            float2 bdir = float2(cos(rot), sin(rot));
            [unroll]
            for (int k = 0; k < 4; ++k) {
                float2 suv = clamp(input.uv + bdir * 0.018, float2(0.002, 0.002), float2(0.998, 0.998));
                bdir = float2(-bdir.y, bdir.x);
                float sd = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0.0);
                if (sd >= 0.9998) continue;
                float4 bp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                float3 diff = bp4.xyz / max(abs(bp4.w), 1e-5) - P;
                float dlen2 = dot(diff, diff);
                if (dlen2 < 1.0 || dlen2 > 360000.0) continue;
                float inv_dl = rsqrt(dlen2);
                float dlen = dlen2 * inv_dl;
                float facing = clamp(dot(N, diff * inv_dl) * 0.65 + 0.35, 0.05, 1.0);
                float w = facing * (0.35 + 0.65 * saturate(1.0 - dlen * (1.0 / 600.0)));
                float3 s_rad = max(g_hdr_tex.SampleLevel(g_clamp_linear_samp, suv, 0.0).rgb, float3(0.0, 0.0, 0.0));
                float s_lum = dot(s_rad, float3(0.2126, 0.7152, 0.0722));
                s_rad *= min(s_lum, 0.85) / max(s_lum, 1e-4);
                bounce += s_rad * w;
                bw += w;
            }
            if (bw > 0.01) col += (bounce / bw) * surf_diff_recv * 0.055;
        } else {
            const float ring_radii[3] = {0.012, 0.032, 0.070};
            const float ring_weights[3] = {1.0, 0.72, 0.45};
            [unroll]
            for (int r = 0; r < 3; ++r) {
                float r_ang = rot + (float)r * 0.5235988;
                float2 bdir = float2(cos(r_ang), sin(r_ang));
                [unroll]
                for (int k = 0; k < 4; ++k) {
                    float2 suv = clamp(input.uv + bdir * ring_radii[r], float2(0.002, 0.002), float2(0.998, 0.998));
                    bdir = float2(-bdir.y, bdir.x);
                    float sd = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0.0);
                    if (sd >= 0.9998) continue;
                    float4 bp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                    float3 diff = bp4.xyz / max(abs(bp4.w), 1e-5) - P;
                    float dlen2 = dot(diff, diff);
                    if (dlen2 < 1.0 || dlen2 > 1960000.0) continue;
                    float inv_dl = rsqrt(dlen2);
                    float dlen = dlen2 * inv_dl;
                    float facing = clamp(dot(N, diff * inv_dl) * 0.65 + 0.35, 0.05, 1.0);
                    float w = ring_weights[r] * facing * (0.35 + 0.65 * saturate(1.0 - dlen * (1.0 / 1400.0)));
                    float3 s_rad = max(g_hdr_tex.SampleLevel(g_clamp_linear_samp, suv, 0.0).rgb, float3(0.0, 0.0, 0.0));
                    float s_lum = dot(s_rad, float3(0.2126, 0.7152, 0.0722));
                    s_rad *= min(s_lum, 0.85) / max(s_lum, 1e-4);
                    bounce += s_rad * w;
                    bw += w;
                }
            }
            if (bw > 0.01) col += (bounce / bw) * surf_diff_recv * 0.14;
        }
    }
    if (g_post_ext.z > 0.01) {
        if (((flags & 512u) != 0u) || ((flags & 1048576u) != 0u)) {
            float3 rt_rad = max(g_rt_gi_tex.SampleLevel(g_clamp_linear_samp, input.uv, 0).rgb, float3(0.0, 0.0, 0.0));
            // Metal 3 parity (#145 + #152): energy-conserving linear diffuse GI + achromatic rough-dielectric bounce specular
            if (is_conductor) {
                float cond_rough_w = smoothstep(0.06, 0.35, rough) * 0.17 * lerp(0.55, 1.0, ao) * lerp(0.65, 1.0, rt_ao_c);
                col += rt_rad * surf_albedo * (cond_rough_w * g_post_ext.z);
            } else {
                float cavity_vis = smoothstep(0.0, 0.48, rt_ao_c);
                float occ_local = saturate(1.0 - sky_occ_rt);
                float rough_handoff = smoothstep(0.06, 0.35, rough);
                float matte_atten = clamp(1.0 - 0.55 * rough, 0.35, 1.0);
                float bounce_gain = 0.23 * lerp(0.62, 1.0, ao) * lerp(0.42, 1.0, cavity_vis);
                col += rt_rad * surf_diff * ((1.0 - diel_fresnel) * bounce_gain * g_post_ext.z);
                float rough_spec_w = rough_handoff * matte_atten * lerp(0.24, 1.0, ndv)
                                   * lerp(0.26, 1.0, cavity_vis) * (0.15 + 2.15 * occ_local) * lerp(0.58, 1.0, ao);
                col += rt_rad * diel_fresnel * (rough_spec_w * g_post_ext.z);
            }
        }
        float gloss_w = 1.0 - smoothstep(0.06, 0.35, rough);
        if (gloss_w > 0.001) {
            float3 spec_recv = is_conductor ? FresnelSchlickRoughness(ndv, surf_albedo, rough) : diel_fresnel;
            float3 spec_refl = (rough < 0.06)
                ? TraceSharpSpecularReflection(P, N, reflect(-V, N), rough)
                : max(ra.rgb, float3(0.0, 0.0, 0.0));
            const float rt_spec_scale = 0.65866667;
            col += spec_refl * spec_recv * (gloss_w * rt_spec_scale * g_post_ext.z * lerp(0.75, 1.0, sky_occ_rt));
        }
    }
    if (g_post_ext.w > 0.01) {
        float3 sp_rad = max(g_sa_gi_in_tex.SampleLevel(g_clamp_linear_samp, input.uv, 0).rgb, float3(0.0, 0.0, 0.0));
        col += sp_rad * surf_diff * (0.30 * g_post_ext.w);
    }
    if ((flags & 128u) != 0u) {
        float dist_m = clamp(cam_d * 0.01, 0.5, 200.0);
        float z_frac = log(dist_m / 0.5) / log(200.0 / 0.5);
        float4 fvol = g_froxel_accum_srv.SampleLevel(g_clamp_linear_samp, float3(input.uv, saturate(z_frac)), 0.0);
        col = col * lerp(1.0, saturate(fvol.a), 0.62) + fvol.rgb * 0.62;
    }
    return float4(col, hdr.a);
}

float4 bloom_threshold_ps(SkyVSOut input) : SV_Target {
    uint flags = (uint)g_frame.jitter_params.w;
    float auto_exp = ((flags & 32u) != 0u) ? clamp(g_ae_state_srv[0].x, 0.40, 3.58) : 1.0;
    float exp_mul = exp2(clamp(g_frame.sky_color.w, -2.0, 2.5) * 0.65) * auto_exp;
    float3 c = g_hdr_tex.Sample(g_linear_samp, input.uv).rgb * exp_mul;
    float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
    float contrib = max(luma - 1.15, 0.0);
    return float4(c * (contrib / max(luma, 1e-4)), 1.0);
}

static float KarisWeight(float3 c) {
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + l);
}

float4 bloom_down_ps(SkyVSOut input) : SV_Target {
    float2 ts = (g_post_ext.x > 1e-6) ? g_post_ext.xy : float2(0.00208, 0.00370);
    float2 uv = input.uv;
    // 13-tap CoD / Jimenez Karis-weighted circular downsample (eliminates + artifacts & fireflies)
    float3 a = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-2.0, -2.0), 0).rgb;
    float3 b = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 0.0, -2.0), 0).rgb;
    float3 c = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 2.0, -2.0), 0).rgb;
    float3 d = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-2.0,  0.0), 0).rgb;
    float3 e = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv, 0).rgb;
    float3 f = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 2.0,  0.0), 0).rgb;
    float3 g = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-2.0,  2.0), 0).rgb;
    float3 h = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 0.0,  2.0), 0).rgb;
    float3 i = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 2.0,  2.0), 0).rgb;
    float3 j = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-1.0, -1.0), 0).rgb;
    float3 k = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 1.0, -1.0), 0).rgb;
    float3 l = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-1.0,  1.0), 0).rgb;
    float3 m = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 1.0,  1.0), 0).rgb;

    float3 g0 = (j + k + l + m) * 0.25;
    float3 g1 = (a + b + d + e) * 0.25;
    float3 g2 = (b + c + e + f) * 0.25;
    float3 g3 = (d + e + g + h) * 0.25;
    float3 g4 = (e + f + h + i) * 0.25;

    float w0 = KarisWeight(g0) * 0.5;
    float w1 = KarisWeight(g1) * 0.125;
    float w2 = KarisWeight(g2) * 0.125;
    float w3 = KarisWeight(g3) * 0.125;
    float w4 = KarisWeight(g4) * 0.125;
    float3 out_c = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5);
    return float4(max(out_c, float3(0.0, 0.0, 0.0)), 1.0);
}

float4 bloom_up_ps(SkyVSOut input) : SV_Target {
    float2 ts = ((g_post_ext.x > 1e-6) ? g_post_ext.xy : float2(0.00417, 0.00741)) * 1.25;
    float2 uv = input.uv;
    // 9-tap circular tent filter (1,2,1; 2,4,2; 1,2,1) / 16
    float3 sum = g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv, 0).rgb * 4.0;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-1.0,  0.0), 0).rgb * 2.0;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 1.0,  0.0), 0).rgb * 2.0;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 0.0, -1.0), 0).rgb * 2.0;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 0.0,  1.0), 0).rgb * 2.0;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-1.0, -1.0), 0).rgb;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 1.0, -1.0), 0).rgb;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2(-1.0,  1.0), 0).rgb;
    sum += g_bloom_tex.SampleLevel(g_clamp_linear_samp, uv + ts * float2( 1.0,  1.0), 0).rgb;
    return float4(sum * (1.0 / 16.0), 0.55);
}

struct TaaTonemapOut {
    float4 display_srgb : SV_Target0;
    float4 taa_history  : SV_Target1;
};

// 5-Tap Catmull-Rom Bicubic TAA History Filter (eliminates bilinear generational blur during camera motion)
static float3 SampleTextureCatmullRom(Texture2D<float4> tex, SamplerState samp, float2 uv, float2 tex_size) {
    float2 inv_size = 1.0 / max(tex_size, float2(1.0, 1.0));
    float2 pos = uv * tex_size;
    float2 tc1 = floor(pos - 0.5) + 0.5;
    float2 f = pos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 off12 = w2 / max(w12, float2(1e-4, 1e-4));

    float2 tc0 = clamp((tc1 - 1.0) * inv_size, float2(0.0005, 0.0005), float2(0.9995, 0.9995));
    float2 tc3 = clamp((tc1 + 2.0) * inv_size, float2(0.0005, 0.0005), float2(0.9995, 0.9995));
    float2 tc12 = clamp((tc1 + off12) * inv_size, float2(0.0005, 0.0005), float2(0.9995, 0.9995));

    float3 s0 = tex.SampleLevel(samp, float2(tc12.x, tc0.y), 0).rgb * (w12.x * w0.y);
    float3 s1 = tex.SampleLevel(samp, float2(tc0.x,  tc12.y), 0).rgb * (w0.x  * w12.y);
    float3 s2 = tex.SampleLevel(samp, float2(tc12.x, tc12.y), 0).rgb * (w12.x * w12.y);
    float3 s3 = tex.SampleLevel(samp, float2(tc3.x,  tc12.y), 0).rgb * (w3.x  * w12.y);
    float3 s4 = tex.SampleLevel(samp, float2(tc12.x, tc3.y), 0).rgb * (w12.x * w3.y);
    float wnorm = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max((s0 + s1 + s2 + s3 + s4) / max(wnorm, 1e-4), float3(0.0, 0.0, 0.0));
}

static float3 ClipToYCoCgAABB(float3 aabb_min, float3 aabb_max, float3 center, float3 q) {
    float3 dir = q - center;
    float3 extents = max(0.5 * (aabb_max - aabb_min), float3(1e-5, 1e-5, 1e-5));
    float3 t = abs(dir) / extents;
    float max_t = max(t.x, max(t.y, t.z));
    return (max_t > 1.0) ? (center + dir / max_t) : q;
}

static float3 KarisToneMap(float3 c) {
    float luma = dot(max(c, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
    return max(c, float3(0.0, 0.0, 0.0)) / (1.0 + luma);
}

static float3 KarisInvToneMap(float3 c) {
    float luma = dot(max(c, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
    return max(c, float3(0.0, 0.0, 0.0)) / max(1.0 - luma, 1e-4);
}

TaaTonemapOut taa_tonemap_mrt_ps(SkyVSOut input) {
    float3 cur = g_hdr_tex.Sample(g_linear_samp, input.uv).rgb;
    float d = g_depth_tex.Sample(g_nearest_samp, input.uv);
    float3 resolved = cur;
    uint flags = (uint)g_frame.jitter_params.w;
    float taa_blend = ((flags & 8u) != 0u && ((flags & 262144u) == 0u)) ? clamp(g_frame.jitter_params.z, 0.0, 0.90) : 0.0;
    if (taa_blend > 0.01) {
        uint hw = 0u, hh = 0u;
        g_hdr_tex.GetDimensions(hw, hh);
        float2 tex_size = max(float2((float)hw, (float)hh), float2(1.0, 1.0));
        float2 step_uv = 1.0 / tex_size;
        // Phase 2 TSR-Class VioTAA: 3x3 closest-depth velocity dilation + depth-edge detection
        float d_min = d;
        float d_max = d;
        float2 best_uv = input.uv;
        float d_l = d, d_r = d, d_u = d, d_dn = d;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 nuv = clamp(input.uv + float2(dx, dy) * step_uv, float2(0.001, 0.001), float2(0.999, 0.999));
                float nd = g_depth_tex.SampleLevel(g_nearest_samp, nuv, 0);
                if (nd < d_min) { d_min = nd; best_uv = nuv; }
                d_max = max(d_max, nd);
                if (dx == -1 && dy == 0) d_l = nd;
                if (dx ==  1 && dy == 0) d_r = nd;
                if (dx ==  0 && dy == -1) d_u = nd;
                if (dx ==  0 && dy ==  1) d_dn = nd;
            }
        }
        float d_lap = abs(d_l + d_r - 2.0 * d) + abs(d_u + d_dn - 2.0 * d);
        float depth_edge = smoothstep(0.0008, 0.0055, d_lap);
        float2 prev_uv = input.uv;
        float reproj_d = d;
        if (d_min < 0.9998) {
            float3 wp = ReconstructWorldPos(best_uv, d_min);
            float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp);
            float inv_w = 1.0 / max(abs(prev_clip.w), 1e-4);
            float2 prev_best_uv = prev_clip.xy * inv_w * float2(0.5, -0.5) + 0.5;
            prev_uv = input.uv + (prev_best_uv - best_uv);
            if (d < 0.9998) {
                float4 c_prev = ProjectWorldPosPrevCameraRelative(ReconstructWorldPos(input.uv, d));
                reproj_d = c_prev.z / max(abs(c_prev.w), 1e-4);
            } else {
                reproj_d = prev_clip.z * inv_w;
            }
        }
        if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
            float4 hist_raw = g_hist_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
            float d_slope = max(abs(d_r - d_l), abs(d_dn - d_u));
            float disocc_hi = max(0.0022, d_slope * 1.75);
            float disocc_lo = disocc_hi * 0.30;
            float depth_diff = abs(hist_raw.a - reproj_d);
            if (abs(hist_raw.a - reproj_d) <= 0.0020 || depth_diff <= disocc_hi) {
                float disocc_weight = 1.0 - smoothstep(disocc_lo, disocc_hi, depth_diff);
                float3 cur_tm = KarisToneMap(cur);
                float3 cur_ycc = RgbToYCoCg(cur_tm);
                float3 m1 = float3(0, 0, 0), m2 = float3(0, 0, 0);
                float w_sum = 0.0;
                float3 cross_sum = float3(0, 0, 0);
                float3 min_tm = cur_tm;
                float3 max_tm = cur_tm;
                [unroll]
                for (int dy = -1; dy <= 1; ++dy) {
                    [unroll]
                    for (int dx = -1; dx <= 1; ++dx) {
                        float3 rgb = (dx == 0 && dy == 0)
                            ? cur
                            : g_hdr_tex.SampleLevel(g_clamp_linear_samp, saturate(input.uv + float2(dx, dy) * step_uv), 0).rgb;
                        float3 tm = KarisToneMap(rgb);
                        min_tm = min(min_tm, tm);
                        max_tm = max(max_tm, tm);
                        if ((abs(dx) + abs(dy)) == 1) cross_sum += tm;
                        float luma = dot(max(rgb, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
                        float w = 1.0 / (1.0 + max(luma - 1.0, 0.0) * 0.65);
                        float3 s = RgbToYCoCg(tm);
                        m1 += s * w; m2 += (s * s) * w; w_sum += w;
                    }
                }
                float inv_wsum = 1.0 / max(w_sum, 1e-4);
                float3 mu = m1 * inv_wsum;
                float3 sigma = sqrt(max(m2 * inv_wsum - mu * mu, float3(0, 0, 0)));
                float mv_px = length((input.uv - prev_uv) * tex_size);
                float motion_f = smoothstep(0.15, 2.5, mv_px);
                float aabb_gamma = lerp(1.40, 0.80, motion_f * max(depth_edge, 0.35));
                float3 hist_rgb = SampleTextureCatmullRom(g_hist_tex, g_clamp_linear_samp, prev_uv, tex_size);
                float3 hist_ycc = RgbToYCoCg(KarisToneMap(hist_rgb));
                float3 clipped_tm = max(YCoCgToRgb(ClipToYCoCgAABB(mu - sigma * aabb_gamma, mu + sigma * aabb_gamma, mu, hist_ycc)), float3(0, 0, 0));
                float cas_amt = lerp(0.14, 0.06, depth_edge);
                float3 cur_sharp_tm = clamp(cur_tm + (cur_tm - cross_sum * 0.25) * cas_amt, min_tm, max_tm);
                float vel_clamp = clamp(1.0 - mv_px * 0.045, 0.14, 1.0);
                float hist_luma_diff = abs(hist_ycc.x - cur_ycc.x);
                float reactive = clamp(depth_edge * motion_f * 0.55 + smoothstep(0.18, 0.55, hist_luma_diff) * smoothstep(0.5, 3.0, mv_px) * 0.40, 0.0, 0.80);
                float eff_blend = taa_blend * disocc_weight * vel_clamp * (1.0 - reactive);
                resolved = KarisInvToneMap(lerp(cur_sharp_tm, clipped_tm, eff_blend));
            }
        }
    }
    float auto_exp = ((flags & 32u) != 0u) ? clamp(g_ae_state_srv[0].x, 0.40, 3.58) : 1.0;
    float exp_mul = exp2(clamp(g_frame.sky_color.w, -2.0, 2.5) * 0.65) * auto_exp;
    float3 lit = resolved * exp_mul;
    float bloom_amt = clamp(g_frame.post_params.y, 0.0, 1.5);
    if (((flags & 4u) != 0u) && bloom_amt > 1e-3) {
        lit += g_bloom_tex.Sample(g_linear_samp, input.uv).rgb * (bloom_amt * 0.16);
    }
    float3 col = ACESFilm(lit) * g_frame.scene_tint.rgb;
    float sat = (g_frame.pp_grade.y > 0.001) ? g_frame.pp_grade.y : 1.0;
    float contrast = (g_frame.pp_grade.z > 0.001) ? g_frame.pp_grade.z : 1.0;
    if (abs(sat - 1.0) > 1e-3) {
        float luma = dot(col, float3(0.2126, 0.7152, 0.0722));
        col = lerp(float3(luma, luma, luma), col, sat);
    }
    if (abs(contrast - 1.0) > 1e-3) {
        col = saturate((col - 0.5) * contrast + 0.5);
    }
    float vig_strength = clamp(g_frame.post_params.x, 0.0, 0.65);
    if (vig_strength > 1e-3) {
        col *= clamp(1.0 - dot(input.ndc, input.ndc) * vig_strength * 0.28, 0.45, 1.0);
    }
    if (g_frame.pp_fade_sss.x > 0.001) {
        col = lerp(col, g_frame.pp_fade_color.rgb, saturate(g_frame.pp_fade_sss.x));
    }
    TaaTonemapOut o;
    o.display_srgb = float4(LinearToSRGB(col), 1.0);
    o.taa_history = float4(resolved, d);
    return o;
}

// ============================================================================
// 2D HUD & VioUI Canvas Pass (Smooth SDF Vector Typography)
// ============================================================================
struct HudVSIn {
    float2 pos     : POSITION;
    float2 uv      : TEXCOORD0;
    float4 color   : COLOR0;
    uint   is_text : TEXCOORD1;
};

struct HudVSOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
    nointerpolation uint is_text : TEXCOORD1;
};

HudVSOut hud_vs(HudVSIn input) {
    HudVSOut o;
    o.position = float4(input.pos, 0.0, 1.0);
    o.uv = input.uv;
    o.color = input.color;
    o.is_text = input.is_text;
    return o;
}

float4 hud_ps(HudVSOut input) : SV_Target {
    if (input.is_text == 3u) {
        return g_hud_img_tex.Sample(g_linear_samp, input.uv) * input.color;
    }
    if (input.is_text != 0u) {
        float sdf = g_font_tex.Sample(g_linear_samp, input.uv);
        float w = clamp(fwidth(sdf) * 0.75, 0.025, 0.12);
        float a = smoothstep(0.50 - w, 0.50 + w, sdf);
        if (input.is_text == 2u) {
            float outline = smoothstep(0.36 - w, 0.36 + w, sdf);
            float3 rgb = lerp(float3(0.02, 0.02, 0.03), input.color.rgb, a);
            return float4(rgb, input.color.a * max(a, outline * 0.75));
        }
        return float4(input.color.rgb, input.color.a * a);
    }
    return input.color;
}

// ============================================================================
// Compute Shaders: Auto-Exposure Histogram, Hi-Z Depth Pyramid, 3D SDF GI, Meshlets
// ============================================================================
RWStructuredBuffer<uint>   g_ae_hist_uav     : register(u1);
RWStructuredBuffer<float4> g_ae_state_uav    : register(u2);
RWTexture2D<float>         g_hiz_dst_uav     : register(u3);
RWStructuredBuffer<float4> g_gi_probes_uav   : register(u4);
RWStructuredBuffer<uint>   g_meshlet_vis_uav : register(u5);

Texture2D<float>           g_hiz_src_tex     : register(t13);

struct GpuMeshlet {
    uint   vertex_offset;
    uint   vertex_count;
    uint   triangle_offset;
    uint   triangle_count;
    float3 bound_center;
    float  bound_radius;
    float3 cone_axis;
    float  cone_cutoff;
    float  lod_error;
    float  parent_error;
    uint   lod_mat_packed;
    uint   group_id;
};

StructuredBuffer<GpuMeshlet> g_meshlets_srv     : register(t14);
StructuredBuffer<GpuVertex>  g_meshlet_vbuf_srv : register(t15);
StructuredBuffer<uint>       g_meshlet_vidx_srv : register(t16);
ByteAddressBuffer            g_meshlet_tidx_srv : register(t17);

cbuffer MeshletCullCB : register(b5) {
    float4 g_m_frustum[6];
    float4 g_m_lod;    // x=screen_err_px, y=proj_scale, z=viewport_h, w=max_scale
    uint4  g_m_counts; // x=meshlet_count, y=hiz_enabled, z=hiz_mip_count, w=0
};

groupshared uint s_ae_local_hist[64];

[numthreads(16, 16, 1)]
void auto_exposure_histogram_cs(uint3 gid : SV_DispatchThreadID, uint tid : SV_GroupIndex) {
    if (tid < 64u) s_ae_local_hist[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint w, h;
    g_hdr_tex.GetDimensions(w, h);
    uint2 px = gid.xy * 2u;
    if (px.x < w && px.y < h) {
        float3 c = max(g_hdr_tex.Load(int3(px, 0)).rgb, float3(0, 0, 0));
        float4 nr = g_normal_rough.Load(int3(px, 0));
        float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
        float log2_l = clamp(log2(max(luma, 1e-4)), -6.0, 6.0);
        uint bin = min(63u, (uint)floor((log2_l + 6.0) * (63.0 / 12.0)));
        uint weight = (nr.a > 0.001) ? 4u : 1u;
        InterlockedAdd(s_ae_local_hist[bin], weight);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < 64u && s_ae_local_hist[tid] > 0u) {
        InterlockedAdd(g_ae_hist_uav[tid], s_ae_local_hist[tid]);
    }
}

[numthreads(64, 1, 1)]
void auto_exposure_adapt_cs(uint tid : SV_GroupIndex) {
    if (tid < 64u) {
        uint prev = 0u;
        InterlockedExchange(g_ae_hist_uav[tid], 0u, prev);
        s_ae_local_hist[tid] = prev;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < 64u; ++i) total += s_ae_local_hist[i];
        float prev_exp = g_ae_state_uav[0].x;
        if (!(prev_exp > 0.1 && prev_exp < 10.0)) prev_exp = 1.0;
        if (total > 0u) {
            uint lo_cut = (uint)((float)total * 0.20);
            uint hi_cut = (uint)((float)total * 0.88);
            uint accum = 0u;
            float w_sum = 0.0, l_sum = 0.0;
            for (uint i = 0u; i < 64u; ++i) {
                uint c = s_ae_local_hist[i];
                uint s0 = max(accum, lo_cut);
                uint s1 = min(accum + c, hi_cut);
                if (s1 > s0) {
                    float cnt = (float)(s1 - s0);
                    l_sum += (-6.0 + ((float)i + 0.5) * (12.0 / 64.0)) * cnt;
                    w_sum += cnt;
                }
                accum += c;
            }
            float avg_luma = exp2((w_sum > 0.0) ? (l_sum / w_sum) : -1.5);
            // Stevens psychophysical partial eye adaptation (0.72 exponent, synced across Metal 3 / DX12 / Vulkan 1.3)
            float target_exp = clamp(pow(0.233 / max(avg_luma, 0.031), 0.72), 0.45, 3.20);
            bool snap = ((((uint)g_frame.jitter_params.w) & 262144u) != 0u) || (g_ae_state_uav[0].w < 0.5);
            float dt = (g_frame.gi_sh[0].w > 1e-4) ? clamp(g_frame.gi_sh[0].w, 1.0 / 240.0, 0.25) : (1.0 / 60.0);
            float alpha = snap ? 1.0 : (1.0 - exp(-dt * 25.846974));
            float adapted = lerp(prev_exp, target_exp, alpha);
            g_ae_state_uav[0] = float4(adapted, avg_luma, target_exp, (float)total);
        }
    }
}

[numthreads(16, 16, 1)]
void hiz_build_mip0_cs(uint3 gid : SV_DispatchThreadID) {
    uint w, h;
    g_hiz_dst_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    g_hiz_dst_uav[gid.xy] = g_depth_tex.Load(int3(gid.xy, 0));
}

[numthreads(16, 16, 1)]
void hiz_downsample_cs(uint3 gid : SV_DispatchThreadID) {
    uint dw, dh, sw, sh;
    g_hiz_dst_uav.GetDimensions(dw, dh);
    g_hiz_src_tex.GetDimensions(sw, sh);
    if (gid.x >= dw || gid.y >= dh) return;
    uint2 p00 = uint2(min(gid.x * 2u, sw - 1u),      min(gid.y * 2u, sh - 1u));
    uint2 p10 = uint2(min(gid.x * 2u + 1u, sw - 1u), min(gid.y * 2u, sh - 1u));
    uint2 p01 = uint2(min(gid.x * 2u, sw - 1u),      min(gid.y * 2u + 1u, sh - 1u));
    uint2 p11 = uint2(min(gid.x * 2u + 1u, sw - 1u), min(gid.y * 2u + 1u, sh - 1u));
    float d0 = g_hiz_src_tex.Load(int3(p00, 0));
    float d1 = g_hiz_src_tex.Load(int3(p10, 0));
    float d2 = g_hiz_src_tex.Load(int3(p01, 0));
    float d3 = g_hiz_src_tex.Load(int3(p11, 0));
    float max_d = max(max(d0, d1), max(d2, d3));
    bool odd_x = ((sw & 1u) != 0u) && (gid.x + 1u == dw) && (sw > 1u);
    bool odd_y = ((sh & 1u) != 0u) && (gid.y + 1u == dh) && (sh > 1u);
    uint x2 = min(gid.x * 2u + 2u, sw - 1u);
    uint y2 = min(gid.y * 2u + 2u, sh - 1u);
    if (odd_x) {
        max_d = max(max_d, max(g_hiz_src_tex.Load(int3(x2, p00.y, 0)), g_hiz_src_tex.Load(int3(x2, p01.y, 0))));
    }
    if (odd_y) {
        max_d = max(max_d, max(g_hiz_src_tex.Load(int3(p00.x, y2, 0)), g_hiz_src_tex.Load(int3(p10.x, y2, 0))));
    }
    if (odd_x && odd_y) {
        max_d = max(max_d, g_hiz_src_tex.Load(int3(x2, y2, 0)));
    }
    g_hiz_dst_uav[gid.xy] = max_d;
}

[numthreads(64, 1, 1)]
void sdf_gi_probe_trace_cs(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    if (idx >= g_sdf_dims.w) return;
    uint nx = max(g_sdf_dims.x, 1u), ny = max(g_sdf_dims.y, 1u), nz = max(g_sdf_dims.z, 1u);
    uint iz = idx / (nx * ny);
    uint rem = idx - iz * (nx * ny);
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    float3 frac_pos = float3((nx > 1u) ? (float)ix / (float)(nx - 1u) : 0.5,
                             (ny > 1u) ? (float)iy / (float)(ny - 1u) : 0.5,
                             (nz > 1u) ? (float)iz / (float)(nz - 1u) : 0.5);
    float3 P = lerp(g_sdf_probe_bmin.xyz, g_sdf_probe_bmax.xyz, frac_pos);
    float3 ext = max(g_sdf_bmax.xyz - g_sdf_bmin.xyz, float3(1.0, 1.0, 1.0));
    if (g_sdf_bmin.w > 0.5) {
        float d0 = SampleGlobalSdfHlsl(P);
        if (d0 < 24.0) {
            const float eps = 16.0;
            float d1 = SampleGlobalSdfHlsl(P + float3( eps, -eps, -eps));
            float d2 = SampleGlobalSdfHlsl(P + float3(-eps, -eps,  eps));
            float d3 = SampleGlobalSdfHlsl(P + float3(-eps,  eps, -eps));
            float d4 = SampleGlobalSdfHlsl(P + float3( eps,  eps,  eps));
            float3 g = float3(d1 - d2 - d3 + d4, -d1 - d2 + d3 + d4, -d1 + d2 - d3 + d4);
            float glen = length(g);
            if (glen > 1e-4) P += (g / glen) * clamp(24.0 - d0, 0.0, 220.0);
        }
    }
    // Exact Metal 3 sdf_gi_probe_trace_kernel parity (#145): Rayleigh sun transmittance, 24-step SDF march,
    // 4-tap tetrahedron SDF normal shading, 0.55x sky dome scaling, and full-sphere sky_hits / 24.0 sky visibility!
    float3 L_sun = normalize(g_frame.sun_dir.xyz);
    float sun_el_gi = saturate(L_sun.z);
    float3 sun_trans_gi = g_frame.sun_color.rgb * exp(-float3(0.022, 0.115, 0.340) / max(sun_el_gi, 0.22));
    float sky_i_gi = max(g_frame.sun_color.w, 0.0);
    float sky_norm_gi = sky_i_gi * (1.0 / 1.8);
    float3 sun_rad = sun_trans_gi * clamp(g_frame.sun_dir.w * 0.30, 0.0, 2.5);
    float3 sky_rad = g_frame.sky_color.rgb * (sky_i_gi * 0.38);
    float3 bounce_albedo = float3(0.36, 0.37, 0.38);
    uint pl_cnt = min((uint)g_frame.post_params.w, 16u);
    float3 sh0 = 0, shx = 0, shy = 0, shz = 0;
    float sky_hits = 0.0;
    for (uint r = 0u; r < 24u; ++r) {
        float z = 1.0 - 2.0 * ((float)r + 0.5) / 24.0;
        float rad = sqrt(max(1.0 - z * z, 0.0));
        float phi = 2.39996323 * (float)r;
        float3 dir = float3(cos(phi) * rad, sin(phi) * rad, z);
        float t = 18.0;
        bool hit = false;
        float3 hit_p = P;
        if (g_sdf_bmin.w > 0.5) {
            for (int st = 0; st < 24; ++st) {
                hit_p = P + dir * t;
                float3 uvw = (hit_p - g_sdf_bmin.xyz) / ext;
                if (any(uvw < 0.0) || any(uvw > 1.0)) break;
                float d = g_global_sdf_tex.SampleLevel(g_clamp_linear_samp, clamp(uvw, float3(0.001, 0.001, 0.001), float3(0.999, 0.999, 0.999)), 0.0);
                if (d < 14.0) { hit = true; break; }
                t += max(d * 0.85, 12.0);
                if (t > 1800.0) break;
            }
        }
        float3 L_in = float3(0.0, 0.0, 0.0);
        if (hit) {
            const float eps = 12.0;
            float d1 = SampleGlobalSdfHlsl(hit_p + float3( eps, -eps, -eps));
            float d2 = SampleGlobalSdfHlsl(hit_p + float3(-eps, -eps,  eps));
            float d3 = SampleGlobalSdfHlsl(hit_p + float3(-eps,  eps, -eps));
            float d4 = SampleGlobalSdfHlsl(hit_p + float3( eps,  eps,  eps));
            float3 n = normalize(float3(d1 - d2 - d3 + d4, -d1 - d2 + d3 + d4, -d1 + d2 - d3 + d4) + float3(0.0, 0.0, 1e-4));
            float ndl = max(dot(n, L_sun), 0.0);
            float hemi = n.z * 0.5 + 0.5;
            L_in = bounce_albedo * (sun_rad * ndl + sky_rad * (0.25 + 0.35 * hemi));
            for (uint li = 0u; li < pl_cnt; ++li) {
                float3 lp = g_frame.point_lights[li].pos_radius.xyz;
                float lrad = max(g_frame.point_lights[li].pos_radius.w, 1.0);
                float3 ld = lp - hit_p;
                float ldist = length(ld);
                if (ldist < lrad && ldist > 1.0) {
                    float ratio = ldist / lrad;
                    float r2 = ratio * ratio;
                    float win = saturate(1.0 - r2 * r2);
                    float dist_m = ldist * 0.01;
                    float att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
                    float lndl = max(dot(n, ld / ldist), 0.0);
                    float3 pl_b = bounce_albedo * g_frame.point_lights[li].color_inten.rgb *
                                  ((g_frame.point_lights[li].color_inten.w * 0.0005) * att * lndl);
                    L_in += min(pl_b, float3(2.5, 2.5, 2.5));
                }
            }
        } else {
            sky_hits += 1.0;
            L_in = EvaluatePhysicalSkyRadiance(dir, false) * (0.55 * sky_norm_gi);
        }
        const float w = 1.0 / 24.0;
        sh0 += L_in * w;
        shx += L_in * (dir.x * w * 1.5);
        shy += L_in * (dir.y * w * 1.5);
        shz += L_in * (dir.z * w * 1.5);
    }
    float sky_vis = sky_hits * (1.0 / 24.0);
    uint3 tc = uint3(ix, iy, iz);
    g_probe_sh0_uav[tc] = float4(sh0, sky_vis);
    g_probe_sh1_uav[tc] = float4(shx, 0.0);
    g_probe_sh2_uav[tc] = float4(shy, 0.0);
    g_probe_sh3_uav[tc] = float4(shz, 0.0);
    if (g_sdf_bmax.w > 0.5) {
        g_gi_probes_uav[idx * 4u + 0u] = float4(sh0, sky_vis);
        g_gi_probes_uav[idx * 4u + 1u] = float4(shx, 0.0);
        g_gi_probes_uav[idx * 4u + 2u] = float4(shy, 0.0);
        g_gi_probes_uav[idx * 4u + 3u] = float4(shz, 0.0);
    }
}

[numthreads(64, 1, 1)]
void meshlet_cull_cs(uint3 gid : SV_DispatchThreadID) {
    uint mid = gid.x;
    if (mid >= g_m_counts.x) return;
    GpuMeshlet m = g_meshlets_srv[mid];
    float3 wc = mul(g_draw.model, float4(m.bound_center, 1.0)).xyz;
    float wr = m.bound_radius * g_m_lod.w;
    bool vis = true;
    [unroll]
    for (int p = 0; p < 6; ++p) {
        if (dot(g_m_frustum[p].xyz, wc) + g_m_frustum[p].w < -wr) vis = false;
    }
    if (vis) {
        float dist = max(length(wc - g_frame.camera_pos.xyz) - wr, 1.0);
        float err_px = (m.lod_error * g_m_lod.w * g_m_lod.y) / dist;
        float parent_px = (m.parent_error >= 1e20) ? 1e30 : ((m.parent_error * g_m_lod.w * g_m_lod.y) / dist);
        if (!(err_px <= g_m_lod.x && parent_px > g_m_lod.x)) vis = false;
    }
    g_meshlet_vis_uav[mid] = vis ? 1u : 0u;
}

// ============================================================================
// DirectX 12 SM 6.5 Hardware Mesh Shaders (Amplification + Mesh Stages)
// ============================================================================
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
struct VioAmpPayload {
    uint visible_meshlet_ids[32];
    uint visible_count;
};

groupshared VioAmpPayload s_amp_payload;
groupshared uint s_amp_count;

[shader("amplification")]
[numthreads(32, 1, 1)]
void meshlet_as(uint gid : SV_GroupID, uint tid : SV_GroupIndex) {
    if (tid == 0u) s_amp_count = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint mid = gid * 32u + tid;
    if (mid < g_m_counts.x) {
        GpuMeshlet m = g_meshlets_srv[mid];
        float3 wc = mul(g_draw.model, float4(m.bound_center, 1.0)).xyz;
        float wr = m.bound_radius * g_m_lod.w;
        bool vis = true;
        [unroll]
        for (int p = 0; p < 6; ++p) {
            if (dot(g_m_frustum[p].xyz, wc) + g_m_frustum[p].w < -wr) vis = false;
        }
        if (vis) {
            // Apply watertight screen-space error LOD cut (matching meshlet_cull_cs, Issue #144)
            float dist = max(length(wc - g_frame.camera_pos.xyz) - wr, 1.0);
            float err_px = (m.lod_error * g_m_lod.w * g_m_lod.y) / dist;
            float parent_px = (m.parent_error >= 1e20) ? 1e30 : ((m.parent_error * g_m_lod.w * g_m_lod.y) / dist);
            if (!(err_px <= g_m_lod.x && parent_px > g_m_lod.x)) vis = false;
        }
        if (vis) {
            uint slot = 0u;
            InterlockedAdd(s_amp_count, 1u, slot);
            if (slot < 32u) s_amp_payload.visible_meshlet_ids[slot] = mid;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint cnt = min(s_amp_count, 32u);
    s_amp_payload.visible_count = cnt;
    DispatchMesh(cnt, 1, 1, s_amp_payload);
}

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void meshlet_ms(uint mg_id : SV_GroupID, uint tid : SV_GroupIndex,
                in payload VioAmpPayload pl,
                out vertices PbrVSOut verts[64],
                out indices uint3 tris[128]) {
    GpuMeshlet m = g_meshlets_srv[pl.visible_meshlet_ids[mg_id]];
    uint vcnt = min(m.vertex_count, 64u);
    uint tcnt = min(m.triangle_count, 128u);
    SetMeshOutputCounts(vcnt, tcnt);
    if (tid < vcnt) {
        GpuVertex v = g_meshlet_vbuf_srv[g_meshlet_vidx_srv[m.vertex_offset + tid]];
        float4 wp = mul(g_draw.model, float4(v.pos, 1.0));
        float4 clip = ProjectModelVertexCurrCameraRelative(g_draw.model, v.pos);
        float3 ln = normalize(UnpackNormalSNorm16(v.normal_packed));
        float4 lt = UnpackTangentFromNormal(ln, v.normal_packed.y >> 16u);
        PbrVSOut o;
        o.position = clip;
        o.position.xy += g_frame.jitter_params.xy * clip.w;
        o.world_pos = wp.xyz;
        o.world_normal = normalize(TransformNormalCofactor(g_draw.model, ln));
        o.world_tangent = (abs(lt.w) > 0.5) ? float4(normalize(TransformNormalCofactor(g_draw.model, lt.xyz)), lt.w) : float4(0.0, 0.0, 0.0, 0.0);
        o.uv = float2(v.u, v.v);
        o.color = float4((v.color_rgba8 & 255u) / 255.0, ((v.color_rgba8 >> 8) & 255u) / 255.0,
                         ((v.color_rgba8 >> 16) & 255u) / 255.0, ((v.color_rgba8 >> 24) & 255u) / 255.0);
        o.cur_clip = clip;
        o.prev_clip = ProjectModelVertexPrevCameraRelative(g_draw.model, v.pos);
        verts[tid] = o;
    }
    for (uint t = tid; t < tcnt; t += 64u) {
        uint bo = m.triangle_offset + t * 3u;
        uint w0 = g_meshlet_tidx_srv.Load(bo & ~3u);
        uint w1 = g_meshlet_tidx_srv.Load((bo + 4u) & ~3u);
        uint i0 = ((bo & 3u) < 4u) ? ((w0 >> ((bo & 3u) * 8u)) & 255u) : 0u;
        uint b1 = bo + 1u;
        uint i1 = ((b1 & ~3u) == (bo & ~3u)) ? ((w0 >> ((b1 & 3u) * 8u)) & 255u) : ((w1 >> ((b1 & 3u) * 8u)) & 255u);
        uint b2 = bo + 2u;
        uint i2 = ((b2 & ~3u) == (bo & ~3u)) ? ((w0 >> ((b2 & 3u) * 8u)) & 255u) : ((w1 >> ((b2 & 3u) * 8u)) & 255u);
        tris[t] = uint3(i0, i1, i2);
    }
}
#endif

// ============================================================================
// DirectX 12 SM 6.x Parity Compute Stages:
//   3D Clustered Light Culling, 3D Froxel Volumetric Fog, Inline RayQuery RT
// ============================================================================
RWStructuredBuffer<uint2>               g_cluster_grid_uav     : register(u6);
RWStructuredBuffer<uint>                g_cluster_indices_uav  : register(u7);
RWTexture3D<float4>                     g_froxel_scatter_uav   : register(u8);
Texture3D<float4>                       g_froxel_scatter_srv   : register(t19);
RWTexture3D<float4>                     g_froxel_accum_uav     : register(u9);
RWTexture2D<float4>                     g_rt_out_uav           : register(u10);

[numthreads(4, 4, 4)]
void clustered_light_cull_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 16u || gid.y >= 9u || gid.z >= 24u) return;
    uint cid = (gid.z * 9u + gid.y) * 16u + gid.x;
    uint base_off = cid * 64u;
    uint found = 0u;
    float z0 = 2.0 * pow(250000.0 / 2.0, (float)gid.z / 24.0);
    float z1 = 2.0 * pow(250000.0 / 2.0, (float)(gid.z + 1u) / 24.0);
    float2 uv_c = (float2(gid.xy) + 0.5) / float2(16.0, 9.0);
    float3 far_w = ReconstructWorldPos(uv_c, 0.999);
    float3 rdir = normalize(far_w - g_frame.camera_pos.xyz);
    float3 c_center = g_frame.camera_pos.xyz + rdir * (0.5 * (z0 + z1));
    float c_rad = max(0.5 * (z1 - z0) * 1.45, 250.0);
    uint total_lights = min(g_m_counts.y, 1024u);
    for (uint i = 0u; i < total_lights && found < 64u; ++i) {
        float4 pr = g_clustered_lights_srv[i].pos_radius;
        if (length(pr.xyz - c_center) <= pr.w + c_rad) {
            g_cluster_indices_uav[base_off + found] = i;
            found++;
        }
    }
    g_cluster_grid_uav[cid] = uint2(base_off, found);
}

[numthreads(8, 8, 4)]
void volumetric_fog_inject_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 128u || gid.y >= 72u || gid.z >= 48u) return;
    float2 uv = (float2(gid.xy) + 0.5) / float2(128.0, 72.0);
    float z_frac = ((float)gid.z + 0.5) / 48.0;
    float dist_m = 0.5 * pow(200.0 / 0.5, z_frac);
    float3 far_w = ReconstructWorldPos(uv, 0.999);
    float3 ray_d = normalize(far_w - g_frame.camera_pos.xyz);
    float3 wp = g_frame.camera_pos.xyz + ray_d * (dist_m * 100.0);
    float base_dens = (g_frame.fog_params.x > 1e-5) ? (g_frame.fog_params.x * 5.0) : 0.0009;
    float start_m = max(g_frame.fog_params.w * 0.01, 0.0);
    float near_fade = smoothstep(max(start_m, 1.5), max(start_m + 4.5, 6.0), dist_m);
    float sigma_t = base_dens * exp(-max(wp.z, 0.0) * max(g_frame.fog_params.y, 0.0005)) * near_fade;
    float3 L = normalize(g_frame.sun_dir.xyz);
    float sun_elev = saturate(L.z);
    float3 sun_trans = g_frame.sun_color.rgb * exp(-float3(0.022, 0.115, 0.340) / max(sun_elev, 0.22));
    float cos_t = dot(ray_d, L);
    float g = 0.65;
    float phase = clamp((1.0 - g * g) / max(4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * cos_t, 0.05), 1.5), 1e-3), 0.0, 2.5);
    // 1-tap CSM directional shadow for physical volumetric god rays (Metal 3 parity, #145)
    float shadow = 1.0;
    if (g_frame.shadow_params.x > 0.5) {
        float dist_cm = dist_m * 100.0;
        uint cidx = (dist_cm < g_frame.cascade_splits.x) ? 0u : ((dist_cm < g_frame.cascade_splits.y) ? 1u : 2u);
        float4 lclip = mul(g_frame.cascade_view_proj[cidx], float4(wp, 1.0));
        if (abs(lclip.w) > 1e-4) {
            float3 lndc = lclip.xyz / lclip.w;
            float2 luv = float2(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
            if (luv.x >= 0.002 && luv.x <= 0.998 && luv.y >= 0.002 && luv.y <= 0.998 && lndc.z >= 0.0 && lndc.z <= 1.0) {
                float sd = g_shadow_arr.SampleLevel(g_nearest_samp, float3(luv, (float)cidx), 0.0);
                shadow = (lndc.z - 0.002 <= sd) ? 1.0 : 0.0;
            }
        }
    }
    float3 base_fog = (dot(g_frame.fog_color.rgb, g_frame.fog_color.rgb) > 1e-4) ? g_frame.fog_color.rgb : g_frame.sky_color.rgb;
    float fog_sun_w = (g_frame.sun_dir.w > 1e-4) ? 1.0 : 0.0;
    float fog_sky_w = clamp(max(g_frame.sun_color.w, 0.0) * (1.0 / 1.8), 0.0, 1.0);
    float3 in_scatter = (sun_trans * (phase * 0.42 * lerp(0.25, 1.0, shadow) * fog_sun_w) + base_fog * (0.22 * fog_sky_w)) * sigma_t;
    if (wp.z < 1600.0 && dist_m < 90.0) {
        uint pl_cnt = min((uint)g_frame.post_params.w, 16u);
        for (uint pi = 0u; pi < pl_cnt; ++pi) {
            float3 to_l = g_frame.point_lights[pi].pos_radius.xyz - wp;
            float dist2 = dot(to_l, to_l);
            float rad = max(g_frame.point_lights[pi].pos_radius.w, 1.0);
            if (dist2 < rad * rad) {
                float dist = sqrt(dist2);
                float ratio = dist / rad;
                float win = saturate(1.0 - ratio * ratio * ratio * ratio);
                float dm = dist * 0.01;
                float att = (win * win) / (dm * dm + 0.35 * 0.35);
                in_scatter += g_frame.point_lights[pi].color_inten.rgb * ((g_frame.point_lights[pi].color_inten.w * 0.0005) * 0.0018 * att) * sigma_t;
            }
        }
    }
    g_froxel_scatter_uav[gid] = float4(in_scatter, sigma_t);
}

[numthreads(8, 8, 1)]
void volumetric_fog_integrate_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 128u || gid.y >= 72u) return;
    float3 accum_light = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    float prev_m = 0.5;
    for (uint z = 0u; z < 48u; ++z) {
        float next_m = 0.5 * pow(200.0 / 0.5, (float)(z + 1u) / 48.0);
        float step_m = max(next_m - prev_m, 0.05);
        prev_m = next_m;
        float4 s = g_froxel_scatter_srv[uint3(gid.xy, z)];
        float slice_trans = exp(-s.a * step_m);
        float3 slice_int = (s.rgb * (1.0 - slice_trans)) / max(s.a, 1e-5);
        accum_light += transmittance * slice_int;
        transmittance *= slice_trans;
        g_froxel_accum_uav[uint3(gid.xy, z)] = float4(accum_light, transmittance);
    }
}

[numthreads(8, 8, 1)]
void rt_shadows_reflections_gi_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_rt_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid.xy) + 0.5) / float2((float)w, (float)h);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        g_rt_out_uav[gid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float3 V = normalize(g_frame.camera_pos.xyz - P);
    float3 L = normalize(g_frame.sun_dir.xyz);
    float3 R = reflect(-V, N);
    float rough = nr.a;

    float sky_s = max(g_frame.sun_color.w, 0.0) * 0.35;
    float sun_s = clamp(g_frame.sun_dir.w * 0.25, 0.0, 2.0);
    float3 sky_lin = g_frame.sky_color.rgb * sky_s;
    float3 sun_lin = g_frame.sun_color.rgb * sun_s;
    float vis = 1.0;
    float3 refl = lerp(sky_lin * 0.35, sky_lin * 0.85, saturate(R.z));
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
    if (dot(N, L) > 0.01 && sun_s > 1e-4) {
        RayDesc sray;
        sray.Origin = P + N * 6.0;
        sray.Direction = L;
        sray.TMin = 2.0;
        sray.TMax = 12000.0;
        RayQuery<RAY_FLAG_NONE> sq;
        sq.TraceRayInline(g_rt_tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, sray);
        sq.Proceed();
        if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            vis = 0.12;
        }
    }
    if (rough < 0.55) {
        RayDesc rray;
        rray.Origin = P + N * 6.0;
        rray.Direction = R;
        rray.TMin = 4.0;
        rray.TMax = 8000.0;
        RayQuery<RAY_FLAG_NONE> rq;
        rq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0xFF, rray);
        rq.Proceed();
        if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            uint meta_cnt = 0u, meta_stride = 0u;
            g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
            float3 hit_albedo = float3(0.5, 0.5, 0.5);
            float3 hit_emissive = float3(0.0, 0.0, 0.0);
            if (meta_cnt > 0u) {
                uint midx = min(rq.CommittedInstanceIndex(), meta_cnt - 1u);
                hit_albedo = g_rt_inst_meta[midx].albedo_rough.rgb;
                hit_emissive = g_rt_inst_meta[midx].emissive_flags.rgb;
            }
            float3 hp = rray.Origin + rray.Direction * rq.CommittedRayT();
            float4 hclip = mul(g_frame.view_proj, float4(hp, 1.0));
            float2 huv = (hclip.xy / max(abs(hclip.w), 1e-4)) * float2(0.5, -0.5) + 0.5;
            if (hclip.w > 0.1 && huv.x > 0.01 && huv.x < 0.99 && huv.y > 0.01 && huv.y < 0.99) {
                refl = min(g_hdr_tex.SampleLevel(g_clamp_linear_samp, huv, 0).rgb + hit_emissive, float3(5.0, 5.0, 5.0));
            } else {
                refl = hit_albedo * (sky_lin * 0.30 + sun_lin * 0.18) + hit_emissive;
            }
        }
    }
#endif
    float luma = dot(refl, float3(0.2126, 0.7152, 0.0722));
    if (luma > 1.8) {
        float mapped = 1.8 + 2.2 * (1.0 - exp(-(luma - 1.8) / 2.2));
        refl *= (mapped / max(luma, 1e-5));
    }
    g_rt_out_uav[gid.xy] = float4(refl, vis);
}

// ============================================================================
// DirectX 12 SM 6.x Parity Stages (11 Additional Stages: WPO, Substrate/Hair/Refract,
//   Virtual Texturing, 16K VSM, DXR Multi-Bounce GI, SVGF Temporal & A-Trous,
//   GPU Compute Particle Simulation & Camera-Facing Billboard Rendering)
// ============================================================================
struct GpuParticleState {
    float4 pos_age;    // xyz = world position (cm), w = age (sec)
    float4 vel_life;   // xyz = velocity (cm/s), w = lifetime (sec; <=0 means dead)
    float4 color;      // rgba
    float4 size_flags; // x = size (cm), y = start_size, z = end_size, w = seed/flags
};

cbuffer SubstrateWpoCB : register(b6) {
    float4 g_wpo_params;       // x=amplitude_cm, y=freq, z=wind_speed, w=prev_dt
    float4 g_wpo_wind_dir;     // xyz=wind_dir, w=height_weight_scale
    float4 g_substrate_coat;   // x=coat_weight, y=coat_rough, z=coat_ior, w=coat_thickness
    float4 g_substrate_absorb; // rgb=coat_absorption_sigma, w=shading_mode (0=Layered, 1=Hair, 2=Refract)
    float4 g_hair_params;      // x=shift_r, y=shift_trt, z=scatter_strength, w=rough_longitudinal
    float4 g_refract_params;   // x=ior, y=dispersion, z=thickness_cm, w=opacity
    float4 g_vt_params;        // x=atlas_w, y=atlas_h, z=tile_size, w=max_mip
};

cbuffer SvgfParamsCB : register(b8) {
    float4 g_svgf_temporal; // x=min_alpha(0.05), y=depth_thresh(0.05), z=normal_thresh(0.85), w=frame_idx
    float4 g_svgf_atrous;   // x=step_size, y=phi_normal(128), z=phi_depth(1.0), w=phi_luma(4.0)
};

cbuffer ParticleSimCB : register(b9) {
    float4 g_p_gravity_dt;   // xyz = gravity (cm/s^2), w = dt (sec)
    float4 g_p_drag_curl;    // x = drag (1/s), y = curl_strength, z = curl_freq, w = time_s
    float4 g_p_start_color;  // rgba
    float4 g_p_end_color;    // rgba
    uint4  g_p_counts;       // x = count, yzw = pad
};

Texture2D<float4>                   g_vt_page_table       : register(t20);
Texture2D<float4>                   g_vt_physical_atlas   : register(t21);
Texture2D<float4>                   g_svgf_in_radiance    : register(t24);
Texture2D<float4>                   g_svgf_hist_radiance  : register(t25);
Texture2D<float4>                   g_svgf_hist_moments   : register(t26);
StructuredBuffer<GpuParticleState>  g_particles_srv       : register(t27);

RWStructuredBuffer<uint>            g_vsm_page_requests_uav : register(u11);
RWTexture2D<float4>                 g_rt_gi_out_uav         : register(u12);
RWTexture2D<float4>                 g_svgf_out_radiance_uav : register(u13);
RWTexture2D<float4>                 g_svgf_out_moments_uav  : register(u14);
RWStructuredBuffer<GpuParticleState> g_particles_uav        : register(u15);


// ----------------------------------------------------------------------------
// 1. WorldPositionOffset Vertex Shader (Procedural Wind / Wave Displacement)
// ----------------------------------------------------------------------------
static float3 EvalProceduralWPO(float3 world_pos, float3 local_pos, float weight, float time_s) {
    float amp = max(g_wpo_params.x, 0.0);
    float freq = (g_wpo_params.y > 1e-5) ? g_wpo_params.y : 0.025;
    float speed = (g_wpo_params.z > 1e-5) ? g_wpo_params.z : 2.1;
    float3 wdir = (dot(g_wpo_wind_dir.xyz, g_wpo_wind_dir.xyz) > 1e-5)
        ? normalize(g_wpo_wind_dir.xyz) : normalize(float3(0.85, 0.52, 0.0));
    float h_scale = (g_wpo_wind_dir.w > 1e-5) ? g_wpo_wind_dir.w : 0.01;
    float h_weight = saturate(max(local_pos.z, 0.0) * h_scale) * weight;
    float phase_main = dot(world_pos.xy, wdir.xy) * freq + time_s * speed;
    float phase_gust = (world_pos.x - world_pos.y) * (freq * 2.3) + time_s * (speed * 1.75);
    float sway = sin(phase_main) + 0.35 * sin(phase_gust);
    float lift = cos(phase_main * 1.4) * 0.25;
    return (wdir * sway + float3(0.0, 0.0, lift)) * (amp * h_weight);
}

PbrVSOut pbr_wpo_vs(PbrVSIn input) {
    float3 model_origin = float3(g_draw.model[0][3], g_draw.model[1][3], g_draw.model[2][3]);
    float3 local_off = mul((float3x3)g_draw.model, input.pos);
    float3 wp_base_xyz = model_origin + local_off;
    float wpo_weight = saturate(input.color.a);
    float cur_t = g_frame.camera_pos.w;
    float prev_dt = (g_wpo_params.w > 1e-5) ? g_wpo_params.w : (1.0 / 60.0);

    float3 wpo_cur = EvalProceduralWPO(wp_base_xyz, input.pos, wpo_weight, cur_t);
    float3 wpo_prev = EvalProceduralWPO(wp_base_xyz, input.pos, wpo_weight, cur_t - prev_dt);

    float3 rel_cur = (model_origin - g_frame.camera_pos.xyz) + (local_off + wpo_cur);
    float3 rel_prev = (model_origin - g_frame.prev_camera_pos.xyz) + (local_off + wpo_prev);
    float4 wp = float4(wp_base_xyz + wpo_cur, 1.0);
    float4 clip = ProjectCameraRelativeOffset(rel_cur, g_frame.view_proj,
                                              g_frame.proj_depth_params.x, g_frame.proj_depth_params.y, g_frame.curr_eye_clip);

    float3 ln = normalize(input.normal.xyz);
    uint pt = (uint)((int)round(input.normal.w * 32767.0) & 0xFFFF);
    float4 lt = UnpackTangentFromNormal(ln, pt);
    float3 base_n = normalize(TransformNormalCofactor(g_draw.model, ln));
    float3 perturbed_n = normalize(base_n + float3(wpo_cur.x, wpo_cur.y, 0.0) * 0.015);

    PbrVSOut o;
    o.position = clip;
    o.position.xy += g_frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = perturbed_n;
    o.world_tangent = (abs(lt.w) > 0.5) ? float4(normalize(TransformNormalCofactor(g_draw.model, lt.xyz)), lt.w) : float4(0.0, 0.0, 0.0, 0.0);
    o.uv = float2(input.u, input.v);
    o.color = input.color;
    o.cur_clip = clip;
    o.prev_clip = ProjectCameraRelativeOffset(rel_prev, g_frame.prev_view_proj,
                                              g_frame.proj_depth_params.z, g_frame.proj_depth_params.w, g_frame.prev_eye_clip);
    return o;
}

// ----------------------------------------------------------------------------
// 2. Virtual Texturing Indirection Page-Table -> Physical Tile Atlas Helper
// ----------------------------------------------------------------------------
static float4 SampleVirtualTexture(float2 uv, float mip_bias) {
    float4 page_entry = g_vt_page_table.SampleLevel(g_nearest_samp, uv, 0);
    if (page_entry.a < 0.5) {
        return g_albedo_tex.SampleBias(g_linear_samp, uv, mip_bias);
    }
    float tile_x = floor(page_entry.r * 255.0 + 0.5);
    float tile_y = floor(page_entry.g * 255.0 + 0.5);
    float resident_mip = floor(page_entry.b * 255.0 + 0.5);

    float atlas_w = max(g_vt_params.x, 2048.0);
    float atlas_h = max(g_vt_params.y, 2048.0);
    float tile_sz = max(g_vt_params.z, 128.0);
    float max_mip = max(g_vt_params.w, 6.0);

    float page_scale = exp2(max(max_mip - resident_mip, 0.0));
    float2 local_uv = frac(uv * page_scale);
    float gutter = 4.0;
    float inner_sz = max(tile_sz - 2.0 * gutter, 1.0);
    float2 phys_px = float2(tile_x, tile_y) * tile_sz + gutter + local_uv * inner_sz;
    float2 phys_uv = phys_px / float2(atlas_w, atlas_h);
    return g_vt_physical_atlas.SampleLevel(g_clamp_linear_samp, phys_uv, max(mip_bias, 0.0));
}

// ----------------------------------------------------------------------------
// 3. 16K Virtual Shadow Map Page-Marking Compute Shader & 9-Tap Rotated PCF
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void vsm_mark_pages_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_depth_tex.GetDimensions(w, h);
    uint2 px_sc = gid.xy * 2u;
    if (px_sc.x >= w || px_sc.y >= h) return;

    float d = g_depth_tex.Load(int3(px_sc, 0));
    if (d >= 0.9998 || d <= 0.0) return;

    float2 uv = (float2(px_sc) + 0.5) / float2((float)w, (float)h);
    float3 wp = ReconstructWorldPos(uv, d);
    float cam_dist = length(wp - g_frame.camera_pos.xyz);

    uint level = 3u;
    if (cam_dist < g_vsm_clipmap_dists.x) level = 0u;
    else if (cam_dist < g_vsm_clipmap_dists.y) level = 1u;
    else if (cam_dist < g_vsm_clipmap_dists.z) level = 2u;

    float4 sc = mul(g_vsm_clipmap_vp[level], float4(wp, 1.0));
    if (abs(sc.w) < 1e-5) return;
    float3 ndc = sc.xyz / sc.w;
    float2 vuv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (vuv.x < 0.0 || vuv.x >= 1.0 || vuv.y < 0.0 || vuv.y >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) return;

    uint px = min((uint)(vuv.x * 128.0), 127u);
    uint py = min((uint)(vuv.y * 128.0), 127u);
    uint page_idx = level * (128u * 128u) + py * 128u + px;
    uint prev_val = 0u;
    InterlockedOr(g_vsm_page_requests_uav[page_idx], 1u, prev_val);
}

static float SampleVirtualShadowMap(float3 world_pos, float3 world_normal, float dist_cm, float ndl) {
    if (g_frame.shadow_params.x < 0.5) return 1.0;

    uint level = 3u;
    if (dist_cm < g_vsm_clipmap_dists.x) level = 0u;
    else if (dist_cm < g_vsm_clipmap_dists.y) level = 1u;
    else if (dist_cm < g_vsm_clipmap_dists.z) level = 2u;

    static const float kVsmNormalOff[4] = {0.38, 1.05, 2.8, 7.5};
    float slope_f = 0.45 + 1.55 * (1.0 - saturate(ndl)) * (1.0 - saturate(ndl));
    float3 spos = world_pos + world_normal * (kVsmNormalOff[level] * slope_f);
    float4 sc = mul(g_vsm_clipmap_vp[level], float4(spos, 1.0));
    float3 ndc = sc.xyz / max(abs(sc.w), 1e-5);
    float2 vuv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (vuv.x <= 0.002 || vuv.x >= 0.998 || vuv.y <= 0.002 || vuv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return SampleCascadeShadowPCF(world_pos, world_normal, dist_cm, ndl);
    }

    uint vpx = min((uint)(vuv.x * 128.0), 127u);
    uint vpy = min((uint)(vuv.y * 128.0), 127u);
    uint packed = g_vsm_page_table.Load(int3(vpx, level * 128u + vpy, 0));
    // Issue #133: Require Resident (0x10000) AND NOT Dirty (0x20000); revoked/dirty pages fall back cleanly to CSM.
    if ((packed & 0x00030000u) != 0x00010000u) {
        return SampleCascadeShadowPCF(world_pos, world_normal, dist_cm, ndl);
    }

    uint phys_x = packed & 0xFFu;
    uint phys_y = (packed >> 8u) & 0xFFu;
    float2 intra = frac(vuv * 128.0);
    float inv_atlas = (g_vsm_atlas_params.z > 1e-6) ? g_vsm_atlas_params.z : (1.0 / 4096.0);
    float page_uv_sz = 128.0 * inv_atlas;
    float2 tile_min = float2((float)phys_x, (float)phys_y) * page_uv_sz + inv_atlas * 1.5;
    float2 tile_max = float2((float)(phys_x + 1u), (float)(phys_y + 1u)) * page_uv_sz - inv_atlas * 1.5;
    float2 base_uv = float2((float)phys_x + intra.x, (float)phys_y + intra.y) * page_uv_sz;

    float bias = ((g_vsm_atlas_params.w > 1e-6) ? g_vsm_atlas_params.w : 0.00010) * (1.0 + (float)level * 0.25);
    float z_cmp = ndc.z - bias;

    float rot = frac(sin(dot(world_pos.xy, float2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    float sr = sin(rot), cr = cos(rot);
    float2x2 rot_m = float2x2(cr, -sr, sr, cr);
    float filter_r = inv_atlas * (0.85 + (float)level * 0.20);

    static const float2 vsm_pcf9[9] = {
        float2( 0.0000,  0.0000),
        float2( 0.7071,  0.7071), float2(-0.7071,  0.7071),
        float2( 0.7071, -0.7071), float2(-0.7071, -0.7071),
        float2( 0.5000,  0.0000), float2(-0.5000,  0.0000),
        float2( 0.0000,  0.5000), float2( 0.0000, -0.5000)
    };

    float vis = 0.0;
    [unroll]
    for (int i = 0; i < 5; ++i) {
        float2 off = mul(rot_m, vsm_pcf9[i]) * filter_r;
        float2 suv = clamp(base_uv + off, tile_min, tile_max);
        float sd = g_vsm_physical_atlas.SampleLevel(g_nearest_samp, suv, 0);
        vis += (z_cmp <= sd) ? 1.0 : 0.0;
    }
    if (vis <= 0.001) return 0.0;
    if (vis >= 4.999) return 1.0;
    [unroll]
    for (int j = 5; j < 9; ++j) {
        float2 off = mul(rot_m, vsm_pcf9[j]) * filter_r;
        float2 suv = clamp(base_uv + off, tile_min, tile_max);
        float sd = g_vsm_physical_atlas.SampleLevel(g_nearest_samp, suv, 0);
        vis += (z_cmp <= sd) ? 1.0 : 0.0;
    }
    return vis * (1.0 / 9.0);
}

// ----------------------------------------------------------------------------
// 4. Multi-Slab Layered Substrate BSDF + Kajiya-Kay/Marschner Hair + Snell Refraction
// ----------------------------------------------------------------------------
static float3 ShiftHairTangent(float3 T, float3 N, float shift) {
    return normalize(T + N * shift);
}

static float StrandSpecularKK(float3 T, float3 V, float3 L, float exponent) {
    float3 H = normalize(L + V);
    float dot_th = dot(T, H);
    float sin_th = sqrt(max(0.0, 1.0 - dot_th * dot_th));
    float dir_atten = smoothstep(-1.0, 0.0, dot_th);
    return dir_atten * pow(sin_th, exponent);
}

PbrMRTOut pbr_substrate_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) {
    float3 N = normalize(input.world_normal);
    float3 to_cam = g_frame.camera_pos.xyz - input.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4);
    if (dot(N, V) < -0.05) N = -N;

    if (g_draw.material_flags.x > 0.5) {
        float3 nm = g_normal_tex.Sample(g_linear_samp, input.uv).xyz * 2.0 - 1.0;
        if (dot(nm, nm) > 1e-4) N = PerturbNormalScreenSpace(N, input.world_pos, input.uv, nm);
    }

    float4 tex_c = (g_draw.material_params.w > 0.5)
        ? SampleVirtualTexture(input.uv, 0.0)
        : float4(1.0, 1.0, 1.0, 1.0);
    float3 albedo = ((g_draw.material_params.w > 1.5) ? tex_c.rgb : SRGBToLinear(tex_c.rgb)) * clamp(g_draw.base_color.rgb, 0.0, 3.5);
    bool sub_spec_aa = ((((uint)g_frame.jitter_params.w) & 524288u) != 0u);
    float base_rough = ApplyGeometricSpecularAA(N, clamp(g_draw.material_params.x, 0.04, 0.98), sub_spec_aa);
    float metallic = saturate(g_draw.material_params.y);
    float3 L = normalize(g_frame.sun_dir.xyz);
    float3 H = normalize(V + L);
    float ndv = max(dot(N, V), 0.001);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float3 radiance = g_frame.sun_color.rgb * g_frame.sun_dir.w * 0.88;
    float shadow = SampleVirtualShadowMap(input.world_pos, N, dist_cm, ndl);

    float mode = g_substrate_absorb.w;
    float3 color = float3(0.0, 0.0, 0.0);
    float out_alpha = saturate(g_draw.base_color.a * tex_c.a);

    if (mode > 1.5) {
        // Screen-Space Translucent Snell Refraction with Chromatic Dispersion + Beer-Lambert Absorption
        float ior = max(g_refract_params.x, 1.02);
        float disp = clamp(g_refract_params.y, 0.0, 0.08);
        float thick = max(g_refract_params.z, 1.0);
        float2 screen_uv = (input.cur_clip.xy / max(abs(input.cur_clip.w), 1e-4)) * float2(0.5, -0.5) + 0.5;
        float3 R_r = refract(-V, N, 1.0 / (ior - disp));
        float3 R_g = refract(-V, N, 1.0 / ior);
        float3 R_b = refract(-V, N, 1.0 / (ior + disp));
        float refr_scale = clamp(thick * 0.0025 / max(dist_cm * 0.01, 0.25), 0.002, 0.06);
        float3 refr_rgb;
        refr_rgb.r = g_hdr_tex.SampleLevel(g_clamp_linear_samp, saturate(screen_uv + R_r.xy * refr_scale), 0).r;
        refr_rgb.g = g_hdr_tex.SampleLevel(g_clamp_linear_samp, saturate(screen_uv + R_g.xy * refr_scale), 0).g;
        refr_rgb.b = g_hdr_tex.SampleLevel(g_clamp_linear_samp, saturate(screen_uv + R_b.xy * refr_scale), 0).b;
        float3 beer = exp(-max(g_substrate_absorb.rgb, float3(0.02, 0.02, 0.02)) * (thick * 0.05 / ndv));
        float f0_s = ((ior - 1.0) / (ior + 1.0));
        f0_s *= f0_s;
        float F_refr = f0_s + (1.0 - f0_s) * pow(1.0 - ndv, 5.0);
        float3 R_env = reflect(-V, N);
        float3 spec_env = lerp(float3(0.18, 0.22, 0.26), g_frame.sky_color.rgb * 0.85, saturate(R_env.z * 0.5 + 0.5));
        float D = D_GGX(ndh, base_rough);
        float G = G_Smith(ndv, ndl, base_rough);
        float3 direct_spec = (D * G * F_refr / max(4.0 * ndv * ndl, 0.001)) * radiance * ndl * lerp(0.08, 1.0, shadow);
        color = lerp(refr_rgb * beer * albedo, spec_env, F_refr) + direct_spec;
        out_alpha = saturate(max(g_refract_params.w, F_refr));
    } else if (mode > 0.5) {
        // Marschner + Dual-Scattering Physical Hair/Fur BSDF (keratin IOR=1.55, F0=0.046, R/TT/TRT cuticle lobes)
        float3 T_hair = normalize(input.world_normal);
        float3 n_perp = V - T_hair * dot(V, T_hair);
        float n_len2 = dot(n_perp, n_perp);
        float3 N_h = (n_len2 > 1e-6) ? (n_perp * rsqrt(n_len2)) : N;
        float rough_l = clamp((g_hair_params.w > 1e-4) ? g_hair_params.w : base_rough, 0.08, 0.85);
        float sin_th_l = clamp(dot(T_hair, L), -0.999, 0.999);
        float sin_th_v = clamp(dot(T_hair, V), -0.999, 0.999);
        float cos_th_l = sqrt(max(1.0 - sin_th_l * sin_th_l, 1e-4));
        float th_l = asin(sin_th_l);
        float th_v = asin(sin_th_v);
        float th_h = 0.5 * (th_l + th_v);
        float th_d = 0.5 * (th_l - th_v);
        float cos_th_d = max(cos(th_d), 0.05);
        float3 L_perp = L - T_hair * sin_th_l;
        float3 V_perp = V - T_hair * sin_th_v;
        float cos_phi = clamp(dot(L_perp, V_perp) * rsqrt(max(dot(L_perp, L_perp) * dot(V_perp, V_perp), 1e-6)), -1.0, 1.0);
        float half_cos_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
        float alpha_r = (abs(g_hair_params.x) > 1e-4) ? g_hair_params.x : 0.061;
        float scatter_k = (g_hair_params.z > 1e-4) ? g_hair_params.z : 1.20;
        float beta_r = clamp(lerp(0.14, 0.42, rough_l), 0.10, 0.50);
        float beta_tt = beta_r * 0.55;
        float beta_trt = beta_r * 1.95;
        float M_R   = exp(-((th_h - alpha_r) * (th_h - alpha_r)) / (2.0 * beta_r * beta_r));
        float M_TT  = exp(-((th_h + 0.5 * alpha_r) * (th_h + 0.5 * alpha_r)) / (2.0 * beta_tt * beta_tt));
        float M_TRT = exp(-((th_h + 1.5 * alpha_r) * (th_h + 1.5 * alpha_r)) / (2.0 * beta_trt * beta_trt));
        float F_hair = 0.046 + 0.954 * pow(1.0 - saturate(cos_th_d * half_cos_phi), 5.0);
        float3 A_tt = pow(max(albedo, float3(0.01, 0.01, 0.01)), float3(0.55, 0.55, 0.55));
        float3 spec_r   = float3(1.0, 1.0, 1.0) * (M_R * F_hair * (0.45 + 0.85 * half_cos_phi) * 1.65);
        float3 trans_tt = A_tt * (M_TT * pow(max(0.5 - 0.5 * cos_phi, 0.0), 3.0) * (1.0 - F_hair) * scatter_k);
        float3 spec_trt = max(albedo, float3(0.01, 0.01, 0.01)) * (M_TRT * (0.35 + 0.65 * pow(max(cos_phi, 0.0), 4.0)) * (1.0 - F_hair) * 0.95);
        float3 hair_diff = albedo * ((cos_th_l * 0.62 + 0.22) / 3.14159265);
        float3 hair_direct = (hair_diff + spec_r + spec_trt + trans_tt) * radiance * lerp(0.08, 1.0, shadow);
        float sub_sky_norm = max(g_frame.sun_color.w, 0.0) * (1.0 / 1.8);
        float3 hair_amb = albedo * g_frame.sky_color.rgb * ((0.18 + 0.14 * (N_h.z * 0.5 + 0.5)) * sub_sky_norm);
        color = hair_direct + hair_amb;
    } else {
        // Multi-Slab Layered Substrate BSDF (Base Slab + Energy-Conserving Clearcoat Top Slab)
        float3 F0_base = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
        float3 F_base = F0_base + (1.0 - F0_base) * pow(1.0 - vdh, 5.0);
        float D_base = D_GGX(ndh, base_rough);
        float G_base = G_Smith(ndv, ndl, base_rough);
        float3 spec_base = (D_base * G_base * F_base) / max(4.0 * ndv * ndl, 0.001);
        float3 kD_base = (1.0 - F_base) * (1.0 - metallic);
        float3 slab_base = (kD_base * albedo / 3.14159265 + spec_base);

        float coat_w = saturate(g_substrate_coat.x);
        float coat_rough = ApplyGeometricSpecularAA(N, clamp((g_substrate_coat.y > 1e-4) ? g_substrate_coat.y : 0.08, 0.03, 0.65), sub_spec_aa);
        float coat_ior = max(g_substrate_coat.z, 1.35);
        float coat_thick = max(g_substrate_coat.w, 0.0);
        float f0_c = (coat_ior - 1.0) / (coat_ior + 1.0);
        f0_c *= f0_c;
        float F_coat = (f0_c + (1.0 - f0_c) * pow(1.0 - vdh, 5.0)) * coat_w;
        float D_coat = D_GGX(ndh, coat_rough);
        float G_coat = G_Smith(ndv, ndl, coat_rough);
        float3 spec_coat = float3(1.0, 1.0, 1.0) * ((D_coat * G_coat * F_coat) / max(4.0 * ndv * ndl, 0.001));
        float3 coat_trans = (1.0 - F_coat) * exp(-max(g_substrate_absorb.rgb, float3(0, 0, 0)) * (coat_thick / ndv));

        color = (slab_base * coat_trans + spec_coat) * radiance * ndl * lerp(0.06, 1.0, shadow);
        float sub_sky_norm = max(g_frame.sun_color.w, 0.0) * (1.0 / 1.8);
        float3 amb = albedo * lerp(float3(0.16, 0.15, 0.13), g_frame.sky_color.rgb * 0.42, N.z * 0.5 + 0.5) * (0.25 * sub_sky_norm);
        float3 R_env = reflect(-V, N);
        float3 env_c = lerp(float3(0.15, 0.14, 0.12), g_frame.sky_color.rgb * 0.65, R_env.z * 0.5 + 0.5) * sub_sky_norm;
        color += amb * coat_trans + env_c * (F0_base * (1.0 - base_rough) * coat_trans + F_coat * (1.0 - coat_rough)) * 0.18;
    }

    PbrMRTOut o;
    o.hdr_color = float4(color, out_alpha);
    o.normal_rough = float4(N * 0.5 + 0.5, base_rough);
    o.albedo_metal = float4(sqrt(saturate(albedo)), metallic);
    o.sun_direct = float4(0.0, 0.0, 0.0, 0.0);
    return o;
}

// ----------------------------------------------------------------------------
// 5. DXR 1.1 Inline RayQuery Multi-Bounce GI + Shadow + Specular Reflection
// ----------------------------------------------------------------------------
static float Hash12(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

static float3 CosineSampleHemisphere(float3 N, float u1, float u2) {
    float r = sqrt(saturate(u1));
    float phi = 6.2831853 * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));
    float3 up = (abs(N.z) < 0.99) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    return normalize(T * x + B * y + N * z);
}

static float RtIgnNoiseHlsl(float2 pixel, float frame_seed) {
    float2 p = pixel + float2(frame_seed * 5.588238, frame_seed * 7.131592);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

static float2 RtIgnPair2DHlsl(float2 pixel, float frame_seed) {
    float s1 = frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
    float s2 = frac(52.9829189 * frac(dot(pixel.yx + float2(17.3, 31.7), float2(0.06711056, 0.00583715))));
    float f = fmod(max(frame_seed, 0.0), 256.0);
    return frac(float2(s1 + f * 0.7548776662, s2 + f * 0.5698402910));
}

static float3 FireflySoftClampGiHlsl(float3 rgb, float knee, float cap) {
    float l = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    if (l <= knee) return rgb;
    float span = max(cap - knee, 1e-3);
    float mapped = knee + span * (1.0 - exp(-(l - knee) / span));
    return rgb * (mapped / max(l, 1e-5));
}

[numthreads(8, 8, 1)]
void rt_multi_bounce_gi_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_rt_gi_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid.xy) + 0.5) / float2((float)w, (float)h);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        g_rt_gi_out_uav[gid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float3 L = normalize(g_frame.sun_dir.xyz);

    float frame_seed = g_svgf_temporal.w;
    uint gi_cands = clamp((uint)round(max(g_svgf_atrous.x, 1.0)), 1u, 2u);
    float2 base_u = RtIgnPair2DHlsl(float2(gid.xy), frame_seed);
    float base_u1 = base_u.x;
    float base_u2 = base_u.y;

    float sun_elev = saturate(L.z);
    float3 rayleigh_sun = exp(-float3(0.022, 0.115, 0.340) / max(sun_elev, 0.22));
    float3 sun_trans = g_frame.sun_color.rgb * rayleigh_sun;
    float sky_s = max(g_frame.sun_color.w, 0.0) * 0.38;
    float3 sky_atmo = g_frame.sky_color.rgb * lerp(float3(0.95, 0.97, 1.02), float3(0.86, 0.94, 1.06), sun_elev);
    float3 warm_bounce_sky = lerp(sky_atmo * sky_s,
                                  sun_trans * clamp(g_frame.sun_dir.w * 0.34, 0.0, 2.5) * float3(1.16, 0.98, 0.65), 0.58);
    float3 open_sky_rad = lerp(sky_atmo, sun_trans * float3(1.14, 1.00, 0.72), 0.44) * (sky_s * 0.24);
    float shadow_vis = 1.0;
    float3 combined = max(g_frame.gi_sh[0].rgb + g_frame.gi_sh[1].rgb * N.x
                        + g_frame.gi_sh[2].rgb * N.y + g_frame.gi_sh[3].rgb * N.z, float3(0, 0, 0));

#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
    // 2-candidate antipodal stratified RIS + SurfaceCache multi-bounce GI (synced to Metal 3, #145)
    float3 res_rad = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    float selected_p = 0.01;
    float res_M = 0.0;
    for (uint ci = 0u; ci < gi_cands; ++ci) {
        float u1 = frac(base_u1 + (float)ci * 0.5);
        float u2 = frac(base_u2 + (float)ci * 0.6180339);
        float u_sel = RtIgnNoiseHlsl(float2(gid.xy) + float2((float)ci * 23.7 + 3.9, 53.3), frame_seed + 29.0);
        float3 gi_dir = CosineSampleHemisphere(N, u1, u2);

        RayDesc gray;
        gray.Origin = P + N * 5.0;
        gray.Direction = gi_dir;
        gray.TMin = 4.0;
        gray.TMax = 5500.0;
        RayQuery<RAY_FLAG_NONE> gq;
        gq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0x0D, gray);
        gq.Proceed();
        float3 gi_col = float3(0.0, 0.0, 0.0);
        if (gq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            uint meta_cnt = 0u, meta_stride = 0u;
            g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
            float3 hit_albedo = SampleRtHitAlbedoDX12(
                gq.CommittedInstanceIndex(), gq.CommittedPrimitiveIndex(),
                gq.CommittedTriangleBarycentrics(), gq.CommittedRayT(), 0.65, float3(0.75, 0.75, 0.75));
            float3 hit_emissive = float3(0.0, 0.0, 0.0);
            if (meta_cnt > 0u) {
                uint midx = min(gq.CommittedInstanceIndex(), meta_cnt - 1u);
                hit_emissive = g_rt_inst_meta[midx].emissive_flags.rgb;
            }
            float3 hp = gray.Origin + gray.Direction * gq.CommittedRayT();
            float4 hclip = mul(g_frame.view_proj, float4(hp, 1.0));
            float2 huv = (hclip.xy / max(abs(hclip.w), 1e-4)) * float2(0.5, -0.5) + 0.5;
            float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4);
            bool used_screen = false;
            if (hclip.w > 0.1 && huv.x > 0.01 && huv.x < 0.99 && huv.y > 0.01 && huv.y < 0.99) {
                float scene_d = g_depth_tex.SampleLevel(g_nearest_samp, huv, 0);
                if (abs(hit_ndc_z - scene_d) < 0.010) {
                    gi_col = FireflySoftClampGiHlsl(max(g_hdr_tex.SampleLevel(g_nearest_samp, huv, 0).rgb, float3(0.0, 0.0, 0.0)) + hit_emissive, 1.95, 3.60);
                    used_screen = true;
                }
            }
            if (!used_screen) {
                float hit_sun_vis = 1.0;
                RayDesc sray;
                sray.Origin = hp - gi_dir * 6.0 + L * 4.0;
                sray.Direction = L;
                sray.TMin = 4.0;
                sray.TMax = 6000.0;
                RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> sq;
                sq.TraceRayInline(g_rt_tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, sray);
                sq.Proceed();
                if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) hit_sun_vis = 0.0;

                float hit_sc_vis = 1.0;
                float3 sc_irrad = SampleSurfaceCacheGI(hp, normalize(-gi_dir), hit_sc_vis);
                float3 direct_hit = sun_trans * (g_frame.sun_dir.w * (0.42 * hit_sun_vis + 0.060 * sun_elev));
                float3 indirect_hit = warm_bounce_sky * ((hit_sun_vis > 0.5) ? 1.06 : 1.34) + sc_irrad * 0.50;
                gi_col = hit_albedo * (direct_hit + indirect_hit) + hit_emissive * 1.05;
            }
        } else {
            gi_col = open_sky_rad;
        }
        gi_col = FireflySoftClampGiHlsl(gi_col, 1.75, 3.45);
        float p_hat = max(dot(gi_col, float3(0.2126, 0.7152, 0.0722)), 0.01);
        wsum += p_hat;
        res_M += 1.0;
        if (ci == 0u || u_sel * wsum < p_hat) {
            res_rad = gi_col;
            selected_p = p_hat;
        }
    }
    float res_W = (wsum > 1e-5 && res_M > 0.0) ? clamp((wsum / res_M) / max(selected_p, 1e-4), 0.0, 3.5) : 0.0;
    combined = FireflySoftClampGiHlsl(res_rad * res_W, 1.85, 3.80);
#else
    shadow_vis = SampleVirtualShadowMap(P, N, length(g_frame.camera_pos.xyz - P), max(dot(N, L), 0.0));
#endif
    g_rt_gi_out_uav[gid.xy] = float4(combined, shadow_vis);
}

// ----------------------------------------------------------------------------
// 5c. Half-Res Sharp DXR 1.1 Specular Reflections + 2-Ray Sky Visibility / Cavity AO
//     Issue #152: When preserve_low_gi (g_svgf_atrous.z > 0.5) is set on Low, reuses the
//     existing long-range hemisphere sky-vis ray (ZERO extra rays, ZERO secondary RT rays!)
//     to write energy-matched Low diffuse fill into g_rt_out_uav (u10).
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void rt_refl_ao_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_rt_gi_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    const bool preserve_low_gi = (g_svgf_atrous.z > 0.5);
    uint gi_w = 0u, gi_h = 0u;
    if (preserve_low_gi) {
        g_rt_out_uav.GetDimensions(gi_w, gi_h);
    }
    const bool same_gi_dim = preserve_low_gi && (w == gi_w && h == gi_h);
    const bool write_low_gi = preserve_low_gi &&
                              (same_gi_dim ||
                               (((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u) && ((gid.x >> 1) < gi_w) && ((gid.y >> 1) < gi_h)));
    const uint2 gi_coord = same_gi_dim ? gid.xy : (gid.xy >> 1);

    float2 uv = (float2(gid.xy) + 0.5) / float2((float)w, (float)h);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        g_rt_gi_out_uav[gid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        if (write_low_gi) {
            g_rt_out_uav[gi_coord] = float4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float3 V = normalize(g_frame.camera_pos.xyz - P);
    float3 L = normalize(g_frame.sun_dir.xyz);
    float rough = clamp(nr.a, 0.02, 0.98);
    float3 R = reflect(-V, N);

    float sun_elev = saturate(L.z);
    float3 rayleigh_sun = exp(-float3(0.022, 0.115, 0.340) / max(sun_elev, 0.22));
    float3 sun_trans = g_frame.sun_color.rgb * rayleigh_sun;
    float sky_s = max(g_frame.sun_color.w, 0.0) * 0.38;
    float3 sky_atmo = g_frame.sky_color.rgb * lerp(float3(0.95, 0.97, 1.02), float3(0.86, 0.94, 1.06), sun_elev);
    float3 warm_bounce_sky = lerp(sky_atmo * sky_s,
                                  sun_trans * clamp(g_frame.sun_dir.w * 0.34, 0.0, 2.5) * float3(1.16, 0.98, 0.65), 0.58);
    float3 open_sky_rad = lerp(sky_atmo, sun_trans * float3(1.14, 1.00, 0.72), 0.44) * (sky_s * 0.24);

    float sky_vis = 1.0;
    float3 refl_rgb = float3(0.0, 0.0, 0.0);

#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
    float frame_seed = g_svgf_temporal.w;
    float2 su_long  = RtIgnPair2DHlsl(float2(gid.xy), frame_seed);
    float2 su_short = RtIgnPair2DHlsl(float2(gid.xy) + float2(29.3, 5.9), frame_seed + 19.0);
    float u1 = su_long.x;
    float u2 = su_long.y;
    float u3 = su_short.x;
    float u4 = su_short.y;

    // Ray A: Long-range sky visibility (35 m) — reused on Low for zero-extra-ray diffuse fill!
    float vis_long = 1.0;
    float3 low_gi_col = float3(0.0, 0.0, 0.0);
    {
        RayDesc sray;
        sray.Origin = P + N * 2.0;
        sray.Direction = CosineSampleHemisphere(N, u1, u2);
        sray.TMin = 1.5;
        sray.TMax = 3500.0;
        if (write_low_gi) {
            RayQuery<RAY_FLAG_NONE> sq;
            sq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0xFF, sray);
            sq.Proceed();
            if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                vis_long = 0.0;
                uint meta_cnt = 0u, meta_stride = 0u;
                g_rt_inst_meta.GetDimensions(meta_cnt, meta_stride);
                float3 hit_albedo = SampleRtHitAlbedoDX12(
                    sq.CommittedInstanceIndex(), sq.CommittedPrimitiveIndex(),
                    sq.CommittedTriangleBarycentrics(), sq.CommittedRayT(), 0.65, float3(0.75, 0.75, 0.75));
                float3 hit_emissive = float3(0.0, 0.0, 0.0);
                if (meta_cnt > 0u) {
                    uint midx = min(sq.CommittedInstanceIndex(), meta_cnt - 1u);
                    hit_emissive = g_rt_inst_meta[midx].emissive_flags.rgb;
                }
                float3 hp = sray.Origin + sray.Direction * sq.CommittedRayT();
                float4 hclip = mul(g_frame.view_proj, float4(hp, 1.0));
                float2 huv = (hclip.xy / max(abs(hclip.w), 1e-4)) * float2(0.5, -0.5) + 0.5;
                float hit_ndc_z = hclip.z / max(abs(hclip.w), 1e-4);
                bool used_screen = false;
                if (hclip.w > 0.1 && huv.x > 0.01 && huv.x < 0.99 && huv.y > 0.01 && huv.y < 0.99) {
                    float scene_d = g_depth_tex.SampleLevel(g_nearest_samp, huv, 0);
                    if (abs(hit_ndc_z - scene_d) < 0.010) {
                        low_gi_col = FireflySoftClampGiHlsl(max(g_hdr_tex.SampleLevel(g_nearest_samp, huv, 0).rgb, float3(0.0, 0.0, 0.0)) + hit_emissive, 1.95, 3.60);
                        used_screen = true;
                    }
                }
                if (!used_screen) {
                    // ZERO secondary RT rays: reuse already-bound CSM g_shadow_arr + Surface Cache!
                    float3 hit_n_approx = normalize(-sray.Direction);
                    float3 shadow_p = hp - sray.Direction * 2.0 + L * 4.0;
                    float hit_sun_vis = SampleCascadeShadowPCF(shadow_p, hit_n_approx, length(hp - g_frame.camera_pos.xyz), max(dot(hit_n_approx, L), 0.15));
                    float hit_sc_vis = 1.0;
                    float3 sc_irrad = SampleSurfaceCacheGI(hp, hit_n_approx, hit_sc_vis);
                    float3 direct_hit = sun_trans * (g_frame.sun_dir.w * (0.42 * hit_sun_vis + 0.060 * sun_elev));
                    float3 indirect_hit = warm_bounce_sky * ((hit_sun_vis > 0.5) ? 1.06 : 1.34) + sc_irrad * 0.50;
                    low_gi_col = hit_albedo * (direct_hit + indirect_hit) + hit_emissive * 1.05;
                }
            } else {
                low_gi_col = open_sky_rad;
            }
            low_gi_col = FireflySoftClampGiHlsl(low_gi_col, 1.75, 3.45);
            g_rt_out_uav[gi_coord] = float4(low_gi_col, 1.0);
        } else {
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> sq;
            sq.TraceRayInline(g_rt_tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, sray);
            sq.Proceed();
            if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) vis_long = 0.0;
        }
    }

    // Ray B: Short-range near-field cavity & leaf-to-leaf AO (1.4 m) with RAY_FLAG_FORCE_OPAQUE (#144)
    float vis_short = 1.0;
    {
        RayDesc cray;
        cray.Origin = P + N * 0.8;
        cray.Direction = CosineSampleHemisphere(N, u3, u4);
        cray.TMin = 0.6;
        cray.TMax = 140.0;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> cq;
        cq.TraceRayInline(g_rt_tlas, RAY_FLAG_FORCE_OPAQUE, 0xFF, cray);
        cq.Proceed();
        if (cq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            vis_short = saturate(cq.CommittedRayT() / 140.0);
        }
    }
    sky_vis = saturate(vis_long * 0.55 + vis_short * 0.45);

    // DXR Specular Reflection Ray for mid-gloss surfaces (0.06 <= rough < 0.35); mirrors (< 0.06) trace full-res in viogi_composite_ps
    if (rough >= 0.06 && rough < 0.35 && g_svgf_atrous.y >= 0.5) {
        refl_rgb = TraceSharpSpecularReflection(P, N, R, rough);
    }
#endif
    g_rt_gi_out_uav[gid.xy] = float4(refl_rgb, sky_vis);
}

[numthreads(8, 8, 1)]
void rt_refl_ao_denoise_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_svgf_out_radiance_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    int2 center = int2(gid.xy);
    float2 inv_wh = 1.0 / max(float2((float)w, (float)h), float2(1.0, 1.0));
    float2 cuv = (float2(center) + 0.5) * inv_wh;
    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, cuv, 0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, cuv, 0);
    float4 c_val = g_svgf_in_radiance.Load(int3(center, 0));
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_svgf_out_radiance_uav[gid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float3 c_n = normalize(c_nr.xyz * 2.0 - 1.0);
    float c_rough = clamp(c_nr.a, 0.02, 0.98);
    bool is_mirror = (c_rough <= 0.08);
    bool need_refl = (c_rough < 0.35);

    // 3x3 edge-stopping bilateral filter (smooth sky_vis .a; preserve razor-sharp mirror .rgb!)
    float ao_sum = c_val.a;
    float ao_w = 1.0;
    float3 refl_sum = need_refl ? c_val.rgb : float3(0.0, 0.0, 0.0);
    float refl_w = 1.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = clamp(center + int2(dx, dy), int2(0, 0), int2((int)w - 1, (int)h - 1));
            float2 puv = (float2(p) + 0.5) * inv_wh;
            float q_d = g_depth_tex.SampleLevel(g_nearest_samp, puv, 0);
            float4 q_nr = g_normal_rough.SampleLevel(g_nearest_samp, puv, 0);
            if (q_d >= 0.9998 || q_nr.a <= 0.001) continue;
            float3 q_n = normalize(q_nr.xyz * 2.0 - 1.0);
            float nd = max(0.0, dot(c_n, q_n));
            float nd2 = nd * nd;
            float nd4 = nd2 * nd2;
            float nd8 = nd4 * nd4;
            float wn = nd8 * nd8;
            float wd = exp(-abs(c_d - q_d) * 180.0);
            float wt = wn * wd;
            float4 q_val = g_svgf_in_radiance.Load(int3(p, 0));
            ao_sum += q_val.a * wt;
            ao_w += wt;
            if (need_refl) {
                float wr = wt * exp(-abs(c_rough - q_nr.a) * 14.0);
                refl_sum += q_val.rgb * wr;
                refl_w += wr;
            }
        }
    }
    float cur_ao = ao_sum / max(ao_w, 1e-4);
    float3 cur_refl = need_refl ? (refl_sum / max(refl_w, 1e-4)) : float3(0.0, 0.0, 0.0);

    // Temporal accumulation with exact camera-relative reprojected depth + previous-frame normal validation (Metal 3 parity #64/#145)
    float3 wp = ReconstructWorldPos(cuv, c_d);
    float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp);
    float inv_pw = 1.0 / max(abs(prev_clip.w), 1e-4);
    float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5, -0.5) + 0.5;
    float reproj_d = prev_clip.z * inv_pw;
    float out_ao = cur_ao;
    float3 out_refl = cur_refl;
    if ((((uint)g_frame.jitter_params.w) & 262144u) == 0u && g_svgf_temporal.w >= 0.5 &&
        prev_clip.w > 0.01 && prev_uv.x >= 0.001 && prev_uv.x <= 0.999 &&
        prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
        float prev_d = g_rt_prev_depth_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
        float4 prev_nr = g_rt_prev_normal_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
        if (prev_nr.a > 0.001 && abs(reproj_d - prev_d) < 0.012) {
            float3 prev_n = normalize(prev_nr.xyz * 2.0 - 1.0);
            if (dot(c_n, prev_n) > 0.85) {
                float4 hist = g_svgf_hist_radiance.SampleLevel(g_clamp_linear_samp, prev_uv, 0);
                out_ao = lerp(hist.a, cur_ao, 0.14);
                out_refl = lerp(hist.rgb, cur_refl, is_mirror ? 0.35 : 0.22);
            }
        }
    }
    g_svgf_out_radiance_uav[gid.xy] = float4(out_refl, out_ao);
}

// Half-res previous-frame G-Buffer depth/normal history snapshot for exact disocclusion rejection (Metal 3 parity)
[numthreads(8, 8, 1)]
void rt_copy_gbuffer_history_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_rt_prev_depth_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid.xy) + 0.5) / float2((float)w, (float)h);
    g_rt_prev_depth_uav[gid.xy] = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    g_rt_prev_normal_uav[gid.xy] = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
}

// ----------------------------------------------------------------------------
// 5b. ReSTIR GI Temporal & Spatial Reservoir Resampling (Firefly-Free Emissive Bounce)
// ----------------------------------------------------------------------------
static float3 FireflySoftClampHlsl(float3 rgb, float knee, float cap) {
    float l = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    if (l <= knee) return rgb;
    float span = max(cap - knee, 1e-3);
    float mapped = knee + span * (1.0 - exp(-(l - knee) / span));
    return rgb * (mapped / max(l, 1e-5));
}

[numthreads(8, 8, 1)]
void rt_restir_temporal_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_svgf_out_radiance_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid.xy) + 0.5) / float2((float)w, (float)h);
    float cur_d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 cur_nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    float4 cur_r = g_svgf_in_radiance.Load(int3(gid.xy, 0));
    if (cur_d >= 0.9998 || cur_nr.a <= 0.001) {
        g_svgf_out_radiance_uav[gid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 N = normalize(cur_nr.xyz * 2.0 - 1.0);
    float3 wp = ReconstructWorldPos(uv, cur_d);
    float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp);
    float inv_pw = 1.0 / max(abs(prev_clip.w), 1e-4);
    float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5, -0.5) + 0.5;
    float reproj_d = prev_clip.z * inv_pw;
    float3 res_rad = FireflySoftClampHlsl(cur_r.rgb, 1.6, 3.6);
    float p_cur = max(dot(res_rad, float3(0.2126, 0.7152, 0.0722)), 0.01);
    float wsum = p_cur;
    float total_M = 1.0;

    if ((((uint)g_frame.jitter_params.w) & 262144u) == 0u && g_svgf_temporal.w >= 0.5 &&
        prev_clip.w > 0.01 && prev_uv.x >= 0.001 && prev_uv.x <= 0.999 &&
        prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
        float prev_d = g_rt_prev_depth_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
        float4 prev_nr = g_rt_prev_normal_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
        if (prev_nr.a > 0.001 && abs(reproj_d - prev_d) < 0.015) {
            float3 prev_n = normalize(prev_nr.xyz * 2.0 - 1.0);
            if (dot(N, prev_n) > 0.85) {
                float4 prev_r = g_svgf_hist_radiance.SampleLevel(g_clamp_linear_samp, prev_uv, 0);
                float prev_M = min(max(prev_r.a, 1.0), 20.0);
                float3 pr = FireflySoftClampHlsl(prev_r.rgb, 1.6, 3.6);
                float p_prev = max(dot(pr, float3(0.2126, 0.7152, 0.0722)), 0.01);
                wsum += p_prev * prev_M;
                total_M += prev_M;
                res_rad = lerp(pr, res_rad, 1.0 / max(total_M, 1.0));
            }
        }
    }
    g_svgf_out_radiance_uav[gid.xy] = float4(res_rad, min(total_M, 24.0));
}

[numthreads(8, 8, 1)]
void rt_restir_spatial_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_svgf_out_radiance_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    int2 center = int2(gid.xy);
    float2 inv_wh = 1.0 / max(float2((float)w, (float)h), float2(1.0, 1.0));
    float2 cuv = (float2(center) + 0.5) * inv_wh;
    float4 c_val = g_svgf_in_radiance.Load(int3(center, 0));
    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, cuv, 0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, cuv, 0);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_svgf_out_radiance_uav[gid.xy] = c_val;
        return;
    }
    float3 c_n = normalize(c_nr.xyz * 2.0 - 1.0);
    float3 acc = FireflySoftClampHlsl(c_val.rgb, 1.6, 3.6);
    float wsum = 1.0;

    [unroll]
    for (int s = 0; s < 6; ++s) {
        float ang = (float)s * 2.3999632;
        float rad = sqrt(((float)s + 0.5) / 6.0) * 12.0;
        int2 p = clamp(center + int2((int)(cos(ang) * rad), (int)(sin(ang) * rad)), int2(0, 0), int2((int)w - 1, (int)h - 1));
        float2 puv = (float2(p) + 0.5) * inv_wh;
        float q_d = g_depth_tex.SampleLevel(g_nearest_samp, puv, 0);
        float4 q_nr = g_normal_rough.SampleLevel(g_nearest_samp, puv, 0);
        if (q_d >= 0.9998 || q_nr.a <= 0.001 || abs(c_d - q_d) > 0.0025) continue;
        float3 q_n = normalize(q_nr.xyz * 2.0 - 1.0);
        float nd = dot(c_n, q_n);
        if (nd < 0.85) continue;
        float4 q_val = g_svgf_in_radiance.Load(int3(p, 0));
        float bw = pow(nd, 12.0) * exp(-abs(c_d - q_d) * 450.0);
        acc += FireflySoftClampHlsl(q_val.rgb, 1.6, 3.6) * bw;
        wsum += bw;
    }
    g_svgf_out_radiance_uav[gid.xy] = float4(acc / max(wsum, 1e-4), c_val.a);
}

// ----------------------------------------------------------------------------
// 6. SVGF Temporal Reprojection + Disocclusion + Luminance Moments/Variance
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void rt_svgf_temporal_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_svgf_out_radiance_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float2 dims = float2((float)w, (float)h);
    float2 uv = (float2(gid.xy) + 0.5) / dims;
    float cur_d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 cur_nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    float4 cur_in = g_svgf_in_radiance.Load(int3(gid.xy, 0));

    if (cur_d >= 0.9998 || cur_nr.a <= 0.001) {
        g_svgf_out_radiance_uav[gid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        g_svgf_out_moments_uav[gid.xy] = float4(0.0, 0.0, 0.0, cur_d);
        return;
    }

    float3 cur_n = normalize(cur_nr.xyz * 2.0 - 1.0);
    float3 wp = ReconstructWorldPos(uv, cur_d);
    float4 prev_clip = ProjectWorldPosPrevCameraRelative(wp);
    float inv_pw = 1.0 / max(abs(prev_clip.w), 1e-4);
    float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5, -0.5) + 0.5;
    float reproj_d = prev_clip.z * inv_pw;

    float luma = dot(cur_in.rgb, float3(0.2126, 0.7152, 0.0722));
    float normal_thresh = (g_svgf_temporal.z > 1e-4) ? g_svgf_temporal.z : 0.85;

    bool valid_hist = ((((uint)g_frame.jitter_params.w) & 262144u) == 0u && g_svgf_temporal.w >= 0.5 &&
                       prev_clip.w > 0.01 && prev_uv.x >= 0.001 && prev_uv.x <= 0.999 &&
                       prev_uv.y >= 0.001 && prev_uv.y <= 0.999);
    float4 hist_rad = float4(0.0, 0.0, 0.0, 0.0);
    float4 hist_mom = float4(0.0, 0.0, 0.0, 1.0);
    if (valid_hist) {
        float prev_d = g_rt_prev_depth_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
        float4 prev_nr = g_rt_prev_normal_tex.SampleLevel(g_nearest_samp, prev_uv, 0);
        hist_rad = g_svgf_hist_radiance.SampleLevel(g_clamp_linear_samp, prev_uv, 0);
        hist_mom = g_svgf_hist_moments.SampleLevel(g_clamp_linear_samp, prev_uv, 0);
        float3 prev_n = normalize(prev_nr.xyz * 2.0 - 1.0);
        if (prev_nr.a <= 0.001 || abs(reproj_d - prev_d) >= 0.015 || dot(cur_n, prev_n) < normal_thresh || hist_mom.z < 0.5) {
            valid_hist = false;
        }
    }

    float hist_len = valid_hist ? min(hist_mom.z + 1.0, 32.0) : 1.0;
    float alpha = valid_hist ? 0.12 : 1.0;
    float alpha_m = valid_hist ? 0.12 : 1.0;

    float3 out_rgb = valid_hist ? lerp(hist_rad.rgb, cur_in.rgb, alpha) : cur_in.rgb;
    float m1 = valid_hist ? lerp(hist_mom.x, luma, alpha_m) : luma;
    float m2 = valid_hist ? lerp(hist_mom.y, luma * luma, alpha_m) : (luma * luma);
    float variance = max(0.0, m2 - m1 * m1);

    if (hist_len < 4.0) {
        float sum_l = 0.0, sum_l2 = 0.0, cnt = 0.0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int2 sp = clamp(int2(gid.xy) + int2(dx, dy), int2(0, 0), int2((int)w - 1, (int)h - 1));
                float3 sc = g_svgf_in_radiance.Load(int3(sp, 0)).rgb;
                float sl = dot(sc, float3(0.2126, 0.7152, 0.0722));
                sum_l += sl;
                sum_l2 += sl * sl;
                cnt += 1.0;
            }
        }
        float sm = sum_l / max(cnt, 1.0);
        variance = max(variance, max(0.0, sum_l2 / max(cnt, 1.0) - sm * sm));
    }

    g_svgf_out_radiance_uav[gid.xy] = float4(out_rgb, variance);
    g_svgf_out_moments_uav[gid.xy] = float4(m1, m2, hist_len, cur_d);
}

// ----------------------------------------------------------------------------
// 7. SVGF 5x5 Edge-Stopping A-Trous Spatial Wavelet Denoiser
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void rt_svgf_atrous_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_svgf_out_radiance_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    int2 center = int2(gid.xy);
    float2 inv_wh = 1.0 / max(float2((float)w, (float)h), float2(1.0, 1.0));
    float2 cuv = (float2(center) + 0.5) * inv_wh;
    float4 c_val = g_svgf_in_radiance.Load(int3(center, 0));
    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, cuv, 0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, cuv, 0);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_svgf_out_radiance_uav[gid.xy] = c_val;
        return;
    }

    float3 c_n = normalize(c_nr.xyz * 2.0 - 1.0);
    float c_rough = clamp(c_nr.a, 0.05, 0.98);
    float c_luma = dot(c_val.rgb, float3(0.2126, 0.7152, 0.0722));
    float c_var = max(c_val.a, 1e-4);

    // 3x3 split diffuse/specular edge-stopping A-Trous wavelet + step-1 neighbor firefly clamp (exact Metal 3 parity, #145)
    int step_sz = max((int)g_svgf_atrous.x, 1);
    float step_f = (float)step_sz;
    float spec_mask = 1.0 - smoothstep(0.12, 0.42, c_rough);
    float rough_guide = lerp(1.40, 0.36, spec_mask);
    float sigma_l = 4.0 * sqrt(c_var) * rough_guide + lerp(0.065, 0.028, spec_mask);
    float sigma_z = (0.012 * lerp(1.15, 0.65, spec_mask)) * step_f + 1e-4;
    float normal_pow = lerp(18.0, 96.0, spec_mask);
    float rough_stop = lerp(3.5, 10.0, spec_mask);

    static const float kGauss[2] = { 1.0, 0.5 };
    float3 sum_rgb = c_val.rgb;
    float sum_var = max(c_val.a, 0.0);
    float sum_w = 1.0;
    float3 nb_min = c_val.rgb;
    float3 nb_max = c_val.rgb;
    float nb_luma_sum = c_luma;
    float nb_luma_sq = c_luma * c_luma;
    float nb_luma_cnt = 1.0;
    float nb_luma_max1 = 0.0;
    float nb_luma_max2 = 0.0;

    [unroll]
    for (int ky = -1; ky <= 1; ++ky) {
        [unroll]
        for (int kx = -1; kx <= 1; ++kx) {
            if (kx == 0 && ky == 0) continue;
            int2 p = clamp(center + int2(kx, ky) * step_sz, int2(0, 0), int2((int)w - 1, (int)h - 1));
            float2 puv = (float2(p) + 0.5) * inv_wh;
            float s_d = g_depth_tex.SampleLevel(g_nearest_samp, puv, 0);
            float4 s_nr = g_normal_rough.SampleLevel(g_nearest_samp, puv, 0);
            if (s_d >= 0.9998 || s_nr.a <= 0.001) continue;
            float4 s_val = g_svgf_in_radiance.Load(int3(p, 0));
            float3 s_n = normalize(s_nr.xyz * 2.0 - 1.0);
            float s_luma = dot(s_val.rgb, float3(0.2126, 0.7152, 0.0722));

            float w_g = kGauss[abs(kx)] * kGauss[abs(ky)];
            float w_n = pow(max(0.0, dot(c_n, s_n)), normal_pow);
            float w_z = exp(-abs(c_d - s_d) / sigma_z);
            float w_l = exp(-abs(c_luma - s_luma) / max(sigma_l, 1e-4));
            float w_r = exp(-abs(c_rough - clamp(s_nr.a, 0.05, 0.98)) * rough_stop);
            float wt = w_g * w_n * w_z * w_l * w_r;

            nb_min = min(nb_min, s_val.rgb);
            nb_max = max(nb_max, s_val.rgb);
            nb_luma_sum += s_luma;
            nb_luma_sq += s_luma * s_luma;
            nb_luma_cnt += 1.0;
            if (w_n > 0.35 && w_z > 0.35) {
                if (s_luma > nb_luma_max1) {
                    nb_luma_max2 = nb_luma_max1;
                    nb_luma_max1 = s_luma;
                } else if (s_luma > nb_luma_max2) {
                    nb_luma_max2 = s_luma;
                }
            }
            sum_rgb += s_val.rgb * wt;
            sum_var += max(s_val.a, 0.0) * (wt * wt);
            sum_w += wt;
        }
    }

    float inv_w = 1.0 / max(sum_w, 1e-4);
    float3 out_rgb = sum_rgb * inv_w;
    if (step_sz == 1) {
        float fluma = dot(out_rgb, float3(0.2126, 0.7152, 0.0722));
        float nb_mu = nb_luma_sum / max(nb_luma_cnt, 1.0);
        float nb_sig = sqrt(max(nb_luma_sq / max(nb_luma_cnt, 1.0) - nb_mu * nb_mu, 0.0));
        float var_cap = nb_mu + 2.25 * nb_sig + 0.14;
        float ord_cap = (nb_luma_max2 > 0.0) ? (nb_luma_max2 * 1.35 + 0.12) : var_cap;
        float cap_luma = min(var_cap, ord_cap);
        if (fluma > cap_luma) {
            out_rgb *= (cap_luma / max(fluma, 1e-5));
        }
    }
    float clamp_strength = 1.0 - smoothstep(0.08, 0.45, c_rough);
    out_rgb = lerp(out_rgb, clamp(out_rgb, nb_min, nb_max), clamp_strength * 0.65);
    g_svgf_out_radiance_uav[gid.xy] = float4(out_rgb, sum_var * inv_w * inv_w);
}

// ----------------------------------------------------------------------------
// 8. GPU Compute Particle Simulation (Bit-Identical to CUDA & CPU Reference)
// ----------------------------------------------------------------------------
static float3 EvalCurlTurbulence3D(float3 pos, float freq, float time_s, float /*seed*/) {
    float3 p = pos * freq;
    float t = time_s * 1.7;
    float dpsi_z_dy = -sin(p.y - t);
    float dpsi_y_dz =  cos(p.z + t);
    float dpsi_x_dz = -sin(p.z - t);
    float dpsi_z_dx =  cos(p.x + t);
    float dpsi_y_dx = -sin(p.x - t);
    float dpsi_x_dy =  cos(p.y + t);
    return float3(dpsi_z_dy - dpsi_y_dz, dpsi_x_dz - dpsi_z_dx, dpsi_y_dx - dpsi_x_dy);
}

[numthreads(64, 1, 1)]
void particle_sim_cs(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    if (idx >= g_p_counts.x) return;

    GpuParticleState p = g_particles_uav[idx];
    float dt = g_p_gravity_dt.w;
    float life = p.vel_life.w;
    if (life <= 0.0 || dt <= 0.0) return;

    float age = p.pos_age.w + dt;
    if (age >= life) {
        p.pos_age.w = life;
        p.vel_life.w = 0.0;
        p.color.a = 0.0;
        p.size_flags.x = 0.0;
        g_particles_uav[idx] = p;
        return;
    }

    float3 vel = p.vel_life.xyz + g_p_gravity_dt.xyz * dt;
    float curl_str = g_p_drag_curl.y;
    if (abs(curl_str) > 1e-6) {
        float3 curl_v = EvalCurlTurbulence3D(p.pos_age.xyz, g_p_drag_curl.z, g_p_drag_curl.w, p.size_flags.w);
        vel += curl_v * (curl_str * dt);
    }
    float damp = max(0.0, 1.0 - max(g_p_drag_curl.x, 0.0) * dt);
    vel *= damp;

    float3 pos = p.pos_age.xyz + vel * dt;
    float u = saturate(age / life);
    p.pos_age = float4(pos, age);
    p.vel_life = float4(vel, life);
    p.color = lerp(g_p_start_color, g_p_end_color, u);
    p.size_flags.x = lerp(p.size_flags.y, p.size_flags.z, u);
    g_particles_uav[idx] = p;
}

// ----------------------------------------------------------------------------
// 9. Camera-Facing Particle Billboard Vertex & Soft Radial Sprite Pixel Shaders
// ----------------------------------------------------------------------------
struct ParticleVSOut {
    float4 position  : SV_Position;
    float2 uv        : TEXCOORD0;
    float4 color     : COLOR0;
    float  life_frac : TEXCOORD1;
};

ParticleVSOut particle_billboard_vs(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    ParticleVSOut o;
    GpuParticleState p = g_particles_srv[iid];
    if (p.vel_life.w <= 0.0 || p.size_flags.x <= 1e-4) {
        o.position = float4(0.0, 0.0, -2.0, 1.0);
        o.uv = float2(0.0, 0.0);
        o.color = float4(0.0, 0.0, 0.0, 0.0);
        o.life_frac = 1.0;
        return o;
    }

    static const float2 kQuadCorners[6] = {
        float2(-0.5, -0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
        float2(-0.5, -0.5), float2( 0.5,  0.5), float2(-0.5,  0.5)
    };
    static const float2 kQuadUVs[6] = {
        float2(0.0, 1.0), float2(1.0, 1.0), float2(1.0, 0.0),
        float2(0.0, 1.0), float2(1.0, 0.0), float2(0.0, 0.0)
    };

    uint corner = vid % 6u;
    float2 ofs = kQuadCorners[corner] * p.size_flags.x;
    float3 cam_right = normalize(float3(g_frame.inv_view_proj[0][0], g_frame.inv_view_proj[1][0], g_frame.inv_view_proj[2][0]));
    float3 cam_up    = normalize(float3(g_frame.inv_view_proj[0][1], g_frame.inv_view_proj[1][1], g_frame.inv_view_proj[2][1]));
    float3 world_p   = p.pos_age.xyz + cam_right * ofs.x + cam_up * ofs.y;

    float4 clip = mul(g_frame.view_proj, float4(world_p, 1.0));
    o.position = clip;
    o.position.xy += g_frame.jitter_params.xy * clip.w;
    o.uv = kQuadUVs[corner];
    o.color = p.color;
    o.life_frac = saturate(p.pos_age.w / max(p.vel_life.w, 1e-5));
    return o;
}

float4 particle_billboard_ps(ParticleVSOut input) : SV_Target {
    float2 centered = input.uv * 2.0 - 1.0;
    float r = length(centered);
    if (r > 1.0) discard;
    float falloff = smoothstep(1.0, 0.0, r);
    falloff *= falloff;
    float core = exp(-r * r * 3.5) * 0.35;
    float3 rgb = input.color.rgb * (0.85 + core);
    float alpha = saturate(input.color.a * falloff);
    return float4(rgb, alpha);
}


// ============================================================================
// Wave 5/6/7/8 DirectX 12 SM 6.5 Extensions:
//   - Semantic Actor Pick + RG16F Per-Object Velocity MRT
//   - GPU Indirect Frustum Cull
//   - Pure-GPU 3D Navier-Stokes Fluid Compute + Raymarch Composite
//   - Stockham Radix-2 FFT Ocean Compute & Procedural Wave Compute
//   - Volumetric Clouds 3D Raymarch
//   - Spatial-Hashed Sparse Brick SDF GI + 5x5 A-Trous Bilateral Denoiser
//   - Uber-Material VioVisBuf (Clear, 128-tri SW Raster, 16x16 Classify, Shade)
//   - Live GPU XPBD Cloth & Groom Hair Solvers
//   - 2x2 Diagnostic G-Buffer Contact Sheet
// ============================================================================

// --- 1. Semantic Actor Pick + RG16F Velocity MRT ---
cbuffer PickVelCB : register(b16) {
    float4x4 g_pv_prev_model;
    uint4    g_pv_pick_info; // x = actor_pick_id
};

struct PickVelMRTOut {
    float4 hdr_color    : SV_Target0;
    float4 normal_rough : SV_Target1;
    float2 velocity_rg  : SV_Target2;
    uint   actor_pick   : SV_Target3;
};

PickVelMRTOut pick_vel_mrt_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) {
    PbrMRTOut base = pbr_mrt_ps(input, is_front);
    float2 cur_ndc = input.cur_clip.xy / max(abs(input.cur_clip.w), 1e-4);
    float2 prev_ndc = input.prev_clip.xy / max(abs(input.prev_clip.w), 1e-4);
    PickVelMRTOut o;
    o.hdr_color = base.hdr_color;
    o.normal_rough = base.normal_rough;
    o.velocity_rg = (prev_ndc - cur_ndc) * float2(0.5, -0.5);
    o.actor_pick = g_pv_pick_info.x;
    return o;
}

// --- 2. GPU Indirect Frustum Cull ---
struct GpuIndirectRecordHlsl {
    float4x4 model;
    float4   bound_center_radius;
    uint4    cmd_info; // first_index, index_count, base_vertex, mesh_slot
};

cbuffer IndirectCullCB : register(b17) {
    float4 g_ic_planes[6];
    uint4  g_ic_counts; // x = record_count
};

StructuredBuffer<GpuIndirectRecordHlsl> g_ic_records_srv : register(t37);
RWStructuredBuffer<uint>                g_ic_vis_flags   : register(u18);
RWStructuredBuffer<uint>                g_ic_vis_count   : register(u19);

[numthreads(64, 1, 1)]
void indirect_cull_cs(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    if (idx >= g_ic_counts.x) return;
    GpuIndirectRecordHlsl r = g_ic_records_srv[idx];
    float3 lc = r.bound_center_radius.xyz;
    float3 wc = mul(r.model, float4(lc, 1.0)).xyz;
    float sx = length(float3(r.model[0][0], r.model[1][0], r.model[2][0]));
    float sy = length(float3(r.model[0][1], r.model[1][1], r.model[2][1]));
    float sz = length(float3(r.model[0][2], r.model[1][2], r.model[2][2]));
    float wr = r.bound_center_radius.w * max(max(sx, sy), max(sz, 1e-4));
    bool vis = true;
    [unroll]
    for (int p = 0; p < 6; ++p) {
        if (dot(g_ic_planes[p].xyz, wc) + g_ic_planes[p].w < -wr) {
            vis = false;
            break;
        }
    }
    g_ic_vis_flags[idx] = vis ? 1u : 0u;
    if (vis) InterlockedAdd(g_ic_vis_count[0], 1u);
}

// --- 3. Pure-GPU 3D Navier-Stokes Fluid Compute + Raymarch Composite ---
cbuffer FluidSimCB : register(b18) {
    uint4  g_fs_dims;      // x=nx, y=ny, z=nz, w=jacobi_iters
    float4 g_fs_params;    // x=dt, y=buoyancy, z=vorticity, w=dissipation
    float4 g_fs_inj_pos_r; // xyz=uvw center, w=radius
    float4 g_fs_inj_val;   // x=density, y=temp, z=vel_x, w=vel_z
};

cbuffer FluidVolCB : register(b19) {
    float4 g_fv_bounds_min; // xyz=min, w=enabled
    float4 g_fv_bounds_max; // xyz=max, w=density_scale
    float4 g_fv_params;     // x=fire_intensity, y=buoyancy, z=vorticity, w=grid_dim
};

Texture3D<float4>   g_fluid_dens_src : register(t38);
Texture3D<float4>   g_fluid_vel_src  : register(t39);
Texture3D<float>    g_fluid_div_src  : register(t40);
Texture3D<float>    g_fluid_pres_src : register(t41);
RWTexture3D<float4> g_fluid_dens_dst : register(u20);
RWTexture3D<float4> g_fluid_vel_dst  : register(u21);
RWTexture3D<float>  g_fluid_div_dst  : register(u22);
RWTexture3D<float>  g_fluid_pres_dst : register(u23);

[numthreads(4, 4, 4)]
void fluid3d_inject_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_fs_dims.x || gid.y >= g_fs_dims.y || gid.z >= g_fs_dims.z) return;
    float3 uvw = (float3(gid) + 0.5) / float3(g_fs_dims.xyz);
    float d = length(uvw - g_fs_inj_pos_r.xyz);
    float r = max(g_fs_inj_pos_r.w, 0.02);
    float falloff = saturate(1.0 - d / r);
    falloff = falloff * falloff;
    float4 dens = g_fluid_dens_src.Load(int4(gid, 0));
    float4 vel = g_fluid_vel_src.Load(int4(gid, 0));
    if (falloff > 0.001) {
        dens.x += g_fs_inj_val.x * falloff * g_fs_params.x * 8.0;
        dens.y = max(dens.y, g_fs_inj_val.y * falloff);
        vel.x += g_fs_inj_val.z * falloff;
        vel.z += g_fs_inj_val.w * falloff;
    }
    g_fluid_dens_dst[gid] = dens;
    g_fluid_vel_dst[gid] = vel;
}

[numthreads(4, 4, 4)]
void fluid3d_advect_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_fs_dims.x || gid.y >= g_fs_dims.y || gid.z >= g_fs_dims.z) return;
    float3 dim = float3(g_fs_dims.xyz);
    float3 uvw = (float3(gid) + 0.5) / dim;
    float4 vel = g_fluid_vel_src.Load(int4(gid, 0));
    float dt = max(g_fs_params.x, 1e-4);
    // 2nd-Order RK2 Midpoint + Exact Sub-Voxel Taylor Trilinear-Diffusion Cancellation (O(h^3), 0 error on integer shifts!)
    float3 mid_uvw = saturate(uvw - vel.xyz * (dt * 0.04));
    float3 mid_vel = g_fluid_vel_src.SampleLevel(g_clamp_linear_samp, mid_uvw, 0.0).xyz;
    float3 prev_uvw = saturate(uvw - mid_vel * (dt * 0.08));
    float3 inv_dim = 1.0 / max(dim, float3(1.0, 1.0, 1.0));
    float4 adv_dens = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, prev_uvw, 0.0);
    float3 bf = frac(max(prev_uvw * dim - 0.5, float3(0.0, 0.0, 0.0)));
    float3 wt = 0.5 * bf * (1.0 - bf);
    float4 s_xm = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(prev_uvw - float3(inv_dim.x, 0.0, 0.0)), 0.0);
    float4 s_xp = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(prev_uvw + float3(inv_dim.x, 0.0, 0.0)), 0.0);
    float4 s_ym = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(prev_uvw - float3(0.0, inv_dim.y, 0.0)), 0.0);
    float4 s_yp = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(prev_uvw + float3(0.0, inv_dim.y, 0.0)), 0.0);
    float4 s_zm = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(prev_uvw - float3(0.0, 0.0, inv_dim.z)), 0.0);
    float4 s_zp = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(prev_uvw + float3(0.0, 0.0, inv_dim.z)), 0.0);
    float4 d2 = wt.x * (s_xp + s_xm - 2.0 * adv_dens)
              + wt.y * (s_yp + s_ym - 2.0 * adv_dens)
              + wt.z * (s_zp + s_zm - 2.0 * adv_dens);
    float4 d_min = min(adv_dens, min(min(min(s_xm, s_xp), min(s_ym, s_yp)), min(s_zm, s_zp)));
    float4 d_max = max(adv_dens, max(max(max(s_xm, s_xp), max(s_ym, s_yp)), max(s_zm, s_zp)));
    adv_dens = clamp(adv_dens - d2, d_min, d_max) * g_fs_params.w;
    float4 adv_vel = g_fluid_vel_src.SampleLevel(g_clamp_linear_samp, prev_uvw, 0.0) * 0.992;
    adv_vel.z += adv_dens.y * g_fs_params.y * dt * 0.25;
    adv_dens.y = max(0.0, adv_dens.y - dt * 0.45);
    g_fluid_dens_dst[gid] = adv_dens;
    g_fluid_vel_dst[gid] = adv_vel;
}

[numthreads(4, 4, 4)]
void fluid3d_divergence_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_fs_dims.x || gid.y >= g_fs_dims.y || gid.z >= g_fs_dims.z) return;
    int3 mx = int3(g_fs_dims.xyz) - 1;
    int3 p = int3(gid);
    float vx1 = g_fluid_vel_src.Load(int4(min(p + int3(1,0,0), mx), 0)).x;
    float vx0 = g_fluid_vel_src.Load(int4(max(p - int3(1,0,0), 0), 0)).x;
    float vy1 = g_fluid_vel_src.Load(int4(min(p + int3(0,1,0), mx), 0)).y;
    float vy0 = g_fluid_vel_src.Load(int4(max(p - int3(0,1,0), 0), 0)).y;
    float vz1 = g_fluid_vel_src.Load(int4(min(p + int3(0,0,1), mx), 0)).z;
    float vz0 = g_fluid_vel_src.Load(int4(max(p - int3(0,0,1), 0), 0)).z;
    g_fluid_div_dst[gid] = 0.5 * ((vx1 - vx0) + (vy1 - vy0) + (vz1 - vz0));
}

[numthreads(4, 4, 4)]
void fluid3d_jacobi_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_fs_dims.x || gid.y >= g_fs_dims.y || gid.z >= g_fs_dims.z) return;
    int3 mx = int3(g_fs_dims.xyz) - 1;
    int3 p = int3(gid);
    float pL = g_fluid_pres_src.Load(int4(max(p - int3(1,0,0), 0), 0));
    float pR = g_fluid_pres_src.Load(int4(min(p + int3(1,0,0), mx), 0));
    float pD = g_fluid_pres_src.Load(int4(max(p - int3(0,1,0), 0), 0));
    float pU = g_fluid_pres_src.Load(int4(min(p + int3(0,1,0), mx), 0));
    float pB = g_fluid_pres_src.Load(int4(max(p - int3(0,0,1), 0), 0));
    float pF = g_fluid_pres_src.Load(int4(min(p + int3(0,0,1), mx), 0));
    float div = g_fluid_div_src.Load(int4(p, 0));
    g_fluid_pres_dst[gid] = (pL + pR + pD + pU + pB + pF - div) * (1.0 / 6.0);
}

[numthreads(4, 4, 4)]
void fluid3d_project_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_fs_dims.x || gid.y >= g_fs_dims.y || gid.z >= g_fs_dims.z) return;
    int3 mx = int3(g_fs_dims.xyz) - 1;
    int3 p = int3(gid);
    float pL = g_fluid_pres_src.Load(int4(max(p - int3(1,0,0), 0), 0));
    float pR = g_fluid_pres_src.Load(int4(min(p + int3(1,0,0), mx), 0));
    float pD = g_fluid_pres_src.Load(int4(max(p - int3(0,1,0), 0), 0));
    float pU = g_fluid_pres_src.Load(int4(min(p + int3(0,1,0), mx), 0));
    float pB = g_fluid_pres_src.Load(int4(max(p - int3(0,0,1), 0), 0));
    float pF = g_fluid_pres_src.Load(int4(min(p + int3(0,0,1), mx), 0));
    float4 vel = g_fluid_vel_src.Load(int4(p, 0));
    vel.xyz -= 0.5 * float3(pR - pL, pU - pD, pF - pB);
    g_fluid_vel_dst[gid] = vel;
}

static float3 DxFireBlackbodyRamp(float temp) {
    float t = clamp(temp, 0.0, 3.0);
    float3 c0 = float3(0.0, 0.0, 0.0);
    float3 c1 = float3(1.1, 0.12, 0.01);
    float3 c2 = float3(2.4, 0.82, 0.08);
    float3 c3 = float3(4.2, 3.4, 1.9);
    if (t < 0.6) return lerp(c0, c1, t / 0.6);
    if (t < 1.5) return lerp(c1, c2, (t - 0.6) / 0.9);
    return lerp(c2, c3, saturate((t - 1.5) / 1.5));
}

float4 fluid3d_composite_ps(SkyVSOut input) : SV_Target {
    if (g_fv_bounds_min.w < 0.5) return float4(0, 0, 0, 0);
    float3 ro = g_frame.camera_pos.xyz;
    float3 far_p = ReconstructWorldPos(input.uv, 0.999);
    float3 rd = normalize(far_p - ro);
    float3 inv_rd = 1.0 / (rd + sign(rd + 1e-6) * 1e-6);
    float3 t0 = (g_fv_bounds_min.xyz - ro) * inv_rd;
    float3 t1 = (g_fv_bounds_max.xyz - ro) * inv_rd;
    float3 tmin = min(t0, t1);
    float3 tmax = max(t0, t1);
    float t_enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    float t_exit = min(min(tmax.x, tmax.y), tmax.z);
    if (t_exit <= t_enter) return float4(0, 0, 0, 0);
    float3 ext = max(g_fv_bounds_max.xyz - g_fv_bounds_min.xyz, float3(1, 1, 1));
    float3 L = normalize(g_frame.sun_dir.xyz);
    float dt = (t_exit - t_enter) / 40.0;
    float jitter = frac(52.9829189 * frac(dot(floor(input.position.xy), float2(0.06711056, 0.00583715))));
    float cos_th = dot(rd, L);
    float hg_g = 0.42;
    float hg_denom = max(1.0 + hg_g * hg_g - 2.0 * hg_g * cos_th, 0.15);
    float hg_phase = clamp((1.0 - hg_g * hg_g) / (hg_denom * sqrt(hg_denom)), 0.55, 2.25);
    float dens_scale = max(g_fv_bounds_max.w, 0.1);
    float fire_int = max(g_fv_params.x, 0.1);
    float trans = 1.0;
    float3 scatter = float3(0, 0, 0);
    for (int i = 0; i < 40; ++i) {
        if (trans < 0.015) break;
        float t = t_enter + (float(i) + jitter) * dt;
        float3 uvw = (ro + rd * t - g_fv_bounds_min.xyz) / ext;
        float4 fv = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(uvw), 0.0);
        float dens = max(fv.x, 0.0) * dens_scale;
        float temp = max(fv.y, 0.0);
        if (dens > 0.004 || temp > 0.04) {
            float4 s_fv = g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(uvw + L * 0.12), 0.0);
            float smoke_shadow = exp(-max(s_fv.x, 0.0) * dens_scale * 1.6);
            float near_fire = max(temp, max(s_fv.y, g_fluid_dens_src.SampleLevel(g_clamp_linear_samp, saturate(uvw - float3(0.0, 0.0, 0.08)), 0.0).y));
            float3 fire_scatter = DxFireBlackbodyRamp(near_fire * 0.72) * (fire_int * 0.14);
            float3 fire_emit = DxFireBlackbodyRamp(temp) * fire_int;
            float3 smoke_col = (g_frame.sun_color.rgb * (0.90 * smoke_shadow * hg_phase) + g_frame.sky_color.rgb * 0.32 + fire_scatter) * float3(0.45, 0.43, 0.42);
            float step_t = exp(-(dens * 0.018 + temp * 0.006) * dt);
            scatter += trans * (smoke_col * (1.0 - step_t) + fire_emit * (dt * 0.0055));
            trans *= step_t;
        }
    }
    return float4(scatter, saturate(1.0 - trans));
}

// --- 4. Stockham Radix-2 FFT Ocean & Wave Compute ---
cbuffer OceanParamsCB : register(b20) {
    uint   g_oc_grid_size;
    float  g_oc_patch_size_cm;
    float  g_oc_wind_speed_mps;
    float  g_oc_time_s;
    float2 g_oc_wind_dir;
    float  g_oc_choppiness;
    float  g_oc_foam_threshold;
};

cbuffer OceanFftPassCB : register(b25) {
    uint g_fft_grid_size;
    uint g_fft_stage;
    uint g_fft_direction; // 0 = horizontal, 1 = vertical
    uint g_fft_pad;
};

RWStructuredBuffer<float4> g_ocean_out_uav   : register(u24);
StructuredBuffer<float2>   g_fft_in_srv      : register(t42);
RWStructuredBuffer<float2> g_fft_out_uav     : register(u25);
StructuredBuffer<float2>   g_fft_disp_x_srv  : register(t43);
StructuredBuffer<float2>   g_fft_disp_z_srv  : register(t44);

static float2 CplxMul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

[numthreads(8, 8, 1)]
void ocean_wave_cs(uint3 gid : SV_DispatchThreadID) {
    uint N = max(g_oc_grid_size, 1u);
    if (gid.x >= N || gid.y >= N) return;
    float2 uv = (float2(gid.xy) + 0.5) / float(N);
    float2 pos_m = uv * (g_oc_patch_size_cm * 0.01);
    float2 wdir = normalize(g_oc_wind_dir + float2(1e-5, 0.0));

    float h_m = 0.0;
    float2 disp_m = float2(0.0, 0.0);
    float j_xx = 1.0, j_yy = 1.0, j_xy = 0.0;
    [unroll]
    for (int k = 0; k < 8; ++k) {
        float fk = float(k);
        float ang = (fk - 3.5) * 0.34;
        float ca = cos(ang), sa = sin(ang);
        float2 d = normalize(float2(wdir.x * ca - wdir.y * sa, wdir.x * sa + wdir.y * ca));
        float wl = max(3.5, 36.0 / pow(1.45, fk));
        float k_num = 6.2831853 / wl;
        float w_freq = sqrt(9.81 * k_num);
        float amp = (0.28 * (g_oc_wind_speed_mps / 14.0)) / pow(1.42, fk);
        float phase = dot(d, pos_m) * k_num - w_freq * g_oc_time_s + fk * 1.71;
        float sp = sin(phase), cp = cos(phase);
        h_m += amp * sp;
        disp_m += d * (amp * g_oc_choppiness * cp);
        float qk = amp * g_oc_choppiness * k_num * sp;
        j_xx -= d.x * d.x * qk;
        j_yy -= d.y * d.y * qk;
        j_xy -= d.x * d.y * qk;
    }
    float J = j_xx * j_yy - j_xy * j_xy;
    float foam = clamp((1.0 - J) * 1.25 - g_oc_foam_threshold, 0.0, 1.0);
    g_ocean_out_uav[gid.y * N + gid.x] = float4(h_m * 100.0, disp_m.x * 100.0, disp_m.y * 100.0, foam);
}

[numthreads(8, 8, 1)]
void ocean_fft_spectrum_cs(uint3 gid : SV_DispatchThreadID) {
    uint N = max(g_oc_grid_size, 2u);
    if (gid.x >= N || gid.y >= N) return;
    float kx = (float(gid.x) - float(N) * 0.5) * (6.2831853 / max(g_oc_patch_size_cm * 0.01, 1.0));
    float ky = (float(gid.y) - float(N) * 0.5) * (6.2831853 / max(g_oc_patch_size_cm * 0.01, 1.0));
    float klen = max(length(float2(kx, ky)), 1e-4);
    float2 kdir = float2(kx, ky) / klen;
    float2 wdir = normalize(g_oc_wind_dir + float2(1e-5, 0.0));
    float L = max((g_oc_wind_speed_mps * g_oc_wind_speed_mps) / 9.81, 1.0);
    float kL = klen * L;
    float kw = dot(kdir, wdir);
    float phillips = (exp(-1.0 / max(kL * kL, 1e-4)) / max(klen * klen * klen * klen, 1e-6)) * (kw * kw) * 0.02;
    float amp = sqrt(max(phillips, 0.0));
    float omega = sqrt(9.81 * klen);
    float phase = omega * g_oc_time_s + float(gid.x * 13u + gid.y * 29u) * 0.17;
    g_fft_out_uav[gid.y * N + gid.x] = float2(cos(phase) * amp, sin(phase) * amp);
}

[numthreads(8, 8, 1)]
void ocean_fft_pass_cs(uint3 gid : SV_DispatchThreadID) {
    uint N = max(g_fft_grid_size, 2u);
    if (gid.x >= N || gid.y >= N) return;
    uint half_step = 1u << g_fft_stage;
    uint span = half_step << 1u;
    uint coord = (g_fft_direction == 0u) ? gid.x : gid.y;
    uint base_idx = (coord / span) * span;
    uint k = coord % half_step;
    uint idx0 = base_idx + k;
    uint idx1 = idx0 + half_step;
    uint2 p0 = (g_fft_direction == 0u) ? uint2(idx0, gid.y) : uint2(gid.x, idx0);
    uint2 p1 = (g_fft_direction == 0u) ? uint2(idx1, gid.y) : uint2(gid.x, idx1);
    float ang = 6.2831853 * float(k) / float(span);
    float2 tw = float2(cos(ang), sin(ang));
    float2 a = g_fft_in_srv[p0.y * N + p0.x];
    float2 b = CplxMul(tw, g_fft_in_srv[p1.y * N + p1.x]);
    bool is_top = ((coord % span) < half_step);
    g_fft_out_uav[gid.y * N + gid.x] = is_top ? (a + b) : (a - b);
}

[numthreads(8, 8, 1)]
void ocean_fft_final_cs(uint3 gid : SV_DispatchThreadID) {
    uint N = max(g_oc_grid_size, 2u);
    if (gid.x >= N || gid.y >= N) return;
    uint idx = gid.y * N + gid.x;
    float sgn = (((gid.x + gid.y) & 1u) != 0u) ? -1.0 : 1.0;
    float h = g_fft_in_srv[idx].x * sgn * 80.0;
    float dx = g_fft_disp_x_srv[idx].x * sgn * g_oc_choppiness * 40.0;
    float dz = g_fft_disp_z_srv[idx].x * sgn * g_oc_choppiness * 40.0;
    float foam = saturate(abs(h) * 0.03 - g_oc_foam_threshold);
    g_ocean_out_uav[idx] = float4(h, dx, dz, foam);
}

// --- 5. Volumetric Clouds 3D Raymarch ---
cbuffer CloudsCB : register(b21) {
    float4 g_cl_alt_cov;  // x=base_alt, y=top_alt, z=coverage, w=enabled
    float4 g_cl_scat_wnd; // x=g_fwd, y=g_back, z=wind_offset, w=shadow_strength
};

static float CloudHash3(float3 p) {
    p = frac(p * 0.3183099 + 0.1);
    p *= 17.0;
    return frac(p.x * p.y * p.z * (p.x + p.y + p.z));
}

static float CloudNoise3(float3 x) {
    float3 i = floor(x);
    float3 f = frac(x);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = CloudHash3(i + float3(0, 0, 0));
    float n100 = CloudHash3(i + float3(1, 0, 0));
    float n010 = CloudHash3(i + float3(0, 1, 0));
    float n110 = CloudHash3(i + float3(1, 1, 0));
    float n001 = CloudHash3(i + float3(0, 0, 1));
    float n101 = CloudHash3(i + float3(1, 0, 1));
    float n011 = CloudHash3(i + float3(0, 1, 1));
    float n111 = CloudHash3(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);
    return lerp(nxy0, nxy1, f.z);
}

static float CloudFbm3(float3 p) {
    float v = 0.0;
    float a = 0.55;
    [unroll]
    for (int o = 0; o < 3; ++o) {
        v += a * CloudNoise3(p);
        p = p * 2.07 + float3(13.1, 7.7, 3.3);
        a *= 0.48;
    }
    return v;
}

float4 clouds_3d_ps(SkyVSOut input) : SV_Target {
    if (g_cl_alt_cov.w < 0.5) discard;
    float sd = g_depth_tex.SampleLevel(g_nearest_samp, input.uv, 0);
    if (sd < 0.9998) discard;
    float3 ro = g_frame.camera_pos.xyz;
    float3 rd = normalize(ReconstructWorldPos(input.uv, 0.999) - ro);
    float horizon_fade = smoothstep(0.03, 0.22, rd.z);
    if (horizon_fade <= 0.001) return float4(0, 0, 0, 0);
    float t0 = max((g_cl_alt_cov.x - ro.z) / max(rd.z, 0.02), 0.0);
    float t1 = max((g_cl_alt_cov.y - ro.z) / max(rd.z, 0.02), t0 + 1.0);
    float dt = min((t1 - t0) / 10.0, 22000.0);
    float trans = 1.0;
    float3 col = float3(0, 0, 0);
    float3 sun_dir = normalize(g_frame.sun_dir.xyz);
    float hg = lerp(0.75, 1.30, pow(saturate(dot(rd, sun_dir)), 4.0));
    float cov = clamp(g_cl_alt_cov.z, 0.0, 1.0);
    for (int i = 0; i < 10; ++i) {
        float h_frac = ((float)i + 0.5) / 10.0;
        float h_env = smoothstep(0.0, 0.25, h_frac) * smoothstep(1.0, 0.65, h_frac);
        float3 p = ro + rd * (t0 + ((float)i + 0.5) * dt);
        float n = CloudFbm3((p + float3(g_cl_scat_wnd.z, 0.0, 0.0)) * float3(0.000018, 0.000018, 0.000045));
        float d = saturate((n * h_env - (1.0 - cov) * 0.62) * 2.2);
        if (d > 0.005) {
            float a = 1.0 - exp(-d * 0.35);
            float3 light_col = lerp(g_frame.sky_color.rgb * 0.72, g_frame.sun_color.rgb * 1.15, h_frac * 0.7 + 0.3);
            col += trans * light_col * hg * a * 0.75;
            trans *= (1.0 - a);
            if (trans < 0.05) break;
        }
    }
    return float4(col * horizon_fade, saturate((1.0 - trans) * horizon_fade));
}

// --- 6. Spatial-Hashed Sparse Brick SDF GI + 5x5 A-Trous Bilateral Denoiser ---
struct GpuRadianceProbeHlsl {
    float4 pos_conf;
    float4 normal_oct;
    float4 sh_l0;
    float4 sh_l1_dir;
};

struct GpuProbeHashCellHlsl {
    uint start;
    uint count;
};

cbuffer SparseSdfCB : register(b22) {
    float4 g_ss_grid_min_voxel;
    int4   g_ss_brick_min_cnt;
    uint4  g_ss_brick_grid_dims;
    float4 g_ss_probe_params; // x=cell_size, y=probe_count, z=table_mask, w=enabled
};

cbuffer SparseAtrousCB : register(b26) {
    uint4 g_sa_params; // x=width, y=height, z=step_size, w=pad
};

StructuredBuffer<uint>                 g_ss_brick_table : register(t45);
StructuredBuffer<float>                g_ss_brick_pool  : register(t46);
StructuredBuffer<GpuRadianceProbeHlsl> g_ss_probes      : register(t47);
StructuredBuffer<GpuProbeHashCellHlsl> g_ss_hash_table  : register(t48);
StructuredBuffer<uint>                 g_ss_probe_idxs  : register(t49);
RWTexture2D<float4>                    g_ss_gi_out_uav  : register(u26);

static uint SparseHashCell(int3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u);
    return h & mask;
}

static float SampleSparseBrickSdf(float3 wp) {
    float vsz = max(g_ss_grid_min_voxel.w, 1.0);
    float3 gv = (wp - g_ss_grid_min_voxel.xyz) / vsz;
    int3 bi = int3(floor(gv * 0.125));
    if (any(bi < 0) || uint(bi.x) >= g_ss_brick_grid_dims.x ||
        uint(bi.y) >= g_ss_brick_grid_dims.y || uint(bi.z) >= g_ss_brick_grid_dims.z) {
        return vsz * 8.0;
    }
    uint fb = (uint(bi.z) * g_ss_brick_grid_dims.y + uint(bi.y)) * g_ss_brick_grid_dims.x + uint(bi.x);
    uint slot = g_ss_brick_table[fb];
    if (slot == 0xFFFFFFFFu) return vsz * 8.0;
    float3 lf = clamp(gv - float3(bi) * 8.0, 0.0, 6.999);
    uint3 l0 = uint3(lf);
    uint3 l1 = min(l0 + 1u, 7u);
    float3 f = frac(lf);
    uint base = slot * 512u;
    float c00 = lerp(g_ss_brick_pool[base + l0.z*64u + l0.y*8u + l0.x], g_ss_brick_pool[base + l0.z*64u + l0.y*8u + l1.x], f.x);
    float c10 = lerp(g_ss_brick_pool[base + l0.z*64u + l1.y*8u + l0.x], g_ss_brick_pool[base + l0.z*64u + l1.y*8u + l1.x], f.x);
    float c01 = lerp(g_ss_brick_pool[base + l1.z*64u + l0.y*8u + l0.x], g_ss_brick_pool[base + l1.z*64u + l0.y*8u + l1.x], f.x);
    float c11 = lerp(g_ss_brick_pool[base + l1.z*64u + l1.y*8u + l0.x], g_ss_brick_pool[base + l1.z*64u + l1.y*8u + l1.x], f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);
}

static float TraceSparseSdfPenumbra(float3 p0, float3 p1) {
    if (g_ss_brick_grid_dims.w == 0u) return 1.0;
    float3 delta = p1 - p0;
    float dist = length(delta);
    float vsz = max(g_ss_grid_min_voxel.w, 1.0);
    if (dist <= vsz * 0.75) return 1.0;
    float3 dir = delta / dist;
    float t = vsz * 0.55;
    float t_end = dist - vsz * 0.45;
    float vis = 1.0;
    for (int s = 0; s < 16; ++s) {
        if (t >= t_end) break;
        float d = SampleSparseBrickSdf(p0 + dir * t);
        if (d < -vsz * 0.25) return 0.0;
        float pen = saturate((d + vsz * 0.25) / max(t * 0.22 + vsz * 0.65, 1e-3));
        vis = min(vis, pen * pen * (3.0 - 2.0 * pen));
        if (vis <= 0.01) return 0.0;
        t += max(d * 0.85, vsz * 0.55);
    }
    return vis;
}

[numthreads(8, 8, 1)]
void sparse_sdf_gi_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_ss_gi_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    if (g_ss_probe_params.w < 0.5) {
        g_ss_gi_out_uav[gid.xy] = float4(0, 0, 0, 0);
        return;
    }
    float2 uv = (float2(gid.xy) + 0.5) / float2(w, h);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0.0);
    float4 nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0.0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        g_ss_gi_out_uav[gid.xy] = float4(0, 0, 0, 0);
        return;
    }
    float3 wp = ReconstructWorldPos(uv, d);
    float3 wn = normalize(nr.xyz * 2.0 - 1.0);
    float cell = max(g_ss_probe_params.x, 10.0);
    uint mask = max(uint(g_ss_probe_params.z), 1u);
    int3 c0 = int3(floor(wp / cell));
    float max_r = cell * 3.0;
    float max_r2 = max_r * max_r;
    float wsum = 0.0;
    float3 rsum = float3(0, 0, 0);
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint bucket = SparseHashCell(c0 + int3(dx, dy, dz), mask);
                GpuProbeHashCellHlsl hc = g_ss_hash_table[bucket];
                uint lim = min(hc.count, 16u);
                for (uint k = 0u; k < lim; ++k) {
                    GpuRadianceProbeHlsl pr = g_ss_probes[g_ss_probe_idxs[hc.start + k]];
                    float3 diff = wp - pr.pos_conf.xyz;
                    float d2 = dot(diff, diff);
                    if (d2 >= max_r2) continue;
                    float u = saturate(1.0 - sqrt(d2) / max_r);
                    float c1 = u * u * (3.0 - 2.0 * u); // C1 cubic falloff
                    float nw = smoothstep(0.05, 0.45, dot(wn, pr.normal_oct.xyz));
                    if (nw <= 1e-4) continue;
                    float vis = TraceSparseSdfPenumbra(wp + wn * 6.0, pr.pos_conf.xyz + pr.normal_oct.xyz * 6.0);
                    float wt = c1 * nw * vis * max(pr.pos_conf.w, 0.1);
                    rsum += max(pr.sh_l0.rgb, 0.0) * wt;
                    wsum += wt;
                }
            }
        }
    }
    float3 rad = (wsum > 1e-5) ? (rsum / max(wsum, 0.05)) : float3(0, 0, 0);
    g_ss_gi_out_uav[gid.xy] = float4(rad, (wsum > 1e-5) ? 1.0 : 0.0);
}

[numthreads(8, 8, 1)]
void sparse_gi_atrous_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_sa_params.x || gid.y >= g_sa_params.y) return;
    int2 c = int2(gid.xy);
    float2 inv_wh = 1.0 / max(float2(g_sa_params.x, g_sa_params.y), float2(1.0, 1.0));
    float2 cuv = (float2(c) + 0.5) * inv_wh;
    float4 c_gi = g_sa_gi_in_tex.Load(int3(c, 0));
    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, cuv, 0.0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, cuv, 0.0);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_ss_gi_out_uav[gid.xy] = c_gi;
        return;
    }
    float3 c_n = normalize(c_nr.xyz * 2.0 - 1.0);
    int step_sz = max(int(g_sa_params.z), 1);
    static const float kAtrous[5] = { 0.0625, 0.25, 0.375, 0.25, 0.0625 };
    float3 sum = float3(0, 0, 0);
    float wsum = 0.0;
    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            int2 p = clamp(c + int2(kx, ky) * step_sz, int2(0, 0), int2(g_sa_params.x - 1u, g_sa_params.y - 1u));
            float2 puv = (float2(p) + 0.5) * inv_wh;
            float4 s_gi = g_sa_gi_in_tex.Load(int3(p, 0));
            float s_d = g_depth_tex.SampleLevel(g_nearest_samp, puv, 0.0);
            float4 s_nr = g_normal_rough.SampleLevel(g_nearest_samp, puv, 0.0);
            float3 s_n = normalize(s_nr.xyz * 2.0 - 1.0 + float3(0, 0, 1e-5));
            float w_k = kAtrous[kx + 2] * kAtrous[ky + 2];
            float w_n = pow(saturate(dot(c_n, s_n)), 12.0);
            float w_d = exp(-abs(s_d - c_d) * 400.0);
            float w = w_k * w_n * w_d;
            sum += s_gi.rgb * w;
            wsum += w;
        }
    }
    g_ss_gi_out_uav[gid.xy] = (wsum > 1e-5) ? float4(sum / wsum, c_gi.a) : c_gi;
}

// --- 7. Wave 7/8 + Phase 4A Uber-Material VioVisBuf (Cluster LOD, Clear, SW Raster, 16x16 Feature Binning, 1024+ SM6.6 Bindless Shade) ---
struct VisBufDrawDescHlsl {
    float4x4 model;
    float4   base_color;
    float4   mat_params;          // x=metallic, y=roughness, z=wet/emissive, w=flags
    float4   bound_center_radius; // xyz=world bound center, w=world bound radius (<=0 falls back to meshlet sphere)
    uint4    mesh_offsets;        // x=vert_off, y=meshlet_off, z=mvert_off, w=mtri_off
    uint4    tex_indices;         // x=albedo_srv, y=normal_srv, z=mra_srv, w=material_feature_bitmask
    uint4    meshlet_range;       // x=local_meshlet_count, y=prefix_meshlet_start, z=draw_idx, w=packed(bit0=srgb, bits1..3=rough_pack, bits8..15=lod_count)
};

struct VisBufSwTaskHlsl {
    uint draw_idx;
    uint local_meshlet_idx;
    uint global_meshlet_idx;
    uint pad;
};

struct VisBufVertexHlsl {
    float4 pos_u;
    float4 norm_v;
    float4 color;
};

cbuffer VisBufCB : register(b23) {
    uint4    g_vb_dims_counts;     // x=w, y=h, z=sw_task_count, w=draw_count
    uint4    g_vb_tile_flags;      // x=tiles_x, y=tiles_y, z=cluster_light_cnt, w=flags (bit0=depth_res, bit1=spec_aa, bit2=tile_classify, bit3=sky_aerial, bit4=sc_gi)
    float4   g_vb_cam_pos;         // xyz=cam_pos, w=sun_intensity
    float4   g_vb_sun_dir;         // xyz=sun_dir, w=sky_intensity
    float4   g_vb_sun_col;
    float4   g_vb_sky_col;
    float4x4 g_vb_view_proj;
    float4   g_vb_frustum_planes[6]; // inward-pointing normalized world-space frustum planes
    uint4    g_vb_bindless_indices;  // x=draws_srv, y=tasks_srv, z=meshlets_srv, w=mverts_srv
    uint4    g_vb_bindless_indices2; // x=mtris_srv, y=verts_srv, z=max_tasks, w=total_candidate_meshlets
    float4   g_vb_proj_depth_params; // x=curr_sz, y=curr_near_eq, z=jitter_x, w=jitter_y
    float4   g_vb_eye_clip;          // exact curr_eye_clip for arbitrary projections
    float4   g_vb_lod_params;        // x=proj_y_scale, y=cluster_error_px, z=pad, w=pad
};

StructuredBuffer<VisBufDrawDescHlsl> g_vb_draws    : register(t51);
StructuredBuffer<VisBufSwTaskHlsl>   g_vb_tasks    : register(t52);
StructuredBuffer<GpuMeshlet>         g_vb_meshlets : register(t53);
StructuredBuffer<uint>               g_vb_mverts   : register(t54);
StructuredBuffer<uint>               g_vb_mtris    : register(t55);
StructuredBuffer<VisBufVertexHlsl>   g_vb_verts    : register(t56);
RWStructuredBuffer<uint>             g_vb_sw_depth : register(u27);
RWStructuredBuffer<uint>             g_vb_sw_vis   : register(u28);
RWStructuredBuffer<uint>             g_vb_tiles    : register(u29);
RWStructuredBuffer<uint>             g_vb_stats    : register(u30); // [0]=sw_tris, [1]=shaded_px, [2]=binned_tiles, [3]=feat_mask, [4]=empty_tiles, [5]=lod_selected
RWTexture2D<float4>                  g_vb_hdr_out  : register(u31);
RWStructuredBuffer<VisBufSwTaskHlsl> g_vb_tasks_out     : register(u39);
RWStructuredBuffer<uint>             g_vb_indirect_args : register(u40); // [0]=groups_x, [1]=1, [2]=1, [3]=culled_count

static float VisEdgeFn(float2 a, float2 b, float2 c) {
    return (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x);
}

[numthreads(64, 1, 1)]
void visbuf_build_tasks_cs(uint3 gid : SV_DispatchThreadID) {
    uint cand = gid.x;
    uint total_cands = g_vb_bindless_indices2.w;
    uint draw_count = g_vb_dims_counts.w;
    if (cand >= total_cands || draw_count == 0u) return;

    // Binary search g_vb_draws by prefix_meshlet_start (meshlet_range.y)
    uint lo = 0u;
    uint hi = draw_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (g_vb_draws[mid].meshlet_range.y <= cand) lo = mid;
        else hi = mid;
    }
    uint draw_idx = lo;
    VisBufDrawDescHlsl d = g_vb_draws[draw_idx];
    uint local_mid = cand - d.meshlet_range.y;
    if (local_mid >= d.meshlet_range.x) return;

    uint global_mid = d.mesh_offsets.y + local_mid;
    GpuMeshlet m = g_vb_meshlets[global_mid];

    // Transform bounding sphere into world space
    float3 wc = mul(d.model, float4(m.bound_center, 1.0)).xyz;
    float sx = length(float3(d.model[0][0], d.model[1][0], d.model[2][0]));
    float sy = length(float3(d.model[0][1], d.model[1][1], d.model[2][1]));
    float sz = length(float3(d.model[0][2], d.model[1][2], d.model[2][2]));
    float max_s = max(0.001, max(sx, max(sy, sz)));
    float wr = max(m.bound_radius * max_s, 1.0);

    // Phase 4A: Watertight draw-level screen-space cluster LOD error selection (r.VioVisBuf.ClusterErrorPx)
    uint lod_count = (d.meshlet_range.w >> 8u) & 0xFFu;
    uint ml_lod = m.lod_mat_packed & 0xFFFFu;
    bool lod_selected = true;
    if (lod_count > 1u && g_vb_lod_params.x > 0.0) {
        float lod_dist = (d.bound_center_radius.w > 0.0)
            ? max(length(d.bound_center_radius.xyz - g_vb_cam_pos.xyz) - d.bound_center_radius.w, 1.0)
            : max(length(wc - g_vb_cam_pos.xyz) - wr, 1.0);
        float err_px = (m.lod_error * max_s * g_vb_lod_params.x) / lod_dist;
        float parent_px = (m.parent_error >= 1e20) ? 1e30 : ((m.parent_error * max_s * g_vb_lod_params.x) / lod_dist);
        lod_selected = (err_px <= g_vb_lod_params.y && parent_px > g_vb_lod_params.y);
    } else {
        lod_selected = (ml_lod == 0u);
    }
    if (!lod_selected) {
        InterlockedAdd(g_vb_indirect_args[3], 1u);
        return;
    }
    InterlockedAdd(g_vb_stats[5], 1u);

    [unroll]
    for (int pi = 0; pi < 6; ++pi) {
        float4 pl = g_vb_frustum_planes[pi];
        if (dot(pl.xyz, wc) + pl.w < -wr) {
            InterlockedAdd(g_vb_indirect_args[3], 1u);
            return;
        }
    }

    uint slot = 0u;
    InterlockedAdd(g_vb_indirect_args[0], 1u, slot);
    if (slot < g_vb_bindless_indices2.z) {
        VisBufSwTaskHlsl t;
        t.draw_idx = draw_idx;
        t.local_meshlet_idx = local_mid;
        t.global_meshlet_idx = global_mid;
        t.pad = 0u;
        g_vb_tasks_out[slot] = t;
    }
}

[numthreads(16, 16, 1)]
void visbuf_clear_cs(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_vb_dims_counts.x || gid.y >= g_vb_dims_counts.y) return;
    uint pix = gid.y * g_vb_dims_counts.x + gid.x;
    g_vb_sw_depth[pix] = 0xFFFFFFFFu;
    g_vb_sw_vis[pix] = 0u;
}

groupshared uint s_vb_big_count;
groupshared uint s_vb_big_wrote;
groupshared uint s_vb_big_tris[128];

static void VisBufSwRasterImpl(uint tg_id, uint tid,
                               StructuredBuffer<VisBufDrawDescHlsl> draws_buf,
                               StructuredBuffer<VisBufSwTaskHlsl>   tasks_buf,
                               StructuredBuffer<GpuMeshlet>         meshlets_buf,
                               StructuredBuffer<uint>               mverts_buf,
                               StructuredBuffer<uint>               mtris_buf,
                               StructuredBuffer<VisBufVertexHlsl>   verts_buf) {
    uint max_tasks = g_vb_bindless_indices2.z;
    if (tg_id >= max_tasks) return;
    if (tid == 0u) s_vb_big_count = 0u;
    GroupMemoryBarrierWithGroupSync();

    VisBufSwTaskHlsl task = tasks_buf[tg_id];
    VisBufDrawDescHlsl d = draws_buf[task.draw_idx];
    GpuMeshlet m = meshlets_buf[task.global_meshlet_idx];
    float2 dim = float2(g_vb_dims_counts.x, g_vb_dims_counts.y);

    for (uint tri = tid; tri < m.triangle_count; tri += 64u) {
        uint tb = d.mesh_offsets.w + m.triangle_offset + tri * 3u;
        uint i0 = mtris_buf[tb + 0u];
        uint i1 = mtris_buf[tb + 1u];
        uint i2 = mtris_buf[tb + 2u];
        uint v0 = d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + i0];
        uint v1 = d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + i1];
        uint v2 = d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + i2];
        float3 rel0 = ComputeModelVertexCameraRelative(d.model, verts_buf[v0].pos_u.xyz, g_vb_cam_pos.xyz);
        float3 rel1 = ComputeModelVertexCameraRelative(d.model, verts_buf[v1].pos_u.xyz, g_vb_cam_pos.xyz);
        float3 rel2 = ComputeModelVertexCameraRelative(d.model, verts_buf[v2].pos_u.xyz, g_vb_cam_pos.xyz);
        float3 fn = cross(rel1 - rel0, rel2 - rel0);
        if (dot(fn, -rel0) <= 0.0) continue;

        float4 c0 = ProjectCameraRelativeOffset(rel0, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
        float4 c1 = ProjectCameraRelativeOffset(rel1, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
        float4 c2 = ProjectCameraRelativeOffset(rel2, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
        if (c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4) continue;
        c0.xy += g_vb_proj_depth_params.zw * c0.w;
        c1.xy += g_vb_proj_depth_params.zw * c1.w;
        c2.xy += g_vb_proj_depth_params.zw * c2.w;
        float3 ndc0 = c0.xyz / c0.w;
        float3 ndc1 = c1.xyz / c1.w;
        float3 ndc2 = c2.xyz / c2.w;
        float2 s0 = float2((ndc0.x * 0.5 + 0.5) * dim.x, (0.5 - ndc0.y * 0.5) * dim.y);
        float2 s1 = float2((ndc1.x * 0.5 + 0.5) * dim.x, (0.5 - ndc1.y * 0.5) * dim.y);
        float2 s2 = float2((ndc2.x * 0.5 + 0.5) * dim.x, (0.5 - ndc2.y * 0.5) * dim.y);
        float area = VisEdgeFn(s0, s1, s2);
        if (abs(area) < 1e-5) continue;
        float inv_a = 1.0 / area;

        int min_x = max(0, int(floor(min(s0.x, min(s1.x, s2.x)))));
        int max_x = min(int(g_vb_dims_counts.x) - 1, int(ceil(max(s0.x, max(s1.x, s2.x)))));
        int min_y = max(0, int(floor(min(s0.y, min(s1.y, s2.y)))));
        int max_y = min(int(g_vb_dims_counts.y) - 1, int(ceil(max(s0.y, max(s1.y, s2.y)))));
        if (min_x > max_x || min_y > max_y) continue;
        max_x = min(max_x, min_x + 127);
        max_y = min(max_y, min_y + 127);

        uint bw = uint(max_x - min_x + 1);
        uint bh = uint(max_y - min_y + 1);
        if (bw * bh > 128u) {
            uint slot = 0u;
            InterlockedAdd(s_vb_big_count, 1u, slot);
            if (slot < 128u) s_vb_big_tris[slot] = tri;
            continue;
        }

        uint vis_id = ((task.draw_idx + 1u) << 18u) | ((task.local_meshlet_idx & 0x7FFu) << 7u) | (tri & 0x7Fu);
        bool wrote = false;
        float2 p0 = float2(float(min_x) + 0.5, float(min_y) + 0.5);
        float w0_row = VisEdgeFn(s1, s2, p0) * inv_a;
        float w1_row = VisEdgeFn(s2, s0, p0) * inv_a;
        float w2_row = VisEdgeFn(s0, s1, p0) * inv_a;
        float dw0_dx = (s2.y - s1.y) * inv_a, dw0_dy = -(s2.x - s1.x) * inv_a;
        float dw1_dx = (s0.y - s2.y) * inv_a, dw1_dy = -(s0.x - s2.x) * inv_a;
        float dw2_dx = (s1.y - s0.y) * inv_a, dw2_dy = -(s1.x - s0.x) * inv_a;
        float dz_dx = dw0_dx * ndc0.z + dw1_dx * ndc1.z + dw2_dx * ndc2.z;
        float z_row = w0_row * ndc0.z + w1_row * ndc1.z + w2_row * ndc2.z;
        float dz_dy = dw0_dy * ndc0.z + dw1_dy * ndc1.z + dw2_dy * ndc2.z;
        for (int py = min_y; py <= max_y; ++py) {
            float w0 = w0_row;
            float w1 = w1_row;
            float w2 = w2_row;
            float z = z_row;
            uint row_base = uint(py) * g_vb_dims_counts.x;
            for (int px = min_x; px <= max_x; ++px) {
                if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && z >= 0.0 && z <= 1.0) {
                    uint dz = asuint((z == 0.0) ? 0.0 : z);
                    uint pix = row_base + uint(px);
                    if (dz < g_vb_sw_depth[pix]) {
                        uint prev = 0xFFFFFFFFu;
                        InterlockedMin(g_vb_sw_depth[pix], dz, prev);
                        if (dz < prev) {
                            g_vb_sw_vis[pix] = vis_id;
                            wrote = true;
                        }
                    }
                }
                w0 += dw0_dx;
                w1 += dw1_dx;
                w2 += dw2_dx;
                z  += dz_dx;
            }
            w0_row += dw0_dy;
            w1_row += dw1_dy;
            w2_row += dw2_dy;
            z_row  += dz_dy;
        }
        if (wrote) InterlockedAdd(g_vb_stats[0], 1u);
    }

    // Cooperative 64-thread workgroup rasterization for large triangles (bw * bh > 128)
    GroupMemoryBarrierWithGroupSync();
    uint big_n = min(s_vb_big_count, 128u);
    for (uint bi = 0u; bi < big_n; ++bi) {
        if (tid == 0u) s_vb_big_wrote = 0u;
        GroupMemoryBarrierWithGroupSync();
        uint tri = s_vb_big_tris[bi];
        uint tb = d.mesh_offsets.w + m.triangle_offset + tri * 3u;
        uint i0 = mtris_buf[tb + 0u];
        uint i1 = mtris_buf[tb + 1u];
        uint i2 = mtris_buf[tb + 2u];
        uint v0 = d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + i0];
        uint v1 = d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + i1];
        uint v2 = d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + i2];
        float3 rel0 = ComputeModelVertexCameraRelative(d.model, verts_buf[v0].pos_u.xyz, g_vb_cam_pos.xyz);
        float3 rel1 = ComputeModelVertexCameraRelative(d.model, verts_buf[v1].pos_u.xyz, g_vb_cam_pos.xyz);
        float3 rel2 = ComputeModelVertexCameraRelative(d.model, verts_buf[v2].pos_u.xyz, g_vb_cam_pos.xyz);
        float4 c0 = ProjectCameraRelativeOffset(rel0, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
        float4 c1 = ProjectCameraRelativeOffset(rel1, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
        float4 c2 = ProjectCameraRelativeOffset(rel2, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
        c0.xy += g_vb_proj_depth_params.zw * c0.w;
        c1.xy += g_vb_proj_depth_params.zw * c1.w;
        c2.xy += g_vb_proj_depth_params.zw * c2.w;
        float3 ndc0 = c0.xyz / c0.w;
        float3 ndc1 = c1.xyz / c1.w;
        float3 ndc2 = c2.xyz / c2.w;
        float2 s0 = float2((ndc0.x * 0.5 + 0.5) * dim.x, (0.5 - ndc0.y * 0.5) * dim.y);
        float2 s1 = float2((ndc1.x * 0.5 + 0.5) * dim.x, (0.5 - ndc1.y * 0.5) * dim.y);
        float2 s2 = float2((ndc2.x * 0.5 + 0.5) * dim.x, (0.5 - ndc2.y * 0.5) * dim.y);
        float inv_a = 1.0 / VisEdgeFn(s0, s1, s2);
        int min_x = max(0, int(floor(min(s0.x, min(s1.x, s2.x)))));
        int max_x = min(int(g_vb_dims_counts.x) - 1, int(ceil(max(s0.x, max(s1.x, s2.x)))));
        int min_y = max(0, int(floor(min(s0.y, min(s1.y, s2.y)))));
        int max_y = min(int(g_vb_dims_counts.y) - 1, int(ceil(max(s0.y, max(s1.y, s2.y)))));
        max_x = min(max_x, min_x + 127);
        max_y = min(max_y, min_y + 127);
        uint bw = uint(max_x - min_x + 1);
        uint bh = uint(max_y - min_y + 1);
        uint total_px = bw * bh;
        uint vis_id = ((task.draw_idx + 1u) << 18u) | ((task.local_meshlet_idx & 0x7FFu) << 7u) | (tri & 0x7Fu);
        bool lane_wrote = false;
        for (uint pi = tid; pi < total_px; pi += 64u) {
            int px = min_x + int(pi % bw);
            int py = min_y + int(pi / bw);
            float2 p = float2(float(px) + 0.5, float(py) + 0.5);
            float w0 = VisEdgeFn(s1, s2, p) * inv_a;
            float w1 = VisEdgeFn(s2, s0, p) * inv_a;
            float w2 = VisEdgeFn(s0, s1, p) * inv_a;
            if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
                float z = w0 * ndc0.z + w1 * ndc1.z + w2 * ndc2.z;
                if (z >= 0.0 && z <= 1.0) {
                    uint dz = asuint((z == 0.0) ? 0.0 : z);
                    uint pix = uint(py) * g_vb_dims_counts.x + uint(px);
                    if (dz < g_vb_sw_depth[pix]) {
                        uint prev = 0xFFFFFFFFu;
                        InterlockedMin(g_vb_sw_depth[pix], dz, prev);
                        if (dz < prev) {
                            g_vb_sw_vis[pix] = vis_id;
                            lane_wrote = true;
                        }
                    }
                }
            }
        }
        if (lane_wrote) InterlockedOr(s_vb_big_wrote, 1u);
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u && s_vb_big_wrote != 0u) InterlockedAdd(g_vb_stats[0], 1u);
    }
}

[numthreads(64, 1, 1)]
void visbuf_sw_raster_cs(uint3 wg : SV_GroupID, uint tid : SV_GroupIndex) {
    if (g_vb_dims_counts.z > 0u && wg.x >= g_vb_dims_counts.z) return;
    VisBufSwRasterImpl(wg.x, tid, g_vb_draws, g_vb_tasks, g_vb_meshlets, g_vb_mverts, g_vb_mtris, g_vb_verts);
}

groupshared uint s_vb_tile_mask;

[numthreads(16, 16, 1)]
void visbuf_classify_cs(uint3 gid : SV_DispatchThreadID, uint3 wg : SV_GroupID, uint tid : SV_GroupIndex) {
    if (tid == 0u) s_vb_tile_mask = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (gid.x < g_vb_dims_counts.x && gid.y < g_vb_dims_counts.y) {
        uint vis_id = g_vb_sw_vis[gid.y * g_vb_dims_counts.x + gid.x];
        if (vis_id != 0u) {
            uint draw_idx = (vis_id >> 18u) - 1u;
            if (draw_idx < g_vb_dims_counts.w) {
                uint feat = g_vb_draws[draw_idx].tex_indices.w | 1u;
                if ((g_vb_tile_flags.w & 8u) != 0u)  feat |= (1u << 5u);
                if ((g_vb_tile_flags.w & 16u) != 0u) feat |= (1u << 6u);
                InterlockedOr(s_vb_tile_mask, feat);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u && wg.x < g_vb_tile_flags.x && wg.y < g_vb_tile_flags.y) {
        g_vb_tiles[wg.y * g_vb_tile_flags.x + wg.x] = s_vb_tile_mask;
        if (s_vb_tile_mask != 0u) {
            InterlockedAdd(g_vb_stats[2], 1u);
            InterlockedOr(g_vb_stats[3], s_vb_tile_mask);
        } else {
            InterlockedAdd(g_vb_stats[4], 1u);
        }
    }
}

static void VisBufShadeImpl(uint3 gid,
                            StructuredBuffer<VisBufDrawDescHlsl> draws_buf,
                            StructuredBuffer<GpuMeshlet>         meshlets_buf,
                            StructuredBuffer<uint>               mverts_buf,
                            StructuredBuffer<uint>               mtris_buf,
                            StructuredBuffer<VisBufVertexHlsl>   verts_buf,
                            bool use_bindless_albedo) {
    if (gid.x >= g_vb_dims_counts.x || gid.y >= g_vb_dims_counts.y) return;
    if ((g_vb_tile_flags.w & 4u) != 0u) {
        uint tx = min(gid.x >> 4u, max(g_vb_tile_flags.x, 1u) - 1u);
        uint ty = min(gid.y >> 4u, max(g_vb_tile_flags.y, 1u) - 1u);
        if (g_vb_tiles[ty * g_vb_tile_flags.x + tx] == 0u) return;
    }
    uint pix = gid.y * g_vb_dims_counts.x + gid.x;
    uint vis_id = g_vb_sw_vis[pix];
    if (vis_id == 0u) return;

    uint draw_idx = (vis_id >> 18u) - 1u;
    uint local_mid = (vis_id >> 7u) & 0x7FFu;
    uint tri_idx = vis_id & 0x7Fu;
    if (draw_idx >= g_vb_dims_counts.w) return;

    VisBufDrawDescHlsl d = draws_buf[draw_idx];
    GpuMeshlet m = meshlets_buf[d.mesh_offsets.y + local_mid];
    if (tri_idx >= m.triangle_count) return;

    uint tb = d.mesh_offsets.w + m.triangle_offset + tri_idx * 3u;
    VisBufVertexHlsl gv0 = verts_buf[d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + mtris_buf[tb + 0u]]];
    VisBufVertexHlsl gv1 = verts_buf[d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + mtris_buf[tb + 1u]]];
    VisBufVertexHlsl gv2 = verts_buf[d.mesh_offsets.x + mverts_buf[d.mesh_offsets.z + m.vertex_offset + mtris_buf[tb + 2u]]];

    float3 rel0 = ComputeModelVertexCameraRelative(d.model, gv0.pos_u.xyz, g_vb_cam_pos.xyz);
    float3 rel1 = ComputeModelVertexCameraRelative(d.model, gv1.pos_u.xyz, g_vb_cam_pos.xyz);
    float3 rel2 = ComputeModelVertexCameraRelative(d.model, gv2.pos_u.xyz, g_vb_cam_pos.xyz);
    float4 c0 = ProjectCameraRelativeOffset(rel0, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
    float4 c1 = ProjectCameraRelativeOffset(rel1, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
    float4 c2 = ProjectCameraRelativeOffset(rel2, g_vb_view_proj, g_vb_proj_depth_params.x, g_vb_proj_depth_params.y, g_vb_eye_clip);
    c0.xy += g_vb_proj_depth_params.zw * c0.w;
    c1.xy += g_vb_proj_depth_params.zw * c1.w;
    c2.xy += g_vb_proj_depth_params.zw * c2.w;
    float2 dim = float2(g_vb_dims_counts.x, g_vb_dims_counts.y);
    float2 s0 = float2((c0.x / max(c0.w, 1e-4) * 0.5 + 0.5) * dim.x, (0.5 - c0.y / max(c0.w, 1e-4) * 0.5) * dim.y);
    float2 s1 = float2((c1.x / max(c1.w, 1e-4) * 0.5 + 0.5) * dim.x, (0.5 - c1.y / max(c1.w, 1e-4) * 0.5) * dim.y);
    float2 s2 = float2((c2.x / max(c2.w, 1e-4) * 0.5 + 0.5) * dim.x, (0.5 - c2.y / max(c2.w, 1e-4) * 0.5) * dim.y);
    float2 p = float2(gid.xy) + 0.5;
    float area = VisEdgeFn(s0, s1, s2);
    float3 bary = float3(0.3333, 0.3333, 0.3333);
    float3 dbary_dx = float3(0.0, 0.0, 0.0);
    float3 dbary_dy = float3(0.0, 0.0, 0.0);
    if (abs(area) > 1e-5) {
        float inv_a = 1.0 / area;
        float rw0 = 1.0 / max(c0.w, 1e-4);
        float rw1 = 1.0 / max(c1.w, 1e-4);
        float rw2 = 1.0 / max(c2.w, 1e-4);
        float iw0 = saturate(VisEdgeFn(s1, s2, p) * inv_a) * rw0;
        float iw1 = saturate(VisEdgeFn(s2, s0, p) * inv_a) * rw1;
        float iw2 = saturate(VisEdgeFn(s0, s1, p) * inv_a) * rw2;
        float inv_ws = 1.0 / max(iw0 + iw1 + iw2, 1e-6);
        bary = float3(iw0, iw1, iw2) * inv_ws;
        float3 db_dx_s = float3(s2.y - s1.y, s0.y - s2.y, s1.y - s0.y) * inv_a;
        float3 db_dy_s = float3(s1.x - s2.x, s2.x - s0.x, s0.x - s1.x) * inv_a;
        float3 diw_dx = float3(db_dx_s.x * rw0, db_dx_s.y * rw1, db_dx_s.z * rw2);
        float3 diw_dy = float3(db_dy_s.x * rw0, db_dy_s.y * rw1, db_dy_s.z * rw2);
        dbary_dx = (diw_dx - bary * (diw_dx.x + diw_dx.y + diw_dx.z)) * inv_ws;
        dbary_dy = (diw_dy - bary * (diw_dy.x + diw_dy.y + diw_dy.z)) * inv_ws;
    }

    float3 rel_p = rel0 * bary.x + rel1 * bary.y + rel2 * bary.z;
    float3 dwp_dx = rel0 * dbary_dx.x + rel1 * dbary_dx.y + rel2 * dbary_dx.z;
    float3 dwp_dy = rel0 * dbary_dy.x + rel1 * dbary_dy.y + rel2 * dbary_dy.z;
    float2 uv0 = float2(gv0.pos_u.w, gv0.norm_v.w);
    float2 uv1 = float2(gv1.pos_u.w, gv1.norm_v.w);
    float2 uv2 = float2(gv2.pos_u.w, gv2.norm_v.w);
    float2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    float2 duv_dx = uv0 * dbary_dx.x + uv1 * dbary_dx.y + uv2 * dbary_dx.z;
    float2 duv_dy = uv0 * dbary_dy.x + uv1 * dbary_dy.y + uv2 * dbary_dy.z;

    float3 ln = normalize(gv0.norm_v.xyz * bary.x + gv1.norm_v.xyz * bary.y + gv2.norm_v.xyz * bary.z + float3(0, 0, 1e-5));
    float3 wn_raw = TransformNormalCofactor(d.model, ln) + float3(0, 0, 1e-5);
    float wn_len = max(length(wn_raw), 1e-5);
    float3 wn = wn_raw / wn_len;
    float3 dwn_dx = TransformNormalCofactor(d.model, gv0.norm_v.xyz * dbary_dx.x + gv1.norm_v.xyz * dbary_dx.y + gv2.norm_v.xyz * dbary_dx.z) / wn_len;
    float3 dwn_dy = TransformNormalCofactor(d.model, gv0.norm_v.xyz * dbary_dy.x + gv1.norm_v.xyz * dbary_dy.y + gv2.norm_v.xyz * dbary_dy.z) / wn_len;
    dwn_dx -= wn * dot(dwn_dx, wn);
    dwn_dy -= wn * dot(dwn_dy, wn);

    const bool vb_spec_aa = ((g_vb_tile_flags.w & 2u) != 0u);
    float3 vc = pow(saturate(gv0.color.rgb * bary.x + gv1.color.rgb * bary.y + gv2.color.rgb * bary.z), 2.2);
    float3 albedo = d.base_color.rgb * vc;
    float metallic = saturate(d.mat_params.x);
    float rough = clamp(d.mat_params.y, 0.05, 1.0);
    float mat_ao = 1.0;

#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR > 6 || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 6))
    if (use_bindless_albedo) {
        if (d.tex_indices.y > 0u) {
            Texture2D<float4> normTex = ResourceDescriptorHeap[NonUniformResourceIndex(d.tex_indices.y)];
            float3 raw_n = normTex.SampleGrad(g_linear_samp, uv, duv_dx, duv_dy).xyz;
            float3 map_n = raw_n * 2.0 - 1.0;
            if (raw_n.z < 0.05) map_n.z = sqrt(saturate(1.0 - dot(map_n.xy, map_n.xy)));
            map_n.z = max(map_n.z, 0.15);
            float3 dp2perp = cross(dwp_dy, wn);
            float3 dp1perp = cross(wn, dwp_dx);
            float3 T = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
            float3 B = dp2perp * duv_dx.y + dp1perp * duv_dy.y;
            float max_tb = max(dot(T, T), dot(B, B));
            if (max_tb > 1e-10) {
                float invmax = rsqrt(max_tb);
                float3 Tn = T * invmax;
                float3 Bn = B * invmax;
                wn = normalize(Tn * map_n.x + Bn * map_n.y + wn * map_n.z);
            }
        }
        if (d.tex_indices.x > 0u) {
            Texture2D<float4> albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(d.tex_indices.x)];
            float3 ts = albedoTex.SampleGrad(g_linear_samp, uv, duv_dx, duv_dy).rgb;
            bool is_hw_srgb = ((d.meshlet_range.w & 1u) != 0u);
            albedo *= is_hw_srgb ? ts : pow(saturate(ts), 2.2);
        }
        uint rmode = (d.meshlet_range.w >> 1u) & 7u;
        if (d.tex_indices.z > 0u && rmode > 0u) {
            Texture2D<float4> mraTex = ResourceDescriptorHeap[NonUniformResourceIndex(d.tex_indices.z)];
            float4 ms = mraTex.SampleGrad(g_linear_samp, uv, duv_dx, duv_dy);
            if (rmode == 1u) { rough = clamp(ms.g, 0.04, 1.0); }
            else if (rmode == 2u) { metallic = saturate(ms.r); rough = clamp(ms.g, 0.04, 1.0); mat_ao = saturate(ms.b); }
            else if (rmode == 3u) { mat_ao = saturate(ms.r); rough = clamp(ms.g, 0.04, 1.0); metallic = saturate(ms.b); }
            else if (rmode == 4u) { rough = clamp(ms.r, 0.04, 1.0); metallic = saturate(ms.g); }
            else { rough = clamp(ms.g * rough, 0.04, 1.0); metallic = saturate(ms.b * metallic); }
        }
    }
#else
    (void)use_bindless_albedo;
    (void)dwp_dx; (void)dwp_dy; (void)uv; (void)duv_dx; (void)duv_dy;
#endif
    albedo *= lerp(1.0, mat_ao, 0.55);
    rough = ApplyGeometricSpecularAAAnalytic(dwn_dx, dwn_dy, rough, vb_spec_aa);
    float3 V = normalize(-rel_p);
    float3 L = normalize(g_vb_sun_dir.xyz);
    float3 H = normalize(V + L);
    float ndl = max(dot(wn, L), 0.0);
    float ndv = max(dot(wn, V), 1e-4);
    float ndh = max(dot(wn, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float D = D_GGX(ndh, rough);
    float G = G_Smith(ndv, ndl, rough);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
    float3 kD = (1.0 - F) * (1.0 - metallic);
    float3 direct = (kD * albedo / 3.14159265 + spec) * g_vb_sun_col.rgb * g_vb_cam_pos.w * ndl;
    float3 ambient = albedo * g_vb_sky_col.rgb * (g_vb_sun_dir.w * 0.25);
    float3 emissive = albedo * max(d.mat_params.z, 0.0);
    g_vb_hdr_out[gid.xy] = float4(direct + ambient + emissive, 1.0);
    InterlockedAdd(g_vb_stats[1], 1u);
}

[numthreads(16, 16, 1)]
void visbuf_shade_cs(uint3 gid : SV_DispatchThreadID) {
    VisBufShadeImpl(gid, g_vb_draws, g_vb_meshlets, g_vb_mverts, g_vb_mtris, g_vb_verts, false);
}

#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR > 6 || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 6))
[numthreads(64, 1, 1)]
void visbuf_sw_raster_sm66_cs(uint3 wg : SV_GroupID, uint tid : SV_GroupIndex) {
    if (g_vb_dims_counts.z > 0u && wg.x >= g_vb_dims_counts.z) return;
    StructuredBuffer<VisBufDrawDescHlsl> b_draws    = ResourceDescriptorHeap[g_vb_bindless_indices.x];
    StructuredBuffer<VisBufSwTaskHlsl>   b_tasks    = ResourceDescriptorHeap[g_vb_bindless_indices.y];
    StructuredBuffer<GpuMeshlet>         b_meshlets = ResourceDescriptorHeap[g_vb_bindless_indices.z];
    StructuredBuffer<uint>               b_mverts   = ResourceDescriptorHeap[g_vb_bindless_indices.w];
    StructuredBuffer<uint>               b_mtris    = ResourceDescriptorHeap[g_vb_bindless_indices2.x];
    StructuredBuffer<VisBufVertexHlsl>   b_verts    = ResourceDescriptorHeap[g_vb_bindless_indices2.y];
    VisBufSwRasterImpl(wg.x, tid, b_draws, b_tasks, b_meshlets, b_mverts, b_mtris, b_verts);
}

[numthreads(16, 16, 1)]
void visbuf_shade_sm66_cs(uint3 gid : SV_DispatchThreadID) {
    StructuredBuffer<VisBufDrawDescHlsl> b_draws    = ResourceDescriptorHeap[g_vb_bindless_indices.x];
    StructuredBuffer<GpuMeshlet>         b_meshlets = ResourceDescriptorHeap[g_vb_bindless_indices.z];
    StructuredBuffer<uint>               b_mverts   = ResourceDescriptorHeap[g_vb_bindless_indices.w];
    StructuredBuffer<uint>               b_mtris    = ResourceDescriptorHeap[g_vb_bindless_indices2.x];
    StructuredBuffer<VisBufVertexHlsl>   b_verts    = ResourceDescriptorHeap[g_vb_bindless_indices2.y];
    VisBufShadeImpl(gid, b_draws, b_meshlets, b_mverts, b_mtris, b_verts, true);
}
#endif

// --- 8. Wave 7/8 Live GPU XPBD Cloth & Groom Hair Compute Solvers ---
struct ClothParticleHlsl {
    float4 pos_invmass;
    float4 prev_pos_pad;
};

struct ClothConstraintHlsl {
    uint  i0;
    uint  i1;
    float rest_len;
    float compliance;
};

struct HairPointHlsl {
    float4 pos_invmass;
    float4 prev_pos_restlen;
};

cbuffer ClothHairCB : register(b24) {
    float4 g_ch_gravity_dt; // xyz=gravity, w=dt
    float4 g_ch_wind_param; // xyz=wind, w=time_s (cloth) or rest_stiff (hair)
    float4 g_ch_sphere_col; // xyz=center, w=radius
    uint4  g_ch_counts;     // cloth: (pts, constrs, iters, flags) / hair: (strands, pps, iters, time_ms)
};

RWStructuredBuffer<ClothParticleHlsl>   g_cloth_particles : register(u32);
StructuredBuffer<ClothConstraintHlsl>   g_cloth_constrs   : register(t57);
RWStructuredBuffer<int>                 g_cloth_corr      : register(u33);
StructuredBuffer<HairPointHlsl>         g_hair_rest       : register(t58);
RWStructuredBuffer<HairPointHlsl>       g_hair_pts        : register(u34);

[numthreads(64, 1, 1)]
void cloth_predict_cs(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= g_ch_counts.x) return;
    g_cloth_corr[i * 4u + 0u] = 0;
    g_cloth_corr[i * 4u + 1u] = 0;
    g_cloth_corr[i * 4u + 2u] = 0;
    g_cloth_corr[i * 4u + 3u] = 0;
    ClothParticleHlsl p = g_cloth_particles[i];
    if (p.pos_invmass.w <= 0.0) return;
    float dt = max(g_ch_gravity_dt.w, 1e-4);
    float3 pos = p.pos_invmass.xyz;
    float3 prev = p.prev_pos_pad.xyz;
    float damp = clamp(1.0 - max(p.prev_pos_pad.w, 0.005), 0.90, 0.999);
    float3 vel = (pos - prev) * damp;
    float t = g_ch_wind_param.w;
    float wmag = length(g_ch_wind_param.xyz);
    float gust = 0.78 + 0.32 * sin(t * 3.1 + pos.x * 0.04 + pos.z * 0.03);
    float3 curl_w = float3(
        cos(t * 3.7 + pos.y * 0.055),
        sin(t * 2.9 + pos.z * 0.055),
        sin(t * 4.1 + pos.x * 0.045) * 0.5) * (wmag * 0.22);
    p.prev_pos_pad.xyz = pos;
    p.pos_invmass.xyz = pos + vel + (g_ch_gravity_dt.xyz + g_ch_wind_param.xyz * gust + curl_w) * (dt * dt);
    g_cloth_particles[i] = p;
}

[numthreads(64, 1, 1)]
void cloth_solve_cs(uint3 gid : SV_DispatchThreadID) {
    uint ci = gid.x;
    if (ci >= g_ch_counts.y) return;
    ClothConstraintHlsl c = g_cloth_constrs[ci];
    if (c.i0 >= g_ch_counts.x || c.i1 >= g_ch_counts.x) return;
    float4 p0 = g_cloth_particles[c.i0].pos_invmass;
    float4 p1 = g_cloth_particles[c.i1].pos_invmass;
    float w0 = p0.w, w1 = p1.w, wsum = w0 + w1;
    if (wsum <= 1e-8) return;
    float3 diff = p0.xyz - p1.xyz;
    float len = length(diff);
    if (len <= 1e-6) return;
    float dt = max(g_ch_gravity_dt.w, 1e-4);
    float alpha = c.compliance / (dt * dt);
    float dlambda = -(len - c.rest_len) / (wsum + alpha);
    float3 dir = diff / len;
    float3 dp0 = dir * (dlambda * w0);
    float3 dp1 = -dir * (dlambda * w1);
    const float kFix = 1024.0;
    if (w0 > 0.0) {
        InterlockedAdd(g_cloth_corr[c.i0 * 4u + 0u], int(round(dp0.x * kFix)));
        InterlockedAdd(g_cloth_corr[c.i0 * 4u + 1u], int(round(dp0.y * kFix)));
        InterlockedAdd(g_cloth_corr[c.i0 * 4u + 2u], int(round(dp0.z * kFix)));
        InterlockedAdd(g_cloth_corr[c.i0 * 4u + 3u], 1);
    }
    if (w1 > 0.0) {
        InterlockedAdd(g_cloth_corr[c.i1 * 4u + 0u], int(round(dp1.x * kFix)));
        InterlockedAdd(g_cloth_corr[c.i1 * 4u + 1u], int(round(dp1.y * kFix)));
        InterlockedAdd(g_cloth_corr[c.i1 * 4u + 2u], int(round(dp1.z * kFix)));
        InterlockedAdd(g_cloth_corr[c.i1 * 4u + 3u], 1);
    }
}

[numthreads(64, 1, 1)]
void cloth_apply_cs(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= g_ch_counts.x) return;
    int cx = g_cloth_corr[i * 4u + 0u];
    int cy = g_cloth_corr[i * 4u + 1u];
    int cz = g_cloth_corr[i * 4u + 2u];
    int cnt = g_cloth_corr[i * 4u + 3u];
    g_cloth_corr[i * 4u + 0u] = 0;
    g_cloth_corr[i * 4u + 1u] = 0;
    g_cloth_corr[i * 4u + 2u] = 0;
    g_cloth_corr[i * 4u + 3u] = 0;
    ClothParticleHlsl p = g_cloth_particles[i];
    if (p.pos_invmass.w <= 0.0) return;
    float3 pos = p.pos_invmass.xyz;
    float3 prev = p.prev_pos_pad.xyz;
    if (cnt > 0) pos += float3(cx, cy, cz) * (1.42 / (1024.0 * float(cnt)));
    if (g_ch_sphere_col.w > 0.0) {
        float3 to_p = pos - g_ch_sphere_col.xyz;
        float dist = length(to_p);
        float min_r = g_ch_sphere_col.w + 0.25;
        if (dist < min_r) {
            float3 n = (dist > 1e-5) ? (to_p / dist) : float3(0, 0, 1);
            float pen = min_r - dist;
            pos = g_ch_sphere_col.xyz + n * min_r;
            float3 disp = pos - prev;
            float3 tang = disp - n * dot(disp, n);
            float tlen = length(tang);
            if (tlen > 1e-5) pos -= tang * min(1.0, (0.35 * pen) / tlen);
        }
    }
    if ((g_ch_counts.w & 1u) != 0u && pos.z < 0.0) {
        float pen = -pos.z;
        pos.z = 0.0;
        float2 tang = pos.xy - prev.xy;
        float tlen = length(tang);
        if (tlen > 1e-5) pos.xy -= tang * min(1.0, (0.35 * pen) / tlen);
    }
    p.pos_invmass.xyz = pos;
    g_cloth_particles[i] = p;
}

[numthreads(64, 1, 1)]
void hair_sim_cs(uint3 gid : SV_DispatchThreadID) {
    uint sid = gid.x;
    if (sid >= g_ch_counts.x) return;
    uint pps = g_ch_counts.y;
    if (pps < 2u) return;
    uint base = sid * pps;
    float dt = max(g_ch_gravity_dt.w, 1e-4);
    float t = float(g_ch_counts.w) * 0.001;
    float rest_stiff = clamp(g_ch_wind_param.w, 0.0, 0.85);
    float wind_mag = length(g_ch_wind_param.xyz);
    float inv_pps = 1.0 / max(float(pps - 1u), 1.0);
    g_hair_pts[base].pos_invmass.xyz = g_hair_rest[base].pos_invmass.xyz;
    g_hair_pts[base].prev_pos_restlen.xyz = g_hair_rest[base].pos_invmass.xyz;
    for (uint j = 1u; j < pps; ++j) {
        HairPointHlsl p = g_hair_pts[base + j];
        if (p.pos_invmass.w <= 0.0) continue;
        float3 pos = p.pos_invmass.xyz;
        float3 prev = p.prev_pos_restlen.xyz;
        float3 rest = g_hair_rest[base + j].pos_invmass.xyz;
        float frac = float(j) * inv_pps;
        float3 vel = (pos - prev) * 0.96;
        float phase = t * 4.2 + float(sid) * 0.37 + float(j) * 0.5;
        float3 curl_w = float3(
            cos(phase * 1.13 + pos.y * 0.06),
            sin(phase * 0.91 + pos.z * 0.06),
            sin(phase * 1.37 + pos.x * 0.05) * 0.45) * (wind_mag * 0.20 * frac);
        float3 wf = g_ch_wind_param.xyz * (0.78 + 0.30 * sin(phase)) + curl_w;
        float3 next_p = lerp(pos + vel + (g_ch_gravity_dt.xyz + wf) * (dt * dt), rest, rest_stiff * (1.0 - 0.55 * frac) * 0.14);
        p.prev_pos_restlen.xyz = pos;
        p.pos_invmass.xyz = next_p;
        g_hair_pts[base + j] = p;
    }
    // Dynamic Follow-The-Leader (FTL) with Müller velocity correction damping + curvature bending
    uint ftl_passes = (g_ch_sphere_col.w > 0.0) ? 2u : 1u;
    float bend_alpha = clamp(rest_stiff * 0.20, 0.0, 0.20);
    for (uint pass = 0u; pass < ftl_passes; ++pass) {
        for (uint j = 1u; j < pps; ++j) {
            float3 p_prev = g_hair_pts[base + j - 1u].pos_invmass.xyz;
            float3 p_old = g_hair_pts[base + j].pos_invmass.xyz;
            float rlen = max(g_hair_pts[base + j].prev_pos_restlen.w, 0.25);
            float3 d = p_old - p_prev;
            if (pass == 0u && bend_alpha > 1e-4) {
                float3 rd = g_hair_rest[base + j].pos_invmass.xyz - g_hair_rest[base + j - 1u].pos_invmass.xyz;
                d = lerp(d, rd, bend_alpha * (1.0 - 0.5 * float(j) * inv_pps));
            }
            float len = length(d);
            float3 p_ftl = (len > 1e-5) ? (p_prev + d * (rlen / len)) : (p_prev + float3(0, 0, -rlen));
            float3 p_cur = p_ftl;
            if (g_ch_sphere_col.w > 0.0) {
                float3 to_p = p_cur - g_ch_sphere_col.xyz;
                float dist = length(to_p);
                float min_r = g_ch_sphere_col.w + 0.2;
                if (dist < min_r) {
                    float3 n = (dist > 1e-5) ? (to_p / dist) : float3(0, 0, 1);
                    p_cur = g_ch_sphere_col.xyz + n * min_r;
                }
            }
            g_hair_pts[base + j].pos_invmass.xyz = p_cur;
            if (pass == 0u && j > 1u) {
                g_hair_pts[base + j - 1u].prev_pos_restlen.xyz += (p_ftl - p_old) * 0.70;
            }
        }
    }
}

// --- 9. 2x2 Diagnostic G-Buffer Contact Sheet ---
Texture2D<float4>   g_cs_color_tex  : register(t59);
RWTexture2D<float4> g_cs_sheet_uav  : register(u35);

[numthreads(8, 8, 1)]
void gbuffer_contact_sheet_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_cs_sheet_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;
    uint hw = max(w / 2u, 1u);
    uint hh = max(h / 2u, 1u);
    bool right = (gid.x >= hw);
    bool bot = (gid.y >= hh);
    uint2 local_px = uint2(right ? (gid.x - hw) : gid.x, bot ? (gid.y - hh) : gid.y);
    float2 uv = (float2(local_px) + 0.5) / float2(hw, hh);
    float4 out_col = float4(0, 0, 0, 1);
    if (!right && !bot) {
        out_col = g_cs_color_tex.SampleLevel(g_clamp_linear_samp, uv, 0.0);
    } else if (right && !bot) {
        out_col = float4(g_normal_rough.SampleLevel(g_nearest_samp, uv, 0.0).rgb, 1.0);
    } else if (!right && bot) {
        float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0.0);
        float vis_d = saturate(pow(1.0 - d, 0.35));
        out_col = float4(vis_d, vis_d, vis_d, 1.0);
    } else {
        float2 vel = g_motion_tex.SampleLevel(g_nearest_samp, uv, 0.0);
        out_col = float4(saturate(abs(vel.x) * 20.0), saturate(abs(vel.y) * 20.0), 0.15, 1.0);
    }
    g_cs_sheet_uav[gid.xy] = out_col;
}

// ============================================================================
// Phase 1: DX12 Hardware RT Soft Area Sun Shadows + ReSTIR Direct Illumination
// (Synced 1:1 with ooo_metal.metal: IGN cone sun shadows, blocker-adaptive
// contact hardening, Point/Spot/Rect/Emissive temporal+spatial ReSTIR DI!)
// ============================================================================
cbuffer RtDirectParamsCB : register(b29) {
    uint4  g_rt_direct_u0; // x=frame_counter, y=light_count_or_tan_bits, z=flags_or_reset, w=temporal_or_radius
    float4 g_rt_direct_f0; // x=sun_tan_half_angle, y=fade_start_cm, z=fade_end_cm, w=unused
};

RWTexture2D<float2> g_rt_sun_raw_uav    : register(u41);
RWTexture2D<float4> g_restir_di_res_uav : register(u42);
RWTexture2D<float4> g_restir_di_out_uav : register(u43);

static float RtIgnNoiseDX12(float2 p, uint frame_idx) {
    float2 q = p + float2(float(frame_idx & 63u) * 5.588238, float(frame_idx & 63u) * 3.719147);
    return frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
}

[numthreads(8, 8, 1)]
void rt_soft_sun_shadow_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_rt_sun_raw_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float3 sun_dir_rad = g_sun_direct_srv.Load(int3(gid.xy, 0)).rgb;
    if (dot(sun_dir_rad, float3(1.0, 1.0, 1.0)) <= 1e-5) {
        // Non-sunlit sentinel (-2.0): prevents bilateral denoise taps from bleeding lit=1.0 into shadowed terminators!
        g_rt_sun_raw_uav[gid.xy] = float2(-2.0, 0.0);
        return;
    }

    bool temporal_on = (g_rt_direct_u0.w != 0u);
    uint seed_f = temporal_on ? g_rt_direct_u0.x : 0u;
    if (temporal_on && (((gid.x + gid.y + seed_f) & 1u) != 0u)) {
        g_rt_sun_raw_uav[gid.xy] = float2(-1.0, -2.0);
        return;
    }

    float2 uv = (float2(gid.xy) + 0.5) / float2(w, h);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        g_rt_sun_raw_uav[gid.xy] = float2(-2.0, 0.0);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float3 L = normalize(g_frame.sun_dir.xyz);
    float cam_d = length(g_frame.camera_pos.xyz - P);
    float raw_ndl = dot(N, L);
    float ndl = max(raw_ndl, 0.0);

    float vis = 1.0;
    float blocker_dist = 0.0;
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
    float3 s_up = (abs(L.z) < 0.99) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 T_sun = normalize(cross(s_up, L));
    float3 B_sun = cross(L, T_sun);
    float sun_tan_half = clamp(g_rt_direct_f0.x, 0.001, 0.08);
    float u1 = RtIgnNoiseDX12(float2(gid.xy), seed_f);
    float u2 = RtIgnNoiseDX12(float2(gid.xy) + float2(17.31, 43.19), seed_f + 11u);
    float r_disc = sqrt(clamp(u1, 0.0, 0.9999)) * sun_tan_half;
    float phi = 6.2831853 * u2;
    float3 L_cone = normalize(L + T_sun * (cos(phi) * r_disc) + B_sun * (sin(phi) * r_disc));
    if (raw_ndl > 0.02 && dot(L_cone, N) < 0.015) L_cone = L;

    float normal_bias = clamp(0.09 + cam_d * 0.00025 + (1.0 - ndl) * 0.50, 0.10, 2.2);
    RayDesc sray;
    sray.Origin = (raw_ndl > 0.02) ? (P + N * normal_bias) : (P + L * max(normal_bias, 1.5));
    sray.Direction = L_cone;
    sray.TMin = (raw_ndl > 0.02) ? 0.18 : 1.5;
    sray.TMax = 18000.0;
    // Single-ray traversal against solid (0x01) + emissive bulbs (0x08) + optional masked foliage (0x02):
    // keeps zero bindless texture/geom state live across the sun ray (maximal GPU RT occupancy!),
    // while masked foliage hits resolve cleanly via VSM/CSM alpha-tested shadow maps!
    uint trace_mask = ((g_rt_direct_u0.z & 1u) != 0u) ? 0x0Bu : 0x09u;
    RayQuery<RAY_FLAG_NONE> sq;
    sq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, trace_mask, sray);
    sq.Proceed();
    if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        bool hit_masked = false;
        if ((g_rt_direct_u0.z & 1u) != 0u) {
            uint gcnt = 0u, gstride = 0u;
            g_rt_inst_geom.GetDimensions(gcnt, gstride);
            if (gcnt > 0u) {
                uint iid = min(sq.CommittedInstanceIndex(), gcnt - 1u);
                hit_masked = ((g_rt_inst_geom[iid].geom_flags.z & 16u) != 0u);
            }
        }
        if (hit_masked) {
            vis = ((g_rt_direct_u0.z & 2u) != 0u)
                ? SampleVirtualShadowMap(P, N, cam_d, ndl)
                : SampleCascadeShadowPCF(P, N, cam_d, ndl);
            blocker_dist = -1.0;
        } else {
            vis = 0.0;
            blocker_dist = sq.CommittedRayT();
        }
    }
    if (cam_d > 13500.0) {
        float fade = smoothstep(13500.0, 17500.0, cam_d);
        float far_v = ((g_rt_direct_u0.z & 2u) != 0u)
            ? SampleVirtualShadowMap(P, N, cam_d, ndl)
            : SampleCascadeShadowPCF(P, N, cam_d, ndl);
        vis = lerp(vis, far_v, fade);
    }
#else
    vis = SampleCascadeShadowPCF(P, N, cam_d, ndl);
#endif
    g_rt_sun_raw_uav[gid.xy] = float2(vis, blocker_dist);
}

[numthreads(8, 8, 1)]
void rt_soft_sun_shadow_denoise_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_rt_sun_raw_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    if (dot(g_sun_direct_srv.Load(int3(gid.xy, 0)).rgb, float3(1.0, 1.0, 1.0)) <= 1e-5) {
        g_rt_sun_raw_uav[gid.xy] = float2(1.0, 0.0);
        return;
    }

    float2 texel = 1.0 / float2(w, h);
    float2 uv = (float2(gid.xy) + 0.5) * texel;
    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    float2 c_raw = g_rt_sun_shadow_srv.SampleLevel(g_nearest_samp, uv, 0);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_rt_sun_raw_uav[gid.xy] = float2(1.0, 0.0);
        return;
    }

    float3 c_N = normalize(c_nr.xyz * 2.0 - 1.0);
    float3 P = ReconstructWorldPosUnjittered(uv, c_d);
    float3 Px = ReconstructWorldPosUnjittered(uv + float2(texel.x, 0.0), c_d);
    float world_px_cm = max(length(Px - P), 0.02);
    float cur_dist_m = clamp(length(g_frame.camera_pos.xyz - P) * 0.01, 0.01, 4096.0);

    if (c_raw.x >= -0.5 && c_raw.y < -0.5) {
        g_rt_sun_raw_uav[gid.xy] = float2(c_raw.x, cur_dist_m);
        return;
    }

    bool checker_on = (g_rt_direct_u0.w != 0u);
    float center_vis = c_raw.x;
    float min_blocker = (c_raw.x >= -0.5 && c_raw.y > 0.01) ? c_raw.y : 1e9;
    float any_shadow = (c_raw.x >= -0.5 && c_raw.x < 0.99) ? 1.0 : 0.0;
    float nb_min = (c_raw.x >= -0.5) ? c_raw.x : 1.0;
    float nb_max = (c_raw.x >= -0.5) ? c_raw.x : 0.0;

    bool checker_isolated = false;
    if (c_raw.x < -0.5) {
        static const float2 kOrtho[4] = {
            float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)
        };
        float rv_sum = 0.0, rw_sum = 0.0;
        float rel_v_sum = 0.0, rel_w_sum = 0.0;
        bool any_foliage = false;
        [unroll]
        for (int oi = 0; oi < 4; ++oi) {
            float2 suv = clamp(uv + kOrtho[oi] * texel, float2(0.001, 0.001), float2(0.999, 0.999));
            float2 q_raw = g_rt_sun_shadow_srv.SampleLevel(g_nearest_samp, suv, 0);
            if (q_raw.x < -0.5) continue;
            float q_d = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0);
            float4 q_nr = g_normal_rough.SampleLevel(g_nearest_samp, suv, 0);
            if (q_d >= 0.9998 || q_nr.a <= 0.001) continue;
            float3 q_N = normalize(q_nr.xyz * 2.0 - 1.0);
            float nd = saturate(dot(c_N, q_N));
            float wt = pow(nd, 24.0) * exp(-abs(c_d - q_d) * 360.0);
            if (wt > 1e-4) {
                rv_sum += q_raw.x * wt;
                rw_sum += wt;
                nb_min = min(nb_min, q_raw.x);
                nb_max = max(nb_max, q_raw.x);
                if (q_raw.x < 0.99) any_shadow = 1.0;
                if (q_raw.y > 0.01) min_blocker = min(min_blocker, q_raw.y);
                else if (q_raw.y < -0.5) any_foliage = true;
            } else {
                float rel_w = pow(nd, 4.0) * exp(-abs(c_d - q_d) * 60.0);
                if (rel_w > 1e-3) {
                    rel_v_sum += q_raw.x * rel_w;
                    rel_w_sum += rel_w;
                }
            }
        }
        if (rw_sum > 1e-4) {
            center_vis = saturate(rv_sum / rw_sum);
        } else if (rel_w_sum > 1e-3) {
            center_vis = saturate(rel_v_sum / rel_w_sum);
            nb_min = 0.0; nb_max = 1.0;
            checker_isolated = true;
        } else {
            center_vis = 1.0;
            nb_min = 0.0; nb_max = 1.0;
            checker_isolated = true;
        }
        if (any_foliage && min_blocker > 1e8) {
            g_rt_sun_raw_uav[gid.xy] = float2(center_vis, cur_dist_m);
            return;
        }
    } else {
        static const float2 kSearchOffs[4] = {
            float2(2, 0), float2(-2, 0), float2(0, 2), float2(0, -2)
        };
        [unroll]
        for (int si = 0; si < 4; ++si) {
            float2 suv = clamp(uv + kSearchOffs[si] * texel, float2(0.001, 0.001), float2(0.999, 0.999));
            float q_d = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0);
            if (abs(c_d - q_d) > 0.006) continue;
            float2 q_raw = g_rt_sun_shadow_srv.SampleLevel(g_nearest_samp, suv, 0);
            if (q_raw.x < -0.5) continue;
            nb_min = min(nb_min, q_raw.x);
            nb_max = max(nb_max, q_raw.x);
            if (q_raw.x < 0.99) any_shadow = 1.0;
            if (q_raw.y > 0.01) min_blocker = min(min_blocker, q_raw.y);
        }
    }
    if (!checker_isolated && any_shadow < 0.5 && min_blocker > 1e8) {
        g_rt_sun_raw_uav[gid.xy] = float2(1.0, cur_dist_m);
        return;
    }

    float sun_tan_half = clamp(g_rt_direct_f0.x, 0.001, 0.08);
    float penumbra_world_cm = (min_blocker < 1e8) ? (min_blocker * sun_tan_half * 1.35) : 0.0;
    float filter_rad_px = clamp(penumbra_world_cm / world_px_cm, 0.0, 5.0);

    float vis_sum = center_vis;
    float w_sum = 1.0;
    if (filter_rad_px > 0.35) {
        float base_ang = RtIgnNoiseDX12(float2(gid.xy), (g_rt_direct_u0.z == 0u) ? g_rt_direct_u0.x : 0u) * 6.2831853;
        int tap_cnt = (filter_rad_px > 1.35) ? 8 : 4;
        int parity_f = int(g_rt_direct_u0.x & 1u);
        for (int ti = 0; ti < tap_cnt; ++ti) {
            float r = sqrt((float(ti) + 0.5) / float(tap_cnt)) * filter_rad_px;
            float ang = base_ang + float(ti) * 2.3999632;
            int dx = int(round(cos(ang) * r));
            int dy = int(round(sin(ang) * r));
            if (checker_on && (((int(gid.x) + dx + int(gid.y) + dy + parity_f) & 1) != 0)) {
                dx += (dx >= 0) ? 1 : -1;
            }
            float2 suv = clamp((float2(int2(gid.xy) + int2(dx, dy)) + 0.5) * texel, float2(0.001, 0.001), float2(0.999, 0.999));
            float2 q_raw = g_rt_sun_shadow_srv.SampleLevel(g_nearest_samp, suv, 0);
            if (q_raw.x < -0.5) continue;
            float q_d = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0);
            float4 q_nr = g_normal_rough.SampleLevel(g_nearest_samp, suv, 0);
            if (q_d >= 0.9998 || q_nr.a <= 0.001) continue;
            float3 q_N = normalize(q_nr.xyz * 2.0 - 1.0);
            float wt = pow(saturate(dot(c_N, q_N)), 24.0) * exp(-abs(c_d - q_d) * 320.0)
                     * exp(-0.5 * float(dx * dx + dy * dy) / max(filter_rad_px * filter_rad_px * 0.45, 0.15));
            if (wt > 1e-4) {
                float q_v = q_raw.x;
                vis_sum += q_v * wt;
                w_sum += wt;
                nb_min = min(nb_min, q_v);
                nb_max = max(nb_max, q_v);
            }
        }
    }
    float cur_vis = saturate(vis_sum / max(w_sum, 1e-4));
    float out_vis = cur_vis;
    if (g_rt_direct_u0.z == 0u) {
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(P);
        float inv_pw = 1.0 / max(abs(prev_clip.w), 1e-4);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5, -0.5) + 0.5;
        if (prev_clip.w > 0.01 && prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
            float prev_dist_m = length(g_frame.prev_camera_pos.xyz - P) * 0.01;
            float2 prev_s = g_svgf_hist_radiance.SampleLevel(g_nearest_samp, prev_uv, 0).rg;
            if (prev_s.y > 0.005 && abs(prev_s.y - prev_dist_m) < max(0.08, prev_dist_m * 0.025)) {
                if (checker_isolated) {
                    out_vis = saturate(prev_s.x);
                } else {
                    float hist_v = clamp(g_svgf_hist_radiance.SampleLevel(g_clamp_linear_samp, prev_uv, 0).r, nb_min, nb_max);
                    float alpha_t = (c_raw.x < -0.5) ? 0.18 : ((filter_rad_px > 0.6) ? 0.14 : 0.26);
                    out_vis = lerp(hist_v, cur_vis, alpha_t);
                }
            }
        }
    }
    g_rt_sun_raw_uav[gid.xy] = float2(out_vis, cur_dist_m);
}

struct RestirDiEvalDX12 {
    float3 radiance;
    float  target_pdf;
    float3 sample_pos;
    float  clearance_cm;
};

static RestirDiEvalDX12 EvaluateRestirDiLightDX12(float3 P, float3 N, float3 V, float rough,
                                                  float3 albedo, float metallic,
                                                  GpuClusteredLightDX12 cl, float2 area_u) {
    RestirDiEvalDX12 o;
    o.radiance = float3(0, 0, 0);
    o.target_pdf = 0.0;
    o.sample_pos = cl.pos_radius.xyz;
    o.clearance_cm = 15.0;
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float ndv = max(dot(N, V), 0.001);
    float ltype = cl.type_cos_inner.x;
    float radius = max(cl.pos_radius.w, 1.0);

    if (ltype < 0.5) {
        float3 to_l = cl.pos_radius.xyz - P;
        float dist = length(to_l);
        if (dist >= radius) return o;
        float3 pl = to_l / max(dist, 1e-4);
        float p_ndl = max(dot(N, pl), 0.0);
        if (p_ndl <= 0.0) return o;
        float ratio = dist / radius;
        float r2 = ratio * ratio;
        float win = saturate(1.0 - r2 * r2);
        float dist_m = dist * 0.01;
        float att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
        float3 p_rad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005 * att);
        float3 pH = normalize(V + pl);
        float3 pF = F0 + (1.0 - F0) * pow(1.0 - saturate(dot(V, pH)), 5.0);
        float3 pSpec = min((D_GGX(max(dot(N, pH), 0.0), rough) * G_Smith(ndv, p_ndl, rough) * pF) / max(4.0 * ndv * p_ndl, 0.001), float3(1.4, 1.4, 1.4));
        float3 pKd = (1.0 - pF) * (1.0 - metallic);
        o.radiance = (pKd * albedo * (1.0 / 3.14159265) + pSpec) * p_rad * p_ndl;
        float src_r = clamp(cl.type_cos_inner.w, 0.0, min(dist * 0.18, 35.0));
        if (src_r > 0.25) {
            float3 t_up = (abs(pl.z) < 0.99) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
            float3 t_a = normalize(cross(t_up, pl));
            float3 t_b = cross(pl, t_a);
            float a_r = sqrt(clamp(area_u.x, 0.0, 0.9999)) * src_r;
            float a_phi = 6.2831853 * area_u.y;
            o.sample_pos = cl.pos_radius.xyz + t_a * (cos(a_phi) * a_r) + t_b * (sin(a_phi) * a_r);
        } else {
            o.sample_pos = cl.pos_radius.xyz;
        }
        o.clearance_cm = max(src_r + 8.0, 20.0);
    } else if (ltype < 1.5) {
        float3 to_l = cl.pos_radius.xyz - P;
        float dist = length(to_l);
        if (dist >= radius) return o;
        float3 sl = to_l / max(dist, 1e-4);
        float s_ndl = max(dot(N, sl), 0.0);
        if (s_ndl <= 0.0) return o;
        float ct = dot(-sl, normalize(cl.dir_cos_outer.xyz));
        float cone = saturate((ct - cl.dir_cos_outer.w) / max(cl.type_cos_inner.y - cl.dir_cos_outer.w, 1e-3));
        if (cone <= 0.0) return o;
        float att = saturate(1.0 - dist / radius);
        att = att * att * cone * cone;
        float3 s_rad = cl.color_inten.rgb * (cl.color_inten.w * 0.0008 * att);
        float3 sH = normalize(V + sl);
        float3 sF = F0 + (1.0 - F0) * pow(1.0 - saturate(dot(V, sH)), 5.0);
        float3 sSpec = min((D_GGX(max(dot(N, sH), 0.0), rough) * G_Smith(ndv, s_ndl, rough) * sF) / max(4.0 * ndv * s_ndl, 0.001), float3(1.4, 1.4, 1.4));
        float3 sKd = (1.0 - sF) * (1.0 - metallic);
        o.radiance = (sKd * albedo * (1.0 / 3.14159265) + sSpec) * s_rad * s_ndl;
        o.clearance_cm = max(cl.type_cos_inner.w, 12.0);
    } else if (ltype < 2.5) {
        int ridx = (int)round(cl.type_cos_inner.w);
        if (ridx >= 0 && ridx < 4) {
            GpuRectLight rl = g_frame.rect_lights[uint(ridx)];
            o.radiance = EvaluateRectLightLTC(rl, P, N, V, albedo, F0, rough, metallic);
            float2 jit = area_u * 2.0 - 1.0;
            o.sample_pos = rl.pos_radius.xyz + rl.right_width.xyz * (jit.x * rl.right_width.w) + rl.up_height.xyz * (jit.y * rl.up_height.w);
        } else {
            float3 to_l = cl.pos_radius.xyz - P;
            float dist = length(to_l);
            if (dist >= radius * 1.4) return o;
            float3 rl_dir = to_l / max(dist, 1e-4);
            float r_ndl = max(dot(N, rl_dir), 0.0);
            float front = max(dot(-rl_dir, normalize(cl.dir_cos_outer.xyz)), 0.0);
            if (r_ndl <= 0.0 || front <= 0.0) return o;
            float att = saturate(1.0 - dist / (radius * 1.4));
            att *= att;
            float area_m2 = max(cl.dir_cos_outer.w * cl.type_cos_inner.y * 4.0 * 0.0001, 0.05);
            float dist_m = dist * 0.01;
            float form = (area_m2 * front) / (dist_m * dist_m + area_m2 + 0.15);
            o.radiance = (albedo * (1.0 - metallic) * (1.0 / 3.14159265)) * cl.color_inten.rgb * (cl.color_inten.w * 0.0006 * form * att) * r_ndl;
        }
        o.clearance_cm = 12.0;
    } else {
        float3 to_l = cl.pos_radius.xyz - P;
        float dist = length(to_l);
        if (dist >= radius || dist < 1.0) return o;
        float3 el = to_l / dist;
        float e_ndl = max(dot(N, el), 0.0);
        if (e_ndl <= 0.0) return o;
        float ratio = dist / radius;
        float win = saturate(1.0 - (ratio * ratio) * (ratio * ratio));
        float src_m = max(cl.type_cos_inner.w, 4.0) * 0.01;
        float dist_m = dist * 0.01;
        float solid_att = (src_m * src_m * win * win) / (dist_m * dist_m + src_m * src_m + 0.04);
        o.radiance = (albedo * (1.0 - metallic) * (1.0 / 3.14159265)) * cl.color_inten.rgb * (solid_att * 0.35) * e_ndl;
        o.clearance_cm = max(cl.type_cos_inner.w + 6.0, 12.0);
    }
    o.radiance = max(o.radiance, float3(0, 0, 0));
    o.target_pdf = dot(o.radiance, float3(0.2126, 0.7152, 0.0722));
    return o;
}

static bool TraceRestirDiVisDX12(float3 P, float3 N, float3 V, float cam_d, float3 sample_pos, float clearance_cm, bool has_masked) {
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR >= 6) && (__SHADER_TARGET_MINOR >= 5)
    float3 to_l = sample_pos - P;
    float dist = length(to_l);
    if (dist <= clearance_cm + 2.0) return true;
    float3 dir = to_l / dist;
    float ndl = max(dot(N, dir), 0.0);
    if (ndl <= 1e-4) return false;
    float normal_bias = clamp(0.55 + dist * 0.0008 + (1.0 - ndl) * 1.50, 0.55, 3.5);
    float view_bias   = clamp(0.65 + cam_d * 0.0010, 0.65, 3.0);
    float min_t       = 1.6;
    float max_t       = max(dist - clearance_cm, min_t + 0.5);
    if (max_t <= min_t + 0.5) return true;
    RayDesc lray;
    lray.Origin = P + N * normal_bias + V * view_bias;
    lray.Direction = dir;
    lray.TMin = min_t;
    lray.TMax = max_t;
#if (__SHADER_TARGET_MINOR >= 6)
    if (has_masked) {
        uint gcnt = 0u, gstride = 0u;
        g_rt_inst_geom.GetDimensions(gcnt, gstride);
        if (gcnt > 0u) {
            [loop]
            for (int step = 0; step < 3; ++step) {
                RayQuery<RAY_FLAG_NONE> lq;
                lq.TraceRayInline(g_rt_tlas, RAY_FLAG_NONE, 0x03u, lray);
                lq.Proceed();
                if (lq.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return true;
                uint iid = min(lq.CommittedInstanceIndex(), gcnt - 1u);
                if ((g_rt_inst_geom[iid].geom_flags.z & 16u) == 0u) return false;
                float a = SampleRtHitAlphaDX12(iid, lq.CommittedPrimitiveIndex(), lq.CommittedTriangleBarycentrics(), lq.CommittedRayT());
                if (a >= 0.40) return false;
                float next_t = lq.CommittedRayT() + 0.5;
                if (next_t >= lray.TMax) return true;
                lray.TMin = next_t;
            }
            return true;
        }
    }
#else
    (void)has_masked;
#endif
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> lq;
    lq.TraceRayInline(g_rt_tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0x01u, lray);
    lq.Proceed();
    return (lq.CommittedStatus() != COMMITTED_TRIANGLE_HIT);
#else
    (void)P; (void)N; (void)V; (void)cam_d; (void)sample_pos; (void)clearance_cm; (void)has_masked;
    return true;
#endif
}

[numthreads(8, 8, 1)]
void rt_restir_di_temporal_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_restir_di_res_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    const uint kInvalidLight = 0xFFFFFFFFu;
    uint light_cnt = g_rt_direct_u0.y;
    if (light_cnt == 0u) {
        g_restir_di_res_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, 0.0, 0.0);
        return;
    }

    float2 uv = (float2(gid.xy) + 0.5) / float2(w, h);
    float d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        g_restir_di_res_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, 0.0, 0.0);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, d);
    float3 N = normalize(nr.xyz * 2.0 - 1.0);
    float rough = clamp(nr.a, 0.04, 0.98);
    float3 V = normalize(g_frame.camera_pos.xyz - P);
    float4 am = g_albedo_metal_tex.SampleLevel(g_clamp_linear_samp, uv, 0);
    float3 albedo = am.rgb * am.rgb;
    float metallic = am.a;

    uint seed_f = g_rt_direct_u0.x;
    float2 area_u = float2(RtIgnNoiseDX12(float2(gid.xy), seed_f + 3u),
                           RtIgnNoiseDX12(float2(gid.xy) + float2(19.7, 7.3), seed_f + 17u));

    uint sel_idx = kInvalidLight;
    float sel_pdf = 0.0;
    float3 sel_pos = P;
    float sel_clear = 15.0;
    float wsum = 0.0;

    bool exact_enum = (light_cnt <= 20u);
    uint cand_cnt = exact_enum ? light_cnt : 16u;
    float inv_src_pdf = exact_enum ? 1.0 : (float(light_cnt) / float(cand_cnt));

    for (uint ci = 0u; ci < cand_cnt; ++ci) {
        uint li = exact_enum ? ci : min(uint(Hash12(float2(gid.xy) + float2(float(ci) * 13.71 + float(seed_f & 255u) * 3.17, float(ci) * 29.13)) * float(light_cnt)), light_cnt - 1u);
        GpuClusteredLightDX12 cand_l = g_restir_lights_srv[li];
        float3 d_cull = cand_l.pos_radius.xyz - P;
        float r_cull = max(cand_l.pos_radius.w, 1.0) * ((cand_l.type_cos_inner.x > 1.5 && cand_l.type_cos_inner.x < 2.5) ? 1.4 : 1.0);
        if (dot(d_cull, d_cull) >= r_cull * r_cull) continue;
        RestirDiEvalDX12 ev = EvaluateRestirDiLightDX12(P, N, V, rough, albedo, metallic, cand_l, area_u);
        if (ev.target_pdf > 1e-6) {
            float wi = ev.target_pdf * inv_src_pdf;
            wsum += wi;
            float u_sel = Hash12(float2(gid.xy) + float2(float(ci) * 37.3 + float(seed_f & 255u) * 11.3, 53.7));
            if (sel_idx == kInvalidLight || u_sel * wsum < wi) {
                sel_idx = li;
                sel_pdf = ev.target_pdf;
                sel_pos = ev.sample_pos;
                sel_clear = ev.clearance_cm;
            }
        }
    }

    float cur_W = (sel_idx != kInvalidLight && sel_pdf > 1e-6) ? (wsum / sel_pdf) : 0.0;
    float cur_M = (sel_idx != kInvalidLight) ? 1.0 : 0.0;
    float cam_d = length(g_frame.camera_pos.xyz - P);
    float cur_dist_m = clamp(cam_d * 0.01, 0.01, 4096.0);
    if (sel_idx != kInvalidLight && cur_W > 0.0 && g_restir_lights_srv[sel_idx].type_cos_inner.z > 0.5) {
        if (!TraceRestirDiVisDX12(P, N, V, cam_d, sel_pos, sel_clear, false)) cur_W = 0.0;
    }

    uint out_idx = sel_idx;
    float out_pdf = sel_pdf;
    float comb_wsum = (sel_idx != kInvalidLight) ? (sel_pdf * cur_W * cur_M) : 0.0;
    float comb_M = cur_M;

    if ((g_rt_direct_u0.z & 1u) == 0u) {
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(P);
        float inv_pw = 1.0 / max(abs(prev_clip.w), 1e-4);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5, -0.5) + 0.5;
        if (prev_clip.w > 0.01 && prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
            float4 pres = g_restir_di_res_srv.SampleLevel(g_nearest_samp, prev_uv, 0);
            float prev_dist_m = length(g_frame.prev_camera_pos.xyz - P) * 0.01;
            uint p_idx = asuint(pres.x);
            float p_W = isfinite(pres.y) ? clamp(pres.y, 0.0, 32.0) : 0.0;
            float p_M = clamp(pres.z, 0.0, 16.0);
            // Validate temporal distance stored in pres.w to prevent disocclusion light leaks!
            if (pres.w > 0.005 && abs(pres.w - prev_dist_m) < max(0.12, prev_dist_m * 0.035) && p_idx < light_cnt && p_M > 0.5) {
                RestirDiEvalDX12 pev = EvaluateRestirDiLightDX12(P, N, V, rough, albedo, metallic, g_restir_lights_srv[p_idx], area_u);
                float w_prev = pev.target_pdf * p_W * p_M;
                comb_wsum += w_prev;
                comb_M += p_M;
                float u_t = Hash12(float2(gid.xy) + float2(float(seed_f & 255u) * 19.3, 67.1));
                if (w_prev > 0.0 && (out_idx == kInvalidLight || u_t * comb_wsum < w_prev)) {
                    out_idx = p_idx;
                    out_pdf = pev.target_pdf;
                }
            }
        }
    }

    float out_W = (out_idx != kInvalidLight && out_pdf > 1e-6 && comb_M > 0.0) ? clamp((comb_wsum / comb_M) / out_pdf, 0.0, 32.0) : 0.0;
    if (!isfinite(out_W)) out_W = 0.0;
    g_restir_di_res_uav[gid.xy] = float4(asfloat(out_idx), out_W, min(comb_M, 16.0), cur_dist_m);
}

[numthreads(8, 8, 1)]
void rt_restir_di_spatial_shade_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_restir_di_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    const uint kInvalidLight = 0xFFFFFFFFu;
    uint light_cnt = g_rt_direct_u0.y;
    if (light_cnt == 0u) {
        g_restir_di_out_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, 1.0, 0.0);
        return;
    }

    uint sw = 1u, sh = 1u;
    g_restir_di_res_srv.GetDimensions(sw, sh);
    float2 src_texel = 1.0 / float2(max(sw, 1u), max(sh, 1u));
    float2 uv = (float2(gid.xy) + 0.5) / float2(w, h);
    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_restir_di_out_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, 1.0, 0.0);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, c_d);
    float3 c_N = normalize(c_nr.xyz * 2.0 - 1.0);
    float c_rough = clamp(c_nr.a, 0.04, 0.98);
    float3 V = normalize(g_frame.camera_pos.xyz - P);
    float4 am = g_albedo_metal_tex.SampleLevel(g_clamp_linear_samp, uv, 0);
    float3 albedo = am.rgb * am.rgb;
    float metallic = am.a;

    uint seed_f = g_rt_direct_u0.x;
    float2 area_u = float2(RtIgnNoiseDX12(float2(gid.xy), seed_f + 23u),
                           RtIgnNoiseDX12(float2(gid.xy) + float2(31.1, 11.9), seed_f + 37u));

    float4 cres = g_restir_di_res_srv.SampleLevel(g_nearest_samp, uv, 0);
    uint c_idx = asuint(cres.x);
    float c_W = isfinite(cres.y) ? clamp(cres.y, 0.0, 32.0) : 0.0;
    float c_M = clamp(cres.z, 0.0, 20.0);

    uint out_idx = kInvalidLight;
    float out_pdf = 0.0;
    float wsum = 0.0;
    if (c_idx < light_cnt && c_W > 0.0 && c_M > 0.5) {
        RestirDiEvalDX12 cev = EvaluateRestirDiLightDX12(P, c_N, V, c_rough, albedo, metallic, g_restir_lights_srv[c_idx], area_u);
        if (cev.target_pdf > 1e-6) {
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
    float base_ang = RtIgnNoiseDX12(float2(gid.xy), seed_f + 41u) * 6.2831853;
    float rad_px = float(max(g_rt_direct_u0.w, 5u));
    for (int s = 0; s < 5; ++s) {
        float r_off = sqrt((float(s) + 0.5) / 5.0) * rad_px;
        float ang = base_ang + float(s) * 2.3999632;
        float2 suv = clamp(uv + float2(cos(ang), sin(ang)) * r_off * src_texel, float2(0.001, 0.001), float2(0.999, 0.999));
        float q_d = g_depth_tex.SampleLevel(g_nearest_samp, suv, 0);
        float4 q_nr = g_normal_rough.SampleLevel(g_nearest_samp, suv, 0);
        if (q_d >= 0.9998 || q_nr.a <= 0.001 || abs(c_d - q_d) > max(0.003, (1.0 - min(c_d, q_d)) * 0.16)) continue;
        float3 q_N = normalize(q_nr.xyz * 2.0 - 1.0);
        if (dot(c_N, q_N) < 0.72) continue;

        float4 qres = g_restir_di_res_srv.SampleLevel(g_nearest_samp, suv, 0);
        uint q_idx = asuint(qres.x);
        float q_W = isfinite(qres.y) ? clamp(qres.y, 0.0, 32.0) : 0.0;
        float q_M = clamp(qres.z, 0.0, 20.0);
        if (q_M <= 0.5 || q_idx >= light_cnt) continue;
        nb_P[nb_cnt] = ReconstructWorldPosUnjittered(suv, q_d);
        nb_N[nb_cnt] = q_N;
        nb_M[nb_cnt] = q_M;
        nb_idx[nb_cnt] = q_idx;
        nb_zero_w[nb_cnt] = (q_W <= 0.0);
        nb_cnt++;
        if (q_W > 0.0) {
            RestirDiEvalDX12 qev = EvaluateRestirDiLightDX12(P, c_N, V, c_rough, albedo, metallic, g_restir_lights_srv[q_idx], area_u);
            float w_q = qev.target_pdf * q_W * q_M;
            wsum += w_q;
            float u_s = Hash12(float2(gid.xy) + float2(float(s) * 23.1 + float(seed_f & 255u) * 5.7, 89.3));
            if (w_q > 0.0 && (out_idx == kInvalidLight || u_s * wsum < w_q)) {
                out_idx = q_idx;
                out_pdf = qev.target_pdf;
            }
        }
    }

    if (out_idx == kInvalidLight || out_pdf <= 1e-6 || wsum <= 1e-6) {
        g_restir_di_out_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, c_d, 0.0);
        return;
    }

    GpuClusteredLightDX12 win_l = g_restir_lights_srv[out_idx];
    float Z_mis = (c_M > 0.5) ? c_M : 0.0;
    float win_rad = max(win_l.pos_radius.w, 1.0);
    float win_rad2 = win_rad * win_rad * ((win_l.type_cos_inner.x > 1.5 && win_l.type_cos_inner.x < 2.5) ? 1.96 : 1.0);
    for (int i = 0; i < nb_cnt; ++i) {
        if (nb_zero_w[i] && nb_idx[i] == out_idx) continue;
        float3 dvec = win_l.pos_radius.xyz - nb_P[i];
        if (dot(dvec, dvec) < win_rad2 && dot(nb_N[i], dvec) > 0.0) Z_mis += nb_M[i];
    }

    float W_final = clamp((wsum / max(Z_mis, 1.0)) / out_pdf, 0.0, 16.0);
    RestirDiEvalDX12 fev = EvaluateRestirDiLightDX12(P, c_N, V, c_rough, albedo, metallic, win_l, area_u);
    if (!isfinite(W_final) || W_final <= 1e-6 || fev.target_pdf <= 1e-6) {
        g_restir_di_out_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, c_d, 0.0);
        return;
    }
    bool di_has_masked = ((g_rt_direct_u0.z & 2u) != 0u);
    if (win_l.type_cos_inner.z > 0.5 && !TraceRestirDiVisDX12(P, c_N, V, length(g_frame.camera_pos.xyz - P), fev.sample_pos, fev.clearance_cm, di_has_masked)) {
        g_restir_di_out_uav[gid.xy] = float4(asfloat(kInvalidLight), 0.0, c_d, 0.0);
        return;
    }
    g_restir_di_out_uav[gid.xy] = float4(asfloat(out_idx), W_final, c_d, 1.0);
}

[numthreads(8, 8, 1)]
void rt_restir_di_denoise_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_restir_di_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    const uint kInvalidLight = 0xFFFFFFFFu;
    uint light_cnt = g_rt_direct_u0.y;
    if (light_cnt == 0u) {
        g_restir_di_out_uav[gid.xy] = float4(0, 0, 0, 0);
        return;
    }

    uint sw = 1u, sh = 1u;
    g_restir_di_tex_srv.GetDimensions(sw, sh);
    float2 sr_texel = 1.0 / float2(max(sw, 1u), max(sh, 1u));
    float2 uv = (float2(gid.xy) + 0.5) / float2(w, h);

    bool full_res_res = (sw == w && sh == h);
    float2 base_uv = uv;
    if (!full_res_res) {
        float2 lr_pos = uv * float2(sw, sh);
        base_uv = (floor(lr_pos) + 0.5) * sr_texel;
    }
    float4 rc = g_restir_di_tex_srv.SampleLevel(g_nearest_samp, clamp(base_uv, float2(0.001, 0.001), float2(0.999, 0.999)), 0);
    float4 rl = g_restir_di_tex_srv.SampleLevel(g_nearest_samp, clamp(base_uv + float2(-sr_texel.x, 0.0), float2(0.001, 0.001), float2(0.999, 0.999)), 0);
    float4 rr = g_restir_di_tex_srv.SampleLevel(g_nearest_samp, clamp(base_uv + float2( sr_texel.x, 0.0), float2(0.001, 0.001), float2(0.999, 0.999)), 0);
    float4 ru = g_restir_di_tex_srv.SampleLevel(g_nearest_samp, clamp(base_uv + float2(0.0, -sr_texel.y), float2(0.001, 0.001), float2(0.999, 0.999)), 0);
    float4 rd = g_restir_di_tex_srv.SampleLevel(g_nearest_samp, clamp(base_uv + float2(0.0,  sr_texel.y), float2(0.001, 0.001), float2(0.999, 0.999)), 0);
    const bool has_cur_tap = (rc.w + rl.w + rr.w + ru.w + rd.w >= 0.5);
    if (!has_cur_tap && ((g_rt_direct_u0.z & 1u) != 0u)) {
        g_restir_di_out_uav[gid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float c_d = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
    float4 c_nr = g_normal_rough.SampleLevel(g_nearest_samp, uv, 0);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) {
        g_restir_di_out_uav[gid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float3 P = ReconstructWorldPosUnjittered(uv, c_d);
    float3 to_cam = g_frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float cur_dist_m = clamp(cam_d * 0.01, 0.01, 4096.0);
    float3 cur_filtered = float3(0, 0, 0);
    float3 nb_min = float3(1e9, 1e9, 1e9);
    float3 nb_max = float3(0, 0, 0);

    if (has_cur_tap) {
        float3 c_N = normalize(c_nr.xyz * 2.0 - 1.0);
        float c_rough = clamp(c_nr.a, 0.04, 0.98);
        float3 V = to_cam / max(cam_d, 1e-4);
        float4 am = g_albedo_metal_tex.Load(int3(gid.xy, 0));
        float3 albedo = am.rgb * am.rgb;
        float metallic = am.a;
        uint seed_f = g_rt_direct_u0.x;
        float2 area_u = float2(RtIgnNoiseDX12(float2(gid.xy), seed_f + 23u),
                               RtIgnNoiseDX12(float2(gid.xy) + float2(31.1, 11.9), seed_f + 37u));
        float d_scale = 3.6 / max(0.0022, (1.0 - c_d) * 0.12);

        uint cached_li = kInvalidLight;
        float3 cached_rad = float3(0, 0, 0);
        float3 sum_rad = float3(0, 0, 0);
        float tot_bw = 0.0;

        [unroll]
        for (int ti = 0; ti < 5; ++ti) {
            float4 r = (ti == 0) ? rc : ((ti == 1) ? rl : ((ti == 2) ? rr : ((ti == 3) ? ru : rd)));
            float b = (ti == 0) ? 1.0 : 0.55;
            float dw = (ti == 0 && full_res_res) ? 1.0 : exp(-abs(c_d - r.z) * d_scale);
            float wt = b * (dw + 1e-4);
            tot_bw += wt;
            float3 t_rad = float3(0, 0, 0);
            if (r.w > 0.5) {
                uint li = asuint(r.x);
                float lw = (li < light_cnt && isfinite(r.y) && r.y > 0.0) ? clamp(r.y, 0.0, 16.0) : 0.0;
                if (lw > 0.0) {
                    if (li != cached_li) {
                        cached_li = li;
                        cached_rad = EvaluateRestirDiLightDX12(P, c_N, V, c_rough, albedo, metallic, g_restir_lights_srv[li], area_u).radiance;
                    }
                    t_rad = cached_rad * lw;
                    float tl = dot(t_rad, float3(0.2126, 0.7152, 0.0722));
                    if (tl > 14.0) t_rad *= (14.0 + 22.0 * (1.0 - exp(-(tl - 14.0) / 22.0))) / max(tl, 1e-5);
                }
            }
            sum_rad += t_rad * wt;
            nb_min = min(nb_min, t_rad);
            nb_max = max(nb_max, t_rad);
        }
        if (nb_min.x > 1e8) nb_min = float3(0, 0, 0);
        cur_filtered = sum_rad / max(tot_bw, 1e-4);
    } else {
        nb_min = float3(0, 0, 0);
    }
    float3 out_di = cur_filtered;

    if ((g_rt_direct_u0.z & 1u) == 0u) {
        float4 prev_clip = ProjectWorldPosPrevCameraRelative(P);
        float inv_pw = 1.0 / max(abs(prev_clip.w), 1e-4);
        float2 prev_uv = prev_clip.xy * inv_pw * float2(0.5, -0.5) + 0.5;
        if (prev_clip.w > 0.01 && prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
            float prev_dist_m = length(g_frame.prev_camera_pos.xyz - P) * 0.01;
            float4 prev_n = g_svgf_hist_radiance.SampleLevel(g_nearest_samp, prev_uv, 0);
            if (prev_n.a > 0.005 && abs(prev_n.a - prev_dist_m) < max(0.08, prev_dist_m * 0.025)) {
                float3 raw_hist = max(g_svgf_hist_radiance.SampleLevel(g_clamp_linear_samp, prev_uv, 0).rgb, float3(0, 0, 0));
                if (has_cur_tap) {
                    float3 hist = clamp(raw_hist, nb_min * 0.50, nb_max * 1.65 + float3(0.04, 0.04, 0.04));
                    out_di = lerp(hist, cur_filtered, 0.14);
                } else if (dot(raw_hist, float3(1.0, 1.0, 1.0)) > 1e-5) {
                    out_di = raw_hist * 0.86;
                }
            }
        }
    }
    g_restir_di_out_uav[gid.xy] = float4(all(isfinite(out_di)) ? max(out_di, float3(0, 0, 0)) : float3(0, 0, 0), cur_dist_m);
}

[numthreads(8, 8, 1)]
void rt_direct_resolve_cs(uint3 gid : SV_DispatchThreadID) {
    uint w = 0u, h = 0u;
    g_restir_di_out_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid.xy) + 0.5) / float2(w, h);
    const bool in_place = ((g_rt_direct_u0.z & 4u) != 0u);
    float4 hdr = in_place ? g_restir_di_out_uav[gid.xy] : g_hdr_tex.Load(int3(gid.xy, 0));
    if (hdr.a < 1.5) {
        if (!in_place) g_restir_di_out_uav[gid.xy] = hdr;
        return;
    }
    float amb_luma = max(hdr.a - 2.0, 0.0);
    float3 add_rad = float3(0, 0, 0);
    if ((g_rt_direct_u0.z & 1u) != 0u) {
        float3 sun_dir_rad = max(g_sun_direct_srv.Load(int3(gid.xy, 0)).rgb, float3(0, 0, 0));
        float sun_vis = saturate(g_rt_sun_shadow_srv.SampleLevel(g_nearest_samp, uv, 0).r);
        add_rad += sun_dir_rad * sun_vis;
    }
    if ((g_rt_direct_u0.z & 2u) != 0u) {
        add_rad += max(g_restir_di_tex_srv.SampleLevel(g_nearest_samp, uv, 0).rgb, float3(0, 0, 0));
    }
    float fog_w = 0.0;
    if (((uint)g_frame.jitter_params.w & 16u) != 0u && ((uint)g_frame.jitter_params.w & 128u) == 0u) {
        float d_res = g_depth_tex.SampleLevel(g_nearest_samp, uv, 0);
        if (d_res < 0.9998) {
            float3 wp = ReconstructWorldPosUnjittered(uv, d_res);
            float dist_m = length(g_frame.camera_pos.xyz - wp) * 0.01;
            float height_falloff = exp(-max(wp.z, 0.0) * 0.00022);
            float fog_k = (g_frame.fog_params.x > 1e-6) ? (g_frame.fog_params.x * 16.0) : 0.00015;
            fog_w = clamp(1.0 - exp(-dist_m * (fog_k + fog_k * 0.5 * height_falloff)), 0.0, 0.26);
        }
    }
    float3 final_col = hdr.rgb + add_rad * (1.0 - fog_w);
    if (!all(isfinite(final_col))) final_col = hdr.rgb;
    float tot_luma = dot(final_col, float3(0.2126, 0.7152, 0.0722));
    float amb_ratio = saturate(amb_luma / max(tot_luma, 1e-4));
    g_restir_di_out_uav[gid.xy] = float4(final_col, amb_ratio);
}
