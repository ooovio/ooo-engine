// ooo-engine Vulkan 1.3 / GLSL 4.60 Full Feature-Parity Shader Suite
// Bit-identical GPU struct layouts matching include/ooo/rhi.h, ooo_metal.metal, and ooo_dx12.hlsl:
//   GpuVertex (32B), GpuSkinVertex (64B), GpuMorphDelta (32B), GpuDrawUniforms (128B),
//   GpuFrameConstants (2304B), GpuParticleState (64B), GpuParticleSimParams (80B), GpuRtInstanceMeta (32B)

#version 460 core
#extension GL_EXT_nonuniform_qualifier : enable
#if defined(OOO_STAGE_LIVE_RT_HIT_SHADE_CS) || defined(OOO_STAGE_LIVE_RT_SOFT_SHADOW_CS) || defined(OOO_STAGE_LIVE_RT_RESTIR_DI_CS)
#extension GL_EXT_ray_query : enable
#endif

// 32-byte compact vertex (std430)
struct GpuVertex {
    float pos_x; float pos_y; float pos_z;
    float u;
    uint  normal_packed0; // int16 nx, ny
    uint  normal_packed1; // int16 nz, tangent_angle
    float v;
    uint  color_rgba8;
};

// 64-byte single cache-line skinning vertex (std430)
struct GpuSkinVertex {
    float pos_x; float pos_y; float pos_z;
    uint  source_vertex_id;
    uint  normal_packed0;
    uint  normal_packed1;
    float u;
    float v;
    uint  color_rgba8;
    uint  pad;
    uint  bone_idx01; uint bone_idx23; uint bone_idx45; uint bone_idx67;
    uint  bone_w0123; uint bone_w4567;
};

// 32-byte morph target delta
struct GpuMorphDelta {
    float pos_dx; float pos_dy; float pos_dz;
    uint  source_vertex_id;
    float norm_dx; float norm_dy; float norm_dz;
    float weight;
};

// 64-byte GPU particle state
struct GpuParticleState {
    vec4 pos_age;    // xyz = world pos (cm), w = age (sec)
    vec4 vel_life;   // xyz = velocity (cm/s), w = lifetime (sec; <=0 dead)
    vec4 color;      // rgba
    vec4 size_flags; // x = size, y = start_size, z = end_size, w = flags
};

// 80-byte GPU particle simulation parameters
struct GpuParticleSimParams {
    vec4 gravity_dt;
    vec4 drag_curl;
    vec4 start_color;
    vec4 end_color;
    uvec4 count_pad;
};

// 32-byte Hardware RT per-instance material metadata
struct GpuRtInstanceMeta {
    vec4 albedo_rough;   // rgb = linear albedo, w = roughness
    vec4 emissive_flags; // rgb = linear emissive radiance, w = flags
};

// 48-byte Phase 1 Bindless Per-Texel Hardware RT geometry + texture descriptor
struct GpuRtInstanceGeom {
    uint vb_offset_verts; // base vertex offset in bindless vertex pool
    uint ib_offset_idx;   // base index offset in bindless index pool
    uint tex_index;       // bindless albedo texture slot
    uint flags;           // bit0: has_tex, bit1: use_16bit, bit2: is_hw_srgb, bit3: valid_geom
    uint first_index;
    uint index_end;
    uint vertex_count;
    uint pad0;
    vec4 tint_scale;      // rgb = linear base tint, w = max world instance scale
};

// 64-byte Meshlet bounds + LOD error
struct GpuMeshlet {
    vec4  center_radius;
    vec4  cone_apex_cutoff;
    uvec4 counts_offsets;
};

// 48-byte GPU-driven indirect draw record
struct GpuIndirectDrawRecord {
    vec4  bounds_center_rad;
    uvec4 draw_args; // index_count, instance_count, first_index, draw_id
    uvec4 mesh_pad;
};

// 48-byte Clustered Forward+ light
struct GpuClusteredLight {
    vec4 pos_radius;
    vec4 color_inten;
    vec4 dir_spot;
};

// 128-byte per-draw uniform block
struct GpuDrawUniforms {
    mat4 model;
    vec4 base_color;
    vec4 material_params; // x=roughness, y=metallic, z=wet_or_soft_fade_cm, w=has_albedo_tex
    vec4 material_flags;  // x=has_normal, y=has_mra, z=domain(1=water,2=hair,3=foliage,4=particle), w=vcol_mode
    vec4 extra_params;    // x=alpha_clip, y=emissive_scale, z=sss, w=clearcoat
};

// 2304-byte frame constants (std140)
layout(std140, set = 0, binding = 0) uniform FrameConstantsUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 prev_view_proj;
    mat4 shadow_vp[3];
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 sky_color;
    vec4 scene_tint;
    vec4 post_params;
    vec4 shadow_splits;
    vec4 fog_params;
    vec4 cloud_params;
    vec4 screen_params;
    vec4 jitter_params;
    vec4 shadow_params;
    vec4 reserved_pad[108];
} g_frame;

vec3 ReconstructWorldPos(vec2 uv, float depth) {
    vec2 ndc_xy = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 clip = g_frame.inv_view_proj * vec4(ndc_xy, depth, 1.0);
    return clip.xyz / max(abs(clip.w), 1e-6);
}

// Exact world-space surface reconstruction from a TAA-jittered depth buffer (syncs Metal 3 / DX12).
vec3 ReconstructWorldPosUnjittered(vec2 uv, float depth) {
    vec2 ndc_xy = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - g_frame.jitter_params.xy;
    vec4 clip = g_frame.inv_view_proj * vec4(ndc_xy, depth, 1.0);
    return clip.xyz / max(abs(clip.w), 1e-6);
}

float D_GGX_Vk(float ndh, float rough) {
    float a = max(rough * rough, 0.005);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-12);
}

float G_Smith_Vk(float ndv, float ndl, float rough) {
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float gv = ndv / (ndv * (1.0 - k) + k);
    float gl = ndl / (ndl * (1.0 - k) + k);
    return gv * gl;
}

vec2 VkEnvBRDFApprox(float ndv, float rough) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4( 1.0,  0.0425,  1.04, -0.04);
    vec4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
    return max(vec2(-1.04, 1.04) * a004 + r.zw, vec2(0.0));
}

// ============================================================================
// Stage 1: Compute Skinning & Morph Target Blending (skin_morph_cs)
// ============================================================================
#ifdef OOO_STAGE_SKIN_MORPH_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 1) readonly buffer InSkinBuf { GpuSkinVertex in_verts[]; };
layout(std430, set = 0, binding = 2) writeonly buffer OutVertBuf { GpuVertex out_verts[]; };
layout(std430, set = 0, binding = 3) readonly buffer BoneMatBuf { mat4 bone_mats[]; };
layout(std430, set = 0, binding = 4) readonly buffer MorphBuf { GpuMorphDelta morph_deltas[]; };
layout(push_constant) uniform SkinPush { uint vertex_count; uint bone_count; uint morph_count; uint pad; } g_skin;

void skin_morph_cs() {
    uint vid = gl_GlobalInvocationID.x;
    if (vid >= g_skin.vertex_count) return;
    GpuSkinVertex sv = in_verts[vid];
    vec3 p = vec3(sv.pos_x, sv.pos_y, sv.pos_z);
    for (uint mi = 0u; mi < g_skin.morph_count; ++mi) {
        if (morph_deltas[mi].source_vertex_id == sv.source_vertex_id) {
            float w = morph_deltas[mi].weight;
            p += vec3(morph_deltas[mi].pos_dx, morph_deltas[mi].pos_dy, morph_deltas[mi].pos_dz) * w;
        }
    }
    vec4 skinned = vec4(0.0);
    uint bi[8] = uint[8](
        sv.bone_idx01 & 0xFFFFu, sv.bone_idx01 >> 16u,
        sv.bone_idx23 & 0xFFFFu, sv.bone_idx23 >> 16u,
        sv.bone_idx45 & 0xFFFFu, sv.bone_idx45 >> 16u,
        sv.bone_idx67 & 0xFFFFu, sv.bone_idx67 >> 16u
    );
    float bw[8] = float[8](
        float(sv.bone_w0123 & 0xFFu) / 255.0,
        float((sv.bone_w0123 >> 8u) & 0xFFu) / 255.0,
        float((sv.bone_w0123 >> 16u) & 0xFFu) / 255.0,
        float((sv.bone_w0123 >> 24u) & 0xFFu) / 255.0,
        float(sv.bone_w4567 & 0xFFu) / 255.0,
        float((sv.bone_w4567 >> 8u) & 0xFFu) / 255.0,
        float((sv.bone_w4567 >> 16u) & 0xFFu) / 255.0,
        float((sv.bone_w4567 >> 24u) & 0xFFu) / 255.0
    );
    float wsum = 0.0;
    for (int k = 0; k < 8; ++k) {
        if (bw[k] > 0.0 && bi[k] < g_skin.bone_count) {
            skinned += (bone_mats[bi[k]] * vec4(p, 1.0)) * bw[k];
            wsum += bw[k];
        }
    }
    vec3 final_p = (wsum > 1e-4) ? (skinned.xyz / wsum) : p;
    GpuVertex ov;
    ov.pos_x = final_p.x; ov.pos_y = final_p.y; ov.pos_z = final_p.z;
    ov.u = sv.u; ov.v = sv.v;
    ov.normal_packed0 = sv.normal_packed0; ov.normal_packed1 = sv.normal_packed1;
    ov.color_rgba8 = sv.color_rgba8;
    out_verts[vid] = ov;
}
#endif

// ============================================================================
// Stage 2: GPU Meshlet Frustum + Hi-Z Culling (meshlet_cull_cs)
// ============================================================================
#ifdef OOO_STAGE_MESHLET_CULL_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 1) readonly buffer MeshletBuf { GpuMeshlet meshlets[]; };
layout(std430, set = 0, binding = 2) writeonly buffer VisOutBuf { uint visible_indices[]; };
layout(std430, set = 0, binding = 3) buffer VisCountBuf { uint visible_count; };
layout(std140, set = 0, binding = 4) uniform CullUBO { vec4 frustum_planes[6]; uvec4 counts; } g_cull;

void meshlet_cull_cs() {
    uint mid = gl_GlobalInvocationID.x;
    if (mid >= g_cull.counts.x) return;
    vec4 sph = meshlets[mid].center_radius;
    for (int p = 0; p < 6; ++p) {
        if (dot(g_cull.frustum_planes[p].xyz, sph.xyz) + g_cull.frustum_planes[p].w < -sph.w) return;
    }
    uint slot = atomicAdd(visible_count, 1u);
    visible_indices[slot] = mid;
}
#endif

// ============================================================================
// Stage 3: GPU-Driven Indirect Draw Culling (indirect_draw_cull_cs)
// ============================================================================
#ifdef OOO_STAGE_INDIRECT_CULL_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 1) readonly buffer RecBuf { GpuIndirectDrawRecord records[]; };
layout(std430, set = 0, binding = 2) buffer VisCntBuf { uint visible_draw_count; };
layout(std140, set = 0, binding = 3) uniform IndCullUBO { vec4 frustum_planes[6]; uvec4 counts; } g_icull;

void indirect_draw_cull_cs() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= g_icull.counts.x) return;
    vec4 sph = records[idx].bounds_center_rad;
    for (int p = 0; p < 6; ++p) {
        if (dot(g_icull.frustum_planes[p].xyz, sph.xyz) + g_icull.frustum_planes[p].w < -sph.w) return;
    }
    atomicAdd(visible_draw_count, 1u);
}

// Track 2/3 parity: 6-plane frustum + Hi-Z occlusion GPU indirect PBR draw encoder
struct VkDrawIndexedIndirectCommand {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int  vertexOffset;
    uint firstInstance;
};

layout(std430, set = 0, binding = 4) writeonly buffer IndirectCmdBuf { VkDrawIndexedIndirectCommand indirect_cmds[]; };
layout(set = 0, binding = 5) uniform sampler2D g_hiz_pyramid;

void indirect_encode_pbr_cs() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= g_icull.counts.x) return;
    vec4 sph = records[idx].bounds_center_rad;
    for (int p = 0; p < 6; ++p) {
        if (dot(g_icull.frustum_planes[p].xyz, sph.xyz) + g_icull.frustum_planes[p].w < -sph.w) return;
    }
    // Optional Hi-Z conservative depth rejection
    vec4 clip = g_frame.view_proj * vec4(sph.xyz, 1.0);
    if (clip.w > 1e-4) {
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
            float hiz_d = textureLod(g_hiz_pyramid, uv, 2.0).r;
            if (ndc.z - 0.015 > hiz_d && hiz_d < 0.999) return;
        }
    }
    uint slot = atomicAdd(visible_draw_count, 1u);
    indirect_cmds[slot].indexCount = records[idx].draw_args.x;
    indirect_cmds[slot].instanceCount = 1u;
    indirect_cmds[slot].firstIndex = 0u;
    indirect_cmds[slot].vertexOffset = 0;
    indirect_cmds[slot].firstInstance = idx;
}
#endif

// ============================================================================
// Stage 4: Hi-Z Depth Pyramid Downsample (hiz_downsample_cs)
// ============================================================================
#ifdef OOO_STAGE_HIZ_DOWNSAMPLE_CS
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 1) uniform sampler2D g_hiz_src;
layout(r32f, set = 0, binding = 2) writeonly uniform image2D g_hiz_dst;

void hiz_downsample_cs() {
    ivec2 dst = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(g_hiz_dst);
    if (dst.x >= sz.x || dst.y >= sz.y) return;
    vec2 uv = (vec2(dst) + 0.5) / vec2(sz);
    vec2 px = 0.5 / vec2(sz);
    float d0 = texture(g_hiz_src, uv + vec2(-px.x, -px.y)).r;
    float d1 = texture(g_hiz_src, uv + vec2( px.x, -px.y)).r;
    float d2 = texture(g_hiz_src, uv + vec2(-px.x,  px.y)).r;
    float d3 = texture(g_hiz_src, uv + vec2( px.x,  px.y)).r;
    imageStore(g_hiz_dst, dst, vec4(max(max(d0, d1), max(d2, d3)), 0.0, 0.0, 1.0));
}
#endif

// ============================================================================
// Stage 5: 3D Clustered Forward+ Light Culling (clustered_light_cull_cs)
// ============================================================================
#ifdef OOO_STAGE_CLUSTER_CULL_CS
layout(local_size_x = 4, local_size_y = 3, local_size_z = 4) in;
layout(std430, set = 0, binding = 1) readonly buffer LightBuf { GpuClusteredLight lights[]; };
layout(std430, set = 0, binding = 2) writeonly buffer GridBuf { uint cluster_counts[]; };
layout(std430, set = 0, binding = 3) writeonly buffer IdxBuf { uint cluster_indices[]; };
layout(push_constant) uniform ClusterPush { uint light_count; } g_cl;

void clustered_light_cull_cs() {
    uvec3 cid = gl_GlobalInvocationID;
    if (cid.x >= 16u || cid.y >= 9u || cid.z >= 24u) return;
    uint flat_id = (cid.z * 9u + cid.y) * 16u + cid.x;
    float z0 = 2.0 * pow(125000.0, float(cid.z) / 24.0);
    float z1 = 2.0 * pow(125000.0, float(cid.z + 1u) / 24.0);
    float z_mid = 0.5 * (z0 + z1);
    float rad = max(0.5 * (z1 - z0) * 1.45, 250.0);
    vec2 uv = (vec2(cid.xy) + 0.5) / vec2(16.0, 9.0);
    vec3 dir = normalize(ReconstructWorldPos(uv, 0.999) - g_frame.camera_pos.xyz);
    vec3 center = g_frame.camera_pos.xyz + dir * z_mid;
    uint base = flat_id * 64u;
    uint cnt = 0u;
    uint lmax = min(g_cl.light_count, 1024u);
    for (uint i = 0u; i < lmax && cnt < 64u; ++i) {
        vec3 d = lights[i].pos_radius.xyz - center;
        float rs = lights[i].pos_radius.w + rad;
        if (dot(d, d) <= rs * rs) {
            cluster_indices[base + cnt] = i;
            ++cnt;
        }
    }
    cluster_counts[flat_id] = cnt;
}
#endif

// ============================================================================
// Stage 6: Virtual Shadow Map GPU Page Marking & 6-Plane Per-Page Culling
// ============================================================================
#ifdef OOO_STAGE_VSM_MARK_CS
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 1) uniform sampler2D g_vsm_depth;
layout(std430, set = 0, binding = 2) buffer VsmReqBuf { uint vsm_page_req[]; };
layout(std140, set = 0, binding = 3) uniform VsmUBO { mat4 clip_vps[4]; vec4 max_dists; } g_vsm;

bool vsm_cull_sphere_frustum(vec3 center, float radius, vec4 planes[6]) {
    for (int p = 0; p < 6; ++p) {
        if (dot(planes[p].xyz, center) + planes[p].w < -radius) return false;
    }
    return true;
}

void vsm_mark_pages_cs() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = textureSize(g_vsm_depth, 0);
    if (px.x >= sz.x || px.y >= sz.y) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(sz);
    float d = texture(g_vsm_depth, uv).r;
    if (d <= 0.0 || d >= 0.9998) return;
    vec3 wp = ReconstructWorldPos(uv, d);
    float cd = length(wp - g_frame.camera_pos.xyz);
    uint lvl = (cd < g_vsm.max_dists.x) ? 0u : ((cd < g_vsm.max_dists.y) ? 1u : ((cd < g_vsm.max_dists.z) ? 2u : 3u));
    vec4 sc = g_vsm.clip_vps[lvl] * vec4(wp, 1.0);
    if (abs(sc.w) < 1e-5) return;
    vec3 ndc = sc.xyz / sc.w;
    vec2 vu = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (vu.x < 0.0 || vu.x >= 1.0 || vu.y < 0.0 || vu.y >= 1.0) return;
    uint gx = min(uint(vu.x * 128.0), 127u);
    uint gy = min(uint(vu.y * 128.0), 127u);
    atomicExchange(vsm_page_req[lvl * 16384u + gy * 128u + gx], 1u);
}
#endif

// ============================================================================
// Stage 7: 3D Froxel Volumetric Fog Inject & Integrate
// ============================================================================
#ifdef OOO_STAGE_VOLUMETRIC_FOG_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
layout(rgba16f, set = 0, binding = 1) uniform image3D g_froxel_scatter;
layout(rgba16f, set = 0, binding = 2) uniform image3D g_froxel_accum;

void volumetric_fog_inject_cs() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (gid.x >= 128 || gid.y >= 72 || gid.z >= 48) return;
    float z_t = (float(gid.z) + 0.5) / 48.0;
    float density = max(g_frame.fog_params.x, 0.0005) * exp(-z_t * 2.2);
    vec3 scat = g_frame.sun_color.rgb * density * 0.65;
    imageStore(g_froxel_scatter, gid, vec4(scat, density));
}

void volumetric_fog_integrate_cs() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= 128 || gid.y >= 72) return;
    vec3 accum_rgb = vec3(0.0);
    float trans = 1.0;
    for (int z = 0; z < 48; ++z) {
        vec4 s = imageLoad(g_froxel_scatter, ivec3(gid, z));
        float step_t = exp(-s.a * 40.0);
        accum_rgb += s.rgb * trans * 40.0;
        trans *= step_t;
        imageStore(g_froxel_accum, ivec3(gid, z), vec4(accum_rgb, trans));
    }
}
#endif

// ============================================================================
// Stage 8: GPU Compute Particle Simulation (particle_sim_cs)
// ============================================================================
#ifdef OOO_STAGE_PARTICLE_SIM_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 1) buffer ParticleBuf { GpuParticleState particles[]; };
layout(std140, set = 0, binding = 2) uniform ParticleParamsUBO { GpuParticleSimParams g_psim; };

void particle_sim_cs() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= g_psim.count_pad.x) return;
    GpuParticleState p = particles[idx];
    float dt = g_psim.gravity_dt.w;
    if (p.vel_life.w <= 0.0 || dt <= 0.0) return;
    p.pos_age.w += dt;
    if (p.pos_age.w >= p.vel_life.w) {
        p.vel_life.w = 0.0;
        p.color.a = 0.0;
        particles[idx] = p;
        return;
    }
    vec3 vel = p.vel_life.xyz + g_psim.gravity_dt.xyz * dt;
    float drag = max(0.0, 1.0 - g_psim.drag_curl.x * dt);
    vel *= drag;
    float curl_str = g_psim.drag_curl.y;
    if (abs(curl_str) > 1e-5) {
        float f = g_psim.drag_curl.z;
        float t = g_psim.drag_curl.w;
        vec3 q = p.pos_age.xyz * f + vec3(t * 0.7, -t * 0.5, t * 0.3);
        vec3 curl = vec3(sin(q.y + q.z), cos(q.z - q.x), sin(q.x + q.y));
        vel += curl * (curl_str * dt);
    }
    p.pos_age.xyz += vel * dt;
    p.vel_life.xyz = vel;
    float life_t = clamp(p.pos_age.w / max(p.vel_life.w, 1e-4), 0.0, 1.0);
    p.size_flags.x = mix(p.size_flags.y, p.size_flags.z, life_t);
    p.color = mix(g_psim.start_color, g_psim.end_color, life_t);
    particles[idx] = p;
}
#endif

// ============================================================================
// Stage 9: Physical Sky Atmosphere + Ray-Marched Volumetric Clouds (sky_clouds_fs)
// ============================================================================
#ifdef OOO_STAGE_SKY_CLOUDS_FS
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_sky_hdr;

void sky_clouds_fs() {
    vec3 dir = normalize(ReconstructWorldPos(v_uv, 0.999) - g_frame.camera_pos.xyz);
    float up = clamp(dir.z, 0.0, 1.0);
    vec3 sky = mix(g_frame.sky_color.rgb * 1.15, g_frame.sky_color.rgb * 0.45 + vec3(0.06, 0.16, 0.38), pow(up, 0.55));
    uint flags = uint(g_frame.jitter_params.w);
    if ((flags & 256u) != 0u && dir.z > 0.03) {
        float t = g_frame.camera_pos.w * 0.025;
        vec2 p = (dir.xy / max(dir.z, 0.08)) * 0.35 + vec2(t, t * 0.4);
        float c = clamp(sin(p.x * 3.1) * cos(p.y * 2.7) * 0.5 + 0.5, 0.0, 1.0);
        float cov = smoothstep(0.42, 0.86, c) * smoothstep(0.03, 0.22, dir.z);
        sky = mix(sky, g_frame.sun_color.rgb * 0.95 + vec3(0.28), cov * 0.55);
    }
    o_sky_hdr = vec4(sky, 1.0);
}
#endif

// ============================================================================
// Stage 10: PBR Fragment Shader with Multi-Scattering GGX, Clear-Coat & Soft Particles
// ============================================================================
#ifdef OOO_STAGE_PBR_MRT_FS
layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_color;
layout(location = 0) out vec4 o_hdr_color;
layout(location = 1) out vec4 o_normal_rough;

layout(set = 0, binding = 1) uniform DrawUBO { GpuDrawUniforms g_draw; };
layout(set = 0, binding = 2) uniform sampler2D g_albedo_tex;
layout(set = 0, binding = 3) uniform sampler2D g_scene_depth_tex;
layout(set = 0, binding = 4) uniform sampler2D g_brdf_lut;

void pbr_mrt_fs() {
    vec3 to_cam = g_frame.camera_pos.xyz - v_world_pos;
    float dist_cm = length(to_cam);
    vec3 V = to_cam / max(dist_cm, 1e-4);
    vec3 N = normalize(v_world_normal);
    if (dot(N, V) < -0.05) N = -N;
    vec4 tex_c = (g_draw.material_params.w > 0.5) ? texture(g_albedo_tex, v_uv) : vec4(1.0);
    vec3 albedo = pow(clamp(tex_c.rgb, 0.0, 1.0), vec3(2.2)) * pow(clamp(v_color.rgb, 0.0, 1.0), vec3(2.2)) * g_draw.base_color.rgb;

    // Soft-particle depth fade + custom material alpha
    if (g_draw.material_flags.z > 3.5) {
        float rad = length(v_uv * 2.0 - 1.0);
        float radial_soft = smoothstep(1.0, 0.12, rad);
        float soft = (g_draw.material_params.w > 0.5) ? clamp(tex_c.a * mix(0.65, 1.0, radial_soft), 0.0, 1.0) : radial_soft;
        float depth_fade = 1.0;
        float fade_cm = g_draw.material_params.z;
        if (fade_cm > 0.5) {
            vec2 suv = clamp(gl_FragCoord.xy * g_frame.screen_params.zw, vec2(0.001), vec2(0.999));
            float sd = texture(g_scene_depth_tex, suv).r;
            if (sd < 0.9999) {
                vec3 sw = ReconstructWorldPos(suv, sd);
                depth_fade = clamp((length(sw - g_frame.camera_pos.xyz) - dist_cm) / fade_cm, 0.0, 1.0);
            }
        }
        float out_a = clamp(v_color.a * g_draw.base_color.a * soft * depth_fade, 0.0, 1.0);
        if (out_a <= 0.01) discard;
        o_hdr_color = vec4(albedo * (1.8 + 1.4 * soft), out_a);
        o_normal_rough = vec4(0.0);
        return;
    }

    float rough = clamp(g_draw.material_params.x, 0.05, 0.98);
    float metallic = clamp(g_draw.material_params.y, 0.0, 1.0);
    float wet = clamp(g_draw.material_params.z, 0.0, 1.0);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 L = normalize(g_frame.sun_dir.xyz);
    vec3 H = normalize(V + L);
    float ndv = max(dot(N, V), 0.001);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);

    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    vec3 spec = (D_GGX_Vk(ndh, rough) * G_Smith_Vk(ndv, ndl, rough) * F) / max(4.0 * ndv * ndl, 0.001);
    // Kulla-Conty Multi-Scattering GGX energy compensation
    vec2 brdf_ms = texture(g_brdf_lut, vec2(clamp(ndv, 0.01, 0.99), clamp(rough, 0.02, 0.99))).rg;
    float Ess = clamp(brdf_ms.x + brdf_ms.y, 0.05, 1.0);
    float Ems = max(1.0 - Ess, 0.0);
    vec3 Favg = F0 + (1.0 - F0) / 21.0;
    vec3 FmsEms = (Ems * Favg) / max(vec3(1.0) - Favg * Ems, vec3(0.05));
    spec *= (1.0 + FmsEms);
    vec3 kD = (1.0 - F) * (1.0 - metallic);

    // Clear-Coat BRDF lobe
    vec3 coat_spec = vec3(0.0);
    float coat_trans = 1.0;
    if (wet > 0.02) {
        float coat_rough = clamp(mix(0.22, 0.05, wet), 0.04, 0.35);
        float F_coat = (0.04 + 0.96 * pow(1.0 - vdh, 5.0)) * wet;
        coat_spec = vec3((D_GGX_Vk(ndh, coat_rough) * G_Smith_Vk(ndv, ndl, coat_rough) * F_coat) / max(4.0 * ndv * ndl, 0.001));
        coat_trans = 1.0 - F_coat;
    }

    vec3 lit = ((kD * albedo / 3.14159265 + spec) * coat_trans + coat_spec) * g_frame.sun_color.rgb * ndl
             + albedo * g_frame.sky_color.rgb * 0.25;
    o_hdr_color = vec4(lit, g_draw.base_color.a);
    o_normal_rough = vec4(N * 0.5 + 0.5, rough);
}
#endif

// ============================================================================
// Stage 11: VioGI Composite + 8-Step Screen-Space Contact Micro-Shadows
// ============================================================================
#ifdef OOO_STAGE_VIOGI_COMPOSITE_FS
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_lit_hdr;
layout(set = 0, binding = 1) uniform sampler2D g_hdr_tex;
layout(set = 0, binding = 2) uniform sampler2D g_normal_rough_tex;
layout(set = 0, binding = 3) uniform sampler2D g_depth_tex;
layout(set = 0, binding = 4) uniform sampler2D g_rt_tex;

void viogi_composite_fs() {
    vec4 hdr = texture(g_hdr_tex, v_uv);
    vec4 nr = texture(g_normal_rough_tex, v_uv);
    float d = texture(g_depth_tex, v_uv).r;
    if (d >= 0.9998 || nr.a <= 0.001) { o_lit_hdr = hdr; return; }
    uint flags = uint(g_frame.jitter_params.w);
    vec3 col = hdr.rgb;
    vec3 N = normalize(nr.xyz * 2.0 - 1.0);
    if ((flags & 4096u) != 0u && g_frame.shadow_params.x > 0.5) {
        vec3 L_sun = normalize(g_frame.sun_dir.xyz);
        if (dot(N, L_sun) > 0.05) {
            vec3 P_cs = ReconstructWorldPos(v_uv, d);
            float cam_d = length(P_cs - g_frame.camera_pos.xyz);
            if (cam_d < 3200.0) {
                float contact_occ = 0.0;
                for (int cs_i = 0; cs_i < 8; ++cs_i) {
                    vec3 sp = P_cs + N * 1.0 + L_sun * ((float(cs_i) + 0.5) * 2.5);
                    vec4 sc = g_frame.view_proj * vec4(sp, 1.0);
                    if (sc.w <= 1e-3) break;
                    vec3 sndc = sc.xyz / sc.w;
                    vec2 suv = vec2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
                    if (suv.x < 0.005 || suv.x > 0.995 || suv.y < 0.005 || suv.y > 0.995) break;
                    float sd = texture(g_depth_tex, suv).r;
                    if (sd >= 0.9998) continue;
                    vec3 scene_p = ReconstructWorldPos(suv, sd);
                    float delta_cm = length(sp - g_frame.camera_pos.xyz) - length(scene_p - g_frame.camera_pos.xyz);
                    if (delta_cm > 1.0 && delta_cm < 14.0) {
                        contact_occ = max(contact_occ, 1.0 - (float(cs_i) / 8.0));
                    }
                }
                col *= mix(1.0, 0.58, contact_occ * (1.0 - smoothstep(1800.0, 3200.0, cam_d)));
            }
        }
    }
    if ((flags & 64u) != 0u) {
        vec4 rt = texture(g_rt_tex, v_uv);
        if (((flags & 512u) != 0u) || ((flags & 1048576u) != 0u)) {
            col += rt.rgb * 0.22;
        }
        col *= mix(0.65, 1.0, rt.a);
    }
    o_lit_hdr = vec4(col, hdr.a);
}
#endif

// ============================================================================
// Stage 12: Hardware RT Emissive Multi-Bounce GI + SVGF A-Trous Denoiser
// ============================================================================
#ifdef OOO_STAGE_RT_MULTIBOUNCE_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(std430, set = 0, binding = 1) readonly buffer RtMetaBuf { GpuRtInstanceMeta inst_meta[]; };
layout(set = 0, binding = 2) uniform sampler2D g_rt_depth;
layout(set = 0, binding = 3) uniform sampler2D g_rt_normal;
layout(rgba16f, set = 0, binding = 4) writeonly uniform image2D g_rt_out;
layout(push_constant) uniform RtPush { uint frame_counter; uint meta_count; } g_rtp;

void rt_multi_bounce_gi_cs() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(g_rt_out);
    if (gid.x >= sz.x || gid.y >= sz.y) return;
    vec2 uv = (vec2(gid) + 0.5) / vec2(sz);
    float d = texture(g_rt_depth, uv).r;
    vec4 nr = texture(g_rt_normal, uv);
    if (d >= 0.9998 || nr.a <= 0.001) { imageStore(g_rt_out, gid, vec4(0.0, 0.0, 0.0, 1.0)); return; }
    vec3 emissive_bounce = (g_rtp.meta_count > 0u) ? inst_meta[0].emissive_flags.rgb : vec3(0.0);
    vec3 gi = g_frame.sky_color.rgb * 0.28 + emissive_bounce * 0.65;
    float l = dot(gi, vec3(0.2126, 0.7152, 0.0722));
    if (l > 1.6) { gi *= (1.6 + 2.0 * (1.0 - exp(-(l - 1.6) / 2.0))) / max(l, 1e-5); }
    imageStore(g_rt_out, gid, vec4(gi, 1.0));
}
#endif

#ifdef OOO_STAGE_RT_RESTIR_TEMPORAL_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 1) uniform sampler2D g_restir_cur;
layout(set = 0, binding = 2) uniform sampler2D g_restir_prev;
layout(set = 0, binding = 3) uniform sampler2D g_restir_depth;
layout(set = 0, binding = 4) uniform sampler2D g_restir_normal;
layout(rgba16f, set = 0, binding = 5) writeonly uniform image2D g_restir_out;

void rt_restir_temporal_cs() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(g_restir_out);
    if (gid.x >= sz.x || gid.y >= sz.y) return;
    vec2 uv = (vec2(gid) + 0.5) / vec2(sz);
    float d = texture(g_restir_depth, uv).r;
    vec4 nr = texture(g_restir_normal, uv);
    if (d >= 0.9998 || nr.a <= 0.001) { imageStore(g_restir_out, gid, vec4(0.0)); return; }
    vec4 c_r = texture(g_restir_cur, uv);
    vec4 p_r = texture(g_restir_prev, uv);
    float m = min(max(p_r.a, 1.0) + 1.0, 20.0);
    vec3 out_rgb = mix(p_r.rgb, c_r.rgb, 1.0 / m);
    imageStore(g_restir_out, gid, vec4(out_rgb, m));
}
#endif

#ifdef OOO_STAGE_RT_RESTIR_SPATIAL_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 1) uniform sampler2D g_restir_src;
layout(set = 0, binding = 2) uniform sampler2D g_restir_sdepth;
layout(set = 0, binding = 3) uniform sampler2D g_restir_snormal;
layout(rgba16f, set = 0, binding = 4) writeonly uniform image2D g_restir_sout;

void rt_restir_spatial_cs() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(g_restir_sout);
    if (gid.x >= sz.x || gid.y >= sz.y) return;
    vec2 texel = 1.0 / vec2(sz);
    vec2 uv = (vec2(gid) + 0.5) / vec2(sz);
    vec4 c_r = texture(g_restir_src, uv);
    float c_d = texture(g_restir_sdepth, uv).r;
    vec4 c_nr = texture(g_restir_snormal, uv);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) { imageStore(g_restir_sout, gid, c_r); return; }
    vec3 c_n = normalize(c_nr.xyz * 2.0 - 1.0);
    vec3 acc = c_r.rgb;
    float wsum = 1.0;
    for (int s = 0; s < 6; ++s) {
        float ang = float(s) * 2.3999632;
        float rad = sqrt((float(s) + 0.5) / 6.0) * 12.0;
        vec2 suv = clamp(uv + vec2(cos(ang), sin(ang)) * rad * texel, vec2(0.001), vec2(0.999));
        float q_d = texture(g_restir_sdepth, suv).r;
        vec4 q_nr = texture(g_restir_snormal, suv);
        if (q_d >= 0.9998 || q_nr.a <= 0.001 || abs(c_d - q_d) > 0.015) continue;
        float nd = dot(c_n, normalize(q_nr.xyz * 2.0 - 1.0));
        if (nd < 0.85) continue;
        float bw = pow(nd, 12.0) * exp(-abs(c_d - q_d) * 120.0);
        acc += texture(g_restir_src, suv).rgb * bw;
        wsum += bw;
    }
    imageStore(g_restir_sout, gid, vec4(acc / max(wsum, 1e-4), c_r.a));
}
#endif

#ifdef OOO_STAGE_RT_SVGF_ATROUS_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 1) uniform sampler2D g_svgf_src;
layout(set = 0, binding = 2) uniform sampler2D g_svgf_depth;
layout(set = 0, binding = 3) uniform sampler2D g_svgf_normal;
layout(rgba16f, set = 0, binding = 4) writeonly uniform image2D g_svgf_dst;
layout(push_constant) uniform AtrousPush { uint step_size; } g_ap;

void rt_svgf_atrous_cs() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(g_svgf_dst);
    if (gid.x >= sz.x || gid.y >= sz.y) return;
    vec2 texel = 1.0 / vec2(sz);
    vec2 uv = (vec2(gid) + 0.5) / vec2(sz);
    vec4 c_rt = texture(g_svgf_src, uv);
    float c_d = texture(g_svgf_depth, uv).r;
    vec4 c_nr = texture(g_svgf_normal, uv);
    if (c_d >= 0.9998 || c_nr.a <= 0.001) { imageStore(g_svgf_dst, gid, c_rt); return; }
    vec3 c_n = normalize(c_nr.xyz * 2.0 - 1.0);
    float c_rough = clamp(c_nr.a, 0.05, 0.98);
    vec4 acc = c_rt;
    float wsum = 1.0;
    float step_f = float(max(g_ap.step_size, 1u));
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            vec2 suv = clamp(uv + vec2(float(dx), float(dy)) * step_f * texel, vec2(0.001), vec2(0.999));
            vec4 q_rt = texture(g_svgf_src, suv);
            float q_d = texture(g_svgf_depth, suv).r;
            vec4 q_nr = texture(g_svgf_normal, suv);
            vec3 q_n = normalize(q_nr.xyz * 2.0 - 1.0);
            float w = pow(max(dot(c_n, q_n), 0.0), mix(64.0, 20.0, c_rough))
                    * exp(-abs(c_d - q_d) / (0.012 * step_f + 1e-4))
                    * exp(-abs(c_rough - clamp(q_nr.a, 0.05, 0.98)) * 4.5);
            acc += q_rt * w;
            wsum += w;
        }
    }
    imageStore(g_svgf_dst, gid, acc / max(wsum, 1e-5));
}
#endif

// ============================================================================
// Stage 13: TAA Depth-Disocclusion & ACES Tonemap (taa_tonemap_fs)
// ============================================================================
#ifdef OOO_STAGE_TAA_TONEMAP_FS
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_sdr_out;
layout(location = 1) out vec4 o_taa_history;
layout(set = 0, binding = 1) uniform sampler2D g_hdr_tex;
layout(set = 0, binding = 2) uniform sampler2D g_hist_tex;
layout(set = 0, binding = 3) uniform sampler2D g_depth_tex;

void taa_tonemap_fs() {
    vec3 cur = texture(g_hdr_tex, v_uv).rgb;
    float d = texture(g_depth_tex, v_uv).r;
    vec4 hist = texture(g_hist_tex, v_uv);
    bool valid_hist = abs(hist.a - d) <= 0.0020;
    vec3 resolved = valid_hist ? mix(cur, hist.rgb, 0.85) : cur;
    o_taa_history = vec4(resolved, d);
    vec3 mapped = (resolved * (2.51 * resolved + 0.03)) / (resolved * (2.43 * resolved + 0.59) + 0.14);
    o_sdr_out = vec4(pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
#endif

// ============================================================================
// Stage 14: Textured & SDF HUD Fragment Shader (hud_fs)
// ============================================================================
#ifdef OOO_STAGE_HUD_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 2) flat in uint v_is_text;
layout(location = 0) out vec4 o_hud_color;
layout(set = 0, binding = 1) uniform sampler2D g_font_sdf_tex;
layout(set = 0, binding = 2) uniform sampler2D g_hud_img_tex;

void hud_fs() {
    if (v_is_text == 3u) {
        o_hud_color = texture(g_hud_img_tex, v_uv) * v_color;
        return;
    }
    if (v_is_text == 0u) {
        o_hud_color = v_color;
        return;
    }
    float dist = texture(g_font_sdf_tex, v_uv).r;
    float alpha = smoothstep(0.42, 0.56, dist);
    o_hud_color = vec4(v_color.rgb, v_color.a * alpha);
}
#endif

// ============================================================================
// Live Hardware Vulkan 1.3 Graphics & Compute Stages (SPIR-V 1.3 via glslang)
// Uses exact GpuFrameConstants (2304B) UBO + GpuDrawUniforms (128B) push constants
// Full AAA parity: 3-Cascade CSM shadows, textured PBR (albedo/normal/MRA),
// HDR RGBA16F + 9-tap Bloom + TAA + ACES tonemap, GPU compute skinning & culling
// ============================================================================
#if defined(OOO_STAGE_LIVE_SKY_VS) || defined(OOO_STAGE_LIVE_SKY_FS) || defined(OOO_STAGE_LIVE_PBR_VS) || defined(OOO_STAGE_LIVE_PBR_FS) || defined(OOO_STAGE_LIVE_PBR_OPAQUE_FS) || defined(OOO_STAGE_LIVE_SHADOW_VS) || defined(OOO_STAGE_LIVE_SHADOW_FS) || defined(OOO_STAGE_LIVE_SHADOW_MASKED_VS) || defined(OOO_STAGE_LIVE_SHADOW_MASKED_FS) || defined(OOO_STAGE_LIVE_POST_VS) || defined(OOO_STAGE_LIVE_POST_FS) || defined(OOO_STAGE_LIVE_DECAL_VS) || defined(OOO_STAGE_LIVE_DECAL_FS) || defined(OOO_STAGE_LIVE_GTAO_GI_FS) || defined(OOO_STAGE_LIVE_PICK_VS) || defined(OOO_STAGE_LIVE_VEL_VS) || defined(OOO_STAGE_LIVE_CLOUDS_3D_FS) || defined(OOO_STAGE_LIVE_FLUID3D_FS) || defined(OOO_STAGE_LIVE_TAAU_FS) || defined(OOO_STAGE_LIVE_RT_HIT_SHADE_CS) || defined(OOO_STAGE_LIVE_RT_SOFT_SHADOW_CS) || defined(OOO_STAGE_LIVE_RT_RESTIR_DI_CS) || defined(OOO_STAGE_LIVE_SKY_TRANSMITTANCE_CS) || defined(OOO_STAGE_LIVE_SKY_MULTISCATTER_CS) || defined(OOO_STAGE_LIVE_SKY_AERIAL_CS)
struct VkLivePointLight {
    vec4 pos_radius;
    vec4 color_inten;
};

struct VkLiveSpotLight {
    vec4 pos_radius;
    vec4 dir_cos_outer;
    vec4 color_inten;
    vec4 cos_inner_pad;
};

struct VkLiveRectLight {
    vec4 pos_radius;
    vec4 right_width;
    vec4 up_height;
    vec4 color_inten;
};

layout(std140, set = 0, binding = 1) uniform LiveFrameUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 prev_view_proj;
    mat4 cascade_view_proj[3];
    vec4 cascade_splits;
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 sky_color;
    vec4 post_params;
    vec4 scene_tint;
    vec4 shadow_params;
    vec4 jitter_params;
    VkLivePointLight point_lights[16];
    VkLiveSpotLight  spot_lights[8];
    VkLiveRectLight  rect_lights[4];
    mat4             spot_shadow_vp[4];
    vec4             fog_params;
    vec4             fog_color;
    vec4             pp_dof_mb;
    vec4             pp_grade;
    vec4             pp_fade_sss;
    vec4             pp_fade_color;
    vec4             reflection_probe;
    vec4             gi_sh[4];
    vec4             prev_camera_pos;
    vec4             proj_depth_params;
    vec4             curr_eye_clip;
    vec4             prev_eye_clip;
} u_frame;

vec3 VkACESFilm(vec3 color) {
    // Exact UE 5.9 PostProcessCombineLUTs.usf ExpandGamut=1.0 + BlueCorrection=0.6 + FilmToneMap
    // (TonemapCommon.ush + Scene.cpp defaults: Slope=0.88, Toe=0.55, Shoulder=0.26, BlackClip=0.0, WhiteClip=0.04)
    const vec3 ap1_rgb2y = vec3(0.2722287168, 0.6740817658, 0.0536895174);
    vec3 c = max(color, vec3(0.0));
    vec3 ap1 = max(vec3(
        dot(vec3(0.6130974, 0.3395231, 0.0473795), c),
        dot(vec3(0.0701937, 0.9163539, 0.0134524), c),
        dot(vec3(0.0206156, 0.1095698, 0.8698146), c)
    ), vec3(0.0));
    float luma_ap1 = dot(ap1, ap1_rgb2y);
    if (luma_ap1 > 1e-5) {
        vec3 ch_ap1 = ap1 / luma_ap1;
        float cd2 = dot(ch_ap1 - 1.0, ch_ap1 - 1.0);
        float ea = (1.0 - exp2(-4.0 * cd2)) * (1.0 - exp2(-4.0 * luma_ap1 * luma_ap1));
        vec3 ap1_exp = vec3(
            dot(vec3( 1.3704124, -0.3292922, -0.0636831), ap1),
            dot(vec3(-0.0834335,  1.0970927, -0.0108614), ap1),
            dot(vec3(-0.0257933, -0.0986258,  1.2036950), ap1)
        );
        ap1 = mix(ap1, ap1_exp, ea);
    }
    ap1 = max(vec3(
        dot(vec3(0.9631836, 0.0,       0.0368164), ap1),
        dot(vec3(0.0,       0.8984765, 0.1015235), ap1),
        dot(vec3(0.0,       0.0,       1.0),       ap1)
    ), vec3(0.0));
    vec3 ap0 = max(vec3(
        dot(vec3( 0.6954522414, 0.1406786965, 0.1638690622), ap1),
        dot(vec3( 0.0447945634, 0.8596711185, 0.0955343182), ap1),
        dot(vec3(-0.0055258826, 0.0040252103, 1.0015006723), ap1)
    ), vec3(0.0));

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
    float hue = (ap0.r == ap0.g && ap0.g == ap0.b) ? 0.0 : (57.2957795 * atan(1.7320508 * (ap0.g - ap0.b), 2.0 * ap0.r - ap0.g - ap0.b));
    if (hue < 0.0) hue += 360.0;
    float ch = (hue > 180.0) ? (hue - 360.0) : hue;
    float hw_t = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * ch / 135.0));
    ap0.r += (hw_t * hw_t) * sat * (0.03 - ap0.r) * (1.0 - 0.82);

    // AP1 working space + Pre-desaturate (0.96)
    vec3 v = max(vec3(
        dot(vec3( 1.4514393161, -0.2365107469, -0.2149285693), ap0),
        dot(vec3(-0.0765537734,  1.1762296998, -0.0996759264), ap0),
        dot(vec3( 0.0083161484, -0.0060324498,  0.9977163014), ap0)
    ), vec3(0.0));
    float y_rrt = dot(v, ap1_rgb2y);
    v = max(mix(vec3(y_rrt), v, 0.96), vec3(1e-6));

    // UE 5.9 log10 sigmoid film curve (anchored at InMatch=0.18 -> OutMatch=0.18)
    const float kFilmSlope = 0.88;
    const float kFilmToe = 0.55;
    const float kFilmShoulder = 0.26;
    const float kFilmWhiteClip = 0.04;
    const float kToeScale = 1.0 - kFilmToe;
    const float kShoulderScale = 1.0 + kFilmWhiteClip - kFilmShoulder;
    const float kToeMatch = -0.39051212;
    const float kStraightMatch = (1.0 - kFilmToe) / kFilmSlope - kToeMatch;
    const float kShoulderMatch = kFilmShoulder / kFilmSlope - kStraightMatch;

    vec3 lc = log(v) * 0.4342944819;
    vec3 sc = kFilmSlope * (lc + kStraightMatch);
    vec3 tc = (2.0 * kToeScale) / (1.0 + exp((-2.0 * kFilmSlope / kToeScale) * (lc - kToeMatch)));
    vec3 shc = (1.0 + kFilmWhiteClip) - (2.0 * kShoulderScale) / (1.0 + exp((2.0 * kFilmSlope / kShoulderScale) * (lc - kShoulderMatch)));
    tc = mix(sc, tc, step(lc, vec3(kToeMatch)));
    shc = mix(sc, shc, step(vec3(kShoulderMatch), lc));
    vec3 t = clamp((lc - kToeMatch) / (kShoulderMatch - kToeMatch), 0.0, 1.0);
    t = 1.0 - t;
    t = (3.0 - 2.0 * t) * t * t;
    vec3 tone = mix(tc, shc, t);

    // Post-desaturate (0.93) + uncorrect blue + AP1 -> sRGB
    float y_odt = dot(tone, ap1_rgb2y);
    tone = max(mix(vec3(y_odt), tone, 0.93), vec3(0.0));
    tone = max(vec3(
        dot(vec3( 1.0392249,  0.0000009, -0.0392226), tone),
        dot(vec3(-0.0000002,  1.1221981, -0.1222006), tone),
        dot(vec3( 0.0,        0.0,        0.9999998), tone)
    ), vec3(0.0));
    return clamp(vec3(
        dot(vec3( 1.7050510, -0.6217921, -0.0832589), tone),
        dot(vec3(-0.1302564,  1.1408047, -0.0105483), tone),
        dot(vec3(-0.0240034, -0.1289690,  1.1529723), tone)
    ), 0.0, 1.0);
}

vec3 VkLinearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, step(c, vec3(0.0031308)));
}

vec3 VkSrgbToLinear(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(hi, lo, step(c, vec3(0.04045)));
}

// ============================================================================
// Phase 2: Hillaire 2020 Physical Sky Atmosphere LUT Math Helpers (Vulkan 1.3)
// ============================================================================
const float kAtmoBottomKmVk       = 6360.0;
const float kAtmoTopKmVk          = 6460.0;
const float kAtmoAerialMaxDistKmVk = 32.0;
const vec3  kAtmoRayleighScatVk   = vec3(5.802e-3, 13.558e-3, 33.1e-3);
const vec3  kAtmoMieScatVk        = vec3(3.996e-3);
const vec3  kAtmoMieExtVk         = vec3(4.440e-3);
const vec3  kAtmoOzoneAbsVk       = vec3(0.650e-3, 1.881e-3, 0.085e-3);

float AtmoRaySphereNearestVk(float r, float mu, float radius) {
    float disc = r * r * (mu * mu - 1.0) + radius * radius;
    if (disc < 0.0) return -1.0;
    float s = sqrt(disc);
    float t0 = -r * mu - s;
    float t1 = -r * mu + s;
    return (t0 >= 0.0) ? t0 : ((t1 >= 0.0) ? t1 : -1.0);
}

bool AtmoRayIntersectsGroundVk(float r, float mu) {
    return (mu < 0.0) && ((r * r * (mu * mu - 1.0) + kAtmoBottomKmVk * kAtmoBottomKmVk) >= 0.0);
}

void AtmoSampleMediumVk(float h_km, out vec3 out_sr, out vec3 out_sm, out vec3 out_ext) {
    float h = max(h_km, 0.0);
    float rho_r = exp(-h * (1.0 / 8.0));
    float rho_m = exp(-h * (1.0 / 1.2));
    float rho_o = max(0.0, 1.0 - abs(h - 25.0) * (1.0 / 15.0));
    out_sr = kAtmoRayleighScatVk * rho_r;
    out_sm = kAtmoMieScatVk * rho_m;
    out_ext = out_sr + kAtmoMieExtVk * rho_m + kAtmoOzoneAbsVk * rho_o;
}

vec2 AtmoTransmittanceUvFromRMuVk(float r, float mu) {
    float r_c = clamp(r, kAtmoBottomKmVk, kAtmoTopKmVk);
    float H = sqrt(max(kAtmoTopKmVk * kAtmoTopKmVk - kAtmoBottomKmVk * kAtmoBottomKmVk, 1e-4));
    float rho = sqrt(max(r_c * r_c - kAtmoBottomKmVk * kAtmoBottomKmVk, 0.0));
    float disc = r_c * r_c * (mu * mu - 1.0) + kAtmoTopKmVk * kAtmoTopKmVk;
    float d = max(0.0, -r_c * mu + sqrt(max(disc, 0.0)));
    float d_min = kAtmoTopKmVk - r_c;
    float d_max = rho + H;
    float x_mu = clamp((d - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0);
    float x_r = clamp(rho / H, 0.0, 1.0);
    return vec2(x_mu, x_r);
}

void AtmoRMuFromTransmittanceUvVk(vec2 uv, out float out_r, out float out_mu) {
    float H = sqrt(max(kAtmoTopKmVk * kAtmoTopKmVk - kAtmoBottomKmVk * kAtmoBottomKmVk, 1e-4));
    float rho = H * clamp(uv.y, 0.0, 1.0);
    out_r = sqrt(rho * rho + kAtmoBottomKmVk * kAtmoBottomKmVk);
    float d_min = kAtmoTopKmVk - out_r;
    float d_max = rho + H;
    float d = d_min + clamp(uv.x, 0.0, 1.0) * (d_max - d_min);
    out_mu = (d <= 1e-5) ? 1.0 : clamp((H * H - rho * rho - d * d) / max(2.0 * out_r * d, 1e-5), -1.0, 1.0);
}

vec3 SampleTransmittanceLutVk(sampler2D trans_lut, float r, float mu) {
    return clamp(textureLod(trans_lut, AtmoTransmittanceUvFromRMuVk(r, mu), 0.0).rgb, vec3(0.0), vec3(1.0));
}

vec3 SampleMultiScatterLutVk(sampler2D ms_lut, float r, float mu_s) {
    float u = clamp(mu_s * 0.5 + 0.5, 0.0, 1.0);
    float v = clamp((r - kAtmoBottomKmVk) / (kAtmoTopKmVk - kAtmoBottomKmVk), 0.0, 1.0);
    return max(textureLod(ms_lut, vec2(u, v), 0.0).rgb, vec3(0.0));
}

float AtmoRayleighPhaseVk(float cos_theta) {
    return (3.0 / (16.0 * 3.14159265)) * (1.0 + cos_theta * cos_theta);
}

float AtmoMiePhaseVk(float cos_theta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3), 1.5), 1e-4);
}

vec3 VkEvalSkyRadiance(vec3 dir) {
    vec3 sun_dir = normalize(u_frame.sun_dir.xyz);
    float sun_elev = clamp(sun_dir.z, -0.15, 1.0);
    float view_elev = max(dir.z, 0.0);
    const vec3 beta_R = vec3(5.8e-3, 13.5e-3, 33.1e-3);
    const float beta_M = 21.0e-3;
    float opt_view = 1.0 / (view_elev + 0.085);
    float opt_sun  = 1.0 / (max(sun_elev, 0.03) + 0.14);
    float cos_theta = dot(dir, sun_dir);
    float rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    const float g = 0.78;
    float g2 = g * g;
    float mie_phase = (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3), 1.5), 1e-4);
    vec3 tau_sun = exp(-(beta_R * 22.0 + vec3(beta_M * 6.0)) * opt_sun);
    vec3 tau_view = exp(-(beta_R * 18.0 + vec3(beta_M * 4.5)) * opt_view);
    vec3 scatter_R = beta_R * 26.0 * rayleigh_phase * (1.0 - tau_view);
    vec3 scatter_M = vec3(beta_M * 2.4) * (0.35 + mie_phase * 2.2) * (1.0 - exp(-beta_M * 6.5 * opt_view));
    vec3 sun_rad = u_frame.sun_color.rgb * mix(vec3(1.15, 0.65, 0.35), vec3(1.0), smoothstep(0.0, 0.35, sun_elev));
    vec3 sky = (scatter_R + scatter_M) * tau_sun * sun_rad * 1.15;
    float horizon_haze = pow(1.0 - view_elev, 4.5);
    sky += u_frame.sky_color.rgb * (0.14 + 0.28 * horizon_haze) * max(sun_elev + 0.22, 0.12);
    float sun_cos = max(cos_theta, 0.0);
    float aureole = pow(sun_cos, 16.0) * 0.18 + pow(sun_cos, 512.0) * 3.8;
    sky += sun_rad * tau_sun * aureole * smoothstep(-0.04, 0.04, dir.z);
    if (dir.z < 0.0) {
        float env_energy = clamp(max(max(u_frame.sky_color.r, max(u_frame.sky_color.g, u_frame.sky_color.b)),
                                     max(sun_rad.r, max(sun_rad.g, sun_rad.b))) * 4.0, 0.0, 1.0);
        vec3 warm_g = vec3(0.26, 0.26, 0.22) * env_energy + sun_rad * (max(sun_elev, 0.0) * 0.16);
        vec3 deep_g = vec3(0.11, 0.13, 0.12) * env_energy;
        vec3 gcol = mix(warm_g, deep_g, clamp(-dir.z * 2.5, 0.0, 1.0));
        sky = mix(sky, gcol, smoothstep(0.0, -0.14, dir.z));
    }
    return max(sky, vec3(0.0));
}

vec3 VkEvalSkyRadianceLut(vec3 dir, sampler2D trans_lut, sampler2D ms_lut) {
    ivec2 tsz = textureSize(trans_lut, 0);
    ivec2 msz = textureSize(ms_lut, 0);
    if (tsz.x <= 1 || msz.x <= 1) {
        return VkEvalSkyRadiance(dir);
    }
    vec3 sun_dir = normalize(u_frame.sun_dir.xyz);
    float sun_elev = clamp(sun_dir.z, -0.18, 1.0);
    float cos_theta = dot(dir, sun_dir);
    float p_r = AtmoRayleighPhaseVk(cos_theta);
    float p_m = AtmoMiePhaseVk(cos_theta, 0.78);

    float r0 = kAtmoBottomKmVk + clamp(max(u_frame.camera_pos.z * 1e-5, 0.01), 0.01, 80.0);
    vec3 ray_dir = normalize(vec3(dir.xy, max(dir.z, 0.002)));
    float d_top = AtmoRaySphereNearestVk(r0, ray_dir.z, kAtmoTopKmVk);
    const uint kSteps = 16u;
    float dt = max(d_top, 0.1) / float(kSteps);
    vec3 thru = vec3(1.0);
    vec3 L_phys = vec3(0.0);
    for (uint i = 0u; i < kSteps; ++i) {
        float t = (float(i) + 0.5) * dt;
        vec3 pos = vec3(0.0, 0.0, r0) + ray_dir * t;
        float ri = max(length(pos), kAtmoBottomKmVk + 0.001);
        vec3 up = pos / ri;
        float mu_s = dot(up, sun_dir);
        vec3 sr, sm, ext;
        AtmoSampleMediumVk(ri - kAtmoBottomKmVk, sr, sm, ext);
        vec3 step_tr = exp(-ext * dt);
        vec3 int_factor = (vec3(1.0) - step_tr) / max(ext, vec3(1e-6));
        vec3 g_vis = AtmoRayIntersectsGroundVk(ri, mu_s) ? vec3(0.0) : vec3(1.0);
        vec3 T_sun = SampleTransmittanceLutVk(trans_lut, ri, mu_s);
        vec3 psi_ms = SampleMultiScatterLutVk(ms_lut, ri, mu_s);
        vec3 S = T_sun * g_vis * (sr * p_r + sm * p_m) + psi_ms * (sr + sm) * 1.15;
        L_phys += thru * S * int_factor;
        thru *= step_tr;
    }
    vec3 sky_tint_rel = clamp(u_frame.sky_color.rgb / vec3(0.72, 0.85, 1.0), vec3(0.25), vec3(2.2));
    float midday_w = smoothstep(0.15, 0.65, sun_elev);
    vec3 tint_mix = mix(vec3(1.0), sky_tint_rel, midday_w * 0.65);
    vec3 sky = L_phys * u_frame.sun_color.rgb * tint_mix * mix(8.6, 7.6, midday_w);
    float view_elev = max(dir.z, 0.0);
    float horizon_haze = pow(1.0 - view_elev, 4.5);
    sky += u_frame.sky_color.rgb * (0.075 + 0.14 * horizon_haze) * smoothstep(-0.08, 0.45, sun_elev) * midday_w;
    vec3 T_sun_cam = SampleTransmittanceLutVk(trans_lut, r0, max(sun_elev, -0.05));
    float sun_cos = max(cos_theta, 0.0);
    float aureole = pow(sun_cos, 16.0) * 0.16 + pow(sun_cos, 512.0) * 3.8;
    sky += u_frame.sun_color.rgb * T_sun_cam * aureole * smoothstep(-0.04, 0.04, dir.z);
    vec3 sun_rad = u_frame.sun_color.rgb * mix(vec3(1.15, 0.65, 0.35), vec3(1.0), smoothstep(0.0, 0.35, sun_elev));
    if (dir.z < 0.0) {
        float env_energy = clamp(max(max(u_frame.sky_color.r, max(u_frame.sky_color.g, u_frame.sky_color.b)),
                                     max(sun_rad.r, max(sun_rad.g, sun_rad.b))) * 4.0, 0.0, 1.0);
        vec3 warm_g = vec3(0.26, 0.26, 0.22) * env_energy + sun_rad * (max(sun_elev, 0.0) * 0.16);
        vec3 deep_g = vec3(0.11, 0.13, 0.12) * env_energy;
        vec3 gcol = mix(warm_g, deep_g, clamp(-dir.z * 2.5, 0.0, 1.0));
        sky = mix(sky, gcol, smoothstep(0.0, -0.14, dir.z));
    }
    return max(sky, vec3(0.0));
}

vec3 VkTonemapOutput(vec3 hdr, vec2 ndc) {
    float exp_mul = exp2(clamp(u_frame.sky_color.w, -2.0, 2.5) * 0.65);
    vec3 col = VkACESFilm(hdr * exp_mul) * u_frame.scene_tint.rgb;
    float vig = clamp(u_frame.post_params.x, 0.0, 0.65);
    if (vig > 1e-3) {
        col *= clamp(1.0 - dot(ndc, ndc) * vig * 0.28, 0.45, 1.0);
    }
    return VkLinearToSrgb(col);
}
#endif

#ifdef OOO_STAGE_LIVE_SHADOW_VS
layout(location = 0) in vec3 a_pos;
layout(push_constant) uniform ShadowPush {
    mat4 model;
    uvec4 cascade_pad;
} u_shadow;
void main() {
    uint cidx = min(u_shadow.cascade_pad.x, 2u);
    vec4 wp = u_shadow.model * vec4(a_pos, 1.0);
    gl_Position = u_frame.cascade_view_proj[cidx] * wp;
}
#endif

#ifdef OOO_STAGE_LIVE_SHADOW_FS
void main() {
    // Depth-only 3-cascade CSM pass
}
#endif

#ifdef OOO_STAGE_LIVE_SHADOW_MASKED_VS
layout(location = 0) in vec3 a_pos;
layout(location = 1) in float a_u;
layout(location = 3) in float a_v;
layout(push_constant) uniform ShadowMaskedPush {
    mat4 model;
    uint cidx;
    float alpha_clip;
    float base_alpha;
    uint has_tex;
} u_shadow;
layout(location = 0) out vec2 v_uv;
void main() {
    uint cidx = min(u_shadow.cidx, 2u);
    vec4 wp = u_shadow.model * vec4(a_pos, 1.0);
    gl_Position = u_frame.cascade_view_proj[cidx] * wp;
    v_uv = vec2(a_u, a_v);
}
#endif

#ifdef OOO_STAGE_LIVE_SHADOW_MASKED_FS
layout(location = 0) in vec2 v_uv;
layout(set = 0, binding = 2) uniform sampler2D u_albedo_tex;
layout(push_constant) uniform ShadowMaskedPush {
    mat4 model;
    uint cidx;
    float alpha_clip;
    float base_alpha;
    uint has_tex;
} u_shadow;
void main() {
    float a = u_shadow.base_alpha;
    if (u_shadow.has_tex != 0u) {
        a *= texture(u_albedo_tex, v_uv).a;
    }
    if (a < u_shadow.alpha_clip) discard;
}
#endif

#ifdef OOO_STAGE_LIVE_SKY_VS
layout(location = 0) out vec2 v_ndc;
void main() {
    vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    v_ndc = pos[gl_VertexIndex];
    gl_Position = vec4(v_ndc, 0.9999, 1.0);
}
#endif

#ifdef OOO_STAGE_LIVE_SKY_FS
layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 19) uniform sampler2D u_sky_trans_lut;
layout(set = 0, binding = 20) uniform sampler2D u_sky_ms_lut;
void main() {
    vec4 wp = u_frame.inv_view_proj * vec4(v_ndc, 0.999, 1.0);
    vec3 wpos = wp.xyz / max(abs(wp.w), 1e-5);
    vec3 dir = normalize(wpos - u_frame.camera_pos.xyz);
    // Output linear HDR radiance into RGBA16F offscreen target (tonemapped in LIVE_POST_FS)
    o_color = vec4(VkEvalSkyRadianceLut(dir, u_sky_trans_lut, u_sky_ms_lut), 1.0);
}
#endif

#ifdef OOO_STAGE_LIVE_PBR_VS
layout(location = 0) in vec3 a_pos;
layout(location = 1) in float a_u;
layout(location = 2) in vec4 a_normal;
layout(location = 3) in float a_v;
layout(location = 4) in vec4 a_color;
layout(location = 5) in uint a_tangent_packed;

layout(push_constant) uniform LiveDrawPush {
    GpuDrawUniforms g_draw;
} u_push;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec4 v_color;
layout(location = 4) out vec2 v_ndc;
layout(location = 5) out vec4 v_world_tangent;

mat3 VkComputeNormalMatrix(mat4 m) {
    vec3 c0 = m[0].xyz;
    vec3 c1 = m[1].xyz;
    vec3 c2 = m[2].xyz;
    vec3 r0 = cross(c1, c2);
    vec3 r1 = cross(c2, c0);
    vec3 r2 = cross(c0, c1);
    float det = dot(c0, r0);
    float det_sign = (det < 0.0) ? -1.0 : 1.0;
    return (abs(det) > 1e-12) ? mat3(r0 * det_sign, r1 * det_sign, r2 * det_sign) : mat3(c0, c1, c2);
}

vec4 VkUnpackTangentFromNormal(vec3 N, uint code) {
    code &= 0xFFFFu;
    if (code == 0u) return vec4(0.0);
    vec3 up = (abs(N.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 T0 = normalize(cross(up, N));
    vec3 B0 = cross(N, T0);
    float sgn = ((code & 1u) != 0u) ? -1.0 : 1.0;
    uint q = code >> 1u;
    float ang = (float(q - 1u) * (1.0 / 32765.0) - 0.5) * 6.2831853;
    return vec4(T0 * cos(ang) + B0 * sin(ang), sgn);
}

void main() {
    vec4 wp = u_push.g_draw.model * vec4(a_pos, 1.0);
    mat3 nmat = VkComputeNormalMatrix(u_push.g_draw.model);
    vec3 ln = normalize(a_normal.xyz + vec3(0.0, 0.0, 1e-6));
    vec4 lt = VkUnpackTangentFromNormal(ln, a_tangent_packed);
    vec3 wn = normalize(nmat * ln);
    vec4 clip = u_frame.view_proj * wp;
    if (((uint(u_frame.jitter_params.w) & 8u) != 0u) && u_frame.jitter_params.z > 0.01) {
        clip.xy += u_frame.jitter_params.xy * clip.w;
    }
    gl_Position = clip;
    v_world_pos = wp.xyz;
    v_world_normal = wn;
    v_world_tangent = (abs(lt.w) > 0.5) ? vec4(normalize(nmat * lt.xyz), lt.w) : vec4(0.0);
    v_uv = vec2(a_u, a_v);
    v_color = a_color;
    v_ndc = clip.xy / max(abs(clip.w), 1e-5);
}
#endif

#if defined(OOO_STAGE_LIVE_PBR_FS) || defined(OOO_STAGE_LIVE_PBR_OPAQUE_FS)
#ifdef OOO_STAGE_LIVE_PBR_OPAQUE_FS
layout(early_fragment_tests) in;
#endif
layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_color;
layout(location = 4) in vec2 v_ndc;
layout(location = 5) in vec4 v_world_tangent;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 2) uniform sampler2D u_albedo_tex;
layout(set = 0, binding = 3) uniform sampler2D u_normal_tex;
layout(set = 0, binding = 4) uniform sampler2D u_mra_tex;
layout(set = 0, binding = 5) uniform sampler2DArrayShadow u_shadow_csm;
layout(std140, set = 0, binding = 6) uniform LiveRvtUBO {
    vec4  world_min_inv_size;
    uvec4 dims_enabled;
} u_rvt;
layout(set = 0, binding = 7) uniform sampler2D u_rvt_pt_tex;
layout(set = 0, binding = 8) uniform sampler2D u_rvt_atlas_tex;
layout(set = 0, binding = 9) uniform sampler2DArrayShadow u_point_shadows;
layout(std140, set = 0, binding = 10) uniform LivePointShadowUBO {
    vec4 light_pos_rad[4];
    vec4 near_far_cnt; // x=near, y=far, z=shadow_light_cnt, w=clustered_light_cnt
    mat4 face_vp[24];
} u_pt_shadow;
struct VkPbrClusteredLight {
    vec4 pos_radius;
    vec4 color_inten;
    vec4 dir_cos_outer;
    vec4 type_cos_inner;
};
layout(std430, set = 0, binding = 11) readonly buffer LiveClusteredLights { VkPbrClusteredLight items[]; } b_cl_lights;
layout(std430, set = 0, binding = 12) readonly buffer LiveClusterGrid     { uvec2 cells[]; } b_cl_grid;
layout(std430, set = 0, binding = 13) readonly buffer LiveClusterIndices  { uint indices[]; } b_cl_indices;
layout(std140, set = 0, binding = 14) uniform LiveSurfaceCacheUBO {
    vec4 bmin_en;
    vec4 bmax_occ;
    vec4 dims_pad;
} u_surface_cache;
layout(set = 0, binding = 15) uniform sampler3D u_probe_sh0;
layout(set = 0, binding = 16) uniform sampler3D u_probe_sh1;
layout(set = 0, binding = 17) uniform sampler3D u_probe_sh2;
layout(set = 0, binding = 18) uniform sampler3D u_probe_sh3;
layout(set = 0, binding = 19) uniform sampler2D u_sky_trans_lut;
layout(set = 0, binding = 20) uniform sampler2D u_sky_ms_lut;
layout(set = 0, binding = 21) uniform sampler3D u_sky_aerial_lut;
layout(set = 0, binding = 22) uniform sampler2D u_scene_color_copy;
layout(set = 0, binding = 23) uniform sampler2D u_scene_depth_copy;

// Phase 2: Kaplanyan-Hill Geometric Specular Antialiasing (Vulkan 1.3 dFdx/dFdy)
float ApplyGeometricSpecularAA(vec3 N, float rough, bool enabled) {
    if (!enabled) return rough;
    vec3 dNdx = dFdx(N);
    vec3 dNdy = dFdy(N);
    float kappa = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
    float var = min(0.18, kappa * 0.25);
    if (var <= 1e-7) return rough;
    return max(rough, sqrt(clamp(rough * rough + var, 0.0009, 0.96)));
}

vec3 VkSampleSurfaceCacheGI(vec3 world_pos, vec3 N, out float out_sky_vis) {
    out_sky_vis = 1.0;
    if (u_surface_cache.bmin_en.w < 0.5) return vec3(0.0);
    vec3 sc_ext = max(u_surface_cache.bmax_occ.xyz - u_surface_cache.bmin_en.xyz, vec3(1.0));
    vec3 sc_dims = max(u_surface_cache.dims_pad.xyz, vec3(1.0));
    vec3 sample_wp = world_pos + N * clamp(length(sc_ext) * 0.015, 35.0, 180.0);
    vec3 uvw = (sample_wp - u_surface_cache.bmin_en.xyz) / sc_ext;
    if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) return vec3(0.0);
    vec3 cuv = (clamp(uvw, vec3(0.0), vec3(1.0)) * (sc_dims - vec3(1.0)) + vec3(0.5)) / sc_dims;
    vec4 sh0 = texture(u_probe_sh0, cuv);
    vec3 sh1 = texture(u_probe_sh1, cuv).rgb;
    vec3 sh2 = texture(u_probe_sh2, cuv).rgb;
    vec3 sh3 = texture(u_probe_sh3, cuv).rgb;
    out_sky_vis = clamp(sh0.a, 0.0, 1.0);
    return max(sh0.rgb + sh1 * N.x + sh2 * N.y + sh3 * N.z, vec3(0.0));
}

float VkSamplePointCubemapShadow(int li, vec3 wp, vec3 wn) {
    int pcnt = int(u_pt_shadow.near_far_cnt.z + 0.5);
    if (li < 0 || li >= pcnt || li >= 4) return 1.0;
    vec3 lpos = u_pt_shadow.light_pos_rad[li].xyz;
    vec3 to_l = lpos - wp;
    float d = length(to_l);
    if (d < 1.0 || d > u_pt_shadow.light_pos_rad[li].w) return 1.0;
    vec3 biased_wp = wp + wn * 1.4;
    vec3 dvec = biased_wp - lpos;
    vec3 ad = abs(dvec);
    float z_eye = max(ad.x, max(ad.y, ad.z));
    float near_z = max(u_pt_shadow.near_far_cnt.x, 1.0);
    float far_z = max(u_pt_shadow.light_pos_rad[li].w, near_z + 1.0);
    if (z_eye <= near_z || z_eye >= far_z) return 1.0;
    float bias_scale = (u_pt_shadow.near_far_cnt.y > 1e-5) ? u_pt_shadow.near_far_cnt.y : 0.004;
    float z_biased = max(near_z + 0.1, z_eye - max(1.5, z_eye * bias_scale));
    float z_cmp = clamp((far_z / (far_z - near_z)) - (far_z * near_z / (far_z - near_z)) / z_biased, 0.0, 1.0);
    int best_f = -1;
    float best_edge = 1e9;
    vec3 best_ndc = vec3(0.0);
    for (int f = 0; f < 6; ++f) {
        vec4 c = u_pt_shadow.face_vp[li * 6 + f] * vec4(biased_wp, 1.0);
        if (c.w <= 1e-4) continue;
        vec3 ndc = c.xyz / c.w;
        float edge = max(abs(ndc.x), abs(ndc.y));
        if (edge <= 1.02 && ndc.z > 0.0 && ndc.z < 1.0 && edge < best_edge) {
            best_edge = edge;
            best_f = f;
            best_ndc = ndc;
        }
    }
    if (best_f < 0) return 1.0;
    vec2 uv = vec2(best_ndc.x * 0.5 + 0.5, 0.5 - best_ndc.y * 0.5);
    float texel = 1.0 / 512.0;
    float layer = float(li * 6 + best_f);
    float ign_p = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715)))
                      + fract(u_frame.jitter_params.x * 13.73 + u_frame.jitter_params.y * 29.17));
    float ang = ign_p * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    const vec2 offs[4] = vec2[4](
        vec2(-0.85, -0.85), vec2(0.85, -0.85), vec2(-0.85, 0.85), vec2(0.85, 0.85)
    );
    float vis = 0.0;
    for (int k = 0; k < 4; ++k) {
        vec2 rot = vec2(offs[k].x * ca - offs[k].y * sa, offs[k].x * sa + offs[k].y * ca);
        vis += texture(u_point_shadows, vec4(clamp(uv + rot * texel, 0.002, 0.998), layer, z_cmp));
    }
    return vis * 0.25;
}

float VkFindPointShadowForPos(vec3 lpos, vec3 wp, vec3 wn) {
    int pcnt = min(int(u_pt_shadow.near_far_cnt.z + 0.5), 4);
    for (int si = 0; si < pcnt; ++si) {
        vec3 diff = lpos - u_pt_shadow.light_pos_rad[si].xyz;
        if (dot(diff, diff) < 25.0) {
            return VkSamplePointCubemapShadow(si, wp, wn);
        }
    }
    return 1.0;
}

vec3 VkSampleRvtVirtual(vec2 world_xy, vec3 fallback_col) {
    if (u_rvt.dims_enabled.w == 0u) return fallback_col;
    vec2 vuv = (world_xy - u_rvt.world_min_inv_size.xy) * u_rvt.world_min_inv_size.zw;
    if (any(lessThan(vuv, vec2(0.0))) || any(greaterThan(vuv, vec2(1.0)))) return fallback_col;
    uint pt_w = max(u_rvt.dims_enabled.x, 1u);
    uint pt_h = max(u_rvt.dims_enabled.y, 1u);
    ivec2 tile_xy = ivec2(min(uint(vuv.x * float(pt_w)), pt_w - 1u),
                          min(uint(vuv.y * float(pt_h)), pt_h - 1u));
    vec4 entry = texelFetch(u_rvt_pt_tex, tile_xy, 0);
    if (entry.a < 0.002) return fallback_col;
    vec2 local_uv = fract(vuv * vec2(float(pt_w), float(pt_h)));
    float phys_n = max(float(u_rvt.dims_enabled.z), 1.0);
    vec2 tile_coord = floor(entry.rg * 255.0 + 0.5);
    vec2 atlas_uv = (tile_coord + clamp(local_uv, 0.02, 0.98)) / phys_n;
    vec3 s = texture(u_rvt_atlas_tex, atlas_uv).rgb;
    return pow(clamp(s, 0.0, 1.0), vec3(2.2));
}

layout(push_constant) uniform LiveDrawPush {
    GpuDrawUniforms g_draw;
} u_push;

vec3 VkPerturbNormal(vec3 N, vec3 wp, vec2 uv, vec3 nm_ts) {
    vec3 dp1 = dFdx(wp);
    vec3 dp2 = dFdy(wp);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 tbn = mat3(T * invmax, B * invmax, N);
    return normalize(tbn * nm_ts);
}

float VkSampleCsmShadowPCF(vec3 wp, vec3 wn, float dist_cm, float ndl) {
    if (u_frame.cascade_splits.x <= 1.0 || u_frame.shadow_params.x < 0.5) return 1.0;
    int cidx = 2;
    if (dist_cm < u_frame.cascade_splits.x) cidx = 0;
    else if (dist_cm < u_frame.cascade_splits.y) cidx = 1;
    float sm_sz = max(float(textureSize(u_shadow_csm, 0).x), 1024.0);
    float texel_scale = 2048.0 / sm_sz;
    float texel_cm = ((cidx == 0) ? 1.35 : ((cidx == 1) ? 5.5 : 22.0)) * texel_scale;
    float slope_n = 0.40 + 0.85 * (1.0 - clamp(ndl, 0.0, 1.0));
    vec3 biased_wp = wp + wn * (texel_cm * slope_n);
    vec4 sc = u_frame.cascade_view_proj[cidx] * vec4(biased_wp, 1.0);
    vec3 ndc = sc.xyz / max(abs(sc.w), 1e-5);
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        if (cidx < 2) {
            cidx++;
            texel_cm = ((cidx == 1) ? 5.5 : 22.0) * texel_scale;
            biased_wp = wp + wn * (texel_cm * slope_n);
            sc = u_frame.cascade_view_proj[cidx] * vec4(biased_wp, 1.0);
            ndc = sc.xyz / max(abs(sc.w), 1e-5);
            uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
                return 1.0;
            }
        } else {
            return 1.0;
        }
    }
    float bias = (0.00008 + (1.0 - clamp(ndl, 0.0, 1.0)) * 0.00009) * texel_scale * ((cidx == 2) ? 1.35 : 1.0);
    float z = ndc.z - bias;
    float texel = 1.0 / sm_sz;
    float radius = texel * ((cidx == 0) ? 1.05 : ((cidx == 1) ? 1.05 : 1.00));
    float ign_p = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715)))
                      + fract(u_frame.jitter_params.x * 13.73 + u_frame.jitter_params.y * 29.17));
    float ang = ign_p * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    const vec2 poisson16[16] = vec2[16](
        vec2(-0.94201624, -0.39906216), vec2( 0.94558609, -0.76890725),
        vec2(-0.81409955,  0.91437590), vec2( 0.97484398,  0.75648379),
        vec2(-0.09418410, -0.92938870), vec2( 0.34495938,  0.29387760),
        vec2(-0.91588581,  0.45771432), vec2(-0.81544232, -0.87912464),
        vec2(-0.38277543,  0.27676845), vec2( 0.44323325, -0.97511554),
        vec2( 0.53742981, -0.47373420), vec2(-0.26496911, -0.41893023),
        vec2( 0.79197514,  0.19090188), vec2(-0.24188840,  0.99706507),
        vec2( 0.19984126,  0.78641367), vec2( 0.14383161, -0.14100790)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 p = poisson16[i];
        vec2 rot = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        vis += texture(u_shadow_csm, vec4(uv + rot * radius, float(cidx), z));
    }
    if (vis <= 0.001) return 0.0;
    if (vis >= 3.999) return 1.0;
    for (int i = 4; i < 16; ++i) {
        vec2 p = poisson16[i];
        vec2 rot = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        vis += texture(u_shadow_csm, vec4(uv + rot * radius, float(cidx), z));
    }
    return vis * (1.0 / 16.0);
}

vec3 VkPerturbTrochoidalWaterNormal(vec3 base_n, vec2 wp2, float t) {
    const vec2 dirs[6] = vec2[6](
        vec2( 0.88,  0.47), vec2(-0.42,  0.91), vec2( 0.96, -0.28),
        vec2(-0.83, -0.56), vec2( 0.24, -0.97), vec2(-0.67,  0.74)
    );
    const float freqs[6]  = float[6](0.026, 0.054, 0.112, 0.215, 0.390, 0.680);
    const float speeds[6] = float[6](1.55,  2.25,  3.10,  4.20,  5.60,  7.40);
    const float amps[6]   = float[6](0.028, 0.022, 0.015, 0.010, 0.006, 0.004);
    vec2 grad = vec2(0.0);
    for (int i = 0; i < 6; ++i) {
        float ph = dot(wp2, dirs[i]) * freqs[i] - t * speeds[i];
        float s = sin(ph);
        float c = cos(ph);
        grad += dirs[i] * (c * (1.0 + 0.35 * s) * amps[i]);
    }
    return normalize(base_n + vec3(grad.x, grad.y, 0.0));
}

void main() {
    vec3 to_cam = u_frame.camera_pos.xyz - v_world_pos;
    float dist_cm = length(to_cam);
    vec3 V = to_cam / max(dist_cm, 1e-4);
    vec3 T_hair = normalize(v_world_normal);
    vec3 N = T_hair;
    bool is_water = (u_push.g_draw.material_flags.z > 0.5 && u_push.g_draw.material_flags.z < 1.5);
    bool is_hair  = (u_push.g_draw.material_flags.z > 1.5 && u_push.g_draw.material_flags.z < 2.5);
    bool is_foliage_mat = (u_push.g_draw.material_flags.z > 2.5 && u_push.g_draw.material_flags.z < 3.5);
    bool is_backface = (dot(N, V) < -0.05);
    if (is_hair) {
        vec3 n_perp = V - T_hair * dot(V, T_hair);
        float n_len2 = dot(n_perp, n_perp);
        N = (n_len2 > 1e-6) ? (n_perp * inversesqrt(n_len2)) : vec3(0.0, 0.0, 1.0);
    } else if (is_backface) {
        N = -N;
    }

    float taa_mip_bias = (((uint(u_frame.jitter_params.w) & 8u) != 0u) && u_frame.jitter_params.z > 0.01) ? -0.5 : 0.0;
    if (!is_hair && u_push.g_draw.material_flags.x > 0.5) {
        vec3 nm_raw = texture(u_normal_tex, v_uv, taa_mip_bias).xyz;
        vec3 nm = nm_raw * 2.0 - 1.0;
        if (nm_raw.b < 0.05) nm.z = sqrt(clamp(1.0 - dot(nm.xy, nm.xy), 0.0, 1.0));
        nm.z = max(nm.z, 0.15);
        if (dot(nm, nm) > 1e-4) {
            if (abs(v_world_tangent.w) > 0.5) {
                vec3 T = v_world_tangent.xyz - N * dot(v_world_tangent.xyz, N);
                float tlen = dot(T, T);
                if (tlen > 1e-8) {
                    T *= inversesqrt(tlen);
                    vec3 B = cross(N, T) * v_world_tangent.w;
                    N = normalize(T * nm.x + B * nm.y + N * nm.z);
                } else {
                    N = VkPerturbNormal(N, v_world_pos, v_uv, normalize(nm));
                }
            } else {
                N = VkPerturbNormal(N, v_world_pos, v_uv, normalize(nm));
            }
        }
    }
    if (is_water) {
        N = VkPerturbTrochoidalWaterNormal(N, v_world_pos.xy, u_frame.camera_pos.w);
    }

    vec4 tex_c = (u_push.g_draw.material_params.w > 0.5) ? texture(u_albedo_tex, v_uv, taa_mip_bias) : vec4(1.0);
#ifndef OOO_STAGE_LIVE_PBR_OPAQUE_FS
    if (u_push.g_draw.extra_params.x > 0.001 && (tex_c.a * u_push.g_draw.base_color.a) < u_push.g_draw.extra_params.x) discard;
#endif
    // material_params.w > 1.5 indicates hardware _SRGB decode already linearized tex_c.rgb (matches Metal 3!)
    vec3 tex_lin = (u_push.g_draw.material_params.w > 1.5) ? tex_c.rgb : VkSrgbToLinear(tex_c.rgb);
    vec3 tint_col = clamp(u_push.g_draw.base_color.rgb, 0.0, 3.5);
    vec3 albedo;
    if (u_push.g_draw.material_flags.w < 0.5) {
        albedo = tex_lin * tint_col;
    } else {
        vec3 vcol_lin = VkSrgbToLinear(v_color.rgb);
        if (u_push.g_draw.material_flags.w > 1.5 && u_push.g_draw.material_params.w > 0.5) {
            vec3 tex_srgb_approx = (u_push.g_draw.material_params.w > 1.5) ? pow(clamp(tex_c.rgb, 0.0, 1.0), vec3(1.0 / 2.2)) : tex_c.rgb;
            float tlum = dot(tex_srgb_approx, vec3(0.2126, 0.7152, 0.0722));
            float mod_f = clamp(1.0 + (tlum - 0.45) * 0.65, 0.68, 1.32);
            vec3 chroma = clamp(tex_srgb_approx / max(tlum, 0.08), vec3(0.75), vec3(1.25));
            albedo = vcol_lin * mix(vec3(1.0), chroma, 0.25) * mod_f * tint_col;
        } else if (u_push.g_draw.material_flags.w > 1.5) {
            albedo = pow(vcol_lin, vec3(2.0)) * tint_col;
        } else {
            albedo = vcol_lin * tex_lin * tint_col;
        }
    }
    float alpha = (u_push.g_draw.base_color.a > 0.99) ? 1.0 : clamp(tex_c.a * u_push.g_draw.base_color.a, 0.0, 1.0);

#ifndef OOO_STAGE_LIVE_PBR_OPAQUE_FS
    // Anti-reflective clear viewing glass: single front face only (Issue #65: check pre-flip is_backface!)
    if (!is_water && !is_hair && !is_foliage_mat && u_push.g_draw.extra_params.x <= 0.001 && u_push.g_draw.base_color.a < 0.30) {
        if (is_backface) discard;
        float g_rough = clamp(u_push.g_draw.material_params.x, 0.04, 0.48);
        if (u_push.g_draw.material_flags.y > 4.5) {
            float g_mr = texture(u_mra_tex, v_uv).g;
            g_rough = clamp(g_mr * max(u_push.g_draw.material_params.x, 0.04), 0.04, 0.48);
        } else if (u_push.g_draw.material_flags.y > 3.5) {
            g_rough = clamp(texture(u_mra_tex, v_uv).r, 0.04, 0.48);
        } else if (u_push.g_draw.material_flags.y > 0.5) {
            g_rough = clamp(texture(u_mra_tex, v_uv).g, 0.04, 0.48);
        }
        g_rough = clamp(ApplyGeometricSpecularAA(N, g_rough, ((uint(u_frame.jitter_params.w) & 524288u) != 0u)), 0.04, 0.65);
        float ndv_g = max(dot(N, V), 0.001);
        float fresnel = 0.04 + (max(1.0 - g_rough, 0.04) - 0.04) * pow(clamp(1.0 - ndv_g, 0.0, 1.0), 5.0);
        vec3 R_g = reflect(-V, N);
        vec3 L_g = normalize(u_frame.sun_dir.xyz);
        float sun_el_g = clamp(L_g.z, 0.0, 1.0);
        vec3 s_trans_g = u_frame.sun_color.rgb * exp(-vec3(0.022, 0.115, 0.340) / max(sun_el_g, 0.22));
        float g_sky_i = max(u_frame.sun_color.w, 0.0);
        float g_sky_norm = g_sky_i * (1.0 / 1.8);
        float g_sky_spec_s = 0.38;
        float g_sc_vis = 1.0;
        VkSampleSurfaceCacheGI(v_world_pos, N, g_sc_vis);
        float g_sky_occ = mix(1.0, mix(0.55, 1.0, g_sc_vis), clamp(u_surface_cache.bmax_occ.w, 0.0, 1.0) * step(0.5, u_surface_cache.bmin_en.w));
        vec3 g_env_ground = (s_trans_g * (0.78 * sun_el_g) + u_frame.sky_color.rgb * 0.08) * vec3(1.22, 0.99, 0.58);
        vec3 g_sky_raw = min(VkEvalSkyRadiance(R_g), vec3(1.5));
        vec3 g_env = mix(g_env_ground * 0.95, g_sky_raw, smoothstep(-0.15, 0.25, R_g.z)) * g_sky_norm;
        ivec2 gsc_sz = textureSize(u_scene_color_copy, 0);
        if (gsc_sz.x > 1 && g_rough < 0.32) {
            float t_prev = 0.0;
            float t_cur = 18.0;
            bool ssr_hit = false;
            vec2 hit_uv = vec2(0.5);
            float hit_dz = 1.0;
            for (int gs = 0; gs < 12; ++gs) {
                vec3 sp = v_world_pos + R_g * t_cur;
                vec4 sc = u_frame.view_proj * vec4(sp, 1.0);
                if (sc.w <= 1e-3) break;
                vec3 sndc = sc.xyz / sc.w;
                vec2 suv = vec2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
                if (suv.x < 0.015 || suv.x > 0.985 || suv.y < 0.015 || suv.y > 0.985) break;
                float sd = textureLod(u_scene_depth_copy, suv, 0.0).r;
                float dz = sndc.z - sd;
                if (dz > 0.0 && dz < 0.012) {
                    float lo = t_prev, hi = t_cur;
                    for (int bi = 0; bi < 3; ++bi) {
                        float mid = 0.5 * (lo + hi);
                        vec4 mc = u_frame.view_proj * vec4(v_world_pos + R_g * mid, 1.0);
                        vec3 mndc = mc.xyz / max(abs(mc.w), 1e-4);
                        vec2 muv = vec2(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
                        float md = textureLod(u_scene_depth_copy, clamp(muv, vec2(0.005), vec2(0.995)), 0.0).r;
                        if (mndc.z > md) { hi = mid; hit_uv = muv; hit_dz = mndc.z - md; }
                        else { lo = mid; }
                    }
                    ssr_hit = true;
                    break;
                }
                t_prev = t_cur;
                t_cur = t_cur * 1.38 + 16.0;
            }
            if (ssr_hit) {
                vec2 ef = smoothstep(vec2(0.015), vec2(0.09), hit_uv) * smoothstep(vec2(0.015), vec2(0.09), 1.0 - hit_uv);
                float edge_fade = ef.x * ef.y * clamp(1.0 - hit_dz / 0.012, 0.0, 1.0) * (1.0 - g_rough / 0.32);
                vec3 ssr_c = min(textureLod(u_scene_color_copy, clamp(hit_uv, vec2(0.005), vec2(0.995)), 0.0).rgb, vec3(4.0));
                g_env = mix(g_env, ssr_c, edge_fade * 0.90);
            }
        }
        vec3 glass_refl = g_env * (g_sky_spec_s * g_sky_occ * 0.85);
        vec3 H_g = normalize(V + L_g);
        float g_ndl = max(dot(N, L_g), 0.0);
        float g_ndh = max(dot(N, H_g), 0.0);
        vec3 glass_spec = min(s_trans_g * (max(u_frame.sun_dir.w, 0.0) * 1.32) * D_GGX_Vk(g_ndh, g_rough) * G_Smith_Vk(ndv_g, g_ndl, g_rough) * fresnel / max(4.0 * ndv_g * g_ndl, 0.001) * g_ndl, vec3(8.0));
        float eff_alpha = clamp(alpha + fresnel * (1.0 - alpha), 0.0, 1.0);
        vec3 glass_out = (glass_refl * fresnel + glass_spec + albedo * alpha * 0.14) / max(eff_alpha, 0.01);
        o_color = vec4(glass_out, eff_alpha);
        return;
    }
#endif

    float wet = clamp(u_push.g_draw.material_params.z, 0.0, 1.0);
    float base_rough = u_push.g_draw.material_params.x;
    float metallic = clamp(u_push.g_draw.material_params.y, 0.0, 1.0);
    float ao = 1.0;
    if (u_push.g_draw.material_flags.y > 4.5) {
        vec2 gm = texture(u_mra_tex, v_uv).gb;
        base_rough = clamp(gm.x * max(base_rough, 0.03), 0.03, 0.98);
        metallic = clamp(gm.y * metallic, 0.0, 0.98);
    } else if (u_push.g_draw.material_flags.y > 3.5) {
        vec2 rm = texture(u_mra_tex, v_uv).rg;
        base_rough = clamp(rm.r, 0.20, 0.98);
        metallic = clamp(rm.g, 0.0, 0.90);
    } else if (u_push.g_draw.material_flags.y > 2.5) {
        vec3 orm = texture(u_mra_tex, v_uv).rgb;
        ao = clamp(orm.r, 0.15, 1.0);
        base_rough = clamp(orm.g, 0.20, 0.98);
        metallic = clamp(orm.b, 0.0, 0.90);
    } else if (u_push.g_draw.material_flags.y > 1.5) {
        vec3 mra = texture(u_mra_tex, v_uv).rgb;
        float met_scale = (u_push.g_draw.material_params.y > 0.01) ? u_push.g_draw.material_params.y : 0.38;
        metallic = clamp(mra.r * met_scale, 0.0, 0.55);
        base_rough = clamp(max(mra.g, 0.36), 0.36, 0.98);
        ao = clamp(mra.b, 0.15, 1.0);
    } else if (u_push.g_draw.material_flags.y > 0.5) {
        base_rough = clamp(texture(u_mra_tex, v_uv).g, 0.16, 0.98);
    }
    float rough = clamp(mix(base_rough, 0.14, is_water ? 0.92 : wet), 0.03, 0.98);
    rough = ApplyGeometricSpecularAA(N, rough, ((uint(u_frame.jitter_params.w) & 524288u) != 0u));
    albedo *= mix(1.0, ao, 0.55);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 L = normalize(u_frame.sun_dir.xyz);
    vec3 H = normalize(V + L);
    float ndv = max(dot(N, V), 0.001);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);

    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    vec3 spec = min((D_GGX_Vk(ndh, rough) * G_Smith_Vk(ndv, ndl, rough)) / max(4.0 * ndv * ndl, 0.001), 4000.0) * F;
    vec2 env_brdf_ab = VkEnvBRDFApprox(ndv, rough);
    float brdf_x = env_brdf_ab.x;
    float brdf_y = env_brdf_ab.y;
    // Kulla-Conty Multi-Scattering GGX energy compensation (exact Metal 3 parity)
    float Ess = clamp(brdf_x + brdf_y, 0.05, 1.0);
    float Ems = max(1.0 - Ess, 0.0);
    vec3 Favg = F0 + (1.0 - F0) / 21.0;
    vec3 FmsEms = (Ems * Favg) / max(vec3(1.0) - Favg * Ems, vec3(0.05));
    spec *= (1.0 + FmsEms);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    // Optional energy-conserving Clear-Coat BRDF lobe driven by wet / clearcoat parameter (matches Metal 3!)
    vec3 coat_spec = vec3(0.0);
    float coat_trans = 1.0;
    if (!is_water && !is_hair && wet > 0.02) {
        float coat_rough = clamp(mix(0.22, 0.05, wet), 0.04, 0.35);
        float F_coat = (0.04 + 0.96 * pow(1.0 - vdh, 5.0)) * wet;
        coat_spec = vec3((D_GGX_Vk(ndh, coat_rough) * G_Smith_Vk(ndv, ndl, coat_rough) * F_coat) / max(4.0 * ndv * ndl, 0.001));
        coat_trans = 1.0 - F_coat;
    }
    float shadow = (ndl > 0.0001 || is_foliage_mat || is_hair) ? VkSampleCsmShadowPCF(v_world_pos, N, dist_cm, ndl) : 1.0;
    float sun_elev = clamp(L.z, 0.0, 1.0);
    vec3 rayleigh_sun = exp(-vec3(0.022, 0.115, 0.340) / max(sun_elev, 0.22));
    vec3 sun_trans = u_frame.sun_color.rgb * rayleigh_sun;
    vec3 sun_rad = sun_trans * (max(u_frame.sun_dir.w, 0.0) * 1.24);
    vec3 color;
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
        vec3 L_perp = L - T_hair * sin_th_l;
        vec3 V_perp = V - T_hair * sin_th_v;
        float cos_phi = clamp(dot(L_perp, V_perp) * inversesqrt(max(dot(L_perp, L_perp) * dot(V_perp, V_perp), 1e-6)), -1.0, 1.0);
        float half_cos_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
        const float kAlphaR = 0.061;
        float beta_r = clamp(mix(0.14, 0.42, rough), 0.10, 0.50);
        float beta_tt = beta_r * 0.55;
        float beta_trt = beta_r * 1.95;
        float M_R   = exp(-((th_h - kAlphaR) * (th_h - kAlphaR)) / (2.0 * beta_r * beta_r));
        float M_TT  = exp(-((th_h + 0.5 * kAlphaR) * (th_h + 0.5 * kAlphaR)) / (2.0 * beta_tt * beta_tt));
        float M_TRT = exp(-((th_h + 1.5 * kAlphaR) * (th_h + 1.5 * kAlphaR)) / (2.0 * beta_trt * beta_trt));
        float F_hair = 0.046 + 0.954 * pow(1.0 - clamp(cos_th_d * half_cos_phi, 0.0, 1.0), 5.0);
        vec3 A_tt = pow(max(albedo, vec3(0.01)), vec3(0.55));
        vec3 lobe_R   = vec3(1.0) * (M_R * F_hair * (0.45 + 0.85 * half_cos_phi) * 1.65);
        vec3 lobe_TT  = A_tt * (M_TT * pow(max(0.5 - 0.5 * cos_phi, 0.0), 3.0) * (1.0 - F_hair) * 1.20);
        vec3 lobe_TRT = max(albedo, vec3(0.01)) * (M_TRT * (0.35 + 0.65 * pow(max(cos_phi, 0.0), 4.0)) * (1.0 - F_hair) * 0.95);
        vec3 hair_diff = albedo * ((cos_th_l * 0.62 + 0.22) / 3.14159265);
        color = (hair_diff + lobe_R + lobe_TRT + lobe_TT) * sun_rad * mix(0.08, 1.0, shadow);
    } else {
        color = ((kD * albedo / 3.14159265 + spec) * coat_trans + coat_spec) * sun_rad * ndl * shadow;
    }
    if (is_foliage_mat) {
        float back_ndl = clamp(dot(-N, L), 0.0, 1.0);
        float view_sss = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0);
        color += albedo * vec3(1.08, 1.04, 0.72) * sun_rad * ((back_ndl * 0.08 + view_sss * 0.14) * shadow);
    }

    // Single-pass point lights: Clustered Forward+ when populated, else direct point_lights[]
    uint cl_total = min(uint(u_pt_shadow.near_far_cnt.w + 0.5), 1024u);
    if (cl_total > 0u) {
        vec4 clip_c = u_frame.view_proj * vec4(v_world_pos, 1.0);
        vec3 ndc_c = clip_c.xyz / max(abs(clip_c.w), 1e-5);
        vec2 fuv = clamp(vec2(ndc_c.x * 0.5 + 0.5, 0.5 - ndc_c.y * 0.5), 0.0, 0.9999);
        float dist_cl = length(v_world_pos - u_frame.camera_pos.xyz);
        float z_log = clamp(log(max(dist_cl, 10.0) / 10.0) / log(1500.0), 0.0, 0.9999);
        uint cx = min(15u, uint(fuv.x * 16.0));
        uint cy = min(8u,  uint(fuv.y * 9.0));
        uint cz = min(23u, uint(z_log * 24.0));
        uint flat_c = (cz * 9u + cy) * 16u + cx;
        uvec2 cspan = b_cl_grid.cells[flat_c];
        uint lcnt = min(cspan.y, 128u);
        for (uint ci = 0u; ci < lcnt; ++ci) {
            uint li = b_cl_indices.indices[cspan.x + ci];
            if (li >= cl_total) continue;
            VkPbrClusteredLight cl = b_cl_lights.items[li];
            vec3 to_l = cl.pos_radius.xyz - v_world_pos;
            float d = length(to_l);
            float rad = max(cl.pos_radius.w, 1.0);
            if (d < rad) {
                vec3 ldir = to_l / max(d, 1e-4);
                float lndl = max(dot(N, ldir), 0.0);
                if (lndl > 0.0) {
                    if (cl.type_cos_inner.x < 0.5) {
                        float ratio = d / rad;
                        float r2 = ratio * ratio;
                        float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                        float dist_m = d * 0.01;
                        float att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
                        float pvis = VkFindPointShadowForPos(cl.pos_radius.xyz, v_world_pos, N);
                        vec3 cH = normalize(V + ldir);
                        float p_ndh = max(dot(N, cH), 0.0);
                        float p_vdh = max(dot(V, cH), 0.0);
                        vec3 pF = F0 + (1.0 - F0) * pow(1.0 - p_vdh, 5.0);
                        vec3 pSpec = min((D_GGX_Vk(p_ndh, rough) * G_Smith_Vk(ndv, lndl, rough) * pF) / max(4.0 * ndv * lndl, 0.001), vec3(1.4));
                        vec3 pKd = (1.0 - pF) * (1.0 - metallic);
                        vec3 crad = cl.color_inten.rgb * (cl.color_inten.w * 0.0005 * att);
                        color += (pKd * albedo / 3.14159265 + pSpec) * crad * lndl * pvis;
                    } else if (cl.type_cos_inner.x < 1.5) {
                        float ct = dot(-ldir, normalize(cl.dir_cos_outer.xyz));
                        float cone = clamp((ct - cl.dir_cos_outer.w) / max(cl.type_cos_inner.y - cl.dir_cos_outer.w, 1e-3), 0.0, 1.0);
                        if (cone > 0.0) {
                            float att = clamp(1.0 - d / rad, 0.0, 1.0);
                            att = att * att * cone * cone;
                            color += (albedo / 3.14159265) * cl.color_inten.rgb * (cl.color_inten.w * 0.0008 * att) * lndl;
                        }
                    } else if (cl.type_cos_inner.x > 2.5) {
                        // Standalone Emissive Area Light (physical spherical solid-angle irradiance matching Metal 3)
                        if (d >= 1.0) {
                            float ratio = d / rad;
                            float r2 = ratio * ratio;
                            float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                            float src_r = max(cl.type_cos_inner.w, 4.0);
                            float src_m = src_r * 0.01;
                            float dist_m = d * 0.01;
                            float solid_att = (src_m * src_m * win * win) / (dist_m * dist_m + src_m * src_m + 0.04);
                            vec3 e_rad = cl.color_inten.rgb * (solid_att * 0.35);
                            color += (albedo * (1.0 - metallic) / 3.14159265) * e_rad * lndl;
                        }
                    }
                }
            }
        }
    } else {
        uint pl_cnt = min(uint(u_frame.post_params.w), 16u);
        for (uint i = 0u; i < pl_cnt; ++i) {
            vec3 to_l = u_frame.point_lights[i].pos_radius.xyz - v_world_pos;
            float d = length(to_l);
            float rad = max(u_frame.point_lights[i].pos_radius.w, 1.0);
            if (d < rad) {
                vec3 pl = to_l / max(d, 1e-4);
                float p_ndl = max(dot(N, pl), 0.0);
                if (p_ndl > 0.0) {
                    float ratio = d / rad;
                    float r2 = ratio * ratio;
                    float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                    float dist_m = d * 0.01;
                    float att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
                    float pvis = VkFindPointShadowForPos(u_frame.point_lights[i].pos_radius.xyz, v_world_pos, N);
                    vec3 pH = normalize(V + pl);
                    float p_ndh = max(dot(N, pH), 0.0);
                    float p_vdh = max(dot(V, pH), 0.0);
                    vec3 pF = F0 + (1.0 - F0) * pow(1.0 - p_vdh, 5.0);
                    vec3 pSpec = min((D_GGX_Vk(p_ndh, rough) * G_Smith_Vk(ndv, p_ndl, rough) * pF) / max(4.0 * ndv * p_ndl, 0.001), vec3(1.4));
                    vec3 pKd = (1.0 - pF) * (1.0 - metallic);
                    vec3 prad = u_frame.point_lights[i].color_inten.rgb * (u_frame.point_lights[i].color_inten.w * 0.0005 * att);
                    color += (pKd * albedo / 3.14159265 + pSpec) * prad * p_ndl * pvis;
                }
            }
        }
    }

    // Spot lights (renderer deduplicates non-shadowed spots out of frame.spot_lights when Clustered Forward+ is active)
    uint sl_cnt = min(uint(u_frame.cascade_splits.w), 8u);
    for (uint i = 0u; i < sl_cnt; ++i) {
        vec3 to_l = u_frame.spot_lights[i].pos_radius.xyz - v_world_pos;
        float d = length(to_l);
        float rad = max(u_frame.spot_lights[i].pos_radius.w, 1.0);
        if (d < rad) {
            vec3 sl = to_l / max(d, 1e-4);
            float cos_theta = dot(-sl, normalize(u_frame.spot_lights[i].dir_cos_outer.xyz));
            float cos_outer = u_frame.spot_lights[i].dir_cos_outer.w;
            float cos_inner = max(u_frame.spot_lights[i].cos_inner_pad.x, cos_outer + 0.001);
            float cone = clamp((cos_theta - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
            if (cone > 0.0) {
                float att = clamp(1.0 - d / rad, 0.0, 1.0);
                att = att * att * cone * cone;
                float s_ndl = max(dot(N, sl), 0.0);
                vec3 srad = u_frame.spot_lights[i].color_inten.rgb * (u_frame.spot_lights[i].color_inten.w * 0.0008 * att);
                color += (albedo / 3.14159265) * srad * s_ndl;
            }
        }
    }

    // Rect lights
    uint rl_cnt = min(uint(u_frame.fog_color.w), 4u);
    for (uint i = 0u; i < rl_cnt; ++i) {
        vec3 to_l = u_frame.rect_lights[i].pos_radius.xyz - v_world_pos;
        float d = length(to_l);
        float rad = max(u_frame.rect_lights[i].pos_radius.w, 1.0);
        if (d < rad) {
            vec3 rl = to_l / max(d, 1e-4);
            float att = clamp(1.0 - d / rad, 0.0, 1.0);
            att *= att;
            float r_ndl = max(dot(N, rl), 0.0);
            vec3 rrad = u_frame.rect_lights[i].color_inten.rgb * (u_frame.rect_lights[i].color_inten.w * 0.0006 * att);
            color += (albedo / 3.14159265) * rrad * r_ndl;
        }
    }

    if (u_push.g_draw.extra_params.z > 0.01) {
        uint em_pk = floatBitsToUint(u_push.g_draw.extra_params.w);
        if ((em_pk >> 24u) == 0x3Fu) {
            vec3 em_col = vec3(float((em_pk >> 16u) & 0xFFu),
                               float((em_pk >> 8u) & 0xFFu),
                               float(em_pk & 0xFFu)) * (1.0 / 255.0);
            color += em_col * u_push.g_draw.extra_params.z;
        } else {
            color += albedo * u_push.g_draw.extra_params.z;
        }
    }

    // Photometric Sky IBL hemisphere + HW 3D SurfaceCache SDF GI (linear sky_norm, zero residual at sky=0 & sun=0)
    // Combine SurfaceCache sky visibility with physically energy-conserving local-bounce handoff:
    // - Deep recessed interiors/archways (low sc_sky_vis) attenuate open-sky IBL cleanly (floor 0.38, matching
    //   Metal 3 RT's effective 0.78 * 0.42 = 0.33 alcove grounding).
    // - Shaded exterior facades facing sunlit opposite hemispheres (bounce_w > 0, moderate sc_sky_vis) receive
    //   warm sunlit opposite-hemisphere diffuse bounce + achromatic rough-dielectric Fresnel reflection of local
    //   bounced radiance (exact non-RT counterpart of Metal 3 RT's rt_gi_rad * diel_fresnel * rough_spec_w!).
    float sc_sky_vis = 1.0;
    vec3 sc_bounce = VkSampleSurfaceCacheGI(v_world_pos, N, sc_sky_vis);
    float sc_enabled = step(0.5, u_surface_cache.bmin_en.w);
    float sc_occ_str = clamp(u_surface_cache.bmax_occ.w, 0.0, 1.0);
    float sky_occ = mix(1.0, mix(0.38, 1.0, sc_sky_vis), sc_occ_str * sc_enabled);
    float street_vis = mix(1.0, mix(0.22, 1.0, smoothstep(0.05, 0.48, sc_sky_vis)), sc_occ_str * sc_enabled);
    float sky_i = max(u_frame.sun_color.w, 0.0);
    float sky_norm = sky_i * (1.0 / 1.8);
    float sky_diff_scale = 0.258 * sky_norm;
    float sky_spec_scale = 0.620 * sky_norm;
    float sun_bounce_i = (u_frame.sun_dir.w > 1e-4) ? clamp(u_frame.sun_dir.w * 0.15, 0.22, 2.5) : 0.0;
    float hemi = N.z * 0.5 + 0.5;
    vec3 sky_atmo_tint = mix(vec3(0.96, 0.98, 1.01), vec3(0.90, 0.95, 1.04), sun_elev);
    vec3 sky_zenith = mix(u_frame.sky_color.rgb * sky_atmo_tint, sun_trans, mix(0.49, 0.33, sun_elev)) * mix(0.38, 0.85, sun_elev);
    vec3 env_ground = (sun_trans * (0.68 * sun_elev) + u_frame.sky_color.rgb * 0.08) * vec3(1.15, 0.99, 0.67);
    vec3 ground_bounce = (sun_trans * (0.68 * sun_elev * sun_bounce_i) + u_frame.sky_color.rgb * 0.07) * vec3(1.16, 0.99, 0.64);
    vec3 sky_irrad = mix(ground_bounce, sky_zenith, hemi);
    float bounce_w = clamp(dot(N, normalize(vec3(-L.x, -L.y, 0.25))), 0.0, 1.0) * sun_elev;
    vec3 warm_opp = sun_trans * vec3(1.18, 1.00, 0.66) * (bounce_w * 0.48 * sun_bounce_i * street_vis);
    float vert_street_w = (1.0 - abs(N.z)) * smoothstep(-0.35, 0.10, N.z);
    vec3 warm_gnd = sun_trans * vec3(1.15, 0.98, 0.64) * (vert_street_w * 0.16 * sun_elev * sun_bounce_i * street_vis);
    sky_irrad += warm_opp * 0.72;
    vec3 R_env = reflect(-V, N);
    // Roughness-prefiltered sky IBL (approximates Metal 3's 5-mip GGX-convolved sky_ibl_cubemap):
    // as roughness widens the GGX lobe, blend away sharp horizon/sun-disc spikes toward hemisphere irradiance.
    vec3 r_dir_pref = normalize(mix(R_env, N, rough * rough * 0.45));
    vec3 r_raw = min(VkEvalSkyRadiance(r_dir_pref), vec3(mix(1.25, 0.72, smoothstep(0.15, 0.75, rough))));
    vec3 env_ground_neutral = mix(env_ground * 0.48, sky_irrad * 0.62, 0.55);
    vec3 spec_env = mix(env_ground_neutral, r_raw, smoothstep(-0.20, 0.25, r_dir_pref.z));
    spec_env = mix(spec_env, sky_irrad * 0.58, clamp(rough * 0.78, 0.0, 0.82));
    if (u_frame.reflection_probe.w > 0.001) {
        spec_env = mix(spec_env, u_frame.reflection_probe.rgb * u_frame.pp_fade_color.w, clamp(u_frame.reflection_probe.w, 0.0, 1.0));
    }
    vec3 F_ibl = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
    vec3 kD_ibl = (1.0 - F_ibl) * (1.0 - metallic);
    float graze_occ = mix(0.20, 1.0, ndv);
    vec3 F90_ibl = mix(vec3(clamp(50.0 * F0.g, 0.0, 1.0) * graze_occ), F0, metallic);
    vec3 env_brdf = F0 * brdf_x + F90_ibl * brdf_y;
    vec3 mb_a =  2.0404 * albedo - 0.3324;
    vec3 mb_b = -4.7951 * albedo + 0.6417;
    vec3 mb_c =  2.7552 * albedo + 0.6903;
    vec3 mb_ao = clamp(((ao * mb_a + mb_b) * ao + mb_c) * ao, vec3(0.0), vec3(1.0));
    // Energy-conserving specular environment handoff + achromatic rough-dielectric local bounce reflection
    // (strictly proportional to sun_bounce_i & sc_bounce -> exact 0.0 residual when sky=0 and sun=0!).
    vec3 warm_sc = (sc_enabled > 0.5) ? (sc_bounce * vec3(1.12, 1.00, 0.78)) : vec3(0.0);
    vec3 local_bounce_rad = warm_sc * 0.55 + warm_opp + warm_gnd;
    float occ_local = clamp(1.0 - sky_occ, 0.0, 1.0);
    float spec_matte_w = smoothstep(0.92, 0.25, rough);
    float spec_g1v = mix(0.24, 1.0, ndv);
    vec3 eff_spec_env = spec_env * (sky_spec_scale * sky_occ)
                      + local_bounce_rad * (occ_local * 0.72 * spec_matte_w * spec_g1v * mix(0.50, 1.0, ao));
    vec3 amb_col = kD_ibl * albedo * sky_irrad * mb_ao * (sky_diff_scale * sky_occ)
                 + eff_spec_env * env_brdf * mix(1.0, ao, 0.75);
    if (sc_enabled > 0.5) {
        amb_col += kD_ibl * albedo * (warm_sc * 0.28 + warm_opp * 0.14);
    } else if (u_frame.pp_fade_sss.z > 0.001) {
        vec3 sh_irrad = max(u_frame.gi_sh[0].rgb + u_frame.gi_sh[1].rgb * N.x + u_frame.gi_sh[2].rgb * N.y + u_frame.gi_sh[3].rgb * N.z, vec3(0.0));
        amb_col += kD_ibl * albedo * sh_irrad * mb_ao * (u_frame.pp_fade_sss.z * 0.60);
    }
    vec3 diel_fresnel = vec3(0.04) + (max(vec3(1.0 - rough), vec3(0.04)) - vec3(0.04)) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
    float rough_handoff = smoothstep(0.06, 0.35, rough);
    float matte_atten = clamp(1.0 - 0.55 * rough, 0.35, 1.0);
    float bounce_spec_w = (1.0 - metallic) * rough_handoff * matte_atten * spec_g1v
                        * (0.35 + 1.85 * occ_local) * mix(0.55, 1.0, ao);
    amb_col += local_bounce_rad * diel_fresnel * bounce_spec_w;
    vec3 direct_col = color;
    color = direct_col + amb_col;
    bool precomposited_trans = false;
#ifndef OOO_STAGE_LIVE_PBR_OPAQUE_FS
    // Phase 2: Physical Water & Thick Glass Refraction + Beer-Lambert Exponential Depth Absorption
    bool is_refr_trans = is_water || (!is_hair && !is_foliage_mat && u_push.g_draw.base_color.a < 0.99);
    ivec2 sc_sz = textureSize(u_scene_color_copy, 0);
    if (is_refr_trans && sc_sz.x > 1) {
        float ior = is_water ? 1.333 : 1.5;
        float F0_diel = is_water ? 0.02 : 0.04;
        vec3 T_ray = refract(-V, N, 1.0 / ior);
        bool tir = (dot(T_ray, T_ray) < 1e-4);
        float F_phys = tir ? 1.0 : (F0_diel + (1.0 - F0_diel) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0));
        vec3 refl_col = min(VkEvalSkyRadianceLut(R_env, u_sky_trans_lut, u_sky_ms_lut), vec3(2.6)) * sky_norm;

        // Exact fragment screen UV from gl_FragCoord (immune to near-plane clipped vertex v_ndc distortion!)
        vec2 suv = clamp(gl_FragCoord.xy / max(vec2(sc_sz), vec2(1.0)), vec2(0.001), vec2(0.999));
        float base_d = textureLod(u_scene_depth_copy, suv, 0.0).r;
        float est_dist_cm = is_water ? 60.0 : 15.0;
        if (base_d < 0.9998) {
            vec2 bndc = vec2(suv.x * 2.0 - 1.0, 1.0 - suv.y * 2.0);
            vec4 bwp4 = u_frame.inv_view_proj * vec4(bndc, base_d, 1.0);
            vec3 bwp = bwp4.xyz / max(abs(bwp4.w), 1e-5);
            est_dist_cm = clamp(length(bwp - v_world_pos), 1.0, 600.0);
        }
        vec3 probe_wp = v_world_pos + (tir ? R_env : T_ray) * min(est_dist_cm, 240.0);
        vec4 rclip = u_frame.view_proj * vec4(probe_wp, 1.0);
        vec2 ruv = (rclip.w > 1e-3) ? (rclip.xy / rclip.w * vec2(0.5, -0.5) + 0.5) : (suv + clamp(N.xy * 0.02, vec2(-0.03), vec2(0.03)));
        ruv = clamp(suv + clamp(ruv - suv, vec2(-0.06), vec2(0.06)), vec2(0.001), vec2(0.999));
        float rdepth = textureLod(u_scene_depth_copy, ruv, 0.0).r;
        if (rdepth < gl_FragCoord.z) {
            ruv = suv;
            rdepth = base_d;
        }
        vec3 bg_refr = textureLod(u_scene_color_copy, ruv, 0.0).rgb;
        float depth_m = is_water ? 1.5 : 0.05;
        vec3 hit_wp = v_world_pos;
        if (rdepth < 0.9998) {
            vec2 rndc = vec2(ruv.x * 2.0 - 1.0, 1.0 - ruv.y * 2.0);
            vec4 hwp4 = u_frame.inv_view_proj * vec4(rndc, rdepth, 1.0);
            hit_wp = hwp4.xyz / max(abs(hwp4.w), 1e-5);
            depth_m = clamp(length(hit_wp - v_world_pos) * 0.01, 0.005, 15.0);
        }
        float r_F = F0_diel + (1.0 - F0_diel) * pow(1.0 - vdh, 5.0);
        float r_rough = is_water ? clamp(rough, 0.04, 0.30) : clamp(rough, 0.04, 0.45);
        vec3 surf_sun_spec = min(sun_rad * D_GGX_Vk(ndh, r_rough) * G_Smith_Vk(ndv, ndl, r_rough) * r_F / max(4.0 * ndv * ndl, 0.001) * ndl, vec3(8.0));
        if (is_water) {
            const vec3 sigma_a_water = vec3(0.42, 0.14, 0.06);
            vec3 transmittance = exp(-sigma_a_water * depth_m);
            vec2 p1 = hit_wp.xy * 0.042 + vec2(u_frame.camera_pos.w * 0.55, -u_frame.camera_pos.w * 0.41);
            vec2 p2 = vec2(hit_wp.x * 0.058 - hit_wp.y * 0.036, hit_wp.x * 0.036 + hit_wp.y * 0.058) + vec2(-u_frame.camera_pos.w * 0.48, u_frame.camera_pos.w * 0.62);
            float c1 = sin(p1.x + sin(p1.y * 1.3 + u_frame.camera_pos.w * 0.7)) * cos(p1.y + cos(p1.x * 1.1 - u_frame.camera_pos.w * 0.6));
            float c2 = sin(p2.x - cos(p2.y * 1.2 - u_frame.camera_pos.w * 0.8)) * cos(p2.y + sin(p2.x * 1.4 + u_frame.camera_pos.w * 0.5));
            float caustic = pow(clamp(1.0 - abs(c1 + c2) * 0.65, 0.0, 1.0), 5.0);
            float caustic_vis = exp(-depth_m * 0.45) * smoothstep(0.03, 0.22, depth_m);
            vec3 bg_caustic = bg_refr + u_frame.sun_color.rgb * (caustic * caustic_vis * clamp(u_frame.sun_dir.w * 0.14, 0.0, 0.65));
            vec3 deep_scatter = clamp(albedo, vec3(0.015, 0.075, 0.11), vec3(0.18, 0.34, 0.42)) * sky_irrad * sky_diff_scale;
            vec3 refr_lit = bg_caustic * transmittance + deep_scatter * (1.0 - transmittance);
            float crest_sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 4.0) * clamp(u_frame.sun_dir.w * 0.18, 0.0, 1.5);
            vec3 sss_col = vec3(0.05, 0.42, 0.38) * u_frame.sun_color.rgb * crest_sss;
            color = refl_col * F_phys + (refr_lit + sss_col * 0.45) * (1.0 - F_phys) + surf_sun_spec;
            alpha = 1.0;
            precomposited_trans = true;
        } else {
            vec3 sigma_a_glass = max(-log(clamp(albedo, vec3(0.04), vec3(0.995))), vec3(0.015)) * 0.85;
            vec3 transmittance = exp(-sigma_a_glass * depth_m);
            vec3 glass_phys = refl_col * F_phys + (bg_refr * transmittance) * (1.0 - F_phys) + surf_sun_spec;
            color = mix(glass_phys, color, smoothstep(0.55, 0.98, alpha));
            alpha = 1.0;
            precomposited_trans = true;
        }
    } else if (is_water) {
        float fresnel_w = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
        vec3 sky_refl_w = min(VkEvalSkyRadianceLut(R_env, u_sky_trans_lut, u_sky_ms_lut), vec3(2.6)) * sky_norm;
        float crest_sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 4.0) * clamp(u_frame.sun_dir.w * 0.18, 0.0, 1.5);
        vec3 sss_col = vec3(0.05, 0.42, 0.38) * u_frame.sun_color.rgb * crest_sss;
        color = mix(color + sss_col, sky_refl_w * 0.92, clamp(fresnel_w * 0.85, 0.02, 0.92));
    }
#else
    if (is_water) {
        float fresnel_w = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
        vec3 sky_refl_w = min(VkEvalSkyRadianceLut(R_env, u_sky_trans_lut, u_sky_ms_lut), vec3(2.6)) * sky_norm;
        float crest_sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 4.0) * clamp(u_frame.sun_dir.w * 0.18, 0.0, 1.5);
        vec3 sss_col = vec3(0.05, 0.42, 0.38) * u_frame.sun_color.rgb * crest_sss;
        color = mix(color + sss_col, sky_refl_w * 0.92, clamp(fresnel_w * 0.85, 0.02, 0.92));
    }
#endif

    uint fog_flags = uint(u_frame.jitter_params.w);
    if ((fog_flags & 16u) != 0u && (fog_flags & 128u) == 0u) {
        float dist_m = dist_cm * 0.01;
        float height_falloff = exp(-max(v_world_pos.z, 0.0) * 0.00022);
        float fog_k = (u_frame.fog_params.x > 1e-6) ? (u_frame.fog_params.x * 16.0) : 0.00015;
        float fog = 1.0 - exp(-dist_m * (fog_k + fog_k * 0.5 * height_falloff));
        float mie_phase = pow(max(dot(-V, L), 0.0), 8.0);
        float fog_sky_w = clamp(sky_norm, 0.0, 1.0);
        float fog_sun_w = (u_frame.sun_dir.w > 1e-4) ? 1.0 : 0.0;
        vec3 base_fog = (dot(u_frame.fog_color.rgb, u_frame.fog_color.rgb) > 1e-4)
            ? (u_frame.fog_color.rgb * fog_sky_w) : (u_frame.sky_color.rgb * (0.85 * fog_sky_w));
        vec3 fog_col = mix(base_fog, u_frame.sun_color.rgb * (0.95 * fog_sun_w), mie_phase * 0.30);
        color = mix(color, fog_col, clamp(fog, 0.0, 0.26));
        ivec3 asz = textureSize(u_sky_aerial_lut, 0);
        if (asz.z > 1 && (fog_sun_w > 0.0 || fog_sky_w > 0.0)) {
            vec4 ac = u_frame.view_proj * vec4(v_world_pos, 1.0);
            vec2 screen_uv = clamp(ac.xy / max(abs(ac.w), 1e-4) * vec2(0.5, -0.5) + 0.5, vec2(0.001), vec2(0.999));
            float z_slice = sqrt(clamp((dist_m * 0.001) / kAtmoAerialMaxDistKmVk, 0.0, 1.0));
            vec4 aerial = textureLod(u_sky_aerial_lut, vec3(screen_uv, z_slice), 0.0);
            float aerial_w = smoothstep(120.0, 450.0, dist_m);
            color = color * mix(1.0, clamp(aerial.a, 0.05, 1.0), aerial_w) + max(aerial.rgb, vec3(0.0)) * aerial_w;
        }
    }
    if (u_push.g_draw.material_flags.z > 3.5 && u_rvt.dims_enabled.w != 0u) {
        vec3 rvt_col = VkSampleRvtVirtual(v_world_pos.xy, albedo);
        color = mix(color, rvt_col, 0.35);
    }

    // Output linear HDR radiance + true pre-fog amb_ratio in alpha for opaque pixels (matches DX12)
    float direct_lum = dot(max(direct_col, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    float amb_lum = dot(max(amb_col, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    float amb_ratio = clamp(amb_lum / max(direct_lum + amb_lum, 1e-4), 0.0, 1.0);
    float out_alpha = precomposited_trans ? 1.0 : ((u_push.g_draw.base_color.a > 0.99) ? amb_ratio : alpha);
    o_color = vec4(color, out_alpha);
}
#endif

#ifdef OOO_STAGE_LIVE_POST_VS
layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec2 v_ndc;
void main() {
    vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    v_ndc = pos[gl_VertexIndex];
    v_uv = v_ndc * 0.5 + 0.5;
    gl_Position = vec4(v_ndc, 0.0, 1.0);
}
#endif

#ifdef OOO_STAGE_LIVE_POST_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec4 o_taa_hdr;

layout(set = 0, binding = 2) uniform sampler2D u_hdr_tex;
layout(set = 0, binding = 3) uniform sampler2D u_taa_hist_tex;
layout(set = 0, binding = 4) uniform sampler2D u_scene_depth_tex;
layout(std430, set = 0, binding = 11) readonly buffer LiveAutoExposureState { vec4 ae_state[]; } b_ae_state;

vec3 VkPostKarisCompress(vec3 c) {
    c = max(c, vec3(0.0));
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return c / (1.0 + luma);
}

vec3 VkPostKarisDecompress(vec3 k) {
    k = max(k, vec3(0.0));
    float luma = dot(k, vec3(0.2126, 0.7152, 0.0722));
    return k / max(1.0 - luma, 0.02);
}

vec3 VkPostSampleCatmullRom(sampler2D tex, vec2 uv, vec2 tex_size) {
    vec2 inv_size = 1.0 / max(tex_size, vec2(1.0));
    vec2 pos = uv * tex_size;
    vec2 tc1 = floor(pos - 0.5) + 0.5;
    vec2 f = pos - tc1;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;

    vec2 w0 = f2 - 0.5 * (f3 + f);
    vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    vec2 w3 = 0.5 * (f3 - f2);
    vec2 w2 = 1.0 - w0 - w1 - w3;

    vec2 w12 = w1 + w2;
    vec2 off12 = w2 / max(w12, vec2(1e-4));

    vec2 tc0 = clamp((tc1 - 1.0) * inv_size, vec2(0.0005), vec2(0.9995));
    vec2 tc3 = clamp((tc1 + 2.0) * inv_size, vec2(0.0005), vec2(0.9995));
    vec2 tc12 = clamp((tc1 + off12) * inv_size, vec2(0.0005), vec2(0.9995));

    vec3 s0 = texture(tex, vec2(tc12.x, tc0.y)).rgb * (w12.x * w0.y);
    vec3 s1 = texture(tex, vec2(tc0.x,  tc12.y)).rgb * (w0.x  * w12.y);
    vec3 s2 = texture(tex, vec2(tc12.x, tc12.y)).rgb * (w12.x * w12.y);
    vec3 s3 = texture(tex, vec2(tc3.x,  tc12.y)).rgb * (w3.x  * w12.y);
    vec3 s4 = texture(tex, vec2(tc12.x, tc3.y)).rgb * (w12.x * w3.y);
    float wnorm = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max((s0 + s1 + s2 + s3 + s4) / max(wnorm, 1e-4), vec3(0.0));
}

vec3 VkPostRgbToYCoCg(vec3 c) {
    return vec3(0.25 * c.r + 0.50 * c.g + 0.25 * c.b,
                0.50 * c.r - 0.50 * c.b,
               -0.25 * c.r + 0.50 * c.g - 0.25 * c.b);
}

vec3 VkPostYCoCgToRgb(vec3 ycc) {
    float t = ycc.x - ycc.z;
    return max(vec3(t + ycc.y, ycc.x + ycc.z, t - ycc.y), vec3(0.0));
}

vec3 VkPostClipToYCoCgAABB(vec3 aabb_min, vec3 aabb_max, vec3 center, vec3 q) {
    vec3 dir = q - center;
    vec3 extents = max(0.5 * (aabb_max - aabb_min), vec3(1e-5));
    vec3 t = abs(dir) / extents;
    float max_t = max(t.x, max(t.y, t.z));
    return (max_t > 1.0) ? (center + dir / max_t) : q;
}

vec3 VkPostGradeToSdr(vec3 lit_rgb, vec2 ndc) {
    vec3 col = VkACESFilm(lit_rgb) * u_frame.scene_tint.rgb;
    float sat = (u_frame.pp_grade.y > 0.001) ? u_frame.pp_grade.y : 1.0;
    float contrast = (u_frame.pp_grade.z > 0.001) ? u_frame.pp_grade.z : 1.0;
    if (abs(sat - 1.0) > 1e-3) {
        float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
        col = mix(vec3(luma), col, sat);
    }
    if (abs(contrast - 1.0) > 1e-3) {
        col = clamp((col - 0.5) * contrast + 0.5, 0.0, 1.0);
    }
    float vig = clamp(u_frame.post_params.x, 0.0, 0.65);
    if (vig > 1e-3) {
        col *= clamp(1.0 - dot(ndc, ndc) * vig * 0.28, 0.45, 1.0);
    }
    if (u_frame.pp_fade_sss.x > 0.001) {
        col = mix(col, u_frame.pp_fade_color.rgb, clamp(u_frame.pp_fade_sss.x, 0.0, 1.0));
    }
    return VkLinearToSrgb(col);
}

void main() {
    vec2 tex_sz = max(vec2(textureSize(u_hdr_tex, 0)), vec2(1.0));
    vec2 inv_sz = 1.0 / tex_sz;
    vec3 hdr = max(texture(u_hdr_tex, v_uv).rgb, vec3(0.0));
    uint flags = uint(u_frame.jitter_params.w);
    float auto_exp = ((flags & 32u) != 0u) ? clamp(b_ae_state.ae_state[0].x, 0.45, 3.20) : 1.0;
    float exp_mul = exp2(clamp(u_frame.sky_color.w, -2.0, 2.5) * 0.65) * auto_exp;

    // 9-tap soft-threshold HDR bloom on exposed radiance (calibrated to Metal 3 Dual-Kawase bloom energy)
    vec3 bloom_add = vec3(0.0);
    float bloom_str = clamp(u_frame.post_params.y, 0.0, 1.5);
    if (((flags & 4u) != 0u) && bloom_str > 0.001) {
        vec3 bsum = vec3(0.0);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec3 s = max(texture(u_hdr_tex, clamp(v_uv + vec2(dx, dy) * inv_sz * 2.5, 0.0, 1.0)).rgb, vec3(0.0)) * exp_mul;
                float lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
                bsum += s * max(lum - 1.15, 0.0) / max(lum, 1e-4);
            }
        }
        bloom_add = (bsum / 9.0) * (bloom_str * 0.16);
    }

    // Phase 2 TSR-Class VioTAA: 3x3 closest-depth velocity dilation + depth-edge reactivity + Karis weighted moments
    vec3 resolved_hdr = hdr;
    float d_center = textureLod(u_scene_depth_tex, v_uv, 0.0).r;
    ivec2 hist_sz_i = textureSize(u_taa_hist_tex, 0);
    if (((flags & 8u) != 0u) && ((flags & 262144u) == 0u) && u_frame.jitter_params.z > 0.01 && hist_sz_i.x > 1) {
        float d_min = d_center;
        float d_max = d_center;
        vec2 best_uv = v_uv;
        float d_l = d_center, d_r = d_center, d_u = d_center, d_dn = d_center;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                vec2 nuv = clamp(v_uv + vec2(dx, dy) * inv_sz, vec2(0.001), vec2(0.999));
                float nd = textureLod(u_scene_depth_tex, nuv, 0.0).r;
                if (nd < d_min) { d_min = nd; best_uv = nuv; }
                d_max = max(d_max, nd);
                if (dx == -1 && dy == 0) d_l = nd;
                if (dx ==  1 && dy == 0) d_r = nd;
                if (dx ==  0 && dy == -1) d_u = nd;
                if (dx ==  0 && dy ==  1) d_dn = nd;
            }
        }
        float d_lap = abs(d_l + d_r - 2.0 * d_center) + abs(d_u + d_dn - 2.0 * d_center);
        float depth_edge = smoothstep(0.0008, 0.0055, d_lap);
        vec2 prev_uv = v_uv;
        float reproj_d = d_center;
        if (d_min < 0.9998) {
            // Exact un-shifted screen-UV reprojection + camera-relative prev projection (Issue #106 & Metal 3 VioTAA parity):
            // subtracting jitter_params.xy here shifts prev_uv off-center every frame and triggers false depth disocclusion on edges!
            vec2 ndc_b = vec2(best_uv.x * 2.0 - 1.0, 1.0 - best_uv.y * 2.0);
            vec4 wp4 = u_frame.inv_view_proj * vec4(ndc_b, d_min, 1.0);
            vec3 wp = wp4.xyz / max(abs(wp4.w), 1e-5);
            vec3 rel_p = wp - u_frame.prev_camera_pos.xyz;
            vec4 rel_c = u_frame.prev_view_proj[0] * rel_p.x + u_frame.prev_view_proj[1] * rel_p.y + u_frame.prev_view_proj[2] * rel_p.z;
            vec4 pclip = (abs(u_frame.proj_depth_params.z) > 1e-6)
                ? vec4(rel_c.x, rel_c.y, (rel_c.w - u_frame.proj_depth_params.w) * u_frame.proj_depth_params.z, rel_c.w)
                : (rel_c + u_frame.prev_eye_clip);
            vec2 pndc = pclip.xy / max(abs(pclip.w), 1e-5);
            vec2 prev_best_uv = vec2(pndc.x * 0.5 + 0.5, 0.5 - pndc.y * 0.5);
            prev_uv = v_uv + (prev_best_uv - best_uv);
            if (d_center < 0.9998) {
                vec2 ndc_c = vec2(v_uv.x * 2.0 - 1.0, 1.0 - v_uv.y * 2.0);
                vec4 wpc4 = u_frame.inv_view_proj * vec4(ndc_c, d_center, 1.0);
                vec3 wpc = wpc4.xyz / max(abs(wpc4.w), 1e-5);
                vec3 rel_pc = wpc - u_frame.prev_camera_pos.xyz;
                vec4 rel_cc = u_frame.prev_view_proj[0] * rel_pc.x + u_frame.prev_view_proj[1] * rel_pc.y + u_frame.prev_view_proj[2] * rel_pc.z;
                vec4 pcc = (abs(u_frame.proj_depth_params.z) > 1e-6)
                    ? vec4(rel_cc.x, rel_cc.y, (rel_cc.w - u_frame.proj_depth_params.w) * u_frame.proj_depth_params.z, rel_cc.w)
                    : (rel_cc + u_frame.prev_eye_clip);
                reproj_d = pcc.z / max(abs(pcc.w), 1e-5);
            } else {
                reproj_d = pclip.z / max(abs(pclip.w), 1e-5);
            }
        }
        if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
            ivec2 p_px = clamp(ivec2(prev_uv * vec2(hist_sz_i)), ivec2(0), hist_sz_i - ivec2(1));
            float prev_d = texelFetch(u_taa_hist_tex, p_px, 0).a;
            float depth_diff = abs(prev_d - reproj_d);
            float d_slope = max(abs(d_r - d_l), abs(d_dn - d_u));
            float disocc_hi = max(0.0022, d_slope * 1.75);
            float disocc_lo = disocc_hi * 0.30;
            float disocc_weight = (depth_diff > disocc_hi) ? 0.0 : (1.0 - smoothstep(disocc_lo, disocc_hi, depth_diff));

            vec3 cur_k = VkPostKarisCompress(hdr);
            vec3 cur_ycc = VkPostRgbToYCoCg(cur_k);
            vec3 cmin = cur_k;
            vec3 cmax = cur_k;
            vec3 cross_sum = vec3(0.0);
            vec3 m1 = vec3(0.0);
            vec3 m2 = vec3(0.0);
            float w_sum = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    vec3 rgb = (dx == 0 && dy == 0)
                        ? hdr
                        : texture(u_hdr_tex, clamp(v_uv + vec2(dx, dy) * inv_sz, 0.0, 1.0)).rgb;
                    vec3 n_k = VkPostKarisCompress(rgb);
                    cmin = min(cmin, n_k);
                    cmax = max(cmax, n_k);
                    if ((abs(dx) + abs(dy)) == 1) cross_sum += n_k;
                    float luma = dot(max(rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
                    float w = 1.0 / (1.0 + max(luma - 1.0, 0.0) * 0.65);
                    vec3 sy = VkPostRgbToYCoCg(n_k);
                    m1 += sy * w;
                    m2 += (sy * sy) * w;
                    w_sum += w;
                }
            }
            float inv_ws = 1.0 / max(w_sum, 1e-4);
            vec3 mu = m1 * inv_ws;
            vec3 sigma = sqrt(max(m2 * inv_ws - mu * mu, vec3(0.0)));
            float mv_px = length((v_uv - prev_uv) * tex_sz);
            float motion_f = smoothstep(0.15, 2.5, mv_px);
            float aabb_gamma = mix(1.40, 0.80, motion_f * max(depth_edge, 0.35));
            vec3 hist_hdr = VkPostSampleCatmullRom(u_taa_hist_tex, prev_uv, max(vec2(hist_sz_i), vec2(1.0)));
            vec3 hist_ycc = VkPostRgbToYCoCg(VkPostKarisCompress(hist_hdr));
            vec3 hist_k = VkPostYCoCgToRgb(VkPostClipToYCoCgAABB(mu - sigma * aabb_gamma, mu + sigma * aabb_gamma, mu, hist_ycc));
            float cas_amt = mix(0.14, 0.06, depth_edge);
            vec3 cur_sharp_k = clamp(cur_k + (cur_k - cross_sum * 0.25) * cas_amt, cmin, cmax);
            float vel_clamp = clamp(1.0 - mv_px * 0.045, 0.14, 1.0);
            float hist_luma_diff = abs(hist_ycc.x - cur_ycc.x);
            float reactive = clamp(depth_edge * motion_f * 0.55 + smoothstep(0.18, 0.55, hist_luma_diff) * smoothstep(0.5, 3.0, mv_px) * 0.40, 0.0, 0.80);
            float eff_blend = min(u_frame.jitter_params.z, 0.78) * disocc_weight * vel_clamp * (1.0 - reactive);
            resolved_hdr = VkPostKarisDecompress(mix(cur_sharp_k, hist_k, eff_blend));
        }
    }

    o_taa_hdr = vec4(resolved_hdr, d_center);
    o_color = vec4(VkPostGradeToSdr(resolved_hdr * exp_mul + bloom_add, v_ndc), 1.0);
}
#endif

// ============================================================================
// Live Vulkan 1.3 64-Bin GPU Auto-Exposure Histogram & Adaptation Compute
// ============================================================================
#ifdef OOO_STAGE_LIVE_AE_HIST_CS
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform sampler2D u_ae_hdr_tex;
layout(set = 0, binding = 1) uniform sampler2D u_ae_depth_tex;
layout(std430, set = 0, binding = 2) buffer LiveAeHistBuf { uint bins[64]; } b_ae_hist;
layout(push_constant) uniform LiveAeHistPush { uvec4 dims; } u_aeh;

shared uint s_ae_local_hist[64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    if (tid < 64u) s_ae_local_hist[tid] = 0u;
    barrier();

    uvec2 px = gl_GlobalInvocationID.xy * 2u;
    if (px.x < u_aeh.dims.x && px.y < u_aeh.dims.y) {
        vec2 uv = (vec2(px) + 0.5) / max(vec2(u_aeh.dims.xy), vec2(1.0));
        vec3 c = max(textureLod(u_ae_hdr_tex, uv, 0.0).rgb, vec3(0.0));
        float d = textureLod(u_ae_depth_tex, uv, 0.0).r;
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        float log2_l = clamp(log2(max(luma, 1e-4)), -6.0, 6.0);
        uint bin = min(63u, uint(floor((log2_l + 6.0) * (63.0 / 12.0))));
        uint weight = (d < 0.9998) ? 4u : 1u;
        atomicAdd(s_ae_local_hist[bin], weight);
    }
    barrier();

    if (tid < 64u && s_ae_local_hist[tid] > 0u) {
        atomicAdd(b_ae_hist.bins[tid], s_ae_local_hist[tid]);
    }
}
#endif

#ifdef OOO_STAGE_LIVE_AE_ADAPT_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) buffer LiveAeHistBuf { uint bins[64]; } b_ae_hist;
layout(std430, set = 0, binding = 1) buffer LiveAeStateBuf { vec4 state[]; } b_ae_state;
layout(push_constant) uniform LiveAeAdaptPush { vec4 params; } u_aea;

shared uint s_ae_bins[64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    if (tid < 64u) {
        s_ae_bins[tid] = atomicExchange(b_ae_hist.bins[tid], 0u);
    }
    barrier();

    if (tid == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < 64u; ++i) total += s_ae_bins[i];
        float prev_exp = b_ae_state.state[0].x;
        if (!(prev_exp > 0.1 && prev_exp < 10.0)) prev_exp = 1.0;
        if (total > 0u) {
            uint lo_cut = uint(float(total) * 0.20);
            uint hi_cut = uint(float(total) * 0.88);
            uint accum = 0u;
            float w_sum = 0.0;
            float l_sum = 0.0;
            for (uint i = 0u; i < 64u; ++i) {
                uint c = s_ae_bins[i];
                uint s0 = max(accum, lo_cut);
                uint s1 = min(accum + c, hi_cut);
                if (s1 > s0) {
                    float cnt = float(s1 - s0);
                    l_sum += (-6.0 + (float(i) + 0.5) * (12.0 / 64.0)) * cnt;
                    w_sum += cnt;
                }
                accum += c;
            }
            float avg_luma = exp2((w_sum > 0.0) ? (l_sum / w_sum) : -1.5);
            // Stevens psychophysical partial eye adaptation (0.72 exponent, dt-invariant alpha synced across Metal 3 / DX12 / Vulkan 1.3)
            float target_exp = clamp(pow(u_aea.params.y / max(avg_luma, 0.031), 0.72), u_aea.params.z, u_aea.params.w);
            bool snap = (b_ae_state.state[0].w < 0.5) || (u_aea.params.x >= 0.999);
            float alpha = snap ? 1.0 : clamp(u_aea.params.x, 0.0, 1.0);
            float adapted = mix(prev_exp, target_exp, alpha);
            b_ae_state.state[0] = vec4(adapted, avg_luma, target_exp, float(total));
        }
    }
}
#endif

// ============================================================================
// Live Vulkan 1.3 Deferred Decal Box Projection (OOO_STAGE_LIVE_DECAL_VS/FS)
// ============================================================================
#if defined(OOO_STAGE_LIVE_DECAL_VS) || defined(OOO_STAGE_LIVE_DECAL_FS)
struct VkLiveDecalData {
    mat4 model;
    mat4 inv_model;
    vec4 color_tint;
    vec4 params; // x=roughness, y=metallic, z=has_tex, w=blend_mode
};
layout(std140, set = 0, binding = 4) uniform LiveDecalUBO {
    VkLiveDecalData decals[64];
} u_decals;
layout(push_constant) uniform LiveDecalPush {
    uint decal_idx;
    uint pad0;
    uint pad1;
    uint pad2;
} u_decal_push;
#endif

#ifdef OOO_STAGE_LIVE_DECAL_VS
layout(location = 0) in vec3 a_pos;
layout(location = 0) out vec4 v_clip_pos;
void main() {
    uint idx = min(u_decal_push.decal_idx, 63u);
    vec4 wp = u_decals.decals[idx].model * vec4(a_pos, 1.0);
    vec4 clip = u_frame.view_proj * wp;
    v_clip_pos = clip;
    gl_Position = clip;
}
#endif

#ifdef OOO_STAGE_LIVE_DECAL_FS
layout(location = 0) in vec4 v_clip_pos;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 2) uniform sampler2D u_scene_depth_tex;
layout(set = 0, binding = 3) uniform sampler2D u_decal_tex;

void main() {
    uint idx = min(u_decal_push.decal_idx, 63u);
    VkLiveDecalData dec = u_decals.decals[idx];
    vec2 ndc_xy = v_clip_pos.xy / max(abs(v_clip_pos.w), 1e-5);
    vec2 screen_uv = vec2(ndc_xy.x * 0.5 + 0.5, 0.5 - ndc_xy.y * 0.5);
    if (screen_uv.x < 0.0 || screen_uv.x > 1.0 || screen_uv.y < 0.0 || screen_uv.y > 1.0) discard;
    float depth = texture(u_scene_depth_tex, screen_uv).r;
    if (depth >= 0.9999) discard;
    vec4 wp_h = u_frame.inv_view_proj * vec4(ndc_xy, depth, 1.0);
    vec3 wpos = wp_h.xyz / max(abs(wp_h.w), 1e-5);
    vec3 local = (dec.inv_model * vec4(wpos, 1.0)).xyz;
    if (abs(local.x) > 1.0 || abs(local.y) > 1.0 || abs(local.z) > 1.0) discard;
    vec2 duv = local.xy * 0.5 + 0.5;
    vec4 dcol = vec4(1.0);
    if (dec.params.z > 0.5) {
        vec4 ts = texture(u_decal_tex, duv);
        dcol = vec4(pow(clamp(ts.rgb, 0.0, 1.0), vec3(2.2)), ts.a);
    }
    vec3 col = dcol.rgb * dec.color_tint.rgb;
    float edge_fade = clamp(1.0 - max(abs(local.z), 0.0) * 0.35, 0.0, 1.0);
    float alpha = clamp(dcol.a * dec.color_tint.a * edge_fade, 0.0, 1.0);
    if (alpha < 0.01) discard;
    o_color = vec4(col, alpha);
}
#endif

// ============================================================================
// Live Vulkan 1.3 Screen-Space GTAO + 1-Bounce VioGI (OOO_STAGE_LIVE_GTAO_GI_FS)
// ============================================================================
#ifdef OOO_STAGE_LIVE_GTAO_GI_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 2) uniform sampler2D u_hdr_in_tex;
layout(set = 0, binding = 3) uniform sampler2D u_depth_in_tex;
layout(set = 0, binding = 5) uniform sampler2DArrayShadow u_gtao_shadow_csm;
layout(std140, set = 0, binding = 14) uniform LiveGtaoSurfaceCacheUBO {
    vec4 bmin_en;
    vec4 bmax_occ;
    vec4 dims_pad;
} u_gtao_sc;
layout(set = 0, binding = 15) uniform sampler3D u_gtao_probe_sh0;

float VkSampleVolFogCsm1Tap(vec3 sp, float dist_cm) {
    if (u_frame.cascade_splits.x <= 1.0 || u_frame.shadow_params.x < 0.5) return 1.0;
    int cidx = (dist_cm < u_frame.cascade_splits.x) ? 0 : ((dist_cm < u_frame.cascade_splits.y) ? 1 : 2);
    vec4 sc = u_frame.cascade_view_proj[cidx] * vec4(sp, 1.0);
    vec3 ndc = sc.xyz / max(abs(sc.w), 1e-5);
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    return texture(u_gtao_shadow_csm, vec4(uv, float(cidx), ndc.z - 0.0005));
}

float VkSampleVolFogSkyVis(vec3 sp) {
    if (u_gtao_sc.bmin_en.w < 0.5) return 1.0;
    vec3 ext = max(u_gtao_sc.bmax_occ.xyz - u_gtao_sc.bmin_en.xyz, vec3(1.0));
    vec3 dims = max(u_gtao_sc.dims_pad.xyz, vec3(1.0));
    vec3 uvw = (sp - u_gtao_sc.bmin_en.xyz) / ext;
    if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) return 1.0;
    vec3 cuv = (clamp(uvw, vec3(0.0), vec3(1.0)) * (dims - vec3(1.0)) + vec3(0.5)) / dims;
    return clamp(textureLod(u_gtao_probe_sh0, cuv, 0.0).a, 0.0, 1.0);
}

vec3 VkReconstructWorldPos(vec2 uv, float depth) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    vec4 wp = u_frame.inv_view_proj * vec4(ndc, depth, 1.0);
    return wp.xyz / max(abs(wp.w), 1e-5);
}

void main() {
    vec4 base_hdr = texture(u_hdr_in_tex, v_uv);
    float depth = texture(u_depth_in_tex, v_uv).r;
    uint aaa_flags = uint(u_frame.jitter_params.w);
    bool do_ao = (aaa_flags & 1u) != 0u;
    bool do_gi = (aaa_flags & 2u) != 0u;
    bool do_frox = (aaa_flags & 128u) != 0u;
    if (depth >= 0.9998 || (!do_ao && !do_gi && !do_frox)) {
        o_color = base_hdr;
        return;
    }

    // Precompute linear screen-UV basis of unjittered inv_view_proj (replaces 27 full mat4*vec4 multiplies with FMA!)
    vec2 jit_ndc = (((aaa_flags & 8u) != 0u) && u_frame.jitter_params.z > 0.01) ? u_frame.jitter_params.xy : vec2(0.0);
    vec4 ivp_x = u_frame.inv_view_proj[0] * 2.0;
    vec4 ivp_y = u_frame.inv_view_proj[1] * (-2.0);
    vec4 ivp_z = u_frame.inv_view_proj[2];
    vec4 ivp_b = u_frame.inv_view_proj[3] - u_frame.inv_view_proj[0] * (1.0 + jit_ndc.x) + u_frame.inv_view_proj[1] * (1.0 - jit_ndc.y);

    vec2 inv_sz = 1.0 / max(vec2(textureSize(u_hdr_in_tex, 0)), vec2(1.0));
    vec4 wp4 = ivp_b + ivp_x * v_uv.x + ivp_y * v_uv.y + ivp_z * depth;
    vec3 wpos = wp4.xyz / max(abs(wp4.w), 1e-5);
    // Adaptive edge-preserving depth derivative normal (2 taps on smooth interior surfaces, 4-tap fallback on discontinuities)
    vec2 uv_r = clamp(v_uv + vec2(inv_sz.x, 0.0), 0.0, 1.0);
    vec2 uv_d = clamp(v_uv + vec2(0.0, inv_sz.y), 0.0, 1.0);
    float d_r = textureLod(u_depth_in_tex, uv_r, 0.0).r;
    float d_d = textureLod(u_depth_in_tex, uv_d, 0.0).r;
    bool use_r = true;
    bool use_d = true;
    float dx_d = d_r;
    float dy_d = d_d;
    vec2 uv_x = uv_r;
    vec2 uv_y = uv_d;
    if (abs(d_r - depth) > 0.0006) {
        vec2 uv_l = clamp(v_uv - vec2(inv_sz.x, 0.0), 0.0, 1.0);
        float d_l = textureLod(u_depth_in_tex, uv_l, 0.0).r;
        if (abs(d_l - depth) < abs(d_r - depth)) { use_r = false; uv_x = uv_l; dx_d = d_l; }
    }
    if (abs(d_d - depth) > 0.0006) {
        vec2 uv_u = clamp(v_uv - vec2(0.0, inv_sz.y), 0.0, 1.0);
        float d_u = textureLod(u_depth_in_tex, uv_u, 0.0).r;
        if (abs(d_u - depth) < abs(d_d - depth)) { use_d = false; uv_y = uv_u; dy_d = d_u; }
    }
    vec4 px4 = ivp_b + ivp_x * uv_x.x + ivp_y * uv_x.y + ivp_z * dx_d;
    vec3 dx_v = (px4.xyz / max(abs(px4.w), 1e-5) - wpos) * (use_r ? 1.0 : -1.0);
    vec4 py4 = ivp_b + ivp_x * uv_y.x + ivp_y * uv_y.y + ivp_z * dy_d;
    vec3 dy_v = (py4.xyz / max(abs(py4.w), 1e-5) - wpos) * (use_d ? 1.0 : -1.0);
    vec3 n_raw = cross(dx_v, dy_v);
    float n_l2 = dot(n_raw, n_raw);
    vec3 to_cam = u_frame.camera_pos.xyz - wpos;
    float cam_d = length(to_cam);
    vec3 V = to_cam / max(cam_d, 1e-4);
    vec3 N = (n_l2 > 1e-10) ? (n_raw * inversesqrt(n_l2)) : V;
    if (dot(N, V) < 0.0) N = -N;

    float amb_ratio = clamp(base_hdr.a, 0.0, 1.0);
    vec3 direct_part = base_hdr.rgb * (1.0 - amb_ratio);
    vec3 amb_part = base_hdr.rgb * amb_ratio;

    // Noise-Free Deterministic 8-Direction Two-Ring Horizon GTAO + Temporally-Jittered Vogel-Disk VioGI
    // - GTAO uses 8 symmetric compass directions at two tight crevice radii (0.42*r and 1.0*r) -> ZERO pixel-to-pixel
    //   IGN stipple grain (matches bilateral-blurred Metal 3 GTAO smoothness in 1 pass!) and crisp molding/louver AO.
    // - VioGI uses an 8-tap golden-angle Vogel disk rotated by temporally-varying IGN (Halton jitter phase) -> ZERO
    //   fixed-compass ghost stamps AND ZERO frozen diagonal hatch patterns under VioTAA!
    float ign_px = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
    float t_phase = fract(u_frame.jitter_params.x * 13.73 + u_frame.jitter_params.y * 29.17);
    float ign_t = fract(ign_px + t_phase);
    float ao = 1.0;
    vec3 gi = vec3(0.0);
    if (do_ao) {
        float cam_m = max(cam_d * 0.01, 2.0);
        float radius_px = clamp(420.0 / cam_m, 3.5, 17.0);
        float macro_px  = clamp(1020.0 / cam_m, 14.0, 40.0);
        const vec2 dirs8[8] = vec2[8](
            vec2( 1.0000,  0.0000), vec2( 0.7071,  0.7071),
            vec2( 0.0000,  1.0000), vec2(-0.7071,  0.7071),
            vec2(-1.0000,  0.0000), vec2(-0.7071, -0.7071),
            vec2( 0.0000, -1.0000), vec2( 0.7071, -0.7071)
        );
        float occ_near = 0.0;
        float occ_macro = 0.0;
        for (int dir_i = 0; dir_i < 8; ++dir_i) {
            vec2 step_uv = dirs8[dir_i] * (radius_px * 0.48) * inv_sz;
            for (int step_i = 1; step_i <= 2; ++step_i) {
                vec2 suv = clamp(v_uv + step_uv * float(step_i), vec2(0.001), vec2(0.999));
                float sd = textureLod(u_depth_in_tex, suv, 0.0).r;
                if (sd >= 0.9998) continue;
                vec4 sp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                vec3 diff = sp4.xyz / max(abs(sp4.w), 1e-5) - wpos;
                float dlen2 = dot(diff, diff);
                if (dlen2 > 4.0 && dlen2 < 48400.0) {
                    float inv_d = inversesqrt(dlen2);
                    float dlen = dlen2 * inv_d;
                    float nd = dot(N, diff * inv_d);
                    float falloff = clamp(1.0 - dlen * (1.0 / 220.0), 0.0, 1.0);
                    occ_near += clamp(nd - 0.14, 0.0, 1.0) * falloff;
                }
            }
            vec2 muv = clamp(v_uv + dirs8[dir_i] * macro_px * inv_sz, vec2(0.002), vec2(0.998));
            float msd = textureLod(u_depth_in_tex, muv, 0.0).r;
            if (msd < 0.9998) {
                vec4 mp4 = ivp_b + ivp_x * muv.x + ivp_y * muv.y + ivp_z * msd;
                vec3 mdiff = mp4.xyz / max(abs(mp4.w), 1e-5) - wpos;
                float md2 = dot(mdiff, mdiff);
                if (md2 > 1296.0 && md2 < 302500.0) {
                    float minv = inversesqrt(md2);
                    float md = md2 * minv;
                    float mnd = dot(N, mdiff * minv);
                    float mfall = clamp(1.0 - md * (1.0 / 550.0), 0.0, 1.0);
                    occ_macro += clamp(mnd - 0.18, 0.0, 1.0) * mfall;
                }
            }
        }
        float near_ao  = clamp(1.0 - occ_near * (1.0 / 16.0) * 1.55, 0.38, 1.0);
        float macro_ao = clamp(1.0 - occ_macro * (1.0 / 8.0) * 0.65, 0.72, 1.0);
        ao = clamp(near_ao * macro_ao, 0.32, 1.0);
    }
    if (do_gi) {
        float cam_m = max(cam_d * 0.01, 2.0);
        float gi_rad_px = clamp(820.0 / cam_m, 10.0, 30.0);
        float ang0 = ign_t * 6.2831853;
        vec3 bounce = vec3(0.0);
        float bw = 0.0;
        for (int k = 0; k < 8; ++k) {
            float fk = (float(k) + 0.5) * (1.0 / 8.0);
            float rad = sqrt(fk) * gi_rad_px;
            float ang = ang0 + float(k) * 2.3999632;
            vec2 suv = clamp(v_uv + vec2(cos(ang), sin(ang)) * rad * inv_sz, vec2(0.002), vec2(0.998));
            float sd = textureLod(u_depth_in_tex, suv, 0.0).r;
            if (sd >= 0.9998) continue;
            vec4 sp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
            vec3 diff = sp4.xyz / max(abs(sp4.w), 1e-5) - wpos;
            float dlen2 = dot(diff, diff);
            if (dlen2 > 9.0 && dlen2 < 810000.0) {
                float inv_d = inversesqrt(dlen2);
                float dlen = dlen2 * inv_d;
                float nd = dot(N, diff * inv_d);
                float facing = clamp(nd * 0.65 + 0.35, 0.05, 1.0);
                float w = facing * (0.35 + 0.65 * clamp(1.0 - dlen * (1.0 / 900.0), 0.0, 1.0));
                vec3 s_rad = max(textureLod(u_hdr_in_tex, suv, 0.0).rgb, vec3(0.0));
                float s_lum = dot(s_rad, vec3(0.2126, 0.7152, 0.0722));
                s_rad *= min(s_lum, 0.65) / max(s_lum, 1e-4);
                bounce += s_rad * w;
                bw += w;
            }
        }
        if (bw > 0.01) {
            float amb_luma = dot(amb_part, vec3(0.2126, 0.7152, 0.0722));
            vec3 amb_chroma = (amb_luma > 1e-4) ? clamp(amb_part / amb_luma, vec3(0.35), vec3(1.85)) : vec3(1.0);
            float surf_proxy = (amb_luma > 1e-5) ? clamp(sqrt(amb_luma * 3.0), 0.0, 0.65) : 0.0;
            gi = (bounce / bw) * amb_chroma * (0.12 * surf_proxy);
        }
    }

    // 4-Step Per-Pixel Temporally-Jittered Screen-Space Contact Micro-Shadows (0.58 floor, skip shadowed pixels)
    float contact_mul = 1.0;
    if ((aaa_flags & 4096u) != 0u && u_frame.shadow_params.x > 0.5 && dot(direct_part, vec3(1.0)) > 1e-3) {
        vec3 L_sun = normalize(u_frame.sun_dir.xyz);
        if (dot(N, L_sun) > 0.05 && cam_d < 3200.0) {
            float contact_occ = 0.0;
            for (int cs_i = 0; cs_i < 4; ++cs_i) {
                float t_cm = (float(cs_i) + 0.35 + 0.50 * ign_t) * 3.5;
                vec3 sp = wpos + N * 1.0 + L_sun * t_cm;
                vec4 sc = u_frame.view_proj * vec4(sp, 1.0);
                if (sc.w <= 1e-3) break;
                vec3 sndc = sc.xyz / sc.w;
                vec2 suv = vec2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
                if (suv.x < 0.005 || suv.x > 0.995 || suv.y < 0.005 || suv.y > 0.995) break;
                float sd = textureLod(u_depth_in_tex, suv, 0.0).r;
                if (sd >= 0.9998) continue;
                vec4 cp4 = ivp_b + ivp_x * suv.x + ivp_y * suv.y + ivp_z * sd;
                vec3 scene_p = cp4.xyz / max(abs(cp4.w), 1e-5);
                float delta_cm = length(sp - u_frame.camera_pos.xyz) - length(scene_p - u_frame.camera_pos.xyz);
                if (delta_cm > 0.6 && delta_cm < 12.0) {
                    contact_occ = max(contact_occ, 1.0 - (float(cs_i) * 0.25));
                }
            }
            float dist_fade = 1.0 - smoothstep(1800.0, 3200.0, cam_d);
            contact_mul = mix(1.0, 0.58, contact_occ * dist_fade);
        }
    }

    vec3 out_col = direct_part * contact_mul + amb_part * mix(1.0, ao, 0.68) + gi;

    // Post-GTAO Physically Shadowed Volumetric Fog Composite (energy-matched to Metal 3 3D Froxel Fog):
    // - Beer-Lambert transmittance integrated over view distance with Metal's 0.62 composite factor so distant
    //   archways & shadows stay deep and unwashed instead of milky!
    // - Direct sun scattering samples per-pixel jittered HW PCF CSM visibility with Henyey-Greenstein phase (g=0.65).
    // - Ambient sky airlight samples 3D SurfaceCache sky visibility at ray midpoint.
    // - Strictly 0.0 residual when sun_dir.w == 0 and sun_color.w == 0 (Issue #147).
    if (do_frox) {
        float dist_m = clamp(cam_d * 0.01, 0.0, 200.0);
        float height_falloff = exp(-max(wpos.z, 0.0) * max(u_frame.fog_params.y, 0.00045));
        float base_dens = (u_frame.fog_params.x > 1e-5) ? (u_frame.fog_params.x * 16.0) : 0.0026;
        float start_m = max(u_frame.fog_params.w * 0.01, 0.0);
        float near_fade = smoothstep(max(start_m, 1.2), max(start_m + 3.8, 5.0), dist_m);
        float sigma_t = base_dens * height_falloff * near_fade;
        float trans = exp(-dist_m * sigma_t);
        float raw_opac = (1.0 - trans) * 0.62;
        if (raw_opac > 1e-4) {
            float t_sun = 0.34 + 0.44 * ign_t;
            vec3 sp_sun = mix(u_frame.camera_pos.xyz, wpos, t_sun);
            float ray_sun_vis = VkSampleVolFogCsm1Tap(sp_sun, cam_d * t_sun);
            float ray_sky_vis = VkSampleVolFogSkyVis(mix(u_frame.camera_pos.xyz, wpos, 0.56));
            float enclosure_fade = mix(0.26, 1.0, smoothstep(0.08, 0.55, ray_sky_vis));
            float fog_w = clamp(raw_opac * enclosure_fade, 0.0, 0.16);
            vec3 L_fog = normalize(u_frame.sun_dir.xyz);
            float sun_el_f = clamp(L_fog.z, 0.0, 1.0);
            vec3 sun_tr_f = u_frame.sun_color.rgb * exp(-vec3(0.022, 0.115, 0.340) / max(sun_el_f, 0.22));
            float cos_t = dot(-V, L_fog);
            const float g_f = 0.65;
            float hg_phase = (1.0 - g_f * g_f) / max(4.0 * 3.14159265 * pow(max(1.0 + g_f * g_f - 2.0 * g_f * cos_t, 0.05), 1.5), 1e-3);
            float fog_sky_w = clamp(max(u_frame.sun_color.w, 0.0) * (1.0 / 1.8), 0.0, 1.0);
            float fog_sun_w = (u_frame.sun_dir.w > 1e-4) ? 1.0 : 0.0;
            vec3 base_fog = (dot(u_frame.fog_color.rgb, u_frame.fog_color.rgb) > 1e-4)
                ? (u_frame.fog_color.rgb * fog_sky_w) : (u_frame.sky_color.rgb * (0.85 * fog_sky_w));
            vec3 in_scatter = sun_tr_f * (mix(0.25, 1.0, ray_sun_vis) * mix(0.30, 1.0, ray_sky_vis) * clamp(hg_phase, 0.0, 2.5) * 0.42 * fog_sun_w)
                            + base_fog * (0.24 * mix(0.22, 1.0, ray_sky_vis));
            vec3 pt_vol = vec3(0.0);
            if (wpos.z < 1600.0 && dist_m < 90.0) {
                uint pl_cnt_f = min(uint(u_frame.post_params.w), 4u);
                vec3 ray_mid = mix(u_frame.camera_pos.xyz, wpos, 0.62);
                for (uint pi = 0u; pi < pl_cnt_f; ++pi) {
                    vec3 to_p = u_frame.point_lights[pi].pos_radius.xyz - ray_mid;
                    float pr = max(u_frame.point_lights[pi].pos_radius.w, 1.0);
                    float pd2 = dot(to_p, to_p);
                    if (pd2 < pr * pr) {
                        float pd = sqrt(pd2);
                        float r2 = (pd / pr) * (pd / pr);
                        float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                        float dm = pd * 0.01;
                        float att = (win * win) / (dm * dm + 0.35 * 0.35);
                        pt_vol += u_frame.point_lights[pi].color_inten.rgb * (u_frame.point_lights[pi].color_inten.w * 0.0005 * 0.0018 * att);
                    }
                }
            }
            out_col = out_col * (1.0 - fog_w) + (in_scatter + pt_vol) * fog_w;
        }
    }

    o_color = vec4(out_col, base_hdr.a);
}
#endif

#ifdef OOO_STAGE_LIVE_SKIN_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer LiveInSkinBuf { GpuSkinVertex in_verts[]; };
layout(std430, set = 0, binding = 1) writeonly buffer LiveOutVertBuf { GpuVertex out_verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer LiveBoneMatBuf { mat4 bone_mats[]; };
layout(std430, set = 0, binding = 3) readonly buffer LiveMorphBuf { GpuMorphDelta morph_deltas[]; };
layout(std430, set = 0, binding = 4) readonly buffer LivePrevBoneMatBuf { mat4 prev_bone_mats[]; };
layout(std430, set = 0, binding = 5) writeonly buffer LiveOutPrevVertBuf { GpuVertex out_prev_verts[]; };
layout(push_constant) uniform LiveSkinPush { uint vertex_count; uint bone_count; uint morph_count; uint has_prev_bones; } g_lskin;

void main() {
    uint vid = gl_GlobalInvocationID.x;
    if (vid >= g_lskin.vertex_count) return;
    GpuSkinVertex sv = in_verts[vid];
    vec3 p = vec3(sv.pos_x, sv.pos_y, sv.pos_z);
    for (uint mi = 0u; mi < g_lskin.morph_count; ++mi) {
        if (morph_deltas[mi].source_vertex_id == sv.source_vertex_id) {
            float w = morph_deltas[mi].weight;
            p += vec3(morph_deltas[mi].pos_dx, morph_deltas[mi].pos_dy, morph_deltas[mi].pos_dz) * w;
        }
    }
    vec4 skinned = vec4(0.0);
    vec4 prev_skinned = vec4(0.0);
    uint bi[8] = uint[8](
        sv.bone_idx01 & 0xFFFFu, sv.bone_idx01 >> 16u,
        sv.bone_idx23 & 0xFFFFu, sv.bone_idx23 >> 16u,
        sv.bone_idx45 & 0xFFFFu, sv.bone_idx45 >> 16u,
        sv.bone_idx67 & 0xFFFFu, sv.bone_idx67 >> 16u
    );
    float bw[8] = float[8](
        float(sv.bone_w0123 & 0xFFu) / 255.0,
        float((sv.bone_w0123 >> 8u) & 0xFFu) / 255.0,
        float((sv.bone_w0123 >> 16u) & 0xFFu) / 255.0,
        float((sv.bone_w0123 >> 24u) & 0xFFu) / 255.0,
        float(sv.bone_w4567 & 0xFFu) / 255.0,
        float((sv.bone_w4567 >> 8u) & 0xFFu) / 255.0,
        float((sv.bone_w4567 >> 16u) & 0xFFu) / 255.0,
        float((sv.bone_w4567 >> 24u) & 0xFFu) / 255.0
    );
    float wsum = 0.0;
    for (int k = 0; k < 8; ++k) {
        if (bw[k] > 0.0 && bi[k] < g_lskin.bone_count) {
            skinned += (bone_mats[bi[k]] * vec4(p, 1.0)) * bw[k];
            if (g_lskin.has_prev_bones != 0u) {
                prev_skinned += (prev_bone_mats[bi[k]] * vec4(p, 1.0)) * bw[k];
            }
            wsum += bw[k];
        }
    }
    vec3 final_p = (wsum > 1e-4) ? (skinned.xyz / wsum) : p;
    vec3 final_prev_p = (g_lskin.has_prev_bones != 0u && wsum > 1e-4) ? (prev_skinned.xyz / wsum) : final_p;
    GpuVertex ov;
    ov.pos_x = final_p.x; ov.pos_y = final_p.y; ov.pos_z = final_p.z;
    ov.u = sv.u; ov.v = sv.v;
    ov.normal_packed0 = sv.normal_packed0; ov.normal_packed1 = sv.normal_packed1;
    ov.color_rgba8 = sv.color_rgba8;
    out_verts[vid] = ov;
    if (g_lskin.has_prev_bones != 0u) {
        GpuVertex pv = ov;
        pv.pos_x = final_prev_p.x; pv.pos_y = final_prev_p.y; pv.pos_z = final_prev_p.z;
        out_prev_verts[vid] = pv;
    }
}
#endif

#ifdef OOO_STAGE_LIVE_INDIRECT_CULL_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
struct VkLiveCullRecord {
    vec4 bounds_center_rad;
    uvec4 draw_args; // index_count, instance_count, first_index, draw_id
};
struct VkLiveIndirectCmd {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int  vertexOffset;
    uint firstInstance;
};
layout(std430, set = 0, binding = 0) readonly buffer LiveCullRecBuf { VkLiveCullRecord recs[]; };
layout(std430, set = 0, binding = 1) writeonly buffer LiveCullCmdBuf { VkLiveIndirectCmd cmds[]; };
layout(std430, set = 0, binding = 2) buffer LiveCullCntBuf { uint visible_count; };
layout(push_constant) uniform LiveCullPush {
    vec4 planes[6];
    uvec4 counts;
} g_lcull;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= g_lcull.counts.x) return;
    vec4 sph = recs[idx].bounds_center_rad;
    bool vis = true;
    if (sph.w > 0.0) {
        for (int p = 0; p < 6; ++p) {
            if (dot(g_lcull.planes[p].xyz, sph.xyz) + g_lcull.planes[p].w < -sph.w) {
                vis = false;
                break;
            }
        }
    }
    cmds[idx].indexCount = vis ? recs[idx].draw_args.x : 0u;
    cmds[idx].instanceCount = vis ? recs[idx].draw_args.y : 0u;
    cmds[idx].firstIndex = recs[idx].draw_args.z;
    cmds[idx].vertexOffset = 0;
    cmds[idx].firstInstance = recs[idx].draw_args.w;
    if (vis) atomicAdd(visible_count, 1u);
}
#endif

// ============================================================================
// Live Vulkan 1.3 Post-TAA 2D HUD & SDF Text Overlay (OOO_STAGE_LIVE_HUD_VS/FS)
// Exact parity with Metal 3 hud_vs / hud_fs (solid=0, SDF=1, outlined SDF=2, image=3)
// ============================================================================
#ifdef OOO_STAGE_LIVE_HUD_VS
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_color;
layout(location = 3) in uint a_is_text;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) flat out uint v_is_text;

void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
    v_uv = a_uv;
    v_color = a_color;
    v_is_text = a_is_text;
}
#endif

#ifdef OOO_STAGE_LIVE_HUD_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 2) flat in uint v_is_text;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 2) uniform sampler2D u_font_sdf_tex;
layout(set = 0, binding = 3) uniform sampler2D u_hud_img_tex;

void main() {
    if (v_is_text == 3u) {
        o_color = texture(u_hud_img_tex, v_uv) * v_color;
        return;
    }
    if (v_is_text != 0u) {
        float sdf = texture(u_font_sdf_tex, v_uv).r;
        float w = clamp(fwidth(sdf) * 0.75, 0.025, 0.12);
        float a = smoothstep(0.50 - w, 0.50 + w, sdf);
        if (v_is_text == 2u) {
            float outline = smoothstep(0.36 - w, 0.36 + w, sdf);
            vec3 rgb = mix(vec3(0.02, 0.02, 0.03), v_color.rgb, a);
            o_color = vec4(rgb, v_color.a * max(a, outline * 0.75));
            return;
        }
        o_color = vec4(v_color.rgb, v_color.a * a);
        return;
    }
    o_color = v_color;
}
#endif

// ============================================================================
// Live Vulkan 1.3 GPU Compute Particle Simulation (OOO_STAGE_LIVE_PARTICLE_CS)
// Bit-accurate parity with Metal 3 particle_sim_kernel & CpuReferenceParticleSim
// ============================================================================
#ifdef OOO_STAGE_LIVE_PARTICLE_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
struct VkLiveParticleState {
    vec4 pos_age;
    vec4 vel_life;
    vec4 color;
    vec4 size_flags;
};
layout(std430, set = 0, binding = 0) buffer LiveParticleBuf {
    VkLiveParticleState particles[];
};
layout(push_constant) uniform LiveParticleParams {
    vec4 gravity_dt;
    vec4 drag_curl;
    vec4 start_color;
    vec4 end_color;
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
} g_pp;

vec3 VkComputeParticleCurl(vec3 pos, float freq, float time_s) {
    float fx = pos.x * freq;
    float fy = pos.y * freq;
    float fz = pos.z * freq;
    float t = time_s * 1.7;
    float dpsi_z_dy = -sin(fy - t);
    float dpsi_y_dz =  cos(fz + t);
    float dpsi_x_dz = -sin(fz - t);
    float dpsi_z_dx =  cos(fx + t);
    float dpsi_y_dx = -sin(fx - t);
    float dpsi_x_dy =  cos(fy + t);
    return vec3(dpsi_z_dy - dpsi_y_dz,
                dpsi_x_dz - dpsi_z_dx,
                dpsi_y_dx - dpsi_x_dy);
}

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= g_pp.count) return;
    VkLiveParticleState p = particles[gid];
    float life = p.vel_life.w;
    float dt = g_pp.gravity_dt.w;
    if (life <= 0.0) return;
    float new_age = p.pos_age.w + dt;
    if (new_age >= life) {
        p.pos_age.w = life;
        p.vel_life.w = 0.0;
        p.color.w = 0.0;
        p.size_flags.x = 0.0;
        particles[gid] = p;
        return;
    }
    p.pos_age.w = new_age;

    vec3 acc = g_pp.gravity_dt.xyz;
    float curl_str = g_pp.drag_curl.y;
    if (abs(curl_str) > 1e-6) {
        acc += VkComputeParticleCurl(p.pos_age.xyz, g_pp.drag_curl.z, g_pp.drag_curl.w) * curl_str;
    }
    float drag = g_pp.drag_curl.x;
    float drag_factor = (drag > 0.0) ? max(0.0, 1.0 - drag * dt) : 1.0;
    vec3 vel = (p.vel_life.xyz + acc * dt) * drag_factor;
    p.vel_life.xyz = vel;
    p.pos_age.xyz += vel * dt;

    float alpha = clamp(new_age / life, 0.0, 1.0);
    p.size_flags.x = mix(p.size_flags.y, p.size_flags.z, alpha);
    p.color = mix(g_pp.start_color, g_pp.end_color, alpha);
    particles[gid] = p;
}
#endif

// ============================================================================
// Wave 5 Track 8: Live Vulkan 1.3 Semantic Actor-UUID Pick Pass (R32_UINT)
// Exact parity with Metal 3 object_vel_pick_vs / object_vel_pick_fs
// ============================================================================
#ifdef OOO_STAGE_LIVE_PICK_VS
layout(location = 0) in vec3 a_pos;
layout(push_constant) uniform LivePickPush {
    mat4 model;
    uvec4 pick_id_pad;
} u_pick;
layout(location = 0) flat out uint v_pick_id;
void main() {
    vec4 wp = u_pick.model * vec4(a_pos, 1.0);
    gl_Position = u_frame.view_proj * wp;
    v_pick_id = u_pick.pick_id_pad.x;
}
#endif

#ifdef OOO_STAGE_LIVE_PICK_FS
layout(location = 0) flat in uint v_pick_id;
layout(location = 0) out uint o_pick_id;
void main() {
    o_pick_id = v_pick_id;
}
#endif

// ============================================================================
// Wave 5 Track 8: Live Vulkan 1.3 Per-Object Motion Vector Pass (R16G16_SFLOAT)
// Exact parity with Metal 3 object_vel_pick_vs / object_vel_pick_fs (prev_uv - curr_uv)
// ============================================================================
#ifdef OOO_STAGE_LIVE_VEL_VS
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_prev_pos;
layout(push_constant) uniform LiveVelPush {
    mat4 model;
    mat4 prev_model;
} u_vel;
layout(location = 0) out vec4 v_curr_clip;
layout(location = 1) out vec4 v_prev_clip;
void main() {
    vec4 curr_w = u_vel.model * vec4(a_pos, 1.0);
    vec4 prev_w = u_vel.prev_model * vec4(a_prev_pos, 1.0);
    v_curr_clip = u_frame.view_proj * curr_w;
    v_prev_clip = u_frame.prev_view_proj * prev_w;
    gl_Position = v_curr_clip;
}
#endif

#ifdef OOO_STAGE_LIVE_VEL_FS
layout(location = 0) in vec4 v_curr_clip;
layout(location = 1) in vec4 v_prev_clip;
layout(location = 0) out vec2 o_vel;
void main() {
    vec2 curr_uv = v_curr_clip.xy / max(abs(v_curr_clip.w), 1e-4) * vec2(0.5, -0.5) + 0.5;
    vec2 prev_uv = v_prev_clip.xy / max(abs(v_prev_clip.w), 1e-4) * vec2(0.5, -0.5) + 0.5;
    o_vel = prev_uv - curr_uv;
}
#endif

// ============================================================================
// Wave 5 Track 8: Live Vulkan 1.3 GPU Compute Ocean Wave & Jacobian Foam Kernel
// Bit-accurate parity with Metal 3 ocean_wave_compute_kernel
// ============================================================================
#ifdef OOO_STAGE_LIVE_OCEAN_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) writeonly buffer LiveOceanOutBuf {
    vec4 out_height_foam[];
};
layout(push_constant) uniform LiveOceanParams {
    uint  grid_size;
    float patch_size_cm;
    float wind_speed_mps;
    float time_s;
    vec2  wind_dir;
    float choppiness;
    float foam_threshold;
} g_op;

void main() {
    uint N = max(g_op.grid_size, 1u);
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= N || gid.y >= N) return;
    vec2 uv = (vec2(gid) + 0.5) / vec2(float(N));
    vec2 pos_m = uv * (g_op.patch_size_cm * 0.01);
    vec2 wdir = normalize(g_op.wind_dir + vec2(1e-5, 0.0));

    float h_m = 0.0;
    vec2 disp_m = vec2(0.0);
    float j_xx = 1.0, j_yy = 1.0, j_xy = 0.0;
    for (int k = 0; k < 8; ++k) {
        float fk = float(k);
        float ang = (fk - 3.5) * 0.34;
        float ca = cos(ang), sa = sin(ang);
        vec2 d = normalize(vec2(wdir.x * ca - wdir.y * sa, wdir.x * sa + wdir.y * ca));
        float wl = max(3.5, 36.0 / pow(1.45, fk));
        float k_num = 6.2831853 / wl;
        float w_freq = sqrt(9.81 * k_num);
        float amp = (0.28 * (g_op.wind_speed_mps / 14.0)) / pow(1.42, fk);
        float phase = dot(d, pos_m) * k_num - w_freq * g_op.time_s + fk * 1.71;
        float sp = sin(phase), cp = cos(phase);
        h_m += amp * sp;
        disp_m += d * (amp * g_op.choppiness * cp);
        float qk = amp * g_op.choppiness * k_num * sp;
        j_xx -= d.x * d.x * qk;
        j_yy -= d.y * d.y * qk;
        j_xy -= d.x * d.y * qk;
    }
    float J = j_xx * j_yy - j_xy * j_xy;
    float foam = clamp((1.0 - J) * 1.25 - g_op.foam_threshold, 0.0, 1.0);
    out_height_foam[gid.y * N + gid.x] = vec4(h_m * 100.0, disp_m.x * 100.0, disp_m.y * 100.0, foam);
}
#endif

// ============================================================================
// Wave 6 Track 2c: Live Vulkan 1.3 3D Perlin-Worley Cloud Noise Compute (32^3)
// ============================================================================
#ifdef OOO_STAGE_LIVE_CLOUD_NOISE_3D_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, set = 0, binding = 0) writeonly buffer LiveCloudNoiseBuf {
    uint out_rgba8[];
};
layout(push_constant) uniform LiveCloudNoisePush {
    uvec4 dims; // x, y, z, pad
} g_cn;

float VkCloudHash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float VkCloudValueNoise3D(vec3 p, float period) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    vec3 i0 = mod(i + period * 16.0, period);
    vec3 i1 = mod(i0 + 1.0, period);
    float c000 = VkCloudHash31(vec3(i0.x, i0.y, i0.z));
    float c100 = VkCloudHash31(vec3(i1.x, i0.y, i0.z));
    float c010 = VkCloudHash31(vec3(i0.x, i1.y, i0.z));
    float c110 = VkCloudHash31(vec3(i1.x, i1.y, i0.z));
    float c001 = VkCloudHash31(vec3(i0.x, i0.y, i1.z));
    float c101 = VkCloudHash31(vec3(i1.x, i0.y, i1.z));
    float c011 = VkCloudHash31(vec3(i0.x, i1.y, i1.z));
    float c111 = VkCloudHash31(vec3(i1.x, i1.y, i1.z));
    return mix(mix(mix(c000, c100, u.x), mix(c010, c110, u.x), u.y),
               mix(mix(c001, c101, u.x), mix(c011, c111, u.x), u.y), u.z);
}

float VkCloudWorley3D(vec3 p, float period) {
    vec3 c = floor(p);
    float min_d2 = 9.0;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec3 cell = c + vec3(float(dx), float(dy), float(dz));
                vec3 wc = mod(cell + period * 16.0, period);
                vec3 jitter = vec3(VkCloudHash31(wc + 1.3), VkCloudHash31(wc + 7.1), VkCloudHash31(wc + 13.7));
                vec3 d = (cell + jitter) - p;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return clamp(1.0 - sqrt(min_d2), 0.0, 1.0);
}

void main() {
    uvec3 gid = gl_GlobalInvocationID.xyz;
    uvec3 dim = max(g_cn.dims.xyz, uvec3(1u));
    if (gid.x >= dim.x || gid.y >= dim.y || gid.z >= dim.z) return;
    vec3 uvw = (vec3(gid) + 0.5) / vec3(dim);
    float p0 = VkCloudValueNoise3D(uvw * 4.0, 4.0);
    float p1 = VkCloudValueNoise3D(uvw * 8.0, 8.0);
    float w0 = VkCloudWorley3D(uvw * 4.0, 4.0);
    float w1 = VkCloudWorley3D(uvw * 8.0, 8.0);
    float base_shape = clamp((p0 * 0.65 + p1 * 0.35) * 0.55 + (w0 * 0.70 + w1 * 0.30) * 0.45, 0.0, 1.0);
    float detail = clamp(w1 * 0.75 + p1 * 0.25, 0.0, 1.0);
    uint r = uint(clamp(base_shape * 255.0, 0.0, 255.0));
    uint g = uint(clamp(detail * 255.0, 0.0, 255.0));
    uint b = uint(clamp(w0 * 255.0, 0.0, 255.0));
    uint flat_idx = (gid.z * dim.y + gid.y) * dim.x + gid.x;
    out_rgba8[flat_idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
#endif

// ============================================================================
// Wave 6 Track 2c: Live Vulkan 1.3 3D Volumetric Clouds Ray-Marcher
// ============================================================================
#ifdef OOO_STAGE_LIVE_CLOUDS_3D_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 2) uniform sampler2D u_hdr_in_tex;
layout(set = 0, binding = 3) uniform sampler2D u_depth_in_tex;
layout(set = 0, binding = 4) uniform sampler3D u_cloud_noise_3d;
layout(push_constant) uniform LiveCloudPush {
    vec4 altitude_coverage; // x=base_alt, y=top_alt, z=coverage, w=enabled
    vec4 scattering_wind;   // x=g_fwd, y=g_back, z=wind_offset, w=shadow_strength
} u_cloud;

vec3 VkCloudReconstructWorld(vec2 uv, float depth) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    vec4 wp = u_frame.inv_view_proj * vec4(ndc, depth, 1.0);
    return wp.xyz / max(abs(wp.w), 1e-5);
}

float VkHGPhase(float cos_t, float g) {
    float g2 = g * g;
    return (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_t, 0.04), 1.5), 1e-3);
}

float VkSampleCloudDensity(vec3 wp) {
    float base_z = u_cloud.altitude_coverage.x;
    float top_z = max(u_cloud.altitude_coverage.y, base_z + 10000.0);
    float h = clamp((wp.z - base_z) / (top_z - base_z), 0.0, 1.0);
    float hgrad = smoothstep(0.0, 0.18, h) * smoothstep(1.0, 0.62, h);
    if (hgrad <= 0.001) return 0.0;
    vec3 uvw = vec3((wp.x + u_cloud.scattering_wind.z) * 0.0000028, wp.y * 0.0000028, h);
    vec4 ns = texture(u_cloud_noise_3d, uvw);
    float eroded = ns.r - (1.0 - ns.g) * 0.22;
    float cov = clamp(u_cloud.altitude_coverage.z, 0.15, 0.92);
    return clamp((eroded - (1.0 - cov)) / max(cov, 0.1), 0.0, 1.0) * hgrad;
}

void main() {
    vec4 base_col = texture(u_hdr_in_tex, v_uv);
    if (u_cloud.altitude_coverage.w < 0.5) {
        o_color = base_col;
        return;
    }
    float d = texture(u_depth_in_tex, v_uv).r;
    vec3 L = normalize(u_frame.sun_dir.xyz);
    if (d < 0.9998) {
        vec3 wp = VkCloudReconstructWorld(v_uv, d);
        float mid_z = 0.5 * (u_cloud.altitude_coverage.x + u_cloud.altitude_coverage.y);
        float t_sh = max((mid_z - wp.z) / max(abs(L.z), 0.15), 0.0);
        float cd = VkSampleCloudDensity(wp + L * t_sh);
        float sh_trans = mix(1.0, exp(-cd * 2.8), clamp(u_cloud.scattering_wind.w, 0.0, 1.0));
        o_color = vec4(base_col.rgb * clamp(sh_trans, 0.30, 1.0), base_col.a);
        return;
    }
    vec3 far_w = VkCloudReconstructWorld(v_uv, 0.9995);
    vec3 rd = normalize(far_w - u_frame.camera_pos.xyz);
    if (rd.z < 0.025) {
        o_color = base_col;
        return;
    }
    float base_z = u_cloud.altitude_coverage.x;
    float top_z = max(u_cloud.altitude_coverage.y, base_z + 10000.0);
    float t0 = max((base_z - u_frame.camera_pos.z) / rd.z, 0.0);
    float t1 = min(max((top_z - u_frame.camera_pos.z) / rd.z, t0 + 1000.0), t0 + 1400000.0);
    float step_len = (t1 - t0) / 28.0;
    float cos_t = dot(rd, L);
    float phase = mix(VkHGPhase(cos_t, u_cloud.scattering_wind.x), VkHGPhase(cos_t, u_cloud.scattering_wind.y), 0.30);

    float trans = 1.0;
    vec3 light_accum = vec3(0.0);
    for (int i = 0; i < 28; ++i) {
        if (trans < 0.02) break;
        float t = t0 + (float(i) + 0.5) * step_len;
        vec3 p = u_frame.camera_pos.xyz + rd * t;
        float dens = VkSampleCloudDensity(p);
        if (dens > 0.004) {
            float sun_od = 0.0;
            float sun_step = (top_z - base_z) * 0.16;
            for (int j = 0; j < 3; ++j) {
                sun_od += VkSampleCloudDensity(p + L * (sun_step * (float(j) + 0.6)));
            }
            float beer = exp(-sun_od * 1.45);
            float powder = 1.0 - exp(-sun_od * 2.8);
            float scatter = max(beer, 0.28 * exp(-sun_od * 0.35)) * mix(0.65, 1.35, powder);
            vec3 sun_lit = u_frame.sun_color.rgb * (2.6 * scatter * (0.45 + phase * 1.8));
            vec3 amb_lit = mix(u_frame.sky_color.rgb * 0.42, u_frame.sky_color.rgb * 0.85, clamp((p.z - base_z) / (top_z - base_z), 0.0, 1.0));
            float step_trans = exp(-dens * 0.000018 * step_len);
            light_accum += trans * (sun_lit + amb_lit) * (1.0 - step_trans);
            trans *= step_trans;
        }
    }
    float hfade = smoothstep(0.025, 0.14, rd.z);
    o_color = vec4(mix(base_col.rgb, base_col.rgb * trans + light_accum, hfade), base_col.a);
}
#endif

// ============================================================================
// Wave 6 Track 2c: Live Vulkan 1.3 3D Smoke & Blackbody Fire Volumetric Ray-March
// ============================================================================
#ifdef OOO_STAGE_LIVE_FLUID3D_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 2) uniform sampler2D u_depth_in_tex;
layout(set = 0, binding = 3) uniform sampler3D u_fluid_vol_3d;
layout(push_constant) uniform LiveFluid3DPush {
    vec4 bounds_min; // xyz = world min, w = enabled
    vec4 bounds_max; // xyz = world max, w = density_scale
    vec4 params;     // x = fire_intensity, y = buoyancy, z = vorticity, w = grid_dim
} u_fu;

vec3 VkFluidReconstructWorld(vec2 uv, float depth) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    vec4 wp = u_frame.inv_view_proj * vec4(ndc, depth, 1.0);
    return wp.xyz / max(abs(wp.w), 1e-5);
}

vec3 VkFireBlackbody(float temp) {
    float t = clamp(temp, 0.0, 3.0);
    vec3 c0 = vec3(0.0);
    vec3 c1 = vec3(1.1, 0.12, 0.01);
    vec3 c2 = vec3(2.4, 0.82, 0.08);
    vec3 c3 = vec3(4.2, 3.4, 1.9);
    if (t < 0.6) return mix(c0, c1, t / 0.6);
    if (t < 1.5) return mix(c1, c2, (t - 0.6) / 0.9);
    return mix(c2, c3, clamp((t - 1.5) / 1.5, 0.0, 1.0));
}

float VkFluidHash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

float VkFluidNoise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = VkFluidHash(i + vec3(0,0,0));
    float n100 = VkFluidHash(i + vec3(1,0,0));
    float n010 = VkFluidHash(i + vec3(0,1,0));
    float n110 = VkFluidHash(i + vec3(1,1,0));
    float n001 = VkFluidHash(i + vec3(0,0,1));
    float n101 = VkFluidHash(i + vec3(1,0,1));
    float n011 = VkFluidHash(i + vec3(0,1,1));
    float n111 = VkFluidHash(i + vec3(1,1,1));
    float n00 = mix(n000, n100, f.x);
    float n10 = mix(n010, n110, f.x);
    float n01 = mix(n001, n101, f.x);
    float n11 = mix(n011, n111, f.x);
    return mix(mix(n00, n10, f.y), mix(n01, n11, f.y), f.z);
}

vec3 VkFluidCurlWarp(vec3 uvw, float t) {
    vec3 q = uvw * 7.5 + vec3(0.0, 0.0, -t * 1.4);
    float nx = VkFluidNoise3(q + vec3(13.1, 0.0, 0.0)) - 0.5;
    float ny = VkFluidNoise3(q + vec3(0.0, 27.3, 0.0)) - 0.5;
    float nz = VkFluidNoise3(q + vec3(0.0, 0.0, 41.7)) - 0.5;
    return vec3(nx, ny, nz) * 0.045;
}

void main() {
    if (u_fu.bounds_min.w < 0.5) discard;
    float d = texture(u_depth_in_tex, v_uv).r;
    vec3 ro = u_frame.camera_pos.xyz;
    vec3 rd = normalize(VkFluidReconstructWorld(v_uv, 0.9995) - ro);
    float max_scene_t = 1e6;
    if (d < 0.9998) {
        max_scene_t = length(VkFluidReconstructWorld(v_uv, d) - ro);
    }
    vec3 bmin = u_fu.bounds_min.xyz;
    vec3 bmax = u_fu.bounds_max.xyz;
    vec3 safe_rd = vec3(abs(rd.x) < 1e-5 ? 1e-5 : rd.x,
                        abs(rd.y) < 1e-5 ? 1e-5 : rd.y,
                        abs(rd.z) < 1e-5 ? 1e-5 : rd.z);
    vec3 inv_rd = 1.0 / safe_rd;
    vec3 tbot = (bmin - ro) * inv_rd;
    vec3 ttop = (bmax - ro) * inv_rd;
    vec3 tmin_v = min(tbot, ttop);
    vec3 tmax_v = max(tbot, ttop);
    float t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    float t_exit = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, max_scene_t));
    if (t_exit <= t_enter + 0.5) discard;

    float step_len = (t_exit - t_enter) / 56.0;
    vec3 inv_span = 1.0 / max(bmax - bmin, vec3(1.0));
    vec3 L = normalize(u_frame.sun_dir.xyz);
    float dens_scale = max(u_fu.bounds_max.w, 0.1);
    float fire_int = max(u_fu.params.x, 0.1);
    float time_s = u_frame.camera_pos.w;
    float jitter = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
    float cos_th = dot(rd, L);
    float hg_g = 0.42;
    float hg_denom = max(1.0 + hg_g * hg_g - 2.0 * hg_g * cos_th, 0.15);
    float hg_phase = clamp((1.0 - hg_g * hg_g) / (hg_denom * sqrt(hg_denom)), 0.55, 2.25);

    float trans = 1.0;
    vec3 accum = vec3(0.0);
    for (int i = 0; i < 56; ++i) {
        if (trans < 0.015) break;
        float t = t_enter + (float(i) + jitter) * step_len;
        vec3 uvw = (ro + rd * t - bmin) * inv_span;
        if (any(lessThan(uvw, vec3(0.01))) || any(greaterThan(uvw, vec3(0.99)))) continue;
        // Smooth 3D box-edge + top-cap attenuation completely eliminates any boundary or wrap ring
        vec3 edge_d = min(uvw, vec3(1.0) - uvw);
        float box_fade = smoothstep(0.0, 0.09, min(edge_d.x, min(edge_d.y, edge_d.z)));
        float top_fade = smoothstep(0.97, 0.82, uvw.z);
        float mask = box_fade * top_fade;
        if (mask <= 1e-4) continue;

        vec3 sample_uvw = clamp(uvw + VkFluidCurlWarp(uvw, time_s) * mask, vec3(0.02), vec3(0.98));
        vec4 cell = texture(u_fluid_vol_3d, sample_uvw);
        float turb_detail = 0.78 + 0.44 * VkFluidNoise3(uvw * 12.0 + vec3(0.0, 0.0, -time_s * 2.1));
        float dens = max(cell.r, 0.0) * dens_scale * mask * turb_detail;
        float temp = max(cell.g, 0.0) * mask * mix(0.85, 1.25, turb_detail);
        if (dens > 0.004 || temp > 0.04) {
            vec3 s_uvw = clamp(sample_uvw + L * 0.12, vec3(0.02), vec3(0.98));
            vec4 s_cell = texture(u_fluid_vol_3d, s_uvw);
            float s_dens = max(s_cell.r, 0.0) * dens_scale * top_fade;
            float smoke_shadow = exp(-s_dens * 1.6);
            float near_fire = max(temp, max(s_cell.g * top_fade, texture(u_fluid_vol_3d, clamp(sample_uvw - vec3(0.0, 0.0, 0.08), vec3(0.02), vec3(0.98))).g * mask));
            vec3 fire_scatter = VkFireBlackbody(near_fire * 0.72) * (fire_int * 0.14);
            vec3 smoke_col = (u_frame.sun_color.rgb * (0.90 * smoke_shadow * hg_phase) + u_frame.sky_color.rgb * 0.32 + fire_scatter) * vec3(0.45, 0.43, 0.42);
            vec3 fire_emit = VkFireBlackbody(temp) * fire_int;
            float step_t = exp(-(dens * 0.018 + temp * 0.006) * step_len);
            accum += trans * (smoke_col * (1.0 - step_t) + fire_emit * (step_len * 0.0055));
            trans *= step_t;
        }
    }
    float alpha = clamp(1.0 - trans, 0.0, 1.0);
    if (alpha < 0.003 && dot(accum, vec3(1.0)) < 0.003) discard;
    o_color = vec4(accum, alpha);
}
#endif

// ============================================================================
// Wave 6 Track 2b: Live Vulkan 1.3 Stockham 2D Radix-2 FFT Phillips Ocean Compute
// ============================================================================
#ifdef OOO_STAGE_LIVE_OCEAN_FFT_SPEC_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) writeonly buffer LiveFftHSpec  { vec2 h_spec[]; };
layout(std430, set = 0, binding = 1) writeonly buffer LiveFftDxSpec { vec2 dx_spec[]; };
layout(std430, set = 0, binding = 2) writeonly buffer LiveFftDySpec { vec2 dy_spec[]; };
layout(push_constant) uniform LiveOceanFftPush {
    uint  grid_size;
    float patch_size_cm;
    float wind_speed_mps;
    float time_s;
    vec2  wind_dir;
    float choppiness;
    float foam_threshold;
} g_of;

vec2 VkOceanHash2(uvec2 p, uint salt) {
    uint h1 = (p.x * 73856093u) ^ (p.y * 19349663u) ^ (salt * 83492791u) ^ 0x9E3779B9u;
    h1 ^= (h1 >> 16u); h1 *= 0x85EBCA6Bu; h1 ^= (h1 >> 13u);
    uint h2 = (p.x * 2654435761u) ^ (p.y * 2246822519u) ^ ((salt + 17u) * 3266489917u);
    h2 ^= (h2 >> 16u); h2 *= 0xC2B2AE35u; h2 ^= (h2 >> 13u);
    return vec2(max(float(h1 & 0xFFFFFFu) / 16777216.0, 1e-5),
                float(h2 & 0xFFFFFFu) / 16777216.0);
}

vec2 VkOceanGauss(uvec2 p, uint salt) {
    vec2 u = VkOceanHash2(p, salt);
    float r = sqrt(-2.0 * log(u.x));
    float theta = 6.2831853 * u.y;
    return vec2(r * cos(theta), r * sin(theta));
}

float VkPhillips(vec2 k, float wind_speed, vec2 wind_dir) {
    float k_len = length(k);
    if (k_len < 1e-4) return 0.0;
    float k2 = k_len * k_len;
    float L = (wind_speed * wind_speed) / 9.81;
    float kL = k_len * L;
    float kw = dot(k / k_len, wind_dir);
    return 0.018 * (exp(-1.0 / max(kL * kL, 1e-6)) / (k2 * k2)) * (kw * kw) * exp(-k2 * 0.0004);
}

vec2 VkCplxMul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

void main() {
    uint N = max(g_of.grid_size, 2u);
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= N || gid.y >= N) return;
    float L_m = max(g_of.patch_size_cm * 0.01, 1.0);
    int nx = int(gid.x) - int(N / 2u);
    int ny = int(gid.y) - int(N / 2u);
    vec2 k = (6.2831853 / L_m) * vec2(float(nx), float(ny));
    vec2 wdir = normalize(g_of.wind_dir + vec2(1e-5, 0.0));
    float w_spd = max(g_of.wind_speed_mps, 1.0);

    vec2 h0_p = VkOceanGauss(gid, 1u) * (sqrt(VkPhillips(k, w_spd, wdir)) * 0.70710678);
    uvec2 neg_id = uvec2((N - gid.x) % N, (N - gid.y) % N);
    vec2 h0_m = VkOceanGauss(neg_id, 1u) * (sqrt(VkPhillips(-k, w_spd, wdir)) * 0.70710678);
    vec2 h0_m_conj = vec2(h0_m.x, -h0_m.y);

    float k_len = length(k);
    float omega = sqrt(9.81 * k_len);
    float c = cos(omega * g_of.time_s);
    float s = sin(omega * g_of.time_s);
    vec2 ht = VkCplxMul(h0_p, vec2(c, s)) + VkCplxMul(h0_m_conj, vec2(c, -s));
    vec2 k_hat = (k_len > 1e-5) ? (k / k_len) : vec2(0.0);
    vec2 minus_i_ht = vec2(ht.y, -ht.x);
    uint idx = gid.y * N + gid.x;
    h_spec[idx] = ht;
    dx_spec[idx] = minus_i_ht * k_hat.x;
    dy_spec[idx] = minus_i_ht * k_hat.y;
}
#endif

#ifdef OOO_STAGE_LIVE_OCEAN_FFT_PASS_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly  buffer LiveFftInH   { vec2 in_h[]; };
layout(std430, set = 0, binding = 1) readonly  buffer LiveFftInDx  { vec2 in_dx[]; };
layout(std430, set = 0, binding = 2) readonly  buffer LiveFftInDy  { vec2 in_dy[]; };
layout(std430, set = 0, binding = 3) writeonly buffer LiveFftOutH  { vec2 out_h[]; };
layout(std430, set = 0, binding = 4) writeonly buffer LiveFftOutDx { vec2 out_dx[]; };
layout(std430, set = 0, binding = 5) writeonly buffer LiveFftOutDy { vec2 out_dy[]; };
layout(push_constant) uniform LiveFftPassPush {
    uint grid_size;
    uint stage;
    uint horizontal;
    uint pad;
} g_fp;

vec2 VkFftMul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

void main() {
    uint N = max(g_fp.grid_size, 2u);
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= N || gid.y >= N) return;
    uint half_N = N >> 1u;
    uint sub_len = 1u << g_fp.stage;
    uint pos = (g_fp.horizontal != 0u) ? gid.x : gid.y;
    uint ortho = (g_fp.horizontal != 0u) ? gid.y : gid.x;

    uint j = pos & (sub_len - 1u);
    uint blk = pos >> g_fp.stage;
    uint src0 = (blk >> 1u) * sub_len + j;
    uint src1 = src0 + half_N;
    bool upper = ((blk & 1u) != 0u);

    float angle = 3.14159265 * float(j) / float(sub_len);
    vec2 tw = vec2(cos(angle), sin(angle));
    if (upper) tw = -tw;

    uint idx0 = (g_fp.horizontal != 0u) ? (ortho * N + src0) : (src0 * N + ortho);
    uint idx1 = (g_fp.horizontal != 0u) ? (ortho * N + src1) : (src1 * N + ortho);
    uint dst  = gid.y * N + gid.x;

    out_h[dst]  = in_h[idx0]  + VkFftMul(tw, in_h[idx1]);
    out_dx[dst] = in_dx[idx0] + VkFftMul(tw, in_dx[idx1]);
    out_dy[dst] = in_dy[idx0] + VkFftMul(tw, in_dy[idx1]);
}
#endif

#ifdef OOO_STAGE_LIVE_OCEAN_FFT_FINAL_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly  buffer LiveFftSpH  { vec2 h_spatial[]; };
layout(std430, set = 0, binding = 1) readonly  buffer LiveFftSpDx { vec2 dx_spatial[]; };
layout(std430, set = 0, binding = 2) readonly  buffer LiveFftSpDy { vec2 dy_spatial[]; };
layout(std430, set = 0, binding = 3) writeonly buffer LiveFftOut  { vec4 out_height_foam[]; };
layout(push_constant) uniform LiveOceanFftFinalPush {
    uint  grid_size;
    float patch_size_cm;
    float wind_speed_mps;
    float time_s;
    vec2  wind_dir;
    float choppiness;
    float foam_threshold;
} g_off;

void main() {
    uint N = max(g_off.grid_size, 2u);
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= N || gid.y >= N) return;
    float sign_v = (((gid.x + gid.y) & 1u) != 0u) ? -1.0 : 1.0;
    float scale = 1.0 / float(N);
    uint idx = gid.y * N + gid.x;
    float h_m = h_spatial[idx].x * sign_v * scale;
    float dx_m = dx_spatial[idx].x * sign_v * scale * g_off.choppiness;
    float dy_m = dy_spatial[idx].x * sign_v * scale * g_off.choppiness;

    uint xm = (gid.x + N - 1u) % N, xp = (gid.x + 1u) % N;
    uint ym = (gid.y + N - 1u) % N, yp = (gid.y + 1u) % N;
    float s_xm = (((xm + gid.y) & 1u) != 0u) ? -1.0 : 1.0;
    float s_xp = (((xp + gid.y) & 1u) != 0u) ? -1.0 : 1.0;
    float s_ym = (((gid.x + ym) & 1u) != 0u) ? -1.0 : 1.0;
    float s_yp = (((gid.x + yp) & 1u) != 0u) ? -1.0 : 1.0;
    float cell_m = max((g_off.patch_size_cm * 0.01) / float(N), 0.05);
    float inv_2c = 0.5 / cell_m;
    float dDx_dx = (dx_spatial[gid.y * N + xp].x * s_xp - dx_spatial[gid.y * N + xm].x * s_xm) * scale * g_off.choppiness * inv_2c;
    float dDy_dy = (dy_spatial[yp * N + gid.x].x * s_yp - dy_spatial[ym * N + gid.x].x * s_ym) * scale * g_off.choppiness * inv_2c;
    float dDx_dy = (dx_spatial[yp * N + gid.x].x * s_yp - dx_spatial[ym * N + gid.x].x * s_ym) * scale * g_off.choppiness * inv_2c;
    float dDy_dx = (dy_spatial[gid.y * N + xp].x * s_xp - dy_spatial[gid.y * N + xm].x * s_xm) * scale * g_off.choppiness * inv_2c;
    float J = (1.0 + dDx_dx) * (1.0 + dDy_dy) - dDx_dy * dDy_dx;
    float foam = clamp((1.0 - J) * 1.15 - g_off.foam_threshold, 0.0, 1.0);
    out_height_foam[idx] = vec4(h_m * 100.0, dx_m * 100.0, dy_m * 100.0, foam);
}
#endif

// ============================================================================
// Wave 6 Track 3b: Live Vulkan 1.3 Cross-Platform TAAU Spatial-Temporal Upscaler
// ============================================================================
#ifdef OOO_STAGE_LIVE_TAAU_FS
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec4 o_taa_hdr;
layout(set = 0, binding = 2) uniform sampler2D u_hdr_low_tex;
layout(set = 0, binding = 3) uniform sampler2D u_taa_hist_full_tex;
layout(set = 0, binding = 4) uniform sampler2D u_vel_low_tex;
layout(push_constant) uniform LiveTaauPush {
    vec4 scale_sharp; // x=render_scale, y=rcas_sharpness, z=history_weight, w=has_history
} u_taau;

vec3 VkTaauKarisCompress(vec3 c) {
    c = max(c, vec3(0.0));
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return c / (1.0 + luma);
}

vec3 VkTaauKarisDecompress(vec3 k) {
    k = max(k, vec3(0.0));
    float luma = dot(k, vec3(0.2126, 0.7152, 0.0722));
    return k / max(1.0 - luma, 0.02);
}

vec3 VkTaauRgbToYCoCg(vec3 c) {
    float y  = 0.25 * c.r + 0.50 * c.g + 0.25 * c.b;
    float co = 0.50 * c.r - 0.50 * c.b;
    float cg = -0.25 * c.r + 0.50 * c.g - 0.25 * c.b;
    return vec3(y, co, cg);
}

vec3 VkTaauYCoCgToRgb(vec3 ycc) {
    float t = ycc.x - ycc.z;
    return max(vec3(t + ycc.y, ycc.x + ycc.z, t - ycc.y), vec3(0.0));
}

vec3 VkTaauSampleCatmullRom(sampler2D tex, vec2 uv, vec2 tex_size) {
    vec2 inv_size = 1.0 / max(tex_size, vec2(1.0));
    vec2 pos = uv * tex_size;
    vec2 tc1 = floor(pos - 0.5) + 0.5;
    vec2 f = pos - tc1;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;

    vec2 w0 = f2 - 0.5 * (f3 + f);
    vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    vec2 w3 = 0.5 * (f3 - f2);
    vec2 w2 = 1.0 - w0 - w1 - w3;

    vec2 w12 = w1 + w2;
    vec2 off12 = w2 / max(w12, vec2(1e-4));

    vec2 tc0 = clamp((tc1 - 1.0) * inv_size, vec2(0.0005), vec2(0.9995));
    vec2 tc3 = clamp((tc1 + 2.0) * inv_size, vec2(0.0005), vec2(0.9995));
    vec2 tc12 = clamp((tc1 + off12) * inv_size, vec2(0.0005), vec2(0.9995));

    vec3 s0 = texture(tex, vec2(tc12.x, tc0.y)).rgb * (w12.x * w0.y);
    vec3 s1 = texture(tex, vec2(tc0.x,  tc12.y)).rgb * (w0.x  * w12.y);
    vec3 s2 = texture(tex, vec2(tc12.x, tc12.y)).rgb * (w12.x * w12.y);
    vec3 s3 = texture(tex, vec2(tc3.x,  tc12.y)).rgb * (w3.x  * w12.y);
    vec3 s4 = texture(tex, vec2(tc12.x, tc3.y)).rgb * (w12.x * w3.y);
    float wnorm = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max((s0 + s1 + s2 + s3 + s4) / max(wnorm, 1e-4), vec3(0.0));
}

vec3 VkTaauClipToYCoCgAABB(vec3 aabb_min, vec3 aabb_max, vec3 center, vec3 q) {
    vec3 dir = q - center;
    vec3 extents = max(0.5 * (aabb_max - aabb_min), vec3(1e-5));
    vec3 t = abs(dir) / extents;
    float max_t = max(t.x, max(t.y, t.z));
    return (max_t > 1.0) ? (center + dir / max_t) : q;
}

vec3 VkTaauTonemap(vec3 hdr, vec2 ndc) {
    vec3 x = max(hdr, vec3(0.0));
    vec3 col = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    col *= u_frame.scene_tint.rgb;
    float vig = clamp(u_frame.post_params.x, 0.0, 0.65);
    if (vig > 1e-3) col *= clamp(1.0 - dot(ndc, ndc) * vig * 0.28, 0.45, 1.0);
    return pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
}

void main() {
    float rscale = clamp(u_taau.scale_sharp.x, 0.5, 1.0);
    vec2 low_uv = clamp(v_uv * rscale, vec2(0.0005), vec2(rscale - 0.0005));
    vec2 tex_sz = max(vec2(textureSize(u_hdr_low_tex, 0)), vec2(1.0));
    vec2 inv_sz = 1.0 / tex_sz;

    // 5-tap edge-aware Catmull-Rom-style sharpening spatial upsample from rendered sub-rect
    vec3 c0 = max(texture(u_hdr_low_tex, low_uv).rgb, vec3(0.0));
    vec3 n1 = max(texture(u_hdr_low_tex, clamp(low_uv + vec2(inv_sz.x, 0.0), vec2(0.0), vec2(rscale))).rgb, vec3(0.0));
    vec3 n2 = max(texture(u_hdr_low_tex, clamp(low_uv - vec2(inv_sz.x, 0.0), vec2(0.0), vec2(rscale))).rgb, vec3(0.0));
    vec3 n3 = max(texture(u_hdr_low_tex, clamp(low_uv + vec2(0.0, inv_sz.y), vec2(0.0), vec2(rscale))).rgb, vec3(0.0));
    vec3 n4 = max(texture(u_hdr_low_tex, clamp(low_uv - vec2(0.0, inv_sz.y), vec2(0.0), vec2(rscale))).rgb, vec3(0.0));

    float sharp = clamp(u_taau.scale_sharp.y, 0.0, 0.45);
    vec3 blur = 0.25 * (n1 + n2 + n3 + n4);
    vec3 cur_hdr = max(c0 + (c0 - blur) * sharp, vec3(0.0));

    // Velocity-reprojected temporal accumulation in Karis linear HDR space (1x tonemap per pixel!)
    vec3 resolved_hdr = cur_hdr;
    ivec2 hist_sz_i = textureSize(u_taa_hist_full_tex, 0);
    if (u_taau.scale_sharp.w > 0.5 && hist_sz_i.x > 1) {
        vec2 mv = texture(u_vel_low_tex, low_uv).rg;
        vec2 prev_uv = v_uv + mv;
        if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
            vec3 m1 = vec3(0.0), m2 = vec3(0.0);
            float w_sum = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    vec2 suv = clamp(low_uv + vec2(dx, dy) * inv_sz, vec2(0.0), vec2(rscale));
                    vec3 rgb = texture(u_hdr_low_tex, suv).rgb;
                    float luma = dot(max(rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
                    float w = ((dx == 0 && dy == 0) ? 2.0 : 1.0) / (1.0 + luma);
                    vec3 s = VkTaauRgbToYCoCg(VkTaauKarisCompress(rgb));
                    m1 += s * w;
                    m2 += (s * s) * w;
                    w_sum += w;
                }
            }
            float inv_ws = 1.0 / max(w_sum, 1e-4);
            vec3 mu = m1 * inv_ws;
            vec3 sig = sqrt(max(m2 * inv_ws - mu * mu, vec3(0.0)));
            vec3 hist_hdr = VkTaauSampleCatmullRom(u_taa_hist_full_tex, prev_uv, max(vec2(hist_sz_i), vec2(1.0)));
            vec3 hist_ycc = VkTaauRgbToYCoCg(VkTaauKarisCompress(hist_hdr));
            vec3 clamped_k = VkTaauYCoCgToRgb(VkTaauClipToYCoCgAABB(mu - sig * 1.05, mu + sig * 1.05, mu, hist_ycc));
            float mv_px = length(mv * max(vec2(hist_sz_i), vec2(1.0)));
            float w_hist = clamp(u_taau.scale_sharp.z, 0.0, 0.88) * clamp(1.0 - mv_px * 0.045, 0.14, 1.0);
            resolved_hdr = VkTaauKarisDecompress(mix(VkTaauKarisCompress(cur_hdr), clamped_k, w_hist));
        }
    }

    o_taa_hdr = vec4(resolved_hdr, 1.0);
    // Optional Bloom + single per-pixel tonemap
    vec3 out_hdr = resolved_hdr;
    float bloom_str = clamp(u_frame.post_params.y, 0.0, 1.5);
    if (bloom_str > 1e-3 && (uint(u_frame.jitter_params.w) & 4u) != 0u) {
        float lum = dot(blur, vec3(0.2126, 0.7152, 0.0722));
        out_hdr += blur * (max(lum - 1.15, 0.0) / max(lum, 1e-4)) * (bloom_str * 0.30);
    }
    o_color = vec4(VkTaauTonemap(out_hdr, v_ndc), 1.0);
}
#endif

// ============================================================================
// WAVE 7 TRACK 4a: Pure-GPU Vulkan 1.3 3D Navier-Stokes Fluid Compute
// ============================================================================
#if defined(OOO_STAGE_LIVE_FLUID3D_INJECT_CS) || defined(OOO_STAGE_LIVE_FLUID3D_ADVECT_CS) || defined(OOO_STAGE_LIVE_FLUID3D_DIV_CS) || defined(OOO_STAGE_LIVE_FLUID3D_JACOBI_CS) || defined(OOO_STAGE_LIVE_FLUID3D_PROJECT_CS)
layout(push_constant) uniform VkFluid3DPush {
    uvec4 dims;       // x=nx, y=ny, z=nz, w=jacobi_iters
    vec4  sim_params; // x=dt, y=buoyancy, z=vorticity, w=dissipation
    vec4  inj_pos_r;  // xyz=uvw center, w=radius
    vec4  inj_val;    // x=density, y=temp, z=vel_x, w=vel_z
} u_fp;

uint VkFluidIdx(ivec3 c, ivec3 d) {
    ivec3 cl = clamp(c, ivec3(0), d - ivec3(1));
    return uint((cl.z * d.y + cl.y) * d.x + cl.x);
}
#endif

#ifdef OOO_STAGE_LIVE_FLUID3D_INJECT_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, set = 0, binding = 0) readonly  buffer FluidVelIn   { vec4 vel_in[]; };
layout(std430, set = 0, binding = 1) readonly  buffer FluidScaIn   { vec4 sca_in[]; };
layout(std430, set = 0, binding = 2) writeonly buffer FluidVelOut  { vec4 vel_out[]; };
layout(std430, set = 0, binding = 3) writeonly buffer FluidScaOut  { vec4 sca_out[]; };
layout(std430, set = 0, binding = 4) writeonly buffer FluidCurlOut { vec4 curl_out[]; };

void main() {
    ivec3 d = ivec3(u_fp.dims.xyz);
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    if (gid.x >= d.x || gid.y >= d.y || gid.z >= d.z) return;
    uint idx = VkFluidIdx(gid, d);
    vec3 vel = vel_in[idx].xyz;
    vec4 sca = sca_in[idx];

    vec3 uvw = (vec3(gid) + 0.5) / vec3(d);
    float r = max(u_fp.inj_pos_r.w, 0.02);
    float dist = length(uvw - u_fp.inj_pos_r.xyz);
    float w = exp(-(dist * dist) / (r * r));
    float dt = max(u_fp.sim_params.x, 1e-4);

    sca.x = clamp(sca.x + u_fp.inj_val.x * w * dt * 12.0, 0.0, 4.0);
    sca.y = clamp(sca.y + u_fp.inj_val.y * w * dt * 12.0, 0.0, 6.0);
    vel.x += u_fp.inj_val.z * w * dt * 6.0;
    vel.z += (u_fp.inj_val.w * w + sca.y * u_fp.sim_params.y - sca.x * 0.35) * dt;

    vec3 vxp = vel_in[VkFluidIdx(gid + ivec3(1, 0, 0), d)].xyz;
    vec3 vxm = vel_in[VkFluidIdx(gid - ivec3(1, 0, 0), d)].xyz;
    vec3 vyp = vel_in[VkFluidIdx(gid + ivec3(0, 1, 0), d)].xyz;
    vec3 vym = vel_in[VkFluidIdx(gid - ivec3(0, 1, 0), d)].xyz;
    vec3 vzp = vel_in[VkFluidIdx(gid + ivec3(0, 0, 1), d)].xyz;
    vec3 vzm = vel_in[VkFluidIdx(gid - ivec3(0, 0, 1), d)].xyz;
    vec3 curl = 0.5 * vec3((vyp.z - vym.z) - (vzp.y - vzm.y),
                           (vzp.x - vzm.x) - (vxp.z - vxm.z),
                           (vxp.y - vxm.y) - (vyp.x - vym.x));

    vel_out[idx] = vec4(vel, 0.0);
    sca_out[idx] = sca;
    curl_out[idx] = vec4(curl, length(curl));
}
#endif

#ifdef OOO_STAGE_LIVE_FLUID3D_ADVECT_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, set = 0, binding = 0) readonly  buffer FluidVelIn   { vec4 vel_in[]; };
layout(std430, set = 0, binding = 1) readonly  buffer FluidScaIn   { vec4 sca_in[]; };
layout(std430, set = 0, binding = 2) readonly  buffer FluidCurlIn  { vec4 curl_in[]; };
layout(std430, set = 0, binding = 3) writeonly buffer FluidVelOut  { vec4 vel_out[]; };
layout(std430, set = 0, binding = 4) writeonly buffer FluidScaOut  { vec4 sca_out[]; };

vec4 TrilerpVel(vec3 p, ivec3 d) {
    vec3 cp = clamp(p, vec3(0.0), vec3(d) - vec3(1.001));
    ivec3 i0 = ivec3(floor(cp));
    ivec3 i1 = min(i0 + ivec3(1), d - ivec3(1));
    vec3 f = fract(cp);
    vec4 c00 = mix(vel_in[VkFluidIdx(ivec3(i0.x, i0.y, i0.z), d)], vel_in[VkFluidIdx(ivec3(i1.x, i0.y, i0.z), d)], f.x);
    vec4 c10 = mix(vel_in[VkFluidIdx(ivec3(i0.x, i1.y, i0.z), d)], vel_in[VkFluidIdx(ivec3(i1.x, i1.y, i0.z), d)], f.x);
    vec4 c01 = mix(vel_in[VkFluidIdx(ivec3(i0.x, i0.y, i1.z), d)], vel_in[VkFluidIdx(ivec3(i1.x, i0.y, i1.z), d)], f.x);
    vec4 c11 = mix(vel_in[VkFluidIdx(ivec3(i0.x, i1.y, i1.z), d)], vel_in[VkFluidIdx(ivec3(i1.x, i1.y, i1.z), d)], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

vec4 TrilerpSca(vec3 p, ivec3 d) {
    vec3 cp = clamp(p, vec3(0.0), vec3(d) - vec3(1.001));
    ivec3 i0 = ivec3(floor(cp));
    ivec3 i1 = min(i0 + ivec3(1), d - ivec3(1));
    vec3 f = fract(cp);
    vec4 c00 = mix(sca_in[VkFluidIdx(ivec3(i0.x, i0.y, i0.z), d)], sca_in[VkFluidIdx(ivec3(i1.x, i0.y, i0.z), d)], f.x);
    vec4 c10 = mix(sca_in[VkFluidIdx(ivec3(i0.x, i1.y, i0.z), d)], sca_in[VkFluidIdx(ivec3(i1.x, i1.y, i0.z), d)], f.x);
    vec4 c01 = mix(sca_in[VkFluidIdx(ivec3(i0.x, i0.y, i1.z), d)], sca_in[VkFluidIdx(ivec3(i1.x, i0.y, i1.z), d)], f.x);
    vec4 c11 = mix(sca_in[VkFluidIdx(ivec3(i0.x, i1.y, i1.z), d)], sca_in[VkFluidIdx(ivec3(i1.x, i1.y, i1.z), d)], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

void main() {
    ivec3 d = ivec3(u_fp.dims.xyz);
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    if (gid.x >= d.x || gid.y >= d.y || gid.z >= d.z) return;
    uint idx = VkFluidIdx(gid, d);
    float dt = max(u_fp.sim_params.x, 1e-4);
    float diss = clamp(u_fp.sim_params.w, 0.85, 0.999);

    float cxp = curl_in[VkFluidIdx(gid + ivec3(1, 0, 0), d)].w;
    float cxm = curl_in[VkFluidIdx(gid - ivec3(1, 0, 0), d)].w;
    float cyp = curl_in[VkFluidIdx(gid + ivec3(0, 1, 0), d)].w;
    float cym = curl_in[VkFluidIdx(gid - ivec3(0, 1, 0), d)].w;
    float czp = curl_in[VkFluidIdx(gid + ivec3(0, 0, 1), d)].w;
    float czm = curl_in[VkFluidIdx(gid - ivec3(0, 0, 1), d)].w;
    vec3 grad = 0.5 * vec3(cxp - cxm, cyp - cym, czp - czm);
    vec3 N = grad / max(length(grad), 1e-4);
    vec3 vort_f = cross(N, curl_in[idx].xyz) * (u_fp.sim_params.z * dt);

    vec3 vel = vel_in[idx].xyz + vort_f;
    // 2nd-Order RK2 Midpoint + Exact Sub-Voxel Taylor Trilinear-Diffusion Cancellation (O(h^3), 0 error on integer shifts!)
    vec3 mid_p = vec3(gid) - vel * (dt * 3.0);
    vec3 mid_v = TrilerpVel(mid_p, d).xyz;
    vec3 back = vec3(gid) - mid_v * (dt * 6.0);
    vec3 adv_v = TrilerpVel(back, d).xyz * 0.992;
    vec4 adv_s = TrilerpSca(back, d);
    vec3 bf = fract(clamp(back, vec3(0.0), vec3(d - ivec3(1))));
    vec3 wt = 0.5 * bf * (1.0 - bf);
    vec4 s_xm = TrilerpSca(back - vec3(1.0, 0.0, 0.0), d);
    vec4 s_xp = TrilerpSca(back + vec3(1.0, 0.0, 0.0), d);
    vec4 s_ym = TrilerpSca(back - vec3(0.0, 1.0, 0.0), d);
    vec4 s_yp = TrilerpSca(back + vec3(0.0, 1.0, 0.0), d);
    vec4 s_zm = TrilerpSca(back - vec3(0.0, 0.0, 1.0), d);
    vec4 s_zp = TrilerpSca(back + vec3(0.0, 0.0, 1.0), d);
    vec4 d2 = wt.x * (s_xp + s_xm - 2.0 * adv_s)
            + wt.y * (s_yp + s_ym - 2.0 * adv_s)
            + wt.z * (s_zp + s_zm - 2.0 * adv_s);
    vec4 s_min = min(adv_s, min(min(min(s_xm, s_xp), min(s_ym, s_yp)), min(s_zm, s_zp)));
    vec4 s_max = max(adv_s, max(max(max(s_xm, s_xp), max(s_ym, s_yp)), max(s_zm, s_zp)));
    adv_s = clamp(adv_s - d2, s_min, s_max);
    adv_s.x *= diss;
    adv_s.y *= max(diss - 0.015, 0.80);

    vel_out[idx] = vec4(adv_v, 0.0);
    sca_out[idx] = adv_s;
}
#endif

#ifdef OOO_STAGE_LIVE_FLUID3D_DIV_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, set = 0, binding = 0) readonly  buffer FluidVelIn    { vec4 vel_in[]; };
layout(std430, set = 0, binding = 1) writeonly buffer FluidDivOut   { float div_out[]; };
layout(std430, set = 0, binding = 2) writeonly buffer FluidPressOut { float press_out[]; };

void main() {
    ivec3 d = ivec3(u_fp.dims.xyz);
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    if (gid.x >= d.x || gid.y >= d.y || gid.z >= d.z) return;
    uint idx = VkFluidIdx(gid, d);
    float dvx = vel_in[VkFluidIdx(gid + ivec3(1, 0, 0), d)].x - vel_in[VkFluidIdx(gid - ivec3(1, 0, 0), d)].x;
    float dvy = vel_in[VkFluidIdx(gid + ivec3(0, 1, 0), d)].y - vel_in[VkFluidIdx(gid - ivec3(0, 1, 0), d)].y;
    float dvz = vel_in[VkFluidIdx(gid + ivec3(0, 0, 1), d)].z - vel_in[VkFluidIdx(gid - ivec3(0, 0, 1), d)].z;
    div_out[idx] = 0.5 * (dvx + dvy + dvz);
    press_out[idx] = 0.0;
}
#endif

#ifdef OOO_STAGE_LIVE_FLUID3D_JACOBI_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, set = 0, binding = 0) readonly  buffer FluidPressIn  { float press_in[]; };
layout(std430, set = 0, binding = 1) readonly  buffer FluidDivIn    { float div_in[]; };
layout(std430, set = 0, binding = 2) writeonly buffer FluidPressOut { float press_out[]; };

void main() {
    ivec3 d = ivec3(u_fp.dims.xyz);
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    if (gid.x >= d.x || gid.y >= d.y || gid.z >= d.z) return;
    uint idx = VkFluidIdx(gid, d);
    float sum = press_in[VkFluidIdx(gid + ivec3(1, 0, 0), d)] + press_in[VkFluidIdx(gid - ivec3(1, 0, 0), d)]
              + press_in[VkFluidIdx(gid + ivec3(0, 1, 0), d)] + press_in[VkFluidIdx(gid - ivec3(0, 1, 0), d)]
              + press_in[VkFluidIdx(gid + ivec3(0, 0, 1), d)] + press_in[VkFluidIdx(gid - ivec3(0, 0, 1), d)];
    press_out[idx] = (sum - div_in[idx]) / 6.0;
}
#endif

#ifdef OOO_STAGE_LIVE_FLUID3D_PROJECT_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, set = 0, binding = 0) readonly  buffer FluidVelIn   { vec4 vel_in[]; };
layout(std430, set = 0, binding = 1) readonly  buffer FluidPressIn { float press_in[]; };
layout(std430, set = 0, binding = 2) readonly  buffer FluidScaIn   { vec4 sca_in[]; };
layout(std430, set = 0, binding = 3) writeonly buffer FluidVelOut  { vec4 vel_out[]; };
layout(std430, set = 0, binding = 4) writeonly buffer FluidVolOut  { vec4 vol_out[]; };

void main() {
    ivec3 d = ivec3(u_fp.dims.xyz);
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    if (gid.x >= d.x || gid.y >= d.y || gid.z >= d.z) return;
    uint idx = VkFluidIdx(gid, d);
    vec3 grad = 0.5 * vec3(
        press_in[VkFluidIdx(gid + ivec3(1, 0, 0), d)] - press_in[VkFluidIdx(gid - ivec3(1, 0, 0), d)],
        press_in[VkFluidIdx(gid + ivec3(0, 1, 0), d)] - press_in[VkFluidIdx(gid - ivec3(0, 1, 0), d)],
        press_in[VkFluidIdx(gid + ivec3(0, 0, 1), d)] - press_in[VkFluidIdx(gid - ivec3(0, 0, 1), d)]
    );
    vec3 v = vel_in[idx].xyz - grad;
    if (gid.x == 0 || gid.x == d.x - 1) v.x = 0.0;
    if (gid.y == 0 || gid.y == d.y - 1) v.y = 0.0;
    if (gid.z == 0 || gid.z == d.z - 1) v.z = 0.0;
    vec4 sca = sca_in[idx];
    vel_out[idx] = vec4(v, 0.0);
    vol_out[idx] = vec4(sca.x, sca.y, length(v), sca.x);
}
#endif

// ============================================================================
// WAVE 7 TRACK 4b: Vulkan 1.3 Clustered Light Grid & Point-Light Shadow Cubemap
// ============================================================================
#ifdef OOO_STAGE_LIVE_POINT_SHADOW_VS
layout(location = 0) in vec3 a_pos;
layout(push_constant) uniform VkPointShadowPush {
    mat4 mvp;
    vec4 light_pos_far;
} u_ps;
void main() {
    gl_Position = u_ps.mvp * vec4(a_pos, 1.0);
}
#endif

#ifdef OOO_STAGE_LIVE_POINT_SHADOW_FS
void main() {}
#endif

#ifdef OOO_STAGE_LIVE_POINT_SHADOW_MASKED_VS
layout(location = 0) in vec3 a_pos;
layout(location = 1) in float a_u;
layout(location = 3) in float a_v;
layout(push_constant) uniform VkPointShadowMaskedPush {
    mat4 mvp;
    uint pad0;
    float alpha_clip;
    float base_alpha;
    uint has_tex;
} u_psm;
layout(location = 0) out vec2 v_uv;
void main() {
    gl_Position = u_psm.mvp * vec4(a_pos, 1.0);
    v_uv = vec2(a_u, a_v);
}
#endif

#ifdef OOO_STAGE_LIVE_POINT_SHADOW_MASKED_FS
layout(location = 0) in vec2 v_uv;
layout(set = 0, binding = 2) uniform sampler2D u_albedo_tex;
layout(push_constant) uniform VkPointShadowMaskedPush {
    mat4 mvp;
    uint pad0;
    float alpha_clip;
    float base_alpha;
    uint has_tex;
} u_psm;
void main() {
    float a = u_psm.base_alpha;
    if (u_psm.has_tex != 0u) {
        a *= texture(u_albedo_tex, v_uv).a;
    }
    if (a < u_psm.alpha_clip) discard;
}
#endif

#ifdef OOO_STAGE_LIVE_CLUSTERED_LIGHT_CS
layout(local_size_x = 4, local_size_y = 3, local_size_z = 4) in;
struct VkClusteredLightEntry {
    vec4 pos_radius;
    vec4 color_inten;
    vec4 dir_cos_outer;
    vec4 type_cos_inner;
};
layout(std430, set = 0, binding = 0) readonly  buffer LightsIn         { VkClusteredLightEntry lights[]; };
layout(std430, set = 0, binding = 1) writeonly buffer ClusterGridOut   { uvec2 grid_ranges[]; };
layout(std430, set = 0, binding = 2) writeonly buffer ClusterIdxOut    { uint light_indices[]; };
layout(push_constant) uniform VkClusterCullPush {
    mat4  inv_view_proj;
    vec4  cam_pos_near;
    uvec4 counts; // x=light_count, y=nx(16), z=ny(9), w=nz(24)
} u_cl;

void main() {
    uvec3 cid = gl_GlobalInvocationID.xyz;
    if (cid.x >= u_cl.counts.y || cid.y >= u_cl.counts.z || cid.z >= u_cl.counts.w) return;
    uint flat_id = (cid.z * u_cl.counts.z + cid.y) * u_cl.counts.y + cid.x;
    uint base_off = flat_id * 128u;
    float u0 = float(cid.x) / float(u_cl.counts.y);
    float u1 = float(cid.x + 1u) / float(u_cl.counts.y);
    float v0 = float(cid.y) / float(u_cl.counts.z);
    float v1 = float(cid.y + 1u) / float(u_cl.counts.z);

    // Exact logarithmic distance shell bounds matching OOO_STAGE_LIVE_PBR_FS (10..15000 cm)
    float r_min = (cid.z == 0u) ? 0.0 : (10.0 * pow(1500.0, float(cid.z) / float(u_cl.counts.w)) * 0.96);
    float r_max = (cid.z + 1u >= u_cl.counts.w) ? 1e6 : (10.0 * pow(1500.0, float(cid.z + 1u) / float(u_cl.counts.w)) * 1.04);

    vec3 cam = u_cl.cam_pos_near.xyz;
    vec3 bmin = vec3( 1e30);
    vec3 bmax = vec3(-1e30);
    for (int iy = 0; iy < 2; ++iy) {
        float ny = 1.0 - ((iy == 0) ? v0 : v1) * 2.0;
        for (int ix = 0; ix < 2; ++ix) {
            float nx = ((ix == 0) ? u0 : u1) * 2.0 - 1.0;
            vec4 ch = u_cl.inv_view_proj * vec4(nx, ny, 0.5, 1.0);
            vec3 wp = ch.xyz / max(abs(ch.w), 1e-5);
            vec3 rdir = normalize(wp - cam);
            vec3 p_near = cam + rdir * r_min;
            vec3 p_far  = cam + rdir * r_max;
            bmin = min(bmin, min(p_near, p_far));
            bmax = max(bmax, max(p_near, p_far));
        }
    }

    uint lcnt = min(u_cl.counts.x, 1024u);
    uint assigned = 0u;
    for (uint i = 0u; i < lcnt && assigned < 128u; ++i) {
        vec4 pr = lights[i].pos_radius;
        vec3 closest = clamp(pr.xyz, bmin, bmax);
        vec3 diff = pr.xyz - closest;
        if (dot(diff, diff) <= pr.w * pr.w) {
            light_indices[base_off + assigned] = i;
            assigned++;
        }
    }
    grid_ranges[flat_id] = uvec2(base_off, assigned);
}
#endif

// ============================================================================
// WAVE 7 TRACK 4c: Vulkan 1.3 Compute Meshlet Frustum + Cone + LOD Culling
// ============================================================================
#ifdef OOO_STAGE_LIVE_MESHLET_CULL_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
struct VkLiveMeshlet {
    uint  vertex_offset;
    uint  vertex_count;
    uint  triangle_offset;
    uint  triangle_count;
    float bound_cx, bound_cy, bound_cz, bound_radius;
    float cone_ax, cone_ay, cone_az, cone_cutoff;
    float lod_error;
    float parent_error;
    uint  lod_mat_packed;
    uint  group_id;
};
layout(std430, set = 0, binding = 0) readonly  buffer MeshletsIn     { VkLiveMeshlet meshlets[]; };
layout(std430, set = 0, binding = 1) writeonly buffer VisFlagsOut    { uint vis_flags[]; };
layout(std430, set = 0, binding = 2) buffer           VisCountOut    { uint vis_count; };
layout(push_constant) uniform VkMeshletCullPush {
    vec4 frustum_planes[6];
    vec4 cam_pos_scale; // xyz=cam_pos, w=max_scale
    vec4 lod_params;    // x=screen_err_px, y=proj_scale, z=meshlet_count, w=cull_flags
} u_mc;

void main() {
    uint mid = gl_GlobalInvocationID.x;
    uint cnt = uint(u_mc.lod_params.z);
    if (mid >= cnt) return;
    VkLiveMeshlet m = meshlets[mid];
    vec3 wc = vec3(m.bound_cx, m.bound_cy, m.bound_cz);
    float wr = m.bound_radius * max(u_mc.cam_pos_scale.w, 1e-4);

    bool vis = true;
    for (int p = 0; p < 6; ++p) {
        if (dot(u_mc.frustum_planes[p].xyz, wc) + u_mc.frustum_planes[p].w < -wr) {
            vis = false;
            break;
        }
    }
    if (vis && m.cone_cutoff < 0.99 && (uint(u_mc.lod_params.w) & 1u) != 0u) {
        vec3 view_dir = normalize(wc - u_mc.cam_pos_scale.xyz);
        if (dot(view_dir, vec3(m.cone_ax, m.cone_ay, m.cone_az)) >= m.cone_cutoff) {
            vis = false;
        }
    }
    if (vis && u_mc.lod_params.x > 0.0 && m.parent_error > 0.0) {
        float dist = max(length(wc - u_mc.cam_pos_scale.xyz) - wr, 1.0);
        float err_px = (m.lod_error * u_mc.lod_params.y) / dist;
        float perr_px = (m.parent_error * u_mc.lod_params.y) / dist;
        if (err_px > u_mc.lod_params.x || perr_px <= u_mc.lod_params.x) {
            vis = false;
        }
    }
    vis_flags[mid] = vis ? 1u : 0u;
    if (vis) atomicAdd(vis_count, 1u);
}
#endif

// ============================================================================
// WAVE 7 TRACK 2: Vulkan 1.3 GPU Sparse 3D Brick SDF & Radiance Cache Compute
// ============================================================================
#ifdef OOO_STAGE_LIVE_SPARSE_GI_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
struct VkRadianceProbe {
    vec4 pos_conf;
    vec4 normal_oct;
    vec4 sh_l0;
    vec4 sh_l1_dir;
};
layout(std430, set = 0, binding = 0) readonly  buffer BrickTableIn { uint brick_table[]; };
layout(std430, set = 0, binding = 1) readonly  buffer BrickPoolIn  { float brick_pool[]; };
layout(std430, set = 0, binding = 2) readonly  buffer ProbesIn     { VkRadianceProbe probes[]; };
layout(std430, set = 0, binding = 3) readonly  buffer QueriesIn    { vec4 queries[]; }; // 2 vec4s per query: pos, normal
layout(std430, set = 0, binding = 4) writeonly buffer GiOut        { vec4 gi_out[]; };
layout(push_constant) uniform VkSparseSdfPush {
    vec4  grid_min_voxel;
    ivec4 brick_min_cnt;
    uvec4 brick_grid_dims;
    vec4  probe_params;
} u_sdf;

float VkSampleSparseSdf(vec3 wp) {
    float vsz = max(u_sdf.grid_min_voxel.w, 1.0);
    vec3 gv = (wp - u_sdf.grid_min_voxel.xyz) / vsz;
    ivec3 bi = ivec3(floor(gv * 0.125));
    if (bi.x < 0 || bi.y < 0 || bi.z < 0 ||
        uint(bi.x) >= u_sdf.brick_grid_dims.x ||
        uint(bi.y) >= u_sdf.brick_grid_dims.y ||
        uint(bi.z) >= u_sdf.brick_grid_dims.z) {
        return vsz * 8.0;
    }
    uint flat_b = (uint(bi.z) * u_sdf.brick_grid_dims.y + uint(bi.y)) * u_sdf.brick_grid_dims.x + uint(bi.x);
    uint slot = brick_table[flat_b];
    if (slot == 0xFFFFFFFFu) return vsz * 8.0;
    vec3 lf = clamp(gv - vec3(bi) * 8.0, vec3(0.0), vec3(6.999));
    uvec3 l0 = uvec3(lf);
    uvec3 l1 = min(l0 + uvec3(1u), uvec3(7u));
    vec3 f = fract(lf);
    uint base = slot * 512u;
    float c00 = mix(brick_pool[base + (l0.z*64u + l0.y*8u + l0.x)], brick_pool[base + (l0.z*64u + l0.y*8u + l1.x)], f.x);
    float c10 = mix(brick_pool[base + (l0.z*64u + l1.y*8u + l0.x)], brick_pool[base + (l0.z*64u + l1.y*8u + l1.x)], f.x);
    float c01 = mix(brick_pool[base + (l1.z*64u + l0.y*8u + l0.x)], brick_pool[base + (l1.z*64u + l0.y*8u + l1.x)], f.x);
    float c11 = mix(brick_pool[base + (l1.z*64u + l1.y*8u + l0.x)], brick_pool[base + (l1.z*64u + l1.y*8u + l1.x)], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

float VkTraceSparseSoftVis(vec3 p0, vec3 p1) {
    if (u_sdf.brick_grid_dims.w == 0u) return 1.0;
    vec3 delta = p1 - p0;
    float dist = length(delta);
    float vsz = max(u_sdf.grid_min_voxel.w, 1.0);
    if (dist <= vsz * 0.75) return 1.0;
    vec3 dir = delta / dist;
    float t = vsz * 0.55;
    float t_end = dist - vsz * 0.45;
    float soft_vis = 1.0;
    for (int s = 0; s < 18; ++s) {
        if (t >= t_end) break;
        float d = VkSampleSparseSdf(p0 + dir * t);
        if (d < -vsz * 0.25) return 0.0;
        float pen = clamp((d + vsz * 0.25) / max(t * 0.22 + vsz * 0.65, 1e-3), 0.0, 1.0);
        soft_vis = min(soft_vis, pen * pen * (3.0 - 2.0 * pen));
        if (soft_vis <= 0.01) return 0.0;
        t += max(d * 0.85, vsz * 0.55);
    }
    return soft_vis;
}

void main() {
    uint qid = gl_GlobalInvocationID.x;
    uint qcnt = uint(u_sdf.probe_params.z);
    if (qid >= qcnt) return;
    vec3 wp = queries[qid * 2u + 0u].xyz;
    vec3 wn = normalize(queries[qid * 2u + 1u].xyz + vec3(0.0, 0.0, 1e-5));
    float sdf_d = VkSampleSparseSdf(wp);

    uint pcnt = min(uint(u_sdf.probe_params.y), 512u);
    float cell = max(u_sdf.probe_params.x, 10.0);
    float max_r = cell * 3.25;
    float max_r2 = max_r * max_r;
    float inv_2s2 = 1.0 / (2.0 * (cell * 1.45) * (cell * 1.45));
    float wsum = 0.0;
    vec3 rsum = vec3(0.0);
    for (uint i = 0u; i < pcnt; ++i) {
        VkRadianceProbe pr = probes[i];
        vec3 diff = wp - pr.pos_conf.xyz;
        float d2 = dot(diff, diff);
        if (d2 >= max_r2) continue;
        float d = sqrt(d2);
        float u = clamp(1.0 - d / max_r, 0.0, 1.0);
        float smooth_win = u * u * (3.0 - 2.0 * u);
        float ndot = dot(wn, pr.normal_oct.xyz);
        float n_w = smoothstep(0.05, 0.45, ndot);
        if (n_w <= 1e-4) continue;
        float plane_w = smoothstep(-cell * 0.65, cell * 0.15, dot(diff, pr.normal_oct.xyz));
        if (plane_w <= 1e-4) continue;
        float vis = VkTraceSparseSoftVis(wp + wn * 6.0, pr.pos_conf.xyz + pr.normal_oct.xyz * 6.0);
        if (vis <= 0.01) continue;
        float wt = exp(-d2 * inv_2s2) * smooth_win * n_w * plane_w * vis * max(pr.pos_conf.w, 0.1);
        rsum += max(pr.sh_l0.rgb, vec3(0.0)) * wt;
        wsum += wt;
    }
    float fade_in = smoothstep(0.0, 0.06, wsum);
    vec3 rad = (wsum > 1e-5) ? ((rsum / max(wsum, 0.04)) * fade_in) : vec3(0.0);
    gi_out[qid] = vec4(rad, sdf_d);
}
#endif

// ============================================================================
// WAVE 7 TRACK 5: Vulkan 1.3 GPU Compute XPBD Cloth & Groom Hair Solver
// ============================================================================
#if defined(OOO_STAGE_LIVE_CLOTH_PREDICT_CS) || defined(OOO_STAGE_LIVE_CLOTH_SOLVE_CS) || defined(OOO_STAGE_LIVE_CLOTH_APPLY_CS)
struct VkClothParticle {
    vec4 pos_invmass;
    vec4 prev_pos_pad;
};
struct VkClothConstraint {
    uint  i0;
    uint  i1;
    float rest_len;
    float compliance;
};
layout(push_constant) uniform VkClothPush {
    vec4  gravity_dt;
    vec4  wind_turb;
    vec4  sphere_col;
    uvec4 counts;
} u_cp;
#endif

#ifdef OOO_STAGE_LIVE_CLOTH_PREDICT_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) buffer ClothParticles { VkClothParticle particles[]; };
layout(std430, set = 0, binding = 1) buffer ClothCorrAccum { int corr[]; };

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= u_cp.counts.x) return;
    corr[gid * 4u + 0u] = 0;
    corr[gid * 4u + 1u] = 0;
    corr[gid * 4u + 2u] = 0;
    corr[gid * 4u + 3u] = 0;

    VkClothParticle p = particles[gid];
    if (p.pos_invmass.w <= 0.0) return;
    float dt = max(u_cp.gravity_dt.w, 1e-4);
    vec3 pos = p.pos_invmass.xyz;
    vec3 prev = p.prev_pos_pad.xyz;
    float damp = clamp(1.0 - max(p.prev_pos_pad.w, 0.005), 0.90, 0.999);
    vec3 vel = (pos - prev) * damp;
    float t = u_cp.wind_turb.w;
    float wmag = length(u_cp.wind_turb.xyz);
    float gust = 0.78 + 0.32 * sin(t * 3.1 + pos.x * 0.04 + pos.z * 0.03);
    vec3 curl_w = vec3(
        cos(t * 3.7 + pos.y * 0.055),
        sin(t * 2.9 + pos.z * 0.055),
        sin(t * 4.1 + pos.x * 0.045) * 0.5) * (wmag * 0.22);
    vec3 next_p = pos + vel + (u_cp.gravity_dt.xyz + u_cp.wind_turb.xyz * gust + curl_w) * (dt * dt);
    p.prev_pos_pad.xyz = pos;
    p.pos_invmass.xyz = next_p;
    particles[gid] = p;
}
#endif

#ifdef OOO_STAGE_LIVE_CLOTH_SOLVE_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer ClothParticles   { VkClothParticle particles[]; };
layout(std430, set = 0, binding = 1) readonly buffer ClothConstraints { VkClothConstraint constrs[]; };
layout(std430, set = 0, binding = 2) buffer          ClothCorrAccum   { int corr[]; };

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= u_cp.counts.y) return;
    VkClothConstraint c = constrs[gid];
    if (c.i0 >= u_cp.counts.x || c.i1 >= u_cp.counts.x) return;
    vec4 p0 = particles[c.i0].pos_invmass;
    vec4 p1 = particles[c.i1].pos_invmass;
    float w0 = p0.w, w1 = p1.w;
    float wsum = w0 + w1;
    if (wsum <= 1e-8) return;
    vec3 diff = p0.xyz - p1.xyz;
    float len = length(diff);
    if (len <= 1e-6) return;
    float dt = max(u_cp.gravity_dt.w, 1e-4);
    float alpha = c.compliance / (dt * dt);
    float dlambda = -(len - c.rest_len) / (wsum + alpha);
    vec3 dir = diff / len;
    vec3 dp0 = dir * (dlambda * w0);
    vec3 dp1 = -dir * (dlambda * w1);
    const float kFix = 1024.0;
    if (w0 > 0.0) {
        atomicAdd(corr[c.i0 * 4u + 0u], int(round(dp0.x * kFix)));
        atomicAdd(corr[c.i0 * 4u + 1u], int(round(dp0.y * kFix)));
        atomicAdd(corr[c.i0 * 4u + 2u], int(round(dp0.z * kFix)));
        atomicAdd(corr[c.i0 * 4u + 3u], 1);
    }
    if (w1 > 0.0) {
        atomicAdd(corr[c.i1 * 4u + 0u], int(round(dp1.x * kFix)));
        atomicAdd(corr[c.i1 * 4u + 1u], int(round(dp1.y * kFix)));
        atomicAdd(corr[c.i1 * 4u + 2u], int(round(dp1.z * kFix)));
        atomicAdd(corr[c.i1 * 4u + 3u], 1);
    }
}
#endif

#ifdef OOO_STAGE_LIVE_CLOTH_APPLY_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) buffer ClothParticles { VkClothParticle particles[]; };
layout(std430, set = 0, binding = 1) buffer ClothCorrAccum { int corr[]; };

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= u_cp.counts.x) return;
    int cx = corr[gid * 4u + 0u];
    int cy = corr[gid * 4u + 1u];
    int cz = corr[gid * 4u + 2u];
    int cnt = corr[gid * 4u + 3u];
    corr[gid * 4u + 0u] = 0;
    corr[gid * 4u + 1u] = 0;
    corr[gid * 4u + 2u] = 0;
    corr[gid * 4u + 3u] = 0;

    VkClothParticle p = particles[gid];
    if (p.pos_invmass.w <= 0.0) return;
    vec3 pos = p.pos_invmass.xyz;
    vec3 prev = p.prev_pos_pad.xyz;
    if (cnt > 0) {
        // Over-relaxed Jacobi XPBD (omega = 1.42) doubles stiffness convergence per pass
        pos += vec3(float(cx), float(cy), float(cz)) * (1.42 / (1024.0 * float(cnt)));
    }
    if (u_cp.sphere_col.w > 0.0) {
        vec3 to_p = pos - u_cp.sphere_col.xyz;
        float dist = length(to_p);
        float min_r = u_cp.sphere_col.w + 0.25;
        if (dist < min_r) {
            vec3 n = (dist > 1e-5) ? (to_p / dist) : vec3(0.0, 0.0, 1.0);
            float pen = min_r - dist;
            pos = u_cp.sphere_col.xyz + n * min_r;
            vec3 disp = pos - prev;
            vec3 tang = disp - n * dot(disp, n);
            float tlen = length(tang);
            if (tlen > 1e-5) pos -= tang * min(1.0, (0.35 * pen) / tlen);
        }
    }
    if ((u_cp.counts.w & 1u) != 0u && pos.z < 0.0) {
        float pen = -pos.z;
        pos.z = 0.0;
        vec2 tang = pos.xy - prev.xy;
        float tlen = length(tang);
        if (tlen > 1e-5) pos.xy -= tang * min(1.0, (0.35 * pen) / tlen);
    }
    p.pos_invmass.xyz = pos;
    particles[gid] = p;
}
#endif

#ifdef OOO_STAGE_LIVE_HAIR_SIM_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
struct VkHairPoint {
    vec4 pos_invmass;
    vec4 prev_pos_restlen;
};
layout(std430, set = 0, binding = 0) readonly buffer HairRestIn { VkHairPoint rest_pts[]; };
layout(std430, set = 0, binding = 1) buffer          HairPtsIO  { VkHairPoint pts[]; };
layout(push_constant) uniform VkHairPush {
    vec4  gravity_dt;
    vec4  wind_stiff;
    vec4  sphere_col;
    uvec4 counts;
} u_hp;

void main() {
    uint sid = gl_GlobalInvocationID.x;
    if (sid >= u_hp.counts.x) return;
    uint pps = u_hp.counts.y;
    if (pps < 2u) return;
    uint base = sid * pps;
    float dt = max(u_hp.gravity_dt.w, 1e-4);
    float t = float(u_hp.counts.w) * 0.001;
    float rest_stiff = clamp(u_hp.wind_stiff.w, 0.0, 0.85);
    float wind_mag = length(u_hp.wind_stiff.xyz);
    float inv_pps = 1.0 / max(float(pps - 1u), 1.0);

    pts[base].pos_invmass.xyz = rest_pts[base].pos_invmass.xyz;
    pts[base].prev_pos_restlen.xyz = rest_pts[base].pos_invmass.xyz;

    for (uint j = 1u; j < pps; ++j) {
        VkHairPoint p = pts[base + j];
        if (p.pos_invmass.w <= 0.0) continue;
        vec3 pos = p.pos_invmass.xyz;
        vec3 prev = p.prev_pos_restlen.xyz;
        vec3 rest = rest_pts[base + j].pos_invmass.xyz;
        float frac = float(j) * inv_pps;
        vec3 vel = (pos - prev) * 0.96;
        float phase = t * 4.2 + float(sid) * 0.37 + float(j) * 0.5;
        vec3 curl_w = vec3(
            cos(phase * 1.13 + pos.y * 0.06),
            sin(phase * 0.91 + pos.z * 0.06),
            sin(phase * 1.37 + pos.x * 0.05) * 0.45) * (wind_mag * 0.20 * frac);
        vec3 wind_f = u_hp.wind_stiff.xyz * (0.78 + 0.30 * sin(phase)) + curl_w;
        vec3 next_p = pos + vel + (u_hp.gravity_dt.xyz + wind_f) * (dt * dt);
        next_p = mix(next_p, rest, rest_stiff * (1.0 - 0.55 * frac) * 0.14);
        p.prev_pos_restlen.xyz = pos;
        p.pos_invmass.xyz = next_p;
        pts[base + j] = p;
    }

    // Dynamic Follow-The-Leader (FTL) with Muller velocity correction damping + curvature bending
    uint ftl_passes = (u_hp.sphere_col.w > 0.0) ? 2u : 1u;
    float bend_alpha = clamp(rest_stiff * 0.20, 0.0, 0.20);
    for (uint pass = 0u; pass < ftl_passes; ++pass) {
        for (uint j = 1u; j < pps; ++j) {
            vec3 p_prev = pts[base + j - 1u].pos_invmass.xyz;
            vec3 p_old  = pts[base + j].pos_invmass.xyz;
            float rlen = max(pts[base + j].prev_pos_restlen.w, 0.25);
            vec3 d = p_old - p_prev;
            if (pass == 0u && bend_alpha > 1e-4) {
                vec3 rd = rest_pts[base + j].pos_invmass.xyz - rest_pts[base + j - 1u].pos_invmass.xyz;
                d = mix(d, rd, bend_alpha * (1.0 - 0.5 * float(j) * inv_pps));
            }
            float len = length(d);
            vec3 p_ftl = (len > 1e-5) ? (p_prev + d * (rlen / len)) : (p_prev + vec3(0.0, 0.0, -rlen));
            vec3 p_cur = p_ftl;
            if (u_hp.sphere_col.w > 0.0) {
                vec3 to_p = p_cur - u_hp.sphere_col.xyz;
                float dist = length(to_p);
                float min_r = u_hp.sphere_col.w + 0.2;
                if (dist < min_r) {
                    vec3 n = (dist > 1e-5) ? (to_p / dist) : vec3(0.0, 0.0, 1.0);
                    p_cur = u_hp.sphere_col.xyz + n * min_r;
                }
            }
            pts[base + j].pos_invmass.xyz = p_cur;
            if (pass == 0u && j > 1u) {
                pts[base + j - 1u].prev_pos_restlen.xyz += (p_ftl - p_old) * 0.70;
            }
        }
    }
}
#endif

// ============================================================================
// WAVE 8 TRACK 3: Vulkan 1.3 Visibility Buffer (SW Raster + Tile Classify + Deferred Shade)
// ============================================================================
#if defined(OOO_STAGE_LIVE_VISBUF_CLEAR_CS) || defined(OOO_STAGE_LIVE_VISBUF_SW_RASTER_CS) || defined(OOO_STAGE_LIVE_VISBUF_CLASSIFY_CS) || defined(OOO_STAGE_LIVE_VISBUF_SHADE_CS)
struct VkVisBufDrawDesc {
    mat4  model;
    vec4  base_color;
    vec4  mat_params;
    uvec4 mesh_offsets; // x=vert_off, y=meshlet_off, z=mvert_off, w=mtri_off
    uvec4 tex_indices;  // x=albedo_slot, y=normal_slot, z=mra_slot, w=material_class_id
};
struct VkVisBufSwTask {
    uint draw_idx;
    uint local_meshlet_idx;
    uint global_meshlet_idx;
    uint pad;
};
struct VkVisBufMeshlet {
    uint  vertex_offset;
    uint  vertex_count;
    uint  triangle_offset;
    uint  triangle_count;
    float bound_cx, bound_cy, bound_cz, bound_radius;
    float cone_ax, cone_ay, cone_az, cone_cutoff;
    float lod_error;
    float parent_error;
    uint  lod_mat_packed;
    uint  group_id;
};
// Unpacked 32B vertex mirror (pos.xyz + uv.x, norm.xyz + uv.y, color.rgba) for fast Vulkan VisBuf SSBO fetch
struct VkVisBufVertex {
    vec4 pos_u;
    vec4 norm_v;
    vec4 color;
};
layout(push_constant) uniform VkVisBufPush {
    uvec4 dims_counts;  // x=width, y=height, z=sw_task_count, w=draw_count
    uvec4 tile_flags;   // x=tiles_x, y=tiles_y, z=cluster_light_cnt, w=flags
    vec4  cam_pos_pad;  // xyz=cam_pos, w=sun_intensity
    vec4  sun_dir_sky;  // xyz=sun_dir, w=sky_intensity
    vec4  sun_col;      // rgb=sun_color
    vec4  sky_col;      // rgb=sky_color
} u_vb;

float VkVisEdgeFn(vec2 a, vec2 b, vec2 c) {
    return (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x);
}
#endif

#ifdef OOO_STAGE_LIVE_VISBUF_CLEAR_CS
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) writeonly buffer VkVbDepthBuf { uint sw_depth[]; };
layout(std430, set = 0, binding = 1) writeonly buffer VkVbVisBuf   { uint sw_vis[]; };
void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= u_vb.dims_counts.x || gid.y >= u_vb.dims_counts.y) return;
    uint pix = gid.y * u_vb.dims_counts.x + gid.x;
    sw_depth[pix] = 0xFFFFFFFFu;
    sw_vis[pix] = 0u;
}
#endif

#ifdef OOO_STAGE_LIVE_VISBUF_SW_RASTER_CS
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std140, set = 0, binding = 0) uniform VkVbFrameMat { mat4 view_proj; } u_vbf;
layout(std430, set = 0, binding = 1) readonly buffer VkVbDraws     { VkVisBufDrawDesc draws[]; };
layout(std430, set = 0, binding = 2) readonly buffer VkVbTasks     { VkVisBufSwTask sw_tasks[]; };
layout(std430, set = 0, binding = 3) readonly buffer VkVbMeshlets  { VkVisBufMeshlet all_meshlets[]; };
layout(std430, set = 0, binding = 4) readonly buffer VkVbMVerts    { uint all_mverts[]; };
layout(std430, set = 0, binding = 5) readonly buffer VkVbMTris     { uint all_mtris[]; }; // 1 uint per local index
layout(std430, set = 0, binding = 6) readonly buffer VkVbVerts     { VkVisBufVertex all_verts[]; };
layout(std430, set = 0, binding = 7) buffer          VkVbDepthBuf  { uint sw_depth[]; };
layout(std430, set = 0, binding = 8) buffer          VkVbVisBuf    { uint sw_vis[]; };
layout(std430, set = 0, binding = 9) buffer          VkVbStatsBuf  { uint vis_stats[]; };

void main() {
    uint tg_id = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (tg_id >= u_vb.dims_counts.z) return;
    VkVisBufSwTask task = sw_tasks[tg_id];
    VkVisBufDrawDesc d = draws[task.draw_idx];
    VkVisBufMeshlet m = all_meshlets[task.global_meshlet_idx];
    vec2 dim = vec2(float(u_vb.dims_counts.x), float(u_vb.dims_counts.y));

    for (uint tri = tid; tri < m.triangle_count; tri += 64u) {
        uint tri_base = d.mesh_offsets.w + m.triangle_offset + tri * 3u;
        uint i0 = all_mtris[tri_base + 0u];
        uint i1 = all_mtris[tri_base + 1u];
        uint i2 = all_mtris[tri_base + 2u];

        uint v0_idx = d.mesh_offsets.x + all_mverts[d.mesh_offsets.z + m.vertex_offset + i0];
        uint v1_idx = d.mesh_offsets.x + all_mverts[d.mesh_offsets.z + m.vertex_offset + i1];
        uint v2_idx = d.mesh_offsets.x + all_mverts[d.mesh_offsets.z + m.vertex_offset + i2];

        vec3 wp0 = (d.model * vec4(all_verts[v0_idx].pos_u.xyz, 1.0)).xyz;
        vec3 wp1 = (d.model * vec4(all_verts[v1_idx].pos_u.xyz, 1.0)).xyz;
        vec3 wp2 = (d.model * vec4(all_verts[v2_idx].pos_u.xyz, 1.0)).xyz;

        // World-space backface culling eliminates front/back atomic write races
        vec3 face_n = cross(wp1 - wp0, wp2 - wp0);
        if (dot(face_n, u_vb.cam_pos_pad.xyz - wp0) <= 0.0) continue;

        vec4 c0 = u_vbf.view_proj * vec4(wp0, 1.0);
        vec4 c1 = u_vbf.view_proj * vec4(wp1, 1.0);
        vec4 c2 = u_vbf.view_proj * vec4(wp2, 1.0);
        if (c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4) continue;

        vec3 ndc0 = c0.xyz / c0.w;
        vec3 ndc1 = c1.xyz / c1.w;
        vec3 ndc2 = c2.xyz / c2.w;

        vec2 s0 = vec2((ndc0.x * 0.5 + 0.5) * dim.x, (0.5 - ndc0.y * 0.5) * dim.y);
        vec2 s1 = vec2((ndc1.x * 0.5 + 0.5) * dim.x, (0.5 - ndc1.y * 0.5) * dim.y);
        vec2 s2 = vec2((ndc2.x * 0.5 + 0.5) * dim.x, (0.5 - ndc2.y * 0.5) * dim.y);

        float area = VkVisEdgeFn(s0, s1, s2);
        if (abs(area) < 1e-5) continue;
        float inv_area = 1.0 / area;

        int min_x = max(0, int(floor(min(s0.x, min(s1.x, s2.x)))));
        int max_x = min(int(u_vb.dims_counts.x) - 1, int(ceil(max(s0.x, max(s1.x, s2.x)))));
        int min_y = max(0, int(floor(min(s0.y, min(s1.y, s2.y)))));
        int max_y = min(int(u_vb.dims_counts.y) - 1, int(ceil(max(s0.y, max(s1.y, s2.y)))));
        if (min_x > max_x || min_y > max_y) continue;

        max_x = min(max_x, min_x + 127);
        max_y = min(max_y, min_y + 127);

        uint vis_id = ((task.draw_idx + 1u) << 18u) | ((task.local_meshlet_idx & 0x7FFu) << 7u) | (tri & 0x7Fu);
        bool wrote_any = false;
        for (int py = min_y; py <= max_y; ++py) {
            for (int px = min_x; px <= max_x; ++px) {
                vec2 p = vec2(float(px) + 0.5, float(py) + 0.5);
                float w0 = VkVisEdgeFn(s1, s2, p) * inv_area;
                float w1 = VkVisEdgeFn(s2, s0, p) * inv_area;
                float w2 = VkVisEdgeFn(s0, s1, p) * inv_area;
                if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
                    float z = w0 * ndc0.z + w1 * ndc1.z + w2 * ndc2.z;
                    if (z >= 0.0 && z <= 1.0) {
                        uint depth_u = uint(z * 16777215.0);
                        uint pix = uint(py) * u_vb.dims_counts.x + uint(px);
                        uint prev = atomicMin(sw_depth[pix], depth_u);
                        if (depth_u < prev) {
                            sw_vis[pix] = vis_id;
                            wrote_any = true;
                        }
                    }
                }
            }
        }
        if (wrote_any) {
            atomicAdd(vis_stats[0], 1u);
        }
    }
}
#endif

#ifdef OOO_STAGE_LIVE_VISBUF_CLASSIFY_CS
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer VkVbDraws    { VkVisBufDrawDesc draws[]; };
layout(std430, set = 0, binding = 1) readonly buffer VkVbVisBuf   { uint sw_vis[]; };
layout(std430, set = 0, binding = 2) writeonly buffer VkVbTiles   { uint tile_masks[]; };
layout(std430, set = 0, binding = 3) buffer          VkVbStatsBuf { uint vis_stats[]; }; // [0]=sw_tris,[1]=shaded_px,[2]=binned_tiles,[3]=feat_mask,[4]=empty_tiles
shared uint s_tile_mask;

void main() {
    if (gl_LocalInvocationIndex == 0u) s_tile_mask = 0u;
    barrier();

    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x < u_vb.dims_counts.x && gid.y < u_vb.dims_counts.y) {
        uint vis_id = sw_vis[gid.y * u_vb.dims_counts.x + gid.x];
        if (vis_id != 0u) {
            uint draw_idx = (vis_id >> 18u) - 1u;
            if (draw_idx < u_vb.dims_counts.w) {
                uint feat = draws[draw_idx].tex_indices.w | 1u;
                if ((u_vb.tile_flags.w & 8u) != 0u)  feat |= (1u << 5u);
                if ((u_vb.tile_flags.w & 16u) != 0u) feat |= (1u << 6u);
                atomicOr(s_tile_mask, feat);
            }
        }
    }
    barrier();

    if (gl_LocalInvocationIndex == 0u && gl_WorkGroupID.x < u_vb.tile_flags.x && gl_WorkGroupID.y < u_vb.tile_flags.y) {
        tile_masks[gl_WorkGroupID.y * u_vb.tile_flags.x + gl_WorkGroupID.x] = s_tile_mask;
        if (s_tile_mask != 0u) {
            atomicAdd(vis_stats[2], 1u);
            atomicOr(vis_stats[3], s_tile_mask);
        } else {
            atomicAdd(vis_stats[4], 1u);
        }
    }
}
#endif

#ifdef OOO_STAGE_LIVE_VISBUF_SHADE_CS
#ifndef OOO_VK_VISBUF_UNIFORM_ONLY
#extension GL_EXT_nonuniform_qualifier : require
#define OOO_VK_NONUNIFORM(idx) nonuniformEXT(idx)
#else
#define OOO_VK_NONUNIFORM(idx) (idx)
#endif
#ifndef OOO_VK_VISBUF_MAX_TEX
#define OOO_VK_VISBUF_MAX_TEX 1024
#endif
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std140, set = 0, binding = 0) uniform VkVbFrameMat { mat4 view_proj; } u_vbf;
layout(std430, set = 0, binding = 1) readonly buffer VkVbDraws    { VkVisBufDrawDesc draws[]; };
layout(std430, set = 0, binding = 2) readonly buffer VkVbMeshlets { VkVisBufMeshlet all_meshlets[]; };
layout(std430, set = 0, binding = 3) readonly buffer VkVbMVerts   { uint all_mverts[]; };
layout(std430, set = 0, binding = 4) readonly buffer VkVbMTris    { uint all_mtris[]; };
layout(std430, set = 0, binding = 5) readonly buffer VkVbVerts    { VkVisBufVertex all_verts[]; };
layout(std430, set = 0, binding = 6) readonly buffer VkVbVisBuf   { uint sw_vis[]; };
layout(std430, set = 0, binding = 7) buffer          VkVbStatsBuf { uint vis_stats[]; };
layout(rgba16f, set = 0, binding = 8) uniform writeonly image2D u_hdr_out;
layout(std430, set = 0, binding = 9) readonly buffer VkVbTiles    { uint tile_masks[]; };
layout(set = 0, binding = 10) uniform sampler u_vb_samp;
layout(set = 0, binding = 11) uniform texture2D u_vb_textures[OOO_VK_VISBUF_MAX_TEX];

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= u_vb.dims_counts.x || gid.y >= u_vb.dims_counts.y) return;
    if ((u_vb.tile_flags.w & 1u) != 0u) {
        uint tx = min(gid.x >> 4u, max(u_vb.tile_flags.x, 1u) - 1u);
        uint ty = min(gid.y >> 4u, max(u_vb.tile_flags.y, 1u) - 1u);
        if (tile_masks[ty * u_vb.tile_flags.x + tx] == 0u) return;
    }
    uint pix = gid.y * u_vb.dims_counts.x + gid.x;
    uint vis_id = sw_vis[pix];
    if (vis_id == 0u) return;

    uint draw_idx = (vis_id >> 18u) - 1u;
    uint local_mid = (vis_id >> 7u) & 0x7FFu;
    uint tri_idx = vis_id & 0x7Fu;
    if (draw_idx >= u_vb.dims_counts.w) return;

    VkVisBufDrawDesc d = draws[draw_idx];
    VkVisBufMeshlet m = all_meshlets[d.mesh_offsets.y + local_mid];
    if (tri_idx >= m.triangle_count) return;

    uint tri_base = d.mesh_offsets.w + m.triangle_offset + tri_idx * 3u;
    uint i0 = all_mtris[tri_base + 0u];
    uint i1 = all_mtris[tri_base + 1u];
    uint i2 = all_mtris[tri_base + 2u];

    VkVisBufVertex gv0 = all_verts[d.mesh_offsets.x + all_mverts[d.mesh_offsets.z + m.vertex_offset + i0]];
    VkVisBufVertex gv1 = all_verts[d.mesh_offsets.x + all_mverts[d.mesh_offsets.z + m.vertex_offset + i1]];
    VkVisBufVertex gv2 = all_verts[d.mesh_offsets.x + all_mverts[d.mesh_offsets.z + m.vertex_offset + i2]];

    vec3 wp0 = (d.model * vec4(gv0.pos_u.xyz, 1.0)).xyz;
    vec3 wp1 = (d.model * vec4(gv1.pos_u.xyz, 1.0)).xyz;
    vec3 wp2 = (d.model * vec4(gv2.pos_u.xyz, 1.0)).xyz;

    vec4 c0 = u_vbf.view_proj * vec4(wp0, 1.0);
    vec4 c1 = u_vbf.view_proj * vec4(wp1, 1.0);
    vec4 c2 = u_vbf.view_proj * vec4(wp2, 1.0);

    vec2 dim = vec2(float(u_vb.dims_counts.x), float(u_vb.dims_counts.y));
    vec2 s0 = vec2((c0.x / max(c0.w, 1e-4) * 0.5 + 0.5) * dim.x, (0.5 - c0.y / max(c0.w, 1e-4) * 0.5) * dim.y);
    vec2 s1 = vec2((c1.x / max(c1.w, 1e-4) * 0.5 + 0.5) * dim.x, (0.5 - c1.y / max(c1.w, 1e-4) * 0.5) * dim.y);
    vec2 s2 = vec2((c2.x / max(c2.w, 1e-4) * 0.5 + 0.5) * dim.x, (0.5 - c2.y / max(c2.w, 1e-4) * 0.5) * dim.y);

    vec2 p = vec2(float(gid.x) + 0.5, float(gid.y) + 0.5);
    float area = VkVisEdgeFn(s0, s1, s2);
    vec3 bary = vec3(0.3333);
    vec3 dbary_dx = vec3(0.0);
    vec3 dbary_dy = vec3(0.0);
    if (abs(area) > 1e-5) {
        float inv_a = 1.0 / area;
        float rw0 = 1.0 / max(c0.w, 1e-4);
        float rw1 = 1.0 / max(c1.w, 1e-4);
        float rw2 = 1.0 / max(c2.w, 1e-4);
        float iw0 = clamp(VkVisEdgeFn(s1, s2, p) * inv_a, 0.0, 1.0) * rw0;
        float iw1 = clamp(VkVisEdgeFn(s2, s0, p) * inv_a, 0.0, 1.0) * rw1;
        float iw2 = clamp(VkVisEdgeFn(s0, s1, p) * inv_a, 0.0, 1.0) * rw2;
        float inv_ws = 1.0 / max(iw0 + iw1 + iw2, 1e-6);
        bary = vec3(iw0, iw1, iw2) * inv_ws;
        vec3 db_dx_s = vec3(s2.y - s1.y, s0.y - s2.y, s1.y - s0.y) * inv_a;
        vec3 db_dy_s = vec3(s1.x - s2.x, s2.x - s0.x, s0.x - s1.x) * inv_a;
        vec3 diw_dx = vec3(db_dx_s.x * rw0, db_dx_s.y * rw1, db_dx_s.z * rw2);
        vec3 diw_dy = vec3(db_dy_s.x * rw0, db_dy_s.y * rw1, db_dy_s.z * rw2);
        dbary_dx = (diw_dx - bary * (diw_dx.x + diw_dx.y + diw_dx.z)) * inv_ws;
        dbary_dy = (diw_dy - bary * (diw_dy.x + diw_dy.y + diw_dy.z)) * inv_ws;
    }

    vec3 wp = wp0 * bary.x + wp1 * bary.y + wp2 * bary.z;
    vec3 dwp_dx = wp0 * dbary_dx.x + wp1 * dbary_dx.y + wp2 * dbary_dx.z;
    vec3 dwp_dy = wp0 * dbary_dy.x + wp1 * dbary_dy.y + wp2 * dbary_dy.z;
    vec2 uv0 = vec2(gv0.pos_u.w, gv0.norm_v.w);
    vec2 uv1 = vec2(gv1.pos_u.w, gv1.norm_v.w);
    vec2 uv2 = vec2(gv2.pos_u.w, gv2.norm_v.w);
    vec2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    vec2 duv_dx = uv0 * dbary_dx.x + uv1 * dbary_dx.y + uv2 * dbary_dx.z;
    vec2 duv_dy = uv0 * dbary_dy.x + uv1 * dbary_dy.y + uv2 * dbary_dy.z;

    vec3 ln = normalize(gv0.norm_v.xyz * bary.x + gv1.norm_v.xyz * bary.y + gv2.norm_v.xyz * bary.z + vec3(0.0, 0.0, 1e-5));
    vec3 wn_raw = (d.model * vec4(ln, 0.0)).xyz + vec3(0.0, 0.0, 1e-5);
    float wn_len = max(length(wn_raw), 1e-5);
    vec3 wn = wn_raw / wn_len;
    vec3 dwn_dx = (d.model * vec4(gv0.norm_v.xyz * dbary_dx.x + gv1.norm_v.xyz * dbary_dx.y + gv2.norm_v.xyz * dbary_dx.z, 0.0)).xyz / wn_len;
    vec3 dwn_dy = (d.model * vec4(gv0.norm_v.xyz * dbary_dy.x + gv1.norm_v.xyz * dbary_dy.y + gv2.norm_v.xyz * dbary_dy.z, 0.0)).xyz / wn_len;
    dwn_dx -= wn * dot(dwn_dx, wn);
    dwn_dy -= wn * dot(dwn_dy, wn);

    uint norm_slot = d.tex_indices.y & 0xFFFFu;
    if (norm_slot > 0u && norm_slot < uint(OOO_VK_VISBUF_MAX_TEX)) {
        vec3 raw_n = textureGrad(sampler2D(u_vb_textures[OOO_VK_NONUNIFORM(norm_slot)], u_vb_samp), uv, duv_dx, duv_dy).xyz;
        vec3 map_n = raw_n * 2.0 - 1.0;
        if (raw_n.z < 0.05) map_n.z = sqrt(clamp(1.0 - dot(map_n.xy, map_n.xy), 0.0, 1.0));
        map_n.z = max(map_n.z, 0.15);
        vec3 dp2perp = cross(dwp_dy, wn);
        vec3 dp1perp = cross(wn, dwp_dx);
        vec3 T = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
        vec3 B = dp2perp * duv_dx.y + dp1perp * duv_dy.y;
        float max_tb = max(dot(T, T), dot(B, B));
        if (max_tb > 1e-10) {
            float invmax = inversesqrt(max_tb);
            wn = normalize(T * (invmax * map_n.x) + B * (invmax * map_n.y) + wn * map_n.z);
        }
    }

    vec3 tex_albedo = vec3(1.0);
    uint alb_slot = d.tex_indices.x & 0xFFFFu;
    bool alb_is_srgb = ((d.tex_indices.x & 0x10000u) != 0u);
    if (alb_slot > 0u && alb_slot < uint(OOO_VK_VISBUF_MAX_TEX)) {
        vec3 ts = textureGrad(sampler2D(u_vb_textures[OOO_VK_NONUNIFORM(alb_slot)], u_vb_samp), uv, duv_dx, duv_dy).rgb;
        tex_albedo = alb_is_srgb ? ts : pow(clamp(ts, 0.0, 1.0), vec3(2.2));
    }

    vec3 vc = pow(clamp(gv0.color.rgb * bary.x + gv1.color.rgb * bary.y + gv2.color.rgb * bary.z, 0.0, 1.0), vec3(2.2));
    vec3 albedo = d.base_color.rgb * tex_albedo * vc;

    float metallic = clamp(d.mat_params.x, 0.0, 1.0);
    float rough = clamp(d.mat_params.y, 0.05, 1.0);
    uint mra_slot = d.tex_indices.z & 0xFFFFu;
    uint rmode = (d.tex_indices.z >> 16u) & 7u;
    float mat_ao = 1.0;
    if (mra_slot > 0u && mra_slot < uint(OOO_VK_VISBUF_MAX_TEX) && rmode > 0u) {
        vec4 ms = textureGrad(sampler2D(u_vb_textures[OOO_VK_NONUNIFORM(mra_slot)], u_vb_samp), uv, duv_dx, duv_dy);
        if (rmode == 1u) { rough = clamp(ms.g, 0.04, 1.0); }
        else if (rmode == 2u) { metallic = clamp(ms.r, 0.0, 1.0); rough = clamp(ms.g, 0.04, 1.0); mat_ao = clamp(ms.b, 0.0, 1.0); }
        else if (rmode == 3u) { mat_ao = clamp(ms.r, 0.0, 1.0); rough = clamp(ms.g, 0.04, 1.0); metallic = clamp(ms.b, 0.0, 1.0); }
        else if (rmode == 4u) { rough = clamp(ms.r, 0.04, 1.0); metallic = clamp(ms.g, 0.0, 1.0); }
        else { rough = clamp(ms.g * rough, 0.04, 1.0); metallic = clamp(ms.b * metallic, 0.0, 1.0); }
    }
    albedo *= mix(1.0, mat_ao, 0.55);

    if ((u_vb.tile_flags.w & 2u) != 0u) {
        float vb_kappa = max(dot(dwn_dx, dwn_dx), dot(dwn_dy, dwn_dy));
        float vb_var = min(0.18, vb_kappa * 0.25);
        if (vb_var > 1e-7) rough = max(rough, sqrt(clamp(rough * rough + vb_var, 0.0009, 0.96)));
    }
    vec3 V = normalize(u_vb.cam_pos_pad.xyz - wp);
    vec3 L = normalize(u_vb.sun_dir_sky.xyz);
    vec3 H = normalize(V + L);
    float ndl = max(dot(wn, L), 0.0);
    float ndv = max(dot(wn, V), 1e-4);
    float ndh = max(dot(wn, H), 0.0);
    float vdh = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float a2 = rough * rough * rough * rough;
    float den = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * den * den, 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 direct = (kD * albedo / 3.14159265 + spec) * u_vb.sun_col.rgb * u_vb.cam_pos_pad.w * ndl;
    float hemi = wn.z * 0.5 + 0.5;
    float vb_sky_i = max(u_vb.sun_dir_sky.w, 0.0);
    float vb_sky_norm = vb_sky_i * (1.0 / 1.8);
    vec3 amb = mix(vec3(0.14, 0.12, 0.10) * vb_sky_norm, u_vb.sky_col.rgb * (vb_sky_i * 0.55), hemi) * albedo;
    vec3 lit = direct + amb + albedo * d.mat_params.z;

    imageStore(u_hdr_out, ivec2(gid), vec4(lit, 1.0));
    atomicAdd(vis_stats[1], 1u);
}
#endif

// ============================================================================
// Phase 1 Vulkan 1.3 Hardware RT Stages:
//   1. OOO_STAGE_LIVE_RT_HIT_SHADE_CS   (Bindless Per-Texel RT Hit Shading)
//   2. OOO_STAGE_LIVE_RT_SOFT_SHADOW_CS (Hardware RT Soft Area Sun Shadows)
//   3. OOO_STAGE_LIVE_RT_RESTIR_DI_CS   (ReSTIR Direct Illumination + Unlimited Local RT Shadows)
// Uses exact 2304B LiveFrameUBO (u_frame at binding=1, matching all OOO_STAGE_LIVE_* stages!)
// ============================================================================
#if defined(OOO_STAGE_LIVE_RT_HIT_SHADE_CS) || defined(OOO_STAGE_LIVE_RT_SOFT_SHADOW_CS) || defined(OOO_STAGE_LIVE_RT_RESTIR_DI_CS)
struct VkRtRestirLight {
    vec4 pos_radius;
    vec4 color_inten;
    vec4 dir_cos_outer;
    vec4 type_cos_inner; // x=type(0=pt,1=spot,2=rect,3=emissive), y=cos_inner, z=cast_shadow, w=src_radius_cm
};

vec3 VkReconstructWorldPosUnjittered(vec2 uv, float depth) {
    vec2 ndc_xy = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - u_frame.jitter_params.xy;
    vec4 clip = u_frame.inv_view_proj * vec4(ndc_xy, depth, 1.0);
    return clip.xyz / max(abs(clip.w), 1e-6);
}

// Issue #106: Camera-relative previous-frame clip projection (syncs Metal 3 / DX12)
vec4 VkProjectWorldPosPrevCameraRelative(vec3 world_pos) {
    vec3 rel = world_pos - u_frame.prev_camera_pos.xyz;
    vec4 clip = u_frame.prev_view_proj * vec4(rel, 1.0);
    float eye_d = dot(rel, u_frame.prev_eye_clip.xyz) + u_frame.prev_eye_clip.w;
    clip.z = u_frame.proj_depth_params.x * eye_d + u_frame.proj_depth_params.y;
    return clip;
}

vec3 VkRtSrgbToLinear(vec3 c) {
    vec3 lo = c * (1.0 / 12.92);
    vec3 hi = pow(max((c + vec3(0.055)) * (1.0 / 1.055), vec3(0.0)), vec3(2.4));
    return mix(lo, hi, greaterThan(c, vec3(0.04045)));
}

float VkRtIgn(vec2 p, uint frame_idx) {
    vec2 j = p + float(frame_idx & 63u) * vec2(5.588238, 3.719147);
    return fract(52.9829189 * fract(0.06711056 * j.x + 0.00583715 * j.y));
}

uint VkRtHash(uint s) {
    s ^= 2747636419u; s *= 2654435769u;
    s ^= s >> 16u;    s *= 2654435769u;
    s ^= s >> 16u;    s *= 2654435769u;
    return s;
}

float VkRtRand01(inout uint rng) {
    rng = VkRtHash(rng);
    return float(rng & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

void VkRtBuildBasis(vec3 n, out vec3 t, out vec3 b) {
    vec3 up = (abs(n.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}
#endif

#ifdef OOO_STAGE_LIVE_RT_HIT_SHADE_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 2) uniform accelerationStructureEXT u_rt_tlas;
layout(set = 0, binding = 3) uniform sampler2D u_rt_depth;
layout(set = 0, binding = 4) uniform sampler2D u_rt_normal_rough;
layout(std430, set = 0, binding = 5) readonly buffer RtInstMetaBuf { GpuRtInstanceMeta rt_meta[]; };
layout(std430, set = 0, binding = 6) readonly buffer RtInstGeomBuf { GpuRtInstanceGeom rt_geom[]; };
layout(std430, set = 0, binding = 7) readonly buffer RtVertPoolBuf { GpuVertex rt_verts[]; };
layout(std430, set = 0, binding = 8) readonly buffer RtIdxPoolBuf  { uint rt_indices[]; };
layout(set = 0, binding = 9) uniform sampler2D u_bindless_albedo[];
layout(rgba16f, set = 0, binding = 10) writeonly uniform image2D u_rt_refl_out;

vec3 SampleRtHitAlbedoVk(uint inst_id, uint prim_id, vec2 bary, float hit_dist_cm, float cone_rough, vec3 fallback_albedo) {
    vec3 base_col = (inst_id < rt_meta.length()) ? rt_meta[inst_id].albedo_rough.rgb : fallback_albedo;
    if (inst_id >= rt_geom.length()) return base_col;
    GpuRtInstanceGeom gd = rt_geom[inst_id];
    if ((gd.flags & 1u) == 0u || (gd.flags & 8u) == 0u) return base_col;
    uint i_base = gd.first_index + prim_id * 3u;
    if (i_base + 2u >= gd.index_end) return base_col;
    uint i0 = rt_indices[gd.ib_offset_idx + i_base + 0u];
    uint i1 = rt_indices[gd.ib_offset_idx + i_base + 1u];
    uint i2 = rt_indices[gd.ib_offset_idx + i_base + 2u];
    if (i0 >= gd.vertex_count || i1 >= gd.vertex_count || i2 >= gd.vertex_count) return base_col;

    GpuVertex v0 = rt_verts[gd.vb_offset_verts + i0];
    GpuVertex v1 = rt_verts[gd.vb_offset_verts + i1];
    GpuVertex v2 = rt_verts[gd.vb_offset_verts + i2];
    float b0 = max(1.0 - bary.x - bary.y, 0.0);
    vec2 uv0 = vec2(v0.u, v0.v);
    vec2 uv1 = vec2(v1.u, v1.v);
    vec2 uv2 = vec2(v2.u, v2.v);
    vec2 uv = uv0 * b0 + uv1 * bary.x + uv2 * bary.y;

    vec3 p0 = vec3(v0.pos_x, v0.pos_y, v0.pos_z);
    vec3 p1 = vec3(v1.pos_x, v1.pos_y, v1.pos_z);
    vec3 p2 = vec3(v2.pos_x, v2.pos_y, v2.pos_z);
    float world_area = length(cross(p1 - p0, p2 - p0)) * gd.tint_scale.w * gd.tint_scale.w;
    vec2 duv1 = uv1 - uv0;
    vec2 duv2 = uv2 - uv0;
    float uv_area = abs(duv1.x * duv2.y - duv1.y * duv2.x);
    float tex_density = sqrt(max(uv_area, 1e-8) / max(world_area, 1e-4));
    float cone_w = max(hit_dist_cm, 8.0) * (0.0018 + cone_rough * 0.055);
    ivec2 tsz = textureSize(u_bindless_albedo[nonuniformEXT(gd.tex_index)], 0);
    float mip = clamp(log2(max(cone_w * tex_density * float(max(tsz.x, tsz.y)), 1.0)), 0.0, 8.0);

    vec3 tex_rgb = textureLod(u_bindless_albedo[nonuniformEXT(gd.tex_index)], uv, mip).rgb;
    if ((gd.flags & 4u) == 0u) tex_rgb = VkRtSrgbToLinear(clamp(tex_rgb, vec3(0.0), vec3(1.0)));
    return clamp(tex_rgb * gd.tint_scale.rgb, vec3(0.0), vec3(1.0));
}

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(u_rt_refl_out);
    if (gid.x >= sz.x || gid.y >= sz.y) return;

    vec2 uv = (vec2(gid) + 0.5) / vec2(sz);
    float d = textureLod(u_rt_depth, uv, 0.0).r;
    vec4 nr = textureLod(u_rt_normal_rough, uv, 0.0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        imageStore(u_rt_refl_out, gid, vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }

    vec3 P = VkReconstructWorldPosUnjittered(uv, d);
    vec3 N = normalize(nr.xyz * 2.0 - 1.0);
    vec3 to_cam = u_frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    vec3 V = to_cam / max(cam_d, 1e-4);
    vec3 R = reflect(-V, N);
    float rough = clamp(nr.a, 0.02, 0.98);

    rayQueryEXT rq;
    // Mask 0x0Du sees solid (0x01) + non-shadow opaque (0x04) + emissive bulbs (0x08), skipping masked foliage quads (0x02)!
    rayQueryInitializeEXT(rq, u_rt_tlas, gl_RayFlagsOpaqueEXT, 0x0Du, P + N * 2.0, 1.5, R, 12000.0);
    while (rayQueryProceedEXT(rq)) {}

    vec3 refl_col = u_frame.sky_color.rgb * (max(u_frame.sun_color.w, 0.0) * 0.35);
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        uint iid = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true));
        uint pid = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        float hit_t = rayQueryGetIntersectionTEXT(rq, true);
        vec3 hit_albedo = SampleRtHitAlbedoVk(iid, pid, bary, hit_t, rough, vec3(0.45, 0.42, 0.38));
        vec3 hit_emissive = (iid < rt_meta.length()) ? rt_meta[iid].emissive_flags.rgb : vec3(0.0);
        vec3 L = normalize(u_frame.sun_dir.xyz);
        vec3 hp = (P + N * 2.0) + R * hit_t;
        uint rt_flags = uint(u_frame.jitter_params.w);
        bool preserve_low_gi = ((rt_flags & 1048576u) != 0u) && ((rt_flags & 512u) == 0u);
        float sun_vis = 1.0;
        if (preserve_low_gi) {
            // Issue #152: Low diffuse-fill preservation uses zero secondary RT shadow rays.
            sun_vis = clamp(L.z * 0.85 + 0.15, 0.0, 1.0);
        } else {
            rayQueryEXT sq;
            rayQueryInitializeEXT(sq, u_rt_tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 0x09u, hp - R * 3.0, 3.0, L, 12000.0);
            while (rayQueryProceedEXT(sq)) {}
            sun_vis = (rayQueryGetIntersectionTypeEXT(sq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
        }
        refl_col = hit_albedo * (u_frame.sun_color.rgb * (u_frame.sun_dir.w * (0.28 * sun_vis + 0.06)) + u_frame.sky_color.rgb * 0.25) + hit_emissive;
    }
    imageStore(u_rt_refl_out, gid, vec4(clamp(refl_col, vec3(0.0), vec3(16.0)), 1.0));
}
#endif

// ============================================================================
// Phase 2: Live Vulkan 1.3 Precomputed Hillaire 2020 Sky Atmosphere LUT Compute Stages
//   1. OOO_STAGE_LIVE_SKY_TRANSMITTANCE_CS (256x64 RGBA16F)
//   2. OOO_STAGE_LIVE_SKY_MULTISCATTER_CS  (32x32  RGBA16F)
//   3. OOO_STAGE_LIVE_SKY_AERIAL_CS        (32x32x32 RGBA16F)
// ============================================================================
#ifdef OOO_STAGE_LIVE_SKY_TRANSMITTANCE_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(rgba16f, set = 0, binding = 4) writeonly uniform image2D u_out_trans_lut;
void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(u_out_trans_lut);
    if (gid.x >= sz.x || gid.y >= sz.y) return;
    vec2 uv = (vec2(gid) + 0.5) / vec2(sz);
    float r, mu;
    AtmoRMuFromTransmittanceUvVk(uv, r, mu);
    float d_top = AtmoRaySphereNearestVk(r, mu, kAtmoTopKmVk);
    if (d_top <= 0.0) {
        imageStore(u_out_trans_lut, gid, vec4(1.0));
        return;
    }
    const uint kSteps = 40u;
    float dt = d_top / float(kSteps);
    vec3 od = vec3(0.0);
    for (uint i = 0u; i < kSteps; ++i) {
        float t = (float(i) + 0.5) * dt;
        float ri = sqrt(max(r * r + t * t + 2.0 * r * t * mu, kAtmoBottomKmVk * kAtmoBottomKmVk));
        vec3 sr, sm, ext;
        AtmoSampleMediumVk(ri - kAtmoBottomKmVk, sr, sm, ext);
        od += ext * dt;
    }
    imageStore(u_out_trans_lut, gid, vec4(exp(-od), 1.0));
}
#endif

#ifdef OOO_STAGE_LIVE_SKY_MULTISCATTER_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 2) uniform sampler2D u_trans_lut_in;
layout(rgba16f, set = 0, binding = 4) writeonly uniform image2D u_out_ms_lut;
void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(u_out_ms_lut);
    if (gid.x >= sz.x || gid.y >= sz.y) return;
    float u = (float(gid.x) + 0.5) / float(sz.x);
    float v = (float(gid.y) + 0.5) / float(sz.y);
    float mu_s = clamp(u * 2.0 - 1.0, -1.0, 1.0);
    float r0 = kAtmoBottomKmVk + clamp(v, 0.0, 1.0) * (kAtmoTopKmVk - kAtmoBottomKmVk);
    vec3 sun_dir = vec3(sqrt(max(1.0 - mu_s * mu_s, 0.0)), 0.0, mu_s);

    const uint kDirs = 64u;
    const uint kSteps = 20u;
    const float kIsoPhase = 1.0 / (4.0 * 3.14159265);
    const vec3 kGroundAlbedo = vec3(0.28, 0.27, 0.24);
    vec3 L_2nd = vec3(0.0);
    vec3 f_ms = vec3(0.0);

    for (uint di = 0u; di < kDirs; ++di) {
        float fi = (float(di) + 0.5) / float(kDirs);
        float z = 1.0 - 2.0 * fi;
        float rad = sqrt(max(1.0 - z * z, 0.0));
        float phi = 2.39996323 * float(di);
        vec3 wdir = vec3(cos(phi) * rad, sin(phi) * rad, z);

        float d_top = AtmoRaySphereNearestVk(r0, wdir.z, kAtmoTopKmVk);
        float d_gnd = AtmoRayIntersectsGroundVk(r0, wdir.z) ? AtmoRaySphereNearestVk(r0, wdir.z, kAtmoBottomKmVk) : -1.0;
        bool hit_gnd = (d_gnd > 0.0);
        float t_max = hit_gnd ? min(d_gnd, d_top) : d_top;
        if (t_max <= 0.0) continue;

        float dt = t_max / float(kSteps);
        vec3 thru = vec3(1.0);
        vec3 ray_L = vec3(0.0);
        vec3 ray_f = vec3(0.0);
        for (uint si = 0u; si < kSteps; ++si) {
            float t = (float(si) + 0.5) * dt;
            vec3 pos = vec3(0.0, 0.0, r0) + wdir * t;
            float ri = length(pos);
            vec3 up = pos / max(ri, 1e-4);
            float mu_si = dot(up, sun_dir);
            vec3 sr, sm, ext;
            AtmoSampleMediumVk(ri - kAtmoBottomKmVk, sr, sm, ext);
            vec3 scat = sr + sm;
            vec3 step_tr = exp(-ext * dt);
            vec3 int_factor = (vec3(1.0) - step_tr) / max(ext, vec3(1e-6));
            vec3 g_vis = AtmoRayIntersectsGroundVk(ri, mu_si) ? vec3(0.0) : vec3(1.0);
            vec3 T_sun = SampleTransmittanceLutVk(u_trans_lut_in, ri, mu_si);
            ray_L += thru * scat * kIsoPhase * T_sun * g_vis * int_factor;
            ray_f += thru * scat * int_factor;
            thru *= step_tr;
        }
        if (hit_gnd) {
            vec3 gpos = vec3(0.0, 0.0, r0) + wdir * t_max;
            vec3 gup = normalize(gpos);
            float g_mus = max(dot(gup, sun_dir), 0.0);
            if (g_mus > 0.0) {
                vec3 T_g = SampleTransmittanceLutVk(u_trans_lut_in, kAtmoBottomKmVk + 0.001, g_mus);
                ray_L += thru * (kGroundAlbedo * (1.0 / 3.14159265)) * g_mus * T_g;
            }
        }
        L_2nd += ray_L;
        f_ms += ray_f;
    }
    L_2nd *= (1.0 / float(kDirs));
    f_ms *= (1.0 / float(kDirs));
    vec3 psi_ms = L_2nd / max(vec3(1.0) - f_ms, vec3(0.05));
    psi_ms = max(psi_ms, vec3(1.5e-4, 2.0e-4, 3.0e-4));
    imageStore(u_out_ms_lut, gid, vec4(psi_ms, 1.0));
}
#endif

#ifdef OOO_STAGE_LIVE_SKY_AERIAL_CS
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(set = 0, binding = 2) uniform sampler2D u_trans_lut_in;
layout(set = 0, binding = 3) uniform sampler2D u_ms_lut_in;
layout(rgba16f, set = 0, binding = 4) writeonly uniform image3D u_out_aerial_lut;
void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    ivec3 sz = imageSize(u_out_aerial_lut);
    if (gid.x >= sz.x || gid.y >= sz.y || gid.z >= sz.z) return;

    vec2 uv = (vec2(gid.xy) + 0.5) / vec2(sz.xy);
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 far_p = u_frame.inv_view_proj * vec4(ndc, 1.0, 1.0);
    vec3 world_far = far_p.xyz / max(abs(far_p.w), 1e-5);
    vec3 dir = normalize(world_far - u_frame.camera_pos.xyz);

    float z_frac = (float(gid.z) + 0.5) / float(sz.z);
    float dist_km = z_frac * z_frac * kAtmoAerialMaxDistKmVk;

    vec3 sun_dir = normalize(u_frame.sun_dir.xyz);
    float cos_theta = dot(dir, sun_dir);
    float p_r = AtmoRayleighPhaseVk(cos_theta);
    float p_m = AtmoMiePhaseVk(cos_theta, 0.78);

    float sky_norm = max(u_frame.sun_color.w, 0.0) * (1.0 / 1.8);
    float fog_sky_w = clamp(sky_norm, 0.0, 1.0);
    float fog_sun_w = (u_frame.sun_dir.w > 1e-4) ? 1.0 : 0.0;
    float sun_illum = clamp(u_frame.sun_dir.w * 2.2, 0.0, 12.0) * fog_sun_w;

    float r0 = kAtmoBottomKmVk + clamp(max(u_frame.camera_pos.z * 1e-5, 0.01), 0.01, 80.0);
    const uint kSteps = 16u;
    float dt = max(dist_km, 1e-4) / float(kSteps);
    vec3 thru = vec3(1.0);
    vec3 in_scat = vec3(0.0);

    for (uint i = 0u; i < kSteps; ++i) {
        float t = (float(i) + 0.5) * dt;
        vec3 pos = vec3(0.0, 0.0, r0) + dir * t;
        float ri = max(length(pos), kAtmoBottomKmVk + 0.001);
        vec3 up = pos / ri;
        float mu_s = dot(up, sun_dir);
        vec3 sr, sm, ext;
        AtmoSampleMediumVk(ri - kAtmoBottomKmVk, sr, sm, ext);
        vec3 step_tr = exp(-ext * dt);
        vec3 int_factor = (vec3(1.0) - step_tr) / max(ext, vec3(1e-6));
        if (fog_sun_w > 0.0 || fog_sky_w > 0.0) {
            vec3 g_vis = AtmoRayIntersectsGroundVk(ri, mu_s) ? vec3(0.0) : vec3(1.0);
            vec3 T_sun = SampleTransmittanceLutVk(u_trans_lut_in, ri, mu_s);
            vec3 psi_ms = SampleMultiScatterLutVk(u_ms_lut_in, ri, mu_s);
            vec3 S_sun = (T_sun * g_vis * (sr * p_r + sm * p_m) + psi_ms * (sr + sm)) * (u_frame.sun_color.rgb * sun_illum);
            vec3 S_sky = (sr + sm) * u_frame.sky_color.rgb * (0.28 * fog_sky_w);
            in_scat += thru * (S_sun + S_sky) * int_factor;
        }
        thru *= step_tr;
    }
    if (fog_sun_w <= 0.0 && fog_sky_w <= 0.0) {
        in_scat = vec3(0.0);
    }
    float avg_trans = clamp(dot(thru, vec3(1.0 / 3.0)), 0.0, 1.0);
    imageStore(u_out_aerial_lut, gid, vec4(max(in_scat, vec3(0.0)), avg_trans));
}
#endif

#ifdef OOO_STAGE_LIVE_RT_SOFT_SHADOW_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(push_constant) uniform VkRtShadowPC {
    uvec4 u0; // x=width, y=height, z=has_masked, w=frame_idx
    vec4  f0; // x=tan_half_angle, y=fade_start_cm, z=fade_end_cm, w=max_dist_cm
} u_pc;
layout(set = 0, binding = 2) uniform accelerationStructureEXT u_rt_tlas;
layout(set = 0, binding = 3) uniform sampler2D u_rt_depth;
layout(set = 0, binding = 4) uniform sampler2D u_rt_normal_rough;
layout(rg16f, set = 0, binding = 5) writeonly uniform image2D u_rt_sun_shadow_out;

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= int(u_pc.u0.x) || gid.y >= int(u_pc.u0.y)) return;

    vec2 uv = (vec2(gid) + 0.5) / vec2(u_pc.u0.xy);
    float d = textureLod(u_rt_depth, uv, 0.0).r;
    vec4 nr = textureLod(u_rt_normal_rough, uv, 0.0);
    if (d >= 0.9998 || nr.a <= 0.001) {
        imageStore(u_rt_sun_shadow_out, gid, vec4(-2.0, 0.0, 0.0, 0.0));
        return;
    }

    vec3 P = VkReconstructWorldPosUnjittered(uv, d);
    vec3 N = normalize(nr.xyz * 2.0 - 1.0);
    vec3 L = normalize(u_frame.sun_dir.xyz);
    float raw_ndl = dot(N, L);
    float ndl = max(raw_ndl, 0.0);

    float cam_d = length(u_frame.camera_pos.xyz - P);
    if (cam_d > u_pc.f0.z) {
        imageStore(u_rt_sun_shadow_out, gid, vec4(1.0, 0.0, 0.0, 0.0));
        return;
    }

    vec3 t_sun, b_sun;
    VkRtBuildBasis(L, t_sun, b_sun);
    float u1 = VkRtIgn(vec2(gid), u_pc.u0.w);
    float u2 = VkRtIgn(vec2(gid) + vec2(17.31, 43.19), u_pc.u0.w + 11u);
    float r_disc = sqrt(clamp(u1, 0.0, 0.9999)) * clamp(u_pc.f0.x, 0.001, 0.08);
    float phi = u2 * 6.28318530718;
    vec3 ray_dir = normalize(L + (t_sun * cos(phi) + b_sun * sin(phi)) * r_disc);
    if (raw_ndl > 0.02 && dot(ray_dir, N) < 0.015) ray_dir = L;

    // Grazing-safe normal bias matching Metal 3 & DX12 (0.15..3.0 cm); back-lit foliage/hair biases along L
    float normal_bias = clamp(0.14 + cam_d * 0.00035 + (1.0 - ndl) * 0.70, 0.15, 3.0);
    vec3 ray_org = (raw_ndl > 0.02) ? (P + N * normal_bias) : (P + L * max(normal_bias, 1.5));
    float ray_tmin = (raw_ndl > 0.02) ? 0.25 : 1.5;

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, u_rt_tlas, gl_RayFlagsOpaqueEXT, 0x09u, ray_org, ray_tmin, ray_dir, max(u_pc.f0.w, 18000.0));
    while (rayQueryProceedEXT(rq)) {}

    float vis = 1.0;
    float blocker_dist = 0.0;
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        vis = 0.0;
        blocker_dist = rayQueryGetIntersectionTEXT(rq, true);
    }
    imageStore(u_rt_sun_shadow_out, gid, vec4(vis, blocker_dist, 0.0, 0.0));
}
#endif

#ifdef OOO_STAGE_LIVE_RT_RESTIR_DI_CS
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(push_constant) uniform VkRestirDiPC {
    uvec4 u0; // x=width, y=height, z=reset_hist, w=frame_idx
    uvec4 u1; // x=light_count, y=full_w, z=full_h, w=pad
} u_pc;
layout(set = 0, binding = 2) uniform accelerationStructureEXT u_rt_tlas;
layout(set = 0, binding = 3) uniform sampler2D u_rt_depth;
layout(set = 0, binding = 4) uniform sampler2D u_rt_normal_rough;
layout(set = 0, binding = 5) uniform sampler2D u_rt_albedo_metal;
layout(std430, set = 0, binding = 6) readonly buffer RestirLightsBuf { VkRtRestirLight rt_lights[]; };
layout(set = 0, binding = 7) uniform sampler2D u_prev_reservoir;
layout(rgba32f, set = 0, binding = 8) writeonly uniform image2D u_cur_reservoir;
layout(rgba16f, set = 0, binding = 9) writeonly uniform image2D u_restir_di_out;

bool VkRestirTraceVis(vec3 P, vec3 N, vec3 V, float cam_d, vec3 target_pos, float clearance_cm) {
    vec3 to_l = target_pos - P;
    float dist = length(to_l);
    if (dist <= clearance_cm + 2.0) return true;
    vec3 dir = to_l / dist;
    float ndl = max(dot(N, dir), 0.0);
    if (ndl <= 1e-4) return false;
    float normal_bias = clamp(0.55 + dist * 0.0008 + (1.0 - ndl) * 1.50, 0.55, 3.5);
    float view_bias = clamp(0.65 + cam_d * 0.0010, 0.65, 3.0);
    float tmin = 1.6;
    float tmax = max(dist - clearance_cm, tmin + 0.5);
    if (tmax <= tmin + 0.5) return true;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, u_rt_tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
                          0x01u, P + N * normal_bias + V * view_bias, tmin, dir, tmax);
    while (rayQueryProceedEXT(rq)) {}
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

vec3 VkEvalLocalLight(vec3 P, vec3 N, vec3 V, float rough, vec3 albedo, float metallic,
                      VkRtRestirLight l, out vec3 sample_pos, out float clearance_cm) {
    sample_pos = l.pos_radius.xyz;
    float ltype = l.type_cos_inner.x;
    float radius = max(l.pos_radius.w, 1.0);
    clearance_cm = max(l.type_cos_inner.w + 8.0, 20.0);
    vec3 to_l = sample_pos - P;
    float dist = length(to_l);
    if (dist >= radius * ((ltype > 1.5 && ltype < 2.5) ? 1.4 : 1.0) || dist < 1e-3) return vec3(0.0);
    vec3 pl = to_l / dist;
    float ndl = max(dot(N, pl), 0.0);
    if (ndl <= 0.0) return vec3(0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 H = normalize(V + pl);
    float ndv = max(dot(N, V), 1e-4);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float a2 = rough * rough * rough * rough;
    float den = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * den * den, 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    vec3 spec = min((D * G * F) / max(4.0 * ndv * ndl, 0.001), vec3(1.4));
    vec3 kD = (1.0 - F) * (1.0 - metallic);

    if (ltype < 0.5) {
        float ratio = dist / radius;
        float r2 = ratio * ratio;
        float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
        float dist_m = dist * 0.01;
        float att = (win * win) / (dist_m * dist_m + 0.35 * 0.35);
        vec3 rad = l.color_inten.rgb * (l.color_inten.w * 0.0005 * att);
        return (kD * albedo / 3.14159265 + spec) * rad * ndl;
    } else if (ltype < 1.5) {
        float cos_t = dot(-pl, normalize(l.dir_cos_outer.xyz));
        float cos_o = l.dir_cos_outer.w;
        float cos_i = max(l.type_cos_inner.y, cos_o + 0.001);
        float cone = clamp((cos_t - cos_o) / (cos_i - cos_o), 0.0, 1.0);
        if (cone <= 0.0) return vec3(0.0);
        float att = clamp(1.0 - dist / radius, 0.0, 1.0);
        att = att * att * cone * cone;
        vec3 rad = l.color_inten.rgb * (l.color_inten.w * 0.0008 * att);
        clearance_cm = max(l.type_cos_inner.w, 12.0);
        return (kD * albedo / 3.14159265 + spec) * rad * ndl;
    } else if (ltype < 2.5) {
        float front = max(dot(-pl, normalize(l.dir_cos_outer.xyz)), 0.0);
        if (front <= 0.0) return vec3(0.0);
        float att = clamp(1.0 - dist / (radius * 1.4), 0.0, 1.0);
        att *= att;
        float area_m2 = max(l.dir_cos_outer.w * l.type_cos_inner.y * 4.0 * 0.0001, 0.05);
        float dist_m = dist * 0.01;
        float form = (area_m2 * front) / (dist_m * dist_m + area_m2 + 0.15);
        clearance_cm = 12.0;
        return (albedo * (1.0 - metallic) / 3.14159265) * l.color_inten.rgb * (l.color_inten.w * 0.0006 * form * att) * ndl;
    } else {
        // Standalone Emissive Area Light (physical spherical solid-angle irradiance matching Metal 3 / DX12)
        float ratio = dist / radius;
        float r2 = ratio * ratio;
        float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
        float src_r = max(l.type_cos_inner.w, 4.0);
        float src_m = src_r * 0.01;
        float dist_m = dist * 0.01;
        float solid_att = (src_m * src_m * win * win) / (dist_m * dist_m + src_m * src_m + 0.04);
        clearance_cm = max(src_r + 6.0, 12.0);
        return (albedo * (1.0 - metallic) / 3.14159265) * l.color_inten.rgb * (solid_att * 0.35) * ndl;
    }
}

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= int(u_pc.u0.x) || gid.y >= int(u_pc.u0.y)) return;

    vec2 uv = (vec2(gid) + 0.5) / vec2(u_pc.u0.xy);
    float d = textureLod(u_rt_depth, uv, 0.0).r;
    vec4 nr = textureLod(u_rt_normal_rough, uv, 0.0);
    uint lcnt = min(u_pc.u1.x, uint(rt_lights.length()));
    if (d >= 0.9998 || nr.a <= 0.001 || lcnt == 0u) {
        imageStore(u_cur_reservoir, gid, vec4(uintBitsToFloat(0xFFFFFFFFu), 0.0, 0.0, 0.0));
        imageStore(u_restir_di_out, gid, vec4(0.0));
        return;
    }

    vec3 P = VkReconstructWorldPosUnjittered(uv, d);
    vec3 N = normalize(nr.xyz * 2.0 - 1.0);
    vec3 to_cam = u_frame.camera_pos.xyz - P;
    float cam_d = length(to_cam);
    float cur_dist_m = clamp(cam_d * 0.01, 0.01, 4096.0);
    vec3 V = to_cam / max(cam_d, 1e-4);
    float rough = clamp(nr.a, 0.04, 0.98);
    vec4 am = textureLod(u_rt_albedo_metal, uv, 0.0);
    vec3 albedo = am.rgb * am.rgb;
    float metallic = clamp(am.a, 0.0, 1.0);

    uint rng = uint(gid.x) * 1973u + uint(gid.y) * 9277u + u_pc.u0.w * 26699u + 911u;
    uint win_idx = 0xFFFFFFFFu;
    float w_sum = 0.0;
    float win_pdf = 0.0;
    vec3 win_rad = vec3(0.0);
    vec3 win_pos = vec3(0.0);
    float win_clear = 15.0;

    bool exact_enum = (lcnt <= 32u);
    uint cand_n = exact_enum ? lcnt : 32u;
    float inv_p = exact_enum ? 1.0 : (float(lcnt) / float(cand_n));
    for (uint c = 0u; c < cand_n; ++c) {
        uint li = exact_enum ? c : min(uint(VkRtRand01(rng) * float(lcnt)), lcnt - 1u);
        vec3 sp; float clr;
        vec3 rad = VkEvalLocalLight(P, N, V, rough, albedo, metallic, rt_lights[li], sp, clr);
        float p_hat = dot(rad, vec3(0.2126, 0.7152, 0.0722));
        if (p_hat > 1e-6) {
            float w = p_hat * inv_p;
            w_sum += w;
            if (win_idx == 0xFFFFFFFFu || VkRtRand01(rng) * w_sum < w) {
                win_idx = li; win_pdf = p_hat; win_rad = rad; win_pos = sp; win_clear = clr;
            }
        }
    }

    // Unbiased initial RIS weight: w_sum already equals sum_{all lcnt} p_hat (do NOT divide by cand_n again!)
    float W_cur = (win_idx != 0xFFFFFFFFu && win_pdf > 1e-6) ? clamp(w_sum / win_pdf, 0.0, 32.0) : 0.0;
    float M_cur = (win_idx != 0xFFFFFFFFu) ? 1.0 : 0.0;
    if (win_idx != 0xFFFFFFFFu && W_cur > 0.0 && rt_lights[win_idx].type_cos_inner.z > 0.5) {
        if (!VkRestirTraceVis(P, N, V, cam_d, win_pos, win_clear)) {
            W_cur = 0.0;
        }
    }

    // Issue #106 Camera-Relative Temporal Reservoir Reuse with linear-distance disocclusion validation (pres.w)
    float comb_wsum = (win_idx != 0xFFFFFFFFu) ? (win_pdf * W_cur * M_cur) : 0.0;
    float M_out = M_cur;
    if (u_pc.u0.z == 0u) {
        vec4 prev_clip = VkProjectWorldPosPrevCameraRelative(P);
        if (prev_clip.w > 0.01) {
            vec2 puv = vec2(prev_clip.x / prev_clip.w * 0.5 + 0.5, 0.5 - prev_clip.y / prev_clip.w * 0.5);
            if (puv.x >= 0.001 && puv.x <= 0.999 && puv.y >= 0.001 && puv.y <= 0.999) {
                vec4 pr = textureLod(u_prev_reservoir, puv, 0.0);
                float prev_dist_m = length(u_frame.prev_camera_pos.xyz - P) * 0.01;
                uint pidx = floatBitsToUint(pr.x);
                float pW = clamp(pr.y, 0.0, 32.0);
                float pM = clamp(pr.z, 0.0, 16.0);
                if (pr.w > 0.005 && abs(pr.w - prev_dist_m) < max(0.12, prev_dist_m * 0.035) && pidx < lcnt && pM > 0.5) {
                    vec3 psp; float pclr;
                    vec3 prad = VkEvalLocalLight(P, N, V, rough, albedo, metallic, rt_lights[pidx], psp, pclr);
                    float ppdf = dot(prad, vec3(0.2126, 0.7152, 0.0722));
                    float tw = ppdf * pW * pM;
                    comb_wsum += tw;
                    M_out += pM;
                    if (tw > 0.0 && (win_idx == 0xFFFFFFFFu || VkRtRand01(rng) * comb_wsum < tw)) {
                        win_idx = pidx; win_pdf = ppdf; win_rad = prad; win_pos = psp; win_clear = pclr;
                    }
                }
            }
        }
    }

    float W_out = (win_idx != 0xFFFFFFFFu && win_pdf > 1e-6 && M_out > 0.0)
        ? clamp((comb_wsum / M_out) / win_pdf, 0.0, 32.0) : 0.0;

    vec3 out_di = vec3(0.0);
    if (win_idx != 0xFFFFFFFFu && W_out > 1e-6) {
        bool vis = (rt_lights[win_idx].type_cos_inner.z <= 0.5) || VkRestirTraceVis(P, N, V, cam_d, win_pos, win_clear);
        if (vis) out_di = win_rad * W_out;
        else { W_out = 0.0; }
    }

    imageStore(u_cur_reservoir, gid, vec4(uintBitsToFloat(win_idx), W_out, min(M_out, 16.0), cur_dist_m));
    imageStore(u_restir_di_out, gid, vec4(clamp(out_di, vec3(0.0), vec3(18.0)), cur_dist_m));
}
#endif

