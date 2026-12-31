#include "ooovio/vio_meshlet.h"
#include "ooovio/bvh.h"
#include "ooovio/rhi.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ inline void cross3_dev(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ inline float dot3_dev(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ inline float len3_dev(const float v[3]) {
    return sqrtf(dot3_dev(v, v));
}

// ============================================================================
// Kernel 1: VioMeshlet Parallel GPU Frustum + Normal-Cone + LOD DAG Culling
// ============================================================================
__global__ void cull_meshlets_kernel(
    const ooovio::FVioMeshlet* __restrict__ meshlets,
    uint32_t meshlet_count,
    const ooovio::GpuMat4* __restrict__ world_matrix,
    const float* __restrict__ frustum_planes,
    float cam_x, float cam_y, float cam_z,
    float screen_error_threshold_px,
    float proj_factor,
    uint32_t* __restrict__ out_visible_indices,
    uint32_t* __restrict__ out_visible_count,
    uint32_t* __restrict__ out_cull_counters)
{
    const uint32_t mid = blockIdx.x * blockDim.x + threadIdx.x;
    if (mid >= meshlet_count) return;

    const ooovio::FVioMeshlet m = meshlets[mid];
    const ooovio::GpuMat4 W = *world_matrix;

    // Column vectors of column-major 4x4 model matrix
    const float c0[3] = {W.m[0],  W.m[1],  W.m[2]};
    const float c1[3] = {W.m[4],  W.m[5],  W.m[6]};
    const float c2[3] = {W.m[8],  W.m[9],  W.m[10]};
    const float c3[3] = {W.m[12], W.m[13], W.m[14]};

    const float wc[3] = {
        c0[0] * m.bound_center[0] + c1[0] * m.bound_center[1] + c2[0] * m.bound_center[2] + c3[0],
        c0[1] * m.bound_center[0] + c1[1] * m.bound_center[1] + c2[1] * m.bound_center[2] + c3[1],
        c0[2] * m.bound_center[0] + c1[2] * m.bound_center[1] + c2[2] * m.bound_center[2] + c3[2]
    };

    const float sx = len3_dev(c0);
    const float sy = len3_dev(c1);
    const float sz = len3_dev(c2);
    const float max_scale = fmaxf(sx, fmaxf(sy, sz));
    const float world_radius = m.bound_radius * max_scale;

    const float dvec[3] = {wc[0] - cam_x, wc[1] - cam_y, wc[2] - cam_z};
    const float dist_to_center = len3_dev(dvec);
    const float effective_dist = fmaxf(1e-3f, dist_to_center - world_radius);

    // 1. Screen-space LOD DAG cut test
    const float proj_lod = (m.lod_error <= 0.f) ? 0.f
        : (m.lod_error >= 1e29f ? 1e30f : (m.lod_error * max_scale / effective_dist) * proj_factor);
    const float proj_parent = (m.parent_error <= 0.f) ? 0.f
        : (m.parent_error >= 1e29f ? 1e30f : (m.parent_error * max_scale / effective_dist) * proj_factor);

    if (!(proj_lod <= screen_error_threshold_px && screen_error_threshold_px < proj_parent)) {
        if (out_cull_counters) atomicAdd(&out_cull_counters[2], 1u);
        return;
    }

    // 2. World-space 6-plane frustum sphere test
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const float nx = frustum_planes[p * 4 + 0];
        const float ny = frustum_planes[p * 4 + 1];
        const float nz = frustum_planes[p * 4 + 2];
        const float pd = frustum_planes[p * 4 + 3];
        const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
        const float sdist = nx * wc[0] + ny * wc[1] + nz * wc[2] + pd;
        if (sdist < -world_radius * nlen) {
            if (out_cull_counters) atomicAdd(&out_cull_counters[0], 1u);
            return;
        }
    }

    // 3. Conservative normal-cone backface culling (cofactor handles non-uniform scale & mirroring)
    if (m.cone_cutoff < 1.0f && dist_to_center > world_radius && dist_to_center > 1e-5f) {
        float cof0[3], cof1[3], cof2[3];
        cross3_dev(c1, c2, cof0);
        cross3_dev(c2, c0, cof1);
        cross3_dev(c0, c1, cof2);

        float world_axis[3] = {
            cof0[0] * m.cone_axis[0] + cof1[0] * m.cone_axis[1] + cof2[0] * m.cone_axis[2],
            cof0[1] * m.cone_axis[0] + cof1[1] * m.cone_axis[1] + cof2[1] * m.cone_axis[2],
            cof0[2] * m.cone_axis[0] + cof1[2] * m.cone_axis[1] + cof2[2] * m.cone_axis[2]
        };
        const float alen = len3_dev(world_axis);
        if (alen > 1e-7f) {
            const float inv_a = 1.f / alen;
            world_axis[0] *= inv_a;
            world_axis[1] *= inv_a;
            world_axis[2] *= inv_a;

            const float ndotv = dot3_dev(dvec, world_axis) / dist_to_center;
            if (ndotv >= m.cone_cutoff + (world_radius / dist_to_center)) {
                if (out_cull_counters) atomicAdd(&out_cull_counters[1], 1u);
                return;
            }
        }
    }

    const uint32_t slot = atomicAdd(out_visible_count, 1u);
    out_visible_indices[slot] = mid;
}

// ============================================================================
// Kernel 2: VioGI Parallel 1-Bounce Hemisphere Fibonacci-Lattice Probe Tracing
// ============================================================================
__device__ inline bool gi_intersect_aabb(const float orig[3], const float dir[3], const float inv_dir[3],
                                         float max_t, const float bmin[3], const float bmax[3],
                                         float& out_tmin) {
    const float kPad = 1e-3f;
    float tmin = 0.f;
    float tmax = max_t;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        const float lo = bmin[a] - kPad;
        const float hi = bmax[a] + kPad;
        if (fabsf(dir[a]) < 1e-12f) {
            if (orig[a] < lo || orig[a] > hi) return false;
            continue;
        }
        float t0 = (lo - orig[a]) * inv_dir[a];
        float t1 = (hi - orig[a]) * inv_dir[a];
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
        tmin = fmaxf(tmin, t0);
        tmax = fminf(tmax, t1);
        if (tmax < tmin) return false;
    }
    out_tmin = tmin;
    return true;
}

__device__ inline bool gi_intersect_tri(const float o[3], const float d[3], float max_t,
                                        const ooovio::BVHTriangle& tri,
                                        float& out_t, float out_n[3]) {
    const float e1[3] = {tri.v1[0] - tri.v0[0], tri.v1[1] - tri.v0[1], tri.v1[2] - tri.v0[2]};
    const float e2[3] = {tri.v2[0] - tri.v0[0], tri.v2[1] - tri.v0[1], tri.v2[2] - tri.v0[2]};
    float h[3];
    cross3_dev(d, e2, h);
    const float det = dot3_dev(e1, h);
    if (fabsf(det) < 1e-10f) return false;
    const float inv_det = 1.f / det;
    const float s[3] = {o[0] - tri.v0[0], o[1] - tri.v0[1], o[2] - tri.v0[2]};
    const float u = dot3_dev(s, h) * inv_det;
    if (u < -1e-5f || u > 1.f + 1e-5f) return false;
    float q[3];
    cross3_dev(s, e1, q);
    const float v = dot3_dev(d, q) * inv_det;
    if (v < -1e-5f || u + v > 1.f + 1e-5f) return false;
    const float t = dot3_dev(e2, q) * inv_det;
    if (t < 0.f || t > max_t) return false;

    out_t = t;
    float n[3];
    cross3_dev(e1, e2, n);
    const float nlen = len3_dev(n);
    if (nlen > 1e-7f) {
        const float inv_n = 1.f / nlen;
        n[0] *= inv_n; n[1] *= inv_n; n[2] *= inv_n;
    } else {
        n[0] = 0.f; n[1] = 0.f; n[2] = 1.f;
    }
    if (dot3_dev(n, d) > 0.f) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
    }
    out_n[0] = n[0]; out_n[1] = n[1]; out_n[2] = n[2];
    return true;
}

__device__ inline bool gi_trace_closest(const ooovio::BVHNode* __restrict__ nodes,
                                        uint32_t node_count,
                                        const ooovio::BVHTriangle* __restrict__ tris,
                                        const uint32_t* __restrict__ tri_indices,
                                        const float o[3], const float d[3], float max_t,
                                        float& out_t, float out_n[3], uint32_t& out_sec) {
    if (node_count == 0) return false;

    const float inv_d[3] = {
        fabsf(d[0]) > 1e-12f ? 1.f / d[0] : 0.f,
        fabsf(d[1]) > 1e-12f ? 1.f / d[1] : 0.f,
        fabsf(d[2]) > 1e-12f ? 1.f / d[2] : 0.f
    };

    float best_t = max_t;
    bool hit_any = false;
    float tmin = 0.f;

    if (!gi_intersect_aabb(o, d, inv_d, best_t, nodes[0].bmin, nodes[0].bmax, tmin)) {
        return false;
    }

    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        const ooovio::BVHNode node = nodes[stack[--sp]];
        if (node.count > 0u) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const uint32_t tid = tri_indices[node.left_or_first + i];
                float t = 0.f;
                float n[3];
                if (gi_intersect_tri(o, d, best_t, tris[tid], t, n)) {
                    best_t = t;
                    out_n[0] = n[0]; out_n[1] = n[1]; out_n[2] = n[2];
                    out_sec = tris[tid].section_index;
                    hit_any = true;
                }
            }
        } else {
            const uint32_t l = node.left_or_first;
            const uint32_t r = l + 1u;
            float tl = 0.f, tr = 0.f;
            const bool hl = (l < node_count) && gi_intersect_aabb(o, d, inv_d, best_t, nodes[l].bmin, nodes[l].bmax, tl);
            const bool hr = (r < node_count) && gi_intersect_aabb(o, d, inv_d, best_t, nodes[r].bmin, nodes[r].bmax, tr);
            if (hl && hr) {
                if (sp <= 62) {
                    if (tl < tr) { stack[sp++] = r; stack[sp++] = l; }
                    else         { stack[sp++] = l; stack[sp++] = r; }
                }
            } else if (hl && sp < 64) {
                stack[sp++] = l;
            } else if (hr && sp < 64) {
                stack[sp++] = r;
            }
        }
    }

    if (hit_any) {
        out_t = best_t;
    }
    return hit_any;
}

__device__ inline bool gi_trace_any_hit(const ooovio::BVHNode* __restrict__ nodes,
                                        uint32_t node_count,
                                        const ooovio::BVHTriangle* __restrict__ tris,
                                        const uint32_t* __restrict__ tri_indices,
                                        const float o[3], const float d[3], float max_t) {
    if (node_count == 0) return false;

    const float inv_d[3] = {
        fabsf(d[0]) > 1e-12f ? 1.f / d[0] : 0.f,
        fabsf(d[1]) > 1e-12f ? 1.f / d[1] : 0.f,
        fabsf(d[2]) > 1e-12f ? 1.f / d[2] : 0.f
    };

    float tmin = 0.f;
    if (!gi_intersect_aabb(o, d, inv_d, max_t, nodes[0].bmin, nodes[0].bmax, tmin)) {
        return false;
    }

    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        const ooovio::BVHNode node = nodes[stack[--sp]];
        if (node.count > 0u) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const uint32_t tid = tri_indices[node.left_or_first + i];
                float t = 0.f, n[3];
                if (gi_intersect_tri(o, d, max_t, tris[tid], t, n)) {
                    return true;
                }
            }
        } else {
            const uint32_t l = node.left_or_first;
            const uint32_t r = l + 1u;
            float tl = 0.f, tr = 0.f;
            const bool hl = (l < node_count) && gi_intersect_aabb(o, d, inv_d, max_t, nodes[l].bmin, nodes[l].bmax, tl);
            const bool hr = (r < node_count) && gi_intersect_aabb(o, d, inv_d, max_t, nodes[r].bmin, nodes[r].bmax, tr);
            if (hl && sp < 64) stack[sp++] = l;
            if (hr && sp < 64) stack[sp++] = r;
        }
    }
    return false;
}

__global__ void gi_probe_trace_kernel(
    const ooovio::BVHNode* __restrict__ nodes,
    uint32_t node_count,
    const ooovio::BVHTriangle* __restrict__ tris,
    const uint32_t* __restrict__ tri_indices,
    const float* __restrict__ section_albedos,
    uint32_t section_count,
    const float* __restrict__ probe_positions,
    const float* __restrict__ probe_normals,
    uint32_t probe_count,
    uint32_t rays_per_probe,
    float max_trace_dist,
    float sun_dx, float sun_dy, float sun_dz,
    float sun_r, float sun_g, float sun_b,
    float sky_zr, float sky_zg, float sky_zb,
    float sky_hr, float sky_hg, float sky_hb,
    float* __restrict__ out_irradiance,
    float* __restrict__ out_sky_visibility)
{
    const uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= probe_count) return;

    const float pos[3] = {
        probe_positions[pid * 3 + 0],
        probe_positions[pid * 3 + 1],
        probe_positions[pid * 3 + 2]
    };

    float N[3] = {0.f, 0.f, 1.f};
    if (probe_normals) {
        N[0] = probe_normals[pid * 3 + 0];
        N[1] = probe_normals[pid * 3 + 1];
        N[2] = probe_normals[pid * 3 + 2];
        const float nlen = len3_dev(N);
        if (nlen > 1e-6f) {
            N[0] /= nlen; N[1] /= nlen; N[2] /= nlen;
        } else {
            N[0] = 0.f; N[1] = 0.f; N[2] = 1.f;
        }
    }

    // Orthonormal tangent basis (T, B, N)
    const float up[3] = {
        (fabsf(N[2]) < 0.99f) ? 0.f : 1.f,
        0.f,
        (fabsf(N[2]) < 0.99f) ? 1.f : 0.f
    };
    float T[3], B[3];
    cross3_dev(up, N, T);
    const float tlen = len3_dev(T);
    if (tlen > 1e-6f) { T[0] /= tlen; T[1] /= tlen; T[2] /= tlen; }
    cross3_dev(N, T, B);

    const float sun_dir[3] = {sun_dx, sun_dy, sun_dz};
    const float origin[3] = {
        pos[0] + N[0] * 1e-2f,
        pos[1] + N[1] * 1e-2f,
        pos[2] + N[2] * 1e-2f
    };

    const float kGoldenAngle = 2.39996322972865332f;
    const float kInvPi = 0.31830988618379067f;

    float irrad[3] = {0.f, 0.f, 0.f};
    float sky_hits = 0.f;

    for (uint32_t s = 0; s < rays_per_probe; ++s) {
        // Hemisphere Fibonacci lattice sample
        const float cos_theta = (static_cast<float>(s) + 0.5f) / static_cast<float>(rays_per_probe);
        const float sin_theta = sqrtf(fmaxf(0.f, 1.f - cos_theta * cos_theta));
        const float phi = static_cast<float>(s) * kGoldenAngle;
        const float lx = sin_theta * cosf(phi);
        const float ly = sin_theta * sinf(phi);
        const float lz = cos_theta;

        const float dir[3] = {
            T[0] * lx + B[0] * ly + N[0] * lz,
            T[1] * lx + B[1] * ly + N[1] * lz,
            T[2] * lx + B[2] * ly + N[2] * lz
        };

        float hit_t = max_trace_dist;
        float hit_n[3] = {0.f, 0.f, 1.f};
        uint32_t hit_sec = 0u;

        if (!gi_trace_closest(nodes, node_count, tris, tri_indices, origin, dir, max_trace_dist,
                              hit_t, hit_n, hit_sec)) {
            // Sky radiance gradient (horizon -> zenith)
            const float elev = sqrtf(fmaxf(0.f, dir[2]));
            const float sr = sky_hr + (sky_zr - sky_hr) * elev;
            const float sg = sky_hg + (sky_zg - sky_hg) * elev;
            const float sb = sky_hb + (sky_zb - sky_hb) * elev;
            irrad[0] += sr * cos_theta;
            irrad[1] += sg * cos_theta;
            irrad[2] += sb * cos_theta;
            sky_hits += 1.f;
        } else {
            // 1-bounce diffuse surface radiance: direct sun (shadowed) + hemisphere sky fill
            float albedo[3] = {0.5f, 0.5f, 0.5f};
            if (section_albedos && hit_sec < section_count) {
                albedo[0] = section_albedos[hit_sec * 3 + 0];
                albedo[1] = section_albedos[hit_sec * 3 + 1];
                albedo[2] = section_albedos[hit_sec * 3 + 2];
            }

            const float hit_pos[3] = {
                origin[0] + dir[0] * hit_t + hit_n[0] * 1e-2f,
                origin[1] + dir[1] * hit_t + hit_n[1] * 1e-2f,
                origin[2] + dir[2] * hit_t + hit_n[2] * 1e-2f
            };

            const float ndotl = fmaxf(0.f, dot3_dev(hit_n, sun_dir));
            float sun_vis = 0.f;
            if (ndotl > 0.f) {
                sun_vis = gi_trace_any_hit(nodes, node_count, tris, tri_indices,
                                           hit_pos, sun_dir, max_trace_dist) ? 0.f : 1.f;
            }

            const float hemi = 0.5f * (1.f + fmaxf(0.f, hit_n[2]));
            const float bounce_r = albedo[0] * (sun_r * ndotl * sun_vis * kInvPi + sky_hr * hemi * 0.25f);
            const float bounce_g = albedo[1] * (sun_g * ndotl * sun_vis * kInvPi + sky_hg * hemi * 0.25f);
            const float bounce_b = albedo[2] * (sun_b * ndotl * sun_vis * kInvPi + sky_hb * hemi * 0.25f);

            irrad[0] += bounce_r * cos_theta;
            irrad[1] += bounce_g * cos_theta;
            irrad[2] += bounce_b * cos_theta;
        }
    }

    // Normalized Lambertian hemisphere integral: (2*pi / N) / pi = 2 / N
    const float norm_scale = 2.f / static_cast<float>(rays_per_probe);
    out_irradiance[pid * 3 + 0] = irrad[0] * norm_scale;
    out_irradiance[pid * 3 + 1] = irrad[1] * norm_scale;
    out_irradiance[pid * 3 + 2] = irrad[2] * norm_scale;

    if (out_sky_visibility) {
        out_sky_visibility[pid] = sky_hits / static_cast<float>(rays_per_probe);
    }
}

} // namespace

extern "C" int ooovio_cuda_cull_meshlets(
    const ooovio::FVioMeshlet* d_meshlets,
    uint32_t meshlet_count,
    const ooovio::GpuMat4* d_world_matrix,
    const float* d_frustum_planes,
    const float camera_pos[3],
    float screen_error_threshold_px,
    float fov_y_rad,
    float viewport_height_px,
    uint32_t* d_out_visible_indices,
    uint32_t* d_out_visible_count,
    uint32_t* d_out_cull_counters,
    void* cuda_stream)
{
    if (meshlet_count == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaMemsetAsync(d_out_visible_count, 0, sizeof(uint32_t), stream);
    if (d_out_cull_counters) {
        cudaMemsetAsync(d_out_cull_counters, 0, sizeof(uint32_t) * 3, stream);
    }

    const float half_fov = fmaxf(1e-4f, fov_y_rad * 0.5f);
    const float proj_factor = (0.5f * viewport_height_px) / tanf(half_fov);

    constexpr uint32_t kBlock = 256;
    const uint32_t grid = (meshlet_count + kBlock - 1u) / kBlock;
    cull_meshlets_kernel<<<grid, kBlock, 0, stream>>>(
        d_meshlets,
        meshlet_count,
        d_world_matrix,
        d_frustum_planes,
        camera_pos[0], camera_pos[1], camera_pos[2],
        screen_error_threshold_px,
        proj_factor,
        d_out_visible_indices,
        d_out_visible_count,
        d_out_cull_counters);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_gi_probe_trace(
    const ooovio::BVHNode* d_nodes,
    uint32_t node_count,
    const ooovio::BVHTriangle* d_tris,
    const uint32_t* d_tri_indices,
    const float* d_section_albedos,
    uint32_t section_count,
    const float* d_probe_positions,
    const float* d_probe_normals,
    uint32_t probe_count,
    uint32_t rays_per_probe,
    float max_trace_dist,
    const float sun_dir[3],
    const float sun_color[3],
    const float sky_zenith[3],
    const float sky_horizon[3],
    float* d_out_irradiance,
    float* d_out_sky_visibility,
    void* cuda_stream)
{
    if (probe_count == 0 || rays_per_probe == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    float sdx = sun_dir[0], sdy = sun_dir[1], sdz = sun_dir[2];
    const float slen = sqrtf(sdx * sdx + sdy * sdy + sdz * sdz);
    if (slen > 1e-6f) {
        sdx /= slen; sdy /= slen; sdz /= slen;
    } else {
        sdx = 0.f; sdy = 0.f; sdz = 1.f;
    }

    constexpr uint32_t kBlock = 128;
    const uint32_t grid = (probe_count + kBlock - 1u) / kBlock;
    gi_probe_trace_kernel<<<grid, kBlock, 0, stream>>>(
        d_nodes, node_count, d_tris, d_tri_indices,
        d_section_albedos, section_count,
        d_probe_positions, d_probe_normals, probe_count,
        rays_per_probe, max_trace_dist,
        sdx, sdy, sdz,
        sun_color[0], sun_color[1], sun_color[2],
        sky_zenith[0], sky_zenith[1], sky_zenith[2],
        sky_horizon[0], sky_horizon[1], sky_horizon[2],
        d_out_irradiance, d_out_sky_visibility);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Tier 3 CUDA Kernels: 3D Global SDF GI Probe Tracing, Hi-Z Culling, Auto-Exposure
// ============================================================================
namespace {

__device__ inline float sample_sdf_3d_dev(const float* __restrict__ voxels, int rx, int ry, int rz,
                                          const float bmin[3], const float bmax[3], float x, float y, float z) {
    float ex = fmaxf(bmax[0] - bmin[0], 1.0f);
    float ey = fmaxf(bmax[1] - bmin[1], 1.0f);
    float ez = fmaxf(bmax[2] - bmin[2], 1.0f);
    float u = (x - bmin[0]) / ex;
    float v = (y - bmin[1]) / ey;
    float w = (z - bmin[2]) / ez;
    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f || w < 0.0f || w > 1.0f) return 1000.0f;
    int ix = min(max((int)(u * (rx - 1)), 0), rx - 1);
    int iy = min(max((int)(v * (ry - 1)), 0), ry - 1);
    int iz = min(max((int)(w * (rz - 1)), 0), rz - 1);
    return voxels[(iz * ry + iy) * rx + ix];
}

struct GpuPtLightCuda {
    float pos_radius[4];
    float color_inten[4];
};

__global__ void sdf_gi_probe_trace_cuda_kernel_ex(
    const float* __restrict__ sdf_voxels, int rx, int ry, int rz,
    float bmin_x, float bmin_y, float bmin_z,
    float bmax_x, float bmax_y, float bmax_z,
    int nx, int ny, int nz,
    float sun_x, float sun_y, float sun_z,
    float sc_r, float sc_g, float sc_b,
    float sky_r, float sky_g, float sky_b,
    const GpuPtLightCuda* __restrict__ point_lights, uint32_t pl_cnt,
    float* __restrict__ out_sh4x4)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = (uint32_t)(nx * ny * nz);
    if (gid >= total) return;
    int iz = (int)(gid / (uint32_t)(nx * ny));
    int rem = (int)(gid - (uint32_t)(iz * nx * ny));
    int iy = rem / nx;
    int ix = rem - iy * nx;
    float bmin[3] = {bmin_x, bmin_y, bmin_z};
    float bmax[3] = {bmax_x, bmax_y, bmax_z};
    float fx = (nx > 1) ? ((float)ix / (float)(nx - 1)) : 0.5f;
    float fy = (ny > 1) ? ((float)iy / (float)(ny - 1)) : 0.5f;
    float fz = (nz > 1) ? ((float)iz / (float)(nz - 1)) : 0.5f;
    float px = bmin_x + (bmax_x - bmin_x) * fx;
    float py = bmin_y + (bmax_y - bmin_y) * fy;
    float pz = bmin_z + (bmax_z - bmin_z) * fz;

    float sh0[3] = {0, 0, 0}, shx[3] = {0, 0, 0}, shy[3] = {0, 0, 0}, shz[3] = {0, 0, 0};
    float sky_hits = 0.0f;
    for (int r = 0; r < 24; ++r) {
        float dz = 1.0f - 2.0f * ((float)r + 0.5f) / 24.0f;
        float rad = sqrtf(fmaxf(1.0f - dz * dz, 0.0f));
        float phi = 2.39996323f * (float)r;
        float dx = cosf(phi) * rad, dy = sinf(phi) * rad;
        float t = 18.0f;
        bool hit = false;
        float hx = px, hy = py, hz = pz;
        for (int s = 0; s < 16; ++s) {
            hx = px + dx * t; hy = py + dy * t; hz = pz + dz * t;
            float d = sample_sdf_3d_dev(sdf_voxels, rx, ry, rz, bmin, bmax, hx, hy, hz);
            if (d < 8.0f) { hit = true; break; }
            t += fmaxf(d, 16.0f);
            if (t > 1800.0f) break;
        }
        if (!hit && dz >= 0.0f) sky_hits += 1.0f;
        float L[3];
        if (hit) {
            const float eps = 12.0f;
            float d1 = sample_sdf_3d_dev(sdf_voxels, rx, ry, rz, bmin, bmax, hx + eps, hy - eps, hz - eps);
            float d2 = sample_sdf_3d_dev(sdf_voxels, rx, ry, rz, bmin, bmax, hx - eps, hy - eps, hz + eps);
            float d3 = sample_sdf_3d_dev(sdf_voxels, rx, ry, rz, bmin, bmax, hx - eps, hy + eps, hz - eps);
            float d4 = sample_sdf_3d_dev(sdf_voxels, rx, ry, rz, bmin, bmax, hx + eps, hy + eps, hz + eps);
            float nxv = d1 - d2 - d3 + d4;
            float nyv = -d1 - d2 + d3 + d4;
            float nzv = -d1 + d2 - d3 + d4 + 1e-4f;
            float ninv = rsqrtf(fmaxf(nxv * nxv + nyv * nyv + nzv * nzv, 1e-8f));
            nxv *= ninv; nyv *= ninv; nzv *= ninv;
            float ndl = fmaxf(nxv * sun_x + nyv * sun_y + nzv * sun_z, 0.0f);
            float hemi = nzv * 0.5f + 0.5f;
            L[0] = 0.32f * (sc_r * ndl + sky_r * (0.25f + 0.35f * hemi));
            L[1] = 0.33f * (sc_g * ndl + sky_g * (0.25f + 0.35f * hemi));
            L[2] = 0.35f * (sc_b * ndl + sky_b * (0.25f + 0.35f * hemi));
            for (uint32_t li = 0; li < pl_cnt; ++li) {
                float lx = point_lights[li].pos_radius[0] - hx;
                float ly = point_lights[li].pos_radius[1] - hy;
                float lz = point_lights[li].pos_radius[2] - hz;
                float lrad = fmaxf(point_lights[li].pos_radius[3], 1.0f);
                float ldist = sqrtf(lx * lx + ly * ly + lz * lz);
                if (ldist < lrad && ldist > 1.0f) {
                    float att = fminf(fmaxf(1.0f - ldist / lrad, 0.0f), 1.0f);
                    float lndl = fmaxf((nxv * lx + nyv * ly + nzv * lz) / ldist, 0.0f);
                    float k = point_lights[li].color_inten[3] * 0.0004f * att * att * lndl;
                    L[0] += 0.32f * point_lights[li].color_inten[0] * k;
                    L[1] += 0.33f * point_lights[li].color_inten[1] * k;
                    L[2] += 0.35f * point_lights[li].color_inten[2] * k;
                }
            }
        } else if (dz >= 0.0f) {
            float sky_boost = 0.85f + 0.30f * powf(fminf(fmaxf(dz, 0.0f), 1.0f), 0.55f);
            L[0] = sky_r * sky_boost; L[1] = sky_g * sky_boost; L[2] = sky_b * sky_boost;
        } else {
            float gs = fmaxf(sun_z, 0.1f) * 0.55f;
            L[0] = 0.33f * (sc_r * gs + sky_r * 0.25f);
            L[1] = 0.33f * (sc_g * gs + sky_g * 0.25f);
            L[2] = 0.33f * (sc_b * gs + sky_b * 0.25f);
        }
        float w = 1.0f / 24.0f;
        for (int c = 0; c < 3; ++c) {
            sh0[c] += L[c] * w;
            shx[c] += L[c] * dx * w * 1.5f;
            shy[c] += L[c] * dy * w * 1.5f;
            shz[c] += L[c] * dz * w * 1.5f;
        }
    }
    for (uint32_t li = 0; li < pl_cnt; ++li) {
        float lx = point_lights[li].pos_radius[0] - px;
        float ly = point_lights[li].pos_radius[1] - py;
        float lz = point_lights[li].pos_radius[2] - pz;
        float lrad = fmaxf(point_lights[li].pos_radius[3], 1.0f);
        float ldist = sqrtf(lx * lx + ly * ly + lz * lz);
        if (ldist < lrad && ldist > 1.0f) {
            float att = fminf(fmaxf(1.0f - ldist / lrad, 0.0f), 1.0f);
            float k = point_lights[li].color_inten[3] * 0.00018f * att * att;
            sh0[0] += point_lights[li].color_inten[0] * k;
            sh0[1] += point_lights[li].color_inten[1] * k;
            sh0[2] += point_lights[li].color_inten[2] * k;
        }
    }
    float* dst = out_sh4x4 + gid * 16u;
    dst[0] = sh0[0]; dst[1] = sh0[1]; dst[2] = sh0[2]; dst[3] = fminf(fmaxf(sky_hits * (1.0f / 12.0f), 0.0f), 1.0f);
    dst[4] = shx[0]; dst[5] = shx[1]; dst[6] = shx[2]; dst[7] = 0.0f;
    dst[8] = shy[0]; dst[9] = shy[1]; dst[10] = shy[2]; dst[11] = 0.0f;
    dst[12] = shz[0]; dst[13] = shz[1]; dst[14] = shz[2]; dst[15] = 0.0f;
}

__global__ void sdf_gi_probe_trace_cuda_kernel(
    const float* __restrict__ sdf_voxels, int rx, int ry, int rz,
    float bmin_x, float bmin_y, float bmin_z,
    float bmax_x, float bmax_y, float bmax_z,
    int nx, int ny, int nz,
    float sun_x, float sun_y, float sun_z,
    float sc_r, float sc_g, float sc_b,
    float sky_r, float sky_g, float sky_b,
    float* __restrict__ out_sh4x4)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = (uint32_t)(nx * ny * nz);
    if (gid >= total) return;
    int iz = (int)(gid / (uint32_t)(nx * ny));
    int rem = (int)(gid - (uint32_t)(iz * nx * ny));
    int iy = rem / nx;
    int ix = rem - iy * nx;
    float bmin[3] = {bmin_x, bmin_y, bmin_z};
    float bmax[3] = {bmax_x, bmax_y, bmax_z};
    float fx = (nx > 1) ? ((float)ix / (float)(nx - 1)) : 0.5f;
    float fy = (ny > 1) ? ((float)iy / (float)(ny - 1)) : 0.5f;
    float fz = (nz > 1) ? ((float)iz / (float)(nz - 1)) : 0.5f;
    float px = bmin_x + (bmax_x - bmin_x) * fx;
    float py = bmin_y + (bmax_y - bmin_y) * fy;
    float pz = bmin_z + (bmax_z - bmin_z) * fz;

    float sh0[3] = {0, 0, 0}, shx[3] = {0, 0, 0}, shy[3] = {0, 0, 0}, shz[3] = {0, 0, 0};
    float sky_hits = 0.0f;
    for (int r = 0; r < 24; ++r) {
        float dz = 1.0f - 2.0f * ((float)r + 0.5f) / 24.0f;
        float rad = sqrtf(fmaxf(1.0f - dz * dz, 0.0f));
        float phi = 2.39996323f * (float)r;
        float dx = cosf(phi) * rad, dy = sinf(phi) * rad;
        float t = 18.0f;
        bool hit = false;
        for (int s = 0; s < 16; ++s) {
            float d = sample_sdf_3d_dev(sdf_voxels, rx, ry, rz, bmin, bmax, px + dx * t, py + dy * t, pz + dz * t);
            if (d < 8.0f) { hit = true; break; }
            t += fmaxf(d, 16.0f);
            if (t > 1800.0f) break;
        }
        if (!hit && dz >= 0.0f) sky_hits += 1.0f;
        float L[3];
        if (hit) {
            L[0] = 0.32f * (sc_r * 0.45f + sky_r * 0.40f);
            L[1] = 0.33f * (sc_g * 0.45f + sky_g * 0.40f);
            L[2] = 0.35f * (sc_b * 0.45f + sky_b * 0.40f);
        } else if (dz >= 0.0f) {
            L[0] = sky_r; L[1] = sky_g; L[2] = sky_b;
        } else {
            float gs = fmaxf(sun_z, 0.1f) * 0.55f;
            L[0] = 0.33f * (sc_r * gs + sky_r * 0.25f);
            L[1] = 0.33f * (sc_g * gs + sky_g * 0.25f);
            L[2] = 0.33f * (sc_b * gs + sky_b * 0.25f);
        }
        float w = 1.0f / 24.0f;
        for (int c = 0; c < 3; ++c) {
            sh0[c] += L[c] * w;
            shx[c] += L[c] * dx * w * 1.5f;
            shy[c] += L[c] * dy * w * 1.5f;
            shz[c] += L[c] * dz * w * 1.5f;
        }
    }
    float* dst = out_sh4x4 + gid * 16u;
    dst[0] = sh0[0]; dst[1] = sh0[1]; dst[2] = sh0[2]; dst[3] = fminf(fmaxf(sky_hits * (1.0f / 12.0f), 0.0f), 1.0f);
    dst[4] = shx[0]; dst[5] = shx[1]; dst[6] = shx[2]; dst[7] = 0.0f;
    dst[8] = shy[0]; dst[9] = shy[1]; dst[10] = shy[2]; dst[11] = 0.0f;
    dst[12] = shz[0]; dst[13] = shz[1]; dst[14] = shz[2]; dst[15] = 0.0f;
}

__global__ void bake_surface_cache_probes_cuda_kernel(
    const float* __restrict__ in_sh4x4,
    uint32_t probe_count,
    float* __restrict__ out_band0_rgba,
    float* __restrict__ out_band1_rgba,
    float* __restrict__ out_band2_rgba,
    float* __restrict__ out_band3_rgba)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= probe_count) return;
    const float* src = in_sh4x4 + idx * 16u;
    float* d0 = out_band0_rgba + idx * 4u;
    float* d1 = out_band1_rgba + idx * 4u;
    float* d2 = out_band2_rgba + idx * 4u;
    float* d3 = out_band3_rgba + idx * 4u;
    d0[0] = fmaxf(src[0], 0.0f);  d0[1] = fmaxf(src[1], 0.0f);  d0[2] = fmaxf(src[2], 0.0f);  d0[3] = fminf(fmaxf(src[3], 0.0f), 1.0f);
    d1[0] = src[4];               d1[1] = src[5];               d1[2] = src[6];               d1[3] = 0.0f;
    d2[0] = src[8];               d2[1] = src[9];               d2[2] = src[10];              d2[3] = 0.0f;
    d3[0] = src[12];              d3[1] = src[13];              d3[2] = src[14];              d3[3] = 0.0f;
}

__global__ void hiz_occlusion_cull_cuda_kernel(
    const ooovio::FVioMeshlet* __restrict__ meshlets, uint32_t meshlet_count,
    const ooovio::GpuMat4* __restrict__ world_m, const ooovio::GpuMat4* __restrict__ prev_vp,
    const float* __restrict__ frustum_planes, float cam_x, float cam_y, float cam_z,
    const float* __restrict__ hiz_mip0, int hiz_w, int hiz_h,
    float screen_err_px, float proj_factor,
    uint32_t* __restrict__ out_vis, uint32_t* __restrict__ out_vis_cnt, uint32_t* __restrict__ out_hiz_culled)
{
    uint32_t mid = blockIdx.x * blockDim.x + threadIdx.x;
    if (mid >= meshlet_count) return;
    ooovio::FVioMeshlet m = meshlets[mid];
    ooovio::GpuMat4 W = *world_m;
    float wc[3] = {
        W.m[0]*m.bound_center[0] + W.m[4]*m.bound_center[1] + W.m[8]*m.bound_center[2] + W.m[12],
        W.m[1]*m.bound_center[0] + W.m[5]*m.bound_center[1] + W.m[9]*m.bound_center[2] + W.m[13],
        W.m[2]*m.bound_center[0] + W.m[6]*m.bound_center[1] + W.m[10]*m.bound_center[2] + W.m[14]
    };
    float sx = sqrtf(W.m[0]*W.m[0] + W.m[1]*W.m[1] + W.m[2]*W.m[2]);
    float sy = sqrtf(W.m[4]*W.m[4] + W.m[5]*W.m[5] + W.m[6]*W.m[6]);
    float sz = sqrtf(W.m[8]*W.m[8] + W.m[9]*W.m[9] + W.m[10]*W.m[10]);
    float wr = m.bound_radius * fmaxf(sx, fmaxf(sy, sz));
    for (int p = 0; p < 6; ++p) {
        if (frustum_planes[p*4+0]*wc[0] + frustum_planes[p*4+1]*wc[1] + frustum_planes[p*4+2]*wc[2] + frustum_planes[p*4+3] < -wr) return;
    }
    float dx = wc[0] - cam_x, dy = wc[1] - cam_y, dz = wc[2] - cam_z;
    float dlen = fmaxf(sqrtf(dx*dx + dy*dy + dz*dz), 1e-4f);
    float eff_d = fmaxf(dlen - wr, 1.0f);
    float err_px = (m.lod_error * fmaxf(sx, fmaxf(sy, sz)) * proj_factor) / eff_d;
    float p_px = (m.parent_error >= 1e20f) ? 1e30f : ((m.parent_error * fmaxf(sx, fmaxf(sy, sz)) * proj_factor) / eff_d);
    if (!(err_px <= screen_err_px && p_px > screen_err_px)) return;

    if (hiz_mip0 && hiz_w > 0 && hiz_h > 0) {
        ooovio::GpuMat4 VP = *prev_vp;
        float fp[3] = {wc[0] - (dx / dlen) * wr, wc[1] - (dy / dlen) * wr, wc[2] - (dz / dlen) * wr};
        float cw = VP.m[3]*fp[0] + VP.m[7]*fp[1] + VP.m[11]*fp[2] + VP.m[15];
        if (cw > 1e-3f) {
            float cx = (VP.m[0]*fp[0] + VP.m[4]*fp[1] + VP.m[8]*fp[2] + VP.m[12]) / cw;
            float cy = (VP.m[1]*fp[0] + VP.m[5]*fp[1] + VP.m[9]*fp[2] + VP.m[13]) / cw;
            float cz = (VP.m[2]*fp[0] + VP.m[6]*fp[1] + VP.m[10]*fp[2] + VP.m[14]) / cw;
            float u = cx * 0.5f + 0.5f, v = 0.5f - cy * 0.5f;
            if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f && cz > 0.0f && cz < 1.0f) {
                int px = min(max((int)(u * hiz_w), 0), hiz_w - 1);
                int py = min(max((int)(v * hiz_h), 0), hiz_h - 1);
                if (cz > hiz_mip0[py * hiz_w + px] + 0.004f) {
                    if (out_hiz_culled) atomicAdd(out_hiz_culled, 1u);
                    return;
                }
            }
        }
    }
    uint32_t slot = atomicAdd(out_vis_cnt, 1u);
    out_vis[slot] = mid;
}

__global__ void auto_exposure_histogram_cuda_kernel(
    const float* __restrict__ hdr_rgba, int width, int height, uint32_t* __restrict__ out_hist64)
{
    __shared__ uint32_t s_hist[64];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 64u) s_hist[tid] = 0u;
    __syncthreads();
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x < width && y < height) {
        const float* p = hdr_rgba + ((size_t)y * width + x) * 4u;
        float luma = 0.2126f * fmaxf(p[0], 0.0f) + 0.7152f * fmaxf(p[1], 0.0f) + 0.0722f * fmaxf(p[2], 0.0f);
        float log2_l = fminf(fmaxf(log2f(fmaxf(luma, 1e-4f)), -6.0f), 6.0f);
        uint32_t bin = min(63u, (uint32_t)floorf((log2_l + 6.0f) * (63.0f / 12.0f)));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (tid < 64u && s_hist[tid] > 0u) atomicAdd(&out_hist64[tid], s_hist[tid]);
}

} // namespace

extern "C" int ooovio_cuda_sdf_gi_probe_trace_ex(
    const float* d_sdf_voxels, int rx, int ry, int rz,
    const float bounds_min[3], const float bounds_max[3],
    int nx, int ny, int nz,
    const float sun_dir[3], const float sun_color[3], const float sky_color[3],
    const float* d_point_lights_8f, uint32_t pl_cnt,
    float* d_out_sh4x4, void* cuda_stream)
{
    uint32_t total = (uint32_t)(nx * ny * nz);
    if (total == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    sdf_gi_probe_trace_cuda_kernel_ex<<<(total + 63u) / 64u, 64u, 0, stream>>>(
        d_sdf_voxels, rx, ry, rz,
        bounds_min[0], bounds_min[1], bounds_min[2],
        bounds_max[0], bounds_max[1], bounds_max[2],
        nx, ny, nz, sun_dir[0], sun_dir[1], sun_dir[2],
        sun_color[0], sun_color[1], sun_color[2],
        sky_color[0], sky_color[1], sky_color[2],
        reinterpret_cast<const GpuPtLightCuda*>(d_point_lights_8f), pl_cnt, d_out_sh4x4);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_sdf_gi_probe_trace(
    const float* d_sdf_voxels, int rx, int ry, int rz,
    const float bounds_min[3], const float bounds_max[3],
    int nx, int ny, int nz,
    const float sun_dir[3], const float sun_color[3], const float sky_color[3],
    float* d_out_sh4x4, void* cuda_stream)
{
    uint32_t total = (uint32_t)(nx * ny * nz);
    if (total == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    sdf_gi_probe_trace_cuda_kernel<<<(total + 63u) / 64u, 64u, 0, stream>>>(
        d_sdf_voxels, rx, ry, rz,
        bounds_min[0], bounds_min[1], bounds_min[2],
        bounds_max[0], bounds_max[1], bounds_max[2],
        nx, ny, nz, sun_dir[0], sun_dir[1], sun_dir[2],
        sun_color[0], sun_color[1], sun_color[2],
        sky_color[0], sky_color[1], sky_color[2], d_out_sh4x4);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_hiz_occlusion_cull(
    const ooovio::FVioMeshlet* d_meshlets, uint32_t meshlet_count,
    const ooovio::GpuMat4* d_world_matrix, const ooovio::GpuMat4* d_prev_vp,
    const float* d_frustum_planes, const float camera_pos[3],
    const float* d_hiz_mip0, int hiz_w, int hiz_h,
    float screen_error_threshold_px, float fov_y_rad, float viewport_height_px,
    uint32_t* d_out_visible_indices, uint32_t* d_out_visible_count,
    uint32_t* d_out_hiz_culled, void* cuda_stream)
{
    if (meshlet_count == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaMemsetAsync(d_out_visible_count, 0, sizeof(uint32_t), stream);
    if (d_out_hiz_culled) cudaMemsetAsync(d_out_hiz_culled, 0, sizeof(uint32_t), stream);
    float proj = viewport_height_px / fmaxf(1e-4f, 2.0f * tanf(fov_y_rad * 0.5f));
    hiz_occlusion_cull_cuda_kernel<<<(meshlet_count + 63u) / 64u, 64u, 0, stream>>>(
        d_meshlets, meshlet_count, d_world_matrix, d_prev_vp, d_frustum_planes,
        camera_pos[0], camera_pos[1], camera_pos[2], d_hiz_mip0, hiz_w, hiz_h,
        screen_error_threshold_px, proj, d_out_visible_indices, d_out_visible_count, d_out_hiz_culled);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_auto_exposure_histogram(
    const float* d_hdr_rgba, int width, int height, uint32_t* d_out_hist64, void* cuda_stream)
{
    if (width <= 0 || height <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaMemsetAsync(d_out_hist64, 0, 64u * sizeof(uint32_t), stream);
    dim3 blk(16, 16);
    dim3 grd((width + 15) / 16, (height + 15) / 16);
    auto_exposure_histogram_cuda_kernel<<<grd, blk, 0, stream>>>(d_hdr_rgba, width, height, d_out_hist64);
    return static_cast<int>(cudaGetLastError());
}

namespace {
__global__ void clustered_light_cull_cuda_kernel(
    const ooovio::GpuClusteredLight* __restrict__ lights, uint32_t light_count,
    const ooovio::GpuFrameConstants* __restrict__ frame,
    uint32_t* __restrict__ out_cluster_counts,
    uint32_t* __restrict__ out_cluster_indices)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    if (cx >= 16u || cy >= 9u || cz >= 24u) return;

    float z0 = 2.0f * powf(250000.0f / 2.0f, (float)cz / 24.0f);
    float z1 = 2.0f * powf(250000.0f / 2.0f, (float)(cz + 1u) / 24.0f);
    float z_mid = 0.5f * (z0 + z1);
    float c_rad = fmaxf(0.5f * (z1 - z0) * 1.45f, 250.0f);

    float nx = ((float)cx + 0.5f) / 16.0f * 2.0f - 1.0f;
    float ny = 1.0f - ((float)cy + 0.5f) / 9.0f * 2.0f;
    float nz = 0.999f;
    const float* ivp = frame->inv_view_proj.m;
    float wx = ivp[0] * nx + ivp[4] * ny + ivp[8] * nz + ivp[12];
    float wy = ivp[1] * nx + ivp[5] * ny + ivp[9] * nz + ivp[13];
    float wz = ivp[2] * nx + ivp[6] * ny + ivp[10] * nz + ivp[14];
    float ww = ivp[3] * nx + ivp[7] * ny + ivp[11] * nz + ivp[15];
    float invw = 1.0f / (fabsf(ww) > 1e-5f ? ww : 1.0f);
    float dx = wx * invw - frame->camera_pos[0];
    float dy = wy * invw - frame->camera_pos[1];
    float dz = wz * invw - frame->camera_pos[2];
    float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len > 1e-6f) { dx /= len; dy /= len; dz /= len; }

    float ccx = frame->camera_pos[0] + dx * z_mid;
    float ccy = frame->camera_pos[1] + dy * z_mid;
    float ccz = frame->camera_pos[2] + dz * z_mid;

    uint32_t cid = (cz * 9u + cy) * 16u + cx;
    uint32_t base = cid * 64u;
    uint32_t found = 0u;
    uint32_t lcnt = min(light_count, 1024u);
    for (uint32_t i = 0u; i < lcnt && found < 64u; ++i) {
        float ex = lights[i].pos_radius[0] - ccx;
        float ey = lights[i].pos_radius[1] - ccy;
        float ez = lights[i].pos_radius[2] - ccz;
        float rsum = lights[i].pos_radius[3] + c_rad;
        if (ex * ex + ey * ey + ez * ez <= rsum * rsum) {
            out_cluster_indices[base + found] = i;
            found++;
        }
    }
    out_cluster_counts[cid] = found;
}
} // namespace

extern "C" int ooovio_cuda_clustered_light_cull(
    const ooovio::GpuClusteredLight* d_lights, uint32_t light_count,
    const ooovio::GpuFrameConstants* d_frame,
    uint32_t* d_out_cluster_counts, uint32_t* d_out_cluster_indices,
    void* cuda_stream)
{
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 blk(4, 4, 4);
    dim3 grd((16 + 3) / 4, (9 + 3) / 4, (24 + 3) / 4);
    clustered_light_cull_cuda_kernel<<<grd, blk, 0, stream>>>(
        d_lights, light_count, d_frame, d_out_cluster_counts, d_out_cluster_indices);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Tier 4 CUDA Kernels: 16K VSM Page Marking, SVGF 5x5 A-Trous Denoiser,
//                      GPU Compute Particle Simulation (Bit-Identical Parity)
// ============================================================================
namespace {

__global__ void vsm_mark_pages_cuda_kernel(
    const float* __restrict__ depth_buffer, int width, int height,
    const ooovio::GpuMat4* __restrict__ inv_view_proj,
    float cam_x, float cam_y, float cam_z,
    const ooovio::GpuMat4* __restrict__ clipmap_vps,
    float dist0, float dist1, float dist2, float dist3,
    uint32_t* __restrict__ d_page_requests)
{
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    const float d = depth_buffer[(size_t)y * (size_t)width + (size_t)x];
    if (d <= 0.0f || d >= 0.9998f) return;

    const float u = ((float)x + 0.5f) / (float)width;
    const float v = ((float)y + 0.5f) / (float)height;
    const float ndc_x = u * 2.0f - 1.0f;
    const float ndc_y = 1.0f - v * 2.0f;

    const float* ivp = inv_view_proj->m;
    const float wx = ivp[0] * ndc_x + ivp[4] * ndc_y + ivp[8]  * d + ivp[12];
    const float wy = ivp[1] * ndc_x + ivp[5] * ndc_y + ivp[9]  * d + ivp[13];
    const float wz = ivp[2] * ndc_x + ivp[6] * ndc_y + ivp[10] * d + ivp[14];
    const float ww = ivp[3] * ndc_x + ivp[7] * ndc_y + ivp[11] * d + ivp[15];
    const float inv_w = 1.0f / (fabsf(ww) > 1e-5f ? ww : 1.0f);
    const float px = wx * inv_w;
    const float py = wy * inv_w;
    const float pz = wz * inv_w;

    const float dx = px - cam_x;
    const float dy = py - cam_y;
    const float dz = pz - cam_z;
    const float cam_dist = sqrtf(dx * dx + dy * dy + dz * dz);

    uint32_t level = 3u;
    if (cam_dist < dist0) level = 0u;
    else if (cam_dist < dist1) level = 1u;
    else if (cam_dist < dist2) level = 2u;
    else if (cam_dist > dist3 && dist3 > 0.0f) return;

    const float* vp = clipmap_vps[level].m;
    const float sx = vp[0] * px + vp[4] * py + vp[8]  * pz + vp[12];
    const float sy = vp[1] * px + vp[5] * py + vp[9]  * pz + vp[13];
    const float sz = vp[2] * px + vp[6] * py + vp[10] * pz + vp[14];
    const float sw = vp[3] * px + vp[7] * py + vp[11] * pz + vp[15];
    if (fabsf(sw) < 1e-5f) return;

    const float sndc_x = sx / sw;
    const float sndc_y = sy / sw;
    const float sndc_z = sz / sw;
    const float vu = sndc_x * 0.5f + 0.5f;
    const float vv = 0.5f - sndc_y * 0.5f;
    if (vu < 0.0f || vu >= 1.0f || vv < 0.0f || vv >= 1.0f || sndc_z <= 0.0f || sndc_z >= 1.0f) return;

    const uint32_t page_x = min(max((uint32_t)(vu * 128.0f), 0u), 127u);
    const uint32_t page_y = min(max((uint32_t)(vv * 128.0f), 0u), 127u);
    const uint32_t idx = level * (128u * 128u) + page_y * 128u + page_x;
    atomicExch(&d_page_requests[idx], 1u);
}

__global__ void svgf_atrous_denoise_cuda_kernel(
    const float* __restrict__ in_radiance_var,
    const float* __restrict__ normal_rough,
    const float* __restrict__ depth_buf,
    int width, int height,
    int step_size,
    float phi_normal, float phi_depth, float phi_luma,
    float* __restrict__ out_radiance_var)
{
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    const size_t cidx = (size_t)y * (size_t)width + (size_t)x;
    const float c_d = depth_buf[cidx];
    const float* c_nr = normal_rough + cidx * 4u;
    const float* c_rv = in_radiance_var + cidx * 4u;
    float* dst = out_radiance_var + cidx * 4u;

    if (c_d >= 0.9998f || c_nr[3] <= 0.001f) {
        dst[0] = c_rv[0]; dst[1] = c_rv[1]; dst[2] = c_rv[2]; dst[3] = c_rv[3];
        return;
    }

    float c_n[3] = {c_nr[0] * 2.0f - 1.0f, c_nr[1] * 2.0f - 1.0f, c_nr[2] * 2.0f - 1.0f};
    const float c_nlen = len3_dev(c_n);
    if (c_nlen > 1e-6f) { c_n[0] /= c_nlen; c_n[1] /= c_nlen; c_n[2] /= c_nlen; }

    const float c_luma = 0.2126f * c_rv[0] + 0.7152f * c_rv[1] + 0.0722f * c_rv[2];
    const float c_var = fmaxf(c_rv[3], 0.0f);
    const float luma_denom = fmaxf(phi_luma * sqrtf(c_var + 1e-5f) + 1e-4f, 1e-4f);
    const float depth_denom = fmaxf(phi_depth * (float)max(step_size, 1) + 1e-4f, 1e-5f);

    const float k1d[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    const int st = max(step_size, 1);

    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
    float sum_var = 0.0f;
    float sum_w = 0.0f;

    #pragma unroll
    for (int ky = -2; ky <= 2; ++ky) {
        const int sy = y + ky * st;
        if (sy < 0 || sy >= height) continue;
        #pragma unroll
        for (int kx = -2; kx <= 2; ++kx) {
            const int sx = x + kx * st;
            if (sx < 0 || sx >= width) continue;
            const float kw = k1d[kx + 2] * k1d[ky + 2];
            const size_t sidx = (size_t)sy * (size_t)width + (size_t)sx;
            const float* s_rv = in_radiance_var + sidx * 4u;
            const float* s_nr = normal_rough + sidx * 4u;
            const float s_d = depth_buf[sidx];

            float s_n[3] = {s_nr[0] * 2.0f - 1.0f, s_nr[1] * 2.0f - 1.0f, s_nr[2] * 2.0f - 1.0f};
            const float s_nlen = len3_dev(s_n);
            if (s_nlen > 1e-6f) { s_n[0] /= s_nlen; s_n[1] /= s_nlen; s_n[2] /= s_nlen; }

            const float s_luma = 0.2126f * s_rv[0] + 0.7152f * s_rv[1] + 0.0722f * s_rv[2];
            const float w_n = powf(fmaxf(0.0f, dot3_dev(c_n, s_n)), phi_normal);
            const float w_d = expf(-fabsf(c_d - s_d) / depth_denom);
            const float w_l = expf(-fabsf(c_luma - s_luma) / luma_denom);
            const float wt = (kx == 0 && ky == 0) ? kw : (kw * w_n * w_d * w_l);

            sum_r += s_rv[0] * wt;
            sum_g += s_rv[1] * wt;
            sum_b += s_rv[2] * wt;
            sum_var += fmaxf(s_rv[3], 0.0f) * (wt * wt);
            sum_w += wt;
        }
    }

    const float inv_w = 1.0f / fmaxf(sum_w, 1e-6f);
    dst[0] = sum_r * inv_w;
    dst[1] = sum_g * inv_w;
    dst[2] = sum_b * inv_w;
    dst[3] = sum_var * inv_w * inv_w;
}

__device__ inline void eval_curl_turbulence_dev(float x, float y, float z,
                                                float freq, float time_s,
                                                float out_curl[3]) {
    const float fx = x * freq;
    const float fy = y * freq;
    const float fz = z * freq;
    const float t = time_s * 1.7f;
    const float dpsi_z_dy = -sinf(fy - t);
    const float dpsi_y_dz =  cosf(fz + t);
    const float dpsi_x_dz = -sinf(fz - t);
    const float dpsi_z_dx =  cosf(fx + t);
    const float dpsi_y_dx = -sinf(fx - t);
    const float dpsi_x_dy =  cosf(fy + t);
    out_curl[0] = dpsi_z_dy - dpsi_y_dz;
    out_curl[1] = dpsi_x_dz - dpsi_z_dx;
    out_curl[2] = dpsi_y_dx - dpsi_x_dy;
}

__global__ void particle_sim_cuda_kernel(
    const ooovio::GpuParticleSimParams* __restrict__ params,
    ooovio::GpuParticleState* __restrict__ particles,
    uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const ooovio::GpuParticleSimParams prm = *params;
    ooovio::GpuParticleState p = particles[idx];

    const float dt = prm.gravity_dt[3];
    const float life = p.vel_life[3];
    if (life <= 0.0f || dt <= 0.0f) return;

    const float age = p.pos_age[3] + dt;
    if (age >= life) {
        p.pos_age[3] = life;
        p.vel_life[3] = 0.0f;
        p.color[3] = 0.0f;
        p.size_flags[0] = 0.0f;
        particles[idx] = p;
        return;
    }

    float ax = prm.gravity_dt[0];
    float ay = prm.gravity_dt[1];
    float az = prm.gravity_dt[2];

    const float curl_str = prm.drag_curl[1];
    if (fabsf(curl_str) > 1e-6f) {
        float cvec[3];
        eval_curl_turbulence_dev(p.pos_age[0], p.pos_age[1], p.pos_age[2],
                                 prm.drag_curl[2], prm.drag_curl[3], cvec);
        ax += cvec[0] * curl_str;
        ay += cvec[1] * curl_str;
        az += cvec[2] * curl_str;
    }

    const float damp = fmaxf(0.0f, 1.0f - fmaxf(prm.drag_curl[0], 0.0f) * dt);
    const float vx = (p.vel_life[0] + ax * dt) * damp;
    const float vy = (p.vel_life[1] + ay * dt) * damp;
    const float vz = (p.vel_life[2] + az * dt) * damp;

    p.pos_age[0] += vx * dt;
    p.pos_age[1] += vy * dt;
    p.pos_age[2] += vz * dt;
    p.pos_age[3] = age;

    p.vel_life[0] = vx;
    p.vel_life[1] = vy;
    p.vel_life[2] = vz;

    const float u = fminf(fmaxf(age / life, 0.0f), 1.0f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        p.color[c] = prm.start_color[c] + (prm.end_color[c] - prm.start_color[c]) * u;
    }
    p.size_flags[0] = p.size_flags[1] + (p.size_flags[2] - p.size_flags[1]) * u;

    particles[idx] = p;
}

__global__ void bvh_refit_cuda_kernel(
    ooovio::BVHNode* __restrict__ nodes,
    uint32_t node_count,
    const ooovio::BVHTriangle* __restrict__ tris,
    const uint32_t* __restrict__ tri_indices)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= node_count) return;
    ooovio::BVHNode n = nodes[idx];
    if (n.count == 0u) return;
    float bmin[3] = {1e30f, 1e30f, 1e30f};
    float bmax[3] = {-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0u; i < n.count; ++i) {
        const ooovio::BVHTriangle& t = tris[tri_indices[n.left_or_first + i]];
        for (int a = 0; a < 3; ++a) {
            bmin[a] = fminf(bmin[a], fminf(t.v0[a], fminf(t.v1[a], t.v2[a])));
            bmax[a] = fmaxf(bmax[a], fmaxf(t.v0[a], fmaxf(t.v1[a], t.v2[a])));
        }
    }
    for (int a = 0; a < 3; ++a) {
        nodes[idx].bmin[a] = bmin[a];
        nodes[idx].bmax[a] = bmax[a];
    }
}

__global__ void xpbd_cloth_step_cuda_kernel(
    float* __restrict__ pos_inv_mass,
    float* __restrict__ vel,
    uint32_t particle_count,
    float gx, float gy, float gz,
    float wx, float wy, float wz,
    float dt)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= particle_count) return;
    const float inv_m = pos_inv_mass[idx * 4u + 3u];
    if (inv_m <= 0.0f) return;
    const float damp = fmaxf(0.0f, 1.0f - 0.15f * dt);
    float vx = (vel[idx * 3u + 0u] + (gx + wx) * dt) * damp;
    float vy = (vel[idx * 3u + 1u] + (gy + wy) * dt) * damp;
    float vz = (vel[idx * 3u + 2u] + (gz + wz) * dt) * damp;
    pos_inv_mass[idx * 4u + 0u] += vx * dt;
    pos_inv_mass[idx * 4u + 1u] += vy * dt;
    pos_inv_mass[idx * 4u + 2u] += vz * dt;
    vel[idx * 3u + 0u] = vx;
    vel[idx * 3u + 1u] = vy;
    vel[idx * 3u + 2u] = vz;
}

} // namespace

extern "C" int ooovio_cuda_vsm_mark_pages(
    const float* d_depth_buffer, int width, int height,
    const ooovio::GpuMat4* d_inv_view_proj,
    const float camera_pos[3],
    const ooovio::GpuMat4* d_clipmap_vps,
    const float clipmap_max_dists[4],
    uint32_t* d_page_requests,
    void* cuda_stream)
{
    if (width <= 0 || height <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 blk(8, 8);
    dim3 grd((width + 7) / 8, (height + 7) / 8);
    vsm_mark_pages_cuda_kernel<<<grd, blk, 0, stream>>>(
        d_depth_buffer, width, height,
        d_inv_view_proj,
        camera_pos[0], camera_pos[1], camera_pos[2],
        d_clipmap_vps,
        clipmap_max_dists[0], clipmap_max_dists[1], clipmap_max_dists[2], clipmap_max_dists[3],
        d_page_requests);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_svgf_atrous_denoise(
    const float* d_in_radiance_var,
    const float* d_normal_rough,
    const float* d_depth_buf,
    int width, int height,
    int step_size,
    float phi_normal, float phi_depth, float phi_luma,
    float* d_out_radiance_var,
    void* cuda_stream)
{
    if (width <= 0 || height <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 blk(8, 8);
    dim3 grd((width + 7) / 8, (height + 7) / 8);
    svgf_atrous_denoise_cuda_kernel<<<grd, blk, 0, stream>>>(
        d_in_radiance_var, d_normal_rough, d_depth_buf,
        width, height, step_size, phi_normal, phi_depth, phi_luma,
        d_out_radiance_var);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_particle_sim(
    const ooovio::GpuParticleSimParams* d_params,
    ooovio::GpuParticleState* d_particles,
    uint32_t count,
    void* cuda_stream)
{
    if (count == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    constexpr uint32_t kBlock = 64u;
    const uint32_t grid = (count + kBlock - 1u) / kBlock;
    particle_sim_cuda_kernel<<<grid, kBlock, 0, stream>>>(d_params, d_particles, count);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_bake_surface_cache_probes(
    const float* d_in_sh4x4,
    uint32_t probe_count,
    float* d_out_band0_rgba,
    float* d_out_band1_rgba,
    float* d_out_band2_rgba,
    float* d_out_band3_rgba,
    void* cuda_stream)
{
    if (probe_count == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    constexpr uint32_t kBlock = 64u;
    const uint32_t grid = (probe_count + kBlock - 1u) / kBlock;
    bake_surface_cache_probes_cuda_kernel<<<grid, kBlock, 0, stream>>>(
        d_in_sh4x4, probe_count,
        d_out_band0_rgba, d_out_band1_rgba, d_out_band2_rgba, d_out_band3_rgba);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_bvh_refit(
    ooovio::BVHNode* d_nodes,
    uint32_t node_count,
    const ooovio::BVHTriangle* d_tris,
    const uint32_t* d_tri_indices,
    void* cuda_stream)
{
    if (node_count == 0u) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    constexpr uint32_t kBlock = 64u;
    const uint32_t grid = (node_count + kBlock - 1u) / kBlock;
    bvh_refit_cuda_kernel<<<grid, kBlock, 0, stream>>>(d_nodes, node_count, d_tris, d_tri_indices);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_xpbd_cloth_step(
    float* d_pos_inv_mass,
    float* d_vel,
    uint32_t particle_count,
    const float gravity[3],
    const float wind[3],
    float dt,
    void* cuda_stream)
{
    if (particle_count == 0u) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    constexpr uint32_t kBlock = 64u;
    const uint32_t grid = (particle_count + kBlock - 1u) / kBlock;
    xpbd_cloth_step_cuda_kernel<<<grid, kBlock, 0, stream>>>(
        d_pos_inv_mass, d_vel, particle_count,
        gravity[0], gravity[1], gravity[2],
        wind[0], wind[1], wind[2], dt);
    return static_cast<int>(cudaGetLastError());
}
