#include "ooovio/bvh.h"
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ inline bool intersect_aabb(const float orig[3], const float dir[3], const float inv_dir[3], float max_t,
                                      const float bmin[3], const float bmax[3], float& out_tmin) {
    const float kPad = 1e-3f;
    float tmin = 0.f;
    float tmax = max_t;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        float lo = bmin[a] - kPad;
        float hi = bmax[a] + kPad;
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

__device__ inline bool intersect_tri(const float o[3], const float d[3], float max_t,
                                     const ooovio::BVHTriangle& tri, float& out_t, float out_n[3]) {
    float e1[3] = {tri.v1[0] - tri.v0[0], tri.v1[1] - tri.v0[1], tri.v1[2] - tri.v0[2]};
    float e2[3] = {tri.v2[0] - tri.v0[0], tri.v2[1] - tri.v0[1], tri.v2[2] - tri.v0[2]};
    float h[3]  = {d[1]*e2[2] - d[2]*e2[1], d[2]*e2[0] - d[0]*e2[2], d[0]*e2[1] - d[1]*e2[0]};
    float det = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2];
    if (fabsf(det) < 1e-10f) return false;
    float inv_det = 1.f / det;
    float s[3] = {o[0] - tri.v0[0], o[1] - tri.v0[1], o[2] - tri.v0[2]};
    float u = (s[0]*h[0] + s[1]*h[1] + s[2]*h[2]) * inv_det;
    if (u < -1e-5f || u > 1.f + 1e-5f) return false;
    float q[3] = {s[1]*e1[2] - s[2]*e1[1], s[2]*e1[0] - s[0]*e1[2], s[0]*e1[1] - s[1]*e1[0]};
    float v = (d[0]*q[0] + d[1]*q[1] + d[2]*q[2]) * inv_det;
    if (v < -1e-5f || u + v > 1.f + 1e-5f) return false;
    float t = (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2]) * inv_det;
    if (t < 0.f || t > max_t) return false;
    out_t = t;
    float n[3] = {e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]};
    float nlen = sqrtf(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
    if (nlen > 1e-7f) { n[0] /= nlen; n[1] /= nlen; n[2] /= nlen; }
    if (n[0]*d[0] + n[1]*d[1] + n[2]*d[2] > 0.f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    out_n[0] = n[0]; out_n[1] = n[1]; out_n[2] = n[2];
    return true;
}

__global__ void bvh_raycast_batch_kernel(
    const ooovio::BVHNode* __restrict__ nodes,
    const ooovio::BVHTriangle* __restrict__ tris,
    const uint32_t* __restrict__ tri_indices,
    const float* __restrict__ ray_origins,
    const float* __restrict__ ray_dirs,
    const float* __restrict__ ray_max_t,
    uint32_t ray_count,
    float* __restrict__ out_t,
    float* __restrict__ out_normals,
    uint32_t* __restrict__ out_tri_idx)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= ray_count) return;

    float o[3] = {ray_origins[rid*3], ray_origins[rid*3+1], ray_origins[rid*3+2]};
    float d[3] = {ray_dirs[rid*3], ray_dirs[rid*3+1], ray_dirs[rid*3+2]};
    float inv_d[3] = {
        fabsf(d[0]) > 1e-12f ? 1.f / d[0] : 0.f,
        fabsf(d[1]) > 1e-12f ? 1.f / d[1] : 0.f,
        fabsf(d[2]) > 1e-12f ? 1.f / d[2] : 0.f
    };

    float best_t = ray_max_t[rid];
    float best_n[3] = {0.f, 0.f, 1.f};
    uint32_t best_tri = 0xFFFFFFFFu;

    float tmin = 0.f;
    if (intersect_aabb(o, d, inv_d, best_t, nodes[0].bmin, nodes[0].bmax, tmin)) {
        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const ooovio::BVHNode node = nodes[stack[--sp]];
            if (node.count > 0) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    uint32_t tid = tri_indices[node.left_or_first + i];
                    float t = 0.f, n[3];
                    if (intersect_tri(o, d, best_t, tris[tid], t, n)) {
                        best_t = t;
                        best_n[0] = n[0]; best_n[1] = n[1]; best_n[2] = n[2];
                        best_tri = tid;
                    }
                }
            } else {
                uint32_t l = node.left_or_first;
                uint32_t r = l + 1;
                float tl = 0.f, tr = 0.f;
                bool hl = intersect_aabb(o, d, inv_d, best_t, nodes[l].bmin, nodes[l].bmax, tl);
                bool hr = intersect_aabb(o, d, inv_d, best_t, nodes[r].bmin, nodes[r].bmax, tr);
                if (hl && hr) {
                    if (tl < tr) { stack[sp++] = r; stack[sp++] = l; }
                    else         { stack[sp++] = l; stack[sp++] = r; }
                } else if (hl) {
                    stack[sp++] = l;
                } else if (hr) {
                    stack[sp++] = r;
                }
            }
        }
    }

    out_t[rid] = best_t;
    out_normals[rid*3]   = best_n[0];
    out_normals[rid*3+1] = best_n[1];
    out_normals[rid*3+2] = best_n[2];
    out_tri_idx[rid] = best_tri;
}

} // namespace

extern "C" int ooovio_cuda_bvh_raycast_batch(
    const ooovio::BVHNode* d_nodes, const ooovio::BVHTriangle* d_tris,
    const uint32_t* d_tri_indices,
    const float* d_ray_origins, const float* d_ray_dirs,
    const float* d_ray_max_t, uint32_t ray_count,
    float* d_out_t, float* d_out_normals, uint32_t* d_out_tri_idx,
    void* cuda_stream)
{
    if (ray_count == 0) return 0;
    constexpr uint32_t kBlock = 128;
    uint32_t grid = (ray_count + kBlock - 1) / kBlock;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    bvh_raycast_batch_kernel<<<grid, kBlock, 0, stream>>>(
        d_nodes, d_tris, d_tri_indices, d_ray_origins, d_ray_dirs, d_ray_max_t,
        ray_count, d_out_t, d_out_normals, d_out_tri_idx);
    return static_cast<int>(cudaGetLastError());
}
