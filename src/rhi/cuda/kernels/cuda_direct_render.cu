#include "ooovio/rhi_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using ooovio::BVHNode;
using ooovio::BVHTriangle;
using ooovio::CudaDirectDrawDesc;
using ooovio::CudaDirectRenderStats;
using ooovio::CudaHudQuadGpu;
using ooovio::GpuFrameConstants;
using ooovio::GpuMat4;
using ooovio::GpuVertex;

struct float3_d { float x, y, z; };
struct float4_d { float x, y, z, w; };

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float3_d make_f3(float x, float y, float z) {
    float3_d r = {x, y, z}; return r;
}

__device__ __forceinline__ float3_d add3(float3_d a, float3_d b) {
    return make_f3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3_d sub3(float3_d a, float3_d b) {
    return make_f3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3_d mul3(float3_d a, float s) {
    return make_f3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3_d mul3c(float3_d a, float3_d b) {
    return make_f3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ __forceinline__ float dot3(float3_d a, float3_d b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3_d cross3(float3_d a, float3_d b) {
    return make_f3(a.y * b.z - a.z * b.y,
                   a.z * b.x - a.x * b.z,
                   a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float3_d normalize3(float3_d v) {
    float len = sqrtf(fmaxf(dot3(v, v), 1e-16f));
    float inv = 1.0f / len;
    return mul3(v, inv);
}

__device__ __forceinline__ float4_d mul_mat4_vec4(const GpuMat4& m, float4_d v) {
    float4_d r;
    r.x = m.m[0] * v.x + m.m[4] * v.y + m.m[8]  * v.z + m.m[12] * v.w;
    r.y = m.m[1] * v.x + m.m[5] * v.y + m.m[9]  * v.z + m.m[13] * v.w;
    r.z = m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z + m.m[14] * v.w;
    r.w = m.m[3] * v.x + m.m[7] * v.y + m.m[11] * v.z + m.m[15] * v.w;
    return r;
}

__device__ __forceinline__ float3_d mul_mat3_vec3(const GpuMat4& m, float3_d v) {
    return make_f3(m.m[0] * v.x + m.m[4] * v.y + m.m[8]  * v.z,
                   m.m[1] * v.x + m.m[5] * v.y + m.m[9]  * v.z,
                   m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z);
}

__device__ __forceinline__ float3_d unpack_snorm16_n(const int16_t n[4]) {
    const float inv = 1.0f / 32767.0f;
    return make_f3(fmaxf(-1.0f, float(n[0]) * inv),
                   fmaxf(-1.0f, float(n[1]) * inv),
                   fmaxf(-1.0f, float(n[2]) * inv));
}

__device__ __forceinline__ float3_d srgb_to_linear(float3_d c) {
    float3_d r;
    r.x = (c.x <= 0.04045f) ? (c.x / 12.92f) : powf(fmaxf((c.x + 0.055f) / 1.055f, 1e-6f), 2.4f);
    r.y = (c.y <= 0.04045f) ? (c.y / 12.92f) : powf(fmaxf((c.y + 0.055f) / 1.055f, 1e-6f), 2.4f);
    r.z = (c.z <= 0.04045f) ? (c.z / 12.92f) : powf(fmaxf((c.z + 0.055f) / 1.055f, 1e-6f), 2.4f);
    return r;
}

__device__ __forceinline__ float3_d linear_to_srgb(float3_d c) {
    c.x = clampf(c.x, 0.0f, 1.0f);
    c.y = clampf(c.y, 0.0f, 1.0f);
    c.z = clampf(c.z, 0.0f, 1.0f);
    float3_d r;
    r.x = (c.x <= 0.0031308f) ? (c.x * 12.92f) : (1.055f * powf(fmaxf(c.x, 1e-6f), 1.0f / 2.4f) - 0.055f);
    r.y = (c.y <= 0.0031308f) ? (c.y * 12.92f) : (1.055f * powf(fmaxf(c.y, 1e-6f), 1.0f / 2.4f) - 0.055f);
    r.z = (c.z <= 0.0031308f) ? (c.z * 12.92f) : (1.055f * powf(fmaxf(c.z, 1e-6f), 1.0f / 2.4f) - 0.055f);
    return r;
}

__device__ __forceinline__ float3_d aces_film(float3_d x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    float3_d r;
    r.x = clampf((x.x * (a * x.x + b)) / (x.x * (c * x.x + d) + e), 0.0f, 1.0f);
    r.y = clampf((x.y * (a * x.y + b)) / (x.y * (c * x.y + d) + e), 0.0f, 1.0f);
    r.z = clampf((x.z * (a * x.z + b)) / (x.z * (c * x.z + d) + e), 0.0f, 1.0f);
    return r;
}

__device__ __forceinline__ float4_d sample_rgba8_bilinear(const uint8_t* tex, int w, int h, float u, float v) {
    if (!tex || w <= 0 || h <= 0) {
        float4_d o = {1.f, 1.f, 1.f, 1.f};
        return o;
    }
    u = u - floorf(u);
    v = v - floorf(v);
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int x0 = int(floorf(fx));
    int y0 = int(floorf(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    int x1 = (x0 + 1) % w; if (x1 < 0) x1 += w;
    int y1 = (y0 + 1) % h; if (y1 < 0) y1 += h;
    x0 = x0 % w; if (x0 < 0) x0 += w;
    y0 = y0 % h; if (y0 < 0) y0 += h;

    const float inv = 1.0f / 255.0f;
    const uint8_t* p00 = tex + (y0 * w + x0) * 4;
    const uint8_t* p10 = tex + (y0 * w + x1) * 4;
    const uint8_t* p01 = tex + (y1 * w + x0) * 4;
    const uint8_t* p11 = tex + (y1 * w + x1) * 4;

    float4_d o;
    float w00 = (1.f - tx) * (1.f - ty) * inv;
    float w10 = tx * (1.f - ty) * inv;
    float w01 = (1.f - tx) * ty * inv;
    float w11 = tx * ty * inv;
    o.x = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    o.y = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    o.z = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
    o.w = p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11;
    return o;
}

__device__ __forceinline__ float edge2d(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

__device__ __forceinline__ uint64_t pack_visbuf_key(float z_ndc, uint32_t draw_idx, uint32_t tri_idx) {
    uint32_t d24 = uint32_t(clampf(z_ndc, 0.0f, 1.0f) * 16777215.0f + 0.5f);
    return (uint64_t(d24) << 40) | (uint64_t(draw_idx & 0xFFFFu) << 24) | uint64_t(tri_idx & 0xFFFFFFu);
}

__device__ __forceinline__ bool locate_draw_tri(const CudaDirectDrawDesc* draws, uint32_t draw_count,
                                                uint32_t global_tri, uint32_t& out_draw, uint32_t& out_tri) {
    uint32_t accum = 0;
    for (uint32_t d = 0; d < draw_count; ++d) {
        uint32_t tc = draws[d].index_count / 3u;
        if (global_tri < accum + tc) {
            out_draw = d;
            out_tri = global_tri - accum;
            return true;
        }
        accum += tc;
    }
    return false;
}

__device__ __forceinline__ bool project_tri(const CudaDirectDrawDesc& dr,
                                            const GpuMat4& vp,
                                            uint32_t tri_idx,
                                            int width,
                                            int height,
                                            float sx[3], float sy[3], float sz[3],
                                            float4_d cp[3],
                                            GpuVertex vs[3]) {
    uint32_t base = dr.first_index + tri_idx * 3u;
    uint32_t i0 = dr.d_indices[base + 0u];
    uint32_t i1 = dr.d_indices[base + 1u];
    uint32_t i2 = dr.d_indices[base + 2u];
    if (i0 >= dr.vertex_count || i1 >= dr.vertex_count || i2 >= dr.vertex_count) return false;
    vs[0] = dr.d_verts[i0];
    vs[1] = dr.d_verts[i1];
    vs[2] = dr.d_verts[i2];

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float4_d lp = {vs[k].pos[0], vs[k].pos[1], vs[k].pos[2], 1.0f};
        float4_d wp = mul_mat4_vec4(dr.uniforms.model, lp);
        cp[k] = mul_mat4_vec4(vp, wp);
    }
    if (cp[0].w <= 1e-3f || cp[1].w <= 1e-3f || cp[2].w <= 1e-3f) return false;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float iw = 1.0f / cp[k].w;
        float nx = cp[k].x * iw;
        float ny = cp[k].y * iw;
        float nz = cp[k].z * iw;
        sx[k] = (nx * 0.5f + 0.5f) * float(width);
        sy[k] = (0.5f - ny * 0.5f) * float(height);
        sz[k] = nz;
    }
    return true;
}

__device__ __forceinline__ bool bvh_shadow_occluded(const float3_d orig, const float3_d dir, float max_t,
                                                    const BVHNode* nodes, uint32_t node_count,
                                                    const BVHTriangle* tris, const uint32_t* tri_indices) {
    if (!nodes || node_count == 0u || !tris || !tri_indices) return false;
    float o[3] = {orig.x, orig.y, orig.z};
    float d[3] = {dir.x, dir.y, dir.z};
    float inv_d[3] = {
        fabsf(d[0]) > 1e-12f ? 1.0f / d[0] : 0.0f,
        fabsf(d[1]) > 1e-12f ? 1.0f / d[1] : 0.0f,
        fabsf(d[2]) > 1e-12f ? 1.0f / d[2] : 0.0f
    };

    uint32_t stack[48];
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const BVHNode node = nodes[stack[--sp]];
        float tmin = 0.0f, tmax = max_t;
        bool hit = true;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            float lo = node.bmin[a] - 1e-3f;
            float hi = node.bmax[a] + 1e-3f;
            if (fabsf(d[a]) < 1e-12f) {
                if (o[a] < lo || o[a] > hi) { hit = false; break; }
            } else {
                float t0 = (lo - o[a]) * inv_d[a];
                float t1 = (hi - o[a]) * inv_d[a];
                if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
                tmin = fmaxf(tmin, t0);
                tmax = fminf(tmax, t1);
                if (tmax < tmin) { hit = false; break; }
            }
        }
        if (!hit) continue;
        if (node.count > 0u) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const BVHTriangle& tri = tris[tri_indices[node.left_or_first + i]];
                float e1[3] = {tri.v1[0] - tri.v0[0], tri.v1[1] - tri.v0[1], tri.v1[2] - tri.v0[2]};
                float e2[3] = {tri.v2[0] - tri.v0[0], tri.v2[1] - tri.v0[1], tri.v2[2] - tri.v0[2]};
                float h[3] = {d[1]*e2[2] - d[2]*e2[1], d[2]*e2[0] - d[0]*e2[2], d[0]*e2[1] - d[1]*e2[0]};
                float det = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2];
                if (fabsf(det) < 1e-10f) continue;
                float inv_det = 1.0f / det;
                float s[3] = {o[0] - tri.v0[0], o[1] - tri.v0[1], o[2] - tri.v0[2]};
                float u = (s[0]*h[0] + s[1]*h[1] + s[2]*h[2]) * inv_det;
                if (u < 0.0f || u > 1.0f) continue;
                float q[3] = {s[1]*e1[2] - s[2]*e1[1], s[2]*e1[0] - s[0]*e1[2], s[0]*e1[1] - s[1]*e1[0]};
                float v = (d[0]*q[0] + d[1]*q[1] + d[2]*q[2]) * inv_det;
                if (v < 0.0f || u + v > 1.0f) continue;
                float t = (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2]) * inv_det;
                if (t > 1e-2f && t < max_t) return true;
            }
        } else if (sp + 2 <= 48) {
            stack[sp++] = node.left_or_first;
            stack[sp++] = node.left_or_first + 1u;
        }
    }
    return false;
}

__device__ __forceinline__ float3_d eval_ggx_brdf(float3_d N, float3_d V, float3_d L,
                                                  float3_d albedo, float rough, float metal) {
    float ndl = fmaxf(dot3(N, L), 0.0f);
    if (ndl <= 0.0f) return make_f3(0.f, 0.f, 0.f);
    float ndv = fmaxf(dot3(N, V), 1e-4f);
    float3_d H = normalize3(add3(V, L));
    float ndh = fmaxf(dot3(N, H), 0.0f);
    float hdv = fmaxf(dot3(H, V), 0.0f);

    float r = clampf(rough, 0.045f, 1.0f);
    float a = r * r;
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / fmaxf(3.14159265f * denom * denom, 1e-6f);

    float k = (r + 1.0f);
    k = (k * k) * 0.125f;
    float gv = ndv / (ndv * (1.0f - k) + k);
    float gl = ndl / (ndl * (1.0f - k) + k);
    float G = gv * gl;

    float3_d f0 = make_f3(0.04f + (albedo.x - 0.04f) * metal,
                          0.04f + (albedo.y - 0.04f) * metal,
                          0.04f + (albedo.z - 0.04f) * metal);
    float fres = powf(clampf(1.0f - hdv, 0.0f, 1.0f), 5.0f);
    float3_d F = make_f3(f0.x + (1.0f - f0.x) * fres,
                         f0.y + (1.0f - f0.y) * fres,
                         f0.z + (1.0f - f0.z) * fres);
    float spec_scale = (D * G) / fmaxf(4.0f * ndv * ndl, 1e-4f);
    float3_d spec = mul3(F, spec_scale);
    float3_d diff = make_f3(albedo.x * (1.0f - metal) * (1.0f - F.x) * (1.0f / 3.14159265f),
                            albedo.y * (1.0f - metal) * (1.0f - F.y) * (1.0f / 3.14159265f),
                            albedo.z * (1.0f - metal) * (1.0f - F.z) * (1.0f / 3.14159265f));
    return mul3(add3(diff, spec), ndl);
}

__device__ __forceinline__ float3_d eval_sky(float3_d dir, const GpuFrameConstants& fc) {
    float up = clampf(dir.z * 0.5f + 0.5f, 0.0f, 1.0f);
    float h = powf(clampf(dir.z, 0.0f, 1.0f), 0.55f);
    float3_d sky_z = make_f3(fc.sky_color[0] * 0.65f, fc.sky_color[1] * 0.85f, fc.sky_color[2] * 1.15f);
    float3_d sky_h = make_f3(fc.sky_color[0] * 0.95f + 0.25f, fc.sky_color[1] * 0.95f + 0.28f, fc.sky_color[2] * 0.90f + 0.30f);
    float3_d col = make_f3(sky_h.x + (sky_z.x - sky_h.x) * h,
                           sky_h.y + (sky_z.y - sky_h.y) * h,
                           sky_h.z + (sky_z.z - sky_h.z) * h);
    float sky_int = fmaxf(fc.sun_color[3], 0.25f);
    col = mul3(col, sky_int * (0.45f + 0.55f * up));

    float3_d sdir = normalize3(make_f3(fc.sun_dir[0], fc.sun_dir[1], fc.sun_dir[2]));
    float sd = fmaxf(dot3(dir, sdir), 0.0f);
    float sun_disk = powf(sd, 600.0f) * fc.sun_dir[3] * 1.5f;
    float sun_halo = powf(sd, 24.0f) * fc.sun_dir[3] * 0.08f;
    col = add3(col, mul3(make_f3(fc.sun_color[0], fc.sun_color[1], fc.sun_color[2]), sun_disk + sun_halo));
    return col;
}

// ============================================================================
// Stage 1: Directional Shadow Map Clear & Raster (1024x1024)
// ============================================================================
__global__ void cuda_shadow_clear_kernel(uint32_t* shadow_depth, uint32_t total_px) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_px) shadow_depth[idx] = 0xFFFFFFFFu;
}

__global__ void cuda_shadow_raster_kernel(const GpuFrameConstants* __restrict__ frame,
                                          const CudaDirectDrawDesc* __restrict__ draws,
                                          uint32_t draw_count,
                                          uint32_t total_tris,
                                          int shadow_res,
                                          uint32_t* __restrict__ shadow_depth) {
    uint32_t gtri = blockIdx.x * blockDim.x + threadIdx.x;
    if (gtri >= total_tris) return;
    uint32_t d_idx = 0, t_idx = 0;
    if (!locate_draw_tri(draws, draw_count, gtri, d_idx, t_idx)) return;
    const CudaDirectDrawDesc& dr = draws[d_idx];
    if ((dr.flags & ooovio::kCudaDrawFlagCastShadow) == 0u || !dr.d_verts || !dr.d_indices) return;

    float sx[3], sy[3], sz[3];
    float4_d cp[3];
    GpuVertex vs[3];
    if (!project_tri(dr, frame->cascade_view_proj[0], t_idx, shadow_res, shadow_res, sx, sy, sz, cp, vs)) return;

    float area = edge2d(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    if (fabsf(area) < 1e-4f) return;
    float sign = (area > 0.0f) ? 1.0f : -1.0f;
    float inv_area = 1.0f / (area * sign);

    int min_x = max(0, int(floorf(fminf(sx[0], fminf(sx[1], sx[2])))));
    int max_x = min(shadow_res - 1, int(ceilf(fmaxf(sx[0], fmaxf(sx[1], sx[2])))));
    int min_y = max(0, int(floorf(fminf(sy[0], fminf(sy[1], sy[2])))));
    int max_y = min(shadow_res - 1, int(ceilf(fmaxf(sy[0], fmaxf(sy[1], sy[2])))));
    if (min_x > max_x || min_y > max_y) return;

    // Guard pathological shadow tris spanning entire map
    if ((max_x - min_x + 1) * (max_y - min_y + 1) > 16384) return;

    for (int y = min_y; y <= max_y; ++y) {
        float py = float(y) + 0.5f;
        for (int x = min_x; x <= max_x; ++x) {
            float px = float(x) + 0.5f;
            float w0 = edge2d(sx[1], sy[1], sx[2], sy[2], px, py) * sign;
            float w1 = edge2d(sx[2], sy[2], sx[0], sy[0], px, py) * sign;
            float w2 = edge2d(sx[0], sy[0], sx[1], sy[1], px, py) * sign;
            if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                w0 *= inv_area; w1 *= inv_area; w2 *= inv_area;
                float z = sz[0] * w0 + sz[1] * w1 + sz[2] * w2;
                if (z >= 0.0f && z <= 1.0f) {
                    uint32_t d24 = uint32_t(z * 16777215.0f + 0.5f);
                    atomicMin(&shadow_depth[y * shadow_res + x], d24);
                }
            }
        }
    }
}

// ============================================================================
// Stage 2: 64-bit Visibility Buffer Clear + Two-Tier Rasterizer
// ============================================================================
__global__ void cuda_visbuf_clear_kernel(uint64_t* visbuf, uint32_t total_px) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_px) visbuf[idx] = 0xFFFFFFFFFFFFFFFFull;
}

__global__ void cuda_visbuf_raster_kernel(const GpuFrameConstants* __restrict__ frame,
                                          const CudaDirectDrawDesc* __restrict__ draws,
                                          uint32_t draw_count,
                                          uint32_t total_tris,
                                          int width,
                                          int height,
                                          uint64_t* __restrict__ visbuf,
                                          uint32_t* __restrict__ large_tris,
                                          uint32_t* __restrict__ large_count,
                                          uint32_t max_large_tris) {
    uint32_t gtri = blockIdx.x * blockDim.x + threadIdx.x;
    if (gtri >= total_tris) return;
    uint32_t d_idx = 0, t_idx = 0;
    if (!locate_draw_tri(draws, draw_count, gtri, d_idx, t_idx)) return;
    const CudaDirectDrawDesc& dr = draws[d_idx];
    if (!dr.d_verts || !dr.d_indices) return;

    float sx[3], sy[3], sz[3];
    float4_d cp[3];
    GpuVertex vs[3];
    if (!project_tri(dr, frame->view_proj, t_idx, width, height, sx, sy, sz, cp, vs)) return;

    float area = edge2d(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    if (fabsf(area) < 1e-6f) return;

    int min_x = max(0, int(floorf(fminf(sx[0], fminf(sx[1], sx[2])))));
    int max_x = min(width - 1, int(ceilf(fmaxf(sx[0], fmaxf(sx[1], sx[2])))));
    int min_y = max(0, int(floorf(fminf(sy[0], fminf(sy[1], sy[2])))));
    int max_y = min(height - 1, int(ceilf(fmaxf(sy[0], fmaxf(sy[1], sy[2])))));
    if (min_x > max_x || min_y > max_y) return;

    int bw = max_x - min_x + 1;
    int bh = max_y - min_y + 1;
    if (bw * bh > 512) {
        uint32_t slot = atomicAdd(large_count, 1u);
        if (slot < max_large_tris) {
            large_tris[slot * 2u + 0u] = d_idx;
            large_tris[slot * 2u + 1u] = t_idx;
        }
        return;
    }

    float sign = (area > 0.0f) ? 1.0f : -1.0f;
    float inv_area = 1.0f / (area * sign);
    float iw0_c = 1.0f / cp[0].w, iw1_c = 1.0f / cp[1].w, iw2_c = 1.0f / cp[2].w;
    bool masked = (dr.flags & ooovio::kCudaDrawFlagMasked) != 0u && dr.d_albedo_rgba8 != nullptr;

    // Incremental edge step constants
    float e0_dx = (sy[2] - sy[1]) * sign, e0_dy = -(sx[2] - sx[1]) * sign;
    float e1_dx = (sy[0] - sy[2]) * sign, e1_dy = -(sx[0] - sx[2]) * sign;
    float e2_dx = (sy[1] - sy[0]) * sign, e2_dy = -(sx[1] - sx[0]) * sign;

    float px0 = float(min_x) + 0.5f;
    float py0 = float(min_y) + 0.5f;
    float row_e0 = edge2d(sx[1], sy[1], sx[2], sy[2], px0, py0) * sign;
    float row_e1 = edge2d(sx[2], sy[2], sx[0], sy[0], px0, py0) * sign;
    float row_e2 = edge2d(sx[0], sy[0], sx[1], sy[1], px0, py0) * sign;

    for (int y = min_y; y <= max_y; ++y) {
        float w0 = row_e0, w1 = row_e1, w2 = row_e2;
        uint64_t* row_ptr = visbuf + y * width;
        for (int x = min_x; x <= max_x; ++x) {
            if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                float b0 = w0 * inv_area, b1 = w1 * inv_area, b2 = w2 * inv_area;
                float z = sz[0] * b0 + sz[1] * b1 + sz[2] * b2;
                if (z >= 0.0f && z <= 1.0f) {
                    uint64_t key = pack_visbuf_key(z, d_idx, t_idx);
                    if (key < row_ptr[x]) {
                        bool keep = true;
                        if (masked) {
                            float pw0 = b0 * iw0_c, pw1 = b1 * iw1_c, pw2 = b2 * iw2_c;
                            float inv_sum = 1.0f / fmaxf(pw0 + pw1 + pw2, 1e-8f);
                            float u = (vs[0].u * pw0 + vs[1].u * pw1 + vs[2].u * pw2) * inv_sum;
                            float v = (vs[0].v * pw0 + vs[1].v * pw1 + vs[2].v * pw2) * inv_sum;
                            if (sample_rgba8_bilinear(dr.d_albedo_rgba8, dr.albedo_w, dr.albedo_h, u, v).w < dr.opacity_mask_clip) {
                                keep = false;
                            }
                        }
                        if (keep) {
                            atomicMin(reinterpret_cast<unsigned long long*>(&row_ptr[x]),
                                      static_cast<unsigned long long>(key));
                        }
                    }
                }
            }
            w0 += e0_dx; w1 += e1_dx; w2 += e2_dx;
        }
        row_e0 += e0_dy; row_e1 += e1_dy; row_e2 += e2_dy;
    }
}

__global__ void cuda_visbuf_large_tri_kernel(const GpuFrameConstants* __restrict__ frame,
                                             const CudaDirectDrawDesc* __restrict__ draws,
                                             const uint32_t* __restrict__ large_tris,
                                             const uint32_t* __restrict__ large_count,
                                             uint32_t max_large_tris,
                                             int width,
                                             int height,
                                             uint64_t* __restrict__ visbuf) {
    uint32_t idx = blockIdx.x;
    uint32_t n = min(*large_count, max_large_tris);
    if (idx >= n) return;
    uint32_t d_idx = large_tris[idx * 2u + 0u];
    uint32_t t_idx = large_tris[idx * 2u + 1u];
    const CudaDirectDrawDesc& dr = draws[d_idx];

    float sx[3], sy[3], sz[3];
    float4_d cp[3];
    GpuVertex vs[3];
    if (!project_tri(dr, frame->view_proj, t_idx, width, height, sx, sy, sz, cp, vs)) return;

    float area = edge2d(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    if (fabsf(area) < 1e-6f) return;
    float sign = (area > 0.0f) ? 1.0f : -1.0f;
    float inv_area = 1.0f / (area * sign);
    float iw0_c = 1.0f / cp[0].w, iw1_c = 1.0f / cp[1].w, iw2_c = 1.0f / cp[2].w;
    bool masked = (dr.flags & ooovio::kCudaDrawFlagMasked) != 0u && dr.d_albedo_rgba8 != nullptr;

    int min_x = max(0, int(floorf(fminf(sx[0], fminf(sx[1], sx[2])))));
    int max_x = min(width - 1, int(ceilf(fmaxf(sx[0], fmaxf(sx[1], sx[2])))));
    int min_y = max(0, int(floorf(fminf(sy[0], fminf(sy[1], sy[2])))));
    int max_y = min(height - 1, int(ceilf(fmaxf(sy[0], fmaxf(sy[1], sy[2])))));
    int bw = max_x - min_x + 1;
    int bh = max_y - min_y + 1;
    int total = bw * bh;
    if (total <= 0) return;

    for (int p = int(threadIdx.x); p < total; p += int(blockDim.x)) {
        int dy = p / bw;
        int dx = p - dy * bw;
        int x = min_x + dx;
        int y = min_y + dy;
        float px = float(x) + 0.5f;
        float py = float(y) + 0.5f;
        float w0 = edge2d(sx[1], sy[1], sx[2], sy[2], px, py) * sign;
        float w1 = edge2d(sx[2], sy[2], sx[0], sy[0], px, py) * sign;
        float w2 = edge2d(sx[0], sy[0], sx[1], sy[1], px, py) * sign;
        if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
            float b0 = w0 * inv_area, b1 = w1 * inv_area, b2 = w2 * inv_area;
            float z = sz[0] * b0 + sz[1] * b1 + sz[2] * b2;
            if (z >= 0.0f && z <= 1.0f) {
                uint64_t key = pack_visbuf_key(z, d_idx, t_idx);
                if (key < visbuf[y * width + x]) {
                    bool keep = true;
                    if (masked) {
                        float pw0 = b0 * iw0_c, pw1 = b1 * iw1_c, pw2 = b2 * iw2_c;
                        float inv_sum = 1.0f / fmaxf(pw0 + pw1 + pw2, 1e-8f);
                        float u = (vs[0].u * pw0 + vs[1].u * pw1 + vs[2].u * pw2) * inv_sum;
                        float v = (vs[0].v * pw0 + vs[1].v * pw1 + vs[2].v * pw2) * inv_sum;
                        if (sample_rgba8_bilinear(dr.d_albedo_rgba8, dr.albedo_w, dr.albedo_h, u, v).w < dr.opacity_mask_clip) {
                            keep = false;
                        }
                    }
                    if (keep) {
                        atomicMin(reinterpret_cast<unsigned long long*>(&visbuf[y * width + x]),
                                  static_cast<unsigned long long>(key));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Stage 3: Full GGX PBR Shading + Sky + 3x3 PCF Shadow + Optional BVH RT Shadow
// ============================================================================
__global__ void cuda_pbr_shade_kernel(const GpuFrameConstants* __restrict__ frame,
                                      const CudaDirectDrawDesc* __restrict__ draws,
                                      uint32_t draw_count,
                                      int width,
                                      int height,
                                      int shadow_res,
                                      const uint64_t* __restrict__ visbuf,
                                      const uint32_t* __restrict__ shadow_depth,
                                      const BVHNode* __restrict__ bvh_nodes,
                                      uint32_t bvh_node_count,
                                      const BVHTriangle* __restrict__ bvh_tris,
                                      const uint32_t* __restrict__ bvh_tri_indices,
                                      uint8_t* __restrict__ color_rgba8,
                                      uint32_t* __restrict__ pick_id,
                                      CudaDirectRenderStats* __restrict__ stats) {
    int x = int(blockIdx.x * blockDim.x + threadIdx.x);
    int y = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    const GpuFrameConstants& fc = *frame;
    const uint32_t pidx = uint32_t(y * width + x);
    const uint64_t key = visbuf[pidx];
    const float exposure = powf(2.0f, fc.sky_color[3]);
    float3_d cam_pos = make_f3(fc.camera_pos[0], fc.camera_pos[1], fc.camera_pos[2]);

    float3_d hdr = make_f3(0.f, 0.f, 0.f);
    uint32_t out_pick = 0u;

    if (key == 0xFFFFFFFFFFFFFFFFull) {
        // Sky hit via inv_view_proj
        float ndc_x = ((float(x) + 0.5f) / float(width)) * 2.0f - 1.0f;
        float ndc_y = 1.0f - ((float(y) + 0.5f) / float(height)) * 2.0f;
        float4_d near_w = mul_mat4_vec4(fc.inv_view_proj, {ndc_x, ndc_y, 0.0f, 1.0f});
        float4_d far_w  = mul_mat4_vec4(fc.inv_view_proj, {ndc_x, ndc_y, 1.0f, 1.0f});
        float3_d np = mul3(make_f3(near_w.x, near_w.y, near_w.z), 1.0f / fmaxf(fabsf(near_w.w), 1e-6f));
        float3_d fp = mul3(make_f3(far_w.x, far_w.y, far_w.z),   1.0f / fmaxf(fabsf(far_w.w), 1e-6f));
        float3_d rdir = normalize3(sub3(fp, np));
        hdr = eval_sky(rdir, fc);
    } else {
        uint32_t d_idx = uint32_t((key >> 24) & 0xFFFFu);
        uint32_t t_idx = uint32_t(key & 0xFFFFFFu);
        if (d_idx < draw_count) {
            const CudaDirectDrawDesc& dr = draws[d_idx];
            out_pick = dr.actor_pick_id;
            uint32_t base = dr.first_index + t_idx * 3u;
            GpuVertex v0 = dr.d_verts[dr.d_indices[base + 0u]];
            GpuVertex v1 = dr.d_verts[dr.d_indices[base + 1u]];
            GpuVertex v2 = dr.d_verts[dr.d_indices[base + 2u]];

            float4_d wp0 = mul_mat4_vec4(dr.uniforms.model, {v0.pos[0], v0.pos[1], v0.pos[2], 1.0f});
            float4_d wp1 = mul_mat4_vec4(dr.uniforms.model, {v1.pos[0], v1.pos[1], v1.pos[2], 1.0f});
            float4_d wp2 = mul_mat4_vec4(dr.uniforms.model, {v2.pos[0], v2.pos[1], v2.pos[2], 1.0f});
            float4_d c0 = mul_mat4_vec4(fc.view_proj, wp0);
            float4_d c1 = mul_mat4_vec4(fc.view_proj, wp1);
            float4_d c2 = mul_mat4_vec4(fc.view_proj, wp2);

            float sx0 = (c0.x / c0.w * 0.5f + 0.5f) * float(width);
            float sy0 = (0.5f - c0.y / c0.w * 0.5f) * float(height);
            float sx1 = (c1.x / c1.w * 0.5f + 0.5f) * float(width);
            float sy1 = (0.5f - c1.y / c1.w * 0.5f) * float(height);
            float sx2 = (c2.x / c2.w * 0.5f + 0.5f) * float(width);
            float sy2 = (0.5f - c2.y / c2.w * 0.5f) * float(height);

            float px = float(x) + 0.5f, py = float(y) + 0.5f;
            float area = edge2d(sx0, sy0, sx1, sy1, sx2, sy2);
            float inv_a = (fabsf(area) > 1e-8f) ? (1.0f / area) : 0.0f;
            float b0 = edge2d(sx1, sy1, sx2, sy2, px, py) * inv_a;
            float b1 = edge2d(sx2, sy2, sx0, sy0, px, py) * inv_a;
            float b2 = 1.0f - b0 - b1;
            float pw0 = b0 / fmaxf(c0.w, 1e-5f);
            float pw1 = b1 / fmaxf(c1.w, 1e-5f);
            float pw2 = b2 / fmaxf(c2.w, 1e-5f);
            float inv_s = 1.0f / fmaxf(pw0 + pw1 + pw2, 1e-8f);
            float w0 = pw0 * inv_s, w1 = pw1 * inv_s, w2 = pw2 * inv_s;

            float3_d wpos = make_f3(wp0.x * w0 + wp1.x * w1 + wp2.x * w2,
                                    wp0.y * w0 + wp1.y * w1 + wp2.y * w2,
                                    wp0.z * w0 + wp1.z * w1 + wp2.z * w2);
            float3_d V = normalize3(sub3(cam_pos, wpos));

            float3_d n0 = unpack_snorm16_n(v0.normal);
            float3_d n1 = unpack_snorm16_n(v1.normal);
            float3_d n2 = unpack_snorm16_n(v2.normal);
            float3_d ln = make_f3(n0.x * w0 + n1.x * w1 + n2.x * w2,
                                  n0.y * w0 + n1.y * w1 + n2.y * w2,
                                  n0.z * w0 + n1.z * w1 + n2.z * w2);
            float3_d N = normalize3(mul_mat3_vec3(dr.uniforms.model, ln));
            if (dot3(N, V) < 0.0f) N = mul3(N, -1.0f);

            float u = v0.u * w0 + v1.u * w1 + v2.u * w2;
            float v = v0.v * w0 + v1.v * w1 + v2.v * w2;

            // Optional normal mapping via triangle tangent frame
            if (dr.d_normal_rgba8 && dr.uniforms.material_flags[0] > 0.5f) {
                float4_d nt = sample_rgba8_bilinear(dr.d_normal_rgba8, dr.normal_w, dr.normal_h, u, v);
                float3_d tn = make_f3(nt.x * 2.0f - 1.0f, nt.y * 2.0f - 1.0f, nt.z * 2.0f - 1.0f);
                float3_d e1 = sub3(make_f3(wp1.x, wp1.y, wp1.z), make_f3(wp0.x, wp0.y, wp0.z));
                float3_d e2 = sub3(make_f3(wp2.x, wp2.y, wp2.z), make_f3(wp0.x, wp0.y, wp0.z));
                float du1 = v1.u - v0.u, dv1 = v1.v - v0.v;
                float du2 = v2.u - v0.u, dv2 = v2.v - v0.v;
                float det = du1 * dv2 - du2 * dv1;
                if (fabsf(det) > 1e-6f) {
                    float idet = 1.0f / det;
                    float3_d T = normalize3(mul3(sub3(mul3(e1, dv2), mul3(e2, dv1)), idet));
                    T = normalize3(sub3(T, mul3(N, dot3(N, T))));
                    float3_d B = cross3(N, T);
                    N = normalize3(add3(add3(mul3(T, tn.x), mul3(B, tn.y)), mul3(N, tn.z)));
                }
            }

            // Albedo (vertex color * draw base_color * optional albedo texture)
            const float inv255 = 1.0f / 255.0f;
            float3_d vc = make_f3((v0.color[0] * w0 + v1.color[0] * w1 + v2.color[0] * w2) * inv255,
                                  (v0.color[1] * w0 + v1.color[1] * w1 + v2.color[1] * w2) * inv255,
                                  (v0.color[2] * w0 + v1.color[2] * w1 + v2.color[2] * w2) * inv255);
            vc = srgb_to_linear(vc);
            float3_d albedo = make_f3(dr.uniforms.base_color[0] * vc.x,
                                      dr.uniforms.base_color[1] * vc.y,
                                      dr.uniforms.base_color[2] * vc.z);
            if (dr.d_albedo_rgba8 && dr.uniforms.material_params[3] > 0.5f) {
                float4_d at = sample_rgba8_bilinear(dr.d_albedo_rgba8, dr.albedo_w, dr.albedo_h, u, v);
                float3_d lin = srgb_to_linear(make_f3(at.x, at.y, at.z));
                albedo = mul3c(albedo, lin);
            }

            float rough = dr.uniforms.material_params[0];
            float metal = dr.uniforms.material_params[1];
            if (dr.d_rough_rgba8 && dr.uniforms.material_flags[1] > 0.5f) {
                float4_d rt = sample_rgba8_bilinear(dr.d_rough_rgba8, dr.rough_w, dr.rough_h, u, v);
                if (dr.uniforms.material_flags[1] > 1.5f) {
                    rough = rt.y;
                    metal = rt.z;
                } else {
                    rough = rt.x;
                }
            }

            // Directional Sun + 3x3 PCF shadow map + optional BVH ray-traced shadow
            float3_d L_sun = normalize3(make_f3(fc.sun_dir[0], fc.sun_dir[1], fc.sun_dir[2]));
            float shadow = 1.0f;
            if (fc.shadow_params[0] > 0.5f && shadow_depth && shadow_res > 0) {
                float4_d sp = mul_mat4_vec4(fc.cascade_view_proj[0], {wpos.x, wpos.y, wpos.z, 1.0f});
                if (sp.w > 1e-4f) {
                    float su = (sp.x / sp.w) * 0.5f + 0.5f;
                    float sv = 0.5f - (sp.y / sp.w) * 0.5f;
                    float sz = sp.z / sp.w;
                    float bias = fmaxf(fc.shadow_params[1], 0.002f);
                    if (su >= 0.0f && su <= 1.0f && sv >= 0.0f && sv <= 1.0f && sz >= 0.0f && sz <= 1.0f) {
                        int cx = int(su * float(shadow_res));
                        int cy = int(sv * float(shadow_res));
                        float lit = 0.0f;
                        for (int oy = -1; oy <= 1; ++oy) {
                            for (int ox = -1; ox <= 1; ++ox) {
                                int tx = min(shadow_res - 1, max(0, cx + ox));
                                int ty = min(shadow_res - 1, max(0, cy + oy));
                                uint32_t sd24 = shadow_depth[ty * shadow_res + tx];
                                float s_z = (sd24 == 0xFFFFFFFFu) ? 1.0f : (float(sd24) / 16777215.0f);
                                lit += (sz - bias <= s_z) ? 1.0f : 0.0f;
                            }
                        }
                        shadow = lit * (1.0f / 9.0f);
                    }
                }
            }
            if (shadow > 0.01f && bvh_nodes && bvh_node_count > 0u && dot3(N, L_sun) > 0.0f) {
                float3_d ro = add3(wpos, mul3(N, 1.5f));
                if (bvh_shadow_occluded(ro, L_sun, 50000.0f, bvh_nodes, bvh_node_count, bvh_tris, bvh_tri_indices)) {
                    shadow = 0.0f;
                }
                if (stats) atomicAdd(&stats->rt_shadow_rays, 1u);
            }

            float3_d sun_rad = mul3(make_f3(fc.sun_color[0], fc.sun_color[1], fc.sun_color[2]), fc.sun_dir[3]);
            hdr = add3(hdr, mul3c(eval_ggx_brdf(N, V, L_sun, albedo, rough, metal), mul3(sun_rad, shadow)));

            // Point lights
            int pt_cnt = min(16, max(0, int(fc.post_params[3] + 0.5f)));
            for (int li = 0; li < pt_cnt; ++li) {
                const auto& pl = fc.point_lights[li];
                float3_d to_l = sub3(make_f3(pl.pos_radius[0], pl.pos_radius[1], pl.pos_radius[2]), wpos);
                float d2 = dot3(to_l, to_l);
                float rad = fmaxf(pl.pos_radius[3], 1.0f);
                if (d2 >= rad * rad) continue;
                float dist = sqrtf(fmaxf(d2, 1e-4f));
                float att = clampf(1.0f - (d2 / (rad * rad)), 0.0f, 1.0f);
                att = (att * att) / fmaxf(1.0f + d2 * 0.0001f, 1e-4f);
                float3_d lrad = mul3(make_f3(pl.color_inten[0], pl.color_inten[1], pl.color_inten[2]), pl.color_inten[3] * att);
                hdr = add3(hdr, mul3c(eval_ggx_brdf(N, V, mul3(to_l, 1.0f / dist), albedo, rough, metal), lrad));
            }

            // Spot lights
            int sp_cnt = min(8, max(0, int(fc.cascade_splits[3] + 0.5f)));
            for (int li = 0; li < sp_cnt; ++li) {
                const auto& sl = fc.spot_lights[li];
                float3_d to_l = sub3(make_f3(sl.pos_radius[0], sl.pos_radius[1], sl.pos_radius[2]), wpos);
                float d2 = dot3(to_l, to_l);
                float rad = fmaxf(sl.pos_radius[3], 1.0f);
                if (d2 >= rad * rad) continue;
                float dist = sqrtf(fmaxf(d2, 1e-4f));
                float3_d L = mul3(to_l, 1.0f / dist);
                float3_d sdir = make_f3(sl.dir_cos_outer[0], sl.dir_cos_outer[1], sl.dir_cos_outer[2]);
                float cd = dot3(mul3(L, -1.0f), sdir);
                float cone = clampf((cd - sl.dir_cos_outer[3]) / fmaxf(sl.cos_inner_pad[0] - sl.dir_cos_outer[3], 1e-4f), 0.0f, 1.0f);
                if (cone <= 0.0f) continue;
                float att = clampf(1.0f - (d2 / (rad * rad)), 0.0f, 1.0f);
                att = (att * att * cone) / fmaxf(1.0f + d2 * 0.0001f, 1e-4f);
                float3_d lrad = mul3(make_f3(sl.color_inten[0], sl.color_inten[1], sl.color_inten[2]), sl.color_inten[3] * att);
                hdr = add3(hdr, mul3c(eval_ggx_brdf(N, V, L, albedo, rough, metal), lrad));
            }

            // Rect lights (center-area approximation matching DX12/Vulkan)
            int rc_cnt = min(4, max(0, int(fc.fog_color[3] + 0.5f)));
            for (int li = 0; li < rc_cnt; ++li) {
                const auto& rl = fc.rect_lights[li];
                float3_d to_l = sub3(make_f3(rl.pos_radius[0], rl.pos_radius[1], rl.pos_radius[2]), wpos);
                float d2 = dot3(to_l, to_l);
                float rad = fmaxf(rl.pos_radius[3], 1.0f);
                if (d2 >= rad * rad) continue;
                float dist = sqrtf(fmaxf(d2, 1e-4f));
                float att = clampf(1.0f - (d2 / (rad * rad)), 0.0f, 1.0f);
                att = (att * att) / fmaxf(1.0f + d2 * 0.0001f, 1e-4f);
                float3_d lrad = mul3(make_f3(rl.color_inten[0], rl.color_inten[1], rl.color_inten[2]), rl.color_inten[3] * att);
                hdr = add3(hdr, mul3c(eval_ggx_brdf(N, V, mul3(to_l, 1.0f / dist), albedo, rough, metal), lrad));
            }

            // Hemisphere Sky IBL + L1 SH GI bounce
            float hemi = clampf(N.z * 0.5f + 0.5f, 0.0f, 1.0f);
            float sky_int = fmaxf(fc.sun_color[3], 0.2f);
            float3_d ground_amb = make_f3(fc.sky_color[0] * 0.22f, fc.sky_color[1] * 0.20f, fc.sky_color[2] * 0.18f);
            float3_d sky_amb = make_f3(fc.sky_color[0] * 0.72f, fc.sky_color[1] * 0.78f, fc.sky_color[2] * 0.90f);
            float3_d sh_gi = make_f3(
                fc.gi_sh[0][0] + fc.gi_sh[1][0] * N.x + fc.gi_sh[2][0] * N.y + fc.gi_sh[3][0] * N.z,
                fc.gi_sh[0][1] + fc.gi_sh[1][1] * N.x + fc.gi_sh[2][1] * N.y + fc.gi_sh[3][1] * N.z,
                fc.gi_sh[0][2] + fc.gi_sh[1][2] * N.x + fc.gi_sh[2][2] * N.y + fc.gi_sh[3][2] * N.z);
            float3_d amb = add3(mul3(make_f3(ground_amb.x + (sky_amb.x - ground_amb.x) * hemi,
                                             ground_amb.y + (sky_amb.y - ground_amb.y) * hemi,
                                             ground_amb.z + (sky_amb.z - ground_amb.z) * hemi), sky_int * 0.65f),
                                make_f3(fmaxf(sh_gi.x, 0.0f), fmaxf(sh_gi.y, 0.0f), fmaxf(sh_gi.z, 0.0f)));
            hdr = add3(hdr, mul3c(albedo, mul3(amb, 1.0f - metal * 0.65f)));

            // Exponential height fog
            if (fc.fog_params[0] > 0.0f) {
                float dist = sqrtf(dot3(sub3(wpos, cam_pos), sub3(wpos, cam_pos)));
                float fd = fmaxf(0.0f, dist - fc.fog_params[3]);
                float fog_f = clampf(1.0f - expf(-fd * fc.fog_params[0]), 0.0f, clampf(fc.fog_params[2], 0.0f, 1.0f));
                float3_d fcol = make_f3(fc.fog_color[0], fc.fog_color[1], fc.fog_color[2]);
                hdr = make_f3(hdr.x + (fcol.x - hdr.x) * fog_f,
                              hdr.y + (fcol.y - hdr.y) * fog_f,
                              hdr.z + (fcol.z - hdr.z) * fog_f);
            }
            if (stats) atomicAdd(&stats->pixels_shaded, 1u);
        }
    }

    // Scene tint, exposure, ACES Filmic, sRGB
    hdr = make_f3(hdr.x * fc.scene_tint[0] * exposure,
                  hdr.y * fc.scene_tint[1] * exposure,
                  hdr.z * fc.scene_tint[2] * exposure);
    float3_d ldr = linear_to_srgb(aces_film(hdr));
    uint32_t out_off = pidx * 4u;
    color_rgba8[out_off + 0u] = uint8_t(clampf(ldr.x * 255.0f + 0.5f, 0.0f, 255.0f));
    color_rgba8[out_off + 1u] = uint8_t(clampf(ldr.y * 255.0f + 0.5f, 0.0f, 255.0f));
    color_rgba8[out_off + 2u] = uint8_t(clampf(ldr.z * 255.0f + 0.5f, 0.0f, 255.0f));
    color_rgba8[out_off + 3u] = 255u;
    if (pick_id) pick_id[pidx] = out_pick;
}

// ============================================================================
// Stage 4: Alpha-Blended HUD Overlay Kernel
// ============================================================================
__global__ void cuda_hud_overlay_kernel(const CudaHudQuadGpu* __restrict__ quads,
                                        uint32_t quad_count,
                                        uint8_t* __restrict__ color_rgba8,
                                        int width,
                                        int height) {
    int x = int(blockIdx.x * blockDim.x + threadIdx.x);
    int y = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;

    float fx = float(x) + 0.5f;
    float fy = float(y) + 0.5f;
    uint32_t off = uint32_t(y * width + x) * 4u;
    float dr = float(color_rgba8[off + 0u]) / 255.0f;
    float dg = float(color_rgba8[off + 1u]) / 255.0f;
    float db = float(color_rgba8[off + 2u]) / 255.0f;

    for (uint32_t i = 0; i < quad_count; ++i) {
        const CudaHudQuadGpu& q = quads[i];
        if (fx < q.x || fx > q.x + q.w || fy < q.y || fy > q.y + q.h) continue;
        float sr = q.r, sg = q.g, sb = q.b, sa = q.a;
        if (q.is_text == 3u && q.d_tex_rgba8 && q.tex_w > 0 && q.tex_h > 0) {
            float u = q.u0 + ((fx - q.x) / fmaxf(q.w, 1.0f)) * (q.u1 - q.u0);
            float v = q.v0 + ((fy - q.y) / fmaxf(q.h, 1.0f)) * (q.v1 - q.v0);
            float4_d t = sample_rgba8_bilinear(q.d_tex_rgba8, q.tex_w, q.tex_h, u, v);
            sr *= t.x; sg *= t.y; sb *= t.z; sa *= t.w;
        }
        sa = clampf(sa, 0.0f, 1.0f);
        dr = sr * sa + dr * (1.0f - sa);
        dg = sg * sa + dg * (1.0f - sa);
        db = sb * sa + db * (1.0f - sa);
    }

    color_rgba8[off + 0u] = uint8_t(clampf(dr * 255.0f + 0.5f, 0.0f, 255.0f));
    color_rgba8[off + 1u] = uint8_t(clampf(dg * 255.0f + 0.5f, 0.0f, 255.0f));
    color_rgba8[off + 2u] = uint8_t(clampf(db * 255.0f + 0.5f, 0.0f, 255.0f));
    color_rgba8[off + 3u] = 255u;
}

} // namespace

extern "C" int ooovio_cuda_direct_render_frame(
    const GpuFrameConstants* d_frame,
    const CudaDirectDrawDesc* d_draws,
    uint32_t draw_count,
    uint32_t total_tris,
    uint32_t total_shadow_tris,
    int width,
    int height,
    int shadow_res,
    uint64_t* d_visbuf,
    uint32_t* d_shadow_depth,
    uint32_t* d_large_tris,
    uint32_t* d_large_count,
    uint32_t max_large_tris,
    uint8_t* d_color_rgba8,
    uint32_t* d_pick_id,
    const BVHNode* d_bvh_nodes,
    uint32_t bvh_node_count,
    const BVHTriangle* d_bvh_tris,
    const uint32_t* d_bvh_tri_indices,
    CudaDirectRenderStats* d_stats,
    void* cuda_stream)
{
    if (!d_frame || !d_visbuf || !d_color_rgba8 || width <= 0 || height <= 0) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const uint32_t total_px = uint32_t(width) * uint32_t(height);

    // Stage 1: Shadow map clear & raster
    if (d_shadow_depth && shadow_res > 0) {
        uint32_t s_px = uint32_t(shadow_res) * uint32_t(shadow_res);
        cuda_shadow_clear_kernel<<<(s_px + 255u) / 256u, 256u, 0, stream>>>(d_shadow_depth, s_px);
        if (d_draws && draw_count > 0u && total_shadow_tris > 0u) {
            cuda_shadow_raster_kernel<<<(total_tris + 127u) / 128u, 128u, 0, stream>>>(
                d_frame, d_draws, draw_count, total_tris, shadow_res, d_shadow_depth);
        }
    }

    // Stage 2: Visibility buffer clear & two-tier raster
    cuda_visbuf_clear_kernel<<<(total_px + 255u) / 256u, 256u, 0, stream>>>(d_visbuf, total_px);
    if (d_large_count) cudaMemsetAsync(d_large_count, 0, sizeof(uint32_t), stream);
    if (d_stats) cudaMemsetAsync(d_stats, 0, sizeof(CudaDirectRenderStats), stream);

    if (d_draws && draw_count > 0u && total_tris > 0u) {
        cuda_visbuf_raster_kernel<<<(total_tris + 127u) / 128u, 128u, 0, stream>>>(
            d_frame, d_draws, draw_count, total_tris, width, height, d_visbuf,
            d_large_tris, d_large_count, max_large_tris);
        if (d_large_tris && d_large_count && max_large_tris > 0u) {
            // Bound launch grid by conservative min(total_tris, max_large_tris) when large tris exist;
            // kernel exits immediately if blockIdx.x >= *large_count (zero host sync!).
            uint32_t launch_blocks = (total_tris < max_large_tris) ? total_tris : max_large_tris;
            if (launch_blocks > 0u) {
                cuda_visbuf_large_tri_kernel<<<launch_blocks, 128u, 0, stream>>>(
                    d_frame, d_draws, d_large_tris, d_large_count, max_large_tris,
                    width, height, d_visbuf);
            }
        }
    }

    // Stage 3: Full GGX PBR shade + sky + shadows + optional BVH RT shadow
    dim3 block(16, 16);
    dim3 grid((uint32_t(width) + 15u) / 16u, (uint32_t(height) + 15u) / 16u);
    cuda_pbr_shade_kernel<<<grid, block, 0, stream>>>(
        d_frame, d_draws, draw_count, width, height, shadow_res,
        d_visbuf, d_shadow_depth, d_bvh_nodes, bvh_node_count, d_bvh_tris, d_bvh_tri_indices,
        d_color_rgba8, d_pick_id, d_stats);

    return static_cast<int>(cudaGetLastError());
}

extern "C" int ooovio_cuda_hud_overlay(
    const CudaHudQuadGpu* d_quads,
    uint32_t quad_count,
    uint8_t* d_color_rgba8,
    int width,
    int height,
    void* cuda_stream)
{
    if (!d_quads || quad_count == 0u || !d_color_rgba8 || width <= 0 || height <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 block(16, 16);
    dim3 grid((uint32_t(width) + 15u) / 16u, (uint32_t(height) + 15u) / 16u);
    cuda_hud_overlay_kernel<<<grid, block, 0, stream>>>(d_quads, quad_count, d_color_rgba8, width, height);
    return static_cast<int>(cudaGetLastError());
}
