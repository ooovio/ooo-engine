#include "ooovio/rhi.h"
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ inline void mat4_mul_point(const ooovio::GpuMat4& m, const float p[3], float out[3]) {
    out[0] = m.m[0] * p[0] + m.m[4] * p[1] + m.m[8]  * p[2] + m.m[12];
    out[1] = m.m[1] * p[0] + m.m[5] * p[1] + m.m[9]  * p[2] + m.m[13];
    out[2] = m.m[2] * p[0] + m.m[6] * p[1] + m.m[10] * p[2] + m.m[14];
}

__device__ inline void mat4_mul_vec(const ooovio::GpuMat4& m, const float v[3], float out[3]) {
    out[0] = m.m[0] * v[0] + m.m[4] * v[1] + m.m[8]  * v[2];
    out[1] = m.m[1] * v[0] + m.m[5] * v[1] + m.m[9]  * v[2];
    out[2] = m.m[2] * v[0] + m.m[6] * v[1] + m.m[10] * v[2];
}

__device__ inline int16_t pack_snorm16_dev(float v) {
    float c = fminf(1.f, fmaxf(-1.f, v));
    return static_cast<int16_t>(lrintf(c * 32767.f));
}

__device__ inline bool unpack_tangent_dev(const float n[3], int16_t packed_t, float out_t[3], float& out_sign) {
    const uint16_t code = static_cast<uint16_t>(packed_t);
    if (code == 0u) return false;
    const float up[3] = {fabsf(n[2]) < 0.999f ? 0.f : 1.f, 0.f, fabsf(n[2]) < 0.999f ? 1.f : 0.f};
    float t0[3] = {up[1]*n[2] - up[2]*n[1], up[2]*n[0] - up[0]*n[2], up[0]*n[1] - up[1]*n[0]};
    float t0l = sqrtf(t0[0]*t0[0] + t0[1]*t0[1] + t0[2]*t0[2]);
    if (t0l > 1e-7f) { t0[0] /= t0l; t0[1] /= t0l; t0[2] /= t0l; }
    float b0[3] = {n[1]*t0[2] - n[2]*t0[1], n[2]*t0[0] - n[0]*t0[2], n[0]*t0[1] - n[1]*t0[0]};
    out_sign = ((code & 1u) != 0u) ? -1.f : 1.f;
    const uint32_t q = static_cast<uint32_t>(code >> 1u);
    const float ang = (static_cast<float>(q - 1u) * (1.f / 32765.f) - 0.5f) * 6.2831853f;
    const float ca = cosf(ang), sa = sinf(ang);
    out_t[0] = t0[0] * ca + b0[0] * sa;
    out_t[1] = t0[1] * ca + b0[1] * sa;
    out_t[2] = t0[2] * ca + b0[2] * sa;
    return true;
}

__device__ inline int16_t pack_tangent_dev(const float n[3], const float t[3], float sign_v) {
    const float ndt = n[0]*t[0] + n[1]*t[1] + n[2]*t[2];
    float tp[3] = {t[0] - n[0]*ndt, t[1] - n[1]*ndt, t[2] - n[2]*ndt};
    const float tl = sqrtf(tp[0]*tp[0] + tp[1]*tp[1] + tp[2]*tp[2]);
    if (tl < 1e-6f) return 0;
    tp[0] /= tl; tp[1] /= tl; tp[2] /= tl;
    const float up[3] = {fabsf(n[2]) < 0.999f ? 0.f : 1.f, 0.f, fabsf(n[2]) < 0.999f ? 1.f : 0.f};
    float t0[3] = {up[1]*n[2] - up[2]*n[1], up[2]*n[0] - up[0]*n[2], up[0]*n[1] - up[1]*n[0]};
    float t0l = sqrtf(t0[0]*t0[0] + t0[1]*t0[1] + t0[2]*t0[2]);
    if (t0l > 1e-7f) { t0[0] /= t0l; t0[1] /= t0l; t0[2] /= t0l; }
    float b0[3] = {n[1]*t0[2] - n[2]*t0[1], n[2]*t0[0] - n[0]*t0[2], n[0]*t0[1] - n[1]*t0[0]};
    const float ang = atan2f(tp[0]*b0[0] + tp[1]*b0[1] + tp[2]*b0[2],
                             tp[0]*t0[0] + tp[1]*t0[1] + tp[2]*t0[2]);
    const float norm = ang * (1.f / 6.2831853f) + 0.5f;
    const uint32_t q = static_cast<uint32_t>(fminf(fmaxf(lrintf(norm * 32765.f), 0.f), 32765.f)) + 1u;
    return static_cast<int16_t>(static_cast<uint16_t>((q << 1u) | (sign_v < 0.f ? 1u : 0u)));
}

__global__ void skin_and_morph_cuda_kernel(
    const ooovio::GpuSkinVertex* __restrict__ in_verts, uint32_t vertex_count,
    const ooovio::GpuMat4* __restrict__ bones, uint32_t bone_count,
    const ooovio::GpuMorphDelta* __restrict__ deltas, uint32_t delta_count,
    ooovio::GpuVertex* __restrict__ out_verts)
{
    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= vertex_count) return;

    const ooovio::GpuSkinVertex sv = in_verts[vid];
    float p[3] = {sv.pos[0], sv.pos[1], sv.pos[2]};
    float n[3] = {
        sv.normal[0] * (1.f / 32767.f),
        sv.normal[1] * (1.f / 32767.f),
        sv.normal[2] * (1.f / 32767.f)
    };
    float n0len = sqrtf(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
    float n0[3] = {n0len > 1e-7f ? n[0]/n0len : 0.f, n0len > 1e-7f ? n[1]/n0len : 0.f, n0len > 1e-7f ? n[2]/n0len : 1.f};
    float tv[3] = {0.f, 0.f, 0.f};
    float ts = 1.f;
    bool has_tan = unpack_tangent_dev(n0, sv.normal[3], tv, ts);

    if (sv.source_vertex_id < delta_count) {
        const ooovio::GpuMorphDelta d = deltas[sv.source_vertex_id];
        p[0] += d.pos_delta[0];
        p[1] += d.pos_delta[1];
        p[2] += d.pos_delta[2];
        n[0] += d.norm_delta[0];
        n[1] += d.norm_delta[1];
        n[2] += d.norm_delta[2];
    }

    float sp[3] = {0.f, 0.f, 0.f};
    float sn[3] = {0.f, 0.f, 0.f};
    float st[3] = {0.f, 0.f, 0.f};
    float tw = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float w = static_cast<float>(sv.bone_weights[k]) * (1.f / 255.f);
        if (w <= 0.f) continue;
        uint32_t bi = sv.bone_indices[k];
        if (bi < bone_count) {
            float tp[3], tn[3];
            mat4_mul_point(bones[bi], p, tp);
            mat4_mul_vec(bones[bi], n, tn);
            sp[0] += tp[0] * w; sp[1] += tp[1] * w; sp[2] += tp[2] * w;
            sn[0] += tn[0] * w; sn[1] += tn[1] * w; sn[2] += tn[2] * w;
            if (has_tan) {
                float tt[3];
                mat4_mul_vec(bones[bi], tv, tt);
                st[0] += tt[0] * w; st[1] += tt[1] * w; st[2] += tt[2] * w;
            }
            tw += w;
        }
    }

    if (tw > 1e-5f) {
        float inv_w = 1.f / tw;
        p[0] = sp[0] * inv_w; p[1] = sp[1] * inv_w; p[2] = sp[2] * inv_w;
        n[0] = sn[0] * inv_w; n[1] = sn[1] * inv_w; n[2] = sn[2] * inv_w;
        if (has_tan) { tv[0] = st[0] * inv_w; tv[1] = st[1] * inv_w; tv[2] = st[2] * inv_w; }
    }
    float nlen = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (nlen > 1e-7f) {
        float inv = 1.f / nlen;
        n[0] *= inv; n[1] *= inv; n[2] *= inv;
    }

    ooovio::GpuVertex ov;
    ov.pos[0] = p[0]; ov.pos[1] = p[1]; ov.pos[2] = p[2]; ov.u = sv.u;
    ov.normal[0] = pack_snorm16_dev(n[0]);
    ov.normal[1] = pack_snorm16_dev(n[1]);
    ov.normal[2] = pack_snorm16_dev(n[2]);
    ov.normal[3] = has_tan ? pack_tangent_dev(n, tv, ts) : 0;
    ov.v = sv.v;
    ov.color[0] = sv.color[0]; ov.color[1] = sv.color[1];
    ov.color[2] = sv.color[2]; ov.color[3] = sv.color[3];
    out_verts[vid] = ov;
}

} // namespace

extern "C" int ooovio_cuda_skin_and_morph(
    const ooovio::GpuSkinVertex* d_in_verts, uint32_t vertex_count,
    const ooovio::GpuMat4* d_bones, uint32_t bone_count,
    const ooovio::GpuMorphDelta* d_deltas, uint32_t delta_count,
    ooovio::GpuVertex* d_out_verts, void* cuda_stream)
{
    if (vertex_count == 0) return 0;
    constexpr uint32_t kBlock = 256;
    uint32_t grid = (vertex_count + kBlock - 1) / kBlock;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    skin_and_morph_cuda_kernel<<<grid, kBlock, 0, stream>>>(
        d_in_verts, vertex_count, d_bones, bone_count, d_deltas, delta_count, d_out_verts);
    return static_cast<int>(cudaGetLastError());
}
