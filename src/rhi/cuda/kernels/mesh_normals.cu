#include "ooovio/rhi.h"
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ inline int16_t pack_snorm16_n(float v) {
    float c = fminf(1.f, fmaxf(-1.f, v));
    return static_cast<int16_t>(lrintf(c * 32767.f));
}

__global__ void accum_tri_normals_kernel(const ooovio::GpuVertex* __restrict__ verts,
                                         const uint32_t* __restrict__ indices,
                                         uint32_t tri_count,
                                         float* __restrict__ accum_normals) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tri_count) return;
    uint32_t i0 = indices[tid * 3 + 0];
    uint32_t i1 = indices[tid * 3 + 1];
    uint32_t i2 = indices[tid * 3 + 2];
    const float* p0 = verts[i0].pos;
    const float* p1 = verts[i1].pos;
    const float* p2 = verts[i2].pos;
    float e1[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    float e2[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    float nx = e1[1] * e2[2] - e1[2] * e2[1];
    float ny = e1[2] * e2[0] - e1[0] * e2[2];
    float nz = e1[0] * e2[1] - e1[1] * e2[0];
    uint32_t ids[3] = {i0, i1, i2};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        atomicAdd(&accum_normals[ids[k] * 3 + 0], nx);
        atomicAdd(&accum_normals[ids[k] * 3 + 1], ny);
        atomicAdd(&accum_normals[ids[k] * 3 + 2], nz);
    }
}

__global__ void normalize_verts_kernel(const ooovio::GpuVertex* __restrict__ in_verts,
                                       const float* __restrict__ accum_normals,
                                       uint32_t vertex_count,
                                       ooovio::GpuVertex* __restrict__ out_verts) {
    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= vertex_count) return;
    ooovio::GpuVertex v = in_verts[vid];
    float nx = accum_normals[vid * 3 + 0];
    float ny = accum_normals[vid * 3 + 1];
    float nz = accum_normals[vid * 3 + 2];
    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len > 1e-7f) {
        v.normal[0] = pack_snorm16_n(nx / len);
        v.normal[1] = pack_snorm16_n(ny / len);
        v.normal[2] = pack_snorm16_n(nz / len);
    } else {
        v.normal[0] = 0; v.normal[1] = 0; v.normal[2] = 32767;
    }
    v.normal[3] = 0;
    out_verts[vid] = v;
}

} // namespace

extern "C" int ooovio_cuda_compute_normals(const ooovio::GpuVertex* d_verts, uint32_t vertex_count,
                                           const uint32_t* d_indices, uint32_t index_count,
                                           float* d_accum_normals, ooovio::GpuVertex* d_out_verts,
                                           void* cuda_stream) {
    uint32_t tri_count = index_count / 3;
    if (vertex_count == 0 || tri_count == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaMemsetAsync(d_accum_normals, 0, sizeof(float) * 3 * vertex_count, stream);
    constexpr uint32_t kBlock = 256;
    accum_tri_normals_kernel<<<(tri_count + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        d_verts, d_indices, tri_count, d_accum_normals);
    normalize_verts_kernel<<<(vertex_count + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        d_verts, d_accum_normals, vertex_count, d_out_verts);
    return static_cast<int>(cudaGetLastError());
}
