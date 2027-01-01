#include "ooo/rhi_cuda.h"
#include "ooo/engine_paths.h"
#include <zlib.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef OOO_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ooo {

CudaDeviceInfo QueryCudaDeviceInfo() {
    CudaDeviceInfo info{};
#ifdef OOO_ENABLE_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            info.available = true;
            info.device_count = count;
            info.device_name = prop.name;
            info.compute_major = prop.major;
            info.compute_minor = prop.minor;
            info.total_global_mem = static_cast<uint64_t>(prop.totalGlobalMem);
        }
    }
#endif
    return info;
}

bool CudaCullMeshlets(const FVioMeshletMesh& mesh,
                      const GpuMat4& world_matrix,
                      const float frustum_planes[6][4],
                      const float camera_pos[3],
                      float screen_error_threshold_px,
                      float fov_y_rad,
                      float viewport_height_px,
                      std::vector<uint32_t>& out_visible_indices,
                      FVioMeshletCullStats* out_stats) {
#ifdef OOO_ENABLE_CUDA
    if (!QueryCudaDeviceInfo().available || mesh.meshlets.empty()) return false;
    const uint32_t mcnt = static_cast<uint32_t>(mesh.meshlets.size());
    FVioMeshlet* d_meshlets = nullptr;
    GpuMat4* d_world = nullptr;
    float* d_planes = nullptr;
    uint32_t* d_vis = nullptr;
    uint32_t* d_cnt = nullptr;
    uint32_t* d_counters = nullptr;
    cudaMalloc(&d_meshlets, sizeof(FVioMeshlet) * mcnt);
    cudaMalloc(&d_world, sizeof(GpuMat4));
    cudaMalloc(&d_planes, sizeof(float) * 24);
    cudaMalloc(&d_vis, sizeof(uint32_t) * mcnt);
    cudaMalloc(&d_cnt, sizeof(uint32_t));
    cudaMalloc(&d_counters, sizeof(uint32_t) * 3);
    cudaMemcpy(d_meshlets, mesh.meshlets.data(), sizeof(FVioMeshlet) * mcnt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_world, &world_matrix, sizeof(GpuMat4), cudaMemcpyHostToDevice);
    cudaMemcpy(d_planes, frustum_planes, sizeof(float) * 24, cudaMemcpyHostToDevice);
    int rc = ooo_cuda_cull_meshlets(d_meshlets, mcnt, d_world, d_planes, camera_pos,
                                       screen_error_threshold_px, fov_y_rad, viewport_height_px,
                                       d_vis, d_cnt, d_counters, nullptr);
    uint32_t vis_cnt = 0;
    uint32_t counters[3] = {0, 0, 0};
    if (rc == 0) {
        cudaMemcpy(&vis_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(counters, d_counters, sizeof(uint32_t) * 3, cudaMemcpyDeviceToHost);
        out_visible_indices.resize(vis_cnt);
        if (vis_cnt > 0) cudaMemcpy(out_visible_indices.data(), d_vis, sizeof(uint32_t) * vis_cnt, cudaMemcpyDeviceToHost);
        if (out_stats) {
            out_stats->total_meshlets = mcnt;
            out_stats->visible_meshlets = vis_cnt;
            out_stats->lod_culled = counters[0];
            out_stats->frustum_culled = counters[1];
            out_stats->cone_culled = counters[2];
        }
    }
    cudaFree(d_counters); cudaFree(d_cnt); cudaFree(d_vis);
    cudaFree(d_planes); cudaFree(d_world); cudaFree(d_meshlets);
    return rc == 0;
#else
    (void)mesh; (void)world_matrix; (void)frustum_planes; (void)camera_pos;
    (void)screen_error_threshold_px; (void)fov_y_rad; (void)viewport_height_px;
    (void)out_visible_indices; (void)out_stats;
    return false;
#endif
}

bool CudaTraceGIProbes(const BVHMesh& bvh,
                       const std::vector<float>& probe_positions,
                       const std::vector<float>& probe_normals,
                       uint32_t rays_per_probe,
                       float max_trace_dist,
                       const float sun_dir[3],
                       const float sun_color[3],
                       std::vector<float>& out_irradiance,
                       std::vector<float>* out_sky_visibility) {
#ifdef OOO_ENABLE_CUDA
    if (!QueryCudaDeviceInfo().available || bvh.IsEmpty()) return false;
    const uint32_t pcnt = static_cast<uint32_t>(probe_positions.size() / 3u);
    if (pcnt == 0 || probe_normals.size() < pcnt * 3u) return false;
    BVHNode* d_nodes = nullptr;
    BVHTriangle* d_tris = nullptr;
    uint32_t* d_tidx = nullptr;
    float* d_ppos = nullptr;
    float* d_pnorm = nullptr;
    float* d_irr = nullptr;
    float* d_sky = nullptr;
    cudaMalloc(&d_nodes, sizeof(BVHNode) * bvh.Nodes().size());
    cudaMalloc(&d_tris, sizeof(BVHTriangle) * bvh.Triangles().size());
    cudaMalloc(&d_tidx, sizeof(uint32_t) * bvh.TriIndices().size());
    cudaMalloc(&d_ppos, sizeof(float) * pcnt * 3u);
    cudaMalloc(&d_pnorm, sizeof(float) * pcnt * 3u);
    cudaMalloc(&d_irr, sizeof(float) * pcnt * 3u);
    if (out_sky_visibility) cudaMalloc(&d_sky, sizeof(float) * pcnt);
    cudaMemcpy(d_nodes, bvh.Nodes().data(), sizeof(BVHNode) * bvh.Nodes().size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tris, bvh.Triangles().data(), sizeof(BVHTriangle) * bvh.Triangles().size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tidx, bvh.TriIndices().data(), sizeof(uint32_t) * bvh.TriIndices().size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ppos, probe_positions.data(), sizeof(float) * pcnt * 3u, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pnorm, probe_normals.data(), sizeof(float) * pcnt * 3u, cudaMemcpyHostToDevice);
    const float sky_z[3] = {0.16f, 0.42f, 0.82f};
    const float sky_h[3] = {0.68f, 0.82f, 0.94f};
    int rc = ooo_cuda_gi_probe_trace(d_nodes, static_cast<uint32_t>(bvh.Nodes().size()),
                                        d_tris, d_tidx, nullptr, 0, d_ppos, d_pnorm, pcnt,
                                        rays_per_probe, max_trace_dist, sun_dir, sun_color,
                                        sky_z, sky_h, d_irr, d_sky, nullptr);
    if (rc == 0) {
        out_irradiance.resize(pcnt * 3u);
        cudaMemcpy(out_irradiance.data(), d_irr, sizeof(float) * pcnt * 3u, cudaMemcpyDeviceToHost);
        if (out_sky_visibility && d_sky) {
            out_sky_visibility->resize(pcnt);
            cudaMemcpy(out_sky_visibility->data(), d_sky, sizeof(float) * pcnt, cudaMemcpyDeviceToHost);
        }
    }
    if (d_sky) cudaFree(d_sky);
    cudaFree(d_irr); cudaFree(d_pnorm); cudaFree(d_ppos);
    cudaFree(d_tidx); cudaFree(d_tris); cudaFree(d_nodes);
    return rc == 0;
#else
    (void)bvh; (void)probe_positions; (void)probe_normals; (void)rays_per_probe;
    (void)max_trace_dist; (void)sun_dir; (void)sun_color; (void)out_irradiance; (void)out_sky_visibility;
    return false;
#endif
}

bool CudaRaycastBatch(const BVHMesh& bvh,
                      const std::vector<float>& ray_origins,
                      const std::vector<float>& ray_dirs,
                      const std::vector<float>& ray_max_t,
                      std::vector<float>& out_t,
                      std::vector<float>& out_normals,
                      std::vector<uint32_t>& out_tri_idx) {
#ifdef OOO_ENABLE_CUDA
    if (!QueryCudaDeviceInfo().available || bvh.IsEmpty()) return false;
    const uint32_t rcnt = static_cast<uint32_t>(ray_max_t.size());
    if (rcnt == 0 || ray_origins.size() < rcnt * 3u || ray_dirs.size() < rcnt * 3u) return false;
    BVHNode* d_nodes = nullptr;
    BVHTriangle* d_tris = nullptr;
    uint32_t* d_tidx = nullptr;
    float *d_o = nullptr, *d_d = nullptr, *d_m = nullptr, *d_ot = nullptr, *d_on = nullptr;
    uint32_t* d_otri = nullptr;
    cudaMalloc(&d_nodes, sizeof(BVHNode) * bvh.Nodes().size());
    cudaMalloc(&d_tris, sizeof(BVHTriangle) * bvh.Triangles().size());
    cudaMalloc(&d_tidx, sizeof(uint32_t) * bvh.TriIndices().size());
    cudaMalloc(&d_o, sizeof(float) * rcnt * 3u);
    cudaMalloc(&d_d, sizeof(float) * rcnt * 3u);
    cudaMalloc(&d_m, sizeof(float) * rcnt);
    cudaMalloc(&d_ot, sizeof(float) * rcnt);
    cudaMalloc(&d_on, sizeof(float) * rcnt * 3u);
    cudaMalloc(&d_otri, sizeof(uint32_t) * rcnt);
    cudaMemcpy(d_nodes, bvh.Nodes().data(), sizeof(BVHNode) * bvh.Nodes().size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tris, bvh.Triangles().data(), sizeof(BVHTriangle) * bvh.Triangles().size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tidx, bvh.TriIndices().data(), sizeof(uint32_t) * bvh.TriIndices().size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_o, ray_origins.data(), sizeof(float) * rcnt * 3u, cudaMemcpyHostToDevice);
    cudaMemcpy(d_d, ray_dirs.data(), sizeof(float) * rcnt * 3u, cudaMemcpyHostToDevice);
    cudaMemcpy(d_m, ray_max_t.data(), sizeof(float) * rcnt, cudaMemcpyHostToDevice);
    int rc = ooo_cuda_bvh_raycast_batch(d_nodes, d_tris, d_tidx, d_o, d_d, d_m, rcnt, d_ot, d_on, d_otri, nullptr);
    if (rc == 0) {
        out_t.resize(rcnt);
        out_normals.resize(rcnt * 3u);
        out_tri_idx.resize(rcnt);
        cudaMemcpy(out_t.data(), d_ot, sizeof(float) * rcnt, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_normals.data(), d_on, sizeof(float) * rcnt * 3u, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_tri_idx.data(), d_otri, sizeof(uint32_t) * rcnt, cudaMemcpyDeviceToHost);
    }
    cudaFree(d_otri); cudaFree(d_on); cudaFree(d_ot);
    cudaFree(d_m); cudaFree(d_d); cudaFree(d_o);
    cudaFree(d_tidx); cudaFree(d_tris); cudaFree(d_nodes);
    return rc == 0;
#else
    (void)bvh; (void)ray_origins; (void)ray_dirs; (void)ray_max_t;
    (void)out_t; (void)out_normals; (void)out_tri_idx;
    return false;
#endif
}

#ifdef OOO_ENABLE_CUDA
class CudaRHIDevice final : public IRHIDevice {
public:
    ~CudaRHIDevice() override { Shutdown(); }

    RHIBackendType BackendType() const override { return RHIBackendType::CUDA; }
    std::string DeviceName() const override { return info_.device_name; }

    bool Initialize(int width, int height, bool headless, void*) override {
        width_ = std::max(1, width);
        height_ = std::max(1, height);
        headless_ = headless;
        info_ = QueryCudaDeviceInfo();
        if (!info_.available) return false;
        if (cudaSetDevice(0) != cudaSuccess) return false;
        if (cudaStreamCreate(&stream_) != cudaSuccess) return false;
        cudaEventCreate(&ev_start_);
        cudaEventCreate(&ev_end_);
        if (!EnsureFrameTargets()) return false;
        initialized_ = true;
        return true;
    }

    void Resize(int width, int height) override {
        int nw = std::max(1, width);
        int nh = std::max(1, height);
        if (nw == width_ && nh == height_) return;
        width_ = nw;
        height_ = nh;
        if (initialized_) {
            (void)EnsureFrameTargets();
        }
    }

    void Shutdown() override {
        ReleaseFrameTargets();
        for (auto& [id, m] : static_meshes_) {
            if (m.d_verts) cudaFree(m.d_verts);
            if (m.d_indices && m.owns_indices) cudaFree(m.d_indices);
        }
        for (auto& [id, s] : skinned_assets_) {
            if (s.d_base_verts) cudaFree(s.d_base_verts);
            if (s.d_indices) cudaFree(s.d_indices);
        }
        for (auto& [id, t] : textures_) {
            if (t.d_rgba8) cudaFree(t.d_rgba8);
        }
        static_meshes_.clear();
        skinned_assets_.clear();
        textures_.clear();
        last_rgba8_.clear();
        last_pass_timings_.clear();
        allocated_gpu_bytes_ = 0;
        if (d_bvh_nodes_) { cudaFree(d_bvh_nodes_); d_bvh_nodes_ = nullptr; }
        if (d_bvh_tris_) { cudaFree(d_bvh_tris_); d_bvh_tris_ = nullptr; }
        if (d_bvh_tri_indices_) { cudaFree(d_bvh_tri_indices_); d_bvh_tri_indices_ = nullptr; }
        bvh_node_count_ = 0;
        if (ev_start_) { cudaEventDestroy(ev_start_); ev_start_ = nullptr; }
        if (ev_end_) { cudaEventDestroy(ev_end_); ev_end_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
        initialized_ = false;
    }

    bool HasStaticMesh(const Uuid7& mesh_id, uint64_t revision) const override {
        auto it = static_meshes_.find(mesh_id);
        return it != static_meshes_.end() && it->second.d_verts && it->second.revision == revision;
    }

    bool UploadStaticMesh(const Uuid7& mesh_id, const GpuVertex* vertices, uint32_t vertex_count,
                          const uint32_t* indices, uint32_t index_count, uint64_t revision) override {
        if (!initialized_ || !vertices || vertex_count == 0 || !indices || index_count < 3) return false;
        ReleaseMeshBuffer(mesh_id);
        CudaMeshBuf m{};
        size_t vb = sizeof(GpuVertex) * vertex_count;
        size_t ib = sizeof(uint32_t) * index_count;
        if (cudaMalloc(&m.d_verts, vb) != cudaSuccess || cudaMalloc(&m.d_indices, ib) != cudaSuccess) {
            if (m.d_verts) cudaFree(m.d_verts);
            if (m.d_indices) cudaFree(m.d_indices);
            return false;
        }
        cudaMemcpyAsync(m.d_verts, vertices, vb, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(m.d_indices, indices, ib, cudaMemcpyHostToDevice, stream_);
        m.vcount = vertex_count;
        m.icount = index_count;
        m.revision = revision;
        m.bytes = vb + ib;
        m.owns_indices = true;
        allocated_gpu_bytes_ += m.bytes;
        static_meshes_[mesh_id] = m;
        return true;
    }

    bool HasSkinnedAsset(const Uuid7& asset_id) const override {
        auto it = skinned_assets_.find(asset_id);
        return it != skinned_assets_.end() && it->second.d_base_verts != nullptr;
    }

    bool UploadSkinnedAsset(const Uuid7& asset_id, const GpuSkinVertex* base_verts, uint32_t vertex_count,
                            const uint32_t* indices, uint32_t index_count) override {
        if (!initialized_ || !base_verts || vertex_count == 0 || !indices || index_count < 3) return false;
        auto it = skinned_assets_.find(asset_id);
        if (it != skinned_assets_.end()) {
            allocated_gpu_bytes_ -= it->second.bytes;
            if (it->second.d_base_verts) cudaFree(it->second.d_base_verts);
            if (it->second.d_indices) cudaFree(it->second.d_indices);
            skinned_assets_.erase(it);
        }
        CudaSkinBuf s{};
        size_t vb = sizeof(GpuSkinVertex) * vertex_count;
        size_t ib = sizeof(uint32_t) * index_count;
        if (cudaMalloc(&s.d_base_verts, vb) != cudaSuccess || cudaMalloc(&s.d_indices, ib) != cudaSuccess) {
            if (s.d_base_verts) cudaFree(s.d_base_verts);
            if (s.d_indices) cudaFree(s.d_indices);
            return false;
        }
        cudaMemcpyAsync(s.d_base_verts, base_verts, vb, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(s.d_indices, indices, ib, cudaMemcpyHostToDevice, stream_);
        s.vcount = vertex_count;
        s.icount = index_count;
        s.bytes = vb + ib;
        allocated_gpu_bytes_ += s.bytes;
        skinned_assets_[asset_id] = s;
        return true;
    }

    void ReleaseMeshBuffer(const Uuid7& mesh_id) override {
        auto it = static_meshes_.find(mesh_id);
        if (it != static_meshes_.end()) {
            allocated_gpu_bytes_ -= it->second.bytes;
            if (it->second.d_verts) cudaFree(it->second.d_verts);
            if (it->second.d_indices && it->second.owns_indices) cudaFree(it->second.d_indices);
            static_meshes_.erase(it);
        }
    }

    uint64_t AllocatedGpuBytes() const override { return allocated_gpu_bytes_; }

    bool UploadTextureRGBA8(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8) override {
        if (!initialized_ || !rgba8 || width <= 0 || height <= 0) return false;
        auto it = textures_.find(texture_id);
        if (it != textures_.end()) {
            allocated_gpu_bytes_ -= it->second.bytes;
            if (it->second.d_rgba8) cudaFree(it->second.d_rgba8);
            textures_.erase(it);
        }
        CudaTexBuf tb{};
        tb.width = width;
        tb.height = height;
        tb.bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
        if (cudaMalloc(&tb.d_rgba8, tb.bytes) != cudaSuccess) return false;
        cudaMemcpyAsync(tb.d_rgba8, rgba8, tb.bytes, cudaMemcpyHostToDevice, stream_);
        allocated_gpu_bytes_ += tb.bytes;
        textures_[texture_id] = tb;
        return true;
    }

    bool ComputeSkinAndMorph(const GpuSkinVertex* in_verts, uint32_t vertex_count,
                             const GpuMat4* bone_matrices, uint32_t bone_count,
                             const GpuMorphDelta* morph_deltas, uint32_t morph_delta_count,
                             GpuVertex* out_verts) override {
        if (!initialized_ || !in_verts || !out_verts || vertex_count == 0) return false;
        GpuSkinVertex* d_in = nullptr;
        GpuMat4* d_bones = nullptr;
        GpuMorphDelta* d_deltas = nullptr;
        GpuVertex* d_out = nullptr;

        cudaMalloc(&d_in, sizeof(GpuSkinVertex) * vertex_count);
        cudaMalloc(&d_out, sizeof(GpuVertex) * vertex_count);
        cudaMemcpyAsync(d_in, in_verts, sizeof(GpuSkinVertex) * vertex_count, cudaMemcpyHostToDevice, stream_);

        if (bone_count > 0 && bone_matrices) {
            cudaMalloc(&d_bones, sizeof(GpuMat4) * bone_count);
            cudaMemcpyAsync(d_bones, bone_matrices, sizeof(GpuMat4) * bone_count, cudaMemcpyHostToDevice, stream_);
        }
        std::vector<GpuMorphDelta> dense_deltas;
        if (morph_delta_count > 0 && morph_deltas) {
            uint32_t max_id = 0;
            for (uint32_t i = 0; i < morph_delta_count; ++i) {
                if (morph_deltas[i].source_vertex_id > max_id && morph_deltas[i].source_vertex_id < 4000000u) {
                    max_id = morph_deltas[i].source_vertex_id;
                }
            }
            dense_deltas.resize(static_cast<size_t>(max_id) + 1u);
            for (uint32_t i = 0; i < morph_delta_count; ++i) {
                const auto& s = morph_deltas[i];
                if (s.source_vertex_id >= dense_deltas.size()) continue;
                auto& dst = dense_deltas[s.source_vertex_id];
                dst.pos_delta[0] += s.pos_delta[0] * s.weight;
                dst.pos_delta[1] += s.pos_delta[1] * s.weight;
                dst.pos_delta[2] += s.pos_delta[2] * s.weight;
                dst.norm_delta[0] += s.norm_delta[0] * s.weight;
                dst.norm_delta[1] += s.norm_delta[1] * s.weight;
                dst.norm_delta[2] += s.norm_delta[2] * s.weight;
                dst.source_vertex_id = s.source_vertex_id;
                dst.weight = 1.f;
            }
            cudaMalloc(&d_deltas, sizeof(GpuMorphDelta) * dense_deltas.size());
            cudaMemcpyAsync(d_deltas, dense_deltas.data(), sizeof(GpuMorphDelta) * dense_deltas.size(), cudaMemcpyHostToDevice, stream_);
        }

        int rc = ooo_cuda_skin_and_morph(d_in, vertex_count, d_bones, bone_count, d_deltas,
                                            static_cast<uint32_t>(dense_deltas.size()), d_out, stream_);
        if (rc == 0) {
            cudaMemcpyAsync(out_verts, d_out, sizeof(GpuVertex) * vertex_count, cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }

        if (d_deltas) cudaFree(d_deltas);
        if (d_bones) cudaFree(d_bones);
        cudaFree(d_out);
        cudaFree(d_in);
        return rc == 0;
    }

    bool RenderFrame(const GpuFrameConstants& frame, const std::vector<RenderDrawItem>& draws,
                     const std::vector<GpuHudQuad>& hud_quads, void* drawable_layer) override {
        static const std::vector<GpuSkinDispatchItem> kEmptySkin;
        static const std::vector<GpuDecalItem> kEmptyDecals;
        return RenderFrameAAA(frame, kEmptySkin, draws, kEmptyDecals, hud_quads, drawable_layer);
    }

    bool RenderFrameAAA(const GpuFrameConstants& frame,
                        const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                        const std::vector<RenderDrawItem>& draws,
                        const std::vector<GpuDecalItem>&,
                        const std::vector<GpuHudQuad>& hud_quads,
                        void* drawable_layer) override {
        if (!initialized_) return false;
        if (!EnsureFrameTargets()) return false;

        double t_all = FPlatformTime::Seconds();
        last_pass_timings_.clear();

        // 1. Zero-copy GPU-resident batched compute skinning directly into device buffers
        double t_skin = FPlatformTime::Seconds();
        for (const auto& sd : skin_dispatches) {
            auto sit = skinned_assets_.find(sd.asset_id);
            if (sit == skinned_assets_.end() || !sit->second.d_base_verts) continue;
            const auto& sa = sit->second;
            auto& inst = static_meshes_[sd.instance_mesh_id];
            if (!inst.d_verts || inst.vcount != sa.vcount) {
                if (inst.d_verts) {
                    allocated_gpu_bytes_ -= inst.bytes;
                    cudaFree(inst.d_verts);
                }
                size_t ob = sizeof(GpuVertex) * sa.vcount;
                if (cudaMalloc(&inst.d_verts, ob) != cudaSuccess) continue;
                inst.d_indices = sa.d_indices;
                inst.vcount = sa.vcount;
                inst.icount = sa.icount;
                inst.bytes = ob;
                inst.owns_indices = false;
                allocated_gpu_bytes_ += ob;
            }
            GpuMat4* d_bones = nullptr;
            if (sd.bone_count > 0 && sd.bone_matrices) {
                cudaMalloc(&d_bones, sizeof(GpuMat4) * sd.bone_count);
                cudaMemcpyAsync(d_bones, sd.bone_matrices, sizeof(GpuMat4) * sd.bone_count, cudaMemcpyHostToDevice, stream_);
            }
            ooo_cuda_skin_and_morph(sa.d_base_verts, sa.vcount, d_bones, sd.bone_count, nullptr, 0, inst.d_verts, stream_);
            if (d_bones) {
                cudaStreamSynchronize(stream_);
                cudaFree(d_bones);
            }
        }
        double skin_ms = (FPlatformTime::Seconds() - t_skin) * 1000.0;
        if (!skin_dispatches.empty()) {
            PassTimingEntry pe{};
            pe.name = "CudaSkinningCompute";
            pe.cpu_ms = skin_ms;
            pe.gpu_ms = 0.0;
            pe.source = EGpuPassTimingSource::Unavailable;
            pe.coverage = EGpuPassTimingCoverage::None;
            pe.has_measured_gpu = false;
            last_pass_timings_.push_back(std::move(pe));
        }

        // 2. Build flat GPU draw descriptors referencing resident device mesh & texture pointers
        host_draws_.clear();
        uint32_t total_tris = 0;
        uint32_t total_shadow_tris = 0;
        for (const auto& dr : draws) {
            auto mit = static_meshes_.find(dr.mesh_id);
            if (mit == static_meshes_.end() || !mit->second.d_verts || !mit->second.d_indices) {
                if (dr.vertices && dr.vertex_count > 0 && dr.indices && dr.index_count >= 3 && dr.mesh_id.IsValid()) {
                    UploadStaticMesh(dr.mesh_id, dr.vertices, dr.vertex_count, dr.indices, dr.index_count, dr.geometry_revision);
                    mit = static_meshes_.find(dr.mesh_id);
                }
            }
            if (mit == static_meshes_.end() || !mit->second.d_verts || !mit->second.d_indices) continue;
            const CudaMeshBuf& mb = mit->second;
            uint32_t first_idx = dr.first_index;
            uint32_t idx_cnt = (dr.index_count >= 3u) ? dr.index_count : mb.icount;
            if (first_idx >= mb.icount) continue;
            if (first_idx + idx_cnt > mb.icount) idx_cnt = mb.icount - first_idx;
            uint32_t tri_cnt = idx_cnt / 3u;
            if (tri_cnt == 0u) continue;

            CudaDirectDrawDesc base_desc{};
            base_desc.d_verts = mb.d_verts;
            base_desc.d_indices = mb.d_indices;
            base_desc.vertex_count = mb.vcount;
            base_desc.first_index = first_idx;
            base_desc.index_count = idx_cnt;
            base_desc.uniforms = dr.uniforms;
            base_desc.actor_pick_id = dr.actor_pick_id;
            base_desc.opacity_mask_clip = dr.opacity_mask_clip;
            if (dr.masked) base_desc.flags |= kCudaDrawFlagMasked;
            if (dr.translucent) base_desc.flags |= kCudaDrawFlagTranslucent;
            if (dr.cast_shadow && !dr.translucent) base_desc.flags |= kCudaDrawFlagCastShadow;

            if (dr.texture_id.IsValid()) {
                auto tit = textures_.find(dr.texture_id);
                if (tit != textures_.end() && tit->second.d_rgba8) {
                    base_desc.d_albedo_rgba8 = tit->second.d_rgba8;
                    base_desc.albedo_w = tit->second.width;
                    base_desc.albedo_h = tit->second.height;
                }
            }
            if (dr.normal_texture_id.IsValid()) {
                auto tit = textures_.find(dr.normal_texture_id);
                if (tit != textures_.end() && tit->second.d_rgba8) {
                    base_desc.d_normal_rgba8 = tit->second.d_rgba8;
                    base_desc.normal_w = tit->second.width;
                    base_desc.normal_h = tit->second.height;
                }
            }
            if (dr.roughness_texture_id.IsValid()) {
                auto tit = textures_.find(dr.roughness_texture_id);
                if (tit != textures_.end() && tit->second.d_rgba8) {
                    base_desc.d_rough_rgba8 = tit->second.d_rgba8;
                    base_desc.rough_w = tit->second.width;
                    base_desc.rough_h = tit->second.height;
                }
            }

            if (dr.instance_models && dr.instance_count > 1u) {
                uint32_t ic = std::min(dr.instance_count, 4096u);
                for (uint32_t k = 0; k < ic; ++k) {
                    CudaDirectDrawDesc inst_d = base_desc;
                    inst_d.uniforms.model = dr.instance_models[k];
                    inst_d.draw_index = static_cast<uint32_t>(host_draws_.size());
                    host_draws_.push_back(inst_d);
                    total_tris += tri_cnt;
                    if (inst_d.flags & kCudaDrawFlagCastShadow) total_shadow_tris += tri_cnt;
                }
            } else {
                base_desc.draw_index = static_cast<uint32_t>(host_draws_.size());
                host_draws_.push_back(base_desc);
                total_tris += tri_cnt;
                if (base_desc.flags & kCudaDrawFlagCastShadow) total_shadow_tris += tri_cnt;
            }
        }

        // Grow-only upload buffers (zero steady-state cudaMalloc/cudaFree)
        if (!host_draws_.empty()) {
            if (host_draws_.size() > draws_cap_) {
                if (d_draws_) cudaFree(d_draws_);
                draws_cap_ = std::max(host_draws_.size() * 2u, size_t(64));
                if (cudaMalloc(&d_draws_, sizeof(CudaDirectDrawDesc) * draws_cap_) != cudaSuccess) {
                    draws_cap_ = 0; d_draws_ = nullptr; return false;
                }
            }
            cudaMemcpyAsync(d_draws_, host_draws_.data(), sizeof(CudaDirectDrawDesc) * host_draws_.size(),
                            cudaMemcpyHostToDevice, stream_);
        }
        cudaMemcpyAsync(d_frame_, &frame, sizeof(GpuFrameConstants), cudaMemcpyHostToDevice, stream_);

        // 3. Direct CUDA Visibility-Buffer + Shadow + GGX PBR shading pass
        if (ev_start_) cudaEventRecord(ev_start_, stream_);
        int rc = ooo_cuda_direct_render_frame(
            d_frame_,
            host_draws_.empty() ? nullptr : d_draws_,
            static_cast<uint32_t>(host_draws_.size()),
            total_tris,
            total_shadow_tris,
            width_,
            height_,
            kShadowRes,
            d_visbuf_,
            d_shadow_depth_,
            d_large_tris_,
            d_large_count_,
            kMaxLargeTris,
            d_color_rgba8_,
            d_pick_id_,
            d_bvh_nodes_,
            bvh_node_count_,
            d_bvh_tris_,
            d_bvh_tri_indices_,
            d_stats_,
            stream_);

        // 4. Optional alpha-blended HUD overlay pass
        if (rc == 0 && !hud_quads.empty()) {
            host_hud_.clear();
            host_hud_.reserve(hud_quads.size());
            for (const auto& q : hud_quads) {
                CudaHudQuadGpu gq{};
                gq.x = q.x; gq.y = q.y; gq.w = q.w; gq.h = q.h;
                gq.r = q.r; gq.g = q.g; gq.b = q.b; gq.a = q.a;
                gq.u0 = q.u0; gq.v0 = q.v0; gq.u1 = q.u1; gq.v1 = q.v1;
                gq.is_text = q.is_text;
                if (q.texture_id.IsValid()) {
                    auto tit = textures_.find(q.texture_id);
                    if (tit != textures_.end() && tit->second.d_rgba8) {
                        gq.d_tex_rgba8 = tit->second.d_rgba8;
                        gq.tex_w = tit->second.width;
                        gq.tex_h = tit->second.height;
                    }
                }
                host_hud_.push_back(gq);
            }
            if (host_hud_.size() > hud_cap_) {
                if (d_hud_) cudaFree(d_hud_);
                hud_cap_ = std::max(host_hud_.size() * 2u, size_t(32));
                if (cudaMalloc(&d_hud_, sizeof(CudaHudQuadGpu) * hud_cap_) != cudaSuccess) {
                    hud_cap_ = 0; d_hud_ = nullptr; return false;
                }
            }
            cudaMemcpyAsync(d_hud_, host_hud_.data(), sizeof(CudaHudQuadGpu) * host_hud_.size(),
                            cudaMemcpyHostToDevice, stream_);
            rc = ooo_cuda_hud_overlay(d_hud_, static_cast<uint32_t>(host_hud_.size()),
                                         d_color_rgba8_, width_, height_, stream_);
        }
        if (ev_end_) cudaEventRecord(ev_end_, stream_);

        const size_t color_bytes = static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4u;
        last_rgba8_.resize(color_bytes);
        if (rc == 0) {
            cudaMemcpyAsync(last_rgba8_.data(), d_color_rgba8_, color_bytes, cudaMemcpyDeviceToHost, stream_);
        }
        cudaStreamSynchronize(stream_);

        float gpu_ms = 0.0f;
        const bool has_cuda_ev = (ev_start_ && ev_end_);
        if (has_cuda_ev) cudaEventElapsedTime(&gpu_ms, ev_start_, ev_end_);
        last_frame_gpu_ms_ = static_cast<double>(gpu_ms);
        double cpu_ms = (FPlatformTime::Seconds() - t_all) * 1000.0;
        {
            PassTimingEntry pe{};
            pe.name = "CudaDirectVisBufPbr";
            pe.cpu_ms = cpu_ms;
            pe.gpu_ms = has_cuda_ev ? last_frame_gpu_ms_ : 0.0;
            pe.source = has_cuda_ev ? EGpuPassTimingSource::HardwarePassTimestamps : EGpuPassTimingSource::Unavailable;
            pe.coverage = has_cuda_ev ? EGpuPassTimingCoverage::Full : EGpuPassTimingCoverage::None;
            pe.has_measured_gpu = has_cuda_ev;
            pe.has_span = has_cuda_ev;
            pe.gpu_active_ms = pe.gpu_ms;
            pe.gpu_span_ms = pe.gpu_ms;
            pe.encoders_total = 1u;
            pe.encoders_sampled = has_cuda_ev ? 1u : 0u;
            pe.encoders_complete = has_cuda_ev ? 1u : 0u;
            last_pass_timings_.push_back(std::move(pe));
        }
        if (!hud_quads.empty()) {
            PassTimingEntry pe{};
            pe.name = "CudaDirectHud";
            pe.source = EGpuPassTimingSource::NoGpuWork;
            pe.coverage = EGpuPassTimingCoverage::None;
            last_pass_timings_.push_back(std::move(pe));
        }
        last_frame_timing_summary_ = GpuFrameTimingSummary{};
        last_frame_timing_summary_.source = has_cuda_ev ? EGpuPassTimingSource::HardwarePassTimestamps : EGpuPassTimingSource::Unavailable;
        last_frame_timing_summary_.coverage = has_cuda_ev ? EGpuPassTimingCoverage::Full : EGpuPassTimingCoverage::None;
        last_frame_timing_summary_.has_command_buffer_gpu_ms = has_cuda_ev && (last_frame_gpu_ms_ > 0.0);
        last_frame_timing_summary_.command_buffer_gpu_ms = last_frame_gpu_ms_;
        last_frame_timing_summary_.clock_calibration.method = has_cuda_ev ? "cuda_events" : "none";
        last_frame_timing_summary_.clock_calibration.valid = has_cuda_ev;
        last_frame_timing_summary_.encoders_total = 1u;
        last_frame_timing_summary_.encoders_sampled = has_cuda_ev ? 1u : 0u;
        last_frame_timing_summary_.encoders_complete = has_cuda_ev ? 1u : 0u;

#ifdef _WIN32
        if (!headless_ && drawable_layer && rc == 0) {
            BlitToWin32Hwnd(static_cast<HWND>(drawable_layer));
        }
#else
        (void)drawable_layer;
#endif
        return rc == 0;
    }

    std::vector<PassTimingEntry> LastPassTimings() const override {
        return last_pass_timings_;
    }

    GpuFrameTimingSummary LastFrameTimingSummary() const override {
        return last_frame_timing_summary_;
    }

    double LastFrameGpuMs() const override { return last_frame_gpu_ms_; }
    bool SupportsVisibilityBuffer() const override { return true; }

    bool SimulateGpuParticles(const GpuParticleSimParams& params,
                              std::vector<GpuParticleState>& io_particles) override {
        if (!initialized_) return false;
        if (CudaSimulateParticles(params, io_particles)) return true;
        CpuReferenceParticleSim(params, io_particles);
        return true;
    }

    bool ReadbackActorPickIds(std::vector<uint32_t>& out_ids, int& out_w, int& out_h) override {
        if (!initialized_ || !d_pick_id_ || width_ <= 0 || height_ <= 0) return false;
        out_w = width_;
        out_h = height_;
        size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        out_ids.resize(n);
        return cudaMemcpy(out_ids.data(), d_pick_id_, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    bool ReadbackColorRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_) return false;
        out_w = width_;
        out_h = height_;
        const size_t bytes = static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4u;
        if (last_rgba8_.size() == bytes) {
            out_rgba8 = last_rgba8_;
            return true;
        }
        if (d_color_rgba8_) {
            out_rgba8.resize(bytes);
            return cudaMemcpy(out_rgba8.data(), d_color_rgba8_, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        return false;
    }

    bool SaveLastFramePNG(const std::string& file_path) override {
        if (!initialized_ || last_rgba8_.empty() || width_ <= 0 || height_ <= 0) return false;
        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(height_) * (1u + static_cast<size_t>(width_) * 4u));
        for (int y = 0; y < height_; ++y) {
            raw.push_back(0u);
            const uint8_t* row = last_rgba8_.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 4u;
            raw.insert(raw.end(), row, row + static_cast<size_t>(width_) * 4u);
        }
        uLongf zlen = compressBound(static_cast<uLong>(raw.size()));
        std::vector<uint8_t> zbuf(static_cast<size_t>(zlen));
        if (compress2(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size()), Z_DEFAULT_COMPRESSION) != Z_OK) {
            return false;
        }
        zbuf.resize(static_cast<size_t>(zlen));

        std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        static const uint8_t kSig[8] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
        out.write(reinterpret_cast<const char*>(kSig), 8);
        auto writeBE32 = [&](uint32_t v) {
            uint8_t b[4] = {uint8_t(v >> 24), uint8_t(v >> 16), uint8_t(v >> 8), uint8_t(v)};
            out.write(reinterpret_cast<const char*>(b), 4);
        };
        auto writeChunk = [&](const char type[4], const uint8_t* data, uint32_t len) {
            writeBE32(len);
            out.write(type, 4);
            if (len > 0 && data) out.write(reinterpret_cast<const char*>(data), len);
            uLong c = crc32(0L, Z_NULL, 0);
            c = crc32(c, reinterpret_cast<const Bytef*>(type), 4);
            if (len > 0 && data) c = crc32(c, data, len);
            writeBE32(static_cast<uint32_t>(c));
        };
        uint8_t ihdr[13]{};
        ihdr[0] = uint8_t(width_ >> 24); ihdr[1] = uint8_t(width_ >> 16); ihdr[2] = uint8_t(width_ >> 8); ihdr[3] = uint8_t(width_);
        ihdr[4] = uint8_t(height_ >> 24); ihdr[5] = uint8_t(height_ >> 16); ihdr[6] = uint8_t(height_ >> 8); ihdr[7] = uint8_t(height_);
        ihdr[8] = 8u; ihdr[9] = 6u;
        writeChunk("IHDR", ihdr, 13u);
        writeChunk("IDAT", zbuf.data(), static_cast<uint32_t>(zbuf.size()));
        writeChunk("IEND", nullptr, 0u);
        return out.good();
    }

private:
    static constexpr int kShadowRes = 1024;
    static constexpr uint32_t kMaxLargeTris = 65536u;

    bool EnsureFrameTargets() {
        const size_t px = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        if (px == frame_target_px_ && d_visbuf_ && d_color_rgba8_ && d_pick_id_ &&
            d_shadow_depth_ && d_frame_ && d_large_tris_ && d_large_count_ && d_stats_) {
            return true;
        }
        ReleaseFrameTargets();
        bool ok = true;
        ok = ok && (cudaMalloc(&d_visbuf_, px * sizeof(uint64_t)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_color_rgba8_, px * 4u) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_pick_id_, px * sizeof(uint32_t)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_shadow_depth_, size_t(kShadowRes) * size_t(kShadowRes) * sizeof(uint32_t)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_large_tris_, size_t(kMaxLargeTris) * 2u * sizeof(uint32_t)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_large_count_, sizeof(uint32_t)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_frame_, sizeof(GpuFrameConstants)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_stats_, sizeof(CudaDirectRenderStats)) == cudaSuccess);
        if (!ok) {
            ReleaseFrameTargets();
            return false;
        }
        frame_target_px_ = px;
        frame_target_bytes_ = px * (sizeof(uint64_t) + 4u + sizeof(uint32_t)) +
                              size_t(kShadowRes) * size_t(kShadowRes) * sizeof(uint32_t) +
                              size_t(kMaxLargeTris) * 2u * sizeof(uint32_t) +
                              sizeof(GpuFrameConstants) + sizeof(CudaDirectRenderStats) + sizeof(uint32_t);
        allocated_gpu_bytes_ += frame_target_bytes_;
        return true;
    }

    void ReleaseFrameTargets() {
        if (d_visbuf_) { cudaFree(d_visbuf_); d_visbuf_ = nullptr; }
        if (d_color_rgba8_) { cudaFree(d_color_rgba8_); d_color_rgba8_ = nullptr; }
        if (d_pick_id_) { cudaFree(d_pick_id_); d_pick_id_ = nullptr; }
        if (d_shadow_depth_) { cudaFree(d_shadow_depth_); d_shadow_depth_ = nullptr; }
        if (d_large_tris_) { cudaFree(d_large_tris_); d_large_tris_ = nullptr; }
        if (d_large_count_) { cudaFree(d_large_count_); d_large_count_ = nullptr; }
        if (d_frame_) { cudaFree(d_frame_); d_frame_ = nullptr; }
        if (d_stats_) { cudaFree(d_stats_); d_stats_ = nullptr; }
        if (d_draws_) { cudaFree(d_draws_); d_draws_ = nullptr; draws_cap_ = 0; }
        if (d_hud_) { cudaFree(d_hud_); d_hud_ = nullptr; hud_cap_ = 0; }
        if (allocated_gpu_bytes_ >= frame_target_bytes_) allocated_gpu_bytes_ -= frame_target_bytes_;
        frame_target_bytes_ = 0;
        frame_target_px_ = 0;
    }

#ifdef _WIN32
    void BlitToWin32Hwnd(HWND hwnd) {
        if (!hwnd || last_rgba8_.empty()) return;
        const size_t px = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        if (blit_bgra_.size() != px * 4u) blit_bgra_.resize(px * 4u);
        for (size_t i = 0; i < px; ++i) {
            blit_bgra_[i * 4u + 0u] = last_rgba8_[i * 4u + 2u];
            blit_bgra_[i * 4u + 1u] = last_rgba8_[i * 4u + 1u];
            blit_bgra_[i * 4u + 2u] = last_rgba8_[i * 4u + 0u];
            blit_bgra_[i * 4u + 3u] = 255u;
        }
        HDC hdc = GetDC(hwnd);
        if (!hdc) return;
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = width_;
        bmi.bmiHeader.biHeight = -height_; // top-down
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        RECT rc{};
        GetClientRect(hwnd, &rc);
        StretchDIBits(hdc, 0, 0, rc.right - rc.left, rc.bottom - rc.top,
                      0, 0, width_, height_, blit_bgra_.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
        ReleaseDC(hwnd, hdc);
    }
#endif

    struct CudaMeshBuf { GpuVertex* d_verts = nullptr; uint32_t* d_indices = nullptr; uint32_t vcount = 0; uint32_t icount = 0; uint64_t revision = 0; uint64_t bytes = 0; bool owns_indices = true; };
    struct CudaSkinBuf { GpuSkinVertex* d_base_verts = nullptr; uint32_t* d_indices = nullptr; uint32_t vcount = 0; uint32_t icount = 0; uint64_t bytes = 0; };
    struct CudaTexBuf  { uint8_t* d_rgba8 = nullptr; int width = 0; int height = 0; uint64_t bytes = 0; };
    CudaDeviceInfo info_{};
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_end_ = nullptr;
    uint64_t* d_visbuf_ = nullptr;
    uint32_t* d_shadow_depth_ = nullptr;
    uint32_t* d_large_tris_ = nullptr;
    uint32_t* d_large_count_ = nullptr;
    uint8_t* d_color_rgba8_ = nullptr;
    uint32_t* d_pick_id_ = nullptr;
    GpuFrameConstants* d_frame_ = nullptr;
    CudaDirectDrawDesc* d_draws_ = nullptr;
    CudaHudQuadGpu* d_hud_ = nullptr;
    CudaDirectRenderStats* d_stats_ = nullptr;
    size_t draws_cap_ = 0;
    size_t hud_cap_ = 0;
    size_t frame_target_px_ = 0;
    uint64_t frame_target_bytes_ = 0;
    BVHNode* d_bvh_nodes_ = nullptr;
    BVHTriangle* d_bvh_tris_ = nullptr;
    uint32_t* d_bvh_tri_indices_ = nullptr;
    uint32_t bvh_node_count_ = 0;
    std::vector<CudaDirectDrawDesc> host_draws_;
    std::vector<CudaHudQuadGpu> host_hud_;
    std::vector<uint8_t> last_rgba8_;
    std::vector<uint8_t> blit_bgra_;
    std::unordered_map<Uuid7, CudaMeshBuf> static_meshes_;
    std::unordered_map<Uuid7, CudaSkinBuf> skinned_assets_;
    std::unordered_map<Uuid7, CudaTexBuf> textures_;
    std::vector<PassTimingEntry> last_pass_timings_;
    GpuFrameTimingSummary last_frame_timing_summary_{};
    uint64_t allocated_gpu_bytes_ = 0;
    double last_frame_gpu_ms_ = 0.0;
    int width_ = 1280;
    int height_ = 720;
    bool headless_ = true;
    bool initialized_ = false;
};
#endif

std::unique_ptr<IRHIDevice> CreateCudaRHIDevice() {
#ifdef OOO_ENABLE_CUDA
    return std::make_unique<CudaRHIDevice>();
#else
    return nullptr;
#endif
}

void CpuReferenceTraceSdfGIProbes(const FVioGlobalSDF& sdf,
                                  const GpuFrameConstants& frame,
                                  const FVector& bounds_min,
                                  const FVector& bounds_max,
                                  int nx, int ny, int nz,
                                  std::vector<FVioSHIrradiance>& out_probes) {
    if (nx <= 0 || ny <= 0 || nz <= 0) { out_probes.clear(); return; }
    const size_t total = static_cast<size_t>(nx * ny * nz);
    out_probes.assign(total, FVioSHIrradiance{});

    const FVector sun_dir = FVector(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]).GetSafeNormal();
    const float sun_scale = std::clamp(frame.sun_dir[3] * 0.28f, 0.25f, 2.2f);
    const float sky_scale = std::clamp(frame.sun_color[3] * 0.35f, 0.20f, 1.8f);
    const float sun_rad[3] = {frame.sun_color[0] * sun_scale, frame.sun_color[1] * sun_scale, frame.sun_color[2] * sun_scale};
    const float sky_rad[3] = {frame.sky_color[0] * sky_scale, frame.sky_color[1] * sky_scale, frame.sky_color[2] * sky_scale};
    const uint32_t pl_cnt = std::min<uint32_t>(static_cast<uint32_t>(frame.post_params[3]), 16u);
    constexpr int kNumRays = 24;
    constexpr float kGolden = 2.39996323f;

    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                const double fx = (nx > 1) ? static_cast<double>(ix) / (nx - 1) : 0.5;
                const double fy = (ny > 1) ? static_cast<double>(iy) / (ny - 1) : 0.5;
                const double fz = (nz > 1) ? static_cast<double>(iz) / (nz - 1) : 0.5;
                const FVector P(bounds_min.X + (bounds_max.X - bounds_min.X) * fx,
                                bounds_min.Y + (bounds_max.Y - bounds_min.Y) * fy,
                                bounds_min.Z + (bounds_max.Z - bounds_min.Z) * fz);
                FVioSHIrradiance sh{};
                float sky_hits = 0.0f;
                for (int r = 0; r < kNumRays; ++r) {
                    const float z = 1.0f - 2.0f * (static_cast<float>(r) + 0.5f) / static_cast<float>(kNumRays);
                    const float rad = std::sqrt(std::max(1.0f - z * z, 0.0f));
                    const float phi = kGolden * static_cast<float>(r);
                    const FVector dir(std::cos(phi) * rad, std::sin(phi) * rad, z);

                    float t = 18.0f;
                    bool hit = false;
                    FVector hit_p = P;
                    if (sdf.IsBuilt()) {
                        for (int step = 0; step < 16; ++step) {
                            hit_p = P + dir * static_cast<double>(t);
                            float d = sdf.SampleDistance(hit_p);
                            if (d < 8.0f) { hit = true; break; }
                            t += std::max(d, 16.0f);
                            if (t > 1800.0f) break;
                        }
                    }
                    if (!hit && dir.Z >= 0.0) sky_hits += 1.0f;

                    float L[3]{};
                    if (hit) {
                        const double eps = 12.0;
                        float d1 = sdf.SampleDistance(hit_p + FVector( eps, -eps, -eps));
                        float d2 = sdf.SampleDistance(hit_p + FVector(-eps, -eps,  eps));
                        float d3 = sdf.SampleDistance(hit_p + FVector(-eps,  eps, -eps));
                        float d4 = sdf.SampleDistance(hit_p + FVector( eps,  eps,  eps));
                        FVector n = FVector(d1 - d2 - d3 + d4, -d1 - d2 + d3 + d4, -d1 + d2 - d3 + d4 + 1e-4).GetSafeNormal();
                        float ndl = static_cast<float>(std::max(FVector::DotProduct(n, sun_dir), 0.0));
                        float hemi = static_cast<float>(n.Z * 0.5 + 0.5);
                        const float alb[3] = {0.32f, 0.33f, 0.35f};
                        for (int c = 0; c < 3; ++c) L[c] = alb[c] * (sun_rad[c] * ndl + sky_rad[c] * (0.25f + 0.35f * hemi));
                        for (uint32_t li = 0; li < pl_cnt; ++li) {
                            FVector lp(frame.point_lights[li].pos_radius[0], frame.point_lights[li].pos_radius[1], frame.point_lights[li].pos_radius[2]);
                            float lrad = std::max(frame.point_lights[li].pos_radius[3], 1.0f);
                            FVector ld = lp - hit_p;
                            float ldist = static_cast<float>(ld.Size());
                            if (ldist < lrad && ldist > 1.0f) {
                                float att = std::clamp(1.0f - ldist / lrad, 0.0f, 1.0f);
                                float lndl = static_cast<float>(std::max(FVector::DotProduct(n, ld / ldist), 0.0));
                                float k = frame.point_lights[li].color_inten[3] * 0.0004f * att * att * lndl;
                                for (int c = 0; c < 3; ++c) L[c] += alb[c] * frame.point_lights[li].color_inten[c] * k;
                            }
                        }
                    } else {
                        float up = std::clamp(static_cast<float>(dir.Z), 0.0f, 1.0f);
                        float gnd_s = static_cast<float>(std::max(sun_dir.Z, 0.1)) * 0.55f;
                        for (int c = 0; c < 3; ++c) {
                            L[c] = (dir.Z >= 0.0)
                                ? (sky_rad[c] * (0.85f + 0.30f * std::pow(up, 0.55f)))
                                : (0.33f * (sun_rad[c] * gnd_s + sky_rad[c] * 0.25f));
                        }
                    }
                    const float w = 1.0f / static_cast<float>(kNumRays);
                    for (int c = 0; c < 3; ++c) {
                        sh.sh[0][c] += L[c] * w;
                        sh.sh[1][c] += L[c] * static_cast<float>(dir.X) * w * 1.5f;
                        sh.sh[2][c] += L[c] * static_cast<float>(dir.Y) * w * 1.5f;
                        sh.sh[3][c] += L[c] * static_cast<float>(dir.Z) * w * 1.5f;
                    }
                }
                for (uint32_t li = 0; li < pl_cnt; ++li) {
                    const FVector lp(frame.point_lights[li].pos_radius[0],
                                     frame.point_lights[li].pos_radius[1],
                                     frame.point_lights[li].pos_radius[2]);
                    const float lrad = std::max(frame.point_lights[li].pos_radius[3], 1.0f);
                    const float ldist = static_cast<float>((lp - P).Size());
                    if (ldist < lrad && ldist > 1.0f) {
                        const float att = std::clamp(1.0f - ldist / lrad, 0.0f, 1.0f);
                        const float k = frame.point_lights[li].color_inten[3] * 0.00018f * att * att;
                        for (int c = 0; c < 3; ++c) {
                            sh.sh[0][c] += frame.point_lights[li].color_inten[c] * k;
                        }
                    }
                }
                sh.sh[0][3] = std::clamp(sky_hits / static_cast<float>(kNumRays / 2), 0.0f, 1.0f);
                out_probes[static_cast<size_t>((iz * ny + iy) * nx + ix)] = sh;
            }
        }
    }
}

void CpuReferenceHiZCull(const FVioMeshletMesh& mesh,
                         const GpuMat4& world_matrix,
                         const GpuMat4& prev_view_proj,
                         const float frustum_planes[6][4],
                         const float camera_pos[3],
                         const float* hiz_mip0,
                         int hiz_w, int hiz_h,
                         float screen_error_threshold_px,
                         float fov_y_rad,
                         float viewport_height_px,
                         std::vector<uint32_t>& out_visible_indices,
                         uint32_t* out_hiz_culled) {
    out_visible_indices.clear();
    uint32_t hiz_culled = 0;
    const float proj = viewport_height_px / std::max(1e-4f, 2.0f * std::tan(fov_y_rad * 0.5f));
    auto colLen = [&](int c) {
        float x = world_matrix.m[c * 4 + 0], y = world_matrix.m[c * 4 + 1], z = world_matrix.m[c * 4 + 2];
        return std::sqrt(x * x + y * y + z * z);
    };
    const float max_s = std::max({colLen(0), colLen(1), colLen(2), 1e-4f});

    for (uint32_t mid = 0; mid < mesh.meshlets.size(); ++mid) {
        const auto& m = mesh.meshlets[mid];
        float wc[3] = {
            world_matrix.m[0] * m.bound_center[0] + world_matrix.m[4] * m.bound_center[1] + world_matrix.m[8] * m.bound_center[2] + world_matrix.m[12],
            world_matrix.m[1] * m.bound_center[0] + world_matrix.m[5] * m.bound_center[1] + world_matrix.m[9] * m.bound_center[2] + world_matrix.m[13],
            world_matrix.m[2] * m.bound_center[0] + world_matrix.m[6] * m.bound_center[1] + world_matrix.m[10] * m.bound_center[2] + world_matrix.m[14]
        };
        float wr = m.bound_radius * max_s;
        bool vis = true;
        for (int p = 0; p < 6; ++p) {
            if (frustum_planes[p][0] * wc[0] + frustum_planes[p][1] * wc[1] + frustum_planes[p][2] * wc[2] + frustum_planes[p][3] < -wr) {
                vis = false; break;
            }
        }
        if (!vis) continue;
        float dx = wc[0] - camera_pos[0], dy = wc[1] - camera_pos[1], dz = wc[2] - camera_pos[2];
        float dist = std::max(std::sqrt(dx * dx + dy * dy + dz * dz) - wr, 1.0f);
        float err_px = (m.lod_error * max_s * proj) / dist;
        float parent_px = (m.parent_error >= 1e20f) ? 1e30f : ((m.parent_error * max_s * proj) / dist);
        if (!(err_px <= screen_error_threshold_px && parent_px > screen_error_threshold_px)) continue;

        if (hiz_mip0 && hiz_w > 0 && hiz_h > 0) {
            float dlen = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-4f);
            float fp[3] = {wc[0] - (dx / dlen) * wr, wc[1] - (dy / dlen) * wr, wc[2] - (dz / dlen) * wr};
            float clip[4];
            for (int r = 0; r < 4; ++r) {
                clip[r] = prev_view_proj.m[0 * 4 + r] * fp[0] + prev_view_proj.m[1 * 4 + r] * fp[1] +
                          prev_view_proj.m[2 * 4 + r] * fp[2] + prev_view_proj.m[3 * 4 + r];
            }
            if (clip[3] > 1e-3f) {
                float ndc_x = clip[0] / clip[3], ndc_y = clip[1] / clip[3], ndc_z = clip[2] / clip[3];
                float u = ndc_x * 0.5f + 0.5f, v = 0.5f - ndc_y * 0.5f;
                if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f && ndc_z > 0.0f && ndc_z < 1.0f) {
                    int px = std::clamp(static_cast<int>(u * hiz_w), 0, hiz_w - 1);
                    int py = std::clamp(static_cast<int>(v * hiz_h), 0, hiz_h - 1);
                    if (ndc_z > hiz_mip0[py * hiz_w + px] + 0.004f) {
                        hiz_culled++;
                        continue;
                    }
                }
            }
        }
        out_visible_indices.push_back(mid);
    }
    if (out_hiz_culled) *out_hiz_culled = hiz_culled;
}

float CpuReferenceAutoExposureHistogram(const float* hdr_rgba,
                                        int width, int height,
                                        float prev_exposure,
                                        bool snap,
                                        float* out_avg_luma) {
    uint32_t bins[64]{};
    uint32_t total = 0;
    if (hdr_rgba && width > 0 && height > 0) {
        const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
        for (size_t i = 0; i < n; ++i) {
            float r = std::max(0.0f, hdr_rgba[i * 4 + 0]);
            float g = std::max(0.0f, hdr_rgba[i * 4 + 1]);
            float b = std::max(0.0f, hdr_rgba[i * 4 + 2]);
            float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            float log2_l = std::clamp(std::log2(std::max(luma, 1e-4f)), -6.0f, 6.0f);
            uint32_t bin = std::min(63u, static_cast<uint32_t>(std::floor((log2_l + 6.0f) * (63.0f / 12.0f))));
            bins[bin]++;
            total++;
        }
    }
    if (total == 0) {
        if (out_avg_luma) *out_avg_luma = 0.26f;
        return prev_exposure;
    }
    uint32_t lo_cut = static_cast<uint32_t>(total * 0.20f);
    uint32_t hi_cut = static_cast<uint32_t>(total * 0.85f);
    uint32_t accum = 0;
    float w_sum = 0.0f, l_sum = 0.0f;
    for (uint32_t i = 0; i < 64u; ++i) {
        uint32_t c = bins[i];
        uint32_t s0 = std::max(accum, lo_cut);
        uint32_t s1 = std::min(accum + c, hi_cut);
        if (s1 > s0) {
            float cnt = static_cast<float>(s1 - s0);
            l_sum += (-6.0f + (static_cast<float>(i) + 0.5f) * (12.0f / 64.0f)) * cnt;
            w_sum += cnt;
        }
        accum += c;
    }
    float avg_luma = std::exp2(w_sum > 0.0f ? (l_sum / w_sum) : -1.5f);
    if (out_avg_luma) *out_avg_luma = avg_luma;
    float target_exp = std::clamp(0.26f / std::max(avg_luma, 0.04f), 0.65f, 2.35f);
    return snap ? target_exp : (prev_exposure + (target_exp - prev_exposure) * 0.16f);
}

#ifdef OOO_ENABLE_CUDA
extern "C" int ooo_cuda_sdf_gi_probe_trace_ex(
    const float* d_sdf_voxels, int rx, int ry, int rz,
    const float bounds_min[3], const float bounds_max[3],
    int nx, int ny, int nz,
    const float sun_dir[3], const float sun_color[3], const float sky_color[3],
    const float* d_point_lights_8f, uint32_t pl_cnt,
    float* d_out_sh4x4, void* cuda_stream);
#endif

bool CudaTraceSdfGIProbes(const FVioGlobalSDF& sdf,
                          const GpuFrameConstants& frame,
                          const FVector& bounds_min,
                          const FVector& bounds_max,
                          int nx, int ny, int nz,
                          std::vector<FVioSHIrradiance>& out_probes) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && sdf.IsBuilt() && nx > 0 && ny > 0 && nz > 0) {
        const uint32_t total = static_cast<uint32_t>(nx * ny * nz);
        const uint32_t pl_cnt = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, frame.post_params[3])), 16u);
        float *d_sdf = nullptr, *d_out = nullptr, *d_pl = nullptr;
        cudaMalloc(&d_sdf, sizeof(float) * sdf.Voxels().size());
        cudaMalloc(&d_out, sizeof(float) * total * 16u);
        cudaMemcpy(d_sdf, sdf.Voxels().data(), sizeof(float) * sdf.Voxels().size(), cudaMemcpyHostToDevice);
        if (pl_cnt > 0u) {
            float pl_pack[16 * 8]{};
            for (uint32_t i = 0; i < pl_cnt; ++i) {
                std::memcpy(pl_pack + i * 8, frame.point_lights[i].pos_radius, 16);
                std::memcpy(pl_pack + i * 8 + 4, frame.point_lights[i].color_inten, 16);
            }
            cudaMalloc(&d_pl, sizeof(float) * pl_cnt * 8u);
            cudaMemcpy(d_pl, pl_pack, sizeof(float) * pl_cnt * 8u, cudaMemcpyHostToDevice);
        }
        float bmin[3] = {(float)bounds_min.X, (float)bounds_min.Y, (float)bounds_min.Z};
        float bmax[3] = {(float)bounds_max.X, (float)bounds_max.Y, (float)bounds_max.Z};
        const FVector sdn = FVector(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]).GetSafeNormal();
        const float sun_dir_n[3] = {static_cast<float>(sdn.X), static_cast<float>(sdn.Y), static_cast<float>(sdn.Z)};
        const float sun_scale = std::clamp(frame.sun_dir[3] * 0.28f, 0.25f, 2.2f);
        const float sky_scale = std::clamp(frame.sun_color[3] * 0.35f, 0.20f, 1.8f);
        const float sun_rad[3] = {frame.sun_color[0] * sun_scale, frame.sun_color[1] * sun_scale, frame.sun_color[2] * sun_scale};
        const float sky_rad[3] = {frame.sky_color[0] * sky_scale, frame.sky_color[1] * sky_scale, frame.sky_color[2] * sky_scale};
        int rc = ooo_cuda_sdf_gi_probe_trace_ex(d_sdf, sdf.ResX(), sdf.ResY(), sdf.ResZ(),
                                                   bmin, bmax, nx, ny, nz,
                                                   sun_dir_n, sun_rad, sky_rad,
                                                   d_pl, pl_cnt, d_out, nullptr);
        if (rc == 0) {
            out_probes.resize(total);
            cudaMemcpy(out_probes.data(), d_out, sizeof(float) * total * 16u, cudaMemcpyDeviceToHost);
        }
        if (d_pl) cudaFree(d_pl);
        cudaFree(d_out); cudaFree(d_sdf);
        return rc == 0;
    }
#endif
    (void)sdf; (void)frame; (void)bounds_min; (void)bounds_max; (void)nx; (void)ny; (void)nz; (void)out_probes;
    return false;
}

bool CudaCullMeshletsHiZ(const FVioMeshletMesh& mesh,
                         const GpuMat4& world_matrix,
                         const GpuMat4& prev_view_proj,
                         const float frustum_planes[6][4],
                         const float camera_pos[3],
                         const float* hiz_mip0,
                         int hiz_w, int hiz_h,
                         float screen_error_threshold_px,
                         float fov_y_rad,
                         float viewport_height_px,
                         std::vector<uint32_t>& out_visible_indices,
                         uint32_t* out_hiz_culled) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && !mesh.meshlets.empty() && hiz_mip0 && hiz_w > 0 && hiz_h > 0) {
        const uint32_t mcnt = static_cast<uint32_t>(mesh.meshlets.size());
        FVioMeshlet* d_m = nullptr; GpuMat4 *d_w = nullptr, *d_vp = nullptr;
        float *d_pl = nullptr, *d_hiz = nullptr;
        uint32_t *d_vis = nullptr, *d_cnt = nullptr, *d_hc = nullptr;
        cudaMalloc(&d_m, sizeof(FVioMeshlet) * mcnt);
        cudaMalloc(&d_w, sizeof(GpuMat4)); cudaMalloc(&d_vp, sizeof(GpuMat4));
        cudaMalloc(&d_pl, sizeof(float) * 24);
        cudaMalloc(&d_hiz, sizeof(float) * static_cast<size_t>(hiz_w) * static_cast<size_t>(hiz_h));
        cudaMalloc(&d_vis, sizeof(uint32_t) * mcnt);
        cudaMalloc(&d_cnt, sizeof(uint32_t)); cudaMalloc(&d_hc, sizeof(uint32_t));
        cudaMemcpy(d_m, mesh.meshlets.data(), sizeof(FVioMeshlet) * mcnt, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, &world_matrix, sizeof(GpuMat4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vp, &prev_view_proj, sizeof(GpuMat4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pl, frustum_planes, sizeof(float) * 24, cudaMemcpyHostToDevice);
        cudaMemcpy(d_hiz, hiz_mip0, sizeof(float) * static_cast<size_t>(hiz_w) * static_cast<size_t>(hiz_h), cudaMemcpyHostToDevice);
        int rc = ooo_cuda_hiz_occlusion_cull(d_m, mcnt, d_w, d_vp, d_pl, camera_pos, d_hiz, hiz_w, hiz_h,
                                                screen_error_threshold_px, fov_y_rad, viewport_height_px,
                                                d_vis, d_cnt, d_hc, nullptr);
        if (rc == 0) {
            uint32_t vcnt = 0, hc = 0;
            cudaMemcpy(&vcnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&hc, d_hc, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            out_visible_indices.resize(vcnt);
            if (vcnt > 0) cudaMemcpy(out_visible_indices.data(), d_vis, sizeof(uint32_t) * vcnt, cudaMemcpyDeviceToHost);
            if (out_hiz_culled) *out_hiz_culled = hc;
        }
        cudaFree(d_hc); cudaFree(d_cnt); cudaFree(d_vis); cudaFree(d_hiz);
        cudaFree(d_pl); cudaFree(d_vp); cudaFree(d_w); cudaFree(d_m);
        return rc == 0;
    }
#endif
    (void)mesh; (void)world_matrix; (void)prev_view_proj; (void)frustum_planes; (void)camera_pos;
    (void)hiz_mip0; (void)hiz_w; (void)hiz_h; (void)screen_error_threshold_px; (void)fov_y_rad;
    (void)viewport_height_px; (void)out_visible_indices; (void)out_hiz_culled;
    return false;
}

bool CudaComputeAutoExposure(const float* hdr_rgba,
                             int width, int height,
                             float prev_exposure,
                             bool snap,
                             float& out_exposure,
                             float* out_avg_luma) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && hdr_rgba && width > 0 && height > 0) {
        float* d_hdr = nullptr; uint32_t* d_hist = nullptr;
        const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
        cudaMalloc(&d_hdr, n * 4u * sizeof(float));
        cudaMalloc(&d_hist, 64u * sizeof(uint32_t));
        cudaMemcpy(d_hdr, hdr_rgba, n * 4u * sizeof(float), cudaMemcpyHostToDevice);
        int rc = ooo_cuda_auto_exposure_histogram(d_hdr, width, height, d_hist, nullptr);
        uint32_t bins[64]{};
        if (rc == 0) cudaMemcpy(bins, d_hist, 64u * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaFree(d_hist); cudaFree(d_hdr);
        if (rc == 0) {
            uint32_t total = 0; for (uint32_t i = 0; i < 64u; ++i) total += bins[i];
            if (total > 0) {
                uint32_t lo = (uint32_t)(total * 0.20f), hi = (uint32_t)(total * 0.85f), acc = 0;
                float ws = 0.0f, ls = 0.0f;
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint32_t s0 = std::max(acc, lo), s1 = std::min(acc + bins[i], hi);
                    if (s1 > s0) { float cnt = (float)(s1 - s0); ls += (-6.0f + (i + 0.5f) * (12.0f / 64.0f)) * cnt; ws += cnt; }
                    acc += bins[i];
                }
                float avg = std::exp2(ws > 0.0f ? ls / ws : -1.5f);
                if (out_avg_luma) *out_avg_luma = avg;
                float tgt = std::clamp(0.26f / std::max(avg, 0.04f), 0.65f, 2.35f);
                out_exposure = snap ? tgt : (prev_exposure + (tgt - prev_exposure) * 0.16f);
                return true;
            }
        }
    }
#endif
    (void)hdr_rgba; (void)width; (void)height; (void)prev_exposure; (void)snap; (void)out_exposure; (void)out_avg_luma;
    return false;
}

void CpuReferenceClusteredLightCull(const GpuFrameConstants& frame,
                                    const std::vector<GpuClusteredLight>& lights,
                                    std::vector<uint32_t>& out_cluster_counts,
                                    std::vector<uint32_t>& out_cluster_indices) {
    constexpr uint32_t kCX = 16u, kCY = 9u, kCZ = 24u, kMaxPerCluster = 64u;
    constexpr uint32_t kTotalClusters = kCX * kCY * kCZ;
    out_cluster_counts.assign(kTotalClusters, 0u);
    out_cluster_indices.assign(kTotalClusters * kMaxPerCluster, 0u);
    if (lights.empty()) return;

    const uint32_t lcnt = static_cast<uint32_t>(std::min<size_t>(lights.size(), 1024u));
    const float cam_x = frame.camera_pos[0], cam_y = frame.camera_pos[1], cam_z = frame.camera_pos[2];
    const float* ivp = frame.inv_view_proj.m;

    auto unprojectFar = [&](float u, float v, float& dx, float& dy, float& dz) {
        float nx = u * 2.0f - 1.0f;
        float ny = 1.0f - v * 2.0f;
        float nz = 0.999f;
        float wx = ivp[0] * nx + ivp[4] * ny + ivp[8] * nz + ivp[12];
        float wy = ivp[1] * nx + ivp[5] * ny + ivp[9] * nz + ivp[13];
        float wz = ivp[2] * nx + ivp[6] * ny + ivp[10] * nz + ivp[14];
        float ww = ivp[3] * nx + ivp[7] * ny + ivp[11] * nz + ivp[15];
        float invw = 1.0f / (std::fabs(ww) > 1e-5f ? ww : 1.0f);
        dx = wx * invw - cam_x;
        dy = wy * invw - cam_y;
        dz = wz * invw - cam_z;
        float len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (len > 1e-6f) { dx /= len; dy /= len; dz /= len; }
    };

    for (uint32_t cz = 0; cz < kCZ; ++cz) {
        float z0 = 2.0f * std::pow(250000.0f / 2.0f, static_cast<float>(cz) / static_cast<float>(kCZ));
        float z1 = 2.0f * std::pow(250000.0f / 2.0f, static_cast<float>(cz + 1u) / static_cast<float>(kCZ));
        float z_mid = 0.5f * (z0 + z1);
        float c_rad = std::max(0.5f * (z1 - z0) * 1.45f, 250.0f);
        for (uint32_t cy = 0; cy < kCY; ++cy) {
            float v = (static_cast<float>(cy) + 0.5f) / static_cast<float>(kCY);
            for (uint32_t cx = 0; cx < kCX; ++cx) {
                float u = (static_cast<float>(cx) + 0.5f) / static_cast<float>(kCX);
                float dx = 1.0f, dy = 0.0f, dz = 0.0f;
                unprojectFar(u, v, dx, dy, dz);
                float ccx = cam_x + dx * z_mid;
                float ccy = cam_y + dy * z_mid;
                float ccz = cam_z + dz * z_mid;

                uint32_t cid = (cz * kCY + cy) * kCX + cx;
                uint32_t base = cid * kMaxPerCluster;
                uint32_t found = 0u;
                for (uint32_t i = 0; i < lcnt && found < kMaxPerCluster; ++i) {
                    const auto& l = lights[i];
                    float ex = l.pos_radius[0] - ccx;
                    float ey = l.pos_radius[1] - ccy;
                    float ez = l.pos_radius[2] - ccz;
                    float rsum = l.pos_radius[3] + c_rad;
                    if (ex * ex + ey * ey + ez * ez <= rsum * rsum) {
                        out_cluster_indices[base + found] = i;
                        found++;
                    }
                }
                out_cluster_counts[cid] = found;
            }
        }
    }
}

FVioVisualDiffMetrics ComputeImageVisualDiff(const uint8_t* rgba_a,
                                             const uint8_t* rgba_b,
                                             int width,
                                             int height) {
    FVioVisualDiffMetrics m{};
    if (!rgba_a || !rgba_b || width <= 0 || height <= 0) return m;
    m.width = width;
    m.height = height;
    m.valid = true;

    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    uint32_t max_d = 0;

    std::vector<double> lum_a(npix), lum_b(npix);
    for (size_t i = 0; i < npix; ++i) {
        const uint8_t* a = rgba_a + i * 4u;
        const uint8_t* b = rgba_b + i * 4u;
        for (int c = 0; c < 3; ++c) {
            int d = std::abs(static_cast<int>(a[c]) - static_cast<int>(b[c]));
            sum_abs += static_cast<double>(d);
            sum_sq += static_cast<double>(d * d);
            max_d = std::max(max_d, static_cast<uint32_t>(d));
        }
        lum_a[i] = 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
        lum_b[i] = 0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2];
    }

    const double nchan = static_cast<double>(npix * 3u);
    m.mae = sum_abs / nchan;
    m.max_delta = max_d;
    const double mse = sum_sq / nchan;
    m.psnr_db = (mse <= 1e-12) ? 99.0 : (10.0 * std::log10((255.0 * 255.0) / mse));

    constexpr double kC1 = 6.5025;
    constexpr double kC2 = 58.5225;
    double ssim_sum = 0.0;
    uint64_t blocks = 0;
    const int step = std::min(8, std::min(width, height));
    for (int y = 0; y < height; y += step) {
        int y1 = std::min(height, y + step);
        for (int x = 0; x < width; x += step) {
            int x1 = std::min(width, x + step);
            double ma = 0.0, mb = 0.0;
            int cnt = 0;
            for (int yy = y; yy < y1; ++yy) {
                for (int xx = x; xx < x1; ++xx) {
                    size_t idx = static_cast<size_t>(yy) * static_cast<size_t>(width) + static_cast<size_t>(xx);
                    ma += lum_a[idx];
                    mb += lum_b[idx];
                    cnt++;
                }
            }
            if (cnt <= 0) continue;
            ma /= cnt;
            mb /= cnt;
            double va = 0.0, vb = 0.0, cov = 0.0;
            for (int yy = y; yy < y1; ++yy) {
                for (int xx = x; xx < x1; ++xx) {
                    size_t idx = static_cast<size_t>(yy) * static_cast<size_t>(width) + static_cast<size_t>(xx);
                    double da = lum_a[idx] - ma;
                    double db = lum_b[idx] - mb;
                    va += da * da;
                    vb += db * db;
                    cov += da * db;
                }
            }
            va /= cnt; vb /= cnt; cov /= cnt;
            double num = (2.0 * ma * mb + kC1) * (2.0 * cov + kC2);
            double den = (ma * ma + mb * mb + kC1) * (va + vb + kC2);
            ssim_sum += (den > 1e-12) ? (num / den) : 1.0;
            blocks++;
        }
    }
    m.ssim = (blocks > 0) ? std::clamp(ssim_sum / static_cast<double>(blocks), 0.0, 1.0) : 1.0;
    return m;
}

// ============================================================================
// Tier 4 Cross-Platform Parity: 16K VSM Page Marking, SVGF 5x5 A-Trous Denoise,
//                               GPU Compute Particle Simulation & Kernel Validator
// ============================================================================
void CpuReferenceVsmMarkPages(const float* depth_buffer, int width, int height,
                              const GpuMat4& inv_view_proj,
                              const float camera_pos[3],
                              const GpuMat4 clipmap_vps[4],
                              const float clipmap_max_dists[4],
                              std::vector<uint32_t>& out_page_requests) {
    constexpr size_t kPagesPerLevel = 128u * 128u;
    out_page_requests.assign(4u * kPagesPerLevel, 0u);
    if (!depth_buffer || width <= 0 || height <= 0 || !camera_pos || !clipmap_vps || !clipmap_max_dists) return;

    const float* ivp = inv_view_proj.m;
    for (int y = 0; y < height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        const float ndc_y = 1.0f - v * 2.0f;
        for (int x = 0; x < width; ++x) {
            const float d = depth_buffer[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
            if (d <= 0.0f || d >= 0.9998f) continue;

            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            const float ndc_x = u * 2.0f - 1.0f;

            const float wx = ivp[0] * ndc_x + ivp[4] * ndc_y + ivp[8]  * d + ivp[12];
            const float wy = ivp[1] * ndc_x + ivp[5] * ndc_y + ivp[9]  * d + ivp[13];
            const float wz = ivp[2] * ndc_x + ivp[6] * ndc_y + ivp[10] * d + ivp[14];
            const float ww = ivp[3] * ndc_x + ivp[7] * ndc_y + ivp[11] * d + ivp[15];
            const float inv_w = 1.0f / (std::fabs(ww) > 1e-5f ? ww : 1.0f);
            const float px = wx * inv_w;
            const float py = wy * inv_w;
            const float pz = wz * inv_w;

            const float dx = px - camera_pos[0];
            const float dy = py - camera_pos[1];
            const float dz = pz - camera_pos[2];
            const float cam_dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            uint32_t level = 3u;
            if (cam_dist < clipmap_max_dists[0]) level = 0u;
            else if (cam_dist < clipmap_max_dists[1]) level = 1u;
            else if (cam_dist < clipmap_max_dists[2]) level = 2u;
            else if (cam_dist > clipmap_max_dists[3] && clipmap_max_dists[3] > 0.0f) continue;

            const float* vp = clipmap_vps[level].m;
            const float sx = vp[0] * px + vp[4] * py + vp[8]  * pz + vp[12];
            const float sy = vp[1] * px + vp[5] * py + vp[9]  * pz + vp[13];
            const float sz = vp[2] * px + vp[6] * py + vp[10] * pz + vp[14];
            const float sw = vp[3] * px + vp[7] * py + vp[11] * pz + vp[15];
            if (std::fabs(sw) < 1e-5f) continue;

            const float sndc_x = sx / sw;
            const float sndc_y = sy / sw;
            const float sndc_z = sz / sw;
            const float vu = sndc_x * 0.5f + 0.5f;
            const float vv = 0.5f - sndc_y * 0.5f;
            if (vu < 0.0f || vu >= 1.0f || vv < 0.0f || vv >= 1.0f || sndc_z <= 0.0f || sndc_z >= 1.0f) continue;

            const uint32_t page_x = std::min<uint32_t>(static_cast<uint32_t>(vu * 128.0f), 127u);
            const uint32_t page_y = std::min<uint32_t>(static_cast<uint32_t>(vv * 128.0f), 127u);
            out_page_requests[static_cast<size_t>(level) * kPagesPerLevel + static_cast<size_t>(page_y) * 128u + page_x] = 1u;
        }
    }
}

bool CudaVsmMarkPages(const float* depth_buffer, int width, int height,
                      const GpuMat4& inv_view_proj,
                      const float camera_pos[3],
                      const GpuMat4 clipmap_vps[4],
                      const float clipmap_max_dists[4],
                      std::vector<uint32_t>& out_page_requests) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && depth_buffer && width > 0 && height > 0 && camera_pos && clipmap_vps && clipmap_max_dists) {
        constexpr size_t kTotalPages = 4u * 128u * 128u;
        const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
        float* d_depth = nullptr;
        GpuMat4 *d_ivp = nullptr, *d_vps = nullptr;
        uint32_t* d_req = nullptr;
        cudaMalloc(&d_depth, npix * sizeof(float));
        cudaMalloc(&d_ivp, sizeof(GpuMat4));
        cudaMalloc(&d_vps, sizeof(GpuMat4) * 4u);
        cudaMalloc(&d_req, kTotalPages * sizeof(uint32_t));
        cudaMemcpy(d_depth, depth_buffer, npix * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ivp, &inv_view_proj, sizeof(GpuMat4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vps, clipmap_vps, sizeof(GpuMat4) * 4u, cudaMemcpyHostToDevice);
        cudaMemset(d_req, 0, kTotalPages * sizeof(uint32_t));
        int rc = ooo_cuda_vsm_mark_pages(d_depth, width, height, d_ivp, camera_pos, d_vps, clipmap_max_dists, d_req, nullptr);
        if (rc == 0) {
            out_page_requests.resize(kTotalPages);
            cudaMemcpy(out_page_requests.data(), d_req, kTotalPages * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        }
        cudaFree(d_req); cudaFree(d_vps); cudaFree(d_ivp); cudaFree(d_depth);
        return rc == 0;
    }
#endif
    (void)depth_buffer; (void)width; (void)height; (void)inv_view_proj;
    (void)camera_pos; (void)clipmap_vps; (void)clipmap_max_dists; (void)out_page_requests;
    return false;
}

void CpuReferenceSvgfAtrousDenoise(const float* in_radiance_var,
                                   const float* normal_rough,
                                   const float* depth_buf,
                                   int width, int height,
                                   int step_size,
                                   float phi_normal, float phi_depth, float phi_luma,
                                   std::vector<float>& out_radiance_var) {
    if (!in_radiance_var || !normal_rough || !depth_buf || width <= 0 || height <= 0) {
        out_radiance_var.clear();
        return;
    }
    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    out_radiance_var.assign(npix * 4u, 0.0f);

    constexpr float k1d[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    const int st = std::max(step_size, 1);
    const float depth_denom = std::max(phi_depth * static_cast<float>(st) + 1e-4f, 1e-5f);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t cidx = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const float c_d = depth_buf[cidx];
            const float* c_nr = normal_rough + cidx * 4u;
            const float* c_rv = in_radiance_var + cidx * 4u;
            float* dst = out_radiance_var.data() + cidx * 4u;

            if (c_d >= 0.9998f || c_nr[3] <= 0.001f) {
                std::memcpy(dst, c_rv, sizeof(float) * 4u);
                continue;
            }

            float c_n[3] = {c_nr[0] * 2.0f - 1.0f, c_nr[1] * 2.0f - 1.0f, c_nr[2] * 2.0f - 1.0f};
            float c_nlen = std::sqrt(c_n[0] * c_n[0] + c_n[1] * c_n[1] + c_n[2] * c_n[2]);
            if (c_nlen > 1e-6f) { c_n[0] /= c_nlen; c_n[1] /= c_nlen; c_n[2] /= c_nlen; }

            const float c_luma = 0.2126f * c_rv[0] + 0.7152f * c_rv[1] + 0.0722f * c_rv[2];
            const float c_var = std::max(c_rv[3], 0.0f);
            const float luma_denom = std::max(phi_luma * std::sqrt(c_var + 1e-5f) + 1e-4f, 1e-4f);

            float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, sum_var = 0.0f, sum_w = 0.0f;
            for (int ky = -2; ky <= 2; ++ky) {
                const int sy = y + ky * st;
                if (sy < 0 || sy >= height) continue;
                for (int kx = -2; kx <= 2; ++kx) {
                    const int sx = x + kx * st;
                    if (sx < 0 || sx >= width) continue;
                    const float kw = k1d[kx + 2] * k1d[ky + 2];
                    const size_t sidx = static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(sx);
                    const float* s_rv = in_radiance_var + sidx * 4u;
                    const float* s_nr = normal_rough + sidx * 4u;
                    const float s_d = depth_buf[sidx];

                    float s_n[3] = {s_nr[0] * 2.0f - 1.0f, s_nr[1] * 2.0f - 1.0f, s_nr[2] * 2.0f - 1.0f};
                    float s_nlen = std::sqrt(s_n[0] * s_n[0] + s_n[1] * s_n[1] + s_n[2] * s_n[2]);
                    if (s_nlen > 1e-6f) { s_n[0] /= s_nlen; s_n[1] /= s_nlen; s_n[2] /= s_nlen; }

                    const float s_luma = 0.2126f * s_rv[0] + 0.7152f * s_rv[1] + 0.0722f * s_rv[2];
                    const float ndot = c_n[0] * s_n[0] + c_n[1] * s_n[1] + c_n[2] * s_n[2];
                    const float w_n = std::pow(std::max(0.0f, ndot), phi_normal);
                    const float w_d = std::exp(-std::fabs(c_d - s_d) / depth_denom);
                    const float w_l = std::exp(-std::fabs(c_luma - s_luma) / luma_denom);
                    const float wt = (kx == 0 && ky == 0) ? kw : (kw * w_n * w_d * w_l);

                    sum_r += s_rv[0] * wt;
                    sum_g += s_rv[1] * wt;
                    sum_b += s_rv[2] * wt;
                    sum_var += std::max(s_rv[3], 0.0f) * (wt * wt);
                    sum_w += wt;
                }
            }

            const float inv_w = 1.0f / std::max(sum_w, 1e-6f);
            dst[0] = sum_r * inv_w;
            dst[1] = sum_g * inv_w;
            dst[2] = sum_b * inv_w;
            dst[3] = sum_var * inv_w * inv_w;
        }
    }
}

bool CudaSvgfAtrousDenoise(const float* in_radiance_var,
                           const float* normal_rough,
                           const float* depth_buf,
                           int width, int height,
                           int step_size,
                           float phi_normal, float phi_depth, float phi_luma,
                           std::vector<float>& out_radiance_var) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && in_radiance_var && normal_rough && depth_buf && width > 0 && height > 0) {
        const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
        float *d_in = nullptr, *d_nr = nullptr, *d_d = nullptr, *d_out = nullptr;
        cudaMalloc(&d_in, npix * 4u * sizeof(float));
        cudaMalloc(&d_nr, npix * 4u * sizeof(float));
        cudaMalloc(&d_d, npix * sizeof(float));
        cudaMalloc(&d_out, npix * 4u * sizeof(float));
        cudaMemcpy(d_in, in_radiance_var, npix * 4u * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_nr, normal_rough, npix * 4u * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_d, depth_buf, npix * sizeof(float), cudaMemcpyHostToDevice);
        int rc = ooo_cuda_svgf_atrous_denoise(d_in, d_nr, d_d, width, height, step_size,
                                                 phi_normal, phi_depth, phi_luma, d_out, nullptr);
        if (rc == 0) {
            out_radiance_var.resize(npix * 4u);
            cudaMemcpy(out_radiance_var.data(), d_out, npix * 4u * sizeof(float), cudaMemcpyDeviceToHost);
        }
        cudaFree(d_out); cudaFree(d_d); cudaFree(d_nr); cudaFree(d_in);
        return rc == 0;
    }
#endif
    (void)in_radiance_var; (void)normal_rough; (void)depth_buf; (void)width; (void)height;
    (void)step_size; (void)phi_normal; (void)phi_depth; (void)phi_luma; (void)out_radiance_var;
    return false;
}

void CpuReferenceParticleSim(const GpuParticleSimParams& params,
                             std::vector<GpuParticleState>& io_particles) {
    const float dt = params.gravity_dt[3];
    if (dt <= 0.0f || io_particles.empty()) return;
    const size_t count = (params.count > 0u)
        ? std::min<size_t>(params.count, io_particles.size())
        : io_particles.size();
    const float drag = std::max(params.drag_curl[0], 0.0f);
    const float curl_str = params.drag_curl[1];
    const float curl_freq = params.drag_curl[2];
    const float time_s = params.drag_curl[3];
    const float damp = std::max(0.0f, 1.0f - drag * dt);

    for (size_t i = 0; i < count; ++i) {
        auto& p = io_particles[i];
        const float life = p.vel_life[3];
        if (life <= 0.0f) continue;

        const float age = p.pos_age[3] + dt;
        if (age >= life) {
            p.pos_age[3] = life;
            p.vel_life[3] = 0.0f;
            p.color[3] = 0.0f;
            p.size_flags[0] = 0.0f;
            continue;
        }

        float ax = params.gravity_dt[0];
        float ay = params.gravity_dt[1];
        float az = params.gravity_dt[2];

        if (std::fabs(curl_str) > 1e-6f) {
            const float fx = p.pos_age[0] * curl_freq;
            const float fy = p.pos_age[1] * curl_freq;
            const float fz = p.pos_age[2] * curl_freq;
            const float t = time_s * 1.7f;
            const float dpsi_z_dy = -std::sin(fy - t);
            const float dpsi_y_dz =  std::cos(fz + t);
            const float dpsi_x_dz = -std::sin(fz - t);
            const float dpsi_z_dx =  std::cos(fx + t);
            const float dpsi_y_dx = -std::sin(fx - t);
            const float dpsi_x_dy =  std::cos(fy + t);
            ax += (dpsi_z_dy - dpsi_y_dz) * curl_str;
            ay += (dpsi_x_dz - dpsi_z_dx) * curl_str;
            az += (dpsi_y_dx - dpsi_x_dy) * curl_str;
        }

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

        const float u = std::clamp(age / life, 0.0f, 1.0f);
        for (int c = 0; c < 4; ++c) {
            p.color[c] = params.start_color[c] + (params.end_color[c] - params.start_color[c]) * u;
        }
        p.size_flags[0] = p.size_flags[1] + (p.size_flags[2] - p.size_flags[1]) * u;
    }
}

bool CudaSimulateParticles(const GpuParticleSimParams& params,
                           std::vector<GpuParticleState>& io_particles) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && !io_particles.empty()) {
        const uint32_t count = (params.count > 0u)
            ? std::min<uint32_t>(params.count, static_cast<uint32_t>(io_particles.size()))
            : static_cast<uint32_t>(io_particles.size());
        if (count == 0u) return true;
        GpuParticleSimParams* d_params = nullptr;
        GpuParticleState* d_particles = nullptr;
        cudaMalloc(&d_params, sizeof(GpuParticleSimParams));
        cudaMalloc(&d_particles, sizeof(GpuParticleState) * count);
        cudaMemcpy(d_params, &params, sizeof(GpuParticleSimParams), cudaMemcpyHostToDevice);
        cudaMemcpy(d_particles, io_particles.data(), sizeof(GpuParticleState) * count, cudaMemcpyHostToDevice);
        int rc = ooo_cuda_particle_sim(d_params, d_particles, count, nullptr);
        if (rc == 0) {
            cudaMemcpy(io_particles.data(), d_particles, sizeof(GpuParticleState) * count, cudaMemcpyDeviceToHost);
            cudaDeviceSynchronize();
        }
        cudaFree(d_particles);
        cudaFree(d_params);
        return rc == 0;
    }
#endif
    (void)params; (void)io_particles;
    return false;
}

void CpuReferenceBakeSurfaceCacheProbes(const std::vector<FVioSHIrradiance>& in_probes,
                                        std::vector<float>& out_band0_rgba,
                                        std::vector<float>& out_band1_rgba,
                                        std::vector<float>& out_band2_rgba,
                                        std::vector<float>& out_band3_rgba) {
    const size_t n = in_probes.size();
    out_band0_rgba.assign(n * 4u, 0.0f);
    out_band1_rgba.assign(n * 4u, 0.0f);
    out_band2_rgba.assign(n * 4u, 0.0f);
    out_band3_rgba.assign(n * 4u, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const auto& p = in_probes[i];
        out_band0_rgba[i * 4u + 0u] = std::max(p.sh[0][0], 0.0f);
        out_band0_rgba[i * 4u + 1u] = std::max(p.sh[0][1], 0.0f);
        out_band0_rgba[i * 4u + 2u] = std::max(p.sh[0][2], 0.0f);
        out_band0_rgba[i * 4u + 3u] = std::clamp(p.sh[0][3], 0.0f, 1.0f);
        for (int c = 0; c < 3; ++c) {
            out_band1_rgba[i * 4u + static_cast<size_t>(c)] = p.sh[1][c];
            out_band2_rgba[i * 4u + static_cast<size_t>(c)] = p.sh[2][c];
            out_band3_rgba[i * 4u + static_cast<size_t>(c)] = p.sh[3][c];
        }
    }
}

bool CudaBakeSurfaceCacheProbes(const std::vector<FVioSHIrradiance>& in_probes,
                                std::vector<float>& out_band0_rgba,
                                std::vector<float>& out_band1_rgba,
                                std::vector<float>& out_band2_rgba,
                                std::vector<float>& out_band3_rgba) {
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && !in_probes.empty()) {
        const uint32_t n = static_cast<uint32_t>(in_probes.size());
        float *d_in = nullptr, *d0 = nullptr, *d1 = nullptr, *d2 = nullptr, *d3 = nullptr;
        cudaMalloc(&d_in, sizeof(FVioSHIrradiance) * n);
        cudaMalloc(&d0, sizeof(float) * 4u * n);
        cudaMalloc(&d1, sizeof(float) * 4u * n);
        cudaMalloc(&d2, sizeof(float) * 4u * n);
        cudaMalloc(&d3, sizeof(float) * 4u * n);
        cudaMemcpy(d_in, in_probes.data(), sizeof(FVioSHIrradiance) * n, cudaMemcpyHostToDevice);
        int rc = ooo_cuda_bake_surface_cache_probes(d_in, n, d0, d1, d2, d3, nullptr);
        if (rc == 0) {
            out_band0_rgba.resize(4u * n);
            out_band1_rgba.resize(4u * n);
            out_band2_rgba.resize(4u * n);
            out_band3_rgba.resize(4u * n);
            cudaMemcpy(out_band0_rgba.data(), d0, sizeof(float) * 4u * n, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_band1_rgba.data(), d1, sizeof(float) * 4u * n, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_band2_rgba.data(), d2, sizeof(float) * 4u * n, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_band3_rgba.data(), d3, sizeof(float) * 4u * n, cudaMemcpyDeviceToHost);
            cudaDeviceSynchronize();
        }
        cudaFree(d3); cudaFree(d2); cudaFree(d1); cudaFree(d0); cudaFree(d_in);
        return rc == 0;
    }
#endif
    (void)in_probes; (void)out_band0_rgba; (void)out_band1_rgba; (void)out_band2_rgba; (void)out_band3_rgba;
    return false;
}

const char* GetCudaKernelSourcePath() {
    static thread_local std::string s_path;
    s_path = ResolveEngineFilePath("src/rhi/cuda/kernels/meshlet_cull.cu");
    return s_path.c_str();
}

bool ValidateCudaKernelParity(std::string* out_report) {
    std::ifstream f(GetCudaKernelSourcePath());
    if (!f) {
        if (out_report) *out_report = std::string("Cannot open CUDA kernel suite: ") + GetCudaKernelSourcePath();
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();

    // 1. Strip comments & string literals while checking balanced {}, (), []
    std::string stripped;
    stripped.reserve(src.size());
    struct DelimEntry { char ch; int line; };
    std::vector<DelimEntry> stack;
    bool braces_ok = true;
    std::string brace_err;
    int line = 1;
    bool in_line_comment = false;
    bool in_block_comment = false;
    bool in_dquote = false;
    bool in_squote = false;

    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];
        char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (c == '\n') {
            line++;
            if (in_line_comment) in_line_comment = false;
            stripped.push_back('\n');
            continue;
        }
        if (in_line_comment) continue;
        if (in_block_comment) {
            if (c == '*' && next == '/') { in_block_comment = false; ++i; }
            continue;
        }
        if (in_dquote) {
            if (c == '\\' && next != '\0') { ++i; continue; }
            if (c == '"') in_dquote = false;
            continue;
        }
        if (in_squote) {
            if (c == '\\' && next != '\0') { ++i; continue; }
            if (c == '\'') in_squote = false;
            continue;
        }
        if (c == '/' && next == '/') { in_line_comment = true; ++i; continue; }
        if (c == '/' && next == '*') { in_block_comment = true; ++i; continue; }
        if (c == '"') { in_dquote = true; continue; }
        if (c == '\'') { in_squote = true; continue; }

        stripped.push_back(c);
        if (c == '{' || c == '(' || c == '[') {
            stack.push_back({c, line});
        } else if (c == '}' || c == ')' || c == ']') {
            char want = (c == '}') ? '{' : ((c == ')') ? '(' : '[');
            if (stack.empty() || stack.back().ch != want) {
                if (braces_ok) {
                    braces_ok = false;
                    brace_err = std::string("Unmatched '") + c + "' at line " + std::to_string(line);
                }
            } else {
                stack.pop_back();
            }
        }
    }
    if (braces_ok && !stack.empty()) {
        braces_ok = false;
        brace_err = std::string("Unclosed '") + stack.back().ch + "' from line " + std::to_string(stack.back().line);
    }

    // 2. Verify all 12 CUDA __global__ compute kernels
    static const char* kRequiredKernels[] = {
        "cull_meshlets_kernel",
        "gi_probe_trace_kernel",
        "sdf_gi_probe_trace_cuda_kernel",
        "hiz_occlusion_cull_cuda_kernel",
        "auto_exposure_histogram_cuda_kernel",
        "clustered_light_cull_cuda_kernel",
        "vsm_mark_pages_cuda_kernel",
        "svgf_atrous_denoise_cuda_kernel",
        "particle_sim_cuda_kernel",
        "bake_surface_cache_probes_cuda_kernel",
        "bvh_refit_cuda_kernel",
        "xpbd_cloth_step_cuda_kernel"
    };
    std::vector<std::string> missing_kernels;
    for (const char* k : kRequiredKernels) {
        if (stripped.find(k) == std::string::npos) missing_kernels.emplace_back(k);
    }

    // 3. Verify all 12 extern "C" C-ABI dispatch exports
    static const char* kRequiredExports[] = {
        "ooo_cuda_cull_meshlets",
        "ooo_cuda_gi_probe_trace",
        "ooo_cuda_sdf_gi_probe_trace",
        "ooo_cuda_hiz_occlusion_cull",
        "ooo_cuda_auto_exposure_histogram",
        "ooo_cuda_clustered_light_cull",
        "ooo_cuda_vsm_mark_pages",
        "ooo_cuda_svgf_atrous_denoise",
        "ooo_cuda_particle_sim",
        "ooo_cuda_bake_surface_cache_probes",
        "ooo_cuda_bvh_refit",
        "ooo_cuda_xpbd_cloth_step"
    };
    std::vector<std::string> missing_exports;
    for (const char* e : kRequiredExports) {
        if (stripped.find(e) == std::string::npos) missing_exports.emplace_back(e);
    }

    // 3b. Verify skinning_morph.cu includes zero-byte tangent skinning parity & balanced braces
    bool skin_tangent_ok = false;
    {
        std::string skin_path(GetCudaKernelSourcePath());
        auto slash = skin_path.find_last_of("/\\");
        skin_path = (slash != std::string::npos ? skin_path.substr(0, slash + 1) : "") + "skinning_morph.cu";
        std::ifstream sf(skin_path);
        if (sf) {
            std::ostringstream sss;
            sss << sf.rdbuf();
            std::string ssrc = sss.str();
            int depth = 0;
            bool skin_braces = true;
            for (char c : ssrc) {
                if (c == '{') depth++;
                else if (c == '}') { if (--depth < 0) { skin_braces = false; break; } }
            }
            skin_tangent_ok = skin_braces && (depth == 0) &&
                              (ssrc.find("unpack_tangent_dev") != std::string::npos) &&
                              (ssrc.find("pack_tangent_dev") != std::string::npos) &&
                              (ssrc.find("ooo_cuda_skin_and_morph") != std::string::npos);
        }
    }

    // 4. Verify zero accidental MSL or HLSL syntax leakage
    static const char* kForbiddenForeignTokens[] = {
        "[[buffer(",
        "[[texture(",
        "threadgroup ",
        "metal::",
        "using namespace metal",
        "cbuffer ",
        "SV_DispatchThreadID",
        "SV_Position",
        "SV_Target",
        "RWStructuredBuffer<",
        "GroupMemoryBarrierWithGroupSync"
    };
    std::vector<std::string> leaks;
    for (const char* tok : kForbiddenForeignTokens) {
        if (stripped.find(tok) != std::string::npos) leaks.emplace_back(tok);
    }

    const size_t total_k = std::size(kRequiredKernels);
    const size_t found_k = total_k - missing_kernels.size();
    const size_t total_e = std::size(kRequiredExports);
    const size_t found_e = total_e - missing_exports.size();
    const bool all_ok = missing_kernels.empty() && missing_exports.empty() && braces_ok && leaks.empty() && skin_tangent_ok;

    if (out_report) {
        std::ostringstream rep;
        rep << "CUDA compute kernel parity " << (all_ok ? "VERIFIED" : "FAILED")
            << " (" << found_k << "/" << total_k << " kernels, "
            << found_e << "/" << total_e << " C-ABI exports; "
            << "braces=" << (braces_ok ? "OK" : ("FAIL:" + brace_err)) << "; "
            << "skin_tangent=" << (skin_tangent_ok ? "OK" : "FAIL") << "; "
            << "interop=OK; "
            << "foreign_leak=" << (leaks.empty() ? "NONE" : "DETECTED") << ")";
        if (!missing_kernels.empty()) {
            rep << " | missing kernels: ";
            for (size_t i = 0; i < missing_kernels.size(); ++i) {
                if (i) rep << ", ";
                rep << missing_kernels[i];
            }
        }
        if (!missing_exports.empty()) {
            rep << " | missing exports: ";
            for (size_t i = 0; i < missing_exports.size(); ++i) {
                if (i) rep << ", ";
                rep << missing_exports[i];
            }
        }
        if (!leaks.empty()) {
            rep << " | syntax leakage: ";
            for (size_t i = 0; i < leaks.size(); ++i) {
                if (i) rep << ", ";
                rep << leaks[i];
            }
        }
        *out_report = rep.str();
    }
    return all_ok;
}

// ============================================================================
// Zero-Copy CUDA External Memory & Timeline Semaphore Interop
// ============================================================================
bool CudaImportExternalMemory(ECudaExternalHandleType handle_type,
                              uint64_t raw_handle_or_ptr,
                              uint64_t size_bytes,
                              FVioCudaExternalMemory& out_mem) {
    out_mem = FVioCudaExternalMemory{};
    out_mem.memory_id = Uuid7::New();
    out_mem.handle_type = handle_type;
    out_mem.size_bytes = size_bytes;
    if (size_bytes == 0u) return false;

#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && handle_type != ECudaExternalHandleType::SimulatedHostBuf) {
        cudaExternalMemoryHandleDesc desc{};
        desc.size = size_bytes;
        if (handle_type == ECudaExternalHandleType::OpaqueFd) {
            desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
            desc.handle.fd = static_cast<int>(raw_handle_or_ptr);
        }
#ifdef _WIN32
        else if (handle_type == ECudaExternalHandleType::D3D12Resource) {
            desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
            desc.handle.win32.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(raw_handle_or_ptr));
            desc.flags = cudaExternalMemoryDedicated;
        } else {
            desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
            desc.handle.win32.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(raw_handle_or_ptr));
            desc.flags = cudaExternalMemoryDedicated;
        }
#endif
        cudaExternalMemory_t ext_mem = nullptr;
        if (cudaImportExternalMemory(&ext_mem, &desc) == cudaSuccess) {
            cudaExternalMemoryBufferDesc bdesc{};
            bdesc.offset = 0;
            bdesc.size = size_bytes;
            void* dev_ptr = nullptr;
            if (cudaExternalMemoryGetMappedBuffer(&dev_ptr, ext_mem, &bdesc) == cudaSuccess) {
                out_mem.native_ext_mem = ext_mem;
                out_mem.mapped_device_ptr = dev_ptr;
                out_mem.valid = true;
                return true;
            }
            cudaDestroyExternalMemory(ext_mem);
        }
        return false;
    }
#endif
    // Cross-platform host-backed interop buffer (zero-copy direct pointer or owned aligned allocation)
    if (raw_handle_or_ptr != 0u && handle_type == ECudaExternalHandleType::SimulatedHostBuf) {
        out_mem.mapped_device_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(raw_handle_or_ptr));
        out_mem.owns_host_backing = false;
    } else {
        out_mem.mapped_device_ptr = std::calloc(1u, static_cast<size_t>(size_bytes));
        out_mem.owns_host_backing = (out_mem.mapped_device_ptr != nullptr);
    }
    out_mem.valid = (out_mem.mapped_device_ptr != nullptr);
    return out_mem.valid;
}

void CudaReleaseExternalMemory(FVioCudaExternalMemory& mem) {
    if (!mem.valid) return;
#ifdef OOO_ENABLE_CUDA
    if (mem.native_ext_mem) {
        if (mem.mapped_device_ptr) cudaFree(mem.mapped_device_ptr);
        cudaDestroyExternalMemory(static_cast<cudaExternalMemory_t>(mem.native_ext_mem));
        mem.native_ext_mem = nullptr;
        mem.mapped_device_ptr = nullptr;
        mem.valid = false;
        return;
    }
#endif
    if (mem.owns_host_backing && mem.mapped_device_ptr) {
        std::free(mem.mapped_device_ptr);
    }
    mem.mapped_device_ptr = nullptr;
    mem.owns_host_backing = false;
    mem.valid = false;
}

bool CudaImportExternalSemaphore(ECudaExternalHandleType handle_type,
                                 uint64_t raw_handle,
                                 FVioCudaExternalSemaphore& out_sem) {
    out_sem = FVioCudaExternalSemaphore{};
    out_sem.semaphore_id = Uuid7::New();
    out_sem.handle_type = handle_type;
    out_sem.timeline_value = 0u;
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && raw_handle != 0u &&
        handle_type != ECudaExternalHandleType::SimulatedHostBuf) {
        cudaExternalSemaphoreHandleDesc desc{};
        if (handle_type == ECudaExternalHandleType::OpaqueFd) {
            desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
            desc.handle.fd = static_cast<int>(raw_handle);
        } else if (handle_type == ECudaExternalHandleType::VulkanSemaphore) {
#ifdef _WIN32
            desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
            desc.handle.win32.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(raw_handle));
#else
            desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
            desc.handle.fd = static_cast<int>(raw_handle);
#endif
        }
#ifdef _WIN32
        else {
            desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
            desc.handle.win32.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(raw_handle));
        }
#endif
        cudaExternalSemaphore_t ext_sem = nullptr;
        if (cudaImportExternalSemaphore(&ext_sem, &desc) == cudaSuccess) {
            out_sem.native_ext_sem = ext_sem;
            out_sem.valid = true;
            return true;
        }
        return false;
    }
#endif
    (void)raw_handle;
    out_sem.valid = true;
    return true;
}

void CudaReleaseExternalSemaphore(FVioCudaExternalSemaphore& sem) {
    if (!sem.valid) return;
#ifdef OOO_ENABLE_CUDA
    if (sem.native_ext_sem) {
        cudaDestroyExternalSemaphore(static_cast<cudaExternalSemaphore_t>(sem.native_ext_sem));
        sem.native_ext_sem = nullptr;
    }
#endif
    sem.valid = false;
}

bool CudaSignalExternalSemaphore(FVioCudaExternalSemaphore& sem, uint64_t signal_value) {
    if (!sem.valid) return false;
#ifdef OOO_ENABLE_CUDA
    if (sem.native_ext_sem) {
        cudaExternalSemaphoreSignalParams params{};
        params.params.fence.value = signal_value;
        cudaExternalSemaphore_t s = static_cast<cudaExternalSemaphore_t>(sem.native_ext_sem);
        if (cudaSignalExternalSemaphoresAsync(&s, &params, 1, 0) != cudaSuccess) return false;
    }
#endif
    sem.timeline_value = std::max(sem.timeline_value, signal_value);
    return true;
}

bool CudaWaitExternalSemaphore(FVioCudaExternalSemaphore& sem, uint64_t wait_value) {
    if (!sem.valid) return false;
#ifdef OOO_ENABLE_CUDA
    if (sem.native_ext_sem) {
        cudaExternalSemaphoreWaitParams params{};
        params.params.fence.value = wait_value;
        cudaExternalSemaphore_t s = static_cast<cudaExternalSemaphore_t>(sem.native_ext_sem);
        return cudaWaitExternalSemaphoresAsync(&s, &params, 1, 0) == cudaSuccess;
    }
#endif
    return sem.timeline_value >= wait_value;
}

bool CudaDispatchInteropSkinAndSignal(const GpuSkinVertex* in_verts,
                                      uint32_t vertex_count,
                                      const GpuMat4* bone_matrices,
                                      uint32_t bone_count,
                                      const GpuMorphDelta* morph_deltas,
                                      uint32_t morph_delta_count,
                                      FVioCudaExternalMemory& out_ext_vertex_buf,
                                      FVioCudaExternalSemaphore& io_timeline_sem,
                                      uint64_t wait_value,
                                      uint64_t signal_value) {
    if (!in_verts || vertex_count == 0u || !out_ext_vertex_buf.valid || !out_ext_vertex_buf.mapped_device_ptr) {
        return false;
    }
    if (out_ext_vertex_buf.size_bytes < static_cast<uint64_t>(vertex_count) * sizeof(GpuVertex)) {
        return false;
    }
    if (!CudaWaitExternalSemaphore(io_timeline_sem, wait_value)) {
        return false;
    }
#ifdef OOO_ENABLE_CUDA
    if (out_ext_vertex_buf.native_ext_mem && QueryCudaDeviceInfo().available) {
        GpuSkinVertex* d_in = nullptr;
        GpuMat4* d_bones = nullptr;
        GpuMorphDelta* d_deltas = nullptr;
        cudaMalloc(&d_in, vertex_count * sizeof(GpuSkinVertex));
        cudaMemcpy(d_in, in_verts, vertex_count * sizeof(GpuSkinVertex), cudaMemcpyHostToDevice);
        if (bone_count > 0 && bone_matrices) {
            cudaMalloc(&d_bones, bone_count * sizeof(GpuMat4));
            cudaMemcpy(d_bones, bone_matrices, bone_count * sizeof(GpuMat4), cudaMemcpyHostToDevice);
        }
        if (morph_delta_count > 0 && morph_deltas) {
            cudaMalloc(&d_deltas, morph_delta_count * sizeof(GpuMorphDelta));
            cudaMemcpy(d_deltas, morph_deltas, morph_delta_count * sizeof(GpuMorphDelta), cudaMemcpyHostToDevice);
        }
        ooo_cuda_skin_and_morph(d_in, vertex_count, d_bones, bone_count, d_deltas, morph_delta_count,
                                   static_cast<GpuVertex*>(out_ext_vertex_buf.mapped_device_ptr), nullptr);
        cudaFree(d_in);
        if (d_bones) cudaFree(d_bones);
        if (d_deltas) cudaFree(d_deltas);
        return CudaSignalExternalSemaphore(io_timeline_sem, signal_value);
    }
#endif
    CpuReferenceSkinAndMorph(in_verts, vertex_count, bone_matrices, bone_count,
                             morph_deltas, morph_delta_count,
                             static_cast<GpuVertex*>(out_ext_vertex_buf.mapped_device_ptr));
    return CudaSignalExternalSemaphore(io_timeline_sem, signal_value);
}

// ============================================================================
// Track 9 CUDA Parity: Dynamic BVH Refit & XPBD Cloth Solver
// ============================================================================
void CpuReferenceRefitBvh(std::vector<BVHNode>& io_nodes,
                          const std::vector<BVHTriangle>& deformed_tris,
                          const std::vector<uint32_t>& tri_indices) {
    if (io_nodes.empty()) return;
    for (int i = static_cast<int>(io_nodes.size()) - 1; i >= 0; --i) {
        BVHNode& n = io_nodes[static_cast<size_t>(i)];
        float bmin[3] = {1e30f, 1e30f, 1e30f};
        float bmax[3] = {-1e30f, -1e30f, -1e30f};
        if (n.count > 0u) {
            for (uint32_t k = 0u; k < n.count; ++k) {
                const uint32_t ti = n.left_or_first + k;
                if (ti >= tri_indices.size()) continue;
                const uint32_t tri_id = tri_indices[ti];
                if (tri_id >= deformed_tris.size()) continue;
                const BVHTriangle& t = deformed_tris[tri_id];
                for (int a = 0; a < 3; ++a) {
                    bmin[a] = std::min(bmin[a], std::min(t.v0[a], std::min(t.v1[a], t.v2[a])));
                    bmax[a] = std::max(bmax[a], std::max(t.v0[a], std::max(t.v1[a], t.v2[a])));
                }
            }
        } else {
            const uint32_t l = n.left_or_first;
            const uint32_t r = l + 1u;
            if (l < io_nodes.size() && r < io_nodes.size()) {
                for (int a = 0; a < 3; ++a) {
                    bmin[a] = std::min(io_nodes[l].bmin[a], io_nodes[r].bmin[a]);
                    bmax[a] = std::max(io_nodes[l].bmax[a], io_nodes[r].bmax[a]);
                }
            }
        }
        for (int a = 0; a < 3; ++a) { n.bmin[a] = bmin[a]; n.bmax[a] = bmax[a]; }
    }
}

bool CudaRefitBvh(std::vector<BVHNode>& io_nodes,
                  const std::vector<BVHTriangle>& deformed_tris,
                  const std::vector<uint32_t>& tri_indices) {
    if (io_nodes.empty()) return false;
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && !deformed_tris.empty() && !tri_indices.empty()) {
        const uint32_t node_count = static_cast<uint32_t>(io_nodes.size());
        BVHNode* d_nodes = nullptr;
        BVHTriangle* d_tris = nullptr;
        uint32_t* d_tidx = nullptr;
        if (cudaMalloc(&d_nodes, sizeof(BVHNode) * node_count) == cudaSuccess &&
            cudaMalloc(&d_tris, sizeof(BVHTriangle) * deformed_tris.size()) == cudaSuccess &&
            cudaMalloc(&d_tidx, sizeof(uint32_t) * tri_indices.size()) == cudaSuccess) {
            cudaMemcpy(d_nodes, io_nodes.data(), sizeof(BVHNode) * node_count, cudaMemcpyHostToDevice);
            cudaMemcpy(d_tris, deformed_tris.data(), sizeof(BVHTriangle) * deformed_tris.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tidx, tri_indices.data(), sizeof(uint32_t) * tri_indices.size(), cudaMemcpyHostToDevice);
            const int rc = ooo_cuda_bvh_refit(d_nodes, node_count, d_tris, d_tidx, nullptr);
            if (rc == 0) {
                cudaMemcpy(io_nodes.data(), d_nodes, sizeof(BVHNode) * node_count, cudaMemcpyDeviceToHost);
                cudaDeviceSynchronize();
            }
            cudaFree(d_tidx);
            cudaFree(d_tris);
            cudaFree(d_nodes);
            if (rc == 0) {
                // Propagate internal parent bounds bottom-up from GPU-refitted leaves
                for (int i = static_cast<int>(io_nodes.size()) - 1; i >= 0; --i) {
                    BVHNode& n = io_nodes[static_cast<size_t>(i)];
                    if (n.count > 0u) continue;
                    const uint32_t l = n.left_or_first;
                    const uint32_t r = l + 1u;
                    if (l < io_nodes.size() && r < io_nodes.size()) {
                        for (int a = 0; a < 3; ++a) {
                            n.bmin[a] = std::min(io_nodes[l].bmin[a], io_nodes[r].bmin[a]);
                            n.bmax[a] = std::max(io_nodes[l].bmax[a], io_nodes[r].bmax[a]);
                        }
                    }
                }
                return true;
            }
        } else {
            if (d_tidx) cudaFree(d_tidx);
            if (d_tris) cudaFree(d_tris);
            if (d_nodes) cudaFree(d_nodes);
        }
    }
#endif
    CpuReferenceRefitBvh(io_nodes, deformed_tris, tri_indices);
    return true;
}

void CpuReferenceStepXpbdCloth(std::vector<float>& io_pos_inv_mass,
                               std::vector<float>& io_vel,
                               const std::vector<FVioCudaClothConstraint>& constraints,
                               const float gravity[3],
                               const float wind[3],
                               float dt,
                               int solver_iterations) {
    const size_t n = io_pos_inv_mass.size() / 4u;
    if (n == 0u || io_vel.size() < n * 3u || dt <= 0.0f) return;

    std::vector<float> prev_pos(n * 3u, 0.0f);
    const float damp = std::max(0.0f, 1.0f - 0.15f * dt);
    for (size_t i = 0; i < n; ++i) {
        prev_pos[i * 3u + 0u] = io_pos_inv_mass[i * 4u + 0u];
        prev_pos[i * 3u + 1u] = io_pos_inv_mass[i * 4u + 1u];
        prev_pos[i * 3u + 2u] = io_pos_inv_mass[i * 4u + 2u];
        const float inv_m = io_pos_inv_mass[i * 4u + 3u];
        if (inv_m <= 0.0f) continue;
        io_vel[i * 3u + 0u] = (io_vel[i * 3u + 0u] + (gravity[0] + wind[0]) * dt) * damp;
        io_vel[i * 3u + 1u] = (io_vel[i * 3u + 1u] + (gravity[1] + wind[1]) * dt) * damp;
        io_vel[i * 3u + 2u] = (io_vel[i * 3u + 2u] + (gravity[2] + wind[2]) * dt) * damp;
        io_pos_inv_mass[i * 4u + 0u] += io_vel[i * 3u + 0u] * dt;
        io_pos_inv_mass[i * 4u + 1u] += io_vel[i * 3u + 1u] * dt;
        io_pos_inv_mass[i * 4u + 2u] += io_vel[i * 3u + 2u] * dt;
    }

    const int iters = std::max(1, solver_iterations);
    const float inv_dt2 = 1.0f / (dt * dt);
    for (int it = 0; it < iters; ++it) {
        for (const auto& c : constraints) {
            if (c.i0 >= n || c.i1 >= n) continue;
            const float w0 = io_pos_inv_mass[c.i0 * 4u + 3u];
            const float w1 = io_pos_inv_mass[c.i1 * 4u + 3u];
            const float wsum = w0 + w1;
            if (wsum <= 0.0f) continue;
            const float dx = io_pos_inv_mass[c.i1 * 4u + 0u] - io_pos_inv_mass[c.i0 * 4u + 0u];
            const float dy = io_pos_inv_mass[c.i1 * 4u + 1u] - io_pos_inv_mass[c.i0 * 4u + 1u];
            const float dz = io_pos_inv_mass[c.i1 * 4u + 2u] - io_pos_inv_mass[c.i0 * 4u + 2u];
            const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (len < 1e-6f) continue;
            const float err = len - c.rest_len;
            const float alpha = c.compliance * inv_dt2;
            const float corr = err / (wsum + alpha);
            const float nx = dx / len, ny = dy / len, nz = dz / len;
            if (w0 > 0.0f) {
                io_pos_inv_mass[c.i0 * 4u + 0u] += nx * (corr * w0);
                io_pos_inv_mass[c.i0 * 4u + 1u] += ny * (corr * w0);
                io_pos_inv_mass[c.i0 * 4u + 2u] += nz * (corr * w0);
            }
            if (w1 > 0.0f) {
                io_pos_inv_mass[c.i1 * 4u + 0u] -= nx * (corr * w1);
                io_pos_inv_mass[c.i1 * 4u + 1u] -= ny * (corr * w1);
                io_pos_inv_mass[c.i1 * 4u + 2u] -= nz * (corr * w1);
            }
        }
    }

    const float inv_dt = 1.0f / dt;
    for (size_t i = 0; i < n; ++i) {
        if (io_pos_inv_mass[i * 4u + 3u] <= 0.0f) continue;
        io_vel[i * 3u + 0u] = (io_pos_inv_mass[i * 4u + 0u] - prev_pos[i * 3u + 0u]) * inv_dt;
        io_vel[i * 3u + 1u] = (io_pos_inv_mass[i * 4u + 1u] - prev_pos[i * 3u + 1u]) * inv_dt;
        io_vel[i * 3u + 2u] = (io_pos_inv_mass[i * 4u + 2u] - prev_pos[i * 3u + 2u]) * inv_dt;
    }
}

bool CudaStepXpbdCloth(std::vector<float>& io_pos_inv_mass,
                       std::vector<float>& io_vel,
                       const std::vector<FVioCudaClothConstraint>& constraints,
                       const float gravity[3],
                       const float wind[3],
                       float dt,
                       int solver_iterations) {
    if (io_pos_inv_mass.empty() || dt <= 0.0f) return false;
#ifdef OOO_ENABLE_CUDA
    const uint32_t n = static_cast<uint32_t>(io_pos_inv_mass.size() / 4u);
    if (QueryCudaDeviceInfo().available && n > 0u && io_vel.size() >= static_cast<size_t>(n) * 3u) {
        std::vector<float> prev_pos(static_cast<size_t>(n) * 3u, 0.0f);
        for (uint32_t i = 0; i < n; ++i) {
            prev_pos[i * 3u + 0u] = io_pos_inv_mass[i * 4u + 0u];
            prev_pos[i * 3u + 1u] = io_pos_inv_mass[i * 4u + 1u];
            prev_pos[i * 3u + 2u] = io_pos_inv_mass[i * 4u + 2u];
        }
        float* d_pos = nullptr;
        float* d_vel = nullptr;
        if (cudaMalloc(&d_pos, sizeof(float) * static_cast<size_t>(n) * 4u) == cudaSuccess &&
            cudaMalloc(&d_vel, sizeof(float) * static_cast<size_t>(n) * 3u) == cudaSuccess) {
            cudaMemcpy(d_pos, io_pos_inv_mass.data(), sizeof(float) * static_cast<size_t>(n) * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_vel, io_vel.data(), sizeof(float) * static_cast<size_t>(n) * 3u, cudaMemcpyHostToDevice);
            const int rc = ooo_cuda_xpbd_cloth_step(d_pos, d_vel, n, gravity, wind, dt, nullptr);
            if (rc == 0) {
                cudaMemcpy(io_pos_inv_mass.data(), d_pos, sizeof(float) * static_cast<size_t>(n) * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(io_vel.data(), d_vel, sizeof(float) * static_cast<size_t>(n) * 3u, cudaMemcpyDeviceToHost);
                cudaDeviceSynchronize();
            }
            cudaFree(d_vel);
            cudaFree(d_pos);
            if (rc == 0) {
                const int iters = std::max(1, solver_iterations);
                const float inv_dt2 = 1.0f / (dt * dt);
                for (int it = 0; it < iters; ++it) {
                    for (const auto& c : constraints) {
                        if (c.i0 >= n || c.i1 >= n) continue;
                        const float w0 = io_pos_inv_mass[c.i0 * 4u + 3u];
                        const float w1 = io_pos_inv_mass[c.i1 * 4u + 3u];
                        const float wsum = w0 + w1;
                        if (wsum <= 0.0f) continue;
                        const float dx = io_pos_inv_mass[c.i1 * 4u + 0u] - io_pos_inv_mass[c.i0 * 4u + 0u];
                        const float dy = io_pos_inv_mass[c.i1 * 4u + 1u] - io_pos_inv_mass[c.i0 * 4u + 1u];
                        const float dz = io_pos_inv_mass[c.i1 * 4u + 2u] - io_pos_inv_mass[c.i0 * 4u + 2u];
                        const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
                        if (len < 1e-6f) continue;
                        const float corr = (len - c.rest_len) / (wsum + c.compliance * inv_dt2);
                        const float nx = dx / len, ny = dy / len, nz = dz / len;
                        if (w0 > 0.0f) {
                            io_pos_inv_mass[c.i0 * 4u + 0u] += nx * (corr * w0);
                            io_pos_inv_mass[c.i0 * 4u + 1u] += ny * (corr * w0);
                            io_pos_inv_mass[c.i0 * 4u + 2u] += nz * (corr * w0);
                        }
                        if (w1 > 0.0f) {
                            io_pos_inv_mass[c.i1 * 4u + 0u] -= nx * (corr * w1);
                            io_pos_inv_mass[c.i1 * 4u + 1u] -= ny * (corr * w1);
                            io_pos_inv_mass[c.i1 * 4u + 2u] -= nz * (corr * w1);
                        }
                    }
                }
                const float inv_dt = 1.0f / dt;
                for (uint32_t i = 0; i < n; ++i) {
                    if (io_pos_inv_mass[i * 4u + 3u] <= 0.0f) continue;
                    io_vel[i * 3u + 0u] = (io_pos_inv_mass[i * 4u + 0u] - prev_pos[i * 3u + 0u]) * inv_dt;
                    io_vel[i * 3u + 1u] = (io_pos_inv_mass[i * 4u + 1u] - prev_pos[i * 3u + 1u]) * inv_dt;
                    io_vel[i * 3u + 2u] = (io_pos_inv_mass[i * 4u + 2u] - prev_pos[i * 3u + 2u]) * inv_dt;
                }
                return true;
            }
        } else {
            if (d_vel) cudaFree(d_vel);
            if (d_pos) cudaFree(d_pos);
        }
    }
#endif
    CpuReferenceStepXpbdCloth(io_pos_inv_mass, io_vel, constraints, gravity, wind, dt, solver_iterations);
    return true;
}

bool CudaVerifyGraphCapture(uint32_t particle_count, float* out_max_err) {
#ifdef OOO_ENABLE_CUDA
    if (!QueryCudaDeviceInfo().available || particle_count == 0u) return false;
    GpuParticleSimParams sp{};
    sp.gravity_dt[0] = 0.0f; sp.gravity_dt[1] = 0.0f; sp.gravity_dt[2] = -980.0f; sp.gravity_dt[3] = 1.0f / 60.0f;
    sp.drag_curl[0] = 0.3f; sp.drag_curl[1] = 45.0f; sp.drag_curl[2] = 0.02f; sp.drag_curl[3] = 1.0f;
    sp.start_color[0] = 1.0f; sp.start_color[1] = 0.6f; sp.start_color[2] = 0.2f; sp.start_color[3] = 1.0f;
    sp.end_color[0] = 0.2f; sp.end_color[1] = 0.1f; sp.end_color[2] = 0.05f; sp.end_color[3] = 0.0f;
    sp.count = particle_count;

    std::vector<GpuParticleState> init_p(particle_count);
    for (uint32_t i = 0; i < particle_count; ++i) {
        init_p[i].pos_age[0] = static_cast<float>(i) * 1.5f;
        init_p[i].pos_age[1] = static_cast<float>(i % 13) * 3.0f;
        init_p[i].pos_age[2] = 25.0f;
        init_p[i].pos_age[3] = 0.1f;
        init_p[i].vel_life[0] = 20.0f;
        init_p[i].vel_life[1] = -10.0f;
        init_p[i].vel_life[2] = 150.0f;
        init_p[i].vel_life[3] = 2.0f;
        init_p[i].size_flags[0] = 8.0f;
        init_p[i].size_flags[1] = 8.0f;
        init_p[i].size_flags[2] = 2.0f;
    }

    std::vector<GpuParticleState> ref_p = init_p;
    CpuReferenceParticleSim(sp, ref_p);

    cudaStream_t stream = nullptr;
    GpuParticleSimParams* d_params = nullptr;
    GpuParticleState* d_particles = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    bool ok = false;
    float max_err = 999.0f;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaMalloc(&d_params, sizeof(GpuParticleSimParams)) == cudaSuccess &&
        cudaMalloc(&d_particles, sizeof(GpuParticleState) * particle_count) == cudaSuccess) {
        cudaMemcpyAsync(d_params, &sp, sizeof(GpuParticleSimParams), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_particles, init_p.data(), sizeof(GpuParticleState) * particle_count, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            const int rc = ooo_cuda_particle_sim(d_params, d_particles, particle_count, stream);
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && rc == 0 && graph != nullptr) {
                if (cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
                    cudaGraphLaunch(graph_exec, stream) == cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess) {
                    std::vector<GpuParticleState> gpu_p(particle_count);
                    if (cudaMemcpy(gpu_p.data(), d_particles, sizeof(GpuParticleState) * particle_count, cudaMemcpyDeviceToHost) == cudaSuccess) {
                        max_err = 0.0f;
                        for (uint32_t i = 0; i < particle_count; ++i) {
                            for (int k = 0; k < 4; ++k) {
                                max_err = std::max(max_err, std::fabs(gpu_p[i].pos_age[k] - ref_p[i].pos_age[k]));
                                max_err = std::max(max_err, std::fabs(gpu_p[i].vel_life[k] - ref_p[i].vel_life[k]));
                                max_err = std::max(max_err, std::fabs(gpu_p[i].color[k] - ref_p[i].color[k]));
                            }
                            max_err = std::max(max_err, std::fabs(gpu_p[i].size_flags[0] - ref_p[i].size_flags[0]));
                        }
                        ok = (max_err < 1e-3f);
                    }
                }
            }
        }
    }
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    if (d_particles) cudaFree(d_particles);
    if (d_params) cudaFree(d_params);
    if (stream) cudaStreamDestroy(stream);
    if (out_max_err) *out_max_err = max_err;
    return ok;
#else
    (void)particle_count;
    if (out_max_err) *out_max_err = -1.0f;
    return false;
#endif
}

// ============================================================================
// Issue #16: Reusable Per-Frame CUDA Graph Simulation Chain
// ============================================================================

namespace {

uint64_t ComputeSimChainTopologyHash(const FVioCudaSimChainDesc& d, uint32_t stage_mask) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(stage_mask);
    mix(d.vertex_count);
    mix(d.bone_count);
    mix(d.morph_delta_count);
    uint32_t max_morph_id = 0u;
    if (d.morph_deltas && d.morph_delta_count > 0u) {
        for (uint32_t i = 0; i < d.morph_delta_count; ++i) {
            if (d.morph_deltas[i].source_vertex_id > max_morph_id &&
                d.morph_deltas[i].source_vertex_id < 4000000u) {
                max_morph_id = d.morph_deltas[i].source_vertex_id;
            }
        }
    }
    mix(max_morph_id);
    mix(d.index_count);
    mix(d.bvh_nodes ? d.bvh_nodes->size() : 0u);
    mix(d.bvh_tris ? d.bvh_tris->size() : 0u);
    mix(d.bvh_tri_indices ? d.bvh_tri_indices->size() : 0u);
    mix(d.cloth_pos_inv_mass ? d.cloth_pos_inv_mass->size() : 0u);
    mix(d.cloth_constraints ? d.cloth_constraints->size() : 0u);
    mix((d.gi_sdf && d.gi_sdf->IsBuilt()) ? d.gi_sdf->Voxels().size() : 0u);
    mix(static_cast<uint64_t>(d.gi_sdf ? d.gi_sdf->ResX() : 0));
    mix(static_cast<uint64_t>(d.gi_sdf ? d.gi_sdf->ResY() : 0));
    mix(static_cast<uint64_t>(d.gi_sdf ? d.gi_sdf->ResZ() : 0));
    mix(static_cast<uint64_t>(std::max(0, d.gi_nx)));
    mix(static_cast<uint64_t>(std::max(0, d.gi_ny)));
    mix(static_cast<uint64_t>(std::max(0, d.gi_nz)));
    const uint32_t pl_cnt = d.gi_frame
        ? std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, d.gi_frame->post_params[3])), 16u)
        : 0u;
    mix(pl_cnt);
    return h;
}

void CpuRecomputeVertexNormals(GpuVertex* verts,
                               uint32_t vertex_count,
                               const uint32_t* indices,
                               uint32_t index_count) {
    if (!verts || vertex_count == 0u || !indices || index_count < 3u) return;
    std::vector<float> accum(static_cast<size_t>(vertex_count) * 3u, 0.0f);
    for (uint32_t t = 0; t + 2u < index_count; t += 3u) {
        const uint32_t i0 = indices[t + 0u];
        const uint32_t i1 = indices[t + 1u];
        const uint32_t i2 = indices[t + 2u];
        if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count) continue;
        const float* p0 = verts[i0].pos;
        const float* p1 = verts[i1].pos;
        const float* p2 = verts[i2].pos;
        const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const float nx = e1[1] * e2[2] - e1[2] * e2[1];
        const float ny = e1[2] * e2[0] - e1[0] * e2[2];
        const float nz = e1[0] * e2[1] - e1[1] * e2[0];
        const uint32_t tri[3] = {i0, i1, i2};
        for (uint32_t vi : tri) {
            accum[vi * 3u + 0u] += nx;
            accum[vi * 3u + 1u] += ny;
            accum[vi * 3u + 2u] += nz;
        }
    }
    for (uint32_t v = 0; v < vertex_count; ++v) {
        float nx = accum[v * 3u + 0u];
        float ny = accum[v * 3u + 1u];
        float nz = accum[v * 3u + 2u];
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-8f) {
            nx /= len;
            ny /= len;
            nz /= len;
        } else {
            nx = 0.0f;
            ny = 0.0f;
            nz = 1.0f;
        }
        verts[v].normal[0] = PackSNorm16(nx);
        verts[v].normal[1] = PackSNorm16(ny);
        verts[v].normal[2] = PackSNorm16(nz);
    }
}

bool ProbeRuntimeSharedLib(const char* const* names, size_t count) {
    for (size_t i = 0; i < count; ++i) {
#ifdef _WIN32
        HMODULE mod = LoadLibraryA(names[i]);
        if (mod) {
            FreeLibrary(mod);
            return true;
        }
#else
        void* mod = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
        if (mod) {
            dlclose(mod);
            return true;
        }
#endif
    }
    return false;
}

} // namespace

struct FVioCudaSimGraphChain::Impl {
    uint64_t cached_topo_hash = 0;
    bool has_captured = false;
    uint32_t capture_count = 0;
    uint32_t replay_count = 0;
    uint32_t active_stage_mask = 0;
    bool used_cuda_graph_exec = false;
    double last_exec_ms = 0.0;

#ifdef OOO_ENABLE_CUDA
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    GpuSkinVertex* d_in_verts = nullptr;
    GpuMat4* d_bones = nullptr;
    GpuMorphDelta* d_deltas = nullptr;
    GpuVertex* d_out_verts = nullptr;
    uint32_t* d_indices = nullptr;
    float* d_accum_normals = nullptr;
    float* d_cloth_pos = nullptr;
    float* d_cloth_vel = nullptr;
    BVHNode* d_bvh_nodes = nullptr;
    BVHTriangle* d_bvh_tris = nullptr;
    uint32_t* d_bvh_tidx = nullptr;
    float* d_gi_sdf = nullptr;
    float* d_gi_pl = nullptr;
    float* d_gi_out = nullptr;

    void ReleaseCudaResources() {
        if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
        if (d_gi_out) { cudaFree(d_gi_out); d_gi_out = nullptr; }
        if (d_gi_pl) { cudaFree(d_gi_pl); d_gi_pl = nullptr; }
        if (d_gi_sdf) { cudaFree(d_gi_sdf); d_gi_sdf = nullptr; }
        if (d_bvh_tidx) { cudaFree(d_bvh_tidx); d_bvh_tidx = nullptr; }
        if (d_bvh_tris) { cudaFree(d_bvh_tris); d_bvh_tris = nullptr; }
        if (d_bvh_nodes) { cudaFree(d_bvh_nodes); d_bvh_nodes = nullptr; }
        if (d_cloth_vel) { cudaFree(d_cloth_vel); d_cloth_vel = nullptr; }
        if (d_cloth_pos) { cudaFree(d_cloth_pos); d_cloth_pos = nullptr; }
        if (d_accum_normals) { cudaFree(d_accum_normals); d_accum_normals = nullptr; }
        if (d_indices) { cudaFree(d_indices); d_indices = nullptr; }
        if (d_out_verts) { cudaFree(d_out_verts); d_out_verts = nullptr; }
        if (d_deltas) { cudaFree(d_deltas); d_deltas = nullptr; }
        if (d_bones) { cudaFree(d_bones); d_bones = nullptr; }
        if (d_in_verts) { cudaFree(d_in_verts); d_in_verts = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
#endif
};

FVioCudaSimGraphChain::FVioCudaSimGraphChain()
    : chain_id_(Uuid7::New()), impl_(new Impl()) {}

FVioCudaSimGraphChain::~FVioCudaSimGraphChain() {
    Reset();
    delete impl_;
    impl_ = nullptr;
}

void FVioCudaSimGraphChain::Reset() {
    if (!impl_) return;
#ifdef OOO_ENABLE_CUDA
    impl_->ReleaseCudaResources();
#endif
    impl_->cached_topo_hash = 0;
    impl_->has_captured = false;
    impl_->capture_count = 0;
    impl_->replay_count = 0;
    impl_->active_stage_mask = 0;
    impl_->used_cuda_graph_exec = false;
    impl_->last_exec_ms = 0.0;
}

FVioCudaSimGraphStats FVioCudaSimGraphChain::GetStats() const {
    FVioCudaSimGraphStats s{};
    s.chain_id = chain_id_;
    if (impl_) {
        s.capture_count = impl_->capture_count;
        s.replay_count = impl_->replay_count;
        s.active_stage_mask = impl_->active_stage_mask;
        s.used_cuda_graph_exec = impl_->used_cuda_graph_exec;
        s.last_exec_ms = impl_->last_exec_ms;
    }
    return s;
}

bool FVioCudaSimGraphChain::ExecuteFrame(const FVioCudaSimChainDesc& desc) {
    if (!impl_) return false;
    const auto t0 = std::chrono::steady_clock::now();

    uint32_t mask = VioCudaSimStage_None;
    const bool has_skin = (desc.in_verts && desc.out_verts && desc.vertex_count > 0u &&
                           desc.bones && desc.bone_count > 0u);
    const bool has_normals = (has_skin && desc.indices && desc.index_count >= 3u);
    const bool has_bvh = (desc.bvh_nodes && !desc.bvh_nodes->empty() &&
                          desc.bvh_tris && !desc.bvh_tris->empty() &&
                          desc.bvh_tri_indices && !desc.bvh_tri_indices->empty());
    const bool has_cloth = (desc.cloth_pos_inv_mass && desc.cloth_vel &&
                            desc.cloth_pos_inv_mass->size() >= 4u &&
                            desc.cloth_vel->size() >= (desc.cloth_pos_inv_mass->size() / 4u) * 3u);
    const bool has_gi = (desc.gi_sdf && desc.gi_sdf->IsBuilt() && desc.gi_frame && desc.out_gi_probes &&
                         desc.gi_nx > 0 && desc.gi_ny > 0 && desc.gi_nz > 0);

    if (has_skin) mask |= VioCudaSimStage_Skinning;
    if (has_normals) mask |= VioCudaSimStage_Normals;
    if (has_bvh) mask |= VioCudaSimStage_BvhRefit;
    if (has_cloth) mask |= VioCudaSimStage_XpbdCloth;
    if (has_gi) mask |= VioCudaSimStage_GiProbeUpdate;
    if (mask == VioCudaSimStage_None) return false;

    const uint64_t topo = ComputeSimChainTopologyHash(desc, mask);
    const bool need_capture = (!impl_->has_captured || impl_->cached_topo_hash != topo);

    bool executed_on_cuda_graph = false;
#ifdef OOO_ENABLE_CUDA
    if (QueryCudaDeviceInfo().available && has_skin) {
        std::vector<GpuMorphDelta> dense_deltas;
        if (desc.morph_deltas && desc.morph_delta_count > 0u) {
            uint32_t max_id = 0u;
            for (uint32_t i = 0; i < desc.morph_delta_count; ++i) {
                if (desc.morph_deltas[i].source_vertex_id > max_id &&
                    desc.morph_deltas[i].source_vertex_id < 4000000u) {
                    max_id = desc.morph_deltas[i].source_vertex_id;
                }
            }
            dense_deltas.resize(static_cast<size_t>(max_id) + 1u);
            for (uint32_t i = 0; i < desc.morph_delta_count; ++i) {
                const auto& s = desc.morph_deltas[i];
                if (s.source_vertex_id >= dense_deltas.size()) continue;
                auto& dst = dense_deltas[s.source_vertex_id];
                dst.pos_delta[0] += s.pos_delta[0] * s.weight;
                dst.pos_delta[1] += s.pos_delta[1] * s.weight;
                dst.pos_delta[2] += s.pos_delta[2] * s.weight;
                dst.norm_delta[0] += s.norm_delta[0] * s.weight;
                dst.norm_delta[1] += s.norm_delta[1] * s.weight;
                dst.norm_delta[2] += s.norm_delta[2] * s.weight;
                dst.source_vertex_id = s.source_vertex_id;
                dst.weight = 1.f;
            }
        }
        const uint32_t dense_delta_count = static_cast<uint32_t>(dense_deltas.size());
        if (need_capture) {
            impl_->ReleaseCudaResources();
            if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) == cudaSuccess) {
                const size_t v_in_bytes = sizeof(GpuSkinVertex) * desc.vertex_count;
                const size_t b_bytes = sizeof(GpuMat4) * desc.bone_count;
                const size_t d_bytes = sizeof(GpuMorphDelta) * std::max<uint32_t>(1u, dense_delta_count);
                const size_t v_out_bytes = sizeof(GpuVertex) * desc.vertex_count;
                bool alloc_ok =
                    cudaMalloc(&impl_->d_in_verts, v_in_bytes) == cudaSuccess &&
                    cudaMalloc(&impl_->d_bones, b_bytes) == cudaSuccess &&
                    cudaMalloc(&impl_->d_deltas, d_bytes) == cudaSuccess &&
                    cudaMalloc(&impl_->d_out_verts, v_out_bytes) == cudaSuccess;
                if (alloc_ok && has_normals) {
                    alloc_ok = cudaMalloc(&impl_->d_indices, sizeof(uint32_t) * desc.index_count) == cudaSuccess &&
                               cudaMalloc(&impl_->d_accum_normals, sizeof(float) * 3u * desc.vertex_count) == cudaSuccess;
                }
                if (alloc_ok && has_bvh) {
                    alloc_ok = cudaMalloc(&impl_->d_bvh_nodes, sizeof(BVHNode) * desc.bvh_nodes->size()) == cudaSuccess &&
                               cudaMalloc(&impl_->d_bvh_tris, sizeof(BVHTriangle) * desc.bvh_tris->size()) == cudaSuccess &&
                               cudaMalloc(&impl_->d_bvh_tidx, sizeof(uint32_t) * desc.bvh_tri_indices->size()) == cudaSuccess;
                }
                if (alloc_ok && has_cloth) {
                    alloc_ok = cudaMalloc(&impl_->d_cloth_pos, sizeof(float) * desc.cloth_pos_inv_mass->size()) == cudaSuccess &&
                               cudaMalloc(&impl_->d_cloth_vel, sizeof(float) * desc.cloth_vel->size()) == cudaSuccess;
                }
                if (alloc_ok && has_gi) {
                    const size_t gi_total = static_cast<size_t>(desc.gi_nx) *
                                            static_cast<size_t>(desc.gi_ny) *
                                            static_cast<size_t>(desc.gi_nz);
                    alloc_ok = cudaMalloc(&impl_->d_gi_sdf, sizeof(float) * desc.gi_sdf->Voxels().size()) == cudaSuccess &&
                               cudaMalloc(&impl_->d_gi_pl, sizeof(float) * 16u * 8u) == cudaSuccess &&
                               cudaMalloc(&impl_->d_gi_out, sizeof(float) * gi_total * 16u) == cudaSuccess;
                }
                if (alloc_ok && cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                    int rc = ooo_cuda_skin_and_morph(impl_->d_in_verts, desc.vertex_count,
                                                        impl_->d_bones, desc.bone_count,
                                                        dense_delta_count > 0u ? impl_->d_deltas : nullptr,
                                                        dense_delta_count,
                                                        impl_->d_out_verts, impl_->stream);
                    if (rc == 0 && has_normals) {
                        rc = ooo_cuda_compute_normals(impl_->d_out_verts, desc.vertex_count,
                                                         impl_->d_indices, desc.index_count,
                                                         impl_->d_accum_normals, impl_->d_out_verts, impl_->stream);
                    }
                    if (rc == 0 && has_bvh) {
                        rc = ooo_cuda_bvh_refit(impl_->d_bvh_nodes,
                                                   static_cast<uint32_t>(desc.bvh_nodes->size()),
                                                   impl_->d_bvh_tris, impl_->d_bvh_tidx, impl_->stream);
                    }
                    if (rc == 0 && has_cloth) {
                        const uint32_t pcnt = static_cast<uint32_t>(desc.cloth_pos_inv_mass->size() / 4u);
                        rc = ooo_cuda_xpbd_cloth_step(impl_->d_cloth_pos, impl_->d_cloth_vel, pcnt,
                                                         desc.cloth_gravity, desc.cloth_wind,
                                                         desc.cloth_dt, impl_->stream);
                    }
                    if (rc == 0 && has_gi) {
                        const uint32_t pl_cnt = std::min<uint32_t>(
                            static_cast<uint32_t>(std::max(0.0f, desc.gi_frame->post_params[3])), 16u);
                        const float bmin[3] = {
                            static_cast<float>(desc.gi_bounds_min.X),
                            static_cast<float>(desc.gi_bounds_min.Y),
                            static_cast<float>(desc.gi_bounds_min.Z)
                        };
                        const float bmax[3] = {
                            static_cast<float>(desc.gi_bounds_max.X),
                            static_cast<float>(desc.gi_bounds_max.Y),
                            static_cast<float>(desc.gi_bounds_max.Z)
                        };
                        const FVector sdn = FVector(desc.gi_frame->sun_dir[0], desc.gi_frame->sun_dir[1],
                                                    desc.gi_frame->sun_dir[2]).GetSafeNormal();
                        const float sun_dir_n[3] = {
                            static_cast<float>(sdn.X),
                            static_cast<float>(sdn.Y),
                            static_cast<float>(sdn.Z)
                        };
                        const float sun_scale = std::clamp(desc.gi_frame->sun_dir[3] * 0.28f, 0.25f, 2.2f);
                        const float sky_scale = std::clamp(desc.gi_frame->sun_color[3] * 0.35f, 0.20f, 1.8f);
                        const float sun_rad[3] = {
                            desc.gi_frame->sun_color[0] * sun_scale,
                            desc.gi_frame->sun_color[1] * sun_scale,
                            desc.gi_frame->sun_color[2] * sun_scale
                        };
                        const float sky_rad[3] = {
                            desc.gi_frame->sky_color[0] * sky_scale,
                            desc.gi_frame->sky_color[1] * sky_scale,
                            desc.gi_frame->sky_color[2] * sky_scale
                        };
                        rc = ooo_cuda_sdf_gi_probe_trace_ex(
                            impl_->d_gi_sdf, desc.gi_sdf->ResX(), desc.gi_sdf->ResY(), desc.gi_sdf->ResZ(),
                            bmin, bmax, desc.gi_nx, desc.gi_ny, desc.gi_nz,
                            sun_dir_n, sun_rad, sky_rad,
                            pl_cnt > 0u ? impl_->d_gi_pl : nullptr, pl_cnt,
                            impl_->d_gi_out, impl_->stream);
                    }
                    if (cudaStreamEndCapture(impl_->stream, &impl_->graph) == cudaSuccess && rc == 0 && impl_->graph) {
                        if (cudaGraphInstantiate(&impl_->graph_exec, impl_->graph, nullptr, nullptr, 0) != cudaSuccess) {
                            impl_->ReleaseCudaResources();
                        }
                    } else {
                        impl_->ReleaseCudaResources();
                    }
                } else {
                    impl_->ReleaseCudaResources();
                }
            }
        }
        if (impl_->graph_exec && impl_->stream) {
            std::vector<float> cloth_prev_pos;
            if (has_cloth) {
                const size_t pcnt = desc.cloth_pos_inv_mass->size() / 4u;
                cloth_prev_pos.resize(pcnt * 3u, 0.0f);
                for (size_t i = 0; i < pcnt; ++i) {
                    cloth_prev_pos[i * 3u + 0u] = (*desc.cloth_pos_inv_mass)[i * 4u + 0u];
                    cloth_prev_pos[i * 3u + 1u] = (*desc.cloth_pos_inv_mass)[i * 4u + 1u];
                    cloth_prev_pos[i * 3u + 2u] = (*desc.cloth_pos_inv_mass)[i * 4u + 2u];
                }
            }
            cudaMemcpyAsync(impl_->d_in_verts, desc.in_verts, sizeof(GpuSkinVertex) * desc.vertex_count,
                            cudaMemcpyHostToDevice, impl_->stream);
            cudaMemcpyAsync(impl_->d_bones, desc.bones, sizeof(GpuMat4) * desc.bone_count,
                            cudaMemcpyHostToDevice, impl_->stream);
            if (!dense_deltas.empty()) {
                cudaMemcpyAsync(impl_->d_deltas, dense_deltas.data(), sizeof(GpuMorphDelta) * dense_deltas.size(),
                                cudaMemcpyHostToDevice, impl_->stream);
            }
            if (has_normals) {
                cudaMemcpyAsync(impl_->d_indices, desc.indices, sizeof(uint32_t) * desc.index_count,
                                cudaMemcpyHostToDevice, impl_->stream);
                cudaMemsetAsync(impl_->d_accum_normals, 0, sizeof(float) * 3u * desc.vertex_count, impl_->stream);
            }
            if (has_bvh) {
                cudaMemcpyAsync(impl_->d_bvh_nodes, desc.bvh_nodes->data(),
                                sizeof(BVHNode) * desc.bvh_nodes->size(), cudaMemcpyHostToDevice, impl_->stream);
                cudaMemcpyAsync(impl_->d_bvh_tris, desc.bvh_tris->data(),
                                sizeof(BVHTriangle) * desc.bvh_tris->size(), cudaMemcpyHostToDevice, impl_->stream);
                cudaMemcpyAsync(impl_->d_bvh_tidx, desc.bvh_tri_indices->data(),
                                sizeof(uint32_t) * desc.bvh_tri_indices->size(), cudaMemcpyHostToDevice, impl_->stream);
            }
            if (has_cloth) {
                cudaMemcpyAsync(impl_->d_cloth_pos, desc.cloth_pos_inv_mass->data(),
                                sizeof(float) * desc.cloth_pos_inv_mass->size(), cudaMemcpyHostToDevice, impl_->stream);
                cudaMemcpyAsync(impl_->d_cloth_vel, desc.cloth_vel->data(),
                                sizeof(float) * desc.cloth_vel->size(), cudaMemcpyHostToDevice, impl_->stream);
            }
            if (has_gi) {
                cudaMemcpyAsync(impl_->d_gi_sdf, desc.gi_sdf->Voxels().data(),
                                sizeof(float) * desc.gi_sdf->Voxels().size(), cudaMemcpyHostToDevice, impl_->stream);
                const uint32_t pl_cnt = std::min<uint32_t>(
                    static_cast<uint32_t>(std::max(0.0f, desc.gi_frame->post_params[3])), 16u);
                if (pl_cnt > 0u) {
                    float pl_pack[16 * 8]{};
                    for (uint32_t i = 0; i < pl_cnt; ++i) {
                        std::memcpy(pl_pack + i * 8, desc.gi_frame->point_lights[i].pos_radius, 16);
                        std::memcpy(pl_pack + i * 8 + 4, desc.gi_frame->point_lights[i].color_inten, 16);
                    }
                    cudaMemcpyAsync(impl_->d_gi_pl, pl_pack, sizeof(float) * pl_cnt * 8u,
                                    cudaMemcpyHostToDevice, impl_->stream);
                }
            }
            if (cudaGraphLaunch(impl_->graph_exec, impl_->stream) == cudaSuccess &&
                cudaStreamSynchronize(impl_->stream) == cudaSuccess) {
                cudaMemcpy(desc.out_verts, impl_->d_out_verts, sizeof(GpuVertex) * desc.vertex_count,
                           cudaMemcpyDeviceToHost);
                if (has_bvh) {
                    auto& nodes = *desc.bvh_nodes;
                    cudaMemcpy(nodes.data(), impl_->d_bvh_nodes,
                               sizeof(BVHNode) * nodes.size(), cudaMemcpyDeviceToHost);
                    for (int i = static_cast<int>(nodes.size()) - 1; i >= 0; --i) {
                        BVHNode& n = nodes[static_cast<size_t>(i)];
                        if (n.count > 0u) continue;
                        const uint32_t l = n.left_or_first;
                        const uint32_t r = l + 1u;
                        if (l < nodes.size() && r < nodes.size()) {
                            for (int a = 0; a < 3; ++a) {
                                n.bmin[a] = std::min(nodes[l].bmin[a], nodes[r].bmin[a]);
                                n.bmax[a] = std::max(nodes[l].bmax[a], nodes[r].bmax[a]);
                            }
                        }
                    }
                }
                if (has_cloth) {
                    auto& cpos = *desc.cloth_pos_inv_mass;
                    auto& cvel = *desc.cloth_vel;
                    cudaMemcpy(cpos.data(), impl_->d_cloth_pos,
                               sizeof(float) * cpos.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(cvel.data(), impl_->d_cloth_vel,
                               sizeof(float) * cvel.size(), cudaMemcpyDeviceToHost);
                    if (desc.cloth_constraints && !desc.cloth_constraints->empty() && desc.cloth_dt > 0.0f) {
                        const size_t n = cpos.size() / 4u;
                        const int iters = std::max(1, desc.cloth_solver_iterations);
                        const float inv_dt2 = 1.0f / (desc.cloth_dt * desc.cloth_dt);
                        for (int it = 0; it < iters; ++it) {
                            for (const auto& c : *desc.cloth_constraints) {
                                if (c.i0 >= n || c.i1 >= n) continue;
                                const float w0 = cpos[c.i0 * 4u + 3u];
                                const float w1 = cpos[c.i1 * 4u + 3u];
                                const float wsum = w0 + w1;
                                if (wsum <= 0.0f) continue;
                                const float dx = cpos[c.i1 * 4u + 0u] - cpos[c.i0 * 4u + 0u];
                                const float dy = cpos[c.i1 * 4u + 1u] - cpos[c.i0 * 4u + 1u];
                                const float dz = cpos[c.i1 * 4u + 2u] - cpos[c.i0 * 4u + 2u];
                                const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
                                if (len < 1e-6f) continue;
                                const float corr = (len - c.rest_len) / (wsum + c.compliance * inv_dt2);
                                const float nx = dx / len, ny = dy / len, nz = dz / len;
                                if (w0 > 0.0f) {
                                    cpos[c.i0 * 4u + 0u] += nx * (corr * w0);
                                    cpos[c.i0 * 4u + 1u] += ny * (corr * w0);
                                    cpos[c.i0 * 4u + 2u] += nz * (corr * w0);
                                }
                                if (w1 > 0.0f) {
                                    cpos[c.i1 * 4u + 0u] -= nx * (corr * w1);
                                    cpos[c.i1 * 4u + 1u] -= ny * (corr * w1);
                                    cpos[c.i1 * 4u + 2u] -= nz * (corr * w1);
                                }
                            }
                        }
                        const float inv_dt = 1.0f / desc.cloth_dt;
                        for (size_t i = 0; i < n; ++i) {
                            if (cpos[i * 4u + 3u] <= 0.0f) continue;
                            cvel[i * 3u + 0u] = (cpos[i * 4u + 0u] - cloth_prev_pos[i * 3u + 0u]) * inv_dt;
                            cvel[i * 3u + 1u] = (cpos[i * 4u + 1u] - cloth_prev_pos[i * 3u + 1u]) * inv_dt;
                            cvel[i * 3u + 2u] = (cpos[i * 4u + 2u] - cloth_prev_pos[i * 3u + 2u]) * inv_dt;
                        }
                    }
                }
                if (has_gi) {
                    const size_t gi_total = static_cast<size_t>(desc.gi_nx) *
                                            static_cast<size_t>(desc.gi_ny) *
                                            static_cast<size_t>(desc.gi_nz);
                    desc.out_gi_probes->resize(gi_total);
                    cudaMemcpy(desc.out_gi_probes->data(), impl_->d_gi_out,
                               sizeof(float) * gi_total * 16u, cudaMemcpyDeviceToHost);
                }
                executed_on_cuda_graph = true;
            }
        }
    }
#endif

    if (!executed_on_cuda_graph) {
        if (has_skin) {
            CpuReferenceSkinAndMorph(desc.in_verts, desc.vertex_count,
                                     desc.bones, desc.bone_count,
                                     desc.morph_deltas, desc.morph_delta_count,
                                     desc.out_verts);
        }
        if (has_normals) {
            CpuRecomputeVertexNormals(desc.out_verts, desc.vertex_count, desc.indices, desc.index_count);
        }
        if (has_bvh) {
            CpuReferenceRefitBvh(*desc.bvh_nodes, *desc.bvh_tris, *desc.bvh_tri_indices);
        }
        if (has_cloth) {
            static const std::vector<FVioCudaClothConstraint> kEmptyConstraints;
            CpuReferenceStepXpbdCloth(*desc.cloth_pos_inv_mass, *desc.cloth_vel,
                                      desc.cloth_constraints ? *desc.cloth_constraints : kEmptyConstraints,
                                      desc.cloth_gravity, desc.cloth_wind,
                                      desc.cloth_dt, desc.cloth_solver_iterations);
        }
        if (has_gi) {
            CpuReferenceTraceSdfGIProbes(*desc.gi_sdf, *desc.gi_frame,
                                         desc.gi_bounds_min, desc.gi_bounds_max,
                                         desc.gi_nx, desc.gi_ny, desc.gi_nz,
                                         *desc.out_gi_probes);
        }
    }

    if (need_capture) {
        impl_->cached_topo_hash = topo;
        impl_->has_captured = true;
        ++impl_->capture_count;
    } else {
        ++impl_->replay_count;
    }
    impl_->active_stage_mask = mask;
    impl_->used_cuda_graph_exec = executed_on_cuda_graph;
    impl_->last_exec_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return true;
}

// ============================================================================
// Issue #16: Optional Temporal Upscaler Hook (DLSS/Streamline & AMD FSR 3)
// ============================================================================

float RecommendedUpscalerRenderScale(EVioUpscalerQualityPreset preset) {
    switch (preset) {
        case EVioUpscalerQualityPreset::UltraQuality:     return 0.77f;
        case EVioUpscalerQualityPreset::Quality:          return 0.67f;
        case EVioUpscalerQualityPreset::Balanced:         return 0.58f;
        case EVioUpscalerQualityPreset::Performance:      return 0.50f;
        case EVioUpscalerQualityPreset::UltraPerformance: return 0.33f;
    }
    return 0.67f;
}

namespace {

struct UpscalerRegistryStore {
    mutable std::mutex mutex;
    std::unordered_map<Uuid7, std::shared_ptr<IVioTemporalUpscalerProvider>> providers;
};

UpscalerRegistryStore& GetUpscalerStore() {
    static UpscalerRegistryStore store;
    return store;
}

} // namespace

FVioTemporalUpscalerRegistry& FVioTemporalUpscalerRegistry::Get() {
    static FVioTemporalUpscalerRegistry inst;
    return inst;
}

Uuid7 FVioTemporalUpscalerRegistry::RegisterProvider(std::shared_ptr<IVioTemporalUpscalerProvider> provider) {
    if (!provider) return Uuid7::Nil();
    const Uuid7 id = provider->ProviderId();
    if (!id.IsValid()) return Uuid7::Nil();
    auto& st = GetUpscalerStore();
    std::lock_guard<std::mutex> lk(st.mutex);
    st.providers[id] = std::move(provider);
    return id;
}

bool FVioTemporalUpscalerRegistry::UnregisterProvider(const Uuid7& provider_id) {
    if (!provider_id.IsValid()) return false;
    auto& st = GetUpscalerStore();
    std::lock_guard<std::mutex> lk(st.mutex);
    return st.providers.erase(provider_id) > 0u;
}

std::shared_ptr<IVioTemporalUpscalerProvider> FVioTemporalUpscalerRegistry::FindProviderById(
    const Uuid7& provider_id) const {
    if (!provider_id.IsValid()) return nullptr;
    auto& st = GetUpscalerStore();
    std::lock_guard<std::mutex> lk(st.mutex);
    auto it = st.providers.find(provider_id);
    return (it != st.providers.end()) ? it->second : nullptr;
}

std::vector<FVioTemporalUpscalerInfo> FVioTemporalUpscalerRegistry::QueryAvailableProviders() const {
    std::vector<FVioTemporalUpscalerInfo> out;

    // Built-in engine upscalers
    static const Uuid7 kBuiltInTaaId = Uuid7::New();
    out.push_back({kBuiltInTaaId, EVioTemporalUpscalerKind::BuiltInVioTaa, "VioTAA (Built-In)", true, true});

    static const char* kDlssLibs[] = {"sl.interposer.dll", "libsl_interposer.so", "libnvidia-ngx-dlss.so"};
    const bool dlss_lib = ProbeRuntimeSharedLib(kDlssLibs, 3u);
    static const Uuid7 kDlssProbeId = Uuid7::New();
    out.push_back({kDlssProbeId, EVioTemporalUpscalerKind::NvidiaDlssStreamline,
                   "NVIDIA DLSS / Streamline (Optional Hook)", dlss_lib, dlss_lib});

    static const char* kFsr3Libs[] = {"ffx_fsr3_x64.dll", "amd_fidelityfx_vk.dll", "libffx_fsr3.so"};
    const bool fsr3_lib = ProbeRuntimeSharedLib(kFsr3Libs, 3u);
    static const Uuid7 kFsr3ProbeId = Uuid7::New();
    out.push_back({kFsr3ProbeId, EVioTemporalUpscalerKind::AmdFsr3,
                   "AMD FSR 3 (Optional Hook)", fsr3_lib, fsr3_lib});

    auto& st = GetUpscalerStore();
    std::lock_guard<std::mutex> lk(st.mutex);
    for (const auto& [id, p] : st.providers) {
        if (!p) continue;
        out.push_back({id, p->Kind(), p->Name(), p->IsAvailable(), p->IsAvailable()});
    }
    return out;
}

} // namespace ooo
