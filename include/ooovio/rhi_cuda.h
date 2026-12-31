#pragma once

#include "ooovio/rhi.h"
#include "ooovio/bvh.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/vio_sdf_gi.h"
#include <memory>
#include <vector>

namespace ooovio {

struct CudaDeviceInfo {
    bool available = false;
    int device_count = 0;
    std::string device_name;
    int compute_major = 0;
    int compute_minor = 0;
    uint64_t total_global_mem = 0;
};

CudaDeviceInfo QueryCudaDeviceInfo();
std::unique_ptr<IRHIDevice> CreateCudaRHIDevice();

// Host-callable CUDA compute dispatch helpers (returns false when CUDA device is unavailable)
bool CudaCullMeshlets(const FVioMeshletMesh& mesh,
                      const GpuMat4& world_matrix,
                      const float frustum_planes[6][4],
                      const float camera_pos[3],
                      float screen_error_threshold_px,
                      float fov_y_rad,
                      float viewport_height_px,
                      std::vector<uint32_t>& out_visible_indices,
                      FVioMeshletCullStats* out_stats = nullptr);

bool CudaTraceGIProbes(const BVHMesh& bvh,
                       const std::vector<float>& probe_positions,
                       const std::vector<float>& probe_normals,
                       uint32_t rays_per_probe,
                       float max_trace_dist,
                       const float sun_dir[3],
                       const float sun_color[3],
                       std::vector<float>& out_irradiance,
                       std::vector<float>* out_sky_visibility = nullptr);

bool CudaRaycastBatch(const BVHMesh& bvh,
                      const std::vector<float>& ray_origins,
                      const std::vector<float>& ray_dirs,
                      const std::vector<float>& ray_max_t,
                      std::vector<float>& out_t,
                      std::vector<float>& out_normals,
                      std::vector<uint32_t>& out_tri_idx);

// GPU-accelerated (CUDA when available) + deterministic CPU reference parity helpers for Tier 3 kernels:
bool CudaTraceSdfGIProbes(const FVioGlobalSDF& sdf,
                          const GpuFrameConstants& frame,
                          const FVector& bounds_min,
                          const FVector& bounds_max,
                          int nx, int ny, int nz,
                          std::vector<FVioSHIrradiance>& out_probes);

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
                         uint32_t* out_hiz_culled = nullptr);

bool CudaComputeAutoExposure(const float* hdr_rgba,
                             int width, int height,
                             float prev_exposure,
                             bool snap,
                             float& out_exposure,
                             float* out_avg_luma = nullptr);

// Cross-platform CPU reference implementations (bit-compatible with the CUDA kernels above)
void CpuReferenceTraceSdfGIProbes(const FVioGlobalSDF& sdf,
                                  const GpuFrameConstants& frame,
                                  const FVector& bounds_min,
                                  const FVector& bounds_max,
                                  int nx, int ny, int nz,
                                  std::vector<FVioSHIrradiance>& out_probes);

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
                         uint32_t* out_hiz_culled = nullptr);

float CpuReferenceAutoExposureHistogram(const float* hdr_rgba,
                                        int width, int height,
                                        float prev_exposure,
                                        bool snap,
                                        float* out_avg_luma = nullptr);

// Cross-platform 3D Clustered Forward+ light culling reference (16x9x24 frustum clusters, up to 1024 lights)
void CpuReferenceClusteredLightCull(const GpuFrameConstants& frame,
                                    const std::vector<GpuClusteredLight>& lights,
                                    std::vector<uint32_t>& out_cluster_counts,
                                    std::vector<uint32_t>& out_cluster_indices);

// Tier 4 Cross-Platform Parity: 16K VSM Page Marking, SVGF 5x5 A-Trous Denoise, GPU Particle Sim
void CpuReferenceVsmMarkPages(const float* depth_buffer, int width, int height,
                              const GpuMat4& inv_view_proj,
                              const float camera_pos[3],
                              const GpuMat4 clipmap_vps[4],
                              const float clipmap_max_dists[4],
                              std::vector<uint32_t>& out_page_requests);

bool CudaVsmMarkPages(const float* depth_buffer, int width, int height,
                      const GpuMat4& inv_view_proj,
                      const float camera_pos[3],
                      const GpuMat4 clipmap_vps[4],
                      const float clipmap_max_dists[4],
                      std::vector<uint32_t>& out_page_requests);

void CpuReferenceSvgfAtrousDenoise(const float* in_radiance_var,
                                   const float* normal_rough,
                                   const float* depth_buf,
                                   int width, int height,
                                   int step_size,
                                   float phi_normal, float phi_depth, float phi_luma,
                                   std::vector<float>& out_radiance_var);

bool CudaSvgfAtrousDenoise(const float* in_radiance_var,
                           const float* normal_rough,
                           const float* depth_buf,
                           int width, int height,
                           int step_size,
                           float phi_normal, float phi_depth, float phi_luma,
                           std::vector<float>& out_radiance_var);

void CpuReferenceParticleSim(const GpuParticleSimParams& params,
                             std::vector<GpuParticleState>& io_particles);

bool CudaSimulateParticles(const GpuParticleSimParams& params,
                           std::vector<GpuParticleState>& io_particles);

void CpuReferenceBakeSurfaceCacheProbes(const std::vector<FVioSHIrradiance>& in_probes,
                                        std::vector<float>& out_band0_rgba,
                                        std::vector<float>& out_band1_rgba,
                                        std::vector<float>& out_band2_rgba,
                                        std::vector<float>& out_band3_rgba);

bool CudaBakeSurfaceCacheProbes(const std::vector<FVioSHIrradiance>& in_probes,
                                std::vector<float>& out_band0_rgba,
                                std::vector<float>& out_band1_rgba,
                                std::vector<float>& out_band2_rgba,
                                std::vector<float>& out_band3_rgba);

// Track 9 CUDA Parity: Dynamic BVH Refit (32-byte BVHNode) & XPBD Cloth Solver
struct alignas(16) FVioCudaClothConstraint {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    float    rest_len = 0.0f;
    float    compliance = 0.0f;
};
static_assert(sizeof(FVioCudaClothConstraint) == 16, "FVioCudaClothConstraint must be 16 bytes");

void CpuReferenceRefitBvh(std::vector<BVHNode>& io_nodes,
                          const std::vector<BVHTriangle>& deformed_tris,
                          const std::vector<uint32_t>& tri_indices);

bool CudaRefitBvh(std::vector<BVHNode>& io_nodes,
                  const std::vector<BVHTriangle>& deformed_tris,
                  const std::vector<uint32_t>& tri_indices);

void CpuReferenceStepXpbdCloth(std::vector<float>& io_pos_inv_mass, // 4 floats per particle: x, y, z, inv_mass
                               std::vector<float>& io_vel,          // 3 floats per particle: vx, vy, vz
                               const std::vector<FVioCudaClothConstraint>& constraints,
                               const float gravity[3],
                               const float wind[3],
                               float dt,
                               int solver_iterations);

bool CudaStepXpbdCloth(std::vector<float>& io_pos_inv_mass,
                       std::vector<float>& io_vel,
                       const std::vector<FVioCudaClothConstraint>& constraints,
                       const float gravity[3],
                       const float wind[3],
                       float dt,
                       int solver_iterations);

bool CudaVerifyGraphCapture(uint32_t particle_count, float* out_max_err = nullptr);

// ============================================================================
// Issue #16: Per-Frame Multi-Stage CUDA Graph Simulation Chain &
//            Optional Temporal Upscaler Hook (DLSS/Streamline, AMD FSR 3)
// ============================================================================
enum EVioCudaSimStageBits : uint32_t {
    VioCudaSimStage_None          = 0u,
    VioCudaSimStage_Skinning      = 1u << 0,
    VioCudaSimStage_Normals       = 1u << 1,
    VioCudaSimStage_BvhRefit      = 1u << 2,
    VioCudaSimStage_XpbdCloth     = 1u << 3,
    VioCudaSimStage_GiProbeUpdate = 1u << 4,
};

struct FVioCudaSimChainDesc {
    // Stage 1: Skinning + Morphs
    const GpuSkinVertex* in_verts = nullptr;
    uint32_t vertex_count = 0;
    const GpuMat4* bones = nullptr;
    uint32_t bone_count = 0;
    const GpuMorphDelta* morph_deltas = nullptr;
    uint32_t morph_delta_count = 0;
    GpuVertex* out_verts = nullptr;

    // Stage 2: Triangle-area vertex normal recomputation
    const uint32_t* indices = nullptr;
    uint32_t index_count = 0;

    // Stage 3: Dynamic BVH Refit
    std::vector<BVHNode>* bvh_nodes = nullptr;
    const std::vector<BVHTriangle>* bvh_tris = nullptr;
    const std::vector<uint32_t>* bvh_tri_indices = nullptr;

    // Stage 4: XPBD Cloth step
    std::vector<float>* cloth_pos_inv_mass = nullptr;
    std::vector<float>* cloth_vel = nullptr;
    const std::vector<FVioCudaClothConstraint>* cloth_constraints = nullptr;
    float cloth_gravity[3] = {0.0f, 0.0f, -980.0f};
    float cloth_wind[3] = {0.0f, 0.0f, 0.0f};
    float cloth_dt = 1.0f / 60.0f;
    int cloth_solver_iterations = 4;

    // Stage 5: SDF GI Probe Trace
    const FVioGlobalSDF* gi_sdf = nullptr;
    const GpuFrameConstants* gi_frame = nullptr;
    FVector gi_bounds_min = FVector::ZeroVector;
    FVector gi_bounds_max = FVector(1000.0, 1000.0, 1000.0);
    int gi_nx = 0;
    int gi_ny = 0;
    int gi_nz = 0;
    std::vector<FVioSHIrradiance>* out_gi_probes = nullptr;
};

struct FVioCudaSimGraphStats {
    Uuid7 chain_id;
    uint32_t capture_count = 0;
    uint32_t replay_count = 0;
    uint32_t active_stage_mask = 0;
    bool used_cuda_graph_exec = false;
    double last_exec_ms = 0.0;
};

// Reusable per-frame simulation chain (skinning -> normals -> BVH refit -> XPBD cloth -> GI probes).
// Captures the recurring CUDA kernel chain into cudaGraphExec_t when CUDA is enabled and replays
// across steady-state frames with minimal launch overhead; runs exact bit-compatible CPU reference
// chain on non-CUDA hosts.
class FVioCudaSimGraphChain {
public:
    FVioCudaSimGraphChain();
    ~FVioCudaSimGraphChain();

    FVioCudaSimGraphChain(const FVioCudaSimGraphChain&) = delete;
    FVioCudaSimGraphChain& operator=(const FVioCudaSimGraphChain&) = delete;

    Uuid7 ChainId() const { return chain_id_; }
    bool ExecuteFrame(const FVioCudaSimChainDesc& desc);
    void Reset();
    FVioCudaSimGraphStats GetStats() const;

private:
    struct Impl;
    Uuid7 chain_id_;
    Impl* impl_ = nullptr;
};

enum class EVioTemporalUpscalerKind : uint8_t {
    BuiltInVioTaa        = 0,
    MetalFX              = 1,
    VulkanTaau           = 2,
    NvidiaDlssStreamline = 3,
    AmdFsr3              = 4
};

enum class EVioUpscalerQualityPreset : uint8_t {
    UltraQuality     = 0,
    Quality          = 1,
    Balanced         = 2,
    Performance      = 3,
    UltraPerformance = 4
};

float RecommendedUpscalerRenderScale(EVioUpscalerQualityPreset preset);

struct FVioTemporalUpscalerDispatchDesc {
    int input_width = 0;
    int input_height = 0;
    int output_width = 0;
    int output_height = 0;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float sharpness = 0.25f;
    bool reset_history = false;
    const uint8_t* input_rgba8 = nullptr;
    uint8_t* output_rgba8 = nullptr;
};

struct FVioTemporalUpscalerInfo {
    Uuid7 provider_id;
    EVioTemporalUpscalerKind kind = EVioTemporalUpscalerKind::BuiltInVioTaa;
    std::string name;
    bool available = false;
    bool runtime_library_present = false;
};

class IVioTemporalUpscalerProvider {
public:
    virtual ~IVioTemporalUpscalerProvider() = default;
    virtual Uuid7 ProviderId() const = 0;
    virtual EVioTemporalUpscalerKind Kind() const = 0;
    virtual std::string Name() const = 0;
    virtual bool IsAvailable() const = 0;
    virtual bool ExecuteUpscale(const FVioTemporalUpscalerDispatchDesc& desc) = 0;
};

class FVioTemporalUpscalerRegistry {
public:
    static FVioTemporalUpscalerRegistry& Get();

    Uuid7 RegisterProvider(std::shared_ptr<IVioTemporalUpscalerProvider> provider);
    bool UnregisterProvider(const Uuid7& provider_id);
    std::shared_ptr<IVioTemporalUpscalerProvider> FindProviderById(const Uuid7& provider_id) const;
    std::vector<FVioTemporalUpscalerInfo> QueryAvailableProviders() const;

private:
    FVioTemporalUpscalerRegistry() = default;
};

// Path to the CUDA compute kernel suite (src/rhi/cuda/kernels/meshlet_cull.cu)
const char* GetCudaKernelSourcePath();

// Cross-platform structural & parity verification for all 12 CUDA compute kernels + C-ABI exports + tangent skinning
bool ValidateCudaKernelParity(std::string* out_report = nullptr);

// Zero-Copy CUDA External Memory & Timeline Semaphore Interop (DX12 / Vulkan / OpaqueFd / Win32NT)
enum class ECudaExternalHandleType : uint8_t {
    OpaqueFd          = 0,
    Win32NT           = 1,
    D3D12Resource     = 2,
    VulkanSemaphore   = 3,
    SimulatedHostBuf  = 4
};

struct FVioCudaExternalMemory {
    Uuid7                   memory_id = Uuid7::New();
    ECudaExternalHandleType handle_type = ECudaExternalHandleType::SimulatedHostBuf;
    uint64_t                size_bytes = 0;
    void*                   mapped_device_ptr = nullptr;
    void*                   native_ext_mem = nullptr; // cudaExternalMemory_t when OOOVIO_ENABLE_CUDA
    bool                    owns_host_backing = false;
    bool                    valid = false;
};

struct FVioCudaExternalSemaphore {
    Uuid7                   semaphore_id = Uuid7::New();
    ECudaExternalHandleType handle_type = ECudaExternalHandleType::VulkanSemaphore;
    void*                   native_ext_sem = nullptr; // cudaExternalSemaphore_t when OOOVIO_ENABLE_CUDA
    uint64_t                timeline_value = 0;
    bool                    valid = false;
};

bool CudaImportExternalMemory(ECudaExternalHandleType handle_type,
                              uint64_t raw_handle_or_ptr,
                              uint64_t size_bytes,
                              FVioCudaExternalMemory& out_mem);
void CudaReleaseExternalMemory(FVioCudaExternalMemory& mem);

bool CudaImportExternalSemaphore(ECudaExternalHandleType handle_type,
                                 uint64_t raw_handle,
                                 FVioCudaExternalSemaphore& out_sem);
void CudaReleaseExternalSemaphore(FVioCudaExternalSemaphore& sem);
bool CudaSignalExternalSemaphore(FVioCudaExternalSemaphore& sem, uint64_t signal_value);
bool CudaWaitExternalSemaphore(FVioCudaExternalSemaphore& sem, uint64_t wait_value);

// Dispatches skinning + morph into an imported external-memory vertex buffer and signals the interop timeline semaphore
bool CudaDispatchInteropSkinAndSignal(const GpuSkinVertex* in_verts,
                                      uint32_t vertex_count,
                                      const GpuMat4* bone_matrices,
                                      uint32_t bone_count,
                                      const GpuMorphDelta* morph_deltas,
                                      uint32_t morph_delta_count,
                                      FVioCudaExternalMemory& out_ext_vertex_buf,
                                      FVioCudaExternalSemaphore& io_timeline_sem,
                                      uint64_t wait_value,
                                      uint64_t signal_value);

// Image Visual Quality / Regression Diff (SSIM, PSNR dB, MAE, Max Channel Delta)
struct FVioVisualDiffMetrics {
    double ssim = 0.0;
    double psnr_db = 0.0;
    double mae = 0.0;
    uint32_t max_delta = 0;
    int width = 0;
    int height = 0;
    bool valid = false;
};

FVioVisualDiffMetrics ComputeImageVisualDiff(const uint8_t* rgba_a,
                                             const uint8_t* rgba_b,
                                             int width,
                                             int height);

// ============================================================================
// Issue #24: Standalone CUDA Direct Visibility-Buffer + PBR Rendering Backend
// ============================================================================
static constexpr uint32_t kCudaDrawFlagMasked      = 1u << 0;
static constexpr uint32_t kCudaDrawFlagTranslucent = 1u << 1;
static constexpr uint32_t kCudaDrawFlagCastShadow  = 1u << 2;

struct alignas(16) CudaDirectDrawDesc {
    const GpuVertex* d_verts = nullptr;
    const uint32_t*  d_indices = nullptr;
    uint32_t         vertex_count = 0;
    uint32_t         first_index = 0;
    uint32_t         index_count = 0;
    uint32_t         draw_index = 0;
    GpuDrawUniforms  uniforms{};
    const uint8_t*   d_albedo_rgba8 = nullptr;
    int              albedo_w = 0;
    int              albedo_h = 0;
    const uint8_t*   d_normal_rgba8 = nullptr;
    int              normal_w = 0;
    int              normal_h = 0;
    const uint8_t*   d_rough_rgba8 = nullptr;
    int              rough_w = 0;
    int              rough_h = 0;
    uint32_t         actor_pick_id = 0;
    uint32_t         flags = 0;
    float            opacity_mask_clip = 0.3333f;
    uint32_t         pad = 0;
};

struct alignas(16) CudaHudQuadGpu {
    float          x = 0.f, y = 0.f, w = 0.f, h = 0.f;
    float          r = 1.f, g = 1.f, b = 1.f, a = 1.f;
    float          u0 = 0.f, v0 = 0.f, u1 = 1.f, v1 = 1.f;
    uint32_t       is_text = 0;
    int            tex_w = 0;
    int            tex_h = 0;
    uint32_t       pad = 0;
    const uint8_t* d_tex_rgba8 = nullptr;
};

struct CudaDirectRenderStats {
    uint32_t draws_submitted = 0;
    uint32_t tris_processed = 0;
    uint32_t large_tris = 0;
    uint32_t pixels_shaded = 0;
    uint32_t shadow_tris = 0;
    uint32_t rt_shadow_rays = 0;
    float    gpu_ms = 0.0f;
};

// Direct CUDA compute dispatch entrypoints (implemented in kernels/*.cu when OOOVIO_ENABLE_CUDA=1)
#ifdef OOOVIO_ENABLE_CUDA
extern "C" {
int ooovio_cuda_direct_render_frame(const GpuFrameConstants* d_frame,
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
                                    void* cuda_stream);

int ooovio_cuda_hud_overlay(const CudaHudQuadGpu* d_quads,
                            uint32_t quad_count,
                            uint8_t* d_color_rgba8,
                            int width,
                            int height,
                            void* cuda_stream);
int ooovio_cuda_vsm_mark_pages(const float* d_depth_buffer, int width, int height,
                               const GpuMat4* d_inv_view_proj,
                               const float camera_pos[3],
                               const GpuMat4* d_clipmap_vps,
                               const float clipmap_max_dists[4],
                               uint32_t* d_page_requests,
                               void* cuda_stream);

int ooovio_cuda_svgf_atrous_denoise(const float* d_in_radiance_var,
                                    const float* d_normal_rough,
                                    const float* d_depth_buf,
                                    int width, int height,
                                    int step_size,
                                    float phi_normal, float phi_depth, float phi_luma,
                                    float* d_out_radiance_var,
                                    void* cuda_stream);

int ooovio_cuda_particle_sim(const GpuParticleSimParams* d_params,
                             GpuParticleState* d_particles,
                             uint32_t count,
                             void* cuda_stream);

int ooovio_cuda_bake_surface_cache_probes(const float* d_in_sh4x4,
                                          uint32_t probe_count,
                                          float* d_out_band0_rgba,
                                          float* d_out_band1_rgba,
                                          float* d_out_band2_rgba,
                                          float* d_out_band3_rgba,
                                          void* cuda_stream);

int ooovio_cuda_clustered_light_cull(const GpuClusteredLight* d_lights, uint32_t light_count,
                                     const GpuFrameConstants* d_frame,
                                     uint32_t* d_out_cluster_counts, uint32_t* d_out_cluster_indices,
                                     void* cuda_stream);
int ooovio_cuda_sdf_gi_probe_trace(const float* d_sdf_voxels, int rx, int ry, int rz,
                                   const float bounds_min[3], const float bounds_max[3],
                                   int nx, int ny, int nz,
                                   const float sun_dir[3], const float sun_color[3], const float sky_color[3],
                                   float* d_out_sh4x4, void* cuda_stream);

int ooovio_cuda_hiz_occlusion_cull(const FVioMeshlet* d_meshlets, uint32_t meshlet_count,
                                   const GpuMat4* d_world_matrix, const GpuMat4* d_prev_vp,
                                   const float* d_frustum_planes, const float camera_pos[3],
                                   const float* d_hiz_mip0, int hiz_w, int hiz_h,
                                   float screen_error_threshold_px, float fov_y_rad, float viewport_height_px,
                                   uint32_t* d_out_visible_indices, uint32_t* d_out_visible_count,
                                   uint32_t* d_out_hiz_culled, void* cuda_stream);

int ooovio_cuda_auto_exposure_histogram(const float* d_hdr_rgba, int width, int height,
                                        uint32_t* d_out_hist64, void* cuda_stream);
int ooovio_cuda_skin_and_morph(const GpuSkinVertex* d_in_verts, uint32_t vertex_count,
                               const GpuMat4* d_bones, uint32_t bone_count,
                               const GpuMorphDelta* d_deltas, uint32_t delta_count,
                               GpuVertex* d_out_verts, void* cuda_stream);

int ooovio_cuda_compute_normals(const GpuVertex* d_verts, uint32_t vertex_count,
                                const uint32_t* d_indices, uint32_t index_count,
                                float* d_accum_normals, GpuVertex* d_out_verts, void* cuda_stream);

int ooovio_cuda_bvh_raycast_batch(const BVHNode* d_nodes, const BVHTriangle* d_tris,
                                  const uint32_t* d_tri_indices,
                                  const float* d_ray_origins, const float* d_ray_dirs,
                                  const float* d_ray_max_t, uint32_t ray_count,
                                  float* d_out_t, float* d_out_normals, uint32_t* d_out_tri_idx,
                                  void* cuda_stream);

int ooovio_cuda_cull_meshlets(const FVioMeshlet* d_meshlets, uint32_t meshlet_count,
                              const GpuMat4* d_world_matrix, const float* d_frustum_planes,
                              const float camera_pos[3], float screen_error_threshold_px,
                              float fov_y_rad, float viewport_height_px,
                              uint32_t* d_out_visible_indices, uint32_t* d_out_visible_count,
                              uint32_t* d_out_cull_counters, void* cuda_stream);

int ooovio_cuda_gi_probe_trace(const BVHNode* d_nodes, uint32_t node_count,
                               const BVHTriangle* d_tris, const uint32_t* d_tri_indices,
                               const float* d_section_albedos, uint32_t section_count,
                               const float* d_probe_positions, const float* d_probe_normals,
                               uint32_t probe_count, uint32_t rays_per_probe, float max_trace_dist,
                               const float sun_dir[3], const float sun_color[3],
                               const float sky_zenith[3], const float sky_horizon[3],
                               float* d_out_irradiance, float* d_out_sky_visibility,
                               void* cuda_stream);

int ooovio_cuda_bvh_refit(BVHNode* d_nodes,
                          uint32_t node_count,
                          const BVHTriangle* d_tris,
                          const uint32_t* d_tri_indices,
                          void* cuda_stream);

int ooovio_cuda_xpbd_cloth_step(float* d_pos_inv_mass,
                                float* d_vel,
                                uint32_t particle_count,
                                const float gravity[3],
                                const float wind[3],
                                float dt,
                                void* cuda_stream);
}
#endif

} // namespace ooovio
