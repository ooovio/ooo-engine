#pragma once

#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ooo/vio_capture.h"
#include "ooo/vio_gpu_scene.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/HUD.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooo {

class Renderer;

// Issue #87: Native hardware scene depth snapshot (NDC + linear view-space depth in cm).
struct FVioSceneDepthSnapshot {
    int width = 0;
    int height = 0;
    float near_clip_cm = 2.0f;
    float far_clip_cm = 250000.0f;
    std::vector<float> ndc_depth; // Row-major [y * width + x], values in [0, 1] (0 = near, 1 = far/sky)
    std::vector<float> linear_cm; // Row-major [y * width + x], linear view-space distance in cm

    bool IsValid() const {
        return width > 0 && height > 0 &&
               ndc_depth.size() == static_cast<size_t>(width) * static_cast<size_t>(height) &&
               linear_cm.size() == ndc_depth.size();
    }

    float SampleNdc(int x, int y) const {
        if (!IsValid()) return 1.0f;
        const int cx = std::clamp(x, 0, width - 1);
        const int cy = std::clamp(y, 0, height - 1);
        return ndc_depth[static_cast<size_t>(cy) * static_cast<size_t>(width) + static_cast<size_t>(cx)];
    }

    float SampleLinearCm(int x, int y) const {
        if (!IsValid()) return far_clip_cm;
        const int cx = std::clamp(x, 0, width - 1);
        const int cy = std::clamp(y, 0, height - 1);
        return linear_cm[static_cast<size_t>(cy) * static_cast<size_t>(width) + static_cast<size_t>(cx)];
    }
};

// Issue #87: Native custom dynamic/skinned vertex stream input feeding live GPU skinning in RenderWorld.
struct FVioCustomSkinnedGeometryInput {
    Uuid7 asset_id = Uuid7::New();
    Uuid7 instance_id = Uuid7::New();
    uint64_t geometry_revision = 1u;
    std::vector<GpuSkinVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<GpuMat4> bone_matrices;
    std::vector<GpuMat4> prev_bone_matrices;
    std::vector<GpuMorphDelta> morph_deltas;
    FTransform world_transform = FTransform::Identity;
    FLinearColor base_color = FLinearColor(0.85f, 0.85f, 0.85f, 1.0f);
    float roughness = 0.45f;
    float metallic = 0.0f;
    bool use_vertex_color = true;
    bool translucent = false;
    bool cast_shadow = true;
    bool reset_motion_history = false;
};

// Issue #87: Per-view hook context supplied to IVioViewExtension callbacks during RenderWorld.
struct FVioViewHookContext {
    Renderer* renderer = nullptr;
    UWorld* world = nullptr;
    uint64_t frame_index = 0u;
    int viewport_width = 0;
    int viewport_height = 0;
    float horizontal_fov_deg = 78.0f;
    float near_clip_cm = 2.0f;
    float far_clip_cm = 250000.0f;
    FVector camera_location = FVector::ZeroVector;
    FRotator camera_rotation = FRotator::ZeroRotator;
    FVector camera_forward = FVector::ForwardVector;
    FVector camera_right = FVector::RightVector;
    FVector camera_up = FVector::UpVector;
    GpuMat4 view_matrix{};
    GpuMat4 projection_matrix{};
    GpuMat4 view_projection_matrix{};
    GpuMat4 inv_view_projection_matrix{};

    bool ReadSceneDepthBuffer(FVioSceneDepthSnapshot& out_depth) const;
};

// Issue #87: Native engine per-view render extension interface.
class IVioViewExtension {
public:
    virtual ~IVioViewExtension() = default;
    // Fired after camera/view matrices are computed and before GPU draw submission.
    // Extensions may submit custom skinned geometry for this view via ctx.renderer->SubmitCustomSkinnedGeometry().
    virtual void OnPreRenderView(const FVioViewHookContext& ctx) { (void)ctx; }
    // Fired after the GPU frame completes; extensions may inspect view matrices and read back
    // the hardware scene depth buffer via ctx.ReadSceneDepthBuffer().
    virtual void OnPostRenderView(const FVioViewHookContext& ctx) { (void)ctx; }
};

using FVioRenderViewExtension = IVioViewExtension;

// Issue #130: Single canonical safe horizontal FOV policy shared by projection, culling, picking,
// screen bounds, camera modifiers, and MCP reporting (supports telephoto down to 1° and wide up to 170°).
static constexpr float kMinSafeHorizontalFovDeg = 1.0f;
static constexpr float kMaxSafeHorizontalFovDeg = 170.0f;

inline float ClampSafeHorizontalFovDeg(float fov_deg) {
    if (!std::isfinite(fov_deg)) return 78.0f;
    return std::clamp(fov_deg, kMinSafeHorizontalFovDeg, kMaxSafeHorizontalFovDeg);
}

struct FLightTypeCounts {
    uint32_t directional = 0u;
    uint32_t sky         = 0u;
    uint32_t point       = 0u;
    uint32_t spot        = 0u;
    uint32_t rect        = 0u;
    uint32_t Total() const { return directional + sky + point + spot + rect; }
};

struct FWorldLightInventory {
    FLightTypeCounts world{};         // All registered light components in world->SceneComponents
    FLightTypeCounts active_render{}; // Visible light components accepted within renderer pass limits
    int              clustered_lights_mode   = 1;
    bool             clustered_lights_active = false;
};

class Renderer {
public:
    static constexpr uint32_t kMaxRenderDirectionalLights = 1u;
    static constexpr uint32_t kMaxRenderSkyLights         = 1u;
    static constexpr uint32_t kMaxRenderDirectPointLights = 16u;
    static constexpr uint32_t kMaxRenderDirectSpotLights  = 8u;
    static constexpr uint32_t kMaxRenderLocalSpotShadows  = 4u;
    static constexpr uint32_t kMaxRenderRectLights        = 4u;
    static constexpr uint32_t kMaxRenderClusteredLights   = 1024u;

    static bool ShouldUseClusteredLights(int cluster_mode, uint32_t clustered_light_count);
    static bool IsSceneComponentEffectivelyVisible(const USceneComponent* sc);
    static FWorldLightInventory InspectWorldLights(const UWorld* world);

    Renderer() = default;
    ~Renderer();

    bool Initialize(int width, int height, bool headless, void* native_handle = nullptr,
                    RHIBackendPreference backend_pref = RHIBackendPreference::Auto);
    void Resize(int width, int height);
    void Shutdown();

    bool RenderWorld(UWorld* world, AHUD* hud, void* drawable_layer, FrameMetrics& out_metrics);
    bool SaveScreenshotPNG(const std::string& path);
    bool ReadbackRGBA8(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h);
    bool ReadbackRGBA8Timed(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h,
                            double& out_wait_ms, double& out_readback_ms);
    uint64_t CurrentFrameId() const { return frame_id_; }

    // Issue #87: Native per-view hooks, hardware scene depth readback, and custom skinned geometry submission.
    void RegisterViewExtension(const std::shared_ptr<IVioViewExtension>& extension);
    void UnregisterViewExtension(const IVioViewExtension* extension);
    size_t ViewExtensionCount() const { return view_extensions_.size(); }
    void SubmitCustomSkinnedGeometry(FVioCustomSkinnedGeometryInput input);
    void ClearPendingCustomSkinnedGeometry();
    bool SupportsSceneDepthReadback() const;
    bool SupportsCustomSkinnedGeometry() const;
    bool SupportsNativeViewExtensions() const;
    bool ReadSceneDepthBuffer(FVioSceneDepthSnapshot& out_depth) const;
    bool CompileMaterialGraph(class UMaterialInterface* mat);
    uint32_t PrewarmWorldMaterials(UWorld* world, bool allow_async = false);
    size_t PendingAsyncShaderCount() const;
    void WaitForAsyncShaders();
    size_t PendingAsyncMeshletCount() const;
    uint64_t PublishedAsyncMeshletCount() const;
    uint64_t CancelledAsyncMeshletCount() const;
    void WaitForAsyncMeshlets();
    void CancelPendingMeshletJobs();
    void EvictMesh(const Uuid7& mesh_id);
    uint64_t TrimCpuStagingMemory(UWorld* world);
    class FVioTextureStreamingPool& TextureStreamingPool();

    std::vector<PassTimingEntry> LastPassTimings() const {
        return device_ ? device_->LastPassTimings() : std::vector<PassTimingEntry>{};
    }
    GpuFrameTimingSummary LastFrameTimingSummary() const {
        return device_ ? device_->LastFrameTimingSummary() : GpuFrameTimingSummary{};
    }
    GpuRvtStats GetLastRvtStats() const;
    GpuRtStats GetLastRtStats() const;
    const FVioCaptureRtMetadata& LastSubmittedRtMetadata() const { return last_submitted_rt_metadata_; }
    FVioCaptureRtMetadata PreviewCaptureRtMetadata(int width_override = 0, int height_override = 0) const;
    Uuid7 LookupActorIdByPickId(uint32_t pick_id) const;
    std::unordered_map<uint32_t, Uuid7> GetLastPickIdMap() const;

    FVioGpuSceneBuffer& GetGpuSceneBuffer() { return gpu_scene_; }
    const FVioGpuSceneBuffer& GetGpuSceneBuffer() const { return gpu_scene_; }
    uint64_t GetGpuClothStepCount() const {
        return device_ ? device_->GetGpuClothHairDiagnostics().cloth_steps : gpu_cloth_steps_;
    }
    uint64_t GetGpuGroomStepCount() const {
        return device_ ? device_->GetGpuClothHairDiagnostics().groom_steps : gpu_groom_steps_;
    }
    IRHIDevice::GpuClothHairSimDiagnostics GetGpuClothHairDiagnostics() const {
        return device_ ? device_->GetGpuClothHairDiagnostics() : IRHIDevice::GpuClothHairSimDiagnostics{};
    }
    void AttachWorld(UWorld* world);

    IRHIDevice* Device() const { return device_.get(); }
    const std::string& LastInitError() const { return last_init_error_; }
    int Width() const { return width_; }
    int Height() const { return height_; }
    float LastRequestedFovDeg() const { return last_requested_fov_deg_; }
    float LastEffectiveFovDeg() const { return last_effective_fov_deg_; }

private:
    std::unique_ptr<IRHIDevice> device_;
    std::string last_init_error_;
    FVioGpuSceneBuffer gpu_scene_;
    uint64_t gpu_cloth_steps_ = 0;
    uint64_t gpu_groom_steps_ = 0;
    Uuid7 bound_sim_world_id_ = Uuid7::Nil();
    int last_synced_ts_cvar_ = 1;
    int last_synced_prof_cvar_ = 0;
    float last_requested_fov_deg_ = 78.0f;
    float last_effective_fov_deg_ = 78.0f;
    float last_near_clip_cm_ = 2.0f;
    float last_far_clip_cm_ = 250000.0f;
    int width_ = 1280;
    int height_ = 720;
    uint64_t frame_id_ = 0u;
    FVioCaptureRtMetadata last_submitted_rt_metadata_{};
    std::vector<std::shared_ptr<IVioViewExtension>> view_extensions_;
    std::vector<FVioCustomSkinnedGeometryInput> pending_custom_skinned_inputs_;
    std::unordered_map<Uuid7, uint64_t> custom_skinned_asset_revs_;
};

} // namespace ooo
