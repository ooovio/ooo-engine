#pragma once

#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ooo/vio_gpu_scene.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/HUD.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

namespace ooo {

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
    int width_ = 1280;
    int height_ = 720;
};

} // namespace ooo
