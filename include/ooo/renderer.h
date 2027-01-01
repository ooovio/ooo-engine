#pragma once

#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ooo/vio_gpu_scene.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/HUD.h"

#include <memory>
#include <string>

namespace ooo {

class Renderer {
public:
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
    GpuRvtStats GetLastRvtStats() const;
    GpuRtStats GetLastRtStats() const;
    Uuid7 LookupActorIdByPickId(uint32_t pick_id) const;
    std::unordered_map<uint32_t, Uuid7> GetLastPickIdMap() const;

    FVioGpuSceneBuffer& GetGpuSceneBuffer() { return gpu_scene_; }
    const FVioGpuSceneBuffer& GetGpuSceneBuffer() const { return gpu_scene_; }
    uint64_t GetGpuClothStepCount() const { return gpu_cloth_steps_; }
    uint64_t GetGpuGroomStepCount() const { return gpu_groom_steps_; }

    IRHIDevice* Device() const { return device_.get(); }
    const std::string& LastInitError() const { return last_init_error_; }
    int Width() const { return width_; }
    int Height() const { return height_; }

private:
    std::unique_ptr<IRHIDevice> device_;
    std::string last_init_error_;
    FVioGpuSceneBuffer gpu_scene_;
    uint64_t gpu_cloth_steps_ = 0;
    uint64_t gpu_groom_steps_ = 0;
    int width_ = 1280;
    int height_ = 720;
};

} // namespace ooo
