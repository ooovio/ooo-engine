#pragma once

#include "ooo/rhi.h"
#include "ooo/uuid7.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ooo {

struct FVioTextureStreamEntry {
    Uuid7 texture_id;
    uint64_t gpu_bytes = 0;
    uint64_t full_gpu_bytes = 0;
    int width = 0;
    int height = 0;
    int full_width = 0;
    int full_height = 0;
    int mip_count = 1;
    int full_mip_count = 1;
    int resident_top_mip = 0;
    int desired_top_mip = 0;
    float priority = 0.0f;
    uint32_t over_budget_frames = 0;
    uint32_t hysteresis_counter = 0;
    uint64_t last_used_frame = 0;
    uint64_t last_demand_frame = 0;
    uint64_t last_trim_frame = 0;
    bool compressed = false;
    bool promotable = true;
};

struct FVioMipPromotionRequest {
    Uuid7 texture_id;
    int target_top_mip = 0;
    int current_top_mip = 0;
    float priority = 0.0f;
    uint64_t estimated_new_bytes = 0;
};

struct FVioTextureStreamStats {
    uint64_t budget_bytes = 0;
    uint64_t resident_bytes = 0;
    uint32_t resident_count = 0;
    uint32_t compressed_count = 0;
    uint64_t eviction_count = 0;
    uint32_t trimmed_texture_count = 0;
    uint64_t mip_trim_count = 0;
    uint64_t mip_promote_count = 0;
    uint64_t saved_vram_bytes = 0;
};

// UUIDv7-keyed LRU GPU texture residency manager with demand-driven mip trimming,
// hysteresis-guarded demotion/promotion, and strict VRAM budget enforcement.
class FVioTextureStreamingPool {
public:
    explicit FVioTextureStreamingPool(uint64_t budget_mb = 1024);

    void SetBudgetMB(uint64_t budget_mb);
    uint64_t BudgetBytes() const;

    // Computes ideal target mip level (0 = full res) given world distance & object radius.
    static int ComputeDesiredMipLevel(float distance_cm, float object_radius_cm, int max_mips);
    // Computes desired top mip from screen-space projected pixel size with a conservative -1 mip
    // headroom margin for 16x anisotropy so close/mid textures never blur or pop.
    static int ComputeDesiredTopMipFromScreenSize(float projected_px, int full_width, int full_height,
                                                  int full_mip_count, int mip_bias = 0);
    // Higher priority = keep resident / load sooner (favors near + in-view-cone textures).
    static float ComputeViewConePriority(float distance_cm, float cos_view_angle, float object_radius_cm);

    uint32_t UpdateBudgetedStep(IRHIDevice* device, uint64_t current_frame,
                                double max_step_ms,
                                std::vector<Uuid7>* out_evicted_ids = nullptr);
    double GetP99StepMs() const;

    void RegisterTexture(const Uuid7& texture_id, uint64_t gpu_bytes,
                         int width, int height, int mip_count,
                         uint64_t current_frame, bool compressed);
    void TouchTexture(const Uuid7& texture_id, uint64_t current_frame);
    void RecordTextureDemand(const Uuid7& texture_id, int desired_top_mip,
                             float priority, uint64_t current_frame);
    void MarkTexturePromotable(const Uuid7& texture_id, bool promotable);
    void RemoveTexture(const Uuid7& texture_id);
    void Clear();

    // Evicts least-recently-used textures (never evicting textures touched on current_frame)
    // until resident_bytes <= budget_bytes, releasing them from `device` when non-null.
    uint32_t EnforceBudget(IRHIDevice* device, uint64_t current_frame,
                           std::vector<Uuid7>* out_evicted_ids = nullptr);

    // Phase 4B: Evicts stale offscreen textures (>60 frames) first, then actively trims top mips
    // via `device->TrimTextureTopMips(...)` on lowest-priority / most over-detailed textures when
    // still over budget (even if all textures are currently visible on screen!).
    uint32_t EnforceBudgetWithMipTrimming(IRHIDevice* device, uint64_t current_frame,
                                          bool mip_streaming_enabled = true,
                                          uint32_t hysteresis_frames = 8u,
                                          std::vector<Uuid7>* out_evicted_ids = nullptr,
                                          std::vector<Uuid7>* out_trimmed_ids = nullptr);

    // Plans smooth per-frame mip promotions (up to `max_uploads_per_frame`) for trimmed textures
    // whose desired_top_mip moved closer to 0 and whose promotion fits within budget_bytes_.
    // Enforces `cooldown_frames` after a texture was trimmed (reset automatically when budget grows)
    // to eliminate trim<->promote oscillation under tight budgets.
    uint32_t PlanMipPromotions(uint64_t current_frame, uint32_t max_uploads_per_frame,
                               std::vector<FVioMipPromotionRequest>& out_promotions,
                               uint32_t cooldown_frames = 8u) const;

    // Updates pool state after caller finishes re-uploading promoted mip levels to the GPU.
    void NotifyTexturePromoted(const Uuid7& texture_id, int new_top_mip, uint64_t new_gpu_bytes,
                               int new_width, int new_height, int new_mip_count,
                               uint64_t current_frame);

    bool GetEntry(const Uuid7& texture_id, FVioTextureStreamEntry& out_entry) const;

    FVioTextureStreamStats GetStats() const;

private:
    static int MaxTrimmableTopMip(int full_width, int full_height, int full_mip_count);
    static uint64_t EstimateBytesForTopMip(const FVioTextureStreamEntry& e, int top_mip);

    mutable std::mutex mutex_;
    uint64_t budget_bytes_ = 1024ULL * 1024ULL * 1024ULL;
    uint64_t resident_bytes_ = 0;
    uint64_t eviction_count_ = 0;
    uint64_t mip_trim_count_ = 0;
    uint64_t mip_promote_count_ = 0;
    std::vector<double> step_ms_history_;
    std::unordered_map<Uuid7, FVioTextureStreamEntry> entries_;
};

} // namespace ooo
