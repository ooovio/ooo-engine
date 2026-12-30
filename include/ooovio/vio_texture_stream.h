#pragma once

#include "ooovio/rhi.h"
#include "ooovio/uuid7.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ooovio {

struct FVioTextureStreamEntry {
    Uuid7 texture_id;
    uint64_t gpu_bytes = 0;
    int width = 0;
    int height = 0;
    int mip_count = 1;
    uint64_t last_used_frame = 0;
    bool compressed = false;
};

struct FVioTextureStreamStats {
    uint64_t budget_bytes = 0;
    uint64_t resident_bytes = 0;
    uint32_t resident_count = 0;
    uint32_t compressed_count = 0;
    uint64_t eviction_count = 0;
};

// UUIDv7-keyed LRU GPU texture residency manager with distance-based mip targeting
// and automatic VRAM budget enforcement.
class FVioTextureStreamingPool {
public:
    explicit FVioTextureStreamingPool(uint64_t budget_mb = 1024);

    void SetBudgetMB(uint64_t budget_mb);
    uint64_t BudgetBytes() const;

    // Computes ideal target mip level (0 = full res) given world distance & object radius.
    static int ComputeDesiredMipLevel(float distance_cm, float object_radius_cm, int max_mips);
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
    void RemoveTexture(const Uuid7& texture_id);
    void Clear();

    // Evicts least-recently-used textures (never evicting textures touched on current_frame)
    // until resident_bytes <= budget_bytes, releasing them from `device` when non-null.
    uint32_t EnforceBudget(IRHIDevice* device, uint64_t current_frame,
                           std::vector<Uuid7>* out_evicted_ids = nullptr);

    FVioTextureStreamStats GetStats() const;

private:
    mutable std::mutex mutex_;
    uint64_t budget_bytes_ = 1024ULL * 1024ULL * 1024ULL;
    uint64_t resident_bytes_ = 0;
    uint64_t eviction_count_ = 0;
    std::vector<double> step_ms_history_;
    std::unordered_map<Uuid7, FVioTextureStreamEntry> entries_;
};

} // namespace ooovio
