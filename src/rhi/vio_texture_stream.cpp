#include "ooovio/vio_texture_stream.h"

#include <algorithm>
#include <cmath>

namespace ooovio {

FVioTextureStreamingPool::FVioTextureStreamingPool(uint64_t budget_mb)
    : budget_bytes_(std::max<uint64_t>(budget_mb, 1u) * 1024ULL * 1024ULL) {}

void FVioTextureStreamingPool::SetBudgetMB(uint64_t budget_mb) {
    std::lock_guard<std::mutex> lk(mutex_);
    budget_bytes_ = std::max<uint64_t>(budget_mb, 1u) * 1024ULL * 1024ULL;
}

uint64_t FVioTextureStreamingPool::BudgetBytes() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return budget_bytes_;
}

int FVioTextureStreamingPool::ComputeDesiredMipLevel(float distance_cm, float object_radius_cm, int max_mips) {
    if (max_mips <= 1) return 0;
    const float eff_rad = std::max(object_radius_cm, 25.0f);
    const float ratio = std::max(distance_cm, 1.0f) / (eff_rad * 4.0f);
    if (ratio <= 1.0f) return 0;
    int mip = static_cast<int>(std::floor(std::log2(ratio)));
    return std::clamp(mip, 0, max_mips - 1);
}

void FVioTextureStreamingPool::RegisterTexture(const Uuid7& texture_id, uint64_t gpu_bytes,
                                               int width, int height, int mip_count,
                                               uint64_t current_frame, bool compressed) {
    if (!texture_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it != entries_.end()) {
        resident_bytes_ -= std::min(resident_bytes_, it->second.gpu_bytes);
    }
    FVioTextureStreamEntry e{};
    e.texture_id = texture_id;
    e.gpu_bytes = gpu_bytes;
    e.width = width;
    e.height = height;
    e.mip_count = std::max(1, mip_count);
    e.last_used_frame = current_frame;
    e.compressed = compressed;
    entries_[texture_id] = e;
    resident_bytes_ += gpu_bytes;
}

void FVioTextureStreamingPool::TouchTexture(const Uuid7& texture_id, uint64_t current_frame) {
    if (!texture_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it != entries_.end()) {
        it->second.last_used_frame = current_frame;
    }
}

void FVioTextureStreamingPool::RemoveTexture(const Uuid7& texture_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it != entries_.end()) {
        resident_bytes_ -= std::min(resident_bytes_, it->second.gpu_bytes);
        entries_.erase(it);
    }
}

void FVioTextureStreamingPool::Clear() {
    std::lock_guard<std::mutex> lk(mutex_);
    entries_.clear();
    resident_bytes_ = 0;
}

uint32_t FVioTextureStreamingPool::EnforceBudget(IRHIDevice* device, uint64_t current_frame,
                                                 std::vector<Uuid7>* out_evicted_ids) {
    std::vector<Uuid7> to_evict;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (resident_bytes_ <= budget_bytes_) return 0;

        std::vector<const FVioTextureStreamEntry*> candidates;
        candidates.reserve(entries_.size());
        for (const auto& [id, e] : entries_) {
            if (e.last_used_frame < current_frame) {
                candidates.push_back(&e);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const FVioTextureStreamEntry* a, const FVioTextureStreamEntry* b) {
                      if (a->last_used_frame != b->last_used_frame) {
                          return a->last_used_frame < b->last_used_frame;
                      }
                      return a->gpu_bytes > b->gpu_bytes;
                  });

        for (const auto* c : candidates) {
            if (resident_bytes_ <= budget_bytes_) break;
            to_evict.push_back(c->texture_id);
            resident_bytes_ -= std::min(resident_bytes_, c->gpu_bytes);
            entries_.erase(c->texture_id);
            eviction_count_++;
        }
    }

    for (const auto& id : to_evict) {
        if (device) device->ReleaseTexture(id);
        if (out_evicted_ids) out_evicted_ids->push_back(id);
    }
    return static_cast<uint32_t>(to_evict.size());
}

FVioTextureStreamStats FVioTextureStreamingPool::GetStats() const {
    std::lock_guard<std::mutex> lk(mutex_);
    FVioTextureStreamStats s{};
    s.budget_bytes = budget_bytes_;
    s.resident_bytes = resident_bytes_;
    s.resident_count = static_cast<uint32_t>(entries_.size());
    s.eviction_count = eviction_count_;
    for (const auto& [id, e] : entries_) {
        if (e.compressed) s.compressed_count++;
    }
    return s;
}

float FVioTextureStreamingPool::ComputeViewConePriority(float distance_cm, float cos_view_angle, float object_radius_cm) {
    const float eff_rad = std::max(object_radius_cm, 10.0f);
    const float eff_dist = std::max(distance_cm, 1.0f);
    const float cone_boost = 1.0f + 1.25f * std::max(0.0f, cos_view_angle);
    return (eff_rad * cone_boost) / eff_dist;
}

uint32_t FVioTextureStreamingPool::UpdateBudgetedStep(IRHIDevice* device, uint64_t current_frame,
                                                      double max_step_ms,
                                                      std::vector<Uuid7>* out_evicted_ids) {
    const double t0 = FPlatformTime::Seconds();
    const double eff_budget = std::max(0.05, max_step_ms);
    std::vector<Uuid7> to_evict;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (resident_bytes_ > budget_bytes_) {
            std::vector<const FVioTextureStreamEntry*> candidates;
            candidates.reserve(entries_.size());
            for (const auto& [id, e] : entries_) {
                if (e.last_used_frame < current_frame) candidates.push_back(&e);
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const FVioTextureStreamEntry* a, const FVioTextureStreamEntry* b) {
                          if (a->last_used_frame != b->last_used_frame) return a->last_used_frame < b->last_used_frame;
                          return a->gpu_bytes > b->gpu_bytes;
                      });
            for (const auto* c : candidates) {
                if (resident_bytes_ <= budget_bytes_) break;
                if (!to_evict.empty() && ((FPlatformTime::Seconds() - t0) * 1000.0) >= eff_budget) break;
                to_evict.push_back(c->texture_id);
                resident_bytes_ -= std::min(resident_bytes_, c->gpu_bytes);
                entries_.erase(c->texture_id);
                eviction_count_++;
            }
        }
    }
    for (const auto& id : to_evict) {
        if (device) device->ReleaseTexture(id);
        if (out_evicted_ids) out_evicted_ids->push_back(id);
    }
    const double step_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        step_ms_history_.push_back(step_ms);
        if (step_ms_history_.size() > 256u) step_ms_history_.erase(step_ms_history_.begin());
    }
    return static_cast<uint32_t>(to_evict.size());
}

double FVioTextureStreamingPool::GetP99StepMs() const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (step_ms_history_.empty()) return 0.0;
    std::vector<double> sorted = step_ms_history_;
    std::sort(sorted.begin(), sorted.end());
    size_t idx = static_cast<size_t>(std::min<double>(static_cast<double>(sorted.size() - 1u),
                                                      std::ceil(static_cast<double>(sorted.size()) * 0.99) - 1.0));
    return sorted[idx];
}

} // namespace ooovio
