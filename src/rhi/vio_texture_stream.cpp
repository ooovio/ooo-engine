#include "ooo/vio_texture_stream.h"

#include <algorithm>
#include <cmath>

namespace ooo {

FVioTextureStreamingPool::FVioTextureStreamingPool(uint64_t budget_mb)
    : budget_bytes_(std::max<uint64_t>(budget_mb, 1u) * 1024ULL * 1024ULL) {}

void FVioTextureStreamingPool::SetBudgetMB(uint64_t budget_mb) {
    std::lock_guard<std::mutex> lk(mutex_);
    const uint64_t new_budget = std::max<uint64_t>(budget_mb, 1u) * 1024ULL * 1024ULL;
    if (new_budget > budget_bytes_) {
        // Raising the budget unlocks immediate smooth promotions without waiting on old trim cooldowns
        for (auto& [id, e] : entries_) {
            e.last_trim_frame = 0u;
        }
    }
    budget_bytes_ = new_budget;
}

uint64_t FVioTextureStreamingPool::BudgetBytes() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return budget_bytes_;
}

int FVioTextureStreamingPool::MaxTrimmableTopMip(int full_width, int full_height, int full_mip_count) {
    if (full_mip_count <= 1) return 0;
    int max_top = 0;
    for (int m = 1; m < full_mip_count; ++m) {
        const int mw = std::max(1, full_width >> m);
        const int mh = std::max(1, full_height >> m);
        if (mw >= 16 || mh >= 16) max_top = m;
        else break;
    }
    return max_top;
}

uint64_t FVioTextureStreamingPool::EstimateBytesForTopMip(const FVioTextureStreamEntry& e, int top_mip) {
    const int clamped = std::clamp(top_mip, 0, std::max(0, e.full_mip_count - 1));
    if (clamped == 0 || e.full_gpu_bytes == 0u) return e.full_gpu_bytes;
    // Compute exact relative mip-chain area ratio (accounting for 4x4 block clamping on BCn formats)
    const int bw = e.compressed ? 4 : 1;
    uint64_t full_units = 0u;
    uint64_t tail_units = 0u;
    for (int m = 0; m < e.full_mip_count; ++m) {
        const uint64_t mw = static_cast<uint64_t>(std::max(1, e.full_width >> m));
        const uint64_t mh = static_cast<uint64_t>(std::max(1, e.full_height >> m));
        const uint64_t units = ((mw + static_cast<uint64_t>(bw) - 1u) / static_cast<uint64_t>(bw)) *
                               ((mh + static_cast<uint64_t>(bw) - 1u) / static_cast<uint64_t>(bw));
        full_units += units;
        if (m >= clamped) tail_units += units;
    }
    if (full_units == 0u) {
        const uint64_t shift = static_cast<uint64_t>(std::min(clamped * 2, 30));
        return std::max<uint64_t>(256u, e.full_gpu_bytes >> shift);
    }
    const double ratio = static_cast<double>(tail_units) / static_cast<double>(full_units);
    return std::max<uint64_t>(16u, static_cast<uint64_t>(std::llround(static_cast<double>(e.full_gpu_bytes) * ratio)));
}

int FVioTextureStreamingPool::ComputeDesiredMipLevel(float distance_cm, float object_radius_cm, int max_mips) {
    if (max_mips <= 1) return 0;
    const float eff_rad = std::max(object_radius_cm, 25.0f);
    const float ratio = std::max(distance_cm, 1.0f) / (eff_rad * 4.0f);
    if (ratio <= 1.0f) return 0;
    int mip = static_cast<int>(std::floor(std::log2(ratio)));
    return std::clamp(mip, 0, max_mips - 1);
}

int FVioTextureStreamingPool::ComputeDesiredTopMipFromScreenSize(float projected_px,
                                                                 int full_width, int full_height,
                                                                 int full_mip_count, int mip_bias) {
    if (full_mip_count <= 1) return 0;
    const int max_top = MaxTrimmableTopMip(full_width, full_height, full_mip_count);
    if (max_top <= 0) return 0;
    const float tex_dim = static_cast<float>(std::max(1, std::max(full_width, full_height)));
    const float eff_px = std::max(projected_px, 1.0f);
    // Conservative -1 mip headroom margin preserves crisp 16x anisotropic sampling on close/mid surfaces
    const float raw_mip = std::floor(std::log2(std::max(1.0f, tex_dim / eff_px))) - 1.0f + static_cast<float>(mip_bias);
    return std::clamp(static_cast<int>(raw_mip), 0, max_top);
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
    e.full_gpu_bytes = gpu_bytes;
    e.width = width;
    e.height = height;
    e.full_width = width;
    e.full_height = height;
    e.mip_count = std::max(1, mip_count);
    e.full_mip_count = std::max(1, mip_count);
    e.resident_top_mip = 0;
    e.desired_top_mip = 0;
    e.priority = 1.0f;
    e.over_budget_frames = 0u;
    e.hysteresis_counter = 0u;
    e.last_used_frame = current_frame;
    e.last_demand_frame = current_frame;
    e.last_trim_frame = 0u;
    e.compressed = compressed;
    e.promotable = true;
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

void FVioTextureStreamingPool::RecordTextureDemand(const Uuid7& texture_id, int desired_top_mip,
                                                   float priority, uint64_t current_frame) {
    if (!texture_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it == entries_.end()) return;
    auto& e = it->second;
    const int max_top = MaxTrimmableTopMip(e.full_width, e.full_height, e.full_mip_count);
    const int clamped_mip = std::clamp(desired_top_mip, 0, max_top);
    const float clamped_prio = std::max(priority, 0.0f);
    e.last_used_frame = current_frame;
    if (e.last_demand_frame != current_frame) {
        e.desired_top_mip = clamped_mip;
        e.priority = clamped_prio;
        e.last_demand_frame = current_frame;
    } else {
        // Minimum desired top mip across all visible draws referencing this texture wins (sharpest view)
        e.desired_top_mip = std::min(e.desired_top_mip, clamped_mip);
        e.priority = std::max(e.priority, clamped_prio);
    }
}

void FVioTextureStreamingPool::MarkTexturePromotable(const Uuid7& texture_id, bool promotable) {
    if (!texture_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it != entries_.end()) {
        it->second.promotable = promotable;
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
    eviction_count_ = 0;
    mip_trim_count_ = 0;
    mip_promote_count_ = 0;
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

uint32_t FVioTextureStreamingPool::EnforceBudgetWithMipTrimming(IRHIDevice* device, uint64_t current_frame,
                                                                bool mip_streaming_enabled,
                                                                uint32_t hysteresis_frames,
                                                                std::vector<Uuid7>* out_evicted_ids,
                                                                std::vector<Uuid7>* out_trimmed_ids) {
    if (!mip_streaming_enabled) {
        return EnforceBudget(device, current_frame, out_evicted_ids);
    }

    std::vector<Uuid7> to_evict;
    struct TrimPlan {
        Uuid7 id;
        uint32_t drop_mips = 0u;
    };
    std::vector<TrimPlan> trim_plans;

    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (resident_bytes_ <= budget_bytes_) {
            for (auto& [id, e] : entries_) {
                e.over_budget_frames = 0u;
                if (e.desired_top_mip <= e.resident_top_mip) {
                    e.hysteresis_counter = 0u;
                }
            }
            return 0u;
        }

        // Phase 1: Evict stale offscreen textures (unused for > 60 frames) first.
        std::vector<const FVioTextureStreamEntry*> stale;
        stale.reserve(entries_.size());
        for (const auto& [id, e] : entries_) {
            if (current_frame > e.last_used_frame + 60u) {
                stale.push_back(&e);
            }
        }
        std::sort(stale.begin(), stale.end(),
                  [](const FVioTextureStreamEntry* a, const FVioTextureStreamEntry* b) {
                      if (a->last_used_frame != b->last_used_frame) {
                          return a->last_used_frame < b->last_used_frame;
                      }
                      return a->gpu_bytes > b->gpu_bytes;
                  });
        for (const auto* c : stale) {
            if (resident_bytes_ <= budget_bytes_) break;
            to_evict.push_back(c->texture_id);
            resident_bytes_ -= std::min(resident_bytes_, c->gpu_bytes);
            entries_.erase(c->texture_id);
            eviction_count_++;
        }

        // Phase 2: Still over budget (including all-visible scenes) -> trim top mips on GPU!
        if (resident_bytes_ > budget_bytes_) {
            const uint32_t req_hyst = std::max<uint32_t>(1u, hysteresis_frames);
            struct Cand {
                Uuid7 id;
                int surplus = 0;
                float priority = 0.0f;
                uint64_t gpu_bytes = 0;
                int max_drop = 0;
            };
            std::vector<Cand> cands;
            cands.reserve(entries_.size());

            for (auto& [id, e] : entries_) {
                const int max_top = MaxTrimmableTopMip(e.full_width, e.full_height, e.full_mip_count);
                const int avail_drop = max_top - e.resident_top_mip;
                if (avail_drop <= 0) continue;

                e.over_budget_frames++;
                e.hysteresis_counter++;
                if (e.hysteresis_counter < req_hyst) continue;

                const int surplus = std::max(0, e.desired_top_mip - e.resident_top_mip);
                cands.push_back({id, surplus, e.priority, e.gpu_bytes, avail_drop});
            }

            // Sort: most over-detailed first (largest desired - resident), then lowest view-cone priority, then largest VRAM
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.surplus != b.surplus) return a.surplus > b.surplus;
                if (std::fabs(a.priority - b.priority) > 1e-4f) return a.priority < b.priority;
                return a.gpu_bytes > b.gpu_bytes;
            });

            uint64_t projected_bytes = resident_bytes_;
            std::vector<int> planned_drop(cands.size(), 0);
            std::vector<uint64_t> planned_bytes(cands.size(), 0u);
            for (size_t i = 0; i < cands.size(); ++i) {
                auto it = entries_.find(cands[i].id);
                planned_bytes[i] = (it != entries_.end()) ? it->second.gpu_bytes : 0u;
            }
            // Pass 2a: Trim over-detailed textures to desired_top_mip (or step by 1 mip if forced by budget)
            for (size_t i = 0; i < cands.size(); ++i) {
                if (projected_bytes <= budget_bytes_) break;
                const auto& c = cands[i];
                auto it = entries_.find(c.id);
                if (it == entries_.end()) continue;
                const auto& e = it->second;

                const int want_drop = (c.surplus > 0) ? std::min(c.surplus, c.max_drop) : 1;
                const uint64_t est_after = EstimateBytesForTopMip(e, e.resident_top_mip + want_drop);
                const uint64_t saved = (planned_bytes[i] > est_after) ? (planned_bytes[i] - est_after) : 0u;
                projected_bytes -= std::min(projected_bytes, saved);
                planned_drop[i] = want_drop;
                planned_bytes[i] = est_after;
            }
            // Pass 2b: Under severe budget pressure (>4x over budget), step down additional mip levels
            // evenly across candidates (lowest priority first) until projected_bytes converges under budget
            bool stepped = true;
            while (projected_bytes > budget_bytes_ && stepped) {
                stepped = false;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (projected_bytes <= budget_bytes_) break;
                    const auto& c = cands[i];
                    if (planned_drop[i] >= c.max_drop) continue;
                    auto it = entries_.find(c.id);
                    if (it == entries_.end()) continue;
                    const auto& e = it->second;
                    const int next_drop = planned_drop[i] + 1;
                    const uint64_t est_after = EstimateBytesForTopMip(e, e.resident_top_mip + next_drop);
                    const uint64_t saved = (planned_bytes[i] > est_after) ? (planned_bytes[i] - est_after) : 0u;
                    projected_bytes -= std::min(projected_bytes, saved);
                    planned_drop[i] = next_drop;
                    planned_bytes[i] = est_after;
                    stepped = true;
                }
            }
            for (size_t i = 0; i < cands.size(); ++i) {
                if (planned_drop[i] > 0) {
                    trim_plans.push_back({cands[i].id, static_cast<uint32_t>(planned_drop[i])});
                }
            }
        }
    }

    for (const auto& id : to_evict) {
        if (device) device->ReleaseTexture(id);
        if (out_evicted_ids) out_evicted_ids->push_back(id);
    }

    uint32_t trimmed_now = 0u;
    for (const auto& tp : trim_plans) {
        {
            // Stop immediately once actual GPU resident_bytes_ has converged under budget (prevents over-trimming!)
            std::lock_guard<std::mutex> lk(mutex_);
            if (resident_bytes_ <= budget_bytes_) break;
        }
        uint64_t actual_new_bytes = 0u;
        bool ok = false;
        uint32_t res_mips_after = 0u;
        if (device) {
            ok = device->TrimTextureTopMips(tp.id, tp.drop_mips, &actual_new_bytes);
            if (ok) {
                res_mips_after = device->GetTextureResidentMipCount(tp.id);
            }
        } else {
            ok = true;
        }
        if (!ok) continue;

        std::lock_guard<std::mutex> lk(mutex_);
        auto it = entries_.find(tp.id);
        if (it == entries_.end()) continue;
        auto& e = it->second;
        const int max_top = MaxTrimmableTopMip(e.full_width, e.full_height, e.full_mip_count);
        int new_top = std::min(max_top, e.resident_top_mip + static_cast<int>(tp.drop_mips));
        if (res_mips_after > 0u && static_cast<int>(res_mips_after) < e.full_mip_count) {
            new_top = std::clamp(e.full_mip_count - static_cast<int>(res_mips_after), 0, max_top);
        }
        const uint64_t new_bytes = (device && actual_new_bytes > 0u)
            ? actual_new_bytes : EstimateBytesForTopMip(e, new_top);

        resident_bytes_ -= std::min(resident_bytes_, e.gpu_bytes);
        e.gpu_bytes = new_bytes;
        resident_bytes_ += e.gpu_bytes;
        e.resident_top_mip = new_top;
        e.width = std::max(1, e.full_width >> new_top);
        e.height = std::max(1, e.full_height >> new_top);
        e.mip_count = std::max(1, e.full_mip_count - new_top);
        e.hysteresis_counter = 0u;
        e.last_trim_frame = current_frame;
        mip_trim_count_++;
        trimmed_now++;
        if (out_trimmed_ids) out_trimmed_ids->push_back(tp.id);
    }

    return static_cast<uint32_t>(to_evict.size()) + trimmed_now;
}

uint32_t FVioTextureStreamingPool::PlanMipPromotions(uint64_t current_frame, uint32_t max_uploads_per_frame,
                                                     std::vector<FVioMipPromotionRequest>& out_promotions,
                                                     uint32_t cooldown_frames) const {
    out_promotions.clear();
    if (max_uploads_per_frame == 0u) return 0u;

    std::lock_guard<std::mutex> lk(mutex_);
    if (resident_bytes_ >= budget_bytes_) return 0u;

    std::vector<FVioMipPromotionRequest> cands;
    for (const auto& [id, e] : entries_) {
        if (e.resident_top_mip <= 0 || !e.promotable) continue;
        if (e.last_demand_frame + 2u < current_frame) continue;
        if (e.desired_top_mip >= e.resident_top_mip) continue;
        if (e.last_trim_frame > 0u && current_frame <= e.last_trim_frame + cooldown_frames) continue;
        const int target_top = std::clamp(e.desired_top_mip, 0, e.resident_top_mip - 1);
        const uint64_t est_bytes = EstimateBytesForTopMip(e, target_top);
        cands.push_back({id, target_top, e.resident_top_mip, e.priority, est_bytes});
    }

    std::sort(cands.begin(), cands.end(), [](const FVioMipPromotionRequest& a, const FVioMipPromotionRequest& b) {
        if (std::fabs(a.priority - b.priority) > 1e-4f) return a.priority > b.priority;
        return (a.current_top_mip - a.target_top_mip) > (b.current_top_mip - b.target_top_mip);
    });

    uint64_t projected = resident_bytes_;
    for (const auto& c : cands) {
        if (out_promotions.size() >= max_uploads_per_frame) break;
        auto it = entries_.find(c.texture_id);
        if (it == entries_.end()) continue;
        const auto& e = it->second;
        int chosen_top = c.target_top_mip;
        uint64_t est_bytes = c.estimated_new_bytes;
        uint64_t delta = (est_bytes > e.gpu_bytes) ? (est_bytes - e.gpu_bytes) : 0u;
        // If jumping all the way to target_top exceeds budget, try stepping up gradually while still fitting!
        while (projected + delta > budget_bytes_ && chosen_top + 1 < e.resident_top_mip) {
            chosen_top++;
            est_bytes = EstimateBytesForTopMip(e, chosen_top);
            delta = (est_bytes > e.gpu_bytes) ? (est_bytes - e.gpu_bytes) : 0u;
        }
        if (projected + delta <= budget_bytes_) {
            projected += delta;
            FVioMipPromotionRequest req = c;
            req.target_top_mip = chosen_top;
            req.estimated_new_bytes = est_bytes;
            out_promotions.push_back(req);
        }
    }
    return static_cast<uint32_t>(out_promotions.size());
}

void FVioTextureStreamingPool::NotifyTexturePromoted(const Uuid7& texture_id, int new_top_mip, uint64_t new_gpu_bytes,
                                                     int new_width, int new_height, int new_mip_count,
                                                     uint64_t current_frame) {
    if (!texture_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it == entries_.end()) return;
    auto& e = it->second;
    resident_bytes_ -= std::min(resident_bytes_, e.gpu_bytes);
    e.gpu_bytes = new_gpu_bytes;
    resident_bytes_ += e.gpu_bytes;
    e.resident_top_mip = std::max(0, new_top_mip);
    e.width = std::max(1, new_width);
    e.height = std::max(1, new_height);
    e.mip_count = std::max(1, new_mip_count);
    e.last_used_frame = current_frame;
    e.last_trim_frame = 0u;
    e.hysteresis_counter = 0u;
    e.over_budget_frames = 0u;
    mip_promote_count_++;
}

bool FVioTextureStreamingPool::GetEntry(const Uuid7& texture_id, FVioTextureStreamEntry& out_entry) const {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = entries_.find(texture_id);
    if (it == entries_.end()) return false;
    out_entry = it->second;
    return true;
}

FVioTextureStreamStats FVioTextureStreamingPool::GetStats() const {
    std::lock_guard<std::mutex> lk(mutex_);
    FVioTextureStreamStats s{};
    s.budget_bytes = budget_bytes_;
    s.resident_bytes = resident_bytes_;
    s.resident_count = static_cast<uint32_t>(entries_.size());
    s.eviction_count = eviction_count_;
    s.mip_trim_count = mip_trim_count_;
    s.mip_promote_count = mip_promote_count_;
    for (const auto& [id, e] : entries_) {
        if (e.compressed) s.compressed_count++;
        if (e.resident_top_mip > 0) s.trimmed_texture_count++;
        if (e.full_gpu_bytes > e.gpu_bytes) s.saved_vram_bytes += (e.full_gpu_bytes - e.gpu_bytes);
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

} // namespace ooo
