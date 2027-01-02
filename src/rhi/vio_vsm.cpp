#include "ooo/vio_vsm.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace ooo {

namespace {

constexpr float kDefaultClipmapExtents[FVioVirtualShadowMap::kClipmapLevels] = {
    1500.0f,
    4500.0f,
    14000.0f,
    42000.0f
};

inline void TransformPoint(const GpuMat4& m, double x, double y, double z,
                           float& out_nx, float& out_ny, float& out_nz) {
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    const float fz = static_cast<float>(z);
    const float cx = m.m[0] * fx + m.m[4] * fy + m.m[8]  * fz + m.m[12];
    const float cy = m.m[1] * fx + m.m[5] * fy + m.m[9]  * fz + m.m[13];
    const float cz = m.m[2] * fx + m.m[6] * fy + m.m[10] * fz + m.m[14];
    const float cw = m.m[3] * fx + m.m[7] * fy + m.m[11] * fz + m.m[15];
    const float inv_w = (std::fabs(cw) > 1e-6f) ? (1.0f / cw) : 1.0f;
    out_nx = cx * inv_w;
    out_ny = cy * inv_w;
    out_nz = cz * inv_w;
}

} // namespace

FVioVirtualShadowMap::FVioVirtualShadowMap()
    : VsmId(Uuid7::New()),
      page_table_(static_cast<size_t>(kClipmapLevels) * kPagesPerClipmap, 0u) {
    for (uint32_t lvl = 0; lvl < kClipmapLevels; ++lvl) {
        clipmaps_[lvl].level = lvl;
        clipmaps_[lvl].half_extent_cm = kDefaultClipmapExtents[lvl];
        clipmaps_[lvl].page_world_size_cm = (2.0f * kDefaultClipmapExtents[lvl]) / static_cast<float>(kPagesPerAxis);
    }

    free_physical_slots_.reserve(kMaxPhysicalPages);
    for (uint32_t i = 0; i < kMaxPhysicalPages; ++i) {
        physical_pool_[i].phys_x = i % kPhysicalPagesPerAxis;
        physical_pool_[i].phys_y = i / kPhysicalPagesPerAxis;
        physical_pool_[i].occupied = false;
        physical_pool_[i].last_used_frame = 0;
        free_physical_slots_.push_back(kMaxPhysicalPages - 1u - i);
    }
}

void FVioVirtualShadowMap::FreeClipmapPages(uint32_t level) {
    if (level >= kClipmapLevels) return;
    for (uint32_t slot = 0; slot < kMaxPhysicalPages; ++slot) {
        auto& s = physical_pool_[slot];
        if (!s.occupied || s.clipmap_level != level) continue;
        const uint32_t flat = FlatPageIndex(level, s.virtual_x, s.virtual_y);
        if (flat < page_table_.size()) {
            page_table_[flat] = 0u;
        }
        s.occupied = false;
        s.last_used_frame = 0;
        free_physical_slots_.push_back(slot);
        ++total_invalidations_;
    }
}

void FVioVirtualShadowMap::ScrollClipmapPages(uint32_t level, int64_t delta_x, int64_t delta_y) {
    if (level >= kClipmapLevels || (delta_x == 0 && delta_y == 0)) return;
    if (std::llabs(delta_x) >= static_cast<int64_t>(kPagesPerAxis) ||
        std::llabs(delta_y) >= static_cast<int64_t>(kPagesPerAxis)) {
        FreeClipmapPages(level);
        return;
    }

    struct MovedPage {
        uint32_t slot;
        uint32_t new_vx;
        uint32_t new_vy;
        uint32_t entry;
    };
    MovedPage moved[kMaxPhysicalPages];
    uint32_t moved_count = 0u;

    // Coordinate mapping:
    //   +light_right corresponds to +ndc_x -> +u -> +vx, so shifting origin by +delta_x moves old pages by -delta_x.
    //   +light_up    corresponds to +ndc_y -> -v -> -vy, so shifting origin by +delta_y moves old pages by +delta_y.
    for (uint32_t slot = 0; slot < kMaxPhysicalPages; ++slot) {
        auto& s = physical_pool_[slot];
        if (!s.occupied || s.clipmap_level != level) continue;

        const uint32_t old_flat = FlatPageIndex(level, s.virtual_x, s.virtual_y);
        const uint32_t entry = page_table_[old_flat];
        page_table_[old_flat] = 0u;

        const int64_t new_vx = static_cast<int64_t>(s.virtual_x) - delta_x;
        const int64_t new_vy = static_cast<int64_t>(s.virtual_y) + delta_y;
        if (IsPageResident(entry) &&
            new_vx >= 0 && new_vx < static_cast<int64_t>(kPagesPerAxis) &&
            new_vy >= 0 && new_vy < static_cast<int64_t>(kPagesPerAxis)) {
            moved[moved_count++] = {slot, static_cast<uint32_t>(new_vx), static_cast<uint32_t>(new_vy), entry};
        } else {
            // Scrolled off clipmap border -> free physical tile
            s.occupied = false;
            s.last_used_frame = 0;
            free_physical_slots_.push_back(slot);
            ++total_invalidations_;
        }
    }

    for (uint32_t i = 0; i < moved_count; ++i) {
        const auto& m = moved[i];
        page_table_[FlatPageIndex(level, m.new_vx, m.new_vy)] = m.entry;
        physical_pool_[m.slot].virtual_x = m.new_vx;
        physical_pool_[m.slot].virtual_y = m.new_vy;
    }
}

void FVioVirtualShadowMap::UpdateClipmaps(const FVector& camera_pos, const FVector& sun_dir) {
    FVector sun = sun_dir.GetSafeNormal();
    if (sun.SizeSquared() < 1e-6) {
        sun = FVector(0.32, 0.42, 0.85).GetSafeNormal();
    }

    // If directional light rotated, all light-space cached pages are invalid
    if (initialized_ && FVector::DotProduct(sun, prev_sun_dir_) < 0.99999) {
        InvalidateAll();
        initialized_ = false;
    }

    // Orthonormal light basis matching MakeLookAtMatrixZUp(eye, target, UpVector)
    const FVector fwd = (-sun).GetSafeNormal();
    const FVector ref_up = (std::fabs(FVector::DotProduct(fwd, FVector::UpVector)) > 0.99)
                               ? FVector(0.0, 1.0, 0.0)
                               : FVector::UpVector;
    const FVector light_right = FVector::CrossProduct(ref_up, fwd).GetSafeNormal();
    const FVector light_up = FVector::CrossProduct(fwd, light_right).GetSafeNormal();

    const double cam_x = FVector::DotProduct(camera_pos, light_right);
    const double cam_y = FVector::DotProduct(camera_pos, light_up);
    const double cam_z = FVector::DotProduct(camera_pos, fwd);

    for (uint32_t lvl = 0; lvl < kClipmapLevels; ++lvl) {
        auto& cm = clipmaps_[lvl];
        const double page_size_ws = (2.0 * static_cast<double>(cm.half_extent_cm)) / static_cast<double>(kPagesPerAxis);
        cm.page_world_size_cm = static_cast<float>(page_size_ws);

        const int64_t new_origin_x = static_cast<int64_t>(std::floor(cam_x / page_size_ws));
        const int64_t new_origin_y = static_cast<int64_t>(std::floor(cam_y / page_size_ws));

        const double depth_half = std::max(static_cast<double>(cm.half_extent_cm) * 2.5, 10000.0);
        const double z_snap = depth_half * 0.5;
        int64_t new_origin_z = cm.page_origin_z;
        if (!initialized_) {
            new_origin_z = static_cast<int64_t>(std::llround(cam_z / z_snap));
        } else {
            const double cur_snapped_z = static_cast<double>(cm.page_origin_z) * z_snap;
            if (std::fabs(cam_z - cur_snapped_z) > depth_half * 0.45) {
                new_origin_z = static_cast<int64_t>(std::llround(cam_z / z_snap));
            }
        }

        if (initialized_) {
            if (new_origin_z != cm.page_origin_z) {
                FreeClipmapPages(lvl);
            } else {
                const int64_t dx = new_origin_x - cm.page_origin_x;
                const int64_t dy = new_origin_y - cm.page_origin_y;
                if (dx != 0 || dy != 0) {
                    ScrollClipmapPages(lvl, dx, dy);
                }
            }
        }

        cm.page_origin_x = new_origin_x;
        cm.page_origin_y = new_origin_y;
        cm.page_origin_z = new_origin_z;

        // Snap clipmap center to exact virtual page boundaries (guarantees zero texel shimmer and zero Z-drift!)
        const double snapped_x = static_cast<double>(new_origin_x) * page_size_ws;
        const double snapped_y = static_cast<double>(new_origin_y) * page_size_ws;
        const double snapped_z = static_cast<double>(new_origin_z) * z_snap;
        cm.snapped_center_ws = light_right * snapped_x + light_up * snapped_y + fwd * snapped_z;

        const FVector light_eye = cm.snapped_center_ws + sun * depth_half;
        const GpuMat4 view = MakeLookAtMatrixZUp(light_eye, cm.snapped_center_ws, FVector::UpVector);
        const GpuMat4 proj = MakeOrthoMatrixZUp(cm.half_extent_cm, 10.0f, static_cast<float>(depth_half * 2.0));
        cm.view_proj = MultiplyMat4(proj, view);
        cm.inv_view_proj = InvertMat4(cm.view_proj);
    }

    prev_sun_dir_ = sun;
    initialized_ = true;
}

GpuMat4 FVioVirtualShadowMap::ComputePageViewProj(uint32_t level, uint32_t vx, uint32_t vy) const {
    // Sub-frustum scale+translate mapping virtual page (vx, vy) NDC box to [-1, 1]^2
    GpuMat4 crop{};
    const float s = static_cast<float>(kPagesPerAxis);
    crop.m[0]  = s;
    crop.m[5]  = s;
    crop.m[10] = 1.0f;
    crop.m[15] = 1.0f;
    crop.m[12] = (s - 1.0f) - 2.0f * static_cast<float>(vx);
    crop.m[13] = 2.0f * static_cast<float>(vy) - (s - 1.0f);
    return MultiplyMat4(crop, clipmaps_[level].view_proj);
}

uint32_t FVioVirtualShadowMap::AllocatePhysicalPage(uint32_t level, uint32_t vx, uint32_t vy, uint64_t frame_index) {
    uint32_t slot_idx = 0;
    if (!free_physical_slots_.empty()) {
        slot_idx = free_physical_slots_.back();
        free_physical_slots_.pop_back();
    } else {
        // LRU eviction: find occupied physical slot with smallest last_used_frame
        uint64_t oldest_frame = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0; i < kMaxPhysicalPages; ++i) {
            if (physical_pool_[i].last_used_frame < oldest_frame) {
                oldest_frame = physical_pool_[i].last_used_frame;
                slot_idx = i;
            }
        }
        const auto& evicted = physical_pool_[slot_idx];
        if (evicted.occupied) {
            const uint32_t old_flat = FlatPageIndex(evicted.clipmap_level, evicted.virtual_x, evicted.virtual_y);
            if (old_flat < page_table_.size()) {
                page_table_[old_flat] = 0u;
            }
            ++total_evictions_;
        }
    }

    auto& slot = physical_pool_[slot_idx];
    slot.occupied = true;
    slot.clipmap_level = level;
    slot.virtual_x = vx;
    slot.virtual_y = vy;
    slot.last_used_frame = frame_index;
    return slot_idx;
}

void FVioVirtualShadowMap::ProcessPageRequests(const std::vector<uint32_t>& requested_masks,
                                               uint64_t frame_index,
                                               std::vector<FVioVsmDirtyPage>& out_pages_to_render,
                                               uint32_t max_dirty_pages) {
    out_pages_to_render.clear();
    const uint32_t total_pages = kClipmapLevels * kPagesPerClipmap;

    // Clear previous frame's Requested bit ONLY on resident physical pages (<= 1024 slots instead of 65536 table scan)
    for (const auto& slot : physical_pool_) {
        if (slot.occupied) {
            const uint32_t flat = FlatPageIndex(slot.clipmap_level, slot.virtual_x, slot.virtual_y);
            page_table_[flat] &= ~(kPageFlagRequested << 16u);
        }
    }

    const bool is_packed_bitmask = (requested_masks.size() == total_pages / 32u);

    auto handleRequestedPage = [&](uint32_t flat_idx) {
        const uint32_t level = flat_idx / kPagesPerClipmap;
        const uint32_t rem = flat_idx % kPagesPerClipmap;
        const uint32_t vy = rem / kPagesPerAxis;
        const uint32_t vx = rem % kPagesPerAxis;

        uint32_t entry = page_table_[flat_idx];
        if (IsPageResident(entry)) {
            const uint32_t px = UnpackPhysX(entry);
            const uint32_t py = UnpackPhysY(entry);
            const uint32_t slot = py * kPhysicalPagesPerAxis + px;
            if (slot < kMaxPhysicalPages) {
                physical_pool_[slot].last_used_frame = frame_index;
            }
            if (IsPageDirty(entry)) {
                if (max_dirty_pages > 0u && out_pages_to_render.size() >= max_dirty_pages) {
                    // Evict stale dirty page so GPU cleanly falls back to CSM until page budget allows re-rasterization
                    page_table_[flat_idx] = 0u;
                    if (slot < kMaxPhysicalPages && physical_pool_[slot].occupied) {
                        physical_pool_[slot].occupied = false;
                        physical_pool_[slot].last_used_frame = 0;
                        free_physical_slots_.push_back(slot);
                    }
                    return;
                }
                // Re-rasterize dirty page in place into its existing physical tile
                page_table_[flat_idx] = PackPageEntry(px, py, kPageFlagResident | kPageFlagRequested);
                FVioVsmDirtyPage dp;
                dp.clipmap_level = level;
                dp.virtual_page_x = vx;
                dp.virtual_page_y = vy;
                dp.physical_page_x = px;
                dp.physical_page_y = py;
                dp.page_view_proj = ComputePageViewProj(level, vx, vy);
                out_pages_to_render.push_back(dp);
            } else {
                // Clean cached page: keep resident, mark requested, skip rendering!
                page_table_[flat_idx] = PackPageEntry(px, py, kPageFlagResident | kPageFlagRequested);
            }
        } else {
            if (max_dirty_pages > 0u && out_pages_to_render.size() >= max_dirty_pages) {
                // Leave overflow pages non-resident so GPU cleanly falls back to CSM
                return;
            }
            // Allocate physical tile via LRU and schedule rasterization
            const uint32_t slot = AllocatePhysicalPage(level, vx, vy, frame_index);
            const uint32_t px = physical_pool_[slot].phys_x;
            const uint32_t py = physical_pool_[slot].phys_y;
            page_table_[flat_idx] = PackPageEntry(px, py, kPageFlagResident | kPageFlagRequested);

            FVioVsmDirtyPage dp;
            dp.clipmap_level = level;
            dp.virtual_page_x = vx;
            dp.virtual_page_y = vy;
            dp.physical_page_x = px;
            dp.physical_page_y = py;
            dp.page_view_proj = ComputePageViewProj(level, vx, vy);
            out_pages_to_render.push_back(dp);
        }
    };

    if (is_packed_bitmask) {
        for (uint32_t word_idx = 0; word_idx < requested_masks.size(); ++word_idx) {
            uint32_t word = requested_masks[word_idx];
            while (word != 0u) {
                uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                handleRequestedPage(word_idx * 32u + bit);
                word &= (word - 1u);
            }
        }
    } else {
        const uint32_t count = std::min(static_cast<uint32_t>(requested_masks.size()), total_pages);
        const uint32_t* __restrict req = requested_masks.data();
        uint32_t i = 0u;
        for (; i + 8u <= count; i += 8u) {
            const uint32_t any = req[i] | req[i + 1u] | req[i + 2u] | req[i + 3u] |
                                 req[i + 4u] | req[i + 5u] | req[i + 6u] | req[i + 7u];
            if (any == 0u) continue;
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (req[i + j] != 0u) {
                    handleRequestedPage(i + j);
                }
            }
        }
        for (; i < count; ++i) {
            if (req[i] != 0u) {
                handleRequestedPage(i);
            }
        }
    }

    dirty_pages_last_frame_ = static_cast<uint32_t>(out_pages_to_render.size());
}

void FVioVirtualShadowMap::InvalidateRegion(const FBox& world_bounds) {
    if (!initialized_ || !world_bounds.IsValid) return;

    const double xs[2] = {world_bounds.Min.X, world_bounds.Max.X};
    const double ys[2] = {world_bounds.Min.Y, world_bounds.Max.Y};
    const double zs[2] = {world_bounds.Min.Z, world_bounds.Max.Z};

    for (uint32_t lvl = 0; lvl < kClipmapLevels; ++lvl) {
        float min_u = 1e9f, max_u = -1e9f;
        float min_v = 1e9f, max_v = -1e9f;
        for (int ix = 0; ix < 2; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int iz = 0; iz < 2; ++iz) {
                    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                    TransformPoint(clipmaps_[lvl].view_proj, xs[ix], ys[iy], zs[iz], nx, ny, nz);
                    const float u = nx * 0.5f + 0.5f;
                    const float v = 0.5f - ny * 0.5f;
                    min_u = std::min(min_u, u);
                    max_u = std::max(max_u, u);
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }
            }
        }
        if (max_u < 0.0f || min_u > 1.0f || max_v < 0.0f || min_v > 1.0f) continue;

        // Issue #133: Pad by 2 virtual texels so 9-tap PCF filters across page borders never sample stale silhouettes.
        const float pad = 2.0f / static_cast<float>(kVirtualRes);
        const float pad_min_u = min_u - pad;
        const float pad_max_u = max_u + pad;
        const float pad_min_v = min_v - pad;
        const float pad_max_v = max_v + pad;

        const uint32_t px0 = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::floor(pad_min_u * static_cast<float>(kPagesPerAxis))), 0, static_cast<int>(kPagesPerAxis - 1u)));
        const uint32_t px1 = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::floor(pad_max_u * static_cast<float>(kPagesPerAxis))), 0, static_cast<int>(kPagesPerAxis - 1u)));
        const uint32_t py0 = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::floor(pad_min_v * static_cast<float>(kPagesPerAxis))), 0, static_cast<int>(kPagesPerAxis - 1u)));
        const uint32_t py1 = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::floor(pad_max_v * static_cast<float>(kPagesPerAxis))), 0, static_cast<int>(kPagesPerAxis - 1u)));

        const size_t base = static_cast<size_t>(lvl) * kPagesPerClipmap;
        for (uint32_t py = py0; py <= py1; ++py) {
            for (uint32_t px = px0; px <= px1; ++px) {
                uint32_t& entry = page_table_[base + py * kPagesPerAxis + px];
                if (IsPageResident(entry) && !IsPageDirty(entry)) {
                    entry |= (kPageFlagDirty << 16u);
                    ++total_invalidations_;
                }
            }
        }
    }
}

void FVioVirtualShadowMap::InvalidateAll() {
    for (const auto& slot : physical_pool_) {
        if (!slot.occupied) continue;
        const uint32_t flat = FlatPageIndex(slot.clipmap_level, slot.virtual_x, slot.virtual_y);
        uint32_t& entry = page_table_[flat];
        if (IsPageResident(entry) && !IsPageDirty(entry)) {
            entry |= (kPageFlagDirty << 16u);
            ++total_invalidations_;
        }
    }
}

std::vector<uint32_t> FVioVirtualShadowMap::GetPageTableData() const {
    return page_table_;
}

uint32_t FVioVirtualShadowMap::GetPageEntry(uint32_t level, uint32_t vx, uint32_t vy) const {
    if (level >= kClipmapLevels || vx >= kPagesPerAxis || vy >= kPagesPerAxis) return 0u;
    return page_table_[FlatPageIndex(level, vx, vy)];
}

const FVioVsmClipmap& FVioVirtualShadowMap::GetClipmap(uint32_t level) const {
    return clipmaps_[std::min(level, kClipmapLevels - 1u)];
}

FVioVsmStats FVioVirtualShadowMap::GetStats() const {
    FVioVsmStats s;
    s.total_physical_pages = kMaxPhysicalPages;
    s.dirty_pages_last_frame = dirty_pages_last_frame_;
    s.total_evictions = total_evictions_;
    s.total_invalidations = total_invalidations_;

    uint32_t alloc_cnt = 0;
    uint32_t clean_cnt = 0;
    for (const auto& slot : physical_pool_) {
        if (slot.occupied) {
            ++alloc_cnt;
            const uint32_t entry = page_table_[FlatPageIndex(slot.clipmap_level, slot.virtual_x, slot.virtual_y)];
            if (IsPageResident(entry) && !IsPageDirty(entry)) ++clean_cnt;
        }
    }
    s.allocated_physical_pages = alloc_cnt;
    s.cached_clean_pages = clean_cnt;
    return s;
}

} // namespace ooo
