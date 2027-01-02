#pragma once

#include "ooo/rhi.h"
#include "ooo/uuid7.h"
#include "ue/CoreMinimal.h"

#include <array>
#include <cstdint>
#include <vector>

namespace ooo {

struct FVioVsmClipmap {
    uint32_t level = 0;
    float half_extent_cm = 1500.0f;
    float page_world_size_cm = 0.0f;
    int64_t page_origin_x = 0;
    int64_t page_origin_y = 0;
    int64_t page_origin_z = 0;
    FVector snapped_center_ws = FVector::ZeroVector;
    GpuMat4 view_proj{};
    GpuMat4 inv_view_proj{};
};

struct FVioVsmDirtyPage {
    uint32_t clipmap_level = 0;
    uint32_t virtual_page_x = 0;
    uint32_t virtual_page_y = 0;
    uint32_t physical_page_x = 0;
    uint32_t physical_page_y = 0;
    GpuMat4 page_view_proj{};
};

struct FVioVsmStats {
    uint32_t total_physical_pages = 1024;
    uint32_t allocated_physical_pages = 0;
    uint32_t cached_clean_pages = 0;
    uint32_t dirty_pages_last_frame = 0;
    uint64_t total_evictions = 0;
    uint64_t total_invalidations = 0;
};

// Virtual Shadow Maps (VSM) clipmap page-table & physical shadow page pool manager.
// Virtual resolution: 16384x16384 per clipmap (128x128 pages of 128x128 texels) across 4 clipmaps,
// paged into a 4096x4096 physical shadow depth atlas (32x32 = 1024 physical pages).
class FVioVirtualShadowMap {
public:
    static constexpr uint32_t kVirtualRes = 16384;
    static constexpr uint32_t kPageSize = 128;
    static constexpr uint32_t kPagesPerAxis = 128;
    static constexpr uint32_t kPagesPerClipmap = kPagesPerAxis * kPagesPerAxis; // 16384
    static constexpr uint32_t kClipmapLevels = 4;
    static constexpr uint32_t kPhysicalAtlasRes = 4096;
    static constexpr uint32_t kPhysicalPagesPerAxis = kPhysicalAtlasRes / kPageSize; // 32
    static constexpr uint32_t kMaxPhysicalPages = kPhysicalPagesPerAxis * kPhysicalPagesPerAxis; // 1024

    static constexpr uint32_t kPageFlagResident  = 1u << 0u;
    static constexpr uint32_t kPageFlagDirty     = 1u << 1u;
    static constexpr uint32_t kPageFlagRequested = 1u << 2u;

    // Packed uint32_t page-table entry layout:
    //   bits 0..7:   physical_page_x (0..31)
    //   bits 8..15:  physical_page_y (0..31)
    //   bits 16..23: flags (kPageFlagResident | kPageFlagDirty | kPageFlagRequested)
    static constexpr uint32_t PackPageEntry(uint32_t phys_x, uint32_t phys_y, uint32_t flags) {
        return (phys_x & 0xFFu) |
               ((phys_y & 0xFFu) << 8u) |
               ((flags & 0xFFu) << 16u);
    }

    static constexpr uint32_t UnpackPhysX(uint32_t entry) { return entry & 0xFFu; }
    static constexpr uint32_t UnpackPhysY(uint32_t entry) { return (entry >> 8u) & 0xFFu; }
    static constexpr uint32_t UnpackFlags(uint32_t entry) { return (entry >> 16u) & 0xFFu; }
    static constexpr bool IsPageResident(uint32_t entry) { return (UnpackFlags(entry) & kPageFlagResident) != 0u; }
    static constexpr bool IsPageDirty(uint32_t entry) { return (UnpackFlags(entry) & kPageFlagDirty) != 0u; }
    static constexpr bool IsPageRequested(uint32_t entry) { return (UnpackFlags(entry) & kPageFlagRequested) != 0u; }

    Uuid7 VsmId;

    FVioVirtualShadowMap();

    // Recomputes texel/page-snapped clipmap orthographic projections and performs page-scroll invalidation.
    void UpdateClipmaps(const FVector& camera_pos, const FVector& sun_dir);

    // Allocates physical pages via LRU for requested virtual pages, returning ONLY dirty/unrendered pages.
    // Clean static resident pages are reused without re-rasterization.
    // Supports either flat per-page masks (kClipmapLevels * kPagesPerClipmap entries, non-zero = requested)
    // or packed 32-bit bitmasks (kClipmapLevels * kPagesPerClipmap / 32 entries).
    void ProcessPageRequests(const std::vector<uint32_t>& requested_masks,
                             uint64_t frame_index,
                             std::vector<FVioVsmDirtyPage>& out_pages_to_render,
                             uint32_t max_dirty_pages = 0u);

    // Marks resident pages overlapped by a moving/dynamic object's world AABB as dirty.
    void InvalidateRegion(const FBox& world_bounds);

    // Invalidates all cached shadow pages across all clipmap levels.
    void InvalidateAll();

    // Returns flat [kClipmapLevels * kPagesPerClipmap] page table ready for GPU upload.
    std::vector<uint32_t> GetPageTableData() const;
    const std::vector<uint32_t>& GetPageTableRef() const { return page_table_; }

    uint32_t GetPageEntry(uint32_t level, uint32_t vx, uint32_t vy) const;
    const FVioVsmClipmap& GetClipmap(uint32_t level) const;
    FVioVsmStats GetStats() const;

    GpuMat4 ComputePageViewProj(uint32_t level, uint32_t vx, uint32_t vy) const;
    static constexpr uint32_t FlatPageIndex(uint32_t level, uint32_t vx, uint32_t vy) {
        return level * kPagesPerClipmap + vy * kPagesPerAxis + vx;
    }

private:
    struct PhysicalPageSlot {
        uint32_t phys_x = 0;
        uint32_t phys_y = 0;
        bool occupied = false;
        uint32_t clipmap_level = 0;
        uint32_t virtual_x = 0;
        uint32_t virtual_y = 0;
        uint64_t last_used_frame = 0;
    };

    void FreeClipmapPages(uint32_t level);
    void ScrollClipmapPages(uint32_t level, int64_t delta_x, int64_t delta_y);
    uint32_t AllocatePhysicalPage(uint32_t level, uint32_t vx, uint32_t vy, uint64_t frame_index);

    std::array<FVioVsmClipmap, kClipmapLevels> clipmaps_{};
    std::vector<uint32_t> page_table_; // size = kClipmapLevels * kPagesPerClipmap
    std::array<PhysicalPageSlot, kMaxPhysicalPages> physical_pool_{};
    std::vector<uint32_t> free_physical_slots_;

    FVector prev_sun_dir_ = FVector::ZeroVector;
    bool initialized_ = false;
    uint32_t dirty_pages_last_frame_ = 0;
    uint64_t total_evictions_ = 0;
    uint64_t total_invalidations_ = 0;
};

} // namespace ooo
