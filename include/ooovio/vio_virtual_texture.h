#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ooovio {

struct FVioVirtualTextureDesc {
    Uuid7 vt_id;
    uint32_t virtual_width = 4096;
    uint32_t virtual_height = 4096;
    uint32_t tile_size = 128;
    uint32_t mip_count = 1;
    bool is_runtime_vt = false;
};

struct FVioVirtualTileKey {
    Uuid7 vt_id;
    uint32_t mip = 0;
    uint32_t tile_x = 0;
    uint32_t tile_y = 0;

    bool operator==(const FVioVirtualTileKey& o) const {
        return vt_id == o.vt_id && mip == o.mip && tile_x == o.tile_x && tile_y == o.tile_y;
    }
};

struct FVioVirtualTileKeyHash {
    size_t operator()(const FVioVirtualTileKey& k) const noexcept {
        uint64_t h = k.vt_id.Hash();
        h ^= (static_cast<uint64_t>(k.mip) * 0x9E3779B97F4A7C15ULL);
        h ^= (static_cast<uint64_t>(k.tile_x) << 32) | static_cast<uint64_t>(k.tile_y);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct FVioVirtualTileFeedback {
    Uuid7 vt_id;
    uint32_t mip = 0;
    uint32_t tile_x = 0;
    uint32_t tile_y = 0;
    uint64_t frame_index = 0;
};

struct FVioVirtualTextureStats {
    uint32_t physical_tiles_x = 32;
    uint32_t physical_tiles_y = 32;
    uint32_t tile_size = 128;
    uint32_t total_physical_tiles = 1024;
    uint32_t used_physical_tiles = 0;
    uint32_t registered_vt_count = 0;
    uint32_t pending_request_count = 0;
    uint64_t eviction_count = 0;
    uint64_t upload_count = 0;
    uint64_t rvt_bake_count = 0;
};

// Streaming Virtual Texture (SVT) & Runtime Virtual Texture (RVT) page-table & physical tile atlas pool.
// Supports virtual resolutions up to 32768x32768 with 128x128 tiles paged into a configurable physical atlas.
// All virtual textures are strictly keyed by UUIDv7.
class FVioVirtualTexturePool {
public:
    static constexpr uint32_t kMaxVirtualRes = 32768;
    static constexpr uint32_t kDefaultTileSize = 128;
    static constexpr uint32_t kDefaultPhysicalTilesPerAxis = 32; // 32x32 = 1024 tiles = 4096x4096

    // Packed page-table indirection entry (RGBA8-compatible uint32_t):
    //   bits 0..7:   phys_x
    //   bits 8..15:  phys_y
    //   bits 16..23: mip
    //   bits 24..31: resident_flag (0xFF = resident, 0x00 = non-resident)
    static constexpr uint32_t PackPageTableEntry(uint8_t phys_x, uint8_t phys_y, uint8_t mip, bool resident) {
        return static_cast<uint32_t>(phys_x) |
               (static_cast<uint32_t>(phys_y) << 8u) |
               (static_cast<uint32_t>(mip) << 16u) |
               ((resident ? 0xFFu : 0x00u) << 24u);
    }

    static constexpr void UnpackPageTableEntry(uint32_t entry, uint8_t& out_phys_x, uint8_t& out_phys_y,
                                               uint8_t& out_mip, bool& out_resident) {
        out_phys_x = static_cast<uint8_t>(entry & 0xFFu);
        out_phys_y = static_cast<uint8_t>((entry >> 8u) & 0xFFu);
        out_mip = static_cast<uint8_t>((entry >> 16u) & 0xFFu);
        out_resident = ((entry >> 24u) & 0xFFu) != 0u;
    }

    explicit FVioVirtualTexturePool(uint32_t physical_tiles_x = kDefaultPhysicalTilesPerAxis,
                                    uint32_t physical_tiles_y = kDefaultPhysicalTilesPerAxis,
                                    uint32_t tile_size = kDefaultTileSize);

    // Register a virtual texture (SVT or RVT) and allocate its per-mip indirection page tables.
    Uuid7 RegisterVirtualTexture(uint32_t virtual_width, uint32_t virtual_height,
                                 bool is_runtime_vt = false, Uuid7 explicit_id = Uuid7::Nil());

    bool UnregisterVirtualTexture(const Uuid7& vt_id);
    bool HasVirtualTexture(const Uuid7& vt_id) const;
    bool GetVirtualTextureDesc(const Uuid7& vt_id, FVioVirtualTextureDesc& out_desc) const;

    // Ingest GPU feedback tile request; updates LRU if already resident or enqueues upload request.
    void RequestTile(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y, uint64_t frame);

    // Consume pending feedback requests for streaming/baking (newest/highest-priority first).
    std::vector<FVioVirtualTileFeedback> ConsumePendingRequests(uint32_t max_count = 64);

    // Query residency via indirection page table.
    bool IsTileResident(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y,
                        uint32_t* out_phys_x = nullptr, uint32_t* out_phys_y = nullptr) const;

    // Upload a tile_size x tile_size RGBA8 tile into the physical atlas (evicting LRU if full).
    bool UploadTileRGBA8(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y,
                         const uint8_t* rgba8_tile, uint64_t frame);

    // Procedurally bake a Runtime Virtual Texture (RVT) tile directly into the physical atlas.
    bool BakeRuntimeVirtualTile(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y,
                                uint64_t frame,
                                const std::function<FLinearColor(float u, float v)>& evaluator = nullptr);

    // Software/reference sampler verifying indirection page-table address translation + mip fallback.
    bool SampleVirtualTextureRGBA8(const Uuid7& vt_id, float u, float v, uint32_t mip,
                                   uint8_t out_rgba[4]) const;

    // Inspect indirection page table for GPU upload (returns empty if invalid vt_id/mip).
    std::vector<uint32_t> GetPageTableCopy(const Uuid7& vt_id, uint32_t mip = 0) const;
    bool GetPageTableDimensions(const Uuid7& vt_id, uint32_t mip,
                                uint32_t& out_tiles_x, uint32_t& out_tiles_y) const;

    const std::vector<uint8_t>& GetPhysicalAtlasRGBA8() const { return physical_atlas_rgba8_; }
    uint32_t PhysicalAtlasWidth() const { return physical_tiles_x_ * tile_size_; }
    uint32_t PhysicalAtlasHeight() const { return physical_tiles_y_ * tile_size_; }
    uint32_t TileSize() const { return tile_size_; }

    FVioVirtualTextureStats GetStats() const;
    void Clear();

private:
    struct MipPageTable {
        uint32_t tiles_x = 1;
        uint32_t tiles_y = 1;
        std::vector<uint32_t> entries;
    };

    struct VirtualTextureRecord {
        FVioVirtualTextureDesc desc;
        std::vector<MipPageTable> mips;
    };

    struct PhysicalSlot {
        uint32_t phys_x = 0;
        uint32_t phys_y = 0;
        bool occupied = false;
        FVioVirtualTileKey owner{};
        uint64_t last_used_frame = 0;
        std::list<uint32_t>::iterator lru_it;
    };

    bool ValidateTileCoordsLocked(const VirtualTextureRecord& rec, uint32_t mip,
                                  uint32_t tx, uint32_t ty) const;
    uint32_t AcquirePhysicalSlotLocked(const FVioVirtualTileKey& key, uint64_t frame, bool& out_already_resident);
    void EvictSlotLocked(uint32_t slot_idx);
    void TouchSlotLocked(uint32_t slot_idx, uint64_t frame);
    void WriteTileToAtlasLocked(uint32_t phys_x, uint32_t phys_y, const uint8_t* rgba8_tile);

    mutable std::mutex mutex_;
    uint32_t physical_tiles_x_ = kDefaultPhysicalTilesPerAxis;
    uint32_t physical_tiles_y_ = kDefaultPhysicalTilesPerAxis;
    uint32_t tile_size_ = kDefaultTileSize;

    std::vector<uint8_t> physical_atlas_rgba8_;
    std::vector<PhysicalSlot> physical_slots_;
    std::vector<uint32_t> free_slots_;
    std::list<uint32_t> lru_list_; // front = most recently used, back = least recently used

    std::unordered_map<Uuid7, VirtualTextureRecord> textures_;
    std::unordered_map<FVioVirtualTileKey, uint32_t, FVioVirtualTileKeyHash> resident_map_;
    std::unordered_map<FVioVirtualTileKey, FVioVirtualTileFeedback, FVioVirtualTileKeyHash> pending_requests_;

    uint64_t eviction_count_ = 0;
    uint64_t upload_count_ = 0;
    uint64_t rvt_bake_count_ = 0;
};

} // namespace ooovio
