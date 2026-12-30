#include "ooovio/vio_virtual_texture.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ooovio {

namespace {

uint32_t ClampDimToTileMultiple(uint32_t dim, uint32_t tile_size, uint32_t max_res) {
    uint32_t clamped = std::clamp(dim, tile_size, max_res);
    uint32_t tiles = std::max(1u, (clamped + tile_size - 1u) / tile_size);
    return std::min(tiles * tile_size, max_res);
}

uint8_t LinearToByte(float v) {
    float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(std::lrint(c * 255.0f));
}

} // namespace

FVioVirtualTexturePool::FVioVirtualTexturePool(uint32_t physical_tiles_x,
                                               uint32_t physical_tiles_y,
                                               uint32_t tile_size)
    : physical_tiles_x_(std::clamp(physical_tiles_x, 1u, 255u)),
      physical_tiles_y_(std::clamp(physical_tiles_y, 1u, 255u)),
      tile_size_(std::clamp(tile_size, 16u, 512u)) {
    const uint32_t total_slots = physical_tiles_x_ * physical_tiles_y_;
    physical_slots_.resize(total_slots);
    free_slots_.reserve(total_slots);
    for (uint32_t i = 0; i < total_slots; ++i) {
        physical_slots_[i].phys_x = i % physical_tiles_x_;
        physical_slots_[i].phys_y = i / physical_tiles_x_;
        physical_slots_[i].occupied = false;
        physical_slots_[i].lru_it = lru_list_.end();
        free_slots_.push_back(total_slots - 1u - i); // pop_back allocates slot 0 first
    }

    const size_t atlas_w = static_cast<size_t>(physical_tiles_x_) * tile_size_;
    const size_t atlas_h = static_cast<size_t>(physical_tiles_y_) * tile_size_;
    physical_atlas_rgba8_.assign(atlas_w * atlas_h * 4u, 0u);
}

Uuid7 FVioVirtualTexturePool::RegisterVirtualTexture(uint32_t virtual_width, uint32_t virtual_height,
                                                     bool is_runtime_vt, Uuid7 explicit_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    Uuid7 id = explicit_id.IsValid() ? explicit_id : Uuid7::New();

    // If re-registering an existing ID, release its occupied physical tiles first
    auto existing = textures_.find(id);
    if (existing != textures_.end()) {
        for (uint32_t s = 0; s < physical_slots_.size(); ++s) {
            if (physical_slots_[s].occupied && physical_slots_[s].owner.vt_id == id) {
                EvictSlotLocked(s);
            }
        }
        textures_.erase(existing);
    }

    VirtualTextureRecord rec;
    rec.desc.vt_id = id;
    rec.desc.tile_size = tile_size_;
    rec.desc.virtual_width = ClampDimToTileMultiple(virtual_width, tile_size_, kMaxVirtualRes);
    rec.desc.virtual_height = ClampDimToTileMultiple(virtual_height, tile_size_, kMaxVirtualRes);
    rec.desc.is_runtime_vt = is_runtime_vt;

    uint32_t tx = std::max(1u, rec.desc.virtual_width / tile_size_);
    uint32_t ty = std::max(1u, rec.desc.virtual_height / tile_size_);
    while (true) {
        MipPageTable mpt;
        mpt.tiles_x = tx;
        mpt.tiles_y = ty;
        mpt.entries.assign(static_cast<size_t>(tx) * ty, 0u);
        rec.mips.push_back(std::move(mpt));
        if (tx == 1u && ty == 1u) break;
        tx = std::max(1u, (tx + 1u) / 2u);
        ty = std::max(1u, (ty + 1u) / 2u);
    }
    rec.desc.mip_count = static_cast<uint32_t>(rec.mips.size());
    textures_[id] = std::move(rec);
    return id;
}

bool FVioVirtualTexturePool::UnregisterVirtualTexture(const Uuid7& vt_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = textures_.find(vt_id);
    if (it == textures_.end()) return false;

    for (uint32_t s = 0; s < physical_slots_.size(); ++s) {
        if (physical_slots_[s].occupied && physical_slots_[s].owner.vt_id == vt_id) {
            EvictSlotLocked(s);
        }
    }
    for (auto pit = pending_requests_.begin(); pit != pending_requests_.end(); ) {
        if (pit->first.vt_id == vt_id) pit = pending_requests_.erase(pit);
        else ++pit;
    }
    textures_.erase(it);
    return true;
}

bool FVioVirtualTexturePool::HasVirtualTexture(const Uuid7& vt_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return textures_.find(vt_id) != textures_.end();
}

bool FVioVirtualTexturePool::GetVirtualTextureDesc(const Uuid7& vt_id, FVioVirtualTextureDesc& out_desc) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = textures_.find(vt_id);
    if (it == textures_.end()) return false;
    out_desc = it->second.desc;
    return true;
}

bool FVioVirtualTexturePool::ValidateTileCoordsLocked(const VirtualTextureRecord& rec, uint32_t mip,
                                                      uint32_t tx, uint32_t ty) const {
    if (mip >= rec.mips.size()) return false;
    const auto& mpt = rec.mips[mip];
    return tx < mpt.tiles_x && ty < mpt.tiles_y;
}

void FVioVirtualTexturePool::TouchSlotLocked(uint32_t slot_idx, uint64_t frame) {
    auto& slot = physical_slots_[slot_idx];
    slot.last_used_frame = frame;
    if (slot.lru_it != lru_list_.end()) {
        lru_list_.splice(lru_list_.begin(), lru_list_, slot.lru_it);
    } else {
        lru_list_.push_front(slot_idx);
        slot.lru_it = lru_list_.begin();
    }
}

void FVioVirtualTexturePool::EvictSlotLocked(uint32_t slot_idx) {
    auto& slot = physical_slots_[slot_idx];
    if (!slot.occupied) return;

    const FVioVirtualTileKey old_key = slot.owner;
    auto tit = textures_.find(old_key.vt_id);
    if (tit != textures_.end() && ValidateTileCoordsLocked(tit->second, old_key.mip, old_key.tile_x, old_key.tile_y)) {
        auto& mpt = tit->second.mips[old_key.mip];
        mpt.entries[static_cast<size_t>(old_key.tile_y) * mpt.tiles_x + old_key.tile_x] = 0u;
    }
    resident_map_.erase(old_key);

    if (slot.lru_it != lru_list_.end()) {
        lru_list_.erase(slot.lru_it);
        slot.lru_it = lru_list_.end();
    }
    slot.occupied = false;
    slot.owner = FVioVirtualTileKey{};
    slot.last_used_frame = 0;
    free_slots_.push_back(slot_idx);
}

uint32_t FVioVirtualTexturePool::AcquirePhysicalSlotLocked(const FVioVirtualTileKey& key,
                                                           uint64_t frame,
                                                           bool& out_already_resident) {
    auto rit = resident_map_.find(key);
    if (rit != resident_map_.end()) {
        out_already_resident = true;
        TouchSlotLocked(rit->second, frame);
        return rit->second;
    }
    out_already_resident = false;

    uint32_t slot_idx = 0;
    if (!free_slots_.empty()) {
        slot_idx = free_slots_.back();
        free_slots_.pop_back();
    } else {
        // Evict least-recently-used tile from the back of the LRU queue
        slot_idx = lru_list_.back();
        EvictSlotLocked(slot_idx);
        // EvictSlotLocked pushed slot_idx onto free_slots_; pop it immediately
        free_slots_.pop_back();
        ++eviction_count_;
    }

    auto& slot = physical_slots_[slot_idx];
    slot.occupied = true;
    slot.owner = key;
    slot.last_used_frame = frame;
    lru_list_.push_front(slot_idx);
    slot.lru_it = lru_list_.begin();
    resident_map_[key] = slot_idx;
    return slot_idx;
}

void FVioVirtualTexturePool::WriteTileToAtlasLocked(uint32_t phys_x, uint32_t phys_y, const uint8_t* rgba8_tile) {
    const size_t atlas_stride = static_cast<size_t>(physical_tiles_x_) * tile_size_ * 4u;
    const size_t tile_row_bytes = static_cast<size_t>(tile_size_) * 4u;
    const size_t base_x = static_cast<size_t>(phys_x) * tile_size_ * 4u;
    const size_t base_y = static_cast<size_t>(phys_y) * tile_size_;
    for (uint32_t row = 0; row < tile_size_; ++row) {
        std::memcpy(physical_atlas_rgba8_.data() + (base_y + row) * atlas_stride + base_x,
                    rgba8_tile + static_cast<size_t>(row) * tile_row_bytes,
                    tile_row_bytes);
    }
}

void FVioVirtualTexturePool::RequestTile(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y, uint64_t frame) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto tit = textures_.find(vt_id);
    if (tit == textures_.end() || !ValidateTileCoordsLocked(tit->second, mip, tile_x, tile_y)) return;

    FVioVirtualTileKey key{vt_id, mip, tile_x, tile_y};
    auto rit = resident_map_.find(key);
    if (rit != resident_map_.end()) {
        TouchSlotLocked(rit->second, frame);
        return;
    }

    auto& req = pending_requests_[key];
    req.vt_id = vt_id;
    req.mip = mip;
    req.tile_x = tile_x;
    req.tile_y = tile_y;
    req.frame_index = std::max(req.frame_index, frame);
}

std::vector<FVioVirtualTileFeedback> FVioVirtualTexturePool::ConsumePendingRequests(uint32_t max_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<FVioVirtualTileFeedback> all;
    all.reserve(pending_requests_.size());
    for (const auto& [k, v] : pending_requests_) {
        all.push_back(v);
    }
    // Prioritize newest frame first, then coarser mips first so fallback arrives immediately
    std::sort(all.begin(), all.end(), [](const FVioVirtualTileFeedback& a, const FVioVirtualTileFeedback& b) {
        if (a.frame_index != b.frame_index) return a.frame_index > b.frame_index;
        return a.mip > b.mip;
    });
    if (all.size() > max_count) {
        all.resize(max_count);
    }
    for (const auto& item : all) {
        pending_requests_.erase(FVioVirtualTileKey{item.vt_id, item.mip, item.tile_x, item.tile_y});
    }
    return all;
}

bool FVioVirtualTexturePool::IsTileResident(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y,
                                            uint32_t* out_phys_x, uint32_t* out_phys_y) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto tit = textures_.find(vt_id);
    if (tit == textures_.end() || !ValidateTileCoordsLocked(tit->second, mip, tile_x, tile_y)) return false;

    const auto& mpt = tit->second.mips[mip];
    uint32_t entry = mpt.entries[static_cast<size_t>(tile_y) * mpt.tiles_x + tile_x];
    uint8_t px = 0, py = 0, pmip = 0;
    bool resident = false;
    UnpackPageTableEntry(entry, px, py, pmip, resident);
    if (!resident) return false;
    if (out_phys_x) *out_phys_x = px;
    if (out_phys_y) *out_phys_y = py;
    return true;
}

bool FVioVirtualTexturePool::UploadTileRGBA8(const Uuid7& vt_id, uint32_t mip, uint32_t tile_x, uint32_t tile_y,
                                             const uint8_t* rgba8_tile, uint64_t frame) {
    if (!rgba8_tile) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    auto tit = textures_.find(vt_id);
    if (tit == textures_.end() || !ValidateTileCoordsLocked(tit->second, mip, tile_x, tile_y)) return false;

    FVioVirtualTileKey key{vt_id, mip, tile_x, tile_y};
    bool already_resident = false;
    uint32_t slot_idx = AcquirePhysicalSlotLocked(key, frame, already_resident);
    const auto& slot = physical_slots_[slot_idx];

    WriteTileToAtlasLocked(slot.phys_x, slot.phys_y, rgba8_tile);

    auto& mpt = tit->second.mips[mip];
    mpt.entries[static_cast<size_t>(tile_y) * mpt.tiles_x + tile_x] =
        PackPageTableEntry(static_cast<uint8_t>(slot.phys_x),
                           static_cast<uint8_t>(slot.phys_y),
                           static_cast<uint8_t>(mip),
                           true);

    pending_requests_.erase(key);
    ++upload_count_;
    return true;
}

bool FVioVirtualTexturePool::BakeRuntimeVirtualTile(const Uuid7& vt_id, uint32_t mip,
                                                    uint32_t tile_x, uint32_t tile_y, uint64_t frame,
                                                    const std::function<FLinearColor(float u, float v)>& evaluator) {
    uint32_t tiles_x = 0, tiles_y = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto tit = textures_.find(vt_id);
        if (tit == textures_.end() || !ValidateTileCoordsLocked(tit->second, mip, tile_x, tile_y)) return false;
        tiles_x = tit->second.mips[mip].tiles_x;
        tiles_y = tit->second.mips[mip].tiles_y;
    }

    std::vector<uint8_t> tile_pixels(static_cast<size_t>(tile_size_) * tile_size_ * 4u);
    const float inv_tiles_x = 1.0f / static_cast<float>(tiles_x);
    const float inv_tiles_y = 1.0f / static_cast<float>(tiles_y);
    const float inv_tile_sz = 1.0f / static_cast<float>(tile_size_);

    for (uint32_t py = 0; py < tile_size_; ++py) {
        const float v = (static_cast<float>(tile_y) + (static_cast<float>(py) + 0.5f) * inv_tile_sz) * inv_tiles_y;
        for (uint32_t px = 0; px < tile_size_; ++px) {
            const float u = (static_cast<float>(tile_x) + (static_cast<float>(px) + 0.5f) * inv_tile_sz) * inv_tiles_x;
            FLinearColor col;
            if (evaluator) {
                col = evaluator(u, v);
            } else {
                // Default procedural terrain-splat RVT bake (grass / dirt / rock strata)
                float wave = 0.5f + 0.5f * std::sin(u * 25.1327f) * std::cos(v * 25.1327f);
                float slope = std::clamp(std::fabs(u - 0.5f) + std::fabs(v - 0.5f), 0.0f, 1.0f);
                col.R = 0.18f + 0.28f * slope + 0.08f * wave;
                col.G = 0.42f - 0.16f * slope + 0.10f * wave;
                col.B = 0.14f + 0.12f * slope;
                col.A = 1.0f;
            }
            const size_t dst = (static_cast<size_t>(py) * tile_size_ + px) * 4u;
            tile_pixels[dst + 0] = LinearToByte(col.R);
            tile_pixels[dst + 1] = LinearToByte(col.G);
            tile_pixels[dst + 2] = LinearToByte(col.B);
            tile_pixels[dst + 3] = LinearToByte(col.A);
        }
    }

    if (!UploadTileRGBA8(vt_id, mip, tile_x, tile_y, tile_pixels.data(), frame)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++rvt_bake_count_;
    }
    return true;
}

bool FVioVirtualTexturePool::SampleVirtualTextureRGBA8(const Uuid7& vt_id, float u, float v, uint32_t mip,
                                                       uint8_t out_rgba[4]) const {
    if (!out_rgba) return false;
    out_rgba[0] = 0; out_rgba[1] = 0; out_rgba[2] = 0; out_rgba[3] = 255;

    std::lock_guard<std::mutex> lock(mutex_);
    auto tit = textures_.find(vt_id);
    if (tit == textures_.end() || tit->second.mips.empty()) return false;

    const float cu = std::clamp(u, 0.0f, 0.999999f);
    const float cv = std::clamp(v, 0.0f, 0.999999f);
    const auto& rec = tit->second;
    const uint32_t start_mip = std::min(mip, static_cast<uint32_t>(rec.mips.size() - 1u));

    for (uint32_t cur_mip = start_mip; cur_mip < rec.mips.size(); ++cur_mip) {
        const auto& mpt = rec.mips[cur_mip];
        const float ft_x = cu * static_cast<float>(mpt.tiles_x);
        const float ft_y = cv * static_cast<float>(mpt.tiles_y);
        const uint32_t tx = std::min(mpt.tiles_x - 1u, static_cast<uint32_t>(ft_x));
        const uint32_t ty = std::min(mpt.tiles_y - 1u, static_cast<uint32_t>(ft_y));

        const uint32_t entry = mpt.entries[static_cast<size_t>(ty) * mpt.tiles_x + tx];
        uint8_t phys_x = 0, phys_y = 0, packed_mip = 0;
        bool resident = false;
        UnpackPageTableEntry(entry, phys_x, phys_y, packed_mip, resident);
        if (!resident) continue;

        const float local_u = std::clamp(ft_x - static_cast<float>(tx), 0.0f, 0.999999f);
        const float local_v = std::clamp(ft_y - static_cast<float>(ty), 0.0f, 0.999999f);
        const uint32_t px = std::min(tile_size_ - 1u, static_cast<uint32_t>(local_u * static_cast<float>(tile_size_)));
        const uint32_t py = std::min(tile_size_ - 1u, static_cast<uint32_t>(local_v * static_cast<float>(tile_size_)));

        const size_t atlas_w = static_cast<size_t>(physical_tiles_x_) * tile_size_;
        const size_t ax = static_cast<size_t>(phys_x) * tile_size_ + px;
        const size_t ay = static_cast<size_t>(phys_y) * tile_size_ + py;
        const size_t idx = (ay * atlas_w + ax) * 4u;
        if (idx + 4u <= physical_atlas_rgba8_.size()) {
            out_rgba[0] = physical_atlas_rgba8_[idx + 0];
            out_rgba[1] = physical_atlas_rgba8_[idx + 1];
            out_rgba[2] = physical_atlas_rgba8_[idx + 2];
            out_rgba[3] = physical_atlas_rgba8_[idx + 3];
            return true;
        }
    }
    return false;
}

std::vector<uint32_t> FVioVirtualTexturePool::GetPageTableCopy(const Uuid7& vt_id, uint32_t mip) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto tit = textures_.find(vt_id);
    if (tit == textures_.end() || mip >= tit->second.mips.size()) return {};
    return tit->second.mips[mip].entries;
}

bool FVioVirtualTexturePool::GetPageTableDimensions(const Uuid7& vt_id, uint32_t mip,
                                                    uint32_t& out_tiles_x, uint32_t& out_tiles_y) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto tit = textures_.find(vt_id);
    if (tit == textures_.end() || mip >= tit->second.mips.size()) return false;
    out_tiles_x = tit->second.mips[mip].tiles_x;
    out_tiles_y = tit->second.mips[mip].tiles_y;
    return true;
}

FVioVirtualTextureStats FVioVirtualTexturePool::GetStats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    FVioVirtualTextureStats s;
    s.physical_tiles_x = physical_tiles_x_;
    s.physical_tiles_y = physical_tiles_y_;
    s.tile_size = tile_size_;
    s.total_physical_tiles = physical_tiles_x_ * physical_tiles_y_;
    s.used_physical_tiles = static_cast<uint32_t>(resident_map_.size());
    s.registered_vt_count = static_cast<uint32_t>(textures_.size());
    s.pending_request_count = static_cast<uint32_t>(pending_requests_.size());
    s.eviction_count = eviction_count_;
    s.upload_count = upload_count_;
    s.rvt_bake_count = rvt_bake_count_;
    return s;
}

void FVioVirtualTexturePool::Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    textures_.clear();
    resident_map_.clear();
    pending_requests_.clear();
    lru_list_.clear();
    free_slots_.clear();
    const uint32_t total_slots = physical_tiles_x_ * physical_tiles_y_;
    for (uint32_t i = 0; i < total_slots; ++i) {
        physical_slots_[i].occupied = false;
        physical_slots_[i].owner = FVioVirtualTileKey{};
        physical_slots_[i].last_used_frame = 0;
        physical_slots_[i].lru_it = lru_list_.end();
        free_slots_.push_back(total_slots - 1u - i);
    }
    std::fill(physical_atlas_rgba8_.begin(), physical_atlas_rgba8_.end(), 0u);
    eviction_count_ = 0;
    upload_count_ = 0;
    rvt_bake_count_ = 0;
}

} // namespace ooovio
