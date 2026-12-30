#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

class UWorld;
class FVioMassEntityManager;

namespace ooovio {

// Persistent GPU-Resident Scene SoA instance record (exact 128 bytes = 2 cache lines).
// Bit-identical layout across Metal 3 (.metal), DirectX 12 (.hlsl), Vulkan (.glsl/.spv), CUDA (.cu), and C++ host.
struct alignas(16) FVioGpuSceneInstance {
    float world_matrix[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    }; // 3x4 row-major affine matrix (48 bytes)
    float prev_world_matrix[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    }; // 3x4 row-major previous-frame affine matrix for motion vectors (48 bytes)
    float bounds_sphere[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // xyz center (cm), w radius (cm) (16 bytes)
    uint32_t material_mesh_flags[4] = {0u, 0u, 0u, 0u}; // x=material_id, y=mesh_bucket, z=actor_pick_id, w=flags [bit 0=active, bit 1=visible] (16 bytes)
};
static_assert(sizeof(FVioGpuSceneInstance) == 128, "FVioGpuSceneInstance must be 128 bytes");

struct FVioGpuSceneStats {
    Uuid7 scene_id;
    uint32_t total_slots = 0;
    uint32_t active_instances = 0;
    uint32_t dirty_uploaded_last_frame = 0;
    uint32_t free_slots = 0;
    size_t gpu_bytes = 0;
    double last_sync_ms = 0.0;
    uint64_t sync_generation = 0;
};

class FVioGpuSceneBuffer {
public:
    static constexpr uint32_t kFlagActive  = 1u << 0;
    static constexpr uint32_t kFlagVisible = 1u << 1;

    FVioGpuSceneBuffer();

    const Uuid7& SceneId() const { return scene_id_; }

    void Reserve(uint32_t capacity);
    void Clear();

    uint32_t UpsertInstance(const Uuid7& entity_id,
                            const FTransform& world_xf,
                            const FVector& bounds_center,
                            float bounds_radius,
                            uint32_t material_id,
                            uint32_t mesh_bucket,
                            uint32_t pick_id,
                            uint32_t flags = 1u);

    bool UpdateTransform(const Uuid7& entity_id, const FTransform& world_xf);
    bool RemoveInstance(const Uuid7& entity_id);

    bool HasEntity(const Uuid7& entity_id) const;
    uint32_t FindSlot(const Uuid7& entity_id) const;

    uint32_t DirtyCount() const { return dirty_count_; }

    // Coalesces contiguous dirty bit runs [start_slot, count) into minimal GPU upload spans,
    // updates dirty_uploaded_last_frame_ & sync_generation_, clears dirty bits, and returns
    // total dirty slots collected.
    uint32_t CollectDirtyRanges(std::vector<std::pair<uint32_t, uint32_t>>& out_ranges);

    // Incrementally syncs UWorld actors/primitive components by ObjectId UUIDv7, only marking
    // changed transforms dirty and removing destroyed actors/primitives.
    uint32_t SyncFromWorld(UWorld* world);

    // Batches 100k+ Mass ECS transforms directly into persistent SoA slots by entity UUIDv7.
    uint32_t SyncFromMassManager(const FVioMassEntityManager& mass,
                                 uint32_t default_material_id = 0u,
                                 uint32_t default_mesh_bucket = 0u);

    // Fast linear scan over contiguous SoA bounds_sphere_x/y/z/r arrays, skipping inactive slots.
    uint32_t FrustumCullCpu(const float planes[6][4], std::vector<uint32_t>& out_visible_slots) const;

    const std::vector<FVioGpuSceneInstance>& Instances() const { return gpu_instances_; }
    FVioGpuSceneStats GetStats() const;

private:
    uint32_t AllocateSlot();
    void MarkDirty(uint32_t slot);
    uint32_t GetOrAssignPickId(const Uuid7& actor_id);

    Uuid7 scene_id_;

    // Packed 128-byte GPU-uploadable instance array
    std::vector<FVioGpuSceneInstance> gpu_instances_;

    // Backing SoA arrays for cache-optimal CPU frustum culling and slot tracking
    std::vector<float> bounds_sphere_x_;
    std::vector<float> bounds_sphere_y_;
    std::vector<float> bounds_sphere_z_;
    std::vector<float> bounds_sphere_r_;
    std::vector<uint32_t> slot_flags_;
    std::vector<Uuid7> slot_entity_ids_;
    std::vector<uint64_t> slot_world_epoch_;
    std::vector<uint64_t> slot_mass_epoch_;

    // 64-bit word dirty bitset for O(words) coalesced range extraction via __builtin_ctzll
    std::vector<uint64_t> dirty_words_;
    std::vector<uint32_t> free_slots_;
    std::unordered_map<Uuid7, uint32_t> entity_to_slot_;

    // Incremental sync tracking (strictly UUIDv7 keyed)
    std::vector<Uuid7> world_tracked_ids_;
    std::vector<Uuid7> mass_tracked_ids_;
    std::unordered_map<Uuid7, uint32_t> actor_pick_ids_;
    uint32_t next_pick_id_ = 1u;
    uint64_t world_sync_epoch_ = 0u;
    uint64_t mass_sync_epoch_ = 0u;

    uint32_t active_instances_ = 0u;
    uint32_t dirty_count_ = 0u;
    uint32_t dirty_uploaded_last_frame_ = 0u;
    double last_sync_ms_ = 0.0;
    uint64_t sync_generation_ = 0u;
};

} // namespace ooovio
