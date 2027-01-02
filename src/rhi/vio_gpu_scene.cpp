#include "ooo/vio_gpu_scene.h"
#include "ooo/rhi.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_mass_ecs.h"
#include "ooo/vio_sim_ext.h"

#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/World.h"
#include "ue/Materials/MaterialInterface.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace ooo {

namespace {

constexpr float kFloatDiffEps = 1e-5f;
constexpr float kDegToRadF    = 3.14159265358979323846f / 180.0f;

// Builds a 3x4 row-major affine matrix matching MakeModelMatrix(xf) (UE LH Z-up).
// Row 0: [ax.x, ay.x, az.x, t.x]
// Row 1: [ax.y, ay.y, az.y, t.y]
// Row 2: [ax.z, ay.z, az.z, t.z]
inline void WriteRowMajor3x4(const FTransform& xf, float out[12]) {
    const FVector s = xf.GetScale3D();
    const FVector t = xf.GetTranslation();
    const FQuat q = xf.GetRotation().GetNormalized();

    const FVector ax = q.RotateVector(FVector(s.X, 0.0, 0.0));
    const FVector ay = q.RotateVector(FVector(0.0, s.Y, 0.0));
    const FVector az = q.RotateVector(FVector(0.0, 0.0, s.Z));

    out[0]  = static_cast<float>(ax.X);
    out[1]  = static_cast<float>(ay.X);
    out[2]  = static_cast<float>(az.X);
    out[3]  = static_cast<float>(t.X);

    out[4]  = static_cast<float>(ax.Y);
    out[5]  = static_cast<float>(ay.Y);
    out[6]  = static_cast<float>(az.Y);
    out[7]  = static_cast<float>(t.Y);

    out[8]  = static_cast<float>(ax.Z);
    out[9]  = static_cast<float>(ay.Z);
    out[10] = static_cast<float>(az.Z);
    out[11] = static_cast<float>(t.Z);
}

// Fast-path 3x4 row-major affine matrix for Yaw-only Mass ECS entities (Z-up rotation + uniform scale + translation).
inline void WriteRowMajor3x4Yaw(float px, float py, float pz, float yaw_deg, float scale, float out[12]) {
    const float rad = yaw_deg * kDegToRadF;
    const float cs = std::cos(rad) * scale;
    const float sn = std::sin(rad) * scale;

    out[0]  = cs;
    out[1]  = -sn;
    out[2]  = 0.0f;
    out[3]  = px;

    out[4]  = sn;
    out[5]  = cs;
    out[6]  = 0.0f;
    out[7]  = py;

    out[8]  = 0.0f;
    out[9]  = 0.0f;
    out[10] = scale;
    out[11] = pz;
}

inline bool MatricesDiffer(const float a[12], const float b[12]) {
    for (int i = 0; i < 12; ++i) {
        if (std::fabs(a[i] - b[i]) > kFloatDiffEps) {
            return true;
        }
    }
    return false;
}

inline bool SpheresDiffer(const float a[4], float bx, float by, float bz, float br) {
    return std::fabs(a[0] - bx) > kFloatDiffEps ||
           std::fabs(a[1] - by) > kFloatDiffEps ||
           std::fabs(a[2] - bz) > kFloatDiffEps ||
           std::fabs(a[3] - br) > kFloatDiffEps;
}

inline uint32_t HashUuidToU32(const Uuid7& id) {
    const uint64_t h = id.Hash();
    const uint32_t folded = static_cast<uint32_t>(h ^ (h >> 32));
    return folded == 0u ? 1u : folded;
}

inline float ComputeFallbackRadius(const FTransform& xf) {
    const FVector s = xf.GetScale3D().GetAbs();
    const float max_s = static_cast<float>(std::max({s.X, s.Y, s.Z, 1e-3}));
    return std::max(1.0f, 50.0f * max_s);
}

inline uint32_t CountTrailingZeros64(uint64_t v) {
    return static_cast<uint32_t>(std::countr_zero(v));
}

} // namespace

FVioGpuSceneBuffer::FVioGpuSceneBuffer()
    : scene_id_(Uuid7::New()) {}

void FVioGpuSceneBuffer::Reserve(uint32_t capacity) {
    if (capacity == 0u) return;
    gpu_instances_.reserve(capacity);
    bounds_sphere_x_.reserve(capacity);
    bounds_sphere_y_.reserve(capacity);
    bounds_sphere_z_.reserve(capacity);
    bounds_sphere_r_.reserve(capacity);
    slot_flags_.reserve(capacity);
    slot_entity_ids_.reserve(capacity);
    slot_world_epoch_.reserve(capacity);
    slot_mass_epoch_.reserve(capacity);
    dirty_words_.reserve((static_cast<size_t>(capacity) + 63u) >> 6);
    entity_to_slot_.reserve(capacity);
}

void FVioGpuSceneBuffer::Clear() {
    gpu_instances_.clear();
    bounds_sphere_x_.clear();
    bounds_sphere_y_.clear();
    bounds_sphere_z_.clear();
    bounds_sphere_r_.clear();
    slot_flags_.clear();
    slot_entity_ids_.clear();
    slot_world_epoch_.clear();
    slot_mass_epoch_.clear();
    dirty_words_.clear();
    free_slots_.clear();
    entity_to_slot_.clear();
    world_tracked_ids_.clear();
    mass_tracked_ids_.clear();
    actor_pick_ids_.clear();
    next_pick_id_ = 1u;
    world_sync_epoch_ = 0u;
    mass_sync_epoch_ = 0u;
    active_instances_ = 0u;
    dirty_count_ = 0u;
    dirty_uploaded_last_frame_ = 0u;
    last_sync_ms_ = 0.0;
}

uint32_t FVioGpuSceneBuffer::AllocateSlot() {
    if (!free_slots_.empty()) {
        const uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        return slot;
    }

    const uint32_t slot = static_cast<uint32_t>(gpu_instances_.size());
    gpu_instances_.emplace_back();
    bounds_sphere_x_.push_back(0.0f);
    bounds_sphere_y_.push_back(0.0f);
    bounds_sphere_z_.push_back(0.0f);
    bounds_sphere_r_.push_back(0.0f);
    slot_flags_.push_back(0u);
    slot_entity_ids_.push_back(Uuid7::Nil());
    slot_world_epoch_.push_back(0u);
    slot_mass_epoch_.push_back(0u);

    const size_t word_idx = static_cast<size_t>(slot) >> 6;
    if (word_idx >= dirty_words_.size()) {
        dirty_words_.resize(word_idx + 1u, 0ull);
    }
    return slot;
}

void FVioGpuSceneBuffer::MarkDirty(uint32_t slot) {
    const size_t word_idx = static_cast<size_t>(slot) >> 6;
    const uint64_t bit = 1ull << (slot & 63u);
    if ((dirty_words_[word_idx] & bit) == 0ull) {
        dirty_words_[word_idx] |= bit;
        ++dirty_count_;
    }
}

uint32_t FVioGpuSceneBuffer::GetOrAssignPickId(const Uuid7& actor_id) {
    if (!actor_id.IsValid()) return 0u;
    auto it = actor_pick_ids_.find(actor_id);
    if (it != actor_pick_ids_.end()) {
        return it->second;
    }
    const uint32_t pick_id = next_pick_id_++;
    actor_pick_ids_.emplace(actor_id, pick_id);
    return pick_id;
}

uint32_t FVioGpuSceneBuffer::UpsertInstance(const Uuid7& entity_id,
                                            const FTransform& world_xf,
                                            const FVector& bounds_center,
                                            float bounds_radius,
                                            uint32_t material_id,
                                            uint32_t mesh_bucket,
                                            uint32_t pick_id,
                                            uint32_t flags) {
    if (!entity_id.IsValid()) {
        return UINT32_MAX;
    }

    const uint32_t effective_flags = flags | kFlagActive;
    const float bx = static_cast<float>(bounds_center.X);
    const float by = static_cast<float>(bounds_center.Y);
    const float bz = static_cast<float>(bounds_center.Z);
    const float br = bounds_radius;

    auto it = entity_to_slot_.find(entity_id);
    if (it != entity_to_slot_.end()) {
        const uint32_t slot = it->second;
        FVioGpuSceneInstance& inst = gpu_instances_[slot];
        std::memcpy(inst.prev_world_matrix, inst.world_matrix, sizeof(inst.world_matrix));
        WriteRowMajor3x4(world_xf, inst.world_matrix);

        inst.bounds_sphere[0] = bx;
        inst.bounds_sphere[1] = by;
        inst.bounds_sphere[2] = bz;
        inst.bounds_sphere[3] = br;

        inst.material_mesh_flags[0] = material_id;
        inst.material_mesh_flags[1] = mesh_bucket;
        inst.material_mesh_flags[2] = pick_id;
        inst.material_mesh_flags[3] = effective_flags;

        bounds_sphere_x_[slot] = bx;
        bounds_sphere_y_[slot] = by;
        bounds_sphere_z_[slot] = bz;
        bounds_sphere_r_[slot] = br;
        slot_flags_[slot] = effective_flags;

        MarkDirty(slot);
        return slot;
    }

    const uint32_t slot = AllocateSlot();
    FVioGpuSceneInstance& inst = gpu_instances_[slot];
    WriteRowMajor3x4(world_xf, inst.world_matrix);
    std::memcpy(inst.prev_world_matrix, inst.world_matrix, sizeof(inst.world_matrix));

    inst.bounds_sphere[0] = bx;
    inst.bounds_sphere[1] = by;
    inst.bounds_sphere[2] = bz;
    inst.bounds_sphere[3] = br;

    inst.material_mesh_flags[0] = material_id;
    inst.material_mesh_flags[1] = mesh_bucket;
    inst.material_mesh_flags[2] = pick_id;
    inst.material_mesh_flags[3] = effective_flags;

    bounds_sphere_x_[slot] = bx;
    bounds_sphere_y_[slot] = by;
    bounds_sphere_z_[slot] = bz;
    bounds_sphere_r_[slot] = br;
    slot_flags_[slot] = effective_flags;
    slot_entity_ids_[slot] = entity_id;
    slot_world_epoch_[slot] = 0u;
    slot_mass_epoch_[slot] = 0u;

    entity_to_slot_.emplace(entity_id, slot);
    ++active_instances_;
    MarkDirty(slot);
    return slot;
}

bool FVioGpuSceneBuffer::UpdateTransform(const Uuid7& entity_id, const FTransform& world_xf) {
    auto it = entity_to_slot_.find(entity_id);
    if (it == entity_to_slot_.end()) {
        return false;
    }

    const uint32_t slot = it->second;
    FVioGpuSceneInstance& inst = gpu_instances_[slot];

    const float old_tx = inst.world_matrix[3];
    const float old_ty = inst.world_matrix[7];
    const float old_tz = inst.world_matrix[11];

    std::memcpy(inst.prev_world_matrix, inst.world_matrix, sizeof(inst.world_matrix));
    WriteRowMajor3x4(world_xf, inst.world_matrix);

    const float dx = inst.world_matrix[3]  - old_tx;
    const float dy = inst.world_matrix[7]  - old_ty;
    const float dz = inst.world_matrix[11] - old_tz;

    inst.bounds_sphere[0] += dx;
    inst.bounds_sphere[1] += dy;
    inst.bounds_sphere[2] += dz;

    bounds_sphere_x_[slot] = inst.bounds_sphere[0];
    bounds_sphere_y_[slot] = inst.bounds_sphere[1];
    bounds_sphere_z_[slot] = inst.bounds_sphere[2];

    MarkDirty(slot);
    return true;
}

bool FVioGpuSceneBuffer::RemoveInstance(const Uuid7& entity_id) {
    auto it = entity_to_slot_.find(entity_id);
    if (it == entity_to_slot_.end()) {
        return false;
    }

    const uint32_t slot = it->second;
    entity_to_slot_.erase(it);

    gpu_instances_[slot].material_mesh_flags[3] = 0u;
    slot_flags_[slot] = 0u;
    slot_entity_ids_[slot] = Uuid7::Nil();
    slot_world_epoch_[slot] = 0u;
    slot_mass_epoch_[slot] = 0u;

    free_slots_.push_back(slot);
    if (active_instances_ > 0u) {
        --active_instances_;
    }
    MarkDirty(slot);
    return true;
}

bool FVioGpuSceneBuffer::HasEntity(const Uuid7& entity_id) const {
    return entity_to_slot_.find(entity_id) != entity_to_slot_.end();
}

uint32_t FVioGpuSceneBuffer::FindSlot(const Uuid7& entity_id) const {
    auto it = entity_to_slot_.find(entity_id);
    return it != entity_to_slot_.end() ? it->second : UINT32_MAX;
}

uint32_t FVioGpuSceneBuffer::CollectDirtyRanges(std::vector<std::pair<uint32_t, uint32_t>>& out_ranges) {
    out_ranges.clear();

    const uint32_t total_slots = static_cast<uint32_t>(gpu_instances_.size());
    const size_t num_words = dirty_words_.size();
    uint32_t total_dirty = 0u;

    bool in_run = false;
    uint32_t run_start = 0u;
    uint32_t run_end = 0u;

    for (size_t w = 0; w < num_words; ++w) {
        uint64_t word = dirty_words_[w];
        if (word == 0ull) {
            if (in_run) {
                out_ranges.emplace_back(run_start, run_end - run_start);
                in_run = false;
            }
            continue;
        }
        dirty_words_[w] = 0ull;

        const uint32_t word_base = static_cast<uint32_t>(w << 6);
        if (word_base >= total_slots) {
            continue;
        }

        // Fast path: all 64 slots in this word are dirty
        if (word == ~0ull) {
            const uint32_t word_end = std::min(word_base + 64u, total_slots);
            total_dirty += (word_end - word_base);
            if (in_run && run_end == word_base) {
                run_end = word_end;
            } else {
                if (in_run) {
                    out_ranges.emplace_back(run_start, run_end - run_start);
                }
                run_start = word_base;
                run_end = word_end;
                in_run = true;
            }
            continue;
        }

        while (word != 0ull) {
            const uint32_t tz = CountTrailingZeros64(word);
            const uint64_t shifted = word >> tz;
            const uint64_t inv = ~shifted;
            const uint32_t ones = (inv == 0ull) ? (64u - tz) : CountTrailingZeros64(inv);

            const uint32_t seg_start = word_base + tz;
            const uint32_t seg_end = std::min(seg_start + ones, total_slots);
            if (seg_end > seg_start) {
                total_dirty += (seg_end - seg_start);
                if (in_run && run_end == seg_start) {
                    run_end = seg_end;
                } else {
                    if (in_run) {
                        out_ranges.emplace_back(run_start, run_end - run_start);
                    }
                    run_start = seg_start;
                    run_end = seg_end;
                    in_run = true;
                }
            }

            if (tz + ones >= 64u) {
                word = 0ull;
            } else {
                const uint64_t mask = ((1ull << ones) - 1ull) << tz;
                word &= ~mask;
            }
        }
    }

    if (in_run) {
        out_ranges.emplace_back(run_start, run_end - run_start);
    }

    dirty_count_ = 0u;
    dirty_uploaded_last_frame_ = total_dirty;
    ++sync_generation_;
    return total_dirty;
}

uint32_t FVioGpuSceneBuffer::SyncFromWorld(UWorld* world) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!world) {
        last_sync_ms_ = 0.0;
        return 0u;
    }

    ++world_sync_epoch_;
    const uint64_t epoch = world_sync_epoch_;
    uint32_t changed_count = 0u;

    const uint32_t estimated = static_cast<uint32_t>(world->PrimitiveComponents.Num() + world->Actors.Num());
    if (gpu_instances_.capacity() < estimated) {
        Reserve(estimated);
    }

    auto sync_entry = [&](const Uuid7& eid,
                          const FTransform& world_xf,
                          float bx, float by, float bz, float br,
                          uint32_t mat_id,
                          uint32_t mesh_bucket,
                          uint32_t pick_id,
                          uint32_t flags) {
        if (!eid.IsValid()) return;

        float new_mat[12];
        WriteRowMajor3x4(world_xf, new_mat);
        const uint32_t effective_flags = flags | kFlagActive;

        auto it = entity_to_slot_.find(eid);
        if (it == entity_to_slot_.end()) {
            const uint32_t slot = AllocateSlot();
            FVioGpuSceneInstance& inst = gpu_instances_[slot];
            std::memcpy(inst.world_matrix, new_mat, sizeof(new_mat));
            std::memcpy(inst.prev_world_matrix, new_mat, sizeof(new_mat));

            inst.bounds_sphere[0] = bx;
            inst.bounds_sphere[1] = by;
            inst.bounds_sphere[2] = bz;
            inst.bounds_sphere[3] = br;

            inst.material_mesh_flags[0] = mat_id;
            inst.material_mesh_flags[1] = mesh_bucket;
            inst.material_mesh_flags[2] = pick_id;
            inst.material_mesh_flags[3] = effective_flags;

            bounds_sphere_x_[slot] = bx;
            bounds_sphere_y_[slot] = by;
            bounds_sphere_z_[slot] = bz;
            bounds_sphere_r_[slot] = br;
            slot_flags_[slot] = effective_flags;
            slot_entity_ids_[slot] = eid;
            slot_world_epoch_[slot] = epoch;
            slot_mass_epoch_[slot] = 0u;

            entity_to_slot_.emplace(eid, slot);
            world_tracked_ids_.push_back(eid);
            ++active_instances_;
            MarkDirty(slot);
            ++changed_count;
            return;
        }

        const uint32_t slot = it->second;
        if (slot_world_epoch_[slot] == 0u) {
            world_tracked_ids_.push_back(eid);
        }
        slot_world_epoch_[slot] = epoch;

        FVioGpuSceneInstance& inst = gpu_instances_[slot];
        const bool mat_changed = MatricesDiffer(inst.world_matrix, new_mat);
        const bool bounds_changed = SpheresDiffer(inst.bounds_sphere, bx, by, bz, br);
        const bool meta_changed =
            inst.material_mesh_flags[0] != mat_id ||
            inst.material_mesh_flags[1] != mesh_bucket ||
            inst.material_mesh_flags[2] != pick_id ||
            inst.material_mesh_flags[3] != effective_flags;

        if (mat_changed || bounds_changed || meta_changed) {
            std::memcpy(inst.prev_world_matrix, inst.world_matrix, sizeof(inst.world_matrix));
            std::memcpy(inst.world_matrix, new_mat, sizeof(new_mat));

            inst.bounds_sphere[0] = bx;
            inst.bounds_sphere[1] = by;
            inst.bounds_sphere[2] = bz;
            inst.bounds_sphere[3] = br;

            inst.material_mesh_flags[0] = mat_id;
            inst.material_mesh_flags[1] = mesh_bucket;
            inst.material_mesh_flags[2] = pick_id;
            inst.material_mesh_flags[3] = effective_flags;

            bounds_sphere_x_[slot] = bx;
            bounds_sphere_y_[slot] = by;
            bounds_sphere_z_[slot] = bz;
            bounds_sphere_r_[slot] = br;
            slot_flags_[slot] = effective_flags;

            MarkDirty(slot);
            ++changed_count;
        }
    };

    std::unordered_set<Uuid7> actors_with_primitives;
    actors_with_primitives.reserve(static_cast<size_t>(world->PrimitiveComponents.Num()));

    // 1. Sync all live UPrimitiveComponents keyed by component ObjectId (UUIDv7)
    for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
        if (!pc || pc->IsGarbage() || !pc->ObjectId.IsValid()) continue;

        AActor* owner = pc->GetOwner();
        if (!owner) {
            owner = Cast<AActor>(pc->GetOuter());
        }
        if (owner && (owner->IsGarbage() || owner->IsActorBeingDestroyed())) {
            continue;
        }

        if (owner && owner->ObjectId.IsValid()) {
            actors_with_primitives.insert(owner->ObjectId);
        }

        const FTransform world_xf = pc->GetComponentTransform();
        const auto* groom_pc = (pc->PrimitiveKind == EPrimitiveKind::Groom) ? Cast<UVioGroomComponent>(pc) : nullptr;
        const auto* cloth_pc = (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh) ? Cast<UVioClothComponent>(pc) : nullptr;
        const bool pending_gpu_sim = (groom_pc && groom_pc->bGpuStatePendingSync) || (cloth_pc && cloth_pc->bGpuStatePendingSync);
        if (!pending_gpu_sim && (!pc->bBoundsValid || (groom_pc && groom_pc->AreBoundsStaleForRadiusSpace()))) {
            pc->UpdateBounds();
        }

        float bx = static_cast<float>(world_xf.Translation.X);
        float by = static_cast<float>(world_xf.Translation.Y);
        float bz = static_cast<float>(world_xf.Translation.Z);
        float br = ComputeFallbackRadius(world_xf);
        if (groom_pc && groom_pc->bGpuStatePendingSync) {
            const FBoxSphereBounds cb = groom_pc->GetConservativeBoundsNoGpuSync();
            if (cb.SphereRadius > 0.0) {
                bx = static_cast<float>(cb.Origin.X);
                by = static_cast<float>(cb.Origin.Y);
                bz = static_cast<float>(cb.Origin.Z);
                br = static_cast<float>(cb.SphereRadius);
            }
        } else if (cloth_pc && cloth_pc->bGpuStatePendingSync) {
            const FBoxSphereBounds cb = cloth_pc->GetConservativeBoundsNoGpuSync();
            if (cb.SphereRadius > 0.0) {
                bx = static_cast<float>(cb.Origin.X);
                by = static_cast<float>(cb.Origin.Y);
                bz = static_cast<float>(cb.Origin.Z);
                br = static_cast<float>(cb.SphereRadius);
            }
        } else if (pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0) {
            bx = static_cast<float>(pc->Bounds.Origin.X);
            by = static_cast<float>(pc->Bounds.Origin.Y);
            bz = static_cast<float>(pc->Bounds.Origin.Z);
            br = static_cast<float>(pc->Bounds.SphereRadius);
        }

        uint32_t mat_id = 0u;
        if (UMaterialInterface* mat = pc->GetMaterial(0); mat && mat->ObjectId.IsValid()) {
            mat_id = HashUuidToU32(mat->ObjectId);
        }

        uint32_t mesh_bucket = static_cast<uint32_t>(pc->PrimitiveKind);
        if (pc->PrimitiveKind == EPrimitiveKind::StaticMesh) {
            if (auto* smc = Cast<UStaticMeshComponent>(pc); smc && smc->StaticMesh && smc->StaticMesh->ObjectId.IsValid()) {
                mesh_bucket = HashUuidToU32(smc->StaticMesh->ObjectId);
            }
        }

        const Uuid7 pick_key = (owner && owner->ObjectId.IsValid()) ? owner->ObjectId : pc->ObjectId;
        const uint32_t pick_id = GetOrAssignPickId(pick_key);
        const bool is_visible = pc->IsVisible() && (!owner || !owner->IsHidden());
        const uint32_t flags = kFlagActive | (is_visible ? kFlagVisible : 0u);

        sync_entry(pc->ObjectId, world_xf, bx, by, bz, br, mat_id, mesh_bucket, pick_id, flags);
    }

    // 2. Sync live AActors without registered UPrimitiveComponents keyed by actor ObjectId (UUIDv7)
    for (AActor* actor : world->Actors) {
        if (!actor || actor->IsGarbage() || actor->IsActorBeingDestroyed() || !actor->ObjectId.IsValid()) {
            continue;
        }
        if (actors_with_primitives.find(actor->ObjectId) != actors_with_primitives.end()) {
            continue;
        }

        const FTransform world_xf = actor->GetActorTransform();
        float bx = static_cast<float>(world_xf.Translation.X);
        float by = static_cast<float>(world_xf.Translation.Y);
        float bz = static_cast<float>(world_xf.Translation.Z);
        float br = ComputeFallbackRadius(world_xf);

        if (actor->RootComponent && actor->RootComponent->bBoundsValid && actor->RootComponent->Bounds.SphereRadius > 0.0) {
            bx = static_cast<float>(actor->RootComponent->Bounds.Origin.X);
            by = static_cast<float>(actor->RootComponent->Bounds.Origin.Y);
            bz = static_cast<float>(actor->RootComponent->Bounds.Origin.Z);
            br = static_cast<float>(actor->RootComponent->Bounds.SphereRadius);
        }

        const uint32_t pick_id = GetOrAssignPickId(actor->ObjectId);
        const bool is_visible = !actor->IsHidden() && (!actor->RootComponent || actor->RootComponent->IsVisible());
        const uint32_t flags = kFlagActive | (is_visible ? kFlagVisible : 0u);

        sync_entry(actor->ObjectId, world_xf, bx, by, bz, br, 0u, 0u, pick_id, flags);
    }

    // 3. Remove any previously tracked world entities that were destroyed or unregistered
    size_t i = 0;
    while (i < world_tracked_ids_.size()) {
        const Uuid7 id = world_tracked_ids_[i];
        auto it = entity_to_slot_.find(id);
        if (it == entity_to_slot_.end()) {
            world_tracked_ids_[i] = world_tracked_ids_.back();
            world_tracked_ids_.pop_back();
            continue;
        }
        const uint32_t slot = it->second;
        if (slot_world_epoch_[slot] != epoch) {
            RemoveInstance(id);
            ++changed_count;
            world_tracked_ids_[i] = world_tracked_ids_.back();
            world_tracked_ids_.pop_back();
            continue;
        }
        ++i;
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_sync_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return changed_count;
}

uint32_t FVioGpuSceneBuffer::SyncFromMassManager(const FVioMassEntityManager& mass,
                                                 uint32_t default_material_id,
                                                 uint32_t default_mesh_bucket) {
    const auto t0 = std::chrono::steady_clock::now();

    ++mass_sync_epoch_;
    const uint64_t epoch = mass_sync_epoch_;
    uint32_t changed_count = 0u;

    const size_t mass_entity_count = mass.GetEntityCount();
    const size_t needed_cap = active_instances_ + mass_entity_count;
    if (needed_cap > gpu_instances_.capacity()) {
        const uint32_t reserve_count = static_cast<uint32_t>(std::min<size_t>(needed_cap, UINT32_MAX));
        Reserve(reserve_count);
    }
    if (mass_tracked_ids_.capacity() < mass_entity_count) {
        mass_tracked_ids_.reserve(mass_entity_count);
    }

    const uint32_t default_flags = kFlagActive | kFlagVisible;
    const size_t num_archetypes = mass.GetArchetypeCount();

    for (size_t a = 0; a < num_archetypes; ++a) {
        const uint32_t arch_idx = static_cast<uint32_t>(a);
        const size_t num_chunks = mass.GetChunkCount(arch_idx);
        for (size_t c = 0; c < num_chunks; ++c) {
            const FMassChunk* chunk = mass.GetChunk(arch_idx, static_cast<uint32_t>(c));
            if (!chunk || chunk->IsEmpty()) continue;
            if ((chunk->ArchetypeMask & FMassArchetypeMask::Transform) == 0u) continue;

            const uint32_t count = chunk->Count;
            const bool has_avoid = (chunk->ArchetypeMask & FMassArchetypeMask::Avoidance) != 0u &&
                                   chunk->Radius.size() >= count;

            const Uuid7* ids = chunk->EntityIds.data();
            const float* px_arr = chunk->PosX.data();
            const float* py_arr = chunk->PosY.data();
            const float* pz_arr = chunk->PosZ.data();
            const float* yaw_arr = chunk->Yaw.data();
            const float* scale_arr = chunk->Scale.data();
            const float* rad_arr = has_avoid ? chunk->Radius.data() : nullptr;

            for (uint32_t r = 0; r < count; ++r) {
                const Uuid7& eid = ids[r];
                if (!eid.IsValid()) continue;

                const float px = px_arr[r];
                const float py = py_arr[r];
                const float pz = pz_arr[r];
                const float yaw = yaw_arr[r];
                const float s = scale_arr[r];
                const float abs_s = std::fabs(s);
                const float radius = std::max(1.0f, (rad_arr ? rad_arr[r] : 40.0f) * (abs_s > 1e-4f ? abs_s : 1.0f));

                float new_mat[12];
                WriteRowMajor3x4Yaw(px, py, pz, yaw, s, new_mat);

                auto it = entity_to_slot_.find(eid);
                if (it == entity_to_slot_.end()) {
                    const uint32_t slot = AllocateSlot();
                    FVioGpuSceneInstance& inst = gpu_instances_[slot];
                    std::memcpy(inst.world_matrix, new_mat, sizeof(new_mat));
                    std::memcpy(inst.prev_world_matrix, new_mat, sizeof(new_mat));

                    inst.bounds_sphere[0] = px;
                    inst.bounds_sphere[1] = py;
                    inst.bounds_sphere[2] = pz;
                    inst.bounds_sphere[3] = radius;

                    inst.material_mesh_flags[0] = default_material_id;
                    inst.material_mesh_flags[1] = default_mesh_bucket;
                    inst.material_mesh_flags[2] = slot + 1u;
                    inst.material_mesh_flags[3] = default_flags;

                    bounds_sphere_x_[slot] = px;
                    bounds_sphere_y_[slot] = py;
                    bounds_sphere_z_[slot] = pz;
                    bounds_sphere_r_[slot] = radius;
                    slot_flags_[slot] = default_flags;
                    slot_entity_ids_[slot] = eid;
                    slot_world_epoch_[slot] = 0u;
                    slot_mass_epoch_[slot] = epoch;

                    entity_to_slot_.emplace(eid, slot);
                    mass_tracked_ids_.push_back(eid);
                    ++active_instances_;
                    MarkDirty(slot);
                    ++changed_count;
                    continue;
                }

                const uint32_t slot = it->second;
                if (slot_mass_epoch_[slot] == 0u) {
                    mass_tracked_ids_.push_back(eid);
                }
                slot_mass_epoch_[slot] = epoch;

                FVioGpuSceneInstance& inst = gpu_instances_[slot];
                const bool mat_changed = MatricesDiffer(inst.world_matrix, new_mat);
                const bool bounds_changed = SpheresDiffer(inst.bounds_sphere, px, py, pz, radius);
                const bool meta_changed =
                    inst.material_mesh_flags[0] != default_material_id ||
                    inst.material_mesh_flags[1] != default_mesh_bucket;

                if (mat_changed || bounds_changed || meta_changed) {
                    std::memcpy(inst.prev_world_matrix, inst.world_matrix, sizeof(inst.world_matrix));
                    std::memcpy(inst.world_matrix, new_mat, sizeof(new_mat));

                    inst.bounds_sphere[0] = px;
                    inst.bounds_sphere[1] = py;
                    inst.bounds_sphere[2] = pz;
                    inst.bounds_sphere[3] = radius;

                    inst.material_mesh_flags[0] = default_material_id;
                    inst.material_mesh_flags[1] = default_mesh_bucket;

                    bounds_sphere_x_[slot] = px;
                    bounds_sphere_y_[slot] = py;
                    bounds_sphere_z_[slot] = pz;
                    bounds_sphere_r_[slot] = radius;

                    MarkDirty(slot);
                    ++changed_count;
                }
            }
        }
    }

    // Remove any previously tracked Mass entities that were destroyed
    size_t i = 0;
    while (i < mass_tracked_ids_.size()) {
        const Uuid7 id = mass_tracked_ids_[i];
        auto it = entity_to_slot_.find(id);
        if (it == entity_to_slot_.end()) {
            mass_tracked_ids_[i] = mass_tracked_ids_.back();
            mass_tracked_ids_.pop_back();
            continue;
        }
        const uint32_t slot = it->second;
        if (slot_mass_epoch_[slot] != epoch) {
            RemoveInstance(id);
            ++changed_count;
            mass_tracked_ids_[i] = mass_tracked_ids_.back();
            mass_tracked_ids_.pop_back();
            continue;
        }
        ++i;
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_sync_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return changed_count;
}

uint32_t FVioGpuSceneBuffer::FrustumCullCpu(const float planes[6][4],
                                            std::vector<uint32_t>& out_visible_slots) const {
    out_visible_slots.clear();
    if (!planes || slot_flags_.empty()) {
        return 0u;
    }

    const uint32_t count = static_cast<uint32_t>(slot_flags_.size());
    if (out_visible_slots.capacity() < active_instances_) {
        out_visible_slots.reserve(active_instances_);
    }

    // Hoist all 6 frustum planes into registers for tight linear SoA scan
    const float p0x = planes[0][0], p0y = planes[0][1], p0z = planes[0][2], p0w = planes[0][3];
    const float p1x = planes[1][0], p1y = planes[1][1], p1z = planes[1][2], p1w = planes[1][3];
    const float p2x = planes[2][0], p2y = planes[2][1], p2z = planes[2][2], p2w = planes[2][3];
    const float p3x = planes[3][0], p3y = planes[3][1], p3z = planes[3][2], p3w = planes[3][3];
    const float p4x = planes[4][0], p4y = planes[4][1], p4z = planes[4][2], p4w = planes[4][3];
    const float p5x = planes[5][0], p5y = planes[5][1], p5z = planes[5][2], p5w = planes[5][3];

    const uint32_t* __restrict flags = slot_flags_.data();
    const float* __restrict bx = bounds_sphere_x_.data();
    const float* __restrict by = bounds_sphere_y_.data();
    const float* __restrict bz = bounds_sphere_z_.data();
    const float* __restrict br = bounds_sphere_r_.data();

    for (uint32_t i = 0; i < count; ++i) {
        if ((flags[i] & kFlagActive) == 0u) {
            continue;
        }
        const float r = br[i];
        if (r > 0.0f) {
            const float x = bx[i];
            const float y = by[i];
            const float z = bz[i];
            const float neg_r = -r;
            if (p0x * x + p0y * y + p0z * z + p0w < neg_r) continue;
            if (p1x * x + p1y * y + p1z * z + p1w < neg_r) continue;
            if (p2x * x + p2y * y + p2z * z + p2w < neg_r) continue;
            if (p3x * x + p3y * y + p3z * z + p3w < neg_r) continue;
            if (p4x * x + p4y * y + p4z * z + p4w < neg_r) continue;
            if (p5x * x + p5y * y + p5z * z + p5w < neg_r) continue;
        }
        out_visible_slots.push_back(i);
    }

    return static_cast<uint32_t>(out_visible_slots.size());
}

FVioGpuSceneStats FVioGpuSceneBuffer::GetStats() const {
    FVioGpuSceneStats s{};
    s.scene_id = scene_id_;
    s.total_slots = static_cast<uint32_t>(gpu_instances_.size());
    s.active_instances = active_instances_;
    s.dirty_uploaded_last_frame = dirty_uploaded_last_frame_;
    s.free_slots = static_cast<uint32_t>(free_slots_.size());
    s.gpu_bytes = gpu_instances_.size() * sizeof(FVioGpuSceneInstance);
    s.last_sync_ms = last_sync_ms_;
    s.sync_generation = sync_generation_;
    return s;
}

} // namespace ooo
