#include "ooo/vio_gpu_scene.h"
#include "ooo/rhi.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_mass_ecs.h"
#include "ooo/vio_sim_ext.h"

#include "ue/Camera/CameraActor.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/GameFramework/HUD.h"
#include "ue/GameFramework/Pawn.h"
#include "ue/Materials/MaterialInterface.h"

#include <algorithm>
#include <atomic>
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
    const FVector& s = xf.Scale3D;
    const FVector& t = xf.Translation;
    double qx = xf.Rotation.X;
    double qy = xf.Rotation.Y;
    double qz = xf.Rotation.Z;
    double qw = xf.Rotation.W;
    const double len2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (len2 > 1e-16) {
        if (std::fabs(len2 - 1.0) > 1e-6) {
            const double inv_len = 1.0 / std::sqrt(len2);
            qx *= inv_len;
            qy *= inv_len;
            qz *= inv_len;
            qw *= inv_len;
        }
    } else {
        qx = 0.0; qy = 0.0; qz = 0.0; qw = 1.0;
    }

    const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const double wx = qw * qx, wy = qw * qy, wz = qw * qz;

    out[0]  = static_cast<float>((1.0 - 2.0 * (yy + zz)) * s.X);
    out[1]  = static_cast<float>(2.0 * (xy - wz) * s.Y);
    out[2]  = static_cast<float>(2.0 * (xz + wy) * s.Z);
    out[3]  = static_cast<float>(t.X);

    out[4]  = static_cast<float>(2.0 * (xy + wz) * s.X);
    out[5]  = static_cast<float>((1.0 - 2.0 * (xx + zz)) * s.Y);
    out[6]  = static_cast<float>(2.0 * (yz - wx) * s.Z);
    out[7]  = static_cast<float>(t.Y);

    out[8]  = static_cast<float>(2.0 * (xz - wy) * s.X);
    out[9]  = static_cast<float>(2.0 * (yz + wx) * s.Y);
    out[10] = static_cast<float>((1.0 - 2.0 * (xx + yy)) * s.Z);
    out[11] = static_cast<float>(t.Z);
}

// Reusable per-frame open-addressed pointer set with generation-stamped O(1) clear (0 per-frame heap allocs).
class FlatPtrEpochSet {
public:
    void Reset(size_t expected_count) {
        size_t want = 64u;
        const size_t min_cap = std::max<size_t>(expected_count * 2u + 16u, 64u);
        while (want < min_cap) want <<= 1u;
        if (slots_.size() < want) {
            slots_.assign(want, Slot{});
            gen_ = 1u;
        } else {
            ++gen_;
            if (gen_ == 0u) {
                for (auto& sl : slots_) sl.gen = 0u;
                gen_ = 1u;
            }
        }
        count_ = 0u;
    }

    inline void Insert(const void* ptr) {
        if ((count_ + 1u) * 10u >= slots_.size() * 7u) {
            Grow();
        }
        const size_t mask = slots_.size() - 1u;
        size_t idx = HashPtr(ptr) & mask;
        while (slots_[idx].gen == gen_) {
            if (slots_[idx].ptr == ptr) return;
            idx = (idx + 1u) & mask;
        }
        slots_[idx].ptr = ptr;
        slots_[idx].gen = gen_;
        ++count_;
    }

    inline bool Contains(const void* ptr) const {
        if (slots_.empty() || count_ == 0u) return false;
        const size_t mask = slots_.size() - 1u;
        size_t idx = HashPtr(ptr) & mask;
        while (slots_[idx].gen == gen_) {
            if (slots_[idx].ptr == ptr) return true;
            idx = (idx + 1u) & mask;
        }
        return false;
    }

private:
    struct Slot {
        const void* ptr = nullptr;
        uint32_t gen = 0u;
    };

    static inline size_t HashPtr(const void* p) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p);
        v ^= v >> 16;
        v *= 0x45d9f3bULL;
        v ^= v >> 16;
        return static_cast<size_t>(v);
    }

    void Grow() {
        std::vector<Slot> old = std::move(slots_);
        const size_t new_cap = std::max<size_t>(old.size() * 2u, 64u);
        slots_.assign(new_cap, Slot{});
        const uint32_t old_gen = gen_;
        gen_ = 1u;
        const size_t mask = new_cap - 1u;
        for (const auto& sl : old) {
            if (sl.gen != old_gen) continue;
            size_t idx = HashPtr(sl.ptr) & mask;
            while (slots_[idx].gen == gen_) idx = (idx + 1u) & mask;
            slots_[idx].ptr = sl.ptr;
            slots_[idx].gen = gen_;
        }
    }

    std::vector<Slot> slots_;
    uint32_t gen_ = 1u;
    size_t count_ = 0u;
};

// Non-renderable framework actors (cameras, controllers, HUD, game modes) have no primitive geometry;
// excluding them from Step 2 avoids spurious per-frame dirty uploads (and DX12 GPU sync stalls) during camera flythroughs.
inline bool IsNonRenderableFrameworkActorClass(const UClass* cls) {
    static const UClass* const kCamCls = ACameraActor::StaticClass();
    static const UClass* const kCtrlCls = AController::StaticClass();
    static const UClass* const kHudCls = AHUD::StaticClass();
    static const UClass* const kGmCls = AGameModeBase::StaticClass();
    static const UClass* const kActorCls = AActor::StaticClass();
    if (!cls || cls == kActorCls) return false;
    if (cls == kCamCls || cls == kCtrlCls || cls == kHudCls || cls == kGmCls) return true;
    struct Entry { const UClass* cls; bool skip; };
    thread_local Entry kCache[32]{};
    thread_local uint32_t kCount = 0u;
    for (uint32_t i = 0u; i < kCount; ++i) {
        if (kCache[i].cls == cls) return kCache[i].skip;
    }
    const bool skip = cls->IsChildOf(kCamCls) || cls->IsChildOf(kCtrlCls) ||
                      cls->IsChildOf(kHudCls) || cls->IsChildOf(kGmCls);
    if (kCount < 32u) kCache[kCount++] = {cls, skip};
    return skip;
}

// Cross-thread atomic invalidation counter bumped by any direct mutator (Clear/Upsert/Update/Remove)
// so a thread_local SyncFromWorld fast cache can never serve stale state after another thread mutates the buffer.
static std::atomic<uint64_t> g_gpu_scene_mutation_seq{1u};

inline void BumpGpuSceneMutationSeq() {
    g_gpu_scene_mutation_seq.fetch_add(1u, std::memory_order_acq_rel);
}

// Per-slot unchanged-static fast-path cache for SyncFromWorld (invalidated on any direct API mutation or scene switch).
struct GpuScenePrimFastCache {
    Uuid7 scene_id{};
    uint64_t expected_prev_epoch = 0u;
    uint64_t expected_mutation_seq = 0u;
    struct Entry {
        Uuid7 entity_id{};
        Uuid7 pick_key{};
        Uuid7 mat0_id{};
        Uuid7 mesh_id{};
        FTransform rel_xf = FTransform::Identity;
        float bx = 0.f, by = 0.f, bz = 0.f, br = 0.f;
        uint32_t flags = 0u;
        uint32_t slot = UINT32_MAX;
    };
    std::vector<Entry> prims;
    std::vector<Entry> actors;
};

static GpuScenePrimFastCache& ThreadFastCache() {
    thread_local GpuScenePrimFastCache cache;
    return cache;
}

inline bool TransformsBitEqual(const FTransform& a, const FTransform& b) {
    return a.Translation.X == b.Translation.X && a.Translation.Y == b.Translation.Y && a.Translation.Z == b.Translation.Z &&
           a.Rotation.X == b.Rotation.X && a.Rotation.Y == b.Rotation.Y && a.Rotation.Z == b.Rotation.Z && a.Rotation.W == b.Rotation.W &&
           a.Scale3D.X == b.Scale3D.X && a.Scale3D.Y == b.Scale3D.Y && a.Scale3D.Z == b.Scale3D.Z;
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
    BumpGpuSceneMutationSeq();
    auto& fc = ThreadFastCache();
    if (fc.scene_id == scene_id_) fc.scene_id = Uuid7::Nil();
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
    BumpGpuSceneMutationSeq();
    if (auto& fc = ThreadFastCache(); fc.scene_id == scene_id_) fc.scene_id = Uuid7::Nil();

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
    BumpGpuSceneMutationSeq();
    if (auto& fc = ThreadFastCache(); fc.scene_id == scene_id_) fc.scene_id = Uuid7::Nil();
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
    BumpGpuSceneMutationSeq();
    if (auto& fc = ThreadFastCache(); fc.scene_id == scene_id_) fc.scene_id = Uuid7::Nil();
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
                          uint32_t flags) -> uint32_t {
        if (!eid.IsValid()) return UINT32_MAX;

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
            return slot;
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
        return slot;
    };

    thread_local FlatPtrEpochSet actors_with_primitives;
    actors_with_primitives.Reset(static_cast<size_t>(world->PrimitiveComponents.Num()));

    auto& fc = ThreadFastCache();
    const uint64_t cur_mut_seq = g_gpu_scene_mutation_seq.load(std::memory_order_acquire);
    const bool fc_valid = (fc.scene_id == scene_id_ &&
                           fc.expected_prev_epoch == (epoch - 1u) &&
                           fc.expected_mutation_seq == cur_mut_seq);
    const size_t num_prims = static_cast<size_t>(world->PrimitiveComponents.Num());
    const size_t num_actors = static_cast<size_t>(world->Actors.Num());
    if (!fc_valid) {
        fc.prims.assign(num_prims, GpuScenePrimFastCache::Entry{});
        fc.actors.assign(num_actors, GpuScenePrimFastCache::Entry{});
    } else {
        if (fc.prims.size() != num_prims) fc.prims.resize(num_prims);
        if (fc.actors.size() != num_actors) fc.actors.resize(num_actors);
    }

    // 1. Sync all live UPrimitiveComponents keyed by component ObjectId (UUIDv7)
    for (size_t pi = 0u; pi < num_prims; ++pi) {
        UPrimitiveComponent* pc = world->PrimitiveComponents[static_cast<int32>(pi)];
        if (!pc || pc->IsGarbage() || !pc->ObjectId.IsValid()) {
            fc.prims[pi].slot = UINT32_MAX;
            continue;
        }

        AActor* owner = pc->GetOwner();
        if (!owner) {
            owner = Cast<AActor>(pc->GetOuter());
        }
        if (owner && (owner->IsGarbage() || owner->IsActorBeingDestroyed())) {
            fc.prims[pi].slot = UINT32_MAX;
            continue;
        }

        if (owner) {
            actors_with_primitives.Insert(owner);
        }

        const Uuid7 pick_key = (owner && owner->ObjectId.IsValid()) ? owner->ObjectId : pc->ObjectId;
        const bool is_visible = pc->IsVisible() && (!owner || !owner->IsHidden());
        const uint32_t flags = kFlagActive | (is_visible ? kFlagVisible : 0u);

        // O(1) unchanged primitive fast-path (works for BOTH attached and unattached primitives whenever bWorldTransformDirty == false!)
        if (fc_valid && !pc->bWorldTransformDirty &&
            pc->PrimitiveKind != EPrimitiveKind::Groom &&
            pc->PrimitiveKind != EPrimitiveKind::ProceduralMesh &&
            pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0) {
            auto& ce = fc.prims[pi];
            if (ce.slot < slot_entity_ids_.size() &&
                ce.entity_id == pc->ObjectId &&
                slot_entity_ids_[ce.slot] == pc->ObjectId &&
                slot_world_epoch_[ce.slot] == (epoch - 1u) &&
                ce.flags == flags &&
                ce.pick_key == pick_key &&
                TransformsBitEqual(pc->CachedWorldTransform, ce.rel_xf) &&
                static_cast<float>(pc->Bounds.Origin.X) == ce.bx &&
                static_cast<float>(pc->Bounds.Origin.Y) == ce.by &&
                static_cast<float>(pc->Bounds.Origin.Z) == ce.bz &&
                static_cast<float>(pc->Bounds.SphereRadius) == ce.br) {
                UMaterialInterface* mat0 = pc->GetMaterial(0);
                const Uuid7 m0_id = (mat0 && mat0->ObjectId.IsValid()) ? mat0->ObjectId : Uuid7::Nil();
                Uuid7 sm_id = Uuid7::Nil();
                if (pc->PrimitiveKind == EPrimitiveKind::StaticMesh) {
                    const auto* smc = static_cast<const UStaticMeshComponent*>(pc);
                    if (smc->StaticMesh && smc->StaticMesh->ObjectId.IsValid()) sm_id = smc->StaticMesh->ObjectId;
                }
                if (m0_id == ce.mat0_id && sm_id == ce.mesh_id) {
                    slot_world_epoch_[ce.slot] = epoch;
                    continue;
                }
            }
        }

        const FTransform world_xf = pc->GetComponentTransform();
        const auto* groom_pc = (pc->PrimitiveKind == EPrimitiveKind::Groom) ? static_cast<const UVioGroomComponent*>(pc) : nullptr;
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
        Uuid7 m0_id = Uuid7::Nil();
        if (UMaterialInterface* mat = pc->GetMaterial(0); mat && mat->ObjectId.IsValid()) {
            m0_id = mat->ObjectId;
            mat_id = HashUuidToU32(m0_id);
        }

        uint32_t mesh_bucket = static_cast<uint32_t>(pc->PrimitiveKind);
        Uuid7 sm_id = Uuid7::Nil();
        if (pc->PrimitiveKind == EPrimitiveKind::StaticMesh) {
            const auto* smc = static_cast<const UStaticMeshComponent*>(pc);
            if (smc->StaticMesh && smc->StaticMesh->ObjectId.IsValid()) {
                sm_id = smc->StaticMesh->ObjectId;
                mesh_bucket = HashUuidToU32(sm_id);
            }
        }

        const uint32_t pick_id = GetOrAssignPickId(pick_key);
        const uint32_t slot = sync_entry(pc->ObjectId, world_xf, bx, by, bz, br, mat_id, mesh_bucket, pick_id, flags);
        if (!pc->bWorldTransformDirty &&
            pc->PrimitiveKind != EPrimitiveKind::Groom &&
            pc->PrimitiveKind != EPrimitiveKind::ProceduralMesh &&
            pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0) {
            auto& ce = fc.prims[pi];
            ce.entity_id = pc->ObjectId;
            ce.pick_key = pick_key;
            ce.mat0_id = m0_id;
            ce.mesh_id = sm_id;
            ce.rel_xf = world_xf;
            ce.bx = bx; ce.by = by; ce.bz = bz; ce.br = br;
            ce.flags = flags;
            ce.slot = slot;
        } else {
            fc.prims[pi].slot = UINT32_MAX;
        }
    }

    // 2. Sync live AActors without registered UPrimitiveComponents keyed by actor ObjectId (UUIDv7)
    for (size_t ai = 0u; ai < num_actors; ++ai) {
        AActor* actor = world->Actors[static_cast<int32>(ai)];
        if (!actor || actor->IsGarbage() || actor->IsActorBeingDestroyed() || !actor->ObjectId.IsValid()) {
            fc.actors[ai].slot = UINT32_MAX;
            continue;
        }
        if (actors_with_primitives.Contains(actor)) {
            fc.actors[ai].slot = UINT32_MAX;
            continue;
        }
        if (IsNonRenderableFrameworkActorClass(actor->GetClass())) {
            fc.actors[ai].slot = UINT32_MAX;
            continue;
        }

        const bool is_visible = !actor->IsHidden() && (!actor->RootComponent || actor->RootComponent->IsVisible());
        const uint32_t flags = kFlagActive | (is_visible ? kFlagVisible : 0u);
        if (fc_valid && actor->RootComponent && !actor->RootComponent->bWorldTransformDirty) {
            auto& ce = fc.actors[ai];
            const bool has_rb = actor->RootComponent->bBoundsValid && actor->RootComponent->Bounds.SphereRadius > 0.0;
            const float bx_c = has_rb ? static_cast<float>(actor->RootComponent->Bounds.Origin.X) : static_cast<float>(actor->RootComponent->CachedWorldTransform.Translation.X);
            const float by_c = has_rb ? static_cast<float>(actor->RootComponent->Bounds.Origin.Y) : static_cast<float>(actor->RootComponent->CachedWorldTransform.Translation.Y);
            const float bz_c = has_rb ? static_cast<float>(actor->RootComponent->Bounds.Origin.Z) : static_cast<float>(actor->RootComponent->CachedWorldTransform.Translation.Z);
            const float br_c = has_rb ? static_cast<float>(actor->RootComponent->Bounds.SphereRadius) : ComputeFallbackRadius(actor->RootComponent->CachedWorldTransform);
            if (ce.slot < slot_entity_ids_.size() &&
                ce.entity_id == actor->ObjectId &&
                slot_entity_ids_[ce.slot] == actor->ObjectId &&
                slot_world_epoch_[ce.slot] == (epoch - 1u) &&
                ce.flags == flags &&
                TransformsBitEqual(actor->RootComponent->CachedWorldTransform, ce.rel_xf) &&
                bx_c == ce.bx && by_c == ce.by && bz_c == ce.bz && br_c == ce.br) {
                slot_world_epoch_[ce.slot] = epoch;
                continue;
            }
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
        const uint32_t slot = sync_entry(actor->ObjectId, world_xf, bx, by, bz, br, 0u, 0u, pick_id, flags);
        if (actor->RootComponent && !actor->RootComponent->bWorldTransformDirty) {
            auto& ce = fc.actors[ai];
            ce.entity_id = actor->ObjectId;
            ce.rel_xf = world_xf;
            ce.bx = bx; ce.by = by; ce.bz = bz; ce.br = br;
            ce.flags = flags;
            ce.slot = slot;
        } else {
            fc.actors[ai].slot = UINT32_MAX;
        }
    }

    // 3. Remove any previously tracked world entities that were destroyed or unregistered
    bool any_removed_for_fc = false;
    if (slot_world_epoch_.size() <= world_tracked_ids_.size() * 4u + 256u) {
        const size_t n_slots = slot_world_epoch_.size();
        const uint64_t* __restrict epochs = slot_world_epoch_.data();
        for (size_t slot = 0; slot < n_slots; ++slot) {
            const uint64_t e = epochs[slot];
            if (e != 0u && e != epoch) {
                const Uuid7 id = slot_entity_ids_[slot];
                RemoveInstance(id);
                ++changed_count;
                any_removed_for_fc = true;
            }
        }
        if (any_removed_for_fc || !fc_valid || world_tracked_ids_.size() > active_instances_) {
            world_tracked_ids_.clear();
            for (size_t slot = 0; slot < n_slots; ++slot) {
                if (epochs[slot] == epoch) {
                    world_tracked_ids_.push_back(slot_entity_ids_[slot]);
                }
            }
        }
    } else {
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
                any_removed_for_fc = true;
                world_tracked_ids_[i] = world_tracked_ids_.back();
                world_tracked_ids_.pop_back();
                continue;
            }
            ++i;
        }
    }
    if (!any_removed_for_fc) {
        fc.scene_id = scene_id_;
        fc.expected_prev_epoch = epoch;
        fc.expected_mutation_seq = g_gpu_scene_mutation_seq.load(std::memory_order_acquire);
    } else {
        fc.scene_id = Uuid7::Nil();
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
                    if (slot_world_epoch_[slot] != 0u) BumpGpuSceneMutationSeq();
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
                    if (slot_world_epoch_[slot] != 0u) BumpGpuSceneMutationSeq();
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
