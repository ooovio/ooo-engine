#include "ooovio/vio_world_checkpoint.h"

#include "Hash/Blake3.h"
#include "ooovio/job_system.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/GameFramework/Character.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace ooovio {

FVioWorldCheckpoint FVioWorldCheckpointManager::CaptureSnapshot(const UWorld* world,
                                                                const VioArticulatedWorld* physics,
                                                                uint64_t rng_seed) {
    FVioWorldCheckpoint cp;
    cp.rng_seed = rng_seed;

    if (world) {
        cp.source_world_id = world->ObjectId;
        cp.world_time_seconds = world->TimeSeconds;
        cp.actors.reserve(static_cast<size_t>(world->Actors.Num()));
        for (AActor* act : world->Actors) {
            if (!act || act->IsActorBeingDestroyed()) continue;
            FVioActorCheckpoint acp;
            acp.actor_id = act->ObjectId;
            acp.class_name = act->GetClass() ? act->GetClass()->GetName().Std() : "AActor";
            acp.actor_name = act->GetName().Std();
            acp.location = act->GetActorLocation();
            acp.rotation = act->GetActorRotation();
            acp.scale = act->GetActorScale3D();
            acp.hidden = act->bHidden;
            if (auto* ch = Cast<ACharacter>(act); ch && ch->GetCharacterMovement()) {
                acp.velocity = ch->GetCharacterMovement()->Velocity;
            }
            if (auto* asc = act->FindComponentByClass<UAbilitySystemComponent>()) {
                for (const auto& [k, attr] : asc->Attributes) {
                    acp.gas_attributes[k] = attr;
                }
            }
            acp.dynamic_props = VioScriptVM::Get().GetAllDynamicProperties(act->ObjectId);
            cp.actors.push_back(std::move(acp));
        }
    }

    if (physics) {
        for (const auto& [bid, body] : physics->Bodies()) {
            FVioPhysicsBodyCheckpoint bcp;
            bcp.body_id = bid;
            bcp.position = body.position;
            bcp.rotation = body.rotation;
            bcp.linear_velocity = body.linear_velocity;
            bcp.angular_velocity = body.angular_velocity;
            cp.physics_bodies.push_back(bcp);
        }
    }

    return cp;
}

bool FVioWorldCheckpointManager::RestoreSnapshot(const FVioWorldCheckpoint& cp,
                                                 UWorld* world,
                                                 VioArticulatedWorld* physics) {
    if (!world) return false;

    world->TimeSeconds = cp.world_time_seconds;

    std::unordered_map<Uuid7, AActor*> live_by_id;
    live_by_id.reserve(static_cast<size_t>(world->Actors.Num()));
    for (AActor* a : world->Actors) {
        if (a && !a->IsActorBeingDestroyed()) live_by_id[a->ObjectId] = a;
    }

    for (const auto& acp : cp.actors) {
        auto ait = live_by_id.find(acp.actor_id);
        if (ait == live_by_id.end() || !ait->second) continue;
        AActor* act = ait->second;
        act->SetActorLocation(acp.location);
        act->SetActorRotation(acp.rotation);
        act->SetActorScale3D(acp.scale);
        act->SetActorHiddenInGame(acp.hidden);
        if (auto* ch = Cast<ACharacter>(act); ch && ch->GetCharacterMovement()) {
            ch->GetCharacterMovement()->Velocity = acp.velocity;
        }
        if (auto* asc = act->FindComponentByClass<UAbilitySystemComponent>()) {
            for (auto attr_it = asc->Attributes.begin(); attr_it != asc->Attributes.end(); ) {
                if (acp.gas_attributes.find(attr_it->first) == acp.gas_attributes.end()) {
                    attr_it = asc->Attributes.erase(attr_it);
                } else {
                    ++attr_it;
                }
            }
            for (const auto& [k, val] : acp.gas_attributes) {
                asc->SetNumericAttributeBase(FName(k.c_str()), val);
            }
        }
        for (const auto& [pk, pv] : acp.dynamic_props) {
            VioScriptVM::Get().SetDynamicProperty(act->ObjectId, pk, pv);
        }
    }

    if (physics) {
        for (const auto& bcp : cp.physics_bodies) {
            if (auto* b = physics->FindBody(bcp.body_id)) {
                b->position = bcp.position;
                b->rotation = bcp.rotation;
                b->linear_velocity = bcp.linear_velocity;
                b->angular_velocity = bcp.angular_velocity;
            }
        }
    }
    return true;
}

Uuid7 FVioWorldCheckpointManager::CaptureCheckpoint(UWorld* world,
                                                    const VioArticulatedWorld* physics,
                                                    uint64_t rng_seed) {
    if (!world) return Uuid7::Nil();
    FVioWorldCheckpoint cp = CaptureSnapshot(world, physics, rng_seed);
    Uuid7 cid = cp.checkpoint_id;
    checkpoints_[cid] = std::move(cp);
    return cid;
}

bool FVioWorldCheckpointManager::RestoreCheckpoint(const Uuid7& checkpoint_id,
                                                   UWorld* world,
                                                   VioArticulatedWorld* physics) const {
    if (!world) return false;
    auto it = checkpoints_.find(checkpoint_id);
    if (it == checkpoints_.end()) return false;
    return RestoreSnapshot(it->second, world, physics);
}

UWorld* FVioWorldCheckpointManager::ForkWorldFromCheckpoint(
    const Uuid7& checkpoint_id,
    std::unordered_map<Uuid7, Uuid7>* out_actor_id_map) const {
    auto it = checkpoints_.find(checkpoint_id);
    if (it == checkpoints_.end()) return nullptr;
    const FVioWorldCheckpoint& cp = it->second;

    UWorld* forked = NewObject<UWorld>(nullptr, FName(TEXT("ForkedWorld")));
    forked->TimeSeconds = cp.world_time_seconds;
    if (out_actor_id_map) out_actor_id_map->clear();

    for (const auto& acp : cp.actors) {
        AActor* a = forked->SpawnActor<AActor>(acp.location, acp.rotation);
        if (!a) continue;
        if (!a->GetRootComponent()) {
            auto* rc = a->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root")));
            a->SetRootComponent(rc);
        }
        a->SetActorLocationAndRotation(acp.location, acp.rotation);
        a->SetActorScale3D(acp.scale);
        a->SetActorHiddenInGame(acp.hidden);
        if (out_actor_id_map) (*out_actor_id_map)[acp.actor_id] = a->ObjectId;
        for (const auto& [pk, pv] : acp.dynamic_props) {
            VioScriptVM::Get().SetDynamicProperty(a->ObjectId, pk, pv);
        }
        if (!acp.gas_attributes.empty()) {
            auto* asc = NewObject<UAbilitySystemComponent>(a, FName(TEXT("AbilitySystemComponent")));
            asc->OwnerPrivate = a;
            a->OwnedComponents.Add(asc);
            for (const auto& [ak, av] : acp.gas_attributes) {
                asc->SetNumericAttributeBase(FName(ak.c_str()), av);
            }
        }
    }
    return forked;
}

bool FVioWorldCheckpointManager::DiffCheckpoints(const Uuid7& from_id,
                                                 const Uuid7& to_id,
                                                 FVioCheckpointDiff& out_diff) const {
    auto it_a = checkpoints_.find(from_id);
    auto it_b = checkpoints_.find(to_id);
    if (it_a == checkpoints_.end() || it_b == checkpoints_.end()) return false;

    const auto& a = it_a->second;
    const auto& b = it_b->second;
    out_diff = FVioCheckpointDiff{};
    out_diff.from_checkpoint_id = from_id;
    out_diff.to_checkpoint_id = to_id;
    out_diff.time_delta_seconds = b.world_time_seconds - a.world_time_seconds;

    std::unordered_map<Uuid7, const FVioActorCheckpoint*> map_a, map_b;
    for (const auto& ac : a.actors) map_a[ac.actor_id] = &ac;
    for (const auto& ac : b.actors) map_b[ac.actor_id] = &ac;

    for (const auto& [id, pa] : map_a) {
        auto bit = map_b.find(id);
        if (bit == map_b.end()) {
            out_diff.removed_actors.push_back(id);
            continue;
        }
        const auto* pb = bit->second;
        const double dp = (pb->location - pa->location).Size();
        const double dr = std::fabs(pb->rotation.Pitch - pa->rotation.Pitch) +
                          std::fabs(pb->rotation.Yaw - pa->rotation.Yaw) +
                          std::fabs(pb->rotation.Roll - pa->rotation.Roll);
        const bool vis_chg = (pb->hidden != pa->hidden);
        std::vector<std::string> chg_attrs;
        for (const auto& [ak, av] : pb->gas_attributes) {
            auto ait = pa->gas_attributes.find(ak);
            if (ait == pa->gas_attributes.end() || std::fabs(ait->second - av) > 1e-4f) {
                chg_attrs.push_back(ak);
            }
        }
        if (dp > 1e-3 || dr > 1e-3 || vis_chg || !chg_attrs.empty()) {
            FVioCheckpointActorDelta d;
            d.actor_id = id;
            d.actor_name = pb->actor_name;
            d.position_delta_cm = dp;
            d.rotation_delta_deg = dr;
            d.visibility_changed = vis_chg;
            d.changed_attributes = std::move(chg_attrs);
            out_diff.actor_deltas.push_back(std::move(d));
        }
    }
    for (const auto& [id, pb] : map_b) {
        if (map_a.find(id) == map_a.end()) out_diff.added_actors.push_back(id);
    }
    return true;
}

const FVioWorldCheckpoint* FVioWorldCheckpointManager::FindCheckpoint(const Uuid7& checkpoint_id) const {
    auto it = checkpoints_.find(checkpoint_id);
    return (it != checkpoints_.end()) ? &it->second : nullptr;
}

// ============================================================================
// FVioWorldBatchPool — Parallel Multi-World Batch Simulation on JobSystem
// ============================================================================
FVioBatchSimResult FVioWorldBatchPool::RunParallelBatch(const FVioWorldCheckpoint& base_checkpoint,
                                                        const FVioBatchRolloutConfig& cfg) {
    FVioBatchSimResult res;
    const int n_worlds = std::clamp(cfg.world_count, 1, 64);
    const int n_steps = std::clamp(cfg.steps_per_world, 1, 2000);
    const float dt = std::clamp(cfg.delta_seconds, 1e-4f, 0.25f);

    res.world_count = n_worlds;
    res.steps_per_world = n_steps;
    res.outcomes.resize(static_cast<size_t>(n_worlds));

    // Pre-instantiate isolated UWorlds and Actors on the main thread (GC-safe),
    // then step all N worlds concurrently across all M2 Ultra CPU cores!
    struct IsolatedWorldSlot {
        UWorld* world = nullptr;
        uint64_t seed = 0;
        std::vector<FVector> initial_locs;
    };
    std::vector<IsolatedWorldSlot> slots(static_cast<size_t>(n_worlds));
    for (int w = 0; w < n_worlds; ++w) {
        UWorld* uw = NewObject<UWorld>(nullptr, FName(TEXT("BatchWorld")));
        uw->TimeSeconds = base_checkpoint.world_time_seconds;
        slots[static_cast<size_t>(w)].world = uw;
        slots[static_cast<size_t>(w)].seed = cfg.base_seed + static_cast<uint64_t>(w) * 2654435761ULL;
        for (const auto& acp : base_checkpoint.actors) {
            AActor* a = uw->SpawnActor<AActor>(acp.location, acp.rotation);
            if (a) {
                if (!a->GetRootComponent()) {
                    auto* rc = a->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root")));
                    a->SetRootComponent(rc);
                }
                a->SetActorLocationAndRotation(acp.location, acp.rotation);
                a->SetActorScale3D(acp.scale);
                a->SetActorHiddenInGame(acp.hidden);
                slots[static_cast<size_t>(w)].initial_locs.push_back(acp.location);
            }
        }
    }

    const double t0 = FPlatformTime::Seconds();
    JobSystem::Get().ParallelFor(static_cast<size_t>(n_worlds), 1u, [&](size_t begin, size_t end) {
        for (size_t wi_s = begin; wi_s < end; ++wi_s) {
        const int wi = static_cast<int>(wi_s);
        auto& slot = slots[wi_s];
        UWorld* uw = slot.world;
        uint64_t rng = slot.seed;
        auto nextRand = [&]() -> double {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t r = rng * 2685821657736338717ULL;
            return static_cast<double>(r & 0xFFFFFFu) / static_cast<double>(0x1000000u);
        };

        for (int s = 0; s < n_steps; ++s) {
            if (cfg.step_hook) {
                cfg.step_hook(wi, s, rng, uw);
            } else {
                // Default deterministic stochastic dynamics per world for headless rollout/fuzzing
                for (int32 ai = 0; ai < uw->Actors.Num(); ++ai) {
                    AActor* a = uw->Actors[ai];
                    if (!a || a->IsActorBeingDestroyed()) continue;
                    const double dx = (nextRand() - 0.5) * 40.0 * static_cast<double>(dt);
                    const double dy = (nextRand() - 0.5) * 40.0 * static_cast<double>(dt);
                    FVector p = a->GetActorLocation();
                    a->SetActorLocation(FVector(p.X + dx, p.Y + dy, p.Z));
                }
            }
            uw->TimeSeconds += static_cast<double>(dt);
        }

        FVioBatchWorldOutcome out;
        out.world_index = wi;
        out.world_id = uw->ObjectId;
        out.seed = slot.seed;
        out.final_time_seconds = uw->TimeSeconds;
        out.actor_count = uw->Actors.Num();
        double disp_sum = 0.0, z_sum = 0.0;
        for (int32 ai = 0; ai < uw->Actors.Num(); ++ai) {
            AActor* a = uw->Actors[ai];
            if (!a) continue;
            FVector p = a->GetActorLocation();
            z_sum += p.Z;
            if (static_cast<size_t>(ai) < slot.initial_locs.size()) {
                disp_sum += (p - slot.initial_locs[static_cast<size_t>(ai)]).Size();
            }
        }
        out.total_displacement_cm = disp_sum;
        out.avg_actor_z_cm = (out.actor_count > 0) ? (z_sum / static_cast<double>(out.actor_count)) : 0.0;
        res.outcomes[wi_s] = out;
        }
    });
    const double elapsed_s = std::max(1e-6, FPlatformTime::Seconds() - t0);

    res.ok = true;
    res.total_world_steps = static_cast<uint64_t>(n_worlds) * static_cast<uint64_t>(n_steps);
    res.wall_time_ms = elapsed_s * 1000.0;
    res.world_steps_per_sec = static_cast<double>(res.total_world_steps) / elapsed_s;
    return res;
}

// ============================================================================
// Deterministic BLAKE3 State Hashing & Binary .vioreplay Serialization
// ============================================================================

namespace {

constexpr double kHashQuantScale = 10000.0; // 1e-4 unit quantization
constexpr char kCheckpointHashDomain[] = "VIOCPHASH01";
constexpr char kReplayMagic[8] = {'V', 'I', 'O', 'R', 'E', 'P', '0', '1'};
constexpr uint32_t kMaxReplayCollectionSize = 1000000u;
constexpr uint32_t kMaxReplayStringSize = 16u * 1024u * 1024u;
constexpr int kMaxScriptValueDepth = 32;

inline int64_t QuantizeDeterministic(double v) {
    if (!std::isfinite(v)) return 0;
    const double scaled = v * kHashQuantScale;
    constexpr double kSafeLimit = 9.0e17;
    if (scaled >= kSafeLimit) return static_cast<int64_t>(kSafeLimit);
    if (scaled <= -kSafeLimit) return static_cast<int64_t>(-kSafeLimit);
    const long long q = std::llround(scaled);
    return static_cast<int64_t>(q == 0 ? 0 : q);
}

inline void HashU8(FBlake3& h, uint8_t v) {
    h.Update(&v, 1);
}

inline void HashU32(FBlake3& h, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)
    };
    h.Update(b, 4);
}

inline void HashI64(FBlake3& h, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) {
        b[i] = static_cast<uint8_t>((u >> (i * 8)) & 0xFFu);
    }
    h.Update(b, 8);
}

inline void HashQuantizedDouble(FBlake3& h, double v) {
    HashI64(h, QuantizeDeterministic(v));
}

inline void HashString(FBlake3& h, const std::string& s) {
    HashU32(h, static_cast<uint32_t>(s.size()));
    if (!s.empty()) {
        h.Update(s.data(), s.size());
    }
}

inline void HashUuid(FBlake3& h, const Uuid7& id) {
    h.Update(id.raw.bytes, 16);
}

inline void HashVectorQuantized(FBlake3& h, const FVector& v) {
    HashQuantizedDouble(h, v.X);
    HashQuantizedDouble(h, v.Y);
    HashQuantizedDouble(h, v.Z);
}

inline void HashRotatorQuantized(FBlake3& h, const FRotator& r) {
    HashQuantizedDouble(h, r.Pitch);
    HashQuantizedDouble(h, r.Yaw);
    HashQuantizedDouble(h, r.Roll);
}

inline void HashQuatQuantized(FBlake3& h, const FQuat& q_in) {
    FQuat q = q_in.GetNormalized();
    // Canonicalize quaternion double-cover sign (q == -q) before quantization
    const double comps[4] = {q.W, q.X, q.Y, q.Z};
    double sign = 1.0;
    for (double c : comps) {
        const int64_t qc = QuantizeDeterministic(c);
        if (qc != 0) {
            sign = (qc < 0) ? -1.0 : 1.0;
            break;
        }
    }
    HashQuantizedDouble(h, q.X * sign);
    HashQuantizedDouble(h, q.Y * sign);
    HashQuantizedDouble(h, q.Z * sign);
    HashQuantizedDouble(h, q.W * sign);
}

void HashScriptValue(FBlake3& h, const FVioScriptValue& val, int depth) {
    HashU8(h, static_cast<uint8_t>(val.Type));
    if (depth >= kMaxScriptValueDepth) return;

    switch (val.Type) {
        case EVioScriptValueType::Void:
            break;
        case EVioScriptValueType::Bool:
            HashU8(h, val.AsBool() ? 1u : 0u);
            break;
        case EVioScriptValueType::Int64:
            HashI64(h, val.AsInt());
            break;
        case EVioScriptValueType::Double:
            HashQuantizedDouble(h, val.AsDouble());
            break;
        case EVioScriptValueType::String:
            HashString(h, val.AsString().Std());
            break;
        case EVioScriptValueType::Vector:
            HashVectorQuantized(h, val.AsVector());
            break;
        case EVioScriptValueType::ObjectPtr: {
            const UObject* obj = val.AsObject();
            HashUuid(h, obj ? obj->ObjectId : Uuid7::Nil());
            break;
        }
        case EVioScriptValueType::Array: {
            auto arr = val.AsArray();
            if (!arr) {
                HashU32(h, 0u);
                break;
            }
            HashU32(h, static_cast<uint32_t>(arr->size()));
            for (const auto& item : *arr) {
                HashScriptValue(h, item, depth + 1);
            }
            break;
        }
        case EVioScriptValueType::Map: {
            auto mp = val.AsMap();
            if (!mp) {
                HashU32(h, 0u);
                break;
            }
            std::vector<std::string> keys;
            keys.reserve(mp->size());
            for (const auto& kv : *mp) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            HashU32(h, static_cast<uint32_t>(keys.size()));
            for (const auto& k : keys) {
                HashString(h, k);
                HashScriptValue(h, mp->at(k), depth + 1);
            }
            break;
        }
        case EVioScriptValueType::Set: {
            auto st = val.AsSet();
            if (!st) {
                HashU32(h, 0u);
                break;
            }
            std::vector<std::string> items(st->begin(), st->end());
            std::sort(items.begin(), items.end());
            HashU32(h, static_cast<uint32_t>(items.size()));
            for (const auto& item : items) {
                HashString(h, item);
            }
            break;
        }
        case EVioScriptValueType::Struct: {
            HashString(h, val.StructTypeName);
            auto mp = val.AsMap();
            if (!mp) {
                HashU32(h, 0u);
                break;
            }
            std::vector<std::string> keys;
            keys.reserve(mp->size());
            for (const auto& kv : *mp) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            HashU32(h, static_cast<uint32_t>(keys.size()));
            for (const auto& k : keys) {
                HashString(h, k);
                HashScriptValue(h, mp->at(k), depth + 1);
            }
            break;
        }
    }
}

// Deterministic little-endian binary writer/reader for .vioreplay files
class ReplayBinaryWriter {
public:
    void WriteBytes(const void* data, size_t len) {
        if (len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + len);
    }
    void WriteU8(uint8_t v) { buf_.push_back(v); }
    void WriteU32(uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu)
        };
        WriteBytes(b, 4);
    }
    void WriteU64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        WriteBytes(b, 8);
    }
    void WriteI64(int64_t v) { WriteU64(static_cast<uint64_t>(v)); }
    void WriteFloat(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        WriteU32(bits);
    }
    void WriteDouble(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        WriteU64(bits);
    }
    void WriteUuid(const Uuid7& id) { WriteBytes(id.raw.bytes, 16); }
    void WriteString(const std::string& s) {
        WriteU32(static_cast<uint32_t>(s.size()));
        if (!s.empty()) WriteBytes(s.data(), s.size());
    }
    void WriteVector(const FVector& v) {
        WriteDouble(v.X);
        WriteDouble(v.Y);
        WriteDouble(v.Z);
    }
    void WriteRotator(const FRotator& r) {
        WriteDouble(r.Pitch);
        WriteDouble(r.Yaw);
        WriteDouble(r.Roll);
    }
    void WriteQuat(const FQuat& q) {
        WriteDouble(q.X);
        WriteDouble(q.Y);
        WriteDouble(q.Z);
        WriteDouble(q.W);
    }
    void WriteScriptValue(const FVioScriptValue& val, int depth = 0) {
        WriteU8(static_cast<uint8_t>(val.Type));
        if (depth >= kMaxScriptValueDepth) return;
        switch (val.Type) {
            case EVioScriptValueType::Void:
                break;
            case EVioScriptValueType::Bool:
                WriteU8(val.AsBool() ? 1u : 0u);
                break;
            case EVioScriptValueType::Int64:
                WriteI64(val.AsInt());
                break;
            case EVioScriptValueType::Double:
                WriteDouble(val.AsDouble());
                break;
            case EVioScriptValueType::String:
                WriteString(val.AsString().Std());
                break;
            case EVioScriptValueType::Vector:
                WriteVector(val.AsVector());
                break;
            case EVioScriptValueType::ObjectPtr: {
                const UObject* obj = val.AsObject();
                WriteUuid(obj ? obj->ObjectId : Uuid7::Nil());
                break;
            }
            case EVioScriptValueType::Array: {
                auto arr = val.AsArray();
                const uint32_t count = arr ? static_cast<uint32_t>(arr->size()) : 0u;
                WriteU32(count);
                if (arr) {
                    for (const auto& item : *arr) WriteScriptValue(item, depth + 1);
                }
                break;
            }
            case EVioScriptValueType::Map: {
                auto mp = val.AsMap();
                if (!mp) {
                    WriteU32(0u);
                    break;
                }
                std::vector<std::string> keys;
                keys.reserve(mp->size());
                for (const auto& kv : *mp) keys.push_back(kv.first);
                std::sort(keys.begin(), keys.end());
                WriteU32(static_cast<uint32_t>(keys.size()));
                for (const auto& k : keys) {
                    WriteString(k);
                    WriteScriptValue(mp->at(k), depth + 1);
                }
                break;
            }
            case EVioScriptValueType::Set: {
                auto st = val.AsSet();
                if (!st) {
                    WriteU32(0u);
                    break;
                }
                std::vector<std::string> items(st->begin(), st->end());
                std::sort(items.begin(), items.end());
                WriteU32(static_cast<uint32_t>(items.size()));
                for (const auto& item : items) WriteString(item);
                break;
            }
            case EVioScriptValueType::Struct: {
                WriteString(val.StructTypeName);
                auto mp = val.AsMap();
                if (!mp) {
                    WriteU32(0u);
                    break;
                }
                std::vector<std::string> keys;
                keys.reserve(mp->size());
                for (const auto& kv : *mp) keys.push_back(kv.first);
                std::sort(keys.begin(), keys.end());
                WriteU32(static_cast<uint32_t>(keys.size()));
                for (const auto& k : keys) {
                    WriteString(k);
                    WriteScriptValue(mp->at(k), depth + 1);
                }
                break;
            }
        }
    }

    const std::vector<uint8_t>& Data() const { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

class ReplayBinaryReader {
public:
    ReplayBinaryReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}

    bool ReadBytes(void* out, size_t n) {
        if (n > len_ - pos_) return false;
        if (n > 0) std::memcpy(out, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool ReadU8(uint8_t& out) { return ReadBytes(&out, 1); }
    bool ReadU32(uint32_t& out) {
        uint8_t b[4];
        if (!ReadBytes(b, 4)) return false;
        out = static_cast<uint32_t>(b[0]) |
              (static_cast<uint32_t>(b[1]) << 8) |
              (static_cast<uint32_t>(b[2]) << 16) |
              (static_cast<uint32_t>(b[3]) << 24);
        return true;
    }
    bool ReadU64(uint64_t& out) {
        uint8_t b[8];
        if (!ReadBytes(b, 8)) return false;
        out = 0;
        for (int i = 0; i < 8; ++i) {
            out |= static_cast<uint64_t>(b[i]) << (i * 8);
        }
        return true;
    }
    bool ReadI64(int64_t& out) {
        uint64_t u = 0;
        if (!ReadU64(u)) return false;
        out = static_cast<int64_t>(u);
        return true;
    }
    bool ReadFloat(float& out) {
        uint32_t bits = 0;
        if (!ReadU32(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    bool ReadDouble(double& out) {
        uint64_t bits = 0;
        if (!ReadU64(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    bool ReadUuid(Uuid7& out) { return ReadBytes(out.raw.bytes, 16); }
    bool ReadString(std::string& out) {
        uint32_t n = 0;
        if (!ReadU32(n) || n > kMaxReplayStringSize || n > len_ - pos_) return false;
        out.resize(n);
        if (n > 0 && !ReadBytes(out.data(), n)) return false;
        return true;
    }
    bool ReadVector(FVector& out) {
        return ReadDouble(out.X) && ReadDouble(out.Y) && ReadDouble(out.Z);
    }
    bool ReadRotator(FRotator& out) {
        return ReadDouble(out.Pitch) && ReadDouble(out.Yaw) && ReadDouble(out.Roll);
    }
    bool ReadQuat(FQuat& out) {
        return ReadDouble(out.X) && ReadDouble(out.Y) && ReadDouble(out.Z) && ReadDouble(out.W);
    }
    bool ReadScriptValue(FVioScriptValue& out, int depth = 0) {
        uint8_t raw_type = 0;
        if (!ReadU8(raw_type) || raw_type > static_cast<uint8_t>(EVioScriptValueType::Struct)) return false;
        const auto type = static_cast<EVioScriptValueType>(raw_type);
        if (depth >= kMaxScriptValueDepth) {
            out = FVioScriptValue::Void();
            return true;
        }
        switch (type) {
            case EVioScriptValueType::Void:
                out = FVioScriptValue::Void();
                return true;
            case EVioScriptValueType::Bool: {
                uint8_t b = 0;
                if (!ReadU8(b)) return false;
                out = FVioScriptValue::MakeBool(b != 0);
                return true;
            }
            case EVioScriptValueType::Int64: {
                int64_t v = 0;
                if (!ReadI64(v)) return false;
                out = FVioScriptValue::MakeInt(v);
                return true;
            }
            case EVioScriptValueType::Double: {
                double v = 0.0;
                if (!ReadDouble(v)) return false;
                out = FVioScriptValue::MakeDouble(v);
                return true;
            }
            case EVioScriptValueType::String: {
                std::string s;
                if (!ReadString(s)) return false;
                out = FVioScriptValue::MakeString(FString(s));
                return true;
            }
            case EVioScriptValueType::Vector: {
                FVector v = FVector::ZeroVector;
                if (!ReadVector(v)) return false;
                out = FVioScriptValue::MakeVector(v);
                return true;
            }
            case EVioScriptValueType::ObjectPtr: {
                Uuid7 obj_id;
                if (!ReadUuid(obj_id)) return false;
                out = FVioScriptValue::MakeObject(nullptr);
                return true;
            }
            case EVioScriptValueType::Array: {
                uint32_t count = 0;
                if (!ReadU32(count) || count > kMaxReplayCollectionSize) return false;
                std::vector<FVioScriptValue> items;
                items.reserve(count);
                for (uint32_t i = 0; i < count; ++i) {
                    FVioScriptValue elem;
                    if (!ReadScriptValue(elem, depth + 1)) return false;
                    items.push_back(std::move(elem));
                }
                out = FVioScriptValue::MakeArray(std::move(items));
                return true;
            }
            case EVioScriptValueType::Map: {
                uint32_t count = 0;
                if (!ReadU32(count) || count > kMaxReplayCollectionSize) return false;
                std::unordered_map<std::string, FVioScriptValue> mp;
                mp.reserve(count);
                for (uint32_t i = 0; i < count; ++i) {
                    std::string k;
                    FVioScriptValue v;
                    if (!ReadString(k) || !ReadScriptValue(v, depth + 1)) return false;
                    mp.emplace(std::move(k), std::move(v));
                }
                out = FVioScriptValue::MakeMap(std::move(mp));
                return true;
            }
            case EVioScriptValueType::Set: {
                uint32_t count = 0;
                if (!ReadU32(count) || count > kMaxReplayCollectionSize) return false;
                std::unordered_set<std::string> st;
                st.reserve(count);
                for (uint32_t i = 0; i < count; ++i) {
                    std::string item;
                    if (!ReadString(item)) return false;
                    st.insert(std::move(item));
                }
                out = FVioScriptValue::MakeSet(std::move(st));
                return true;
            }
            case EVioScriptValueType::Struct: {
                std::string tname;
                uint32_t count = 0;
                if (!ReadString(tname) || !ReadU32(count) || count > kMaxReplayCollectionSize) return false;
                std::unordered_map<std::string, FVioScriptValue> fields;
                fields.reserve(count);
                for (uint32_t i = 0; i < count; ++i) {
                    std::string k;
                    FVioScriptValue v;
                    if (!ReadString(k) || !ReadScriptValue(v, depth + 1)) return false;
                    fields.emplace(std::move(k), std::move(v));
                }
                out = FVioScriptValue::MakeStruct(std::move(tname), std::move(fields));
                return true;
            }
        }
        return false;
    }

    size_t Remaining() const { return len_ - pos_; }

private:
    const uint8_t* data_ = nullptr;
    size_t len_ = 0;
    size_t pos_ = 0;
};

} // namespace

std::string ComputeCheckpointHashHex(const FVioWorldCheckpoint& cp) {
    FBlake3 hasher;
    hasher.Update(kCheckpointHashDomain, sizeof(kCheckpointHashDomain) - 1);
    HashQuantizedDouble(hasher, cp.world_time_seconds);

    // Sort actors deterministically by UUIDv7 actor_id byte order
    std::vector<const FVioActorCheckpoint*> sorted_actors;
    sorted_actors.reserve(cp.actors.size());
    for (const auto& acp : cp.actors) {
        sorted_actors.push_back(&acp);
    }
    std::sort(sorted_actors.begin(), sorted_actors.end(),
              [](const FVioActorCheckpoint* a, const FVioActorCheckpoint* b) {
                  return a->actor_id < b->actor_id;
              });

    HashU32(hasher, static_cast<uint32_t>(sorted_actors.size()));
    for (const FVioActorCheckpoint* acp : sorted_actors) {
        HashUuid(hasher, acp->actor_id);
        HashString(hasher, acp->class_name);
        HashVectorQuantized(hasher, acp->location);
        HashRotatorQuantized(hasher, acp->rotation);
        HashVectorQuantized(hasher, acp->scale);
        HashVectorQuantized(hasher, acp->velocity);
        HashU8(hasher, acp->hidden ? 1u : 0u);

        // Sort GAS attributes by key
        std::vector<std::string> attr_keys;
        attr_keys.reserve(acp->gas_attributes.size());
        for (const auto& kv : acp->gas_attributes) attr_keys.push_back(kv.first);
        std::sort(attr_keys.begin(), attr_keys.end());
        HashU32(hasher, static_cast<uint32_t>(attr_keys.size()));
        for (const auto& k : attr_keys) {
            HashString(hasher, k);
            HashQuantizedDouble(hasher, static_cast<double>(acp->gas_attributes.at(k)));
        }

        // Sort dynamic properties by key
        std::vector<std::string> prop_keys;
        prop_keys.reserve(acp->dynamic_props.size());
        for (const auto& kv : acp->dynamic_props) prop_keys.push_back(kv.first);
        std::sort(prop_keys.begin(), prop_keys.end());
        HashU32(hasher, static_cast<uint32_t>(prop_keys.size()));
        for (const auto& k : prop_keys) {
            HashString(hasher, k);
            HashScriptValue(hasher, acp->dynamic_props.at(k), 0);
        }
    }

    // Sort physics bodies deterministically by UUIDv7 body_id byte order
    std::vector<const FVioPhysicsBodyCheckpoint*> sorted_bodies;
    sorted_bodies.reserve(cp.physics_bodies.size());
    for (const auto& bcp : cp.physics_bodies) {
        sorted_bodies.push_back(&bcp);
    }
    std::sort(sorted_bodies.begin(), sorted_bodies.end(),
              [](const FVioPhysicsBodyCheckpoint* a, const FVioPhysicsBodyCheckpoint* b) {
                  return a->body_id < b->body_id;
              });

    HashU32(hasher, static_cast<uint32_t>(sorted_bodies.size()));
    for (const FVioPhysicsBodyCheckpoint* bcp : sorted_bodies) {
        HashUuid(hasher, bcp->body_id);
        HashVectorQuantized(hasher, bcp->position);
        HashQuatQuantized(hasher, bcp->rotation);
        HashVectorQuantized(hasher, bcp->linear_velocity);
        HashVectorQuantized(hasher, bcp->angular_velocity);
    }

    return hasher.Finalize().ToHexStd();
}

std::string ComputeWorldStateHashHex(const UWorld* world, const VioArticulatedWorld* physics) {
    const FVioWorldCheckpoint cp = FVioWorldCheckpointManager::CaptureSnapshot(world, physics, 0);
    return ComputeCheckpointHashHex(cp);
}

bool FVioReplayFrameInput::operator==(const FVioReplayFrameInput& o) const {
    return frame == o.frame &&
           player_id == o.player_id &&
           std::fabs(move_axis.X - o.move_axis.X) <= 1e-6 &&
           std::fabs(move_axis.Y - o.move_axis.Y) <= 1e-6 &&
           std::fabs(move_axis.Z - o.move_axis.Z) <= 1e-6 &&
           jump == o.jump &&
           action_primary == o.action_primary &&
           input_flags == o.input_flags;
}

bool FVioDeterministicReplayRecord::SaveToFile(const std::string& path) const {
    if (path.empty()) return false;

    ReplayBinaryWriter w;
    w.WriteBytes(kReplayMagic, sizeof(kReplayMagic));
    w.WriteUuid(replay_id);
    w.WriteU64(rng_seed);
    w.WriteFloat(fixed_dt);
    w.WriteString(failure_reason);

    // Serialize initial_checkpoint deterministically
    w.WriteUuid(initial_checkpoint.checkpoint_id);
    w.WriteUuid(initial_checkpoint.source_world_id);
    w.WriteDouble(initial_checkpoint.world_time_seconds);
    w.WriteU64(initial_checkpoint.rng_seed);

    std::vector<const FVioActorCheckpoint*> sorted_actors;
    sorted_actors.reserve(initial_checkpoint.actors.size());
    for (const auto& acp : initial_checkpoint.actors) sorted_actors.push_back(&acp);
    std::sort(sorted_actors.begin(), sorted_actors.end(),
              [](const FVioActorCheckpoint* a, const FVioActorCheckpoint* b) {
                  return a->actor_id < b->actor_id;
              });
    w.WriteU32(static_cast<uint32_t>(sorted_actors.size()));
    for (const FVioActorCheckpoint* acp : sorted_actors) {
        w.WriteUuid(acp->actor_id);
        w.WriteString(acp->class_name);
        w.WriteString(acp->actor_name);
        w.WriteVector(acp->location);
        w.WriteRotator(acp->rotation);
        w.WriteVector(acp->scale);
        w.WriteVector(acp->velocity);
        w.WriteU8(acp->hidden ? 1u : 0u);

        std::vector<std::string> attr_keys;
        attr_keys.reserve(acp->gas_attributes.size());
        for (const auto& kv : acp->gas_attributes) attr_keys.push_back(kv.first);
        std::sort(attr_keys.begin(), attr_keys.end());
        w.WriteU32(static_cast<uint32_t>(attr_keys.size()));
        for (const auto& k : attr_keys) {
            w.WriteString(k);
            w.WriteFloat(acp->gas_attributes.at(k));
        }

        std::vector<std::string> prop_keys;
        prop_keys.reserve(acp->dynamic_props.size());
        for (const auto& kv : acp->dynamic_props) prop_keys.push_back(kv.first);
        std::sort(prop_keys.begin(), prop_keys.end());
        w.WriteU32(static_cast<uint32_t>(prop_keys.size()));
        for (const auto& k : prop_keys) {
            w.WriteString(k);
            w.WriteScriptValue(acp->dynamic_props.at(k));
        }
    }

    std::vector<const FVioPhysicsBodyCheckpoint*> sorted_bodies;
    sorted_bodies.reserve(initial_checkpoint.physics_bodies.size());
    for (const auto& bcp : initial_checkpoint.physics_bodies) sorted_bodies.push_back(&bcp);
    std::sort(sorted_bodies.begin(), sorted_bodies.end(),
              [](const FVioPhysicsBodyCheckpoint* a, const FVioPhysicsBodyCheckpoint* b) {
                  return a->body_id < b->body_id;
              });
    w.WriteU32(static_cast<uint32_t>(sorted_bodies.size()));
    for (const FVioPhysicsBodyCheckpoint* bcp : sorted_bodies) {
        w.WriteUuid(bcp->body_id);
        w.WriteVector(bcp->position);
        w.WriteQuat(bcp->rotation);
        w.WriteVector(bcp->linear_velocity);
        w.WriteVector(bcp->angular_velocity);
    }

    // Serialize inputs
    w.WriteU32(static_cast<uint32_t>(inputs.size()));
    for (const auto& inp : inputs) {
        w.WriteU32(inp.frame);
        w.WriteUuid(inp.player_id);
        w.WriteVector(inp.move_axis);
        w.WriteU8(inp.jump ? 1u : 0u);
        w.WriteU8(inp.action_primary ? 1u : 0u);
        w.WriteU32(inp.input_flags);
    }

    // Serialize per-frame state hashes
    w.WriteU32(static_cast<uint32_t>(frame_state_hashes.size()));
    for (const auto& h : frame_state_hashes) {
        w.WriteString(h);
    }

    // Append 32-byte BLAKE3 integrity digest over the entire payload
    const FBlake3Hash digest = FBlake3::HashBuffer(w.Data().data(), w.Data().size());
    w.WriteBytes(digest.GetBytes(), 32);

    std::error_code ec;
    const std::filesystem::path fs_path(path);
    if (fs_path.has_parent_path()) {
        std::filesystem::create_directories(fs_path.parent_path(), ec);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(w.Data().data()),
              static_cast<std::streamsize>(w.Data().size()));
    return ofs.good();
}

bool FVioDeterministicReplayRecord::LoadFromFile(const std::string& path,
                                                 FVioDeterministicReplayRecord& out_rec) {
    if (path.empty()) return false;

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize file_size = ifs.tellg();
    if (file_size < static_cast<std::streamsize>(sizeof(kReplayMagic) + 32u)) return false;

    std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), file_size)) return false;

    // Verify magic header and trailing 32-byte BLAKE3 digest
    if (std::memcmp(bytes.data(), kReplayMagic, sizeof(kReplayMagic)) != 0) return false;
    const size_t payload_len = bytes.size() - 32u;
    const FBlake3Hash computed = FBlake3::HashBuffer(bytes.data(), payload_len);
    if (std::memcmp(computed.GetBytes(), bytes.data() + payload_len, 32u) != 0) return false;

    ReplayBinaryReader r(bytes.data() + sizeof(kReplayMagic), payload_len - sizeof(kReplayMagic));

    FVioDeterministicReplayRecord rec;
    if (!r.ReadUuid(rec.replay_id) ||
        !r.ReadU64(rec.rng_seed) ||
        !r.ReadFloat(rec.fixed_dt) ||
        !r.ReadString(rec.failure_reason)) {
        return false;
    }

    // Read initial_checkpoint
    if (!r.ReadUuid(rec.initial_checkpoint.checkpoint_id) ||
        !r.ReadUuid(rec.initial_checkpoint.source_world_id) ||
        !r.ReadDouble(rec.initial_checkpoint.world_time_seconds) ||
        !r.ReadU64(rec.initial_checkpoint.rng_seed)) {
        return false;
    }

    uint32_t actor_count = 0;
    if (!r.ReadU32(actor_count) || actor_count > kMaxReplayCollectionSize) return false;
    rec.initial_checkpoint.actors.reserve(actor_count);
    for (uint32_t i = 0; i < actor_count; ++i) {
        FVioActorCheckpoint acp;
        uint8_t hidden_u8 = 0;
        if (!r.ReadUuid(acp.actor_id) ||
            !r.ReadString(acp.class_name) ||
            !r.ReadString(acp.actor_name) ||
            !r.ReadVector(acp.location) ||
            !r.ReadRotator(acp.rotation) ||
            !r.ReadVector(acp.scale) ||
            !r.ReadVector(acp.velocity) ||
            !r.ReadU8(hidden_u8)) {
            return false;
        }
        acp.hidden = (hidden_u8 != 0);

        uint32_t attr_count = 0;
        if (!r.ReadU32(attr_count) || attr_count > kMaxReplayCollectionSize) return false;
        acp.gas_attributes.reserve(attr_count);
        for (uint32_t ai = 0; ai < attr_count; ++ai) {
            std::string k;
            float v = 0.0f;
            if (!r.ReadString(k) || !r.ReadFloat(v)) return false;
            acp.gas_attributes.emplace(std::move(k), v);
        }

        uint32_t prop_count = 0;
        if (!r.ReadU32(prop_count) || prop_count > kMaxReplayCollectionSize) return false;
        acp.dynamic_props.reserve(prop_count);
        for (uint32_t pi = 0; pi < prop_count; ++pi) {
            std::string k;
            FVioScriptValue v;
            if (!r.ReadString(k) || !r.ReadScriptValue(v)) return false;
            acp.dynamic_props.emplace(std::move(k), std::move(v));
        }

        rec.initial_checkpoint.actors.push_back(std::move(acp));
    }

    uint32_t body_count = 0;
    if (!r.ReadU32(body_count) || body_count > kMaxReplayCollectionSize) return false;
    rec.initial_checkpoint.physics_bodies.reserve(body_count);
    for (uint32_t i = 0; i < body_count; ++i) {
        FVioPhysicsBodyCheckpoint bcp;
        if (!r.ReadUuid(bcp.body_id) ||
            !r.ReadVector(bcp.position) ||
            !r.ReadQuat(bcp.rotation) ||
            !r.ReadVector(bcp.linear_velocity) ||
            !r.ReadVector(bcp.angular_velocity)) {
            return false;
        }
        rec.initial_checkpoint.physics_bodies.push_back(bcp);
    }

    // Read inputs
    uint32_t input_count = 0;
    if (!r.ReadU32(input_count) || input_count > kMaxReplayCollectionSize) return false;
    rec.inputs.reserve(input_count);
    for (uint32_t i = 0; i < input_count; ++i) {
        FVioReplayFrameInput inp;
        uint8_t jump_u8 = 0;
        uint8_t action_u8 = 0;
        if (!r.ReadU32(inp.frame) ||
            !r.ReadUuid(inp.player_id) ||
            !r.ReadVector(inp.move_axis) ||
            !r.ReadU8(jump_u8) ||
            !r.ReadU8(action_u8) ||
            !r.ReadU32(inp.input_flags)) {
            return false;
        }
        inp.jump = (jump_u8 != 0);
        inp.action_primary = (action_u8 != 0);
        rec.inputs.push_back(inp);
    }

    // Read per-frame hashes
    uint32_t hash_count = 0;
    if (!r.ReadU32(hash_count) || hash_count > kMaxReplayCollectionSize) return false;
    rec.frame_state_hashes.reserve(hash_count);
    for (uint32_t i = 0; i < hash_count; ++i) {
        std::string h;
        if (!r.ReadString(h)) return false;
        rec.frame_state_hashes.push_back(std::move(h));
    }

    if (r.Remaining() != 0u) return false;

    out_rec = std::move(rec);
    return true;
}

} // namespace ooovio
