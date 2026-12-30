#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_script_vm.h"
#include "ue/Engine/World.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

struct FVioActorCheckpoint {
    Uuid7 actor_id;
    std::string class_name;
    std::string actor_name;
    FVector location = FVector::ZeroVector;
    FRotator rotation = FRotator::ZeroRotator;
    FVector scale = FVector::OneVector;
    FVector velocity = FVector::ZeroVector;
    bool hidden = false;
    std::unordered_map<std::string, float> gas_attributes;
    std::unordered_map<std::string, FVioScriptValue> dynamic_props;
};

struct FVioPhysicsBodyCheckpoint {
    Uuid7 body_id;
    FVector position = FVector::ZeroVector;
    FQuat rotation = FQuat::Identity;
    FVector linear_velocity = FVector::ZeroVector;
    FVector angular_velocity = FVector::ZeroVector;
};

struct FVioWorldCheckpoint {
    Uuid7 checkpoint_id;
    Uuid7 source_world_id;
    double world_time_seconds = 0.0;
    uint64_t rng_seed = 0;
    std::vector<FVioActorCheckpoint> actors;
    std::vector<FVioPhysicsBodyCheckpoint> physics_bodies;

    FVioWorldCheckpoint() : checkpoint_id(Uuid7::New()) {}
};

struct FVioCheckpointActorDelta {
    Uuid7 actor_id;
    std::string actor_name;
    double position_delta_cm = 0.0;
    double rotation_delta_deg = 0.0;
    bool visibility_changed = false;
    std::vector<std::string> changed_attributes;
};

struct FVioCheckpointDiff {
    Uuid7 from_checkpoint_id;
    Uuid7 to_checkpoint_id;
    double time_delta_seconds = 0.0;
    std::vector<FVioCheckpointActorDelta> actor_deltas;
    std::vector<Uuid7> added_actors;
    std::vector<Uuid7> removed_actors;
};

// Deterministic World Checkpointing, Time-Travel Rollback & World Forking
class FVioWorldCheckpointManager {
public:
    FVioWorldCheckpointManager() : manager_id_(Uuid7::New()) {}

    const Uuid7& ManagerId() const { return manager_id_; }

    // Capture full deterministic world state (actors, transforms, GAS attributes, dynamic props, physics)
    static FVioWorldCheckpoint CaptureSnapshot(const UWorld* world,
                                               const VioArticulatedWorld* physics = nullptr,
                                               uint64_t rng_seed = 0);

    // Restore an existing UWorld (and optional physics world) directly from a checkpoint snapshot
    static bool RestoreSnapshot(const FVioWorldCheckpoint& cp,
                                UWorld* world,
                                VioArticulatedWorld* physics = nullptr);

    // Capture full deterministic world state and store under a new checkpoint_id
    Uuid7 CaptureCheckpoint(UWorld* world,
                            const VioArticulatedWorld* physics = nullptr,
                            uint64_t rng_seed = 0);

    // Restore an existing UWorld (and optional physics world) exactly to checkpoint_id
    bool RestoreCheckpoint(const Uuid7& checkpoint_id,
                           UWorld* world,
                           VioArticulatedWorld* physics = nullptr) const;

    // Fork a checkpoint into a newly created independent UWorld* (owned by caller / GC)
    UWorld* ForkWorldFromCheckpoint(const Uuid7& checkpoint_id,
                                    std::unordered_map<Uuid7, Uuid7>* out_actor_id_map = nullptr) const;

    // Compute exact per-actor diff between two checkpoints
    bool DiffCheckpoints(const Uuid7& from_id, const Uuid7& to_id, FVioCheckpointDiff& out_diff) const;

    const FVioWorldCheckpoint* FindCheckpoint(const Uuid7& checkpoint_id) const;
    size_t CheckpointCount() const { return checkpoints_.size(); }
    void Clear() { checkpoints_.clear(); }

private:
    Uuid7 manager_id_;
    std::unordered_map<Uuid7, FVioWorldCheckpoint> checkpoints_;
};

// ============================================================================
// FVioWorldBatchPool — Parallel Multi-World Batch Simulator (JobSystem Workers)
// ============================================================================
struct FVioBatchRolloutConfig {
    int world_count = 16;          // 1..64 isolated worlds
    int steps_per_world = 30;      // simulation ticks per world
    float delta_seconds = 0.016667f;
    uint64_t base_seed = 1337u;
    // Optional deterministic per-world perturbation callback executed each step on worker thread
    std::function<void(int world_idx, int step_idx, uint64_t seed, UWorld* world)> step_hook;
};

struct FVioBatchWorldOutcome {
    int world_index = 0;
    Uuid7 world_id;
    uint64_t seed = 0;
    double final_time_seconds = 0.0;
    int actor_count = 0;
    double total_displacement_cm = 0.0;
    double avg_actor_z_cm = 0.0;
};

struct FVioBatchSimResult {
    Uuid7 batch_id;
    bool ok = false;
    int world_count = 0;
    int steps_per_world = 0;
    uint64_t total_world_steps = 0;
    double wall_time_ms = 0.0;
    double world_steps_per_sec = 0.0;
    std::vector<FVioBatchWorldOutcome> outcomes;

    FVioBatchSimResult() : batch_id(Uuid7::New()) {}
};

class FVioWorldBatchPool {
public:
    static FVioBatchSimResult RunParallelBatch(const FVioWorldCheckpoint& base_checkpoint,
                                               const FVioBatchRolloutConfig& cfg);
};

// ============================================================================
// Deterministic BLAKE3 State Hashing & Lockstep Replay Recording (Wave 8)
// ============================================================================

// Compute deterministic 64-char lowercase BLAKE3 hex hash of a world checkpoint.
// Actors are sorted by actor_id (UUIDv7 byte order), maps by key, physics bodies
// by body_id, and floating-point values are quantized to 1e-4 units (-0.0 == +0.0).
std::string ComputeCheckpointHashHex(const FVioWorldCheckpoint& cp);

// Compute deterministic 64-char lowercase BLAKE3 hex hash directly from a live UWorld.
std::string ComputeWorldStateHashHex(const UWorld* world,
                                     const VioArticulatedWorld* physics = nullptr);

struct FVioReplayFrameInput {
    uint32_t frame = 0;
    Uuid7 player_id;
    FVector move_axis = FVector::ZeroVector;
    bool jump = false;
    bool action_primary = false;
    uint32_t input_flags = 0;

    bool operator==(const FVioReplayFrameInput& o) const;
    bool operator!=(const FVioReplayFrameInput& o) const { return !(*this == o); }
};

struct FVioDeterministicReplayRecord {
    Uuid7 replay_id = Uuid7::New();
    uint64_t rng_seed = 0;
    float fixed_dt = 1.0f / 60.0f;
    FVioWorldCheckpoint initial_checkpoint;
    std::vector<FVioReplayFrameInput> inputs;
    std::vector<std::string> frame_state_hashes;
    std::string failure_reason;

    // Self-contained deterministic binary .vioreplay format with "VIOREP01" magic & BLAKE3 integrity digest
    bool SaveToFile(const std::string& path) const;
    static bool LoadFromFile(const std::string& path, FVioDeterministicReplayRecord& out_rec);
};

} // namespace ooovio
