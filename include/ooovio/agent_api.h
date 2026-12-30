#pragma once

#include "ooovio/uuid7.h"
#include "ue/Engine/World.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

struct AgentActorSnapshot {
    Uuid7 actor_id;
    std::string class_name;
    std::string name;
    FVector location;
    FRotator rotation;
    FVector scale;
    bool hidden = false;
    int32 component_count = 0;
};

struct AgentWorldSnapshot {
    Uuid7 snapshot_id;
    Uuid7 world_id;
    double time_seconds = 0.0;
    std::unordered_map<Uuid7, AgentActorSnapshot> actors;
};

struct AgentWorldDiff {
    std::vector<Uuid7> spawned;
    std::vector<Uuid7> destroyed;
    std::vector<Uuid7> moved;
    std::string to_json() const;
};

AgentWorldSnapshot CaptureWorldSnapshot(const UWorld* world);

AgentWorldDiff DiffWorldSnapshots(const AgentWorldSnapshot& before,
                                  const AgentWorldSnapshot& after,
                                  double move_eps = 1e-3);

std::string FormatWorldSnapshotJson(const AgentWorldSnapshot& snap);

// AI-Agent programmatic scene controller: operates strictly by UUIDv7, never human names.
class AgentSceneController {
public:
    AgentSceneController() : controller_id_(Uuid7::New()) {}

    Uuid7 GetControllerId() const { return controller_id_; }

    static Uuid7 SpawnStaticMeshActor(UWorld* world,
                                      const char* mesh_path,
                                      const FTransform& transform);

    static bool MoveActorById(UWorld* world,
                              const Uuid7& actor_id,
                              const FVector& loc,
                              const FRotator& rot);

    static bool DestroyActorById(UWorld* world, const Uuid7& actor_id);

    static std::string RaycastJson(UWorld* world,
                                   const FVector& start,
                                   const FVector& end,
                                   ECollisionChannel channel = ECC_Visibility);

private:
    Uuid7 controller_id_;
};

} // namespace ooovio
