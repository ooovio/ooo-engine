#include "ooo/agent_api.h"
#include "ooo/telemetry.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace ooo {

namespace {

double SafeFinite(double Value) {
    return std::isfinite(Value) ? Value : 0.0;
}

void WriteVec3Json(std::ostringstream& Oss, const FVector& V) {
    Oss << "[" << SafeFinite(V.X) << "," << SafeFinite(V.Y) << "," << SafeFinite(V.Z) << "]";
}

void WriteRotatorJson(std::ostringstream& Oss, const FRotator& R) {
    Oss << "[" << SafeFinite(R.Pitch) << "," << SafeFinite(R.Yaw) << "," << SafeFinite(R.Roll) << "]";
}

void WriteUuidArrayJson(std::ostringstream& Oss, const std::vector<Uuid7>& Ids) {
    Oss << "[";
    for (size_t i = 0; i < Ids.size(); ++i) {
        if (i > 0) Oss << ",";
        Oss << "\"" << Ids[i].ToString() << "\"";
    }
    Oss << "]";
}

AActor* FindWorldActorById(UWorld* World, const Uuid7& ActorId) {
    if (!World || !ActorId.IsValid()) return nullptr;
    UObject* Obj = ObjectRegistry::Get().FindObjectById(ActorId);
    AActor* Actor = Cast<AActor>(Obj);
    if (!IsValid(Actor) || Actor->GetWorld() != World) return nullptr;
    if (!World->Actors.Contains(Actor)) return nullptr;
    return Actor;
}

} // namespace

std::string AgentWorldDiff::to_json() const {
    std::ostringstream Oss;
    Oss << "{";
    Oss << "\"spawned\":";
    WriteUuidArrayJson(Oss, spawned);
    Oss << ",\"destroyed\":";
    WriteUuidArrayJson(Oss, destroyed);
    Oss << ",\"moved\":";
    WriteUuidArrayJson(Oss, moved);
    Oss << "}";
    return Oss.str();
}

AgentWorldSnapshot CaptureWorldSnapshot(const UWorld* world) {
    AgentWorldSnapshot Snap;
    Snap.snapshot_id = Uuid7::New();
    if (!world) return Snap;

    Snap.world_id = world->GetObjectId();
    Snap.time_seconds = world->GetTimeSeconds();

    for (const AActor* Actor : world->Actors) {
        if (!IsValid(Actor)) continue;
        AgentActorSnapshot Entry;
        Entry.actor_id = Actor->GetObjectId();
        UClass* Cls = Actor->ObjectClass ? Actor->ObjectClass : Actor->GetClass();
        Entry.class_name = Cls ? Cls->ClassName.Std() : std::string("AActor");
        Entry.name = Actor->GetName().Std();
        const FTransform Xf = Actor->GetActorTransform();
        Entry.location = Xf.GetLocation();
        Entry.rotation = Xf.Rotator();
        Entry.scale = Xf.GetScale3D();
        Entry.hidden = Actor->bHidden;
        Entry.component_count = Actor->OwnedComponents.Num();
        Snap.actors.emplace(Entry.actor_id, std::move(Entry));
    }

    return Snap;
}

AgentWorldDiff DiffWorldSnapshots(const AgentWorldSnapshot& before,
                                  const AgentWorldSnapshot& after,
                                  double move_eps) {
    AgentWorldDiff Diff;

    for (const auto& [Id, AfterActor] : after.actors) {
        auto It = before.actors.find(Id);
        if (It == before.actors.end()) {
            Diff.spawned.push_back(Id);
            continue;
        }
        const AgentActorSnapshot& BeforeActor = It->second;
        const bool LocMoved = (AfterActor.location - BeforeActor.location).Size() > move_eps;
        const bool RotMoved =
            std::fabs(FMath::FindDeltaAngleDegrees(BeforeActor.rotation.Pitch, AfterActor.rotation.Pitch)) > move_eps ||
            std::fabs(FMath::FindDeltaAngleDegrees(BeforeActor.rotation.Yaw, AfterActor.rotation.Yaw)) > move_eps ||
            std::fabs(FMath::FindDeltaAngleDegrees(BeforeActor.rotation.Roll, AfterActor.rotation.Roll)) > move_eps;
        const bool ScaleMoved = (AfterActor.scale - BeforeActor.scale).Size() > move_eps;

        if (LocMoved || RotMoved || ScaleMoved) {
            Diff.moved.push_back(Id);
        }
    }

    for (const auto& [Id, _] : before.actors) {
        if (after.actors.find(Id) == after.actors.end()) {
            Diff.destroyed.push_back(Id);
        }
    }

    std::sort(Diff.spawned.begin(), Diff.spawned.end());
    std::sort(Diff.destroyed.begin(), Diff.destroyed.end());
    std::sort(Diff.moved.begin(), Diff.moved.end());
    return Diff;
}

std::string FormatWorldSnapshotJson(const AgentWorldSnapshot& snap) {
    std::vector<const AgentActorSnapshot*> SortedActors;
    SortedActors.reserve(snap.actors.size());
    for (const auto& [_, ActorSnap] : snap.actors) {
        SortedActors.push_back(&ActorSnap);
    }
    std::sort(SortedActors.begin(), SortedActors.end(),
              [](const AgentActorSnapshot* A, const AgentActorSnapshot* B) {
                  return A->actor_id < B->actor_id;
              });

    std::ostringstream Oss;
    Oss.imbue(std::locale::classic());
    Oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    Oss << "{"
        << "\"snapshot_id\":\"" << snap.snapshot_id.ToString() << "\","
        << "\"world_id\":\"" << snap.world_id.ToString() << "\","
        << "\"time_seconds\":" << SafeFinite(snap.time_seconds) << ","
        << "\"actor_count\":" << SortedActors.size() << ","
        << "\"actors\":[";

    for (size_t i = 0; i < SortedActors.size(); ++i) {
        const AgentActorSnapshot& A = *SortedActors[i];
        if (i > 0) Oss << ",";
        Oss << "{"
            << "\"actor_id\":\"" << A.actor_id.ToString() << "\","
            << "\"class_name\":\"" << Telemetry::EscapeJson(A.class_name) << "\","
            << "\"name\":\"" << Telemetry::EscapeJson(A.name) << "\","
            << "\"location\":";
        WriteVec3Json(Oss, A.location);
        Oss << ",\"rotation\":";
        WriteRotatorJson(Oss, A.rotation);
        Oss << ",\"scale\":";
        WriteVec3Json(Oss, A.scale);
        Oss << ",\"hidden\":" << (A.hidden ? "true" : "false")
            << ",\"component_count\":" << A.component_count
            << "}";
    }

    Oss << "]}";
    return Oss.str();
}

Uuid7 AgentSceneController::SpawnStaticMeshActor(UWorld* world,
                                                 const char* mesh_path,
                                                 const FTransform& transform) {
    if (!world) return Uuid7::Nil();

    AActor* Actor = world->SpawnActor<AActor>();
    if (!Actor) return Uuid7::Nil();

    USceneComponent* RootComp = NewObject<USceneComponent>(Actor);
    Actor->SetRootComponent(RootComp);
    RootComp->SetWorldTransform(transform);
    RootComp->RegisterComponent();

    UStaticMeshComponent* MeshComp = NewObject<UStaticMeshComponent>(Actor);
    MeshComp->SetupAttachment(RootComp);
    MeshComp->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
    MeshComp->SetCollisionResponseToAllChannels(ECR_Block);

    if (mesh_path && *mesh_path) {
        if (UStaticMesh* Mesh = LoadObject<UStaticMesh>(nullptr, mesh_path)) {
            MeshComp->SetStaticMesh(Mesh);
        }
    }

    MeshComp->RegisterComponent();
    return Actor->GetObjectId();
}

bool AgentSceneController::MoveActorById(UWorld* world,
                                         const Uuid7& actor_id,
                                         const FVector& loc,
                                         const FRotator& rot) {
    AActor* Actor = FindWorldActorById(world, actor_id);
    if (!Actor) return false;
    Actor->SetActorLocationAndRotation(loc, rot);
    return true;
}

bool AgentSceneController::DestroyActorById(UWorld* world, const Uuid7& actor_id) {
    AActor* Actor = FindWorldActorById(world, actor_id);
    if (!Actor) return false;

    TArray<UActorComponent*> ComponentsCopy = Actor->OwnedComponents;
    for (UActorComponent* Comp : ComponentsCopy) {
        if (!Comp) continue;
        Comp->UnregisterComponent();
        if (auto* Sc = Cast<USceneComponent>(Comp)) {
            int32 ScIdx = world->SceneComponents.Find(Sc);
            if (ScIdx != INDEX_NONE) {
                world->SceneComponents.RemoveAt(ScIdx);
            }
        }
        Comp->MarkAsGarbage();
    }
    Actor->OwnedComponents.Empty();
    Actor->RootComponent = nullptr;

    int32 ActorIdx = world->Actors.Find(Actor);
    if (ActorIdx != INDEX_NONE) {
        world->Actors.RemoveAt(ActorIdx);
    }

    Actor->WorldPrivate = nullptr;
    Actor->MarkAsGarbage();
    return true;
}

std::string AgentSceneController::RaycastJson(UWorld* world,
                                              const FVector& start,
                                              const FVector& end,
                                              ECollisionChannel channel) {
    FHitResult Hit;
    bool bHit = false;
    if (world) {
        bHit = world->LineTraceSingleByChannel(Hit, start, end, channel);
    }

    std::string ActorIdStr;
    std::string CompIdStr;
    if (bHit) {
        if (AActor* HitActor = Hit.GetActor()) {
            ActorIdStr = HitActor->GetObjectId().ToString();
        }
        if (UPrimitiveComponent* HitComp = Hit.GetComponent()) {
            CompIdStr = HitComp->GetObjectId().ToString();
        }
    }

    std::ostringstream Oss;
    Oss.imbue(std::locale::classic());
    Oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    Oss << "{"
        << "\"hit\":" << (bHit ? "true" : "false") << ","
        << "\"distance\":" << SafeFinite(Hit.Distance) << ","
        << "\"time\":" << SafeFinite(Hit.Time) << ","
        << "\"actor_id\":\"" << ActorIdStr << "\","
        << "\"component_id\":\"" << CompIdStr << "\","
        << "\"impact_point\":";
    WriteVec3Json(Oss, Hit.ImpactPoint);
    Oss << ",\"impact_normal\":";
    WriteVec3Json(Oss, Hit.ImpactNormal);
    Oss << ",\"face_index\":" << Hit.FaceIndex
        << "}";
    return Oss.str();
}

} // namespace ooo
