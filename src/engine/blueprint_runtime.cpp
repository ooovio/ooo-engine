#include "ooovio/blueprint_runtime.h"
#include "ooovio/umap_loader.h"
#include "ooovio/job_system.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uasset_data_decoders.h"
#include "ooovio/uasset_media_decoders.h"
#include "ooovio/material_compiler.h"
#include "ooovio/telemetry.h"
#include "ooovio/audio.h"
#include "ooovio/vio_dynamic_mesh.h"
#include "ooovio/vio_particles.h"
#include "ooovio/vio_sim_ext.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Components/DecalComponent.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/GameplayStatics.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Actor.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/CharacterMovementComponent.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Misc/Paths.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"
#include "ue/UI/UserWidget.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <random>
#include <sstream>
#include <unordered_set>

namespace ooovio {

namespace {

struct BpCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<FVioBlueprintAsset>> by_path;
};

BpCache& GetBpCache() {
    static BpCache C;
    return C;
}

static std::unordered_map<Uuid7, UVioBlueprintRuntimeComponent*>& ActiveRuntimesByActorId() {
    static std::unordered_map<Uuid7, UVioBlueprintRuntimeComponent*> M;
    return M;
}

static std::mutex& InterfaceMutex() {
    static std::mutex M;
    return M;
}

static std::mutex& LatentMutex() {
    static std::mutex M;
    return M;
}

static std::mutex& RenderTargetMutex() {
    static std::mutex M;
    return M;
}

static std::mutex& MacroStateMutex() {
    static std::mutex M;
    return M;
}

static std::unordered_map<std::string, bool>& DoOnceStates() {
    static std::unordered_map<std::string, bool> M;
    return M;
}

static std::unordered_map<std::string, bool>& FlipFlopStates() {
    static std::unordered_map<std::string, bool> M;
    return M;
}

static std::unordered_map<std::string, bool>& GateStates() {
    static std::unordered_map<std::string, bool> M;
    return M;
}

static UObject* ResolveAssetOrClassBlocking(const std::string& asset_path, bool load_class) {
    if (asset_path.empty()) return nullptr;
    if (load_class) {
        if (UClass* c = ClassRegistry::Get().FindClassByName(asset_path)) return c->GetDefaultObject();
        if (UClass* c = ClassRegistry::Get().FindClassByPath(asset_path)) return c->GetDefaultObject();
        if (UClass* bp_c = LoadBlueprintClass(asset_path)) return bp_c->GetDefaultObject();
        return nullptr;
    }
    if (UObject* obj = LoadObject<UObject>(nullptr, asset_path.c_str())) return obj;
    if (UClass* c = ClassRegistry::Get().FindClassByName(asset_path)) return c->GetDefaultObject();
    if (UClass* c = ClassRegistry::Get().FindClassByPath(asset_path)) return c->GetDefaultObject();
    if (UClass* bp_c = LoadBlueprintClass(asset_path)) return bp_c->GetDefaultObject();
    return nullptr;
}

static std::string LowerCopy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::mt19937& ScriptRng() {
    static std::mt19937 Rng(0x56494F31u);
    return Rng;
}

static std::unordered_map<Uuid7, FTimerHandle>& ScriptTimersById() {
    static std::unordered_map<Uuid7, FTimerHandle> M;
    return M;
}

static std::unordered_map<Uuid7, double>& WorldTimeDilationById() {
    static std::unordered_map<Uuid7, double> M;
    return M;
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

double NormalizeAngleDeg(double deg) {
    deg = std::fmod(deg, 360.0);
    if (deg > 180.0) deg -= 360.0;
    if (deg < -180.0) deg += 360.0;
    return deg;
}

// ============================================================================
// Cropout Live Villager Harvest, Deposit & Construction Runtime (UUIDv7-keyed)
// ============================================================================
enum class EVioVillagerState : uint8_t {
    Idle = 0,
    MovingToResource = 1,
    Harvesting = 2,
    ReturningToTownCenter = 3,
    MovingToBuildSite = 4,
    Building = 5
};

struct FVioVillagerTaskState {
    Uuid7 villager_id = Uuid7::Nil();
    Uuid7 target_actor_id = Uuid7::Nil();
    Uuid7 dropoff_actor_id = Uuid7::Nil();
    Uuid7 game_mode_id = Uuid7::Nil();
    FVector move_destination = FVector::ZeroVector;
    bool has_move_destination = false;
    float acceptance_radius = 75.0f;
    float move_speed = 240.0f;
    EVioVillagerState state = EVioVillagerState::Idle;
    std::string resource_type = "Wood";
    int64_t carrying_amount = 0;
    int64_t carry_capacity = 5;
    float action_timer = 0.0f;
    float harvest_duration = 0.45f;
    float build_rate_per_sec = 0.35f;
};

static std::mutex& VillagerTaskMutex() {
    static std::mutex M;
    return M;
}

static std::unordered_map<Uuid7, FVioVillagerTaskState>& ActiveVillagerTasksByActorId() {
    static std::unordered_map<Uuid7, FVioVillagerTaskState> M;
    return M;
}

static bool MatchesActorClassSpec(AActor* a, const std::string& cls_name) {
    if (!::IsValid(a)) return false;
    if (cls_name.empty() || cls_name == "AActor") return true;
    std::string short_name = cls_name;
    if (auto dot = short_name.rfind('.'); dot != std::string::npos) short_name = short_name.substr(dot + 1u);
    if (auto sl = short_name.rfind('/'); sl != std::string::npos) short_name = short_name.substr(sl + 1u);
    std::string stem_name = short_name;
    if (stem_name.size() > 2u && stem_name.substr(stem_name.size() - 2u) == "_C") {
        stem_name = stem_name.substr(0, stem_name.size() - 2u);
    }
    UClass* cls = ClassRegistry::Get().FindClassByName(cls_name);
    if (!cls) cls = ClassRegistry::Get().FindClassByPath(cls_name);
    if (!cls && short_name != cls_name) cls = ClassRegistry::Get().FindClassByName(short_name);
    const std::string acls = a->GetClass() ? a->GetClass()->ClassName.Std() : std::string();
    const std::string aname = a->NamePrivate.ToString().Std();
    if ((cls && a->IsA(cls)) ||
        acls == cls_name || acls == short_name ||
        aname.find(short_name) != std::string::npos ||
        (!stem_name.empty() && aname.find(stem_name) != std::string::npos)) {
        return true;
    }
    auto rit = ActiveRuntimesByActorId().find(a->ObjectId);
    if (rit != ActiveRuntimesByActorId().end() && rit->second && rit->second->BlueprintAsset &&
        (rit->second->BlueprintAsset->disk_path.find(short_name) != std::string::npos ||
         (!stem_name.empty() && rit->second->BlueprintAsset->disk_path.find(stem_name) != std::string::npos))) {
        return true;
    }
    return false;
}

static bool GetActorPropVal(AActor* actor, const std::string& prop_name, FVioScriptValue& out_val) {
    if (!::IsValid(actor) || prop_name.empty()) return false;
    auto rit = ActiveRuntimesByActorId().find(actor->ObjectId);
    if (rit != ActiveRuntimesByActorId().end() && rit->second) {
        auto vit = rit->second->ScriptVariables.find(prop_name);
        if (vit != rit->second->ScriptVariables.end()) {
            out_val = vit->second;
            return true;
        }
    }
    return VioScriptVM::Get().GetDynamicProperty(actor->ObjectId, prop_name, out_val);
}

static void SetActorPropVal(AActor* actor, const std::string& prop_name, const FVioScriptValue& val) {
    if (!::IsValid(actor) || prop_name.empty()) return;
    auto rit = ActiveRuntimesByActorId().find(actor->ObjectId);
    if (rit != ActiveRuntimesByActorId().end() && rit->second) {
        rit->second->ScriptVariables[prop_name] = val;
    }
    VioScriptVM::Get().SetDynamicProperty(actor->ObjectId, prop_name, val);
}

static std::string NormalizeResourceTypeName(const FVioScriptValue& arg) {
    if (arg.IsInt()) {
        switch (arg.AsInt()) {
            case 0:  return "Food";
            case 1:  return "Wood";
            case 2:  return "Stone";
            case 3:  return "Villagers";
            default: return "Wood";
        }
    }
    std::string raw = arg.AsString().Std();
    std::string l = LowerCopy(raw);
    if (l.find("villager") != std::string::npos) return "Villagers";
    if (l.find("stone") != std::string::npos || l.find("rock") != std::string::npos) return "Stone";
    if (l.find("food") != std::string::npos || l.find("shrub") != std::string::npos ||
        l.find("crop") != std::string::npos || l.find("wheat") != std::string::npos ||
        l.find("corn") != std::string::npos || l.find("pumpkin") != std::string::npos ||
        l.find("lettuce") != std::string::npos) return "Food";
    if (l.find("wood") != std::string::npos || l.find("tree") != std::string::npos ||
        l.find("lumber") != std::string::npos) return "Wood";
    return raw.empty() ? std::string("Wood") : raw;
}

static bool IsCropoutResourcePropName(const std::string& prop_name) {
    const std::string l = LowerCopy(prop_name);
    return l == "food" || l == "wood" || l == "stone" ||
           l == "villagers" || l == "villagercount" || l == "villagercurrent" ||
           l == "resources";
}

static std::string InferResourceTypeFromActor(AActor* actor) {
    if (!::IsValid(actor)) return "Wood";
    FVioScriptValue explicit_type;
    if (GetActorPropVal(actor, "ResourceType", explicit_type) &&
        ((explicit_type.IsString() && !explicit_type.AsString().IsEmpty()) || explicit_type.IsInt())) {
        return NormalizeResourceTypeName(explicit_type);
    }
    std::string tag = actor->NamePrivate.ToString().Std();
    if (actor->GetClass()) tag += " " + actor->GetClass()->ClassName.Std();
    auto rit = ActiveRuntimesByActorId().find(actor->ObjectId);
    if (rit != ActiveRuntimesByActorId().end() && rit->second && rit->second->BlueprintAsset) {
        tag += " " + rit->second->BlueprintAsset->disk_path;
    }
    return NormalizeResourceTypeName(FVioScriptValue::MakeString(tag.c_str()));
}

static bool IsResourceNodeActor(AActor* a) {
    if (!::IsValid(a) || a->bHidden) return false;
    return MatchesActorClassSpec(a, "BP_Tree") ||
           MatchesActorClassSpec(a, "BP_Stone") ||
           MatchesActorClassSpec(a, "BP_Shrub") ||
           MatchesActorClassSpec(a, "BP_Resource") ||
           MatchesActorClassSpec(a, "BP_BaseCrop") ||
           MatchesActorClassSpec(a, "BP_Crop_");
}

static bool IsBuildingActor(AActor* a) {
    if (!::IsValid(a) || a->bHidden) return false;
    return MatchesActorClassSpec(a, "BP_BuildingBase") ||
           MatchesActorClassSpec(a, "BPC_House") ||
           MatchesActorClassSpec(a, "BPC_EndGame") ||
           MatchesActorClassSpec(a, "BPC_TownCenter");
}

static bool IsVillagerActor(AActor* a) {
    if (!::IsValid(a) || a->bHidden) return false;
    return MatchesActorClassSpec(a, "BP_Villager") || MatchesActorClassSpec(a, "Villager");
}

static AActor* ResolveGameModeActor(UWorld* w) {
    if (!w) return nullptr;
    if (::IsValid(w->GetAuthGameMode())) return w->GetAuthGameMode();
    for (AActor* a : w->Actors) {
        if (!::IsValid(a)) continue;
        if (MatchesActorClassSpec(a, "BP_GM") || MatchesActorClassSpec(a, "GameMode")) {
            return a;
        }
    }
    return nullptr;
}

static AActor* FindNearestActorMatching(UWorld* w,
                                        const FVector& origin,
                                        const std::string& cls_spec,
                                        AActor* exclude = nullptr,
                                        double max_radius = -1.0,
                                        bool skip_depleted_resources = false) {
    if (!w) return nullptr;
    AActor* best = nullptr;
    double best_d2 = (max_radius > 0.0) ? (max_radius * max_radius) : 1e30;
    for (AActor* a : w->Actors) {
        if (!::IsValid(a) || a->bHidden || a == exclude) continue;
        if (!MatchesActorClassSpec(a, cls_spec)) continue;
        if (skip_depleted_resources) {
            FVioScriptValue rem;
            if (GetActorPropVal(a, "ResourceAmount", rem) && rem.AsInt() <= 0) continue;
            FVioScriptValue dep;
            if (GetActorPropVal(a, "bDepleted", dep) && dep.AsBool()) continue;
        }
        const double d2 = (a->GetActorLocation() - origin).SizeSquared();
        if (d2 < best_d2) {
            best_d2 = d2;
            best = a;
        }
    }
    return best;
}

static int64_t AddResourceToGameMode(AActor* gm, const std::string& res_type, int64_t delta) {
    if (!::IsValid(gm) || res_type.empty()) return 0;
    FVioScriptValue cur;
    int64_t val = 0;
    if (GetActorPropVal(gm, res_type, cur)) val = cur.AsInt();
    val = std::max<int64_t>(0, val + delta);
    SetActorPropVal(gm, res_type, FVioScriptValue::MakeInt(val));
    auto rit = ActiveRuntimesByActorId().find(gm->ObjectId);
    if (rit != ActiveRuntimesByActorId().end() && rit->second) {
        auto dit = rit->second->Dispatchers.find("OnResourceChanged");
        if (dit != rit->second->Dispatchers.end()) {
            dit->second.Broadcast({FVioScriptValue::MakeString(res_type.c_str()), FVioScriptValue::MakeInt(val)});
        }
    }
    TickUIWidgets(0.0f);
    return val;
}

// ============================================================================
// Cropout Stylized Island Ocean, M_Island Material & Prop Surface Seating
// ============================================================================
struct FVioOceanWorldTrack {
    Uuid7 ocean_actor_id = Uuid7::Nil();
    uint64_t last_island_rev = 0u;
};

static std::mutex& CropoutIslandMutex() {
    static std::mutex M;
    return M;
}

static std::unordered_map<Uuid7, FVioOceanWorldTrack>& OceanTrackByWorldId() {
    static std::unordered_map<Uuid7, FVioOceanWorldTrack> M;
    return M;
}

static std::unordered_map<Uuid7, uint64_t>& LastSeatedIslandRevByWorldId() {
    static std::unordered_map<Uuid7, uint64_t> M;
    return M;
}

static std::unordered_map<Uuid7, std::vector<FVioScatterPlacement>>& IslandScatterCacheByMeshId() {
    static std::unordered_map<Uuid7, std::vector<FVioScatterPlacement>> M;
    return M;
}

static inline double SmoothStepBp(double e0, double e1, double x) {
    const double span = e1 - e0;
    const double t = (std::fabs(span) > 1e-12) ? std::clamp((x - e0) / span, 0.0, 1.0) : (x >= e1 ? 1.0 : 0.0);
    return t * t * (3.0 - 2.0 * t);
}

static bool IsIslandDynamicMesh(const UVioDynamicMeshComponent* dm) {
    if (!dm || dm->Positions.Num() < 12 || dm->Triangles.Num() < 12) return false;
    if (!dm->bIslandWelded && dm->PrimitiveAppendCount <= 0) return false;
    if (dm->bIslandWelded) return true;
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    const int32 nv = dm->Positions.Num();
    const int32 stride = std::max(1, nv / 256);
    for (int32 i = 0; i < nv; i += stride) {
        min_x = std::min(min_x, dm->Positions[i].X);
        max_x = std::max(max_x, dm->Positions[i].X);
        min_y = std::min(min_y, dm->Positions[i].Y);
        max_y = std::max(max_y, dm->Positions[i].Y);
    }
    return std::max(max_x - min_x, max_y - min_y) > 200.0;
}

static void EnsureIslandMaterialBindings(UVioDynamicMeshComponent* dm) {
    if (!dm) return;
    UMaterialInterface* mat = dm->GetMaterial(0);
    bool replace_with_clean = (!mat);
    if (mat) {
        const std::string mname = LowerCopy(mat->NamePrivate.ToString().Std());
        if (dm->bIslandWelded ||
            mname.find("m_island") != std::string::npos ||
            mname.find("m_land") != std::string::npos ||
            mname.find("m_landscape") != std::string::npos ||
            mname.find("townhalllscape") != std::string::npos) {
            // Avoid inheriting raw uninterpreted RGB noise/splat textures from Cropout's M_Landscape asset
            if (mat->BaseColorTexture != nullptr || !mat->TextureParameters.IsEmpty() || mat->ExpressionGraph != nullptr) {
                replace_with_clean = true;
            }
        }
    }
    if (replace_with_clean) {
        mat = NewObject<UMaterialInterface>(dm, FName(TEXT("M_Island_Stylized")));
        dm->SetMaterial(0, mat);
    }
    if (!mat) return;
    mat->ParentMaterial = nullptr;
    mat->BaseColorTexture = nullptr;
    mat->NormalTexture = nullptr;
    mat->RoughnessTexture = nullptr;
    mat->TextureParameters.Empty();
    mat->ExpressionGraph.reset();
    mat->CustomShaderId = Uuid7::Nil();
    mat->UseVertexColorOverride = 1;
    mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.78f);
    mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);
    mat->ScalarParameters.Add(FName(TEXT("Metalness")), 0.0f);
    mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor::White);
    mat->BlendMode = BLEND_Opaque;
}

static bool SampleWorldIslandSurfaceAtXY(UWorld* world,
                                         double world_x,
                                         double world_y,
                                         double& out_world_z,
                                         FVector& out_world_normal) {
    if (!world) return false;
    bool found = false;
    double best_z = -1e30;
    FVector best_n = FVector::UpVector;
    for (AActor* a : world->Actors) {
        if (!::IsValid(a) || a->bHidden) continue;
        auto* dm = a->FindComponentByClass<UVioDynamicMeshComponent>();
        if (!dm || dm->GetTriangleCount() < 2) continue;
        const FTransform xf = dm->GetComponentTransform();
        const FVector local_pt = xf.InverseTransformPosition(FVector(world_x, world_y, 0.0));
        double local_z = 0.0;
        FVector local_n = FVector::UpVector;
        if (dm->SampleSurfaceAtXY(local_pt.X, local_pt.Y, local_z, local_n)) {
            const double wz = xf.TransformPosition(FVector(local_pt.X, local_pt.Y, local_z)).Z;
            if (!found || wz > best_z) {
                best_z = wz;
                FVector wn = xf.TransformVectorNoScale(local_n);
                const double len2 = wn.SizeSquared();
                if (len2 > 1e-12) {
                    wn = wn / std::sqrt(len2);
                    if (wn.Z < 0.0) wn = -wn;
                } else {
                    wn = FVector::UpVector;
                }
                best_n = wn;
                found = true;
            }
        }
    }
    if (found) {
        out_world_z = best_z;
        out_world_normal = best_n;
    }
    return found;
}

static bool SampleWorldIslandSurfaceHeight(UWorld* world, double world_x, double world_y, double& out_world_z) {
    FVector unused_normal = FVector::UpVector;
    return SampleWorldIslandSurfaceAtXY(world, world_x, world_y, out_world_z, unused_normal);
}

static UVioDynamicMeshComponent* FindPrimaryIslandDynamicMesh(UWorld* world) {
    if (!world) return nullptr;
    UVioDynamicMeshComponent* best = nullptr;
    int32 best_tris = 0;
    for (AActor* a : world->Actors) {
        if (!::IsValid(a) || a->bHidden) continue;
        auto* dm = a->FindComponentByClass<UVioDynamicMeshComponent>();
        if (!dm || !IsIslandDynamicMesh(dm)) continue;
        const int32 tc = dm->GetTriangleCount();
        if (!best || tc > best_tris) {
            best = dm;
            best_tris = tc;
        }
    }
    return best;
}

static bool InferCropoutScatterKind(AActor* actor, EVioCropoutScatterKind& out_kind) {
    if (!::IsValid(actor)) return false;
    const std::string aname = LowerCopy(actor->NamePrivate.ToString().Std());
    const std::string cname = actor->GetClass() ? LowerCopy(actor->GetClass()->ClassName.Std()) : std::string();
    auto hasAny = [&](const char* sub) {
        return aname.find(sub) != std::string::npos || cname.find(sub) != std::string::npos;
    };
    if (hasAny("townhall") || hasAny("towncenter") || IsVillagerActor(actor)) {
        return false;
    }
    if (IsBuildingActor(actor) || hasAny("house") || hasAny("monument")) {
        out_kind = EVioCropoutScatterKind::BuildingPad;
        return true;
    }
    if (hasAny("tree")) {
        out_kind = EVioCropoutScatterKind::Tree;
        return true;
    }
    if (hasAny("stone") || hasAny("rock") || hasAny("boulder")) {
        out_kind = EVioCropoutScatterKind::Stone;
        return true;
    }
    if (hasAny("shrub") || hasAny("bush") || hasAny("crop")) {
        out_kind = EVioCropoutScatterKind::Bush;
        return true;
    }
    return false;
}

static bool IsValidIslandSurfaceForKind(bool has_kind, EVioCropoutScatterKind kind, double z, double nz) {
    if (z < 8.0) return false;
    if (!has_kind) return nz >= 0.80;
    const EVioIslandElevationBand band = UVioDynamicMeshComponent::ClassifyIslandElevationBand(z, nz);
    switch (kind) {
        case EVioCropoutScatterKind::BuildingPad:
            return z >= 88.0 && nz >= 0.92 &&
                   (band == EVioIslandElevationBand::MeadowPlateau || band == EVioIslandElevationBand::HighlandRidge);
        case EVioCropoutScatterKind::Tree:
            return z >= 86.0 && nz >= 0.86 &&
                   (band == EVioIslandElevationBand::MeadowPlateau || band == EVioIslandElevationBand::HighlandRidge);
        case EVioCropoutScatterKind::Stone:
            return z >= 14.0 && nz >= 0.62 &&
                   (band == EVioIslandElevationBand::CoastalSlope ||
                    band == EVioIslandElevationBand::HighlandRidge ||
                    band == EVioIslandElevationBand::Beach);
        case EVioCropoutScatterKind::Bush:
            return z >= 20.0 && nz >= 0.80 &&
                   ((band == EVioIslandElevationBand::MeadowPlateau && z < 114.0) ||
                    band == EVioIslandElevationBand::CoastalSlope ||
                    band == EVioIslandElevationBand::Beach);
    }
    return false;
}

static bool IsCropoutGroundPropActor(AActor* a) {
    if (!::IsValid(a) || a->bHidden) return false;
    if (a->FindComponentByClass<UVioDynamicMeshComponent>() != nullptr) return false;
    const std::string aname = LowerCopy(a->NamePrivate.ToString().Std());
    const std::string cname = a->GetClass() ? LowerCopy(a->GetClass()->ClassName.Std()) : std::string();
    auto hasAny = [&](const char* sub) {
        return aname.find(sub) != std::string::npos || cname.find(sub) != std::string::npos;
    };
    if (hasAny("islandgen") || hasAny("island_gen") || hasAny("ocean") || hasAny("waterplane") ||
        hasAny("bp_gm") || hasAny("gamemode") || hasAny("spawner") || hasAny("camera") ||
        hasAny("light") || hasAny("sky") || hasAny("playercontroller") || hasAny("bp_pc")) {
        return false;
    }
    return IsVillagerActor(a) || IsBuildingActor(a) || IsResourceNodeActor(a) ||
           hasAny("townhall") || hasAny("towncenter") || hasAny("house") ||
           hasAny("boulder") || hasAny("rock") || hasAny("tree") ||
           hasAny("crop") || hasAny("shrub") || hasAny("monument");
}

static double ComputeActorSeatingOffsetZ(AActor* actor) {
    if (!::IsValid(actor)) return 0.0;
    for (UActorComponent* comp : actor->OwnedComponents) {
        if (auto* skc = Cast<USkeletalMeshComponent>(comp)) {
            const double rz = skc->GetRelativeLocation().Z;
            if (rz < -10.0) return -rz;
        }
    }
    for (UActorComponent* comp : actor->OwnedComponents) {
        if (auto* smc = Cast<UStaticMeshComponent>(comp)) {
            if (UStaticMesh* sm = smc->GetStaticMesh()) {
                const FBox bb = sm->GetBoundingBox();
                if (bb.IsValid) {
                    const double sz = std::max(0.01, std::fabs(smc->GetComponentTransform().GetScale3D().Z));
                    if (bb.Min.Z < -15.0) {
                        return -bb.Min.Z * sz;
                    }
                }
            }
        }
    }
    return 0.0;
}

static bool SeatActorOnIslandSurface(AActor* actor, UWorld* world) {
    if (!::IsValid(actor) || !world || !IsCropoutGroundPropActor(actor)) return false;
    const FVector loc = actor->GetActorLocation();
    double z_surface = 0.0;
    if (!SampleWorldIslandSurfaceHeight(world, loc.X, loc.Y, z_surface)) return false;
    if (z_surface <= -10.0) return false;
    const double target_z = z_surface + ComputeActorSeatingOffsetZ(actor);
    if (std::fabs(loc.Z - target_z) > 0.25) {
        actor->SetActorLocation(FVector(loc.X, loc.Y, target_z));
    }
    return true;
}

static void SeatAllCropoutPropsOnIsland(UWorld* world) {
    if (!world) return;

    UVioDynamicMeshComponent* island_dm = FindPrimaryIslandDynamicMesh(world);
    std::vector<FVioScatterPlacement> scatter_slots;
    FTransform island_xf = FTransform::Identity;
    if (island_dm) {
        island_xf = island_dm->GetComponentTransform();
        std::lock_guard<std::mutex> lk(CropoutIslandMutex());
        auto it = IslandScatterCacheByMeshId().find(island_dm->DynamicMeshId);
        if (it != IslandScatterCacheByMeshId().end() && !it->second.empty()) {
            scatter_slots = it->second;
        } else {
            FVioIslandScatterConfig scfg{};
            scfg.seed = 1337ULL ^ island_dm->DynamicMeshId.Hash();
            // Anchor town center clear zone to actual TownCenter actor if present
            for (AActor* a : world->Actors) {
                if (!::IsValid(a) || a->bHidden) continue;
                const std::string aname = LowerCopy(a->NamePrivate.ToString().Std());
                if (aname.find("towncenter") != std::string::npos || aname.find("townhall") != std::string::npos) {
                    const FVector ltc = island_xf.InverseTransformPosition(a->GetActorLocation());
                    scfg.town_center_local_xy = FVector2D(ltc.X, ltc.Y);
                    break;
                }
            }
            scatter_slots = island_dm->GenerateElevationBandScatter(scfg);
            IslandScatterCacheByMeshId()[island_dm->DynamicMeshId] = scatter_slots;
        }
    }

    std::unordered_set<Uuid7> used_slot_ids;
    for (AActor* a : world->Actors) {
        if (!IsCropoutGroundPropActor(a)) continue;

        EVioCropoutScatterKind skind = EVioCropoutScatterKind::Tree;
        const bool has_kind = InferCropoutScatterKind(a, skind);
        const FVector loc = a->GetActorLocation();
        double z_surface = 0.0;
        FVector n_surface = FVector::UpVector;
        const bool sampled = SampleWorldIslandSurfaceAtXY(world, loc.X, loc.Y, z_surface, n_surface);
        const double seat_offset_z = ComputeActorSeatingOffsetZ(a);

        if (sampled && IsValidIslandSurfaceForKind(has_kind, skind, z_surface, n_surface.Z)) {
            const double target_z = z_surface + seat_offset_z;
            if (std::fabs(loc.Z - target_z) > 0.25) {
                a->SetActorLocation(FVector(loc.X, loc.Y, target_z));
            }
            continue;
        }

        if (has_kind && !scatter_slots.empty()) {
            const FVioScatterPlacement* chosen = nullptr;
            for (const auto& slot : scatter_slots) {
                if (slot.kind == skind && used_slot_ids.find(slot.placement_id) == used_slot_ids.end()) {
                    chosen = &slot;
                    break;
                }
            }
            if (chosen) {
                used_slot_ids.insert(chosen->placement_id);
                const FVector wpos = island_xf.TransformPosition(chosen->local_position);
                a->SetActorLocation(FVector(wpos.X, wpos.Y, wpos.Z + seat_offset_z));
                continue;
            }
        }

        // Preserve existing non-scatterable dry seating behavior (e.g., Villager / TownCenter)
        if (sampled && z_surface > -10.0) {
            const double target_z = z_surface + seat_offset_z;
            if (std::fabs(loc.Z - target_z) > 0.25) {
                a->SetActorLocation(FVector(loc.X, loc.Y, target_z));
            }
        }
    }
}

static bool WorldHasExternalOceanMesh(UWorld* world, const Uuid7& our_ocean_id) {
    if (!world) return false;
    for (AActor* a : world->Actors) {
        if (!::IsValid(a) || a->bHidden) continue;
        if (our_ocean_id.IsValid() && a->ObjectId == our_ocean_id) continue;
        if (a->FindComponentByClass<UVioWaterBodyComponent>() != nullptr) return true;
        const std::string aname = LowerCopy(a->NamePrivate.ToString().Std());
        const bool water_named =
            aname.find("stylizedocean") != std::string::npos ||
            aname.find("oceanplane") != std::string::npos ||
            aname.find("oceanmesh") != std::string::npos;
        if (water_named) {
            if (auto* pmc = a->FindComponentByClass<UProceduralMeshComponent>();
                pmc && pmc->GetNumSections() > 0) {
                return true;
            }
        }
    }
    return false;
}

static AActor* EnsureStylizedOceanForIsland(UWorld* world, UVioDynamicMeshComponent* island_dm) {
    if (!world || !island_dm || !IsIslandDynamicMesh(island_dm)) return nullptr;

    Uuid7 existing_ocean_id = Uuid7::Nil();
    uint64_t last_rev = 0u;
    {
        std::lock_guard<std::mutex> lk(CropoutIslandMutex());
        auto it = OceanTrackByWorldId().find(world->ObjectId);
        if (it != OceanTrackByWorldId().end()) {
            existing_ocean_id = it->second.ocean_actor_id;
            last_rev = it->second.last_island_rev;
        }
    }

    if (WorldHasExternalOceanMesh(world, existing_ocean_id)) {
        return nullptr;
    }

    // Hide raw unshaded Cropout deep static water/underwater planes (Z <= -50) so our stylized ocean at Z = -12 renders cleanly
    for (AActor* a : world->Actors) {
        if (!::IsValid(a) || a->bHidden) continue;
        if (existing_ocean_id.IsValid() && a->ObjectId == existing_ocean_id) continue;
        const std::string aname = LowerCopy(a->NamePrivate.ToString().Std());
        if (aname.find("sm_waterplane") != std::string::npos ||
            aname.find("underwaterplane") != std::string::npos) {
            a->bHidden = true;
        }
    }

    AActor* ocean_actor = existing_ocean_id.IsValid()
        ? Cast<AActor>(ObjectRegistry::Get().FindObjectById(existing_ocean_id))
        : nullptr;
    if (ocean_actor && (!::IsValid(ocean_actor) || ocean_actor->GetWorld() != world)) {
        ocean_actor = nullptr;
    }

    const uint64_t cur_rev = std::max<uint64_t>(1u, island_dm->GeometryRevision);
    if (ocean_actor && last_rev == cur_rev) {
        return ocean_actor;
    }

    // Compute island XY bounds & waterline shoreline perimeter in world space
    const FTransform ixf = island_dm->GetComponentTransform();
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    struct ShorePt { double x; double y; };
    std::vector<ShorePt> shore_pts;
    shore_pts.reserve(256u);
    const int32 nv = island_dm->Positions.Num();
    const int32 stride = std::max(1, nv / 2304);
    for (int32 i = 0; i < nv; i += stride) {
        const FVector wp = ixf.TransformPosition(island_dm->Positions[i]);
        min_x = std::min(min_x, wp.X);
        max_x = std::max(max_x, wp.X);
        min_y = std::min(min_y, wp.Y);
        max_y = std::max(max_y, wp.Y);
        if (std::fabs(wp.Z - (-12.0)) < 32.0) {
            shore_pts.push_back({wp.X, wp.Y});
        }
    }
    const double cx = 0.5 * (min_x + max_x);
    const double cy = 0.5 * (min_y + max_y);
    const double island_rad = std::max(250.0, 0.45 * std::hypot(max_x - min_x, max_y - min_y));

    if (!ocean_actor) {
        ocean_actor = world->SpawnActor<AActor>(FVector(cx, cy, -12.0), FRotator::ZeroRotator);
        if (!ocean_actor) return nullptr;
        ocean_actor->NamePrivate = FName(TEXT("VioStylizedOcean"));
    } else {
        ocean_actor->SetActorLocation(FVector(cx, cy, -12.0));
    }

    UProceduralMeshComponent* pmc = ocean_actor->FindComponentByClass<UProceduralMeshComponent>();
    if (!pmc) {
        pmc = NewObject<UProceduralMeshComponent>(ocean_actor, FName(TEXT("StylizedOceanMesh")));
        ocean_actor->SetRootComponent(pmc);
        pmc->RegisterComponent();
    }

    // Build 40000x40000 cm subdivided stylized ocean grid at Z = -12 cm (local Z = 0 on actor at Z = -12)
    constexpr int32 kOceanGrid = 64;
    constexpr double kHalfExtent = 20000.0; // 40000 x 40000 cm
    TArray<FVector> verts;
    TArray<int32> tris;
    TArray<FVector> norms;
    TArray<FVector2D> uvs;
    TArray<FColor> cols;
    verts.Reserve(kOceanGrid * kOceanGrid);
    norms.Reserve(kOceanGrid * kOceanGrid);
    uvs.Reserve(kOceanGrid * kOceanGrid);
    cols.Reserve(kOceanGrid * kOceanGrid);
    tris.Reserve((kOceanGrid - 1) * (kOceanGrid - 1) * 6);

    auto gradedOffset = [](double u_signed) -> double {
        // Dense mesh resolution near island shoreline (~120cm cells) expanding smoothly to +/-20000 cm horizon
        return kHalfExtent * (0.18 * u_signed + 0.82 * u_signed * u_signed * u_signed);
    };

    for (int32 iy = 0; iy < kOceanGrid; ++iy) {
        const double v01 = static_cast<double>(iy) / static_cast<double>(kOceanGrid - 1);
        const double ly = gradedOffset(v01 * 2.0 - 1.0);
        const double wy = cy + ly;
        for (int32 ix = 0; ix < kOceanGrid; ++ix) {
            const double u01 = static_cast<double>(ix) / static_cast<double>(kOceanGrid - 1);
            const double lx = gradedOffset(u01 * 2.0 - 1.0);
            const double wx = cx + lx;

            verts.Add(FVector(lx, ly, 0.0));
            norms.Add(FVector::UpVector);
            uvs.Add(FVector2D(u01 * 40.0, v01 * 40.0));

            // Compute distance to island shoreline perimeter
            double d_shore = 0.0;
            const FVector iloc = ixf.InverseTransformPosition(FVector(wx, wy, 0.0));
            double island_lz = 0.0;
            bool over_dry_island = false;
            if (island_dm->SampleSurfaceHeightAtXY(iloc.X, iloc.Y, island_lz)) {
                const double island_wz = ixf.TransformPosition(FVector(iloc.X, iloc.Y, island_lz)).Z;
                if (island_wz >= -12.0) over_dry_island = true;
            }

            if (over_dry_island) {
                d_shore = 0.0;
            } else if (!shore_pts.empty()) {
                double min_d2 = 1e30;
                for (const auto& sp : shore_pts) {
                    const double dx = wx - sp.x;
                    const double dy = wy - sp.y;
                    const double d2 = dx * dx + dy * dy;
                    if (d2 < min_d2) min_d2 = d2;
                }
                d_shore = std::sqrt(min_d2);
            } else {
                d_shore = std::max(0.0, std::hypot(lx, ly) - island_rad);
            }

            // Organic shoreline wave shimmer
            const double ang = std::atan2(ly, lx);
            const double wave_mod = (std::sin(ang * 9.0) * 14.0 + std::cos(ang * 15.0 + 1.2) * 8.0);
            const double d_eff = std::max(0.0, d_shore + wave_mod);

            // Shallow-turquoise (36, 188, 198) near shoreline -> rich cerulean (22, 112, 168) offshore
            const double offshore_t = SmoothStepBp(240.0, 3400.0, d_eff);
            double r = 36.0 + (22.0 - 36.0) * offshore_t;
            double g = 188.0 + (112.0 - 188.0) * offshore_t;
            double b = 198.0 + (168.0 - 198.0) * offshore_t;

            // Crisp foamy white-aqua (232, 250, 252) shoreline ring around the island perimeter
            const double foam_t = 1.0 - SmoothStepBp(12.0, 125.0, d_eff);
            r = r + (232.0 - r) * foam_t;
            g = g + (250.0 - g) * foam_t;
            b = b + (252.0 - b) * foam_t;

            cols.Add(FColor(static_cast<uint8>(std::clamp(std::lround(r), 0L, 255L)),
                            static_cast<uint8>(std::clamp(std::lround(g), 0L, 255L)),
                            static_cast<uint8>(std::clamp(std::lround(b), 0L, 255L)),
                            255u));
        }
    }

    for (int32 iy = 0; iy < kOceanGrid - 1; ++iy) {
        for (int32 ix = 0; ix < kOceanGrid - 1; ++ix) {
            const int32 i00 = iy * kOceanGrid + ix;
            const int32 i10 = i00 + 1;
            const int32 i01 = i00 + kOceanGrid;
            const int32 i11 = i01 + 1;
            tris.Add(i00); tris.Add(i10); tris.Add(i11);
            tris.Add(i00); tris.Add(i11); tris.Add(i01);
        }
    }

    TArray<FProcMeshTangent> tangents;
    pmc->CreateMeshSection(0, verts, tris, norms, uvs, cols, tangents, /*bCreateCollision=*/false);
    pmc->bBoundsValid = true;
    pmc->Bounds = FBoxSphereBounds(FVector(cx, cy, -12.0), FVector(kHalfExtent, kHalfExtent, 10.0), kHalfExtent * 1.41421356);

    UMaterialInterface* water_mat = pmc->GetMaterial(0);
    if (!water_mat) {
        water_mat = NewObject<UMaterialInterface>(pmc, FName(TEXT("M_StylizedOcean_VC")));
        pmc->SetMaterial(0, water_mat);
    }
    if (water_mat) {
        water_mat->ParentMaterial = nullptr;
        water_mat->BaseColorTexture = nullptr;
        water_mat->NormalTexture = nullptr;
        water_mat->RoughnessTexture = nullptr;
        water_mat->TextureParameters.Empty();
        water_mat->ExpressionGraph.reset();
        water_mat->CustomShaderId = Uuid7::Nil();
        water_mat->UseVertexColorOverride = 1;
        water_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.14f);
        water_mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);
        water_mat->ScalarParameters.Add(FName(TEXT("Specular")), 0.85f);
        water_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor::White);
        water_mat->BlendMode = BLEND_Opaque;
    }

    {
        std::lock_guard<std::mutex> lk(CropoutIslandMutex());
        OceanTrackByWorldId()[world->ObjectId] = FVioOceanWorldTrack{ocean_actor->ObjectId, cur_rev};
    }
    return ocean_actor;
}

static int64_t HarvestFromResourceNode(AActor* res_node, int64_t requested) {
    if (!::IsValid(res_node)) return 0;
    const int64_t req = std::max<int64_t>(1, requested);
    FVioScriptValue stock_val;
    int64_t stock = 100;
    if (GetActorPropVal(res_node, "ResourceAmount", stock_val)) {
        stock = stock_val.AsInt();
    } else if (GetActorPropVal(res_node, "Stock", stock_val)) {
        stock = stock_val.AsInt();
    }
    const int64_t taken = std::min<int64_t>(req, std::max<int64_t>(0, stock));
    const int64_t remaining = std::max<int64_t>(0, stock - taken);
    SetActorPropVal(res_node, "ResourceAmount", FVioScriptValue::MakeInt(remaining));
    SetActorPropVal(res_node, "Stock", FVioScriptValue::MakeInt(remaining));
    if (remaining <= 0) {
        SetActorPropVal(res_node, "bDepleted", FVioScriptValue::MakeBool(true));
    }
    return taken;
}

static double ProgressBuildingActor(AActor* bld, double delta_progress) {
    if (!::IsValid(bld)) return 0.0;
    FVioScriptValue cur;
    double prog = 0.0;
    if (GetActorPropVal(bld, "BuildProgress", cur)) prog = cur.AsDouble();
    prog = std::clamp(prog + std::max(0.0, delta_progress), 0.0, 1.0);
    const int64_t stage = static_cast<int64_t>(std::floor(prog * 3.0 + 1e-6));
    const bool complete = (prog >= 1.0 - 1e-5);
    SetActorPropVal(bld, "BuildProgress", FVioScriptValue::MakeDouble(prog));
    SetActorPropVal(bld, "BuildStage", FVioScriptValue::MakeInt(stage));
    SetActorPropVal(bld, "bBuildComplete", FVioScriptValue::MakeBool(complete));
    auto rit = ActiveRuntimesByActorId().find(bld->ObjectId);
    if (rit != ActiveRuntimesByActorId().end() && rit->second) {
        auto dit = rit->second->Dispatchers.find("OnBuildProgressed");
        if (dit != rit->second->Dispatchers.end()) {
            dit->second.Broadcast({FVioScriptValue::MakeDouble(prog), FVioScriptValue::MakeBool(complete)});
        }
        if (complete) {
            auto cit = rit->second->Dispatchers.find("OnBuildComplete");
            if (cit != rit->second->Dispatchers.end()) {
                cit->second.Broadcast({FVioScriptValue::MakeObject(bld)});
            }
        }
    }
    return prog;
}

static bool StepActorTowardDestination(AActor* actor, const FVector& dest, float speed_cm_s, float accept_r, float dt) {
    if (!::IsValid(actor)) return true;
    if (!actor->RootComponent) {
        auto* rc = NewObject<USceneComponent>(actor, FName(TEXT("DefaultSceneRoot")));
        actor->SetRootComponent(rc);
        rc->RegisterComponent();
    }
    const FVector pos = actor->GetActorLocation();
    const FVector delta(dest.X - pos.X, dest.Y - pos.Y, 0.0);
    const double dist2d = delta.Size();
    if (dist2d <= static_cast<double>(std::max(5.0f, accept_r))) {
        if (auto* ch = Cast<ACharacter>(actor); ch && ch->GetCharacterMovement()) {
            ch->GetCharacterMovement()->Velocity = FVector::ZeroVector;
        }
        return true;
    }
    const FVector dir = delta / dist2d;
    const double step = std::min(dist2d, static_cast<double>(std::max(10.0f, speed_cm_s) * std::max(0.0f, dt)));
    double next_z = pos.Z;
    double island_z = 0.0;
    if (SampleWorldIslandSurfaceHeight(actor->GetWorld(), pos.X + dir.X * step, pos.Y + dir.Y * step, island_z) &&
        island_z > -10.0) {
        next_z = island_z + ComputeActorSeatingOffsetZ(actor);
    }
    const FVector next_pos(pos.X + dir.X * step, pos.Y + dir.Y * step, next_z);
    actor->SetActorLocation(next_pos);
    const double yaw_deg = std::atan2(dir.Y, dir.X) * kRadToDeg;
    actor->SetActorRotation(FRotator(0.0, yaw_deg, 0.0));
    if (auto* ch = Cast<ACharacter>(actor); ch && ch->GetCharacterMovement()) {
        ch->GetCharacterMovement()->Velocity = dir * static_cast<double>(speed_cm_s);
    }
    return (dist2d - step) <= static_cast<double>(std::max(5.0f, accept_r));
}

static const char* VillagerStateName(EVioVillagerState st) {
    switch (st) {
        case EVioVillagerState::MovingToResource:      return "MovingToResource";
        case EVioVillagerState::Harvesting:            return "Harvesting";
        case EVioVillagerState::ReturningToTownCenter: return "ReturningToTownCenter";
        case EVioVillagerState::MovingToBuildSite:     return "MovingToBuildSite";
        case EVioVillagerState::Building:              return "Building";
        default:                                       return "Idle";
    }
}

static void TickCropoutVillagerTasks(UWorld* world, float delta_seconds) {
    if (!world || delta_seconds <= 0.0f) return;
    if (world->Actors.Num() > 64 && ActiveRuntimesByActorId().empty()) {
        std::lock_guard<std::mutex> lk(VillagerTaskMutex());
        if (ActiveVillagerTasksByActorId().empty()) return;
    }

    // 1. Discover any BP_Villager actors with dynamic TargetResource/TargetBuilding/TargetActor assignments
    AActor* gm = ResolveGameModeActor(world);
    for (AActor* a : world->Actors) {
        if (!IsVillagerActor(a)) continue;
        FVioScriptValue tgt_val;
        AActor* explicit_target = nullptr;
        bool explicit_is_build = false;
        if (GetActorPropVal(a, "TargetBuilding", tgt_val) && tgt_val.IsObject()) {
            explicit_target = Cast<AActor>(tgt_val.AsObject());
            explicit_is_build = true;
        } else if (GetActorPropVal(a, "TargetResource", tgt_val) && tgt_val.IsObject()) {
            explicit_target = Cast<AActor>(tgt_val.AsObject());
        } else if (GetActorPropVal(a, "TargetActor", tgt_val) && tgt_val.IsObject()) {
            explicit_target = Cast<AActor>(tgt_val.AsObject());
            explicit_is_build = IsBuildingActor(explicit_target) && !MatchesActorClassSpec(explicit_target, "BPC_TownCenter");
        }
        if (explicit_target && ::IsValid(explicit_target)) {
            std::lock_guard<std::mutex> lk(VillagerTaskMutex());
            auto& task = ActiveVillagerTasksByActorId()[a->ObjectId];
            if (task.villager_id.IsNil() || task.target_actor_id != explicit_target->ObjectId) {
                task.villager_id = a->ObjectId;
                task.target_actor_id = explicit_target->ObjectId;
                task.game_mode_id = gm ? gm->ObjectId : Uuid7::Nil();
                if (AActor* tc = FindNearestActorMatching(world, a->GetActorLocation(), "BPC_TownCenter", a)) {
                    task.dropoff_actor_id = tc->ObjectId;
                }
                if (explicit_is_build) {
                    task.state = EVioVillagerState::MovingToBuildSite;
                } else {
                    task.resource_type = InferResourceTypeFromActor(explicit_target);
                    task.state = EVioVillagerState::MovingToResource;
                }
                task.action_timer = 0.0f;
            }
        }
    }

    // 1b. Autonomous idle villager harvesting/patrol after startup settle
    if (world->GetTimeSeconds() >= 0.35) {
        std::vector<AActor*> res_nodes;
        for (AActor* r : world->Actors) {
            if (!::IsValid(r) || r->bHidden) continue;
            if (IsResourceNodeActor(r)) res_nodes.push_back(r);
        }
        size_t vil_idx = 0;
        for (AActor* a : world->Actors) {
            if (!IsVillagerActor(a)) continue;
            std::lock_guard<std::mutex> lk(VillagerTaskMutex());
            auto& existing = ActiveVillagerTasksByActorId();
            auto it = existing.find(a->ObjectId);
            if (it == existing.end()) {
                FVioVillagerTaskState task;
                task.villager_id = a->ObjectId;
                task.game_mode_id = gm ? gm->ObjectId : Uuid7::Nil();
                if (AActor* tc = FindNearestActorMatching(world, a->GetActorLocation(), "BPC_TownCenter", a)) {
                    task.dropoff_actor_id = tc->ObjectId;
                }
                if (!res_nodes.empty()) {
                    AActor* res = res_nodes[vil_idx % res_nodes.size()];
                    task.target_actor_id = res->ObjectId;
                    task.resource_type = InferResourceTypeFromActor(res);
                    task.state = EVioVillagerState::MovingToResource;
                    task.move_speed = 240.0f;
                } else {
                    const double ang = static_cast<double>(vil_idx) * 2.0943951;
                    task.state = EVioVillagerState::Idle;
                    task.has_move_destination = true;
                    task.move_destination = FVector(std::cos(ang) * 900.0, std::sin(ang) * 900.0, a->GetActorLocation().Z);
                    task.move_speed = 240.0f;
                }
                existing[a->ObjectId] = std::move(task);
            } else if (it->second.state == EVioVillagerState::Idle && !it->second.has_move_destination && res_nodes.empty()) {
                const double ang = world->GetTimeSeconds() * 0.45 + static_cast<double>(vil_idx) * 2.0943951;
                it->second.has_move_destination = true;
                it->second.move_destination = FVector(std::cos(ang) * 950.0, std::sin(ang) * 950.0, a->GetActorLocation().Z);
                it->second.move_speed = 240.0f;
            }
            ++vil_idx;
        }
    }

    // 2. Snapshot task keys so callbacks/dispatchers never invalidate iteration
    std::vector<Uuid7> actor_ids;
    {
        std::lock_guard<std::mutex> lk(VillagerTaskMutex());
        actor_ids.reserve(ActiveVillagerTasksByActorId().size());
        for (const auto& [aid, _] : ActiveVillagerTasksByActorId()) actor_ids.push_back(aid);
    }

    for (const Uuid7& aid : actor_ids) {
        AActor* mover = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        if (!::IsValid(mover) || mover->GetWorld() != world) continue;

        FVioVillagerTaskState task;
        {
            std::lock_guard<std::mutex> lk(VillagerTaskMutex());
            auto it = ActiveVillagerTasksByActorId().find(aid);
            if (it == ActiveVillagerTasksByActorId().end()) continue;
            task = it->second;
        }

        // Case A: Standalone AI_MoveTo / SimpleMoveToLocation direct steering goal
        if (task.state == EVioVillagerState::Idle && task.has_move_destination) {
            if (StepActorTowardDestination(mover, task.move_destination, task.move_speed, task.acceptance_radius, delta_seconds)) {
                task.has_move_destination = false;
            }
        } else if (task.state == EVioVillagerState::MovingToResource) {
            AActor* res = Cast<AActor>(ObjectRegistry::Get().FindObjectById(task.target_actor_id));
            bool res_depleted = false;
            if (::IsValid(res)) {
                FVioScriptValue rem;
                if (GetActorPropVal(res, "ResourceAmount", rem) && rem.AsInt() <= 0) res_depleted = true;
            }
            if (!::IsValid(res) || res->bHidden || res_depleted) {
                const char* search_cls = (task.resource_type == "Stone") ? "BP_Stone"
                                       : (task.resource_type == "Food" ? "BP_Shrub" : "BP_Tree");
                res = FindNearestActorMatching(world, mover->GetActorLocation(), search_cls, mover, -1.0, true);
                if (!res) res = FindNearestActorMatching(world, mover->GetActorLocation(), "BP_Resource", mover, -1.0, true);
                task.target_actor_id = res ? res->ObjectId : Uuid7::Nil();
            }
            if (::IsValid(res)) {
                task.resource_type = InferResourceTypeFromActor(res);
                if (StepActorTowardDestination(mover, res->GetActorLocation(), task.move_speed, task.acceptance_radius, delta_seconds)) {
                    task.state = EVioVillagerState::Harvesting;
                    task.action_timer = 0.0f;
                }
            } else {
                task.state = EVioVillagerState::Idle;
            }
        } else if (task.state == EVioVillagerState::Harvesting) {
            AActor* res = Cast<AActor>(ObjectRegistry::Get().FindObjectById(task.target_actor_id));
            if (!::IsValid(res) || res->bHidden) {
                task.state = EVioVillagerState::MovingToResource;
            } else {
                task.action_timer += delta_seconds;
                if (task.action_timer >= task.harvest_duration) {
                    const int64_t harvested = HarvestFromResourceNode(res, task.carry_capacity);
                    task.carrying_amount += harvested;
                    task.action_timer = 0.0f;
                    SetActorPropVal(mover, "CarryingAmount", FVioScriptValue::MakeInt(task.carrying_amount));
                    SetActorPropVal(mover, "CarryingResourceType", FVioScriptValue::MakeString(task.resource_type.c_str()));
                    if (task.dropoff_actor_id.IsNil()) {
                        if (AActor* tc = FindNearestActorMatching(world, mover->GetActorLocation(), "BPC_TownCenter", mover)) {
                            task.dropoff_actor_id = tc->ObjectId;
                        }
                    }
                    if (harvested > 0) {
                        task.state = EVioVillagerState::ReturningToTownCenter;
                    } else {
                        task.target_actor_id = Uuid7::Nil();
                        task.state = EVioVillagerState::MovingToResource;
                    }
                }
            }
        } else if (task.state == EVioVillagerState::ReturningToTownCenter) {
            AActor* tc = Cast<AActor>(ObjectRegistry::Get().FindObjectById(task.dropoff_actor_id));
            if (!::IsValid(tc)) {
                tc = FindNearestActorMatching(world, mover->GetActorLocation(), "BPC_TownCenter", mover);
                task.dropoff_actor_id = tc ? tc->ObjectId : Uuid7::Nil();
            }
            const FVector drop_pos = ::IsValid(tc) ? tc->GetActorLocation() : FVector::ZeroVector;
            if (StepActorTowardDestination(mover, drop_pos, task.move_speed, std::max(task.acceptance_radius, 110.0f), delta_seconds)) {
                AActor* target_gm = Cast<AActor>(ObjectRegistry::Get().FindObjectById(task.game_mode_id));
                if (!::IsValid(target_gm)) target_gm = gm;
                if (::IsValid(target_gm) && task.carrying_amount > 0) {
                    AddResourceToGameMode(target_gm, task.resource_type, task.carrying_amount);
                }
                FVioScriptValue prev_dep;
                int64_t total_dep = GetActorPropVal(mover, "TotalDeposited", prev_dep) ? prev_dep.AsInt() : 0;
                SetActorPropVal(mover, "TotalDeposited", FVioScriptValue::MakeInt(total_dep + task.carrying_amount));
                task.carrying_amount = 0;
                SetActorPropVal(mover, "CarryingAmount", FVioScriptValue::MakeInt(0));
                task.state = EVioVillagerState::MovingToResource;
            }
        } else if (task.state == EVioVillagerState::MovingToBuildSite) {
            AActor* bld = Cast<AActor>(ObjectRegistry::Get().FindObjectById(task.target_actor_id));
            if (!::IsValid(bld) || bld->bHidden) {
                task.state = EVioVillagerState::Idle;
            } else if (StepActorTowardDestination(mover, bld->GetActorLocation(), task.move_speed, std::max(task.acceptance_radius, 95.0f), delta_seconds)) {
                task.state = EVioVillagerState::Building;
                task.action_timer = 0.0f;
            }
        } else if (task.state == EVioVillagerState::Building) {
            AActor* bld = Cast<AActor>(ObjectRegistry::Get().FindObjectById(task.target_actor_id));
            if (!::IsValid(bld) || bld->bHidden) {
                task.state = EVioVillagerState::Idle;
            } else {
                const double prog = ProgressBuildingActor(bld, static_cast<double>(task.build_rate_per_sec * delta_seconds));
                if (prog >= 1.0 - 1e-5) {
                    task.state = EVioVillagerState::Idle;
                }
            }
        }

        SetActorPropVal(mover, "VillagerState", FVioScriptValue::MakeString(VillagerStateName(task.state)));
        {
            std::lock_guard<std::mutex> lk(VillagerTaskMutex());
            ActiveVillagerTasksByActorId()[aid] = std::move(task);
        }
    }
}

} // namespace

// ============================================================================
// FVioLatentActionManager
// ============================================================================
FVioLatentActionManager& FVioLatentActionManager::Get() {
    static FVioLatentActionManager Inst;
    return Inst;
}

Uuid7 FVioLatentActionManager::ScheduleDelay(UWorld* world,
                                             AActor* owner,
                                             float seconds,
                                             std::string resume_function,
                                             std::function<void(const FVioScriptValue&)> on_complete) {
    FVioLatentAction act;
    act.action_id = Uuid7::New();
    act.world_id = world ? world->GetObjectId() : Uuid7::Nil();
    act.owner_actor_id = owner ? owner->ObjectId : Uuid7::Nil();
    act.kind = EVioLatentActionKind::Delay;
    act.remaining_seconds = std::max(0.0f, seconds);
    act.resume_function = std::move(resume_function);
    act.on_complete = std::move(on_complete);
    Uuid7 id = act.action_id;
    std::lock_guard<std::mutex> lk(LatentMutex());
    actions_.push_back(std::move(act));
    return id;
}

Uuid7 FVioLatentActionManager::ScheduleRetriggerableDelay(UWorld* world,
                                                          AActor* owner,
                                                          const std::string& tag_key,
                                                          float seconds,
                                                          std::string resume_function,
                                                          std::function<void(const FVioScriptValue&)> on_complete) {
    const Uuid7 wid = world ? world->GetObjectId() : Uuid7::Nil();
    const Uuid7 oid = owner ? owner->ObjectId : Uuid7::Nil();
    const std::string key = tag_key.empty() ? resume_function : tag_key;
    std::lock_guard<std::mutex> lk(LatentMutex());
    for (auto& existing : actions_) {
        if (!existing.completed &&
            existing.kind == EVioLatentActionKind::RetriggerableDelay &&
            existing.world_id == wid &&
            existing.owner_actor_id == oid &&
            existing.tag_key == key) {
            existing.remaining_seconds = std::max(0.0f, seconds);
            if (!resume_function.empty()) existing.resume_function = std::move(resume_function);
            if (on_complete) existing.on_complete = std::move(on_complete);
            return existing.action_id;
        }
    }
    FVioLatentAction act;
    act.action_id = Uuid7::New();
    act.world_id = wid;
    act.owner_actor_id = oid;
    act.kind = EVioLatentActionKind::RetriggerableDelay;
    act.tag_key = key;
    act.remaining_seconds = std::max(0.0f, seconds);
    act.resume_function = std::move(resume_function);
    act.on_complete = std::move(on_complete);
    Uuid7 id = act.action_id;
    actions_.push_back(std::move(act));
    return id;
}

Uuid7 FVioLatentActionManager::ScheduleAsyncLoad(UWorld* world,
                                                 AActor* owner,
                                                 const std::string& asset_path,
                                                 bool load_class,
                                                 std::string resume_function,
                                                 std::function<void(const FVioScriptValue&)> on_complete) {
    FVioLatentAction act;
    act.action_id = Uuid7::New();
    act.world_id = world ? world->GetObjectId() : Uuid7::Nil();
    act.owner_actor_id = owner ? owner->ObjectId : Uuid7::Nil();
    act.kind = load_class ? EVioLatentActionKind::AsyncLoadClass : EVioLatentActionKind::AsyncLoadAsset;
    act.asset_path = asset_path;
    act.resume_function = std::move(resume_function);
    act.on_complete = std::move(on_complete);
    act.remaining_seconds = 0.0f;
    Uuid7 id = act.action_id;
    std::lock_guard<std::mutex> lk(LatentMutex());
    actions_.push_back(std::move(act));
    return id;
}

Uuid7 FVioLatentActionManager::ScheduleMoveComponentTo(UWorld* world,
                                                       AActor* owner,
                                                       USceneComponent* component,
                                                       const FVector& target_relative_location,
                                                       const FRotator& target_relative_rotation,
                                                       float over_time,
                                                       bool ease_in,
                                                       bool ease_out,
                                                       bool shortest_path,
                                                       std::string resume_function,
                                                       std::function<void(const FVioScriptValue&)> on_complete) {
    FVioLatentAction act;
    act.action_id = Uuid7::New();
    act.world_id = world ? world->GetObjectId() : Uuid7::Nil();
    act.owner_actor_id = owner ? owner->ObjectId : Uuid7::Nil();
    act.target_component_id = component ? component->ObjectId : Uuid7::Nil();
    act.kind = EVioLatentActionKind::MoveComponentTo;
    act.duration_seconds = std::max(0.0f, over_time);
    act.elapsed_seconds = 0.0f;
    act.start_location = component ? component->GetRelativeLocation() : FVector::ZeroVector;
    act.target_location = target_relative_location;
    act.start_rotation = component ? component->GetRelativeRotation() : FRotator::ZeroRotator;
    act.target_rotation = target_relative_rotation;
    act.ease_in = ease_in;
    act.ease_out = ease_out;
    act.shortest_path = shortest_path;
    act.resume_function = std::move(resume_function);
    act.on_complete = std::move(on_complete);
    Uuid7 id = act.action_id;
    std::lock_guard<std::mutex> lk(LatentMutex());
    actions_.push_back(std::move(act));
    return id;
}

Uuid7 FVioLatentActionManager::SchedulePlayMontageAndWait(UWorld* world,
                                                          AActor* owner,
                                                          USkeletalMeshComponent* mesh_comp,
                                                          std::string resume_function,
                                                          std::function<void(const FVioScriptValue&)> on_complete) {
    FVioLatentAction act;
    act.action_id = Uuid7::New();
    act.world_id = world ? world->GetObjectId() : Uuid7::Nil();
    act.owner_actor_id = owner ? owner->ObjectId : Uuid7::Nil();
    act.target_component_id = mesh_comp ? mesh_comp->ObjectId : Uuid7::Nil();
    act.kind = EVioLatentActionKind::PlayMontageAndWait;
    act.resume_function = std::move(resume_function);
    act.on_complete = std::move(on_complete);
    Uuid7 id = act.action_id;
    std::lock_guard<std::mutex> lk(LatentMutex());
    actions_.push_back(std::move(act));
    return id;
}

void FVioLatentActionManager::TickWorld(UWorld* world, float delta_seconds) {
    const Uuid7 wid = world ? world->GetObjectId() : Uuid7::Nil();
    std::vector<FVioLatentAction> ready;
    {
        std::lock_guard<std::mutex> lk(LatentMutex());
        for (auto& a : actions_) {
            if (a.completed) continue;
            if (wid.IsValid() && a.world_id.IsValid() && a.world_id != wid) continue;
            if (a.kind == EVioLatentActionKind::Delay || a.kind == EVioLatentActionKind::RetriggerableDelay) {
                if (delta_seconds > 0.0f) a.remaining_seconds -= delta_seconds;
                if (a.remaining_seconds <= 0.0f) {
                    a.completed = true;
                    ready.push_back(a);
                }
            } else if (a.kind == EVioLatentActionKind::MoveComponentTo) {
                if (delta_seconds > 0.0f) a.elapsed_seconds += delta_seconds;
                float raw_t = (a.duration_seconds <= 1e-5f)
                    ? 1.0f
                    : std::clamp(a.elapsed_seconds / a.duration_seconds, 0.0f, 1.0f);
                float alpha = raw_t;
                if (a.ease_in && a.ease_out) {
                    alpha = raw_t * raw_t * (3.0f - 2.0f * raw_t);
                } else if (a.ease_in) {
                    alpha = raw_t * raw_t;
                } else if (a.ease_out) {
                    alpha = 1.0f - (1.0f - raw_t) * (1.0f - raw_t);
                }
                if (auto* comp = Cast<USceneComponent>(ObjectRegistry::Get().FindObjectById(a.target_component_id))) {
                    FVector loc = a.start_location + (a.target_location - a.start_location) * static_cast<double>(alpha);
                    FQuat q0 = a.start_rotation.Quaternion();
                    FQuat q1 = a.target_rotation.Quaternion();
                    if (a.shortest_path && (q0.X * q1.X + q0.Y * q1.Y + q0.Z * q1.Z + q0.W * q1.W) < 0.0) {
                        q1 = FQuat(-q1.X, -q1.Y, -q1.Z, -q1.W);
                    }
                    FQuat qr = FQuat::Slerp(q0, q1, static_cast<double>(alpha));
                    comp->SetRelativeLocation(loc);
                    comp->SetRelativeRotation(qr.Rotator());
                }
                if (raw_t >= 1.0f) {
                    a.completed = true;
                    ready.push_back(a);
                }
            } else if (a.kind == EVioLatentActionKind::PlayMontageAndWait) {
                auto* skc = Cast<USkeletalMeshComponent>(ObjectRegistry::Get().FindObjectById(a.target_component_id));
                bool still_playing = false;
                if (skc && skc->AnimScriptInstance) {
                    still_playing = (skc->AnimScriptInstance->ActiveMontageAsset != nullptr ||
                                     skc->AnimScriptInstance->ActiveMontage != nullptr);
                }
                if (!still_playing) {
                    a.completed = true;
                    ready.push_back(a);
                }
            } else {
                // AsyncLoadAsset / AsyncLoadClass: resolve cleanly on world tick and deliver to callback
                a.completed = true;
                ready.push_back(a);
            }
        }
        actions_.erase(
            std::remove_if(actions_.begin(), actions_.end(), [](const FVioLatentAction& a) { return a.completed; }),
            actions_.end());
    }

    for (auto& a : ready) {
        FVioScriptValue payload = FVioScriptValue::Void();
        if (a.kind == EVioLatentActionKind::AsyncLoadAsset || a.kind == EVioLatentActionKind::AsyncLoadClass) {
            UObject* loaded = ResolveAssetOrClassBlocking(a.asset_path, a.kind == EVioLatentActionKind::AsyncLoadClass);
            payload = FVioScriptValue::MakeObject(loaded);
        }
        if (!a.resume_function.empty() && a.owner_actor_id.IsValid()) {
            UVioBlueprintRuntimeComponent* rt = nullptr;
            auto it = ActiveRuntimesByActorId().find(a.owner_actor_id);
            if (it != ActiveRuntimesByActorId().end() && it->second) {
                rt = it->second;
            } else if (auto* owner_actor = Cast<AActor>(ObjectRegistry::Get().FindObjectById(a.owner_actor_id))) {
                rt = owner_actor->FindComponentByClass<UVioBlueprintRuntimeComponent>();
                if (rt) ActiveRuntimesByActorId()[a.owner_actor_id] = rt;
            }
            if (rt) {
                std::vector<FVioScriptValue> call_args;
                if (!payload.IsVoid()) call_args.push_back(payload);
                rt->CallFunction(a.resume_function, nullptr, call_args);
            }
        }
        if (a.on_complete) a.on_complete(payload);
    }
}

size_t FVioLatentActionManager::GetActiveCount(UWorld* world) const {
    const Uuid7 wid = world ? world->GetObjectId() : Uuid7::Nil();
    std::lock_guard<std::mutex> lk(LatentMutex());
    size_t n = 0;
    for (const auto& a : actions_) {
        if (a.completed) continue;
        if (wid.IsValid() && a.world_id.IsValid() && a.world_id != wid) continue;
        ++n;
    }
    return n;
}

void FVioLatentActionManager::ClearWorld(UWorld* world) {
    const Uuid7 wid = world ? world->GetObjectId() : Uuid7::Nil();
    std::lock_guard<std::mutex> lk(LatentMutex());
    actions_.erase(
        std::remove_if(actions_.begin(), actions_.end(), [&](const FVioLatentAction& a) {
            return !wid.IsValid() || a.world_id == wid;
        }),
        actions_.end());
}

void FVioLatentActionManager::ClearAll() {
    std::lock_guard<std::mutex> lk(LatentMutex());
    actions_.clear();
}

// ============================================================================
// FVioRenderTargetRegistry (CPU-backed UCanvasRenderTarget2D masks)
// ============================================================================
FVioRenderTargetRegistry& FVioRenderTargetRegistry::Get() {
    static FVioRenderTargetRegistry Inst;
    return Inst;
}

Uuid7 FVioRenderTargetRegistry::Create(int width, int height) {
    FVioRenderTarget2D rt;
    rt.rt_id = Uuid7::New();
    rt.width = std::clamp(width, 4, 1024);
    rt.height = std::clamp(height, 4, 1024);
    rt.rgba.assign(static_cast<size_t>(rt.width) * static_cast<size_t>(rt.height) * 4u, 0.0f);
    Uuid7 id = rt.rt_id;
    std::lock_guard<std::mutex> lk(RenderTargetMutex());
    targets_.emplace(id, std::move(rt));
    return id;
}

bool FVioRenderTargetRegistry::Clear(const Uuid7& rt_id, float r, float g, float b, float a) {
    std::lock_guard<std::mutex> lk(RenderTargetMutex());
    auto it = targets_.find(rt_id);
    if (it == targets_.end()) return false;
    auto& buf = it->second.rgba;
    for (size_t i = 0; i + 3 < buf.size(); i += 4) {
        buf[i + 0] = r; buf[i + 1] = g; buf[i + 2] = b; buf[i + 3] = a;
    }
    return true;
}

bool FVioRenderTargetRegistry::DrawCircle(const Uuid7& rt_id, float u_center, float v_center, float radius_uv,
                                          float r, float g, float b, float a, float softness) {
    std::lock_guard<std::mutex> lk(RenderTargetMutex());
    auto it = targets_.find(rt_id);
    if (it == targets_.end()) return false;
    auto& rt = it->second;
    const float rad = std::max(1e-4f, radius_uv);
    const float soft = std::clamp(softness, 0.001f, 1.0f);
    for (int y = 0; y < rt.height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(rt.height);
        for (int x = 0; x < rt.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(rt.width);
            const float dx = u - u_center;
            const float dy = v - v_center;
            const float dist = std::sqrt(dx * dx + dy * dy);
            if (dist > rad) continue;
            const float edge = std::clamp((rad - dist) / (rad * soft), 0.0f, 1.0f);
            const float w = edge * edge * (3.0f - 2.0f * edge);
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(rt.width) + static_cast<size_t>(x)) * 4u;
            rt.rgba[idx + 0] = rt.rgba[idx + 0] * (1.0f - w) + r * w;
            rt.rgba[idx + 1] = rt.rgba[idx + 1] * (1.0f - w) + g * w;
            rt.rgba[idx + 2] = rt.rgba[idx + 2] * (1.0f - w) + b * w;
            rt.rgba[idx + 3] = std::max(rt.rgba[idx + 3], a * w);
        }
    }
    return true;
}

FLinearColor FVioRenderTargetRegistry::Sample(const Uuid7& rt_id, float u, float v) const {
    std::lock_guard<std::mutex> lk(RenderTargetMutex());
    auto it = targets_.find(rt_id);
    if (it == targets_.end()) return FLinearColor(0, 0, 0, 0);
    const auto& rt = it->second;
    const int x = std::clamp(static_cast<int>(std::floor(std::clamp(u, 0.0f, 0.9999f) * rt.width)), 0, rt.width - 1);
    const int y = std::clamp(static_cast<int>(std::floor(std::clamp(v, 0.0f, 0.9999f) * rt.height)), 0, rt.height - 1);
    const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(rt.width) + static_cast<size_t>(x)) * 4u;
    return FLinearColor(rt.rgba[idx + 0], rt.rgba[idx + 1], rt.rgba[idx + 2], rt.rgba[idx + 3]);
}

const FVioRenderTarget2D* FVioRenderTargetRegistry::Find(const Uuid7& rt_id) const {
    std::lock_guard<std::mutex> lk(RenderTargetMutex());
    auto it = targets_.find(rt_id);
    return it != targets_.end() ? &it->second : nullptr;
}

void FVioRenderTargetRegistry::ClearAll() {
    std::lock_guard<std::mutex> lk(RenderTargetMutex());
    targets_.clear();
}

// ============================================================================
// FVioTimelineInstance
// ============================================================================
float FVioTimelineInstance::Evaluate(float t) const {
    if (keys.empty()) return 0.0f;
    if (keys.size() == 1u || t <= keys.front().time) return keys.front().value;
    if (t >= keys.back().time) return keys.back().value;
    for (size_t i = 0; i + 1 < keys.size(); ++i) {
        if (t >= keys[i].time && t <= keys[i + 1].time) {
            float span = std::max(keys[i + 1].time - keys[i].time, 1e-6f);
            float alpha = std::clamp((t - keys[i].time) / span, 0.0f, 1.0f);
            return keys[i].value + (keys[i + 1].value - keys[i].value) * alpha;
        }
    }
    return keys.back().value;
}

FVector FVioTimelineInstance::EvaluateVector(float t) const {
    if (vector_keys.empty()) return FVector::ZeroVector;
    if (vector_keys.size() == 1u || t <= vector_keys.front().time) return vector_keys.front().value;
    if (t >= vector_keys.back().time) return vector_keys.back().value;
    for (size_t i = 0; i + 1 < vector_keys.size(); ++i) {
        if (t >= vector_keys[i].time && t <= vector_keys[i + 1].time) {
            float span = std::max(vector_keys[i + 1].time - vector_keys[i].time, 1e-6f);
            double alpha = std::clamp((t - vector_keys[i].time) / span, 0.0f, 1.0f);
            return vector_keys[i].value + (vector_keys[i + 1].value - vector_keys[i].value) * alpha;
        }
    }
    return vector_keys.back().value;
}

FLinearColor FVioTimelineInstance::EvaluateColor(float t) const {
    if (color_keys.empty()) return FLinearColor::White;
    if (color_keys.size() == 1u || t <= color_keys.front().time) return color_keys.front().value;
    if (t >= color_keys.back().time) return color_keys.back().value;
    for (size_t i = 0; i + 1 < color_keys.size(); ++i) {
        if (t >= color_keys[i].time && t <= color_keys[i + 1].time) {
            float span = std::max(color_keys[i + 1].time - color_keys[i].time, 1e-6f);
            float a = std::clamp((t - color_keys[i].time) / span, 0.0f, 1.0f);
            const auto& c0 = color_keys[i].value;
            const auto& c1 = color_keys[i + 1].value;
            return FLinearColor(c0.R + (c1.R - c0.R) * a, c0.G + (c1.G - c0.G) * a,
                                c0.B + (c1.B - c0.B) * a, c0.A + (c1.A - c0.A) * a);
        }
    }
    return color_keys.back().value;
}

bool FVioTimelineInstance::Tick(float delta_seconds) {
    if (!playing || delta_seconds <= 0.0f) return false;
    current_time += delta_seconds * play_rate;
    const float len = std::max(length, 1e-4f);
    bool finished_now = false;
    if (current_time >= len) {
        if (looping) {
            current_time = std::fmod(current_time, len);
        } else {
            current_time = len;
            playing = false;
            finished_now = true;
        }
    } else if (current_time < 0.0f) {
        if (looping) {
            current_time = len + std::fmod(current_time, len);
        } else {
            current_time = 0.0f;
            playing = false;
            finished_now = true;
        }
    }
    if (on_update) on_update(Evaluate(current_time));
    if (on_update_vector) on_update_vector(EvaluateVector(current_time));
    if (on_update_color) on_update_color(EvaluateColor(current_time));
    if (finished_now && on_finished) on_finished();
    return true;
}

// ============================================================================
// FVioBlueprintInterfaceRegistry
// ============================================================================
FVioBlueprintInterfaceRegistry& FVioBlueprintInterfaceRegistry::Get() {
    static FVioBlueprintInterfaceRegistry Inst;
    return Inst;
}

void FVioBlueprintInterfaceRegistry::RegisterImplementation(const Uuid7& actor_id,
                                                            const std::string& interface_name,
                                                            const std::string& message_name,
                                                            HandlerFn handler) {
    if (!actor_id.IsValid() || interface_name.empty() || message_name.empty()) return;
    std::lock_guard<std::mutex> lk(InterfaceMutex());
    table_[actor_id][interface_name][message_name] = std::move(handler);
}

bool FVioBlueprintInterfaceRegistry::ImplementsInterface(const Uuid7& actor_id,
                                                         const std::string& interface_name) const {
    std::lock_guard<std::mutex> lk(InterfaceMutex());
    auto ait = table_.find(actor_id);
    if (ait == table_.end()) return false;
    return ait->second.find(interface_name) != ait->second.end();
}

bool FVioBlueprintInterfaceRegistry::CallInterfaceMessage(const Uuid7& actor_id,
                                                          const std::string& interface_name,
                                                          const std::string& message_name,
                                                          const std::vector<FVioScriptValue>& args,
                                                          FVioScriptValue* out_return) const {
    HandlerFn fn;
    {
        std::lock_guard<std::mutex> lk(InterfaceMutex());
        auto ait = table_.find(actor_id);
        if (ait == table_.end()) return false;
        auto iit = ait->second.find(interface_name);
        if (iit == ait->second.end()) return false;
        auto mit = iit->second.find(message_name);
        if (mit == iit->second.end() || !mit->second) return false;
        fn = mit->second;
    }
    FVioScriptValue rv = fn(args);
    if (out_return) *out_return = std::move(rv);
    return true;
}

void FVioBlueprintInterfaceRegistry::UnregisterActor(const Uuid7& actor_id) {
    std::lock_guard<std::mutex> lk(InterfaceMutex());
    table_.erase(actor_id);
}

void FVioBlueprintInterfaceRegistry::Clear() {
    std::lock_guard<std::mutex> lk(InterfaceMutex());
    table_.clear();
}

// ============================================================================
// Standard K2 Native Function Library (185+ Math / System / Actor / World / Physics /
// String / Array / Map / Struct / GameplayStatics / Audio / VFX / GAS / UI / AI / Interface / Dispatcher)
// ============================================================================
void RegisterStandardK2Natives(VioScriptVM& vm, UWorld* default_world) {
    auto resolveWorld = [default_world](UObject* ctx) -> UWorld* {
        if (auto* a = Cast<AActor>(ctx)) {
            if (a->GetWorld()) return a->GetWorld();
        }
        if (auto* uw = Cast<UUserWidget>(ctx)) {
            if (uw->OwningPlayer && uw->OwningPlayer->GetWorld()) return uw->OwningPlayer->GetWorld();
        }
        if (ctx && ctx->GetWorld()) return ctx->GetWorld();
        return default_world;
    };

    auto resolveRuntimeForActor = [](AActor* a) -> UVioBlueprintRuntimeComponent* {
        if (!a) return nullptr;
        auto it = ActiveRuntimesByActorId().find(a->ObjectId);
        if (it != ActiveRuntimesByActorId().end() && it->second) return it->second;
        if (auto* comp = a->FindComponentByClass<UVioBlueprintRuntimeComponent>()) {
            ActiveRuntimesByActorId()[a->ObjectId] = comp;
            return comp;
        }
        return nullptr;
    };

    // Wire VioScriptVM EX_BroadcastDispatcher directly into live UVioBlueprintRuntimeComponent dispatchers
    vm.SetDispatcherHandler([resolveRuntimeForActor](UObject* ctx,
                                                     const std::string& disp_name,
                                                     const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx)) {
            if (auto* rt = resolveRuntimeForActor(a)) {
                auto dit = rt->Dispatchers.find(disp_name);
                if (dit != rt->Dispatchers.end()) {
                    dit->second.Broadcast(args);
                }
            }
        }
    });

    // Wire VioScriptVM dynamic Blueprint property fallback (ScriptVariables / Actor components / UserWidget children)
    vm.SetDynamicPropertyHandlers(
        [resolveRuntimeForActor](UObject* ctx, const std::string& prop_name, FVioScriptValue& out_val) -> bool {
            if (!ctx || prop_name.empty()) return false;
            if (auto* a = Cast<AActor>(ctx)) {
                if (auto* rt = resolveRuntimeForActor(a)) {
                    auto vit = rt->ScriptVariables.find(prop_name);
                    if (vit != rt->ScriptVariables.end()) {
                        out_val = vit->second;
                        return true;
                    }
                }
                for (UActorComponent* comp : a->OwnedComponents) {
                    if (comp && comp->GetName().Std() == prop_name) {
                        out_val = FVioScriptValue::MakeObject(comp);
                        return true;
                    }
                }
            }
            if (auto* uw = Cast<UUserWidget>(ctx)) {
                if (uw->FindWidgetByName(prop_name) != nullptr) {
                    out_val = FVioScriptValue::MakeObject(uw);
                    return true;
                }
            }
            return false;
        },
        [resolveRuntimeForActor](UObject* ctx, const std::string& prop_name, const FVioScriptValue& val) {
            if (auto* a = Cast<AActor>(ctx)) {
                if (auto* rt = resolveRuntimeForActor(a)) {
                    rt->ScriptVariables[prop_name] = val;
                }
                if (IsCropoutResourcePropName(prop_name) &&
                    (MatchesActorClassSpec(a, "BP_GM") || MatchesActorClassSpec(a, "GameMode"))) {
                    TickUIWidgets(0.0f);
                }
            }
        });

    // Wire BlueprintFunctionLibrary calls (e.g. /Game/.../BPF_Cropout.Default__BPF_Cropout_C::Get Cropout GI)
    vm.SetLibraryFunctionHandler([](UObject* ctx,
                                    const std::string& lib_class_path,
                                    const std::string& fn_name,
                                    const std::vector<FVioScriptValue>& args,
                                    FVioScriptValue* out_ret) -> bool {
        if (lib_class_path.empty() || lib_class_path.rfind("/Script/", 0) == 0) return false;
        std::string pkg = lib_class_path;
        size_t dot = pkg.find('.');
        if (dot != std::string::npos) pkg.resize(dot);
        std::string disk = ResolveContentPackagePathToDisk(pkg, ".uasset");
        if (disk.empty()) return false;
        auto bp = LoadBlueprintAssetRuntime(disk);
        if (!bp) return false;
        auto fit = bp->functions.find(fn_name);
        if (fit == bp->functions.end()) return false;
        return fit->second.ExecuteOnVM(ctx, out_ret, args);
    });

    // Wire ExecuteUbergraph_* calls directly into UVioBlueprintRuntimeComponent entry-point dispatch
    vm.SetUbergraphHandler([resolveRuntimeForActor](UObject* ctx,
                                                    const std::string& fn_name,
                                                    const std::vector<FVioScriptValue>& args,
                                                    FVioScriptValue* out_ret) -> bool {
        if (!ctx) return false;
        const bool is_uber = (fn_name.rfind("ExecuteUbergraph", 0) == 0);
        uint32_t entry_off = (is_uber && !args.empty()) ? static_cast<uint32_t>(std::max<int64_t>(0, args[0].AsInt())) : 0u;
        if (auto* a = Cast<AActor>(ctx)) {
            if (auto* rt = resolveRuntimeForActor(a)) {
                if (is_uber) return rt->CallUbergraphEntryPoint(entry_off, fn_name, out_ret, args);
                if (rt->BlueprintAsset && rt->BlueprintAsset->functions.count(fn_name)) {
                    return rt->CallFunction(fn_name, out_ret, args);
                }
            }
        }
        if (auto* uw = Cast<UUserWidget>(ctx)) {
            if (uw->BlueprintAsset) {
                auto fit = uw->BlueprintAsset->functions.find(fn_name);
                if (fit != uw->BlueprintAsset->functions.end()) {
                    return is_uber
                        ? fit->second.ExecuteOnVMAtOffset(uw, entry_off, out_ret, args)
                        : fit->second.ExecuteOnVM(uw, out_ret, args);
                }
            }
        }
        if (auto bp_obj = FindBlueprintAssetForObject(ctx->ObjectId)) {
            auto fit = bp_obj->functions.find(fn_name);
            if (fit != bp_obj->functions.end()) {
                return is_uber
                    ? fit->second.ExecuteOnVMAtOffset(ctx, entry_off, out_ret, args)
                    : fit->second.ExecuteOnVM(ctx, out_ret, args);
            }
        }
        return false;
    });

    // Standard UE5 K2 Blueprint operators & runtime helpers used by cooked/uncooked UE5 Blueprints
    vm.RegisterNativeFunction("DoesSaveGameExist", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetPlatformName", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeString(TEXT("Mac"));
    });
    vm.RegisterNativeFunction("EqualEqual_StrStr", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(a[0].AsString() == a[1].AsString());
    });
    vm.RegisterNativeFunction("BooleanOR", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeBool((a.size() >= 1u && a[0].AsBool()) || (a.size() >= 2u && a[1].AsBool()));
    });
    vm.RegisterNativeFunction("BooleanAND", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeBool(a.size() >= 2u && a[0].AsBool() && a[1].AsBool());
    });
    vm.RegisterNativeFunction("Not_PreBool", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeBool(a.empty() ? true : !a[0].AsBool());
    });
    vm.RegisterNativeFunction("Add_IntInt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt((a.size() >= 1u ? a[0].AsInt() : 0) + (a.size() >= 2u ? a[1].AsInt() : 0));
    });
    vm.RegisterNativeFunction("Subtract_IntInt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt((a.size() >= 1u ? a[0].AsInt() : 0) - (a.size() >= 2u ? a[1].AsInt() : 0));
    });
    vm.RegisterNativeFunction("LessEqual_IntInt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeBool(a.size() >= 2u && a[0].AsInt() <= a[1].AsInt());
    });
    vm.RegisterNativeFunction("Greater_IntInt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeBool(a.size() >= 2u && a[0].AsInt() > a[1].AsInt());
    });
    vm.RegisterNativeFunction("Add_DoubleDouble", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble((a.size() >= 1u ? a[0].AsDouble() : 0.0) + (a.size() >= 2u ? a[1].AsDouble() : 0.0));
    });
    vm.RegisterNativeFunction("Multiply_DoubleDouble", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble((a.size() >= 1u ? a[0].AsDouble() : 0.0) * (a.size() >= 2u ? a[1].AsDouble() : 0.0));
    });
    vm.RegisterNativeFunction("SelectInt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeInt(0);
        return FVioScriptValue::MakeInt(a[2].AsBool() ? a[0].AsInt() : a[1].AsInt());
    });
    vm.RegisterNativeFunction("MakeVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeVector(FVector(
            a.size() >= 1u ? a[0].AsDouble() : 0.0,
            a.size() >= 2u ? a[1].AsDouble() : 0.0,
            a.size() >= 3u ? a[2].AsDouble() : 0.0));
    });
    vm.RegisterNativeFunction("RandomIntegerInRangeFromStream", [](UObject*, const std::vector<FVioScriptValue>& a) {
        int64_t lo = a.size() >= 2u ? a[1].AsInt() : 0;
        int64_t hi = a.size() >= 3u ? a[2].AsInt() : 10;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_int_distribution<int64_t> dist(lo, hi);
        return FVioScriptValue::MakeInt(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("IsValid", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeBool(!a.empty() && a[0].IsObject() && a[0].AsObject() != nullptr);
    });
    vm.RegisterNativeFunction("ShowExternalLoginUI", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeObject(ctx);
    });
    vm.RegisterNativeFunction("Activate", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) {
            if (auto* rt = resolveRuntimeForActor(a); rt && rt->BlueprintAsset) {
                for (const auto& [fn, prog] : rt->BlueprintAsset->functions) {
                    if (fn.rfind("OnSuccess_", 0) == 0 || fn.rfind("OnLoaded_", 0) == 0) {
                        rt->CallFunction(fn);
                    }
                }
            }
        } else if (auto* uw = Cast<UUserWidget>(ctx); uw && uw->BlueprintAsset) {
            for (const auto& [fn, prog] : uw->BlueprintAsset->functions) {
                if (fn.rfind("OnSuccess_", 0) == 0 || fn.rfind("OnLoaded_", 0) == 0) {
                    auto& vm = VioScriptVM::Get();
                    vm.SetTolerantUnknownCalls(true);
                    prog.ExecuteOnVM(uw);
                    vm.SetTolerantUnknownCalls(false);
                }
            }
        }
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("SetGlobalBusMixValue", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("TransitionOut", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("GetDisplayName", [](UObject* ctx, const std::vector<FVioScriptValue>& a) {
        UObject* o = (!a.empty() && a[0].IsObject()) ? a[0].AsObject() : ctx;
        return FVioScriptValue::MakeString(o ? o->GetName() : FString(TEXT("Object")));
    });

    // ========================================================================
    // 1. UKismetMathLibrary (66 functions)
    // ========================================================================
    vm.RegisterNativeFunction("K2_Abs", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::fabs(a[0].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Min", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsDouble());
        return FVioScriptValue::MakeDouble(std::min(a[0].AsDouble(), a[1].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Max", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsDouble());
        return FVioScriptValue::MakeDouble(std::max(a[0].AsDouble(), a[1].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Clamp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsDouble());
        double lo = a[1].AsDouble(), hi = a[2].AsDouble();
        if (lo > hi) std::swap(lo, hi);
        return FVioScriptValue::MakeDouble(std::clamp(a[0].AsDouble(), lo, hi));
    });
    vm.RegisterNativeFunction("K2_Lerp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(0.0);
        double x = a[0].AsDouble(), y = a[1].AsDouble(), t = a[2].AsDouble();
        return FVioScriptValue::MakeDouble(x + (y - x) * t);
    });
    vm.RegisterNativeFunction("K2_InverseLerp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(0.0);
        double lo = a[0].AsDouble(), hi = a[1].AsDouble(), v = a[2].AsDouble();
        double span = hi - lo;
        return FVioScriptValue::MakeDouble(std::fabs(span) > 1e-12 ? (v - lo) / span : 0.0);
    });
    vm.RegisterNativeFunction("K2_MapRangeUnclamped", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 5u) return FVioScriptValue::MakeDouble(0.0);
        double val = a[0].AsDouble(), inA = a[1].AsDouble(), inB = a[2].AsDouble();
        double outA = a[3].AsDouble(), outB = a[4].AsDouble();
        double span = inB - inA;
        double t = std::fabs(span) > 1e-12 ? (val - inA) / span : 0.0;
        return FVioScriptValue::MakeDouble(outA + (outB - outA) * t);
    });
    vm.RegisterNativeFunction("K2_MapRangeClamped", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 5u) return FVioScriptValue::MakeDouble(0.0);
        double val = a[0].AsDouble(), inA = a[1].AsDouble(), inB = a[2].AsDouble();
        double outA = a[3].AsDouble(), outB = a[4].AsDouble();
        double span = inB - inA;
        double t = std::fabs(span) > 1e-12 ? std::clamp((val - inA) / span, 0.0, 1.0) : 0.0;
        return FVioScriptValue::MakeDouble(outA + (outB - outA) * t);
    });
    vm.RegisterNativeFunction("K2_Sin", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::sin(a[0].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Cos", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 1.0 : std::cos(a[0].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Tan", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::tan(a[0].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Asin", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::asin(std::clamp(a[0].AsDouble(), -1.0, 1.0)));
    });
    vm.RegisterNativeFunction("K2_Acos", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::acos(std::clamp(a[0].AsDouble(), -1.0, 1.0)));
    });
    vm.RegisterNativeFunction("K2_Atan", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::atan(a[0].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Atan2", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble(std::atan2(a[0].AsDouble(), a[1].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_DegToRad", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsDouble() * kDegToRad);
    });
    vm.RegisterNativeFunction("K2_RadToDeg", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsDouble() * kRadToDeg);
    });
    vm.RegisterNativeFunction("K2_Sqrt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : std::sqrt(std::max(0.0, a[0].AsDouble())));
    });
    vm.RegisterNativeFunction("K2_Pow", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble(std::pow(a[0].AsDouble(), a[1].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Exp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 1.0 : std::exp(a[0].AsDouble()));
    });
    vm.RegisterNativeFunction("K2_Log", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 1.0 : std::max(1e-30, a[0].AsDouble());
        return FVioScriptValue::MakeDouble(std::log(v));
    });
    vm.RegisterNativeFunction("K2_Log10", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 1.0 : std::max(1e-30, a[0].AsDouble());
        return FVioScriptValue::MakeDouble(std::log10(v));
    });
    vm.RegisterNativeFunction("K2_Floor", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt(a.empty() ? 0 : static_cast<int64_t>(std::floor(a[0].AsDouble())));
    });
    vm.RegisterNativeFunction("K2_Ceil", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt(a.empty() ? 0 : static_cast<int64_t>(std::ceil(a[0].AsDouble())));
    });
    vm.RegisterNativeFunction("K2_Round", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt(a.empty() ? 0 : static_cast<int64_t>(std::llround(a[0].AsDouble())));
    });
    vm.RegisterNativeFunction("K2_Trunc", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt(a.empty() ? 0 : static_cast<int64_t>(std::trunc(a[0].AsDouble())));
    });
    vm.RegisterNativeFunction("K2_Frac", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.empty()) return FVioScriptValue::MakeDouble(0.0);
        double v = a[0].AsDouble();
        return FVioScriptValue::MakeDouble(v - std::floor(v));
    });
    vm.RegisterNativeFunction("K2_FMod", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(0.0);
        double d = a[1].AsDouble();
        return FVioScriptValue::MakeDouble(std::fabs(d) > 1e-12 ? std::fmod(a[0].AsDouble(), d) : 0.0);
    });
    vm.RegisterNativeFunction("K2_Sign", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 0.0 : a[0].AsDouble();
        return FVioScriptValue::MakeDouble(v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0));
    });
    vm.RegisterNativeFunction("K2_NearlyEqual", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeBool(false);
        double tol = a.size() >= 3u ? std::fabs(a[2].AsDouble()) : 1e-4;
        return FVioScriptValue::MakeBool(std::fabs(a[0].AsDouble() - a[1].AsDouble()) <= tol);
    });
    vm.RegisterNativeFunction("K2_RandomFloat", [](UObject*, const std::vector<FVioScriptValue>&) {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return FVioScriptValue::MakeDouble(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("K2_RandomFloatInRange", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double lo = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double hi = a.size() >= 2u ? a[1].AsDouble() : 1.0;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_real_distribution<double> dist(lo, hi);
        return FVioScriptValue::MakeDouble(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("K2_RandomIntInRange", [](UObject*, const std::vector<FVioScriptValue>& a) {
        int64_t lo = a.size() >= 1u ? a[0].AsInt() : 0;
        int64_t hi = a.size() >= 2u ? a[1].AsInt() : 100;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_int_distribution<int64_t> dist(lo, hi);
        return FVioScriptValue::MakeInt(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("K2_RandomBool", [](UObject*, const std::vector<FVioScriptValue>&) {
        std::uniform_int_distribution<int> dist(0, 1);
        return FVioScriptValue::MakeBool(dist(ScriptRng()) != 0);
    });
    vm.RegisterNativeFunction("K2_RandomBoolWithWeight", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double w = a.empty() ? 0.5 : std::clamp(a[0].AsDouble(), 0.0, 1.0);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return FVioScriptValue::MakeBool(dist(ScriptRng()) < w);
    });
    vm.RegisterNativeFunction("K2_RandomUnitVector", [](UObject*, const std::vector<FVioScriptValue>&) {
        std::uniform_real_distribution<double> dz(-1.0, 1.0);
        std::uniform_real_distribution<double> da(0.0, 2.0 * kPi);
        double z = dz(ScriptRng());
        double ang = da(ScriptRng());
        double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        return FVioScriptValue::MakeVector(FVector(r * std::cos(ang), r * std::sin(ang), z));
    });
    vm.RegisterNativeFunction("K2_VectorMake", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double x = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double y = a.size() >= 2u ? a[1].AsDouble() : 0.0;
        double z = a.size() >= 3u ? a[2].AsDouble() : 0.0;
        return FVioScriptValue::MakeVector(FVector(x, y, z));
    });
    vm.RegisterNativeFunction("K2_VectorBreak", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector v = a.empty() ? FVector::ZeroVector : a[0].AsVector();
        return FVioScriptValue::MakeArray({
            FVioScriptValue::MakeDouble(v.X),
            FVioScriptValue::MakeDouble(v.Y),
            FVioScriptValue::MakeDouble(v.Z)
        });
    });
    vm.RegisterNativeFunction("K2_VectorAdd", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(a.empty() ? FVector::ZeroVector : a[0].AsVector());
        return FVioScriptValue::MakeVector(a[0].AsVector() + a[1].AsVector());
    });
    vm.RegisterNativeFunction("K2_VectorSub", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(a.empty() ? FVector::ZeroVector : a[0].AsVector());
        return FVioScriptValue::MakeVector(a[0].AsVector() - a[1].AsVector());
    });
    vm.RegisterNativeFunction("K2_VectorScale", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        return FVioScriptValue::MakeVector(a[0].AsVector() * a[1].AsDouble());
    });
    vm.RegisterNativeFunction("K2_VectorLength", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsVector().Size());
    });
    vm.RegisterNativeFunction("K2_VectorLengthSquared", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsVector().SizeSquared());
    });
    vm.RegisterNativeFunction("K2_VectorNormalize", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeVector(a.empty() ? FVector::ZeroVector : a[0].AsVector().GetSafeNormal());
    });
    vm.RegisterNativeFunction("K2_VectorDot", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble(FVector::DotProduct(a[0].AsVector(), a[1].AsVector()));
    });
    vm.RegisterNativeFunction("K2_VectorCross", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        return FVioScriptValue::MakeVector(FVector::CrossProduct(a[0].AsVector(), a[1].AsVector()));
    });
    vm.RegisterNativeFunction("K2_VectorDistance", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble((a[1].AsVector() - a[0].AsVector()).Size());
    });
    vm.RegisterNativeFunction("K2_VectorDistance2D", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble((a[1].AsVector() - a[0].AsVector()).Size2D());
    });
    vm.RegisterNativeFunction("K2_VectorLerp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector v0 = a[0].AsVector(), v1 = a[1].AsVector();
        double t = a[2].AsDouble();
        return FVioScriptValue::MakeVector(v0 + (v1 - v0) * t);
    });
    vm.RegisterNativeFunction("K2_VInterpTo", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 4u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector cur = a[0].AsVector(), tgt = a[1].AsVector();
        double dt = a[2].AsDouble(), spd = a[3].AsDouble();
        double alpha = std::clamp(dt * spd, 0.0, 1.0);
        return FVioScriptValue::MakeVector(cur + (tgt - cur) * alpha);
    });
    vm.RegisterNativeFunction("K2_FInterpTo", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 4u) return FVioScriptValue::MakeDouble(0.0);
        double cur = a[0].AsDouble(), tgt = a[1].AsDouble(), dt = a[2].AsDouble(), spd = a[3].AsDouble();
        double alpha = std::clamp(dt * spd, 0.0, 1.0);
        return FVioScriptValue::MakeDouble(cur + (tgt - cur) * alpha);
    });
    vm.RegisterNativeFunction("K2_RInterpTo", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 4u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector cur = a[0].AsVector(), tgt = a[1].AsVector();
        double dt = a[2].AsDouble(), spd = a[3].AsDouble();
        double alpha = std::clamp(dt * spd, 0.0, 1.0);
        FVector delta(NormalizeAngleDeg(tgt.X - cur.X),
                      NormalizeAngleDeg(tgt.Y - cur.Y),
                      NormalizeAngleDeg(tgt.Z - cur.Z));
        return FVioScriptValue::MakeVector(cur + delta * alpha);
    });
    vm.RegisterNativeFunction("K2_RotatorMake", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double pitch = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double yaw   = a.size() >= 2u ? a[1].AsDouble() : 0.0;
        double roll  = a.size() >= 3u ? a[2].AsDouble() : 0.0;
        return FVioScriptValue::MakeVector(FVector(pitch, yaw, roll));
    });
    vm.RegisterNativeFunction("K2_RotatorFromAxisAndAngle", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector axis = a[0].AsVector().GetSafeNormal();
        double angle_rad = a[1].AsDouble() * kDegToRad;
        FRotator r = FQuat(axis, angle_rad).Rotator();
        return FVioScriptValue::MakeVector(FVector(r.Pitch, r.Yaw, r.Roll));
    });
    vm.RegisterNativeFunction("K2_FindLookAtRotation", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector dir = (a[1].AsVector() - a[0].AsVector()).GetSafeNormal();
        double yaw = std::atan2(dir.Y, dir.X) * kRadToDeg;
        double pitch = std::atan2(dir.Z, std::sqrt(dir.X * dir.X + dir.Y * dir.Y)) * kRadToDeg;
        return FVioScriptValue::MakeVector(FVector(pitch, yaw, 0.0));
    });
    vm.RegisterNativeFunction("K2_DeltaRotator", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 2u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector r1 = a[0].AsVector(), r2 = a[1].AsVector();
        return FVioScriptValue::MakeVector(FVector(
            NormalizeAngleDeg(r1.X - r2.X),
            NormalizeAngleDeg(r1.Y - r2.Y),
            NormalizeAngleDeg(r1.Z - r2.Z)));
    });
    vm.RegisterNativeFunction("K2_QuatSlerp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FVector r1 = a[0].AsVector(), r2 = a[1].AsVector();
        double alpha = std::clamp(a[2].AsDouble(), 0.0, 1.0);
        FQuat q1 = FRotator(r1.X, r1.Y, r1.Z).Quaternion();
        FQuat q2 = FRotator(r2.X, r2.Y, r2.Z).Quaternion();
        FRotator res = FQuat::Slerp(q1, q2, alpha).Rotator();
        return FVioScriptValue::MakeVector(FVector(res.Pitch, res.Yaw, res.Roll));
    });
    vm.RegisterNativeFunction("K2_Ease", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(0.0);
        double v0 = a[0].AsDouble(), v1 = a[1].AsDouble();
        double t = std::clamp(a[2].AsDouble(), 0.0, 1.0);
        double exp_val = a.size() >= 4u ? std::max(0.01, a[3].AsDouble()) : 2.0;
        double eased = (t < 0.5)
            ? 0.5 * std::pow(2.0 * t, exp_val)
            : 1.0 - 0.5 * std::pow(2.0 * (1.0 - t), exp_val);
        return FVioScriptValue::MakeDouble(v0 + (v1 - v0) * eased);
    });
    vm.RegisterNativeFunction("K2_SelectFloat", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble(a[2].AsBool() ? a[0].AsDouble() : a[1].AsDouble());
    });
    vm.RegisterNativeFunction("K2_SelectInt", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeInt(0);
        return FVioScriptValue::MakeInt(a[2].AsBool() ? a[0].AsInt() : a[1].AsInt());
    });
    vm.RegisterNativeFunction("K2_SelectVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        return FVioScriptValue::MakeVector(a[2].AsBool() ? a[0].AsVector() : a[1].AsVector());
    });
    vm.RegisterNativeFunction("K2_SelectBool", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(a[2].AsBool() ? a[0].AsBool() : a[1].AsBool());
    });
    vm.RegisterNativeFunction("K2_SelectString", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeString("");
        return FVioScriptValue::MakeString(a[2].AsBool() ? a[0].AsString() : a[1].AsString());
    });
    vm.RegisterNativeFunction("K2_HSVToRGB", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector hsv = a.size() == 1u ? a[0].AsVector()
            : FVector(a.size() >= 1u ? a[0].AsDouble() : 0.0,
                      a.size() >= 2u ? a[1].AsDouble() : 1.0,
                      a.size() >= 3u ? a[2].AsDouble() : 1.0);
        double h = std::fmod(std::fmod(hsv.X, 360.0) + 360.0, 360.0);
        double s = std::clamp(hsv.Y, 0.0, 1.0);
        double v = std::clamp(hsv.Z, 0.0, 1.0);
        double c = v * s;
        double x = c * (1.0 - std::fabs(std::fmod(h / 60.0, 2.0) - 1.0));
        double m = v - c;
        double r = 0, g = 0, b = 0;
        if (h < 60.0)       { r = c; g = x; b = 0; }
        else if (h < 120.0) { r = x; g = c; b = 0; }
        else if (h < 180.0) { r = 0; g = c; b = x; }
        else if (h < 240.0) { r = 0; g = x; b = c; }
        else if (h < 300.0) { r = x; g = 0; b = c; }
        else                { r = c; g = 0; b = x; }
        return FVioScriptValue::MakeVector(FVector(r + m, g + m, b + m));
    });
    vm.RegisterNativeFunction("K2_RGBToHSV", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector rgb = a.size() == 1u ? a[0].AsVector()
            : FVector(a.size() >= 1u ? a[0].AsDouble() : 0.0,
                      a.size() >= 2u ? a[1].AsDouble() : 0.0,
                      a.size() >= 3u ? a[2].AsDouble() : 0.0);
        double r = std::clamp(rgb.X, 0.0, 1.0);
        double g = std::clamp(rgb.Y, 0.0, 1.0);
        double b = std::clamp(rgb.Z, 0.0, 1.0);
        double cmax = std::max({r, g, b});
        double cmin = std::min({r, g, b});
        double delta = cmax - cmin;
        double h = 0.0;
        if (delta > 1e-9) {
            if (cmax == r)      h = 60.0 * std::fmod((g - b) / delta, 6.0);
            else if (cmax == g) h = 60.0 * (((b - r) / delta) + 2.0);
            else                h = 60.0 * (((r - g) / delta) + 4.0);
            if (h < 0.0) h += 360.0;
        }
        double s = (cmax > 1e-9) ? (delta / cmax) : 0.0;
        return FVioScriptValue::MakeVector(FVector(h, s, cmax));
    });
    vm.RegisterNativeFunction("K2_SmoothStep", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(0.0);
        double e0 = a[0].AsDouble(), e1 = a[1].AsDouble(), x = a[2].AsDouble();
        double span = e1 - e0;
        double t = std::fabs(span) > 1e-12 ? std::clamp((x - e0) / span, 0.0, 1.0) : 0.0;
        return FVioScriptValue::MakeDouble(t * t * (3.0 - 2.0 * t));
    });

    // ========================================================================
    // 2. UKismetSystemLibrary & Actor / World / Physics / Timers (43 functions)
    // ========================================================================
    vm.RegisterNativeFunction("K2_SetActorLocation", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorLocation(args[0].AsVector());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GetActorLocation", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) return FVioScriptValue::MakeVector(a->GetActorLocation());
        return FVioScriptValue::MakeVector(FVector::ZeroVector);
    });
    vm.RegisterNativeFunction("GetActorLocation", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) return FVioScriptValue::MakeVector(a->GetActorLocation());
        return FVioScriptValue::MakeVector(FVector::ZeroVector);
    });
    vm.RegisterNativeFunction("K2_AddActorWorldOffset", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorLocation(a->GetActorLocation() + args[0].AsVector());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_SetActorRotation", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            FVector v = args[0].AsVector();
            a->SetActorRotation(FRotator(v.X, v.Y, v.Z));
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GetActorRotation", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) {
            FRotator r = a->GetActorRotation();
            return FVioScriptValue::MakeVector(FVector(r.Pitch, r.Yaw, r.Roll));
        }
        return FVioScriptValue::MakeVector(FVector::ZeroVector);
    });
    vm.RegisterNativeFunction("K2_AddActorLocalRotation", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            FVector d = args[0].AsVector();
            FRotator r = a->GetActorRotation();
            a->SetActorRotation(FRotator(r.Pitch + d.X, r.Yaw + d.Y, r.Roll + d.Z));
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GetActorForwardVector", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) return FVioScriptValue::MakeVector(a->GetActorForwardVector());
        return FVioScriptValue::MakeVector(FVector::ForwardVector);
    });
    vm.RegisterNativeFunction("K2_GetActorRightVector", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) return FVioScriptValue::MakeVector(a->GetActorRightVector());
        return FVioScriptValue::MakeVector(FVector::RightVector);
    });
    vm.RegisterNativeFunction("K2_GetActorUpVector", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) return FVioScriptValue::MakeVector(a->GetActorUpVector());
        return FVioScriptValue::MakeVector(FVector::UpVector);
    });
    vm.RegisterNativeFunction("K2_GetActorScale3D", [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (auto* a = Cast<AActor>(ctx)) return FVioScriptValue::MakeVector(a->GetActorScale3D());
        return FVioScriptValue::MakeVector(FVector::OneVector);
    });
    vm.RegisterNativeFunction("K2_SetActorScale3D", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorScale3D(args[0].AsVector());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("SetActorScale3D", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorScale3D(args[0].AsVector());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_SetActorHiddenInGame", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorHiddenInGame(args[0].AsBool());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("SetActorHiddenInGame", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorHiddenInGame(args[0].AsBool());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_DestroyActor", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        if (a) {
            a->Destroy();
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_IsValid", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UObject* obj = (!args.empty() && args[0].IsObject()) ? args[0].AsObject() : ctx;
        return FVioScriptValue::MakeBool(::IsValid(obj));
    });
    vm.RegisterNativeFunction("K2_GetObjectName", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UObject* obj = (!args.empty() && args[0].IsObject()) ? args[0].AsObject() : ctx;
        return FVioScriptValue::MakeString(obj ? obj->GetName() : FString(TEXT("None")));
    });
    vm.RegisterNativeFunction("K2_GetDisplayName", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UObject* obj = (!args.empty() && args[0].IsObject()) ? args[0].AsObject() : ctx;
        return FVioScriptValue::MakeString(obj ? obj->GetFullName() : FString(TEXT("None")));
    });
    vm.RegisterNativeFunction("K2_GetDistanceTo", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        AActor* b = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : nullptr;
        if (args.size() >= 2u && args[0].IsObject() && args[1].IsObject()) {
            a = Cast<AActor>(args[0].AsObject());
            b = Cast<AActor>(args[1].AsObject());
        }
        if (a && b) return FVioScriptValue::MakeDouble((a->GetActorLocation() - b->GetActorLocation()).Size());
        return FVioScriptValue::MakeDouble(0.0);
    });
    auto getTimeSecFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (UWorld* w = resolveWorld(ctx)) return FVioScriptValue::MakeDouble(w->GetTimeSeconds());
        return FVioScriptValue::MakeDouble(0.0);
    };
    vm.RegisterNativeFunction("K2_GetTimeSeconds", getTimeSecFn);
    vm.RegisterNativeFunction("GetGameTimeInSeconds", getTimeSecFn);
    vm.RegisterNativeFunction("GetRealTimeSeconds", getTimeSecFn);
    vm.RegisterNativeFunction("GetWorldDeltaSeconds", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeDouble(0.016);
    });
    vm.RegisterNativeFunction("K2_GetActorCount", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        if (UWorld* w = resolveWorld(ctx)) return FVioScriptValue::MakeInt(static_cast<int64_t>(w->Actors.Num()));
        return FVioScriptValue::MakeInt(0);
    });
    vm.RegisterNativeFunction("K2_SpawnActor", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeObject(nullptr);
        FVector loc = args.size() >= 1u ? args[0].AsVector() : FVector::ZeroVector;
        FRotator rot = FRotator::ZeroRotator;
        if (args.size() >= 2u && args[1].IsVector()) {
            FVector rv = args[1].AsVector();
            rot = FRotator(rv.X, rv.Y, rv.Z);
        }
        AActor* spawned = w->SpawnActor<AActor>(loc, rot);
        return FVioScriptValue::MakeObject(spawned);
    });
    auto extractTransformArg = [](const FVioScriptValue& v, FVector& out_loc, FRotator& out_rot, FVector& out_scl) {
        out_loc = FVector::ZeroVector;
        out_rot = FRotator::ZeroRotator;
        out_scl = FVector::OneVector;
        if (v.IsVector()) {
            out_loc = v.AsVector();
        } else if (v.IsArray() && v.AsArray()) {
            const auto& arr = *v.AsArray();
            if (arr.size() >= 1u && arr[0].IsVector()) out_loc = arr[0].AsVector();
            if (arr.size() >= 2u && arr[1].IsVector()) {
                FVector rv = arr[1].AsVector();
                out_rot = FRotator(rv.X, rv.Y, rv.Z);
            }
            if (arr.size() >= 3u && arr[2].IsVector()) {
                FVector sv = arr[2].AsVector();
                if (sv.SizeSquared() > 1e-6) out_scl = sv;
            }
        } else if (v.IsStruct() && v.AsMap()) {
            const auto& m = *v.AsMap();
            if (auto it = m.find("Location"); it != m.end() && it->second.IsVector()) out_loc = it->second.AsVector();
            else if (auto it2 = m.find("Translation"); it2 != m.end() && it2->second.IsVector()) out_loc = it2->second.AsVector();
            if (auto it = m.find("Rotation"); it != m.end() && it->second.IsVector()) {
                FVector rv = it->second.AsVector();
                out_rot = FRotator(rv.X, rv.Y, rv.Z);
            }
            if (auto it = m.find("Scale"); it != m.end() && it->second.IsVector() && it->second.AsVector().SizeSquared() > 1e-6) {
                out_scl = it->second.AsVector();
            } else if (auto it2 = m.find("Scale3D"); it2 != m.end() && it2->second.IsVector() && it2->second.AsVector().SizeSquared() > 1e-6) {
                out_scl = it2->second.AsVector();
            }
        }
    };
    auto spawnActorFromClassFn = [resolveWorld, extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeObject(nullptr);
        // Support both UE5 BeginDeferredActorSpawnFromClass(WorldCtx, Class, Transform, ...)
        // and short SpawnActorFromClass(Class, Loc, Rot, Scale)
        size_t base = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        std::string cls_spec = args.size() > base ? args[base].AsString().Std() : std::string("AActor");
        if (cls_spec.empty() && args.size() > base && args[base].IsObject() && args[base].AsObject()) {
            cls_spec = args[base].AsObject()->GetName().Std();
        }
        FVector loc = FVector::ZeroVector;
        FRotator rot = FRotator::ZeroRotator;
        FVector scl = FVector::OneVector;
        if (args.size() > base + 1u) {
            if (args[base + 1u].IsArray() || args[base + 1u].IsStruct()) {
                extractTransformArg(args[base + 1u], loc, rot, scl);
            } else {
                loc = args[base + 1u].AsVector();
                if (args.size() > base + 2u && args[base + 2u].IsVector()) {
                    FVector rv = args[base + 2u].AsVector();
                    rot = FRotator(rv.X, rv.Y, rv.Z);
                }
                if (args.size() > base + 3u && args[base + 3u].IsVector()) {
                    FVector sv = args[base + 3u].AsVector();
                    if (sv.SizeSquared() > 1e-6) scl = sv;
                }
            }
        }

        AActor* spawned = nullptr;
        if (UClass* native_cls = ClassRegistry::Get().FindClassByName(cls_spec)) {
            spawned = w->SpawnActorByClass(native_cls);
        } else if (UClass* script_cls = ClassRegistry::Get().FindClassByPath(cls_spec)) {
            spawned = w->SpawnActorByClass(script_cls);
        }
        ParsedBlueprintInfo bp;
        bool has_bp = false;
        if (!spawned && ((cls_spec.size() > 2u && cls_spec[0] == '/' &&
                          cls_spec.rfind("/Engine/", 0) != 0 && cls_spec.rfind("/Script/", 0) != 0) ||
                         std::filesystem::is_regular_file(cls_spec))) {
            has_bp = InspectBlueprintAsset(cls_spec, bp);
            UClass* parent_cls = (has_bp && !bp.native_parent_script_path.empty())
                ? ClassRegistry::Get().FindClassByPath(bp.native_parent_script_path)
                : nullptr;
            spawned = parent_cls ? w->SpawnActorByClass(parent_cls) : w->SpawnActor<AActor>(loc, rot);
        }
        if (!spawned) spawned = w->SpawnActor<AActor>(loc, rot);
        if (!cls_spec.empty()) spawned->NamePrivate = FName(cls_spec.c_str());

        if (has_bp) {
            FTransform root_xf(rot, loc, scl);
            for (const auto& [tname, tpl] : bp.component_templates) {
                if (!tpl.static_mesh_path.empty()) {
                    if (auto* sm = LoadObject<UStaticMesh>(nullptr, tpl.static_mesh_path.c_str())) {
                        auto* smc = NewObject<UStaticMeshComponent>(spawned, FName(tname.c_str()));
                        smc->SetStaticMesh(sm);
                        FTransform local_xf(tpl.rotation, tpl.location, tpl.scale);
                        smc->SetWorldTransform(local_xf * root_xf);
                        smc->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
                        if (!spawned->RootComponent) spawned->SetRootComponent(smc);
                        else smc->SetupAttachment(spawned->RootComponent);
                        smc->RegisterComponent();
                        smc->UpdateBounds();
                    }
                } else if (!tpl.skeletal_mesh_path.empty()) {
                    if (auto* sk = LoadObject<USkeletalMesh>(nullptr, tpl.skeletal_mesh_path.c_str())) {
                        auto* skc = NewObject<USkeletalMeshComponent>(spawned, FName(tname.c_str()));
                        skc->SetSkeletalMesh(sk);
                        FTransform local_xf(tpl.rotation, tpl.location, tpl.scale);
                        skc->SetWorldTransform(local_xf * root_xf);
                        if (!spawned->RootComponent) spawned->SetRootComponent(skc);
                        else skc->SetupAttachment(spawned->RootComponent);
                        skc->RegisterComponent();
                        skc->UpdateBounds();
                    }
                }
            }
            if (!spawned->RootComponent) {
                auto* rc = NewObject<USceneComponent>(spawned, TEXT("DefaultSceneRoot"));
                rc->SetWorldTransform(root_xf);
                spawned->SetRootComponent(rc);
                rc->RegisterComponent();
            }
            if (!bp.blueprint_disk_path.empty()) {
                if (auto* rt = AttachBlueprintRuntimeToActor(spawned, bp.blueprint_disk_path)) {
                    rt->ExecuteBeginPlay();
                }
            }
        } else {
            if (!spawned->RootComponent) {
                auto* rc = NewObject<USceneComponent>(spawned, TEXT("DefaultSceneRoot"));
                spawned->SetRootComponent(rc);
                rc->RegisterComponent();
            }
            spawned->SetActorLocationAndRotation(loc, rot);
            spawned->SetActorScale3D(scl);
        }
        SeatActorOnIslandSurface(spawned, w);
        if (IsVillagerActor(spawned)) {
            TickUIWidgets(0.0f);
        }
        return FVioScriptValue::MakeObject(spawned);
    };
    vm.RegisterNativeFunction("K2_SpawnActorFromClass", spawnActorFromClassFn);
    vm.RegisterNativeFunction("SpawnActorFromClass", spawnActorFromClassFn);
    vm.RegisterNativeFunction("BeginDeferredActorSpawnFromClass", spawnActorFromClassFn);
    vm.RegisterNativeFunction("FinishSpawningActor", [extractTransformArg](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty()) return FVioScriptValue::MakeObject(nullptr);
        if (auto* act = Cast<AActor>(args[0].AsObject())) {
            if (args.size() >= 2u) {
                FVector loc, scl; FRotator rot;
                extractTransformArg(args[1], loc, rot, scl);
                act->SetActorLocationAndRotation(loc, rot);
                act->SetActorScale3D(scl);
            }
            SeatActorOnIslandSurface(act, act->GetWorld());
            return FVioScriptValue::MakeObject(act);
        }
        return args[0];
    });
    vm.RegisterNativeFunction("K2_LineTraceSingle", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 2u) return FVioScriptValue::MakeBool(false);
        FHitResult hit;
        bool ok = w->LineTraceSingleByChannel(hit, args[0].AsVector(), args[1].AsVector(), ECC_Visibility);
        return FVioScriptValue::MakeBool(ok);
    });
    vm.RegisterNativeFunction("K2_SphereTraceSingle", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 3u) return FVioScriptValue::MakeBool(false);
        FHitResult hit;
        bool ok = w->SweepSingleByChannel(hit, args[0].AsVector(), args[1].AsVector(), FQuat::Identity,
                                          ECC_Visibility, FCollisionShape::MakeSphere(static_cast<float>(args[2].AsDouble())));
        return FVioScriptValue::MakeBool(ok);
    });
    vm.RegisterNativeFunction("K2_BoxTraceSingle", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 3u) return FVioScriptValue::MakeBool(false);
        FHitResult hit;
        bool ok = w->SweepSingleByChannel(hit, args[0].AsVector(), args[1].AsVector(), FQuat::Identity,
                                          ECC_Visibility, FCollisionShape::MakeBox(args[2].AsVector()));
        return FVioScriptValue::MakeBool(ok);
    });
    vm.RegisterNativeFunction("K2_CapsuleTraceSingle", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 4u) return FVioScriptValue::MakeBool(false);
        FHitResult hit;
        bool ok = w->SweepSingleByChannel(hit, args[0].AsVector(), args[1].AsVector(), FQuat::Identity,
                                          ECC_Visibility,
                                          FCollisionShape::MakeCapsule(static_cast<float>(args[2].AsDouble()),
                                                                       static_cast<float>(args[3].AsDouble())));
        return FVioScriptValue::MakeBool(ok);
    });
    vm.RegisterNativeFunction("K2_SphereOverlapActors", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 2u) return FVioScriptValue::MakeArray();
        FVector center = args[0].AsVector();
        double rad_sq = args[1].AsDouble() * args[1].AsDouble();
        std::vector<FVioScriptValue> hits;
        for (AActor* a : w->Actors) {
            if (!a || a->bHidden) continue;
            if ((a->GetActorLocation() - center).SizeSquared() <= rad_sq) {
                hits.push_back(FVioScriptValue::MakeObject(a));
            }
        }
        return FVioScriptValue::MakeArray(std::move(hits));
    });
    vm.RegisterNativeFunction("K2_ApplyDamage", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* target = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        double dmg = args.size() >= 2u ? args[1].AsDouble() : (args.size() == 1u ? args[0].AsDouble() : 0.0);
        if (target) {
            if (auto* rt = resolveRuntimeForActor(target)) {
                double hp = 100.0;
                auto vit = rt->ScriptVariables.find("Health");
                if (vit != rt->ScriptVariables.end()) hp = vit->second.AsDouble();
                hp = std::max(0.0, hp - dmg);
                rt->ScriptVariables["Health"] = FVioScriptValue::MakeDouble(hp);
                return FVioScriptValue::MakeDouble(hp);
            }
        }
        return FVioScriptValue::MakeDouble(dmg);
    });
    vm.RegisterNativeFunction("K2_ApplyRadialDamage", [resolveWorld, resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 3u) return FVioScriptValue::MakeInt(0);
        double base_dmg = args[0].AsDouble();
        FVector origin = args[1].AsVector();
        double radius = std::max(1.0, args[2].AsDouble());
        int64_t affected = 0;
        for (AActor* a : w->Actors) {
            if (!a || a->bHidden || !a->CanBeDamaged()) continue;
            double dist = (a->GetActorLocation() - origin).Size();
            if (dist <= radius) {
                double falloff = 1.0 - (dist / radius);
                double dmg = base_dmg * std::max(0.0, falloff);
                if (auto* rt = resolveRuntimeForActor(a)) {
                    double hp = 100.0;
                    auto vit = rt->ScriptVariables.find("Health");
                    if (vit != rt->ScriptVariables.end()) hp = vit->second.AsDouble();
                    rt->ScriptVariables["Health"] = FVioScriptValue::MakeDouble(std::max(0.0, hp - dmg));
                }
                affected++;
            }
        }
        return FVioScriptValue::MakeInt(affected);
    });
    vm.RegisterNativeFunction("K2_AddImpulse", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            if (auto* pc = Cast<UPrimitiveComponent>(a->GetRootComponent())) {
                pc->AddImpulse(args[0].AsVector());
                return FVioScriptValue::MakeBool(true);
            }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_AddForce", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            if (auto* pc = Cast<UPrimitiveComponent>(a->GetRootComponent())) {
                pc->AddForce(args[0].AsVector());
                return FVioScriptValue::MakeBool(true);
            }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_SetSimulatePhysics", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            if (auto* pc = Cast<UPrimitiveComponent>(a->GetRootComponent())) {
                pc->SetSimulatePhysics(args[0].AsBool());
                return FVioScriptValue::MakeBool(true);
            }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_SetCVarInt", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeBool(false);
        std::string name = args[0].AsString().Std();
        auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str());
        if (!cv) cv = IConsoleManager::Get().RegisterConsoleVariable(name.c_str(), static_cast<int>(args[1].AsInt()));
        else cv->Set(static_cast<int>(args[1].AsInt()));
        return FVioScriptValue::MakeBool(cv != nullptr);
    });
    vm.RegisterNativeFunction("K2_GetCVarInt", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty()) return FVioScriptValue::MakeInt(0);
        auto* cv = IConsoleManager::Get().FindConsoleVariable(args[0].AsString().Std().c_str());
        return FVioScriptValue::MakeInt(cv ? cv->GetInt() : 0);
    });
    vm.RegisterNativeFunction("K2_Delay", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            if (auto* rt = resolveRuntimeForActor(a)) {
                float sec = static_cast<float>(args[0].AsDouble());
                std::string fn = args.size() >= 2u ? args[1].AsString().Std() : std::string();
                Uuid7 did = rt->ScheduleDelay(sec, fn);
                return FVioScriptValue::MakeString(did.ToString().c_str());
            }
        }
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("K2_SetTimerByFunctionName", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.size() < 2u) return FVioScriptValue::MakeString("");
        std::string fn_name = args[0].AsString().Std();
        float rate = static_cast<float>(std::max(0.001, args[1].AsDouble()));
        bool loop = args.size() >= 3u ? args[2].AsBool() : false;
        Uuid7 target_id = ctx ? ctx->GetObjectId() : Uuid7::Nil();
        FTimerHandle handle;
        w->GetTimerManager().SetTimer(handle, [target_id, fn_name]() {
            UObject* obj = target_id.IsValid() ? ObjectRegistry::Get().FindObjectById(target_id) : nullptr;
            if (!::IsValid(obj)) return;
            if (auto* a = Cast<AActor>(obj)) {
                auto it = ActiveRuntimesByActorId().find(a->ObjectId);
                if (it != ActiveRuntimesByActorId().end() && it->second) {
                    it->second->CallFunction(fn_name);
                    return;
                }
            }
            VioScriptVM::Get().ExecuteFunctionByName(obj, FName(fn_name.c_str()));
        }, rate, loop);
        Uuid7 hid = handle.TimerId.IsValid() ? handle.TimerId : Uuid7::New();
        ScriptTimersById()[hid] = handle;
        return FVioScriptValue::MakeString(hid.ToString().c_str());
    });
    vm.RegisterNativeFunction("K2_ClearTimer", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w || args.empty()) return FVioScriptValue::MakeBool(false);
        Uuid7 hid;
        if (!Uuid7::FromString(args[0].AsString().Std(), hid)) return FVioScriptValue::MakeBool(false);
        auto it = ScriptTimersById().find(hid);
        if (it == ScriptTimersById().end()) return FVioScriptValue::MakeBool(false);
        w->GetTimerManager().ClearTimer(it->second);
        ScriptTimersById().erase(it);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_PrintString", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty()) {
            Telemetry::Get().EmitLog("LogBlueprintUserMessages", LogSeverity::Display, args[0].AsString().Std());
        }
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("PrintString", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty()) {
            Telemetry::Get().EmitLog("LogBlueprintUserMessages", LogSeverity::Display, args[0].AsString().Std());
        }
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("K2_PrintText", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty()) {
            Telemetry::Get().EmitLog("LogBlueprintUserMessages", LogSeverity::Display, args[0].AsString().Std());
        }
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("SetScriptVar", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && args.size() >= 2u) {
            const std::string key = args[0].AsString().Std();
            if (auto* rt = resolveRuntimeForActor(a)) {
                rt->ScriptVariables[key] = args[1];
                VioScriptVM::Get().SetDynamicProperty(a->ObjectId, key, args[1]);
                if (IsCropoutResourcePropName(key) &&
                    (MatchesActorClassSpec(a, "BP_GM") || MatchesActorClassSpec(a, "GameMode"))) {
                    TickUIWidgets(0.0f);
                }
                return FVioScriptValue::MakeBool(true);
            }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetScriptVar", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            if (auto* rt = resolveRuntimeForActor(a)) {
                auto vit = rt->ScriptVariables.find(args[0].AsString().Std());
                if (vit != rt->ScriptVariables.end()) return vit->second;
            }
        }
        return FVioScriptValue::MakeDouble(0.0);
    });

    // ========================================================================
    // 3. UKismetStringLibrary (22 functions)
    // ========================================================================
    vm.RegisterNativeFunction("K2_StringConcat", [](UObject*, const std::vector<FVioScriptValue>& args) {
        std::string r;
        for (const auto& a : args) r += a.AsString().Std();
        return FVioScriptValue::MakeString(r.c_str());
    });
    vm.RegisterNativeFunction("K2_StringLen", [](UObject*, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeInt(args.empty() ? 0 : static_cast<int64_t>(args[0].AsString().Std().size()));
    });
    vm.RegisterNativeFunction("K2_StringContains", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(args[0].AsString().Std().find(args[1].AsString().Std()) != std::string::npos);
    });
    vm.RegisterNativeFunction("K2_StringToUpper", [](UObject*, const std::vector<FVioScriptValue>& args) {
        std::string s = args.empty() ? std::string() : args[0].AsString().Std();
        for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return FVioScriptValue::MakeString(s.c_str());
    });
    vm.RegisterNativeFunction("K2_StringToLower", [](UObject*, const std::vector<FVioScriptValue>& args) {
        std::string s = args.empty() ? std::string() : args[0].AsString().Std();
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return FVioScriptValue::MakeString(s.c_str());
    });
    vm.RegisterNativeFunction("K2_StringLeft", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeString("");
        std::string s = args[0].AsString().Std();
        int64_t n = std::max<int64_t>(0, args[1].AsInt());
        return FVioScriptValue::MakeString(s.substr(0, static_cast<size_t>(n)).c_str());
    });
    vm.RegisterNativeFunction("K2_StringRight", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeString("");
        std::string s = args[0].AsString().Std();
        int64_t n = std::max<int64_t>(0, args[1].AsInt());
        size_t take = std::min(s.size(), static_cast<size_t>(n));
        return FVioScriptValue::MakeString(s.substr(s.size() - take).c_str());
    });
    vm.RegisterNativeFunction("K2_StringMid", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeString("");
        std::string s = args[0].AsString().Std();
        int64_t start = std::max<int64_t>(0, args[1].AsInt());
        if (static_cast<size_t>(start) >= s.size()) return FVioScriptValue::MakeString("");
        if (args.size() >= 3u) {
            int64_t count = std::max<int64_t>(0, args[2].AsInt());
            return FVioScriptValue::MakeString(s.substr(static_cast<size_t>(start), static_cast<size_t>(count)).c_str());
        }
        return FVioScriptValue::MakeString(s.substr(static_cast<size_t>(start)).c_str());
    });
    vm.RegisterNativeFunction("K2_StringStartsWith", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeBool(false);
        std::string s = args[0].AsString().Std();
        std::string p = args[1].AsString().Std();
        return FVioScriptValue::MakeBool(s.size() >= p.size() && s.compare(0, p.size(), p) == 0);
    });
    vm.RegisterNativeFunction("K2_StringEndsWith", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeBool(false);
        std::string s = args[0].AsString().Std();
        std::string p = args[1].AsString().Std();
        return FVioScriptValue::MakeBool(s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0);
    });
    vm.RegisterNativeFunction("K2_StringReplace", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u) return FVioScriptValue::MakeString(args.empty() ? "" : args[0].AsString().Std().c_str());
        std::string s = args[0].AsString().Std();
        std::string from = args[1].AsString().Std();
        std::string to = args[2].AsString().Std();
        if (!from.empty()) {
            size_t pos = 0;
            while ((pos = s.find(from, pos)) != std::string::npos) {
                s.replace(pos, from.size(), to);
                pos += to.size();
            }
        }
        return FVioScriptValue::MakeString(s.c_str());
    });
    vm.RegisterNativeFunction("K2_StringTrim", [](UObject*, const std::vector<FVioScriptValue>& args) {
        std::string s = args.empty() ? std::string() : args[0].AsString().Std();
        size_t b = 0;
        while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        size_t e = s.size();
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
        return FVioScriptValue::MakeString(s.substr(b, e - b).c_str());
    });
    vm.RegisterNativeFunction("K2_StringSplit", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty()) return FVioScriptValue::MakeArray();
        std::string s = args[0].AsString().Std();
        std::string delim = args.size() >= 2u ? args[1].AsString().Std() : std::string(",");
        std::vector<FVioScriptValue> parts;
        if (delim.empty()) {
            parts.push_back(FVioScriptValue::MakeString(s.c_str()));
            return FVioScriptValue::MakeArray(std::move(parts));
        }
        size_t start = 0;
        while (true) {
            size_t pos = s.find(delim, start);
            if (pos == std::string::npos) {
                parts.push_back(FVioScriptValue::MakeString(s.substr(start).c_str()));
                break;
            }
            parts.push_back(FVioScriptValue::MakeString(s.substr(start, pos - start).c_str()));
            start = pos + delim.size();
        }
        return FVioScriptValue::MakeArray(std::move(parts));
    });
    vm.RegisterNativeFunction("K2_StringFindSubstring", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeInt(-1);
        std::string s = args[0].AsString().Std();
        std::string sub = args[1].AsString().Std();
        size_t start = args.size() >= 3u ? static_cast<size_t>(std::max<int64_t>(0, args[2].AsInt())) : 0u;
        size_t pos = s.find(sub, start);
        return FVioScriptValue::MakeInt(pos == std::string::npos ? -1 : static_cast<int64_t>(pos));
    });
    vm.RegisterNativeFunction("K2_StringReverse", [](UObject*, const std::vector<FVioScriptValue>& args) {
        std::string s = args.empty() ? std::string() : args[0].AsString().Std();
        std::reverse(s.begin(), s.end());
        return FVioScriptValue::MakeString(s.c_str());
    });
    vm.RegisterNativeFunction("K2_StringEqual", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(args[0].AsString().Std() == args[1].AsString().Std());
    });
    vm.RegisterNativeFunction("Conv_IntToString", [](UObject*, const std::vector<FVioScriptValue>& args) {
        int64_t v = args.empty() ? 0 : args[0].AsInt();
        return FVioScriptValue::MakeString(std::to_string(v).c_str());
    });
    vm.RegisterNativeFunction("Conv_FloatToString", [](UObject*, const std::vector<FVioScriptValue>& args) {
        double v = args.empty() ? 0.0 : args[0].AsDouble();
        return FVioScriptValue::MakeString(FString::SanitizeFloat(v));
    });
    vm.RegisterNativeFunction("Conv_BoolToString", [](UObject*, const std::vector<FVioScriptValue>& args) {
        bool v = !args.empty() && args[0].AsBool();
        return FVioScriptValue::MakeString(v ? "true" : "false");
    });
    vm.RegisterNativeFunction("Conv_VectorToString", [](UObject*, const std::vector<FVioScriptValue>& args) {
        FVector v = args.empty() ? FVector::ZeroVector : args[0].AsVector();
        return FVioScriptValue::MakeString(v.ToString());
    });
    vm.RegisterNativeFunction("Conv_StringToInt", [](UObject*, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeInt(args.empty() ? 0 : args[0].AsInt());
    });
    vm.RegisterNativeFunction("Conv_StringToFloat", [](UObject*, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeDouble(args.empty() ? 0.0 : args[0].AsDouble());
    });

    // ========================================================================
    // 4. UKismetArrayLibrary & Containers (27 functions)
    // ========================================================================
    vm.RegisterNativeFunction("K2_ArrayMake", [](UObject*, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeArray(args);
    });
    vm.RegisterNativeFunction("K2_ArrayAdd", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeInt(-1);
        auto arr = args[0].AsArray();
        arr->push_back(args[1]);
        return FVioScriptValue::MakeInt(static_cast<int64_t>(arr->size() - 1u));
    });
    vm.RegisterNativeFunction("K2_ArrayAddUnique", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeInt(-1);
        auto arr = args[0].AsArray();
        for (size_t i = 0; i < arr->size(); ++i) {
            if ((*arr)[i] == args[1]) return FVioScriptValue::MakeInt(static_cast<int64_t>(i));
        }
        arr->push_back(args[1]);
        return FVioScriptValue::MakeInt(static_cast<int64_t>(arr->size() - 1u));
    });
    vm.RegisterNativeFunction("K2_ArrayLength", [](UObject*, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeInt(args.empty() ? 0 : static_cast<int64_t>(args[0].ArrayLen()));
    });
    vm.RegisterNativeFunction("K2_ArrayGet", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::Void();
        auto arr = args[0].AsArray();
        int64_t idx = args[1].AsInt();
        if (!arr || idx < 0 || static_cast<size_t>(idx) >= arr->size()) return FVioScriptValue::Void();
        return (*arr)[static_cast<size_t>(idx)];
    });
    vm.RegisterNativeFunction("K2_ArraySet", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u || !args[0].IsArray()) return FVioScriptValue::MakeBool(false);
        auto arr = args[0].AsArray();
        int64_t idx = args[1].AsInt();
        if (!arr || idx < 0 || static_cast<size_t>(idx) >= arr->size()) return FVioScriptValue::MakeBool(false);
        (*arr)[static_cast<size_t>(idx)] = args[2];
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_ArrayRemove", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeBool(false);
        auto arr = args[0].AsArray();
        if (!arr) return FVioScriptValue::MakeBool(false);
        auto it = std::find(arr->begin(), arr->end(), args[1]);
        if (it == arr->end()) return FVioScriptValue::MakeBool(false);
        arr->erase(it);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_ArrayRemoveIndex", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeBool(false);
        auto arr = args[0].AsArray();
        int64_t idx = args[1].AsInt();
        if (!arr || idx < 0 || static_cast<size_t>(idx) >= arr->size()) return FVioScriptValue::MakeBool(false);
        arr->erase(arr->begin() + static_cast<ptrdiff_t>(idx));
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_ArrayFind", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeInt(-1);
        auto arr = args[0].AsArray();
        if (!arr) return FVioScriptValue::MakeInt(-1);
        for (size_t i = 0; i < arr->size(); ++i) {
            if ((*arr)[i] == args[1]) return FVioScriptValue::MakeInt(static_cast<int64_t>(i));
        }
        return FVioScriptValue::MakeInt(-1);
    });
    vm.RegisterNativeFunction("K2_ArrayContains", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeBool(false);
        auto arr = args[0].AsArray();
        if (!arr) return FVioScriptValue::MakeBool(false);
        for (const auto& item : *arr) {
            if (item == args[1]) return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_ArrayClear", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty() && args[0].IsArray() && args[0].AsArray()) args[0].AsArray()->clear();
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("K2_ArrayReverse", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty() && args[0].IsArray() && args[0].AsArray()) {
            std::reverse(args[0].AsArray()->begin(), args[0].AsArray()->end());
        }
        return args.empty() ? FVioScriptValue::Void() : args[0];
    });
    vm.RegisterNativeFunction("K2_ArrayShuffle", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty() && args[0].IsArray() && args[0].AsArray()) {
            std::shuffle(args[0].AsArray()->begin(), args[0].AsArray()->end(), ScriptRng());
        }
        return args.empty() ? FVioScriptValue::Void() : args[0];
    });
    vm.RegisterNativeFunction("K2_ArraySort", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty() && args[0].IsArray() && args[0].AsArray()) {
            auto arr = args[0].AsArray();
            std::sort(arr->begin(), arr->end(), [](const FVioScriptValue& a, const FVioScriptValue& b) {
                if (a.IsString() && b.IsString()) return a.AsString().Std() < b.AsString().Std();
                return a.AsDouble() < b.AsDouble();
            });
        }
        return args.empty() ? FVioScriptValue::Void() : args[0];
    });
    vm.RegisterNativeFunction("K2_ArrayAppend", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray() || !args[1].IsArray()) return FVioScriptValue::MakeInt(0);
        auto dst = args[0].AsArray();
        auto src = args[1].AsArray();
        if (!dst || !src) return FVioScriptValue::MakeInt(0);
        dst->insert(dst->end(), src->begin(), src->end());
        return FVioScriptValue::MakeInt(static_cast<int64_t>(dst->size()));
    });
    vm.RegisterNativeFunction("K2_ArrayLastIndex", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty() || !args[0].IsArray() || !args[0].AsArray() || args[0].AsArray()->empty()) {
            return FVioScriptValue::MakeInt(-1);
        }
        return FVioScriptValue::MakeInt(static_cast<int64_t>(args[0].AsArray()->size() - 1u));
    });
    vm.RegisterNativeFunction("K2_ArraySwap", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u || !args[0].IsArray()) return FVioScriptValue::MakeBool(false);
        auto arr = args[0].AsArray();
        int64_t i = args[1].AsInt(), j = args[2].AsInt();
        if (!arr || i < 0 || j < 0 ||
            static_cast<size_t>(i) >= arr->size() || static_cast<size_t>(j) >= arr->size()) {
            return FVioScriptValue::MakeBool(false);
        }
        std::swap((*arr)[static_cast<size_t>(i)], (*arr)[static_cast<size_t>(j)]);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_MapMake", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeMap();
    });
    vm.RegisterNativeFunction("K2_MapAdd", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u || (!args[0].IsMap() && !args[0].IsStruct())) return FVioScriptValue::MakeBool(false);
        auto m = args[0].AsMap();
        if (!m) return FVioScriptValue::MakeBool(false);
        (*m)[args[1].AsString().Std()] = args[2];
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_MapFind", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || (!args[0].IsMap() && !args[0].IsStruct())) return FVioScriptValue::Void();
        FVioScriptValue out;
        if (args[0].MapGet(args[1].AsString().Std(), out)) return out;
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("K2_MapRemove", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || (!args[0].IsMap() && !args[0].IsStruct())) return FVioScriptValue::MakeBool(false);
        auto m = args[0].AsMap();
        if (!m) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(m->erase(args[1].AsString().Std()) > 0u);
    });
    vm.RegisterNativeFunction("K2_MapContains", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || (!args[0].IsMap() && !args[0].IsStruct())) return FVioScriptValue::MakeBool(false);
        auto m = args[0].AsMap();
        return FVioScriptValue::MakeBool(m && m->find(args[1].AsString().Std()) != m->end());
    });
    vm.RegisterNativeFunction("K2_MapLength", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty() || !args[0].AsMap()) return FVioScriptValue::MakeInt(0);
        return FVioScriptValue::MakeInt(static_cast<int64_t>(args[0].AsMap()->size()));
    });
    vm.RegisterNativeFunction("K2_MapClear", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty() && args[0].AsMap()) args[0].AsMap()->clear();
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("K2_StructMake", [](UObject*, const std::vector<FVioScriptValue>& args) {
        std::string tname = args.empty() ? "Struct" : args[0].AsString().Std();
        return FVioScriptValue::MakeStruct(std::move(tname));
    });
    vm.RegisterNativeFunction("K2_StructSet", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u || !args[0].IsStruct() || !args[0].AsMap()) return FVioScriptValue::MakeBool(false);
        (*args[0].AsMap())[args[1].AsString().Std()] = args[2];
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_StructGet", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsStruct()) return FVioScriptValue::Void();
        FVioScriptValue out;
        if (args[0].StructGetField(args[1].AsString().Std(), out)) return out;
        return FVioScriptValue::Void();
    });

    // ========================================================================
    // 5. UGameplayStatics, Audio, VFX, GAS, UI, AI, Interface & Dispatcher (30 functions)
    // ========================================================================
    auto getAllActorsFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeArray();
        // Support UE5 (WorldContextObject, ActorClass, [OutActors]) and short (ActorClass)
        size_t cls_idx = (!args.empty() && args[0].IsObject() && args.size() >= 2u) ? 1u : 0u;
        std::string cls_name;
        if (args.size() > cls_idx) {
            if (args[cls_idx].IsObject() && args[cls_idx].AsObject()) {
                cls_name = args[cls_idx].AsObject()->GetName().Std();
            } else {
                cls_name = args[cls_idx].AsString().Std();
            }
        }
        if (cls_name.empty()) cls_name = "AActor";
        std::vector<FVioScriptValue> res;
        for (AActor* a : w->Actors) {
            if (MatchesActorClassSpec(a, cls_name)) {
                res.push_back(FVioScriptValue::MakeObject(a));
            }
        }
        return FVioScriptValue::MakeArray(std::move(res));
    };
    vm.RegisterNativeFunction("K2_GetAllActorsOfClass", getAllActorsFn);
    vm.RegisterNativeFunction("GetAllActorsOfClass", getAllActorsFn);
    auto findNearestActorFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeObject(nullptr);
        FVector origin = FVector::ZeroVector;
        AActor* exclude = Cast<AActor>(ctx);
        if (exclude) origin = exclude->GetActorLocation();
        std::string cls_spec;
        double max_radius = -1.0;
        for (const auto& a : args) {
            if (a.IsVector()) {
                origin = a.AsVector();
            } else if (a.IsString() && !a.AsString().IsEmpty() && cls_spec.empty()) {
                cls_spec = a.AsString().Std();
            } else if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) {
                    origin = act->GetActorLocation();
                    exclude = act;
                } else if (cls_spec.empty()) {
                    cls_spec = a.AsObject()->GetName().Std();
                }
            } else if ((a.IsDouble() || a.IsInt()) && a.AsDouble() > 0.0) {
                max_radius = a.AsDouble();
            }
        }
        if (cls_spec.empty()) cls_spec = "AActor";
        AActor* nearest = FindNearestActorMatching(w, origin, cls_spec, exclude, max_radius, false);
        return FVioScriptValue::MakeObject(nearest);
    };
    vm.RegisterNativeFunction("K2_FindNearestActorOfClass", findNearestActorFn);
    vm.RegisterNativeFunction("FindNearestActorOfClass", findNearestActorFn);
    vm.RegisterNativeFunction("K2_GetActorOfClass", [getAllActorsFn](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        FVioScriptValue arr = getAllActorsFn(ctx, args);
        if (arr.IsArray()) {
            if (auto ap = arr.AsArray(); ap && !ap->empty()) return (*ap)[0];
        }
        return FVioScriptValue::MakeObject(nullptr);
    });
    vm.RegisterNativeFunction("GetActorOfClass", [getAllActorsFn](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        FVioScriptValue arr = getAllActorsFn(ctx, args);
        if (arr.IsArray()) {
            if (auto ap = arr.AsArray(); ap && !ap->empty()) return (*ap)[0];
        }
        return FVioScriptValue::MakeObject(nullptr);
    });
    // UE5 UKismetArrayLibrary natives (Array_Get, Array_Add, Array_Clear, Array_Length, Array_LastIndex, Array_IsValidIndex)
    vm.RegisterNativeFunction("Array_Get", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray() || !args[0].AsArray()) return FVioScriptValue::Void();
        const auto& arr = *args[0].AsArray();
        const int64_t idx = args[1].AsInt();
        if (idx < 0 || static_cast<size_t>(idx) >= arr.size()) return FVioScriptValue::Void();
        return arr[static_cast<size_t>(idx)];
    });
    vm.RegisterNativeFunction("Array_Add", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray() || !args[0].AsArray()) return FVioScriptValue::MakeInt(-1);
        args[0].AsArray()->push_back(args[1]);
        return FVioScriptValue::MakeInt(static_cast<int64_t>(args[0].AsArray()->size() - 1u));
    });
    vm.RegisterNativeFunction("Array_Clear", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty() && args[0].IsArray() && args[0].AsArray()) {
            args[0].AsArray()->clear();
            return args[0];
        }
        return FVioScriptValue::MakeArray();
    });
    vm.RegisterNativeFunction("Array_Length", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty() || !args[0].IsArray() || !args[0].AsArray()) return FVioScriptValue::MakeInt(0);
        return FVioScriptValue::MakeInt(static_cast<int64_t>(args[0].AsArray()->size()));
    });
    vm.RegisterNativeFunction("Array_LastIndex", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty() || !args[0].IsArray() || !args[0].AsArray()) return FVioScriptValue::MakeInt(-1);
        return FVioScriptValue::MakeInt(static_cast<int64_t>(args[0].AsArray()->size()) - 1);
    });
    vm.RegisterNativeFunction("Array_IsValidIndex", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray() || !args[0].AsArray()) return FVioScriptValue::MakeBool(false);
        const int64_t idx = args[1].AsInt();
        return FVioScriptValue::MakeBool(idx >= 0 && static_cast<size_t>(idx) < args[0].AsArray()->size());
    });

    // DataTable K2 natives (cached binary .uasset DataTable row queries)
    auto resolveDataTableDisk = [](const std::string& spec) -> std::string {
        std::error_code ec;
        if (std::filesystem::is_regular_file(spec, ec)) return spec;
        std::string resolved = ResolveContentPackagePathToDisk(spec, ".uasset");
        if (!resolved.empty()) return resolved;
        return {};
    };
    auto loadCachedDataTable = [resolveDataTableDisk](const std::string& spec) -> const FVioDecodedDataTable* {
        static std::mutex dt_mu;
        static std::unordered_map<std::string, FVioDecodedDataTable> dt_cache;
        std::string disk = resolveDataTableDisk(spec);
        if (disk.empty()) return nullptr;
        std::lock_guard<std::mutex> lk(dt_mu);
        auto it = dt_cache.find(disk);
        if (it != dt_cache.end()) return &it->second;
        FVioDecodedDataTable dt;
        if (!ExtractUAssetDataTable(disk, dt)) return nullptr;
        auto [ins, _] = dt_cache.emplace(disk, std::move(dt));
        return &ins->second;
    };
    auto getDtRowNamesFn = [loadCachedDataTable](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty()) return FVioScriptValue::MakeArray();
        const FVioDecodedDataTable* dt = loadCachedDataTable(args[0].AsString().Std());
        if (!dt) return FVioScriptValue::MakeArray();
        std::vector<FVioScriptValue> out;
        out.reserve(dt->rows.size());
        for (const auto& r : dt->rows) out.push_back(FVioScriptValue::MakeString(FString(r.row_name)));
        return FVioScriptValue::MakeArray(std::move(out));
    };
    vm.RegisterNativeFunction("K2_GetDataTableRowNames", getDtRowNamesFn);
    vm.RegisterNativeFunction("GetDataTableRowNames", getDtRowNamesFn);
    auto getDtRowFn = [loadCachedDataTable, resolveDataTableDisk](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeStruct("DataTableRow");
        const std::string spec = args[0].AsString().Std();
        const std::string row_key = args[1].AsString().Std();
        std::unordered_map<std::string, FVioScriptValue> fields;
        fields["RowName"] = FVioScriptValue::MakeString(FString(row_key));
        if (const FVioDecodedDataTable* dt = loadCachedDataTable(spec)) {
            if (const FVioDataTableRow* row = dt->FindRow(row_key)) {
                for (const auto& [k, v] : row->numbers) fields[k] = FVioScriptValue::MakeDouble(v);
                for (const auto& [k, v] : row->strings) fields[k] = FVioScriptValue::MakeString(FString(v));
                for (const auto& [k, v] : row->bools) fields[k] = FVioScriptValue::MakeBool(v);
                if (!row->object_refs.empty()) {
                    std::vector<FVioScriptValue> refs;
                    for (const auto& rf : row->object_refs) refs.push_back(FVioScriptValue::MakeString(FString(rf)));
                    fields["ObjectRefs"] = FVioScriptValue::MakeArray(std::move(refs));
                }
            }
        }
        // Merge rich UE 5.x reflected struct/SoftClass/SoftObject/Map fields from ExtractUAssetDataTableReflectedRows
        std::string disk = resolveDataTableDisk(spec);
        if (!disk.empty()) {
            std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> rrows;
            if (ExtractUAssetDataTableReflectedRows(disk, rrows)) {
                auto rit = rrows.find(row_key);
                if (rit != rrows.end()) {
                    for (const auto& [k, pv] : rit->second) {
                        if (pv.kind == EReflectedValueKind::Bool) fields[k] = FVioScriptValue::MakeBool(pv.bool_val);
                        else if (pv.kind == EReflectedValueKind::Int) fields[k] = FVioScriptValue::MakeInt(pv.int_val);
                        else if (pv.kind == EReflectedValueKind::Float || pv.kind == EReflectedValueKind::Double) fields[k] = FVioScriptValue::MakeDouble(pv.double_val);
                        else if (pv.kind == EReflectedValueKind::Vector) fields[k] = FVioScriptValue::MakeVector(pv.vec_val);
                        else if (!pv.str_val.empty()) fields[k] = FVioScriptValue::MakeString(FString(pv.str_val));
                    }
                }
            }
        }
        return FVioScriptValue::MakeStruct("DataTableRow", std::move(fields));
    };
    vm.RegisterNativeFunction("K2_GetDataTableRow", getDtRowFn);
    vm.RegisterNativeFunction("GetDataTableRow", getDtRowFn);
    vm.RegisterNativeFunction("GetDataTableRowFromName", getDtRowFn);
    vm.RegisterNativeFunction("DoesDataTableRowExist", [loadCachedDataTable](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u) return FVioScriptValue::MakeBool(false);
        const FVioDecodedDataTable* dt = loadCachedDataTable(args[0].AsString().Std());
        return FVioScriptValue::MakeBool(dt && dt->FindRow(args[1].AsString().Std()) != nullptr);
    });

    // Material Parameter Collection (MPC) live Blueprint mutation natives
    vm.RegisterNativeFunction("K2_SetScalarParameterValue", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u) return FVioScriptValue::MakeBool(false);
        std::string col_spec = args[0].AsString().Std();
        Uuid7 cid;
        if (!Uuid7::FromString(col_spec, cid) || !cid.IsValid()) {
            cid = MaterialParameterCollectionRegistry::Get().FindByPath(col_spec);
        }
        if (!cid.IsValid()) return FVioScriptValue::MakeBool(false);
        MaterialParameterCollectionRegistry::Get().SetScalarParameter(cid, args[1].AsString().Std(), static_cast<float>(args[2].AsDouble()));
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_SetVectorParameterValue", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u) return FVioScriptValue::MakeBool(false);
        std::string col_spec = args[0].AsString().Std();
        Uuid7 cid;
        if (!Uuid7::FromString(col_spec, cid) || !cid.IsValid()) {
            cid = MaterialParameterCollectionRegistry::Get().FindByPath(col_spec);
        }
        if (!cid.IsValid()) return FVioScriptValue::MakeBool(false);
        FVector v = args[2].AsVector();
        float w = args.size() >= 4u ? static_cast<float>(args[3].AsDouble()) : 1.0f;
        MaterialParameterCollectionRegistry::Get().SetVectorParameter(cid, args[1].AsString().Std(),
            {static_cast<float>(v.X), static_cast<float>(v.Y), static_cast<float>(v.Z), w});
        return FVioScriptValue::MakeBool(true);
    });

    // InstancedStaticMesh Blueprint spawning natives
    auto addInstanceFn = [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UInstancedStaticMeshComponent* ism = (!args.empty() && args[0].IsObject())
            ? Cast<UInstancedStaticMeshComponent>(args[0].AsObject())
            : nullptr;
        size_t loc_i = ism ? 1u : 0u;
        if (!ism) {
            if (auto* a = Cast<AActor>(ctx)) ism = a->FindComponentByClass<UInstancedStaticMeshComponent>();
            else ism = Cast<UInstancedStaticMeshComponent>(ctx);
        }
        if (!ism) return FVioScriptValue::MakeInt(-1);
        FVector loc = args.size() > loc_i ? args[loc_i].AsVector() : FVector::ZeroVector;
        FRotator rot = FRotator::ZeroRotator;
        if (args.size() > loc_i + 1u && args[loc_i + 1u].IsVector()) {
            FVector rv = args[loc_i + 1u].AsVector();
            rot = FRotator(rv.X, rv.Y, rv.Z);
        }
        FVector scl = (args.size() > loc_i + 2u && args[loc_i + 2u].IsVector()) ? args[loc_i + 2u].AsVector() : FVector::OneVector;
        double z_surf = 0.0;
        if (SampleWorldIslandSurfaceHeight(ism->GetWorld(), loc.X, loc.Y, z_surf) && z_surf > -10.0) {
            loc.Z = z_surf;
        }
        int32 idx = ism->AddInstance(FTransform(rot, loc, scl));
        return FVioScriptValue::MakeInt(static_cast<int64_t>(idx));
    };
    vm.RegisterNativeFunction("K2_AddInstance", addInstanceFn);
    vm.RegisterNativeFunction("K2_AddInstanceWorldSpace", addInstanceFn);
    vm.RegisterNativeFunction("AddInstance", addInstanceFn);
    vm.RegisterNativeFunction("K2_GetPlayerPawn", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        APlayerController* pc = w ? w->GetFirstPlayerController() : nullptr;
        return FVioScriptValue::MakeObject(pc ? pc->GetPawn() : nullptr);
    });
    vm.RegisterNativeFunction("K2_GetPlayerController", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetFirstPlayerController() : nullptr);
    });
    vm.RegisterNativeFunction("K2_GetGameMode", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetAuthGameMode() : nullptr);
    });
    vm.RegisterNativeFunction("K2_GetGameState", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetGameState() : nullptr);
    });
    vm.RegisterNativeFunction("K2_GetWorldDeltaSeconds", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeDouble(w ? static_cast<double>(w->GetDeltaSeconds()) : (1.0 / 60.0));
    });
    vm.RegisterNativeFunction("K2_SetGlobalTimeDilation", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        Uuid7 wid = w ? w->GetObjectId() : Uuid7::Nil();
        double dil = args.empty() ? 1.0 : std::clamp(args[0].AsDouble(), 0.0001, 20.0);
        WorldTimeDilationById()[wid] = dil;
        return FVioScriptValue::MakeDouble(dil);
    });
    vm.RegisterNativeFunction("K2_GetGlobalTimeDilation", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        Uuid7 wid = w ? w->GetObjectId() : Uuid7::Nil();
        auto it = WorldTimeDilationById().find(wid);
        return FVioScriptValue::MakeDouble(it != WorldTimeDilationById().end() ? it->second : 1.0);
    });
    vm.RegisterNativeFunction("K2_PlaySoundAtLocation", [](UObject*, const std::vector<FVioScriptValue>& args) {
        FVector loc = args.size() >= 1u ? args[0].AsVector() : FVector::ZeroVector;
        float vol = args.size() >= 2u ? static_cast<float>(args[1].AsDouble()) : 1.0f;
        std::vector<float> pcm(256, 0.0f);
        Uuid7 id = AudioEngine::Get().PlayPCM3D(pcm, 48000, 1, loc, vol, 1.0f, 1500.0f, false);
        return FVioScriptValue::MakeString(id.ToString().c_str());
    });
    vm.RegisterNativeFunction("K2_PlaySound2D", [](UObject*, const std::vector<FVioScriptValue>& args) {
        float vol = args.size() >= 1u ? static_cast<float>(args[0].AsDouble()) : 1.0f;
        std::vector<float> pcm(256, 0.0f);
        Uuid7 id = AudioEngine::Get().PlayPCM2D(pcm, 48000, 1, vol, 1.0f, false);
        return FVioScriptValue::MakeString(id.ToString().c_str());
    });
    vm.RegisterNativeFunction("K2_SpawnEmitterAtLocation", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeObject(nullptr);
        FVector loc = args.size() >= 1u ? args[0].AsVector() : FVector::ZeroVector;
        AActor* a = w->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
        if (!a) return FVioScriptValue::MakeObject(nullptr);
        auto* p = NewObject<UVioParticleComponent>(a, FName(TEXT("K2Emitter")));
        p->SetWorldLocation(loc);
        p->RegisterComponent();
        return FVioScriptValue::MakeObject(p);
    });
    vm.RegisterNativeFunction("K2_SpawnDecalAtLocation", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeObject(nullptr);
        FVector loc = args.size() >= 1u ? args[0].AsVector() : FVector::ZeroVector;
        FVector sz = args.size() >= 2u ? args[1].AsVector() : FVector(128.0, 256.0, 256.0);
        AActor* a = w->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
        if (!a) return FVioScriptValue::MakeObject(nullptr);
        auto* d = NewObject<UDecalComponent>(a, FName(TEXT("K2Decal")));
        d->SetDecalSize(sz);
        d->SetWorldLocation(loc);
        d->RegisterComponent();
        return FVioScriptValue::MakeObject(d);
    });

    // GAS natives (supporting both UAbilitySystemComponent and UVioAbilitySystemComponent)
    vm.RegisterNativeFunction("K2_GAS_TryActivateAbility", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t id_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!a || args.size() <= id_arg) return FVioScriptValue::MakeBool(false);
        if (auto* vasc = a->FindComponentByClass<UVioAbilitySystemComponent>()) {
            Uuid7 ab_id;
            return FVioScriptValue::MakeBool(Uuid7::FromString(args[id_arg].AsString().Std(), ab_id) &&
                                             ab_id.IsValid() && vasc->TryActivateAbility(ab_id));
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GAS_ApplyGameplayEffect", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t attr_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!a) return FVioScriptValue::MakeBool(false);
        std::string attr = args.size() > attr_arg ? args[attr_arg].AsString().Std() : std::string("Health");
        float delta = args.size() > attr_arg + 1u ? static_cast<float>(args[attr_arg + 1u].AsDouble()) : 0.0f;
        if (auto* asc = a->FindComponentByClass<UAbilitySystemComponent>()) {
            auto* eff = NewObject<UGameplayEffect>(a, FName(TEXT("K2Effect")));
            eff->DurationPolicy = EGameplayEffectDurationType::Instant;
            FGameplayModifierInfo mod;
            mod.AttributeName = FName(attr.c_str());
            mod.ModifierOp = EGameplayModOp::Additive;
            mod.Magnitude = delta;
            eff->Modifiers.Add(mod);
            return FVioScriptValue::MakeBool(asc->ApplyGameplayEffectToSelf(eff).IsValid());
        }
        if (auto* vasc = a->FindComponentByClass<UVioAbilitySystemComponent>()) {
            Uuid7 attr_id;
            FVioGameplayEffect eff;
            eff.DurationPolicy = EVioEffectDuration::Instant;
            if (Uuid7::FromString(attr, attr_id) && attr_id.IsValid()) {
                eff.Modifiers.Add(FVioAttributeModifier{attr_id, EVioModifierOp::Additive, delta});
            }
            return FVioScriptValue::MakeBool(vasc->ApplyEffect(eff).IsValid());
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GAS_GetAttributeValue", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t attr_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!a || args.size() <= attr_arg) return FVioScriptValue::MakeDouble(0.0);
        std::string attr = args[attr_arg].AsString().Std();
        if (auto* asc = a->FindComponentByClass<UAbilitySystemComponent>()) {
            return FVioScriptValue::MakeDouble(static_cast<double>(asc->GetNumericAttribute(FName(attr.c_str()))));
        }
        if (auto* vasc = a->FindComponentByClass<UVioAbilitySystemComponent>()) {
            if (auto* set = vasc->GetAttributeSet()) {
                Uuid7 attr_id;
                if (Uuid7::FromString(attr, attr_id) && attr_id.IsValid()) {
                    return FVioScriptValue::MakeDouble(static_cast<double>(set->GetCurrentValue(attr_id)));
                }
            }
        }
        return FVioScriptValue::MakeDouble(0.0);
    });
    vm.RegisterNativeFunction("K2_GAS_SetAttributeValue", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t attr_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!a || args.size() <= attr_arg + 1u) return FVioScriptValue::MakeBool(false);
        std::string attr = args[attr_arg].AsString().Std();
        float val = static_cast<float>(args[attr_arg + 1u].AsDouble());
        if (auto* asc = a->FindComponentByClass<UAbilitySystemComponent>()) {
            asc->SetNumericAttributeBase(FName(attr.c_str()), val);
            return FVioScriptValue::MakeBool(true);
        }
        if (auto* vasc = a->FindComponentByClass<UVioAbilitySystemComponent>()) {
            if (auto* set = vasc->GetOrCreateAttributeSet()) {
                Uuid7 attr_id;
                if (Uuid7::FromString(attr, attr_id) && attr_id.IsValid()) {
                    set->SetBaseValue(attr_id, val);
                    return FVioScriptValue::MakeBool(true);
                }
            }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GAS_AddGameplayTag", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t tag_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!a || args.size() <= tag_arg) return FVioScriptValue::MakeBool(false);
        FGameplayTag tag = FGameplayTag::RequestTag(args[tag_arg].AsString());
        if (auto* asc = a->FindComponentByClass<UAbilitySystemComponent>()) {
            asc->OwnedTags.AddTag(tag);
            return FVioScriptValue::MakeBool(true);
        }
        if (auto* vasc = a->FindComponentByClass<UVioAbilitySystemComponent>()) {
            vasc->AddLooseTag(tag);
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_GAS_HasGameplayTag", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t tag_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!a || args.size() <= tag_arg) return FVioScriptValue::MakeBool(false);
        FGameplayTag tag = FGameplayTag::RequestTag(args[tag_arg].AsString());
        if (auto* asc = a->FindComponentByClass<UAbilitySystemComponent>()) {
            return FVioScriptValue::MakeBool(asc->OwnedTags.HasTag(tag));
        }
        if (auto* vasc = a->FindComponentByClass<UVioAbilitySystemComponent>()) {
            return FVioScriptValue::MakeBool(vasc->HasMatchingTag(tag));
        }
        return FVioScriptValue::MakeBool(false);
    });

    // UI natives
    auto createWidgetFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        APlayerController* pc = w ? w->GetFirstPlayerController() : nullptr;
        std::string wspec;
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) {
                std::string s = a.AsString().Std();
                if (s.rfind("/Script/", 0) == 0) continue;
                if (s.find('/') != std::string::npos || std::filesystem::is_regular_file(s)) {
                    wspec = std::move(s);
                    break;
                }
            }
        }
        if (wspec.empty() && !args.empty() && args[0].IsString()) wspec = args[0].AsString().Std();
        UUserWidget* uw = nullptr;
        std::string disk;
        if (!wspec.empty()) {
            disk = ResolveContentPackagePathToDisk(wspec, ".uasset");
            if (!disk.empty()) {
                ExtractUAssetWidgetBlueprint(disk, uw);
            }
        }
        if (!uw) uw = CreateWidget<UUserWidget>(pc);
        if (w && !uw->OuterPrivate) uw->OuterPrivate = w;
        if (pc && !uw->OwningPlayer) uw->OwningPlayer = pc;
        if (!wspec.empty()) uw->NamePrivate = FName(wspec.c_str());
        if (!disk.empty()) {
            uw->BlueprintAsset = LoadBlueprintAssetRuntime(disk);
            BindUserWidgetEventsToBlueprint(uw, disk);
        }
        return FVioScriptValue::MakeObject(uw);
    };
    vm.RegisterNativeFunction("K2_UI_CreateWidget", createWidgetFn);
    vm.RegisterNativeFunction("K2_CreateWidget", createWidgetFn);
    vm.RegisterNativeFunction("CreateWidget", createWidgetFn);
    vm.RegisterNativeFunction("Create", createWidgetFn);
    auto addToViewportFn = [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UUserWidget* uw = (!args.empty() && args[0].IsObject()) ? Cast<UUserWidget>(args[0].AsObject()) : Cast<UUserWidget>(ctx);
        int32 z = (args.size() >= 2u) ? static_cast<int32>(args[1].AsInt())
                                      : ((args.size() == 1u && !args[0].IsObject()) ? static_cast<int32>(args[0].AsInt()) : 0);
        if (!uw) return FVioScriptValue::MakeBool(false);
        uw->AddToViewport(z);
        if (uw->BlueprintAsset) {
            RegisterBlueprintRuntimeNatives();
            auto& lvm = VioScriptVM::Get();
            lvm.SetTolerantUnknownCalls(true);
            for (const char* cname : {"PreConstruct", "Construct", "NativeConstruct", "BP_OnActivated"}) {
                auto fit = uw->BlueprintAsset->functions.find(cname);
                if (fit != uw->BlueprintAsset->functions.end()) fit->second.ExecuteOnVM(uw);
            }
            lvm.SetTolerantUnknownCalls(false);
        }
        return FVioScriptValue::MakeBool(true);
    };
    vm.RegisterNativeFunction("K2_UI_AddToViewport", addToViewportFn);
    vm.RegisterNativeFunction("K2_AddToViewport", addToViewportFn);
    vm.RegisterNativeFunction("AddToViewport", addToViewportFn);

    // CommonUI / ActivatableWidgetStack PushWidget / AddWidget & OpenLevel / InputMode natives
    auto pushWidgetFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        APlayerController* pc = w ? w->GetFirstPlayerController() : nullptr;
        UUserWidget* uw = nullptr;
        std::string wspec;
        for (const auto& a : args) {
            if (a.IsObject()) {
                if (auto* wg = Cast<UUserWidget>(a.AsObject())) { uw = wg; break; }
            } else if (a.IsString() && !a.AsString().IsEmpty()) {
                std::string s = a.AsString().Std();
                if (s.rfind("/Script/", 0) != 0) wspec = std::move(s);
            }
        }
        std::string disk;
        if (!uw && !wspec.empty()) {
            disk = ResolveContentPackagePathToDisk(wspec, ".uasset");
            if (!disk.empty()) {
                ExtractUAssetWidgetBlueprint(disk, uw);
            }
            if (!uw) uw = LoadObject<UUserWidget>(nullptr, wspec.c_str());
        }
        if (!uw) uw = Cast<UUserWidget>(ctx);
        if (!uw) return FVioScriptValue::MakeObject(nullptr);
        if (w && !uw->OuterPrivate) uw->OuterPrivate = w;
        if (pc && !uw->OwningPlayer) uw->OwningPlayer = pc;
        if (!wspec.empty() && uw->NamePrivate.ToString().IsEmpty()) uw->NamePrivate = FName(wspec.c_str());
        if (!disk.empty()) {
            uw->BlueprintAsset = LoadBlueprintAssetRuntime(disk);
            BindUserWidgetEventsToBlueprint(uw, disk);
        }
        if (!uw->IsInViewport()) uw->AddToViewport(10);
        if (uw->BlueprintAsset) {
            RegisterBlueprintRuntimeNatives();
            auto& lvm = VioScriptVM::Get();
            lvm.SetTolerantUnknownCalls(true);
            for (const char* cname : {"Construct", "NativeConstruct", "BP_OnActivated"}) {
                auto fit = uw->BlueprintAsset->functions.find(cname);
                if (fit != uw->BlueprintAsset->functions.end()) fit->second.ExecuteOnVM(uw);
            }
            lvm.SetTolerantUnknownCalls(false);
        }
        return FVioScriptValue::MakeObject(uw);
    };
    vm.RegisterNativeFunction("AddWidget", pushWidgetFn);
    vm.RegisterNativeFunction("BP_AddWidget", pushWidgetFn);
    vm.RegisterNativeFunction("PushWidget", pushWidgetFn);
    vm.RegisterNativeFunction("PushContentToLayer", pushWidgetFn);
    vm.RegisterNativeFunction("PushContentToLayerForPlayer", pushWidgetFn);

    auto openLevelFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        std::string target;
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) {
                std::string s = a.AsString().Std();
                if (s != "None" && s != "true" && s != "false") {
                    target = std::move(s);
                    break;
                }
            }
        }
        if (target.empty()) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(RequestOpenLevel(w, target));
    };
    vm.RegisterNativeFunction("OpenLevel", openLevelFn);
    vm.RegisterNativeFunction("K2_OpenLevel", openLevelFn);
    vm.RegisterNativeFunction("OpenLevelBySoftObjectPtr", openLevelFn);
    vm.RegisterNativeFunction("OpenLevelByName", openLevelFn);
    vm.RegisterNativeFunction("ServerTravel", openLevelFn);

    vm.RegisterNativeFunction("GetGameInstance", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetGameInstance() : nullptr);
    });
    vm.RegisterNativeFunction("GetGameMode", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->AuthorityGameMode : nullptr);
    });
    vm.RegisterNativeFunction("GetPlayerController", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetFirstPlayerController() : nullptr);
    });
    vm.RegisterNativeFunction("GetPlayerPawn", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        APlayerController* pc = w ? w->GetFirstPlayerController() : nullptr;
        return FVioScriptValue::MakeObject(pc ? pc->GetPawn() : nullptr);
    });
    auto resolvePc = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) -> APlayerController* {
        if (auto* c = Cast<APlayerController>(ctx)) return c;
        for (const auto& a : args) {
            if (a.IsObject()) {
                if (auto* c = Cast<APlayerController>(a.AsObject())) return c;
            }
        }
        UWorld* w = resolveWorld(ctx);
        return w ? w->GetFirstPlayerController() : nullptr;
    };
    vm.RegisterNativeFunction("SetInputMode_GameOnly", [resolvePc](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        APlayerController* pc = resolvePc(ctx, args);
        if (!pc) return FVioScriptValue::MakeBool(false);
        pc->SetShowMouseCursor(false);
        VioScriptVM::Get().SetDynamicProperty(pc->ObjectId, "InputMode", FVioScriptValue::MakeString("GameOnly"));
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("SetInputMode_UIOnly", [resolvePc](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        APlayerController* pc = resolvePc(ctx, args);
        if (!pc) return FVioScriptValue::MakeBool(false);
        pc->SetShowMouseCursor(true);
        VioScriptVM::Get().SetDynamicProperty(pc->ObjectId, "InputMode", FVioScriptValue::MakeString("UIOnly"));
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("SetInputMode_GameAndUI", [resolvePc](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        APlayerController* pc = resolvePc(ctx, args);
        if (!pc) return FVioScriptValue::MakeBool(false);
        pc->SetShowMouseCursor(true);
        VioScriptVM::Get().SetDynamicProperty(pc->ObjectId, "InputMode", FVioScriptValue::MakeString("GameAndUI"));
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("SetShowMouseCursor", [resolvePc](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        APlayerController* pc = resolvePc(ctx, args);
        if (!pc) return FVioScriptValue::MakeBool(false);
        bool show = true;
        for (const auto& a : args) {
            if (a.IsBool() || a.IsNumeric()) { show = a.AsBool(); break; }
        }
        pc->SetShowMouseCursor(show);
        return FVioScriptValue::MakeBool(true);
    });

    vm.RegisterNativeFunction("SpawnAIFromClass", [spawnActorFromClassFn, resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        // SpawnAIFromClass(WorldContext, PawnClass, BehaviorTree, Location, Rotation, ...)
        std::string pawn_cls;
        std::string bt_path;
        std::vector<FVioScriptValue> fwd;
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) {
                std::string s = a.AsString().Std();
                if (pawn_cls.empty()) { pawn_cls = s; fwd.push_back(a); }
                else if (bt_path.empty() && (s.find("BT_") != std::string::npos || s.find("BehaviorTree") != std::string::npos)) { bt_path = s; }
            }
        }
        for (const auto& a : args) {
            if (a.IsVector()) { fwd.push_back(a); if (fwd.size() >= 3u) break; }
        }
        FVioScriptValue spawned = spawnActorFromClassFn(ctx, fwd);
        if (auto* pawn = Cast<APawn>(spawned.AsObject())) {
            if (UWorld* w = resolveWorld(ctx)) {
                auto* aic = Cast<AAIController>(pawn->Controller);
                if (!aic) {
                    aic = w->SpawnActor<AAIController>(pawn->GetActorLocation(), pawn->GetActorRotation());
                    if (aic) aic->Possess(pawn);
                }
                if (aic && !bt_path.empty()) {
                    if (UBehaviorTree* bt = LoadBehaviorTreeFromUAsset(aic, bt_path)) {
                        aic->RunBehaviorTree(bt);
                    }
                }
            }
        }
        return spawned;
    });

    auto randomReachableFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        FVector origin = FVector::ZeroVector;
        double rad = 800.0;
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i].IsVector() && i <= 1u) origin = args[i].AsVector();
            else if ((args[i].IsInt() || args[i].IsDouble()) && args[i].AsDouble() > 1.0) rad = args[i].AsDouble();
        }
        // When a sculpted UVioDynamicMeshComponent island exists in the world, sample directly onto its walkable top surface!
        if (UWorld* w = resolveWorld(ctx)) {
            std::vector<FVector> candidates;
            for (AActor* a : w->Actors) {
                if (!::IsValid(a)) continue;
                if (auto* dm = a->FindComponentByClass<UVioDynamicMeshComponent>()) {
                    const FTransform dxf = dm->GetComponentTransform();
                    const int32 nv = dm->Positions.Num();
                    const int32 stride = std::max(1, nv / 512);
                    double min_z = 1e30, max_z = -1e30;
                    for (int32 vi = 0; vi < nv; vi += stride) {
                        double wz = dxf.TransformPosition(dm->Positions[vi]).Z;
                        if (wz < min_z) min_z = wz;
                        if (wz > max_z) max_z = wz;
                    }
                    const double top_z_thresh = (max_z > min_z + 1.0) ? (min_z + 0.55 * (max_z - min_z)) : (min_z - 1.0);
                    const double eff_rad = std::max(rad, 2200.0);
                    for (int32 vi = 0; vi < nv; vi += stride) {
                        FVector wp = dxf.TransformPosition(dm->Positions[vi]);
                        FVector wn = dm->Normals.IsValidIndex(vi) ? dm->Normals[vi] : FVector::UpVector;
                        if (wn.Z > 0.5 && wp.Z >= top_z_thresh) {
                            const double dx = wp.X - origin.X;
                            const double dy = wp.Y - origin.Y;
                            if (dx * dx + dy * dy <= eff_rad * eff_rad) {
                                candidates.push_back(wp);
                            }
                        }
                    }
                }
            }
            if (!candidates.empty()) {
                std::uniform_int_distribution<size_t> pick(0, candidates.size() - 1u);
                return FVioScriptValue::MakeVector(candidates[pick(ScriptRng())]);
            }
        }
        std::uniform_real_distribution<double> da(0.0, 2.0 * kPi);
        std::uniform_real_distribution<double> dr(0.15, 0.95);
        double ang = da(ScriptRng());
        double r = std::sqrt(dr(ScriptRng())) * rad;
        return FVioScriptValue::MakeVector(origin + FVector(std::cos(ang) * r, std::sin(ang) * r, 0.0));
    };
    vm.RegisterNativeFunction("K2_GetRandomReachablePointInRadius", randomReachableFn);
    vm.RegisterNativeFunction("K2_GetRandomLocationInNavigableRadius", randomReachableFn);

    vm.RegisterNativeFunction("GetNavigationSystem", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? UNavigationSystemV1::GetCurrent(w) : nullptr);
    });
    vm.RegisterNativeFunction("IsNavigationBeingBuilt", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("IsNavigationBeingBuiltOrLocked", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(false);
    });
    auto rebuildNavFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        if (!w) return FVioScriptValue::MakeBool(false);
        if (auto* nav = UNavigationSystemV1::GetCurrent(w)) {
            FBox b;
            for (USceneComponent* sc : w->SceneComponents) {
                if (auto* dm = Cast<UVioDynamicMeshComponent>(sc); dm && dm->bBoundsValid) {
                    b += dm->Bounds.GetBox();
                }
            }
            if (b.IsValid) {
                FNavMeshConfig ncfg{};
                ncfg.BoundsMin = b.Min - FVector(200.0, 200.0, 200.0);
                ncfg.BoundsMax = b.Max + FVector(200.0, 200.0, 400.0);
                ncfg.CellSize = 150.0;
                nav->BuildNavMesh(w, ncfg);
            }
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    };
    vm.RegisterNativeFunction("UpdateNavigationBounds", rebuildNavFn);
    vm.RegisterNativeFunction("AddDirtyArea", rebuildNavFn);

    auto addIsmCompFn = [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        if (!a) return FVioScriptValue::MakeObject(nullptr);
        bool want_ism = true;
        if (!args.empty() && args[0].IsString()) {
            std::string s = LowerCopy(args[0].AsString().Std());
            if (!s.empty() && s.find("instanced") == std::string::npos && s.find("ism") == std::string::npos &&
                s.find("staticmesh") != std::string::npos) {
                want_ism = false;
            }
        }
        if (want_ism) {
            auto* ismc = NewObject<UInstancedStaticMeshComponent>(a, FName(TEXT("BP_ISM")));
            if (!a->RootComponent) a->SetRootComponent(ismc);
            else ismc->SetupAttachment(a->RootComponent);
            ismc->RegisterComponent();
            return FVioScriptValue::MakeObject(ismc);
        }
        auto* smc = NewObject<UStaticMeshComponent>(a, FName(TEXT("BP_SMC")));
        if (!a->RootComponent) a->SetRootComponent(smc);
        else smc->SetupAttachment(a->RootComponent);
        smc->RegisterComponent();
        return FVioScriptValue::MakeObject(smc);
    };
    vm.RegisterNativeFunction("AddInstancedStaticMeshComponent", addIsmCompFn);
    vm.RegisterNativeFunction("NODE_AddInstancedStaticMeshComponent", addIsmCompFn);
    vm.RegisterNativeFunction("AddComponent", addIsmCompFn);
    vm.RegisterNativeFunction("AddComponentByClass", addIsmCompFn);
    auto addIsmInstanceFn = [extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UInstancedStaticMeshComponent* ismc = nullptr;
        FVector loc = FVector::ZeroVector;
        FRotator rot = FRotator::ZeroRotator;
        FVector scl = FVector::OneVector;
        for (const auto& a : args) {
            if (a.IsObject()) {
                if (auto* c = Cast<UInstancedStaticMeshComponent>(a.AsObject())) ismc = c;
                else if (auto* act = Cast<AActor>(a.AsObject())) ismc = act->FindComponentByClass<UInstancedStaticMeshComponent>();
            } else if (a.IsArray() || a.IsVector()) {
                extractTransformArg(a, loc, rot, scl);
            }
        }
        if (!ismc) {
            if (auto* c = Cast<UInstancedStaticMeshComponent>(ctx)) ismc = c;
            else if (auto* act = Cast<AActor>(ctx)) ismc = act->FindComponentByClass<UInstancedStaticMeshComponent>();
        }
        if (!ismc) return FVioScriptValue::MakeInt(-1);
        double z_surf = 0.0;
        if (SampleWorldIslandSurfaceHeight(ismc->GetWorld(), loc.X, loc.Y, z_surf) && z_surf > -10.0) {
            loc.Z = z_surf;
        }
        return FVioScriptValue::MakeInt(ismc->AddInstance(FTransform(rot, loc, scl)));
    };
    vm.RegisterNativeFunction("AddInstance", addIsmInstanceFn);
    vm.RegisterNativeFunction("AddInstanceWorldSpace", addIsmInstanceFn);
    vm.RegisterNativeFunction("UpdateInstanceTransform", [extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UInstancedStaticMeshComponent* ismc = Cast<UInstancedStaticMeshComponent>(ctx);
        int32 idx = 0;
        FVector loc = FVector::ZeroVector; FRotator rot = FRotator::ZeroRotator; FVector scl = FVector::OneVector;
        for (const auto& a : args) {
            if (a.IsObject()) { if (auto* c = Cast<UInstancedStaticMeshComponent>(a.AsObject())) ismc = c; }
            else if (a.IsInt()) idx = static_cast<int32>(a.AsInt());
            else if (a.IsArray() || a.IsVector()) extractTransformArg(a, loc, rot, scl);
        }
        if (!ismc && Cast<AActor>(ctx)) ismc = Cast<AActor>(ctx)->FindComponentByClass<UInstancedStaticMeshComponent>();
        if (!ismc || idx < 0 || idx >= ismc->GetInstanceCount()) return FVioScriptValue::MakeBool(false);
        ismc->UpdateInstanceTransform(idx, FTransform(rot, loc, scl));
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("ClearInstances", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UInstancedStaticMeshComponent* ismc = (!args.empty() && args[0].IsObject()) ? Cast<UInstancedStaticMeshComponent>(args[0].AsObject()) : Cast<UInstancedStaticMeshComponent>(ctx);
        if (!ismc && Cast<AActor>(ctx)) ismc = Cast<AActor>(ctx)->FindComponentByClass<UInstancedStaticMeshComponent>();
        if (ismc) ismc->ClearInstances();
        return FVioScriptValue::MakeBool(ismc != nullptr);
    });
    vm.RegisterNativeFunction("GetInstanceCount", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UInstancedStaticMeshComponent* ismc = (!args.empty() && args[0].IsObject()) ? Cast<UInstancedStaticMeshComponent>(args[0].AsObject()) : Cast<UInstancedStaticMeshComponent>(ctx);
        if (!ismc && Cast<AActor>(ctx)) ismc = Cast<AActor>(ctx)->FindComponentByClass<UInstancedStaticMeshComponent>();
        return FVioScriptValue::MakeInt(ismc ? ismc->GetInstanceCount() : 0);
    });

    vm.RegisterNativeFunction("K2_SetTimerDelegate", [resolveWorld, resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        UWorld* w = resolveWorld(ctx);
        float sec = 0.05f;
        bool loop = false;
        std::string fn;
        for (const auto& arg : args) {
            if (arg.IsBool()) {
                loop = arg.AsBool();
            } else if ((arg.IsInt() || arg.IsDouble()) && arg.AsDouble() > 0.0) {
                sec = static_cast<float>(arg.AsDouble());
            } else if (arg.IsString() && !arg.AsString().IsEmpty()) {
                fn = arg.AsString().Std();
            } else if (arg.IsArray() && arg.AsArray()) {
                for (const auto& elem : *arg.AsArray()) {
                    if (elem.IsObject() && Cast<AActor>(elem.AsObject())) a = Cast<AActor>(elem.AsObject());
                    else if (elem.IsString() && !elem.AsString().IsEmpty()) fn = elem.AsString().Std();
                }
            } else if (arg.IsStruct() && arg.AsMap()) {
                for (const auto& [sk, sv] : *arg.AsMap()) {
                    if (sv.IsObject() && Cast<AActor>(sv.AsObject())) a = Cast<AActor>(sv.AsObject());
                    else if (sv.IsString() && !sv.AsString().IsEmpty() && fn.empty()) fn = sv.AsString().Std();
                }
            }
        }
        if (a && !fn.empty()) {
            if (loop && w) {
                Uuid7 aid = a->ObjectId;
                FTimerHandle handle;
                w->GetTimerManager().SetTimer(handle, [aid, fn, resolveRuntimeForActor]() {
                    if (auto* act = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid))) {
                        if (auto* rt = resolveRuntimeForActor(act)) rt->CallFunction(fn);
                    }
                }, std::max(0.01f, sec), true);
                Uuid7 hid = handle.TimerId.IsValid() ? handle.TimerId : Uuid7::New();
                ScriptTimersById()[hid] = handle;
                return FVioScriptValue::MakeString(hid.ToString().c_str());
            }
            if (auto* rt = resolveRuntimeForActor(a)) {
                return FVioScriptValue::MakeString(rt->ScheduleDelay(sec, fn).ToString().c_str());
            }
        }
        return FVioScriptValue::MakeString(Uuid7::New().ToString().c_str());
    });
    auto lookupScriptTimer = [](const std::vector<FVioScriptValue>& args, FTimerHandle& out_h) -> bool {
        for (const auto& a : args) {
            std::string s;
            if (a.IsString() && !a.AsString().IsEmpty()) {
                s = a.AsString().Std();
            } else if (a.IsStruct() && a.AsMap()) {
                for (const auto& [k, v] : *a.AsMap()) {
                    if (v.IsString() && !v.AsString().IsEmpty()) { s = v.AsString().Std(); break; }
                }
            }
            if (!s.empty()) {
                Uuid7 tid{};
                if (Uuid7::FromString(s, tid) && tid.IsValid()) {
                    auto it = ScriptTimersById().find(tid);
                    if (it != ScriptTimersById().end()) { out_h = it->second; return true; }
                    out_h.TimerId = tid;
                    return true;
                }
            }
        }
        return false;
    };
    vm.RegisterNativeFunction("K2_PauseTimerHandle", [resolveWorld, lookupScriptTimer](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        FTimerHandle h;
        if (!w || !lookupScriptTimer(args, h)) return FVioScriptValue::MakeBool(false);
        w->GetTimerManager().PauseTimer(h);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("K2_UnPauseTimerHandle", [resolveWorld, lookupScriptTimer](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        FTimerHandle h;
        if (!w || !lookupScriptTimer(args, h)) return FVioScriptValue::MakeBool(false);
        w->GetTimerManager().UnPauseTimer(h);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("SetStaticMesh", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UStaticMeshComponent* smc = Cast<UStaticMeshComponent>(ctx);
        std::string mesh_path;
        UStaticMesh* mesh_obj = nullptr;
        for (const auto& a : args) {
            if (!smc && a.IsObject()) {
                if (auto* c = Cast<UStaticMeshComponent>(a.AsObject())) { smc = c; continue; }
            }
            if (!mesh_obj && a.IsObject()) {
                if (auto* m = Cast<UStaticMesh>(a.AsObject())) { mesh_obj = m; continue; }
            }
            if (mesh_path.empty() && a.IsString() && !a.AsString().IsEmpty()) {
                mesh_path = a.AsString().Std();
            }
        }
        if (!mesh_obj && !mesh_path.empty()) {
            mesh_obj = LoadObject<UStaticMesh>(nullptr, mesh_path.c_str());
        }
        if (smc && mesh_obj) {
            smc->SetStaticMesh(mesh_obj);
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    auto removeFromParentFn = [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UUserWidget* uw = (!args.empty() && args[0].IsObject()) ? Cast<UUserWidget>(args[0].AsObject()) : Cast<UUserWidget>(ctx);
        if (!uw) return FVioScriptValue::MakeBool(false);
        uw->RemoveFromParent();
        return FVioScriptValue::MakeBool(true);
    };
    vm.RegisterNativeFunction("K2_UI_RemoveFromParent", removeFromParentFn);
    vm.RegisterNativeFunction("K2_RemoveFromParent", removeFromParentFn);
    vm.RegisterNativeFunction("RemoveFromParent", removeFromParentFn);
    vm.RegisterNativeFunction("K2_UI_SetText", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UUserWidget* uw = (!args.empty() && args[0].IsObject()) ? Cast<UUserWidget>(args[0].AsObject()) : Cast<UUserWidget>(ctx);
        size_t key_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!uw || args.size() <= key_arg + 1u) return FVioScriptValue::MakeBool(false);
        std::string key = args[key_arg].AsString().Std();
        Uuid7 wid;
        std::shared_ptr<FVioWidget> w = (Uuid7::FromString(key, wid) && wid.IsValid())
            ? uw->FindWidgetById(wid) : uw->FindWidgetByName(key);
        if (auto* tb = dynamic_cast<FVioTextBlock*>(w.get())) {
            tb->SetText(args[key_arg + 1u].AsString());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("K2_UI_SetProgressBarPercent", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UUserWidget* uw = (!args.empty() && args[0].IsObject()) ? Cast<UUserWidget>(args[0].AsObject()) : Cast<UUserWidget>(ctx);
        size_t key_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!uw || args.size() <= key_arg + 1u) return FVioScriptValue::MakeBool(false);
        std::string key = args[key_arg].AsString().Std();
        Uuid7 wid;
        std::shared_ptr<FVioWidget> w = (Uuid7::FromString(key, wid) && wid.IsValid())
            ? uw->FindWidgetById(wid) : uw->FindWidgetByName(key);
        if (auto* pb = dynamic_cast<FVioProgressBar*>(w.get())) {
            pb->SetPercent(static_cast<float>(args[key_arg + 1u].AsDouble()));
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });

    // AI natives
    vm.RegisterNativeFunction("K2_AI_MoveToLocation", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AAIController* aic = (!args.empty() && args[0].IsObject()) ? Cast<AAIController>(args[0].AsObject()) : Cast<AAIController>(ctx);
        size_t loc_arg = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!aic) {
            if (auto* p = Cast<APawn>(ctx)) aic = Cast<AAIController>(p->Controller);
        }
        if (!aic || args.size() <= loc_arg) return FVioScriptValue::MakeBool(false);
        float accept = args.size() > loc_arg + 1u ? static_cast<float>(args[loc_arg + 1u].AsDouble()) : 25.0f;
        return FVioScriptValue::MakeBool(aic->MoveToLocation(args[loc_arg].AsVector(), accept));
    });
    vm.RegisterNativeFunction("K2_AI_GetBlackboardValue", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = nullptr;
        size_t key_arg = 0u;
        if (!args.empty() && args[0].IsObject()) {
            bb = Cast<UBlackboardComponent>(args[0].AsObject());
            if (!bb) {
                if (auto* aic = Cast<AAIController>(args[0].AsObject())) bb = aic->GetBlackboardComponent();
                else if (auto* a = Cast<AActor>(args[0].AsObject())) bb = a->FindComponentByClass<UBlackboardComponent>();
            }
            key_arg = 1u;
        } else {
            if (auto* aic = Cast<AAIController>(ctx)) bb = aic->GetBlackboardComponent();
            else if (auto* a = Cast<AActor>(ctx)) bb = a->FindComponentByClass<UBlackboardComponent>();
        }
        if (!bb || args.size() <= key_arg) return FVioScriptValue::Void();
        FName key(args[key_arg].AsString());
        if (!bb->HasKey(key)) return FVioScriptValue::Void();
        if (UObject* obj = bb->GetValueAsObject(key)) return FVioScriptValue::MakeObject(obj);
        FString s = bb->GetValueAsString(key);
        if (!s.IsEmpty()) return FVioScriptValue::MakeString(s);
        return FVioScriptValue::MakeDouble(static_cast<double>(bb->GetValueAsFloat(key)));
    });
    vm.RegisterNativeFunction("K2_AI_SetBlackboardValue", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = nullptr;
        size_t key_arg = 0u;
        if (!args.empty() && args[0].IsObject()) {
            bb = Cast<UBlackboardComponent>(args[0].AsObject());
            if (!bb) {
                if (auto* aic = Cast<AAIController>(args[0].AsObject())) bb = aic->GetBlackboardComponent();
                else if (auto* a = Cast<AActor>(args[0].AsObject())) bb = a->FindComponentByClass<UBlackboardComponent>();
            }
            key_arg = 1u;
        } else {
            if (auto* aic = Cast<AAIController>(ctx)) bb = aic->GetBlackboardComponent();
            else if (auto* a = Cast<AActor>(ctx)) bb = a->FindComponentByClass<UBlackboardComponent>();
        }
        if (!bb || args.size() <= key_arg + 1u) return FVioScriptValue::MakeBool(false);
        FName key(args[key_arg].AsString());
        const FVioScriptValue& val = args[key_arg + 1u];
        if (val.IsBool())        bb->SetValueAsBool(key, val.AsBool());
        else if (val.IsInt())    bb->SetValueAsInt(key, static_cast<int32>(val.AsInt()));
        else if (val.IsDouble()) bb->SetValueAsFloat(key, static_cast<float>(val.AsDouble()));
        else if (val.IsString()) bb->SetValueAsString(key, val.AsString());
        else if (val.IsVector()) bb->SetValueAsVector(key, val.AsVector());
        else if (val.IsObject()) bb->SetValueAsObject(key, val.AsObject());
        return FVioScriptValue::MakeBool(true);
    });

    // Standard UE 5.x AIController, BehaviorTree, Blackboard, NavMesh, SoftClass & RTS Cursor natives
    auto resolveAicFn = [](UObject* ctx, const std::vector<FVioScriptValue>& args) -> AAIController* {
        for (const auto& a : args) {
            if (!a.IsObject()) continue;
            if (auto* c = Cast<AAIController>(a.AsObject())) return c;
            if (auto* p = Cast<APawn>(a.AsObject())) {
                if (auto* c = Cast<AAIController>(p->Controller)) return c;
            }
        }
        if (auto* c = Cast<AAIController>(ctx)) return c;
        if (auto* p = Cast<APawn>(ctx)) return Cast<AAIController>(p->Controller);
        return nullptr;
    };
    auto resolveBbFn = [resolveAicFn](UObject* ctx, const std::vector<FVioScriptValue>& args) -> UBlackboardComponent* {
        for (const auto& a : args) {
            if (!a.IsObject()) continue;
            if (auto* b = Cast<UBlackboardComponent>(a.AsObject())) return b;
            if (auto* c = Cast<AAIController>(a.AsObject())) return c->GetBlackboardComponent();
            if (auto* p = Cast<APawn>(a.AsObject())) {
                if (auto* c = Cast<AAIController>(p->Controller)) return c->GetBlackboardComponent();
            }
            if (auto* act = Cast<AActor>(a.AsObject())) {
                if (auto* b = act->FindComponentByClass<UBlackboardComponent>()) return b;
            }
        }
        if (auto* b = Cast<UBlackboardComponent>(ctx)) return b;
        if (auto* c = resolveAicFn(ctx, {})) return c->GetBlackboardComponent();
        if (auto* act = Cast<AActor>(ctx)) return act->FindComponentByClass<UBlackboardComponent>();
        return nullptr;
    };
    vm.RegisterNativeFunction("GetAIController", [resolveAicFn](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeObject(resolveAicFn(ctx, args));
    });
    vm.RegisterNativeFunction("GetBlackboard", [resolveBbFn](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        return FVioScriptValue::MakeObject(resolveBbFn(ctx, args));
    });
    vm.RegisterNativeFunction("RunBehaviorTree", [resolveAicFn](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AAIController* aic = resolveAicFn(ctx, args);
        if (!aic) return FVioScriptValue::MakeBool(false);
        for (const auto& a : args) {
            if (a.IsObject()) {
                if (auto* bt = Cast<UBehaviorTree>(a.AsObject())) return FVioScriptValue::MakeBool(aic->RunBehaviorTree(bt));
            } else if (a.IsString() && !a.AsString().IsEmpty()) {
                if (UBehaviorTree* bt = LoadBehaviorTreeFromUAsset(aic, a.AsString().Std())) {
                    return FVioScriptValue::MakeBool(aic->RunBehaviorTree(bt));
                }
            }
        }
        return FVioScriptValue::MakeBool(false);
    });
    auto aiMoveToFn = [resolveAicFn, resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AAIController* aic = resolveAicFn(ctx, args);
        AActor* mover = aic ? static_cast<AActor*>(aic->GetPawn()) : Cast<AActor>(ctx);
        if (!mover) {
            for (const auto& a : args) {
                if (a.IsObject()) {
                    if (auto* p = Cast<APawn>(a.AsObject())) { mover = p; break; }
                }
            }
        }
        if (!mover && !args.empty() && args[0].IsObject()) {
            if (auto* act = Cast<AActor>(args[0].AsObject())) {
                if (args.size() >= 2u && (args[1].IsVector() || args[1].IsObject())) {
                    mover = act;
                }
            }
        }
        FVector dest = FVector::ZeroVector;
        bool has_dest = false;
        AActor* goal_actor = nullptr;
        float accept_r = 40.0f;
        for (const auto& a : args) {
            if (a.IsVector() && !has_dest) {
                dest = a.AsVector();
                has_dest = true;
            } else if (a.IsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) {
                    if (act != aic && act != mover) {
                        dest = act->GetActorLocation();
                        goal_actor = act;
                        has_dest = true;
                    }
                }
            } else if ((a.IsDouble() || a.IsInt()) && a.AsDouble() > 1.0) {
                accept_r = static_cast<float>(a.AsDouble());
            }
        }
        if (!has_dest) return FVioScriptValue::MakeBool(false);
        if (aic && aic->MoveToLocation(dest, accept_r)) {
            return FVioScriptValue::MakeBool(true);
        }
        if (::IsValid(mover)) {
            UWorld* w = resolveWorld(mover);
            std::lock_guard<std::mutex> lk(VillagerTaskMutex());
            auto& task = ActiveVillagerTasksByActorId()[mover->ObjectId];
            task.villager_id = mover->ObjectId;
            task.move_destination = dest;
            task.has_move_destination = true;
            task.acceptance_radius = accept_r;
            if (goal_actor && IsVillagerActor(mover)) {
                task.target_actor_id = goal_actor->ObjectId;
                if (AActor* gm = ResolveGameModeActor(w)) task.game_mode_id = gm->ObjectId;
                if (AActor* tc = FindNearestActorMatching(w, mover->GetActorLocation(), "BPC_TownCenter", mover)) {
                    task.dropoff_actor_id = tc->ObjectId;
                }
                if (IsResourceNodeActor(goal_actor)) {
                    task.resource_type = InferResourceTypeFromActor(goal_actor);
                    task.state = EVioVillagerState::MovingToResource;
                    task.has_move_destination = false;
                } else if (IsBuildingActor(goal_actor) && !MatchesActorClassSpec(goal_actor, "BPC_TownCenter")) {
                    task.state = EVioVillagerState::MovingToBuildSite;
                    task.has_move_destination = false;
                }
            }
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    };
    vm.RegisterNativeFunction("AI_MoveTo", aiMoveToFn);
    vm.RegisterNativeFunction("AIMoveTo", aiMoveToFn);
    vm.RegisterNativeFunction("SimpleMoveToLocation", aiMoveToFn);
    vm.RegisterNativeFunction("SimpleMoveToActor", aiMoveToFn);

    // Cropout live resource economy, villager harvest/deposit & building construction K2 natives
    auto addResourceFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        AActor* gm = nullptr;
        std::string res_type = "Wood";
        int64_t amount = 1;
        bool has_type = false;
        bool has_amt = false;
        for (const auto& a : args) {
            if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) {
                    if (!gm && (MatchesActorClassSpec(act, "BP_GM") || MatchesActorClassSpec(act, "GameMode"))) {
                        gm = act;
                    }
                }
            } else if (a.IsString() && !a.AsString().IsEmpty() && !has_type) {
                res_type = NormalizeResourceTypeName(a);
                has_type = true;
            } else if ((a.IsInt() || a.IsDouble()) && !has_amt) {
                if (!has_type && args.size() >= 2u && a.IsInt() && a.AsInt() >= 0 && a.AsInt() <= 2) {
                    res_type = NormalizeResourceTypeName(a);
                    has_type = true;
                } else {
                    amount = a.AsInt();
                    has_amt = true;
                }
            }
        }
        if (!gm) {
            if (auto* cact = Cast<AActor>(ctx); cact && (MatchesActorClassSpec(cact, "BP_GM") || MatchesActorClassSpec(cact, "GameMode"))) {
                gm = cact;
            } else {
                gm = ResolveGameModeActor(w);
            }
        }
        if (!gm) gm = Cast<AActor>(ctx);
        return FVioScriptValue::MakeInt(AddResourceToGameMode(gm, res_type, amount));
    };
    vm.RegisterNativeFunction("AddResource", addResourceFn);
    vm.RegisterNativeFunction("K2_AddResource", addResourceFn);

    auto getResourceFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        AActor* gm = nullptr;
        std::string res_type = "Wood";
        for (const auto& a : args) {
            if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) gm = act;
            } else if (a.IsString() && !a.AsString().IsEmpty()) {
                res_type = NormalizeResourceTypeName(a);
            } else if (a.IsInt()) {
                res_type = NormalizeResourceTypeName(a);
            }
        }
        if (!gm) gm = ResolveGameModeActor(w);
        if (!gm) gm = Cast<AActor>(ctx);
        FVioScriptValue val;
        return FVioScriptValue::MakeInt((gm && GetActorPropVal(gm, res_type, val)) ? val.AsInt() : 0);
    };
    vm.RegisterNativeFunction("GetResource", getResourceFn);
    vm.RegisterNativeFunction("K2_GetResource", getResourceFn);

    auto harvestResourceFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* villager = Cast<AActor>(ctx);
        AActor* res_node = nullptr;
        int64_t amount = 5;
        for (const auto& a : args) {
            if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) {
                    if (!res_node && (IsResourceNodeActor(act) || act != villager)) {
                        res_node = act;
                    } else if (!villager && IsVillagerActor(act)) {
                        villager = act;
                    }
                }
            } else if (a.IsInt() || a.IsDouble()) {
                amount = std::max<int64_t>(1, a.AsInt());
            }
        }
        if (!res_node) res_node = Cast<AActor>(ctx);
        if (!::IsValid(res_node)) return FVioScriptValue::MakeInt(0);
        const int64_t taken = HarvestFromResourceNode(res_node, amount);
        const std::string rtype = InferResourceTypeFromActor(res_node);
        if (::IsValid(villager) && villager != res_node) {
            FVioScriptValue prev;
            int64_t carry = GetActorPropVal(villager, "CarryingAmount", prev) ? prev.AsInt() : 0;
            SetActorPropVal(villager, "CarryingAmount", FVioScriptValue::MakeInt(carry + taken));
            SetActorPropVal(villager, "CarryingResourceType", FVioScriptValue::MakeString(rtype.c_str()));
        } else if (taken > 0) {
            if (AActor* gm = ResolveGameModeActor(resolveWorld(res_node))) {
                AddResourceToGameMode(gm, rtype, taken);
            }
        }
        return FVioScriptValue::MakeInt(taken);
    };
    vm.RegisterNativeFunction("HarvestResource", harvestResourceFn);
    vm.RegisterNativeFunction("K2_HarvestResource", harvestResourceFn);

    auto depositResourceFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* villager = Cast<AActor>(ctx);
        for (const auto& a : args) {
            if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject()); act && IsVillagerActor(act)) {
                    villager = act;
                    break;
                }
            }
        }
        if (!::IsValid(villager)) return FVioScriptValue::MakeInt(0);
        FVioScriptValue amt_v, type_v;
        const int64_t carrying = GetActorPropVal(villager, "CarryingAmount", amt_v) ? amt_v.AsInt() : 0;
        const std::string rtype = (GetActorPropVal(villager, "CarryingResourceType", type_v) && !type_v.AsString().IsEmpty())
            ? NormalizeResourceTypeName(type_v) : std::string("Wood");
        if (carrying <= 0) return FVioScriptValue::MakeInt(0);
        int64_t new_total = 0;
        if (AActor* gm = ResolveGameModeActor(resolveWorld(villager))) {
            new_total = AddResourceToGameMode(gm, rtype, carrying);
        }
        SetActorPropVal(villager, "CarryingAmount", FVioScriptValue::MakeInt(0));
        return FVioScriptValue::MakeInt(new_total);
    };
    vm.RegisterNativeFunction("DepositResource", depositResourceFn);
    vm.RegisterNativeFunction("K2_DepositResource", depositResourceFn);

    auto progressBuildFn = [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* bld = Cast<AActor>(ctx);
        double delta = 0.25;
        for (const auto& a : args) {
            if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) bld = act;
            } else if (a.IsDouble() || a.IsInt()) {
                delta = a.AsDouble();
            }
        }
        if (!::IsValid(bld)) return FVioScriptValue::MakeDouble(0.0);
        return FVioScriptValue::MakeDouble(ProgressBuildingActor(bld, delta));
    };
    vm.RegisterNativeFunction("ProgressBuild", progressBuildFn);
    vm.RegisterNativeFunction("K2_ProgressBuild", progressBuildFn);

    auto assignVillagerTargetFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* villager = Cast<AActor>(ctx);
        AActor* target = nullptr;
        for (const auto& a : args) {
            if (a.IsObject() && a.AsObject()) {
                if (auto* act = Cast<AActor>(a.AsObject())) {
                    if (!villager || (IsVillagerActor(act) && !target && args.size() >= 2u)) villager = act;
                    else if (act != villager) target = act;
                }
            }
        }
        if (!::IsValid(villager) || !::IsValid(target)) return FVioScriptValue::MakeBool(false);
        UWorld* w = resolveWorld(villager);
        const bool is_build = IsBuildingActor(target) && !MatchesActorClassSpec(target, "BPC_TownCenter");
        SetActorPropVal(villager, is_build ? "TargetBuilding" : "TargetResource", FVioScriptValue::MakeObject(target));
        std::lock_guard<std::mutex> lk(VillagerTaskMutex());
        auto& task = ActiveVillagerTasksByActorId()[villager->ObjectId];
        task.villager_id = villager->ObjectId;
        task.target_actor_id = target->ObjectId;
        if (AActor* gm = ResolveGameModeActor(w)) task.game_mode_id = gm->ObjectId;
        if (AActor* tc = FindNearestActorMatching(w, villager->GetActorLocation(), "BPC_TownCenter", villager)) {
            task.dropoff_actor_id = tc->ObjectId;
        }
        if (is_build) {
            task.state = EVioVillagerState::MovingToBuildSite;
        } else {
            task.resource_type = InferResourceTypeFromActor(target);
            task.state = EVioVillagerState::MovingToResource;
        }
        task.action_timer = 0.0f;
        return FVioScriptValue::MakeBool(true);
    };
    vm.RegisterNativeFunction("AssignVillagerTarget", assignVillagerTargetFn);
    vm.RegisterNativeFunction("K2_AssignVillagerTarget", assignVillagerTargetFn);
    vm.RegisterNativeFunction("FindPathToLocationSynchronously", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        auto* nav = w ? UNavigationSystemV1::GetCurrent(w) : nullptr;
        if (!w || !nav) return FVioScriptValue::MakeArray();
        FVector s = FVector::ZeroVector, e = FVector::ZeroVector;
        int vcnt = 0;
        for (const auto& a : args) {
            if (a.IsVector()) { if (vcnt == 0) s = a.AsVector(); else if (vcnt == 1) e = a.AsVector(); ++vcnt; }
        }
        if (vcnt < 2) return FVioScriptValue::MakeArray();
        TArray<FVector> pts;
        nav->FindPathToLocationSynchronously(w, s, e, pts);
        std::vector<FVioScriptValue> out;
        out.reserve(static_cast<size_t>(pts.Num()));
        for (const FVector& p : pts) out.push_back(FVioScriptValue::MakeVector(p));
        return FVioScriptValue::MakeArray(std::move(out));
    });
    vm.RegisterNativeFunction("ProjectPointToNavigation", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        FVector pt = FVector::ZeroVector;
        for (const auto& a : args) { if (a.IsVector()) { pt = a.AsVector(); break; } }
        if (UWorld* w = resolveWorld(ctx)) {
            if (auto* nav = UNavigationSystemV1::GetCurrent(w)) {
                if (nav->IsBuilt()) {
                    double hz = pt.Z;
                    if (nav->IsPointWalkable(pt, &hz)) pt.Z = hz;
                }
            }
        }
        return FVioScriptValue::MakeVector(pt);
    });
    vm.RegisterNativeFunction("FinishExecute", [](UObject*, const std::vector<FVioScriptValue>& args) {
        bool ok = args.empty() ? true : args[0].AsBool();
        if (auto* task = UBTTask_BlueprintBase::GetActiveTask()) task->FinishExecute(ok);
        return FVioScriptValue::MakeBool(ok);
    });
    auto bbKeyName = [](const std::vector<FVioScriptValue>& args) -> std::string {
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) return a.AsString().Std();
        }
        return {};
    };
    vm.RegisterNativeFunction("SetValueAsObject", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        UObject* val = nullptr;
        for (size_t i = args.size(); i > 0; --i) {
            if (args[i - 1].IsObject() && args[i - 1].AsObject() != bb) { val = args[i - 1].AsObject(); break; }
        }
        if (bb && !key.empty()) { bb->SetValueAsObject(FName(key.c_str()), val); return FVioScriptValue::MakeBool(true); }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetValueAsObject", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        return FVioScriptValue::MakeObject((bb && !key.empty()) ? bb->GetValueAsObject(FName(key.c_str())) : nullptr);
    });
    vm.RegisterNativeFunction("SetValueAsVector", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        for (const auto& a : args) {
            if (a.IsVector() && bb && !key.empty()) { bb->SetValueAsVector(FName(key.c_str()), a.AsVector()); return FVioScriptValue::MakeBool(true); }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetValueAsVector", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        return FVioScriptValue::MakeVector((bb && !key.empty()) ? bb->GetValueAsVector(FName(key.c_str())) : FVector::ZeroVector);
    });
    vm.RegisterNativeFunction("SetValueAsName", [resolveBbFn](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::vector<std::string> strs;
        for (const auto& a : args) if (a.IsString()) strs.push_back(a.AsString().Std());
        if (bb && strs.size() >= 2u) { bb->SetValueAsString(FName(strs[0].c_str()), FString(strs[1])); return FVioScriptValue::MakeBool(true); }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetValueAsName", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        return FVioScriptValue::MakeString((bb && !key.empty()) ? bb->GetValueAsString(FName(key.c_str())) : FString());
    });
    vm.RegisterNativeFunction("SetValueAsFloat", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        for (const auto& a : args) if (a.IsDouble() || a.IsInt()) {
            if (bb && !key.empty()) { bb->SetValueAsFloat(FName(key.c_str()), static_cast<float>(a.AsDouble())); return FVioScriptValue::MakeBool(true); }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetValueAsFloat", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        return FVioScriptValue::MakeDouble((bb && !key.empty()) ? static_cast<double>(bb->GetValueAsFloat(FName(key.c_str()))) : 0.0);
    });
    vm.RegisterNativeFunction("SetValueAsInt", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        for (const auto& a : args) if (a.IsInt() || a.IsDouble()) {
            if (bb && !key.empty()) { bb->SetValueAsInt(FName(key.c_str()), static_cast<int32>(a.AsInt())); return FVioScriptValue::MakeBool(true); }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetValueAsInt", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        return FVioScriptValue::MakeInt((bb && !key.empty()) ? bb->GetValueAsInt(FName(key.c_str())) : 0);
    });
    vm.RegisterNativeFunction("SetValueAsBool", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        for (const auto& a : args) if (a.IsBool()) {
            if (bb && !key.empty()) { bb->SetValueAsBool(FName(key.c_str()), a.AsBool()); return FVioScriptValue::MakeBool(true); }
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("GetValueAsBool", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        return FVioScriptValue::MakeBool((bb && !key.empty()) ? bb->GetValueAsBool(FName(key.c_str())) : false);
    });
    vm.RegisterNativeFunction("ClearValue", [resolveBbFn, bbKeyName](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UBlackboardComponent* bb = resolveBbFn(ctx, args);
        std::string key = bbKeyName(args);
        if (bb && !key.empty()) bb->ClearValue(FName(key.c_str()));
        return FVioScriptValue::MakeBool(bb != nullptr);
    });
    auto loadSoftAssetFn = [](UObject*, const std::vector<FVioScriptValue>& args) {
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) return a;
        }
        return FVioScriptValue::MakeString("");
    };
    vm.RegisterNativeFunction("LoadClassAsset_Blocking", loadSoftAssetFn);
    vm.RegisterNativeFunction("LoadAsset_Blocking", loadSoftAssetFn);
    vm.RegisterNativeFunction("Conv_SoftClassReferenceToClass", loadSoftAssetFn);
    vm.RegisterNativeFunction("Conv_SoftObjectReferenceToObject", loadSoftAssetFn);
    auto isValidSoftRefFn = [](UObject*, const std::vector<FVioScriptValue>& args) {
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) return FVioScriptValue::MakeBool(true);
            if (a.IsObject() && a.AsObject() != nullptr) return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    };
    vm.RegisterNativeFunction("IsValidSoftClassReference", isValidSoftRefFn);
    vm.RegisterNativeFunction("IsValidSoftObjectReference", isValidSoftRefFn);
    vm.RegisterNativeFunction("DoesImplementInterface", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsObject() || !args[0].AsObject()) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(
            FVioBlueprintInterfaceRegistry::Get().ImplementsInterface(args[0].AsObject()->ObjectId, args[1].AsString().Std()));
    });
    vm.RegisterNativeFunction("GetHitResultUnderCursorByChannel", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        FVector hit_pt = FVector::ZeroVector;
        bool hit_ok = false;
        if (UWorld* w = resolveWorld(ctx)) {
            if (auto* nav = UNavigationSystemV1::GetCurrent(w)) {
                if (nav->IsBuilt()) {
                    double hz = 0.0;
                    if (nav->IsPointWalkable(FVector::ZeroVector, &hz)) {
                        hit_pt = FVector(0.0, 0.0, hz);
                        hit_ok = true;
                    }
                }
            }
        }
        std::unordered_map<std::string, FVioScriptValue> fields;
        fields["bBlockingHit"] = FVioScriptValue::MakeBool(hit_ok);
        fields["Location"] = FVioScriptValue::MakeVector(hit_pt);
        fields["ImpactPoint"] = FVioScriptValue::MakeVector(hit_pt);
        return FVioScriptValue::MakeStruct("HitResult", std::move(fields));
    });
    vm.RegisterNativeFunction("K2_Interface_SendMessage", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* target = (!args.empty() && args[0].IsObject()) ? Cast<AActor>(args[0].AsObject()) : Cast<AActor>(ctx);
        size_t base = (!args.empty() && args[0].IsObject()) ? 1u : 0u;
        if (!target || args.size() < base + 2u) return FVioScriptValue::Void();
        std::string iface = args[base].AsString().Std();
        std::string msg = args[base + 1u].AsString().Std();
        std::vector<FVioScriptValue> msg_args;
        for (size_t i = base + 2u; i < args.size(); ++i) msg_args.push_back(args[i]);
        FVioScriptValue out_ret;
        if (FVioBlueprintInterfaceRegistry::Get().CallInterfaceMessage(target->ObjectId, iface, msg, msg_args, &out_ret)) {
            return out_ret;
        }
        return FVioScriptValue::Void();
    });
    vm.RegisterNativeFunction("K2_Dispatcher_Bind", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        if (!a || args.size() < 2u) return FVioScriptValue::MakeString("");
        auto* rt = resolveRuntimeForActor(a);
        if (!rt) return FVioScriptValue::MakeString("");
        std::string disp_name = args[0].AsString().Std();
        UObject* target_obj = a;
        std::string fn_name;
        if (args[1].IsArray() && args[1].AsArray()) {
            for (const auto& elem : *args[1].AsArray()) {
                if (elem.IsObject() && elem.AsObject()) target_obj = elem.AsObject();
                else if (elem.IsString() && !elem.AsString().IsEmpty()) fn_name = elem.AsString().Std();
            }
        } else if (args[1].IsStruct() && args[1].AsMap()) {
            for (const auto& [sk, sv] : *args[1].AsMap()) {
                if (sv.IsObject() && sv.AsObject()) target_obj = sv.AsObject();
                else if (sv.IsString() && !sv.AsString().IsEmpty() && fn_name.empty()) fn_name = sv.AsString().Std();
            }
        } else {
            fn_name = args[1].AsString().Std();
        }
        if (disp_name.empty() || fn_name.empty() || !target_obj) return FVioScriptValue::MakeString("");
        Uuid7 target_id = target_obj->ObjectId;
        Uuid7 bid = rt->GetOrCreateDispatcher(disp_name).Bind([target_id, fn_name](const std::vector<FVioScriptValue>& dargs) {
            if (UObject* obj = ObjectRegistry::Get().FindObjectById(target_id)) {
                InvokeBlueprintEvent(obj, fn_name, dargs, nullptr);
            }
        });
        return FVioScriptValue::MakeString(bid.ToString().c_str());
    });
    vm.RegisterNativeFunction("K2_Dispatcher_Broadcast", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        if (!a || args.empty()) return FVioScriptValue::MakeBool(false);
        auto* rt = resolveRuntimeForActor(a);
        if (!rt) return FVioScriptValue::MakeBool(false);
        std::string disp_name = args[0].AsString().Std();
        auto dit = rt->Dispatchers.find(disp_name);
        if (dit == rt->Dispatchers.end()) return FVioScriptValue::MakeBool(false);
        std::vector<FVioScriptValue> dargs;
        for (size_t i = 1u; i < args.size(); ++i) dargs.push_back(args[i]);
        dit->second.Broadcast(dargs);
        return FVioScriptValue::MakeBool(true);
    });

    // ========================================================================
    // 6. Latent Actions, Blueprint Macros, Unprefixed Gameplay Aliases,
    //    AI Blueprint Task & UVioDynamicMeshComponent Geometry Natives
    // ========================================================================
    auto delayFn = [resolveWorld, resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        UWorld* w = resolveWorld(ctx);
        // UE5 Delay(WorldContext, Duration, LatentInfo=[Linkage, UUID, ExecFunc, CallbackTarget])
        if (args.size() >= 3u && args[2].IsArray()) {
            auto arr = args[2].AsArray();
            if (arr && arr->size() >= 3u) {
                float sec = static_cast<float>(args[1].AsDouble());
                uint32_t linkage = static_cast<uint32_t>(std::max<int64_t>(0, (*arr)[0].AsInt()));
                std::string exec_fn = (*arr)[2].AsString().Std();
                UObject* cb_obj = (arr->size() >= 4u && (*arr)[3].IsObject()) ? (*arr)[3].AsObject() : ctx;
                Uuid7 cb_id = cb_obj ? cb_obj->ObjectId : Uuid7::Nil();
                Uuid7 id = FVioLatentActionManager::Get().ScheduleDelay(
                    w, Cast<AActor>(cb_obj), sec, "",
                    [cb_id, linkage, exec_fn, resolveRuntimeForActor](const FVioScriptValue&) {
                        UObject* target = ObjectRegistry::Get().FindObjectById(cb_id);
                        if (!target) return;
                        if (auto* act = Cast<AActor>(target)) {
                            if (auto* rt = resolveRuntimeForActor(act)) {
                                rt->CallUbergraphEntryPoint(linkage, exec_fn);
                                return;
                            }
                        }
                        if (auto bp = FindBlueprintAssetForObject(cb_id)) {
                            auto fit = bp->functions.find(exec_fn);
                            if (fit != bp->functions.end()) {
                                auto& lvm = VioScriptVM::Get();
                                lvm.SetTolerantUnknownCalls(true);
                                fit->second.ExecuteOnVMAtOffset(target, linkage);
                                lvm.SetTolerantUnknownCalls(false);
                            }
                        }
                    });
                return FVioScriptValue::MakeString(id.ToString().c_str());
            }
        }
        float sec = !args.empty() ? static_cast<float>(args[0].AsDouble()) : 0.0f;
        std::string fn = args.size() >= 2u ? args[1].AsString().Std() : std::string();
        Uuid7 id = FVioLatentActionManager::Get().ScheduleDelay(w, a, sec, std::move(fn));
        return FVioScriptValue::MakeString(id.ToString().c_str());
    };
    vm.RegisterNativeFunction("Delay", delayFn);
    vm.RegisterNativeFunction("DelayUntilNextTick", [resolveWorld, resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UWorld* w = resolveWorld(ctx);
        // UE5 DelayUntilNextTick(WorldContext, LatentInfo=[Linkage, UUID, ExecFunc, CallbackTarget])
        for (const auto& a : args) {
            if (a.IsArray() && a.AsArray() && a.AsArray()->size() >= 3u) {
                const auto& arr = *a.AsArray();
                uint32_t linkage = static_cast<uint32_t>(std::max<int64_t>(0, arr[0].AsInt()));
                std::string exec_fn = arr[2].AsString().Std();
                UObject* cb_obj = (arr.size() >= 4u && arr[3].IsObject()) ? arr[3].AsObject() : ctx;
                Uuid7 cb_id = cb_obj ? cb_obj->ObjectId : Uuid7::Nil();
                Uuid7 id = FVioLatentActionManager::Get().ScheduleDelay(
                    w, Cast<AActor>(cb_obj), 0.001f, "",
                    [cb_id, linkage, exec_fn, resolveRuntimeForActor](const FVioScriptValue&) {
                        UObject* target = ObjectRegistry::Get().FindObjectById(cb_id);
                        if (!target) return;
                        if (auto* act = Cast<AActor>(target)) {
                            if (auto* rt = resolveRuntimeForActor(act)) {
                                rt->CallUbergraphEntryPoint(linkage, exec_fn);
                                return;
                            }
                        }
                        if (auto bp = FindBlueprintAssetForObject(cb_id)) {
                            auto fit = bp->functions.find(exec_fn);
                            if (fit != bp->functions.end()) {
                                auto& lvm = VioScriptVM::Get();
                                lvm.SetTolerantUnknownCalls(true);
                                fit->second.ExecuteOnVMAtOffset(target, linkage);
                                lvm.SetTolerantUnknownCalls(false);
                            }
                        }
                    });
                return FVioScriptValue::MakeString(id.ToString().c_str());
            }
        }
        Uuid7 id = FVioLatentActionManager::Get().ScheduleDelay(w, Cast<AActor>(ctx), 0.001f, "");
        return FVioScriptValue::MakeString(id.ToString().c_str());
    });
    vm.RegisterNativeFunction("LoadAssetClass", [resolveWorld, resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        // UE5 KismetSystemLibrary::LoadAssetClass(WorldContext, AssetClass, OnLoadedDelegate, LatentInfo)
        UWorld* w = resolveWorld(ctx);
        std::string cls_path;
        std::string on_loaded_fn;
        UObject* on_loaded_obj = ctx;
        for (const auto& a : args) {
            if (a.IsString() && !a.AsString().IsEmpty()) {
                std::string s = a.AsString().Std();
                if (cls_path.empty() && (s[0] == '/' || s.find('.') != std::string::npos)) {
                    cls_path = s;
                } else if (on_loaded_fn.empty() && s.find('/') == std::string::npos && s.find('.') == std::string::npos) {
                    on_loaded_fn = s;
                }
            } else if (a.IsArray() && a.AsArray() && a.AsArray()->size() == 2u) {
                const auto& arr = *a.AsArray();
                if (arr[0].IsObject() && arr[0].AsObject()) on_loaded_obj = arr[0].AsObject();
                if (arr[1].IsString() && !arr[1].AsString().IsEmpty()) on_loaded_fn = arr[1].AsString().Std();
            } else if (a.IsStruct() && a.AsMap()) {
                const auto& sm = *a.AsMap();
                if (auto it = sm.find("Object"); it != sm.end() && it->second.IsObject() && it->second.AsObject()) on_loaded_obj = it->second.AsObject();
                if (auto it = sm.find("FunctionName"); it != sm.end() && it->second.IsString() && !it->second.AsString().IsEmpty()) on_loaded_fn = it->second.AsString().Std();
                if (cls_path.empty()) {
                    for (const auto& [sk, sv] : sm) {
                        if (sv.IsString() && !sv.AsString().IsEmpty()) {
                            std::string s = sv.AsString().Std();
                            if (s[0] == '/') { cls_path = s; break; }
                        }
                    }
                }
            }
        }
        bool scheduled = false;
        for (const auto& a : args) {
            if (a.IsArray() && a.AsArray() && a.AsArray()->size() >= 3u) {
                const auto& arr = *a.AsArray();
                uint32_t linkage = static_cast<uint32_t>(std::max<int64_t>(0, arr[0].AsInt()));
                std::string exec_fn = arr[2].AsString().Std();
                UObject* cb_obj = (arr.size() >= 4u && arr[3].IsObject()) ? arr[3].AsObject() : ctx;
                Uuid7 cb_id = cb_obj ? cb_obj->ObjectId : Uuid7::Nil();
                Uuid7 ol_id = on_loaded_obj ? on_loaded_obj->ObjectId : cb_id;
                FVioLatentActionManager::Get().ScheduleDelay(
                    w, Cast<AActor>(cb_obj), 0.001f, "",
                    [cb_id, ol_id, linkage, exec_fn, on_loaded_fn, cls_path, resolveRuntimeForActor](const FVioScriptValue&) {
                        UObject* target = ObjectRegistry::Get().FindObjectById(cb_id);
                        if (!target) return;
                        if (!cls_path.empty()) {
                            VioScriptVM::Get().SetDynamicProperty(cb_id, "LoadedClass", FVioScriptValue::MakeString(cls_path.c_str()));
                            VioScriptVM::Get().SetDynamicProperty(cb_id, "K2Node_CustomEvent_Loaded", FVioScriptValue::MakeString(cls_path.c_str()));
                        }
                        if (!on_loaded_fn.empty()) {
                            if (UObject* olt = ObjectRegistry::Get().FindObjectById(ol_id)) {
                                if (!cls_path.empty()) {
                                    VioScriptVM::Get().SetDynamicProperty(ol_id, "LoadedClass", FVioScriptValue::MakeString(cls_path.c_str()));
                                    VioScriptVM::Get().SetDynamicProperty(ol_id, "K2Node_CustomEvent_Loaded", FVioScriptValue::MakeString(cls_path.c_str()));
                                }
                                InvokeBlueprintEvent(olt, on_loaded_fn, {FVioScriptValue::MakeString(cls_path.c_str())}, nullptr);
                            }
                        }
                        if (linkage > 0u) {
                            if (auto* act = Cast<AActor>(target)) {
                                if (auto* rt = resolveRuntimeForActor(act)) {
                                    rt->CallUbergraphEntryPoint(linkage, exec_fn);
                                    return;
                                }
                            }
                        }
                    });
                scheduled = true;
                break;
            }
        }
        if (!scheduled && !on_loaded_fn.empty() && on_loaded_obj) {
            Uuid7 ol_id = on_loaded_obj->ObjectId;
            FVioLatentActionManager::Get().ScheduleDelay(
                w, Cast<AActor>(on_loaded_obj), 0.001f, "",
                [ol_id, on_loaded_fn, cls_path](const FVioScriptValue&) {
                    if (UObject* olt = ObjectRegistry::Get().FindObjectById(ol_id)) {
                        if (!cls_path.empty()) {
                            VioScriptVM::Get().SetDynamicProperty(ol_id, "LoadedClass", FVioScriptValue::MakeString(cls_path.c_str()));
                            VioScriptVM::Get().SetDynamicProperty(ol_id, "K2Node_CustomEvent_Loaded", FVioScriptValue::MakeString(cls_path.c_str()));
                        }
                        InvokeBlueprintEvent(olt, on_loaded_fn, {FVioScriptValue::MakeString(cls_path.c_str())}, nullptr);
                    }
                });
        }
        return FVioScriptValue::MakeString(cls_path.c_str());
    });

    auto retriggerableDelayFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        UWorld* w = resolveWorld(ctx);
        float sec = !args.empty() ? static_cast<float>(args[0].AsDouble()) : 0.0f;
        std::string fn = args.size() >= 2u ? args[1].AsString().Std() : std::string();
        std::string tag = args.size() >= 3u ? args[2].AsString().Std() : fn;
        Uuid7 id = FVioLatentActionManager::Get().ScheduleRetriggerableDelay(w, a, tag, sec, std::move(fn));
        return FVioScriptValue::MakeString(id.ToString().c_str());
    };
    vm.RegisterNativeFunction("RetriggerableDelay", retriggerableDelayFn);
    vm.RegisterNativeFunction("K2_RetriggerableDelay", retriggerableDelayFn);

    auto asyncLoadAssetFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        UWorld* w = resolveWorld(ctx);
        if (args.empty()) return FVioScriptValue::MakeString("");
        std::string path = args[0].AsString().Std();
        std::string fn = args.size() >= 2u ? args[1].AsString().Std() : std::string();
        Uuid7 id = FVioLatentActionManager::Get().ScheduleAsyncLoad(w, a, path, false, std::move(fn));
        return FVioScriptValue::MakeString(id.ToString().c_str());
    };
    vm.RegisterNativeFunction("AsyncLoadAsset", asyncLoadAssetFn);
    vm.RegisterNativeFunction("K2_AsyncLoadAsset", asyncLoadAssetFn);

    auto asyncLoadClassFn = [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        AActor* a = Cast<AActor>(ctx);
        UWorld* w = resolveWorld(ctx);
        if (args.empty()) return FVioScriptValue::MakeString("");
        std::string path = args[0].AsString().Std();
        std::string fn = args.size() >= 2u ? args[1].AsString().Std() : std::string();
        Uuid7 id = FVioLatentActionManager::Get().ScheduleAsyncLoad(w, a, path, true, std::move(fn));
        return FVioScriptValue::MakeString(id.ToString().c_str());
    };
    vm.RegisterNativeFunction("AsyncLoadClassAsset", asyncLoadClassFn);
    vm.RegisterNativeFunction("K2_AsyncLoadClassAsset", asyncLoadClassFn);

    auto loadAssetBlockingFn = [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty()) return FVioScriptValue::MakeObject(nullptr);
        UObject* obj = ResolveAssetOrClassBlocking(args[0].AsString().Std(), false);
        return FVioScriptValue::MakeObject(obj);
    };
    vm.RegisterNativeFunction("LoadAssetBlocking", loadAssetBlockingFn);
    vm.RegisterNativeFunction("K2_LoadAssetBlocking", loadAssetBlockingFn);

    // Blueprint Macro K2 natives (ForEachLoop, DoOnce, ResetDoOnce, FlipFlop, Gate, IsValid, Object Equality)
    vm.RegisterNativeFunction("ForEachLoop", [resolveRuntimeForActor](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 2u || !args[0].IsArray()) return FVioScriptValue::MakeInt(0);
        auto arr = args[0].AsArray();
        if (!arr) return FVioScriptValue::MakeInt(0);
        std::string body_fn = args[1].AsString().Std();
        auto* actor = Cast<AActor>(ctx);
        auto* rt = resolveRuntimeForActor(actor);
        int64_t count = 0;
        for (size_t i = 0; i < arr->size(); ++i) {
            std::vector<FVioScriptValue> call_args = {(*arr)[i], FVioScriptValue::MakeInt(static_cast<int64_t>(i))};
            if (rt) {
                rt->CallFunction(body_fn, nullptr, call_args);
            } else {
                VioScriptVM::Get().ExecuteFunctionByName(ctx, FName(body_fn.c_str()), nullptr, call_args);
            }
            ++count;
        }
        return FVioScriptValue::MakeInt(count);
    });
    auto makeMacroKey = [](UObject* ctx, const std::vector<FVioScriptValue>& args, const char* prefix) {
        std::string k = prefix;
        if (ctx) k += ctx->ObjectId.ToString() + ":";
        if (!args.empty()) k += args[0].AsString().Std();
        return k;
    };
    vm.RegisterNativeFunction("DoOnce", [makeMacroKey](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        const std::string key = makeMacroKey(ctx, args, "DoOnce:");
        const bool reset = (args.size() >= 2u && args[1].AsBool());
        std::lock_guard<std::mutex> lk(MacroStateMutex());
        if (reset) {
            DoOnceStates()[key] = false;
            return FVioScriptValue::MakeBool(false);
        }
        bool& fired = DoOnceStates()[key];
        if (fired) return FVioScriptValue::MakeBool(false);
        fired = true;
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("ResetDoOnce", [makeMacroKey](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        const std::string key = makeMacroKey(ctx, args, "DoOnce:");
        std::lock_guard<std::mutex> lk(MacroStateMutex());
        DoOnceStates()[key] = false;
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("FlipFlop", [makeMacroKey](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        const std::string key = makeMacroKey(ctx, args, "FlipFlop:");
        std::lock_guard<std::mutex> lk(MacroStateMutex());
        auto it = FlipFlopStates().find(key);
        bool is_a = (it == FlipFlopStates().end()) ? true : !it->second;
        FlipFlopStates()[key] = is_a;
        return FVioScriptValue::MakeBool(is_a);
    });
    vm.RegisterNativeFunction("Gate", [makeMacroKey](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        const std::string key = makeMacroKey(ctx, args, "Gate:");
        std::string action = args.size() >= 2u ? LowerCopy(args[1].AsString().Std()) : std::string("enter");
        const bool start_closed = args.size() >= 3u ? args[2].AsBool() : false;
        std::lock_guard<std::mutex> lk(MacroStateMutex());
        auto it = GateStates().find(key);
        if (it == GateStates().end()) it = GateStates().emplace(key, !start_closed).first;
        if (action == "open") { it->second = true; return FVioScriptValue::MakeBool(false); }
        if (action == "close") { it->second = false; return FVioScriptValue::MakeBool(false); }
        if (action == "toggle") { it->second = !it->second; return FVioScriptValue::MakeBool(false); }
        return FVioScriptValue::MakeBool(it->second);
    });
    vm.RegisterNativeFunction("IsValid", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        UObject* obj = (!args.empty() && args[0].IsObject()) ? args[0].AsObject() : ctx;
        return FVioScriptValue::MakeBool(::IsValid(obj));
    });
    vm.RegisterNativeFunction("EqualEqual_ObjectObject", [](UObject*, const std::vector<FVioScriptValue>& args) {
        UObject* a = (args.size() >= 1u && args[0].IsObject()) ? args[0].AsObject() : nullptr;
        UObject* b = (args.size() >= 2u && args[1].IsObject()) ? args[1].AsObject() : nullptr;
        return FVioScriptValue::MakeBool(a == b);
    });
    vm.RegisterNativeFunction("NotEqual_ObjectObject", [](UObject*, const std::vector<FVioScriptValue>& args) {
        UObject* a = (args.size() >= 1u && args[0].IsObject()) ? args[0].AsObject() : nullptr;
        UObject* b = (args.size() >= 2u && args[1].IsObject()) ? args[1].AsObject() : nullptr;
        return FVioScriptValue::MakeBool(a != b);
    });

    // Unprefixed Gameplay Aliases for direct UE5 Blueprint bytecode calls
    vm.RegisterNativeFunction("GetGameInstance", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetGameInstance() : nullptr);
    });
    vm.RegisterNativeFunction("K2_GetGameInstance", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetGameInstance() : nullptr);
    });
    vm.RegisterNativeFunction("GetGameMode", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetAuthGameMode() : nullptr);
    });
    vm.RegisterNativeFunction("GetPlayerController", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        return FVioScriptValue::MakeObject(w ? w->GetFirstPlayerController() : nullptr);
    });
    vm.RegisterNativeFunction("GetPlayerPawn", [resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>&) {
        UWorld* w = resolveWorld(ctx);
        APlayerController* pc = w ? w->GetFirstPlayerController() : nullptr;
        return FVioScriptValue::MakeObject(pc ? pc->GetPawn() : nullptr);
    });
    vm.RegisterNativeFunction("SetActorLocation", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorLocation(args[0].AsVector());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    auto getActorTransformFn = [](UObject* ctx, const std::vector<FVioScriptValue>&) {
        FTransform xf = FTransform::Identity;
        if (auto* a = Cast<AActor>(ctx)) xf = a->GetActorTransform();
        std::unordered_map<std::string, FVioScriptValue> fields;
        fields["Location"] = FVioScriptValue::MakeVector(xf.GetLocation());
        FRotator r = xf.Rotator();
        fields["Rotation"] = FVioScriptValue::MakeVector(FVector(r.Pitch, r.Yaw, r.Roll));
        fields["Scale"] = FVioScriptValue::MakeVector(xf.GetScale3D());
        return FVioScriptValue::MakeStruct("Transform", std::move(fields));
    };
    vm.RegisterNativeFunction("GetActorTransform", getActorTransformFn);
    vm.RegisterNativeFunction("K2_GetActorTransform", getActorTransformFn);
    vm.RegisterNativeFunction("AddActorWorldOffset", [](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        if (auto* a = Cast<AActor>(ctx); a && !args.empty()) {
            a->SetActorLocation(a->GetActorLocation() + args[0].AsVector());
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    });
    vm.RegisterNativeFunction("RandomIntegerInRange", [](UObject*, const std::vector<FVioScriptValue>& a) {
        int64_t lo = a.size() >= 1u ? a[0].AsInt() : 0;
        int64_t hi = a.size() >= 2u ? a[1].AsInt() : 100;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_int_distribution<int64_t> dist(lo, hi);
        return FVioScriptValue::MakeInt(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("RandomFloatInRange", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double lo = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double hi = a.size() >= 2u ? a[1].AsDouble() : 1.0;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_real_distribution<double> dist(lo, hi);
        return FVioScriptValue::MakeDouble(dist(ScriptRng()));
    });
    auto randomPointInBBoxFn = [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector origin = a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector;
        FVector extent = a.size() >= 2u ? a[1].AsVector() : FVector(100.0, 100.0, 100.0);
        std::uniform_real_distribution<double> d(-1.0, 1.0);
        return FVioScriptValue::MakeVector(FVector(
            origin.X + d(ScriptRng()) * std::fabs(extent.X),
            origin.Y + d(ScriptRng()) * std::fabs(extent.Y),
            origin.Z + d(ScriptRng()) * std::fabs(extent.Z)));
    };
    vm.RegisterNativeFunction("RandomPointInBoundingBox", randomPointInBBoxFn);
    vm.RegisterNativeFunction("K2_RandomPointInBoundingBox", randomPointInBBoxFn);

    // AI Blueprint Task completion native
    auto finishExecuteFn = [](UObject*, const std::vector<FVioScriptValue>& args) {
        bool success = args.empty() ? true : args[0].AsBool();
        if (auto* task = UBTTask_BlueprintBase::GetActiveTask()) {
            task->FinishExecute(success);
            return FVioScriptValue::MakeBool(true);
        }
        return FVioScriptValue::MakeBool(false);
    };
    vm.RegisterNativeFunction("FinishExecute", finishExecuteFn);
    vm.RegisterNativeFunction("K2_AI_FinishExecute", finishExecuteFn);

    // UVioDynamicMeshComponent GeometryScript K2 natives
    auto resolveDynamicMesh = [](UObject* ctx, const std::vector<FVioScriptValue>& args, size_t& out_arg_offset) -> UVioDynamicMeshComponent* {
        out_arg_offset = 0u;
        if (!args.empty() && args[0].IsObject()) {
            if (auto* dm = Cast<UVioDynamicMeshComponent>(args[0].AsObject())) {
                out_arg_offset = 1u;
                return dm;
            }
            if (auto* a = Cast<AActor>(args[0].AsObject())) {
                out_arg_offset = 1u;
                if (auto* existing = a->FindComponentByClass<UVioDynamicMeshComponent>()) return existing;
                auto* created = NewObject<UVioDynamicMeshComponent>(a, FName(TEXT("DynamicMesh")));
                if (!a->RootComponent) a->SetRootComponent(created);
                else created->SetupAttachment(a->RootComponent);
                created->RegisterComponent();
                return created;
            }
        }
        if (auto* dm = Cast<UVioDynamicMeshComponent>(ctx)) return dm;
        if (auto* a = Cast<AActor>(ctx)) {
            if (auto* existing = a->FindComponentByClass<UVioDynamicMeshComponent>()) return existing;
            auto* created = NewObject<UVioDynamicMeshComponent>(a, FName(TEXT("DynamicMesh")));
            if (!a->RootComponent) a->SetRootComponent(created);
            else created->SetupAttachment(a->RootComponent);
            created->RegisterComponent();
            return created;
        }
        return nullptr;
    };
    vm.RegisterNativeFunction("GetDynamicMesh", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        return FVioScriptValue::MakeObject(resolveDynamicMesh(ctx, args, off));
    });
    vm.RegisterNativeFunction("Reset", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        dm->ClearDynamicMesh();
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("ApplyMeshPlaneCut", [resolveDynamicMesh, extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        if (args.size() >= 2u) {
            FVector orig, scl; FRotator rot;
            extractTransformArg(args[off], orig, rot, scl);
            // CutFrame up-vector is plane normal; default downward cut removes geometry below/above plane
            FVector nrm = rot.Quaternion().RotateVector(FVector::UpVector);
            if (nrm.SizeSquared() < 1e-6) nrm = FVector::UpVector;
            // Only cut if it leaves valid geometry (e.g. island plateau / seabed trimming)
            if (dm->GetTriangleCount() > 12) {
                dm->ApplyPlaneCut(orig, nrm, true);
            }
        }
        dm->ComputeSmoothNormals();
        if (dm->bAutoCommitOnEdit && dm->GetTriangleCount() > 0) dm->CommitToRenderMesh(true);
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("ApplyPNTessellation", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        int32 lvls = 1;
        for (size_t i = off; i < args.size(); ++i) {
            if (args[i].IsInt() && args[i].AsInt() >= 1 && args[i].AsInt() <= 3) {
                lvls = static_cast<int32>(args[i].AsInt());
                break;
            }
        }
        if (!dm->bIslandWelded || dm->GetTriangleCount() < 4000) {
            dm->ApplySubdivision(std::min<int32>(lvls, 2));
        }
        dm->ApplyIterativeSmoothing(1, 0.25f);
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("SetMeshUVsFromPlanarProjection", [resolveDynamicMesh, extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        FVector orig = FVector::ZeroVector, scl = FVector::OneVector;
        FRotator rot = FRotator::ZeroRotator;
        for (size_t i = off; i < args.size(); ++i) {
            if (args[i].IsArray() || args[i].IsVector()) {
                extractTransformArg(args[i], orig, rot, scl);
                break;
            }
        }
        float uv_scale = static_cast<float>(std::max(100.0, scl.X * 100.0));
        dm->ApplyPlanarUVProjection(FTransform(rot, orig, scl), uv_scale);
        if (dm->GetTriangleCount() > 0) dm->CommitToRenderMesh(true);
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("SetPerVertexNormals", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        dm->ComputeSmoothNormals();
        if (dm->GetTriangleCount() > 0) dm->CommitToRenderMesh(true);
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("BreakVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector v = a.empty() ? FVector::ZeroVector : a[0].AsVector();
        return FVioScriptValue::MakeArray({FVioScriptValue::MakeDouble(v.X), FVioScriptValue::MakeDouble(v.Y), FVioScriptValue::MakeDouble(v.Z)});
    });
    vm.RegisterNativeFunction("BreakVector2D", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector v = a.empty() ? FVector::ZeroVector : a[0].AsVector();
        return FVioScriptValue::MakeArray({FVioScriptValue::MakeDouble(v.X), FVioScriptValue::MakeDouble(v.Y)});
    });
    vm.RegisterNativeFunction("Conv_DoubleToVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 0.0 : a[0].AsDouble();
        return FVioScriptValue::MakeVector(FVector(v, v, v));
    });
    vm.RegisterNativeFunction("Conv_VectorToTransform", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector loc = a.empty() ? FVector::ZeroVector : a[0].AsVector();
        return FVioScriptValue::MakeArray({
            FVioScriptValue::MakeVector(loc),
            FVioScriptValue::MakeVector(FVector::ZeroVector),
            FVioScriptValue::MakeVector(FVector::OneVector)
        });
    });
    vm.RegisterNativeFunction("MakeTransform", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector loc = FVector::ZeroVector;
        if (a.size() >= 1u) {
            if (a[0].IsArray() && a[0].AsArray() && !a[0].AsArray()->empty() && (*a[0].AsArray())[0].IsVector()) {
                loc = (*a[0].AsArray())[0].AsVector();
            } else {
                loc = a[0].AsVector();
            }
        }
        FVector rot = a.size() >= 2u ? a[1].AsVector() : FVector::ZeroVector;
        FVector scl = a.size() >= 3u ? a[2].AsVector() : FVector::OneVector;
        if (scl.SizeSquared() < 1e-6) scl = FVector::OneVector;
        return FVioScriptValue::MakeArray({
            FVioScriptValue::MakeVector(loc),
            FVioScriptValue::MakeVector(rot),
            FVioScriptValue::MakeVector(scl)
        });
    });
    vm.RegisterNativeFunction("Round", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 0.0 : a[0].AsDouble();
        return FVioScriptValue::MakeInt(static_cast<int64_t>(std::llround(v)));
    });
    vm.RegisterNativeFunction("FFloor", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 0.0 : a[0].AsDouble();
        return FVioScriptValue::MakeInt(static_cast<int64_t>(std::floor(v)));
    });
    vm.RegisterNativeFunction("FCeil", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 0.0 : a[0].AsDouble();
        return FVioScriptValue::MakeInt(static_cast<int64_t>(std::ceil(v)));
    });
    vm.RegisterNativeFunction("FTrunc", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double v = a.empty() ? 0.0 : a[0].AsDouble();
        return FVioScriptValue::MakeInt(static_cast<int64_t>(std::trunc(v)));
    });
    auto toDoubleFn = [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsDouble());
    };
    vm.RegisterNativeFunction("Conv_IntToDouble", toDoubleFn);
    vm.RegisterNativeFunction("Conv_IntToFloat", toDoubleFn);
    vm.RegisterNativeFunction("Conv_FloatToDouble", toDoubleFn);
    vm.RegisterNativeFunction("Conv_DoubleToFloat", toDoubleFn);
    vm.RegisterNativeFunction("Conv_ByteToFloat", toDoubleFn);
    vm.RegisterNativeFunction("Conv_ByteToDouble", toDoubleFn);
    vm.RegisterNativeFunction("Conv_IntToInt64", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeInt(a.empty() ? 0 : a[0].AsInt());
    });
    vm.RegisterNativeFunction("Subtract_DoubleDouble", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble((a.size() >= 1u ? a[0].AsDouble() : 0.0) - (a.size() >= 2u ? a[1].AsDouble() : 0.0));
    });
    vm.RegisterNativeFunction("Add_VectorVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeVector((a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector) +
                                           (a.size() >= 2u ? a[1].AsVector() : FVector::ZeroVector));
    });
    vm.RegisterNativeFunction("Subtract_VectorVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeVector((a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector) -
                                           (a.size() >= 2u ? a[1].AsVector() : FVector::ZeroVector));
    });
    vm.RegisterNativeFunction("Multiply_VectorFloat", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeVector((a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector) *
                                           (a.size() >= 2u ? a[1].AsDouble() : 1.0));
    });
    vm.RegisterNativeFunction("Multiply_VectorDouble", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeVector((a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector) *
                                           (a.size() >= 2u ? a[1].AsDouble() : 1.0));
    });
    vm.RegisterNativeFunction("VSize", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsVector().Size());
    });
    vm.RegisterNativeFunction("VSize2D", [](UObject*, const std::vector<FVioScriptValue>& a) {
        return FVioScriptValue::MakeDouble(a.empty() ? 0.0 : a[0].AsVector().Size2D());
    });
    vm.RegisterNativeFunction("Lerp", [](UObject*, const std::vector<FVioScriptValue>& a) {
        if (a.size() < 3u) return FVioScriptValue::MakeDouble(0.0);
        double x = a[0].AsDouble(), y = a[1].AsDouble(), t = a[2].AsDouble();
        return FVioScriptValue::MakeDouble(x + (y - x) * t);
    });
    vm.RegisterNativeFunction("RandomFloatInRange", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double lo = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double hi = a.size() >= 2u ? a[1].AsDouble() : 1.0;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_real_distribution<double> dist(lo, hi);
        return FVioScriptValue::MakeDouble(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("RandomIntegerInRange", [](UObject*, const std::vector<FVioScriptValue>& a) {
        int64_t lo = a.size() >= 1u ? a[0].AsInt() : 0;
        int64_t hi = a.size() >= 2u ? a[1].AsInt() : 10;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_int_distribution<int64_t> dist(lo, hi);
        return FVioScriptValue::MakeInt(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("MakeRotator", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double r = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double p = a.size() >= 2u ? a[1].AsDouble() : 0.0;
        double y = a.size() >= 3u ? a[2].AsDouble() : 0.0;
        return FVioScriptValue::MakeVector(FVector(p, y, r));
    });
    vm.RegisterNativeFunction("Divide_DoubleDouble", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double num = a.size() >= 1u ? a[0].AsDouble() : 0.0;
        double den = a.size() >= 2u ? a[1].AsDouble() : 1.0;
        return FVioScriptValue::MakeDouble(std::fabs(den) > 1e-12 ? (num / den) : 0.0);
    });
    vm.RegisterNativeFunction("Divide_VectorVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector u = a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector;
        FVector v = a.size() >= 2u ? a[1].AsVector() : FVector::OneVector;
        return FVioScriptValue::MakeVector(FVector(
            std::fabs(v.X) > 1e-9 ? u.X / v.X : 0.0,
            std::fabs(v.Y) > 1e-9 ? u.Y / v.Y : 0.0,
            std::fabs(v.Z) > 1e-9 ? u.Z / v.Z : 0.0));
    });
    vm.RegisterNativeFunction("Multiply_VectorVector", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector u = a.size() >= 1u ? a[0].AsVector() : FVector::ZeroVector;
        FVector v = a.size() >= 2u ? a[1].AsVector() : FVector::OneVector;
        return FVioScriptValue::MakeVector(FVector(u.X * v.X, u.Y * v.Y, u.Z * v.Z));
    });
    vm.RegisterNativeFunction("RandomFloatInRangeFromStream", [](UObject*, const std::vector<FVioScriptValue>& a) {
        double lo = a.size() >= 2u ? a[1].AsDouble() : 0.0;
        double hi = a.size() >= 3u ? a[2].AsDouble() : 1.0;
        if (lo > hi) std::swap(lo, hi);
        std::uniform_real_distribution<double> dist(lo, hi);
        return FVioScriptValue::MakeDouble(dist(ScriptRng()));
    });
    vm.RegisterNativeFunction("RandomUnitVectorFromStream", [](UObject*, const std::vector<FVioScriptValue>&) {
        std::uniform_real_distribution<double> dz(-1.0, 1.0);
        std::uniform_real_distribution<double> da(0.0, 2.0 * kPi);
        double z = dz(ScriptRng()), ang = da(ScriptRng());
        double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        return FVioScriptValue::MakeVector(FVector(r * std::cos(ang), r * std::sin(ang), z));
    });
    vm.RegisterNativeFunction("GetVectorParameterValue", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeVector(FVector(0.3, 0.55, 0.25));
    });
    vm.RegisterNativeFunction("SetVectorParameterValue", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("HSVToRGB", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector hsv = a.empty() ? FVector(100.0, 0.5, 0.6) : a[0].AsVector();
        return FVioScriptValue::MakeVector(hsv);
    });
    vm.RegisterNativeFunction("RGBToHSV", [](UObject*, const std::vector<FVioScriptValue>& a) {
        FVector rgb = a.empty() ? FVector(0.3, 0.6, 0.2) : a[0].AsVector();
        return FVioScriptValue::MakeVector(rgb);
    });

    vm.RegisterNativeFunction("AppendBox", [resolveDynamicMesh, extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeInt(0);
        // UE5 GeometryScript AppendBox(TargetMesh, PrimitiveOptions, Transform, DimX, DimY, DimZ, StepsX, StepsY, StepsZ, Origin, Debug)
        if (args.size() >= off + 5u) {
            FVector loc = FVector::ZeroVector, scl = FVector::OneVector;
            FRotator rot = FRotator::ZeroRotator;
            extractTransformArg(args[off + 1u], loc, rot, scl);
            double dx = std::max(10.0, std::fabs(args[off + 2u].AsDouble()));
            double dy = std::max(10.0, std::fabs(args[off + 3u].AsDouble()));
            double dz = std::max(10.0, std::fabs(args[off + 4u].AsDouble()));
            int32 orig_mode = (args.size() > off + 8u) ? static_cast<int32>(args[off + 8u].AsInt()) : 0;
            dm->AppendBox(FVector(dx * 0.5, dy * 0.5, dz * 0.5),
                          FTransform(rot, loc, scl), FColor(112, 168, 86, 255), orig_mode);
            return FVioScriptValue::MakeObject(dm);
        }
        FVector he = args.size() > off ? args[off].AsVector() : FVector(50.0, 50.0, 50.0);
        FVector loc = args.size() > off + 1u ? args[off + 1u].AsVector() : FVector::ZeroVector;
        return FVioScriptValue::MakeInt(dm->AppendBox(he, FTransform(FRotator::ZeroRotator, loc, FVector::OneVector)));
    });
    vm.RegisterNativeFunction("AppendCylinder", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeInt(0);
        float rad = args.size() > off ? static_cast<float>(args[off].AsDouble()) : 50.0f;
        float h = args.size() > off + 1u ? static_cast<float>(args[off + 1u].AsDouble()) : 100.0f;
        int32 steps = args.size() > off + 2u ? static_cast<int32>(args[off + 2u].AsInt()) : 16;
        FVector loc = args.size() > off + 3u ? args[off + 3u].AsVector() : FVector::ZeroVector;
        return FVioScriptValue::MakeInt(dm->AppendCylinder(rad, h, steps, FTransform(FRotator::ZeroRotator, loc, FVector::OneVector)));
    });
    vm.RegisterNativeFunction("AppendDisc", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeInt(0);
        float rad = args.size() > off ? static_cast<float>(args[off].AsDouble()) : 50.0f;
        int32 steps = args.size() > off + 1u ? static_cast<int32>(args[off + 1u].AsInt()) : 16;
        FVector loc = args.size() > off + 2u ? args[off + 2u].AsVector() : FVector::ZeroVector;
        return FVioScriptValue::MakeInt(dm->AppendDisc(rad, steps, FTransform(FRotator::ZeroRotator, loc, FVector::OneVector)));
    });
    vm.RegisterNativeFunction("ApplyPerlinNoiseToMesh2D", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        float freq = args.size() > off ? static_cast<float>(args[off].AsDouble()) : 0.02f;
        float amp = args.size() > off + 1u ? static_cast<float>(args[off + 1u].AsDouble()) : 25.0f;
        float seed = args.size() > off + 2u ? static_cast<float>(args[off + 2u].AsDouble()) : 0.0f;
        dm->ApplyPerlinNoise2D(freq, amp, seed);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("ComputeSplitNormals", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        dm->ComputeSplitNormals();
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("ComputeSmoothNormals", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        dm->ComputeSmoothNormals();
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("CommitDynamicMesh", [resolveDynamicMesh, resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        bool coll = args.size() > off ? args[off].AsBool() : true;
        bool ok = dm->CommitToRenderMesh(coll);
        if (ok && IsIslandDynamicMesh(dm)) {
            if (!dm->bIslandWelded || dm->WeldedGridSize == 0) dm->WeldAndRemeshIsland();
            EnsureIslandMaterialBindings(dm);
            if (UWorld* w = resolveWorld(ctx ? ctx : static_cast<UObject*>(dm->GetOwner()))) {
                EnsureStylizedOceanForIsland(w, dm);
                SeatAllCropoutPropsOnIsland(w);
            }
        }
        return FVioScriptValue::MakeBool(ok);
    });

    // GeometryScript & UCanvasRenderTarget2D K2 natives (Cropout procedural island workflow)
    vm.RegisterNativeFunction("AppendRoundRectangleXY", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeInt(0);
        double w = args.size() > off ? args[off].AsDouble() : 200.0;
        double h = args.size() > off + 1u ? args[off + 1u].AsDouble() : 200.0;
        FVector loc = args.size() > off + 2u ? args[off + 2u].AsVector() : FVector::ZeroVector;
        return FVioScriptValue::MakeInt(dm->AppendBox(FVector(w * 0.5, h * 0.5, 25.0), FTransform(FRotator::ZeroRotator, loc, FVector::OneVector)));
    });
    vm.RegisterNativeFunction("ApplyPerlinNoiseToMesh", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        float freq = args.size() > off ? static_cast<float>(args[off].AsDouble()) : 0.01f;
        float amp = args.size() > off + 1u ? static_cast<float>(args[off + 1u].AsDouble()) : 30.0f;
        float seed = args.size() > off + 2u ? static_cast<float>(args[off + 2u].AsDouble()) : 0.0f;
        dm->ApplyPerlinNoise2D(freq, amp, seed);
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("SetDynamicMeshCollisionFromMesh", [resolveDynamicMesh, resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm || !dm->CommitToRenderMesh(true)) return FVioScriptValue::MakeBool(false);
        if (IsIslandDynamicMesh(dm)) {
            if (!dm->bIslandWelded || dm->WeldedGridSize == 0) dm->WeldAndRemeshIsland();
            EnsureIslandMaterialBindings(dm);
            if (UWorld* w = resolveWorld(ctx ? ctx : static_cast<UObject*>(dm->GetOwner()))) {
                EnsureStylizedOceanForIsland(w, dm);
                SeatAllCropoutPropsOnIsland(w);
            }
        }
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("GenerateIslandElevationScatter", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeInt(0);
        if (IsIslandDynamicMesh(dm) && (!dm->bIslandWelded || dm->WeldedGridSize == 0)) {
            dm->WeldAndRemeshIsland();
        }
        FVioIslandScatterConfig cfg{};
        if (args.size() > off) cfg.seed = static_cast<uint64_t>(std::max<int64_t>(1, args[off].AsInt()));
        if (args.size() > off + 1u) cfg.target_trees = static_cast<int32>(std::clamp<int64_t>(args[off + 1u].AsInt(), 0, 256));
        if (args.size() > off + 2u) cfg.target_stones = static_cast<int32>(std::clamp<int64_t>(args[off + 2u].AsInt(), 0, 256));
        if (args.size() > off + 3u) cfg.target_bushes = static_cast<int32>(std::clamp<int64_t>(args[off + 3u].AsInt(), 0, 256));
        if (args.size() > off + 4u) cfg.target_building_pads = static_cast<int32>(std::clamp<int64_t>(args[off + 4u].AsInt(), 0, 64));
        auto slots = dm->GenerateElevationBandScatter(cfg);
        const int64_t count = static_cast<int64_t>(slots.size());
        {
            std::lock_guard<std::mutex> lk(CropoutIslandMutex());
            IslandScatterCacheByMeshId()[dm->DynamicMeshId] = std::move(slots);
        }
        return FVioScriptValue::MakeInt(count);
    });
    vm.RegisterNativeFunction("CopyMeshFromStaticMesh", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        return FVioScriptValue::MakeBool(dm->AppendBox(FVector(50.0, 50.0, 50.0)) > 0);
    });

    vm.RegisterNativeFunction("AppendCone", [resolveDynamicMesh, extractTransformArg](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeInt(0);
        // UE5 GeometryScript AppendCone(TargetMesh, PrimitiveOptions, Transform, BaseRadius, TopRadius, Height, RadialSteps, HeightSteps, bCapped, Origin, Debug)
        if (args.size() >= off + 6u) {
            FVector loc = FVector::ZeroVector, scl = FVector::OneVector;
            FRotator rot = FRotator::ZeroRotator;
            extractTransformArg(args[off + 1u], loc, rot, scl);
            float base_r = static_cast<float>(std::max(10.0, std::fabs(args[off + 2u].AsDouble())));
            float top_r = static_cast<float>(std::max(1.0, std::fabs(args[off + 3u].AsDouble())));
            float h = static_cast<float>(std::max(10.0, std::fabs(args[off + 4u].AsDouble())));
            int32 rsteps = static_cast<int32>(std::clamp<int64_t>(args[off + 5u].AsInt(), 6, 48));
            int32 hsteps = (args.size() > off + 6u) ? static_cast<int32>(std::clamp<int64_t>(args[off + 6u].AsInt(), 1, 8)) : 2;
            int32 orig_mode = (args.size() > off + 8u) ? static_cast<int32>(args[off + 8u].AsInt()) : 0;
            dm->AppendCone(base_r, top_r, h, rsteps,
                           FTransform(rot, loc, scl), FColor(106, 174, 82, 255), orig_mode, hsteps);
            return FVioScriptValue::MakeObject(dm);
        }
        float base_r = args.size() > off ? static_cast<float>(args[off].AsDouble()) : 100.0f;
        float top_r = args.size() > off + 1u ? static_cast<float>(args[off + 1u].AsDouble()) : 60.0f;
        float h = args.size() > off + 2u ? static_cast<float>(args[off + 2u].AsDouble()) : 100.0f;
        int32 steps = args.size() > off + 3u ? static_cast<int32>(args[off + 3u].AsInt()) : 24;
        FVector loc = args.size() > off + 4u ? args[off + 4u].AsVector() : FVector::ZeroVector;
        return FVioScriptValue::MakeInt(dm->AppendCone(base_r, top_r, h, steps, FTransform(FRotator::ZeroRotator, loc, FVector::OneVector)));
    });
    vm.RegisterNativeFunction("ApplyIterativeSmoothingToMesh", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        int32 iters = 2;
        float alpha = 0.35f;
        if (args.size() > off && (args[off].IsInt() || args[off].IsDouble()) && args[off].AsInt() > 0) {
            iters = static_cast<int32>(args[off].AsInt());
        }
        if (args.size() > off + 1u && (args[off + 1u].IsDouble() || args[off + 1u].IsInt()) && args[off + 1u].AsDouble() > 0.0) {
            alpha = static_cast<float>(args[off + 1u].AsDouble());
        }
        dm->ApplyIterativeSmoothing(iters, alpha);
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("ApplyDisplaceFromTextureMap", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeBool(false);
        Uuid7 rt_id;
        float mag = 160.0f;
        float span = 4000.0f;
        for (size_t i = off; i < args.size(); ++i) {
            if (args[i].IsString() && rt_id.IsNil()) {
                Uuid7 parsed;
                if (Uuid7::FromString(args[i].AsString().Std(), parsed)) rt_id = parsed;
            } else if (args[i].IsInt() || args[i].IsDouble()) {
                if (i == off + 1u) mag = static_cast<float>(args[i].AsDouble());
                else if (i == off + 2u) span = std::max(10.0f, static_cast<float>(args[i].AsDouble()));
            }
        }
        if (rt_id.IsValid()) {
            const float half = span * 0.5f;
            for (int32 vi = 0; vi < dm->Positions.Num(); ++vi) {
                float u = std::clamp((static_cast<float>(dm->Positions[vi].X) + half) / span, 0.0f, 1.0f);
                float v = std::clamp((static_cast<float>(dm->Positions[vi].Y) + half) / span, 0.0f, 1.0f);
                float h = FVioRenderTargetRegistry::Get().Sample(rt_id, u, v).R;
                dm->Positions[vi].Z += static_cast<double>(h * mag);
            }
            dm->ComputeSmoothNormals();
            if (dm->bAutoCommitOnEdit) dm->CommitToRenderMesh(true);
        }
        return FVioScriptValue::MakeBool(rt_id.IsValid());
    });
    vm.RegisterNativeFunction("ReleaseAllComputeMeshes", [resolveDynamicMesh, resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        if (auto* dm = resolveDynamicMesh(ctx, args, off)) {
            if (dm->GetTriangleCount() > 0) {
                dm->ApplySolidifyAndElevationColor();
                dm->CommitToRenderMesh(true);
                EnsureIslandMaterialBindings(dm);
                if (UWorld* w = resolveWorld(ctx ? ctx : static_cast<UObject*>(dm->GetOwner()))) {
                    EnsureStylizedOceanForIsland(w, dm);
                    SeatAllCropoutPropsOnIsland(w);
                }
            }
        }
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("ApplyMeshSolidify", [resolveDynamicMesh, resolveWorld](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm) return FVioScriptValue::MakeObject(nullptr);
        dm->ApplySolidifyAndElevationColor();
        dm->CommitToRenderMesh(true);
        if (IsIslandDynamicMesh(dm)) {
            EnsureIslandMaterialBindings(dm);
            if (UWorld* w = resolveWorld(ctx ? ctx : static_cast<UObject*>(dm->GetOwner()))) {
                EnsureStylizedOceanForIsland(w, dm);
                SeatAllCropoutPropsOnIsland(w);
            }
        }
        return FVioScriptValue::MakeObject(dm);
    });
    vm.RegisterNativeFunction("SetDynamicMeshMaterial", [resolveDynamicMesh](UObject* ctx, const std::vector<FVioScriptValue>& args) {
        size_t off = 0u;
        auto* dm = resolveDynamicMesh(ctx, args, off);
        if (!dm || args.size() <= off) return FVioScriptValue::MakeBool(false);
        UMaterialInterface* mat = args[off].IsObject()
            ? Cast<UMaterialInterface>(args[off].AsObject())
            : LoadObject<UMaterialInterface>(nullptr, args[off].AsString().Std().c_str());
        if (!mat) return FVioScriptValue::MakeBool(false);
        dm->SetMaterial(0, mat);
        EnsureIslandMaterialBindings(dm);
        return FVioScriptValue::MakeBool(true);
    });
    auto createRtFn = [](UObject*, const std::vector<FVioScriptValue>& args) {
        int w = args.size() >= 1u ? static_cast<int>(args[0].AsInt()) : 128;
        int h = args.size() >= 2u ? static_cast<int>(args[1].AsInt()) : 128;
        Uuid7 id = FVioRenderTargetRegistry::Get().Create(w, h);
        return FVioScriptValue::MakeString(id.ToString().c_str());
    };
    vm.RegisterNativeFunction("CreateRenderTarget2D", createRtFn);
    vm.RegisterNativeFunction("CreateCanvasRenderTarget2D", createRtFn);
    vm.RegisterNativeFunction("BeginDrawCanvasToRenderTarget", [](UObject*, const std::vector<FVioScriptValue>& args) {
        return args.empty() ? FVioScriptValue::MakeString("") : args[0];
    });
    vm.RegisterNativeFunction("EndDrawCanvasToRenderTarget", [](UObject*, const std::vector<FVioScriptValue>&) {
        return FVioScriptValue::MakeBool(true);
    });
    vm.RegisterNativeFunction("ClearRenderTarget2D", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.empty()) return FVioScriptValue::MakeBool(false);
        Uuid7 id;
        if (!Uuid7::FromString(args[0].AsString().Std(), id)) return FVioScriptValue::MakeBool(false);
        float r = args.size() >= 2u ? static_cast<float>(args[1].AsDouble()) : 0.0f;
        float g = args.size() >= 3u ? static_cast<float>(args[2].AsDouble()) : 0.0f;
        float b = args.size() >= 4u ? static_cast<float>(args[3].AsDouble()) : 0.0f;
        float a = args.size() >= 5u ? static_cast<float>(args[4].AsDouble()) : 1.0f;
        return FVioScriptValue::MakeBool(FVioRenderTargetRegistry::Get().Clear(id, r, g, b, a));
    });
    auto drawCircleRtFn = [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 4u) return FVioScriptValue::MakeBool(false);
        Uuid7 id;
        if (!Uuid7::FromString(args[0].AsString().Std(), id)) return FVioScriptValue::MakeBool(false);
        float u = static_cast<float>(args[1].AsDouble());
        float v = static_cast<float>(args[2].AsDouble());
        float rad = static_cast<float>(args[3].AsDouble());
        float val = args.size() >= 5u ? static_cast<float>(args[4].AsDouble()) : 1.0f;
        return FVioScriptValue::MakeBool(FVioRenderTargetRegistry::Get().DrawCircle(id, u, v, rad, val, val, val, 1.0f));
    };
    vm.RegisterNativeFunction("DrawCircleToRenderTarget2D", drawCircleRtFn);
    vm.RegisterNativeFunction("DrawMaterialToRenderTarget", drawCircleRtFn);
    vm.RegisterNativeFunction("K2_DrawTexture", drawCircleRtFn);
    vm.RegisterNativeFunction("K2_DrawPolygon", drawCircleRtFn);
    vm.RegisterNativeFunction("SampleRenderTargetPixel", [](UObject*, const std::vector<FVioScriptValue>& args) {
        if (args.size() < 3u) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        Uuid7 id;
        if (!Uuid7::FromString(args[0].AsString().Std(), id)) return FVioScriptValue::MakeVector(FVector::ZeroVector);
        FLinearColor c = FVioRenderTargetRegistry::Get().Sample(id, static_cast<float>(args[1].AsDouble()),
                                                                static_cast<float>(args[2].AsDouble()));
        return FVioScriptValue::MakeVector(FVector(c.R, c.G, c.B));
    });
}

void RegisterBlueprintRuntimeNatives() {
    static std::once_flag once;
    std::call_once(once, []() {
        RegisterStandardK2Natives(VioScriptVM::Get(), nullptr);
    });
}

std::shared_ptr<FVioBlueprintAsset> LoadBlueprintAssetRuntime(const std::string& disk_path) {
    if (disk_path.empty()) return nullptr;
    const bool is_json_bp = (disk_path.size() >= 11 &&
                             disk_path.compare(disk_path.size() - 11, 11, ".viobp.json") == 0);
    if (!is_json_bp) {
        auto& C = GetBpCache();
        std::lock_guard<std::mutex> lk(C.mutex);
        auto it = C.by_path.find(disk_path);
        if (it != C.by_path.end()) return it->second;
    }

    auto asset = std::make_shared<FVioBlueprintAsset>();
    asset->blueprint_id = Uuid7::New();
    asset->disk_path = disk_path;

    if (is_json_bp) {
        FString txt;
        TSharedPtr<FJsonObject> root;
        if (FFileHelper::LoadFileToString(txt, disk_path.c_str()) &&
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
            FString id_s;
            if (root->TryGetStringField(TEXT("asset_id"), id_s)) {
                Uuid7 parsed_id;
                if (Uuid7::FromString(id_s.Std(), parsed_id) && parsed_id.IsValid()) {
                    asset->blueprint_id = parsed_id;
                }
            }
            const TSharedPtr<FJsonObject>* props_obj = nullptr;
            if (root->TryGetObjectField(TEXT("properties"), props_obj) && props_obj && props_obj->IsValid()) {
                for (const auto& [pk, pv] : (*props_obj)->Values) {
                    if (!pv) continue;
                    if (pv->Type == EJson::Boolean) {
                        asset->default_properties[pk.Std()] = FVioScriptValue::MakeBool(pv->AsBool());
                    } else if (pv->Type == EJson::Number) {
                        asset->default_properties[pk.Std()] = FVioScriptValue::MakeDouble(pv->AsNumber());
                    } else if (pv->Type == EJson::String) {
                        asset->default_properties[pk.Std()] = FVioScriptValue::MakeString(pv->AsString());
                    } else if (pv->Type == EJson::Array && pv->AsArray().Num() >= 3) {
                        const auto& a = pv->AsArray();
                        asset->default_properties[pk.Std()] = FVioScriptValue::MakeVector(
                            FVector(a[0]->AsNumber(), a[1]->AsNumber(), a[2]->AsNumber()));
                    }
                }
            }
            const TArray<TSharedPtr<FJsonValue>>* events_arr = nullptr;
            if (root->TryGetArrayField(TEXT("events"), events_arr) && events_arr) {
                for (const auto& ev_val : *events_arr) {
                    if (!ev_val || ev_val->Type != EJson::Object) continue;
                    auto ev_obj = ev_val->AsObject();
                    FString ev_name;
                    if (!ev_obj->TryGetStringField(TEXT("name"), ev_name) || ev_name.IsEmpty()) continue;

                    FVioScriptBytecodeBuilder b;
                    const TArray<TSharedPtr<FJsonValue>>* acts = nullptr;
                    if (ev_obj->TryGetArrayField(TEXT("actions"), acts) && acts) {
                        for (const auto& av : *acts) {
                            if (!av || av->Type != EJson::Object) continue;
                            auto ao = av->AsObject();
                            std::string op = ao->GetStringField(TEXT("op")).Std();
                            std::string target = ao->GetStringField(TEXT("target")).Std();
                            if (op == "set_property" && !target.empty()) {
                                if (auto* val_ptr = ao->Values.Find(TEXT("value")); val_ptr && *val_ptr) {
                                    const auto& jv = *val_ptr;
                                    if (jv->Type == EJson::Boolean) b.EmitBool(jv->AsBool());
                                    else if (jv->Type == EJson::Number) b.EmitDoubleConst(jv->AsNumber());
                                    else if (jv->Type == EJson::String) b.EmitStringConst(jv->AsString());
                                    else if (jv->Type == EJson::Array && jv->AsArray().Num() >= 3) {
                                        const auto& va = jv->AsArray();
                                        b.EmitVectorConst(FVector(va[0]->AsNumber(), va[1]->AsNumber(), va[2]->AsNumber()));
                                    }
                                    b.EmitStoreProp(target.c_str());
                                }
                            } else if (op == "add_property" && !target.empty()) {
                                double delta = 0.0;
                                ao->TryGetNumberField(TEXT("value"), delta);
                                b.EmitLoadProp(target.c_str())
                                 .EmitDoubleConst(delta)
                                 .EmitAdd()
                                 .EmitStoreProp(target.c_str());
                            } else if (op == "set_location" || op == "move_actor") {
                                FVector loc = FVector::ZeroVector;
                                const TArray<TSharedPtr<FJsonValue>>* la = nullptr;
                                if (ao->TryGetArrayField(TEXT("location"), la) && la && la->Num() >= 3) {
                                    loc = FVector((*la)[0]->AsNumber(), (*la)[1]->AsNumber(), (*la)[2]->AsNumber());
                                } else if (ao->TryGetArrayField(TEXT("value"), la) && la && la->Num() >= 3) {
                                    loc = FVector((*la)[0]->AsNumber(), (*la)[1]->AsNumber(), (*la)[2]->AsNumber());
                                }
                                b.EmitVectorConst(loc).EmitSetActorLocation();
                            } else if (op == "log") {
                                std::string msg = ao->GetStringField(TEXT("message")).Std();
                                if (msg.empty()) msg = ao->GetStringField(TEXT("value")).Std();
                                b.EmitStringConst(msg.c_str()).EmitCallNative("PrintString", 1);
                            }
                        }
                    }
                    b.EmitEnd();
                    VioScriptProgram prog;
                    prog.program_id = Uuid7::New();
                    prog.bytecode = b.Build();
                    asset->function_names.push_back(ev_name.Std());
                    asset->functions.emplace(ev_name.Std(), std::move(prog));
                }
            }
        }
    } else {
        std::unordered_map<std::string, VioScriptProgram> funcs;
        if (ExtractUAssetBlueprintFunctions(disk_path, funcs)) {
            for (auto& [name, prog] : funcs) {
                asset->function_names.push_back(name);
                asset->functions.emplace(name, std::move(prog));
            }
        }
    }

    {
        auto& C = GetBpCache();
        std::lock_guard<std::mutex> lk(C.mutex);
        C.by_path[disk_path] = asset;
    }
    return asset;
}

Uuid7 UVioBlueprintRuntimeComponent::ScheduleDelay(float seconds, std::string resume_function, std::function<void()> on_complete) {
    FVioLatentDelay d;
    d.delay_id = Uuid7::New();
    d.remaining_seconds = std::max(0.0f, seconds);
    d.resume_function = std::move(resume_function);
    d.on_complete = std::move(on_complete);
    d.completed = false;
    Uuid7 id = d.delay_id;
    ActiveDelays.push_back(std::move(d));
    return id;
}

Uuid7 UVioBlueprintRuntimeComponent::ScheduleRetriggerableDelay(const std::string& tag_key,
                                                                float seconds,
                                                                std::string resume_function,
                                                                std::function<void()> on_complete) {
    AActor* owner = GetOwner();
    if (owner) ActiveRuntimesByActorId()[owner->ObjectId] = this;
    UWorld* world = owner ? owner->GetWorld() : nullptr;
    return FVioLatentActionManager::Get().ScheduleRetriggerableDelay(
        world, owner, tag_key, seconds, std::move(resume_function),
        on_complete ? [cb = std::move(on_complete)](const FVioScriptValue&) { cb(); }
                    : std::function<void(const FVioScriptValue&)>{});
}

Uuid7 UVioBlueprintRuntimeComponent::ScheduleAsyncLoadAsset(const std::string& asset_path,
                                                            bool load_class,
                                                            std::string resume_function,
                                                            std::function<void(UObject*)> on_complete) {
    AActor* owner = GetOwner();
    if (owner) ActiveRuntimesByActorId()[owner->ObjectId] = this;
    UWorld* world = owner ? owner->GetWorld() : nullptr;
    return FVioLatentActionManager::Get().ScheduleAsyncLoad(
        world, owner, asset_path, load_class, std::move(resume_function),
        on_complete ? [cb = std::move(on_complete)](const FVioScriptValue& v) { cb(v.IsObject() ? v.AsObject() : nullptr); }
                    : std::function<void(const FVioScriptValue&)>{});
}

Uuid7 UVioBlueprintRuntimeComponent::AddTimeline(FVioTimelineInstance timeline) {
    if (timeline.timeline_id.IsNil()) timeline.timeline_id = Uuid7::New();
    Uuid7 id = timeline.timeline_id;
    Timelines[id] = std::move(timeline);
    return id;
}

FVioTimelineInstance* UVioBlueprintRuntimeComponent::FindTimeline(const Uuid7& timeline_id) {
    auto it = Timelines.find(timeline_id);
    return it != Timelines.end() ? &it->second : nullptr;
}

FVioBlueprintDispatcher& UVioBlueprintRuntimeComponent::GetOrCreateDispatcher(const std::string& dispatcher_name) {
    auto& d = Dispatchers[dispatcher_name];
    if (d.name.empty()) d.name = dispatcher_name;
    return d;
}

void UVioBlueprintRuntimeComponent::TickLatentAndTimelines(float DeltaSeconds) {
    if (DeltaSeconds <= 0.0f) return;

    // 1. Tick latent delays
    std::vector<FVioLatentDelay> ready;
    for (auto& d : ActiveDelays) {
        if (d.completed) continue;
        d.remaining_seconds -= DeltaSeconds;
        if (d.remaining_seconds <= 0.0f) {
            d.completed = true;
            ready.push_back(d);
        }
    }
    ActiveDelays.erase(
        std::remove_if(ActiveDelays.begin(), ActiveDelays.end(), [](const FVioLatentDelay& d) { return d.completed; }),
        ActiveDelays.end());
    for (auto& d : ready) {
        if (!d.resume_function.empty()) CallFunction(d.resume_function);
        if (d.on_complete) d.on_complete();
    }

    // 2. Tick active timelines
    for (auto& [id, tl] : Timelines) {
        tl.Tick(DeltaSeconds);
    }
}

bool UVioBlueprintRuntimeComponent::CallFunction(const std::string& func_name,
                                                 FVioScriptValue* out_return,
                                                 const std::vector<FVioScriptValue>& args,
                                                 std::vector<FVioVmTraceEntry>* trace_out,
                                                 uint32_t max_trace_steps) {
    if (!BlueprintAsset) return false;
    auto it = BlueprintAsset->functions.find(func_name);
    if (it == BlueprintAsset->functions.end()) return false;
    RegisterBlueprintRuntimeNatives();
    AActor* owner = GetOwner();
    if (owner) ActiveRuntimesByActorId()[owner->ObjectId] = this;
    UObject* ctx = owner ? static_cast<UObject*>(owner) : static_cast<UObject*>(this);
    auto& vm = VioScriptVM::Get();
    vm.SetTolerantUnknownCalls(true);
    if (trace_out) vm.SetTraceSink(trace_out, max_trace_steps);
    bool ok = it->second.ExecuteOnVM(ctx, out_return, args);
    if (trace_out) vm.SetTraceSink(nullptr);
    vm.SetTolerantUnknownCalls(false);
    return ok;
}

bool UVioBlueprintRuntimeComponent::CallUbergraphEntryPoint(uint32_t entry_byte_offset,
                                                            const std::string& ubergraph_name,
                                                            FVioScriptValue* out_return,
                                                            const std::vector<FVioScriptValue>& args) {
    if (!BlueprintAsset) return false;
    const VioScriptProgram* prog = nullptr;
    if (!ubergraph_name.empty()) {
        auto it = BlueprintAsset->functions.find(ubergraph_name);
        if (it != BlueprintAsset->functions.end()) prog = &it->second;
    }
    if (!prog) {
        for (const auto& [name, fn] : BlueprintAsset->functions) {
            if (name.rfind("ExecuteUbergraph", 0) == 0) {
                prog = &fn;
                break;
            }
        }
    }
    if (!prog) return false;
    RegisterBlueprintRuntimeNatives();
    AActor* owner = GetOwner();
    if (owner) ActiveRuntimesByActorId()[owner->ObjectId] = this;
    UObject* ctx = owner ? static_cast<UObject*>(owner) : static_cast<UObject*>(this);
    auto& vm = VioScriptVM::Get();
    vm.SetTolerantUnknownCalls(true);
    bool ok = prog->ExecuteOnVMAtOffset(ctx, entry_byte_offset, out_return, args);
    vm.SetTolerantUnknownCalls(false);
    return ok;
}

namespace {
std::unordered_map<Uuid7, std::shared_ptr<FVioBlueprintAsset>>& ObjectBlueprintAssetMap() {
    static std::unordered_map<Uuid7, std::shared_ptr<FVioBlueprintAsset>> M;
    return M;
}
} // namespace

static bool ReflectedPropToScriptValue(const FReflectedPropValue& pval, FVioScriptValue& out_val) {
    switch (pval.kind) {
        case EReflectedValueKind::Bool:
            out_val = FVioScriptValue::MakeBool(pval.bool_val);
            return true;
        case EReflectedValueKind::Int:
            out_val = FVioScriptValue::MakeInt(pval.int_val);
            return true;
        case EReflectedValueKind::Float:
        case EReflectedValueKind::Double:
            out_val = FVioScriptValue::MakeDouble(pval.double_val);
            return true;
        case EReflectedValueKind::String:
        case EReflectedValueKind::Name:
        case EReflectedValueKind::ObjectPath:
        case EReflectedValueKind::ClassPath:
        case EReflectedValueKind::GameplayTag:
            out_val = FVioScriptValue::MakeString(FString(pval.str_val));
            return true;
        case EReflectedValueKind::Vector:
            out_val = FVioScriptValue::MakeVector(pval.vec_val);
            return true;
        case EReflectedValueKind::Rotator:
            out_val = FVioScriptValue::MakeVector(FVector(pval.rot_val.Pitch, pval.rot_val.Yaw, pval.rot_val.Roll));
            return true;
        case EReflectedValueKind::Array: {
            std::vector<FVioScriptValue> arr;
            arr.reserve(pval.array_val.size());
            for (const auto& elem : pval.array_val) {
                FVioScriptValue ev;
                if (ReflectedPropToScriptValue(elem, ev)) arr.push_back(std::move(ev));
            }
            out_val = FVioScriptValue::MakeArray(std::move(arr));
            return true;
        }
        case EReflectedValueKind::Map: {
            std::unordered_map<std::string, FVioScriptValue> mp;
            for (const auto& [k, v] : pval.map_val) {
                FVioScriptValue mv;
                if (ReflectedPropToScriptValue(v, mv)) mp[k] = std::move(mv);
            }
            out_val = FVioScriptValue::MakeStruct("Struct", std::move(mp));
            return true;
        }
        default:
            return false;
    }
}

bool AttachBlueprintAssetToObject(UObject* obj, const std::string& blueprint_disk_path) {
    if (!obj || blueprint_disk_path.empty()) return false;
    auto asset = LoadBlueprintAssetRuntime(blueprint_disk_path);
    if (!asset || asset->functions.empty()) return false;
    ObjectBlueprintAssetMap()[obj->ObjectId] = std::move(asset);
    std::unordered_map<std::string, FReflectedPropValue> cdo_props;
    if (ExtractUAssetObjectProperties(blueprint_disk_path, cdo_props)) {
        auto& vm = VioScriptVM::Get();
        for (const auto& [pname, pval] : cdo_props) {
            FVioScriptValue sv;
            if (ReflectedPropToScriptValue(pval, sv)) {
                vm.SetDynamicProperty(obj->ObjectId, pname, std::move(sv));
            }
        }
    }
    return true;
}

std::shared_ptr<FVioBlueprintAsset> FindBlueprintAssetForObject(const Uuid7& object_id) {
    auto it = ObjectBlueprintAssetMap().find(object_id);
    return (it != ObjectBlueprintAssetMap().end()) ? it->second : nullptr;
}

UVioBlueprintRuntimeComponent* FindBlueprintRuntimeForActor(const Uuid7& actor_id) {
    auto it = ActiveRuntimesByActorId().find(actor_id);
    return (it != ActiveRuntimesByActorId().end()) ? it->second : nullptr;
}

namespace {
struct OpenLevelHookState {
    std::mutex mutex;
    OpenLevelCallback callback;
    std::string last_target;
};
OpenLevelHookState& GetOpenLevelState() {
    static OpenLevelHookState S;
    return S;
}
} // namespace

void SetOpenLevelHandler(OpenLevelCallback cb) {
    auto& st = GetOpenLevelState();
    std::lock_guard<std::mutex> lk(st.mutex);
    st.callback = std::move(cb);
}

bool RequestOpenLevel(UWorld* world, const std::string& level_name) {
    if (level_name.empty()) return false;
    OpenLevelCallback cb;
    {
        auto& st = GetOpenLevelState();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.last_target = level_name;
        cb = st.callback;
    }
    if (cb) return cb(world, level_name);
    if (world) {
        std::string map_spec = level_name;
        if (map_spec[0] != '/') map_spec = "/Game/" + map_spec;
        UMapLoadResult lr = LoadLevelIntoWorld(world, map_spec);
        return lr.ok;
    }
    return false;
}

std::string GetLastOpenLevelTarget() {
    auto& st = GetOpenLevelState();
    std::lock_guard<std::mutex> lk(st.mutex);
    return st.last_target;
}

bool UVioBlueprintRuntimeComponent::ExecuteConstructionScript() {
    bConstructionExecuted = true;
    return CallFunction("UserConstructionScript");
}

bool UVioBlueprintRuntimeComponent::ExecuteBeginPlay() {
    if (bBeginPlayExecuted) return true;
    bBeginPlayExecuted = true;
    return CallFunction("ReceiveBeginPlay");
}

bool UVioBlueprintRuntimeComponent::ExecuteTick(float DeltaSeconds) {
    TickCount++;
    TickLatentAndTimelines(DeltaSeconds);
    return CallFunction("ReceiveTick", nullptr, {FVioScriptValue::MakeDouble(static_cast<double>(DeltaSeconds))});
}

UVioBlueprintRuntimeComponent* AttachBlueprintRuntimeToActor(AActor* actor, const std::string& blueprint_disk_path) {
    if (!actor || blueprint_disk_path.empty()) return nullptr;
    auto bp_asset = LoadBlueprintAssetRuntime(blueprint_disk_path);
    if (!bp_asset || (bp_asset->functions.empty() && bp_asset->default_properties.empty())) return nullptr;

    auto* comp = NewObject<UVioBlueprintRuntimeComponent>(actor, FName(TEXT("BlueprintRuntime")));
    comp->BlueprintAsset = std::move(bp_asset);
    // Hydrate authored .viobp.json default properties into ScriptVariables & VM dynamic properties
    for (const auto& [pname, pval] : comp->BlueprintAsset->default_properties) {
        comp->ScriptVariables[pname] = pval;
        VioScriptVM::Get().SetDynamicProperty(actor->ObjectId, pname, pval);
    }
    // Hydrate CDO default properties into ScriptVariables so Blueprint functions read authentic .uasset defaults
    std::unordered_map<std::string, FReflectedPropValue> cdo_props;
    if (ExtractUAssetObjectProperties(blueprint_disk_path, cdo_props)) {
        for (const auto& [pname, pval] : cdo_props) {
            FVioScriptValue sv;
            if (ReflectedPropToScriptValue(pval, sv)) {
                comp->ScriptVariables[pname] = std::move(sv);
            }
        }
    }
    comp->RegisterComponent();
    ActiveRuntimesByActorId()[actor->ObjectId] = comp;
    comp->ExecuteConstructionScript();
    return comp;
}

void TickWorldBlueprintRuntimes(UWorld* world, float delta_seconds) {
    if (!world) return;
    // Tick per-world UUIDv7 latent actions (Delay / RetriggerableDelay / AsyncLoadAsset)
    FVioLatentActionManager::Get().TickWorld(world, delta_seconds);
    // Snapshot actors so Blueprint BeginPlay/Tick spawning new actors never invalidates iteration
    if (!ActiveRuntimesByActorId().empty()) {
        TArray<AActor*> snap = world->Actors;
        for (AActor* actor : snap) {
            if (!actor || actor->bHidden) continue;
            auto it = ActiveRuntimesByActorId().find(actor->ObjectId);
            if (it == ActiveRuntimesByActorId().end() || !it->second) continue;
            auto* rt = it->second;
            if (!rt->bBeginPlayExecuted) rt->ExecuteBeginPlay();
            rt->ExecuteTick(delta_seconds);
        }
    }
    // Tick active Cropout villager harvest, town-center deposit, and building construction cycles
    TickCropoutVillagerTasks(world, delta_seconds);

    // Ensure any runtime-generated island has welded terrain, stylized M_Island bindings, surrounding ocean, and seated props
    for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
        if (!pc || pc->PrimitiveKind != EPrimitiveKind::ProceduralMesh) continue;
        AActor* actor = pc->GetOwner();
        if (!::IsValid(actor) || actor->bHidden) continue;
        if (auto* dm = Cast<UVioDynamicMeshComponent>(pc); dm && IsIslandDynamicMesh(dm)) {
            if (!dm->bIslandWelded || dm->WeldedGridSize == 0) dm->WeldAndRemeshIsland();
            EnsureIslandMaterialBindings(dm);
            EnsureStylizedOceanForIsland(world, dm);
            const uint64_t rev = std::max<uint64_t>(1u, dm->GeometryRevision);
            bool need_seat = false;
            {
                std::lock_guard<std::mutex> lk(CropoutIslandMutex());
                auto& last_rev = LastSeatedIslandRevByWorldId()[world->ObjectId];
                if (last_rev != rev) {
                    last_rev = rev;
                    need_seat = true;
                }
            }
            if (need_seat) SeatAllCropoutPropsOnIsland(world);
            break;
        }
    }
}

bool BindUserWidgetButtonEvent(UUserWidget* widget,
                               const std::string& button_name,
                               const std::string& event_name,
                               const std::string& bp_func_name) {
    if (!widget || !widget->BlueprintAsset || button_name.empty() || bp_func_name.empty()) return false;
    if (widget->BlueprintAsset->functions.find(bp_func_name) == widget->BlueprintAsset->functions.end()) return false;
    auto w = widget->FindWidgetByName(button_name);
    auto* btn = dynamic_cast<FVioButton*>(w.get());
    if (!btn) return false;

    const Uuid7 uw_id = widget->ObjectId;
    auto bp_asset = widget->BlueprintAsset;
    auto invoke = [uw_id, bp_asset, bp_func_name]() {
        if (!bp_asset) return;
        auto fit = bp_asset->functions.find(bp_func_name);
        if (fit == bp_asset->functions.end()) return;
        RegisterBlueprintRuntimeNatives();
        UObject* ctx = ObjectRegistry::Get().FindObjectById(uw_id);
        auto& vm = VioScriptVM::Get();
        vm.SetTolerantUnknownCalls(true);
        fit->second.ExecuteOnVM(ctx);
        vm.SetTolerantUnknownCalls(false);
    };

    const std::string ev = LowerCopy(event_name);
    if (ev == "onclicked" || ev == "clicked" || ev.empty()) {
        btn->OnClicked.BindLambda(invoke);
        widget->WidgetEventBindings[button_name + ":OnClicked"] = bp_func_name;
        return true;
    }
    if (ev == "onpressed" || ev == "pressed") {
        btn->OnPressed.BindLambda(invoke);
        widget->WidgetEventBindings[button_name + ":OnPressed"] = bp_func_name;
        return true;
    }
    if (ev == "onhovered" || ev == "hovered") {
        btn->OnHovered.BindLambda(invoke);
        widget->WidgetEventBindings[button_name + ":OnHovered"] = bp_func_name;
        return true;
    }
    return false;
}

size_t BindUserWidgetEventsToBlueprint(UUserWidget* widget, const std::string& bp_disk_path) {
    if (!widget) return 0u;
    if (!widget->BlueprintAsset && !bp_disk_path.empty()) {
        widget->BlueprintAsset = LoadBlueprintAssetRuntime(bp_disk_path);
    }
    if (!widget->BlueprintAsset || widget->BlueprintAsset->functions.empty()) return 0u;

    size_t bound_count = 0u;
    for (const auto& [wname, wid] : widget->WidgetNameToId) {
        auto w = widget->FindWidgetById(wid);
        if (!dynamic_cast<FVioButton*>(w.get())) continue;
        const std::string lname = LowerCopy(wname);
        for (const auto& [fname, prog] : widget->BlueprintAsset->functions) {
            const std::string lfn = LowerCopy(fname);
            if (lfn.find(lname) == std::string::npos) continue;
            if (lfn.find("onclicked") != std::string::npos || lfn.find("clicked") != std::string::npos) {
                if (BindUserWidgetButtonEvent(widget, wname, "OnClicked", fname)) ++bound_count;
            } else if (lfn.find("onpressed") != std::string::npos || lfn.find("pressed") != std::string::npos) {
                if (BindUserWidgetButtonEvent(widget, wname, "OnPressed", fname)) ++bound_count;
            } else if (lfn.find("onhovered") != std::string::npos || lfn.find("hovered") != std::string::npos) {
                if (BindUserWidgetButtonEvent(widget, wname, "OnHovered", fname)) ++bound_count;
            }
        }
    }
    return bound_count;
}

bool BindAnimBlueprintToCharacter(ACharacter* character, const std::string& anim_bp_path) {
    if (!character || !character->GetMesh() || anim_bp_path.empty()) return false;

    ParsedAnimBPGraph graph;
    if (!InspectAnimBlueprintGraph(anim_bp_path, graph)) return false;

    auto loadSeq = [](const std::string& p) -> UAnimSequence* {
        if (p.empty()) return nullptr;
        auto* s = LoadObject<UAnimSequence>(nullptr, p.c_str());
        return (s && !s->BoneTracks.IsEmpty()) ? s : nullptr;
    };

    UAnimSequence* idle_seq = loadSeq(graph.idle_sequence_path);
    if (!idle_seq) {
        for (const auto& sp : graph.sequence_paths) {
            idle_seq = loadSeq(sp);
            if (idle_seq) break;
        }
    }
    if (!idle_seq) return false;

    UAnimSequence* run_seq = loadSeq(graph.run_sequence_path);
    UBlendSpace* loco_bs = nullptr;
    if (!graph.run_blendspace_path.empty()) {
        loco_bs = LoadObject<UBlendSpace>(nullptr, graph.run_blendspace_path.c_str());
    } else if (!graph.blendspace_paths.empty()) {
        loco_bs = LoadObject<UBlendSpace>(nullptr, graph.blendspace_paths[0].c_str());
    }
    if (!run_seq && loco_bs) {
        for (const auto& smp : loco_bs->Samples) {
            if (smp.Animation && !smp.Animation->BoneTracks.IsEmpty()) {
                run_seq = smp.Animation;
                break;
            }
        }
    }
    if (!run_seq) run_seq = idle_seq;

    UAnimSequence* jump_start_seq = loadSeq(graph.jump_start_path);
    UAnimSequence* jump_loop_seq  = loadSeq(graph.jump_loop_path);
    UAnimSequence* jump_land_seq  = loadSeq(graph.jump_land_path);
    if (!jump_start_seq) jump_start_seq = jump_loop_seq ? jump_loop_seq : idle_seq;
    if (!jump_loop_seq)  jump_loop_seq  = jump_start_seq;
    if (!jump_land_seq)  jump_land_seq  = idle_seq;

    auto* mesh = character->GetMesh();
    auto* anim_inst = NewObject<UAnimInstance>(mesh, FName(TEXT("AnimBPInstance")));
    anim_inst->OwningComponent = mesh;
    auto* sm = NewObject<UAnimStateMachine>(anim_inst, FName(TEXT("LocomotionSM")));
    anim_inst->StateMachine = sm;

    const Uuid7 id_idle = sm->AddState(FName(TEXT("Idle")), idle_seq, 1.0f, true);
    const Uuid7 id_run  = sm->AddState(FName(TEXT("Run")), run_seq, 1.0f, true);
    const Uuid7 id_jstart = sm->AddState(FName(TEXT("JumpStart")), jump_start_seq, 1.0f, false);
    const Uuid7 id_japex  = sm->AddState(FName(TEXT("JumpApex")), jump_loop_seq, 1.0f, true);
    const Uuid7 id_jland  = sm->AddState(FName(TEXT("JumpLand")), jump_land_seq, 1.0f, false);

    // Honor decoded binary AnimBP transition rules (thresholds, crossfade durations, condition variables)
    float speed_thresh = 15.0f;
    float idle_to_run_fade = 0.15f;
    float run_to_idle_fade = 0.18f;
    float jump_fade = 0.08f;
    float land_fade = 0.10f;
    for (const auto& tr : graph.transitions) {
        std::string lv = tr.condition_var;
        for (char& c : lv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (tr.speed_threshold > 0.5f && (lv.find("speed") != std::string::npos || lv.find("move") != std::string::npos)) {
            speed_thresh = tr.speed_threshold;
        }
        std::string lf = tr.from_state, lt = tr.to_state;
        for (char& c : lf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (char& c : lt) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lf.find("idle") != std::string::npos && (lt.find("run") != std::string::npos || lt.find("walk") != std::string::npos || lt.find("loco") != std::string::npos)) {
            if (tr.crossfade_duration > 0.005f) idle_to_run_fade = tr.crossfade_duration;
        } else if ((lf.find("run") != std::string::npos || lf.find("walk") != std::string::npos) && lt.find("idle") != std::string::npos) {
            if (tr.crossfade_duration > 0.005f) run_to_idle_fade = tr.crossfade_duration;
        } else if (lt.find("jump") != std::string::npos && lt.find("land") == std::string::npos) {
            if (tr.crossfade_duration > 0.005f) jump_fade = tr.crossfade_duration;
        } else if (lt.find("land") != std::string::npos) {
            if (tr.crossfade_duration > 0.005f) land_fade = tr.crossfade_duration;
        }
    }

    // If a 2D BlendSpace was decoded, bind it to dynamically drive Run state's animation clip from velocity
    auto updateBlendSpace = [character, loco_bs, sm, id_run]() {
        if (!character || !loco_bs || loco_bs->Samples.IsEmpty() || !sm) return;
        double spd = 0.0;
        double dir_deg = 0.0;
        if (auto* cm = character->GetCharacterMovement()) {
            spd = cm->Velocity.Size2D();
            if (spd > 1.0) {
                FVector fwd = character->GetActorForwardVector();
                FVector rgt = character->GetActorRightVector();
                FVector vn = FVector(cm->Velocity.X, cm->Velocity.Y, 0.0).GetSafeNormal();
                dir_deg = std::atan2(FVector::DotProduct(vn, rgt), FVector::DotProduct(vn, fwd)) * (180.0 / PI);
            }
        }
        // Evaluate multi-sample 2D BlendSpace weights for (spd, dir_deg)
        UAnimSequence* best = nullptr;
        std::vector<std::pair<int32, double>> weights;
        if (loco_bs->FindBlendWeights(FVector2D(spd, dir_deg), weights) && !weights.empty()) {
            double best_w = -1.0;
            for (const auto& [sidx, w] : weights) {
                if (sidx >= 0 && sidx < loco_bs->Samples.Num() &&
                    loco_bs->Samples[sidx].Animation &&
                    !loco_bs->Samples[sidx].Animation->BoneTracks.IsEmpty() &&
                    w > best_w) {
                    best_w = w;
                    best = loco_bs->Samples[sidx].Animation;
                }
            }
        }
        if (!best) {
            double best_d2 = 1e30;
            for (const auto& smp : loco_bs->Samples) {
                if (!smp.Animation || smp.Animation->BoneTracks.IsEmpty()) continue;
                double dx = smp.SampleValue.X - spd;
                double dy = smp.SampleValue.Y - dir_deg;
                double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best = smp.Animation; }
            }
        }
        if (best) {
            for (auto& st : sm->States) {
                if (st.StateId == id_run) { st.Sequence = best; break; }
            }
        }
    };

    auto isMoving = [character, speed_thresh, updateBlendSpace]() -> bool {
        if (!character) return false;
        updateBlendSpace();
        if (auto* cm = character->GetCharacterMovement()) {
            return cm->Velocity.Size2D() > static_cast<double>(speed_thresh);
        }
        return false;
    };
    auto isFalling = [character]() -> bool {
        if (!character) return false;
        if (auto* cm = character->GetCharacterMovement()) {
            return cm->IsFalling();
        }
        return false;
    };

    sm->AddTransition(id_idle,   id_run,    idle_to_run_fade, [isMoving, isFalling]() { return !isFalling() && isMoving(); });
    sm->AddTransition(id_run,    id_idle,   run_to_idle_fade, [isMoving, isFalling]() { return !isFalling() && !isMoving(); });
    sm->AddTransition(id_idle,   id_jstart, jump_fade, [isFalling]() { return isFalling(); });
    sm->AddTransition(id_run,    id_jstart, jump_fade, [isFalling]() { return isFalling(); });
    sm->AddTransition(id_jstart, id_japex,  0.12f, [sm, isFalling]() { return isFalling() && sm->CurrentStateTime > 0.18f; });
    sm->AddTransition(id_jstart, id_jland,  land_fade, [isFalling]() { return !isFalling(); });
    sm->AddTransition(id_japex,  id_jland,  land_fade, [isFalling]() { return !isFalling(); });
    sm->AddTransition(id_jland,  id_run,    idle_to_run_fade, [sm, isMoving]() { return sm->CurrentStateTime > 0.15f && isMoving(); });
    sm->AddTransition(id_jland,  id_idle,   run_to_idle_fade, [sm, isMoving]() { return sm->CurrentStateTime > 0.15f && !isMoving(); });

    sm->SetInitialState(id_idle);
    mesh->AnimScriptInstance = anim_inst;
    mesh->bPlaying = true;
    BindNativeAnimBlueprintToComponent(mesh, anim_bp_path);
    mesh->TickAnimation(0.0f);
    return true;
}

bool InvokeBlueprintEvent(UObject* obj,
                          const std::string& event_name,
                          const std::vector<FVioScriptValue>& args,
                          FVioScriptValue* out_return) {
    if (!obj || event_name.empty()) return false;
    // 1. Check UVioBlueprintRuntimeComponent on AActor
    if (auto* act = Cast<AActor>(obj)) {
        UVioBlueprintRuntimeComponent* rt = nullptr;
        auto it = ActiveRuntimesByActorId().find(act->ObjectId);
        if (it != ActiveRuntimesByActorId().end() && it->second) {
            rt = it->second;
        } else {
            rt = act->FindComponentByClass<UVioBlueprintRuntimeComponent>();
            if (rt) ActiveRuntimesByActorId()[act->ObjectId] = rt;
        }
        if (rt && rt->CallFunction(event_name, out_return, args)) {
            return true;
        }
    }
    // 2. Check BlueprintAsset on UUserWidget
    if (auto* uw = Cast<UUserWidget>(obj); uw && uw->BlueprintAsset) {
        auto fit = uw->BlueprintAsset->functions.find(event_name);
        if (fit != uw->BlueprintAsset->functions.end()) {
            return fit->second.ExecuteOnVM(uw, out_return, args);
        }
    }
    // 3. Check UVioScriptClass / UFunction bytecode on object's UClass hierarchy
    if (UClass* cls = obj->GetClass()) {
        if (const UFunction* fn = cls->FindFunctionByName(FName(event_name.c_str()))) {
            return VioScriptVM::Get().ExecuteFunction(obj, fn, out_return, args);
        }
    }
    return false;
}

} // namespace ooovio
