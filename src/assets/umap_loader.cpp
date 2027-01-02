#include "ooo/umap_loader.h"
#include "ooo/uasset_reader.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/blueprint_runtime.h"
#include "ooo/vio_script_vm.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_streaming.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/Paths.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace ooo {

namespace {

FVector ReadVec3(const TSharedPtr<FJsonObject>& obj, const TCHAR* field, const FVector& def) {
    if (!obj) return def;
    const auto& arr = obj->GetArrayField(field);
    if (arr.Num() >= 3) {
        return FVector(arr[0]->AsNumber(), arr[1]->AsNumber(), arr[2]->AsNumber());
    }
    return def;
}

static bool IsProjectOrPluginPackagePath(const std::string& p) {
    if (p.size() < 3u || p[0] != '/') return false;
    if (p.rfind("/Engine/", 0) == 0 || p.rfind("/Script/", 0) == 0) return false;
    return p.find('/', 1) != std::string::npos;
}

std::string ResolveMapPathToDisk(const std::string& raw_path) {
    if (raw_path.empty()) return {};
    std::error_code ec;
    if (fs::is_regular_file(raw_path, ec)) return raw_path;
    if (fs::is_regular_file(raw_path + ".viomap.json", ec)) return raw_path + ".viomap.json";
    std::string resolved = ResolveContentPackagePathToDisk(raw_path, ".umap");
    if (!resolved.empty()) return resolved;
    std::string viomap_resolved = ResolveContentPackagePathToDisk(raw_path, ".viomap.json");
    if (!viomap_resolved.empty()) return viomap_resolved;
    if (raw_path.rfind("/Game/", 0) != 0) return raw_path;
    std::string norm = raw_path;
    auto dot = norm.rfind('.');
    auto slash = norm.rfind('/');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        norm.resize(dot);
    }
    std::string rel = norm.substr(6);
    std::string umap_p = (FPaths::ProjectContentDir() / FString(rel + ".umap")).Std();
    if (fs::is_regular_file(umap_p, ec)) return umap_p;
    std::string json_p = (FPaths::ProjectContentDir() / FString(rel + ".viomap.json")).Std();
    if (fs::is_regular_file(json_p, ec)) return json_p;
    return umap_p;
}

std::string ResolveImportPath(int32_t pkg_idx, const ParsedUAsset& asset) {
    if (pkg_idx >= 0) return {};
    int32_t imp_i = -pkg_idx - 1;
    if (imp_i < 0 || static_cast<size_t>(imp_i) >= asset.imports.size()) return {};
    const auto& imp = asset.imports[static_cast<size_t>(imp_i)];
    if (imp.outer_index < 0) {
        int32_t outer_i = -imp.outer_index - 1;
        if (outer_i >= 0 && static_cast<size_t>(outer_i) < asset.imports.size()) {
            const auto& pkg = asset.imports[static_cast<size_t>(outer_i)];
            if (!pkg.object_name.empty() && pkg.object_name[0] == '/') {
                return pkg.object_name + "." + imp.object_name;
            }
        }
    }
    if (!imp.package_name.empty() && imp.package_name[0] == '/') {
        return imp.package_name + "." + imp.object_name;
    }
    return imp.object_name;
}

std::vector<std::string> DiscoverExternalActorFiles(const std::string& map_disk_path) {
    std::vector<std::string> files;
    std::error_code ec;
    fs::path map_p = fs::weakly_canonical(fs::path(map_disk_path), ec);
    if (ec) map_p = fs::path(map_disk_path);

    // Find enclosing "Content" directory (walking ancestors), fallback to FPaths::ProjectContentDir()
    fs::path content_dir;
    for (fs::path cur = map_p.parent_path(); !cur.empty() && cur != cur.parent_path(); cur = cur.parent_path()) {
        if (cur.filename() == "Content") {
            content_dir = cur;
            break;
        }
    }
    if (content_dir.empty()) {
        std::string proj_content = FPaths::ProjectContentDir().Std();
        if (!proj_content.empty()) {
            fs::path pc = fs::weakly_canonical(fs::path(proj_content), ec);
            if (!ec && fs::is_directory(pc, ec)) content_dir = pc;
        }
    }
    if (content_dir.empty()) return files;

    fs::path rel_map = fs::relative(map_p, content_dir, ec);
    if (ec || rel_map.empty()) return files;
    std::string rel_str = rel_map.generic_string();
    if (rel_str.rfind("..", 0) == 0) return files;
    rel_map.replace_extension();

    const char* kOfpaRoots[2] = {"__ExternalActors__", "__ExternalObjects__"};
    for (const char* root_name : kOfpaRoots) {
        fs::path ext_dir = content_dir / root_name / rel_map;
        if (!fs::is_directory(ext_dir, ec)) continue;
        for (fs::recursive_directory_iterator it(ext_dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            if (it->path().extension() == ".uasset") {
                files.push_back(it->path().string());
            }
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

void MaterializePackageActorsIntoWorld(UWorld* world,
                                       const ParsedUAsset& parsed,
                                       const std::vector<ParsedExportProps>& props,
                                       UMapLoadResult& res,
                                       std::vector<AActor*>* out_spawned = nullptr) {
    const size_t nexp = parsed.exports.size();
    std::vector<bool> xf_computed(nexp, false);
    std::vector<FTransform> xf_cache(nexp, FTransform::Identity);

    // Build fallback root component lookup for actors that didn't explicitly serialize RootComponent
    std::unordered_map<int32_t, int32_t> fallback_actor_root;
    for (size_t i = 0; i < nexp; ++i) {
        const auto& e = parsed.exports[i];
        const auto& p = props[i];
        if (e.outer_index > 0 && static_cast<size_t>(e.outer_index) <= nexp && p.attach_parent_index == 0) {
            if (p.has_location || p.has_rotation || p.has_scale) {
                auto it = fallback_actor_root.find(e.outer_index);
                if (it == fallback_actor_root.end()) {
                    fallback_actor_root[e.outer_index] = static_cast<int32_t>(i) + 1;
                }
            }
        }
    }

    auto getActorRootIndex = [&](int32_t actor_exp_1based) -> int32_t {
        if (actor_exp_1based <= 0 || static_cast<size_t>(actor_exp_1based) > nexp) return 0;
        int32_t r = props[static_cast<size_t>(actor_exp_1based - 1)].root_component_index;
        if (r > 0 && static_cast<size_t>(r) <= nexp) return r;
        auto it = fallback_actor_root.find(actor_exp_1based);
        return (it != fallback_actor_root.end()) ? it->second : 0;
    };

    std::function<FTransform(int32_t, int)> computeParentTransform = [&](int32_t exp_1based, int depth) -> FTransform {
        if (depth > 16 || exp_1based <= 0 || static_cast<size_t>(exp_1based) > nexp) return FTransform::Identity;
        const size_t idx = static_cast<size_t>(exp_1based - 1);
        const auto& e = parsed.exports[idx];
        const auto& p = props[idx];
        int32_t parent_idx = 0;
        if (p.attach_parent_index > 0 && p.attach_parent_index != exp_1based) {
            parent_idx = p.attach_parent_index;
        } else if (e.outer_index > 0) {
            int32_t actor_root = getActorRootIndex(e.outer_index);
            if (actor_root > 0 && actor_root != exp_1based) {
                parent_idx = actor_root;
            }
        }
        if (parent_idx <= 0 || static_cast<size_t>(parent_idx) > nexp) return FTransform::Identity;
        if (!xf_computed[static_cast<size_t>(parent_idx - 1)]) {
            const auto& pp = props[static_cast<size_t>(parent_idx - 1)];
            FTransform plocal(pp.rotation, pp.location, pp.scale);
            xf_cache[static_cast<size_t>(parent_idx - 1)] = plocal * computeParentTransform(parent_idx, depth + 1);
            xf_computed[static_cast<size_t>(parent_idx - 1)] = true;
        }
        return xf_cache[static_cast<size_t>(parent_idx - 1)];
    };

    auto computeWorldTransform = [&](int32_t exp_1based, const FTransform& local_xf) -> FTransform {
        return local_xf * computeParentTransform(exp_1based, 0);
    };

    // Cache inspected Blueprint templates by /Game/ or /<PluginName>/ path
    std::unordered_map<std::string, ParsedBlueprintInfo> bp_cache;
    auto getBlueprintInfo = [&](const std::string& bp_path) -> const ParsedBlueprintInfo* {
        if (!IsProjectOrPluginPackagePath(bp_path)) return nullptr;
        auto it = bp_cache.find(bp_path);
        if (it != bp_cache.end()) return &it->second;
        ParsedBlueprintInfo info;
        if (InspectBlueprintAsset(bp_path, info)) {
            auto [ins, _] = bp_cache.emplace(bp_path, std::move(info));
            return &ins->second;
        }
        bp_cache.emplace(bp_path, ParsedBlueprintInfo{});
        return nullptr;
    };

    auto getOuterBlueprintPath = [&](int32_t outer_exp_1based) -> std::string {
        if (outer_exp_1based <= 0 || static_cast<size_t>(outer_exp_1based) > nexp) return {};
        const auto& outer_exp = parsed.exports[static_cast<size_t>(outer_exp_1based - 1)];
        std::string cls_path = ResolveImportPath(outer_exp.class_index, parsed);
        return IsProjectOrPluginPackagePath(cls_path) ? cls_path : std::string{};
    };

    std::unordered_map<int32_t, AActor*> actor_by_export;
    std::unordered_set<int32_t> actor_has_mesh;
    auto getOrSpawnActor = [&](int32_t actor_exp_1based, const std::string& fallback_name) -> AActor* {
        if (actor_exp_1based > 0) {
            auto it = actor_by_export.find(actor_exp_1based);
            if (it != actor_by_export.end()) return it->second;
        }
        AActor* a = world->SpawnActor<AActor>();
        if (actor_exp_1based > 0 && static_cast<size_t>(actor_exp_1based) <= nexp) {
            const auto& ap = props[static_cast<size_t>(actor_exp_1based - 1)];
            const auto& ae = parsed.exports[static_cast<size_t>(actor_exp_1based - 1)];
            std::string nm = !ap.actor_label.empty() ? ap.actor_label : ae.object_name;
            if (!nm.empty()) a->NamePrivate = FName(nm.c_str());
            actor_by_export[actor_exp_1based] = a;
        } else if (!fallback_name.empty()) {
            a->NamePrivate = FName(fallback_name.c_str());
        }
        res.actors_spawned++;
        if (out_spawned) out_spawned->push_back(a);
        return a;
    };

    auto applyOverrideMaterials = [](UPrimitiveComponent* prim, const std::vector<std::string>& mats) {
        for (size_t m = 0; m < mats.size(); ++m) {
            if (mats[m].empty()) continue;
            if (auto* mat = LoadObject<UMaterialInterface>(nullptr, mats[m].c_str())) {
                prim->SetMaterial(static_cast<int32>(m), mat);
            }
        }
    };

    // Pass 1: Spawn all real component exports (StaticMesh, SkeletalMesh, Lights, Fog, Camera, PlayerStart)
    for (size_t i = 0; i < nexp; ++i) {
        const int32_t exp_1based = static_cast<int32_t>(i) + 1;
        const auto& exp = parsed.exports[i];
        const auto& p = props[i];

        if (exp.class_name == "StaticMeshComponent") {
            std::string mesh_path = p.static_mesh_path;
            std::vector<std::string> mats = p.override_materials;
            FVector loc = p.location;
            FRotator rot = p.rotation;
            FVector scl = p.scale;

            std::string bp_path = getOuterBlueprintPath(exp.outer_index);
            if (const ParsedBlueprintInfo* bp = getBlueprintInfo(bp_path)) {
                auto tit = bp->component_templates.find(exp.object_name);
                if (tit != bp->component_templates.end()) {
                    const auto& tpl = tit->second;
                    if (mesh_path.empty()) mesh_path = tpl.static_mesh_path;
                    if (mats.size() < tpl.override_materials.size()) mats.resize(tpl.override_materials.size());
                    for (size_t m = 0; m < tpl.override_materials.size(); ++m) {
                        if (mats[m].empty()) mats[m] = tpl.override_materials[m];
                    }
                    if (!p.has_location && tpl.has_location) loc = tpl.location;
                    if (!p.has_rotation && tpl.has_rotation) rot = tpl.rotation;
                    if (!p.has_scale && tpl.has_scale) scl = tpl.scale;
                }
            }
            if (mesh_path.empty()) continue;

            UStaticMesh* sm = LoadObject<UStaticMesh>(nullptr, mesh_path.c_str());
            if (!sm) continue;

            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(rot, loc, scl));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* smc = NewObject<UStaticMeshComponent>(actor, FName(exp.object_name.c_str()));
            smc->SetStaticMesh(sm);
            applyOverrideMaterials(smc, mats);
            smc->SetWorldTransform(world_xf);
            smc->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
            if (!actor->RootComponent) actor->SetRootComponent(smc);
            else smc->SetupAttachment(actor->RootComponent);
            smc->RegisterComponent();
            smc->UpdateBounds();

            if (smc->bBoundsValid) res.world_bounds += smc->Bounds.GetBox();
            res.components_created++;
            res.meshes_bound++;
            if (exp.outer_index > 0) actor_has_mesh.insert(exp.outer_index);
        } else if (exp.class_name == "SkeletalMeshComponent") {
            std::string sk_path = p.skeletal_mesh_path;
            std::vector<std::string> mats = p.override_materials;
            FVector loc = p.location;
            FRotator rot = p.rotation;
            FVector scl = p.scale;

            std::string bp_path = getOuterBlueprintPath(exp.outer_index);
            if (const ParsedBlueprintInfo* bp = getBlueprintInfo(bp_path)) {
                auto tit = bp->component_templates.find(exp.object_name);
                if (tit != bp->component_templates.end()) {
                    const auto& tpl = tit->second;
                    if (sk_path.empty()) sk_path = tpl.skeletal_mesh_path;
                    if (mats.empty()) mats = tpl.override_materials;
                    if (!p.has_location && tpl.has_location) loc = tpl.location;
                    if (!p.has_rotation && tpl.has_rotation) rot = tpl.rotation;
                    if (!p.has_scale && tpl.has_scale) scl = tpl.scale;
                }
            }
            if (sk_path.empty()) continue;

            USkeletalMesh* sk = LoadObject<USkeletalMesh>(nullptr, sk_path.c_str());
            if (!sk) continue;

            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(rot, loc, scl));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* skc = NewObject<USkeletalMeshComponent>(actor, FName(exp.object_name.c_str()));
            skc->SetSkeletalMesh(sk);
            applyOverrideMaterials(skc, mats);
            skc->SetWorldTransform(world_xf);
            if (!actor->RootComponent) actor->SetRootComponent(skc);
            else skc->SetupAttachment(actor->RootComponent);
            skc->RegisterComponent();
            if (!p.anim_class_path.empty()) {
                BindNativeAnimBlueprintToComponent(skc, p.anim_class_path);
            }
            skc->UpdateBounds();

            if (skc->bBoundsValid) res.world_bounds += skc->Bounds.GetBox();
            res.components_created++;
            res.meshes_bound++;
            if (exp.outer_index > 0) actor_has_mesh.insert(exp.outer_index);
        } else if (exp.class_name == "DirectionalLightComponent") {
            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(p.rotation, p.location, p.scale));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* dl = NewObject<UDirectionalLightComponent>(actor, FName(exp.object_name.c_str()));
            dl->SetWorldTransform(world_xf);
            if (p.intensity >= 0.0f) dl->SetIntensity(std::min(p.intensity, 10.0f));
            if (p.has_light_color) dl->SetLightColor(p.light_color);
            if (!actor->RootComponent) actor->SetRootComponent(dl);
            else dl->SetupAttachment(actor->RootComponent);
            dl->RegisterComponent();
            res.components_created++;
            res.lights_spawned++;
        } else if (exp.class_name == "SkyLightComponent") {
            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(p.rotation, p.location, p.scale));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* sl = NewObject<USkyLightComponent>(actor, FName(exp.object_name.c_str()));
            sl->SetWorldTransform(world_xf);
            if (p.intensity >= 0.0f) sl->SetIntensity(p.intensity);
            if (p.has_light_color) sl->SetLightColor(p.light_color);
            if (!actor->RootComponent) actor->SetRootComponent(sl);
            else sl->SetupAttachment(actor->RootComponent);
            sl->RegisterComponent();
            res.components_created++;
            res.lights_spawned++;
        } else if (exp.class_name == "PointLightComponent") {
            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(p.rotation, p.location, p.scale));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* pl = NewObject<UPointLightComponent>(actor, FName(exp.object_name.c_str()));
            pl->SetWorldTransform(world_xf);
            if (p.intensity >= 0.0f) pl->SetIntensity(p.intensity);
            pl->IntensityUnits = p.intensity_units;
            if (p.has_cast_shadows) pl->SetCastShadows(p.cast_shadows);
            if (p.attenuation_radius > 0.0f) pl->SetAttenuationRadius(p.attenuation_radius);
            if (p.has_light_color) pl->SetLightColor(p.light_color);
            if (!actor->RootComponent) actor->SetRootComponent(pl);
            else pl->SetupAttachment(actor->RootComponent);
            pl->RegisterComponent();
            res.components_created++;
            res.lights_spawned++;
        } else if (exp.class_name == "SpotLightComponent") {
            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(p.rotation, p.location, p.scale));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* sp = NewObject<USpotLightComponent>(actor, FName(exp.object_name.c_str()));
            sp->SetWorldTransform(world_xf);
            if (p.intensity >= 0.0f) sp->SetIntensity(p.intensity);
            if (p.attenuation_radius > 0.0f) sp->SetAttenuationRadius(p.attenuation_radius);
            if (p.has_light_color) sp->SetLightColor(p.light_color);
            if (!actor->RootComponent) actor->SetRootComponent(sp);
            else sp->SetupAttachment(actor->RootComponent);
            sp->RegisterComponent();
            res.components_created++;
            res.lights_spawned++;
        } else if (exp.class_name == "RectLightComponent") {
            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(p.rotation, p.location, p.scale));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* rl = NewObject<URectLightComponent>(actor, FName(exp.object_name.c_str()));
            rl->SetWorldTransform(world_xf);
            if (p.intensity >= 0.0f) rl->SetIntensity(p.intensity);
            if (p.attenuation_radius > 0.0f) rl->SetAttenuationRadius(p.attenuation_radius);
            if (p.has_light_color) rl->SetLightColor(p.light_color);
            if (!actor->RootComponent) actor->SetRootComponent(rl);
            else rl->SetupAttachment(actor->RootComponent);
            rl->RegisterComponent();
            res.components_created++;
            res.lights_spawned++;
        } else if (exp.class_name == "ExponentialHeightFogComponent") {
            FTransform world_xf = computeWorldTransform(exp_1based, FTransform(p.rotation, p.location, p.scale));
            AActor* actor = getOrSpawnActor(exp.outer_index, exp.object_name);
            auto* fog = NewObject<UExponentialHeightFogComponent>(actor, FName(exp.object_name.c_str()));
            fog->SetWorldTransform(world_xf);
            if (p.fog_density >= 0.0f) fog->SetFogDensity(p.fog_density);
            if (p.fog_height_falloff >= 0.0f) fog->SetFogHeightFalloff(p.fog_height_falloff);
            if (p.fog_start_distance >= 0.0f) fog->StartDistance = p.fog_start_distance;
            if (p.has_fog_color) fog->SetFogInscatteringColor(p.fog_inscattering_color);
            if (!actor->RootComponent) actor->SetRootComponent(fog);
            else fog->SetupAttachment(actor->RootComponent);
            fog->RegisterComponent();
            res.components_created++;
        } else if (exp.class_name == "PostProcessVolume") {
            auto* ppv = world->SpawnActor<APostProcessVolume>();
            ppv->NamePrivate = FName((p.actor_label.empty() ? exp.object_name : p.actor_label).c_str());
            int32_t root_i = getActorRootIndex(exp_1based);
            if (root_i > 0) {
                const auto& rp = props[static_cast<size_t>(root_i - 1)];
                FTransform wf = computeWorldTransform(root_i, FTransform(rp.rotation, rp.location, rp.scale));
                ppv->SetActorLocationAndRotation(wf.GetLocation(), wf.Rotator());
            }
            ppv->bUnbound = p.pp_unbound;
            ppv->Priority = p.pp_priority;
            ppv->BlendRadius = p.pp_blend_radius;
            ppv->BlendWeight = p.pp_blend_weight;
            ppv->Settings.bOverrideExposure = p.pp_override_exposure;
            ppv->Settings.ExposureBias = p.pp_exposure_bias;
            ppv->Settings.bOverrideBloom = p.pp_override_bloom;
            ppv->Settings.BloomIntensity = p.pp_bloom_intensity;
            ppv->Settings.bOverrideVignette = p.pp_override_vignette;
            ppv->Settings.VignetteIntensity = p.pp_vignette_intensity;
            res.actors_spawned++;
            if (out_spawned) out_spawned->push_back(ppv);
        } else if (exp.class_name == "CameraActor") {
            auto* cam = world->SpawnActor<ACameraActor>();
            int32_t root_i = getActorRootIndex(exp_1based);
            if (root_i > 0) {
                const auto& rp = props[static_cast<size_t>(root_i - 1)];
                FTransform wf = computeWorldTransform(root_i, FTransform(rp.rotation, rp.location, rp.scale));
                cam->SetActorLocationAndRotation(wf.GetLocation(), wf.Rotator());
            }
            res.actors_spawned++;
            if (out_spawned) out_spawned->push_back(cam);
        } else if (exp.class_name == "PlayerStart") {
            int32_t root_i = getActorRootIndex(exp_1based);
            if (root_i > 0) {
                const auto& rp = props[static_cast<size_t>(root_i - 1)];
                FTransform wf = computeWorldTransform(root_i, FTransform(rp.rotation, rp.location, rp.scale));
                res.has_player_start = true;
                res.player_start_location = wf.GetLocation();
                res.player_start_rotation = wf.Rotator();
            } else {
                res.has_player_start = true;
            }
        }
    }

    // Pass 2: Spawn SCS/CDO static meshes for Blueprint actors (with full SCS parent-child hierarchy transforms)
    for (size_t i = 0; i < nexp; ++i) {
        const int32_t exp_1based = static_cast<int32_t>(i) + 1;
        if (actor_has_mesh.count(exp_1based)) continue;
        const auto& exp = parsed.exports[i];
        std::string cls_path = ResolveImportPath(exp.class_index, parsed);
        if (!IsProjectOrPluginPackagePath(cls_path)) continue;

        int32_t root_i = getActorRootIndex(exp_1based);
        const ParsedBlueprintInfo* bp = getBlueprintInfo(cls_path);
        if (!bp || (bp->component_templates.empty() && bp->function_names.empty())) continue;

        FTransform root_xf = FTransform::Identity;
        if (root_i > 0 && static_cast<size_t>(root_i) <= nexp) {
            const auto& rp = props[static_cast<size_t>(root_i - 1)];
            root_xf = computeWorldTransform(root_i, FTransform(rp.rotation, rp.location, rp.scale));
        }
        AActor* bp_actor = getOrSpawnActor(exp_1based, exp.object_name);
        if (!bp_actor->RootComponent) {
            auto* rc = NewObject<USceneComponent>(bp_actor, TEXT("DefaultSceneRoot"));
            rc->SetWorldTransform(root_xf);
            bp_actor->SetRootComponent(rc);
            rc->RegisterComponent();
        }

        std::function<FTransform(const std::string&, int)> computeScsWorldXf =
            [&](const std::string& comp_name, int depth) -> FTransform {
            if (depth > 8) return root_xf;
            auto it = bp->component_templates.find(comp_name);
            if (it == bp->component_templates.end()) return root_xf;
            const auto& t = it->second;
            FTransform local_xf(t.rotation, t.location, t.scale);
            if (!t.scs_parent_name.empty() && t.scs_parent_name != comp_name &&
                bp->component_templates.count(t.scs_parent_name)) {
                return local_xf * computeScsWorldXf(t.scs_parent_name, depth + 1);
            }
            return local_xf * root_xf;
        };

        std::unordered_set<std::string> spawned_tpl;
        for (const auto& [tname, tpl] : bp->component_templates) {
            if (tpl.static_mesh_path.empty()) continue;
            if (tname.size() > 13 && tname.compare(tname.size() - 13, 13, "_GEN_VARIABLE") == 0) continue;
            if (!spawned_tpl.insert(tname).second) continue;

            UStaticMesh* sm = LoadObject<UStaticMesh>(nullptr, tpl.static_mesh_path.c_str());
            if (!sm) continue;

            FTransform world_xf = computeScsWorldXf(tname, 0);
            AActor* actor = getOrSpawnActor(exp_1based, exp.object_name);
            auto* smc = NewObject<UStaticMeshComponent>(actor, FName(tname.c_str()));
            smc->SetStaticMesh(sm);
            applyOverrideMaterials(smc, tpl.override_materials);
            smc->SetWorldTransform(world_xf);
            smc->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
            if (!actor->RootComponent) actor->SetRootComponent(smc);
            else smc->SetupAttachment(actor->RootComponent);
            smc->RegisterComponent();
            smc->UpdateBounds();

            if (smc->bBoundsValid) res.world_bounds += smc->Bounds.GetBox();
            res.components_created++;
            res.meshes_bound++;
        }
        if (bp && !bp->blueprint_disk_path.empty() && !bp->function_names.empty()) {
            auto ait = actor_by_export.find(exp_1based);
            if (ait != actor_by_export.end() && ait->second) {
                AttachBlueprintRuntimeToActor(ait->second, bp->blueprint_disk_path);
                if (!props[i].custom_props.empty()) {
                    std::function<FVioScriptValue(const FReflectedPropValue&)> toScriptVal =
                        [&](const FReflectedPropValue& rv) -> FVioScriptValue {
                            switch (rv.kind) {
                                case EReflectedValueKind::Bool: return FVioScriptValue::MakeBool(rv.bool_val);
                                case EReflectedValueKind::Int:  return FVioScriptValue::MakeInt(rv.int_val);
                                case EReflectedValueKind::Float:
                                case EReflectedValueKind::Double: return FVioScriptValue::MakeDouble(rv.double_val);
                                case EReflectedValueKind::Name:
                                case EReflectedValueKind::String:
                                case EReflectedValueKind::ObjectPath:
                                case EReflectedValueKind::ClassPath:
                                case EReflectedValueKind::GameplayTag:
                                    return FVioScriptValue::MakeString(rv.str_val.c_str());
                                case EReflectedValueKind::Vector:
                                    return FVioScriptValue::MakeVector(rv.vec_val);
                                case EReflectedValueKind::Rotator:
                                    return FVioScriptValue::MakeVector(FVector(rv.rot_val.Pitch, rv.rot_val.Yaw, rv.rot_val.Roll));
                                case EReflectedValueKind::Color:
                                    return FVioScriptValue::MakeStruct("LinearColor", {
                                        {"R", FVioScriptValue::MakeDouble(rv.color_val.R)},
                                        {"G", FVioScriptValue::MakeDouble(rv.color_val.G)},
                                        {"B", FVioScriptValue::MakeDouble(rv.color_val.B)},
                                        {"A", FVioScriptValue::MakeDouble(rv.color_val.A)}
                                    });
                                case EReflectedValueKind::Array: {
                                    std::vector<FVioScriptValue> arr;
                                    arr.reserve(rv.array_val.size());
                                    for (const auto& elem : rv.array_val) arr.push_back(toScriptVal(elem));
                                    return FVioScriptValue::MakeArray(std::move(arr));
                                }
                                case EReflectedValueKind::Map: {
                                    std::unordered_map<std::string, FVioScriptValue> fields;
                                    fields.reserve(rv.map_val.size());
                                    for (const auto& [fk, fv] : rv.map_val) {
                                        fields[fk] = toScriptVal(fv);
                                        auto us = fk.find('_');
                                        if (us != std::string::npos && fk.size() - us > 20) {
                                            std::string short_k = fk.substr(0, us);
                                            if (fields.find(short_k) == fields.end()) fields[short_k] = fields[fk];
                                        }
                                    }
                                    return FVioScriptValue::MakeStruct("Struct", std::move(fields));
                                }
                                default: return FVioScriptValue::Void();
                            }
                        };
                    for (const auto& [pk, pv] : props[i].custom_props) {
                        if (pk == "RootComponent" || pk == "ActorLabel" || pk == "bHiddenEdTemporary") continue;
                        VioScriptVM::Get().SetDynamicProperty(ait->second->ObjectId, pk, toScriptVal(pv));
                    }
                }
            }
        }
    }
}

} // namespace

UMapLoadResult LoadLevelIntoWorld(UWorld* world, const std::string& level_path) {
    UMapLoadResult res;
    if (!world) {
        res.error = "Null UWorld";
        return res;
    }

    std::string disk_path = ResolveMapPathToDisk(level_path);
    std::string ext = fs::path(disk_path).extension().string();
    if (ext == ".json") {
        FString txt;
        if (!FFileHelper::LoadFileToString(txt, disk_path.c_str())) {
            res.error = "Cannot read JSON level: " + disk_path;
            return res;
        }
        TSharedPtr<FJsonObject> root;
        if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) || !root) {
            res.error = "Invalid JSON level: " + disk_path;
            return res;
        }
        const auto& actors = root->GetArrayField(TEXT("actors"));
        for (const auto& av : actors) {
            if (!av || av->Type != EJson::Object) continue;
            auto ao = av->AsObject();
            FString type = ao->GetStringField(TEXT("type"));
            FVector loc = ReadVec3(ao, TEXT("location"), FVector::ZeroVector);
            FVector rotV = ReadVec3(ao, TEXT("rotation"), FVector::ZeroVector);
            FVector scl = ReadVec3(ao, TEXT("scale"), FVector::OneVector);
            FRotator rot(rotV.X, rotV.Y, rotV.Z);

            if (type == TEXT("CameraActor") || type == TEXT("ACameraActor")) {
                auto* cam = world->SpawnActor<ACameraActor>();
                FString aname = ao->GetStringField(TEXT("name"));
                if (!aname.IsEmpty()) cam->NamePrivate = FName(*aname);
                cam->SetActorLocationAndRotation(loc, rot);
                res.actors_spawned++;
            } else {
                auto* actor = world->SpawnActor<AActor>();
                FString aname = ao->GetStringField(TEXT("name"));
                if (!aname.IsEmpty()) actor->NamePrivate = FName(*aname);
                auto* rootComp = NewObject<USceneComponent>(actor);
                actor->SetRootComponent(rootComp);
                rootComp->SetWorldTransform(FTransform(rot, loc, scl));
                rootComp->RegisterComponent();
                res.actors_spawned++;
                res.components_created++;

                auto getNumOr = [&](const TCHAR* key, double def) {
                    double v = def;
                    return ao->TryGetNumberField(key, v) ? v : def;
                };
                if (type == TEXT("StaticMeshActor") || !ao->GetStringField(TEXT("mesh")).IsEmpty() || !ao->GetStringField(TEXT("shape")).IsEmpty()) {
                    auto* smc = NewObject<UStaticMeshComponent>(actor);
                    smc->SetupAttachment(rootComp);
                    FString meshPath = ao->GetStringField(TEXT("mesh"));
                    UStaticMesh* loaded_sm = nullptr;
                    if (!meshPath.IsEmpty()) {
                        loaded_sm = LoadObject<UStaticMesh>(nullptr, *meshPath);
                    }
                    if (!loaded_sm) {
                        FString shape_s = ao->GetStringField(TEXT("shape"));
                        if (!shape_s.IsEmpty()) {
                            const float h = static_cast<float>(getNumOr(TEXT("size_cm"), 120.0)) * 0.5f;
                            auto* pm = NewObject<UStaticMesh>(actor, FName(TEXT("MapPrimMesh")));
                            FStaticMeshLODResources lod;
                            if (shape_s == TEXT("plane")) {
                                lod.Positions = {FVector3f(-h,-h,0), FVector3f(h,-h,0), FVector3f(h,h,0), FVector3f(-h,h,0)};
                                lod.Normals   = {FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1)};
                                lod.UVs       = {FVector2f(0,0), FVector2f(1,0), FVector2f(1,1), FVector2f(0,1)};
                                lod.Indices   = {0,1,2, 0,2,3};
                            } else {
                                auto addFace = [&](FVector3f a, FVector3f b, FVector3f c, FVector3f d, FVector3f n) {
                                    uint32 base = static_cast<uint32>(lod.Positions.Num());
                                    lod.Positions.Add(a); lod.Positions.Add(b); lod.Positions.Add(c); lod.Positions.Add(d);
                                    for (int k = 0; k < 4; ++k) lod.Normals.Add(n);
                                    lod.UVs.Add(FVector2f(0,0)); lod.UVs.Add(FVector2f(1,0)); lod.UVs.Add(FVector2f(1,1)); lod.UVs.Add(FVector2f(0,1));
                                    lod.Indices.Add(base); lod.Indices.Add(base + 1); lod.Indices.Add(base + 2);
                                    lod.Indices.Add(base); lod.Indices.Add(base + 2); lod.Indices.Add(base + 3);
                                };
                                addFace({-h,-h,h}, {h,-h,h}, {h,h,h}, {-h,h,h}, {0,0,1});
                                addFace({-h,h,-h}, {h,h,-h}, {h,-h,-h}, {-h,-h,-h}, {0,0,-1});
                                addFace({h,-h,-h}, {h,h,-h}, {h,h,h}, {h,-h,h}, {1,0,0});
                                addFace({-h,h,-h}, {-h,-h,-h}, {-h,-h,h}, {-h,h,h}, {-1,0,0});
                                addFace({-h,-h,-h}, {h,-h,-h}, {h,-h,h}, {-h,-h,h}, {0,-1,0});
                                addFace({h,h,-h}, {-h,h,-h}, {-h,h,h}, {h,h,h}, {0,1,0});
                            }
                            pm->RenderData->LODResources.Add(std::move(lod));
                            pm->RenderData->Bounds = FBox(FVector(-h, -h, -h), FVector(h, h, h));
                            loaded_sm = pm;
                        }
                    }
                    if (loaded_sm) {
                        smc->SetStaticMesh(loaded_sm);
                        res.meshes_bound++;
                    }
                    FString matPath = ao->GetStringField(TEXT("material"));
                    UMaterialInterface* assigned_mat = nullptr;
                    if (!matPath.IsEmpty()) {
                        assigned_mat = LoadObject<UMaterialInterface>(nullptr, *matPath);
                    }
                    if (!assigned_mat) {
                        const TArray<TSharedPtr<FJsonValue>>* carr = nullptr;
                        if (ao->TryGetArrayField(TEXT("color"), carr) && carr && carr->Num() >= 3) {
                            auto* mat = NewObject<UMaterial>(actor, FName(TEXT("MapActorMat")));
                            float a_ch = (carr->Num() >= 4) ? static_cast<float>((*carr)[3]->AsNumber()) : 1.0f;
                            mat->VectorParameters.Add(FName(TEXT("BaseColor")),
                                FLinearColor(static_cast<float>((*carr)[0]->AsNumber()),
                                             static_cast<float>((*carr)[1]->AsNumber()),
                                             static_cast<float>((*carr)[2]->AsNumber()), a_ch));
                            mat->ScalarParameters.Add(FName(TEXT("Roughness")), static_cast<float>(getNumOr(TEXT("roughness"), 0.45)));
                            mat->ScalarParameters.Add(FName(TEXT("Metalness")), static_cast<float>(getNumOr(TEXT("metallic"), 0.0)));
                            assigned_mat = mat;
                        }
                    }
                    if (assigned_mat) smc->SetMaterial(0, assigned_mat);
                    smc->RegisterComponent();
                    res.components_created++;
                    if (smc->bBoundsValid) res.world_bounds += smc->Bounds.GetBox();
                } else if (type == TEXT("DirectionalLight")) {
                    auto* dl = NewObject<UDirectionalLightComponent>(actor);
                    dl->SetupAttachment(rootComp);
                    dl->SetIntensity(static_cast<float>(getNumOr(TEXT("intensity"), 3.5)));
                    dl->RegisterComponent();
                    res.components_created++;
                    res.lights_spawned++;
                } else if (type == TEXT("PointLight")) {
                    auto* pl = NewObject<UPointLightComponent>(actor);
                    pl->SetupAttachment(rootComp);
                    pl->SetIntensity(static_cast<float>(getNumOr(TEXT("intensity"), 5000.0)));
                    pl->SetAttenuationRadius(static_cast<float>(getNumOr(TEXT("radius"), 1000.0)));
                    pl->RegisterComponent();
                    res.components_created++;
                    res.lights_spawned++;
                } else if (type == TEXT("SkyLight")) {
                    auto* sl = NewObject<USkyLightComponent>(actor);
                    sl->SetupAttachment(rootComp);
                    sl->SetIntensity(static_cast<float>(getNumOr(TEXT("intensity"), 1.0)));
                    sl->RegisterComponent();
                    res.components_created++;
                    res.lights_spawned++;
                }
                FString bpPath = ao->GetStringField(TEXT("blueprint"));
                if (!bpPath.IsEmpty()) {
                    AttachBlueprintRuntimeToActor(actor, bpPath.Std());
                }
                FString btPath = ao->GetStringField(TEXT("behavior_tree"));
                if (!btPath.IsEmpty()) {
                    if (auto* bt = LoadObject<UBehaviorTree>(nullptr, *btPath)) {
                        auto* aic = world->SpawnActor<AAIController>();
                        aic->Possess(Cast<APawn>(actor));
                        aic->RunBehaviorTree(bt);
                    }
                }
            }
        }
        res.ok = true;
        return res;
    }

    // Binary .umap package parsing via UAssetReader
    ParsedUAsset parsed;
    std::vector<ParsedExportProps> props;
    if (!LoadLevelPackageProps(disk_path, parsed, props, &res.error)) {
        return res;
    }

    MaterializePackageActorsIntoWorld(world, parsed, props, res, nullptr);

    // Extract WorldSettings::DefaultGameMode override when present in the .umap
    {
        std::unordered_map<std::string, FReflectedPropValue> map_props;
        std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> map_subprops;
        if (ExtractUAssetObjectProperties(disk_path, map_props, &map_subprops)) {
            auto tryExtractGm = [&](const std::unordered_map<std::string, FReflectedPropValue>& pm) {
                if (!res.world_settings_game_mode.empty()) return;
                auto it = pm.find("DefaultGameMode");
                if (it != pm.end() && !it->second.str_val.empty()) {
                    res.world_settings_game_mode = it->second.str_val;
                }
            };
            tryExtractGm(map_props);
            for (const auto& [sname, sp] : map_subprops) {
                if (sname.find("WorldSettings") != std::string::npos) {
                    tryExtractGm(sp);
                }
            }
        }
    }

    // Pass 2a: UE5 Open-World One-File-Per-Actor (__ExternalActors__ / __ExternalObjects__) streaming discovery
    const std::vector<std::string> ext_files = DiscoverExternalActorFiles(disk_path);
    if (!ext_files.empty()) {
        if (!world->WorldStreamer) {
            world->WorldStreamer = NewObject<UVioWorldStreamer>(world);
        }
        const double cell_sz = std::max(100.0, world->WorldStreamer->CellSizeCm);
        auto on_cell_load = [](FVioStreamCell& cell) {
            for (const Uuid7& aid : cell.actor_ids) {
                if (UObject* obj = ObjectRegistry::Get().FindObjectById(aid)) {
                    if (AActor* actor = Cast<AActor>(obj)) {
                        actor->SetActorHiddenInGame(false);
                        for (UActorComponent* c : actor->OwnedComponents) {
                            if (auto* sc = Cast<USceneComponent>(c)) sc->SetVisibility(true, true);
                        }
                    }
                }
            }
        };
        auto on_cell_unload = [](FVioStreamCell& cell) {
            for (const Uuid7& aid : cell.actor_ids) {
                if (UObject* obj = ObjectRegistry::Get().FindObjectById(aid)) {
                    if (AActor* actor = Cast<AActor>(obj)) {
                        actor->SetActorHiddenInGame(true);
                        for (UActorComponent* c : actor->OwnedComponents) {
                            if (auto* sc = Cast<USceneComponent>(c)) sc->SetVisibility(false, true);
                        }
                    }
                }
            }
        };
        std::unordered_set<Uuid7> registered_cells;
        for (const std::string& ext_path : ext_files) {
            res.external_actors_found++;
            ParsedUAsset ext_parsed;
            std::vector<ParsedExportProps> ext_props;
            std::string ext_err;
            if (!LoadLevelPackageProps(ext_path, ext_parsed, ext_props, &ext_err)) continue;
            std::vector<AActor*> ext_spawned;
            MaterializePackageActorsIntoWorld(world, ext_parsed, ext_props, res, &ext_spawned);
            res.external_actors_spawned += static_cast<int>(ext_spawned.size());
            for (AActor* a : ext_spawned) {
                if (!a) continue;
                const FVector loc = a->GetActorLocation();
                const int32_t gx = static_cast<int32_t>(std::floor(loc.X / cell_sz));
                const int32_t gy = static_cast<int32_t>(std::floor(loc.Y / cell_sz));
                Uuid7 cid = world->WorldStreamer->RegisterCell(gx, gy, on_cell_load, on_cell_unload);
                if (cid.IsValid()) {
                    registered_cells.insert(cid);
                    if (FVioStreamCell* cell = world->WorldStreamer->FindCellById(cid)) {
                        cell->actor_ids.push_back(a->ObjectId);
                        cell->state = EVioCellState::Loaded;
                    }
                }
            }
        }
        res.streamed_cells_registered = static_cast<int>(registered_cells.size());
    }

    // Pass 2b: Attach Level Blueprint runtime if the .umap itself contains Function exports (e.g. Village_C)
    {
        bool has_level_bp_funcs = false;
        for (const auto& ex : parsed.exports) {
            if (ex.class_name == "Function") { has_level_bp_funcs = true; break; }
        }
        if (has_level_bp_funcs) {
            AActor* level_script = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
            level_script->NamePrivate = FName((parsed.primary_name.empty() ? "LevelScriptActor" : parsed.primary_name).c_str());
            AttachBlueprintRuntimeToActor(level_script, level_path);
            res.actors_spawned++;
        }
    }

    // Bake world-space L1 SH VioGI irradiance probe grid (exact triangle BVH sun-shadowed bounce)
    if (res.lights_spawned > 0 && res.world_bounds.IsValid) {
        FVector sun_dir = FRotator(-49.0, -49.0, 0.0).Vector() * -1.0;
        FLinearColor sun_col(1.0f, 0.96f, 0.88f, 1.0f);
        float sun_inten = 3.45f;
        FLinearColor sky_col(0.72f, 0.85f, 1.0f, 1.0f);
        for (USceneComponent* sc : world->SceneComponents) {
            if (!sc) continue;
            if (auto* dl = Cast<UDirectionalLightComponent>(sc)) {
                sun_dir = -dl->GetComponentRotation().Vector().GetSafeNormal();
                sun_col = dl->LightColor;
                sun_inten = dl->Intensity;
            } else if (auto* sl = Cast<USkyLightComponent>(sc)) {
                sky_col = sl->LightColor;
            }
        }
        const float sun_el = static_cast<float>(std::clamp(sun_dir.Z, 0.0, 1.0));
        const float inv_el = 1.0f / std::max(sun_el, 0.22f);
        const float sun_scale = std::clamp(sun_inten * 0.45f, 0.5f, 3.0f);
        const FLinearColor sun_bounce_col(
            sun_col.R * std::exp(-0.022f * inv_el) * sun_scale,
            sun_col.G * std::exp(-0.125f * inv_el) * sun_scale,
            sun_col.B * std::exp(-0.380f * inv_el) * sun_scale,
            1.0f);
        FVector center = res.has_player_start ? res.player_start_location : res.world_bounds.GetCenter();
        FVector bmin = res.world_bounds.Min - FVector(200.0, 200.0, 100.0);
        FVector bmax = res.world_bounds.Max + FVector(200.0, 200.0, 400.0);
        // Clamp probe volume around playable bounds so distant sky domes do not dilute probe density
        bmin.X = std::max(bmin.X, center.X - 6000.0);
        bmax.X = std::min(bmax.X, center.X + 6000.0);
        bmin.Y = std::max(bmin.Y, center.Y - 6000.0);
        bmax.Y = std::min(bmax.Y, center.Y + 6000.0);
        bmin.Z = std::max(bmin.Z, center.Z - 1200.0);
        bmax.Z = std::min(bmax.Z, center.Z + 2400.0);
        if (bmax.X > bmin.X + 50.0 && bmax.Y > bmin.Y + 50.0 && bmax.Z > bmin.Z + 50.0) {
            world->GetGlobalSDF().BuildFromCollisionWorld(world->Collision, bmin, bmax, 32, 32, 16);
            world->GetIrradianceGrid().BakeFromWorld(
                world->Collision, bmin, bmax, 8, 8, 3,
                sun_dir, sun_bounce_col, sky_col, FLinearColor(0.42f, 0.37f, 0.30f, 1.0f));
        }
    }

    res.ok = true;
    return res;
}

} // namespace ooo
