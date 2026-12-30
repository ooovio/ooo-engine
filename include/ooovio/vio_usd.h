#pragma once

#include "ooovio/asset_importer.h"
#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/World.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

struct FUsdPrimLight {
    Uuid7 light_id;
    std::string name;
    std::string type; // "DistantLight" or "SphereLight"
    FTransform transform = FTransform::Identity;
    FLinearColor color = FLinearColor::White;
    float intensity = 1.0f;
    float radius_cm = 50.0f;

    FUsdPrimLight() : light_id(Uuid7::New()) {}
};

struct FUsdPrimCamera {
    Uuid7 camera_id;
    std::string name;
    FTransform transform = FTransform::Identity;
    float focal_length_mm = 35.0f;
    float horizontal_aperture_mm = 36.0f;
    float fov_deg = 60.0f;

    FUsdPrimCamera() : camera_id(Uuid7::New()) {}
};

struct FUsdMeshInstance {
    Uuid7 instance_id;
    std::string prim_path;
    std::string name;
    FTransform world_transform = FTransform::Identity;
    int mesh_index = -1;
    int material_index = -1;

    FUsdMeshInstance() : instance_id(Uuid7::New()) {}
};

struct FUsdSkelInstance {
    Uuid7 instance_id;
    std::string prim_path;
    std::string name;
    FTransform world_transform = FTransform::Identity;
    int skeletal_mesh_index = -1;
    int animation_index = -1;
    int material_index = -1;

    FUsdSkelInstance() : instance_id(Uuid7::New()) {}
};

struct FUsdSceneMetadata {
    Uuid7 stage_id;
    std::string up_axis = "Z";
    double meters_per_unit = 0.01;
    double time_codes_per_second = 24.0;
    std::vector<FUsdMeshInstance> mesh_instances;
    std::vector<FUsdSkelInstance> skel_instances;
    std::vector<FUsdPrimLight> lights;
    std::vector<FUsdPrimCamera> cameras;
    int skeleton_count = 0;

    FUsdSceneMetadata() : stage_id(Uuid7::New()) {}
};

struct FUsdCompositionStats {
    uint32_t layers_loaded = 0;
    uint32_t sublayers_resolved = 0;
    uint32_t references_resolved = 0;
    uint32_t overrides_applied = 0;
};

struct FUsdExportResult {
    Uuid7 export_id;
    bool ok = false;
    uint32_t static_mesh_count = 0;
    uint32_t skeletal_mesh_count = 0;
    uint32_t light_count = 0;
    uint32_t camera_count = 0;
    uint32_t material_count = 0;
    uint64_t bytes_written = 0;
    std::string error;

    FUsdExportResult() : export_id(Uuid7::New()) {}
};

struct FUsdImportResult {
    Uuid7 import_id;
    bool ok = false;
    uint32_t actors_spawned = 0;
    uint32_t static_meshes_imported = 0;
    uint32_t skeletal_meshes_imported = 0;
    uint32_t animations_imported = 0;
    uint32_t materials_imported = 0;
    uint32_t lights_imported = 0;
    uint32_t cameras_imported = 0;
    std::vector<AActor*> spawned_actors;
    std::vector<UStaticMesh*> static_meshes;
    std::vector<USkeletalMesh*> skeletal_meshes;
    std::vector<UAnimSequence*> animations;
    std::vector<UMaterialInterface*> materials;
    std::string error;

    FUsdImportResult() : import_id(Uuid7::New()) {}
};

struct FUsdSkelImportResult {
    bool ok = false;
    Uuid7 import_id;
    USkeletalMesh* skeletal_mesh = nullptr;
    UAnimSequence* anim_sequence = nullptr;
    uint32_t bone_count = 0;
    uint32_t vertex_count = 0;
    uint32_t keyframe_count = 0;
    std::string error;

    FUsdSkelImportResult() : import_id(Uuid7::New()) {}
};

// Clean-room OpenUSD Binary Crate (.usdc) magic detector ("PXR-USDC")
bool IsUsdCrateFile(const std::string& file_path);

// Clean-room OpenUSD ASCII (.usda) importer (with transparent layer composition & UsdSkel support):
// Parses #usda 1.0 stage metadata, subLayers, references, over overrides, Xform hierarchy,
// Mesh geometry, UsdPreviewSurface materials, SkelRoot/Skeleton/SkelAnimation prims,
// DistantLight/SphereLight, and Camera prims.
bool ImportUsdAsciiFile(const std::string& path,
                        FImportedSceneResult& out,
                        FUsdSceneMetadata* out_meta = nullptr);

// Clean-room OpenUSD Binary Crate (.usdc) importer (with transparent layer composition & UsdSkel support)
bool ImportUsdCrateFile(const std::string& usdc_path,
                        FImportedSceneResult& out,
                        FUsdSceneMetadata* out_meta = nullptr,
                        FUsdCompositionStats* out_comp = nullptr);

// Clean-room OpenUSD ASCII (.usda) world exporter:
// Exports visible static meshes, skeletal meshes (SkelRoot/Skeleton/Mesh/SkelAnimation),
// UsdPreviewSurface materials, lights, and cameras from a live UWorld.
bool ExportWorldToUsdAscii(UWorld* world,
                           const std::string& out_usda_path,
                           std::string* out_error = nullptr);

bool ExportWorldToUsda(UWorld* world,
                       const std::string& out_usda_path,
                       FUsdExportResult* out_res = nullptr);

// Clean-room OpenUSD Binary Crate (.usdc) world exporter
bool ExportWorldToUsdCrate(UWorld* world,
                           const std::string& out_usdc_path,
                           FUsdExportResult* out_res = nullptr);

// Composed USD stage importer into a live UWorld (supports both .usda and .usdc,
// resolving subLayers, references, and sparse over overrides with stronger-layer precedence)
bool ImportUsdStageComposed(UWorld* world,
                            const std::string& root_usd_path,
                            FUsdImportResult* out_res = nullptr,
                            FUsdCompositionStats* out_comp = nullptr);

bool ImportUsdaIntoWorld(UWorld* world,
                         const std::string& usda_path,
                         FUsdImportResult* out_res = nullptr,
                         FUsdCompositionStats* out_comp = nullptr);

bool ImportUsdCrateIntoWorld(UWorld* world,
                             const std::string& usdc_path,
                             FUsdImportResult* out_res = nullptr,
                             FUsdCompositionStats* out_comp = nullptr);

// UsdSkel animated character exporter & importer (auto-dispatches .usda vs .usdc by extension/magic)
bool ExportSkeletalMeshToUsd(const USkeletalMesh* skel_mesh,
                             const UAnimSequence* anim_seq,
                             const std::string& out_path,
                             std::string* out_error = nullptr);

FUsdSkelImportResult ImportUsdSkelFile(const std::string& usd_path,
                                       UObject* outer = nullptr);

} // namespace ooovio
