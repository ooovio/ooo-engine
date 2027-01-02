#pragma once

#include "ooo/uuid7.h"
#include "ue/CoreMinimal.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Materials/MaterialInterface.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ooo {

struct FImportedSceneNode {
    std::string name;
    int32_t node_index = -1;
    int32_t static_mesh_index = -1;
    int32_t skeletal_mesh_index = -1;
    FTransform world_transform = FTransform::Identity;
};

struct FImportedSceneResult {
    Uuid7 import_id;
    bool ok = false;
    std::string error;

    std::vector<UStaticMesh*> static_meshes;
    std::vector<USkeletalMesh*> skeletal_meshes;
    std::vector<UMaterialInterface*> materials;
    std::vector<UAnimSequence*> animations;
    std::vector<UTexture2D*> textures;

    int32_t active_scene_index = -1;
    bool has_scene_nodes = false;
    std::vector<FImportedSceneNode> scene_nodes;
};

struct FCookPakStats {
    Uuid7 cook_id;
    size_t files_cooked = 0;
    size_t compressed_files = 0;
    uint64_t total_raw_bytes = 0;
    uint64_t total_compressed_bytes = 0;
    uint64_t output_pak_bytes = 0;
};

// Wavefront .obj (+ optional companion .mtl) importer.
// Supports v/vn/vt/f (triangles & convex polygon fan triangulation, positive & negative indices,
// v, v/vt, v//vn, v/vt/vn), usemtl material section bucketing, smooth normal synthesis, and bounds.
bool ImportObjFile(const std::string& path, FImportedSceneResult& out);

// glTF 2.0 (.gltf JSON + external/base64 buffers and .glb binary container) importer.
// Builds UMaterialInterface, UStaticMesh, USkeletalMesh (with RefSkeleton + UNORM8 SkinInfluences),
// UAnimSequence bone/morph tracks, and embedded UTexture2D assets when present.
bool ImportGltfFile(const std::string& path, FImportedSceneResult& out);

// Dispatches .glb / .gltf / .obj based on file extension (case-insensitive).
bool ImportMeshFile(const std::string& path, FImportedSceneResult& out);

// Cooks every regular file under src_dir recursively into a binary .pak v11 archive
// (magic 0x5A6F12E1, version 11, zlib or raw payloads, index, and footer) directly mountable
// via ooo::PakVFS::MountPak.
bool CookDirectoryToPak(const std::string& src_dir,
                        const std::string& out_pak_path,
                        FCookPakStats* out_stats = nullptr,
                        std::string* out_error = nullptr);

struct FCookedMeshletSidecar {
    std::string virtual_path; // "/Game/__DerivedMeshlets__/<64-hex-key>.mlt4"
    std::string disk_path;    // staged file in temp_stage_dir (empty if kept in memory via blob)
    std::string ddc_key;
    std::vector<uint8_t> blob; // populated directly when temp_stage_dir is empty (zero temp-file churn)
};

// Prebuilds MLT4 meshlet LOD hierarchies during content cook for dense static meshes
// (.uasset, .gltf, .glb, .obj) so packaged runtimes incur zero first-frame meshlet build cost.
size_t CookDerivedMeshletsForContentFiles(
    const std::vector<std::pair<std::string, std::string>>& content_virtual_and_disk_paths,
    const std::string& temp_stage_dir,
    std::vector<FCookedMeshletSidecar>& out_sidecars,
    uint32_t min_triangles = 4096u);

// Looks up a pre-cooked content-addressed MLT4 meshlet hierarchy from mounted PakVFS/IoStore
// and attaches it directly to sm->MeshletData at asset load time.
bool TryAttachCookedMeshletFromPakVfs(UStaticMesh* sm);

} // namespace ooo
