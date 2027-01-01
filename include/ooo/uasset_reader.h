#pragma once

#include "ooo/uuid7.h"
#include "ooo/material_compiler.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooo {

struct UAssetImport {
    std::string class_package;
    std::string class_name;
    int32_t outer_index = 0;
    std::string object_name;
    std::string package_name;
    bool optional = false;
};

struct UAssetExport {
    int32_t class_index = 0;
    int32_t super_index = 0;
    int32_t template_index = 0;
    int32_t outer_index = 0;
    std::string class_name;
    std::string object_name;
    uint32_t object_flags = 0;
    int64_t serial_size = 0;
    int64_t serial_offset = 0;
};

struct UAssetTrailerEntry {
    uint8_t io_hash[20]{};
    int64_t offset = 0;
    int64_t compressed_size = 0;
    int64_t raw_size = 0;
};

struct ParsedBoneInfo {
    std::string name;
    int32_t parent_index = -1;
    FTransform ref_pose = FTransform::Identity;
};

struct ParsedMorphDelta {
    FVector3f position_delta{};
    FVector3f tangent_z_delta{};
    uint32_t source_idx = 0;
};

struct ParsedMorphTarget {
    std::string name;
    std::vector<ParsedMorphDelta> deltas;
};

struct ParsedSkinInfluence {
    uint16_t bone_indices[8]{};
    float bone_weights[8]{};
};

struct ParsedMeshSection {
    uint32_t material_index = 0;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
};

struct ParsedMeshData {
    std::vector<FVector3f> positions;       // welded unique vertices
    std::vector<FVector3f> normals;
    std::vector<FVector3f> tangents;
    std::vector<FVector2f> uvs;
    std::vector<FColor> colors;
    std::vector<uint32_t> indices;          // 3 per triangle, bucketed by material slot
    std::vector<uint32_t> source_vertex_id; // maps vertex -> raw vertex index (for morph/skin)
    std::vector<int32_t> triangle_material_slot;
    std::vector<ParsedMeshSection> sections;
    std::vector<std::string> material_slots;
    std::vector<ParsedSkinInfluence> skin_weights; // parallel to positions (if skeletal)
    FBox bounds;
    uint32_t raw_vertex_count = 0;
    uint32_t triangle_count = 0;
};

struct ParsedTexture2D {
    int32_t width = 0;
    int32_t height = 0;
    std::string source_format; // e.g. TSF_BGRA8
    std::vector<uint8_t> rgba8_pixels; // Always normalized to RGBA8 for Metal/CUDA upload
};

struct ParsedMaterialData {
    bool is_instance = false;
    bool has_expression_graph = false;
    bool uses_vertex_color = true;
    bool is_detail_modulator = false;
    std::string parent_asset_path;
    std::string blend_mode = "BLEND_Opaque";
    float opacity_mask_clip = 0.3333f;
    bool has_opacity_mask_clip = false;
    std::unordered_map<std::string, float> scalar_params;
    std::unordered_map<std::string, FLinearColor> vector_params;
    std::unordered_map<std::string, std::string> texture_params; // param name -> /Game/... path
    std::unordered_map<std::string, bool> static_switch_params;
    std::vector<std::string> referenced_textures;
    UMaterialGraph graph;
};

struct ParsedUAsset {
    Uuid7 asset_id;
    std::string file_path;
    std::string package_name;
    int32_t legacy_file_version = 0;
    int32_t legacy_package_version = 0;
    int32_t package_format_version = 0;
    int32_t total_header_size = 0;
    std::string primary_class;
    std::string primary_name;

    std::vector<std::string> names;
    std::vector<std::string> soft_object_paths;
    std::vector<UAssetImport> imports;
    std::vector<UAssetExport> exports;
    std::vector<UAssetTrailerEntry> trailer_entries;

    bool has_static_mesh = false;
    bool has_skeletal_mesh = false;
    bool has_skeleton = false;
    bool has_texture = false;
    bool has_material = false;
    bool has_mpc = false;

    struct ParsedMpcData {
        std::string name;
        std::unordered_map<std::string, float> scalar_params;
        std::unordered_map<std::string, FLinearColor> vector_params;
    };

    ParsedMeshData mesh;
    std::vector<ParsedBoneInfo> bones;
    std::vector<ParsedMorphTarget> morph_targets;
    std::string skeleton_asset_path;
    std::vector<std::string> mesh_material_paths;
    ParsedTexture2D texture;
    ParsedMaterialData material;
    ParsedMpcData mpc;
};

struct ParsedExportProps {
    bool has_location = false;
    bool has_rotation = false;
    bool has_scale = false;
    FVector location = FVector::ZeroVector;
    FRotator rotation = FRotator::ZeroRotator;
    FVector scale = FVector::OneVector;
    int32_t attach_parent_index = 0;  // 1-based export index (>0)
    int32_t root_component_index = 0; // 1-based export index (>0)
    std::string static_mesh_path;
    std::string skeletal_mesh_path;
    std::string anim_class_path;
    std::string scs_parent_name;
    std::vector<std::string> override_materials;
    float intensity = -1.0f;
    uint8_t intensity_units = 0; // 0=Unitless, 1=Candelas, 2=Lumens
    bool has_cast_shadows = false;
    bool cast_shadows = true;
    float attenuation_radius = -1.0f;
    float temperature = 0.0f;
    bool use_temperature = false;
    bool has_light_color = false;
    FLinearColor light_color = FLinearColor::White;
    float fog_density = -1.0f;
    float fog_height_falloff = -1.0f;
    float fog_start_distance = -1.0f;
    bool has_fog_color = false;
    FLinearColor fog_inscattering_color = FLinearColor(0.58f, 0.72f, 0.86f, 1.0f);
    bool pp_unbound = true;
    float pp_priority = 0.0f;
    float pp_blend_radius = 100.0f;
    float pp_blend_weight = 1.0f;
    bool pp_override_exposure = false;
    float pp_exposure_bias = 0.0f;
    bool pp_override_bloom = false;
    float pp_bloom_intensity = 0.0f;
    bool pp_override_vignette = false;
    float pp_vignette_intensity = 0.0f;
    std::string actor_label;
    // GameMode CDO fields:
    std::string default_pawn_class_path;
    std::string player_controller_class_path;
    std::string hud_class_path;
    std::string game_state_class_path;
    std::string player_state_class_path;
    // Generic reflected Blueprint actor level-instance overrides (arrays, structs, soft refs, scalars):
    std::unordered_map<std::string, FReflectedPropValue> custom_props;
};

struct ParsedBlueprintInfo {
    std::string blueprint_disk_path;
    std::string native_parent_script_path;
    std::string default_pawn_class_path;
    std::string player_controller_class_path;
    std::string hud_class_path;
    std::string game_state_class_path;
    std::string player_state_class_path;
    std::vector<std::string> function_names;
    std::unordered_map<std::string, ParsedExportProps> component_templates;
};

struct ParsedAnimTransitionRule {
    std::string from_state;
    std::string to_state;
    std::string condition_var;
    bool invert = false;
    float speed_threshold = 15.0f;
    float crossfade_duration = 0.15f;
};

struct ParsedAnimBPState {
    std::string name;
    std::string sequence_path;
    std::string blendspace_path;
    bool loop = true;
    float play_rate = 1.0f;
};

struct ParsedLayeredBoneFilter {
    std::string branch_bone_name;
    int32_t blend_depth = 1;
    bool mesh_space_rotation = false;
};

struct ParsedBlendSpaceSample {
    std::string sequence_path;
    float x = 0.0f;
    float y = 0.0f;
    float rate_scale = 1.0f;
};

struct ParsedAnimBPGraph {
    std::string asset_path;
    std::string entry_state_name;
    std::string idle_sequence_path;
    std::string run_sequence_path;
    std::string run_blendspace_path;
    std::string jump_start_path;
    std::string jump_loop_path;
    std::string jump_land_path;
    std::vector<std::string> state_names;
    std::vector<ParsedAnimBPState> states;
    std::vector<std::string> sequence_paths;
    std::vector<std::string> blendspace_paths;
    std::vector<std::string> aim_offset_paths;
    std::vector<ParsedBlendSpaceSample> blendspace_samples;
    std::vector<ParsedAnimTransitionRule> transitions;
    std::vector<std::string> slot_names;
    std::vector<ParsedLayeredBoneFilter> layered_bone_filters;
    std::vector<std::string> kismet_update_functions;
};

// Parse a multi-version binary .uasset/.umap file.
// If decode_payloads is false, only header/tables/metadata are parsed (ultra-fast for inspection).
// If max_texture_dim > 0, 4K+ textures are box-filtered directly into target dimensions during decode
// without allocating a full-resolution intermediate RGBA8 buffer.
bool LoadUAssetFile(const std::string& file_path, ParsedUAsset& out,
                    bool decode_payloads = true, std::string* out_error = nullptr,
                    int max_texture_dim = 0);

// Parse a .umap or .uasset once and extract per-export component/actor properties.
bool LoadLevelPackageProps(const std::string& file_path, ParsedUAsset& out_asset,
                           std::vector<ParsedExportProps>& out_props,
                           std::string* out_error = nullptr);

// Resolve a blueprint asset's native parent script class, GameMode CDO classes, and component templates.
bool InspectBlueprintAsset(const std::string& package_or_disk_path, ParsedBlueprintInfo& out,
                           int max_depth = 8);

// Resolve an AnimBlueprint's referenced idle AnimSequence asset path (preferring *Idle*).
bool InspectAnimBlueprintIdleSequence(const std::string& anim_bp_path, std::string& out_idle_seq_path);

// Resolve an AnimBlueprint's full state-machine graph (Idle/Run/Jump sequences, BlendSpaces, AimOffsets, Slots, LayeredBoneBlends).
bool InspectAnimBlueprintGraph(const std::string& anim_bp_path, ParsedAnimBPGraph& out_graph);

// Decode SampleData (sequence path + 2D grid coordinates + rate scale) from a binary BlendSpace / AimOffset .uasset.
bool InspectBlendSpaceSamples(const std::string& blendspace_path, std::vector<ParsedBlendSpaceSample>& out_samples);

// Extract generic reflected UPROPERTY values from a .uasset's primary/CDO export (and optional subobject exports).
// Works for UDataAsset subclasses, Blueprint CDOs (Default__*_C), InputAction, InputMappingContext, and AnimMontage.
bool ExtractUAssetObjectProperties(
    const std::string& package_or_disk_path,
    std::unordered_map<std::string, FReflectedPropValue>& out_cdo_props,
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>>* out_subobject_props = nullptr,
    std::string* out_primary_class = nullptr,
    std::vector<std::string>* out_export_classes = nullptr);

// Extract recursive reflected UPROPERTY rows from a binary UE5 UDataTable .uasset (including nested StructProperty fields).
bool ExtractUAssetDataTableReflectedRows(
    const std::string& file_path,
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>>& out_rows);

// Dynamically load/cache a Blueprint-derived UClass whose Factory creates the native C++ parent
// and applies the Blueprint's CDO + component subobject UPROPERTY defaults.
UClass* LoadBlueprintClass(const std::string& asset_path);

// Load parsed mesh payload from DDC cache first, falling back to full .uasset disk parse.
bool LoadMeshFromDdcOrDisk(const std::string& ddc_key, const std::string& disk_path, ParsedUAsset& out);
// Store a parsed static/skeletal mesh payload into the DerivedDataCache under ddc_key.
bool SaveMeshToDdc(const std::string& ddc_key, const ParsedUAsset& parsed);

// Resolve a UE5 /Game/... or plugin /<PluginName>/... content package path to a disk file path.
std::string ResolveContentPackagePathToDisk(const std::string& raw_path, const char* ext = ".uasset");

// Serialize a ParsedUAsset summary to JSON (optimized for AI agents: `ooo inspect`).
std::string FormatUAssetInspectJson(const ParsedUAsset& asset);

} // namespace ooo
