#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_sequencer.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

// 1. DataTable
struct FVioDataTableRow {
    Uuid7 row_id = Uuid7::New();
    std::string row_name;
    std::unordered_map<std::string, double> numbers;
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, bool> bools;
    std::vector<std::string> object_refs;
};

struct FVioDecodedDataTable {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string table_name;
    std::string row_struct_name;
    std::vector<FVioDataTableRow> rows;

    const FVioDataTableRow* FindRow(const std::string& name) const {
        for (const auto& r : rows) {
            if (r.row_name == name) return &r;
        }
        return nullptr;
    }
};

// 2. CurveFloat
struct FVioRichCurveKey {
    float time = 0.0f;
    float value = 0.0f;
    float arrive_tangent = 0.0f;
    float leave_tangent = 0.0f;
};

struct FVioDecodedCurveFloat {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string curve_name;
    std::vector<FVioRichCurveKey> keys;

    float Evaluate(float time) const;
};

// 3. DataAsset (including custom PrimaryDataAsset subclasses)
struct FVioDecodedDataAsset {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string asset_name;
    std::string asset_class;
    std::unordered_map<std::string, double> numbers;
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, bool> bools;
    std::vector<std::string> referenced_assets;
};

// 4. Enhanced Input: InputAction & InputMappingContext
enum class EVioDecodedInputValueType : uint8_t {
    Boolean = 0,
    Axis1D  = 1,
    Axis2D  = 2,
    Axis3D  = 3
};

struct FVioDecodedInputAction {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string action_name;
    EVioDecodedInputValueType value_type = EVioDecodedInputValueType::Boolean;
    bool consume_input = true;
    bool trigger_when_paused = false;
    std::vector<std::string> triggers;
    std::vector<std::string> modifiers;
};

struct FVioDecodedActionMapping {
    Uuid7 mapping_id = Uuid7::New();
    std::string action_path;
    std::string key_name;
    std::vector<std::string> modifiers;
    std::vector<std::string> triggers;
};

struct FVioDecodedInputMappingContext {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string context_name;
    std::vector<FVioDecodedActionMapping> mappings;
};

// 5. AI: BehaviorTree & BlackboardData
enum class EVioBTNodeKind : uint8_t {
    Root      = 0,
    Composite = 1,
    Task      = 2,
    Decorator = 3,
    Service   = 4
};

struct FVioDecodedBTNode {
    Uuid7 node_id = Uuid7::New();
    int32_t export_index = 0;
    int32_t outer_export_index = 0;
    EVioBTNodeKind kind = EVioBTNodeKind::Task;
    std::string node_class;
    std::string node_name;
};

struct FVioDecodedBehaviorTree {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string tree_name;
    std::string blackboard_asset_path;
    std::vector<FVioDecodedBTNode> nodes;
};

struct FVioDecodedBlackboardKey {
    Uuid7 key_id = Uuid7::New();
    std::string entry_name;
    std::string key_type; // e.g. Object, Vector, Float, Bool, Int, Name, Enum, Class
    bool instance_synced = false;
};

struct FVioDecodedBlackboard {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string blackboard_name;
    std::vector<FVioDecodedBlackboardKey> keys;
};

// 6. Cinematics: LevelSequence
struct FVioDecodedLevelSequence {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string sequence_name;
    float display_rate_fps = 30.0f;
    float duration_seconds = 5.0f;
    std::vector<std::string> track_classes;
    std::vector<std::string> bound_object_names;
    UVioLevelSequence* runtime_sequence = nullptr;
};

// 7. Gameplay Ability System: GameplayEffect
enum class EVioGameplayEffectDurationPolicy : uint8_t {
    Instant     = 0,
    HasDuration = 1,
    Infinite    = 2
};

struct FVioGameplayEffectModifier {
    std::string attribute_name;
    std::string modifier_op = "Add"; // Add, Multiply, Divide, Override
    float magnitude = 0.0f;
};

struct FVioDecodedGameplayEffect {
    Uuid7 asset_id = Uuid7::New();
    std::string file_path;
    std::string effect_name;
    EVioGameplayEffectDurationPolicy duration_policy = EVioGameplayEffectDurationPolicy::Instant;
    float duration_seconds = 0.0f;
    float period_seconds = 0.0f;
    std::vector<FVioGameplayEffectModifier> modifiers;
    std::vector<std::string> granted_tags;
};

// Clean-room binary .uasset data decoders
bool ExtractUAssetDataTable(const std::string& file_path, FVioDecodedDataTable& out);
bool ExtractUAssetCurveFloat(const std::string& file_path, FVioDecodedCurveFloat& out);
bool ExtractUAssetDataAsset(const std::string& file_path, FVioDecodedDataAsset& out);
bool ExtractUAssetInputAction(const std::string& file_path, FVioDecodedInputAction& out);
bool ExtractUAssetInputMappingContext(const std::string& file_path, FVioDecodedInputMappingContext& out);
bool ExtractUAssetBehaviorTree(const std::string& file_path, FVioDecodedBehaviorTree& out);
bool ExtractUAssetBlackboard(const std::string& file_path, FVioDecodedBlackboard& out);
bool ExtractUAssetLevelSequence(const std::string& file_path, FVioDecodedLevelSequence& out);
bool ExtractUAssetGameplayEffect(const std::string& file_path, FVioDecodedGameplayEffect& out);

} // namespace ooovio
