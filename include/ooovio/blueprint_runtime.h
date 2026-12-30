#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/uasset_bytecode.h"
#include "ue/CoreMinimal.h"
#include "ue/Components/ActorComponent.h"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class AActor;
class ACharacter;
class UBehaviorTree;
class UWorld;

namespace ooovio {

// Compiled Blueprint asset holding executable VioScriptVM functions decoded from binary .uasset Function exports.
struct FVioBlueprintAsset {
    Uuid7 blueprint_id = Uuid7::New();
    std::string disk_path;
    std::unordered_map<std::string, VioScriptProgram> functions;
    std::vector<std::string> function_names;
    std::unordered_map<std::string, FVioScriptValue> default_properties;
};

// Latent Delay action ticked by UVioBlueprintRuntimeComponent
struct FVioLatentDelay {
    Uuid7 delay_id = Uuid7::New();
    std::string tag_key;
    float remaining_seconds = 0.0f;
    std::string resume_function;
    std::function<void()> on_complete;
    bool completed = false;
};

enum class EVioLatentActionKind : uint8_t {
    Delay = 0,
    RetriggerableDelay = 1,
    AsyncLoadAsset = 2,
    AsyncLoadClass = 3,
    MoveComponentTo = 4,
    PlayMontageAndWait = 5
};

// Per-world UUIDv7-tracked latent action entry (Delay / RetriggerableDelay / AsyncLoadAsset / MoveComponentTo / PlayMontageAndWait)
struct FVioLatentAction {
    Uuid7 action_id = Uuid7::New();
    Uuid7 world_id = Uuid7::Nil();
    Uuid7 owner_actor_id = Uuid7::Nil();
    Uuid7 target_component_id = Uuid7::Nil();
    EVioLatentActionKind kind = EVioLatentActionKind::Delay;
    std::string tag_key;
    std::string asset_path;
    std::string resume_function;
    float remaining_seconds = 0.0f;
    float elapsed_seconds = 0.0f;
    float duration_seconds = 0.0f;
    FVector start_location = FVector::ZeroVector;
    FVector target_location = FVector::ZeroVector;
    FRotator start_rotation = FRotator::ZeroRotator;
    FRotator target_rotation = FRotator::ZeroRotator;
    bool ease_in = false;
    bool ease_out = false;
    bool shortest_path = true;
    bool load_dispatched = false;
    bool load_ready = false;
    bool completed = false;
    UObject* loaded_object = nullptr;
    std::function<void(const FVioScriptValue&)> on_complete;
};

// Global UUIDv7-keyed latent action manager ticked every frame by TickWorldBlueprintRuntimes
class FVioLatentActionManager {
public:
    static FVioLatentActionManager& Get();

    Uuid7 ScheduleDelay(UWorld* world,
                        AActor* owner,
                        float seconds,
                        std::string resume_function = {},
                        std::function<void(const FVioScriptValue&)> on_complete = {});
    Uuid7 ScheduleRetriggerableDelay(UWorld* world,
                                     AActor* owner,
                                     const std::string& tag_key,
                                     float seconds,
                                     std::string resume_function = {},
                                     std::function<void(const FVioScriptValue&)> on_complete = {});
    Uuid7 ScheduleAsyncLoad(UWorld* world,
                            AActor* owner,
                            const std::string& asset_path,
                            bool load_class,
                            std::string resume_function = {},
                            std::function<void(const FVioScriptValue&)> on_complete = {});
    Uuid7 ScheduleMoveComponentTo(UWorld* world,
                                  AActor* owner,
                                  class USceneComponent* component,
                                  const FVector& target_relative_location,
                                  const FRotator& target_relative_rotation,
                                  float over_time,
                                  bool ease_in = true,
                                  bool ease_out = true,
                                  bool shortest_path = true,
                                  std::string resume_function = {},
                                  std::function<void(const FVioScriptValue&)> on_complete = {});
    Uuid7 SchedulePlayMontageAndWait(UWorld* world,
                                     AActor* owner,
                                     class USkeletalMeshComponent* mesh_comp,
                                     std::string resume_function = {},
                                     std::function<void(const FVioScriptValue&)> on_complete = {});
    void TickWorld(UWorld* world, float delta_seconds);
    size_t GetActiveCount(UWorld* world = nullptr) const;
    void ClearWorld(UWorld* world);
    void ClearAll();

private:
    FVioLatentActionManager() = default;
    std::vector<FVioLatentAction> actions_;
};

// CPU-backed 2D Render Target for procedural Blueprint island/biome masks (UCanvasRenderTarget2D)
struct FVioRenderTarget2D {
    Uuid7 rt_id = Uuid7::New();
    int width = 64;
    int height = 64;
    std::vector<float> rgba; // width * height * 4
};

class FVioRenderTargetRegistry {
public:
    static FVioRenderTargetRegistry& Get();

    Uuid7 Create(int width, int height);
    bool Clear(const Uuid7& rt_id, float r, float g, float b, float a);
    bool DrawCircle(const Uuid7& rt_id, float u_center, float v_center, float radius_uv,
                    float r, float g, float b, float a, float softness = 0.15f);
    FLinearColor Sample(const Uuid7& rt_id, float u, float v) const;
    const FVioRenderTarget2D* Find(const Uuid7& rt_id) const;
    void ClearAll();

private:
    FVioRenderTargetRegistry() = default;
    std::unordered_map<Uuid7, FVioRenderTarget2D> targets_;
};

// Keyframe curve Timeline node ticked by UVioBlueprintRuntimeComponent
struct FVioTimelineKey {
    float time = 0.0f;
    float value = 0.0f;
};

struct FVioTimelineVectorKey {
    float time = 0.0f;
    FVector value = FVector::ZeroVector;
};

struct FVioTimelineColorKey {
    float time = 0.0f;
    FLinearColor value = FLinearColor::White;
};

struct FVioTimelineInstance {
    Uuid7 timeline_id = Uuid7::New();
    std::string name;
    std::vector<FVioTimelineKey> keys;
    std::vector<FVioTimelineVectorKey> vector_keys;
    std::vector<FVioTimelineColorKey> color_keys;
    float length = 1.0f;
    float current_time = 0.0f;
    float play_rate = 1.0f;
    bool looping = false;
    bool playing = false;
    std::function<void(float)> on_update;
    std::function<void(const FVector&)> on_update_vector;
    std::function<void(const FLinearColor&)> on_update_color;
    std::function<void()> on_finished;

    float Evaluate(float t) const;
    FVector EvaluateVector(float t) const;
    FLinearColor EvaluateColor(float t) const;
    void Play() { playing = true; }
    void PlayFromStart() { current_time = 0.0f; playing = true; }
    void Stop() { playing = false; }
    bool Tick(float delta_seconds);
};

// UUIDv7-keyed multicast Blueprint Event Dispatcher
struct FVioBlueprintDispatcher {
    Uuid7 dispatcher_id = Uuid7::New();
    std::string name;
    using ListenerFn = std::function<void(const std::vector<FVioScriptValue>&)>;
    std::unordered_map<Uuid7, ListenerFn> listeners;

    Uuid7 Bind(ListenerFn fn) {
        Uuid7 id = Uuid7::New();
        listeners[id] = std::move(fn);
        return id;
    }
    bool Unbind(const Uuid7& binding_id) { return listeners.erase(binding_id) > 0; }
    void Clear() { listeners.clear(); }
    void Broadcast(const std::vector<FVioScriptValue>& args) const {
        auto snapshot = listeners;
        for (const auto& [id, fn] : snapshot) {
            if (fn) fn(args);
        }
    }
};

// Global UUIDv7-keyed Blueprint Interface dispatch registry
class FVioBlueprintInterfaceRegistry {
public:
    using HandlerFn = std::function<FVioScriptValue(const std::vector<FVioScriptValue>&)>;

    static FVioBlueprintInterfaceRegistry& Get();

    void RegisterImplementation(const Uuid7& actor_id,
                                const std::string& interface_name,
                                const std::string& message_name,
                                HandlerFn handler);
    bool ImplementsInterface(const Uuid7& actor_id, const std::string& interface_name) const;
    bool CallInterfaceMessage(const Uuid7& actor_id,
                              const std::string& interface_name,
                              const std::string& message_name,
                              const std::vector<FVioScriptValue>& args = {},
                              FVioScriptValue* out_return = nullptr) const;
    void UnregisterActor(const Uuid7& actor_id);
    void Clear();

private:
    FVioBlueprintInterfaceRegistry() = default;
    // actor_id -> (interface_name -> (message_name -> handler))
    std::unordered_map<Uuid7, std::unordered_map<std::string, std::unordered_map<std::string, HandlerFn>>> table_;
};

// Runtime component attached to Blueprint-spawned actors so UserConstructionScript, ReceiveBeginPlay,
// ReceiveTick, Latent Delays, Timelines, Event Dispatchers, and custom EventGraph functions execute live on VioScriptVM.
class UVioBlueprintRuntimeComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UVioBlueprintRuntimeComponent, UActorComponent, Engine)
public:
    Uuid7 RuntimeId = Uuid7::New();
    std::shared_ptr<FVioBlueprintAsset> BlueprintAsset;
    std::unordered_map<std::string, FVioScriptValue> ScriptVariables;
    std::vector<FVioLatentDelay> ActiveDelays;
    std::unordered_map<Uuid7, FVioTimelineInstance> Timelines;
    std::unordered_map<std::string, FVioBlueprintDispatcher> Dispatchers;
    bool bConstructionExecuted = false;
    bool bBeginPlayExecuted = false;
    uint64_t TickCount = 0;

    bool ExecuteConstructionScript();
    bool ExecuteBeginPlay();
    bool ExecuteTick(float DeltaSeconds);
    void TickLatentAndTimelines(float DeltaSeconds);

    Uuid7 ScheduleDelay(float seconds, std::string resume_function = {}, std::function<void()> on_complete = {});
    Uuid7 ScheduleRetriggerableDelay(const std::string& tag_key,
                                     float seconds,
                                     std::string resume_function = {},
                                     std::function<void()> on_complete = {});
    Uuid7 ScheduleAsyncLoadAsset(const std::string& asset_path,
                                 bool load_class = false,
                                 std::string resume_function = {},
                                 std::function<void(UObject*)> on_complete = {});
    Uuid7 AddTimeline(FVioTimelineInstance timeline);
    FVioTimelineInstance* FindTimeline(const Uuid7& timeline_id);
    FVioBlueprintDispatcher& GetOrCreateDispatcher(const std::string& dispatcher_name);

    bool CallFunction(const std::string& func_name,
                      FVioScriptValue* out_return = nullptr,
                      const std::vector<FVioScriptValue>& args = {},
                      std::vector<FVioVmTraceEntry>* trace_out = nullptr,
                      uint32_t max_trace_steps = 256);

    bool CallUbergraphEntryPoint(uint32_t entry_byte_offset,
                                 const std::string& ubergraph_name = {},
                                 FVioScriptValue* out_return = nullptr,
                                 const std::vector<FVioScriptValue>& args = {});
};

// Attach a loaded FVioBlueprintAsset to any UObject (e.g. UGameInstance / BP_GI) keyed by UUIDv7.
bool AttachBlueprintAssetToObject(UObject* obj, const std::string& blueprint_disk_path);
std::shared_ptr<FVioBlueprintAsset> FindBlueprintAssetForObject(const Uuid7& object_id);
UVioBlueprintRuntimeComponent* FindBlueprintRuntimeForActor(const Uuid7& actor_id);

// Host/MCP level transition hook invoked by Blueprint Kismet OpenLevel / OpenLevelBySoftObjectPtr / ServerTravel.
using OpenLevelCallback = std::function<bool(UWorld*, const std::string& level_name)>;
void SetOpenLevelHandler(OpenLevelCallback cb);
bool RequestOpenLevel(UWorld* world, const std::string& level_name);
std::string GetLastOpenLevelTarget();

// Registers 200+ standard K2 Math / System / Actor / World / Physics / String / Container /
// GameplayStatics / Audio / VFX / GAS / UI / AI / Latent / Macro / DynamicMesh / Interface / Dispatcher natives on `vm`.
void RegisterStandardK2Natives(VioScriptVM& vm, UWorld* world = nullptr);

// Ensures built-in Actor/Component/Math/K2 native script bindings are registered on VioScriptVM.
void RegisterBlueprintRuntimeNatives();

// Loads & caches all decodable Blueprint Function bytecode exports from a .uasset file.
std::shared_ptr<FVioBlueprintAsset> LoadBlueprintAssetRuntime(const std::string& disk_path);

// Attaches a UVioBlueprintRuntimeComponent to an actor and immediately executes UserConstructionScript if present.
UVioBlueprintRuntimeComponent* AttachBlueprintRuntimeToActor(AActor* actor, const std::string& blueprint_disk_path);

// Binds UMG FVioButton events (OnClicked / OnPressed / OnHovered) on `widget` to Blueprint VM functions
// (matching BndEvt__<WidgetName>_OnClicked or explicit registrations).
size_t BindUserWidgetEventsToBlueprint(class UUserWidget* widget, const std::string& bp_disk_path = {});
bool BindUserWidgetButtonEvent(class UUserWidget* widget,
                               const std::string& button_name,
                               const std::string& event_name,
                               const std::string& bp_func_name);

// C++ <-> Blueprint virtual override thunk for BlueprintNativeEvent / BlueprintImplementableEvent
bool InvokeBlueprintEvent(UObject* obj,
                          const std::string& event_name,
                          const std::vector<FVioScriptValue>& args = {},
                          FVioScriptValue* out_return = nullptr);

// Ticks all UVioBlueprintRuntimeComponents attached to actors in the world.
void TickWorldBlueprintRuntimes(UWorld* world, float delta_seconds);

// Builds & binds a full multi-state AnimBlueprint UAnimStateMachine (Idle / Run / JumpStart / JumpApex / JumpLand
// + BlendSpace support) onto a character's USkeletalMeshComponent, driven live by velocity & falling state.
bool BindAnimBlueprintToCharacter(ACharacter* character, const std::string& anim_bp_path);

// Loads a real binary UE5 BehaviorTree .uasset (composites, BTTask_MoveTo, BTTask_Wait, BTTask_BlueprintBase)
// and instantiates a runnable UBehaviorTree bound to VioScriptVM & UNavigationSystemV1.
::UBehaviorTree* LoadBehaviorTreeFromUAsset(UObject* outer, const std::string& asset_path);

} // namespace ooovio
