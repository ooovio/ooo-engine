#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "AI/NavigationSystem.h"
#include "GameFramework/GameplayFrameworkExt.h"
#include "Subsystems/Subsystem.h"
#include "ooovio/uuid7.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>
#include <variant>
#include <vector>

// ============================================================================
// 1. Environment Query System (UVioEQS)
// ============================================================================

enum class EEQSGeneratorType : uint8 {
    Grid = 0,
    Donut = 1,
    Ring = 2,
    NavMeshPoints = 3
};

enum class EEQSTestType : uint8 {
    Distance = 0,
    VisibilityTrace = 1,
    DotProduct = 2,
    PathLength = 3
};

struct FEQSTestSpec {
    ooovio::Uuid7 test_id;
    EEQSTestType type = EEQSTestType::Distance;
    float weight = 1.0f;
    bool filter_only = false;
    bool invert_score = false;
    float min_value = -1e30f;
    float max_value = 1e30f;
    bool require_visible = true;
    FVector ref_direction = FVector::ForwardVector;
    ECollisionChannel trace_channel = ECC_Visibility;
    double trace_height_offset_cm = 0.0;

    FEQSTestSpec() : test_id(ooovio::Uuid7::New()) {}
};

struct FEQSQuerySpec {
    ooovio::Uuid7 query_id;
    EEQSGeneratorType generator = EEQSGeneratorType::Grid;
    FVector origin = FVector::ZeroVector;
    FVector target_pos = FVector::ZeroVector;
    double radius_cm = 500.0;
    double inner_radius_cm = 100.0;
    double spacing_cm = 100.0;
    int32 ring_count = 3;
    int32 points_per_ring = 12;
    std::vector<FEQSTestSpec> tests;

    FEQSQuerySpec() : query_id(ooovio::Uuid7::New()) {}
};

struct FEQSCandidate {
    FVector Location = FVector::ZeroVector;
    float Score = 0.0f;
    bool bPassedFilter = true;
};

class UVioEQS : public UObject {
    OOOVIO_DECLARE_CLASS(UVioEQS, UObject, AIModule)
public:
    ooovio::Uuid7 QuerySystemId;

    UVioEQS() : QuerySystemId(ooovio::Uuid7::New()) {}

    static void RunQuery(UWorld* World,
                         UNavigationSystemV1* NavSys,
                         const FEQSQuerySpec& Spec,
                         std::vector<FEQSCandidate>& OutRanked);
};

// ============================================================================
// 2. AI Perception (UVioAIPerceptionComponent & FVioAIPerceptionSystem)
// ============================================================================

enum class EVioSenseType : uint8 {
    Sight = 0,
    Hearing = 1,
    Damage = 2
};

struct FVioStimulus {
    ooovio::Uuid7 SourceActorId;
    EVioSenseType Sense = EVioSenseType::Sight;
    FVector Location = FVector::ZeroVector;
    float Strength = 1.0f;
    float AgeSeconds = 0.0f;
    bool bSuccessfullySensed = false;
};

struct FVioSightConfig {
    float SightRadiusCm = 1500.0f;
    float LoseSightRadiusCm = 1800.0f;
    float PeripheralVisionHalfAngleDeg = 60.0f;
    float MaxAgeSeconds = 5.0f;
    ECollisionChannel SightTraceChannel = ECC_Visibility;
    bool bEnabled = true;
};

struct FVioHearingConfig {
    float HearingRangeCm = 1200.0f;
    float MaxAgeSeconds = 4.0f;
    bool bEnabled = true;
};

struct FVioDamageConfig {
    float MaxAgeSeconds = 6.0f;
    bool bEnabled = true;
};

class UVioAIPerceptionComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UVioAIPerceptionComponent, UActorComponent, AIModule)
public:
    ooovio::Uuid7 PerceptionId;
    FVioSightConfig SightConfig;
    FVioHearingConfig HearingConfig;
    FVioDamageConfig DamageConfig;

    std::function<void(const ooovio::Uuid7& SourceActorId, const FVioStimulus& Stimulus)> OnTargetPerceptionUpdated;

    UVioAIPerceptionComponent() : PerceptionId(ooovio::Uuid7::New()) {}

    std::vector<ooovio::Uuid7> GetPerceivedActors(EVioSenseType Sense) const;
    const FVioStimulus* GetStimulus(const ooovio::Uuid7& SourceActorId) const;
    const FVioStimulus* GetStimulus(const ooovio::Uuid7& SourceActorId, EVioSenseType Sense) const;
    void ClearAllStimuli() { Stimuli_.clear(); }

private:
    friend class FVioAIPerceptionSystem;

    struct FPerActorStimuli {
        std::array<std::optional<FVioStimulus>, 3> BySense;
    };

    void SetStimulusInternal(const FVioStimulus& Stim, bool bNotify);
    void AgeAndExpireInternal(float Dt);

    std::unordered_map<ooovio::Uuid7, FPerActorStimuli> Stimuli_;
};

class FVioAIPerceptionSystem {
public:
    ooovio::Uuid7 SystemId;

    FVioAIPerceptionSystem() : SystemId(ooovio::Uuid7::New()) {}

    void RegisterListener(UVioAIPerceptionComponent* Listener);
    void UnregisterListener(UVioAIPerceptionComponent* Listener);

    void RegisterStimulusSource(AActor* SourceActor);
    void UnregisterStimulusSource(AActor* SourceActor);

    void ReportNoiseEvent(const FVector& Pos,
                          float Loudness,
                          float MaxRangeCm,
                          const ooovio::Uuid7& InstigatorId);

    void ReportDamageEvent(const ooovio::Uuid7& VictimId,
                           const ooovio::Uuid7& InstigatorId,
                           float Amount,
                           const FVector& HitPos);

    void Tick(UWorld* World, float Dt);

    size_t GetListenerCount() const { return Listeners_.size(); }
    size_t GetStimulusSourceCount() const { return Sources_.size(); }

private:
    std::unordered_map<ooovio::Uuid7, UVioAIPerceptionComponent*> Listeners_;
    std::unordered_map<ooovio::Uuid7, AActor*> Sources_;
};

// ============================================================================
// 3. Hierarchical StateTree (UVioStateTree)
// ============================================================================

enum class EVioStateTreeStatus : uint8 {
    Running = 0,
    Succeeded = 1,
    Failed = 2
};

enum class EVioTransitionTrigger : uint8 {
    OnTick = 0,
    OnStateSucceeded = 1,
    OnStateFailed = 2,
    OnEvent = 3
};

using FVioStateTreeValue = std::variant<bool, int32, float, FVector, ooovio::Uuid7>;

struct FVioStateTreeContext {
    std::unordered_map<ooovio::Uuid7, FVioStateTreeValue> Blackboard;
    std::vector<ooovio::Uuid7> PendingEventTagIds;
    UWorld* World = nullptr;
    AActor* OwnerActor = nullptr;
    float DeltaSeconds = 0.0f;

    void SetBool(const ooovio::Uuid7& KeyId, bool Value) { Blackboard[KeyId] = Value; }
    void SetInt(const ooovio::Uuid7& KeyId, int32 Value) { Blackboard[KeyId] = Value; }
    void SetFloat(const ooovio::Uuid7& KeyId, float Value) { Blackboard[KeyId] = Value; }
    void SetVector(const ooovio::Uuid7& KeyId, const FVector& Value) { Blackboard[KeyId] = Value; }
    void SetId(const ooovio::Uuid7& KeyId, const ooovio::Uuid7& Value) { Blackboard[KeyId] = Value; }

    bool GetBool(const ooovio::Uuid7& KeyId, bool DefaultVal = false) const;
    int32 GetInt(const ooovio::Uuid7& KeyId, int32 DefaultVal = 0) const;
    float GetFloat(const ooovio::Uuid7& KeyId, float DefaultVal = 0.0f) const;
    FVector GetVector(const ooovio::Uuid7& KeyId, const FVector& DefaultVal = FVector::ZeroVector) const;
    ooovio::Uuid7 GetId(const ooovio::Uuid7& KeyId, const ooovio::Uuid7& DefaultVal = ooovio::Uuid7::Nil()) const;
    bool HasKey(const ooovio::Uuid7& KeyId) const { return Blackboard.find(KeyId) != Blackboard.end(); }
};

struct FVioStateTreeTransition {
    ooovio::Uuid7 TransitionId;
    ooovio::Uuid7 TargetStateId;
    EVioTransitionTrigger Trigger = EVioTransitionTrigger::OnTick;
    ooovio::Uuid7 EventTagId;
    int32 Priority = 0;
    std::function<bool(const FVioStateTreeContext&)> Condition;

    FVioStateTreeTransition() : TransitionId(ooovio::Uuid7::New()) {}
};

struct FVioStateTreeState {
    ooovio::Uuid7 StateId;
    ooovio::Uuid7 ParentStateId;
    std::function<bool(const FVioStateTreeContext&)> EnterCondition;
    std::function<void(FVioStateTreeContext&)> OnEnter;
    std::function<EVioStateTreeStatus(FVioStateTreeContext&)> OnTick;
    std::function<void(FVioStateTreeContext&)> OnExit;
    std::vector<FVioStateTreeTransition> Transitions;

    FVioStateTreeState() : StateId(ooovio::Uuid7::New()) {}
};

struct FVioStateTreeEvaluator {
    ooovio::Uuid7 EvaluatorId;
    std::function<void(FVioStateTreeContext&)> TickFn;

    FVioStateTreeEvaluator() : EvaluatorId(ooovio::Uuid7::New()) {}
};

class UVioStateTree : public UObject {
    OOOVIO_DECLARE_CLASS(UVioStateTree, UObject, AIModule)
public:
    ooovio::Uuid7 TreeId;

    UVioStateTree() : TreeId(ooovio::Uuid7::New()) {}

    ooovio::Uuid7 AddState(const FVioStateTreeState& State);
    ooovio::Uuid7 AddEvaluator(const FVioStateTreeEvaluator& Evaluator);

    bool Start(FVioStateTreeContext& Context, const ooovio::Uuid7& RootStateId);
    void Stop(FVioStateTreeContext& Context);
    void SendEvent(FVioStateTreeContext& Context, const ooovio::Uuid7& EventTagId);
    EVioStateTreeStatus Tick(FVioStateTreeContext& Context, float Dt);

    const std::vector<ooovio::Uuid7>& GetActiveStateStack() const { return ActiveStack_; }
    ooovio::Uuid7 GetActiveLeafStateId() const;
    bool IsStateActive(const ooovio::Uuid7& StateId) const;
    bool IsRunning() const { return !ActiveStack_.empty(); }

private:
    bool BuildPathFromRoot(const ooovio::Uuid7& TargetStateId, std::vector<ooovio::Uuid7>& OutPath) const;
    bool TransitionTo(FVioStateTreeContext& Context, const ooovio::Uuid7& TargetStateId);

    std::unordered_map<ooovio::Uuid7, FVioStateTreeState> States_;
    std::vector<ooovio::Uuid7> EvaluatorOrder_;
    std::unordered_map<ooovio::Uuid7, FVioStateTreeEvaluator> Evaluators_;
    std::vector<ooovio::Uuid7> ActiveStack_;
};

// ============================================================================
// 4. Smart Objects (UVioSmartObjectSubsystem)
// ============================================================================

struct FVioSmartObjectSlot {
    ooovio::Uuid7 SlotId;
    ooovio::Uuid7 ObjectId;
    FTransform WorldTransform = FTransform::Identity;
    FGameplayTagContainer ActivityTags;
    bool bClaimed = false;
    ooovio::Uuid7 ClaimantId;
    bool bInUse = false;

    FVioSmartObjectSlot() : SlotId(ooovio::Uuid7::New()) {}
};

struct FVioSmartObjectClaimHandle {
    ooovio::Uuid7 HandleId;
    ooovio::Uuid7 SlotId;
    ooovio::Uuid7 ClaimantId;

    bool IsValid() const {
        return HandleId.IsValid() && SlotId.IsValid() && ClaimantId.IsValid();
    }
};

class UVioSmartObjectSubsystem : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UVioSmartObjectSubsystem, UWorldSubsystem, AIModule)
public:
    ooovio::Uuid7 SubsystemId;

    UVioSmartObjectSubsystem() : SubsystemId(ooovio::Uuid7::New()) {}

    ooovio::Uuid7 RegisterSmartObject(const FTransform& WorldXf,
                                      const TArray<FTransform>& LocalSlotOffsets,
                                      const FGameplayTagContainer& Tags);

    bool UnregisterSmartObject(const ooovio::Uuid7& ObjectId);

    void FindSlots(const FVector& QueryPos,
                   double MaxRadiusCm,
                   const FGameplayTagContainer& RequiredTags,
                   bool bOnlyUnclaimed,
                   std::vector<FVioSmartObjectSlot>& OutSlots) const;

    FVioSmartObjectClaimHandle ClaimSlot(const ooovio::Uuid7& SlotId,
                                         const ooovio::Uuid7& ClaimantId);

    bool UseSlot(const FVioSmartObjectClaimHandle& Handle);
    bool ReleaseSlot(const FVioSmartObjectClaimHandle& Handle);

    const FVioSmartObjectSlot* GetSlot(const ooovio::Uuid7& SlotId) const;
    size_t GetSlotCount() const { return Slots_.size(); }

private:
    std::unordered_map<ooovio::Uuid7, FVioSmartObjectSlot> Slots_;
    std::unordered_map<ooovio::Uuid7, std::vector<ooovio::Uuid7>> ObjectSlots_;
    std::unordered_map<ooovio::Uuid7, ooovio::Uuid7> SlotActiveHandle_;
};

// ============================================================================
// 5. RVO / ORCA Local Crowd Avoidance (FVioCrowdManager) & NavLink / Regions
// ============================================================================

struct FVioCrowdAgent {
    ooovio::Uuid7 AgentId;
    FVector Position = FVector::ZeroVector;
    FVector Velocity = FVector::ZeroVector;
    FVector PreferredVelocity = FVector::ZeroVector;
    float RadiusCm = 40.f;
    float MaxSpeedCmS = 300.f;
    float NeighborDistCm = 400.f;
    float TimeHorizonS = 1.5f;

    FVioCrowdAgent() : AgentId(ooovio::Uuid7::New()) {}
};

struct FNavLinkProxy {
    ooovio::Uuid7 LinkId;
    FVector Start = FVector::ZeroVector;
    FVector End = FVector::ZeroVector;
    bool bBidirectional = true;
    float TraversalCost = 100.f;

    FNavLinkProxy() : LinkId(ooovio::Uuid7::New()) {}

    bool CanTraverseFrom(const FVector& Pos, double ToleranceCm, FVector& OutExit) const;
};

struct FNavRegion {
    ooovio::Uuid7 RegionId;
    FBox Bounds;
    float CostMultiplier = 1.0f;

    FNavRegion() : RegionId(ooovio::Uuid7::New()) {}

    bool Contains(const FVector& Point) const {
        return Bounds.IsValid != 0 &&
               Point.X >= Bounds.Min.X && Point.X <= Bounds.Max.X &&
               Point.Y >= Bounds.Min.Y && Point.Y <= Bounds.Max.Y &&
               Point.Z >= Bounds.Min.Z && Point.Z <= Bounds.Max.Z;
    }
};

class FVioCrowdManager {
public:
    ooovio::Uuid7 CrowdId;

    FVioCrowdManager() : CrowdId(ooovio::Uuid7::New()) {}

    ooovio::Uuid7 AddAgent(const FVioCrowdAgent& Agent);
    bool RemoveAgent(const ooovio::Uuid7& AgentId);
    bool SetPreferredVelocity(const ooovio::Uuid7& AgentId, const FVector& PrefVel);
    FVioCrowdAgent* GetAgent(const ooovio::Uuid7& AgentId);
    const FVioCrowdAgent* GetAgent(const ooovio::Uuid7& AgentId) const;
    size_t GetAgentCount() const { return Agents_.size(); }

    void Step(float Dt);

    ooovio::Uuid7 AddNavLink(const FNavLinkProxy& Link);
    bool RemoveNavLink(const ooovio::Uuid7& LinkId);
    void FindNavLinksNear(const FVector& Pos, double MaxRadiusCm, std::vector<FNavLinkProxy>& OutLinks) const;

    ooovio::Uuid7 AddNavRegion(const FNavRegion& Region);
    bool RemoveNavRegion(const ooovio::Uuid7& RegionId);
    float GetRegionCostMultiplier(const FVector& Pos) const;

private:
    std::vector<ooovio::Uuid7> AgentOrder_;
    std::unordered_map<ooovio::Uuid7, FVioCrowdAgent> Agents_;
    std::unordered_map<ooovio::Uuid7, FNavLinkProxy> NavLinks_;
    std::unordered_map<ooovio::Uuid7, FNavRegion> NavRegions_;
};
