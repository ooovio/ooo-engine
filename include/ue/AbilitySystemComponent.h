#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "GameplayEffect.h"
#include "ooovio/vio_anim_ext.h"

#include <cmath>
#include <functional>
#include <unordered_map>
#include <vector>

class UAbilitySystemComponent;
class UGameplayAbility;
class UAttributeSet;
class UAbilityTask;

// ============================================================================
// GAS Handles, Actor Info, Activation Info & Cue Parameters
// ============================================================================

struct FGameplayAbilitySpecHandle {
    ooovio::Uuid7 HandleId = ooovio::Uuid7::Nil();

    FGameplayAbilitySpecHandle() = default;
    explicit FGameplayAbilitySpecHandle(const ooovio::Uuid7& InId) : HandleId(InId) {}

    bool IsValid() const { return HandleId.IsValid(); }
    bool operator==(const FGameplayAbilitySpecHandle& Other) const { return HandleId == Other.HandleId; }
    bool operator!=(const FGameplayAbilitySpecHandle& Other) const { return HandleId != Other.HandleId; }
};

struct FGameplayAbilityActorInfo {
    AActor* OwnerActor = nullptr;
    AActor* AvatarActor = nullptr;
    UAbilitySystemComponent* AbilitySystemComponent = nullptr;
    USkeletalMeshComponent* SkeletalMeshComponent = nullptr;
};

struct FGameplayAbilityActivationInfo {
    ooovio::Uuid7 ActivationId = ooovio::Uuid7::New();
    bool bCanBeEndedByOtherInstance = true;
};

struct FPredictionKey {
    ooovio::Uuid7 KeyId = ooovio::Uuid7::Nil();
    bool bConfirmed = false;
    bool bRejected = false;

    static FPredictionKey CreateNew() {
        FPredictionKey k;
        k.KeyId = ooovio::Uuid7::New();
        return k;
    }
    bool IsValid() const { return KeyId.IsValid(); }
};

struct FGameplayEffectModCallbackData {
    const UGameplayEffect* Effect = nullptr;
    FGameplayEffectSpec EffectSpec;
    FName EvaluatedAttributeName = NAME_None;
    EGameplayModOp ModifierOp = EGameplayModOp::Additive;
    float EvaluatedMagnitude = 0.0f;
    float OldValue = 0.0f;
    float NewValue = 0.0f;
    UAbilitySystemComponent* Target = nullptr;
};

enum class EGameplayCueEvent : uint8 {
    OnActive = 0,
    WhileActive = 1,
    Executed = 2,
    Removed = 3
};

struct FGameplayCueParameters {
    float RawMagnitude = 0.0f;
    float NormalizedMagnitude = 0.0f;
    FVector Location = FVector::ZeroVector;
    FVector Normal = FVector::UpVector;
    AActor* Instigator = nullptr;
    AActor* EffectCauser = nullptr;
    FGameplayTag OriginalTag;
    FGameplayTagContainer AggregatedSourceTags;
    FGameplayTagContainer AggregatedTargetTags;
};

// ============================================================================
// UAttributeSet (PreAttributeChange + PostGameplayEffectExecute hooks)
// ============================================================================

class UAttributeSet : public UObject {
    OOOVIO_DECLARE_CLASS(UAttributeSet, UObject, GameplayAbilities)
public:
    ooovio::Uuid7 AttributeSetId;
    UAbilitySystemComponent* OwningAbilitySystemComponent = nullptr;

    UAttributeSet() : AttributeSetId(ooovio::Uuid7::New()) {}

    virtual void PreAttributeChange(const FName& AttributeName, float& NewValue);
    virtual void PostGameplayEffectExecute(const FGameplayEffectModCallbackData& Data);

    UAbilitySystemComponent* GetOwningAbilitySystemComponent() const { return OwningAbilitySystemComponent; }
};

// ============================================================================
// UGameplayCueManager (UUIDv7-keyed hierarchical cue dispatch)
// ============================================================================

class UGameplayCueManager : public UObject {
    OOOVIO_DECLARE_CLASS(UGameplayCueManager, UObject, GameplayAbilities)
public:
    using CueHandlerFn = std::function<void(AActor*, const FGameplayTag&, EGameplayCueEvent, const FGameplayCueParameters&)>;

    ooovio::Uuid7 ManagerId;

    UGameplayCueManager() : ManagerId(ooovio::Uuid7::New()) {}

    static UGameplayCueManager& Get();

    ooovio::Uuid7 RegisterCueHandler(const FGameplayTag& CueTag, CueHandlerFn Handler);
    bool UnregisterCueHandler(const ooovio::Uuid7& HandlerId);
    size_t GetHandlerCount() const { return Handlers_.size(); }

    int32 HandleGameplayCue(AActor* TargetActor,
                            const FGameplayTag& CueTag,
                            EGameplayCueEvent EventType,
                            const FGameplayCueParameters& Parameters = FGameplayCueParameters());

    void ClearHandlers();

private:
    struct CueHandlerEntry {
        ooovio::Uuid7 HandlerId;
        FGameplayTag CueTag;
        CueHandlerFn Callback;
    };

    std::unordered_map<ooovio::Uuid7, CueHandlerEntry> Handlers_;
};

// ============================================================================
// UGameplayAbility (Full lifecycle: CanActivate, Commit, Activate, End, Cancel)
// ============================================================================

class UGameplayAbility : public UObject {
    OOOVIO_DECLARE_CLASS(UGameplayAbility, UObject, GameplayAbilities)
public:
    ooovio::Uuid7 AbilityId;
    FGameplayTagContainer AbilityTags;
    FGameplayTagContainer ActivationOwnedTags;
    FGameplayTagContainer ActivationRequiredTags;
    FGameplayTagContainer ActivationBlockedTags;
    FGameplayTagContainer CancelAbilitiesWithTag;

    UGameplayEffect* CostGameplayEffect = nullptr;
    UGameplayEffect* CooldownGameplayEffect = nullptr;

    bool bIsActive = false;
    int32 ActivationCount = 0;
    int32 EndCount = 0;
    int32 CancelCount = 0;

    FGameplayAbilitySpecHandle CurrentSpecHandle;
    FGameplayAbilityActorInfo CurrentActorInfo;
    FGameplayAbilityActivationInfo CurrentActivationInfo;

    std::function<void(UGameplayAbility*, const FGameplayAbilitySpecHandle, const FGameplayAbilityActorInfo*)> OnActivatedCallback;
    std::function<void(UGameplayAbility*, bool)> OnEndedCallback;

    UGameplayAbility() : AbilityId(ooovio::Uuid7::New()) {}

    bool IsActive() const { return bIsActive; }
    UAbilitySystemComponent* GetAbilitySystemComponentFromActorInfo() const {
        return CurrentActorInfo.AbilitySystemComponent;
    }

    virtual bool CheckCost(const FGameplayAbilitySpecHandle Handle,
                           const FGameplayAbilityActorInfo* ActorInfo) const;
    virtual bool CheckCooldown(const FGameplayAbilitySpecHandle Handle,
                               const FGameplayAbilityActorInfo* ActorInfo) const;
    virtual bool CanActivateAbility(const FGameplayAbilitySpecHandle Handle,
                                    const FGameplayAbilityActorInfo* ActorInfo) const;
    virtual bool CommitAbility(const FGameplayAbilitySpecHandle Handle,
                               const FGameplayAbilityActorInfo* ActorInfo,
                               const FGameplayAbilityActivationInfo ActivationInfo);
    virtual void ActivateAbility(const FGameplayAbilitySpecHandle Handle,
                                 const FGameplayAbilityActorInfo* ActorInfo,
                                 const FGameplayAbilityActivationInfo ActivationInfo);
    virtual void EndAbility(const FGameplayAbilitySpecHandle Handle,
                            const FGameplayAbilityActorInfo* ActorInfo,
                            const FGameplayAbilityActivationInfo ActivationInfo,
                            bool bReplicateEndAbility = true,
                            bool bWasCancelled = false);
    virtual void CancelAbility(const FGameplayAbilitySpecHandle Handle,
                               const FGameplayAbilityActorInfo* ActorInfo,
                               const FGameplayAbilityActivationInfo ActivationInfo,
                               bool bReplicateCancelAbility = true);

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};

struct FGameplayAbilitySpec {
    FGameplayAbilitySpecHandle Handle;
    UGameplayAbility* Ability = nullptr;
    int32 Level = 1;
    bool bActive = false;
    FGameplayAbilityActivationInfo ActivationInfo;
};

// ============================================================================
// Ability Tasks (UAbilityTask_WaitDelay & UAbilityTask_PlayMontageAndWait)
// ============================================================================

class UAbilityTask : public UObject {
    OOOVIO_DECLARE_CLASS(UAbilityTask, UObject, GameplayAbilities)
public:
    ooovio::Uuid7 TaskId;
    UGameplayAbility* Ability = nullptr;
    UAbilitySystemComponent* AbilitySystemComponent = nullptr;
    FName InstanceName = NAME_None;
    bool bIsActive = false;
    bool bIsFinished = false;

    UAbilityTask() : TaskId(ooovio::Uuid7::New()) {}

    virtual void ReadyForActivation();
    virtual void Activate();
    virtual void TickTask(float DeltaTime) { (void)DeltaTime; }
    virtual void EndTask();
    virtual void OnAbilityEnded(bool bWasCancelled);

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};

class UAbilityTask_WaitDelay : public UAbilityTask {
    OOOVIO_DECLARE_CLASS(UAbilityTask_WaitDelay, UAbilityTask, GameplayAbilities)
public:
    float TargetDelay = 0.0f;
    float ElapsedTime = 0.0f;
    std::function<void()> OnFinish;

    static UAbilityTask_WaitDelay* WaitDelay(UGameplayAbility* OwningAbility, float Time);

    virtual void Activate() override;
    virtual void TickTask(float DeltaTime) override;
};

class UAbilityTask_PlayMontageAndWait : public UAbilityTask {
    OOOVIO_DECLARE_CLASS(UAbilityTask_PlayMontageAndWait, UAbilityTask, GameplayAbilities)
public:
    UAnimMontage* MontageToPlay = nullptr;
    float PlayRate = 1.0f;
    ooovio::Uuid7 StartSectionId = ooovio::Uuid7::Nil();
    FMontagePlayState PlayState;
    bool bBlendOutTriggered = false;

    std::function<void()> OnCompleted;
    std::function<void()> OnBlendOut;
    std::function<void()> OnInterrupted;
    std::function<void()> OnCancelled;

    static UAbilityTask_PlayMontageAndWait* CreatePlayMontageAndWaitProxy(
        UGameplayAbility* OwningAbility,
        FName TaskInstanceName,
        UAnimMontage* MontageToPlay,
        float Rate = 1.0f,
        const ooovio::Uuid7& StartSectionId = ooovio::Uuid7::Nil());

    virtual void Activate() override;
    virtual void TickTask(float DeltaTime) override;
    virtual void OnAbilityEnded(bool bWasCancelled) override;
    void Interrupt();

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};

// ============================================================================
// UAbilitySystemComponent
// ============================================================================

class UAbilitySystemComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UAbilitySystemComponent, UActorComponent, GameplayAbilities)
public:
    std::unordered_map<std::string, float> Attributes;
    FGameplayTagContainer OwnedTags;
    TArray<FGameplayEffectSpec> ActiveEffects;
    TArray<UAttributeSet*> SpawnedAttributes;
    std::unordered_map<ooovio::Uuid7, FGameplayAbilitySpec> ActivatableAbilities;
    std::unordered_map<ooovio::Uuid7, UAbilityTask*> ActiveTasks;
    FGameplayAbilityActorInfo AbilityActorInfo;

    void InitAbilityActorInfo(AActor* InOwnerActor, AActor* InAvatarActor);
    void AddAttributeSetSubobject(UAttributeSet* AttributeSet);

    void SetNumericAttributeBase(FName AttributeName, float NewValue);
    float GetNumericAttribute(FName AttributeName) const;

    void AddLooseGameplayTag(const FGameplayTag& Tag);
    void RemoveLooseGameplayTag(const FGameplayTag& Tag);
    FGameplayTagContainer GetOwnedGameplayTags() const;
    bool HasMatchingGameplayTag(const FGameplayTag& Tag) const;

    ooovio::Uuid7 ApplyGameplayEffectToSelf(const UGameplayEffect* Effect, float Level = 1.0f);
    bool RemoveActiveGameplayEffect(const ooovio::Uuid7& SpecId);
    void TickEffects(float DeltaSeconds);

    FGameplayAbilitySpecHandle GiveAbility(UGameplayAbility* Ability, int32 Level = 1);
    bool ClearAbility(const FGameplayAbilitySpecHandle& Handle);
    FGameplayAbilitySpec* FindAbilitySpecFromHandle(const FGameplayAbilitySpecHandle& Handle);
    const FGameplayAbilitySpec* FindAbilitySpecFromHandle(const FGameplayAbilitySpecHandle& Handle) const;
    bool TryActivateAbility(const FGameplayAbilitySpecHandle& Handle);
    FPredictionKey TryActivateAbilitySpeculative(const FGameplayAbilitySpecHandle& Handle);
    bool ConfirmPredictionKey(const ooovio::Uuid7& KeyId);
    bool RejectPredictionKey(const ooovio::Uuid7& KeyId);
    size_t GetPendingPredictionCount() const { return PendingPredictions_.size(); }
    bool CancelAbilityHandle(const FGameplayAbilitySpecHandle& Handle);
    void CancelAbilities(const FGameplayTagContainer* WithTags);

    void RegisterActiveTask(UAbilityTask* Task);
    void UnregisterActiveTask(const ooovio::Uuid7& TaskId);
    void EndTasksForAbility(const ooovio::Uuid7& AbilityId, bool bWasCancelled);
    void TickTasks(float DeltaSeconds);

    int32 ExecuteGameplayCue(const FGameplayTag& CueTag,
                             const FGameplayCueParameters& Parameters = FGameplayCueParameters());

    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;
    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;

private:
    struct FSpeculativeSnapshot {
        FPredictionKey Key;
        FGameplayAbilitySpecHandle AbilityHandle;
        std::unordered_map<std::string, float> SavedAttributes;
        std::vector<ooovio::Uuid7> AddedEffectIds;
        FGameplayTagContainer SavedOwnedTags;
    };

    FGameplayTagContainer LooseTags_;
    std::unordered_map<ooovio::Uuid7, FSpeculativeSnapshot> PendingPredictions_;
};
