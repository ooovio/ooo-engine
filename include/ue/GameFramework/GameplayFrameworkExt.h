#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "Engine/GameInstance.h"
#include "Engine/SkeletalMesh.h"
#include "Sound/SoundBase.h"
#include "UI/UserWidget.h"
#include "ooovio/audio.h"
#include "ooovio/uuid7.h"

#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ooovio {
using VioAudioEngine = AudioEngine;
} // namespace ooovio

// ============================================================================
// Game State & Player State (UUIDv7-keyed)
// ============================================================================

class APlayerState : public AActor {
    OOOVIO_DECLARE_CLASS(APlayerState, AActor, Engine)
public:
    ooovio::Uuid7 PlayerId;
    float Score = 0.0f;
    float PingMs = 0.0f;
    FString DisplayName;

    struct FUniqueNetIdRepl {
        ooovio::Uuid7 Id;
        bool IsValid() const { return Id.IsValid(); }
        FString ToString() const { return FString(Id.ToString()); }
    };

    APlayerState() : PlayerId(ooovio::Uuid7::New()) {}

    ooovio::Uuid7 GetPlayerId() const { return PlayerId; }
    APawn* GetPawn() const {
        if (auto* C = Cast<AController>(Owner)) return C->GetPawn();
        return nullptr;
    }
    APlayerController* GetPlayerController() const { return Cast<APlayerController>(Owner); }
    FUniqueNetIdRepl GetUniqueId() const { return FUniqueNetIdRepl{PlayerId}; }
    float GetScore() const { return Score; }
    void SetScore(float InScore) { Score = InScore; }
    void AddScore(float DeltaScore) { Score += DeltaScore; }
    float GetPingMs() const { return PingMs; }
    void SetPingMs(float InPingMs) { PingMs = FMath::Max(0.0f, InPingMs); }
};

class AGameStateBase : public AActor {
    OOOVIO_DECLARE_CLASS(AGameStateBase, AActor, Engine)
public:
    ooovio::Uuid7 GameStateId;
    TArray<APlayerState*> PlayerArray;
    double ServerWorldTimeSeconds = 0.0;
    bool bMatchInProgress = false;

    AGameStateBase() : GameStateId(ooovio::Uuid7::New()) {
        PrimaryActorTick.bCanEverTick = true;
    }

    void AddPlayerState(APlayerState* PlayerState);
    void RemovePlayerState(APlayerState* PlayerState);
    APlayerState* FindPlayerStateById(const ooovio::Uuid7& InPlayerId) const;
    double GetServerWorldTimeSeconds() const { return ServerWorldTimeSeconds; }

    virtual void Tick(float DeltaSeconds) override;
    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};

// ============================================================================
// Shape Primitive Components (Box & Sphere with BVH Collision)
// ============================================================================

class UBoxComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(UBoxComponent, UPrimitiveComponent, Engine)
public:
    FVector BoxExtent = FVector(32.0, 32.0, 32.0);

    void InitBoxExtent(const FVector& InBoxExtent);
    void SetBoxExtent(const FVector& InBoxExtent, bool bUpdateOverlaps = true);
    FVector GetUnscaledBoxExtent() const { return BoxExtent; }
    FVector GetScaledBoxExtent() const;

    virtual void UpdateBounds() override;
    virtual void SyncCollisionBody() override;
};

class USphereComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(USphereComponent, UPrimitiveComponent, Engine)
public:
    float SphereRadius = 32.0f;

    void InitSphereRadius(float InSphereRadius);
    void SetSphereRadius(float InSphereRadius, bool bUpdateOverlaps = true);
    float GetUnscaledSphereRadius() const { return SphereRadius; }
    float GetScaledSphereRadius() const;

    virtual void UpdateBounds() override;
    virtual void SyncCollisionBody() override;
};

// ============================================================================
// 3D / Screen-Space Widget Component
// ============================================================================

class UWidgetComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UWidgetComponent, USceneComponent, Engine)
public:
    UUserWidget* Widget = nullptr;
    FVector2D DrawSize = FVector2D(500.0, 500.0);
    FVector2D Pivot = FVector2D(0.5, 0.5);
    bool bWorldSpace = true;
    bool bTwoSided = false;

    void SetWidget(UUserWidget* InWidget);
    UUserWidget* GetWidget() const { return Widget; }
    void SetDrawSize(const FVector2D& InDrawSize);
    FVector2D GetDrawSize() const { return DrawSize; }
    void SetWorldSpace(bool bInWorldSpace);
    bool IsWorldSpace() const { return bWorldSpace; }

    virtual void UpdateBounds() override;
    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};

// ============================================================================
// Hierarchical Gameplay Tags (UUIDv7-Interned)
// ============================================================================

struct FGameplayTag {
    ooovio::Uuid7 TagId;
    FString TagName;

    FGameplayTag() = default;
    explicit FGameplayTag(const TCHAR* InTagPath);
    explicit FGameplayTag(const FString& InTagPath);

    static FGameplayTag RequestTag(const FString& TagPath);
    static FGameplayTag RequestTag(const TCHAR* TagPath);
    static FGameplayTag RequestGameplayTag(FName TagName, bool ErrorIfNotFound = true) {
        (void)ErrorIfNotFound;
        return RequestTag(TagName.ToString());
    }
    static FGameplayTag FindTagById(const ooovio::Uuid7& InTagId);

    bool IsValid() const { return TagId.IsValid(); }
    ooovio::Uuid7 GetTagId() const { return TagId; }
    const FString& GetTagName() const { return TagName; }
    FString ToString() const { return TagName; }

    // Hierarchical match: "Ability.Combat.Melee".MatchesTag("Ability.Combat") == true
    bool MatchesTag(const FGameplayTag& ParentTag) const;
    bool MatchesTagExact(const FGameplayTag& OtherTag) const {
        return TagId.IsValid() && TagId == OtherTag.TagId;
    }

    FGameplayTag GetParentTag() const;

    bool operator==(const FGameplayTag& Other) const { return TagId == Other.TagId; }
    bool operator!=(const FGameplayTag& Other) const { return TagId != Other.TagId; }
    bool operator<(const FGameplayTag& Other) const { return TagId < Other.TagId; }
};

struct FGameplayTagContainer {
    void AddTag(const FGameplayTag& Tag);
    void AppendTags(const FGameplayTagContainer& Other);
    bool RemoveTag(const FGameplayTag& Tag);
    void RemoveTags(const FGameplayTagContainer& TagsToRemove) {
        for (const auto& t : TagsToRemove.Tags_) RemoveTag(t);
    }
    void Reset();
    auto begin() { return Tags_.begin(); }
    auto end() { return Tags_.end(); }
    auto begin() const { return Tags_.begin(); }
    auto end() const { return Tags_.end(); }

    // Hierarchical query: true if any contained tag matches Tag (or is a child of Tag)
    bool HasTag(const FGameplayTag& Tag) const;
    bool HasTagExact(const FGameplayTag& Tag) const;

    // True if every tag in Other is matched hierarchically by this container
    bool HasAll(const FGameplayTagContainer& Other) const;
    // True if any tag in Other is matched hierarchically by this container
    bool HasAny(const FGameplayTagContainer& Other) const;

    bool HasAllExact(const FGameplayTagContainer& Other) const;
    bool HasAnyExact(const FGameplayTagContainer& Other) const;

    int32 Num() const { return static_cast<int32>(Tags_.size()); }
    bool IsEmpty() const { return Tags_.empty(); }
    const std::vector<FGameplayTag>& GetTags() const { return Tags_; }

private:
    std::vector<FGameplayTag> Tags_;
    std::unordered_set<ooovio::Uuid7> TagIds_;
};

// ============================================================================
// VioGAS — Attribute Sets, Gameplay Effects, Abilities & AbilitySystemComponent
// ============================================================================

struct FVioAttribute {
    ooovio::Uuid7 AttributeId;
    FString DebugName;
    float BaseValue = 0.0f;
    float CurrentValue = 0.0f;
    float MinValue = -1e30f;
    float MaxValue = 1e30f;

    FVioAttribute() : AttributeId(ooovio::Uuid7::New()) {}
    explicit FVioAttribute(float InBaseValue)
        : AttributeId(ooovio::Uuid7::New()), BaseValue(InBaseValue), CurrentValue(InBaseValue) {}
    FVioAttribute(const ooovio::Uuid7& InId, float InBaseValue,
                  float InMin = -1e30f, float InMax = 1e30f, const FString& InDebugName = TEXT(""))
        : AttributeId(InId.IsValid() ? InId : ooovio::Uuid7::New()),
          DebugName(InDebugName),
          BaseValue(FMath::Clamp(InBaseValue, InMin, InMax)),
          CurrentValue(FMath::Clamp(InBaseValue, InMin, InMax)),
          MinValue(InMin),
          MaxValue(InMax) {}
};

class UVioAttributeSet : public UObject {
    OOOVIO_DECLARE_CLASS(UVioAttributeSet, UObject, Engine)
public:
    ooovio::Uuid7 RegisterAttribute(float InitialValue,
                                    float MinValue = -1e30f,
                                    float MaxValue = 1e30f,
                                    const FString& DebugName = TEXT(""));
    bool RegisterAttributeWithId(const ooovio::Uuid7& AttributeId,
                                 float InitialValue,
                                 float MinValue = -1e30f,
                                 float MaxValue = 1e30f,
                                 const FString& DebugName = TEXT(""));

    FVioAttribute* FindAttribute(const ooovio::Uuid7& AttributeId);
    const FVioAttribute* FindAttribute(const ooovio::Uuid7& AttributeId) const;

    float GetBaseValue(const ooovio::Uuid7& AttributeId) const;
    float GetCurrentValue(const ooovio::Uuid7& AttributeId) const;
    void SetBaseValue(const ooovio::Uuid7& AttributeId, float NewValue);
    void SetCurrentValue(const ooovio::Uuid7& AttributeId, float NewValue);

    std::unordered_map<ooovio::Uuid7, FVioAttribute>& GetAttributesMutable() { return Attributes_; }
    const std::unordered_map<ooovio::Uuid7, FVioAttribute>& GetAttributes() const { return Attributes_; }

private:
    std::unordered_map<ooovio::Uuid7, FVioAttribute> Attributes_;
};

enum class EVioEffectDuration : uint8 {
    Instant = 0,
    HasDuration = 1,
    Infinite = 2
};

enum class EVioModifierOp : uint8 {
    Additive = 0,
    Multiplicative = 1,
    Override = 2
};

struct FVioAttributeModifier {
    ooovio::Uuid7 AttributeId;
    EVioModifierOp Op = EVioModifierOp::Additive;
    float Magnitude = 0.0f;
};

struct FVioGameplayEffect {
    ooovio::Uuid7 EffectId;
    EVioEffectDuration DurationPolicy = EVioEffectDuration::Instant;
    float DurationSeconds = 0.0f;
    float PeriodSeconds = 0.0f;
    TArray<FVioAttributeModifier> Modifiers;
    FGameplayTagContainer GrantedTags;
    FGameplayTagContainer ApplicationRequiredTags;
    FGameplayTagContainer ApplicationBlockedTags;

    FVioGameplayEffect() : EffectId(ooovio::Uuid7::New()) {}
};

struct FVioActiveGameplayEffect {
    ooovio::Uuid7 HandleId;
    FVioGameplayEffect Spec;
    float TimeRemaining = 0.0f;
    float PeriodTimer = 0.0f;
};

class UVioAbilitySystemComponent;

class UVioGameplayAbility : public UObject {
    OOOVIO_DECLARE_CLASS(UVioGameplayAbility, UObject, Engine)
public:
    ooovio::Uuid7 AbilityId;
    FGameplayTagContainer AbilityTags;
    FGameplayTagContainer ActivationRequiredTags;
    FGameplayTagContainer ActivationBlockedTags;
    float CooldownSeconds = 0.0f;
    ooovio::Uuid7 CostAttribute;
    float CostAmount = 0.0f;
    TArray<FVioGameplayEffect> OnActivateEffects;
    std::function<void(UVioAbilitySystemComponent*, UVioGameplayAbility*)> OnActivatedCallback;
    int32 ActivationCount = 0;

    UVioGameplayAbility() : AbilityId(ooovio::Uuid7::New()) {}

    virtual bool CanActivate(const UVioAbilitySystemComponent* ASC) const;
    virtual void ActivateAbility(UVioAbilitySystemComponent* ASC);
};

class UVioAbilitySystemComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UVioAbilitySystemComponent, UActorComponent, Engine)
public:
    UVioAttributeSet* AttributeSet = nullptr;

    UVioAbilitySystemComponent();

    UVioAttributeSet* GetOrCreateAttributeSet();
    void SetAttributeSet(UVioAttributeSet* InSet) { AttributeSet = InSet; }
    UVioAttributeSet* GetAttributeSet() const { return AttributeSet; }

    std::unordered_map<std::string, ooovio::Uuid7> NamedAttributeIds;
    ooovio::Uuid7 SetNamedAttribute(FName AttrName, float Value) {
        auto* set = GetOrCreateAttributeSet();
        const std::string key = AttrName.ToString().Std();
        auto it = NamedAttributeIds.find(key);
        if (it != NamedAttributeIds.end() && set->FindAttribute(it->second)) {
            set->SetBaseValue(it->second, Value);
            set->SetCurrentValue(it->second, Value);
            return it->second;
        }
        ooovio::Uuid7 id = set->RegisterAttribute(Value);
        NamedAttributeIds[key] = id;
        return id;
    }
    bool TryGetNamedAttribute(FName AttrName, float& OutValue) const {
        auto* set = GetAttributeSet();
        if (!set) return false;
        auto it = NamedAttributeIds.find(AttrName.ToString().Std());
        if (it == NamedAttributeIds.end() || !set->FindAttribute(it->second)) return false;
        OutValue = set->GetCurrentValue(it->second);
        return true;
    }

    void AddLooseTag(const FGameplayTag& Tag);
    void RemoveLooseTag(const FGameplayTag& Tag);
    FGameplayTagContainer GetOwnedTags() const;
    bool HasMatchingTag(const FGameplayTag& Tag) const;

    ooovio::Uuid7 ApplyEffect(const FVioGameplayEffect& Effect);
    bool RemoveActiveEffect(const ooovio::Uuid7& HandleId);
    size_t GetActiveEffectCount() const { return ActiveEffects_.size(); }

    ooovio::Uuid7 GrantAbility(UVioGameplayAbility* Ability);
    bool RevokeAbility(const ooovio::Uuid7& AbilityId);
    UVioGameplayAbility* FindAbility(const ooovio::Uuid7& AbilityId) const;
    bool CanActivateAbility(const ooovio::Uuid7& AbilityId) const;
    bool TryActivateAbility(const ooovio::Uuid7& AbilityId);
    float GetAbilityCooldownRemaining(const ooovio::Uuid7& AbilityId) const;

    void Tick(float DeltaSeconds);
    void RecalculateAttributes();

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;

private:
    void ApplyModifierListToBase(const TArray<FVioAttributeModifier>& Modifiers);

    FGameplayTagContainer LooseTags_;
    std::unordered_map<ooovio::Uuid7, FVioActiveGameplayEffect> ActiveEffects_;
    std::unordered_map<ooovio::Uuid7, UVioGameplayAbility*> GrantedAbilities_;
    std::unordered_map<ooovio::Uuid7, float> AbilityCooldowns_;
};

// ============================================================================
// Procedural Rig Solver & Control Rig VM (UVioControlRig)
// ============================================================================

#include "ooovio/vio_control_rig.h"
