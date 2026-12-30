#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameplayFrameworkExt.h"

enum class EGameplayEffectDurationType : uint8 {
    Instant = 0,
    Infinite = 1,
    HasDuration = 2
};

enum class EGameplayModOp : uint8 {
    Additive = 0,
    Multiplicative = 1,
    Division = 2,
    Override = 3
};

struct FGameplayModifierInfo {
    FName AttributeName;
    EGameplayModOp ModifierOp = EGameplayModOp::Additive;
    float Magnitude = 0.0f;
};

class UGameplayEffect : public UObject {
    OOOVIO_DECLARE_CLASS(UGameplayEffect, UObject, GameplayAbilities)
public:
    EGameplayEffectDurationType DurationPolicy = EGameplayEffectDurationType::Instant;
    float DurationMagnitude = 0.0f;
    float Period = 0.0f;
    TArray<FGameplayModifierInfo> Modifiers;
    FGameplayTagContainer GrantedTags;
};

struct FGameplayEffectSpec {
    ooovio::Uuid7 SpecId = ooovio::Uuid7::New();
    const UGameplayEffect* Def = nullptr;
    float Level = 1.0f;
    float Duration = 0.0f;
    float RemainingTime = 0.0f;
    FGameplayTagContainer DynamicGrantedTags;
};
