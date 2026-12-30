#pragma once

#include "CoreMinimal.h"

#include <utility>

#ifndef OOOVIO_LIFETIME_PROPERTY_DEFINED
#define OOOVIO_LIFETIME_PROPERTY_DEFINED

enum ELifetimeCondition : uint8 {
    COND_None = 0,
    COND_InitialOnly = 1,
    COND_OwnerOnly = 2,
    COND_SkipOwner = 3,
    COND_SimulatedOnly = 4,
    COND_AutonomousOnly = 5,
    COND_SimulatedOrPhysics = 6,
    COND_InitialOrOwner = 7,
    COND_Custom = 8,
    COND_ReplayOrOwner = 9,
    COND_ReplayOnly = 10,
    COND_SimulatedOnlyNoReplay = 11,
    COND_SimulatedOrPhysicsNoReplay = 12,
    COND_SkipReplay = 13,
    COND_Dynamic = 14,
    COND_Never = 15,
    COND_NetGroup = 16,
    COND_Max = 17
};

enum ELifetimeRepNotifyCondition : uint8 {
    REPNOTIFY_OnChanged = 0,
    REPNOTIFY_Always = 1
};

struct FDoRepLifetimeParams {
    ELifetimeCondition Condition = COND_None;
    ELifetimeRepNotifyCondition RepNotifyCondition = REPNOTIFY_OnChanged;
    bool bIsPushBased = false;
};

class FLifetimeProperty {
public:
    ooovio::Uuid7 RegistrationId;
    uint16 RepIndex = 0;
    ELifetimeCondition Condition = COND_None;
    ELifetimeRepNotifyCondition RepNotifyCondition = REPNOTIFY_OnChanged;
    bool bIsPushBased = false;
    FName ClassName = NAME_None;
    FName PropertyName = NAME_None;

    FLifetimeProperty() : RegistrationId(ooovio::Uuid7::New()) {}

    explicit FLifetimeProperty(uint16 InRepIndex,
                               ELifetimeCondition InCondition = COND_None,
                               ELifetimeRepNotifyCondition InRepNotifyCondition = REPNOTIFY_OnChanged,
                               bool bInIsPushBased = false)
        : RegistrationId(ooovio::Uuid7::New()),
          RepIndex(InRepIndex),
          Condition(InCondition),
          RepNotifyCondition(InRepNotifyCondition),
          bIsPushBased(bInIsPushBased) {}

    bool operator==(const FLifetimeProperty& Other) const {
        return RepIndex == Other.RepIndex &&
               Condition == Other.Condition &&
               RepNotifyCondition == Other.RepNotifyCondition &&
               bIsPushBased == Other.bIsPushBased &&
               ClassName == Other.ClassName &&
               PropertyName == Other.PropertyName;
    }

    bool operator!=(const FLifetimeProperty& Other) const {
        return !(*this == Other);
    }
};

#endif // OOOVIO_LIFETIME_PROPERTY_DEFINED

namespace ooovio::net {

inline void RegisterReplicatedProperty(TArray<FLifetimeProperty>& OutLifetimeProps,
                                       const TCHAR* InClassName,
                                       const TCHAR* InPropertyName,
                                       const FDoRepLifetimeParams& Params) {
    FLifetimeProperty Prop(static_cast<uint16>(OutLifetimeProps.Num()),
                           Params.Condition,
                           Params.RepNotifyCondition,
                           Params.bIsPushBased);
    Prop.ClassName = FName(InClassName);
    Prop.PropertyName = FName(InPropertyName);
    OutLifetimeProps.Add(Prop);
}

} // namespace ooovio::net

#define DOREPLIFETIME_WITH_PARAMS_FAST(c, v, params) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const c&>().v))); \
        ::ooovio::net::RegisterReplicatedProperty(OutLifetimeProps, TEXT(#c), TEXT(#v), (params)); \
    } while (0)

#define DOREPLIFETIME_WITH_PARAMS(c, v, params) \
    DOREPLIFETIME_WITH_PARAMS_FAST(c, v, params)

#define DOREPLIFETIME(c, v) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const c&>().v))); \
        ::ooovio::net::RegisterReplicatedProperty( \
            OutLifetimeProps, TEXT(#c), TEXT(#v), \
            FDoRepLifetimeParams{ COND_None, REPNOTIFY_OnChanged, false }); \
    } while (0)

#define DOREPLIFETIME_CONDITION(c, v, cond) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const c&>().v))); \
        ::ooovio::net::RegisterReplicatedProperty( \
            OutLifetimeProps, TEXT(#c), TEXT(#v), \
            FDoRepLifetimeParams{ (cond), REPNOTIFY_OnChanged, false }); \
    } while (0)

#define DOREPLIFETIME_CONDITION_NOTIFY(c, v, cond, repnotify) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const c&>().v))); \
        ::ooovio::net::RegisterReplicatedProperty( \
            OutLifetimeProps, TEXT(#c), TEXT(#v), \
            FDoRepLifetimeParams{ (cond), (repnotify), false }); \
    } while (0)

#define DOREPLIFETIME_ACTIVE_OVERRIDE(c, v, active) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const c&>().v))); \
        static_cast<void>(active); \
    } while (0)

#define DOREPLIFETIME_ACTIVE_OVERRIDE_FAST(c, v, active) \
    DOREPLIFETIME_ACTIVE_OVERRIDE(c, v, active)

#define RESET_REPLIFETIME_CONDITION(c, v, cond) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const c&>().v))); \
        const FName _VioPropName(TEXT(#v)); \
        for (FLifetimeProperty& _VioProp : OutLifetimeProps) { \
            if (_VioProp.PropertyName == _VioPropName) { \
                _VioProp.Condition = (cond); \
            } \
        } \
    } while (0)
