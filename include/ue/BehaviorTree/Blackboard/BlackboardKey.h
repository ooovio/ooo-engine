#pragma once

#include "CoreMinimal.h"
#include "Delegates/Delegate.h"

#include <utility>

class UBlackboardComponent;

namespace FBlackboard {
using FKey = uint16;
inline constexpr FKey InvalidKey = static_cast<FKey>(-1);
} // namespace FBlackboard

enum class EBlackboardNotificationResult : uint8 {
    ContinueObserving = 0,
    RemoveObserver = 1
};

struct FOnBlackboardChangeNotification
    : public TDelegate<EBlackboardNotificationResult(const UBlackboardComponent&, FBlackboard::FKey)> {
    using BaseType = TDelegate<EBlackboardNotificationResult(const UBlackboardComponent&, FBlackboard::FKey)>;

    template <typename UserClass, typename... ParamTypes, typename... ArgTypes>
    static FOnBlackboardChangeNotification CreateUObject(
        UserClass* InUserObject,
        EBlackboardNotificationResult (UserClass::*InFunc)(const UBlackboardComponent&, FBlackboard::FKey, ParamTypes...),
        ArgTypes&&... Args) {
        FOnBlackboardChangeNotification D;
        D.BindLambda([InUserObject, InFunc, ... CapturedArgs = std::forward<ArgTypes>(Args)](
                         const UBlackboardComponent& Comp, FBlackboard::FKey KeyID) mutable -> EBlackboardNotificationResult {
            if (!IsValid(InUserObject)) {
                return EBlackboardNotificationResult::RemoveObserver;
            }
            return (InUserObject->*InFunc)(Comp, KeyID, CapturedArgs...);
        });
        return D;
    }

    template <typename UserClass, typename... ParamTypes, typename... ArgTypes>
    static FOnBlackboardChangeNotification CreateUObject(
        const UserClass* InUserObject,
        EBlackboardNotificationResult (UserClass::*InFunc)(const UBlackboardComponent&, FBlackboard::FKey, ParamTypes...) const,
        ArgTypes&&... Args) {
        FOnBlackboardChangeNotification D;
        D.BindLambda([InUserObject, InFunc, ... CapturedArgs = std::forward<ArgTypes>(Args)](
                         const UBlackboardComponent& Comp, FBlackboard::FKey KeyID) mutable -> EBlackboardNotificationResult {
            if (!IsValid(InUserObject)) {
                return EBlackboardNotificationResult::RemoveObserver;
            }
            return (InUserObject->*InFunc)(Comp, KeyID, CapturedArgs...);
        });
        return D;
    }

    template <typename Functor>
    static FOnBlackboardChangeNotification CreateLambda(Functor&& InFunctor) {
        FOnBlackboardChangeNotification D;
        D.BindLambda(std::forward<Functor>(InFunctor));
        return D;
    }
};
