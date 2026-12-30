#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "Delegates/Delegate.h"
#include "ooovio/vio_ai_ext.h"

#include <utility>

class UEnvQuery;

namespace EEnvQueryRunMode {
enum Type : uint8 {
    SingleResult = 0,
    RandomBest5Pct = 1,
    RandomBest25Pct = 2,
    AllMatching = 3
};
} // namespace EEnvQueryRunMode

namespace EEnvQueryStatus {
enum Type : uint8 {
    Processing = 0,
    Success = 1,
    Failed = 2,
    Aborted = 3,
    OwnerLost = 4,
    MissingParam = 5
};
} // namespace EEnvQueryStatus

struct FEnvQueryContextData {
    UClass* ValueType = nullptr;
    int32 NumValues = 0;
    TArray<FVector> Locations;
    TArray<AActor*> Actors;
    TArray<uint8> RawData;
};

struct FEnvQueryResult {
    TArray<FVector> ItemLocations;
    TArray<AActor*> ItemActors;
    TArray<float> ItemScores;
    TWeakObjectPtr<UObject> Owner;
    int32 QueryID = INDEX_NONE;
    EEnvQueryStatus::Type Status = EEnvQueryStatus::Failed;

    bool IsSuccessful() const {
        return Status == EEnvQueryStatus::Success && (!ItemLocations.IsEmpty() || !ItemActors.IsEmpty());
    }

    bool IsFinished() const {
        return Status != EEnvQueryStatus::Processing;
    }

    void GetAllAsLocations(TArray<FVector>& ResultLocations) const {
        if (!ItemLocations.IsEmpty()) {
            ResultLocations.Reserve(ResultLocations.Num() + ItemLocations.Num());
            for (const FVector& Loc : ItemLocations) {
                ResultLocations.Add(Loc);
            }
            return;
        }
        ResultLocations.Reserve(ResultLocations.Num() + ItemActors.Num());
        for (AActor* Actor : ItemActors) {
            if (Actor) {
                ResultLocations.Add(Actor->GetActorLocation());
            }
        }
    }

    void GetAllAsActors(TArray<AActor*>& ResultActors) const {
        ResultActors.Reserve(ResultActors.Num() + ItemActors.Num());
        for (AActor* Actor : ItemActors) {
            ResultActors.Add(Actor);
        }
    }

    FVector GetItemAsLocation(int32 Index) const {
        if (ItemLocations.IsValidIndex(Index)) {
            return ItemLocations[Index];
        }
        if (ItemActors.IsValidIndex(Index) && ItemActors[Index]) {
            return ItemActors[Index]->GetActorLocation();
        }
        return FVector::ZeroVector;
    }

    AActor* GetItemAsActor(int32 Index) const {
        return ItemActors.IsValidIndex(Index) ? ItemActors[Index] : nullptr;
    }

    float GetItemScore(int32 Index) const {
        return ItemScores.IsValidIndex(Index) ? ItemScores[Index] : 0.0f;
    }
};

struct FEnvQueryInstance : public FEnvQueryResult {
    UWorld* World = nullptr;
    EEnvQueryRunMode::Type Mode = EEnvQueryRunMode::SingleResult;
    const UEnvQuery* QueryTemplate = nullptr;
    TMap<FName, float> NamedParams;
};

struct FQueryFinishedSignature : public TDelegate<void(TSharedPtr<FEnvQueryResult>)> {
    using BaseType = TDelegate<void(TSharedPtr<FEnvQueryResult>)>;

    template <typename UserClass, typename... ParamTypes, typename... ArgTypes>
    static FQueryFinishedSignature CreateUObject(
        UserClass* InUserObject,
        void (UserClass::*InFunc)(TSharedPtr<FEnvQueryResult>, ParamTypes...),
        ArgTypes&&... Args) {
        FQueryFinishedSignature D;
        D.BindLambda([InUserObject, InFunc, ... CapturedArgs = std::forward<ArgTypes>(Args)](
                         TSharedPtr<FEnvQueryResult> Result) mutable {
            if (IsValid(InUserObject)) {
                (InUserObject->*InFunc)(std::move(Result), CapturedArgs...);
            }
        });
        return D;
    }

    template <typename UserClass, typename... ParamTypes, typename... ArgTypes>
    static FQueryFinishedSignature CreateUObject(
        const UserClass* InUserObject,
        void (UserClass::*InFunc)(TSharedPtr<FEnvQueryResult>, ParamTypes...) const,
        ArgTypes&&... Args) {
        FQueryFinishedSignature D;
        D.BindLambda([InUserObject, InFunc, ... CapturedArgs = std::forward<ArgTypes>(Args)](
                         TSharedPtr<FEnvQueryResult> Result) mutable {
            if (IsValid(InUserObject)) {
                (InUserObject->*InFunc)(std::move(Result), CapturedArgs...);
            }
        });
        return D;
    }

    template <typename Functor>
    static FQueryFinishedSignature CreateLambda(Functor&& InFunctor) {
        FQueryFinishedSignature D;
        D.BindLambda(std::forward<Functor>(InFunctor));
        return D;
    }
};
