#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "EnvironmentQuery/EnvQueryTypes.h"

class UEnvQueryItemType : public UObject {
    OOOVIO_DECLARE_CLASS(UEnvQueryItemType, UObject, AIModule)
public:
};

class UEnvQueryItemType_VectorBase : public UEnvQueryItemType {
    OOOVIO_DECLARE_CLASS(UEnvQueryItemType_VectorBase, UEnvQueryItemType, AIModule)
public:
};

class UEnvQueryItemType_ActorBase : public UEnvQueryItemType_VectorBase {
    OOOVIO_DECLARE_CLASS(UEnvQueryItemType_ActorBase, UEnvQueryItemType_VectorBase, AIModule)
public:
};

class UEnvQueryItemType_Actor : public UEnvQueryItemType_ActorBase {
    OOOVIO_DECLARE_CLASS(UEnvQueryItemType_Actor, UEnvQueryItemType_ActorBase, AIModule)
public:
    static void SetContextHelper(FEnvQueryContextData& ContextData, const AActor* SingleActor) {
        ContextData.ValueType = StaticClass();
        ContextData.Actors.Empty();
        ContextData.Locations.Empty();
        if (SingleActor) {
            ContextData.Actors.Add(const_cast<AActor*>(SingleActor));
            ContextData.Locations.Add(SingleActor->GetActorLocation());
        }
        ContextData.NumValues = ContextData.Actors.Num();
    }

    static void SetContextHelper(FEnvQueryContextData& ContextData, const TArray<const AActor*>& MultipleActors) {
        ContextData.ValueType = StaticClass();
        ContextData.Actors.Empty();
        ContextData.Locations.Empty();
        ContextData.Actors.Reserve(MultipleActors.Num());
        ContextData.Locations.Reserve(MultipleActors.Num());
        for (const AActor* Actor : MultipleActors) {
            if (Actor) {
                ContextData.Actors.Add(const_cast<AActor*>(Actor));
                ContextData.Locations.Add(Actor->GetActorLocation());
            }
        }
        ContextData.NumValues = ContextData.Actors.Num();
    }

    static void SetContextHelper(FEnvQueryContextData& ContextData, const TArray<AActor*>& MultipleActors) {
        ContextData.ValueType = StaticClass();
        ContextData.Actors.Empty();
        ContextData.Locations.Empty();
        ContextData.Actors.Reserve(MultipleActors.Num());
        ContextData.Locations.Reserve(MultipleActors.Num());
        for (AActor* Actor : MultipleActors) {
            if (Actor) {
                ContextData.Actors.Add(Actor);
                ContextData.Locations.Add(Actor->GetActorLocation());
            }
        }
        ContextData.NumValues = ContextData.Actors.Num();
    }

    static FVector GetItemLocation(const AActor* Actor) {
        return Actor ? Actor->GetActorLocation() : FVector::ZeroVector;
    }
};
