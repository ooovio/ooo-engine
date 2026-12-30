#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "ooovio/vio_ai_ext.h"
#include "StateTreeTaskBase.h"

#include <memory>
#include <unordered_map>

struct FStateTreeActiveStates {
    TArray<ooovio::Uuid7> States;

    int32 Num() const { return States.Num(); }
    bool IsEmpty() const { return States.IsEmpty(); }
};

struct FStateTreeExecutionContext {
    UObject* Owner = nullptr;
    UWorld* World = nullptr;
    UVioStateTree* StateTree = nullptr;
    FVioStateTreeContext VioContext;
    mutable std::unordered_map<const void*, std::shared_ptr<void>> InstanceDataMap;

    FStateTreeExecutionContext() = default;

    explicit FStateTreeExecutionContext(UObject& InOwner, UVioStateTree* InStateTree = nullptr)
        : Owner(&InOwner),
          StateTree(InStateTree) {
        if (AActor* Actor = Cast<AActor>(&InOwner)) {
            World = Actor->GetWorld();
            VioContext.OwnerActor = Actor;
        } else if (UActorComponent* Comp = Cast<UActorComponent>(&InOwner)) {
            World = Comp->GetWorld();
            VioContext.OwnerActor = Comp->GetOwner();
        } else if (UWorld* W = Cast<UWorld>(&InOwner)) {
            World = W;
        }
        VioContext.World = World;
    }

    UObject* GetOwner() const { return Owner; }
    UWorld* GetWorld() const { return World ? World : VioContext.World; }

    template <typename T>
    typename T::FInstanceDataType& GetInstanceData(const T& Node) const {
        using DataType = typename T::FInstanceDataType;
        const void* Key = static_cast<const void*>(&Node);
        auto It = InstanceDataMap.find(Key);
        if (It == InstanceDataMap.end() || !It->second) {
            auto Created = std::make_shared<DataType>();
            InstanceDataMap[Key] = Created;
            return *Created;
        }
        return *static_cast<DataType*>(It->second.get());
    }

    template <typename T>
    typename T::FInstanceDataType* GetInstanceDataPtr(const T& Node) const {
        return &GetInstanceData(Node);
    }

    template <typename T>
    void SetInstanceData(const T& Node, std::shared_ptr<typename T::FInstanceDataType> Data) {
        InstanceDataMap[static_cast<const void*>(&Node)] = std::move(Data);
    }

    bool Start(const ooovio::Uuid7& RootStateId) {
        return StateTree ? StateTree->Start(VioContext, RootStateId) : false;
    }

    void Stop() {
        if (StateTree) {
            StateTree->Stop(VioContext);
        }
    }

    EStateTreeRunStatus Tick(float DeltaTime) {
        if (!StateTree) {
            return EStateTreeRunStatus::Stopped;
        }
        return FromVioStateTreeStatus(StateTree->Tick(VioContext, DeltaTime));
    }

    void SendEvent(const FGameplayTag& Tag) {
        if (StateTree && Tag.IsValid()) {
            StateTree->SendEvent(VioContext, Tag.GetTagId());
        }
    }
};
