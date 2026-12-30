#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "GameplayTagContainer.h"
#include "Delegates/Delegate.h"
#include "AI/BehaviorTree.h"
#include "BrainComponent.h"
#include "BehaviorTree/Blackboard/BlackboardKey.h"

class UBTDecorator;

namespace EBTFlowAbortMode {
enum Type : uint8 {
    None = 0,
    LowerPriority = 1,
    Self = 2,
    Both = 3
};
} // namespace EBTFlowAbortMode

struct FBehaviorTreeSearchData {
    class UBehaviorTreeComponent* OwnerComp = nullptr;
    bool bPostponeSearch = false;
};

struct FBlackboardKeySelector {
    FName SelectedKeyName = NAME_None;
    UClass* SelectedKeyType = nullptr;
    FBlackboard::FKey SelectedKeyID = FBlackboard::InvalidKey;
    bool bNoneIsAllowedValue = false;

    static void _ooovio_apply_struct_props(FBlackboardKeySelector& Dst,
                                           const std::unordered_map<std::string, ::ooovio::FReflectedPropValue>& Props) {
        if (auto it = Props.find("SelectedKeyName"); it != Props.end() && !it->second.str_val.empty()) {
            Dst.SelectedKeyName = FName(it->second.str_val.c_str());
        }
        if (auto it = Props.find("bNoneIsAllowedValue"); it != Props.end()) {
            Dst.bNoneIsAllowedValue = it->second.bool_val || (it->second.int_val != 0);
        }
    }

    bool IsSet() const {
        return !SelectedKeyName.IsNone() || SelectedKeyID != FBlackboard::InvalidKey;
    }

    bool IsNone() const {
        return SelectedKeyName.IsNone();
    }

    FBlackboard::FKey GetSelectedKeyID() const {
        return SelectedKeyID;
    }

    void InvalidateResolvedKey() {
        SelectedKeyID = FBlackboard::InvalidKey;
    }

    void AddObjectFilter(UObject* Owner, FName PropertyName, UClass* AllowedClass) {
        (void)Owner;
        (void)PropertyName;
        (void)AllowedClass;
    }
    void AddBoolFilter(UObject* Owner, FName PropertyName) {
        (void)Owner;
        (void)PropertyName;
    }
    void AddFloatFilter(UObject* Owner, FName PropertyName) {
        (void)Owner;
        (void)PropertyName;
    }
    void AddIntFilter(UObject* Owner, FName PropertyName) {
        (void)Owner;
        (void)PropertyName;
    }
    void AddVectorFilter(UObject* Owner, FName PropertyName) {
        (void)Owner;
        (void)PropertyName;
    }
    void AddNameFilter(UObject* Owner, FName PropertyName) {
        (void)Owner;
        (void)PropertyName;
    }
    void AddStringFilter(UObject* Owner, FName PropertyName) {
        (void)Owner;
        (void)PropertyName;
    }
};

class UBehaviorTreeComponent : public UBrainComponent {
    OOOVIO_DECLARE_CLASS(UBehaviorTreeComponent, UBrainComponent, AIModule)
public:
    UBehaviorTree* CurrentTree = nullptr;

    void StartTree(UBehaviorTree& Asset) {
        CurrentTree = &Asset;
        StartLogic();
        if (AAIController* AIC = GetAIOwner()) {
            AIC->RunBehaviorTree(&Asset);
        }
    }

    void StopTree() {
        StopLogic(TEXT("StopTree"));
        CurrentTree = nullptr;
    }

    UBehaviorTree* GetCurrentTree() const {
        return CurrentTree;
    }

    void RequestExecution(const UBTDecorator* RequestedBy) {
        (void)RequestedBy;
    }
};

class UBTNode : public UObject {
    OOOVIO_DECLARE_CLASS(UBTNode, UObject, AIModule)
public:
    FString NodeName;
    UBTNode* ParentNode = nullptr;

    virtual uint16 GetInstanceMemorySize() const { return 0; }
    virtual void InitializeFromAsset(UBehaviorTree& Asset) { (void)Asset; }
    virtual FString GetStaticDescription() const { return NodeName; }

    FString GetNodeName() const {
        return NodeName.IsEmpty() ? GetName() : NodeName;
    }

    virtual UWorld* GetWorld() const {
        for (const UObject* Cur = GetOuter(); Cur != nullptr; Cur = Cur->GetOuter()) {
            if (const UWorld* W = Cast<UWorld>(Cur)) {
                return const_cast<UWorld*>(W);
            }
            if (const AActor* A = Cast<AActor>(Cur)) {
                return A->GetWorld();
            }
            if (const UActorComponent* C = Cast<UActorComponent>(Cur)) {
                return C->GetWorld();
            }
        }
        return nullptr;
    }
};

class UBTAuxiliaryNode : public UBTNode {
    OOOVIO_DECLARE_CLASS(UBTAuxiliaryNode, UBTNode, AIModule)
public:
    uint8 bNotifyBecomeRelevant : 1;
    uint8 bNotifyCeaseRelevant : 1;
    uint8 bNotifyTick : 1;

    UBTAuxiliaryNode()
        : bNotifyBecomeRelevant(0),
          bNotifyCeaseRelevant(0),
          bNotifyTick(0) {}

    virtual void OnBecomeRelevant(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory) {
        (void)OwnerComp;
        (void)NodeMemory;
    }

    virtual void OnCeaseRelevant(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory) {
        (void)OwnerComp;
        (void)NodeMemory;
    }

    virtual void TickNode(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory, float DeltaSeconds) {
        (void)OwnerComp;
        (void)NodeMemory;
        (void)DeltaSeconds;
    }
};
