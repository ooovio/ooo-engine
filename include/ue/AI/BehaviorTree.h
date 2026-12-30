#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "GameFramework/Pawn.h"
#include "AI/NavigationSystem.h"
#include "BehaviorTree/Blackboard/BlackboardKey.h"
#include "GenericTeamAgentInterface.h"
#include "ooovio/uuid7.h"

#include <functional>
#include <memory>
#include <unordered_map>
#include <variant>

class AAIController;
class UBlackboardComponent;
class UBehaviorTree;
namespace ooovio { struct FVioBlueprintAsset; }

// ============================================================================
// UBlackboardComponent — Keyed AI memory (UUIDv7-backed component & keys)
// ============================================================================
class UBlackboardComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UBlackboardComponent, UActorComponent, AIModule)
public:
    using FBlackboardValue = std::variant<bool, int32, float, FString, FVector, UObject*>;

    ooovio::Uuid7 BlackboardId;

    UBlackboardComponent() : BlackboardId(ooovio::Uuid7::New()) {}

    void SetValueAsBool(FName Key, bool Value) { Values_[Key] = Value; NotifyObservers(Key); }
    void SetValueAsInt(FName Key, int32 Value) { Values_[Key] = Value; NotifyObservers(Key); }
    void SetValueAsFloat(FName Key, float Value) { Values_[Key] = Value; NotifyObservers(Key); }
    void SetValueAsString(FName Key, const FString& Value) { Values_[Key] = Value; NotifyObservers(Key); }
    void SetValueAsVector(FName Key, const FVector& Value) { Values_[Key] = Value; NotifyObservers(Key); }
    void SetValueAsObject(FName Key, UObject* Value) { Values_[Key] = Value; NotifyObservers(Key); }

    bool GetValueAsBool(FName Key, bool DefaultValue = false) const;
    int32 GetValueAsInt(FName Key, int32 DefaultValue = 0) const;
    float GetValueAsFloat(FName Key, float DefaultValue = 0.0f) const;
    FString GetValueAsString(FName Key, const FString& DefaultValue = FString()) const;
    FVector GetValueAsVector(FName Key, const FVector& DefaultValue = FVector::ZeroVector) const;
    UObject* GetValueAsObject(FName Key) const;

    FBlackboard::FKey GetKeyID(const FName& KeyName) const {
        auto it = KeyIds_.find(KeyName);
        if (it != KeyIds_.end()) return it->second;
        FBlackboard::FKey id = static_cast<FBlackboard::FKey>(KeyNames_.size());
        KeyIds_[KeyName] = id;
        KeyNames_.push_back(KeyName);
        return id;
    }
    FName GetKeyName(FBlackboard::FKey KeyID) const {
        return (KeyID < KeyNames_.size()) ? KeyNames_[KeyID] : NAME_None;
    }
    FDelegateHandle RegisterObserver(FBlackboard::FKey KeyID, UObject* NotifyOwner,
                                     FOnBlackboardChangeNotification ObserverDelegate) {
        FDelegateHandle H = FDelegateHandle::GenerateNew();
        Observers_.push_back({KeyID, NotifyOwner, H, std::move(ObserverDelegate)});
        return H;
    }
    void UnregisterObserver(FBlackboard::FKey KeyID, FDelegateHandle ObserverHandle) {
        for (size_t i = 0; i < Observers_.size(); ) {
            if (Observers_[i].KeyID == KeyID && Observers_[i].Handle == ObserverHandle) {
                Observers_.erase(Observers_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }
    void UnregisterObserversFrom(UObject* NotifyOwner) {
        for (size_t i = 0; i < Observers_.size(); ) {
            if (Observers_[i].Owner == NotifyOwner) {
                Observers_.erase(Observers_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    bool HasKey(FName Key) const { return Values_.find(Key) != Values_.end(); }
    void ClearValue(FName Key) { Values_.erase(Key); NotifyObservers(Key); }
    void ClearAll() { Values_.clear(); }
    int32 NumKeys() const { return static_cast<int32>(Values_.size()); }

private:
    struct FObserverEntry {
        FBlackboard::FKey KeyID = FBlackboard::InvalidKey;
        UObject* Owner = nullptr;
        FDelegateHandle Handle;
        FOnBlackboardChangeNotification Callback;
    };
    void NotifyObservers(FName Key) {
        FBlackboard::FKey Kid = GetKeyID(Key);
        for (size_t i = 0; i < Observers_.size(); ) {
            if (Observers_[i].KeyID == Kid && Observers_[i].Callback.IsBound()) {
                auto res = Observers_[i].Callback.Execute(*this, Kid);
                if (res == EBlackboardNotificationResult::RemoveObserver) {
                    Observers_.erase(Observers_.begin() + static_cast<ptrdiff_t>(i));
                    continue;
                }
            }
            ++i;
        }
    }
    std::unordered_map<FName, FBlackboardValue> Values_;
    mutable std::unordered_map<FName, FBlackboard::FKey> KeyIds_;
    mutable std::vector<FName> KeyNames_;
    std::vector<FObserverEntry> Observers_;
};

// ============================================================================
// Behavior Tree Nodes (UUIDv7-identified)
// ============================================================================
struct EBTNodeResult {
    enum Type : uint8 {
        Succeeded  = 0,
        Failed     = 1,
        InProgress = 2,
        Aborted    = 3
    };
    Type Value = Succeeded;
    constexpr EBTNodeResult() = default;
    constexpr EBTNodeResult(Type V) : Value(V) {}
    constexpr operator Type() const { return Value; }
    constexpr bool operator==(const EBTNodeResult& O) const { return Value == O.Value; }
    constexpr bool operator!=(const EBTNodeResult& O) const { return Value != O.Value; }
    constexpr bool operator==(Type O) const { return Value == O; }
    constexpr bool operator!=(Type O) const { return Value != O; }
};

struct FBTExecutionContext {
    AAIController* OwnerController = nullptr;
    UBlackboardComponent* Blackboard = nullptr;
    UWorld* World = nullptr;
    float DeltaSeconds = 0.0f;
};

class BTNode {
public:
    ooovio::Uuid7 NodeId;
    FString NodeName;

    explicit BTNode(const FString& InName = FString(TEXT("BTNode")))
        : NodeId(ooovio::Uuid7::New()), NodeName(InName) {}
    virtual ~BTNode() = default;

    ooovio::Uuid7 GetNodeId() const { return NodeId; }
    virtual EBTNodeResult Execute(FBTExecutionContext& Context) = 0;
    virtual void Reset() {}
};

class BTSelector : public BTNode {
public:
    TArray<std::shared_ptr<BTNode>> Children;
    int32 ActiveChildIndex = 0;

    explicit BTSelector(const FString& InName = FString(TEXT("Selector"))) : BTNode(InName) {}

    void AddChild(std::shared_ptr<BTNode> Child) {
        if (Child) Children.Add(std::move(Child));
    }

    virtual EBTNodeResult Execute(FBTExecutionContext& Context) override;
    virtual void Reset() override;
};

class BTSequence : public BTNode {
public:
    TArray<std::shared_ptr<BTNode>> Children;
    int32 ActiveChildIndex = 0;

    explicit BTSequence(const FString& InName = FString(TEXT("Sequence"))) : BTNode(InName) {}

    void AddChild(std::shared_ptr<BTNode> Child) {
        if (Child) Children.Add(std::move(Child));
    }

    virtual EBTNodeResult Execute(FBTExecutionContext& Context) override;
    virtual void Reset() override;
};

class BTDecorator : public BTNode {
public:
    std::shared_ptr<BTNode> Child;
    std::function<bool(const FBTExecutionContext&)> Condition;
    bool bInvertCondition = false;

    BTDecorator() : BTNode(FString(TEXT("Decorator"))) {}
    BTDecorator(const FString& InName,
                std::function<bool(const FBTExecutionContext&)> InCondition,
                std::shared_ptr<BTNode> InChild,
                bool bInvert = false)
        : BTNode(InName), Child(std::move(InChild)), Condition(std::move(InCondition)), bInvertCondition(bInvert) {}

    static std::shared_ptr<BTDecorator> MakeBlackboardBoolCheck(FName Key, bool bExpectedValue, std::shared_ptr<BTNode> InChild);

    virtual EBTNodeResult Execute(FBTExecutionContext& Context) override;
    virtual void Reset() override;
};

class BTTask : public BTNode {
public:
    std::function<EBTNodeResult(FBTExecutionContext&)> TaskFn;

    BTTask() : BTNode(FString(TEXT("Task"))) {}
    BTTask(const FString& InName, std::function<EBTNodeResult(FBTExecutionContext&)> InTaskFn)
        : BTNode(InName), TaskFn(std::move(InTaskFn)) {}

    virtual EBTNodeResult Execute(FBTExecutionContext& Context) override;
};

// Blueprint-driven Behavior Tree Task executing ReceiveExecuteAI / ReceiveTickAI on VioScriptVM
class UBTTask_BlueprintBase : public BTNode {
public:
    std::shared_ptr<ooovio::FVioBlueprintAsset> BlueprintAsset;
    std::string ExecuteFuncName = "ReceiveExecuteAI";
    std::string TickFuncName = "ReceiveTickAI";
    bool bExecuting = false;
    bool bFinished = false;
    bool bLastSuccess = false;
    int32 TickExecCount = 0;

    explicit UBTTask_BlueprintBase(const FString& InName = FString(TEXT("BTTask_BlueprintBase")))
        : BTNode(InName) {}

    void FinishExecute(bool bSuccess);
    virtual EBTNodeResult Execute(FBTExecutionContext& Context) override;
    virtual void Reset() override;

    static UBTTask_BlueprintBase* GetActiveTask();
};

// Blueprint-driven Behavior Tree Service ticking ReceiveTickAI on an interval while child executes
class UBTService_BlueprintBase : public BTNode {
public:
    std::shared_ptr<ooovio::FVioBlueprintAsset> BlueprintAsset;
    std::shared_ptr<BTNode> Child;
    std::string TickFuncName = "ReceiveTickAI";
    float IntervalSeconds = 0.25f;
    float ElapsedSinceTick = 0.0f;
    bool bTickOnFirstExecute = true;
    int32 ServiceTickCount = 0;

    explicit UBTService_BlueprintBase(const FString& InName = FString(TEXT("BTService_BlueprintBase")),
                                      std::shared_ptr<BTNode> InChild = nullptr,
                                      float InIntervalSeconds = 0.25f)
        : BTNode(InName), Child(std::move(InChild)), IntervalSeconds(InIntervalSeconds) {}

    virtual EBTNodeResult Execute(FBTExecutionContext& Context) override;
    virtual void Reset() override;
};

// ============================================================================
// UBehaviorTree
// ============================================================================
class UBehaviorTree : public UObject {
    OOOVIO_DECLARE_CLASS(UBehaviorTree, UObject, AIModule)
public:
    ooovio::Uuid7 TreeId;
    std::shared_ptr<BTNode> RootNode;

    UBehaviorTree() : TreeId(ooovio::Uuid7::New()) {}

    void SetRootNode(std::shared_ptr<BTNode> InRoot) { RootNode = std::move(InRoot); }
    std::shared_ptr<BTNode> GetRootNode() const { return RootNode; }

    EBTNodeResult TickTree(FBTExecutionContext& Context);
    EBTNodeResult TickTree(AAIController* Controller, UBlackboardComponent* Blackboard, float DeltaSeconds);
    void ResetTree();
};

// ============================================================================
// AAIController — Inherits AController (GameFramework/Pawn.h)
// ============================================================================
class UBrainComponent;

class AAIController : public AController, public IGenericTeamAgentInterface {
    OOOVIO_DECLARE_CLASS(AAIController, AController, AIModule)
public:
    UBlackboardComponent* Blackboard = nullptr;
    UBehaviorTree* ActiveBehaviorTree = nullptr;
    UBrainComponent* BrainComponent = nullptr;
    FGenericTeamId TeamId = FGenericTeamId::NoTeam;

    TArray<FVector> CurrentPath;
    int32 CurrentPathIndex = 0;
    bool bIsMoving = false;
    float AcceptanceRadius = 25.0f;
    float MoveSpeed = 300.0f;
    EBTNodeResult LastTreeResult = EBTNodeResult::Succeeded;

    AAIController();
    explicit AAIController(const FObjectInitializer&) : AAIController() {}

    virtual void SetGenericTeamId(const FGenericTeamId& NewTeamID) override { TeamId = NewTeamID; }
    virtual FGenericTeamId GetGenericTeamId() const override { return TeamId; }
    UBrainComponent* GetBrainComponent() const { return BrainComponent; }

    bool MoveToLocation(const FVector& Dest, float InAcceptanceRadius = 25.0f);
    void StopMovement();
    bool IsMoving() const { return bIsMoving; }
    const TArray<FVector>& GetCurrentPath() const { return CurrentPath; }

    bool RunBehaviorTree(UBehaviorTree* BTAsset);
    void StopBehaviorTree();
    UBlackboardComponent* GetBlackboardComponent() const { return Blackboard; }

    virtual void Tick(float DeltaSeconds) override;
};
