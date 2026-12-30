#pragma once

#include "CoreMinimal.h"
#include "ooovio/vio_ai_ext.h"

struct UStruct;
struct FStateTreeExecutionContext;
struct FStateTreeLinker;
struct FStateTreeActiveStates;

enum class EStateTreeRunStatus : uint8 {
    Running = 0,
    Stopped = 1,
    Succeeded = 2,
    Failed = 3,
    Unset = 4
};

inline EVioStateTreeStatus ToVioStateTreeStatus(EStateTreeRunStatus Status) {
    switch (Status) {
        case EStateTreeRunStatus::Succeeded: return EVioStateTreeStatus::Succeeded;
        case EStateTreeRunStatus::Failed:
        case EStateTreeRunStatus::Stopped:
            return EVioStateTreeStatus::Failed;
        case EStateTreeRunStatus::Running:
        case EStateTreeRunStatus::Unset:
        default:
            return EVioStateTreeStatus::Running;
    }
}

inline EStateTreeRunStatus FromVioStateTreeStatus(EVioStateTreeStatus Status) {
    switch (Status) {
        case EVioStateTreeStatus::Succeeded: return EStateTreeRunStatus::Succeeded;
        case EVioStateTreeStatus::Failed:    return EStateTreeRunStatus::Failed;
        case EVioStateTreeStatus::Running:
        default:
            return EStateTreeRunStatus::Running;
    }
}

enum class EStateTreeStateChangeType : uint8 {
    None = 0,
    Changed = 1,
    Sustained = 2
};

enum class EStateTreeTransitionType : uint8 {
    None = 0,
    Succeeded = 1,
    Failed = 2,
    GotoState = 3,
    NextState = 4,
    NextSelectableState = 5
};

struct FStateTreeTransitionResult {
    EStateTreeStateChangeType ChangeType = EStateTreeStateChangeType::None;
    EStateTreeRunStatus CurrentRunStatus = EStateTreeRunStatus::Unset;
    ooovio::Uuid7 SourceStateId;
    ooovio::Uuid7 TargetStateId;
};

struct FStateTreeNodeBase {
    FName Name = NAME_None;

    virtual ~FStateTreeNodeBase() = default;

    virtual const UStruct* GetInstanceDataType() const {
        return nullptr;
    }

    virtual bool Link(FStateTreeLinker& Linker) {
        (void)Linker;
        return true;
    }
};

struct FStateTreeTaskBase : public FStateTreeNodeBase {
    bool bTaskEnabled = true;
    bool bShouldCallTick = true;
    bool bShouldCallTickOnlyOnEvents = false;
    bool bShouldCopyBoundPropertiesOnTick = true;
    bool bShouldCopyBoundPropertiesOnExitState = true;
    bool bConsideredForScheduling = true;

    virtual EStateTreeRunStatus EnterState(FStateTreeExecutionContext& Context,
                                           const FStateTreeTransitionResult& Transition) const {
        (void)Context;
        (void)Transition;
        return EStateTreeRunStatus::Running;
    }

    virtual void ExitState(FStateTreeExecutionContext& Context,
                           const FStateTreeTransitionResult& Transition) const {
        (void)Context;
        (void)Transition;
    }

    virtual void StateCompleted(FStateTreeExecutionContext& Context,
                                const EStateTreeRunStatus CompletionStatus,
                                const FStateTreeActiveStates& CompletedActiveStates) const {
        (void)Context;
        (void)CompletionStatus;
        (void)CompletedActiveStates;
    }

    virtual EStateTreeRunStatus Tick(FStateTreeExecutionContext& Context, const float DeltaTime) const {
        (void)Context;
        (void)DeltaTime;
        return EStateTreeRunStatus::Running;
    }
};

struct FStateTreeTaskCommonBase : public FStateTreeTaskBase {};
