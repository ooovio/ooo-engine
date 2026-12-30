#pragma once

#include "BehaviorTree/BehaviorTreeTypes.h"

class UBTTaskNode : public UBTNode {
    OOOVIO_DECLARE_CLASS(UBTTaskNode, UBTNode, AIModule)
public:
    uint8 bNotifyTick : 1;
    uint8 bNotifyTaskFinished : 1;
    uint8 bIgnoreRestartSelf : 1;

    UBTTaskNode()
        : bNotifyTick(0),
          bNotifyTaskFinished(0),
          bIgnoreRestartSelf(0) {}

    virtual EBTNodeResult::Type ExecuteTask(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory) {
        (void)OwnerComp;
        (void)NodeMemory;
        return EBTNodeResult::Succeeded;
    }

    virtual EBTNodeResult::Type AbortTask(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory) {
        (void)OwnerComp;
        (void)NodeMemory;
        return EBTNodeResult::Aborted;
    }

    virtual void TickTask(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory, float DeltaSeconds) {
        (void)OwnerComp;
        (void)NodeMemory;
        (void)DeltaSeconds;
    }

    virtual void OnTaskFinished(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory, EBTNodeResult::Type TaskResult) {
        (void)OwnerComp;
        (void)NodeMemory;
        (void)TaskResult;
    }

    void FinishLatentTask(UBehaviorTreeComponent& OwnerComp, EBTNodeResult::Type TaskResult) const {
        (void)OwnerComp;
        (void)TaskResult;
    }

    std::shared_ptr<BTTask> MakeRuntimeTask(UBehaviorTreeComponent* OwnerComp) {
        return std::make_shared<BTTask>(
            GetNodeName(),
            [this, OwnerComp](FBTExecutionContext&) -> EBTNodeResult {
                return OwnerComp ? ExecuteTask(*OwnerComp, nullptr) : EBTNodeResult::Failed;
            });
    }
};
