#pragma once

#include "BehaviorTree/BehaviorTreeTypes.h"

class UBTDecorator : public UBTAuxiliaryNode {
    OOOVIO_DECLARE_CLASS(UBTDecorator, UBTAuxiliaryNode, AIModule)
public:
    EBTFlowAbortMode::Type FlowAbortMode = EBTFlowAbortMode::None;
    uint8 bInverseCondition : 1;

    UBTDecorator() : bInverseCondition(0) {}

    virtual bool CalculateRawConditionValue(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory) const {
        (void)OwnerComp;
        (void)NodeMemory;
        return true;
    }

    bool WrappedCanExecute(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory) const {
        const bool bRaw = CalculateRawConditionValue(OwnerComp, NodeMemory);
        return bInverseCondition ? !bRaw : bRaw;
    }

    std::shared_ptr<BTDecorator> MakeRuntimeDecorator(UBehaviorTreeComponent* OwnerComp,
                                                      std::shared_ptr<BTNode> Child) const {
        return std::make_shared<BTDecorator>(
            GetNodeName(),
            [this, OwnerComp](const FBTExecutionContext&) -> bool {
                return OwnerComp ? CalculateRawConditionValue(*OwnerComp, nullptr) : false;
            },
            std::move(Child),
            bInverseCondition != 0);
    }
};
