#pragma once

#include "BehaviorTree/BehaviorTreeTypes.h"

class UBTService : public UBTAuxiliaryNode {
    OOOVIO_DECLARE_CLASS(UBTService, UBTAuxiliaryNode, AIModule)
public:
    float Interval = 0.5f;
    float RandomDeviation = 0.1f;
    uint8 bCallTickOnSearchStart : 1;
    uint8 bRestartTimerOnEachActivation : 1;

    UBTService()
        : bCallTickOnSearchStart(0),
          bRestartTimerOnEachActivation(0) {
        bNotifyTick = 1;
    }

    virtual void TickNode(UBehaviorTreeComponent& OwnerComp, uint8* NodeMemory, float DeltaSeconds) override {
        Super::TickNode(OwnerComp, NodeMemory, DeltaSeconds);
    }

    virtual void OnSearchStart(FBehaviorTreeSearchData& SearchData) {
        (void)SearchData;
    }
};
