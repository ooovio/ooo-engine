#pragma once

#include "BehaviorTree/BehaviorTreeTypes.h"
#include "BehaviorTree/Blackboard/BlackboardKey.h"
#include "AI/BehaviorTree.h"

class UBlackboardData : public UObject {
    OOOVIO_DECLARE_CLASS(UBlackboardData, UObject, AIModule)
public:
    UBlackboardData* Parent = nullptr;
    TArray<FName> KeyNames;

    FBlackboard::FKey GetKeyID(const FName& KeyName) const {
        for (int32 i = 0; i < KeyNames.Num(); ++i) {
            if (KeyNames[i] == KeyName) {
                return static_cast<FBlackboard::FKey>(i);
            }
        }
        return Parent ? Parent->GetKeyID(KeyName) : FBlackboard::InvalidKey;
    }
};
