#pragma once

#include "AI/BehaviorTree.h"
#include "BrainComponent.h"
#include "GenericTeamAgentInterface.h"

namespace EPathFollowingRequestResult {
enum Type : uint8 {
    Failed = 0,
    AlreadyAtGoal = 1,
    RequestSuccessful = 2
};
} // namespace EPathFollowingRequestResult

namespace EPathFollowingStatus {
enum Type : uint8 {
    Idle = 0,
    Waiting = 1,
    Paused = 2,
    Moving = 3
};
} // namespace EPathFollowingStatus
