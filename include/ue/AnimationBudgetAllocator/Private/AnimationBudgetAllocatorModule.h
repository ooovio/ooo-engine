#pragma once

#include "Modules/ModuleManager.h"
#include "IAnimationBudgetAllocator.h"

class FAnimationBudgetAllocatorModule : public IModuleInterface {
public:
    IAnimationBudgetAllocator* GetBudgetAllocatorForWorld(UWorld* World) {
        return IAnimationBudgetAllocator::Get(World);
    }
};
