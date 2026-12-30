#pragma once

#include "CoreMinimal.h"
#include "Components/SkeletalMeshComponent.h"
#include "Delegates/Delegate.h"
#include "IAnimationBudgetAllocator.h"

class USkeletalMeshComponentBudgeted;

DECLARE_DELEGATE_TwoParams(FOnReduceWork, USkeletalMeshComponentBudgeted*, bool);

class USkeletalMeshComponentBudgeted : public USkeletalMeshComponent {
    OOOVIO_DECLARE_CLASS(USkeletalMeshComponentBudgeted, USkeletalMeshComponent, AnimationBudgetAllocator)
public:
    bool bAutoRegisterWithBudgetAllocator = true;
    bool bAutoCalculateSignificance = false;
    bool bShouldUseActorRenderedFlag = false;
    float ComponentSignificance = 1.0f;

    FOnReduceWork OnReduceWorkDelegate;

    FOnReduceWork& OnReduceWork() { return OnReduceWorkDelegate; }

    void SetAutoRegisterWithBudgetAllocator(bool bInAutoRegister) {
        bAutoRegisterWithBudgetAllocator = bInAutoRegister;
    }

    void SetAutoCalculateSignificance(bool bEnable) {
        bAutoCalculateSignificance = bEnable;
    }

    void SetComponentSignificance(float Significance,
                                  bool bNeverSkip = false,
                                  bool bTickEvenIfNotRendered = false,
                                  bool bAllowReducedWork = true,
                                  bool bForceInterpolate = false) {
        ComponentSignificance = Significance;
        if (UWorld* World = GetWorld()) {
            if (IAnimationBudgetAllocator* Alloc = IAnimationBudgetAllocator::Get(World)) {
                Alloc->SetComponentSignificance(this, Significance, bNeverSkip, bTickEvenIfNotRendered, bAllowReducedWork, bForceInterpolate);
            }
        }
    }

    float GetComponentSignificance() const { return ComponentSignificance; }
};
