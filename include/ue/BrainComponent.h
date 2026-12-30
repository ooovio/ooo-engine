#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "AI/BehaviorTree.h"

class UBrainComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UBrainComponent, UActorComponent, AIModule)
public:
    UBlackboardComponent* BlackboardComp = nullptr;
    AAIController* AIOwner = nullptr;
    FString LastStopReason;
    bool bIsRunning = false;
    bool bIsPaused = false;

    virtual void StartLogic() {
        bIsRunning = true;
        bIsPaused = false;
    }

    virtual void RestartLogic() {
        StopLogic(TEXT("Restart"));
        StartLogic();
    }

    virtual void StopLogic(const FString& Reason) {
        LastStopReason = Reason;
        bIsRunning = false;
        bIsPaused = false;
        if (AAIController* AIC = GetAIOwner()) {
            AIC->StopBehaviorTree();
            AIC->StopMovement();
        }
    }

    virtual void PauseLogic(const FString& Reason) {
        LastStopReason = Reason;
        bIsPaused = true;
    }

    virtual void ResumeLogic(const FString& Reason) {
        (void)Reason;
        bIsPaused = false;
    }

    virtual bool IsRunning() const {
        return bIsRunning && !bIsPaused;
    }

    virtual bool IsPaused() const {
        return bIsPaused;
    }

    virtual void Cleanup() {
        StopLogic(TEXT("Cleanup"));
    }

    AAIController* GetAIOwner() const {
        return AIOwner ? AIOwner : Cast<AAIController>(GetOwner());
    }

    void SetAIOwner(AAIController* InOwner) {
        AIOwner = InOwner;
    }

    UBlackboardComponent* GetBlackboardComponent() const {
        if (BlackboardComp) {
            return BlackboardComp;
        }
        if (AAIController* AIC = GetAIOwner()) {
            return AIC->GetBlackboardComponent();
        }
        return nullptr;
    }

    void CacheBlackboardComponent(UBlackboardComponent* BBComponent) {
        BlackboardComp = BBComponent;
    }
};
