#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "Delegates/Delegate.h"
#include "ooovio/vio_ai_ext.h"

struct FAIStimulus {
    float Age = 0.0f;
    float ExpirationAge = 0.0f;
    float Strength = 1.0f;
    FVector StimulusLocation = FVector::ZeroVector;
    FVector ReceiverLocation = FVector::ZeroVector;
    FName Tag = NAME_None;
    bool bSuccessfullySensed = false;

    FAIStimulus() = default;

    explicit FAIStimulus(const FVioStimulus& VioStim)
        : Age(VioStim.AgeSeconds),
          Strength(VioStim.Strength),
          StimulusLocation(VioStim.Location),
          bSuccessfullySensed(VioStim.bSuccessfullySensed) {}

    bool WasSuccessfullySensed() const { return bSuccessfullySensed; }
    bool IsActive() const { return bSuccessfullySensed; }
    bool IsExpired() const { return ExpirationAge > 0.0f && Age >= ExpirationAge; }
};

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FActorPerceptionUpdatedDelegate, AActor*, Actor, FAIStimulus, Stimulus);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FPerceptionUpdatedDelegate, const TArray<AActor*>&, UpdatedActors);

class UAIPerceptionComponent : public UVioAIPerceptionComponent {
    OOOVIO_DECLARE_CLASS(UAIPerceptionComponent, UVioAIPerceptionComponent, AIModule)
public:
    FPerceptionUpdatedDelegate OnPerceptionUpdated;
    FActorPerceptionUpdatedDelegate OnTargetPerceptionForgotten;

    virtual void RegisterComponent() override {
        Super::RegisterComponent();
        if (UWorld* World = GetWorld()) {
            World->GetAIPerception().RegisterListener(this);
        }
    }

    virtual void UnregisterComponent() override {
        if (UWorld* World = GetWorld()) {
            World->GetAIPerception().UnregisterListener(this);
        }
        Super::UnregisterComponent();
    }

    void RequestStimuliListenerUpdate() {
        if (UWorld* World = GetWorld()) {
            World->GetAIPerception().RegisterListener(this);
        }
    }

    void ForgetAll() {
        ClearAllStimuli();
    }

    void GetCurrentlyPerceivedActors(UClass* SenseToUse, TArray<AActor*>& OutActors) const {
        (void)SenseToUse;
        OutActors.Empty();
        static constexpr EVioSenseType kSenses[3] = {
            EVioSenseType::Sight,
            EVioSenseType::Hearing,
            EVioSenseType::Damage
        };
        for (EVioSenseType Sense : kSenses) {
            const std::vector<ooovio::Uuid7> ActorIds = GetPerceivedActors(Sense);
            for (const ooovio::Uuid7& ActorId : ActorIds) {
                if (AActor* Actor = Cast<AActor>(ooovio::ObjectRegistry::Get().FindObjectById(ActorId))) {
                    OutActors.AddUnique(Actor);
                }
            }
        }
    }
};
