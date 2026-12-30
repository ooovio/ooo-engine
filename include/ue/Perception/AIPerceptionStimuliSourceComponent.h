#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "ooovio/vio_ai_ext.h"

class UAIPerceptionStimuliSourceComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UAIPerceptionStimuliSourceComponent, UActorComponent, AIModule)
public:
    bool bAutoRegisterAsSource = true;
    bool bIsRegisteredAsSource = false;
    TArray<UClass*> RegisterAsSourceForSenses;

    void RegisterWithPerceptionSystem() {
        AActor* Owner = GetOwner();
        UWorld* World = GetWorld();
        if (Owner && World) {
            World->GetAIPerception().RegisterStimulusSource(Owner);
            bIsRegisteredAsSource = true;
        }
    }

    void UnregisterFromPerceptionSystem() {
        AActor* Owner = GetOwner();
        UWorld* World = GetWorld();
        if (Owner && World) {
            World->GetAIPerception().UnregisterStimulusSource(Owner);
        }
        bIsRegisteredAsSource = false;
    }

    void RegisterForSense(UClass* SenseClass) {
        if (SenseClass) {
            RegisterAsSourceForSenses.AddUnique(SenseClass);
            if (!bIsRegisteredAsSource) {
                RegisterWithPerceptionSystem();
            }
        }
    }

    void UnregisterFromSense(UClass* SenseClass) {
        if (SenseClass) {
            const int32 Idx = RegisterAsSourceForSenses.Find(SenseClass);
            if (Idx != INDEX_NONE) {
                RegisterAsSourceForSenses.RemoveAt(Idx);
            }
        }
    }

    virtual void RegisterComponent() override {
        Super::RegisterComponent();
        if (bAutoRegisterAsSource) {
            RegisterWithPerceptionSystem();
        }
    }

    virtual void UnregisterComponent() override {
        UnregisterFromPerceptionSystem();
        Super::UnregisterComponent();
    }
};
