#pragma once

#include "CoreMinimal.h"
#include "GameFramework/PlayerController.h"

class UCheatManager : public UObject {
    OOOVIO_DECLARE_CLASS(UCheatManager, UObject, Engine)
public:
    APlayerController* GetOuterAPlayerController() const {
        return Cast<APlayerController>(GetOuter());
    }

    APlayerController* GetPlayerController() const {
        return GetOuterAPlayerController();
    }

    UWorld* GetWorld() const {
        APlayerController* PC = GetOuterAPlayerController();
        return PC ? PC->GetWorld() : nullptr;
    }

    virtual void InitCheatManager() {}
};
