#pragma once

#include "CoreMinimal.h"
#include "LevelSequence.h"

class ULevelSequencePlayer : public UVioSequencePlayer {
    OOOVIO_DECLARE_CLASS(ULevelSequencePlayer, UVioSequencePlayer, LevelSequence)
public:
    static ULevelSequencePlayer* CreateLevelSequencePlayer(UWorld* World, ULevelSequence* InSequence) {
        auto* P = NewObject<ULevelSequencePlayer>(nullptr, FName(TEXT("LevelSequencePlayer")));
        P->SetWorld(World);
        P->SetSequence(InSequence);
        return P;
    }
};
