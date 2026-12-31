#pragma once

#include "CoreMinimal.h"
#include "ooo/vio_sequencer.h"

class ULevelSequence : public UVioLevelSequence {
    OOO_DECLARE_CLASS(ULevelSequence, UVioLevelSequence, LevelSequence)
public:
    double GetDuration() const { return DurationSeconds; }
    void SetDuration(double InDuration) { DurationSeconds = InDuration; }
};
