#pragma once

#include "CoreMinimal.h"
#include "ooovio/vio_sequencer.h"

class ULevelSequence : public UVioLevelSequence {
    OOOVIO_DECLARE_CLASS(ULevelSequence, UVioLevelSequence, LevelSequence)
public:
    double GetDuration() const { return DurationSeconds; }
    void SetDuration(double InDuration) { DurationSeconds = InDuration; }
};
