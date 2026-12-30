#pragma once

#include "CoreMinimal.h"
#include "ooovio/vio_particles.h"

enum class EParticleSignificanceLevel : uint8 {
    Low = 0,
    Medium = 1,
    High = 2,
    Critical = 3,
    Num = 4
};

enum EParticleDetailMode : uint8 {
    PDM_Low = 0,
    PDM_Medium = 1,
    PDM_High = 2,
    PDM_MAX = 3
};
