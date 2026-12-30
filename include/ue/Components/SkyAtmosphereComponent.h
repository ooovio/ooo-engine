#pragma once

#include "Engine/World.h"

class USkyAtmosphereComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(USkyAtmosphereComponent, USceneComponent, Engine)
public:
    float RayleighScatteringScale = 0.0331f;
    float MieScatteringScale = 0.003996f;
};
