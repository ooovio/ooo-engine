#pragma once

#include "Engine/World.h"

class USkyLightComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(USkyLightComponent, USceneComponent, Engine)
public:
    float Intensity = 1.f;
    FLinearColor LightColor = FLinearColor(0.72f, 0.84f, 1.0f, 1.0f);

    void SetIntensity(float NewIntensity) { Intensity = NewIntensity; }
    void SetLightColor(FLinearColor NewColor) { LightColor = NewColor; }
    void RecaptureSky() {}
};
