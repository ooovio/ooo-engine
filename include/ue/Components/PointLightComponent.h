#pragma once

#include "Engine/World.h"

class UPointLightComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UPointLightComponent, USceneComponent, Engine)
public:
    float Intensity = 5000.f;
    uint8_t IntensityUnits = 0; // 0=Unitless, 1=Candelas, 2=Lumens
    float AttenuationRadius = 1000.f;
    float SourceRadius = 0.f;
    FLinearColor LightColor = FLinearColor::White;
    bool bCastShadows = true;

    void SetIntensity(float NewIntensity) { Intensity = NewIntensity; }
    void SetAttenuationRadius(float NewRadius) { AttenuationRadius = NewRadius; }
    void SetSourceRadius(float NewRadius) { SourceRadius = NewRadius; }
    void SetLightColor(FLinearColor NewColor) { LightColor = NewColor; }
    void SetCastShadows(bool bCast) { bCastShadows = bCast; }
};
