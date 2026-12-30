#pragma once

#include "Engine/World.h"

class UDirectionalLightComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UDirectionalLightComponent, USceneComponent, Engine)
public:
    float Intensity = 3.14f;
    FLinearColor LightColor = FLinearColor::White;
    bool bAtmosphereSunLight = true;
    bool bCastShadows = true;

    void SetIntensity(float NewIntensity) { Intensity = NewIntensity; }
    void SetLightColor(FLinearColor NewColor) { LightColor = NewColor; }
    void SetAtmosphereSunLight(bool bNewValue) { bAtmosphereSunLight = bNewValue; }
    void SetCastShadows(bool bCast) { bCastShadows = bCast; }
};
