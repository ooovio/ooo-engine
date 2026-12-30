#pragma once

#include "Engine/World.h"

struct FPostProcessSettings {
    bool bOverride_AutoExposureMinBrightness = false;
    bool bOverride_AutoExposureMaxBrightness = false;
    bool bOverride_AutoExposureBias = false;
    bool bOverride_BloomIntensity = false;
    bool bOverride_VignetteIntensity = false;
    bool bOverride_SceneColorTint = false;
    bool bOverride_DepthOfFieldFstop = false;
    bool bOverride_DepthOfFieldFocalDistance = false;

    float AutoExposureMinBrightness = 1.f;
    float AutoExposureMaxBrightness = 1.f;
    float AutoExposureBias = 0.f;
    float BloomIntensity = 0.f;
    float VignetteIntensity = 0.f;
    FLinearColor SceneColorTint = FLinearColor::White;
    float DepthOfFieldFstop = 4.f;
    float DepthOfFieldFocalDistance = 1000.f;
};

class UCameraComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UCameraComponent, USceneComponent, Engine)
public:
    float FieldOfView = 90.f;
    float AspectRatio = 16.f / 9.f;
    FPostProcessSettings PostProcessSettings;

    void SetFieldOfView(float InFOV) { FieldOfView = InFOV; }
};
