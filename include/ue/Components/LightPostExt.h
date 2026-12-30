#pragma once

#include "Engine/World.h"
#include "Camera/CameraComponent.h"

// ============================================================================
// URectLightComponent — Area light (LTC / representative-point specular)
// ============================================================================
class URectLightComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(URectLightComponent, USceneComponent, Engine)
public:
    float Intensity = 5000.0f;
    FLinearColor LightColor = FLinearColor::White;
    float AttenuationRadius = 1500.0f;
    float SourceWidth = 100.0f;
    float SourceHeight = 100.0f;
    float BarnDoorAngle = 88.0f;
    bool bCastShadows = false;

    void SetIntensity(float NewIntensity) { Intensity = FMath::Max(0.0f, NewIntensity); }
    void SetLightColor(const FLinearColor& NewColor) { LightColor = NewColor; }
    void SetSourceWidth(float W) { SourceWidth = FMath::Max(1.0f, W); }
    void SetSourceHeight(float H) { SourceHeight = FMath::Max(1.0f, H); }
    void SetAttenuationRadius(float R) { AttenuationRadius = FMath::Max(1.0f, R); }
};

// ============================================================================
// UExponentialHeightFogComponent — Physically parametrized volumetric height fog
// ============================================================================
class UExponentialHeightFogComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UExponentialHeightFogComponent, USceneComponent, Engine)
public:
    float FogDensity = 0.02f;
    float FogHeightFalloff = 0.2f;
    FLinearColor FogInscatteringColor = FLinearColor(0.58f, 0.72f, 0.86f, 1.0f);
    float FogMaxOpacity = 0.24f;
    float StartDistance = 0.0f;
    float VolumetricScatteringIntensity = 1.0f;
    bool bEnabled = true;

    void SetFogDensity(float D) { FogDensity = FMath::Clamp(D, 0.0f, 1.0f); }
    void SetFogHeightFalloff(float H) { FogHeightFalloff = FMath::Clamp(H, 0.001f, 2.0f); }
    void SetFogInscatteringColor(const FLinearColor& C) { FogInscatteringColor = C; }
    void SetFogMaxOpacity(float M) { FogMaxOpacity = FMath::Clamp(M, 0.0f, 1.0f); }
};

// ============================================================================
// USphereReflectionCaptureComponent — Local IBL specular reflection probe
// ============================================================================
class USphereReflectionCaptureComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(USphereReflectionCaptureComponent, USceneComponent, Engine)
public:
    float InfluenceRadius = 3000.0f;
    float Brightness = 1.0f;
    FLinearColor CaptureTint = FLinearColor(0.65f, 0.78f, 0.92f, 1.0f);

    float ComputeInfluenceWeight(const FVector& QueryPos) const {
        double dist = FVector::Distance(GetComponentLocation(), QueryPos);
        if (dist >= static_cast<double>(InfluenceRadius)) return 0.0f;
        float t = static_cast<float>(1.0 - dist / std::max(1.0, static_cast<double>(InfluenceRadius)));
        return t * t;
    }
};

// ============================================================================
// Extended Post-Process Settings & APostProcessVolume
// ============================================================================
struct FExtendedPostProcessSettings {
    // Depth of Field (Bokeh)
    float DepthOfFieldFocalDistance = 0.0f; // cm; <=0 disables DOF
    float DepthOfFieldFocalRegion = 300.0f;
    float DepthOfFieldFstop = 4.0f;
    float DepthOfFieldStrength = 0.0f;      // 0 = disabled

    // Motion Blur
    float MotionBlurAmount = 0.0f;          // 0 = disabled, [0..1]

    // Chromatic Aberration & Lens
    float ChromaticAberrationIntensity = 0.0f; // 0 = disabled
    float FilmGrainIntensity = 0.0f;           // 0 = disabled
    float VignetteIntensity = 0.0f;
    float BloomIntensity = 0.0f;
    bool  bOverrideVignette = false;
    bool  bOverrideBloom = false;

    // Color Grading
    float ColorSaturation = 1.0f;           // 1.0 = neutral
    float ColorContrast = 1.0f;             // 1.0 = neutral
    FLinearColor SceneColorTint = FLinearColor::White;
    bool  bOverrideSceneTint = false;

    // Auto-Exposure
    float ExposureBias = 0.0f;
    bool  bOverrideExposure = false;
    float AutoExposureSpeed = 0.0f;         // 0 = disabled
    float AutoExposureTargetLuminance = 0.18f;

    // Subsurface Scattering / Global GI Probe Intensity
    float SubsurfaceScatteringStrength = 0.0f;
    float GlobalGIProbeIntensity = 0.0f;
};

class APostProcessVolume : public AActor {
    OOOVIO_DECLARE_CLASS(APostProcessVolume, AActor, Engine)
public:
    float Priority = 0.0f;
    float BlendRadius = 100.0f;
    float BlendWeight = 1.0f;
    bool bEnabled = true;
    bool bUnbound = true;
    FVector BoundsExtent = FVector(1000.0, 1000.0, 1000.0);
    FExtendedPostProcessSettings Settings;

    APostProcessVolume() {
        RootComponent = NewObject<USceneComponent>(this, FName(TEXT("PostProcessRoot")));
        RootComponent->OwnerPrivate = this;
        OwnedComponents.Add(RootComponent);
    }

    float ComputeBlendWeight(const FVector& CameraPos) const {
        if (!bEnabled || BlendWeight <= 0.0f) return 0.0f;
        if (bUnbound) return FMath::Clamp(BlendWeight, 0.0f, 1.0f);
        FVector delta = (CameraPos - GetActorLocation()).GetAbs() - BoundsExtent;
        double outside_dist = FVector(std::max(0.0, delta.X), std::max(0.0, delta.Y), std::max(0.0, delta.Z)).Size();
        if (outside_dist <= 0.0) return FMath::Clamp(BlendWeight, 0.0f, 1.0f);
        if (BlendRadius <= 1e-4f || outside_dist >= static_cast<double>(BlendRadius)) return 0.0f;
        float t = static_cast<float>(1.0 - outside_dist / static_cast<double>(BlendRadius));
        return FMath::Clamp(t * BlendWeight, 0.0f, 1.0f);
    }
};
