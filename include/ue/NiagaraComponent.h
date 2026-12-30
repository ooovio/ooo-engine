#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "ooovio/vio_particles.h"

enum class ENCPoolMethod : uint8 {
    None = 0,
    AutoRelease = 1,
    ManualRelease = 2,
    ManualRelease_OnComplete = 3,
    FreeInPool = 4
};

class UNiagaraSystem : public UVioParticleSystem {
    OOOVIO_DECLARE_CLASS(UNiagaraSystem, UVioParticleSystem, Niagara)
};

class UNiagaraComponent : public UVioParticleComponent {
    OOOVIO_DECLARE_CLASS(UNiagaraComponent, UVioParticleComponent, Niagara)
public:
    bool bAutoManageAttachment = false;
    bool bAutoDestroy = false;
    bool bPaused = false;
    ENCPoolMethod PoolingMethod = ENCPoolMethod::None;
    int32 SystemSignificanceIndex = 0;

    TMap<FName, float> FloatParameters;
    TMap<FName, int32> IntParameters;
    TMap<FName, bool> BoolParameters;
    TMap<FName, FVector> VectorParameters;
    TMap<FName, FLinearColor> ColorParameters;

    void SetAutoActivate(bool bNewAutoActivate) {
        bAutoActivate = bNewAutoActivate;
        if (!bAutoActivate) {
            bIsActive = false;
        }
    }

    void SetAutoDestroy(bool bInAutoDestroy) { bAutoDestroy = bInAutoDestroy; }

    void SetAsset(UNiagaraSystem* InAsset, bool bResetExistingOverrideParameters = true) {
        if (bResetExistingOverrideParameters) {
            FloatParameters.Reset();
            IntParameters.Reset();
            BoolParameters.Reset();
            VectorParameters.Reset();
            ColorParameters.Reset();
        }
        UVioParticleComponent::SetAsset(InAsset);
    }

    UNiagaraSystem* GetAsset() const {
        return Cast<UNiagaraSystem>(UVioParticleComponent::GetAsset());
    }

    void Activate(bool bReset = false) override {
        bPaused = false;
        UVioParticleComponent::Activate(bReset);
    }

    void Deactivate() override {
        UVioParticleComponent::Deactivate();
    }

    void DeactivateImmediate() {
        UVioParticleComponent::Deactivate();
    }

    void SetPaused(bool bInPaused) {
        bPaused = bInPaused;
        bIsActive = !bPaused;
    }

    bool IsPaused() const { return bPaused; }

    void ReleaseToPool() {
        Deactivate();
    }

    void SetSystemSignificanceIndex(int32 InIndex) {
        SystemSignificanceIndex = InIndex;
    }

    void SetVariableFloat(FName InVariableName, float InValue) {
        FloatParameters.Add(InVariableName, InValue);
    }
    void SetFloatParameter(FName InVariableName, float InValue) {
        SetVariableFloat(InVariableName, InValue);
    }

    void SetVariableInt(FName InVariableName, int32 InValue) {
        IntParameters.Add(InVariableName, InValue);
    }
    void SetIntParameter(FName InVariableName, int32 InValue) {
        SetVariableInt(InVariableName, InValue);
    }

    void SetVariableBool(FName InVariableName, bool InValue) {
        BoolParameters.Add(InVariableName, InValue);
    }
    void SetBoolParameter(FName InVariableName, bool InValue) {
        SetVariableBool(InVariableName, InValue);
    }

    void SetVariableVec3(FName InVariableName, const FVector& InValue) {
        VectorParameters.Add(InVariableName, InValue);
    }
    void SetVectorParameter(FName InVariableName, const FVector& InValue) {
        SetVariableVec3(InVariableName, InValue);
    }
    void SetVariablePosition(FName InVariableName, const FVector& InValue) {
        SetVariableVec3(InVariableName, InValue);
    }

    void SetVariableLinearColor(FName InVariableName, const FLinearColor& InValue) {
        ColorParameters.Add(InVariableName, InValue);
        if (UVioParticleSystem* Sys = UVioParticleComponent::GetAsset()) {
            for (UVioParticleEmitter* Emitter : Sys->Emitters) {
                if (Emitter) Emitter->StartColor = InValue;
            }
        }
    }
    void SetColorParameter(FName InVariableName, const FLinearColor& InValue) {
        SetVariableLinearColor(InVariableName, InValue);
    }
};
