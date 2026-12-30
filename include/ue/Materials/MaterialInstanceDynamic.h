#pragma once

#include "Materials/MaterialInterface.h"

class UMaterialInstanceDynamic : public UMaterialInterface {
    OOOVIO_DECLARE_CLASS(UMaterialInstanceDynamic, UMaterialInterface, Engine)
public:
    static UMaterialInstanceDynamic* Create(UMaterialInterface* Parent, UObject* InOuter, FName Name = NAME_None) {
        auto* MID = NewObject<UMaterialInstanceDynamic>(InOuter, Name);
        if (Parent) {
            MID->ParentMaterial = Parent;
            MID->BlendMode = Parent->GetEffectiveBlendMode();
            MID->UseVertexColorOverride = -1;
            MID->DetailModulatorOverride = -1;
            MID->BaseColorTexture = Parent->GetEffectiveBaseColorTexture();
            MID->NormalTexture = Parent->GetEffectiveNormalTexture();
            MID->RoughnessTexture = Parent->GetEffectiveRoughnessTexture();
        }
        return MID;
    }

    void SetScalarParameterValue(FName ParameterName, float Value) {
        ScalarParameters.Add(ParameterName, Value);
    }
    void SetScalarParameterValue(const TCHAR* ParameterName, float Value) {
        ScalarParameters.Add(FName(ParameterName), Value);
    }

    void SetVectorParameterValue(FName ParameterName, const FLinearColor& Value) {
        VectorParameters.Add(ParameterName, Value);
    }
    void SetVectorParameterValue(const TCHAR* ParameterName, const FLinearColor& Value) {
        VectorParameters.Add(FName(ParameterName), Value);
    }

    void SetTextureParameterValue(FName ParameterName, UTexture2D* Value) {
        TextureParameters.Add(ParameterName, Value);
        if (!BaseColorTexture && Value) BaseColorTexture = Value;
    }

    float K2_GetScalarParameterValue(FName ParameterName) const {
        return GetEffectiveScalar(ParameterName, 0.f);
    }
    float K2_GetScalarParameterValue(const TCHAR* ParameterName) const {
        return GetEffectiveScalar(FName(ParameterName), 0.f);
    }

    FLinearColor K2_GetVectorParameterValue(FName ParameterName) const {
        return GetEffectiveVector(ParameterName, FLinearColor(0.f, 0.f, 0.f, 0.f));
    }
    FLinearColor K2_GetVectorParameterValue(const TCHAR* ParameterName) const {
        return GetEffectiveVector(FName(ParameterName), FLinearColor(0.f, 0.f, 0.f, 0.f));
    }
};
