#pragma once

#include "CoreMinimal.h"
#include <memory>

namespace ooovio { struct UMaterialGraph; }

class UTexture2D : public UObject {
    OOOVIO_DECLARE_CLASS(UTexture2D, UObject, Engine)
public:
    int32 SizeX = 0;
    int32 SizeY = 0;
    std::vector<uint8> RGBA8Pixels;
    ooovio::Uuid7 GpuTextureId;
    std::string DdcTexKey;
    uint32_t DdcTexFormat = 0;
    std::string SourceDiskPath;

    int32 GetSizeX() const { return SizeX; }
    int32 GetSizeY() const { return SizeY; }
};

enum EBlendMode : uint8 {
    BLEND_Opaque = 0,
    BLEND_Masked = 1,
    BLEND_Translucent = 2,
    BLEND_Additive = 3
};

class UMaterialInterface : public UObject {
    OOOVIO_DECLARE_CLASS(UMaterialInterface, UObject, Engine)
public:
    UMaterialInterface* ParentMaterial = nullptr;
    EBlendMode BlendMode = BLEND_Opaque;
    float OpacityMaskClipValue = 0.3333f;
    bool bHasOpacityMaskClipOverride = false;
    int8 UseVertexColorOverride = -1;   // -1 inherit from ParentMaterial, 0 false, 1 true
    int8 DetailModulatorOverride = -1;  // -1 inherit from ParentMaterial, 0 false, 1 true
    int8 PackedMRAOverride = -1;        // -1 inherit from ParentMaterial, 0 false, 1 true (R=Metallic, G=Roughness, B=AO)
    TMap<FName, float> ScalarParameters;
    TMap<FName, FLinearColor> VectorParameters;
    TMap<FName, UTexture2D*> TextureParameters;
    TMap<FName, bool> StaticSwitchParameters;
    UTexture2D* BaseColorTexture = nullptr;
    UTexture2D* NormalTexture = nullptr;
    UTexture2D* RoughnessTexture = nullptr;
    struct FCustomMatParamSlotDesc {
        std::string Name;
        uint32_t Slot = 0;
        bool bIsVector = false;
        float Defaults[4] = {0.f, 0.f, 0.f, 1.f};
    };

    ooovio::Uuid7 CustomShaderId;
    std::vector<std::pair<std::string, std::string>> CustomTextureSlots;
    std::vector<FCustomMatParamSlotDesc> CustomParamSlots; // slot -> (param_name, default_texture_path)
    std::shared_ptr<ooovio::UMaterialGraph> ExpressionGraph;

    float GetEffectiveScalar(FName ParamName, float DefaultVal = 0.f) const {
        if (const float* V = ScalarParameters.Find(ParamName)) return *V;
        if (ParentMaterial) return ParentMaterial->GetEffectiveScalar(ParamName, DefaultVal);
        return DefaultVal;
    }

    float GetEffectiveScalarAny(const FName* Names, int32 Count, float DefaultVal = 0.f) const {
        for (int32 i = 0; i < Count; ++i) {
            if (const float* V = ScalarParameters.Find(Names[i])) return *V;
        }
        if (ParentMaterial) return ParentMaterial->GetEffectiveScalarAny(Names, Count, DefaultVal);
        return DefaultVal;
    }

    FLinearColor GetEffectiveVector(FName ParamName, const FLinearColor& DefaultVal = FLinearColor::White) const {
        if (const FLinearColor* V = VectorParameters.Find(ParamName)) return *V;
        if (ParentMaterial) return ParentMaterial->GetEffectiveVector(ParamName, DefaultVal);
        return DefaultVal;
    }

    bool GetEffectiveStaticSwitch(FName ParamName, bool DefaultVal = false) const {
        if (const bool* V = StaticSwitchParameters.Find(ParamName)) return *V;
        if (ParentMaterial) return ParentMaterial->GetEffectiveStaticSwitch(ParamName, DefaultVal);
        return DefaultVal;
    }

    bool HasStaticSwitchOverrides() const {
        if (!StaticSwitchParameters.IsEmpty()) return true;
        if (ParentMaterial) return ParentMaterial->HasStaticSwitchOverrides();
        return false;
    }

    FLinearColor GetEffectiveBaseColorTint() const {
        static const FName kTintNames[] = {
            FName(TEXT("Paint")),
            FName(TEXT("Clay")),
            FName(TEXT("BaseColor")),
            FName(TEXT("Tint")),
            FName(TEXT("Color")),
            FName(TEXT("Albedo")),
            FName(TEXT("DiffuseColor")),
            FName(TEXT("BaseTint")),
            FName(TEXT("NeutralColor")),
            FName(TEXT("SurfaceColor")),
            FName(TEXT("TopSurfaceColor")),
            FName(TEXT("GridColor"))
        };
        for (const FName& n : kTintNames) {
            if (const FLinearColor* V = VectorParameters.Find(n)) return *V;
        }
        if (const FLinearColor* V = VectorParameters.Find(FName(TEXT("BaseColorFactor")))) {
            return *V;
        }
        if (ParentMaterial) return ParentMaterial->GetEffectiveBaseColorTint();
        return FLinearColor::White;
    }

    bool GetEffectiveUseVertexColor() const {
        if (UseVertexColorOverride >= 0) return UseVertexColorOverride != 0;
        if (ParentMaterial) return ParentMaterial->GetEffectiveUseVertexColor();
        return true;
    }

    bool GetEffectiveIsDetailModulator() const {
        if (DetailModulatorOverride >= 0) return DetailModulatorOverride != 0;
        if (ParentMaterial) return ParentMaterial->GetEffectiveIsDetailModulator();
        return false;
    }

    int GetEffectivePackedMRA() const {
        if (PackedMRAOverride >= 0) return static_cast<int>(PackedMRAOverride);
        if (ParentMaterial) return ParentMaterial->GetEffectivePackedMRA();
        return 0;
    }

    UTexture2D* GetEffectiveBaseColorTexture() const {
        if (BaseColorTexture) return BaseColorTexture;
        if (ParentMaterial) return ParentMaterial->GetEffectiveBaseColorTexture();
        return nullptr;
    }

    UTexture2D* GetEffectiveNormalTexture() const {
        if (NormalTexture) return NormalTexture;
        if (ParentMaterial) return ParentMaterial->GetEffectiveNormalTexture();
        return nullptr;
    }

    UTexture2D* GetEffectiveRoughnessTexture() const {
        if (RoughnessTexture) return RoughnessTexture;
        if (ParentMaterial) return ParentMaterial->GetEffectiveRoughnessTexture();
        return nullptr;
    }

    UTexture2D* GetEffectiveTextureParameter(FName ParamName) const {
        if (UTexture2D* const* T = TextureParameters.Find(ParamName)) {
            if (*T) return *T;
        }
        if (ParentMaterial) return ParentMaterial->GetEffectiveTextureParameter(ParamName);
        return nullptr;
    }

    float GetEffectiveOpacityMaskClipValue() const {
        if (bHasOpacityMaskClipOverride) return OpacityMaskClipValue;
        if (ParentMaterial) return ParentMaterial->GetEffectiveOpacityMaskClipValue();
        return OpacityMaskClipValue;
    }

    EBlendMode GetEffectiveBlendMode() const {
        if (BlendMode != BLEND_Opaque) return BlendMode;
        if (ParentMaterial) return ParentMaterial->GetEffectiveBlendMode();
        return BLEND_Opaque;
    }

    ooovio::Uuid7 GetEffectiveCustomShaderId() const {
        if (CustomShaderId.IsValid()) return CustomShaderId;
        if (ParentMaterial) return ParentMaterial->GetEffectiveCustomShaderId();
        return ooovio::Uuid7::Nil();
    }

    const std::vector<std::pair<std::string, std::string>>& GetEffectiveCustomTextureSlots() const {
        if (!CustomTextureSlots.empty()) return CustomTextureSlots;
        if (ParentMaterial) return ParentMaterial->GetEffectiveCustomTextureSlots();
        return CustomTextureSlots;
    }

    const std::vector<FCustomMatParamSlotDesc>& GetEffectiveCustomParamSlots() const {
        if (!CustomParamSlots.empty()) return CustomParamSlots;
        if (ParentMaterial) return ParentMaterial->GetEffectiveCustomParamSlots();
        return CustomParamSlots;
    }
};

class UMaterial : public UMaterialInterface {
    OOOVIO_DECLARE_CLASS(UMaterial, UMaterialInterface, Engine)
};

class UMaterialInstanceConstant : public UMaterialInterface {
    OOOVIO_DECLARE_CLASS(UMaterialInstanceConstant, UMaterialInterface, Engine)
};
