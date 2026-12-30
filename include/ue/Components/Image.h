#pragma once

#include "Blueprint/UserWidget.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"

class UImage : public UWidget {
    OOOVIO_DECLARE_CLASS(UImage, UWidget, UMG)
public:
    std::shared_ptr<FVioImage> VioImage;
    FSlateBrush Brush;
    FLinearColor ColorAndOpacity = FLinearColor::White;
    UMaterialInstanceDynamic* DynamicMaterial = nullptr;

    UImage() {
        VioImage = std::make_shared<FVioImage>();
        BackingWidget = VioImage;
    }

    std::shared_ptr<FVioImage> GetVioImage() const { return VioImage; }

    void SetColorAndOpacity(const FLinearColor& InColorAndOpacity) {
        ColorAndOpacity = InColorAndOpacity;
        Brush.TintColor = FSlateColor(InColorAndOpacity);
        if (VioImage) {
            VioImage->ColorAndOpacity = InColorAndOpacity;
        }
    }

    void SetOpacity(float InOpacity) {
        ColorAndOpacity.A = InOpacity;
        Brush.TintColor.SpecifiedColor.A = InOpacity;
        if (VioImage) {
            VioImage->ColorAndOpacity.A = InOpacity;
        }
    }

    void SetBrush(const FSlateBrush& InBrush) {
        Brush = InBrush;
        DynamicMaterial = Cast<UMaterialInstanceDynamic>(Brush.GetResourceObject());
        if (VioImage) {
            VioImage->ImageSize = Brush.ImageSize;
            VioImage->ColorAndOpacity = Brush.TintColor.GetSpecifiedColor();
            if (UTexture2D* Tex = Cast<UTexture2D>(Brush.GetResourceObject())) {
                VioImage->TextureId = Tex->GpuTextureId;
            } else if (UMaterialInterface* Mat = Cast<UMaterialInterface>(Brush.GetResourceObject())) {
                UTexture2D* BaseTex = Mat->GetEffectiveBaseColorTexture();
                VioImage->TextureId = BaseTex ? BaseTex->GpuTextureId : ooovio::Uuid7::Nil();
            } else {
                VioImage->TextureId = ooovio::Uuid7::Nil();
            }
        }
    }

    const FSlateBrush& GetBrush() const { return Brush; }

    void SetBrushTintColor(const FSlateColor& TintColor) {
        Brush.TintColor = TintColor;
        SetColorAndOpacity(TintColor.GetSpecifiedColor());
    }

    void SetBrushFromTexture(UTexture2D* Texture, bool bMatchSize = false) {
        Brush.SetResourceObject(Texture);
        DynamicMaterial = nullptr;
        if (Texture) {
            if (bMatchSize && Texture->GetSizeX() > 0 && Texture->GetSizeY() > 0) {
                Brush.ImageSize = FVector2D(static_cast<double>(Texture->GetSizeX()),
                                            static_cast<double>(Texture->GetSizeY()));
            }
            if (VioImage) {
                VioImage->TextureId = Texture->GpuTextureId;
                VioImage->ImageSize = Brush.ImageSize;
            }
        } else if (VioImage) {
            VioImage->TextureId = ooovio::Uuid7::Nil();
        }
    }

    void SetBrushFromMaterial(UMaterialInterface* Material) {
        Brush.SetResourceObject(Material);
        DynamicMaterial = Cast<UMaterialInstanceDynamic>(Material);
        if (VioImage) {
            UTexture2D* BaseTex = Material ? Material->GetEffectiveBaseColorTexture() : nullptr;
            VioImage->TextureId = BaseTex ? BaseTex->GpuTextureId : ooovio::Uuid7::Nil();
        }
    }

    UMaterialInstanceDynamic* GetDynamicMaterial() {
        if (DynamicMaterial) {
            return DynamicMaterial;
        }
        UMaterialInterface* SourceMat = Cast<UMaterialInterface>(Brush.GetResourceObject());
        if (UMaterialInstanceDynamic* ExistingMID = Cast<UMaterialInstanceDynamic>(SourceMat)) {
            DynamicMaterial = ExistingMID;
            return DynamicMaterial;
        }
        DynamicMaterial = UMaterialInstanceDynamic::Create(SourceMat, this);
        Brush.SetResourceObject(DynamicMaterial);
        return DynamicMaterial;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        Super::AddReferencedObjects(Collector);
        if (DynamicMaterial) Collector.AddReferencedObject(DynamicMaterial);
        if (Brush.ResourceObject) Collector.AddReferencedObject(Brush.ResourceObject);
    }
};
