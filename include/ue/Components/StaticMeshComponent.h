#pragma once

#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshComponentLODInfo.h"

class UStaticMeshComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(UStaticMeshComponent, UPrimitiveComponent, Engine)
public:
    UStaticMesh* StaticMesh = nullptr;
    TArray<FStaticMeshComponentLODInfo> LODData;
    UMaterialInterface* OverlayMaterial = nullptr;
    bool bDisallowNanite = false;

    UStaticMeshComponent() { PrimitiveKind = EPrimitiveKind::StaticMesh; }

    bool SetStaticMesh(UStaticMesh* NewMesh);
    UStaticMesh* GetStaticMesh() const { return StaticMesh; }
    void SetOverlayMaterial(UMaterialInterface* NewOverlayMaterial) { OverlayMaterial = NewOverlayMaterial; }
    UMaterialInterface* GetOverlayMaterial() const { return OverlayMaterial; }

    void SetLODDataCount(const uint32 MinSize, const uint32 MaxSize) {
        if (static_cast<uint32>(LODData.Num()) < MinSize) LODData.SetNum(static_cast<int32>(MinSize));
        if (static_cast<uint32>(LODData.Num()) > MaxSize) LODData.SetNum(static_cast<int32>(MaxSize));
    }

    virtual UMaterialInterface* GetMaterial(int32 ElementIndex) const override {
        if (UMaterialInterface* O = UPrimitiveComponent::GetMaterial(ElementIndex)) return O;
        if (StaticMesh && StaticMesh->StaticMaterials.IsValidIndex(ElementIndex)) {
            return StaticMesh->StaticMaterials[ElementIndex];
        }
        return nullptr;
    }

    virtual int32 GetNumMaterials() const override {
        int32 n = UPrimitiveComponent::GetNumMaterials();
        if (StaticMesh && StaticMesh->StaticMaterials.Num() > n) n = StaticMesh->StaticMaterials.Num();
        return n;
    }

    virtual void UpdateBounds() override;
    virtual void SyncCollisionBody() override;
};
