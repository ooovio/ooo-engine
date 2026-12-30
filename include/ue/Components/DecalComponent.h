#pragma once

#include "Engine/World.h"
#include "Materials/MaterialInterface.h"

class UDecalComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UDecalComponent, USceneComponent, Engine)
public:
    FVector DecalSize = FVector(128.0, 256.0, 256.0);
    UMaterialInterface* DecalMaterial = nullptr;
    FLinearColor ColorTint = FLinearColor::White;
    float Roughness = 0.65f;
    int32 SortOrder = 0;
    float FadeScreenSize = 0.01f;

    void SetDecalMaterial(UMaterialInterface* NewDecalMaterial);
    UMaterialInterface* GetDecalMaterial() const { return DecalMaterial; }
    void SetDecalSize(const FVector& NewSize);
    void SetSortOrder(int32 NewSortOrder) { SortOrder = NewSortOrder; MarkRenderStateDirty(); }
    void SetFadeScreenSize(float NewFadeScreenSize) { FadeScreenSize = FMath::Max(0.0f, NewFadeScreenSize); }

    FBox GetDecalWorldBounds() const;
    FTransform GetWorldToDecalTransform() const;

    // Projects a world-space point into decal UV space [0,1]^2 and depth [-1,1].
    // Returns true if the point lies inside the decal projection volume.
    bool ProjectWorldPointToDecalUV(const FVector& WorldPoint,
                                    FVector2D& OutUV,
                                    double& OutNormalizedDepth) const;

    virtual void UpdateBounds() override;
    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};
