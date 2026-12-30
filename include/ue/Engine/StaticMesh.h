#pragma once

#include "CoreMinimal.h"
#include "StaticMeshResources.h"
#include "Materials/MaterialInterface.h"
#include "ooovio/bvh.h"
#include "ooovio/vio_meshlet.h"

#include <memory>

namespace ooovio { struct FVioBodySetupData; }

struct FStaticMaterial {
    UMaterialInterface* MaterialInterface = nullptr;
    FName MaterialSlotName = NAME_None;

    FStaticMaterial() = default;
    FStaticMaterial(UMaterialInterface* InMat, FName InSlotName = NAME_None)
        : MaterialInterface(InMat), MaterialSlotName(InSlotName) {}

    operator UMaterialInterface*() const { return MaterialInterface; }
    UMaterialInterface* operator->() const { return MaterialInterface; }
};

class UStaticMesh : public UObject {
    OOOVIO_DECLARE_CLASS(UStaticMesh, UObject, Engine)
public:
    TUniquePtr<FStaticMeshRenderData> RenderData;
    TArray<FStaticMaterial> StaticMaterials;
    TArray<FName> MaterialSlotNames;
    std::shared_ptr<ooovio::BVHMesh> CollisionBVH;
    std::shared_ptr<ooovio::FVioMeshletMesh> MeshletData;
    std::shared_ptr<ooovio::FVioBodySetupData> BodySetup;
    bool bAnyCollidingInstance = false;
    std::string DdcMeshKey;
    std::string SourceDiskPath;

    UStaticMesh() : RenderData(MakeUnique<FStaticMeshRenderData>()) {}

    const FStaticMeshRenderData* GetRenderData() const { return RenderData.Get(); }
    FStaticMeshRenderData* GetRenderData() { return RenderData.Get(); }
    const TArray<FStaticMaterial>& GetStaticMaterials() const { return StaticMaterials; }
    TArray<FStaticMaterial>& GetStaticMaterials() { return StaticMaterials; }
    UMaterialInterface* GetMaterial(int32 MaterialIndex) const {
        return StaticMaterials.IsValidIndex(MaterialIndex) ? StaticMaterials[MaterialIndex].MaterialInterface : nullptr;
    }
    FBox GetBoundingBox() const { return RenderData ? RenderData->Bounds : FBox(); }
    FBoxSphereBounds GetBounds() const { return FBoxSphereBounds(GetBoundingBox()); }

    void RebuildCollisionBVH();
    bool BuildMeshletHierarchy(uint32_t MaxLods = 4);
};
