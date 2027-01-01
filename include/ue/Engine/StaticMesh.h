#pragma once

#include "CoreMinimal.h"
#include "StaticMeshResources.h"
#include "Materials/MaterialInterface.h"
#include "ooo/bvh.h"
#include "ooo/vio_meshlet.h"

#include <memory>

namespace ooo { struct FVioBodySetupData; }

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
    OOO_DECLARE_CLASS(UStaticMesh, UObject, Engine)
public:
    TUniquePtr<FStaticMeshRenderData> RenderData;
    TArray<FStaticMaterial> StaticMaterials;
    TArray<FName> MaterialSlotNames;
    std::shared_ptr<ooo::BVHMesh> CollisionBVH;
    std::shared_ptr<ooo::FVioMeshletMesh> MeshletData;
    std::shared_ptr<ooo::FVioBodySetupData> BodySetup;
    bool bAnyCollidingInstance = false;
    uint64_t GeometryRevision = 1;
    std::string DdcMeshKey;
    std::string MeshletDdcKey;
    std::string SourceDiskPath;

    UStaticMesh() : RenderData(MakeUnique<FStaticMeshRenderData>()) {}

    void MarkGeometryDirty() { ++GeometryRevision; }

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
