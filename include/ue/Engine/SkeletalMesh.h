#pragma once

#include "CoreMinimal.h"
#include "StaticMeshResources.h"
#include "Animation/MorphTarget.h"
#include "Materials/MaterialInterface.h"

#include <memory>

namespace ooovio { struct FVioPhysicsAssetData; }

struct FMeshBoneInfo {
    FName Name;
    int32 ParentIndex = INDEX_NONE;
};

struct FReferenceSkeleton {
    TArray<FMeshBoneInfo> RefBoneInfo;
    TArray<FTransform> RefBonePose;

    int32 GetNum() const { return RefBoneInfo.Num(); }
    int32 GetRawBoneNum() const { return RefBoneInfo.Num(); }
    FName GetBoneName(int32 BoneIndex) const {
        return RefBoneInfo.IsValidIndex(BoneIndex) ? RefBoneInfo[BoneIndex].Name : NAME_None;
    }
    int32 GetParentIndex(int32 BoneIndex) const {
        return RefBoneInfo.IsValidIndex(BoneIndex) ? RefBoneInfo[BoneIndex].ParentIndex : INDEX_NONE;
    }
    const TArray<FTransform>& GetRefBonePose() const { return RefBonePose; }
    const TArray<FMeshBoneInfo>& GetRefBoneInfo() const { return RefBoneInfo; }

    int32 FindBoneIndex(const FName& BoneName) const {
        for (int32 i = 0; i < RefBoneInfo.Num(); ++i) {
            if (RefBoneInfo[i].Name == BoneName) return i;
        }
        return INDEX_NONE;
    }
    int32 FindRawBoneIndex(const FName& BoneName) const { return FindBoneIndex(BoneName); }
};

class USkeleton : public UObject {
    OOOVIO_DECLARE_CLASS(USkeleton, UObject, Engine)
public:
    FReferenceSkeleton ReferenceSkeleton;
    const FReferenceSkeleton& GetReferenceSkeleton() const { return ReferenceSkeleton; }
};

struct FSkinVertexInfluence {
    uint16 BoneIndices[8]{};
    uint8 BoneWeights[8]{}; // UNORM8 weights (24B total vs 48B float weights — 2x leaner!)
};

class USkinnedAsset : public UObject {
    OOOVIO_DECLARE_CLASS(USkinnedAsset, UObject, Engine)
public:
    FReferenceSkeleton RefSkeleton;
    TArray<TObjectPtr<UMorphTarget>> MorphTargets;
    TArray<UMaterialInterface*> Materials;

    TArray<FVector3f> BasePositions;
    TArray<FVector3f> BaseNormals;
    TArray<FVector3f> BaseTangents;
    TArray<FVector2f> BaseUVs;
    TArray<FColor> BaseColors;
    TArray<uint32> Indices;
    TArray<uint32> SourceVertexIds;
    TArray<FSkinVertexInfluence> SkinInfluences;
    TArray<FMeshSectionRange> Sections;
    FBox Bounds;
    uint32 RawVertexCount = 0;
    uint32 CachedVertexCount = 0;
    uint32 CachedIndexCount = 0;
    std::string DdcMeshKey;
    std::string SourceDiskPath;

    void ReleaseCpuMeshData() {
        if (!BasePositions.IsEmpty()) CachedVertexCount = static_cast<uint32>(BasePositions.Num());
        if (!Indices.IsEmpty()) CachedIndexCount = static_cast<uint32>(Indices.Num());
        BasePositions.Empty(); BasePositions.Shrink();
        BaseNormals.Empty(); BaseNormals.Shrink();
        BaseTangents.Empty(); BaseTangents.Shrink();
        BaseUVs.Empty(); BaseUVs.Shrink();
        BaseColors.Empty(); BaseColors.Shrink();
        SourceVertexIds.Empty(); SourceVertexIds.Shrink();
        SkinInfluences.Empty(); SkinInfluences.Shrink();
        Indices.Empty(); Indices.Shrink();
    }

    const FReferenceSkeleton& GetRefSkeleton() const { return RefSkeleton; }
    const TArray<TObjectPtr<UMorphTarget>>& GetMorphTargets() const { return MorphTargets; }
    UMorphTarget* FindMorphTarget(FName MorphTargetName) const {
        for (const auto& mt : MorphTargets) {
            if (mt && mt->GetFName() == MorphTargetName) return mt.Get();
        }
        return nullptr;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        for (const auto& mt : MorphTargets) if (mt) Collector.AddReferencedObject(mt.Get());
        for (UMaterialInterface* m : Materials) if (m) Collector.AddReferencedObject(m);
    }
};

class USkeletalMesh : public USkinnedAsset {
    OOOVIO_DECLARE_CLASS(USkeletalMesh, USkinnedAsset, Engine)
public:
    USkeleton* Skeleton = nullptr;
    std::shared_ptr<ooovio::FVioPhysicsAssetData> PhysicsAsset;
    USkeleton* GetSkeleton() const { return Skeleton; }
    int32 GetLODNum() const { return (BasePositions.IsEmpty() && CachedVertexCount == 0) ? 0 : 1; }
};
