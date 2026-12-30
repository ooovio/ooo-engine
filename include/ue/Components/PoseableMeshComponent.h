#pragma once

#include "Engine/World.h"
#include "Engine/SkeletalMesh.h"
#include "Animation/MorphTarget.h"

namespace EBoneSpaces {
enum Type : uint8 {
    WorldSpace = 0,
    ComponentSpace = 1
};
} // namespace EBoneSpaces

class USkinnedMeshComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(USkinnedMeshComponent, UPrimitiveComponent, Engine)
public:
    USkinnedAsset* SkinnedAsset = nullptr;
    TArray<FTransform> BoneSpaceTransforms;
    TArray<FTransform> ComponentSpaceTransforms;
    TArray<float> MorphTargetWeights;
    TMap<const UMorphTarget*, int32> ActiveMorphTargets;
    bool bRefreshTransformDirty = true;
    bool bRenderDynamicDataDirty = true;

    USkinnedMeshComponent() { PrimitiveKind = EPrimitiveKind::SkinnedMesh; }

    virtual void SetSkinnedAsset(USkinnedAsset* InAsset) {
        SkinnedAsset = InAsset;
        if (SkinnedAsset) {
            const auto& ref = SkinnedAsset->GetRefSkeleton();
            BoneSpaceTransforms = ref.GetRefBonePose();
            ComponentSpaceTransforms.SetNum(ref.GetNum());
            MorphTargetWeights.Init(0.f, SkinnedAsset->GetMorphTargets().Num());
            ActiveMorphTargets.Reset();
            RefreshBoneTransforms();
        } else {
            BoneSpaceTransforms.Empty();
            ComponentSpaceTransforms.Empty();
            MorphTargetWeights.Empty();
            ActiveMorphTargets.Reset();
        }
        bRenderDynamicDataDirty = true;
        UpdateBounds();
    }

    void SetSkeletalMesh(USkeletalMesh* InMesh) { SetSkinnedAsset(InMesh); }
    void SetSkinnedAssetAndUpdate(USkinnedAsset* InAsset, bool bReinitPose = true) {
        (void)bReinitPose;
        SetSkinnedAsset(InAsset);
    }

    USkinnedAsset* GetSkinnedAsset() const { return SkinnedAsset; }
    USkeletalMesh* GetSkeletalMeshAsset() const { return Cast<USkeletalMesh>(SkinnedAsset); }

    int32 GetBoneIndex(FName BoneName) const {
        return SkinnedAsset ? SkinnedAsset->GetRefSkeleton().FindBoneIndex(BoneName) : INDEX_NONE;
    }

    void RefreshBoneTransforms();

    const TArray<FTransform>& GetComponentSpaceTransforms() const { return ComponentSpaceTransforms; }

    FTransform GetBoneTransform(int32 BoneIndex) const {
        if (ComponentSpaceTransforms.IsValidIndex(BoneIndex)) {
            return ComponentSpaceTransforms[BoneIndex] * GetComponentTransform();
        }
        return GetComponentTransform();
    }

    FTransform GetBoneTransform(int32 BoneIndex, const FTransform& LocalToWorld) const {
        if (ComponentSpaceTransforms.IsValidIndex(BoneIndex)) {
            return ComponentSpaceTransforms[BoneIndex] * LocalToWorld;
        }
        return LocalToWorld;
    }

    void MarkRefreshTransformDirty() {
        bRefreshTransformDirty = true;
        bRenderDynamicDataDirty = true;
    }
    void MarkRenderDynamicDataDirty() { bRenderDynamicDataDirty = true; }
    int32 GetPredictedLODLevel() const { return 0; }
    virtual void UpdateBounds() override;

    virtual UMaterialInterface* GetMaterial(int32 ElementIndex) const override {
        if (UMaterialInterface* O = UPrimitiveComponent::GetMaterial(ElementIndex)) return O;
        if (SkinnedAsset && SkinnedAsset->Materials.IsValidIndex(ElementIndex)) {
            return SkinnedAsset->Materials[ElementIndex];
        }
        return nullptr;
    }

    virtual int32 GetNumMaterials() const override {
        int32 n = UPrimitiveComponent::GetNumMaterials();
        if (SkinnedAsset && SkinnedAsset->Materials.Num() > n) n = SkinnedAsset->Materials.Num();
        return n;
    }
};

class UPoseableMeshComponent : public USkinnedMeshComponent {
    OOOVIO_DECLARE_CLASS(UPoseableMeshComponent, USkinnedMeshComponent, Engine)
public:
    void SetBoneTransformByName(FName BoneName, const FTransform& InTransform, EBoneSpaces::Type BoneSpace);
    FTransform GetBoneTransformByName(FName BoneName, EBoneSpaces::Type BoneSpace) const;
};
