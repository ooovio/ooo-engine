#pragma once

#include "Components/StaticMeshComponent.h"

class UInstancedStaticMeshComponent : public UStaticMeshComponent {
    OOOVIO_DECLARE_CLASS(UInstancedStaticMeshComponent, UStaticMeshComponent, Engine)
public:
    TArray<FTransform> PerInstanceTransforms;
    TArray<ooovio::Uuid7> PerInstanceIds;
    TArray<FPrimitiveInstanceId> PerInstancePrimitiveIds;
    int32 NextPrimitiveInstanceId = 1;
    bool bAffectDistanceFieldLighting = true;

    UInstancedStaticMeshComponent() {
        PrimitiveKind = EPrimitiveKind::InstancedStaticMesh;
    }

    void SetAffectDistanceFieldLighting(bool bNewAffect) { bAffectDistanceFieldLighting = bNewAffect; }

    FPrimitiveInstanceId AddInstanceById(const FTransform& InstanceTransform, bool bWorldSpace = false) {
        int32 Idx = AddInstance(InstanceTransform, bWorldSpace);
        FPrimitiveInstanceId Pid(NextPrimitiveInstanceId++);
        if (PerInstancePrimitiveIds.Num() <= Idx) PerInstancePrimitiveIds.SetNum(Idx + 1);
        PerInstancePrimitiveIds[Idx] = Pid;
        return Pid;
    }

    TArray<FPrimitiveInstanceId> AddInstancesById(const TArray<FTransform>& InstanceTransforms, bool bWorldSpace = false, bool bReturnNewIds = true) {
        (void)bReturnNewIds;
        TArray<FPrimitiveInstanceId> Out;
        Out.Reserve(InstanceTransforms.Num());
        for (int32 i = 0; i < InstanceTransforms.Num(); ++i) {
            Out.Add(AddInstanceById(InstanceTransforms[i], bWorldSpace));
        }
        return Out;
    }

    bool RemoveInstanceById(FPrimitiveInstanceId InstanceId) {
        for (int32 i = 0; i < PerInstancePrimitiveIds.Num(); ++i) {
            if (PerInstancePrimitiveIds[i] == InstanceId) {
                PerInstancePrimitiveIds.RemoveAt(i);
                return RemoveInstance(i);
            }
        }
        return false;
    }

    void RemoveInstancesById(const TArray<FPrimitiveInstanceId>& InstancesToRemove, bool bInstanceArrayAlreadySortedInReverseOrder = false) {
        (void)bInstanceArrayAlreadySortedInReverseOrder;
        for (int32 i = 0; i < InstancesToRemove.Num(); ++i) {
            RemoveInstanceById(InstancesToRemove[i]);
        }
    }

    int32 AddInstance(const FTransform& InstanceTransform, bool bWorldSpace = false) {
        FTransform LocalXf = bWorldSpace
            ? InstanceTransform.GetRelativeTransform(GetComponentTransform())
            : InstanceTransform;
        int32 Idx = PerInstanceTransforms.Add(LocalXf);
        PerInstanceIds.Add(ooovio::Uuid7::New());
        UpdateBounds();
        MarkRenderStateDirty();
        return Idx;
    }

    bool UpdateInstanceTransform(int32 InstanceIndex, const FTransform& NewTransform, bool bWorldSpace = false) {
        if (!PerInstanceTransforms.IsValidIndex(InstanceIndex)) {
            return false;
        }
        PerInstanceTransforms[InstanceIndex] = bWorldSpace
            ? NewTransform.GetRelativeTransform(GetComponentTransform())
            : NewTransform;
        UpdateBounds();
        MarkRenderStateDirty();
        return true;
    }

    bool RemoveInstance(int32 InstanceIndex) {
        if (!PerInstanceTransforms.IsValidIndex(InstanceIndex)) {
            return false;
        }
        PerInstanceTransforms.RemoveAt(InstanceIndex);
        if (PerInstanceIds.IsValidIndex(InstanceIndex)) {
            PerInstanceIds.RemoveAt(InstanceIndex);
        }
        UpdateBounds();
        MarkRenderStateDirty();
        return true;
    }

    void ClearInstances() {
        PerInstanceTransforms.Empty();
        PerInstanceIds.Empty();
        UpdateBounds();
        MarkRenderStateDirty();
    }

    int32 GetInstanceCount() const {
        return PerInstanceTransforms.Num();
    }

    bool GetInstanceTransform(int32 InstanceIndex, FTransform& OutTransform, bool bWorldSpace = false) const {
        if (!PerInstanceTransforms.IsValidIndex(InstanceIndex)) {
            return false;
        }
        if (bWorldSpace) {
            OutTransform = PerInstanceTransforms[InstanceIndex] * GetComponentTransform();
        } else {
            OutTransform = PerInstanceTransforms[InstanceIndex];
        }
        return true;
    }

    ooovio::Uuid7 GetInstanceId(int32 InstanceIndex) const {
        return PerInstanceIds.IsValidIndex(InstanceIndex) ? PerInstanceIds[InstanceIndex] : ooovio::Uuid7::Nil();
    }

    virtual void UpdateBounds() override {
        if (!StaticMesh) {
            USceneComponent::UpdateBounds();
            return;
        }
        if (PerInstanceTransforms.IsEmpty()) {
            Bounds = FBoxSphereBounds(GetComponentLocation(), FVector::ZeroVector, 0.0);
            bBoundsValid = false;
            return;
        }
        FBox local = StaticMesh->GetBoundingBox();
        if (!local.IsValid) {
            USceneComponent::UpdateBounds();
            return;
        }

        const FTransform compXf = GetComponentTransform();
        const double xs[2] = {local.Min.X, local.Max.X};
        const double ys[2] = {local.Min.Y, local.Max.Y};
        const double zs[2] = {local.Min.Z, local.Max.Z};

        FBox worldBox;
        for (int32 i = 0; i < PerInstanceTransforms.Num(); ++i) {
            const FTransform instWorldXf = PerInstanceTransforms[i] * compXf;
            for (int ix = 0; ix < 2; ++ix) {
                for (int iy = 0; iy < 2; ++iy) {
                    for (int iz = 0; iz < 2; ++iz) {
                        worldBox += instWorldXf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
                    }
                }
            }
        }
        Bounds = FBoxSphereBounds(worldBox);
        bBoundsValid = worldBox.IsValid != 0;
    }
};
