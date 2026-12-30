#pragma once

#include "Components/PoseableMeshComponent.h"
#include "Animation/AnimSequence.h"

#include <unordered_map>
#include <unordered_set>

class UAnimInstance;
class UAnimMontage;

class USkeletalMeshComponent : public USkinnedMeshComponent {
    OOOVIO_DECLARE_CLASS(USkeletalMeshComponent, USkinnedMeshComponent, Engine)
public:
    UAnimInstance* AnimScriptInstance = nullptr;
    UAnimSequence* SingleNodeAnim = nullptr;
    float SingleNodeTime = 0.f;
    bool bSingleNodeLooping = true;
    bool bPlaying = false;
    UAnimMontage* ActiveMontage = nullptr;
    float ActiveMontageTime = 0.f;
    float ActiveMontageRate = 1.f;
    bool bActiveMontagePlaying = false;
    bool bUpdateOverlapsOnAnimationFinalize = true;
    EVisibilityBasedAnimTickOption VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
    EKinematicBonesUpdateToPhysics::Type KinematicBonesUpdateType = EKinematicBonesUpdateToPhysics::SkipSimulatingBones;
    int32 MinLodModel = 0;
    UMaterialInterface* OverlayMaterial = nullptr;
    float OverlayMaterialMaxDrawDistance = 0.f;

    float PhysicsBlendWeight = 1.0f;
    std::unordered_set<int32> SimulatedBoneIndices;
    std::unordered_set<int32> DisabledPhysicsBoneIndices;

    struct FBodyInstance {
        USkeletalMeshComponent* OwnerComp = nullptr;
        FName BoneName = NAME_None;
        int32 BoneIndex = INDEX_NONE;
        bool bSimulatePhysics = false;
        bool bPhysicsDisabled = false;
        float PhysicsBlendWeight = 1.0f;

        void SetInstanceSimulatePhysics(bool bSimulate);
        bool IsInstanceSimulatingPhysics() const { return bSimulatePhysics && !bPhysicsDisabled; }
        bool IsPhysicsDisabled() const { return bPhysicsDisabled; }
        void AddImpulse(FVector Impulse, bool bVelChange = false);
        FTransform GetUnrealWorldTransform() const;
    };
    mutable std::unordered_map<int32, FBodyInstance> BodyInstances;

    virtual ~USkeletalMeshComponent() override;

    void OverrideMinLOD(int32 InNewMinLOD) { MinLodModel = InNewMinLOD; }

    void SetAnimInstanceClass(UClass* NewClass);
    UAnimInstance* GetAnimInstance() const;

    void PlayAnimation(UAnimSequence* NewAnimToPlay, bool bLooping = true);
    void Stop();
    float PlayMontageAsset(UAnimMontage* Montage, float InPlayRate = 1.f, FName StartSectionName = NAME_None);
    void StopMontageAsset(UAnimMontage* Montage = nullptr);
    bool IsPlayingMontage(const UAnimMontage* Montage = nullptr) const;
    void SetMorphTarget(FName MorphTargetName, float Value);
    float GetMorphTarget(FName MorphTargetName) const;
    void SetOverlayMaterial(UMaterialInterface* NewOverlayMaterial) { OverlayMaterial = NewOverlayMaterial; }
    UMaterialInterface* GetOverlayMaterial() const { return OverlayMaterial; }
    void SetOverlayMaterialMaxDrawDistance(float InMaxDrawDistance) { OverlayMaterialMaxDrawDistance = InMaxDrawDistance; }
    void SnapshotPose(FPoseSnapshot& Snapshot);
    FBodyInstance* GetBodyInstance(FName BoneName = NAME_None, bool bGetWelded = true, int32 Index = INDEX_NONE) const;
    void SetAllBodiesSimulatePhysics(bool bNewSimulate);
    void SetAllBodiesBelowSimulatePhysics(const FName& InBoneName, bool bNewSimulate, bool bIncludeSelf = true);
    void SetAllBodiesBelowPhysicsDisabled(const FName& InBoneName, bool bDisabled, bool bIncludeSelf = true);
    void SetAllBodiesBelowPhysicsBlendWeight(const FName& InBoneName, float InPhysicsBlendWeight,
                                             bool bSkipCustomPhysicsType = false, bool bIncludeSelf = true);
    void SetPhysicsBlendWeight(float InWeight);
    bool IsAnySimulatingPhysics() const { return bSimulatePhysics || !SimulatedBoneIndices.empty(); }
    void AddImpulse(FVector Impulse, FName BoneName = NAME_None, bool bVelChange = false) override;
    void AddImpulseAtLocation(FVector Impulse, FVector Location, FName BoneName = NAME_None) override;

    FTransform GetSocketTransform(FName InSocketName) const override;
    FVector GetSocketLocation(FName InSocketName) const override {
        return GetSocketTransform(InSocketName).GetLocation();
    }

    void TickAnimation(float DeltaSeconds);
};

#include "Animation/AnimInstance.h"
