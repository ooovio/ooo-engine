#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimSequence.h"

#include <functional>

#ifndef OOOVIO_FANIMNOTIFYEVENT_DEFINED
#define OOOVIO_FANIMNOTIFYEVENT_DEFINED 1
struct FAnimNotifyEvent {
    ooovio::Uuid7 NotifyId;
    FName NotifyName = NAME_None;
    float TriggerTime = 0.0f;
    std::function<void(class USkeletalMeshComponent*, const ooovio::Uuid7&)> Notify;

    FAnimNotifyEvent() : NotifyId(ooovio::Uuid7::New()) {}
    FAnimNotifyEvent(float InTriggerTime,
                     std::function<void(class USkeletalMeshComponent*, const ooovio::Uuid7&)> InCallback,
                     const ooovio::Uuid7& InId = ooovio::Uuid7::New())
        : NotifyId(InId.IsValid() ? InId : ooovio::Uuid7::New())
        , TriggerTime(InTriggerTime)
        , Notify(std::move(InCallback)) {}
};
#endif

struct FAnimStateNode {
    ooovio::Uuid7 StateId;
    FName StateName;
    UAnimSequence* Sequence = nullptr;
    float PlayRate = 1.f;
    bool bLoop = true;
};

struct FAnimStateTransition {
    ooovio::Uuid7 FromStateId;
    ooovio::Uuid7 ToStateId;
    float CrossfadeDuration = 0.2f;
    std::function<bool()> CanEnter;
};

class UAnimStateMachine : public UObject {
    OOOVIO_DECLARE_CLASS(UAnimStateMachine, UObject, Engine)
public:
    TArray<FAnimStateNode> States;
    TArray<FAnimStateTransition> Transitions;
    ooovio::Uuid7 CurrentStateId;
    ooovio::Uuid7 PreviousStateId;
    float CurrentStateTime = 0.f;
    float PreviousStateTime = 0.f;
    float BlendAlpha = 1.f;
    float BlendDuration = 0.f;

    ooovio::Uuid7 AddState(FName Name, UAnimSequence* Seq, float PlayRate = 1.f, bool bLoop = true);
    void AddTransition(const ooovio::Uuid7& FromId, const ooovio::Uuid7& ToId,
                       float CrossfadeDuration, std::function<bool()> CanEnter);
    void SetInitialState(const ooovio::Uuid7& StateId);
    FName GetCurrentStateName() const {
        for (const auto& s : States) {
            if (s.StateId == CurrentStateId) return s.StateName;
        }
        return NAME_None;
    }

    void Update(float DeltaSeconds);
    void Evaluate(const FReferenceSkeleton& RefSkeleton, TArray<FTransform>& OutLocalPose,
                  TMap<FName, float>* OutMorphWeights = nullptr) const;
};

class UAnimMontage;
class UVioControlRig;

struct FAnimSlotMontageEntry {
    ooovio::Uuid7 EntryId;
    FName SlotName = FName(TEXT("DefaultSlot"));
    FName BranchRootBone = NAME_None;
    int32 BlendDepth = 0;
    UAnimMontage* Montage = nullptr;
    ooovio::Uuid7 CurrentSectionId = ooovio::Uuid7::Nil();
    float Position = 0.0f;
    float PlayRate = 1.0f;
    float ElapsedTime = 0.0f;
    float BlendAlpha = 0.0f;
    bool bPlaying = false;
    bool bBlendingOut = false;
    float BlendOutElapsed = 0.0f;

    FAnimSlotMontageEntry() : EntryId(ooovio::Uuid7::New()) {}
};

class UAnimInstance : public UObject {
    OOOVIO_DECLARE_CLASS(UAnimInstance, UObject, Engine)
public:
    class USkeletalMeshComponent* OwningComponent = nullptr;
    UAnimStateMachine* StateMachine = nullptr;
    UAnimSequence* ActiveMontage = nullptr;
    UAnimMontage* ActiveMontageAsset = nullptr;
    UVioControlRig* ControlRig = nullptr;
    std::vector<FAnimSlotMontageEntry> ActiveSlotMontages;
    float MontagePosition = 0.f;
    float MontagePlayRate = 1.f;
    bool bEnableRootMotion = false;
    bool bInertializeNextCut = false;
    float InertializeDuration = 0.2f;
    FTransform LastRootMotionDelta = FTransform::Identity;
    TMap<FName, FPoseSnapshot> PoseSnapshots;

    USkeletalMeshComponent* GetOwningComponent() const { return OwningComponent; }
    AActor* GetOwningActor() const;

    virtual void NativeInitializeAnimation() {}
    virtual void NativeUpdateAnimation(float DeltaSeconds);
    virtual void EvaluatePose(const FReferenceSkeleton& RefSkeleton, TArray<FTransform>& OutLocalPose,
                              TMap<FName, float>* OutMorphWeights = nullptr);

    float Montage_Play(UAnimSequence* MontageSeq, float InPlayRate = 1.f);
    float Montage_PlayAsset(UAnimMontage* Montage, float InPlayRate = 1.f);
    ooovio::Uuid7 Montage_PlayInSlot(UAnimMontage* Montage,
                                     FName SlotName,
                                     float InPlayRate = 1.f,
                                     FName BranchRootBone = NAME_None,
                                     int32 BlendDepth = 0,
                                     const ooovio::Uuid7& StartSectionId = ooovio::Uuid7::Nil());
    bool Montage_JumpToSection(const ooovio::Uuid7& SectionId, FName SlotName = NAME_None);
    bool Montage_SetNextSection(const ooovio::Uuid7& FromSectionId,
                                const ooovio::Uuid7& NextSectionId,
                                FName SlotName = NAME_None);
    void Montage_Stop();
    void Montage_StopSlot(FName SlotName, bool bImmediate = false);
    bool Montage_IsPlaying(const UAnimSequence* MontageSeq = nullptr) const;
    FTransform ConsumeRootMotion() {
        FTransform out = LastRootMotionDelta;
        LastRootMotionDelta = FTransform::Identity;
        return out;
    }

    virtual bool HandleNotify(const FAnimNotifyEvent& AnimNotifyEvent) { (void)AnimNotifyEvent; return false; }
    void SavePoseSnapshot(FName SnapshotName) { PoseSnapshots.FindOrAdd(SnapshotName).SnapshotName = SnapshotName; }
    FPoseSnapshot& AddPoseSnapshot(FName SnapshotName) {
        FPoseSnapshot& S = PoseSnapshots.FindOrAdd(SnapshotName);
        S.SnapshotName = SnapshotName;
        return S;
    }
    void AddPoseSnapshot(const FPoseSnapshot& Snapshot) { PoseSnapshots.Add(Snapshot.SnapshotName, Snapshot); }
    bool IsSlotActive(FName SlotNodeName) const {
        for (const auto& s : ActiveSlotMontages) {
            if (s.bPlaying && (SlotNodeName.IsNone() || s.SlotName == SlotNodeName)) return true;
        }
        return ActiveMontage != nullptr || ActiveMontageAsset != nullptr;
    }
    UAnimMontage* PlaySlotAnimationAsDynamicMontage(UAnimSequence* Asset, FName SlotNodeName,
                                                    float BlendInTime = 0.25f, float BlendOutTime = 0.25f,
                                                    float InPlayRate = 1.f, int32 LoopCount = 1,
                                                    float BlendOutTriggerTime = -1.f, float InTimeToStartMontageAt = 0.f) {
        (void)SlotNodeName; (void)BlendInTime; (void)BlendOutTime; (void)LoopCount;
        (void)BlendOutTriggerTime; (void)InTimeToStartMontageAt;
        if (Asset) Montage_Play(Asset, InPlayRate);
        return nullptr;
    }
};

#include "Components/SkeletalMeshComponent.h"

inline AActor* UAnimInstance::GetOwningActor() const {
    return OwningComponent ? OwningComponent->GetOwner() : nullptr;
}
