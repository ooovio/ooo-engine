#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimSequence.h"
#include "Components/SkeletalMeshComponent.h"
#include "ooovio/vio_anim_ext.h"

using UAnimSequenceBase = UAnimSequence;

struct FAnimNotifyEventReference {
    ooovio::Uuid7 NotifyId;
    float CurrentAnimationTime = 0.0f;
    const UObject* NotifySource = nullptr;

    FAnimNotifyEventReference() = default;
    explicit FAnimNotifyEventReference(const ooovio::Uuid7& InId, float InTime = 0.0f, const UObject* InSource = nullptr)
        : NotifyId(InId), CurrentAnimationTime(InTime), NotifySource(InSource) {}
};

class UAnimNotifyState : public UObject {
    OOOVIO_DECLARE_CLASS(UAnimNotifyState, UObject, Engine)
public:
    virtual void NotifyBegin(USkeletalMeshComponent* MeshComp,
                             UAnimSequenceBase* Animation,
                             float TotalDuration,
                             const FAnimNotifyEventReference& EventReference) {
        (void)EventReference;
        NotifyBegin(MeshComp, Animation, TotalDuration);
    }

    virtual void NotifyBegin(USkeletalMeshComponent* MeshComp,
                             UAnimSequenceBase* Animation,
                             float TotalDuration) {
        (void)MeshComp;
        (void)Animation;
        (void)TotalDuration;
    }

    virtual void NotifyTick(USkeletalMeshComponent* MeshComp,
                            UAnimSequenceBase* Animation,
                            float FrameDeltaTime,
                            const FAnimNotifyEventReference& EventReference) {
        (void)EventReference;
        NotifyTick(MeshComp, Animation, FrameDeltaTime);
    }

    virtual void NotifyTick(USkeletalMeshComponent* MeshComp,
                            UAnimSequenceBase* Animation,
                            float FrameDeltaTime) {
        (void)MeshComp;
        (void)Animation;
        (void)FrameDeltaTime;
    }

    virtual void NotifyEnd(USkeletalMeshComponent* MeshComp,
                           UAnimSequenceBase* Animation,
                           const FAnimNotifyEventReference& EventReference) {
        (void)EventReference;
        NotifyEnd(MeshComp, Animation);
    }

    virtual void NotifyEnd(USkeletalMeshComponent* MeshComp,
                           UAnimSequenceBase* Animation) {
        (void)MeshComp;
        (void)Animation;
    }

    FAnimNotifyStateEvent ToVioNotifyStateEvent(float TriggerTime, float Duration, UAnimSequenceBase* Animation = nullptr) {
        ooovio::Uuid7 SelfId = GetObjectId();
        return FAnimNotifyStateEvent(
            TriggerTime,
            Duration,
            [this, SelfId, Animation](USkeletalMeshComponent* MeshComp, const ooovio::Uuid7& NotifyId, float TotalDuration) {
                if (!IsValid(ooovio::ObjectRegistry::Get().FindObjectById(SelfId))) return;
                FAnimNotifyEventReference Ref(NotifyId, 0.0f, this);
                NotifyBegin(MeshComp, Animation, TotalDuration, Ref);
            },
            [this, SelfId, Animation](USkeletalMeshComponent* MeshComp, const ooovio::Uuid7& NotifyId, float DeltaTime) {
                if (!IsValid(ooovio::ObjectRegistry::Get().FindObjectById(SelfId))) return;
                FAnimNotifyEventReference Ref(NotifyId, 0.0f, this);
                NotifyTick(MeshComp, Animation, DeltaTime, Ref);
            },
            [this, SelfId, Animation](USkeletalMeshComponent* MeshComp, const ooovio::Uuid7& NotifyId) {
                if (!IsValid(ooovio::ObjectRegistry::Get().FindObjectById(SelfId))) return;
                FAnimNotifyEventReference Ref(NotifyId, 0.0f, this);
                NotifyEnd(MeshComp, Animation, Ref);
            });
    }
};
