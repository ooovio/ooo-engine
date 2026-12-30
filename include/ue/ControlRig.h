#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "ooovio/vio_control_rig.h"

enum class ERigElementType : uint8 {
    None = 0,
    Bone = 1,
    Null = 2,
    Control = 3,
    Curve = 4
};

struct FRigElementKey {
    ERigElementType Type = ERigElementType::Bone;
    FName Name = NAME_None;

    FRigElementKey() = default;
    FRigElementKey(FName InName, ERigElementType InType = ERigElementType::Bone)
        : Type(InType), Name(InName) {}

    bool operator==(const FRigElementKey& Other) const {
        return Type == Other.Type && Name == Other.Name;
    }
};

using UControlRig = UVioControlRig;

class UControlRigComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UControlRigComponent, USceneComponent, ControlRig)
public:
    UControlRig* ControlRig = nullptr;

    UControlRig* GetControlRig() const { return ControlRig; }
    void SetControlRig(UControlRig* InRig) { ControlRig = InRig; }

    void EvaluateControlRig(const FReferenceSkeleton& RefSkeleton,
                            TArray<FTransform>& io_component_space,
                            float DeltaSeconds = 0.0f) {
        if (!ControlRig) return;
        ControlRig->ComponentToWorld = GetComponentTransform();
        ControlRig->Evaluate(RefSkeleton, io_component_space, GetWorld(), DeltaSeconds);
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        USceneComponent::AddReferencedObjects(Collector);
        if (ControlRig) Collector.AddReferencedObject(ControlRig);
    }
};
