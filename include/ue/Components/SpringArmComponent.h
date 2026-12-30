#pragma once

#include "Engine/World.h"

class USpringArmComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(USpringArmComponent, USceneComponent, Engine)
public:
    float TargetArmLength = 300.f;
    FVector SocketOffset = FVector::ZeroVector;
    FVector TargetOffset = FVector::ZeroVector;
    float ProbeSize = 12.f;
    ECollisionChannel ProbeChannel = ECC_Camera;
    bool bDoCollisionTest = true;
    bool bUsePawnControlRotation = false;
    bool bEnableCameraLag = false;
    float CameraLagSpeed = 10.f;

    using USceneComponent::GetSocketTransform;
    FTransform GetSocketTransform() const;
    void UpdateDesiredArmLocation(UWorld* World, float DeltaSeconds);

private:
    FVector RelativeSocketLocation = FVector::ZeroVector;
    FVector PreviousArmOrigin = FVector::ZeroVector;
    bool bHasPreviousArmOrigin = false;
    bool bHasUpdatedArmLocation = false;
};
