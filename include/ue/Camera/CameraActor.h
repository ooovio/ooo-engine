#pragma once

#include "Engine/World.h"
#include "Camera/CameraComponent.h"

class ACameraActor : public AActor {
    OOOVIO_DECLARE_CLASS(ACameraActor, AActor, Engine)
public:
    UCameraComponent* CameraComponent = nullptr;

    ACameraActor() {
        CameraComponent = NewObject<UCameraComponent>(this);
        SetRootComponent(CameraComponent);
    }

    UCameraComponent* GetCameraComponent() const { return CameraComponent; }
};
