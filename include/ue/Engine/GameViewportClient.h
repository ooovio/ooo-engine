#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "Engine/GameInstance.h"

class UGameViewportClient : public UObject {
    OOOVIO_DECLARE_CLASS(UGameViewportClient, UObject, Engine)
public:
    UWorld* World = nullptr;
    UGameInstance* GameInstance = nullptr;
    FVector2D ViewportSize = FVector2D(1280.0, 720.0);

    virtual void Init(UWorld* InWorld, UGameInstance* InGameInstance = nullptr) {
        World = InWorld;
        GameInstance = InGameInstance;
    }

    virtual void Tick(float DeltaTime) {
        (void)DeltaTime;
    }

    UWorld* GetWorld() const { return World; }
    UGameInstance* GetGameInstance() const { return GameInstance; }

    void GetViewportSize(FVector2D& OutViewportSize) const {
        OutViewportSize = ViewportSize;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        if (World) Collector.AddReferencedObject(World);
        if (GameInstance) Collector.AddReferencedObject(GameInstance);
    }
};
