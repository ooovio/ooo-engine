#pragma once

#include "Engine/World.h"
#include "Subsystems/Subsystem.h"

#ifndef OOOVIO_SUBSYSTEM_COLLECTION_BASE_DEFINED
#define OOOVIO_SUBSYSTEM_COLLECTION_BASE_DEFINED
using FSubsystemCollectionBase = FSubsystemCollection;
#endif

#ifndef RETURN_QUICK_DECLARE_CYCLE_STAT
struct TStatId {};
#define RETURN_QUICK_DECLARE_CYCLE_STAT(StatName, StatGroup) return TStatId()
#endif

class UTickableWorldSubsystem : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UTickableWorldSubsystem, UWorldSubsystem, Engine)
public:
    using UWorldSubsystem::Initialize;

    virtual void Initialize(FSubsystemCollectionBase& Collection) override {
        (void)Collection;
        USubsystem::Initialize();
    }
    virtual bool ShouldCreateSubsystem(UObject* Outer) const override {
        (void)Outer;
        return true;
    }
    virtual void OnWorldBeginPlay(UWorld& InWorld) override {
        (void)InWorld;
    }
    virtual void Tick(float DeltaTime) {
        (void)DeltaTime;
    }
    virtual bool IsTickable() const {
        return !IsGarbage();
    }
    virtual bool IsTickableInEditor() const {
        return false;
    }
    virtual bool IsTickableWhenPaused() const {
        return false;
    }
    virtual TStatId GetStatId() const {
        return TStatId{};
    }
};
