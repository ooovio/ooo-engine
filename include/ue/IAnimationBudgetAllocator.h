#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#include <memory>
#include <unordered_map>

class USkeletalMeshComponentBudgeted;

struct FAnimationBudgetAllocatorParameters {
    float BudgetInMs = 1.0f;
    float MinQuality = 0.0f;
    int32 MaxTickRate = 10;
    float WorkUnitSmoothingSpeed = 5.0f;
    float AlwaysTickFalloffAggression = 0.8f;
    float InterpolationFalloffAggression = 0.4f;
    int32 InterpolationMaxRate = 6;
    int32 MaxInterpolatedComponents = 16;
    float InterpolationTickMultiplier = 0.75f;
    float InitialEstimatedWorkUnitTimeMs = 0.08f;
    int32 MaxTickedOffsreenComponents = 4;
    int32 StateChangeThrottleInFrames = 30;
    float BudgetFactorBeforeReducedWork = 1.5f;
    float BudgetFactorBeforeReducedWorkEpsilon = 0.25f;
    float BudgetPressureSmoothingSpeed = 3.0f;
    int32 ReducedWorkThrottleMinInFrames = 2;
    int32 ReducedWorkThrottleMaxInFrames = 20;
    float BudgetFactorBeforeAggressiveReducedWork = 2.0f;
    int32 ReducedWorkThrottleMaxPerFrame = 4;
    float BudgetPressureBeforeEmergencyReducedWork = 2.5f;
    float AutoCalculatedSignificanceMaxDistanceSqr = 90000000.0f;
    float AutoCalculatedSignificanceMaxDistance = 30000.0f;
};

class IAnimationBudgetAllocator {
public:
    virtual ~IAnimationBudgetAllocator() = default;

    static IAnimationBudgetAllocator* Get(UWorld* World);

    virtual void RegisterComponent(USkeletalMeshComponentBudgeted* InComponent) = 0;
    virtual void UnregisterComponent(USkeletalMeshComponentBudgeted* InComponent) = 0;
    virtual void Update(float DeltaSeconds) = 0;
    virtual void SetEnabled(bool bInEnabled) = 0;
    virtual bool GetEnabled() const = 0;
    virtual void SetParameters(const FAnimationBudgetAllocatorParameters& InParameters) = 0;
    virtual void SetComponentSignificance(USkeletalMeshComponentBudgeted* Component,
                                          float Significance,
                                          bool bNeverSkip = false,
                                          bool bTickEvenIfNotRendered = false,
                                          bool bAllowReducedWork = true,
                                          bool bForceInterpolate = false) = 0;
};

class FAnimationBudgetAllocator : public IAnimationBudgetAllocator {
public:
    struct FComponentBudgetState {
        USkeletalMeshComponentBudgeted* Component = nullptr;
        float Significance = 1.0f;
        bool bNeverSkip = false;
        bool bTickEvenIfNotRendered = false;
        bool bAllowReducedWork = true;
        bool bForceInterpolate = false;
    };

    virtual void RegisterComponent(USkeletalMeshComponentBudgeted* InComponent) override {
        if (!InComponent) return;
        FComponentBudgetState State;
        State.Component = InComponent;
        Components_[InComponent] = State;
    }

    virtual void UnregisterComponent(USkeletalMeshComponentBudgeted* InComponent) override {
        if (!InComponent) return;
        Components_.erase(InComponent);
    }

    virtual void Update(float DeltaSeconds) override {
        (void)DeltaSeconds;
    }

    virtual void SetEnabled(bool bInEnabled) override { bEnabled_ = bInEnabled; }
    virtual bool GetEnabled() const override { return bEnabled_; }

    virtual void SetParameters(const FAnimationBudgetAllocatorParameters& InParameters) override {
        Params_ = InParameters;
    }

    virtual void SetComponentSignificance(USkeletalMeshComponentBudgeted* Component,
                                          float Significance,
                                          bool bNeverSkip = false,
                                          bool bTickEvenIfNotRendered = false,
                                          bool bAllowReducedWork = true,
                                          bool bForceInterpolate = false) override {
        if (!Component) return;
        auto& State = Components_[Component];
        State.Component = Component;
        State.Significance = Significance;
        State.bNeverSkip = bNeverSkip;
        State.bTickEvenIfNotRendered = bTickEvenIfNotRendered;
        State.bAllowReducedWork = bAllowReducedWork;
        State.bForceInterpolate = bForceInterpolate;
    }

private:
    bool bEnabled_ = false;
    FAnimationBudgetAllocatorParameters Params_;
    std::unordered_map<USkeletalMeshComponentBudgeted*, FComponentBudgetState> Components_;
};

inline IAnimationBudgetAllocator* IAnimationBudgetAllocator::Get(UWorld* World) {
    if (!World) return nullptr;
    static std::unordered_map<ooovio::Uuid7, std::unique_ptr<FAnimationBudgetAllocator>> Allocators;
    const ooovio::Uuid7 WorldId = World->GetObjectId();
    auto& Ptr = Allocators[WorldId];
    if (!Ptr) {
        Ptr = std::make_unique<FAnimationBudgetAllocator>();
    }
    return Ptr.get();
}
