#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "AI/NavigationSystem.h"

#ifndef OOOVIO_FNAVLOCATION_DEFINED
#define OOOVIO_FNAVLOCATION_DEFINED
struct FNavLocation {
    FVector Location = FVector::ZeroVector;
    uint64 NodeRef = 0;

    FNavLocation() = default;
    explicit FNavLocation(const FVector& InLocation, uint64 InNodeRef = 0)
        : Location(InLocation), NodeRef(InNodeRef) {}

    operator FVector() const { return Location; }
};
#endif

struct FNavigationQueryFilter {
    float CostMultiplier = 1.0f;
};

class ANavigationData : public AActor {
    OOOVIO_DECLARE_CLASS(ANavigationData, AActor, NavigationSystem)
public:
};

struct FNavAgentProperties {
    float AgentRadius = 34.0f;
    float AgentHeight = 160.0f;
    float AgentStepHeight = 45.0f;
};
