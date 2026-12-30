#pragma once

#include "Engine/World.h"
#include "Subsystems/Subsystem.h"
#include "ooovio/uuid7.h"

#include <vector>

#ifndef OOOVIO_FNAVLOCATION_DEFINED
#define OOOVIO_FNAVLOCATION_DEFINED 1
struct FNavLocation {
    FVector Location = FVector::ZeroVector;
    uint64 NodeRef = 0;
    FNavLocation() = default;
    explicit FNavLocation(const FVector& InLoc, uint64 InRef = 0) : Location(InLoc), NodeRef(InRef) {}
    operator FVector() const { return Location; }
};
#endif

class ANavigationData;
struct FNavigationQueryFilter;

struct FNavMeshConfig {
    FVector BoundsMin = FVector(-2000.0, -2000.0, -500.0);
    FVector BoundsMax = FVector( 2000.0,  2000.0, 1000.0);
    double CellSize = 50.0;
    double AgentRadius = 34.0;
    double AgentHeight = 160.0;
    double MaxStepHeight = 45.0;
    double MaxWalkableSlopeCos = 0.7;
};

struct FNavSpan {
    double FloorZ = 0.0;
    double CeilingZ = 1e6;
    uint32 RegionId = 0;
    uint32 PolyId = 0;
    uint8 AreaFlags = 1; // 1 = walkable, 0 = dynamically blocked
    float AreaCost = 1.0f;
};

struct FNavColumn {
    std::vector<FNavSpan> Spans;
};

struct FNavPolygon {
    uint32 PolyId = 0;
    uint32 RegionId = 0;
    int32 MinGX = 0;
    int32 MinGY = 0;
    int32 MaxGX = 0;
    int32 MaxGY = 0;
    double AvgZ = 0.0;
    FVector Center = FVector::ZeroVector;
    std::vector<uint32> Neighbors;
};

struct FNavDynamicObstacle {
    ooovio::Uuid7 ObstacleId;
    FBox Bounds;
    bool bBlocksPath = true;
    float CostMultiplier = 1.0f;
};

struct FNavOffMeshLink {
    ooovio::Uuid7 LinkId;
    FVector Start = FVector::ZeroVector;
    FVector End = FVector::ZeroVector;
    bool bBidirectional = true;
    double TraversalCost = 100.0;
};

class UNavigationSystemV1 : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UNavigationSystemV1, UWorldSubsystem, NavigationSystem)
public:
    ooovio::Uuid7 NavMeshId;
    FNavMeshConfig Config;

    UNavigationSystemV1() : NavMeshId(ooovio::Uuid7::New()) {}

    void BuildNavMesh(UWorld* World, const FNavMeshConfig& InConfig = FNavMeshConfig());
    void RebuildNavMeshRegion(UWorld* World, const FBox& DirtyBounds);
    ooovio::Uuid7 AddNavLink(const FVector& Start, const FVector& End,
                             bool bBidirectional = true, double TraversalCost = 100.0);
    bool RemoveNavLink(const ooovio::Uuid7& LinkId);
    const std::vector<FNavOffMeshLink>& GetNavLinks() const { return OffMeshLinks_; }

    ooovio::Uuid7 AddDynamicObstacle(const FBox& Bounds, bool bBlocksPath = true, float CostMultiplier = 1.0f);
    bool UpdateDynamicObstacle(const ooovio::Uuid7& ObstacleId, const FBox& NewBounds);
    bool RemoveDynamicObstacle(const ooovio::Uuid7& ObstacleId);
    size_t GetDynamicObstacleCount() const { return DynamicObstacles_.size(); }

    bool IsBuilt() const { return bBuilt_ && GridWidth_ > 0 && GridHeight_ > 0; }

    bool FindPathToLocationSynchronously(UWorld* World,
                                         const FVector& Start,
                                         const FVector& End,
                                         TArray<FVector>& OutPoints);

    bool IsPointWalkable(const FVector& WorldPoint, double* OutHeightZ = nullptr) const;
    int32 GetLayerCountAt(const FVector& WorldPoint) const;
    int32 GetTotalSpanCount() const;
    int32 GetPolygonCount() const { return static_cast<int32>(Polygons_.size()); }
    const std::vector<FNavPolygon>& GetPolygons() const { return Polygons_; }
    int32 GetGridWidth() const { return GridWidth_; }
    int32 GetGridHeight() const { return GridHeight_; }
    int32 GetWalkableCellCount() const;

    static UNavigationSystemV1* GetCurrent(UWorld* World) {
        return World ? World->GetSubsystem<UNavigationSystemV1>() : nullptr;
    }
    static UNavigationSystemV1* GetNavigationSystem(UObject* WorldContextObject) {
        UWorld* W = WorldContextObject ? WorldContextObject->GetWorld() : nullptr;
        return GetCurrent(W);
    }

    bool GetRandomPointInNavigableRadius(const FVector& Origin, float Radius, FNavLocation& OutResult,
                                         ANavigationData* NavData = nullptr,
                                         TSharedPtr<const FNavigationQueryFilter> FilterClass = nullptr) const {
        (void)NavData; (void)FilterClass;
        if (IsBuilt()) {
            const double r2 = static_cast<double>(Radius) * static_cast<double>(Radius);
            std::vector<FVector> candidates;
            for (int32 gy = 0; gy < GridHeight_; ++gy) {
                for (int32 gx = 0; gx < GridWidth_; ++gx) {
                    const auto& col = ColumnAt(gx, gy);
                    for (const auto& sp : col.Spans) {
                        if (sp.AreaFlags == 0) continue;
                        FVector p = SpanToWorld(gx, gy, sp.FloorZ);
                        if ((p - Origin).SizeSquared2D() <= r2) candidates.push_back(p);
                    }
                }
            }
            if (!candidates.empty()) {
                OutResult = FNavLocation(candidates[static_cast<size_t>(FMath::Rand()) % candidates.size()]);
                return true;
            }
        }
        double angle = static_cast<double>(FMath::FRand()) * 2.0 * PI;
        double dist = std::sqrt(static_cast<double>(FMath::FRand())) * static_cast<double>(Radius);
        OutResult = FNavLocation(Origin + FVector(std::cos(angle) * dist, std::sin(angle) * dist, 0.0));
        return true;
    }

private:
    bool WorldToGrid(const FVector& WorldPos, int32& OutGX, int32& OutGY) const;
    FVector SpanToWorld(int32 GX, int32 GY, double FloorZ) const;
    bool IsValidCell(int32 GX, int32 GY) const {
        return GX >= 0 && GX < GridWidth_ && GY >= 0 && GY < GridHeight_;
    }
    const FNavColumn& ColumnAt(int32 GX, int32 GY) const {
        return Columns_[static_cast<size_t>(GY * GridWidth_ + GX)];
    }
    FNavColumn& ColumnAt(int32 GX, int32 GY) {
        return Columns_[static_cast<size_t>(GY * GridWidth_ + GX)];
    }
    void BuildColumnSpans(UWorld* World, int32 GX, int32 GY);
    void ApplyDynamicObstaclesToColumns(int32 MinGX, int32 MaxGX, int32 MinGY, int32 MaxGY);
    void RebuildPolygonsAndRegions();
    int32 FindMatchingSpanIndex(int32 GX, int32 GY, double TargetZ, double MaxVerticalDiff) const;
    bool FindNearestWalkableSpan(const FVector& WorldPos, int32 MaxSearchRadius,
                                 int32& OutGX, int32& OutGY, int32& OutSpanIdx) const;
    bool CanStepBetweenSpans(int32 AX, int32 AY, int32 ASpan,
                             int32 BX, int32 BY, int32 BSpan) const;
    bool HasClearLineOfSight(UWorld* World, const FVector& A, const FVector& B) const;

    bool bBuilt_ = false;
    int32 GridWidth_ = 0;
    int32 GridHeight_ = 0;
    std::vector<FNavColumn> Columns_;
    std::vector<FNavPolygon> Polygons_;
    std::vector<FNavDynamicObstacle> DynamicObstacles_;
    std::vector<FNavOffMeshLink> OffMeshLinks_;
};

class ANavLinkProxy : public AActor {
    OOOVIO_DECLARE_CLASS(ANavLinkProxy, AActor, NavigationSystem)
public:
    FVector PointLinkStart = FVector::ZeroVector;
    FVector PointLinkEnd = FVector(200.0, 0.0, 0.0);
    bool bSmartLinkIsRelevant = true;
    bool bBidirectional = true;
    double TraversalCost = 100.0;
    ooovio::Uuid7 RegisteredLinkId;

    virtual void BeginPlay() override {
        Super::BeginPlay();
        if (bSmartLinkIsRelevant) {
            if (auto* nav = UNavigationSystemV1::GetCurrent(GetWorld())) {
                const FVector origin = GetActorLocation();
                RegisteredLinkId = nav->AddNavLink(origin + PointLinkStart, origin + PointLinkEnd,
                                                   bBidirectional, TraversalCost);
            }
        }
    }

    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override {
        if (RegisteredLinkId.IsValid()) {
            if (auto* nav = UNavigationSystemV1::GetCurrent(GetWorld())) {
                nav->RemoveNavLink(RegisteredLinkId);
            }
            RegisteredLinkId = ooovio::Uuid7::Nil();
        }
        Super::EndPlay(EndPlayReason);
    }
};
