#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/World.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Components/InstancedStaticMeshComponent.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

struct FVioPCGPoint {
    FTransform Transform = FTransform::Identity;
    FVector BoundsMin = FVector(-50.0, -50.0, -50.0);
    FVector BoundsMax = FVector(50.0, 50.0, 50.0);
    float Density = 1.f;
    float Steepness = 0.5f;
    FLinearColor Color = FLinearColor::White;
    uint32_t Seed = 0;
    uint64_t TagMask = 0;
};

enum class EVioPCGNodeType : uint8 {
    SurfaceSampler = 0,
    SplineSampler = 1,
    DensityNoise = 2,
    DensityFilter = 3,
    BoundsModifier = 4,
    Difference = 5,
    TransformPoints = 6,
    SelfPruning = 7,
    StaticMeshSpawner = 8
};

struct FVioPCGNode {
    ooovio::Uuid7 NodeId = ooovio::Uuid7::New();
    EVioPCGNodeType Type = EVioPCGNodeType::SurfaceSampler;
    FString DebugLabel;

    // Shared deterministic PRNG / noise seed
    uint32_t Seed = 1337u;

    // SurfaceSampler & BoundsModifier bounds
    // For SurfaceSampler: world-space sampling volume [BoundsMin, BoundsMax].
    // For BoundsModifier: if BoundsMin != ZeroVector || BoundsMax != ZeroVector, sets explicit
    // point bounds scaled by BoundsScale; otherwise scales existing point bounds by BoundsScale.
    FVector BoundsMin = FVector::ZeroVector;
    FVector BoundsMax = FVector::ZeroVector;
    FVector BoundsScale = FVector::OneVector;

    // SurfaceSampler parameters
    double GridSpacingCm = 100.0;
    float MaxSlopeDegrees = 45.f;
    float JitterRatio = 0.f;
    ECollisionChannel TraceChannel = ECC_WorldStatic;
    bool bAlignToSurfaceNormal = true;

    // SplineSampler parameters
    std::vector<FVector> ControlPoints;
    double SampleSpacingCm = 100.0;
    bool bClosedLoop = false;
    bool bAlignToTangent = true;

    // DensityNoise parameters
    double NoiseScale = 0.005;
    int32 Octaves = 3;
    float Persistence = 0.5f;
    float Lacunarity = 2.0f;
    bool bMultiplyExistingDensity = true;

    // DensityFilter parameters
    float MinDensity = 0.25f;
    float MaxDensity = 1.0f;
    bool bInvertFilter = false;

    // Difference parameters
    std::vector<FBox> ExclusionBoxes;
    std::vector<std::pair<FVector, double>> ExclusionSpheres;

    // TransformPoints parameters
    FVector OffsetMin = FVector::ZeroVector;
    FVector OffsetMax = FVector::ZeroVector;
    FRotator RotationMin = FRotator::ZeroRotator;
    FRotator RotationMax = FRotator::ZeroRotator;
    FVector ScaleMin = FVector::OneVector;
    FVector ScaleMax = FVector::OneVector;
    bool bUniformScale = true;

    // SelfPruning parameters
    double MinDistanceCm = 50.0;

    // StaticMeshSpawner parameters
    UStaticMesh* Mesh = nullptr;
    UMaterialInterface* OverrideMaterial = nullptr;
};

struct FVioPCGEdge {
    ooovio::Uuid7 FromId;
    ooovio::Uuid7 ToId;
    int32 Pin = 0;
};

class UVioPCGGraph : public UObject {
    OOOVIO_DECLARE_CLASS(UVioPCGGraph, UObject, VioPCG)
public:
    bool bUseArm64Jit = true;
    mutable uint64_t LastJitPointsProcessed = 0;
    mutable double LastEvalTimeMs = 0.0;

    ooovio::Uuid7 AddNode(const FVioPCGNode& Node);
    FVioPCGNode* FindNode(const ooovio::Uuid7& NodeId);
    const FVioPCGNode* FindNode(const ooovio::Uuid7& NodeId) const;
    bool RemoveNode(const ooovio::Uuid7& NodeId);

    bool Connect(const ooovio::Uuid7& FromId, const ooovio::Uuid7& ToId, int32 Pin = 0);
    void Clear();

    size_t GetNodeCount() const { return Nodes_.size(); }
    size_t GetEdgeCount() const { return Edges_.size(); }

    // Evaluates the DAG in topological order. Returns false if the graph contains a cycle.
    bool Execute(UWorld* World,
                 std::vector<FVioPCGPoint>& OutFinalPoints,
                 std::vector<UInstancedStaticMeshComponent*>* OutSpawnedISMs = nullptr) const;

    // Deterministic 3D gradient Perlin noise in [-1, 1] and fBm in [0, 1].
    static double SamplePerlin3D(double X, double Y, double Z, uint32_t Seed);
    static float SamplePerlinFbm01(const FVector& Pos, double Scale, int32 Octaves,
                                   float Persistence, float Lacunarity, uint32_t Seed);

    // Wave 8 Track 6: Benchmark native ARM64 NEON JIT PCG kernels vs scalar CPU path.
    static bool BenchmarkJitVsScalar(size_t point_count,
                                     double& out_jit_ms,
                                     double& out_scalar_ms,
                                     double& out_compile_ms);

private:
    std::vector<ooovio::Uuid7> NodeOrder_;
    std::unordered_map<ooovio::Uuid7, FVioPCGNode> Nodes_;
    std::vector<FVioPCGEdge> Edges_;
};

class UVioPCGComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UVioPCGComponent, UActorComponent, VioPCG)
public:
    UVioPCGGraph* Graph = nullptr;
    TArray<UInstancedStaticMeshComponent*> SpawnedISMs;
    size_t LastPointCount = 0;
    std::vector<FVioPCGPoint> LastPoints;

    bool Generate(UWorld* World = nullptr);
    void Cleanup();

    size_t GetLastPointCount() const { return LastPointCount; }
    int32 GetSpawnedISMCount() const { return SpawnedISMs.Num(); }
    const TArray<UInstancedStaticMeshComponent*>& GetSpawnedISMs() const { return SpawnedISMs; }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};
