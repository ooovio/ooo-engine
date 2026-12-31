#pragma once

#include "ooovio/uuid7.h"
#include "ue/ProceduralMeshComponent.h"

#include <cstdint>
#include <string>
#include <vector>

enum class EVioIslandElevationBand : uint8_t {
    Water = 0,
    Beach = 1,
    CoastalSlope = 2,
    MeadowPlateau = 3,
    HighlandRidge = 4
};

enum class EVioCropoutScatterKind : uint8_t {
    Tree = 0,
    Stone = 1,
    Bush = 2,
    BuildingPad = 3
};

struct FVioScatterPlacement {
    ooovio::Uuid7 placement_id;
    EVioCropoutScatterKind kind = EVioCropoutScatterKind::Tree;
    EVioIslandElevationBand band = EVioIslandElevationBand::MeadowPlateau;
    FVector local_position = FVector::ZeroVector;
    FVector local_normal = FVector::UpVector;
    double yaw_degrees = 0.0;
    double uniform_scale = 1.0;
};

struct FVioIslandScatterConfig {
    uint64_t seed = 1337ULL;
    int32 target_trees = 24;
    int32 target_stones = 16;
    int32 target_bushes = 20;
    int32 target_building_pads = 4;
    double min_spacing_tree_cm = 220.0;
    double min_spacing_stone_cm = 180.0;
    double min_spacing_bush_cm = 140.0;
    double min_spacing_building_cm = 380.0;
    double water_margin_z_cm = 8.0;
    double town_center_clear_radius_cm = 260.0;
    FVector2D town_center_local_xy = FVector2D::ZeroVector;
};

class UVioDynamicMeshComponent : public UProceduralMeshComponent {
    OOOVIO_DECLARE_CLASS(UVioDynamicMeshComponent, UProceduralMeshComponent, Engine)
public:
    ooovio::Uuid7 DynamicMeshId = ooovio::Uuid7::New();
    TArray<FVector> Positions;
    TArray<int32> Triangles;
    TArray<FVector> Normals;
    TArray<FVector2D> UVs;
    TArray<FColor> Colors;
    bool bAutoCommitOnEdit = false;
    bool bIslandWelded = false;
    int32 PrimitiveAppendCount = 0;
    int32 WeldedGridSize = 0;
    double WeldedMinX = 0.0;
    double WeldedMinY = 0.0;
    double WeldedStepX = 0.0;
    double WeldedStepY = 0.0;

    UVioDynamicMeshComponent() = default;

    void ClearDynamicMesh();

    // Geometry generation primitives (GeometryScript-compatible; OriginMode: 0=Center, 1=Base, 2=Top)
    int32 AppendBox(const FVector& HalfExtents,
                    const FTransform& Transform = FTransform::Identity,
                    const FColor& VertexColor = FColor::White,
                    int32 OriginMode = 0);
    int32 AppendCylinder(float Radius,
                         float Height,
                         int32 RadialSteps = 16,
                         const FTransform& Transform = FTransform::Identity,
                         const FColor& VertexColor = FColor::White);
    int32 AppendDisc(float Radius,
                     int32 RadialSteps = 16,
                     const FTransform& Transform = FTransform::Identity,
                     const FColor& VertexColor = FColor::White);
    int32 AppendCone(float BaseRadius,
                     float TopRadius,
                     float Height,
                     int32 RadialSteps = 16,
                     const FTransform& Transform = FTransform::Identity,
                     const FColor& VertexColor = FColor::White,
                     int32 OriginMode = 1,
                     int32 HeightSteps = 1);

    // 2D procedural displacement, subdivision, plane cut, UV projection, smoothing & normals
    void ApplyPerlinNoise2D(float Frequency, float Amplitude, float SeedOffset = 0.0f);
    void ApplyIterativeSmoothing(int32 Iterations = 2, float Alpha = 0.35f);
    void ApplySubdivision(int32 Levels = 1);
    void ApplyPlaneCut(const FVector& PlaneOrigin, const FVector& PlaneNormal, bool bFillHole = true);
    void ApplyPlanarUVProjection(const FTransform& PlaneTransform = FTransform::Identity, float Scale = 1000.0f);
    void ApplySolidifyAndElevationColor();
    void WeldAndRemeshIsland();
    bool SampleSurfaceHeightAtXY(double LocalX, double LocalY, double& OutLocalZ) const;
    bool SampleSurfaceAtXY(double LocalX, double LocalY, double& OutLocalZ, FVector& OutLocalNormal) const;
    static EVioIslandElevationBand ClassifyIslandElevationBand(double LocalZ, double NormalZ);
    std::vector<FVioScatterPlacement> GenerateElevationBandScatter(const FVioIslandScatterConfig& Config = {}) const;
    static std::string ComputeScatterLayoutHashHex(const std::vector<FVioScatterPlacement>& Placements);
    void ComputeSmoothNormals();
    void ComputeSplitNormals();

    // Uploads procedural buffers into UProceduralMeshComponent section 0 (render + BVH collision)
    bool CommitToRenderMesh(bool bCreateCollision = true);

    int32 GetVertexCount() const { return Positions.Num(); }
    int32 GetTriangleCount() const { return Triangles.Num() / 3; }
};
