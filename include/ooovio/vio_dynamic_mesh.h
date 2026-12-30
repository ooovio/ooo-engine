#pragma once

#include "ooovio/uuid7.h"
#include "ue/ProceduralMeshComponent.h"

#include <cstdint>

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
    void ComputeSmoothNormals();
    void ComputeSplitNormals();

    // Uploads procedural buffers into UProceduralMeshComponent section 0 (render + BVH collision)
    bool CommitToRenderMesh(bool bCreateCollision = true);

    int32 GetVertexCount() const { return Positions.Num(); }
    int32 GetTriangleCount() const { return Triangles.Num() / 3; }
};
