#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/ProceduralMeshComponent.h"

#include <vector>

// ============================================================================
// Cubic Hermite / Catmull-Rom Spline Component with Arc-Length Reparameterization
// ============================================================================

struct FSplinePoint {
    ooovio::Uuid7 PointId;
    float InputKey = 0.0f;
    FVector Position = FVector::ZeroVector;
    FVector ArriveTangent = FVector::ZeroVector;
    FVector LeaveTangent = FVector::ZeroVector;
    FRotator Rotation = FRotator::ZeroRotator;
    FVector Scale = FVector::OneVector;

    FSplinePoint() : PointId(ooovio::Uuid7::New()) {}
    FSplinePoint(float InKey,
                 const FVector& InPos,
                 const FVector& InArriveTangent = FVector::ZeroVector,
                 const FVector& InLeaveTangent = FVector::ZeroVector,
                 const FRotator& InRot = FRotator::ZeroRotator,
                 const FVector& InScale = FVector::OneVector)
        : PointId(ooovio::Uuid7::New()),
          InputKey(InKey),
          Position(InPos),
          ArriveTangent(InArriveTangent),
          LeaveTangent(InLeaveTangent),
          Rotation(InRot),
          Scale(InScale) {}
};

class USplineComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(USplineComponent, USceneComponent, Engine)
public:
    ooovio::Uuid7 SplineId;
    TArray<FSplinePoint> SplinePoints;
    bool bClosedLoop = false;
    FVector DefaultUpVector = FVector::UpVector;
    int32 ReparamStepsPerSegment = 16;

    USplineComponent() : SplineId(ooovio::Uuid7::New()) {}

    ooovio::Uuid7 AddSplinePoint(const FVector& Pos, bool bWorldSpace = false);
    void SetSplinePoints(const TArray<FVector>& Points, bool bWorldSpace = false);
    void ClearSplinePoints(bool bUpdateSpline = true);
    void SetClosedLoop(bool bInClosedLoop, bool bUpdateSpline = true);
    bool IsClosedLoop() const { return bClosedLoop; }

    void UpdateSpline();

    float GetSplineLength() const { return TotalLength_; }
    int32 GetNumberOfSplinePoints() const { return SplinePoints.Num(); }

    FSplinePoint* FindPointById(const ooovio::Uuid7& PointId);
    const FSplinePoint* FindPointById(const ooovio::Uuid7& PointId) const;

    float GetInputKeyAtDistanceAlongSpline(float Distance) const;
    FVector GetLocationAtSplineInputKey(float Key, bool bWorldSpace = true) const;
    FVector GetTangentAtSplineInputKey(float Key, bool bWorldSpace = true) const;

    FVector GetLocationAtDistanceAlongSpline(float Distance, bool bWorldSpace = true) const;
    FVector GetTangentAtDistanceAlongSpline(float Distance, bool bWorldSpace = true) const;
    FTransform GetTransformAtDistanceAlongSpline(float Distance, bool bWorldSpace = true) const;

    float FindInputKeyClosestToWorldLocation(const FVector& WorldLocation) const;

private:
    struct FArcLengthSample {
        float Distance = 0.0f;
        float InputKey = 0.0f;
    };

    int32 GetNumberOfSegments() const;
    void ResolveSegmentAndAlpha(float Key, int32& OutIdx0, int32& OutIdx1, double& OutAlpha) const;
    FVector EvaluatePositionLocal(float Key) const;
    FVector EvaluateTangentLocal(float Key) const;
    FVector EvaluateScaleLocal(float Key) const;
    double EvaluateRollDegLocal(float Key) const;

    std::vector<FArcLengthSample> ArcLengthLut_;
    float TotalLength_ = 0.0f;
};

// ============================================================================
// Cubic Hermite Deformed Spline Mesh Component
// ============================================================================

class USplineMeshComponent : public UProceduralMeshComponent {
    OOOVIO_DECLARE_CLASS(USplineMeshComponent, UProceduralMeshComponent, Engine)
public:
    ooovio::Uuid7 SplineMeshId;
    FVector StartPos = FVector::ZeroVector;
    FVector StartTangent = FVector(100.0, 0.0, 0.0);
    FVector EndPos = FVector(100.0, 0.0, 0.0);
    FVector EndTangent = FVector(100.0, 0.0, 0.0);
    FVector2D StartScale = FVector2D(1.0, 1.0);
    FVector2D EndScale = FVector2D(1.0, 1.0);
    float StartRoll = 0.0f;
    float EndRoll = 0.0f;
    FVector SplineUpDir = FVector::UpVector;
    UStaticMesh* SourceMesh = nullptr;

    USplineMeshComponent() : SplineMeshId(ooovio::Uuid7::New()) {}

    void SetStaticMesh(UStaticMesh* Mesh);
    void SetStartAndEnd(const FVector& SPos,
                        const FVector& STan,
                        const FVector& EPos,
                        const FVector& ETan);
    void RebuildSplineMesh(bool bCreateCollision = true);

    virtual void GetMeshId(FString& OutMeshId) override {
        OutMeshId = FString::Printf(TEXT("SplineMesh_%s_%d"),
                                    SplineMeshId.ToString().c_str(),
                                    GetNumSections());
    }
};
