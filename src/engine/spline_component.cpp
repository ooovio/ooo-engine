#include "ue/Components/SplineComponent.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>

namespace {

static FVector EvalCubicHermitePos(const FVector& P0,
                                   const FVector& T0,
                                   const FVector& P1,
                                   const FVector& T1,
                                   double u) {
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = u3 - u2;
    return P0 * h00 + T0 * h10 + P1 * h01 + T1 * h11;
}

static FVector EvalCubicHermiteTangent(const FVector& P0,
                                       const FVector& T0,
                                       const FVector& P1,
                                       const FVector& T1,
                                       double u) {
    const double u2 = u * u;
    const double dh00 = 6.0 * u2 - 6.0 * u;
    const double dh10 = 3.0 * u2 - 4.0 * u + 1.0;
    const double dh01 = -6.0 * u2 + 6.0 * u;
    const double dh11 = 3.0 * u2 - 2.0 * u;
    return P0 * dh00 + T0 * dh10 + P1 * dh01 + T1 * dh11;
}

// 3-point Gauss-Legendre quadrature of |P'(u)| on [u0, u1] for high-accuracy arc length
static double IntegrateHermiteSegmentLength(const FVector& P0,
                                            const FVector& T0,
                                            const FVector& P1,
                                            const FVector& T1,
                                            double u0,
                                            double u1) {
    static constexpr double kNodes[3] = {
        -0.77459666924148337704,
         0.0,
         0.77459666924148337704
    };
    static constexpr double kWeights[3] = {
        0.55555555555555555556,
        0.88888888888888888889,
        0.55555555555555555556
    };

    const double mid = 0.5 * (u0 + u1);
    const double half = 0.5 * (u1 - u0);
    double sum = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double u = mid + half * kNodes[i];
        sum += kWeights[i] * EvalCubicHermiteTangent(P0, T0, P1, T1, u).Size();
    }
    return half * sum;
}

} // namespace

// ============================================================================
// USplineComponent
// ============================================================================

ooovio::Uuid7 USplineComponent::AddSplinePoint(const FVector& Pos, bool bWorldSpace) {
    const FVector localPos = bWorldSpace ? GetComponentTransform().InverseTransformPosition(Pos) : Pos;
    const float key = static_cast<float>(SplinePoints.Num());
    FSplinePoint pt(key, localPos);
    const ooovio::Uuid7 id = pt.PointId;
    SplinePoints.Add(std::move(pt));
    UpdateSpline();
    return id;
}

void USplineComponent::SetSplinePoints(const TArray<FVector>& Points, bool bWorldSpace) {
    SplinePoints.Empty();
    SplinePoints.Reserve(Points.Num());
    const FTransform compXf = GetComponentTransform();
    for (int32 i = 0; i < Points.Num(); ++i) {
        const FVector localPos = bWorldSpace ? compXf.InverseTransformPosition(Points[i]) : Points[i];
        SplinePoints.Add(FSplinePoint(static_cast<float>(i), localPos));
    }
    UpdateSpline();
}

void USplineComponent::ClearSplinePoints(bool bUpdateSpline) {
    SplinePoints.Empty();
    if (bUpdateSpline) {
        UpdateSpline();
    }
}

void USplineComponent::SetClosedLoop(bool bInClosedLoop, bool bUpdateSpline) {
    bClosedLoop = bInClosedLoop;
    if (bUpdateSpline) {
        UpdateSpline();
    }
}

FSplinePoint* USplineComponent::FindPointById(const ooovio::Uuid7& PointId) {
    if (!PointId.IsValid()) return nullptr;
    for (int32 i = 0; i < SplinePoints.Num(); ++i) {
        if (SplinePoints[i].PointId == PointId) return &SplinePoints[i];
    }
    return nullptr;
}

const FSplinePoint* USplineComponent::FindPointById(const ooovio::Uuid7& PointId) const {
    if (!PointId.IsValid()) return nullptr;
    for (int32 i = 0; i < SplinePoints.Num(); ++i) {
        if (SplinePoints[i].PointId == PointId) return &SplinePoints[i];
    }
    return nullptr;
}

int32 USplineComponent::GetNumberOfSegments() const {
    const int32 n = SplinePoints.Num();
    if (n < 2) return 0;
    return bClosedLoop ? n : (n - 1);
}

void USplineComponent::ResolveSegmentAndAlpha(float Key, int32& OutIdx0, int32& OutIdx1, double& OutAlpha) const {
    const int32 n = SplinePoints.Num();
    if (n <= 1) {
        OutIdx0 = 0;
        OutIdx1 = 0;
        OutAlpha = 0.0;
        return;
    }

    const int32 numSegs = GetNumberOfSegments();
    double k = static_cast<double>(Key);
    if (bClosedLoop) {
        const double span = static_cast<double>(numSegs);
        k = std::fmod(k, span);
        if (k < 0.0) k += span;
        int32 seg = static_cast<int32>(std::floor(k));
        if (seg >= numSegs) seg = numSegs - 1;
        OutIdx0 = seg % n;
        OutIdx1 = (seg + 1) % n;
        OutAlpha = FMath::Clamp(k - static_cast<double>(seg), 0.0, 1.0);
    } else {
        k = FMath::Clamp(k, 0.0, static_cast<double>(numSegs));
        int32 seg = static_cast<int32>(std::floor(k));
        if (seg >= numSegs) {
            seg = numSegs - 1;
            OutIdx0 = seg;
            OutIdx1 = seg + 1;
            OutAlpha = 1.0;
        } else {
            OutIdx0 = seg;
            OutIdx1 = seg + 1;
            OutAlpha = FMath::Clamp(k - static_cast<double>(seg), 0.0, 1.0);
        }
    }
}

FVector USplineComponent::EvaluatePositionLocal(float Key) const {
    const int32 n = SplinePoints.Num();
    if (n == 0) return FVector::ZeroVector;
    if (n == 1) return SplinePoints[0].Position;

    int32 i0 = 0, i1 = 0;
    double alpha = 0.0;
    ResolveSegmentAndAlpha(Key, i0, i1, alpha);

    return EvalCubicHermitePos(SplinePoints[i0].Position,
                               SplinePoints[i0].LeaveTangent,
                               SplinePoints[i1].Position,
                               SplinePoints[i1].ArriveTangent,
                               alpha);
}

FVector USplineComponent::EvaluateTangentLocal(float Key) const {
    const int32 n = SplinePoints.Num();
    if (n <= 1) return FVector::ForwardVector;

    int32 i0 = 0, i1 = 0;
    double alpha = 0.0;
    ResolveSegmentAndAlpha(Key, i0, i1, alpha);

    return EvalCubicHermiteTangent(SplinePoints[i0].Position,
                                   SplinePoints[i0].LeaveTangent,
                                   SplinePoints[i1].Position,
                                   SplinePoints[i1].ArriveTangent,
                                   alpha);
}

FVector USplineComponent::EvaluateScaleLocal(float Key) const {
    const int32 n = SplinePoints.Num();
    if (n == 0) return FVector::OneVector;
    if (n == 1) return SplinePoints[0].Scale;

    int32 i0 = 0, i1 = 0;
    double alpha = 0.0;
    ResolveSegmentAndAlpha(Key, i0, i1, alpha);

    return FMath::Lerp(SplinePoints[i0].Scale, SplinePoints[i1].Scale, alpha);
}

double USplineComponent::EvaluateRollDegLocal(float Key) const {
    const int32 n = SplinePoints.Num();
    if (n == 0) return 0.0;
    if (n == 1) return SplinePoints[0].Rotation.Roll;

    int32 i0 = 0, i1 = 0;
    double alpha = 0.0;
    ResolveSegmentAndAlpha(Key, i0, i1, alpha);

    const double r0 = SplinePoints[i0].Rotation.Roll;
    const double delta = FMath::FindDeltaAngleDegrees(r0, SplinePoints[i1].Rotation.Roll);
    return r0 + delta * alpha;
}

void USplineComponent::UpdateSpline() {
    ArcLengthLut_.clear();
    TotalLength_ = 0.0f;

    const int32 n = SplinePoints.Num();
    if (n == 0) return;

    for (int32 i = 0; i < n; ++i) {
        SplinePoints[i].InputKey = static_cast<float>(i);
    }

    if (n == 1) {
        SplinePoints[0].ArriveTangent = FVector::ZeroVector;
        SplinePoints[0].LeaveTangent = FVector::ZeroVector;
        ArcLengthLut_.push_back({0.0f, 0.0f});
        return;
    }

    // 1. Compute Catmull-Rom auto-tangents
    for (int32 i = 0; i < n; ++i) {
        FVector tan = FVector::ZeroVector;
        if (bClosedLoop) {
            const int32 prev = (i - 1 + n) % n;
            const int32 next = (i + 1) % n;
            tan = (SplinePoints[next].Position - SplinePoints[prev].Position) * 0.5;
        } else {
            if (i == 0) {
                if (n == 2) {
                    tan = SplinePoints[1].Position - SplinePoints[0].Position;
                } else {
                    tan = (SplinePoints[1].Position - SplinePoints[0].Position) * 1.5 -
                          (SplinePoints[2].Position - SplinePoints[0].Position) * 0.25;
                }
            } else if (i == n - 1) {
                if (n == 2) {
                    tan = SplinePoints[1].Position - SplinePoints[0].Position;
                } else {
                    tan = (SplinePoints[n - 1].Position - SplinePoints[n - 2].Position) * 1.5 -
                          (SplinePoints[n - 1].Position - SplinePoints[n - 3].Position) * 0.25;
                }
            } else {
                tan = (SplinePoints[i + 1].Position - SplinePoints[i - 1].Position) * 0.5;
            }
        }
        SplinePoints[i].ArriveTangent = tan;
        SplinePoints[i].LeaveTangent = tan;
    }

    // 2. Build dense arc-length lookup table (default 16 samples/segment)
    const int32 numSegs = GetNumberOfSegments();
    const int32 steps = std::max(4, ReparamStepsPerSegment);
    ArcLengthLut_.reserve(static_cast<size_t>(numSegs * steps + 1));

    double accumDist = 0.0;
    ArcLengthLut_.push_back({0.0f, 0.0f});

    for (int32 seg = 0; seg < numSegs; ++seg) {
        const int32 i0 = seg % n;
        const int32 i1 = (seg + 1) % n;
        const FVector& P0 = SplinePoints[i0].Position;
        const FVector& T0 = SplinePoints[i0].LeaveTangent;
        const FVector& P1 = SplinePoints[i1].Position;
        const FVector& T1 = SplinePoints[i1].ArriveTangent;

        for (int32 s = 0; s < steps; ++s) {
            const double u0 = static_cast<double>(s) / static_cast<double>(steps);
            const double u1 = static_cast<double>(s + 1) / static_cast<double>(steps);
            accumDist += IntegrateHermiteSegmentLength(P0, T0, P1, T1, u0, u1);
            const float key = static_cast<float>(static_cast<double>(seg) + u1);
            ArcLengthLut_.push_back({static_cast<float>(accumDist), key});
        }
    }

    TotalLength_ = static_cast<float>(accumDist);
}

float USplineComponent::GetInputKeyAtDistanceAlongSpline(float Distance) const {
    if (ArcLengthLut_.empty() || TotalLength_ <= 1e-6f) {
        return 0.0f;
    }

    float d = Distance;
    if (bClosedLoop) {
        if (d < 0.0f || d > TotalLength_) {
            d = std::fmod(d, TotalLength_);
            if (d < 0.0f) d += TotalLength_;
        }
    } else {
        d = FMath::Clamp(d, 0.0f, TotalLength_);
    }

    if (d <= ArcLengthLut_.front().Distance) return ArcLengthLut_.front().InputKey;
    if (d >= ArcLengthLut_.back().Distance) return ArcLengthLut_.back().InputKey;

    auto it = std::lower_bound(ArcLengthLut_.begin(), ArcLengthLut_.end(), d,
                               [](const FArcLengthSample& Sample, float TargetDist) {
                                   return Sample.Distance < TargetDist;
                               });

    if (it == ArcLengthLut_.begin()) return it->InputKey;
    if (it == ArcLengthLut_.end()) return ArcLengthLut_.back().InputKey;

    const FArcLengthSample& hi = *it;
    const FArcLengthSample& lo = *(it - 1);
    const float span = hi.Distance - lo.Distance;
    if (span <= 1e-8f) return hi.InputKey;

    const float alpha = FMath::Clamp((d - lo.Distance) / span, 0.0f, 1.0f);
    return lo.InputKey + (hi.InputKey - lo.InputKey) * alpha;
}

FVector USplineComponent::GetLocationAtSplineInputKey(float Key, bool bWorldSpace) const {
    const FVector localPos = EvaluatePositionLocal(Key);
    return bWorldSpace ? GetComponentTransform().TransformPosition(localPos) : localPos;
}

FVector USplineComponent::GetTangentAtSplineInputKey(float Key, bool bWorldSpace) const {
    const FVector localTan = EvaluateTangentLocal(Key);
    return bWorldSpace ? GetComponentTransform().TransformVector(localTan) : localTan;
}

FVector USplineComponent::GetLocationAtDistanceAlongSpline(float Distance, bool bWorldSpace) const {
    const float key = GetInputKeyAtDistanceAlongSpline(Distance);
    return GetLocationAtSplineInputKey(key, bWorldSpace);
}

FVector USplineComponent::GetTangentAtDistanceAlongSpline(float Distance, bool bWorldSpace) const {
    const float key = GetInputKeyAtDistanceAlongSpline(Distance);
    return GetTangentAtSplineInputKey(key, bWorldSpace);
}

FTransform USplineComponent::GetTransformAtDistanceAlongSpline(float Distance, bool bWorldSpace) const {
    const float key = GetInputKeyAtDistanceAlongSpline(Distance);
    const FVector localPos = EvaluatePositionLocal(key);
    const FVector localTan = EvaluateTangentLocal(key);
    const FVector localScale = EvaluateScaleLocal(key);

    const FVector forward = localTan.GetSafeNormal(1e-8, FVector::ForwardVector);
    FVector upRef = DefaultUpVector.GetSafeNormal(1e-8, FVector::UpVector);
    if (std::fabs(FVector::DotProduct(forward, upRef)) > 0.999) {
        upRef = (std::fabs(forward.Y) < 0.9) ? FVector::RightVector : FVector::ForwardVector;
    }

    FQuat localRot = FRotationMatrix::MakeFromXZ(forward, upRef).ToQuat();
    const double rollDeg = EvaluateRollDegLocal(key);
    if (std::fabs(rollDeg) > 1e-6) {
        const FQuat rollQ(forward, FMath::DegreesToRadians(rollDeg));
        localRot = (rollQ * localRot).GetNormalized();
    }

    const FTransform localXf(localRot, localPos, localScale);
    return bWorldSpace ? (localXf * GetComponentTransform()) : localXf;
}

float USplineComponent::FindInputKeyClosestToWorldLocation(const FVector& WorldLocation) const {
    const int32 numSegs = GetNumberOfSegments();
    if (numSegs <= 0) return 0.0f;

    const FVector localTarget = GetComponentTransform().InverseTransformPosition(WorldLocation);
    const int32 samplesPerSeg = std::max(16, ReparamStepsPerSegment);

    double bestKey = 0.0;
    double bestDistSq = std::numeric_limits<double>::max();
    double bestLo = 0.0;
    double bestHi = 1.0;

    // Coarse search across all segments
    for (int32 seg = 0; seg < numSegs; ++seg) {
        for (int32 s = 0; s <= samplesPerSeg; ++s) {
            const double k = static_cast<double>(seg) +
                             static_cast<double>(s) / static_cast<double>(samplesPerSeg);
            const double d2 = (EvaluatePositionLocal(static_cast<float>(k)) - localTarget).SizeSquared();
            if (d2 < bestDistSq) {
                bestDistSq = d2;
                bestKey = k;
                const double step = 1.0 / static_cast<double>(samplesPerSeg);
                bestLo = std::max(static_cast<double>(seg), k - step);
                bestHi = std::min(static_cast<double>(seg + 1), k + step);
            }
        }
    }

    // Golden-section refinement within the winning segment bracket
    static constexpr double kInvPhi = 0.6180339887498948482;
    double a = bestLo;
    double b = bestHi;
    double c = b - (b - a) * kInvPhi;
    double d = a + (b - a) * kInvPhi;
    double fc = (EvaluatePositionLocal(static_cast<float>(c)) - localTarget).SizeSquared();
    double fd = (EvaluatePositionLocal(static_cast<float>(d)) - localTarget).SizeSquared();

    for (int iter = 0; iter < 24; ++iter) {
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - (b - a) * kInvPhi;
            fc = (EvaluatePositionLocal(static_cast<float>(c)) - localTarget).SizeSquared();
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + (b - a) * kInvPhi;
            fd = (EvaluatePositionLocal(static_cast<float>(d)) - localTarget).SizeSquared();
        }
    }

    const double refinedKey = 0.5 * (a + b);
    const double refinedDistSq = (EvaluatePositionLocal(static_cast<float>(refinedKey)) - localTarget).SizeSquared();
    return static_cast<float>((refinedDistSq <= bestDistSq) ? refinedKey : bestKey);
}

// ============================================================================
// USplineMeshComponent
// ============================================================================

void USplineMeshComponent::SetStaticMesh(UStaticMesh* Mesh) {
    SourceMesh = Mesh;
    if (Mesh) {
        for (int32 i = 0; i < Mesh->StaticMaterials.Num(); ++i) {
            if (Mesh->StaticMaterials[i].MaterialInterface) {
                SetMaterial(i, Mesh->StaticMaterials[i].MaterialInterface);
            }
        }
    }
}

void USplineMeshComponent::SetStartAndEnd(const FVector& SPos,
                                          const FVector& STan,
                                          const FVector& EPos,
                                          const FVector& ETan) {
    StartPos = SPos;
    StartTangent = STan;
    EndPos = EPos;
    EndTangent = ETan;
}

void USplineMeshComponent::RebuildSplineMesh(bool bCreateCollision) {
    ClearAllMeshSections();

    if (!SourceMesh || !SourceMesh->GetRenderData() || SourceMesh->GetRenderData()->LODResources.IsEmpty()) {
        return;
    }

    const FStaticMeshLODResources& lod = SourceMesh->GetRenderData()->LODResources[0];
    const int32 numVerts = lod.Positions.Num();
    if (numVerts <= 0 || lod.Indices.Num() < 3) {
        return;
    }

    // Compute source mesh X-axis extent for normalized parameter t in [0, 1]
    double minX = std::numeric_limits<double>::max();
    double maxX = std::numeric_limits<double>::lowest();
    for (int32 i = 0; i < numVerts; ++i) {
        const double x = static_cast<double>(lod.Positions[i].X);
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
    }
    const double spanX = maxX - minX;

    const FVector fallbackForward = (EndPos - StartPos).GetSafeNormal(1e-8, FVector::ForwardVector);
    const FVector baseUp = SplineUpDir.GetSafeNormal(1e-8, FVector::UpVector);

    // Pre-deform all source vertices along the Cubic Hermite curve
    TArray<FVector> deformedPos;
    TArray<FVector> deformedNormals;
    TArray<FVector2D> deformedUVs;
    TArray<FColor> deformedColors;
    TArray<FProcMeshTangent> deformedTangents;
    deformedPos.SetNum(numVerts);
    deformedNormals.SetNum(numVerts);
    deformedUVs.SetNum(numVerts);
    deformedColors.SetNum(numVerts);
    deformedTangents.SetNum(numVerts);

    const auto& srcColors = lod.VertexBuffers.ColorVertexBuffer.Colors;

    for (int32 i = 0; i < numVerts; ++i) {
        const FVector3f& sp = lod.Positions[i];
        const double t = (spanX > 1e-6)
            ? FMath::Clamp((static_cast<double>(sp.X) - minX) / spanX, 0.0, 1.0)
            : 0.5;

        const FVector curvePos = EvalCubicHermitePos(StartPos, StartTangent, EndPos, EndTangent, t);
        const FVector curveTan = EvalCubicHermiteTangent(StartPos, StartTangent, EndPos, EndTangent, t);
        const FVector xAxis = curveTan.GetSafeNormal(1e-8, fallbackForward);

        FVector upRef = baseUp;
        if (std::fabs(FVector::DotProduct(xAxis, upRef)) > 0.999) {
            upRef = (std::fabs(xAxis.Y) < 0.9) ? FVector::RightVector : FVector::ForwardVector;
        }
        const FVector yAxis = FVector::CrossProduct(upRef, xAxis).GetSafeNormal(1e-8, FVector::RightVector);
        const FVector zAxis = FVector::CrossProduct(xAxis, yAxis).GetSafeNormal(1e-8, FVector::UpVector);

        // Interpolate twist roll (radians) and cross-section scale
        const double rollRad = static_cast<double>(StartRoll) +
                               (static_cast<double>(EndRoll) - static_cast<double>(StartRoll)) * t;
        const double cr = std::cos(rollRad);
        const double sr = std::sin(rollRad);
        const FVector yRot = yAxis * cr + zAxis * sr;
        const FVector zRot = zAxis * cr - yAxis * sr;

        const double scaleY = StartScale.X + (EndScale.X - StartScale.X) * t;
        const double scaleZ = StartScale.Y + (EndScale.Y - StartScale.Y) * t;

        const double localY = static_cast<double>(sp.Y) * scaleY;
        const double localZ = static_cast<double>(sp.Z) * scaleZ;
        deformedPos[i] = curvePos + yRot * localY + zRot * localZ;

        // Transform normal via inverse-transpose of local cross-section scale
        const FVector srcN = lod.Normals.IsValidIndex(i)
            ? FVector(lod.Normals[i])
            : FVector::UpVector;
        const double invSY = (std::fabs(scaleY) > 1e-6) ? (1.0 / scaleY) : 1.0;
        const double invSZ = (std::fabs(scaleZ) > 1e-6) ? (1.0 / scaleZ) : 1.0;
        deformedNormals[i] = (xAxis * srcN.X + yRot * (srcN.Y * invSY) + zRot * (srcN.Z * invSZ))
            .GetSafeNormal(1e-8, zRot);

        const FVector srcT = lod.Tangents.IsValidIndex(i)
            ? FVector(lod.Tangents[i])
            : FVector::ForwardVector;
        const FVector defT = (xAxis * srcT.X + yRot * (srcT.Y * scaleY) + zRot * (srcT.Z * scaleZ))
            .GetSafeNormal(1e-8, xAxis);
        deformedTangents[i] = FProcMeshTangent(defT, false);

        deformedUVs[i] = lod.UVs.IsValidIndex(i) ? FVector2D(lod.UVs[i]) : FVector2D::ZeroVector;
        deformedColors[i] = srcColors.IsValidIndex(i) ? srcColors[i] : FColor::White;
    }

    if (lod.Sections.Num() <= 1) {
        TArray<int32> triangles;
        triangles.Reserve(lod.Indices.Num());
        for (int32 k = 0; k < lod.Indices.Num(); ++k) {
            triangles.Add(static_cast<int32>(lod.Indices[k]));
        }
        CreateMeshSection(0,
                          deformedPos,
                          triangles,
                          deformedNormals,
                          deformedUVs,
                          deformedColors,
                          deformedTangents,
                          bCreateCollision);
        const int32 matIdx = lod.Sections.IsEmpty() ? 0 : static_cast<int32>(lod.Sections[0].MaterialIndex);
        if (UMaterialInterface* mat = SourceMesh->GetMaterial(matIdx)) {
            SetMaterial(0, mat);
        }
        return;
    }

    // Multi-section static mesh: emit one deformed procedural mesh section per source section
    for (int32 secIdx = 0; secIdx < lod.Sections.Num(); ++secIdx) {
        const FMeshSectionRange& range = lod.Sections[secIdx];
        const uint32 endIdx = std::min<uint32>(range.FirstIndex + range.IndexCount,
                                               static_cast<uint32>(lod.Indices.Num()));
        if (endIdx <= range.FirstIndex + 2) continue;

        TArray<FVector> secVerts;
        TArray<FVector> secNormals;
        TArray<FVector2D> secUVs;
        TArray<FColor> secColors;
        TArray<FProcMeshTangent> secTangents;
        TArray<int32> secTris;
        std::unordered_map<uint32, int32> remap;

        secTris.Reserve(static_cast<int32>(endIdx - range.FirstIndex));
        for (uint32 k = range.FirstIndex; k < endIdx; ++k) {
            const uint32 srcIdx = lod.Indices[static_cast<int32>(k)];
            if (static_cast<int32>(srcIdx) >= numVerts) continue;

            auto it = remap.find(srcIdx);
            int32 localIdx = 0;
            if (it == remap.end()) {
                localIdx = secVerts.Num();
                remap.emplace(srcIdx, localIdx);
                const int32 si = static_cast<int32>(srcIdx);
                secVerts.Add(deformedPos[si]);
                secNormals.Add(deformedNormals[si]);
                secUVs.Add(deformedUVs[si]);
                secColors.Add(deformedColors[si]);
                secTangents.Add(deformedTangents[si]);
            } else {
                localIdx = it->second;
            }
            secTris.Add(localIdx);
        }

        CreateMeshSection(secIdx,
                          secVerts,
                          secTris,
                          secNormals,
                          secUVs,
                          secColors,
                          secTangents,
                          bCreateCollision);
        if (UMaterialInterface* mat = SourceMesh->GetMaterial(static_cast<int32>(range.MaterialIndex))) {
            SetMaterial(secIdx, mat);
        }
    }
}
