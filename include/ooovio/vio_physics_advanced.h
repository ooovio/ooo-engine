#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <vector>

namespace ooovio {

struct FVioConvexHull {
    Uuid7 hull_id;
    std::vector<FVector> vertices;
    FVector center = FVector::ZeroVector;
    double volume = 0.0;
    FVector inertia_diag = FVector::OneVector; // unit-mass local principal inertia diagonal

    FVioConvexHull() : hull_id(Uuid7::New()) {}

    FVector SupportLocal(const FVector& dir) const;

    static FVioConvexHull MakeBoxHull(const FVector& half_extents);
    static FVioConvexHull MakeTetraHull(double size);
    static FVioConvexHull MakeConvexHullFromPoints(const std::vector<FVector>& pts);
};

FVioConvexHull MakeBoxHull(const FVector& half_extents);
FVioConvexHull MakeTetraHull(double size);
FVioConvexHull MakeConvexHullFromPoints(const std::vector<FVector>& pts);

enum class EVioColliderType : uint8_t {
    Sphere     = 0,
    Box        = 1,
    Capsule    = 2,
    ConvexHull = 3
};

struct FVioColliderShape {
    EVioColliderType type = EVioColliderType::Sphere;
    double radius = 50.0;
    double half_height = 50.0; // Total half-height along local Z for Capsule
    FVector half_extents = FVector(50.0, 50.0, 50.0);
    FVioConvexHull hull;

    FVector SupportLocal(const FVector& dir) const;
    FVector SupportWorld(const FVector& dir, const FVector& pos, const FQuat& rot) const;
    FVector ComputeLocalInertiaDiag(double mass) const;
    double BoundingRadius() const;

    static FVioColliderShape MakeSphere(double r);
    static FVioColliderShape MakeBox(const FVector& half_ext);
    static FVioColliderShape MakeCapsule(double r, double half_h);
    static FVioColliderShape MakeConvexHull(const FVioConvexHull& h);
};

struct FVioContactManifold {
    bool hit = false;
    FVector normal = FVector::UpVector; // Unit normal pointing from A to B
    double penetration = 0.0;           // > 0 when overlapping
    FVector point_a = FVector::ZeroVector;
    FVector point_b = FVector::ZeroVector;
    double distance = 0.0;              // > 0 when separated, 0 when overlapping
};

// Full 3D GJK (distance + intersection) + EPA (exact penetration depth, normal A->B, contact points).
bool VioGjkEpaTest(const FVioColliderShape& a, const FTransform& xf_a,
                   const FVioColliderShape& b, const FTransform& xf_b,
                   FVioContactManifold& out);

// Swept CCD via Conservative Advancement (TOI in [0, 1]).
// out_normal is the impact surface normal on B pointing toward A.
bool VioSweepCastToi(const FVioColliderShape& a, const FTransform& start_a, const FVector& delta_a,
                     const FVioColliderShape& b, const FTransform& xf_b,
                     double& out_toi, FVector& out_point, FVector& out_normal);

} // namespace ooovio
