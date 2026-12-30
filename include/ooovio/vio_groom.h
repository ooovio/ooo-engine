#pragma once

#include "Engine/World.h"
#include "ooovio/uuid7.h"

#include <cstdint>
#include <vector>

struct FVioHairStrand {
    std::vector<FVector3f> points;
    std::vector<FVector3f> prev_points;
    float root_radius = 0.35f;
    float tip_radius = 0.08f;
    FLinearColor root_color = FLinearColor(0.08f, 0.05f, 0.03f, 1.0f);
    FLinearColor tip_color = FLinearColor(0.28f, 0.19f, 0.12f, 1.0f);
};

class UVioGroomAsset : public UObject {
    OOOVIO_DECLARE_CLASS(UVioGroomAsset, UObject, VioGroom)
public:
    ooovio::Uuid7 GroomId;
    std::vector<FVioHairStrand> Strands;

    UVioGroomAsset() : GroomId(ooovio::Uuid7::New()) {}

    // Generates a realistic dome-distributed set of procedural hair strands for testing & live demos.
    void GenerateProceduralGroom(int strand_count, int points_per_strand,
                                 float length_cm, float crown_radius_cm);

    FBox ComputeBounds() const;
    int32 GetStrandCount() const { return static_cast<int32>(Strands.size()); }
};

class UVioGroomComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(UVioGroomComponent, UPrimitiveComponent, VioGroom)
public:
    UVioGroomAsset* GroomAsset = nullptr;
    std::vector<FVioHairStrand> SimStrands;
    FVector Gravity = FVector(0.0, 0.0, -980.0); // cm/s^2
    float Damping = 0.96f;
    float Stiffness = 0.22f;
    int ConstraintIterations = 3;
    uint64 GeometryRevision = 0;

    UVioGroomComponent();

    void SetGroomAsset(UVioGroomAsset* InAsset);
    UVioGroomAsset* GetGroomAsset() const { return GroomAsset; }
    const std::vector<FVioHairStrand>& GetSimulatedStrands() const { return SimStrands; }

    // Verlet hair dynamics step with gravity, wind turbulence, rest-shape stiffness,
    // segment length constraints, and root vertex 0 pinning.
    void TickGroom(float dt, const FVector& wind_cm_s = FVector::ZeroVector);

    // Builds camera-facing strand ribbon geometry (positions, unit strand tangents, UVs, colors, indices).
    void BuildStrandRibbonGeometry(const FVector& cam_pos,
                                   std::vector<FVector3f>& out_pos,
                                   std::vector<FVector3f>& out_tan,
                                   std::vector<FVector2f>& out_uv,
                                   std::vector<FColor>& out_col,
                                   std::vector<uint32>& out_idx) const;

    virtual void UpdateBounds() override;

    const std::vector<std::vector<FVector3f>>& GetRestPositions() const { return RestPositions_; }
    const std::vector<std::vector<float>>& GetRestSegmentLengths() const { return RestSegmentLengths_; }
    float& SimTimeRef() { return SimTime_; }

private:
    std::vector<std::vector<FVector3f>> RestPositions_;
    std::vector<std::vector<float>> RestSegmentLengths_;
    float SimTime_ = 0.0f;
};
