#pragma once

#include "Engine/World.h"
#include "ooo/uuid7.h"

#include <cstdint>
#include <functional>
#include <vector>

enum class EVioGroomRadiusSpace : uint8_t {
    LocalSpace = 0, // root_radius / tip_radius are in component-local cm (scales with component transform)
    WorldSpace = 1, // root_radius / tip_radius are in constant world-space cm
};

struct FVioHairStrand {
    std::vector<FVector3f> points;
    std::vector<FVector3f> prev_points;
    // Cross-section radii interpreted in UVioGroomComponent::RadiusSpace (default LocalSpace, cm).
    float root_radius = 0.35f;
    float tip_radius = 0.08f;
    FLinearColor root_color = FLinearColor(0.08f, 0.05f, 0.03f, 1.0f);
    FLinearColor tip_color = FLinearColor(0.28f, 0.19f, 0.12f, 1.0f);
};

class UVioGroomAsset : public UObject {
    OOO_DECLARE_CLASS(UVioGroomAsset, UObject, VioGroom)
public:
    ooo::Uuid7 GroomId;
    std::vector<FVioHairStrand> Strands;

    UVioGroomAsset() : GroomId(ooo::Uuid7::New()) {}

    // Generates a realistic dome-distributed set of procedural hair strands for testing & live demos.
    void GenerateProceduralGroom(int strand_count, int points_per_strand,
                                 float length_cm, float crown_radius_cm);

    FBox ComputeBounds() const;
    int32 GetStrandCount() const { return static_cast<int32>(Strands.size()); }
};

class UVioGroomComponent : public UPrimitiveComponent {
    OOO_DECLARE_CLASS(UVioGroomComponent, UPrimitiveComponent, VioGroom)
public:
    UVioGroomAsset* GroomAsset = nullptr;
    std::vector<FVioHairStrand> SimStrands;
    FVector Gravity = FVector(0.0, 0.0, -980.0); // cm/s^2
    FVector WindVelocity = FVector(45.0, 18.0, 0.0);
    float Damping = 0.96f;
    float Stiffness = 0.22f;
    int ConstraintIterations = 3;
    EVioGroomRadiusSpace RadiusSpace = EVioGroomRadiusSpace::LocalSpace;
    uint64 GeometryRevision = 0;
    bool bSimulateInWorldTick = true;
    uint64_t CpuStateRevision = 1;
    uint64_t SimStepRevision = 0;
    uint64_t LastMeshSyncRevision = 0;
    mutable bool bGpuStatePendingSync = false;
    mutable std::function<void()> PendingGpuSyncFn;

    UVioGroomComponent();

    void SyncFromGpuIfNeeded() const {
        if (bGpuStatePendingSync && PendingGpuSyncFn) {
            auto fn = std::move(PendingGpuSyncFn);
            PendingGpuSyncFn = nullptr;
            bGpuStatePendingSync = false;
            fn();
        }
    }

    void SetGroomAsset(UVioGroomAsset* InAsset);
    UVioGroomAsset* GetGroomAsset() const { return GroomAsset; }
    void SetRadiusSpace(EVioGroomRadiusSpace InRadiusSpace) {
        if (RadiusSpace == InRadiusSpace) return;
        RadiusSpace = InRadiusSpace;
        if (bGpuStatePendingSync) {
            bBoundsValid = false;
        } else {
            UpdateBounds();
        }
        MarkRenderStateDirty();
    }
    bool AreBoundsStaleForRadiusSpace() const { return LastBoundsRadiusSpace_ != RadiusSpace; }
    const std::vector<FVioHairStrand>& GetSimulatedStrands() const {
        SyncFromGpuIfNeeded();
        return SimStrands;
    }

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
    // Conservative world-space motion bounds without triggering GPU->CPU readback (Issue #141).
    FBoxSphereBounds GetConservativeBoundsNoGpuSync() const;

    const std::vector<std::vector<FVector3f>>& GetRestPositions() const { return RestPositions_; }
    const std::vector<std::vector<float>>& GetRestSegmentLengths() const { return RestSegmentLengths_; }
    float& SimTimeRef() { return SimTime_; }

private:
    std::vector<std::vector<FVector3f>> RestPositions_;
    std::vector<std::vector<float>> RestSegmentLengths_;
    FBox RestRootLocalBox_;
    float MaxStrandLengthCm_ = 0.0f;
    float MaxStrandRadiusCm_ = 0.0f;
    EVioGroomRadiusSpace LastBoundsRadiusSpace_ = EVioGroomRadiusSpace::LocalSpace;
    float SimTime_ = 0.0f;
};
