#pragma once

#include "ooo/bvh.h"
#include "ooo/uuid7.h"
#include "ooo/vio_physics_advanced.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/World.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace ooo {

// ============================================================================
// XPBD Cloth Simulation (Distance + Bending + Aerodynamic Drag + Colliders)
// ============================================================================

struct FVioClothSphereCollider {
    Uuid7 collider_id;
    FVector center = FVector::ZeroVector;
    double radius = 25.0;

    FVioClothSphereCollider() : collider_id(Uuid7::New()) {}
};

struct FVioClothCapsuleCollider {
    Uuid7 collider_id;
    FVector p0 = FVector::ZeroVector;
    FVector p1 = FVector(0.0, 0.0, 100.0);
    double radius = 25.0;

    FVioClothCapsuleCollider() : collider_id(Uuid7::New()) {}
};

class FVioClothSim {
public:
    Uuid7 cloth_id;
    FVector Gravity = FVector(0.0, 0.0, -980.0); // cm/s^2
    double DragCoefficient = 2.0e-6;             // 0.5 * rho_air * Cd in kg/cm^3
    double LiftCoefficient = 0.65e-6;            // Aerodynamic lift coefficient (flutter/billow ripples)
    double FrictionCoefficient = 0.35;           // Coulomb surface friction against spheres/capsules/BVH
    double StretchCompliance = 1.0e-5;           // XPBD compliance for structural/shear edges
    double BendCompliance = 5.0e-3;              // XPBD compliance for bending constraints
    double LinearDamping = 0.02;
    double ParticleMass = 0.25;
    double ClothThickness = 1.5;                 // cm collision offset
    double TurbulenceStrength = 0.0;             // cm/s turbulent wind gust amplitude
    bool EnableSelfCollision = true;             // O(N) spatial-hash non-adjacent self-collision repulsion
    int ConstraintIterations = 4;

    FVioClothSim() : cloth_id(Uuid7::New()) {}

    // Builds an nx x ny cloth grid in X-Y plane at Z = origin.Z:
    // particle(ix, iy) = origin + (ix * spacing_cm, iy * spacing_cm, 0).
    // When pin_top_row is true, row iy == 0 is pinned (inv_mass = 0).
    void CreateGrid(int nx, int ny, double spacing_cm, const FVector& origin, bool pin_top_row = true);

    void SetPin(size_t idx, bool pinned);
    bool IsPinned(size_t idx) const;
    void SetWind(const FVector& wind);
    const FVector& GetWind() const { return wind_; }
    void ApplyRadialImpulse(const FVector& origin, double radius, double strength, bool linear_falloff = true);
    void ApplyVertexImpulse(size_t idx, const FVector& impulse);
    void AddExternalVertexForce(size_t idx, const FVector& force);
    void ClearExternalVertexForces();

    Uuid7 AddSphereCollider(const FVector& center, double radius);
    void ClearSphereColliders() { sphere_colliders_.clear(); }
    Uuid7 AddCapsuleCollider(const FVector& p0, const FVector& p1, double radius);
    void ClearCapsuleColliders() { capsule_colliders_.clear(); }

    void Step(double dt, const CollisionWorld* world = nullptr, int substeps = 4);

    size_t ParticleCount() const { return positions_.size(); }
    int GridWidth() const { return grid_nx_; }
    int GridHeight() const { return grid_ny_; }
    const std::vector<FVector>& Positions() const {
        FlushPendingGpuRead();
        return positions_;
    }
    const std::vector<FVector>& PrevPositions() const {
        FlushPendingGpuRead();
        return prev_positions_;
    }
    const std::vector<FVector>& Velocities() const {
        FlushPendingGpuRead();
        return velocities_;
    }
    const std::vector<FVector>& RawPositionsNoSync() const { return positions_; }
    const std::vector<FVector>& RawPrevPositionsNoSync() const { return prev_positions_; }
    const std::vector<FVector>& RawVelocitiesNoSync() const { return velocities_; }
    const std::vector<double>& InvMasses() const { return inv_masses_; }
    const std::vector<uint32_t>& TriangleIndices() const { return tri_indices_; }
    const std::vector<FVioClothSphereCollider>& SphereColliders() const { return sphere_colliders_; }
    double SimTime() const { return sim_time_; }
    void AdvanceSimTimeOnly(double dt) { sim_time_ += dt; }
    void SetOnBeforeCpuRead(std::function<void()> cb) { on_before_cpu_read_ = std::move(cb); }
    void ClearOnBeforeCpuRead() { on_before_cpu_read_ = nullptr; }

    template <typename Fn>
    void ForEachConstraint(Fn&& fn) const {
        for (const auto& c : constraints_) {
            fn(c.i0, c.i1, static_cast<float>(c.rest_len), static_cast<float>(c.compliance));
        }
    }

    void ApplyExternalState(const std::vector<FVector>& new_pos,
                            const std::vector<FVector>& new_prev,
                            double dt) {
        const size_t n = std::min(positions_.size(), std::min(new_pos.size(), new_prev.size()));
        const double inv_dt = (dt > 1e-6) ? (1.0 / dt) : 0.0;
        for (size_t i = 0; i < n; ++i) {
            positions_[i] = new_pos[i];
            prev_positions_[i] = new_prev[i];
            velocities_[i] = (new_pos[i] - new_prev[i]) * inv_dt;
        }
        sim_time_ += dt;
    }

    void ApplyExternalStatePreserveTime(const std::vector<FVector>& new_pos,
                                        const std::vector<FVector>& new_prev,
                                        double last_dt) {
        const size_t n = std::min(positions_.size(), std::min(new_pos.size(), new_prev.size()));
        const double inv_dt = (last_dt > 1e-6) ? (1.0 / last_dt) : 0.0;
        for (size_t i = 0; i < n; ++i) {
            positions_[i] = new_pos[i];
            prev_positions_[i] = new_prev[i];
            velocities_[i] = (new_pos[i] - new_prev[i]) * inv_dt;
        }
    }

private:
    void FlushPendingGpuRead() const {
        if (on_before_cpu_read_) {
            auto fn = std::move(on_before_cpu_read_);
            on_before_cpu_read_ = nullptr;
            fn();
        }
    }

    mutable std::function<void()> on_before_cpu_read_;
    struct DistanceConstraint {
        uint32_t i0 = 0;
        uint32_t i1 = 0;
        double rest_len = 0.0;
        double compliance = 0.0;
        double lambda = 0.0;
    };

    int grid_nx_ = 0;
    int grid_ny_ = 0;
    FVector wind_ = FVector::ZeroVector;
    std::vector<FVector> positions_;
    std::vector<FVector> prev_positions_;
    std::vector<FVector> velocities_;
    std::vector<double> inv_masses_;
    std::vector<uint8_t> pinned_;
    std::vector<DistanceConstraint> constraints_;
    std::vector<uint32_t> tri_indices_;
    std::vector<FVioClothSphereCollider> sphere_colliders_;
    std::vector<FVioClothCapsuleCollider> capsule_colliders_;
    std::vector<FVector> forces_scratch_;
    std::vector<FVector> external_forces_;
    std::vector<int32_t> self_col_head_;
    std::vector<int32_t> self_col_next_;
    double sim_time_ = 0.0;
};

// ============================================================================
// Exact 3D Voronoi Half-Space Plane Clipping Fracture
// ============================================================================

struct FVioFractureChunk {
    Uuid7 chunk_id;
    std::vector<FVector> vertices;
    std::vector<uint32_t> indices;
    FVector centroid = FVector::ZeroVector;
    double volume = 0.0;
    FVioConvexHull hull;

    FVioFractureChunk() : chunk_id(Uuid7::New()) {}
};

std::vector<FVioFractureChunk> VioFractureBox(const FVector& half_extents,
                                              int num_cells,
                                              uint32_t seed = 1337u);

std::vector<FVioFractureChunk> VioFractureMesh(const std::vector<FVector>& verts,
                                               const std::vector<uint32_t>& indices,
                                               int num_cells,
                                               uint32_t seed = 1337u);

} // namespace ooo

// ============================================================================
// Raycast Suspension & Pacejka Tire Vehicle Movement Component
// ============================================================================

struct FVioWheelState {
    ooo::Uuid7 wheel_id;
    FVector local_offset = FVector::ZeroVector;
    bool is_steerable = false;
    bool is_driven = true;

    bool grounded = false;
    double suspension_compression = 0.0; // cm compressed from rest length
    double prev_compression = 0.0;
    double suspension_force = 0.0;
    double steer_angle_rad = 0.0;
    double spin_angle_rad = 0.0;
    double angular_velocity = 0.0;
    double slip_ratio = 0.0;
    double slip_angle = 0.0;
    FVector contact_point = FVector::ZeroVector;
    FVector contact_normal = FVector::UpVector;

    FVioWheelState() : wheel_id(ooo::Uuid7::New()) {}
};

class UVioVehicleMovementComponent : public UActorComponent {
    OOO_DECLARE_CLASS(UVioVehicleMovementComponent, UActorComponent, VioPhysics)
public:
    ooo::Uuid7 VehicleId;

    double SuspensionRestLength = 40.0;
    double SuspensionStiffness = 18000.0;
    double SuspensionDamping = 1400.0;
    double WheelRadius = 35.0;
    double MaxSteerDeg = 35.0;
    double EngineForce = 250000.0;
    double AntiRollStiffness = 6500.0;
    double TrackWidthCm = 170.0;
    double WheelbaseCm = 280.0;
    double PacejkaB = 10.0;
    double PacejkaC = 1.9;
    double PacejkaD = 1.15;
    double PacejkaE = 0.97;

    double BrakeForce = 300000.0;
    double ChassisMass = 1200.0;
    double YawInertia = 2.5e7; // kg*cm^2
    double DragCoeff = 0.35;
    double Gravity = -980.0;   // cm/s^2

    std::vector<FVioWheelState> Wheels;
    FVector Velocity = FVector::ZeroVector;
    double YawRate = 0.0;
    FVector ChassisPosition = FVector::ZeroVector;
    FQuat ChassisRotation = FQuat::Identity;

    double ThrottleInput = 0.0;
    double SteeringInput = 0.0;
    double BrakeInput = 0.0;

    UVioVehicleMovementComponent();

    void SetThrottle(double val) { ThrottleInput = FMath::Clamp(val, -1.0, 1.0); }
    void SetSteering(double val) { SteeringInput = FMath::Clamp(val, -1.0, 1.0); }
    void SetBrake(double val) { BrakeInput = FMath::Clamp(val, 0.0, 1.0); }

    void TickVehicle(UWorld* world, float dt);
    size_t SyncWheelBonesToSkeleton(class USkeletalMeshComponent* SkelMesh,
                                    const std::vector<FName>& WheelBoneNames) const;

    double GetSpeedCmPerSec() const { return Velocity.Size(); }
    int32 GetGroundedWheelCount() const;
};

namespace ooo {
using ::FVioWheelState;
using ::UVioVehicleMovementComponent;
} // namespace ooo
