#pragma once

#include "ooo/rhi.h"
#include "ooo/uuid7.h"
#include "ooo/vio_particles.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <vector>

namespace ooo {

class FVioFluidSim3D;
class VioPhysicsWorld;
class VioArticulatedWorld;

// ============================================================================
// MLS-MPM (Moving Least Squares Material Point Method — Hu et al. 2018)
// Continuum Physics Solver: Liquid, Snow, Sand/Mud, Elastic/Tearing Solid
// ============================================================================

struct FMpmMat3 {
    float m[3][3] = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f}
    };

    static FMpmMat3 Zero() {
        FMpmMat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = 0.0f;
        return r;
    }

    static FMpmMat3 Identity() { return FMpmMat3(); }

    static FMpmMat3 FromDiag(float d0, float d1, float d2) {
        FMpmMat3 r = Zero();
        r.m[0][0] = d0;
        r.m[1][1] = d1;
        r.m[2][2] = d2;
        return r;
    }

    float Trace() const { return m[0][0] + m[1][1] + m[2][2]; }

    float Det() const {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }

    FMpmMat3 Transpose() const {
        FMpmMat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[j][i];
        return r;
    }

    FMpmMat3 operator+(const FMpmMat3& o) const {
        FMpmMat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] + o.m[i][j];
        return r;
    }

    FMpmMat3 operator-(const FMpmMat3& o) const {
        FMpmMat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] - o.m[i][j];
        return r;
    }

    FMpmMat3 operator*(float s) const {
        FMpmMat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] * s;
        return r;
    }

    FMpmMat3 operator*(const FMpmMat3& o) const {
        FMpmMat3 r = Zero();
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) {
                const float aik = m[i][k];
                for (int j = 0; j < 3; ++j) r.m[i][j] += aik * o.m[k][j];
            }
        return r;
    }

    FVector3f MulVec(const FVector3f& v) const {
        return FVector3f(
            m[0][0] * v.X + m[0][1] * v.Y + m[0][2] * v.Z,
            m[1][0] * v.X + m[1][1] * v.Y + m[1][2] * v.Z,
            m[2][0] * v.X + m[2][1] * v.Y + m[2][2] * v.Z
        );
    }
};

// Orientation-preserving 3x3 SVD: F = U * diag(sigma) * V^T with det(U) = det(V) = +1
void MpmComputeSvd3x3(const FMpmMat3& F, FMpmMat3& out_U, float out_sigma[3], FMpmMat3& out_V);

enum class EVioMpmMaterial : uint8_t {
    Liquid  = 0, // Weakly compressible EOS + isotropic volume ratio J
    Snow    = 1, // Fixed-corotated hyperelasticity + Stomakhin SVD clamping & hardening
    Sand    = 2, // Hencky log-strain + Drucker-Prager yield cone (granular piles/slides)
    Elastic = 3  // Neo-Hookean hyperelasticity + optional plastic strain tearing threshold
};

struct FVioMpmMaterialParams {
    EVioMpmMaterial type = EVioMpmMaterial::Elastic;
    float density_kg_m3 = 1000.0f;
    float youngs_modulus_pa = 1.5e5f;
    float poissons_ratio = 0.30f;

    // Liquid parameters
    float bulk_modulus_pa = 2.5e5f;
    float viscosity_pa_s = 1.5f;

    // Snow parameters (Stomakhin et al. 2013)
    float snow_critical_compression = 2.5e-2f; // theta_c -> min singular value 1 - theta_c
    float snow_critical_stretch = 7.5e-3f;     // theta_s -> max singular value 1 + theta_s
    float snow_hardening = 10.0f;              // xi

    // Sand / Mud parameters (Klar et al. 2016 Drucker-Prager)
    float sand_friction_angle_deg = 32.0f;     // phi_f
    float sand_cohesion = 0.0f;                // 0 = dry sand, > 0 = wet mud/clay

    // Elastic tearing threshold (0 = pure elastic, > 0 = max principal tensile strain before damage/tear)
    float tear_strain_threshold = 0.0f;

    // Base tint for render particle / surface mesh extraction
    uint8_t base_color[4] = {200, 220, 240, 255};

    static FVioMpmMaterialParams MakeLiquid(float bulk_pa = 2.5e5f, float visc_pa_s = 1.5f);
    static FVioMpmMaterialParams MakeSnow(float youngs_pa = 1.4e5f, float theta_c = 2.5e-2f,
                                          float theta_s = 7.5e-3f, float hardening = 10.0f);
    static FVioMpmMaterialParams MakeSand(float friction_angle_deg = 32.0f, float youngs_pa = 2.0e5f,
                                          float cohesion = 0.0f);
    static FVioMpmMaterialParams MakeElastic(float youngs_pa = 1.8e5f, float poisson = 0.35f,
                                             float tear_strain = 0.0f);
};

struct FVioMpmParticle {
    FVector3f pos = FVector3f::ZeroVector;
    FVector3f vel = FVector3f::ZeroVector;
    FMpmMat3 C = FMpmMat3::Zero();      // APIC affine velocity field matrix (1/s)
    FMpmMat3 F = FMpmMat3::Identity();  // Elastic deformation gradient
    float mass = 1.0f;
    float rest_volume = 1.0f;
    float J = 1.0f;                     // det(F) / isotropic liquid volume ratio
    float Jp = 1.0f;                    // Plastic volume ratio (snow hardening)
    float damage = 0.0f;                // [0, 1] tearing damage for Elastic solids
    float plastic_strain = 0.0f;        // Accumulated plastic deformation metric
    uint16_t material_index = 0;        // Index into registered material table
    uint8_t torn = 0;                   // 1 if particle exceeded tearing threshold
    uint8_t reserved = 0;
};

enum class EVioMpmColliderType : uint8_t {
    Sphere = 0,
    Box    = 1,
    Plane  = 2
};

struct FVioMpmCollider {
    Uuid7 collider_id;
    EVioMpmColliderType type = EVioMpmColliderType::Sphere;
    FVector center = FVector::ZeroVector;
    FVector half_extents_or_normal = FVector(20.0, 20.0, 20.0);
    FQuat rotation = FQuat::Identity;
    FVector velocity = FVector::ZeroVector;
    double radius = 20.0;
    float friction = 0.45f;
    bool sticky = false;

    FVioMpmCollider() : collider_id(Uuid7::New()) {}
};

struct FVioMpmRenderParticle {
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float radius = 1.0f;
    float vel[3] = {0.0f, 0.0f, 0.0f};
    float damage = 0.0f;
    uint8_t color[4] = {255, 255, 255, 255};
    uint32_t material_type = 0;
};

struct FVioMpmSolverConfig {
    int nx = 32;
    int ny = 32;
    int nz = 32;
    FVector world_min = FVector(-100.0, -100.0, 0.0);
    FVector world_max = FVector(100.0, 100.0, 200.0);
    FVector gravity = FVector(0.0, 0.0, -980.0);
    float world_units_per_meter = 100.0f; // 100 = UE cm, 1 = meters
    float boundary_friction = 0.50f;
    bool enable_domain_boundaries = true; // Set false for free-space conservation tests
    float cfl_factor = 0.35f;
    int max_substeps = 24;
    float fluid_drag_coeff = 2.5f;
    float fluid_pressure_coupling = 1.0f;
};

struct FVioMpmStats {
    uint64_t step_count = 0;
    uint64_t substep_count = 0;
    size_t particle_count = 0;
    size_t active_grid_nodes = 0;
    double total_mass = 0.0;
    FVector total_momentum = FVector::ZeroVector;
    double kinetic_energy = 0.0;
    float min_J = 1.0f;
    float max_J = 1.0f;
    float mean_J = 1.0f;
    uint32_t torn_particles = 0;
    double last_step_ms = 0.0;
};

class FVioMpmSolver {
public:
    explicit FVioMpmSolver(const FVioMpmSolverConfig& cfg = {});

    const Uuid7& SolverId() const { return solver_id_; }
    const FVioMpmSolverConfig& Config() const { return cfg_; }
    FVioMpmSolverConfig& MutableConfig() { return cfg_; }
    const FVioMpmStats& Stats() const { return stats_; }

    void Reset();
    void ClearParticles();

    // Register a constitutive material and get its material_index
    uint16_t AddMaterial(const FVioMpmMaterialParams& mat);
    const FVioMpmMaterialParams& GetMaterial(uint16_t idx) const;

    // Spawn structured particle regions (box / sphere) with deterministic jittered sampling
    size_t SpawnBox(const FVector& box_min, const FVector& box_max,
                    uint16_t material_index, int particles_per_cell_axis = 2,
                    const FVector& initial_vel = FVector::ZeroVector,
                    uint32_t seed = 1337u);
    size_t SpawnSphere(const FVector& center, double radius,
                       uint16_t material_index, int particles_per_cell_axis = 2,
                       const FVector& initial_vel = FVector::ZeroVector,
                       uint32_t seed = 1337u);
    void AddParticle(const FVioMpmParticle& p);

    // Analytic colliders (Sphere, Box, Plane)
    Uuid7 AddSphereCollider(const FVector& center, double radius,
                            const FVector& vel = FVector::ZeroVector, float friction = 0.45f);
    Uuid7 AddBoxCollider(const FVector& center, const FVector& half_extents,
                         const FQuat& rot = FQuat::Identity,
                         const FVector& vel = FVector::ZeroVector, float friction = 0.45f);
    Uuid7 AddPlaneCollider(const FVector& point, const FVector& normal, float friction = 0.55f);
    void ClearColliders() { colliders_.clear(); }

    // Radial explosion impulse (disperses particles outward + stresses elastic/snow bonds)
    void ApplyRadialBlast(const FVector& origin_cm, double radius_cm,
                          double impulse_strength, bool linear_falloff = true);

    // Complete MLS-MPM P2G -> Grid Forces/Boundary/Rigid/Fluid Update -> G2P loop
    // Zero per-step heap allocations!
    void Step(float dt,
              int forced_substeps = 0,
              VioPhysicsWorld* physics_world = nullptr,
              VioArticulatedWorld* articulated_world = nullptr,
              FVioFluidSim3D* fluid_sim = nullptr);

    // Live particle & surface-mesh extraction for engine rendering pipelines
    void ExtractRenderParticles(FVioParticlePoolSoA& out_pool, float particle_size_cm = 0.0f) const;
    void ExtractRenderParticles(std::vector<FVioMpmRenderParticle>& out_particles) const;
    void ExtractSurfaceMesh(std::vector<GpuVertex>& out_verts,
                            std::vector<uint32_t>& out_indices,
                            float iso_threshold = 0.25f) const;

    // Diagnostics & accessors
    size_t ParticleCount() const { return particles_.size(); }
    const std::vector<FVioMpmParticle>& Particles() const { return particles_; }
    std::vector<FVioMpmParticle>& Particles() { return particles_; }
    double ComputeTotalMass() const;
    FVector ComputeTotalMomentum() const;
    FVector ComputeCenterOfMass() const;
    float CellSize() const { return dx_; }
    float CellSizeX() const { return dx_x_; }
    float CellSizeY() const { return dx_y_; }
    float CellSizeZ() const { return dx_z_; }

private:
    void SyncGridMetrics();
    void StepSubstep(float dt,
                     VioPhysicsWorld* physics_world,
                     VioArticulatedWorld* articulated_world,
                     FVioFluidSim3D* fluid_sim);
    void ComputeMaterialStress(const FVioMpmParticle& p, const FVioMpmMaterialParams& mat,
                               FMpmMat3& out_kirchhoff_stress) const;
    void ApplyPlasticity(FVioMpmParticle& p, const FVioMpmMaterialParams& mat) const;
    void ApplyColliderToGridNode(const FVector& node_pos, FVector3f& node_vel,
                                 const FVioMpmCollider& col) const;
    void UpdateStats(double step_ms);

    Uuid7 solver_id_;
    FVioMpmSolverConfig cfg_;
    FVioMpmStats stats_{};

    float dx_x_ = 1.0f;
    float dx_y_ = 1.0f;
    float dx_z_ = 1.0f;
    float inv_dx_x_ = 1.0f;
    float inv_dx_y_ = 1.0f;
    float inv_dx_z_ = 1.0f;
    float d_inv_x_ = 4.0f; // 4 / (dx_x^2) exact separable quadratic B-spline inertia inverse
    float d_inv_y_ = 4.0f;
    float d_inv_z_ = 4.0f;
    float dx_ = 1.0f;      // Geometric mean cell size for particle rendering/display
    float dx_min_ = 1.0f;  // Minimum axis cell size for conservative CFL substepping
    FVector built_world_min_ = FVector::ZeroVector;
    FVector built_world_max_ = FVector::ZeroVector;

    std::vector<FVioMpmMaterialParams> materials_;
    std::vector<FVioMpmParticle> particles_;
    std::vector<FVioMpmCollider> colliders_;

    // Pre-allocated flat grid buffers (zero per-step heap allocations)
    std::vector<float> grid_mass_;
    std::vector<float> grid_mom_x_;
    std::vector<float> grid_mom_y_;
    std::vector<float> grid_mom_z_;
    std::vector<uint32_t> active_nodes_;

    // Reusable surface-extraction scratch fields (avoids repeated multi-MB allocations)
    mutable std::vector<float> surf_phi_;
    mutable std::vector<float> surf_cr_;
    mutable std::vector<float> surf_cg_;
    mutable std::vector<float> surf_cb_;
};

} // namespace ooo
