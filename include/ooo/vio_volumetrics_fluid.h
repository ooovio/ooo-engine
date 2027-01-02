#pragma once

#include "ooo/uuid7.h"
#include "ooo/rhi.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <vector>

class UWorld;
class UVioClothComponent;
class UVioGroomComponent;

namespace ooo {

class CollisionWorld;
class VioPhysicsWorld;
class VioArticulatedWorld;
class FVioClothSim;

// ============================================================================
// 1. 3D Eulerian Navier-Stokes Smoke & Fire Fluid Simulation
//    (MAC Staggered Grid + V-Cycle Geometric Multigrid + Two-Way Coupling)
// ============================================================================
enum class EVioFluidPressureSolver : uint8_t {
    MultigridVCycle = 0, // Pre-allocated V-Cycle Geometric Multigrid (RB-GS + full-weight restrict + trilinear prolongate)
    RedBlackSor     = 1  // Baseline Red-Black Gauss-Seidel SOR (for benchmarking / comparison)
};

struct FVioFluidSim3DConfig {
    int nx = 32;
    int ny = 32;
    int nz = 48;
    FVector world_min = FVector(-160.0, -160.0, 0.0);
    FVector world_max = FVector(160.0, 160.0, 380.0);
    float buoyancy = 4.2f;
    float gravity_smoke = 0.35f;
    float vorticity_strength = 1.8f;
    float density_dissipation = 0.985f;
    float temp_dissipation = 0.965f;
    float velocity_dissipation = 0.992f;
    float fuel_burn_rate = 1.6f;
    int jacobi_iterations = 14; // Used when pressure_solver == RedBlackSor
    EVioFluidPressureSolver pressure_solver = EVioFluidPressureSolver::MultigridVCycle;
    int multigrid_vcycles = 2;
    int multigrid_pre_smooth = 3;
    int multigrid_post_smooth = 3;
    int multigrid_coarse_iters = 48;
    float pressure_warm_start = 0.85f;
    bool open_boundaries = true;
    float fluid_density_kg_m3 = 1.225f;
};

struct FVioFluidCouplingConfig {
    float solid_drag_coeff = 1.05f;
    float solid_lift_coeff = 0.35f;
    float pressure_force_scale = 1.0f;
    float buoyancy_force_scale = 1.0f;
    float wake_vorticity_scale = 1.25f;
    float wake_velocity_blend = 0.55f;
    float cloth_drag_scale = 1.0f;
    float cloth_pressure_scale = 1.0f;
    float cloth_feedback_scale = 0.85f;
    float groom_drag_scale = 1.0f;
    float groom_pressure_scale = 1.0f;
    float groom_feedback_scale = 0.65f;
    float max_rigid_accel_cm_s2 = 60000.0f;
    float max_cloth_accel_cm_s2 = 45000.0f;
    float max_groom_accel_cm_s2 = 35000.0f;
};

struct FVioFluidSim3DStats {
    uint64_t step_count = 0;
    float total_density = 0.0f;
    float peak_temperature = 0.0f;
    float max_divergence = 0.0f;
    float l2_divergence = 0.0f;
    float initial_max_divergence = 0.0f;
    float initial_l2_divergence = 0.0f;
    float divergence_reduction_ratio = 1.0f;
    float max_speed = 0.0f;
    float center_of_mass_z = 0.0f;
    int multigrid_levels = 0;
    uint32_t solid_voxel_count = 0;
    double last_pressure_solve_ms = 0.0;
};

class FVioFluidSim3D {
public:
    explicit FVioFluidSim3D(const FVioFluidSim3DConfig& cfg = {});

    const Uuid7& SimId() const { return sim_id_; }
    const FVioFluidSim3DConfig& Config() const { return cfg_; }
    FVioFluidSim3DConfig& MutableConfig() { return cfg_; }
    const FVioFluidSim3DStats& Stats() const { return stats_; }

    void Reset();

    // Inject spherical fire/smoke emitter source in normalized grid coordinates [0, 1]^3
    void InjectSphere(float cx, float cy, float cz, float radius_norm,
                      float density_add, float temp_add, float fuel_add,
                      float vx = 0.0f, float vy = 0.0f, float vz = 0.0f);

    // Inject radial blast explosion shockwave + hot fireball core + unburned fuel + outer soot shell
    void InjectExplosion(float cx, float cy, float cz, float radius_norm,
                         float blast_speed = 42.0f, float temp_add = 4.2f,
                         float fuel_add = 2.6f, float soot_add = 1.6f);

    // Inject world-space velocity & wake vorticity impulse into overlapping fluid voxels
    void InjectWorldVelocityImpulse(const FVector& world_pos_cm, double radius_cm,
                                    const FVector& world_dv_cm_s, float vorticity_boost = 0.0f);

    // Solid obstacle occupancy & moving solid boundary velocity (enforces exact Neumann dp/dn = 0!)
    void ClearObstacles(bool clear_persistent = false);
    void SetSolidVoxel(int x, int y, int z, bool is_solid,
                       float vx_grid = 0.0f, float vy_grid = 0.0f, float vz_grid = 0.0f,
                       bool persistent = false);
    bool IsSolidVoxel(int x, int y, int z) const;
    void RasterizeSphereObstacle(const FVector& world_center, double radius_cm,
                                 const FVector& world_vel_cm_s, bool persistent = false,
                                 float wake_vorticity_scale = 1.0f, float wake_blend = 0.5f);
    void RasterizeBoxObstacle(const FVector& world_center, const FVector& half_extents_cm,
                              const FQuat& world_rot, const FVector& world_vel_cm_s,
                              const FVector& world_ang_vel_rad_s = FVector::ZeroVector,
                              bool persistent = false,
                              float wake_vorticity_scale = 1.0f, float wake_blend = 0.5f);
    void RasterizeCapsuleObstacle(const FVector& world_p0, const FVector& world_p1,
                                  double radius_cm, const FVector& world_vel_cm_s,
                                  bool persistent = false,
                                  float wake_vorticity_scale = 1.0f, float wake_blend = 0.5f);

    // Advance one Navier-Stokes timestep (buoyancy + vorticity + RK2/BFECC advection + Multigrid projection)
    void Step(float dt);

    // Run standalone MAC pressure projection (Multigrid V-Cycle or Red-Black SOR) with zero heap allocations
    void ProjectVelocity(bool warm_start = true);

    // Compute exact MAC face-velocity divergence L2 and max norms across all fluid voxels
    float ComputeDivergenceNorms(float& out_max_div) const;

    // Max |u_face - u_solid| normal velocity residual on all fluid-solid obstacle interfaces (0 = exact Neumann)
    float ComputeSolidBoundaryResidual() const;

    // World-space coordinate & field queries (cm and cm/s)
    bool WorldToGrid(const FVector& world_pos_cm, float& gx, float& gy, float& gz) const;
    FVector GridToWorld(float gx, float gy, float gz) const;
    FVector GridToWorldVelocity(float vx_g, float vy_g, float vz_g) const;
    FVector WorldToGridVelocity(const FVector& vel_cm_s) const;
    FVector SampleVelocityWorldCmS(const FVector& world_pos_cm) const;
    FVector SamplePressureGradientWorld(const FVector& world_pos_cm) const;
    FVector SampleVorticityWorld(const FVector& world_pos_cm) const;
    float SamplePressureAtWorld(const FVector& world_pos_cm) const;
    float SampleTemperatureAtWorld(const FVector& world_pos_cm) const;
    float SampleDensityAtWorld(const FVector& world_pos_cm) const;

    int MultigridLevelCount() const { return static_cast<int>(mg_levels_.size()); }

    // True Two-Way Reciprocal Coupling (Solid/Cloth/Groom <-> Fluid)
    void InjectRigidBodiesToFluid(const VioPhysicsWorld& world, const FVioFluidCouplingConfig& cfg = {});
    void InjectRigidBodiesToFluid(const VioArticulatedWorld& world, const FVioFluidCouplingConfig& cfg = {});
    void ApplyFluidForcesToRigidBodies(VioPhysicsWorld& world, float dt, const FVioFluidCouplingConfig& cfg = {}) const;
    void ApplyFluidForcesToRigidBodies(VioArticulatedWorld& world, float dt, const FVioFluidCouplingConfig& cfg = {}) const;

    void CoupleRigidBodies(VioPhysicsWorld& world, float dt, const FVioFluidCouplingConfig& cfg = {});
    void CoupleRigidBodies(VioArticulatedWorld& world, float dt, const FVioFluidCouplingConfig& cfg = {});

    void InjectClothToFluid(const FVioClothSim& cloth, float dt, const FVioFluidCouplingConfig& cfg = {});
    void ApplyFluidForcesToCloth(FVioClothSim& cloth, float dt, const FVioFluidCouplingConfig& cfg = {}) const;
    void CoupleCloth(FVioClothSim& cloth, float dt, const FVioFluidCouplingConfig& cfg = {});

    void InjectGroomToFluid(const UVioGroomComponent& groom, float dt, const FVioFluidCouplingConfig& cfg = {});
    void ApplyFluidForcesToGroom(UVioGroomComponent& groom, float dt, const FVioFluidCouplingConfig& cfg = {}) const;
    void CoupleGroom(UVioGroomComponent& groom, float dt, const FVioFluidCouplingConfig& cfg = {});

    // Unified two-way coupled timestep:
    //   1. Rasterize rigid bodies + cloth + groom into fluid obstacles & wake vorticity
    //   2. Step 3D Navier-Stokes with V-Cycle Multigrid pressure solve (exact solid Neumann BCs)
    //   3. Apply aerodynamic drag, lift, shockwave pressure gradient, and thermal buoyancy to targets
    //   4. Advance coupled rigid bodies, cloth, and groom by dt
    void StepCoupled(float dt,
                     VioPhysicsWorld* physics_world = nullptr,
                     VioArticulatedWorld* articulated_world = nullptr,
                     const std::vector<FVioClothSim*>& cloth_sims = {},
                     const std::vector<UVioGroomComponent*>& groom_comps = {},
                     const CollisionWorld* static_world = nullptr,
                     const FVioFluidCouplingConfig& cfg = {});

    // Convenience UWorld two-way coupled step (PhysicsSim + ArticulatedPhysics + UVioClothComponent + UVioGroomComponent)
    void StepCoupledWorld(UWorld& world, float dt, const FVioFluidCouplingConfig& cfg = {});

    // Pack RGBA32F volume [density, temperature, fuel, speed] for GPU 3D texture upload
    void PackVolumeRGBA32F(std::vector<float>& out_rgba) const;

    // Build GPU uniform block matching Metal 3 fluid3d_raymarch_fs
    GpuFluidVolumeUniforms MakeGpuUniforms(float density_scale = 2.6f, float fire_intensity = 6.5f) const;

private:
    struct MultigridLevel {
        int nx = 0;
        int ny = 0;
        int nz = 0;
        float hx = 1.0f;
        float hy = 1.0f;
        float hz = 1.0f;
        float h_ref = 1.0f;
        float wx = 1.0f;
        float wy = 1.0f;
        float wz = 1.0f;
        bool is_isotropic = true;
        bool has_solids = false;
        std::vector<float> p;
        std::vector<float> rhs;
        std::vector<float> res;
        std::vector<uint8_t> solid;
        std::vector<float> diag;
        std::vector<float> inv_diag;
    };

    size_t Idx(int x, int y, int z) const;
    size_t UIdx(int x, int y, int z) const;
    size_t VIdx(int x, int y, int z) const;
    size_t WIdx(int x, int y, int z) const;

    float SampleTrilinear(const std::vector<float>& field, float x, float y, float z) const;
    float SampleUFace(float gx, float gy, float gz) const;
    float SampleVFace(float gx, float gy, float gz) const;
    float SampleWFace(float gx, float gy, float gz) const;
    void SyncCellVelocityFromFaces();
    void EnforceSolidFaceVelocities();
    void BuildMultigridHierarchy();
    void RebuildMultigridOperators();
    void SmoothRedBlackGS(int level_idx, int iterations, float omega);
    void ComputeResidual(int level_idx);
    void RestrictResidual(int fine_idx, int coarse_idx);
    void ProlongateAndAdd(int coarse_idx, int fine_idx);
    void VCycle(int level_idx);
    void InjectWakeShell(int x, int y, int z, const FVector& normal,
                         const FVector& solid_vel_grid,
                         float wake_vorticity_scale, float wake_blend);

    Uuid7 sim_id_;
    FVioFluidSim3DConfig cfg_;
    FVioFluidSim3DStats stats_{};
    float last_dt_ = 1.0f / 60.0f;

    // Staggered MAC face velocity buffers (pre-allocated, zero per-step heap allocations)
    std::vector<float> u_face_, v_face_, w_face_;
    std::vector<float> u_tmp_, v_tmp_, w_tmp_;

    // Cell-centered velocity, scalars, vorticity, pressure
    std::vector<float> vx_, vy_, vz_;
    std::vector<float> density_, density_tmp_;
    std::vector<float> temp_, temp_tmp_;
    std::vector<float> fuel_, fuel_tmp_;
    std::vector<float> div_;
    std::vector<float> curl_x_, curl_y_, curl_z_, curl_mag_;

    // Solid obstacle occupancy & moving solid boundary velocity (grid units)
    std::vector<uint8_t> solid_;
    std::vector<uint8_t> solid_persistent_;
    std::vector<float> solid_vx_, solid_vy_, solid_vz_;
    bool solid_dirty_ = true;

    // Pre-allocated V-Cycle Geometric Multigrid hierarchy (zero per-step heap allocations)
    std::vector<MultigridLevel> mg_levels_;
    bool built_open_boundaries_ = true;
    FVector built_world_min_ = FVector::ZeroVector;
    FVector built_world_max_ = FVector::ZeroVector;

    // Pre-allocated coupling scratch lists (zero per-step heap allocations in StepCoupledWorld)
    std::vector<FVioClothSim*> coupled_cloths_scratch_;
    std::vector<UVioClothComponent*> coupled_cloth_comps_scratch_;
    std::vector<UVioGroomComponent*> coupled_grooms_scratch_;
};

// ============================================================================
// 2. Tessendorf Phillips-Spectrum 2D FFT Ocean + Buoyancy Coupling
// ============================================================================
struct FVioOceanFftConfig {
    int grid_size = 64;             // Power of two (64 or 128)
    float patch_size_cm = 4000.0f;  // Tileable ocean patch size in cm (40m)
    float wind_speed_mps = 14.0f;   // Wind speed in m/s
    float wind_dir_x = 0.85f;
    float wind_dir_y = 0.52f;
    float amplitude = 0.00045f;     // Phillips spectrum scale
    float choppiness = 1.15f;       // Horizontal Gerstner/Tessendorf choppiness lambda
    float foam_threshold = 0.35f;   // Jacobian fold threshold for whitecaps
    uint32_t seed = 1337u;
};

struct FVioOceanSample {
    float height_cm = 0.0f;
    float disp_x_cm = 0.0f;
    float disp_y_cm = 0.0f;
    FVector normal = FVector(0.0, 0.0, 1.0);
    float foam = 0.0f;              // [0, 1] whitecap crest folding foam
};

class FVioOceanFftSim {
public:
    explicit FVioOceanFftSim(const FVioOceanFftConfig& cfg = {});

    const Uuid7& OceanId() const { return ocean_id_; }
    const FVioOceanFftConfig& Config() const { return cfg_; }
    float CurrentTime() const { return time_s_; }

    // Evaluate Phillips spectrum at time_s and run exact 2D radix-2 FFT for height, chop, slope, Jacobian
    void Step(float time_s);

    // Bilinear world-space query for buoyancy coupling with rigid-body hulls/crates
    FVioOceanSample SampleAtWorld(double world_x_cm, double world_y_cm, double sea_level_z_cm = 0.0) const;

    // Build a displaced 3D GpuVertex mesh over [-half_extent, +half_extent] with vertex-color foam
    void BuildDisplacedOceanMesh(float half_extent_cm, float sea_level_z_cm, int mesh_res,
                                 std::vector<GpuVertex>& out_verts,
                                 std::vector<uint32_t>& out_indices) const;

    // Pack RGBA8 crest/foam + normal visualization texture for GPU material sampling
    void PackSurfaceTextureRGBA8(std::vector<uint8_t>& out_rgba) const;

    // Build GPU compute params for live Metal 3 / Vulkan 1.3 ocean spectrum parity
    GpuOceanComputeParams MakeGpuParams() const;

    float MaxWaveHeightCm() const { return max_height_cm_; }
    float MaxFoam() const { return max_foam_; }

private:
    void InitPhillipsSpectrum();
    static void Fft1DInPlace(float* re, float* im, size_t n, bool inverse);
    static void Fft1D(std::vector<float>& re, std::vector<float>& im, bool inverse);
    static void Fft2D(int n, std::vector<float>& re, std::vector<float>& im, bool inverse,
                      std::vector<float>& col_re, std::vector<float>& col_im);

    Uuid7 ocean_id_;
    FVioOceanFftConfig cfg_;
    float time_s_ = 0.0f;
    float max_height_cm_ = 0.0f;
    float max_foam_ = 0.0f;

    std::vector<float> h0_re_, h0_im_;
    std::vector<float> h0_conj_re_, h0_conj_im_;
    std::vector<float> omega_;

    std::vector<float> height_cm_;
    std::vector<float> disp_x_cm_;
    std::vector<float> disp_y_cm_;
    std::vector<float> grad_x_;
    std::vector<float> grad_y_;
    std::vector<float> foam_;

    // Pre-allocated scratch buffers for zero-allocation packed complex 2D FFT (3x FFT instead of 5x!)
    std::vector<float> fft_h_re_, fft_h_im_;
    std::vector<float> fft_dxy_re_, fft_dxy_im_;
    std::vector<float> fft_sxy_re_, fft_sxy_im_;
    std::vector<float> fft_col_re_, fft_col_im_;
};

// ============================================================================
// 3. 3D Perlin-Worley Volumetric Cloud Field & Terrain Shadow Transmittance
// ============================================================================
struct FVioVolumetricCloudConfig {
    float base_altitude_cm = 120000.0f;   // 1.2 km
    float top_altitude_cm = 320000.0f;    // 3.2 km
    float coverage = 0.56f;               // [0, 1] cloud coverage
    float density_scale = 0.00018f;
    float silver_lining_g = 0.78f;        // Forward Henyey-Greenstein lobe
    float back_scatter_g = -0.25f;
    float wind_speed_cm_s = 1400.0f;
    float shadow_strength = 0.72f;
    float time_s = 0.0f;
};

class FVioVolumetricCloudField {
public:
    explicit FVioVolumetricCloudField(const FVioVolumetricCloudConfig& cfg = {});

    const Uuid7& FieldId() const { return field_id_; }
    const FVioVolumetricCloudConfig& Config() const { return cfg_; }
    void SetConfig(const FVioVolumetricCloudConfig& cfg) { cfg_ = cfg; }

    // Procedural tileable 3D Perlin-Worley cloud shape volume [res^3] in [0, 1]
    static void GeneratePerlinWorleyVolume3D(int res, std::vector<float>& out_density);

    // Analytical cloud shadow transmittance [0.15, 1.0] projected onto world terrain along sun_dir
    float EvaluateCloudShadow(const FVector& world_pos_cm, const FVector& sun_dir) const;

    GpuCloudUniforms MakeGpuUniforms(bool enabled = true) const;

private:
    Uuid7 field_id_;
    FVioVolumetricCloudConfig cfg_;
};

} // namespace ooo
