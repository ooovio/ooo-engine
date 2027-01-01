#pragma once

#include "ooo/uuid7.h"
#include "ooo/rhi.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <vector>

namespace ooo {

// ============================================================================
// 1. 3D Eulerian Navier-Stokes Smoke & Fire Fluid Simulation
// ============================================================================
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
    int jacobi_iterations = 14;
};

struct FVioFluidSim3DStats {
    uint64_t step_count = 0;
    float total_density = 0.0f;
    float peak_temperature = 0.0f;
    float max_divergence = 0.0f;
    float max_speed = 0.0f;
    float center_of_mass_z = 0.0f;
};

class FVioFluidSim3D {
public:
    explicit FVioFluidSim3D(const FVioFluidSim3DConfig& cfg = {});

    const Uuid7& SimId() const { return sim_id_; }
    const FVioFluidSim3DConfig& Config() const { return cfg_; }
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

    // Advance one Navier-Stokes timestep (buoyancy + vorticity confinement + advection + Jacobi projection)
    void Step(float dt);

    // Pack RGBA32F volume [density, temperature, fuel, speed] for GPU 3D texture upload
    void PackVolumeRGBA32F(std::vector<float>& out_rgba) const;

    // Build GPU uniform block matching Metal 3 fluid3d_raymarch_fs
    GpuFluidVolumeUniforms MakeGpuUniforms(float density_scale = 2.6f, float fire_intensity = 6.5f) const;

private:
    size_t Idx(int x, int y, int z) const;
    float SampleTrilinear(const std::vector<float>& field, float x, float y, float z) const;

    Uuid7 sim_id_;
    FVioFluidSim3DConfig cfg_;
    FVioFluidSim3DStats stats_{};

    std::vector<float> vx_, vy_, vz_;
    std::vector<float> vx_tmp_, vy_tmp_, vz_tmp_;
    std::vector<float> density_, density_tmp_;
    std::vector<float> temp_, temp_tmp_;
    std::vector<float> fuel_, fuel_tmp_;
    std::vector<float> div_, pressure_, pressure_tmp_;
    std::vector<float> curl_x_, curl_y_, curl_z_, curl_mag_;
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
