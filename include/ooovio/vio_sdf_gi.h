#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/bvh.h"
#include "ue/CoreMinimal.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ooovio {

// ============================================================================
// FVioGlobalSDF — 3D Voxel Signed Distance Field built in parallel from BVH
// Provides distance-field soft shadows (DFSS) and ambient occlusion (DFAO).
// ============================================================================
class FVioGlobalSDF {
public:
    FVioGlobalSDF();

    const Uuid7& VolumeId() const { return volume_id_; }
    bool IsBuilt() const { return built_; }

    // Bake 3D signed distance field covering [bounds_min, bounds_max] using VioJobs ParallelFor
    void BuildFromCollisionWorld(const CollisionWorld& world,
                                 const FVector& bounds_min,
                                 const FVector& bounds_max,
                                 int res_x = 32, int res_y = 32, int res_z = 16);

    // Trilinearly interpolated signed distance (cm; positive outside, negative inside)
    float SampleDistance(const FVector& world_pos) const;

    // Smooth distance-field soft shadow factor in [0..1] via sphere-tracing
    float TraceSoftShadow(const FVector& origin, const FVector& unit_dir,
                          float max_dist_cm, float k_softness = 8.0f) const;

    // Cone-marched Distance Field Ambient Occlusion (DFAO) in [0..1]
    float ComputeDFAO(const FVector& world_pos, const FVector& unit_normal,
                      float max_dist_cm = 180.0f) const;

    int ResX() const { return rx_; }
    int ResY() const { return ry_; }
    int ResZ() const { return rz_; }
    FVector BoundsMin() const { return bounds_min_; }
    FVector BoundsMax() const { return bounds_max_; }
    const std::vector<float>& Voxels() const { return voxels_; }

private:
    Uuid7 volume_id_;
    bool built_ = false;
    int rx_ = 0, ry_ = 0, rz_ = 0;
    FVector bounds_min_ = FVector::ZeroVector;
    FVector bounds_max_ = FVector::ZeroVector;
    FVector voxel_size_ = FVector(100.0, 100.0, 100.0);
    std::vector<float> voxels_;
};

// ============================================================================
// FVioIrradianceProbeGrid — World-Space L1/L2 Spherical Harmonics GI Probes
// Updated in parallel via BVH/SDF hemisphere raytracing for off-screen VioGI.
// ============================================================================
struct FVioSHIrradiance {
    // 4-band L1 Spherical Harmonics (DC + X, Y, Z directional irradiance) in linear RGB
    // Packed as 4 float4s: c[0]=(r0,g0,b0,0), c[1]=(rx,gx,bx,0), c[2]=(ry,gy,by,0), c[3]=(rz,gz,bz,0)
    float sh[4][4] = {};

    FLinearColor Evaluate(const FVector& unit_normal) const;
};

class FVioIrradianceProbeGrid {
public:
    FVioIrradianceProbeGrid();

    const Uuid7& GridId() const { return grid_id_; }
    bool IsBuilt() const { return built_; }

    void BakeFromWorld(const CollisionWorld& world,
                       const FVector& bounds_min,
                       const FVector& bounds_max,
                       int nx, int ny, int nz,
                       const FVector& sun_dir,
                       const FLinearColor& sun_color,
                       const FLinearColor& sky_color,
                       const FLinearColor& ground_albedo = FLinearColor(0.28f, 0.25f, 0.20f, 1.0f));

    FVioSHIrradiance SampleSH(const FVector& world_pos) const;
    FLinearColor SampleIrradiance(const FVector& world_pos, const FVector& unit_normal) const;

    size_t ProbeCount() const { return probes_.size(); }
    int DimX() const { return nx_; }
    int DimY() const { return ny_; }
    int DimZ() const { return nz_; }
    FVector BoundsMin() const { return bounds_min_; }
    FVector BoundsMax() const { return bounds_max_; }
    const std::vector<FVioSHIrradiance>& Probes() const { return probes_; }

private:
    Uuid7 grid_id_;
    bool built_ = false;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    FVector bounds_min_ = FVector::ZeroVector;
    FVector bounds_max_ = FVector::ZeroVector;
    std::vector<FVioSHIrradiance> probes_;
};

// ============================================================================
// FVioSparseSdfBrickGrid — Sparse 8x8x8 Brick-Allocated 3D Global SDF
// Only allocates bricks intersecting active scene geometry + narrow band.
// ============================================================================
enum class ESdfPrimitiveType : uint8_t {
    Box     = 0,
    Sphere  = 1,
    Capsule = 2
};

struct SdfPrimitiveInput {
    Uuid7             primitive_id;
    ESdfPrimitiveType type         = ESdfPrimitiveType::Box;
    FVector           center       = FVector::ZeroVector;
    FVector           half_extents = FVector(50.0, 50.0, 50.0); // Box: half-extents; Sphere: X=radius; Capsule: X=radius, Z=half_height
    FQuat             rotation     = FQuat::Identity;
    FLinearColor      albedo       = FLinearColor(0.5f, 0.5f, 0.5f, 1.0f);

    SdfPrimitiveInput() : primitive_id(Uuid7::New()) {}
};

struct FVioSparseSdfBrick {
    static constexpr int kDim        = 8;
    static constexpr int kVoxelCount = kDim * kDim * kDim; // 512

    Uuid7   brick_id;
    int32_t bx = 0, by = 0, bz = 0;
    float   sdf[8 * 8 * 8]  = {};
    FVector grad[8 * 8 * 8] = {};

    FVioSparseSdfBrick() : brick_id(Uuid7::New()) {}
};

class FVioSparseSdfBrickGrid {
public:
    FVioSparseSdfBrickGrid();

    const Uuid7& GridId() const { return grid_id_; }
    bool IsBuilt() const { return built_; }

    // Allocates only 8x8x8 bricks overlapping scene primitives + narrow_band_cm padding.
    void BuildFromScene(const std::vector<SdfPrimitiveInput>& prims,
                        float voxel_size_cm = 25.0f,
                        float narrow_band_cm = 200.0f);

    // Trilinearly interpolated signed distance (cm) inside active bricks;
    // analytical Euclidean distance to nearest active brick AABB outside active bricks.
    float SampleDistance(const FVector& world_pos, FVector* out_normal = nullptr) const;

    // Sparse sphere-trace through active bricks (skipping empty space via brick AABB distance).
    bool SphereTrace(const FVector& origin, const FVector& dir, float max_dist,
                     float& out_t, FVector& out_normal) const;

    // Evaluates nearest primitive albedo at a surface hit point.
    FLinearColor SampleAlbedo(const FVector& world_pos) const;

    size_t MemoryBytes() const;
    size_t DenseEquivalentBytes() const;
    size_t ActiveBrickCount() const { return bricks_.size(); }
    float  CompressionRatio() const;

    float VoxelSizeCm() const { return voxel_size_cm_; }
    float NarrowBandCm() const { return narrow_band_cm_; }
    FVector BoundsMin() const { return world_min_; }
    FVector BoundsMax() const { return world_max_; }
    const std::vector<FVioSparseSdfBrick>& Bricks() const { return bricks_; }

private:
    struct BrickKey {
        int32_t bx = 0, by = 0, bz = 0;
        bool operator==(const BrickKey& o) const {
            return bx == o.bx && by == o.by && bz == o.bz;
        }
    };

    struct BrickKeyHash {
        size_t operator()(const BrickKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.bx)) * 73856093ULL
                       ^ static_cast<uint64_t>(static_cast<uint32_t>(k.by)) * 19349663ULL
                       ^ static_cast<uint64_t>(static_cast<uint32_t>(k.bz)) * 83492791ULL;
            return static_cast<size_t>(h ^ (h >> 32));
        }
    };

    struct PrimBounds {
        FVector bmin = FVector::ZeroVector;
        FVector bmax = FVector::ZeroVector;
    };

    float EvalExactPrimitiveSdf(const SdfPrimitiveInput& prim, const FVector& world_pos) const;
    float EvalSceneSdf(const FVector& world_pos, const std::vector<uint32_t>* subset = nullptr) const;
    FVector EvalSceneGradient(const FVector& world_pos, const std::vector<uint32_t>* subset = nullptr) const;
    bool FetchVoxel(int32_t gx, int32_t gy, int32_t gz,
                    const FVioSparseSdfBrick& fallback,
                    float& out_sdf, FVector& out_grad) const;

    Uuid7 grid_id_;
    bool built_ = false;
    float voxel_size_cm_ = 25.0f;
    float narrow_band_cm_ = 200.0f;
    int32_t min_bx_ = 0, min_by_ = 0, min_bz_ = 0;
    int32_t max_bx_ = -1, max_by_ = -1, max_bz_ = -1;
    FVector world_min_ = FVector::ZeroVector;
    FVector world_max_ = FVector::ZeroVector;

    std::vector<FVioSparseSdfBrick> bricks_;
    std::vector<std::vector<uint32_t>> brick_prim_indices_; // primitives overlapping each brick for thin-wall exact hit refinement
    std::unordered_map<BrickKey, uint32_t, BrickKeyHash> brick_map_;
    std::vector<SdfPrimitiveInput> primitives_;
    std::vector<PrimBounds> prim_bounds_;
};

// ============================================================================
// FVioRadianceCache — Leak-Free World-Space Hashed SH Radiance Probe Cache
// Keyed by quantized (cx, cy, cz, normal_octant) with normal-dot gating and
// optional SDF visibility checks so light never leaks across thin walls.
// ============================================================================
struct FVioRadianceProbe {
    Uuid7        probe_id;
    FVector      position       = FVector::ZeroVector;
    FVector      surface_normal = FVector::UpVector;
    FLinearColor sh_l0          = FLinearColor(0.0f, 0.0f, 0.0f, 1.0f);
    FLinearColor sh_l1[3]       = {
        FLinearColor(0.0f, 0.0f, 0.0f, 1.0f),
        FLinearColor(0.0f, 0.0f, 0.0f, 1.0f),
        FLinearColor(0.0f, 0.0f, 0.0f, 1.0f)
    };
    uint32_t     update_frame   = 0;
    float        confidence     = 0.0f;

    FVioRadianceProbe() : probe_id(Uuid7::New()) {}
};

struct FVioRadianceSurfaceSample {
    FVector      position = FVector::ZeroVector;
    FVector      normal   = FVector::UpVector;
    FLinearColor albedo   = FLinearColor(0.5f, 0.5f, 0.5f, 1.0f);
};

class FVioRadianceCache {
public:
    explicit FVioRadianceCache(float cell_size_cm = 50.0f);

    const Uuid7& CacheId() const { return cache_id_; }
    float CellSizeCm() const { return cell_size_cm_; }
    size_t ProbeCount() const { return probes_.size(); }
    const std::vector<FVioRadianceProbe>& Probes() const { return probes_; }
    void Clear();

    // Inserts a new probe or temporally blends into an existing probe matching (cx, cy, cz, normal_octant).
    void InsertOrUpdateProbe(const FVector& pos,
                             const FVector& normal,
                             const FLinearColor& sh_l0,
                             const FLinearColor sh_l1[3],
                             uint32_t frame,
                             float blend_alpha = 0.25f);

    // Queries leak-free diffuse irradiance at (pos, normal) using normal-dot gating and optional SDF ray visibility.
    FLinearColor QueryIrradiance(const FVector& pos,
                                 const FVector& normal,
                                 const FVioSparseSdfBrickGrid* sdf_visibility = nullptr) const;

    // Traces hemisphere bounce rays against FVioSparseSdfBrickGrid + direct sun/sky and populates cache probes.
    uint32_t TraceAndPopulateProbes(const FVioSparseSdfBrickGrid& sdf_grid,
                                    const std::vector<FVioRadianceSurfaceSample>& surface_samples,
                                    const FVector& sun_dir,
                                    const FLinearColor& sun_color,
                                    const FLinearColor& sky_color,
                                    uint32_t frame = 1,
                                    int rays_per_probe = 16,
                                    float max_trace_dist_cm = 4000.0f,
                                    float blend_alpha = 1.0f);

private:
    struct ProbeKey {
        int32_t cx = 0, cy = 0, cz = 0;
        uint8_t normal_octant = 0;
        bool operator==(const ProbeKey& o) const {
            return cx == o.cx && cy == o.cy && cz == o.cz && normal_octant == o.normal_octant;
        }
    };

    struct ProbeKeyHash {
        size_t operator()(const ProbeKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.cx)) * 73856093ULL
                       ^ static_cast<uint64_t>(static_cast<uint32_t>(k.cy)) * 19349663ULL
                       ^ static_cast<uint64_t>(static_cast<uint32_t>(k.cz)) * 83492791ULL
                       ^ (static_cast<uint64_t>(k.normal_octant) * 0x9E3779B185EBCA87ULL);
            return static_cast<size_t>(h ^ (h >> 32));
        }
    };

    struct CellKey {
        int32_t cx = 0, cy = 0, cz = 0;
        bool operator==(const CellKey& o) const {
            return cx == o.cx && cy == o.cy && cz == o.cz;
        }
    };

    struct CellKeyHash {
        size_t operator()(const CellKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.cx)) * 73856093ULL
                       ^ static_cast<uint64_t>(static_cast<uint32_t>(k.cy)) * 19349663ULL
                       ^ static_cast<uint64_t>(static_cast<uint32_t>(k.cz)) * 83492791ULL;
            return static_cast<size_t>(h ^ (h >> 32));
        }
    };

    static uint8_t QuantizeNormalOctant(const FVector& unit_normal);
    CellKey QuantizeCell(const FVector& pos) const;

    Uuid7 cache_id_;
    float cell_size_cm_ = 50.0f;
    std::vector<FVioRadianceProbe> probes_;
    std::unordered_map<ProbeKey, size_t, ProbeKeyHash> probe_map_;
    std::unordered_map<CellKey, std::vector<size_t>, CellKeyHash> cell_probes_;
};

} // namespace ooovio
