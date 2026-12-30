#include "ooovio/vio_sdf_gi.h"
#include "ooovio/job_system.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace ooovio {
namespace {

static const std::unordered_set<const void*> kNoIgnore;

// 14 well-distributed unit directions (6 cardinal + 8 diagonal octants) for fast BVH SDF estimation
static const FVector kSdfDirs[14] = {
    FVector( 1.0,  0.0,  0.0), FVector(-1.0,  0.0,  0.0),
    FVector( 0.0,  1.0,  0.0), FVector( 0.0, -1.0,  0.0),
    FVector( 0.0,  0.0,  1.0), FVector( 0.0,  0.0, -1.0),
    FVector( 0.57735027,  0.57735027,  0.57735027),
    FVector(-0.57735027,  0.57735027,  0.57735027),
    FVector( 0.57735027, -0.57735027,  0.57735027),
    FVector(-0.57735027, -0.57735027,  0.57735027),
    FVector( 0.57735027,  0.57735027, -0.57735027),
    FVector(-0.57735027,  0.57735027, -0.57735027),
    FVector( 0.57735027, -0.57735027, -0.57735027),
    FVector(-0.57735027, -0.57735027, -0.57735027),
};

// Fibonacci sphere generator for probe hemisphere/sphere tracing
static FVector FibonacciSphereDir(int index, int count) {
    constexpr double kGoldenAngle = 2.39996322972865332;
    double y = 1.0 - (static_cast<double>(index) + 0.5) * (2.0 / static_cast<double>(count));
    double r = std::sqrt(std::max(0.0, 1.0 - y * y));
    double theta = kGoldenAngle * static_cast<double>(index);
    return FVector(std::cos(theta) * r, std::sin(theta) * r, y).GetSafeNormal();
}

} // namespace

// ============================================================================
// FVioGlobalSDF
// ============================================================================
FVioGlobalSDF::FVioGlobalSDF() : volume_id_(Uuid7::New()) {}

void FVioGlobalSDF::BuildFromCollisionWorld(const CollisionWorld& world,
                                            const FVector& bounds_min,
                                            const FVector& bounds_max,
                                            int res_x, int res_y, int res_z) {
    rx_ = std::max(2, res_x);
    ry_ = std::max(2, res_y);
    rz_ = std::max(2, res_z);
    bounds_min_ = bounds_min;
    bounds_max_ = FVector(std::max(bounds_min.X + 1.0, bounds_max.X),
                          std::max(bounds_min.Y + 1.0, bounds_max.Y),
                          std::max(bounds_min.Z + 1.0, bounds_max.Z));
    FVector span = bounds_max_ - bounds_min_;
    voxel_size_ = FVector(span.X / static_cast<double>(rx_),
                          span.Y / static_cast<double>(ry_),
                          span.Z / static_cast<double>(rz_));

    const size_t total = static_cast<size_t>(rx_) * static_cast<size_t>(ry_) * static_cast<size_t>(rz_);
    const float max_probe = static_cast<float>(std::min(span.Size() * 0.5, 1200.0));
    voxels_.assign(total, max_probe);

    const uint32_t mask = 0xFFFFFFFFu;
    JobSystem::Get().ParallelFor(static_cast<size_t>(rz_), 1, [&](size_t z_begin, size_t z_end) {
        for (size_t iz = z_begin; iz < z_end; ++iz) {
            double wz = bounds_min_.Z + (static_cast<double>(iz) + 0.5) * voxel_size_.Z;
            for (int iy = 0; iy < ry_; ++iy) {
                double wy = bounds_min_.Y + (static_cast<double>(iy) + 0.5) * voxel_size_.Y;
                for (int ix = 0; ix < rx_; ++ix) {
                    double wx = bounds_min_.X + (static_cast<double>(ix) + 0.5) * voxel_size_.X;
                    FVector p(wx, wy, wz);

                    float min_d = max_probe;
                    int back_hits = 0;
                    int total_hits = 0;
                    for (int d = 0; d < 14; ++d) {
                        BVHRayHit rh;
                        if (world.LineTraceSingle(p, p + kSdfDirs[d] * static_cast<double>(max_probe),
                                                  mask, kNoIgnore, kNoIgnore, rh) && rh.hit) {
                            ++total_hits;
                            if (static_cast<float>(rh.distance) < min_d) {
                                min_d = static_cast<float>(rh.distance);
                            }
                            if (FVector::DotProduct(kSdfDirs[d], rh.impact_normal) > 0.0) {
                                ++back_hits;
                            }
                        }
                    }
                    // If majority of surrounding hits are backfaces, voxel is inside solid geometry
                    float signed_d = (total_hits >= 4 && back_hits * 2 > total_hits) ? -min_d : min_d;
                    size_t idx = (iz * static_cast<size_t>(ry_) + static_cast<size_t>(iy)) * static_cast<size_t>(rx_) +
                                 static_cast<size_t>(ix);
                    voxels_[idx] = signed_d;
                }
            }
        }
    });

    built_ = true;
}

float FVioGlobalSDF::SampleDistance(const FVector& world_pos) const {
    if (!built_ || voxels_.empty()) return 1e4f;
    FVector rel = world_pos - bounds_min_;
    double fx = rel.X / voxel_size_.X - 0.5;
    double fy = rel.Y / voxel_size_.Y - 0.5;
    double fz = rel.Z / voxel_size_.Z - 0.5;

    int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, rx_ - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ry_ - 1);
    int z0 = std::clamp(static_cast<int>(std::floor(fz)), 0, rz_ - 1);
    int x1 = std::min(x0 + 1, rx_ - 1);
    int y1 = std::min(y0 + 1, ry_ - 1);
    int z1 = std::min(z0 + 1, rz_ - 1);

    float tx = static_cast<float>(std::clamp(fx - std::floor(fx), 0.0, 1.0));
    float ty = static_cast<float>(std::clamp(fy - std::floor(fy), 0.0, 1.0));
    float tz = static_cast<float>(std::clamp(fz - std::floor(fz), 0.0, 1.0));

    auto at = [&](int x, int y, int z) -> float {
        return voxels_[(static_cast<size_t>(z) * static_cast<size_t>(ry_) + static_cast<size_t>(y)) *
                           static_cast<size_t>(rx_) + static_cast<size_t>(x)];
    };

    float c00 = at(x0, y0, z0) * (1.0f - tx) + at(x1, y0, z0) * tx;
    float c10 = at(x0, y1, z0) * (1.0f - tx) + at(x1, y1, z0) * tx;
    float c01 = at(x0, y0, z1) * (1.0f - tx) + at(x1, y0, z1) * tx;
    float c11 = at(x0, y1, z1) * (1.0f - tx) + at(x1, y1, z1) * tx;
    float c0 = c00 * (1.0f - ty) + c10 * ty;
    float c1 = c01 * (1.0f - ty) + c11 * ty;
    return c0 * (1.0f - tz) + c1 * tz;
}

float FVioGlobalSDF::TraceSoftShadow(const FVector& origin, const FVector& unit_dir,
                                     float max_dist_cm, float k_softness) const {
    if (!built_) return 1.0f;
    const float min_step = static_cast<float>(std::min({voxel_size_.X, voxel_size_.Y, voxel_size_.Z})) * 0.25f;
    float t = std::max(8.0f, min_step);
    float res = 1.0f;
    for (int i = 0; i < 32 && t < max_dist_cm; ++i) {
        float h = SampleDistance(origin + unit_dir * static_cast<double>(t));
        if (h < 1.0f) return 0.0f;
        res = std::min(res, k_softness * h / std::max(t, 1.0f));
        t += std::max(h, min_step);
    }
    return std::clamp(res, 0.0f, 1.0f);
}

float FVioGlobalSDF::ComputeDFAO(const FVector& world_pos, const FVector& unit_normal,
                                 float max_dist_cm) const {
    if (!built_) return 1.0f;
    float occ = 0.0f;
    float weight = 0.5f;
    for (int i = 1; i <= 4; ++i) {
        float dist = (max_dist_cm * 0.25f) * static_cast<float>(i);
        float sd = SampleDistance(world_pos + unit_normal * static_cast<double>(dist));
        float delta = std::max(0.0f, dist - sd);
        occ += weight * (delta / std::max(dist, 1.0f));
        weight *= 0.5f;
    }
    return std::clamp(1.0f - occ * 1.4f, 0.15f, 1.0f);
}

// ============================================================================
// FVioIrradianceProbeGrid
// ============================================================================
FLinearColor FVioSHIrradiance::Evaluate(const FVector& unit_normal) const {
    const float nx = static_cast<float>(unit_normal.X);
    const float ny = static_cast<float>(unit_normal.Y);
    const float nz = static_cast<float>(unit_normal.Z);
    // L1 Irradiance reconstruction (Ramamoorthi & Hanrahan cosine lobe)
    float r = sh[0][0] + sh[1][0] * nx + sh[2][0] * ny + sh[3][0] * nz;
    float g = sh[0][1] + sh[1][1] * nx + sh[2][1] * ny + sh[3][1] * nz;
    float b = sh[0][2] + sh[1][2] * nx + sh[2][2] * ny + sh[3][2] * nz;
    return FLinearColor(std::max(0.0f, r), std::max(0.0f, g), std::max(0.0f, b), 1.0f);
}

FVioIrradianceProbeGrid::FVioIrradianceProbeGrid() : grid_id_(Uuid7::New()) {}

void FVioIrradianceProbeGrid::BakeFromWorld(const CollisionWorld& world,
                                            const FVector& bounds_min,
                                            const FVector& bounds_max,
                                            int nx, int ny, int nz,
                                            const FVector& sun_dir,
                                            const FLinearColor& sun_color,
                                            const FLinearColor& sky_color,
                                            const FLinearColor& ground_albedo) {
    nx_ = std::max(1, nx);
    ny_ = std::max(1, ny);
    nz_ = std::max(1, nz);
    bounds_min_ = bounds_min;
    bounds_max_ = bounds_max;
    const size_t total = static_cast<size_t>(nx_) * static_cast<size_t>(ny_) * static_cast<size_t>(nz_);
    probes_.assign(total, FVioSHIrradiance{});

    const FVector sun_unit = sun_dir.GetSafeNormal(SMALL_NUMBER, FVector(0.4, 0.4, 0.8));
    constexpr int kRays = 24;
    const float inv_rays = 1.0f / static_cast<float>(kRays);
    const double max_ray_cm = 4000.0;
    const uint32_t mask = 0xFFFFFFFFu;

    JobSystem::Get().ParallelFor(total, 1, [&](size_t begin, size_t end) {
        for (size_t idx = begin; idx < end; ++idx) {
            int iz = static_cast<int>(idx / static_cast<size_t>(nx_ * ny_));
            int rem = static_cast<int>(idx % static_cast<size_t>(nx_ * ny_));
            int iy = rem / nx_;
            int ix = rem % nx_;

            auto coord = [](double lo, double hi, int i, int n) -> double {
                if (n <= 1) return 0.5 * (lo + hi);
                return lo + (hi - lo) * (static_cast<double>(i) / static_cast<double>(n - 1));
            };
            FVector pos(coord(bounds_min_.X, bounds_max_.X, ix, nx_),
                        coord(bounds_min_.Y, bounds_max_.Y, iy, ny_),
                        coord(bounds_min_.Z, bounds_max_.Z, iz, nz_));

            FVioSHIrradiance sh{};
            int sky_hits = 0;
            for (int r = 0; r < kRays; ++r) {
                FVector dir = FibonacciSphereDir(r, kRays);
                BVHRayHit rh;
                FLinearColor rad;
                if (world.LineTraceSingle(pos, pos + dir * max_ray_cm, mask, kNoIgnore, kNoIgnore, rh) && rh.hit) {
                    // Hit surface: evaluate single-bounce diffuse radiance from sun + sky
                    float ndl = static_cast<float>(std::max(0.0, FVector::DotProduct(rh.impact_normal, sun_unit)));
                    bool in_shadow = false;
                    if (ndl > 0.01f) {
                        in_shadow = world.LineTraceTest(rh.impact_point + rh.impact_normal * 4.0,
                                                        rh.impact_point + sun_unit * 4000.0,
                                                        mask, kNoIgnore, kNoIgnore);
                    }
                    float sun_vis = in_shadow ? 0.08f : 1.0f;
                    rad.R = ground_albedo.R * (sun_color.R * ndl * sun_vis + sky_color.R * 0.25f);
                    rad.G = ground_albedo.G * (sun_color.G * ndl * sun_vis + sky_color.G * 0.25f);
                    rad.B = ground_albedo.B * (sun_color.B * ndl * sun_vis + sky_color.B * 0.25f);
                } else {
                    // Escaped to sky
                    ++sky_hits;
                    float up = static_cast<float>(std::clamp(dir.Z * 0.5 + 0.5, 0.0, 1.0));
                    rad.R = sky_color.R * (0.25f + 0.75f * up);
                    rad.G = sky_color.G * (0.25f + 0.75f * up);
                    rad.B = sky_color.B * (0.25f + 0.75f * up);
                }

                // Project radiance onto L1 SH basis (with cosine convolution weights: 1.0 for L0, 2/3 * 3 = 2.0 for L1)
                sh.sh[0][0] += rad.R * inv_rays;
                sh.sh[0][1] += rad.G * inv_rays;
                sh.sh[0][2] += rad.B * inv_rays;

                float dx = static_cast<float>(dir.X) * inv_rays * 1.5f;
                float dy = static_cast<float>(dir.Y) * inv_rays * 1.5f;
                float dz = static_cast<float>(dir.Z) * inv_rays * 1.5f;
                sh.sh[1][0] += rad.R * dx; sh.sh[1][1] += rad.G * dx; sh.sh[1][2] += rad.B * dx;
                sh.sh[2][0] += rad.R * dy; sh.sh[2][1] += rad.G * dy; sh.sh[2][2] += rad.B * dy;
                sh.sh[3][0] += rad.R * dz; sh.sh[3][1] += rad.G * dz; sh.sh[3][2] += rad.B * dz;
            }
            // Store per-probe sky visibility [0..1] in sh[0][3] for indoor sky IBL occlusion!
            sh.sh[0][3] = static_cast<float>(sky_hits) * inv_rays;
            probes_[idx] = sh;
        }
    });

    built_ = true;
}

FVioSHIrradiance FVioIrradianceProbeGrid::SampleSH(const FVector& world_pos) const {
    FVioSHIrradiance out{};
    if (!built_ || probes_.empty()) return out;

    auto normCoord = [](double val, double lo, double hi, int n) -> double {
        if (n <= 1 || hi <= lo) return 0.0;
        return std::clamp((val - lo) / (hi - lo), 0.0, 1.0) * static_cast<double>(n - 1);
    };
    double fx = normCoord(world_pos.X, bounds_min_.X, bounds_max_.X, nx_);
    double fy = normCoord(world_pos.Y, bounds_min_.Y, bounds_max_.Y, ny_);
    double fz = normCoord(world_pos.Z, bounds_min_.Z, bounds_max_.Z, nz_);

    int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, nx_ - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ny_ - 1);
    int z0 = std::clamp(static_cast<int>(std::floor(fz)), 0, nz_ - 1);
    int x1 = std::min(x0 + 1, nx_ - 1);
    int y1 = std::min(y0 + 1, ny_ - 1);
    int z1 = std::min(z0 + 1, nz_ - 1);

    float tx = static_cast<float>(fx - std::floor(fx));
    float ty = static_cast<float>(fy - std::floor(fy));
    float tz = static_cast<float>(fz - std::floor(fz));

    auto at = [&](int x, int y, int z) -> const FVioSHIrradiance& {
        return probes_[(static_cast<size_t>(z) * static_cast<size_t>(ny_) + static_cast<size_t>(y)) *
                           static_cast<size_t>(nx_) + static_cast<size_t>(x)];
    };

    float w[8] = {
        (1 - tx) * (1 - ty) * (1 - tz), tx * (1 - ty) * (1 - tz),
        (1 - tx) * ty * (1 - tz),       tx * ty * (1 - tz),
        (1 - tx) * (1 - ty) * tz,       tx * (1 - ty) * tz,
        (1 - tx) * ty * tz,             tx * ty * tz
    };
    const FVioSHIrradiance* p[8] = {
        &at(x0, y0, z0), &at(x1, y0, z0), &at(x0, y1, z0), &at(x1, y1, z0),
        &at(x0, y0, z1), &at(x1, y0, z1), &at(x0, y1, z1), &at(x1, y1, z1)
    };
    for (int k = 0; k < 8; ++k) {
        for (int b = 0; b < 4; ++b) {
            for (int c = 0; c < 4; ++c) {
                out.sh[b][c] += p[k]->sh[b][c] * w[k];
            }
        }
    }
    return out;
}

FLinearColor FVioIrradianceProbeGrid::SampleIrradiance(const FVector& world_pos, const FVector& unit_normal) const {
    return SampleSH(world_pos).Evaluate(unit_normal);
}

// ============================================================================
// FVioSparseSdfBrickGrid
// ============================================================================
namespace {

inline int32_t FloorDivInt(double value, double step) {
    return static_cast<int32_t>(std::floor(value / step));
}

inline int32_t FloorDiv8(int32_t v) {
    return (v >= 0) ? (v / 8) : ((v - 7) / 8);
}

inline bool RayIntersectsAABB(const FVector& origin, const FVector& dir,
                              const FVector& bmin, const FVector& bmax,
                              float max_dist, float& out_t_enter) {
    double tmin = 0.0;
    double tmax = static_cast<double>(max_dist);

    const double o[3]  = {origin.X, origin.Y, origin.Z};
    const double d[3]  = {dir.X, dir.Y, dir.Z};
    const double mn[3] = {bmin.X, bmin.Y, bmin.Z};
    const double mx[3] = {bmax.X, bmax.Y, bmax.Z};

    for (int a = 0; a < 3; ++a) {
        if (std::fabs(d[a]) < 1e-12) {
            if (o[a] < mn[a] || o[a] > mx[a]) return false;
        } else {
            const double inv_d = 1.0 / d[a];
            double t0 = (mn[a] - o[a]) * inv_d;
            double t1 = (mx[a] - o[a]) * inv_d;
            if (t0 > t1) std::swap(t0, t1);
            tmin = std::max(tmin, t0);
            tmax = std::min(tmax, t1);
            if (tmin > tmax) return false;
        }
    }
    out_t_enter = static_cast<float>(std::max(0.0, tmin));
    return true;
}

static FVector FibonacciHemisphereDir(int index, int count, const FVector& normal) {
    constexpr double kGoldenAngle = 2.39996322972865332;
    const double z = (static_cast<double>(index) + 0.5) / static_cast<double>(std::max(1, count));
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    const double phi = kGoldenAngle * static_cast<double>(index);
    const double lx = std::cos(phi) * r;
    const double ly = std::sin(phi) * r;

    // Build orthonormal tangent basis (T, B, N)
    const FVector up = (std::fabs(normal.Z) < 0.999) ? FVector(0.0, 0.0, 1.0) : FVector(1.0, 0.0, 0.0);
    const FVector t = FVector::CrossProduct(up, normal).GetSafeNormal();
    const FVector b = FVector::CrossProduct(normal, t).GetSafeNormal();
    return (t * lx + b * ly + normal * z).GetSafeNormal();
}

} // namespace

FVioSparseSdfBrickGrid::FVioSparseSdfBrickGrid() : grid_id_(Uuid7::New()) {}

float FVioSparseSdfBrickGrid::EvalExactPrimitiveSdf(const SdfPrimitiveInput& prim, const FVector& world_pos) const {
    const FVector rel = world_pos - prim.center;
    const FVector p = prim.rotation.UnrotateVector(rel);

    switch (prim.type) {
        case ESdfPrimitiveType::Sphere: {
            const double radius = std::max(0.001, prim.half_extents.X);
            return static_cast<float>(p.Size() - radius);
        }
        case ESdfPrimitiveType::Capsule: {
            const double radius = std::max(0.001, prim.half_extents.X);
            const double half_h = std::max(0.0, prim.half_extents.Z);
            const double cz = std::clamp(p.Z, -half_h, half_h);
            const FVector diff(p.X, p.Y, p.Z - cz);
            return static_cast<float>(diff.Size() - radius);
        }
        case ESdfPrimitiveType::Box:
        default: {
            const FVector e(std::max(0.001, prim.half_extents.X),
                            std::max(0.001, prim.half_extents.Y),
                            std::max(0.001, prim.half_extents.Z));
            const FVector q(std::fabs(p.X) - e.X,
                            std::fabs(p.Y) - e.Y,
                            std::fabs(p.Z) - e.Z);
            const FVector outside_v(std::max(q.X, 0.0),
                                    std::max(q.Y, 0.0),
                                    std::max(q.Z, 0.0));
            const double outside = outside_v.Size();
            const double inside  = std::min(std::max(q.X, std::max(q.Y, q.Z)), 0.0);
            return static_cast<float>(outside + inside);
        }
    }
}

float FVioSparseSdfBrickGrid::EvalSceneSdf(const FVector& world_pos, const std::vector<uint32_t>* subset) const {
    float best = 1e6f;
    if (subset && !subset->empty()) {
        for (uint32_t pi : *subset) {
            best = std::min(best, EvalExactPrimitiveSdf(primitives_[pi], world_pos));
        }
    } else {
        for (const SdfPrimitiveInput& prim : primitives_) {
            best = std::min(best, EvalExactPrimitiveSdf(prim, world_pos));
        }
    }
    return best;
}

FVector FVioSparseSdfBrickGrid::EvalSceneGradient(const FVector& world_pos, const std::vector<uint32_t>* subset) const {
    const double eps = std::min(1.0, static_cast<double>(voxel_size_cm_) * 0.25);
    const double dx = static_cast<double>(EvalSceneSdf(world_pos + FVector(eps, 0.0, 0.0), subset))
                    - static_cast<double>(EvalSceneSdf(world_pos - FVector(eps, 0.0, 0.0), subset));
    const double dy = static_cast<double>(EvalSceneSdf(world_pos + FVector(0.0, eps, 0.0), subset))
                    - static_cast<double>(EvalSceneSdf(world_pos - FVector(0.0, eps, 0.0), subset));
    const double dz = static_cast<double>(EvalSceneSdf(world_pos + FVector(0.0, 0.0, eps), subset))
                    - static_cast<double>(EvalSceneSdf(world_pos - FVector(0.0, 0.0, eps), subset));
    return FVector(dx, dy, dz).GetSafeNormal(1e-6, FVector::UpVector);
}

void FVioSparseSdfBrickGrid::BuildFromScene(const std::vector<SdfPrimitiveInput>& prims,
                                            float voxel_size_cm,
                                            float narrow_band_cm) {
    bricks_.clear();
    brick_prim_indices_.clear();
    brick_map_.clear();
    primitives_ = prims;
    prim_bounds_.clear();
    built_ = false;

    voxel_size_cm_  = std::max(1.0f, voxel_size_cm);
    narrow_band_cm_ = std::max(voxel_size_cm_, narrow_band_cm);
    min_bx_ = min_by_ = min_bz_ = 0;
    max_bx_ = max_by_ = max_bz_ = -1;
    world_min_ = FVector::ZeroVector;
    world_max_ = FVector::ZeroVector;

    if (primitives_.empty()) {
        built_ = true;
        return;
    }

    prim_bounds_.resize(primitives_.size());
    const double brick_size = static_cast<double>(FVioSparseSdfBrick::kDim) * static_cast<double>(voxel_size_cm_);
    const double half_diag  = 0.5 * brick_size * 1.73205080757;
    const double band       = static_cast<double>(narrow_band_cm_);

    bool have_bricks = false;

    for (size_t pi = 0; pi < primitives_.size(); ++pi) {
        const SdfPrimitiveInput& pr = primitives_[pi];
        FVector pmin( 1e30,  1e30,  1e30);
        FVector pmax(-1e30, -1e30, -1e30);

        if (pr.type == ESdfPrimitiveType::Sphere) {
            const double r = std::max(0.001, pr.half_extents.X);
            pmin = pr.center - FVector(r, r, r);
            pmax = pr.center + FVector(r, r, r);
        } else if (pr.type == ESdfPrimitiveType::Capsule) {
            const double r = std::max(0.001, pr.half_extents.X);
            const double hh = std::max(0.0, pr.half_extents.Z);
            const FVector p0 = pr.center + pr.rotation.RotateVector(FVector(0.0, 0.0, -hh));
            const FVector p1 = pr.center + pr.rotation.RotateVector(FVector(0.0, 0.0,  hh));
            pmin = FVector(std::min(p0.X, p1.X) - r, std::min(p0.Y, p1.Y) - r, std::min(p0.Z, p1.Z) - r);
            pmax = FVector(std::max(p0.X, p1.X) + r, std::max(p0.Y, p1.Y) + r, std::max(p0.Z, p1.Z) + r);
        } else {
            const FVector e(std::max(0.001, pr.half_extents.X),
                            std::max(0.001, pr.half_extents.Y),
                            std::max(0.001, pr.half_extents.Z));
            for (int sx = -1; sx <= 1; sx += 2) {
                for (int sy = -1; sy <= 1; sy += 2) {
                    for (int sz = -1; sz <= 1; sz += 2) {
                        const FVector c = pr.center + pr.rotation.RotateVector(FVector(sx * e.X, sy * e.Y, sz * e.Z));
                        pmin.X = std::min(pmin.X, c.X); pmin.Y = std::min(pmin.Y, c.Y); pmin.Z = std::min(pmin.Z, c.Z);
                        pmax.X = std::max(pmax.X, c.X); pmax.Y = std::max(pmax.Y, c.Y); pmax.Z = std::max(pmax.Z, c.Z);
                    }
                }
            }
        }
        prim_bounds_[pi] = PrimBounds{pmin, pmax};

        const int32_t bx0 = FloorDivInt(pmin.X - band, brick_size);
        const int32_t by0 = FloorDivInt(pmin.Y - band, brick_size);
        const int32_t bz0 = FloorDivInt(pmin.Z - band, brick_size);
        const int32_t bx1 = FloorDivInt(pmax.X + band, brick_size);
        const int32_t by1 = FloorDivInt(pmax.Y + band, brick_size);
        const int32_t bz1 = FloorDivInt(pmax.Z + band, brick_size);

        for (int32_t bz = bz0; bz <= bz1; ++bz) {
            const double cz = (static_cast<double>(bz) + 0.5) * brick_size;
            for (int32_t by = by0; by <= by1; ++by) {
                const double cy = (static_cast<double>(by) + 0.5) * brick_size;
                for (int32_t bx = bx0; bx <= bx1; ++bx) {
                    const double cx = (static_cast<double>(bx) + 0.5) * brick_size;
                    const float center_d = EvalExactPrimitiveSdf(pr, FVector(cx, cy, cz));
                    if (static_cast<double>(center_d) > band + half_diag) continue;

                    const BrickKey key{bx, by, bz};
                    auto it = brick_map_.find(key);
                    uint32_t bidx = 0;
                    if (it == brick_map_.end()) {
                        bidx = static_cast<uint32_t>(bricks_.size());
                        FVioSparseSdfBrick brick;
                        brick.bx = bx;
                        brick.by = by;
                        brick.bz = bz;
                        bricks_.push_back(std::move(brick));
                        brick_prim_indices_.emplace_back();
                        brick_map_.emplace(key, bidx);

                        if (!have_bricks) {
                            min_bx_ = max_bx_ = bx;
                            min_by_ = max_by_ = by;
                            min_bz_ = max_bz_ = bz;
                            have_bricks = true;
                        } else {
                            min_bx_ = std::min(min_bx_, bx); max_bx_ = std::max(max_bx_, bx);
                            min_by_ = std::min(min_by_, by); max_by_ = std::max(max_by_, by);
                            min_bz_ = std::min(min_bz_, bz); max_bz_ = std::max(max_bz_, bz);
                        }
                    } else {
                        bidx = it->second;
                    }
                    brick_prim_indices_[bidx].push_back(static_cast<uint32_t>(pi));
                }
            }
        }
    }

    if (have_bricks) {
        world_min_ = FVector(static_cast<double>(min_bx_) * brick_size,
                             static_cast<double>(min_by_) * brick_size,
                             static_cast<double>(min_bz_) * brick_size);
        world_max_ = FVector(static_cast<double>(max_bx_ + 1) * brick_size,
                             static_cast<double>(max_by_ + 1) * brick_size,
                             static_cast<double>(max_bz_ + 1) * brick_size);
    }

    // Bake 8x8x8 SDF distances and analytical gradients in parallel for all active bricks
    const double h = static_cast<double>(voxel_size_cm_);
    JobSystem::Get().ParallelFor(bricks_.size(), 1, [&](size_t begin, size_t end) {
        for (size_t bi = begin; bi < end; ++bi) {
            FVioSparseSdfBrick& brick = bricks_[bi];
            const std::vector<uint32_t>& subset = brick_prim_indices_[bi];
            const int32_t base_x = brick.bx * FVioSparseSdfBrick::kDim;
            const int32_t base_y = brick.by * FVioSparseSdfBrick::kDim;
            const int32_t base_z = brick.bz * FVioSparseSdfBrick::kDim;

            for (int iz = 0; iz < FVioSparseSdfBrick::kDim; ++iz) {
                const double wz = (static_cast<double>(base_z + iz) + 0.5) * h;
                for (int iy = 0; iy < FVioSparseSdfBrick::kDim; ++iy) {
                    const double wy = (static_cast<double>(base_y + iy) + 0.5) * h;
                    for (int ix = 0; ix < FVioSparseSdfBrick::kDim; ++ix) {
                        const double wx = (static_cast<double>(base_x + ix) + 0.5) * h;
                        const FVector p(wx, wy, wz);
                        const int idx = (iz * FVioSparseSdfBrick::kDim + iy) * FVioSparseSdfBrick::kDim + ix;
                        brick.sdf[idx]  = EvalSceneSdf(p, &subset);
                        brick.grad[idx] = EvalSceneGradient(p, &subset);
                    }
                }
            }
        }
    });

    built_ = true;
}

bool FVioSparseSdfBrickGrid::FetchVoxel(int32_t gx, int32_t gy, int32_t gz,
                                        const FVioSparseSdfBrick& fallback,
                                        float& out_sdf, FVector& out_grad) const {
    const int32_t bx = FloorDiv8(gx);
    const int32_t by = FloorDiv8(gy);
    const int32_t bz = FloorDiv8(gz);

    if (bx == fallback.bx && by == fallback.by && bz == fallback.bz) {
        const int lx = gx - bx * 8;
        const int ly = gy - by * 8;
        const int lz = gz - bz * 8;
        const int idx = (lz * 8 + ly) * 8 + lx;
        out_sdf  = fallback.sdf[idx];
        out_grad = fallback.grad[idx];
        return true;
    }

    auto it = brick_map_.find(BrickKey{bx, by, bz});
    if (it != brick_map_.end()) {
        const FVioSparseSdfBrick& nb = bricks_[it->second];
        const int lx = gx - bx * 8;
        const int ly = gy - by * 8;
        const int lz = gz - bz * 8;
        const int idx = (lz * 8 + ly) * 8 + lx;
        out_sdf  = nb.sdf[idx];
        out_grad = nb.grad[idx];
        return true;
    }

    // Clamp to nearest boundary voxel in the active fallback brick
    const int lx = std::clamp(gx - fallback.bx * 8, 0, 7);
    const int ly = std::clamp(gy - fallback.by * 8, 0, 7);
    const int lz = std::clamp(gz - fallback.bz * 8, 0, 7);
    const int idx = (lz * 8 + ly) * 8 + lx;
    out_sdf  = fallback.sdf[idx];
    out_grad = fallback.grad[idx];
    return false;
}

float FVioSparseSdfBrickGrid::SampleDistance(const FVector& world_pos, FVector* out_normal) const {
    if (!built_ || bricks_.empty()) {
        if (out_normal) *out_normal = FVector::UpVector;
        return 1e6f;
    }

    const double h          = static_cast<double>(voxel_size_cm_);
    const double brick_size = static_cast<double>(FVioSparseSdfBrick::kDim) * h;

    const int32_t bx = FloorDivInt(world_pos.X, brick_size);
    const int32_t by = FloorDivInt(world_pos.Y, brick_size);
    const int32_t bz = FloorDivInt(world_pos.Z, brick_size);

    auto it = brick_map_.find(BrickKey{bx, by, bz});
    if (it != brick_map_.end()) {
        const FVioSparseSdfBrick& brick = bricks_[it->second];

        const double fx = world_pos.X / h - 0.5;
        const double fy = world_pos.Y / h - 0.5;
        const double fz = world_pos.Z / h - 0.5;

        const int32_t x0 = static_cast<int32_t>(std::floor(fx));
        const int32_t y0 = static_cast<int32_t>(std::floor(fy));
        const int32_t z0 = static_cast<int32_t>(std::floor(fz));

        const float tx = static_cast<float>(std::clamp(fx - static_cast<double>(x0), 0.0, 1.0));
        const float ty = static_cast<float>(std::clamp(fy - static_cast<double>(y0), 0.0, 1.0));
        const float tz = static_cast<float>(std::clamp(fz - static_cast<double>(z0), 0.0, 1.0));

        float d[8];
        FVector g[8];
        FetchVoxel(x0,     y0,     z0,     brick, d[0], g[0]);
        FetchVoxel(x0 + 1, y0,     z0,     brick, d[1], g[1]);
        FetchVoxel(x0,     y0 + 1, z0,     brick, d[2], g[2]);
        FetchVoxel(x0 + 1, y0 + 1, z0,     brick, d[3], g[3]);
        FetchVoxel(x0,     y0,     z0 + 1, brick, d[4], g[4]);
        FetchVoxel(x0 + 1, y0,     z0 + 1, brick, d[5], g[5]);
        FetchVoxel(x0,     y0 + 1, z0 + 1, brick, d[6], g[6]);
        FetchVoxel(x0 + 1, y0 + 1, z0 + 1, brick, d[7], g[7]);

        const float wx0 = 1.0f - tx, wx1 = tx;
        const float wy0 = 1.0f - ty, wy1 = ty;
        const float wz0 = 1.0f - tz, wz1 = tz;

        const float c00 = d[0] * wx0 + d[1] * wx1;
        const float c10 = d[2] * wx0 + d[3] * wx1;
        const float c01 = d[4] * wx0 + d[5] * wx1;
        const float c11 = d[6] * wx0 + d[7] * wx1;
        const float c0  = c00 * wy0 + c10 * wy1;
        const float c1  = c01 * wy0 + c11 * wy1;
        const float sd  = c0 * wz0 + c1 * wz1;

        if (out_normal) {
            const FVector g00 = g[0] * wx0 + g[1] * wx1;
            const FVector g10 = g[2] * wx0 + g[3] * wx1;
            const FVector g01 = g[4] * wx0 + g[5] * wx1;
            const FVector g11 = g[6] * wx0 + g[7] * wx1;
            const FVector g0  = g00 * wy0 + g10 * wy1;
            const FVector g1  = g01 * wy0 + g11 * wy1;
            const FVector gn  = g0 * wz0 + g1 * wz1;
            if (gn.SizeSquared() > 1e-8) {
                *out_normal = gn.GetSafeNormal();
            } else {
                // Fallback to trilinear analytical gradient if corner normals cancel across a thin ridge
                const double gx_d = ((d[1] - d[0]) * wy0 + (d[3] - d[2]) * wy1) * wz0
                                  + ((d[5] - d[4]) * wy0 + (d[7] - d[6]) * wy1) * wz1;
                const double gy_d = ((d[2] - d[0]) * wx0 + (d[3] - d[1]) * wx1) * wz0
                                  + ((d[6] - d[4]) * wx0 + (d[7] - d[5]) * wx1) * wz1;
                const double gz_d = ((d[4] - d[0]) * wx0 + (d[5] - d[1]) * wx1) * wy0
                                  + ((d[6] - d[2]) * wx0 + (d[7] - d[3]) * wx1) * wy1;
                *out_normal = FVector(gx_d, gy_d, gz_d).GetSafeNormal(1e-6, FVector::UpVector);
            }
        }
        return sd;
    }

    // Outside all active bricks: exact analytical Euclidean distance to nearest active brick AABB
    double best_dist_sq = 1e30;
    FVector best_delta = FVector::UpVector;

    for (const FVioSparseSdfBrick& b : bricks_) {
        const double x0 = static_cast<double>(b.bx) * brick_size;
        const double y0 = static_cast<double>(b.by) * brick_size;
        const double z0 = static_cast<double>(b.bz) * brick_size;
        const double x1 = x0 + brick_size;
        const double y1 = y0 + brick_size;
        const double z1 = z0 + brick_size;

        const double cx = std::clamp(world_pos.X, x0, x1);
        const double cy = std::clamp(world_pos.Y, y0, y1);
        const double cz = std::clamp(world_pos.Z, z0, z1);

        const double dx = world_pos.X - cx;
        const double dy = world_pos.Y - cy;
        const double dz = world_pos.Z - cz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_dist_sq) {
            best_dist_sq = d2;
            best_delta = FVector(dx, dy, dz);
        }
    }

    if (out_normal) {
        *out_normal = best_delta.GetSafeNormal(1e-6, FVector::UpVector);
    }
    return static_cast<float>(std::sqrt(std::max(0.0, best_dist_sq)));
}

bool FVioSparseSdfBrickGrid::SphereTrace(const FVector& origin, const FVector& dir, float max_dist,
                                         float& out_t, FVector& out_normal) const {
    out_t = 0.0f;
    out_normal = FVector::UpVector;

    if (!built_ || bricks_.empty() || max_dist <= 0.0f) return false;
    const FVector d = dir.GetSafeNormal();
    if (d.IsNearlyZero()) return false;

    float t_enter = 0.0f;
    if (!RayIntersectsAABB(origin, d, world_min_, world_max_, max_dist, t_enter)) {
        return false;
    }

    const double brick_size = static_cast<double>(FVioSparseSdfBrick::kDim) * static_cast<double>(voxel_size_cm_);
    const float hit_eps     = std::max(0.25f, voxel_size_cm_ * 0.02f);
    const float empty_step  = std::max(1.0f, voxel_size_cm_ * 0.25f);
    const float brick_step  = std::max(0.25f, voxel_size_cm_ * 0.05f);

    float t = t_enter;
    constexpr int kMaxSteps = 512;

    for (int step = 0; step < kMaxSteps && t <= max_dist; ++step) {
        const FVector p = origin + d * static_cast<double>(t);
        const int32_t bx = FloorDivInt(p.X, brick_size);
        const int32_t by = FloorDivInt(p.Y, brick_size);
        const int32_t bz = FloorDivInt(p.Z, brick_size);

        auto it = brick_map_.find(BrickKey{bx, by, bz});
        if (it != brick_map_.end()) {
            FVector grad = FVector::UpVector;
            float sd = SampleDistance(p, &grad);

            // Within ~1.25 voxels of a surface inside an active brick, refine against the brick's
            // overlapping primitives so sub-voxel thin walls are caught with zero light leaking.
            const std::vector<uint32_t>& subset = brick_prim_indices_[it->second];
            if (!subset.empty() && sd <= voxel_size_cm_ * 1.25f) {
                sd = EvalSceneSdf(p, &subset);
                if (sd <= hit_eps) {
                    out_t = std::max(0.0f, t);
                    out_normal = EvalSceneGradient(p, &subset);
                    return true;
                }
                t += std::max(sd * 0.95f, brick_step);
            } else {
                if (sd <= hit_eps) {
                    out_t = std::max(0.0f, t);
                    out_normal = grad.GetSafeNormal(1e-6, FVector::UpVector);
                    return true;
                }
                t += std::max(sd * 0.9f, brick_step);
            }
        } else {
            // Outside active bricks: analytical distance to nearest brick AABB leaps across empty space
            const float d_aabb = SampleDistance(p, nullptr);
            t += std::max(d_aabb, empty_step);
        }
    }

    return false;
}

FLinearColor FVioSparseSdfBrickGrid::SampleAlbedo(const FVector& world_pos) const {
    if (primitives_.empty()) return FLinearColor(0.5f, 0.5f, 0.5f, 1.0f);
    float best_d = 1e30f;
    size_t best_i = 0;
    for (size_t i = 0; i < primitives_.size(); ++i) {
        const float d = std::fabs(EvalExactPrimitiveSdf(primitives_[i], world_pos));
        if (d < best_d) {
            best_d = d;
            best_i = i;
        }
    }
    return primitives_[best_i].albedo;
}

size_t FVioSparseSdfBrickGrid::MemoryBytes() const {
    if (bricks_.empty()) return 0;
    const size_t brick_bytes = bricks_.size() * sizeof(FVioSparseSdfBrick);
    const size_t index_bytes = brick_map_.size() * (sizeof(BrickKey) + sizeof(uint32_t));
    return brick_bytes + index_bytes;
}

size_t FVioSparseSdfBrickGrid::DenseEquivalentBytes() const {
    if (bricks_.empty() || max_bx_ < min_bx_ || max_by_ < min_by_ || max_bz_ < min_bz_) return 0;
    const uint64_t nx = static_cast<uint64_t>(static_cast<int64_t>(max_bx_) - static_cast<int64_t>(min_bx_) + 1);
    const uint64_t ny = static_cast<uint64_t>(static_cast<int64_t>(max_by_) - static_cast<int64_t>(min_by_) + 1);
    const uint64_t nz = static_cast<uint64_t>(static_cast<int64_t>(max_bz_) - static_cast<int64_t>(min_bz_) + 1);
    const uint64_t total_bricks = nx * ny * nz;
    return static_cast<size_t>(total_bricks) * sizeof(FVioSparseSdfBrick);
}

float FVioSparseSdfBrickGrid::CompressionRatio() const {
    const size_t mem = MemoryBytes();
    const size_t dense = DenseEquivalentBytes();
    if (mem == 0 || dense == 0) return 1.0f;
    return static_cast<float>(static_cast<double>(dense) / static_cast<double>(mem));
}

// ============================================================================
// FVioRadianceCache
// ============================================================================
FVioRadianceCache::FVioRadianceCache(float cell_size_cm)
    : cache_id_(Uuid7::New()),
      cell_size_cm_(std::max(1.0f, cell_size_cm)) {}

void FVioRadianceCache::Clear() {
    probes_.clear();
    probe_map_.clear();
    cell_probes_.clear();
}

uint8_t FVioRadianceCache::QuantizeNormalOctant(const FVector& unit_normal) {
    // 26-bucket directional quantization: opposite faces (e.g. +X vs -X) and orthogonal faces
    // (+X vs +Y vs +Z) always hash to strictly distinct normal octants.
    constexpr double kThresh = 0.35;
    int qx = (unit_normal.X > kThresh) ? 2 : ((unit_normal.X < -kThresh) ? 0 : 1);
    int qy = (unit_normal.Y > kThresh) ? 2 : ((unit_normal.Y < -kThresh) ? 0 : 1);
    int qz = (unit_normal.Z > kThresh) ? 2 : ((unit_normal.Z < -kThresh) ? 0 : 1);
    if (qx == 1 && qy == 1 && qz == 1) {
        const double ax = std::fabs(unit_normal.X);
        const double ay = std::fabs(unit_normal.Y);
        const double az = std::fabs(unit_normal.Z);
        if (ax >= ay && ax >= az) qx = (unit_normal.X >= 0.0) ? 2 : 0;
        else if (ay >= az)        qy = (unit_normal.Y >= 0.0) ? 2 : 0;
        else                      qz = (unit_normal.Z >= 0.0) ? 2 : 0;
    }
    return static_cast<uint8_t>(qx * 9 + qy * 3 + qz);
}

FVioRadianceCache::CellKey FVioRadianceCache::QuantizeCell(const FVector& pos) const {
    const double inv = 1.0 / static_cast<double>(cell_size_cm_);
    return CellKey{
        static_cast<int32_t>(std::floor(pos.X * inv)),
        static_cast<int32_t>(std::floor(pos.Y * inv)),
        static_cast<int32_t>(std::floor(pos.Z * inv))
    };
}

void FVioRadianceCache::InsertOrUpdateProbe(const FVector& pos,
                                            const FVector& normal,
                                            const FLinearColor& sh_l0,
                                            const FLinearColor sh_l1[3],
                                            uint32_t frame,
                                            float blend_alpha) {
    const FVector unit_n = normal.GetSafeNormal(1e-6, FVector::UpVector);
    const CellKey ck = QuantizeCell(pos);
    const uint8_t octant = QuantizeNormalOctant(unit_n);
    const ProbeKey pk{ck.cx, ck.cy, ck.cz, octant};

    auto it = probe_map_.find(pk);
    if (it == probe_map_.end()) {
        const size_t idx = probes_.size();
        FVioRadianceProbe probe;
        probe.position       = pos;
        probe.surface_normal = unit_n;
        probe.sh_l0          = sh_l0;
        for (int k = 0; k < 3; ++k) {
            probe.sh_l1[k] = sh_l1 ? sh_l1[k] : FLinearColor(0.0f, 0.0f, 0.0f, 1.0f);
        }
        probe.update_frame = frame;
        probe.confidence   = 1.0f;
        probes_.push_back(std::move(probe));
        probe_map_.emplace(pk, idx);
        cell_probes_[ck].push_back(idx);
        return;
    }

    FVioRadianceProbe& p = probes_[it->second];
    const float a = std::clamp(blend_alpha, 0.0f, 1.0f);
    const float ia = 1.0f - a;

    auto blend_color = [&](const FLinearColor& prev, const FLinearColor& cur) -> FLinearColor {
        return FLinearColor(
            prev.R * ia + cur.R * a,
            prev.G * ia + cur.G * a,
            prev.B * ia + cur.B * a,
            1.0f);
    };

    p.sh_l0 = blend_color(p.sh_l0, sh_l0);
    if (sh_l1) {
        for (int k = 0; k < 3; ++k) {
            p.sh_l1[k] = blend_color(p.sh_l1[k], sh_l1[k]);
        }
    }
    p.position       = p.position * static_cast<double>(1.0f - a * 0.5f) + pos * static_cast<double>(a * 0.5f);
    p.surface_normal = (p.surface_normal * static_cast<double>(ia) + unit_n * static_cast<double>(a))
                           .GetSafeNormal(1e-6, unit_n);
    p.update_frame   = frame;
    p.confidence     = std::min(1.0f, p.confidence + a * (1.0f - p.confidence));
}

FLinearColor FVioRadianceCache::QueryIrradiance(const FVector& pos,
                                                const FVector& normal,
                                                const FVioSparseSdfBrickGrid* sdf_visibility) const {
    if (probes_.empty()) {
        return FLinearColor(0.0f, 0.0f, 0.0f, 1.0f);
    }

    const FVector unit_n = normal.GetSafeNormal(1e-6, FVector::UpVector);
    const CellKey base = QuantizeCell(pos);
    const float max_radius = cell_size_cm_ * 1.75f;

    double accum_r = 0.0, accum_g = 0.0, accum_b = 0.0;
    double weight_sum = 0.0;

    for (int32_t dz = -1; dz <= 1; ++dz) {
        for (int32_t dy = -1; dy <= 1; ++dy) {
            for (int32_t dx = -1; dx <= 1; ++dx) {
                auto it = cell_probes_.find(CellKey{base.cx + dx, base.cy + dy, base.cz + dz});
                if (it == cell_probes_.end()) continue;

                for (size_t pidx : it->second) {
                    const FVioRadianceProbe& p = probes_[pidx];

                    // 1. Strict normal-dot gate prevents opposite sides of thin walls from sharing irradiance
                    const float ndot = static_cast<float>(FVector::DotProduct(unit_n, p.surface_normal));
                    if (ndot <= 0.1f) continue;

                    // 2. Smooth radial distance falloff
                    const FVector delta = p.position - pos;
                    const float dist = static_cast<float>(delta.Size());
                    if (dist > max_radius) continue;

                    // 3. Optional SDF visibility check between query point and probe center
                    if (sdf_visibility && sdf_visibility->IsBuilt() && dist > 1.0f) {
                        const double bias = std::min(3.0, static_cast<double>(dist) * 0.15);
                        const FVector ray_start = pos + unit_n * bias;
                        const FVector ray_end   = p.position + p.surface_normal * bias;
                        const FVector seg       = ray_end - ray_start;
                        const float seg_len     = static_cast<float>(seg.Size());
                        if (seg_len > 1.0f) {
                            const FVector ray_dir = seg / static_cast<double>(seg_len);
                            float hit_t = 0.0f;
                            FVector hit_n = FVector::UpVector;
                            if (sdf_visibility->SphereTrace(ray_start, ray_dir, seg_len - 0.5f, hit_t, hit_n)) {
                                continue; // Occluded by solid geometry -> reject probe to prevent light leaking
                            }
                        }
                    }

                    const float w_norm = ndot * ndot;
                    const float u_dist = 1.0f - (dist / max_radius);
                    const float w_dist = u_dist * u_dist;
                    const float w = w_norm * w_dist * std::max(0.05f, p.confidence);
                    if (w <= 1e-6f) continue;

                    // Evaluate L0 + L1 SH irradiance along query normal
                    const float nx = static_cast<float>(unit_n.X);
                    const float ny = static_cast<float>(unit_n.Y);
                    const float nz = static_cast<float>(unit_n.Z);
                    const float r = std::max(0.0f, p.sh_l0.R + p.sh_l1[0].R * nx + p.sh_l1[1].R * ny + p.sh_l1[2].R * nz);
                    const float g = std::max(0.0f, p.sh_l0.G + p.sh_l1[0].G * nx + p.sh_l1[1].G * ny + p.sh_l1[2].G * nz);
                    const float b = std::max(0.0f, p.sh_l0.B + p.sh_l1[0].B * nx + p.sh_l1[1].B * ny + p.sh_l1[2].B * nz);

                    accum_r += static_cast<double>(r) * static_cast<double>(w);
                    accum_g += static_cast<double>(g) * static_cast<double>(w);
                    accum_b += static_cast<double>(b) * static_cast<double>(w);
                    weight_sum += static_cast<double>(w);
                }
            }
        }
    }

    if (weight_sum <= 1e-6) {
        return FLinearColor(0.0f, 0.0f, 0.0f, 1.0f);
    }

    const double inv_w = 1.0 / weight_sum;
    return FLinearColor(static_cast<float>(accum_r * inv_w),
                        static_cast<float>(accum_g * inv_w),
                        static_cast<float>(accum_b * inv_w),
                        1.0f);
}

uint32_t FVioRadianceCache::TraceAndPopulateProbes(const FVioSparseSdfBrickGrid& sdf_grid,
                                                   const std::vector<FVioRadianceSurfaceSample>& surface_samples,
                                                   const FVector& sun_dir,
                                                   const FLinearColor& sun_color,
                                                   const FLinearColor& sky_color,
                                                   uint32_t frame,
                                                   int rays_per_probe,
                                                   float max_trace_dist_cm,
                                                   float blend_alpha) {
    if (surface_samples.empty()) return 0u;

    const int num_rays = std::max(4, rays_per_probe);
    const float inv_rays = 1.0f / static_cast<float>(num_rays);
    const FVector sun_unit = sun_dir.GetSafeNormal(1e-6, FVector(0.4, 0.4, 0.8));
    const double ray_bias = std::max(2.0, static_cast<double>(sdf_grid.VoxelSizeCm()) * 0.15);

    struct TracedResult {
        FLinearColor l0{0.0f, 0.0f, 0.0f, 1.0f};
        FLinearColor l1[3]{
            FLinearColor(0.0f, 0.0f, 0.0f, 1.0f),
            FLinearColor(0.0f, 0.0f, 0.0f, 1.0f),
            FLinearColor(0.0f, 0.0f, 0.0f, 1.0f)
        };
    };

    std::vector<TracedResult> results(surface_samples.size());

    JobSystem::Get().ParallelFor(surface_samples.size(), 1, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const FVioRadianceSurfaceSample& sample = surface_samples[i];
            const FVector n = sample.normal.GetSafeNormal(1e-6, FVector::UpVector);
            const FVector origin = sample.position + n * ray_bias;

            TracedResult res{};
            for (int r = 0; r < num_rays; ++r) {
                const FVector dir = FibonacciHemisphereDir(r, num_rays, n);
                float hit_t = 0.0f;
                FVector hit_n = FVector::UpVector;
                FLinearColor rad(0.0f, 0.0f, 0.0f, 1.0f);

                if (sdf_grid.IsBuilt() && sdf_grid.SphereTrace(origin, dir, max_trace_dist_cm, hit_t, hit_n)) {
                    const FVector hit_pos = origin + dir * static_cast<double>(hit_t);
                    const FVector shadow_origin = hit_pos + hit_n * ray_bias;

                    // Evaluate direct sun bounce on hit surface
                    const float ndl = static_cast<float>(std::max(0.0, FVector::DotProduct(hit_n, sun_unit)));
                    float sun_vis = 0.0f;
                    if (ndl > 0.01f) {
                        float sh_t = 0.0f;
                        FVector sh_n = FVector::UpVector;
                        const bool occluded = sdf_grid.SphereTrace(shadow_origin, sun_unit, max_trace_dist_cm, sh_t, sh_n);
                        sun_vis = occluded ? 0.0f : 1.0f;
                    }

                    // Check upward sky visibility at hit surface so enclosed dark rooms receive zero phantom sky bounce
                    float sky_t = 0.0f;
                    FVector sky_n = FVector::UpVector;
                    const bool sky_occluded = sdf_grid.SphereTrace(shadow_origin, FVector::UpVector, max_trace_dist_cm, sky_t, sky_n);
                    const float sky_vis = sky_occluded ? 0.0f : 0.25f;

                    const FLinearColor hit_albedo = sdf_grid.SampleAlbedo(hit_pos);
                    rad.R = hit_albedo.R * (sun_color.R * ndl * sun_vis + sky_color.R * sky_vis);
                    rad.G = hit_albedo.G * (sun_color.G * ndl * sun_vis + sky_color.G * sky_vis);
                    rad.B = hit_albedo.B * (sun_color.B * ndl * sun_vis + sky_color.B * sky_vis);
                } else {
                    // Ray escaped to open sky
                    const float up = static_cast<float>(std::clamp(dir.Z * 0.5 + 0.5, 0.0, 1.0));
                    rad.R = sky_color.R * (0.25f + 0.75f * up);
                    rad.G = sky_color.G * (0.25f + 0.75f * up);
                    rad.B = sky_color.B * (0.25f + 0.75f * up);
                }

                // Project incoming hemisphere radiance into L0 + directional L1 SH bands
                res.l0.R += rad.R * inv_rays;
                res.l0.G += rad.G * inv_rays;
                res.l0.B += rad.B * inv_rays;

                const float sx = static_cast<float>(dir.X) * inv_rays * 1.5f;
                const float sy = static_cast<float>(dir.Y) * inv_rays * 1.5f;
                const float sz = static_cast<float>(dir.Z) * inv_rays * 1.5f;
                res.l1[0].R += rad.R * sx; res.l1[0].G += rad.G * sx; res.l1[0].B += rad.B * sx;
                res.l1[1].R += rad.R * sy; res.l1[1].G += rad.G * sy; res.l1[1].B += rad.B * sy;
                res.l1[2].R += rad.R * sz; res.l1[2].G += rad.G * sz; res.l1[2].B += rad.B * sz;
            }
            results[i] = res;
        }
    });

    for (size_t i = 0; i < surface_samples.size(); ++i) {
        InsertOrUpdateProbe(surface_samples[i].position,
                            surface_samples[i].normal,
                            results[i].l0,
                            results[i].l1,
                            frame,
                            blend_alpha);
    }

    return static_cast<uint32_t>(surface_samples.size());
}

} // namespace ooovio
