#include "ooo/vio_volumetrics_fluid.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_physics.h"
#include "ooo/vio_sim_ext.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace ooo {

namespace {

constexpr float kTwoPiF = 6.28318530717958647692f;
constexpr float kGridVelToVoxelsPerSec = 10.0f;

uint32_t HashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float Hash3f(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = HashU32(static_cast<uint32_t>(ix) * 374761393u ^
                         static_cast<uint32_t>(iy) * 668265263u ^
                         static_cast<uint32_t>(iz) * 2147483647u ^ seed);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float ValueNoise3DTileable(float x, float y, float z, int period, uint32_t seed) {
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const float fz = std::floor(z);
    const float tx = x - fx;
    const float ty = y - fy;
    const float tz = z - fz;
    const float ux = tx * tx * (3.0f - 2.0f * tx);
    const float uy = ty * ty * (3.0f - 2.0f * ty);
    const float uz = tz * tz * (3.0f - 2.0f * tz);

    auto wrap = [period](int v) -> int {
        int m = v % period;
        return m < 0 ? m + period : m;
    };
    const int x0 = wrap(static_cast<int>(fx));
    const int y0 = wrap(static_cast<int>(fy));
    const int z0 = wrap(static_cast<int>(fz));
    const int x1 = wrap(x0 + 1);
    const int y1 = wrap(y0 + 1);
    const int z1 = wrap(z0 + 1);

    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = Hash3f(x0, y0, z0, seed);
    const float c100 = Hash3f(x1, y0, z0, seed);
    const float c010 = Hash3f(x0, y1, z0, seed);
    const float c110 = Hash3f(x1, y1, z0, seed);
    const float c001 = Hash3f(x0, y0, z1, seed);
    const float c101 = Hash3f(x1, y0, z1, seed);
    const float c011 = Hash3f(x0, y1, z1, seed);
    const float c111 = Hash3f(x1, y1, z1, seed);

    const float c00 = lerp(c000, c100, ux);
    const float c10 = lerp(c010, c110, ux);
    const float c01 = lerp(c001, c101, ux);
    const float c11 = lerp(c011, c111, ux);
    return lerp(lerp(c00, c10, uy), lerp(c01, c11, uy), uz);
}

float WorleyNoise3DTileable(float x, float y, float z, int period, uint32_t seed) {
    const int cx = static_cast<int>(std::floor(x));
    const int cy = static_cast<int>(std::floor(y));
    const int cz = static_cast<int>(std::floor(z));
    auto wrap = [period](int v) -> int {
        int m = v % period;
        return m < 0 ? m + period : m;
    };
    float min_d2 = 1e9f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int gx = wrap(cx + dx);
                const int gy = wrap(cy + dy);
                const int gz = wrap(cz + dz);
                const float px = static_cast<float>(cx + dx) + Hash3f(gx, gy, gz, seed + 17u);
                const float py = static_cast<float>(cy + dy) + Hash3f(gx, gy, gz, seed + 53u);
                const float pz = static_cast<float>(cz + dz) + Hash3f(gx, gy, gz, seed + 97u);
                const float ddx = px - x;
                const float ddy = py - y;
                const float ddz = pz - z;
                min_d2 = std::min(min_d2, ddx * ddx + ddy * ddy + ddz * ddz);
            }
        }
    }
    return std::clamp(1.0f - std::sqrt(min_d2), 0.0f, 1.0f);
}

inline FVector ClampVectorMagnitude(const FVector& v, double max_len) {
    const double len2 = v.SizeSquared();
    if (len2 <= max_len * max_len || max_len <= 0.0) return v;
    return v * (max_len / std::sqrt(len2));
}

inline double ComputeShapeVolumeCm3(const CollisionShapeDesc& s) {
    switch (s.kind) {
        case CollisionShapeKind::Sphere: {
            const double r = std::max(1.0, s.extent.X);
            return (4.0 / 3.0) * 3.14159265358979323846 * r * r * r;
        }
        case CollisionShapeKind::Box:
            return std::max(1.0, 8.0 * std::max(1.0, s.extent.X) * std::max(1.0, s.extent.Y) * std::max(1.0, s.extent.Z));
        case CollisionShapeKind::Capsule: {
            const double r = std::max(1.0, s.extent.X);
            const double h = std::max(0.0, 2.0 * (s.extent.Z - r));
            return 3.14159265358979323846 * r * r * (h + (4.0 / 3.0) * r);
        }
    }
    return 1000.0;
}

inline double ComputeShapeCrossSectionCm2(const CollisionShapeDesc& s) {
    switch (s.kind) {
        case CollisionShapeKind::Sphere: {
            const double r = std::max(1.0, s.extent.X);
            return 3.14159265358979323846 * r * r;
        }
        case CollisionShapeKind::Box: {
            const double ax = 4.0 * std::max(1.0, s.extent.Y) * std::max(1.0, s.extent.Z);
            const double ay = 4.0 * std::max(1.0, s.extent.X) * std::max(1.0, s.extent.Z);
            const double az = 4.0 * std::max(1.0, s.extent.X) * std::max(1.0, s.extent.Y);
            return (ax + ay + az) * (1.0 / 3.0);
        }
        case CollisionShapeKind::Capsule: {
            const double r = std::max(1.0, s.extent.X);
            const double h = std::max(r, s.extent.Z);
            return 3.14159265358979323846 * r * r + 4.0 * r * std::max(0.0, h - r);
        }
    }
    return 400.0;
}

inline double ComputeArticulatedVolumeCm3(const FVioColliderShape& s) {
    switch (s.type) {
        case EVioColliderType::Sphere: {
            const double r = std::max(1.0, s.radius);
            return (4.0 / 3.0) * 3.14159265358979323846 * r * r * r;
        }
        case EVioColliderType::Box:
            return std::max(1.0, 8.0 * std::max(1.0, s.half_extents.X) * std::max(1.0, s.half_extents.Y) * std::max(1.0, s.half_extents.Z));
        case EVioColliderType::Capsule: {
            const double r = std::max(1.0, s.radius);
            const double cyl_h = std::max(0.0, 2.0 * (s.half_height - r));
            return 3.14159265358979323846 * r * r * (cyl_h + (4.0 / 3.0) * r);
        }
        case EVioColliderType::ConvexHull:
            if (s.hull.volume > 1.0) return s.hull.volume;
            {
                const double r = std::max(1.0, s.BoundingRadius());
                return (4.0 / 3.0) * 3.14159265358979323846 * r * r * r;
            }
    }
    return 1000.0;
}

inline double ComputeArticulatedCrossSectionCm2(const FVioColliderShape& s) {
    switch (s.type) {
        case EVioColliderType::Sphere: {
            const double r = std::max(1.0, s.radius);
            return 3.14159265358979323846 * r * r;
        }
        case EVioColliderType::Box: {
            const double ax = 4.0 * std::max(1.0, s.half_extents.Y) * std::max(1.0, s.half_extents.Z);
            const double ay = 4.0 * std::max(1.0, s.half_extents.X) * std::max(1.0, s.half_extents.Z);
            const double az = 4.0 * std::max(1.0, s.half_extents.X) * std::max(1.0, s.half_extents.Y);
            return (ax + ay + az) * (1.0 / 3.0);
        }
        case EVioColliderType::Capsule: {
            const double r = std::max(1.0, s.radius);
            const double cyl_h = std::max(0.0, 2.0 * (s.half_height - r));
            return 3.14159265358979323846 * r * r + 2.0 * r * cyl_h;
        }
        case EVioColliderType::ConvexHull: {
            const double r = std::max(1.0, s.BoundingRadius());
            return 3.14159265358979323846 * r * r * 0.85;
        }
    }
    return 400.0;
}

} // namespace

// ============================================================================
// FVioFluidSim3D — MAC Staggered 3D Eulerian Navier-Stokes + V-Cycle Multigrid
// ============================================================================
FVioFluidSim3D::FVioFluidSim3D(const FVioFluidSim3DConfig& cfg)
    : sim_id_(Uuid7::New()), cfg_(cfg) {
    cfg_.nx = std::clamp(cfg_.nx, 8, 128);
    cfg_.ny = std::clamp(cfg_.ny, 8, 128);
    cfg_.nz = std::clamp(cfg_.nz, 8, 128);
    Reset();
}

size_t FVioFluidSim3D::Idx(int x, int y, int z) const {
    x = std::clamp(x, 0, cfg_.nx - 1);
    y = std::clamp(y, 0, cfg_.ny - 1);
    z = std::clamp(z, 0, cfg_.nz - 1);
    return (static_cast<size_t>(z) * static_cast<size_t>(cfg_.ny) + static_cast<size_t>(y)) *
               static_cast<size_t>(cfg_.nx) +
           static_cast<size_t>(x);
}

size_t FVioFluidSim3D::UIdx(int x, int y, int z) const {
    x = std::clamp(x, 0, cfg_.nx);
    y = std::clamp(y, 0, cfg_.ny - 1);
    z = std::clamp(z, 0, cfg_.nz - 1);
    return (static_cast<size_t>(z) * static_cast<size_t>(cfg_.ny) + static_cast<size_t>(y)) *
               static_cast<size_t>(cfg_.nx + 1) +
           static_cast<size_t>(x);
}

size_t FVioFluidSim3D::VIdx(int x, int y, int z) const {
    x = std::clamp(x, 0, cfg_.nx - 1);
    y = std::clamp(y, 0, cfg_.ny);
    z = std::clamp(z, 0, cfg_.nz - 1);
    return (static_cast<size_t>(z) * static_cast<size_t>(cfg_.ny + 1) + static_cast<size_t>(y)) *
               static_cast<size_t>(cfg_.nx) +
           static_cast<size_t>(x);
}

size_t FVioFluidSim3D::WIdx(int x, int y, int z) const {
    x = std::clamp(x, 0, cfg_.nx - 1);
    y = std::clamp(y, 0, cfg_.ny - 1);
    z = std::clamp(z, 0, cfg_.nz);
    return (static_cast<size_t>(z) * static_cast<size_t>(cfg_.ny) + static_cast<size_t>(y)) *
               static_cast<size_t>(cfg_.nx) +
           static_cast<size_t>(x);
}

void FVioFluidSim3D::BuildMultigridHierarchy() {
    mg_levels_.clear();
    const FVector ext = cfg_.world_max - cfg_.world_min;
    int cx = cfg_.nx;
    int cy = cfg_.ny;
    int cz = cfg_.nz;
    float hx = static_cast<float>(std::max(1e-3, std::fabs(ext.X) / static_cast<double>(cx)));
    float hy = static_cast<float>(std::max(1e-3, std::fabs(ext.Y) / static_cast<double>(cy)));
    float hz = static_cast<float>(std::max(1e-3, std::fabs(ext.Z) / static_cast<double>(cz)));

    auto canCoarsenAxis = [](int d) -> bool {
        return ((d & 1) == 0 && d >= 8) || (d >= 16);
    };
    auto nextDim = [](int d) -> int {
        return ((d & 1) == 0) ? (d / 2) : ((d + 1) / 2);
    };

    while (true) {
        MultigridLevel lvl;
        lvl.nx = cx;
        lvl.ny = cy;
        lvl.nz = cz;
        lvl.hx = hx;
        lvl.hy = hy;
        lvl.hz = hz;
        lvl.h_ref = std::min({hx, hy, hz});
        const float href2 = lvl.h_ref * lvl.h_ref;
        lvl.wx = href2 / (hx * hx);
        lvl.wy = href2 / (hy * hy);
        lvl.wz = href2 / (hz * hz);
        lvl.is_isotropic = (std::fabs(lvl.wx - 1.0f) < 1e-4f &&
                            std::fabs(lvl.wy - 1.0f) < 1e-4f &&
                            std::fabs(lvl.wz - 1.0f) < 1e-4f);
        const float base_diag = 2.0f * (lvl.wx + lvl.wy + lvl.wz);
        const size_t n = static_cast<size_t>(cx) * static_cast<size_t>(cy) * static_cast<size_t>(cz);
        lvl.p.assign(n, 0.0f);
        lvl.rhs.assign(n, 0.0f);
        lvl.res.assign(n, 0.0f);
        lvl.solid.assign(n, 0u);
        lvl.diag.assign(n, base_diag);
        lvl.inv_diag.assign(n, 1.0f / std::max(base_diag, 1e-6f));
        mg_levels_.push_back(std::move(lvl));

        const bool can_x = canCoarsenAxis(cx);
        const bool can_y = canCoarsenAxis(cy);
        const bool can_z = canCoarsenAxis(cz);
        if (!can_x && !can_y && !can_z) break;

        // Semi-coarsening: only coarsen axes whose physical cell spacing is within 1.75x of the
        // finest coarsenable axis (exact 2x2x2 N -> N/2 -> ... -> 4^3 on isotropic grids;
        // scale-independent convergence even at 6:1+ anisotropic grid aspect ratios!).
        float h_min_coarsenable = 1e30f;
        if (can_x) h_min_coarsenable = std::min(h_min_coarsenable, hx);
        if (can_y) h_min_coarsenable = std::min(h_min_coarsenable, hy);
        if (can_z) h_min_coarsenable = std::min(h_min_coarsenable, hz);

        const bool do_x = can_x && (hx <= 1.75f * h_min_coarsenable);
        const bool do_y = can_y && (hy <= 1.75f * h_min_coarsenable);
        const bool do_z = can_z && (hz <= 1.75f * h_min_coarsenable);
        if (!do_x && !do_y && !do_z) break;

        const int ncx = do_x ? nextDim(cx) : cx;
        const int ncy = do_y ? nextDim(cy) : cy;
        const int ncz = do_z ? nextDim(cz) : cz;
        hx = do_x ? (hx * 2.0f) : hx;
        hy = do_y ? (hy * 2.0f) : hy;
        hz = do_z ? (hz * 2.0f) : hz;
        cx = ncx;
        cy = ncy;
        cz = ncz;
    }

    built_world_min_ = cfg_.world_min;
    built_world_max_ = cfg_.world_max;
    solid_dirty_ = true;
}

void FVioFluidSim3D::RebuildMultigridOperators() {
    if (mg_levels_.empty()) return;
    auto& lvl0 = mg_levels_[0];
    lvl0.solid = solid_;

    uint32_t solid_cnt0 = 0;
    for (uint8_t s : lvl0.solid) solid_cnt0 += (s != 0u) ? 1u : 0u;
    lvl0.has_solids = (solid_cnt0 > 0u);
    stats_.solid_voxel_count = solid_cnt0;
    stats_.multigrid_levels = static_cast<int>(mg_levels_.size());

    // Coarsen solid mask: coarse cell is solid iff ALL of its fine children are solid
    // (McAdams et al. 2010: guarantees fluid channels stay connected across coarse levels!)
    for (size_t l = 1; l < mg_levels_.size(); ++l) {
        const auto& f = mg_levels_[l - 1];
        auto& c = mg_levels_[l];
        const size_t fsy = static_cast<size_t>(f.nx);
        const size_t fsz = static_cast<size_t>(f.nx) * static_cast<size_t>(f.ny);
        const size_t csy = static_cast<size_t>(c.nx);
        const size_t csz = static_cast<size_t>(c.nx) * static_cast<size_t>(c.ny);
        const bool cx_2 = (f.nx != c.nx);
        const bool cy_2 = (f.ny != c.ny);
        const bool cz_2 = (f.nz != c.nz);

        if (!f.has_solids) {
            std::fill(c.solid.begin(), c.solid.end(), 0u);
            c.has_solids = false;
            continue;
        }
        uint32_t c_solids = 0;
        for (int cz = 0; cz < c.nz; ++cz) {
            const int fz0 = cz_2 ? (cz * 2) : cz;
            const int fz1 = cz_2 ? std::min(f.nz - 1, fz0 + 1) : cz;
            for (int cy = 0; cy < c.ny; ++cy) {
                const int fy0 = cy_2 ? (cy * 2) : cy;
                const int fy1 = cy_2 ? std::min(f.ny - 1, fy0 + 1) : cy;
                const size_t crow = static_cast<size_t>(cz) * csz + static_cast<size_t>(cy) * csy;
                for (int cx = 0; cx < c.nx; ++cx) {
                    const int fx0 = cx_2 ? (cx * 2) : cx;
                    const int fx1 = cx_2 ? std::min(f.nx - 1, fx0 + 1) : cx;
                    bool all_solid = true;
                    for (int fz = fz0; fz <= fz1 && all_solid; ++fz) {
                        for (int fy = fy0; fy <= fy1 && all_solid; ++fy) {
                            const size_t frow = static_cast<size_t>(fz) * fsz + static_cast<size_t>(fy) * fsy;
                            for (int fx = fx0; fx <= fx1; ++fx) {
                                if (f.solid[frow + static_cast<size_t>(fx)] == 0u) {
                                    all_solid = false;
                                    break;
                                }
                            }
                        }
                    }
                    const uint8_t sv = all_solid ? 1u : 0u;
                    c.solid[crow + static_cast<size_t>(cx)] = sv;
                    c_solids += sv;
                }
            }
        }
        c.has_solids = (c_solids > 0u);
    }

    // Build exact anisotropic finite-volume Neumann solid / exact face-Dirichlet (p_wall=0 -> +2*w) or Neumann outer diagonal
    const float open_f = cfg_.open_boundaries ? 2.0f : 0.0f;
    for (auto& lvl : mg_levels_) {
        const int nx = lvl.nx, ny = lvl.ny, nz = lvl.nz;
        const size_t sy = static_cast<size_t>(nx);
        const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        const float wx = lvl.wx, wy = lvl.wy, wz = lvl.wz;
        for (int z = 0; z < nz; ++z) {
            const size_t z_off = static_cast<size_t>(z) * sz;
            for (int y = 0; y < ny; ++y) {
                const size_t row = z_off + static_cast<size_t>(y) * sy;
                for (int x = 0; x < nx; ++x) {
                    const size_t i = row + static_cast<size_t>(x);
                    if (lvl.solid[i] != 0u) {
                        lvl.diag[i] = 0.0f;
                        lvl.inv_diag[i] = 0.0f;
                        lvl.p[i] = 0.0f;
                        continue;
                    }
                    float d = 0.0f;
                    d += (x > 0) ? (lvl.solid[i - 1u] == 0u ? wx : 0.0f) : (open_f * wx);
                    d += (x + 1 < nx) ? (lvl.solid[i + 1u] == 0u ? wx : 0.0f) : (open_f * wx);
                    d += (y > 0) ? (lvl.solid[i - sy] == 0u ? wy : 0.0f) : (open_f * wy);
                    d += (y + 1 < ny) ? (lvl.solid[i + sy] == 0u ? wy : 0.0f) : (open_f * wy);
                    d += (z > 0) ? (lvl.solid[i - sz] == 0u ? wz : 0.0f) : (open_f * wz);
                    d += (z + 1 < nz) ? (lvl.solid[i + sz] == 0u ? wz : 0.0f) : (open_f * wz);
                    lvl.diag[i] = d;
                    lvl.inv_diag[i] = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                    if (d <= 1e-12f) lvl.p[i] = 0.0f;
                }
            }
        }
    }
    built_open_boundaries_ = cfg_.open_boundaries;
    solid_dirty_ = false;
}

void FVioFluidSim3D::Reset() {
    const size_t n = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz);
    const size_t nu = static_cast<size_t>(cfg_.nx + 1) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz);
    const size_t nv = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny + 1) * static_cast<size_t>(cfg_.nz);
    const size_t nw = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz + 1);

    u_face_.assign(nu, 0.0f); v_face_.assign(nv, 0.0f); w_face_.assign(nw, 0.0f);
    u_tmp_.assign(nu, 0.0f);  v_tmp_.assign(nv, 0.0f);  w_tmp_.assign(nw, 0.0f);

    vx_.assign(n, 0.0f); vy_.assign(n, 0.0f); vz_.assign(n, 0.0f);
    density_.assign(n, 0.0f); density_tmp_.assign(n, 0.0f);
    temp_.assign(n, 0.0f); temp_tmp_.assign(n, 0.0f);
    fuel_.assign(n, 0.0f); fuel_tmp_.assign(n, 0.0f);
    div_.assign(n, 0.0f);
    curl_x_.assign(n, 0.0f); curl_y_.assign(n, 0.0f); curl_z_.assign(n, 0.0f); curl_mag_.assign(n, 0.0f);

    solid_.assign(n, 0u);
    solid_persistent_.assign(n, 0u);
    solid_vx_.assign(n, 0.0f); solid_vy_.assign(n, 0.0f); solid_vz_.assign(n, 0.0f);

    stats_ = {};
    BuildMultigridHierarchy();
    RebuildMultigridOperators();
}

void FVioFluidSim3D::SyncCellVelocityFromFaces() {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const size_t c_row = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx);
            const size_t u_row = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            const size_t v_row0 = (static_cast<size_t>(z) * static_cast<size_t>(ny + 1) + static_cast<size_t>(y)) * static_cast<size_t>(nx);
            const size_t v_row1 = v_row0 + static_cast<size_t>(nx);
            const size_t w_row0 = c_row;
            const size_t w_row1 = c_row + static_cast<size_t>(nx) * static_cast<size_t>(ny);
            for (int x = 0; x < nx; ++x) {
                const size_t i = c_row + static_cast<size_t>(x);
                if (solid_[i] != 0u) {
                    vx_[i] = solid_vx_[i];
                    vy_[i] = solid_vy_[i];
                    vz_[i] = solid_vz_[i];
                } else {
                    vx_[i] = 0.5f * (u_face_[u_row + static_cast<size_t>(x)] + u_face_[u_row + static_cast<size_t>(x) + 1u]);
                    vy_[i] = 0.5f * (v_face_[v_row0 + static_cast<size_t>(x)] + v_face_[v_row1 + static_cast<size_t>(x)]);
                    vz_[i] = 0.5f * (w_face_[w_row0 + static_cast<size_t>(x)] + w_face_[w_row1 + static_cast<size_t>(x)]);
                }
            }
        }
    }
}

void FVioFluidSim3D::EnforceSolidFaceVelocities() {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t csy = static_cast<size_t>(nx);
    const size_t csz = static_cast<size_t>(nx) * static_cast<size_t>(ny);

    // X-faces
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const size_t crow = static_cast<size_t>(z) * csz + static_cast<size_t>(y) * csy;
            const size_t urow = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            if (!cfg_.open_boundaries) {
                u_face_[urow] = 0.0f;
                u_face_[urow + static_cast<size_t>(nx)] = 0.0f;
            }
            if (solid_[crow] != 0u) u_face_[urow] = solid_vx_[crow];
            if (solid_[crow + static_cast<size_t>(nx - 1)] != 0u) u_face_[urow + static_cast<size_t>(nx)] = solid_vx_[crow + static_cast<size_t>(nx - 1)];
            for (int x = 1; x < nx; ++x) {
                const size_t l = crow + static_cast<size_t>(x - 1);
                const size_t r = l + 1u;
                const uint8_t sl = solid_[l];
                const uint8_t sr = solid_[r];
                if (sl != 0u || sr != 0u) {
                    if (sl != 0u && sr != 0u) u_face_[urow + static_cast<size_t>(x)] = 0.5f * (solid_vx_[l] + solid_vx_[r]);
                    else if (sl != 0u) u_face_[urow + static_cast<size_t>(x)] = solid_vx_[l];
                    else u_face_[urow + static_cast<size_t>(x)] = solid_vx_[r];
                }
            }
        }
    }

    // Y-faces
    for (int z = 0; z < nz; ++z) {
        const size_t cz_off = static_cast<size_t>(z) * csz;
        const size_t vz_off = static_cast<size_t>(z) * static_cast<size_t>(ny + 1) * static_cast<size_t>(nx);
        for (int x = 0; x < nx; ++x) {
            if (!cfg_.open_boundaries) {
                v_face_[vz_off + static_cast<size_t>(x)] = 0.0f;
                v_face_[vz_off + static_cast<size_t>(ny) * csy + static_cast<size_t>(x)] = 0.0f;
            }
            if (solid_[cz_off + static_cast<size_t>(x)] != 0u) {
                v_face_[vz_off + static_cast<size_t>(x)] = solid_vy_[cz_off + static_cast<size_t>(x)];
            }
            if (solid_[cz_off + static_cast<size_t>(ny - 1) * csy + static_cast<size_t>(x)] != 0u) {
                v_face_[vz_off + static_cast<size_t>(ny) * csy + static_cast<size_t>(x)] =
                    solid_vy_[cz_off + static_cast<size_t>(ny - 1) * csy + static_cast<size_t>(x)];
            }
        }
        for (int y = 1; y < ny; ++y) {
            const size_t lrow = cz_off + static_cast<size_t>(y - 1) * csy;
            const size_t rrow = lrow + csy;
            const size_t vrow = vz_off + static_cast<size_t>(y) * csy;
            for (int x = 0; x < nx; ++x) {
                const size_t l = lrow + static_cast<size_t>(x);
                const size_t r = rrow + static_cast<size_t>(x);
                const uint8_t sl = solid_[l];
                const uint8_t sr = solid_[r];
                if (sl != 0u || sr != 0u) {
                    if (sl != 0u && sr != 0u) v_face_[vrow + static_cast<size_t>(x)] = 0.5f * (solid_vy_[l] + solid_vy_[r]);
                    else if (sl != 0u) v_face_[vrow + static_cast<size_t>(x)] = solid_vy_[l];
                    else v_face_[vrow + static_cast<size_t>(x)] = solid_vy_[r];
                }
            }
        }
    }

    // Z-faces
    for (int y = 0; y < ny; ++y) {
        const size_t y_off = static_cast<size_t>(y) * csy;
        for (int x = 0; x < nx; ++x) {
            const size_t c_bot = y_off + static_cast<size_t>(x);
            const size_t c_top = static_cast<size_t>(nz - 1) * csz + c_bot;
            if (!cfg_.open_boundaries) {
                w_face_[c_bot] = 0.0f;
                w_face_[static_cast<size_t>(nz) * csz + c_bot] = 0.0f;
            }
            if (solid_[c_bot] != 0u) w_face_[c_bot] = solid_vz_[c_bot];
            if (solid_[c_top] != 0u) w_face_[static_cast<size_t>(nz) * csz + c_bot] = solid_vz_[c_top];
        }
    }
    for (int z = 1; z < nz; ++z) {
        const size_t l_off = static_cast<size_t>(z - 1) * csz;
        const size_t r_off = l_off + csz;
        for (size_t k = 0; k < csz; ++k) {
            const size_t l = l_off + k;
            const size_t r = r_off + k;
            const uint8_t sl = solid_[l];
            const uint8_t sr = solid_[r];
            if (sl != 0u || sr != 0u) {
                if (sl != 0u && sr != 0u) w_face_[r] = 0.5f * (solid_vz_[l] + solid_vz_[r]);
                else if (sl != 0u) w_face_[r] = solid_vz_[l];
                else w_face_[r] = solid_vz_[r];
            }
        }
    }
}

void FVioFluidSim3D::InjectSphere(float cx, float cy, float cz, float radius_norm,
                                  float density_add, float temp_add, float fuel_add,
                                  float vx, float vy, float vz) {
    const float r2 = std::max(1e-5f, radius_norm * radius_norm);
    const float inv_nx = 1.0f / static_cast<float>(cfg_.nx);
    const float inv_ny = 1.0f / static_cast<float>(cfg_.ny);
    const float inv_nz = 1.0f / static_cast<float>(cfg_.nz);
    for (int z = 1; z < cfg_.nz - 1; ++z) {
        const float fz = (static_cast<float>(z) + 0.5f) * inv_nz - cz;
        for (int y = 1; y < cfg_.ny - 1; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) * inv_ny - cy;
            for (int x = 1; x < cfg_.nx - 1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * inv_nx - cx;
                const float d2 = fx * fx + fy * fy + fz * fz;
                if (d2 < r2) {
                    const size_t i = Idx(x, y, z);
                    if (solid_[i] != 0u) continue;
                    const float w = 1.0f - std::sqrt(d2 / r2);
                    density_[i] = std::min(4.0f, density_[i] + density_add * w);
                    temp_[i] = std::min(5.0f, temp_[i] + temp_add * w);
                    fuel_[i] = std::min(3.0f, fuel_[i] + fuel_add * w);
                    const float dvx = vx * w;
                    const float dvy = vy * w;
                    const float dvz = vz * w;
                    vx_[i] += dvx;
                    vy_[i] += dvy;
                    vz_[i] += dvz;
                    u_face_[UIdx(x, y, z)] += 0.5f * dvx;
                    u_face_[UIdx(x + 1, y, z)] += 0.5f * dvx;
                    v_face_[VIdx(x, y, z)] += 0.5f * dvy;
                    v_face_[VIdx(x, y + 1, z)] += 0.5f * dvy;
                    w_face_[WIdx(x, y, z)] += 0.5f * dvz;
                    w_face_[WIdx(x, y, z + 1)] += 0.5f * dvz;
                }
            }
        }
    }
}

void FVioFluidSim3D::InjectExplosion(float cx, float cy, float cz, float radius_norm,
                                     float blast_speed, float temp_add,
                                     float fuel_add, float soot_add) {
    const float r = std::max(1e-3f, radius_norm);
    const float r2 = r * r;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const float inv_nx = 1.0f / static_cast<float>(nx);
    const float inv_ny = 1.0f / static_cast<float>(ny);
    const float inv_nz = 1.0f / static_cast<float>(nz);
    for (int z = 1; z < nz - 1; ++z) {
        const float fz = (static_cast<float>(z) + 0.5f) * inv_nz - cz;
        for (int y = 1; y < ny - 1; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) * inv_ny - cy;
            for (int x = 1; x < nx - 1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * inv_nx - cx;
                const float d2 = fx * fx + fy * fy + fz * fz;
                if (d2 >= r2) continue;
                const size_t i = Idx(x, y, z);
                if (solid_[i] != 0u) continue;
                const float dist = std::sqrt(d2);
                const float u = dist / r;
                const float core_w = 1.0f - u;
                const float shell_w = std::max(0.0f, 1.0f - std::fabs(u - 0.55f) * 2.2f);
                density_[i] = std::min(4.0f, density_[i] + soot_add * (0.45f * core_w + 0.85f * shell_w));
                temp_[i] = std::min(5.0f, temp_[i] + temp_add * core_w * core_w);
                fuel_[i] = std::min(3.0f, fuel_[i] + fuel_add * core_w);
                float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
                if (dist > 1e-5f) {
                    const float inv_d = 1.0f / dist;
                    const float v_mag = blast_speed * (1.0f - u * u);
                    dvx = fx * inv_d * v_mag;
                    dvy = fy * inv_d * v_mag;
                    dvz = fz * inv_d * v_mag;
                } else {
                    dvz = blast_speed * 0.5f;
                }
                vx_[i] += dvx;
                vy_[i] += dvy;
                vz_[i] += dvz;
                u_face_[UIdx(x, y, z)] += 0.5f * dvx;
                u_face_[UIdx(x + 1, y, z)] += 0.5f * dvx;
                v_face_[VIdx(x, y, z)] += 0.5f * dvy;
                v_face_[VIdx(x, y + 1, z)] += 0.5f * dvy;
                w_face_[WIdx(x, y, z)] += 0.5f * dvz;
                w_face_[WIdx(x, y, z + 1)] += 0.5f * dvz;
            }
        }
    }
}

void FVioFluidSim3D::InjectWorldVelocityImpulse(const FVector& world_pos_cm, double radius_cm,
                                                const FVector& world_dv_cm_s, float vorticity_boost) {
    float gcx = 0.0f, gcy = 0.0f, gcz = 0.0f;
    WorldToGrid(world_pos_cm, gcx, gcy, gcz);
    const FVector extent = cfg_.world_max - cfg_.world_min;
    const double dx = std::max(1e-3, extent.X / static_cast<double>(cfg_.nx));
    const double dy = std::max(1e-3, extent.Y / static_cast<double>(cfg_.ny));
    const double dz = std::max(1e-3, extent.Z / static_cast<double>(cfg_.nz));
    const double r = std::max(radius_cm, std::min({dx, dy, dz}) * 0.75);
    const int rx = std::max(1, static_cast<int>(std::ceil(r / dx)));
    const int ry = std::max(1, static_cast<int>(std::ceil(r / dy)));
    const int rz = std::max(1, static_cast<int>(std::ceil(r / dz)));
    const int x0 = std::max(0, static_cast<int>(std::floor(gcx)) - rx);
    const int x1 = std::min(cfg_.nx - 1, static_cast<int>(std::floor(gcx)) + rx);
    const int y0 = std::max(0, static_cast<int>(std::floor(gcy)) - ry);
    const int y1 = std::min(cfg_.ny - 1, static_cast<int>(std::floor(gcy)) + ry);
    const int z0 = std::max(0, static_cast<int>(std::floor(gcz)) - rz);
    const int z1 = std::min(cfg_.nz - 1, static_cast<int>(std::floor(gcz)) + rz);
    const FVector dv_grid = WorldToGridVelocity(world_dv_cm_s);
    const double r2 = r * r;

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const size_t i = Idx(x, y, z);
                if (solid_[i] != 0u) continue;
                const FVector vp = GridToWorld(static_cast<float>(x) + 0.5f,
                                               static_cast<float>(y) + 0.5f,
                                               static_cast<float>(z) + 0.5f);
                const FVector diff = vp - world_pos_cm;
                const double d2 = diff.SizeSquared();
                if (d2 >= r2) continue;
                const float w = static_cast<float>(1.0 - std::sqrt(d2 / r2));
                FVector add_v = dv_grid * static_cast<double>(w);
                if (vorticity_boost > 1e-4f && d2 > 1e-6) {
                    const FVector n = diff / std::sqrt(d2);
                    const FVector swirl = FVector::CrossProduct(dv_grid, n);
                    add_v += FVector::CrossProduct(n, swirl) * static_cast<double>(vorticity_boost * w * 0.5f);
                }
                const float ax = static_cast<float>(add_v.X);
                const float ay = static_cast<float>(add_v.Y);
                const float az = static_cast<float>(add_v.Z);
                vx_[i] += ax; vy_[i] += ay; vz_[i] += az;
                u_face_[UIdx(x, y, z)] += 0.5f * ax; u_face_[UIdx(x + 1, y, z)] += 0.5f * ax;
                v_face_[VIdx(x, y, z)] += 0.5f * ay; v_face_[VIdx(x, y + 1, z)] += 0.5f * ay;
                w_face_[WIdx(x, y, z)] += 0.5f * az; w_face_[WIdx(x, y, z + 1)] += 0.5f * az;
            }
        }
    }
}

void FVioFluidSim3D::ClearObstacles(bool clear_persistent) {
    bool changed = false;
    const size_t n = solid_.size();
    for (size_t i = 0; i < n; ++i) {
        if (clear_persistent || solid_persistent_[i] == 0u) {
            if (solid_[i] != 0u) changed = true;
            solid_[i] = 0u;
            if (clear_persistent) solid_persistent_[i] = 0u;
            solid_vx_[i] = 0.0f;
            solid_vy_[i] = 0.0f;
            solid_vz_[i] = 0.0f;
        }
    }
    if (changed) solid_dirty_ = true;
}

void FVioFluidSim3D::SetSolidVoxel(int x, int y, int z, bool is_solid,
                                   float vx_grid, float vy_grid, float vz_grid,
                                   bool persistent) {
    if (x < 0 || x >= cfg_.nx || y < 0 || y >= cfg_.ny || z < 0 || z >= cfg_.nz) return;
    const size_t i = Idx(x, y, z);
    const uint8_t ns = is_solid ? 1u : 0u;
    if (solid_[i] != ns) solid_dirty_ = true;
    solid_[i] = ns;
    if (persistent) solid_persistent_[i] = ns;
    if (is_solid) {
        solid_vx_[i] = vx_grid;
        solid_vy_[i] = vy_grid;
        solid_vz_[i] = vz_grid;
        vx_[i] = vx_grid;
        vy_[i] = vy_grid;
        vz_[i] = vz_grid;
    } else {
        solid_vx_[i] = solid_vy_[i] = solid_vz_[i] = 0.0f;
    }
}

bool FVioFluidSim3D::IsSolidVoxel(int x, int y, int z) const {
    if (x < 0 || x >= cfg_.nx || y < 0 || y >= cfg_.ny || z < 0 || z >= cfg_.nz) return false;
    return solid_[Idx(x, y, z)] != 0u;
}

void FVioFluidSim3D::InjectWakeShell(int x, int y, int z, const FVector& normal,
                                     const FVector& solid_vel_grid,
                                     float wake_vorticity_scale, float wake_blend) {
    if (x < 0 || x >= cfg_.nx || y < 0 || y >= cfg_.ny || z < 0 || z >= cfg_.nz) return;
    const size_t i = Idx(x, y, z);
    if (solid_[i] != 0u) return;
    const double speed2 = solid_vel_grid.SizeSquared();
    if (speed2 < 1e-8) return;

    const FVector fvel(vx_[i], vy_[i], vz_[i]);
    const FVector slip = solid_vel_grid - fvel;
    const double n_dot_v = FVector::DotProduct(solid_vel_grid, normal);
    // Leading side pushes fluid ahead; trailing/side boundary layer sheds shear wake vorticity!
    const FVector tang_slip = slip - normal * FVector::DotProduct(slip, normal);
    FVector dv = slip * static_cast<double>(std::clamp(wake_blend, 0.0f, 0.85f));
    if (wake_vorticity_scale > 1e-4f) {
        // Transverse shear + trailing vortex rollup behind moving obstacle (n . v < 0 is wake side)
        const double wake_weight = (n_dot_v < 0.0) ? 1.0 : 0.45;
        const FVector shed_axis = FVector::CrossProduct(normal, solid_vel_grid);
        const FVector vortex_kick = FVector::CrossProduct(shed_axis, normal);
        dv += (tang_slip * 0.4 + vortex_kick * 0.35) * static_cast<double>(wake_vorticity_scale) * wake_weight;
    }
    const float dvx = static_cast<float>(dv.X);
    const float dvy = static_cast<float>(dv.Y);
    const float dvz = static_cast<float>(dv.Z);
    vx_[i] += dvx; vy_[i] += dvy; vz_[i] += dvz;
    u_face_[UIdx(x, y, z)] += 0.5f * dvx; u_face_[UIdx(x + 1, y, z)] += 0.5f * dvx;
    v_face_[VIdx(x, y, z)] += 0.5f * dvy; v_face_[VIdx(x, y + 1, z)] += 0.5f * dvy;
    w_face_[WIdx(x, y, z)] += 0.5f * dvz; w_face_[WIdx(x, y, z + 1)] += 0.5f * dvz;
}

void FVioFluidSim3D::RasterizeSphereObstacle(const FVector& world_center, double radius_cm,
                                             const FVector& world_vel_cm_s, bool persistent,
                                             float wake_vorticity_scale, float wake_blend) {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double dx = std::max(1e-3, ext.X / static_cast<double>(cfg_.nx));
    const double dy = std::max(1e-3, ext.Y / static_cast<double>(cfg_.ny));
    const double dz = std::max(1e-3, ext.Z / static_cast<double>(cfg_.nz));
    const double cell_pad = std::max({dx, dy, dz}) * 1.5;
    const double r = std::max(0.5 * std::min({dx, dy, dz}), radius_cm);
    const double outer_r = r + cell_pad;

    float gxmin, gymin, gzmin, gxmax, gymax, gzmax;
    WorldToGrid(world_center - FVector(outer_r, outer_r, outer_r), gxmin, gymin, gzmin);
    WorldToGrid(world_center + FVector(outer_r, outer_r, outer_r), gxmax, gymax, gzmax);
    const int x0 = std::max(0, static_cast<int>(std::floor(gxmin)));
    const int x1 = std::min(cfg_.nx - 1, static_cast<int>(std::ceil(gxmax)));
    const int y0 = std::max(0, static_cast<int>(std::floor(gymin)));
    const int y1 = std::min(cfg_.ny - 1, static_cast<int>(std::ceil(gymax)));
    const int z0 = std::max(0, static_cast<int>(std::floor(gzmin)));
    const int z1 = std::min(cfg_.nz - 1, static_cast<int>(std::ceil(gzmax)));
    if (x0 > x1 || y0 > y1 || z0 > z1) return;

    const FVector vg = WorldToGridVelocity(world_vel_cm_s);
    const double r2 = r * r;
    const double outer_r2 = outer_r * outer_r;

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const FVector p = GridToWorld(static_cast<float>(x) + 0.5f,
                                              static_cast<float>(y) + 0.5f,
                                              static_cast<float>(z) + 0.5f);
                const FVector d = p - world_center;
                const double d2 = d.SizeSquared();
                if (d2 <= r2) {
                    SetSolidVoxel(x, y, z, true,
                                  static_cast<float>(vg.X), static_cast<float>(vg.Y), static_cast<float>(vg.Z),
                                  persistent);
                } else if (d2 <= outer_r2 && vg.SizeSquared() > 1e-8) {
                    const FVector n = d / std::sqrt(std::max(d2, 1e-12));
                    const float falloff = static_cast<float>(1.0 - (std::sqrt(d2) - r) / std::max(cell_pad, 1e-4));
                    InjectWakeShell(x, y, z, n, vg * static_cast<double>(falloff), wake_vorticity_scale, wake_blend);
                }
            }
        }
    }
    EnforceSolidFaceVelocities();
}

void FVioFluidSim3D::RasterizeBoxObstacle(const FVector& world_center, const FVector& half_extents_cm,
                                          const FQuat& world_rot, const FVector& world_vel_cm_s,
                                          const FVector& world_ang_vel_rad_s, bool persistent,
                                          float wake_vorticity_scale, float wake_blend) {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double dx = std::max(1e-3, ext.X / static_cast<double>(cfg_.nx));
    const double dy = std::max(1e-3, ext.Y / static_cast<double>(cfg_.ny));
    const double dz = std::max(1e-3, ext.Z / static_cast<double>(cfg_.nz));
    const double cell_pad = std::max({dx, dy, dz}) * 1.5;
    const FVector he(std::max(0.5 * dx, std::fabs(half_extents_cm.X)),
                     std::max(0.5 * dy, std::fabs(half_extents_cm.Y)),
                     std::max(0.5 * dz, std::fabs(half_extents_cm.Z)));
    const double bound_r = he.Size() + cell_pad;

    float gxmin, gymin, gzmin, gxmax, gymax, gzmax;
    WorldToGrid(world_center - FVector(bound_r, bound_r, bound_r), gxmin, gymin, gzmin);
    WorldToGrid(world_center + FVector(bound_r, bound_r, bound_r), gxmax, gymax, gzmax);
    const int x0 = std::max(0, static_cast<int>(std::floor(gxmin)));
    const int x1 = std::min(cfg_.nx - 1, static_cast<int>(std::ceil(gxmax)));
    const int y0 = std::max(0, static_cast<int>(std::floor(gymin)));
    const int y1 = std::min(cfg_.ny - 1, static_cast<int>(std::ceil(gymax)));
    const int z0 = std::max(0, static_cast<int>(std::floor(gzmin)));
    const int z1 = std::min(cfg_.nz - 1, static_cast<int>(std::ceil(gzmax)));
    if (x0 > x1 || y0 > y1 || z0 > z1) return;

    const FQuat q = world_rot.GetNormalized();
    const FQuat q_inv = q.Inverse();

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const FVector p = GridToWorld(static_cast<float>(x) + 0.5f,
                                              static_cast<float>(y) + 0.5f,
                                              static_cast<float>(z) + 0.5f);
                const FVector rel_w = p - world_center;
                const FVector loc = q_inv.RotateVector(rel_w);
                const FVector qv(std::fabs(loc.X) - he.X,
                                 std::fabs(loc.Y) - he.Y,
                                 std::fabs(loc.Z) - he.Z);
                const double outside_d = FVector(std::max(qv.X, 0.0), std::max(qv.Y, 0.0), std::max(qv.Z, 0.0)).Size();
                const double inside_d = std::min(std::max({qv.X, qv.Y, qv.Z}), 0.0);
                const double sdf = outside_d + inside_d;
                if (sdf <= 0.0) {
                    const FVector v_pt = world_vel_cm_s + FVector::CrossProduct(world_ang_vel_rad_s, rel_w);
                    const FVector vg = WorldToGridVelocity(v_pt);
                    SetSolidVoxel(x, y, z, true,
                                  static_cast<float>(vg.X), static_cast<float>(vg.Y), static_cast<float>(vg.Z),
                                  persistent);
                } else if (sdf <= cell_pad) {
                    const FVector v_pt = world_vel_cm_s + FVector::CrossProduct(world_ang_vel_rad_s, rel_w);
                    const FVector vg = WorldToGridVelocity(v_pt);
                    if (vg.SizeSquared() > 1e-8) {
                        const FVector clamped_loc(std::clamp(loc.X, -he.X, he.X),
                                                  std::clamp(loc.Y, -he.Y, he.Y),
                                                  std::clamp(loc.Z, -he.Z, he.Z));
                        const FVector n_loc = (loc - clamped_loc).GetSafeNormal(1e-6, FVector::UpVector);
                        const FVector n_w = q.RotateVector(n_loc);
                        const float falloff = static_cast<float>(1.0 - sdf / std::max(cell_pad, 1e-4));
                        InjectWakeShell(x, y, z, n_w, vg * static_cast<double>(falloff), wake_vorticity_scale, wake_blend);
                    }
                }
            }
        }
    }
    EnforceSolidFaceVelocities();
}

void FVioFluidSim3D::RasterizeCapsuleObstacle(const FVector& world_p0, const FVector& world_p1,
                                              double radius_cm, const FVector& world_vel_cm_s,
                                              bool persistent,
                                              float wake_vorticity_scale, float wake_blend) {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double dx = std::max(1e-3, ext.X / static_cast<double>(cfg_.nx));
    const double dy = std::max(1e-3, ext.Y / static_cast<double>(cfg_.ny));
    const double dz = std::max(1e-3, ext.Z / static_cast<double>(cfg_.nz));
    const double cell_pad = std::max({dx, dy, dz}) * 1.5;
    const double r = std::max(0.5 * std::min({dx, dy, dz}), radius_cm);
    const double outer_r = r + cell_pad;

    const FVector bmin(std::min(world_p0.X, world_p1.X) - outer_r,
                       std::min(world_p0.Y, world_p1.Y) - outer_r,
                       std::min(world_p0.Z, world_p1.Z) - outer_r);
    const FVector bmax(std::max(world_p0.X, world_p1.X) + outer_r,
                       std::max(world_p0.Y, world_p1.Y) + outer_r,
                       std::max(world_p0.Z, world_p1.Z) + outer_r);
    float gxmin, gymin, gzmin, gxmax, gymax, gzmax;
    WorldToGrid(bmin, gxmin, gymin, gzmin);
    WorldToGrid(bmax, gxmax, gymax, gzmax);
    const int x0 = std::max(0, static_cast<int>(std::floor(gxmin)));
    const int x1 = std::min(cfg_.nx - 1, static_cast<int>(std::ceil(gxmax)));
    const int y0 = std::max(0, static_cast<int>(std::floor(gymin)));
    const int y1 = std::min(cfg_.ny - 1, static_cast<int>(std::ceil(gymax)));
    const int z0 = std::max(0, static_cast<int>(std::floor(gzmin)));
    const int z1 = std::min(cfg_.nz - 1, static_cast<int>(std::ceil(gzmax)));
    if (x0 > x1 || y0 > y1 || z0 > z1) return;

    const FVector ab = world_p1 - world_p0;
    const double ab2 = ab.SizeSquared();
    const FVector vg = WorldToGridVelocity(world_vel_cm_s);
    const double r2 = r * r;
    const double outer_r2 = outer_r * outer_r;

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const FVector p = GridToWorld(static_cast<float>(x) + 0.5f,
                                              static_cast<float>(y) + 0.5f,
                                              static_cast<float>(z) + 0.5f);
                const double t = (ab2 > 1e-8) ? std::clamp(FVector::DotProduct(p - world_p0, ab) / ab2, 0.0, 1.0) : 0.0;
                const FVector closest = world_p0 + ab * t;
                const FVector d = p - closest;
                const double d2 = d.SizeSquared();
                if (d2 <= r2) {
                    SetSolidVoxel(x, y, z, true,
                                  static_cast<float>(vg.X), static_cast<float>(vg.Y), static_cast<float>(vg.Z),
                                  persistent);
                } else if (d2 <= outer_r2 && vg.SizeSquared() > 1e-8) {
                    const FVector n = d / std::sqrt(std::max(d2, 1e-12));
                    const float falloff = static_cast<float>(1.0 - (std::sqrt(d2) - r) / std::max(cell_pad, 1e-4));
                    InjectWakeShell(x, y, z, n, vg * static_cast<double>(falloff), wake_vorticity_scale, wake_blend);
                }
            }
        }
    }
    EnforceSolidFaceVelocities();
}

float FVioFluidSim3D::SampleTrilinear(const std::vector<float>& field, float x, float y, float z) const {
    x = std::clamp(x, 0.0f, static_cast<float>(cfg_.nx - 1) - 1e-4f);
    y = std::clamp(y, 0.0f, static_cast<float>(cfg_.ny - 1) - 1e-4f);
    z = std::clamp(z, 0.0f, static_cast<float>(cfg_.nz - 1) - 1e-4f);
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int z0 = static_cast<int>(std::floor(z));
    const float sx = x - static_cast<float>(x0);
    const float sy = y - static_cast<float>(y0);
    const float sz = z - static_cast<float>(z0);

    const size_t nxs = static_cast<size_t>(cfg_.nx);
    const size_t nys = static_cast<size_t>(cfg_.ny);
    const size_t szs = nxs * nys;
    const size_t b = static_cast<size_t>(z0) * szs + static_cast<size_t>(y0) * nxs + static_cast<size_t>(x0);
    auto lerp = [](float a, float b_v, float t) { return a + (b_v - a) * t; };
    const float c000 = field[b];
    const float c100 = field[b + 1u];
    const float c010 = field[b + nxs];
    const float c110 = field[b + nxs + 1u];
    const float c001 = field[b + szs];
    const float c101 = field[b + szs + 1u];
    const float c011 = field[b + szs + nxs];
    const float c111 = field[b + szs + nxs + 1u];
    return lerp(lerp(lerp(c000, c100, sx), lerp(c010, c110, sx), sy),
                lerp(lerp(c001, c101, sx), lerp(c011, c111, sx), sy), sz);
}

// Staggered face sampling in cell-index coordinates where cell (x,y,z) has center (x+0.5, y+0.5, z+0.5):
// u_face(i, j, k) lives at (i, j + 0.5, k + 0.5)
float FVioFluidSim3D::SampleUFace(float gx, float gy, float gz) const {
    const float fx = std::clamp(gx, 0.0f, static_cast<float>(cfg_.nx) - 1e-4f);
    const float fy = std::clamp(gy - 0.5f, 0.0f, static_cast<float>(cfg_.ny - 1) - 1e-4f);
    const float fz = std::clamp(gz - 0.5f, 0.0f, static_cast<float>(cfg_.nz - 1) - 1e-4f);
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int z0 = static_cast<int>(fz);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float tz = fz - static_cast<float>(z0);
    const size_t ux = static_cast<size_t>(cfg_.nx + 1);
    const size_t uz = ux * static_cast<size_t>(cfg_.ny);
    const size_t b = static_cast<size_t>(z0) * uz + static_cast<size_t>(y0) * ux + static_cast<size_t>(x0);
    const float ix = 1.0f - tx, iy = 1.0f - ty, iz = 1.0f - tz;
    return (u_face_[b] * ix + u_face_[b + 1u] * tx) * (iy * iz) +
           (u_face_[b + ux] * ix + u_face_[b + ux + 1u] * tx) * (ty * iz) +
           (u_face_[b + uz] * ix + u_face_[b + uz + 1u] * tx) * (iy * tz) +
           (u_face_[b + uz + ux] * ix + u_face_[b + uz + ux + 1u] * tx) * (ty * tz);
}

// v_face(i, j, k) lives at (i + 0.5, j, k + 0.5)
float FVioFluidSim3D::SampleVFace(float gx, float gy, float gz) const {
    const float fx = std::clamp(gx - 0.5f, 0.0f, static_cast<float>(cfg_.nx - 1) - 1e-4f);
    const float fy = std::clamp(gy, 0.0f, static_cast<float>(cfg_.ny) - 1e-4f);
    const float fz = std::clamp(gz - 0.5f, 0.0f, static_cast<float>(cfg_.nz - 1) - 1e-4f);
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int z0 = static_cast<int>(fz);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float tz = fz - static_cast<float>(z0);
    const size_t vx_s = static_cast<size_t>(cfg_.nx);
    const size_t vz_s = vx_s * static_cast<size_t>(cfg_.ny + 1);
    const size_t b = static_cast<size_t>(z0) * vz_s + static_cast<size_t>(y0) * vx_s + static_cast<size_t>(x0);
    const float ix = 1.0f - tx, iy = 1.0f - ty, iz = 1.0f - tz;
    return (v_face_[b] * ix + v_face_[b + 1u] * tx) * (iy * iz) +
           (v_face_[b + vx_s] * ix + v_face_[b + vx_s + 1u] * tx) * (ty * iz) +
           (v_face_[b + vz_s] * ix + v_face_[b + vz_s + 1u] * tx) * (iy * tz) +
           (v_face_[b + vz_s + vx_s] * ix + v_face_[b + vz_s + vx_s + 1u] * tx) * (ty * tz);
}

// w_face(i, j, k) lives at (i + 0.5, j + 0.5, k)
float FVioFluidSim3D::SampleWFace(float gx, float gy, float gz) const {
    const float fx = std::clamp(gx - 0.5f, 0.0f, static_cast<float>(cfg_.nx - 1) - 1e-4f);
    const float fy = std::clamp(gy - 0.5f, 0.0f, static_cast<float>(cfg_.ny - 1) - 1e-4f);
    const float fz = std::clamp(gz, 0.0f, static_cast<float>(cfg_.nz) - 1e-4f);
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int z0 = static_cast<int>(fz);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float tz = fz - static_cast<float>(z0);
    const size_t wx_s = static_cast<size_t>(cfg_.nx);
    const size_t wz_s = wx_s * static_cast<size_t>(cfg_.ny);
    const size_t b = static_cast<size_t>(z0) * wz_s + static_cast<size_t>(y0) * wx_s + static_cast<size_t>(x0);
    const float ix = 1.0f - tx, iy = 1.0f - ty, iz = 1.0f - tz;
    return (w_face_[b] * ix + w_face_[b + 1u] * tx) * (iy * iz) +
           (w_face_[b + wx_s] * ix + w_face_[b + wx_s + 1u] * tx) * (ty * iz) +
           (w_face_[b + wz_s] * ix + w_face_[b + wz_s + 1u] * tx) * (iy * tz) +
           (w_face_[b + wz_s + wx_s] * ix + w_face_[b + wz_s + wx_s + 1u] * tx) * (ty * tz);
}

// ============================================================================
// V-Cycle Geometric Multigrid Poisson Solver (Pre-Allocated, Zero Heap Allocs)
// ============================================================================
void FVioFluidSim3D::SmoothRedBlackGS(int level_idx, int iterations, float omega) {
    auto& lvl = mg_levels_[static_cast<size_t>(level_idx)];
    const int nx = lvl.nx, ny = lvl.ny, nz = lvl.nz;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    float* p = lvl.p.data();
    const float* rhs = lvl.rhs.data();
    const float* inv_d = lvl.inv_diag.data();
    const bool pure_gs = (std::fabs(omega - 1.0f) < 1e-5f);
    const float keep = 1.0f - omega;
    const float wx = lvl.wx, wy = lvl.wy, wz = lvl.wz;
    const bool iso = lvl.is_isotropic;
    const float inv_d_aniso = 1.0f / std::max(2.0f * (wx + wy + wz), 1e-6f);

    auto updateBoundaryCell = [&](int x, int y, int z, size_t i) {
        const float id = inv_d[i];
        if (id == 0.0f) {
            p[i] = 0.0f;
            return;
        }
        float sum = rhs[i];
        if (iso) {
            if (x > 0) sum += p[i - 1u];
            if (x + 1 < nx) sum += p[i + 1u];
            if (y > 0) sum += p[i - sy];
            if (y + 1 < ny) sum += p[i + sy];
            if (z > 0) sum += p[i - sz];
            if (z + 1 < nz) sum += p[i + sz];
        } else {
            if (x > 0) sum += wx * p[i - 1u];
            if (x + 1 < nx) sum += wx * p[i + 1u];
            if (y > 0) sum += wy * p[i - sy];
            if (y + 1 < ny) sum += wy * p[i + sy];
            if (z > 0) sum += wz * p[i - sz];
            if (z + 1 < nz) sum += wz * p[i + sz];
        }
        if (pure_gs) p[i] = sum * id;
        else p[i] = keep * p[i] + omega * (sum * id);
    };

    for (int it = 0; it < iterations; ++it) {
        for (int color = 0; color < 2; ++color) {
            for (int z = 0; z < nz; ++z) {
                const bool z_bnd = (z == 0 || z == nz - 1);
                const size_t z_off = static_cast<size_t>(z) * sz;
                for (int y = 0; y < ny; ++y) {
                    const size_t row = z_off + static_cast<size_t>(y) * sy;
                    if (z_bnd || y == 0 || y == ny - 1) {
                        const int xs = ((y + z) & 1) ^ color;
                        for (int x = xs; x < nx; x += 2) {
                            updateBoundaryCell(x, y, z, row + static_cast<size_t>(x));
                        }
                    } else {
                        if (((y + z) & 1) == color) {
                            updateBoundaryCell(0, y, z, row);
                        }
                        const int xs = 1 + (((1 + y + z) & 1) ^ color);
                        if (iso) {
                            if (pure_gs && !lvl.has_solids) {
                                constexpr float kInv6 = 1.0f / 6.0f;
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    p[i] = (rhs[i] + p[i - 1u] + p[i + 1u] +
                                            p[i - sy] + p[i + sy] +
                                            p[i - sz] + p[i + sz]) * kInv6;
                                }
                            } else if (pure_gs) {
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    p[i] = (rhs[i] + p[i - 1u] + p[i + 1u] +
                                            p[i - sy] + p[i + sy] +
                                            p[i - sz] + p[i + sz]) * inv_d[i];
                                }
                            } else if (!lvl.has_solids) {
                                const float w_inv6 = omega * (1.0f / 6.0f);
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    const float sum = rhs[i] + p[i - 1u] + p[i + 1u] +
                                                      p[i - sy] + p[i + sy] +
                                                      p[i - sz] + p[i + sz];
                                    p[i] = keep * p[i] + sum * w_inv6;
                                }
                            } else {
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    const float id = inv_d[i];
                                    if (id == 0.0f) {
                                        p[i] = 0.0f;
                                        continue;
                                    }
                                    const float sum = rhs[i] + p[i - 1u] + p[i + 1u] +
                                                      p[i - sy] + p[i + sy] +
                                                      p[i - sz] + p[i + sz];
                                    p[i] = keep * p[i] + omega * (sum * id);
                                }
                            }
                        } else if (!lvl.has_solids) {
                            const float c_rhs = (pure_gs ? 1.0f : omega) * inv_d_aniso;
                            const float c_x = wx * c_rhs;
                            const float c_y = wy * c_rhs;
                            const float c_z = wz * c_rhs;
                            if (pure_gs) {
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    p[i] = rhs[i] * c_rhs +
                                           (p[i - 1u] + p[i + 1u]) * c_x +
                                           (p[i - sy] + p[i + sy]) * c_y +
                                           (p[i - sz] + p[i + sz]) * c_z;
                                }
                            } else {
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    p[i] = keep * p[i] + rhs[i] * c_rhs +
                                           (p[i - 1u] + p[i + 1u]) * c_x +
                                           (p[i - sy] + p[i + sy]) * c_y +
                                           (p[i - sz] + p[i + sz]) * c_z;
                                }
                            }
                        } else {
                            if (pure_gs) {
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    const float id = inv_d[i];
                                    if (id == 0.0f) {
                                        p[i] = 0.0f;
                                        continue;
                                    }
                                    const float sum = rhs[i] + wx * (p[i - 1u] + p[i + 1u]) +
                                                      wy * (p[i - sy] + p[i + sy]) +
                                                      wz * (p[i - sz] + p[i + sz]);
                                    p[i] = sum * id;
                                }
                            } else {
                                for (int x = xs; x < nx - 1; x += 2) {
                                    const size_t i = row + static_cast<size_t>(x);
                                    const float id = inv_d[i];
                                    if (id == 0.0f) {
                                        p[i] = 0.0f;
                                        continue;
                                    }
                                    const float sum = rhs[i] + wx * (p[i - 1u] + p[i + 1u]) +
                                                      wy * (p[i - sy] + p[i + sy]) +
                                                      wz * (p[i - sz] + p[i + sz]);
                                    p[i] = keep * p[i] + omega * (sum * id);
                                }
                            }
                        }
                        if (((nx - 1 + y + z) & 1) == color) {
                            updateBoundaryCell(nx - 1, y, z, row + static_cast<size_t>(nx - 1));
                        }
                    }
                }
            }
        }
    }
}

void FVioFluidSim3D::ComputeResidual(int level_idx) {
    auto& lvl = mg_levels_[static_cast<size_t>(level_idx)];
    const int nx = lvl.nx, ny = lvl.ny, nz = lvl.nz;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const float* p = lvl.p.data();
    const float* rhs = lvl.rhs.data();
    const float* d = lvl.diag.data();
    float* res = lvl.res.data();
    const float wx = lvl.wx, wy = lvl.wy, wz = lvl.wz;
    const bool iso = lvl.is_isotropic;
    const float d_aniso = 2.0f * (wx + wy + wz);

    auto evalBoundary = [&](int x, int y, int z, size_t i) {
        const float di = d[i];
        if (di == 0.0f) {
            res[i] = 0.0f;
            return;
        }
        float nb = 0.0f;
        if (iso) {
            if (x > 0) nb += p[i - 1u];
            if (x + 1 < nx) nb += p[i + 1u];
            if (y > 0) nb += p[i - sy];
            if (y + 1 < ny) nb += p[i + sy];
            if (z > 0) nb += p[i - sz];
            if (z + 1 < nz) nb += p[i + sz];
        } else {
            if (x > 0) nb += wx * p[i - 1u];
            if (x + 1 < nx) nb += wx * p[i + 1u];
            if (y > 0) nb += wy * p[i - sy];
            if (y + 1 < ny) nb += wy * p[i + sy];
            if (z > 0) nb += wz * p[i - sz];
            if (z + 1 < nz) nb += wz * p[i + sz];
        }
        res[i] = rhs[i] - (di * p[i] - nb);
    };

    for (int z = 0; z < nz; ++z) {
        const bool z_bnd = (z == 0 || z == nz - 1);
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 0; y < ny; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            if (z_bnd || y == 0 || y == ny - 1) {
                for (int x = 0; x < nx; ++x) {
                    evalBoundary(x, y, z, row + static_cast<size_t>(x));
                }
            } else {
                evalBoundary(0, y, z, row);
                if (iso) {
                    if (!lvl.has_solids) {
                        for (int x = 1; x < nx - 1; ++x) {
                            const size_t i = row + static_cast<size_t>(x);
                            const float nb = p[i - 1u] + p[i + 1u] + p[i - sy] + p[i + sy] + p[i - sz] + p[i + sz];
                            res[i] = rhs[i] - (6.0f * p[i] - nb);
                        }
                    } else {
                        for (int x = 1; x < nx - 1; ++x) {
                            const size_t i = row + static_cast<size_t>(x);
                            const float di = d[i];
                            if (di == 0.0f) {
                                res[i] = 0.0f;
                            } else {
                                const float nb = p[i - 1u] + p[i + 1u] + p[i - sy] + p[i + sy] + p[i - sz] + p[i + sz];
                                res[i] = rhs[i] - (di * p[i] - nb);
                            }
                        }
                    }
                } else if (!lvl.has_solids) {
                    for (int x = 1; x < nx - 1; ++x) {
                        const size_t i = row + static_cast<size_t>(x);
                        const float nb = wx * (p[i - 1u] + p[i + 1u]) +
                                         wy * (p[i - sy] + p[i + sy]) +
                                         wz * (p[i - sz] + p[i + sz]);
                        res[i] = rhs[i] - (d_aniso * p[i] - nb);
                    }
                } else {
                    for (int x = 1; x < nx - 1; ++x) {
                        const size_t i = row + static_cast<size_t>(x);
                        const float di = d[i];
                        if (di == 0.0f) {
                            res[i] = 0.0f;
                        } else {
                            const float nb = wx * (p[i - 1u] + p[i + 1u]) +
                                             wy * (p[i - sy] + p[i + sy]) +
                                             wz * (p[i - sz] + p[i + sz]);
                            res[i] = rhs[i] - (di * p[i] - nb);
                        }
                    }
                }
                evalBoundary(nx - 1, y, z, row + static_cast<size_t>(nx - 1));
            }
        }
    }
}

// Cell-centered volume Full-Weighting Restriction with exact semi-coarsening scale r_scale = (h_ref_c / h_ref_f)^2
// Optimal cos(theta/2) transfer symbol when paired with trilinear prolongation; zero scratch buffers & zero cross-wall leakage!
void FVioFluidSim3D::RestrictResidual(int fine_idx, int coarse_idx) {
    const auto& f = mg_levels_[static_cast<size_t>(fine_idx)];
    auto& c = mg_levels_[static_cast<size_t>(coarse_idx)];
    const int fnx = f.nx, fny = f.ny, fnz = f.nz;
    const int cnx = c.nx, cny = c.ny, cnz = c.nz;
    const size_t fsy = static_cast<size_t>(fnx);
    const size_t fsz = fsy * static_cast<size_t>(fny);
    const size_t csy = static_cast<size_t>(cnx);
    const size_t csz = csy * static_cast<size_t>(cny);
    const float* fr = f.res.data();
    const uint8_t* fsol = f.solid.data();
    float* crhs = c.rhs.data();
    const float r_scale = (c.h_ref * c.h_ref) / std::max(1e-12f, f.h_ref * f.h_ref);

    if (!f.has_solids && fnx == cnx * 2 && fny == cny * 2 && fnz == cnz * 2) {
        // Fast branchless 2x2x2 volume full-weighting (r_scale * 1/8 = 0.5 for standard 2x coarsening)
        const float factor = r_scale * 0.125f;
        for (int cz = 0; cz < cnz; ++cz) {
            const size_t fz0 = static_cast<size_t>(cz * 2) * fsz;
            const size_t fz1 = fz0 + fsz;
            const size_t cz_off = static_cast<size_t>(cz) * csz;
            for (int cy = 0; cy < cny; ++cy) {
                const size_t fy0 = static_cast<size_t>(cy * 2) * fsy;
                const size_t fy1 = fy0 + fsy;
                const float* r00 = fr + fz0 + fy0;
                const float* r01 = fr + fz0 + fy1;
                const float* r10 = fr + fz1 + fy0;
                const float* r11 = fr + fz1 + fy1;
                float* dst = crhs + cz_off + static_cast<size_t>(cy) * csy;
                for (int cx = 0; cx < cnx; ++cx) {
                    const int fx = cx * 2;
                    dst[cx] = factor * (r00[fx] + r00[fx + 1] + r01[fx] + r01[fx + 1] +
                                        r10[fx] + r10[fx + 1] + r11[fx] + r11[fx + 1]);
                }
            }
        }
        return;
    }

    // Solid-aware, odd-dimension, and semi-coarsening fluid-child volume full-weighting
    const bool cx_2 = (fnx != cnx);
    const bool cy_2 = (fny != cny);
    const bool cz_2 = (fnz != cnz);
    for (int cz = 0; cz < cnz; ++cz) {
        const int fz0 = cz_2 ? (cz * 2) : cz;
        const int fz1 = cz_2 ? std::min(fnz - 1, fz0 + 1) : cz;
        const size_t cz_off = static_cast<size_t>(cz) * csz;
        for (int cy = 0; cy < cny; ++cy) {
            const int fy0 = cy_2 ? (cy * 2) : cy;
            const int fy1 = cy_2 ? std::min(fny - 1, fy0 + 1) : cy;
            const size_t crow = cz_off + static_cast<size_t>(cy) * csy;
            for (int cx = 0; cx < cnx; ++cx) {
                const size_t ci = crow + static_cast<size_t>(cx);
                if (c.solid[ci] != 0u || c.diag[ci] == 0.0f) {
                    crhs[ci] = 0.0f;
                    continue;
                }
                const int fx0 = cx_2 ? (cx * 2) : cx;
                const int fx1 = cx_2 ? std::min(fnx - 1, fx0 + 1) : cx;
                float sum = 0.0f;
                int cnt = 0;
                for (int fz = fz0; fz <= fz1; ++fz) {
                    for (int fy = fy0; fy <= fy1; ++fy) {
                        const size_t frow = static_cast<size_t>(fz) * fsz + static_cast<size_t>(fy) * fsy;
                        for (int fx = fx0; fx <= fx1; ++fx) {
                            const size_t fi = frow + static_cast<size_t>(fx);
                            if (fsol[fi] == 0u) {
                                sum += fr[fi];
                                ++cnt;
                            }
                        }
                    }
                }
                crhs[ci] = (cnt > 0) ? (r_scale * sum / static_cast<float>(cnt)) : 0.0f;
            }
        }
    }
}

// Cell-Centered Trilinear Prolongation (27/64, 9/64, 3/64, 1/64) + residual correction
// Respects solid Neumann boundaries, Dirichlet open boundaries, odd dimensions, and semi-coarsening!
void FVioFluidSim3D::ProlongateAndAdd(int coarse_idx, int fine_idx) {
    const auto& c = mg_levels_[static_cast<size_t>(coarse_idx)];
    auto& f = mg_levels_[static_cast<size_t>(fine_idx)];
    const int fnx = f.nx, fny = f.ny, fnz = f.nz;
    const int cnx = c.nx, cny = c.ny, cnz = c.nz;
    const size_t csy = static_cast<size_t>(cnx);
    const size_t csz = csy * static_cast<size_t>(cny);
    const size_t fsy = static_cast<size_t>(fnx);
    const size_t fsz = fsy * static_cast<size_t>(fny);
    const float* cp = c.p.data();
    const uint8_t* csol = c.solid.data();
    float* fp = f.p.data();
    const uint8_t* fsol = f.solid.data();
    const float* fdiag = f.diag.data();
    const bool open_b = cfg_.open_boundaries;
    const bool cx_2 = (fnx != cnx);
    const bool cy_2 = (fny != cny);
    const bool cz_2 = (fnz != cnz);
    const bool fast_interior = (!c.has_solids && !f.has_solids && fnx == cnx * 2 && fny == cny * 2 && fnz == cnz * 2);

    for (int fz = 0; fz < fnz; ++fz) {
        const int cz0 = cz_2 ? std::min(fz >> 1, cnz - 1) : fz;
        const int cz1 = cz_2 ? (cz0 + ((fz & 1) ? 1 : -1)) : cz0;
        const bool z_in = cz_2 && (cz1 >= 0 && cz1 < cnz);
        const size_t fz_off = static_cast<size_t>(fz) * fsz;
        const int nz_taps = cz_2 ? 2 : 1;
        const int czs[2] = {cz0, cz1};
        const float wz[2] = {cz_2 ? 0.75f : 1.0f, 0.25f};

        for (int fy = 0; fy < fny; ++fy) {
            const int cy0 = cy_2 ? std::min(fy >> 1, cny - 1) : fy;
            const int cy1 = cy_2 ? (cy0 + ((fy & 1) ? 1 : -1)) : cy0;
            const bool y_in = cy_2 && (cy1 >= 0 && cy1 < cny);
            const size_t frow = fz_off + static_cast<size_t>(fy) * fsy;

            if (fast_interior && z_in && y_in) {
                const size_t b00 = static_cast<size_t>(cz0) * csz + static_cast<size_t>(cy0) * csy;
                const size_t b01 = static_cast<size_t>(cz0) * csz + static_cast<size_t>(cy1) * csy;
                const size_t b10 = static_cast<size_t>(cz1) * csz + static_cast<size_t>(cy0) * csy;
                const size_t b11 = static_cast<size_t>(cz1) * csz + static_cast<size_t>(cy1) * csy;
                // fx = 0 boundary (exact ghost reflection P[-1] = -P[0] -> 0.5*P[0] for open wall!)
                {
                    const int cx0 = 0;
                    const float p00 = cp[b00 + cx0], p01 = cp[b01 + cx0], p10 = cp[b10 + cx0], p11 = cp[b11 + cx0];
                    const float bnd_x = open_b ? 0.5f : 1.0f;
                    fp[frow] += bnd_x * (9.0f * p00 + 3.0f * (p01 + p10) + p11) * (1.0f / 16.0f);
                }
                for (int fx = 1; fx < fnx - 1; ++fx) {
                    const int cx0 = fx >> 1;
                    const int cx1 = cx0 + ((fx & 1) ? 1 : -1);
                    const float val =
                        27.0f * cp[b00 + cx0] +
                         9.0f * (cp[b00 + cx1] + cp[b01 + cx0] + cp[b10 + cx0]) +
                         3.0f * (cp[b01 + cx1] + cp[b10 + cx1] + cp[b11 + cx0]) +
                         1.0f * cp[b11 + cx1];
                    fp[frow + static_cast<size_t>(fx)] += val * (1.0f / 64.0f);
                }
                if (fnx > 1) {
                    const int cx0 = cnx - 1;
                    const float p00 = cp[b00 + cx0], p01 = cp[b01 + cx0], p10 = cp[b10 + cx0], p11 = cp[b11 + cx0];
                    const float bnd_x = open_b ? 0.5f : 1.0f;
                    fp[frow + static_cast<size_t>(fnx - 1)] += bnd_x * (9.0f * p00 + 3.0f * (p01 + p10) + p11) * (1.0f / 16.0f);
                }
                continue;
            }

            const int ny_taps = cy_2 ? 2 : 1;
            const int cys[2] = {cy0, cy1};
            const float wy[2] = {cy_2 ? 0.75f : 1.0f, 0.25f};
            const int nx_taps = cx_2 ? 2 : 1;
            const float wx[2] = {cx_2 ? 0.75f : 1.0f, 0.25f};

            for (int fx = 0; fx < fnx; ++fx) {
                const size_t fi = frow + static_cast<size_t>(fx);
                if (fsol[fi] != 0u || fdiag[fi] == 0.0f) continue;
                const int cx0 = cx_2 ? std::min(fx >> 1, cnx - 1) : fx;
                const int cx1 = cx_2 ? (cx0 + ((fx & 1) ? 1 : -1)) : cx0;
                const int cxs[2] = {cx0, cx1};
                float vsum = 0.0f;
                float wsum = 0.0f;
                for (int kz = 0; kz < nz_taps; ++kz) {
                    int gz = czs[kz];
                    float sz_sign = 1.0f;
                    if (gz < 0 || gz >= cnz) {
                        if (open_b) { gz = cz0; sz_sign = -1.0f; } // Exact Dirichlet ghost reflection P[-1] = -P[0]!
                        else { continue; }
                    }
                    for (int ky = 0; ky < ny_taps; ++ky) {
                        int gy = cys[ky];
                        float sy_sign = sz_sign;
                        if (gy < 0 || gy >= cny) {
                            if (open_b) { gy = cy0; sy_sign = -sy_sign; }
                            else { continue; }
                        }
                        const float wyz = wz[kz] * wy[ky];
                        for (int kx = 0; kx < nx_taps; ++kx) {
                            int gx = cxs[kx];
                            float s_sign = sy_sign;
                            const float w = wyz * wx[kx];
                            if (gx < 0 || gx >= cnx) {
                                if (open_b) { gx = cx0; s_sign = -s_sign; }
                                else { continue; }
                            }
                            const size_t ci = static_cast<size_t>(gz) * csz + static_cast<size_t>(gy) * csy + static_cast<size_t>(gx);
                            if (csol[ci] != 0u) continue; // Neumann across solid boundary
                            vsum += w * (s_sign * cp[ci]);
                            wsum += w;
                        }
                    }
                }
                if (wsum > 1e-6f) {
                    fp[fi] += vsum / wsum;
                }
            }
        }
    }
}

void FVioFluidSim3D::VCycle(int level_idx) {
    const int last_level = static_cast<int>(mg_levels_.size()) - 1;
    if (level_idx >= last_level) {
        const float coarse_omega = cfg_.open_boundaries ? 1.35f : 1.0f;
        SmoothRedBlackGS(level_idx, std::max(8, cfg_.multigrid_coarse_iters), coarse_omega);
        if (!cfg_.open_boundaries) {
            auto& lvl = mg_levels_[static_cast<size_t>(level_idx)];
            double sum = 0.0;
            size_t cnt = 0;
            for (size_t i = 0; i < lvl.p.size(); ++i) {
                if (lvl.diag[i] > 0.0f) {
                    sum += static_cast<double>(lvl.p[i]);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                const float mean = static_cast<float>(sum / static_cast<double>(cnt));
                for (size_t i = 0; i < lvl.p.size(); ++i) {
                    if (lvl.diag[i] > 0.0f) lvl.p[i] -= mean;
                }
            }
        }
        return;
    }
    // Yavneh (1996) optimal 3D Red-Black GS smoother (omega = 1.15 lowers 3D smoothing factor from 0.445 to 0.29!)
    constexpr float kSmoothOmega = 1.15f;
    SmoothRedBlackGS(level_idx, std::max(1, cfg_.multigrid_pre_smooth), kSmoothOmega);
    ComputeResidual(level_idx);
    RestrictResidual(level_idx, level_idx + 1);
    auto& coarse = mg_levels_[static_cast<size_t>(level_idx + 1)];
    std::fill(coarse.p.begin(), coarse.p.end(), 0.0f);
    VCycle(level_idx + 1);
    ProlongateAndAdd(level_idx + 1, level_idx);
    SmoothRedBlackGS(level_idx, std::max(1, cfg_.multigrid_post_smooth), kSmoothOmega);
}

float FVioFluidSim3D::ComputeDivergenceNorms(float& out_max_div) const {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t csy = static_cast<size_t>(nx);
    const size_t csz = csy * static_cast<size_t>(ny);
    const bool use_diag = (!solid_dirty_ && !mg_levels_.empty() && mg_levels_[0].diag.size() == solid_.size());
    const float* diag0 = use_diag ? mg_levels_[0].diag.data() : nullptr;
    const bool open_b = cfg_.open_boundaries;
    double sum_sq = 0.0;
    float max_d = 0.0f;
    size_t count = 0;

    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const size_t c_row = static_cast<size_t>(z) * csz + static_cast<size_t>(y) * csy;
            const size_t u_row = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            const size_t v_row0 = (static_cast<size_t>(z) * static_cast<size_t>(ny + 1) + static_cast<size_t>(y)) * csy;
            const size_t v_row1 = v_row0 + csy;
            const size_t w_row0 = c_row;
            const size_t w_row1 = c_row + csz;
            for (int x = 0; x < nx; ++x) {
                const size_t i = c_row + static_cast<size_t>(x);
                if (solid_[i] != 0u) continue;
                if (diag0) {
                    if (diag0[i] <= 0.0f) continue;
                } else {
                    const bool has_free_face =
                        (x > 0 ? solid_[i - 1u] == 0u : open_b) ||
                        (x + 1 < nx ? solid_[i + 1u] == 0u : open_b) ||
                        (y > 0 ? solid_[i - csy] == 0u : open_b) ||
                        (y + 1 < ny ? solid_[i + csy] == 0u : open_b) ||
                        (z > 0 ? solid_[i - csz] == 0u : open_b) ||
                        (z + 1 < nz ? solid_[i + csz] == 0u : open_b);
                    if (!has_free_face) continue;
                }
                const float d = (u_face_[u_row + static_cast<size_t>(x) + 1u] - u_face_[u_row + static_cast<size_t>(x)]) +
                                (v_face_[v_row1 + static_cast<size_t>(x)] - v_face_[v_row0 + static_cast<size_t>(x)]) +
                                (w_face_[w_row1 + static_cast<size_t>(x)] - w_face_[w_row0 + static_cast<size_t>(x)]);
                const float ad = std::fabs(d);
                if (ad > max_d) max_d = ad;
                sum_sq += static_cast<double>(d) * static_cast<double>(d);
                ++count;
            }
        }
    }
    out_max_div = max_d;
    return (count > 0) ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count))) : 0.0f;
}

float FVioFluidSim3D::ComputeSolidBoundaryResidual() const {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t csy = static_cast<size_t>(nx);
    const size_t csz = csy * static_cast<size_t>(ny);
    float max_err = 0.0f;

    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const size_t crow = static_cast<size_t>(z) * csz + static_cast<size_t>(y) * csy;
            const size_t urow = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            for (int x = 1; x < nx; ++x) {
                const size_t l = crow + static_cast<size_t>(x - 1);
                const size_t r = l + 1u;
                if ((solid_[l] != 0u) ^ (solid_[r] != 0u)) {
                    const float expected = (solid_[l] != 0u) ? solid_vx_[l] : solid_vx_[r];
                    max_err = std::max(max_err, std::fabs(u_face_[urow + static_cast<size_t>(x)] - expected));
                }
            }
        }
    }
    for (int z = 0; z < nz; ++z) {
        const size_t cz_off = static_cast<size_t>(z) * csz;
        const size_t vz_off = static_cast<size_t>(z) * static_cast<size_t>(ny + 1) * csy;
        for (int y = 1; y < ny; ++y) {
            const size_t lrow = cz_off + static_cast<size_t>(y - 1) * csy;
            const size_t rrow = lrow + csy;
            const size_t vrow = vz_off + static_cast<size_t>(y) * csy;
            for (int x = 0; x < nx; ++x) {
                const size_t l = lrow + static_cast<size_t>(x);
                const size_t r = rrow + static_cast<size_t>(x);
                if ((solid_[l] != 0u) ^ (solid_[r] != 0u)) {
                    const float expected = (solid_[l] != 0u) ? solid_vy_[l] : solid_vy_[r];
                    max_err = std::max(max_err, std::fabs(v_face_[vrow + static_cast<size_t>(x)] - expected));
                }
            }
        }
    }
    for (int z = 1; z < nz; ++z) {
        const size_t l_off = static_cast<size_t>(z - 1) * csz;
        const size_t r_off = l_off + csz;
        for (size_t k = 0; k < csz; ++k) {
            const size_t l = l_off + k;
            const size_t r = r_off + k;
            if ((solid_[l] != 0u) ^ (solid_[r] != 0u)) {
                const float expected = (solid_[l] != 0u) ? solid_vz_[l] : solid_vz_[r];
                max_err = std::max(max_err, std::fabs(w_face_[r] - expected));
            }
        }
    }
    return max_err;
}

void FVioFluidSim3D::ProjectVelocity(bool warm_start) {
    const auto t0 = std::chrono::steady_clock::now();

    EnforceSolidFaceVelocities();
    if (cfg_.world_min != built_world_min_ || cfg_.world_max != built_world_max_) {
        BuildMultigridHierarchy();
        solid_dirty_ = true;
    }
    if (cfg_.open_boundaries != built_open_boundaries_) {
        solid_dirty_ = true;
    }
    if (solid_dirty_) {
        RebuildMultigridOperators();
    }

    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t csy = static_cast<size_t>(nx);
    const size_t csz = csy * static_cast<size_t>(ny);
    auto& lvl0 = mg_levels_[0];

    // 1. Compute exact MAC face-velocity divergence & RHS b = -div for L p = -div
    double init_sum_sq = 0.0;
    float init_max_d = 0.0f;
    size_t fluid_count = 0;
    const float warm_decay = warm_start ? std::clamp(cfg_.pressure_warm_start, 0.0f, 1.0f) : 0.0f;

    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const size_t c_row = static_cast<size_t>(z) * csz + static_cast<size_t>(y) * csy;
            const size_t u_row = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            const size_t v_row0 = (static_cast<size_t>(z) * static_cast<size_t>(ny + 1) + static_cast<size_t>(y)) * csy;
            const size_t v_row1 = v_row0 + csy;
            const size_t w_row0 = c_row;
            const size_t w_row1 = c_row + csz;
            for (int x = 0; x < nx; ++x) {
                const size_t i = c_row + static_cast<size_t>(x);
                if (solid_[i] != 0u || lvl0.diag[i] == 0.0f) {
                    div_[i] = 0.0f;
                    lvl0.rhs[i] = 0.0f;
                    lvl0.p[i] = 0.0f;
                    continue;
                }
                const float d = (u_face_[u_row + static_cast<size_t>(x) + 1u] - u_face_[u_row + static_cast<size_t>(x)]) +
                                (v_face_[v_row1 + static_cast<size_t>(x)] - v_face_[v_row0 + static_cast<size_t>(x)]) +
                                (w_face_[w_row1 + static_cast<size_t>(x)] - w_face_[w_row0 + static_cast<size_t>(x)]);
                div_[i] = d;
                lvl0.rhs[i] = -d;
                lvl0.p[i] *= warm_decay;
                const float ad = std::fabs(d);
                if (ad > init_max_d) init_max_d = ad;
                init_sum_sq += static_cast<double>(d) * static_cast<double>(d);
                ++fluid_count;
            }
        }
    }

    // For closed Neumann-only domains, remove net compatibility mean from RHS so L p = b is solvable
    if (!cfg_.open_boundaries && fluid_count > 0) {
        double rhs_sum = 0.0;
        for (size_t i = 0; i < lvl0.rhs.size(); ++i) {
            if (lvl0.diag[i] > 0.0f) rhs_sum += static_cast<double>(lvl0.rhs[i]);
        }
        const float rhs_mean = static_cast<float>(rhs_sum / static_cast<double>(fluid_count));
        for (size_t i = 0; i < lvl0.rhs.size(); ++i) {
            if (lvl0.diag[i] > 0.0f) lvl0.rhs[i] -= rhs_mean;
        }
    }

    const float init_l2 = (fluid_count > 0) ? static_cast<float>(std::sqrt(init_sum_sq / static_cast<double>(fluid_count))) : 0.0f;

    // 2. Solve L p = -div via V-Cycle Geometric Multigrid OR baseline Red-Black SOR
    if (cfg_.pressure_solver == EVioFluidPressureSolver::MultigridVCycle) {
        const int vcycles = std::max(1, cfg_.multigrid_vcycles);
        for (int vc = 0; vc < vcycles; ++vc) {
            VCycle(0);
        }
    } else {
        const int sor_iters = std::max(1, cfg_.jacobi_iterations);
        SmoothRedBlackGS(0, sor_iters, 1.62f);
    }

    // Keep closed-box pressure zero-mean to avoid nullspace drift across warm-started steps
    if (!cfg_.open_boundaries && fluid_count > 0) {
        double p_sum = 0.0;
        for (size_t i = 0; i < lvl0.p.size(); ++i) {
            if (lvl0.diag[i] > 0.0f) p_sum += static_cast<double>(lvl0.p[i]);
        }
        const float p_mean = static_cast<float>(p_sum / static_cast<double>(fluid_count));
        for (size_t i = 0; i < lvl0.p.size(); ++i) {
            if (lvl0.diag[i] > 0.0f) lvl0.p[i] -= p_mean;
        }
    }

    // 3. Subtract anisotropic MAC face pressure gradient (strictly preserving solid Neumann faces!)
    const float* p = lvl0.p.data();
    const bool open_b = cfg_.open_boundaries;
    const float wx0 = lvl0.wx;
    const float wy0 = lvl0.wy;
    const float wz0 = lvl0.wz;

    // X-faces (exact outer wall p_wall = 0 at distance 0.5*hx -> gradient = +/- 2*wx0*p!)
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const size_t crow = static_cast<size_t>(z) * csz + static_cast<size_t>(y) * csy;
            const size_t urow = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            if (open_b) {
                if (solid_[crow] == 0u) u_face_[urow] -= (2.0f * wx0) * p[crow];
                if (solid_[crow + static_cast<size_t>(nx - 1)] == 0u) {
                    u_face_[urow + static_cast<size_t>(nx)] -= (-2.0f * wx0 * p[crow + static_cast<size_t>(nx - 1)]);
                }
            }
            for (int x = 1; x < nx; ++x) {
                const size_t l = crow + static_cast<size_t>(x - 1);
                const size_t r = l + 1u;
                if (solid_[l] == 0u && solid_[r] == 0u) {
                    u_face_[urow + static_cast<size_t>(x)] -= wx0 * (p[r] - p[l]);
                }
            }
        }
    }
    // Y-faces
    for (int z = 0; z < nz; ++z) {
        const size_t cz_off = static_cast<size_t>(z) * csz;
        const size_t vz_off = static_cast<size_t>(z) * static_cast<size_t>(ny + 1) * csy;
        if (open_b) {
            for (int x = 0; x < nx; ++x) {
                const size_t cb = cz_off + static_cast<size_t>(x);
                const size_t ct = cz_off + static_cast<size_t>(ny - 1) * csy + static_cast<size_t>(x);
                if (solid_[cb] == 0u) v_face_[vz_off + static_cast<size_t>(x)] -= (2.0f * wy0) * p[cb];
                if (solid_[ct] == 0u) v_face_[vz_off + static_cast<size_t>(ny) * csy + static_cast<size_t>(x)] -= (-2.0f * wy0 * p[ct]);
            }
        }
        for (int y = 1; y < ny; ++y) {
            const size_t lrow = cz_off + static_cast<size_t>(y - 1) * csy;
            const size_t rrow = lrow + csy;
            const size_t vrow = vz_off + static_cast<size_t>(y) * csy;
            for (int x = 0; x < nx; ++x) {
                const size_t l = lrow + static_cast<size_t>(x);
                const size_t r = rrow + static_cast<size_t>(x);
                if (solid_[l] == 0u && solid_[r] == 0u) {
                    v_face_[vrow + static_cast<size_t>(x)] -= wy0 * (p[r] - p[l]);
                }
            }
        }
    }
    // Z-faces
    if (open_b) {
        for (size_t k = 0; k < csz; ++k) {
            if (solid_[k] == 0u) w_face_[k] -= (2.0f * wz0) * p[k];
            const size_t ct = static_cast<size_t>(nz - 1) * csz + k;
            if (solid_[ct] == 0u) w_face_[static_cast<size_t>(nz) * csz + k] -= (-2.0f * wz0 * p[ct]);
        }
    }
    for (int z = 1; z < nz; ++z) {
        const size_t l_off = static_cast<size_t>(z - 1) * csz;
        const size_t r_off = l_off + csz;
        for (size_t k = 0; k < csz; ++k) {
            const size_t l = l_off + k;
            const size_t r = r_off + k;
            if (solid_[l] == 0u && solid_[r] == 0u) {
                w_face_[r] -= wz0 * (p[r] - p[l]);
            }
        }
    }

    SyncCellVelocityFromFaces();

    float post_max_d = 0.0f;
    const float post_l2 = ComputeDivergenceNorms(post_max_d);

    const auto t1 = std::chrono::steady_clock::now();
    stats_.initial_l2_divergence = init_l2;
    stats_.initial_max_divergence = init_max_d;
    stats_.l2_divergence = post_l2;
    stats_.max_divergence = post_max_d;
    stats_.divergence_reduction_ratio = (post_l2 > 1e-12f) ? (init_l2 / post_l2) : ((init_l2 > 1e-12f) ? 1e6f : 1.0f);
    stats_.last_pressure_solve_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void FVioFluidSim3D::Step(float dt) {
    dt = std::clamp(dt, 1e-4f, 0.05f);
    last_dt_ = dt;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t sx = 1u;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const float max_fx = static_cast<float>(nx) - 1.5001f;
    const float max_fy = static_cast<float>(ny) - 1.5001f;
    const float max_fz = static_cast<float>(nz) - 1.5001f;

    // 1. Fuel combustion + thermal buoyancy + smoke gravity (applied to cell Z-force & staggered w_face_)
    for (int z = 0; z < nz; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 0; y < ny; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 0; x < nx; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (solid_[i] != 0u) continue;
                if (fuel_[i] > 0.01f && temp_[i] > 0.15f) {
                    const float burned = std::min(fuel_[i], fuel_[i] * cfg_.fuel_burn_rate * dt);
                    fuel_[i] -= burned;
                    temp_[i] = std::min(5.0f, temp_[i] + burned * 4.5f);
                    density_[i] = std::min(4.0f, density_[i] + burned * 0.9f);
                }
                const float dfz = (cfg_.buoyancy * temp_[i] - cfg_.gravity_smoke * density_[i]) * dt;
                vz_[i] += dfz;
                w_face_[WIdx(x, y, z)] += 0.5f * dfz;
                w_face_[WIdx(x, y, z + 1)] += 0.5f * dfz;
            }
        }
    }

    // 2. Curl vorticity confinement (preserves sharp turbulent billowing eddies)
    std::fill(curl_x_.begin(), curl_x_.end(), 0.0f);
    std::fill(curl_y_.begin(), curl_y_.end(), 0.0f);
    std::fill(curl_z_.begin(), curl_z_.end(), 0.0f);
    std::fill(curl_mag_.begin(), curl_mag_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float dw_dy = 0.5f * (vz_[i + sy] - vz_[i - sy]);
                const float dv_dz = 0.5f * (vy_[i + sz] - vy_[i - sz]);
                const float du_dz = 0.5f * (vx_[i + sz] - vx_[i - sz]);
                const float dw_dx = 0.5f * (vz_[i + sx] - vz_[i - sx]);
                const float dv_dx = 0.5f * (vy_[i + sx] - vy_[i - sx]);
                const float du_dy = 0.5f * (vx_[i + sy] - vx_[i - sy]);
                const float cx = dw_dy - dv_dz;
                const float cy = du_dz - dw_dx;
                const float cz = dv_dx - du_dy;
                curl_x_[i] = cx;
                curl_y_[i] = cy;
                curl_z_[i] = cz;
                curl_mag_[i] = std::sqrt(cx * cx + cy * cy + cz * cz);
            }
        }
    }
    const float vort_dt = cfg_.vorticity_strength * dt;
    if (std::fabs(vort_dt) > 1e-7f) {
        for (int z = 2; z < nz - 2; ++z) {
            const size_t z_off = static_cast<size_t>(z) * sz;
            for (int y = 2; y < ny - 2; ++y) {
                const size_t row = z_off + static_cast<size_t>(y) * sy;
                for (int x = 2; x < nx - 2; ++x) {
                    const size_t i = row + static_cast<size_t>(x);
                    if (solid_[i] != 0u) continue;
                    float gx = 0.5f * (curl_mag_[i + sx] - curl_mag_[i - sx]);
                    float gy = 0.5f * (curl_mag_[i + sy] - curl_mag_[i - sy]);
                    float gz = 0.5f * (curl_mag_[i + sz] - curl_mag_[i - sz]);
                    const float inv_len = 1.0f / (std::sqrt(gx * gx + gy * gy + gz * gz) + 1e-5f);
                    gx *= inv_len; gy *= inv_len; gz *= inv_len;
                    const float cx = curl_x_[i], cy = curl_y_[i], cz = curl_z_[i];
                    const float fx_v = (gy * cz - gz * cy) * vort_dt;
                    const float fy_v = (gz * cx - gx * cz) * vort_dt;
                    const float fz_v = (gx * cy - gy * cx) * vort_dt;
                    vx_[i] += fx_v; vy_[i] += fy_v; vz_[i] += fz_v;
                    u_face_[UIdx(x, y, z)] += 0.5f * fx_v; u_face_[UIdx(x + 1, y, z)] += 0.5f * fx_v;
                    v_face_[VIdx(x, y, z)] += 0.5f * fy_v; v_face_[VIdx(x, y + 1, z)] += 0.5f * fy_v;
                    w_face_[WIdx(x, y, z)] += 0.5f * fz_v; w_face_[WIdx(x, y, z + 1)] += 0.5f * fz_v;
                }
            }
        }
    }

    // 3. Staggered MAC RK2 Midpoint Velocity Advection + Bounded BFECC Scalar Advection (zero heap allocs)
    const float vel_scale = dt * kGridVelToVoxelsPerSec;

    // 3a. Advect u_face_, v_face_, w_face_ using RK2 midpoint tracing on staggered MAC velocities
    const float vdamp = cfg_.velocity_dissipation;
    for (int z = 0; z < nz; ++z) {
        const float gz = static_cast<float>(z) + 0.5f;
        for (int y = 0; y < ny; ++y) {
            const float gy = static_cast<float>(y) + 0.5f;
            const size_t urow = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx + 1);
            for (int x = 0; x <= nx; ++x) {
                const float gx = static_cast<float>(x);
                const float u0 = u_face_[urow + static_cast<size_t>(x)];
                const float v0 = SampleVFace(gx, gy, gz);
                const float w0 = SampleWFace(gx, gy, gz);
                const float mx = gx - u0 * (0.5f * vel_scale);
                const float my = gy - v0 * (0.5f * vel_scale);
                const float mz = gz - w0 * (0.5f * vel_scale);
                const float mu = SampleUFace(mx, my, mz);
                const float mv = SampleVFace(mx, my, mz);
                const float mw = SampleWFace(mx, my, mz);
                u_tmp_[urow + static_cast<size_t>(x)] = SampleUFace(gx - mu * vel_scale, gy - mv * vel_scale, gz - mw * vel_scale) * vdamp;
            }
        }
    }
    for (int z = 0; z < nz; ++z) {
        const float gz = static_cast<float>(z) + 0.5f;
        for (int y = 0; y <= ny; ++y) {
            const float gy = static_cast<float>(y);
            const size_t vrow = (static_cast<size_t>(z) * static_cast<size_t>(ny + 1) + static_cast<size_t>(y)) * static_cast<size_t>(nx);
            for (int x = 0; x < nx; ++x) {
                const float gx = static_cast<float>(x) + 0.5f;
                const float u0 = SampleUFace(gx, gy, gz);
                const float v0 = v_face_[vrow + static_cast<size_t>(x)];
                const float w0 = SampleWFace(gx, gy, gz);
                const float mx = gx - u0 * (0.5f * vel_scale);
                const float my = gy - v0 * (0.5f * vel_scale);
                const float mz = gz - w0 * (0.5f * vel_scale);
                const float mu = SampleUFace(mx, my, mz);
                const float mv = SampleVFace(mx, my, mz);
                const float mw = SampleWFace(mx, my, mz);
                v_tmp_[vrow + static_cast<size_t>(x)] = SampleVFace(gx - mu * vel_scale, gy - mv * vel_scale, gz - mw * vel_scale) * vdamp;
            }
        }
    }
    for (int z = 0; z <= nz; ++z) {
        const float gz = static_cast<float>(z);
        for (int y = 0; y < ny; ++y) {
            const float gy = static_cast<float>(y) + 0.5f;
            const size_t wrow = (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) * static_cast<size_t>(nx);
            for (int x = 0; x < nx; ++x) {
                const float gx = static_cast<float>(x) + 0.5f;
                const float u0 = SampleUFace(gx, gy, gz);
                const float v0 = SampleVFace(gx, gy, gz);
                const float w0 = w_face_[wrow + static_cast<size_t>(x)];
                const float mx = gx - u0 * (0.5f * vel_scale);
                const float my = gy - v0 * (0.5f * vel_scale);
                const float mz = gz - w0 * (0.5f * vel_scale);
                const float mu = SampleUFace(mx, my, mz);
                const float mv = SampleVFace(mx, my, mz);
                const float mw = SampleWFace(mx, my, mz);
                w_tmp_[wrow + static_cast<size_t>(x)] = SampleWFace(gx - mu * vel_scale, gy - mv * vel_scale, gz - mw * vel_scale) * vdamp;
            }
        }
    }

    // 3b. Bounded BFECC (Kim et al. 2005) RK2 Advection for density, temperature, fuel
    auto evalTrilinearWeights = [&](float px, float py, float pz, size_t& base,
                                    float& w000, float& w100, float& w010, float& w110,
                                    float& w001, float& w101, float& w011, float& w111) {
        px = std::clamp(px, 0.5f, max_fx);
        py = std::clamp(py, 0.5f, max_fy);
        pz = std::clamp(pz, 0.5f, max_fz);
        const int x0 = static_cast<int>(px);
        const int y0 = static_cast<int>(py);
        const int z0 = static_cast<int>(pz);
        const float tx = px - static_cast<float>(x0);
        const float ty = py - static_cast<float>(y0);
        const float tz = pz - static_cast<float>(z0);
        const float ix = 1.0f - tx, iy = 1.0f - ty, iz = 1.0f - tz;
        base = static_cast<size_t>(z0) * sz + static_cast<size_t>(y0) * sy + static_cast<size_t>(x0);
        w000 = ix * iy * iz; w100 = tx * iy * iz; w010 = ix * ty * iz; w110 = tx * ty * iz;
        w001 = ix * iy * tz; w101 = tx * iy * tz; w011 = ix * ty * tz; w111 = tx * ty * tz;
    };
    auto dot8 = [&](const std::vector<float>& f, size_t b,
                    float w000, float w100, float w010, float w110,
                    float w001, float w101, float w011, float w111) -> float {
        return f[b] * w000 + f[b + sx] * w100 + f[b + sy] * w010 + f[b + sy + sx] * w110 +
               f[b + sz] * w001 + f[b + sz + sx] * w101 + f[b + sz + sy] * w011 + f[b + sz + sy + sx] * w111;
    };
    auto minmax8 = [&](const std::vector<float>& f, size_t b, float& out_min, float& out_max) {
        const float c000 = f[b], c100 = f[b + sx], c010 = f[b + sy], c110 = f[b + sy + sx];
        const float c001 = f[b + sz], c101 = f[b + sz + sx], c011 = f[b + sz + sy], c111 = f[b + sz + sy + sx];
        out_min = std::min({c000, c100, c010, c110, c001, c101, c011, c111});
        out_max = std::max({c000, c100, c010, c110, c001, c101, c011, c111});
    };

    std::fill(curl_x_.begin(), curl_x_.end(), 0.0f);
    std::fill(curl_y_.begin(), curl_y_.end(), 0.0f);
    std::fill(fuel_tmp_.begin(), fuel_tmp_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (solid_[i] != 0u) continue;
                const float fx = static_cast<float>(x);
                const float fy = static_cast<float>(y);
                const float fz = static_cast<float>(z);
                size_t mb = 0;
                float mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111;
                evalTrilinearWeights(fx - vx_[i] * (0.5f * vel_scale),
                                     fy - vy_[i] * (0.5f * vel_scale),
                                     fz - vz_[i] * (0.5f * vel_scale),
                                     mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvx = dot8(vx_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvy = dot8(vy_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvz = dot8(vz_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                size_t b = 0;
                float w000, w100, w010, w110, w001, w101, w011, w111;
                evalTrilinearWeights(fx - mvx * vel_scale, fy - mvy * vel_scale, fz - mvz * vel_scale,
                                     b, w000, w100, w010, w110, w001, w101, w011, w111);
                fuel_tmp_[i] = dot8(fuel_, b, w000, w100, w010, w110, w001, w101, w011, w111) * 0.99f;
                curl_x_[i] = dot8(density_, b, w000, w100, w010, w110, w001, w101, w011, w111);
                curl_y_[i] = dot8(temp_, b, w000, w100, w010, w110, w001, w101, w011, w111);
            }
        }
    }
    std::fill(density_tmp_.begin(), density_tmp_.end(), 0.0f);
    std::fill(temp_tmp_.begin(), temp_tmp_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (solid_[i] != 0u) continue;
                const float fx = static_cast<float>(x);
                const float fy = static_cast<float>(y);
                const float fz = static_cast<float>(z);
                size_t mb = 0;
                float mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111;
                evalTrilinearWeights(fx + vx_[i] * (0.5f * vel_scale),
                                     fy + vy_[i] * (0.5f * vel_scale),
                                     fz + vz_[i] * (0.5f * vel_scale),
                                     mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvx = dot8(vx_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvy = dot8(vy_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvz = dot8(vz_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                size_t fb = 0;
                float fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111;
                evalTrilinearWeights(fx + mvx * vel_scale, fy + mvy * vel_scale, fz + mvz * vel_scale,
                                     fb, fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111);
                const float phi_hh_d = dot8(curl_x_, fb, fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111);
                const float phi_hh_t = dot8(curl_y_, fb, fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111);
                density_tmp_[i] = density_[i] + 0.5f * (density_[i] - phi_hh_d);
                temp_tmp_[i]    = temp_[i]    + 0.5f * (temp_[i]    - phi_hh_t);
            }
        }
    }
    std::fill(curl_x_.begin(), curl_x_.end(), 0.0f);
    std::fill(curl_y_.begin(), curl_y_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (solid_[i] != 0u) continue;
                const float fx = static_cast<float>(x);
                const float fy = static_cast<float>(y);
                const float fz = static_cast<float>(z);
                size_t mb = 0;
                float mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111;
                evalTrilinearWeights(fx - vx_[i] * (0.5f * vel_scale),
                                     fy - vy_[i] * (0.5f * vel_scale),
                                     fz - vz_[i] * (0.5f * vel_scale),
                                     mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvx = dot8(vx_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvy = dot8(vy_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvz = dot8(vz_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                size_t b = 0;
                float w000, w100, w010, w110, w001, w101, w011, w111;
                evalTrilinearWeights(fx - mvx * vel_scale, fy - mvy * vel_scale, fz - mvz * vel_scale,
                                     b, w000, w100, w010, w110, w001, w101, w011, w111);
                float d_min, d_max, t_min, t_max;
                minmax8(density_, b, d_min, d_max);
                minmax8(temp_, b, t_min, t_max);
                const float phi_d = std::clamp(dot8(density_tmp_, b, w000, w100, w010, w110, w001, w101, w011, w111), d_min, d_max);
                const float phi_t = std::clamp(dot8(temp_tmp_, b, w000, w100, w010, w110, w001, w101, w011, w111), t_min, t_max);
                curl_x_[i] = phi_d * cfg_.density_dissipation;
                curl_y_[i] = phi_t * cfg_.temp_dissipation;
            }
        }
    }

    u_face_.swap(u_tmp_);
    v_face_.swap(v_tmp_);
    w_face_.swap(w_tmp_);
    density_.swap(curl_x_);
    temp_.swap(curl_y_);
    fuel_.swap(fuel_tmp_);

    // 4. Exact MAC Pressure Projection (V-Cycle Geometric Multigrid or Red-Black SOR)
    ProjectVelocity(true);

    // 5. Recompute post-projection curl & telemetry (so SampleVorticityWorld reflects fresh wake eddies)
    float total_d = 0.0f, peak_t = 0.0f, max_spd = 0.0f, weighted_z = 0.0f;
    const float inv_nz = 1.0f / static_cast<float>(nz);
    for (int z = 0; z < nz; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        const float z_norm = (static_cast<float>(z) + 0.5f) * inv_nz;
        for (int y = 0; y < ny; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 0; x < nx; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (solid_[i] != 0u) continue;
                total_d += density_[i];
                weighted_z += density_[i] * z_norm;
                peak_t = std::max(peak_t, temp_[i]);
                max_spd = std::max(max_spd, std::sqrt(vx_[i] * vx_[i] + vy_[i] * vy_[i] + vz_[i] * vz_[i]));
            }
        }
    }
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float cx = 0.5f * (vz_[i + sy] - vz_[i - sy]) - 0.5f * (vy_[i + sz] - vy_[i - sz]);
                const float cy = 0.5f * (vx_[i + sz] - vx_[i - sz]) - 0.5f * (vz_[i + sx] - vz_[i - sx]);
                const float cz = 0.5f * (vy_[i + sx] - vy_[i - sx]) - 0.5f * (vx_[i + sy] - vx_[i - sy]);
                curl_x_[i] = cx;
                curl_y_[i] = cy;
                curl_z_[i] = cz;
                curl_mag_[i] = std::sqrt(cx * cx + cy * cy + cz * cz);
            }
        }
    }

    stats_.step_count++;
    stats_.total_density = total_d;
    stats_.peak_temperature = peak_t;
    stats_.max_speed = max_spd;
    stats_.center_of_mass_z = (total_d > 1e-4f) ? (weighted_z / total_d) : 0.0f;
}

// ============================================================================
// World-Space Coordinate Transforms & Field Queries
// ============================================================================
bool FVioFluidSim3D::WorldToGrid(const FVector& world_pos_cm, float& gx, float& gy, float& gz) const {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double u = (world_pos_cm.X - cfg_.world_min.X) / std::max(1e-6, ext.X);
    const double v = (world_pos_cm.Y - cfg_.world_min.Y) / std::max(1e-6, ext.Y);
    const double w = (world_pos_cm.Z - cfg_.world_min.Z) / std::max(1e-6, ext.Z);
    gx = static_cast<float>(u * static_cast<double>(cfg_.nx));
    gy = static_cast<float>(v * static_cast<double>(cfg_.ny));
    gz = static_cast<float>(w * static_cast<double>(cfg_.nz));
    return (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 && w >= 0.0 && w <= 1.0);
}

FVector FVioFluidSim3D::GridToWorld(float gx, float gy, float gz) const {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    return FVector(cfg_.world_min.X + (static_cast<double>(gx) / static_cast<double>(cfg_.nx)) * ext.X,
                   cfg_.world_min.Y + (static_cast<double>(gy) / static_cast<double>(cfg_.ny)) * ext.Y,
                   cfg_.world_min.Z + (static_cast<double>(gz) / static_cast<double>(cfg_.nz)) * ext.Z);
}

FVector FVioFluidSim3D::GridToWorldVelocity(float vx_g, float vy_g, float vz_g) const {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double sx = static_cast<double>(kGridVelToVoxelsPerSec) * (ext.X / static_cast<double>(cfg_.nx));
    const double sy = static_cast<double>(kGridVelToVoxelsPerSec) * (ext.Y / static_cast<double>(cfg_.ny));
    const double sz = static_cast<double>(kGridVelToVoxelsPerSec) * (ext.Z / static_cast<double>(cfg_.nz));
    return FVector(static_cast<double>(vx_g) * sx,
                   static_cast<double>(vy_g) * sy,
                   static_cast<double>(vz_g) * sz);
}

FVector FVioFluidSim3D::WorldToGridVelocity(const FVector& vel_cm_s) const {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double sx = std::max(1e-6, static_cast<double>(kGridVelToVoxelsPerSec) * (ext.X / static_cast<double>(cfg_.nx)));
    const double sy = std::max(1e-6, static_cast<double>(kGridVelToVoxelsPerSec) * (ext.Y / static_cast<double>(cfg_.ny)));
    const double sz = std::max(1e-6, static_cast<double>(kGridVelToVoxelsPerSec) * (ext.Z / static_cast<double>(cfg_.nz)));
    return FVector(vel_cm_s.X / sx, vel_cm_s.Y / sy, vel_cm_s.Z / sz);
}

FVector FVioFluidSim3D::SampleVelocityWorldCmS(const FVector& world_pos_cm) const {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (!WorldToGrid(world_pos_cm, gx, gy, gz)) return FVector::ZeroVector;
    return GridToWorldVelocity(SampleUFace(gx, gy, gz), SampleVFace(gx, gy, gz), SampleWFace(gx, gy, gz));
}

float FVioFluidSim3D::SamplePressureAtWorld(const FVector& world_pos_cm) const {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (!WorldToGrid(world_pos_cm, gx, gy, gz) || mg_levels_.empty()) return 0.0f;
    return SampleTrilinear(mg_levels_[0].p, gx - 0.5f, gy - 0.5f, gz - 0.5f);
}

FVector FVioFluidSim3D::SamplePressureGradientWorld(const FVector& world_pos_cm) const {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (!WorldToGrid(world_pos_cm, gx, gy, gz) || mg_levels_.empty()) return FVector::ZeroVector;
    const auto& p = mg_levels_[0].p;
    const float cx = gx - 0.5f;
    const float cy = gy - 0.5f;
    const float cz = gz - 0.5f;
    const float dpx = 0.5f * (SampleTrilinear(p, cx + 1.0f, cy, cz) - SampleTrilinear(p, cx - 1.0f, cy, cz));
    const float dpy = 0.5f * (SampleTrilinear(p, cx, cy + 1.0f, cz) - SampleTrilinear(p, cx, cy - 1.0f, cz));
    const float dpz = 0.5f * (SampleTrilinear(p, cx, cy, cz + 1.0f) - SampleTrilinear(p, cx, cy, cz - 1.0f));

    // Convert grid pressure gradient to exact conservative physical grad(P) in kg/(cm^2 * s^2)
    // where P = (rho * kGridVelToVoxelsPerSec * h_ref^2 / dt) * p -> grad(P) = (dP/dx, dP/dy, dP/dz)
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double dx = std::max(1e-3, std::fabs(ext.X) / static_cast<double>(cfg_.nx));
    const double dy = std::max(1e-3, std::fabs(ext.Y) / static_cast<double>(cfg_.ny));
    const double dz = std::max(1e-3, std::fabs(ext.Z) / static_cast<double>(cfg_.nz));
    const double h_ref = static_cast<double>(mg_levels_[0].h_ref);
    const double rho_kg_cm3 = static_cast<double>(cfg_.fluid_density_kg_m3) * 1.0e-6;
    const double inv_dt = 1.0 / static_cast<double>(std::max(last_dt_, 1e-3f));
    const double scale = rho_kg_cm3 * static_cast<double>(kGridVelToVoxelsPerSec) * (h_ref * h_ref) * inv_dt;
    return FVector((static_cast<double>(dpx) / dx) * scale,
                   (static_cast<double>(dpy) / dy) * scale,
                   (static_cast<double>(dpz) / dz) * scale);
}

FVector FVioFluidSim3D::SampleVorticityWorld(const FVector& world_pos_cm) const {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (!WorldToGrid(world_pos_cm, gx, gy, gz)) return FVector::ZeroVector;
    const float cx = gx - 0.5f, cy = gy - 0.5f, cz = gz - 0.5f;
    return FVector(SampleTrilinear(curl_x_, cx, cy, cz),
                   SampleTrilinear(curl_y_, cx, cy, cz),
                   SampleTrilinear(curl_z_, cx, cy, cz)) * static_cast<double>(kGridVelToVoxelsPerSec);
}

float FVioFluidSim3D::SampleTemperatureAtWorld(const FVector& world_pos_cm) const {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (!WorldToGrid(world_pos_cm, gx, gy, gz)) return 0.0f;
    return SampleTrilinear(temp_, gx - 0.5f, gy - 0.5f, gz - 0.5f);
}

float FVioFluidSim3D::SampleDensityAtWorld(const FVector& world_pos_cm) const {
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (!WorldToGrid(world_pos_cm, gx, gy, gz)) return 0.0f;
    return SampleTrilinear(density_, gx - 0.5f, gy - 0.5f, gz - 0.5f);
}

// ============================================================================
// True Two-Way Reciprocal Rigid <-> Fluid <-> Cloth <-> Groom Coupling
// ============================================================================
void FVioFluidSim3D::InjectRigidBodiesToFluid(const VioPhysicsWorld& world, const FVioFluidCouplingConfig& cfg) {
    for (const auto& kv : world.Bodies()) {
        const VioRigidBody& b = kv.second;
        switch (b.shape.kind) {
            case CollisionShapeKind::Sphere:
                RasterizeSphereObstacle(b.position, b.shape.extent.X, b.linear_velocity, false,
                                        cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
            case CollisionShapeKind::Box:
                RasterizeBoxObstacle(b.position, b.shape.extent, b.rotation, b.linear_velocity, b.angular_velocity,
                                     false, cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
            case CollisionShapeKind::Capsule: {
                const double r = std::max(1.0, b.shape.extent.X);
                const double seg_h = std::max(0.0, b.shape.extent.Z - r);
                const FVector axis = b.rotation.RotateVector(FVector::UpVector);
                RasterizeCapsuleObstacle(b.position - axis * seg_h, b.position + axis * seg_h, r,
                                         b.linear_velocity, false, cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
            }
        }
    }
}

void FVioFluidSim3D::InjectRigidBodiesToFluid(const VioArticulatedWorld& world, const FVioFluidCouplingConfig& cfg) {
    for (const auto& kv : world.Bodies()) {
        const FVioArticulatedBody& b = kv.second;
        switch (b.shape.type) {
            case EVioColliderType::Sphere:
                RasterizeSphereObstacle(b.position, b.shape.radius, b.linear_velocity, false,
                                        cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
            case EVioColliderType::Box:
                RasterizeBoxObstacle(b.position, b.shape.half_extents, b.rotation, b.linear_velocity, b.angular_velocity,
                                     false, cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
            case EVioColliderType::Capsule: {
                const double r = std::max(1.0, b.shape.radius);
                const double seg_h = std::max(0.0, b.shape.half_height - r);
                const FVector axis = b.rotation.RotateVector(FVector::UpVector);
                RasterizeCapsuleObstacle(b.position - axis * seg_h, b.position + axis * seg_h, r,
                                         b.linear_velocity, false, cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
            }
            case EVioColliderType::ConvexHull:
                RasterizeSphereObstacle(b.position, std::max(2.0, b.shape.BoundingRadius()), b.linear_velocity, false,
                                        cfg.wake_vorticity_scale, cfg.wake_velocity_blend);
                break;
        }
    }
}

void FVioFluidSim3D::ApplyFluidForcesToRigidBodies(VioPhysicsWorld& world, float dt,
                                                   const FVioFluidCouplingConfig& cfg) const {
    if (dt <= 0.0f) return;
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double cell_cm = std::max({ext.X / cfg_.nx, ext.Y / cfg_.ny, ext.Z / cfg_.nz});
    const double rho_kg_cm3 = static_cast<double>(cfg_.fluid_density_kg_m3) * 1.0e-6;
    static const FVector kSampleDirs[6] = {
        FVector( 1, 0, 0), FVector(-1, 0, 0),
        FVector( 0, 1, 0), FVector( 0,-1, 0),
        FVector( 0, 0, 1), FVector( 0, 0,-1)
    };

    for (auto& kv : world.Bodies()) {
        VioRigidBody& b = kv.second;
        if (b.type != VioBodyType::Dynamic || b.inv_mass <= 0.0) continue;
        float gx, gy, gz;
        if (!WorldToGrid(b.position, gx, gy, gz)) continue;

        const double rad = std::max({b.shape.extent.X, b.shape.extent.Y, b.shape.extent.Z, 2.0});
        const double probe_r = rad + cell_cm * 1.05;
        const double area_cm2 = ComputeShapeCrossSectionCm2(b.shape);
        const double vol_cm3 = ComputeShapeVolumeCm3(b.shape);

        FVector avg_vf = FVector::ZeroVector;
        FVector avg_gradp = FVector::ZeroVector;
        float avg_temp = 0.0f;
        int valid = 0;
        for (const FVector& dir : kSampleDirs) {
            const FVector pt = b.position + dir * probe_r;
            float px, py, pz;
            if (!WorldToGrid(pt, px, py, pz)) continue;
            avg_vf += SampleVelocityWorldCmS(pt);
            avg_gradp += SamplePressureGradientWorld(pt);
            avg_temp += SampleTemperatureAtWorld(pt);
            ++valid;
        }
        if (valid == 0) continue;
        const double inv_v = 1.0 / static_cast<double>(valid);
        avg_vf *= inv_v;
        avg_gradp *= inv_v;
        avg_temp *= static_cast<float>(inv_v);

        const FVector v_rel = avg_vf - b.linear_velocity;
        const double v_rel_mag = v_rel.Size();
        // Quadratic aerodynamic drag with implicit stability clamp (cannot overshoot fluid velocity in one step)
        FVector f_drag = v_rel * (0.5 * rho_kg_cm3 * static_cast<double>(cfg.solid_drag_coeff) * area_cm2 * v_rel_mag);
        const double max_drag_f = (b.mass / std::max(static_cast<double>(dt), 1e-4)) * v_rel_mag * 0.85;
        f_drag = ClampVectorMagnitude(f_drag, max_drag_f);

        // Shockwave & pressure-gradient force (-V * grad P)
        const FVector f_press = -avg_gradp * (vol_cm3 * static_cast<double>(cfg.pressure_force_scale));

        // Thermal buoyancy updraft from hot rising fireball/plume
        const FVector f_buoy(0.0, 0.0,
                             rho_kg_cm3 * vol_cm3 * 980.0 * static_cast<double>(avg_temp) *
                             static_cast<double>(cfg_.buoyancy) * 0.35 * static_cast<double>(cfg.buoyancy_force_scale));

        const FVector total_f = ClampVectorMagnitude(f_drag + f_press + f_buoy,
                                                     b.mass * static_cast<double>(cfg.max_rigid_accel_cm_s2));
        world.AddForce(b.body_id, total_f);
    }
}

void FVioFluidSim3D::ApplyFluidForcesToRigidBodies(VioArticulatedWorld& world, float dt,
                                                   const FVioFluidCouplingConfig& cfg) const {
    if (dt <= 0.0f) return;
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double cell_cm = std::max({ext.X / cfg_.nx, ext.Y / cfg_.ny, ext.Z / cfg_.nz});
    const double rho_kg_cm3 = static_cast<double>(cfg_.fluid_density_kg_m3) * 1.0e-6;
    static const FVector kSampleDirs[6] = {
        FVector( 1, 0, 0), FVector(-1, 0, 0),
        FVector( 0, 1, 0), FVector( 0,-1, 0),
        FVector( 0, 0, 1), FVector( 0, 0,-1)
    };

    for (auto& kv : world.Bodies()) {
        FVioArticulatedBody& b = kv.second;
        if (b.type != VioBodyType::Dynamic || b.inv_mass <= 0.0) continue;
        float gx, gy, gz;
        if (!WorldToGrid(b.position, gx, gy, gz)) continue;

        const double area_cm2 = ComputeArticulatedCrossSectionCm2(b.shape);
        const double vol_cm3 = ComputeArticulatedVolumeCm3(b.shape);
        const double sub_area = area_cm2 / 6.0;

        // Per-axis surface half-extents in body local space so boxes/capsules sample right outside their actual faces!
        FVector local_ext(2.0, 2.0, 2.0);
        if (b.shape.type == EVioColliderType::Box) {
            local_ext = FVector(std::max(1.0, b.shape.half_extents.X),
                                std::max(1.0, b.shape.half_extents.Y),
                                std::max(1.0, b.shape.half_extents.Z));
        } else if (b.shape.type == EVioColliderType::Capsule) {
            local_ext = FVector(std::max(1.0, b.shape.radius),
                                std::max(1.0, b.shape.radius),
                                std::max(1.0, b.shape.half_height));
        } else {
            const double r = std::max(2.0, b.shape.BoundingRadius());
            local_ext = FVector(r, r, r);
        }

        FVector f_total = FVector::ZeroVector;
        FVector tau_total = FVector::ZeroVector;
        FVector avg_gradp = FVector::ZeroVector;
        float avg_temp = 0.0f;
        int valid = 0;

        for (const FVector& local_dir : kSampleDirs) {
            const double face_dist = std::fabs(local_dir.X) * local_ext.X +
                                     std::fabs(local_dir.Y) * local_ext.Y +
                                     std::fabs(local_dir.Z) * local_ext.Z + cell_cm * 1.05;
            const FVector dir = b.rotation.RotateVector(local_dir);
            const FVector r_arm = dir * face_dist;
            const FVector pt = b.position + r_arm;
            float px, py, pz;
            if (!WorldToGrid(pt, px, py, pz)) continue;
            const FVector vf = SampleVelocityWorldCmS(pt);
            const FVector vb = b.linear_velocity + FVector::CrossProduct(b.angular_velocity, r_arm);
            const FVector v_rel = vf - vb;
            const double v_mag = v_rel.Size();
            FVector f_k = v_rel * (0.5 * rho_kg_cm3 * static_cast<double>(cfg.solid_drag_coeff) * sub_area * v_mag);

            // Cross-flow lift perpendicular to flow on asymmetric surface element
            if (cfg.solid_lift_coeff > 1e-4f && v_mag > 1e-4) {
                const double vn = FVector::DotProduct(v_rel, dir);
                const FVector lift_vec = dir * (v_mag * v_mag) - v_rel * vn;
                const double ll = lift_vec.Size();
                if (ll > 1e-6) {
                    f_k += (lift_vec / ll) * (0.5 * rho_kg_cm3 * static_cast<double>(cfg.solid_lift_coeff) * sub_area * v_mag * std::fabs(vn));
                }
            }
            const double max_fk = (b.mass / std::max(static_cast<double>(dt), 1e-4)) * v_mag * 0.45;
            f_k = ClampVectorMagnitude(f_k, max_fk);
            f_total += f_k;
            tau_total += FVector::CrossProduct(r_arm, f_k);

            avg_gradp += SamplePressureGradientWorld(pt);
            avg_temp += SampleTemperatureAtWorld(pt);
            ++valid;
        }
        if (valid == 0) continue;
        const double inv_v = 1.0 / static_cast<double>(valid);
        avg_gradp *= inv_v;
        avg_temp *= static_cast<float>(inv_v);

        const FVector f_press = -avg_gradp * (vol_cm3 * static_cast<double>(cfg.pressure_force_scale));
        const FVector f_buoy(0.0, 0.0,
                             rho_kg_cm3 * vol_cm3 * 980.0 * static_cast<double>(avg_temp) *
                             static_cast<double>(cfg_.buoyancy) * 0.35 * static_cast<double>(cfg.buoyancy_force_scale));

        f_total = ClampVectorMagnitude(f_total + f_press + f_buoy,
                                       b.mass * static_cast<double>(cfg.max_rigid_accel_cm_s2));
        if (f_total.SizeSquared() > 1e-6 || tau_total.SizeSquared() > 1e-6) {
            world.WakeBody(b.body_id);
            world.ApplyForce(b.body_id, f_total);
            world.ApplyTorque(b.body_id, tau_total);
        }
    }
}

void FVioFluidSim3D::CoupleRigidBodies(VioPhysicsWorld& world, float dt, const FVioFluidCouplingConfig& cfg) {
    InjectRigidBodiesToFluid(world, cfg);
    ApplyFluidForcesToRigidBodies(world, dt, cfg);
}

void FVioFluidSim3D::CoupleRigidBodies(VioArticulatedWorld& world, float dt, const FVioFluidCouplingConfig& cfg) {
    InjectRigidBodiesToFluid(world, cfg);
    ApplyFluidForcesToRigidBodies(world, dt, cfg);
}

void FVioFluidSim3D::InjectClothToFluid(const FVioClothSim& cloth, float dt, const FVioFluidCouplingConfig& cfg) {
    if (dt <= 0.0f || cloth.ParticleCount() == 0) return;
    const auto& pos = cloth.Positions();
    const auto& vel = cloth.Velocities();
    const auto& tris = cloth.TriangleIndices();
    const FVector ext = cfg_.world_max - cfg_.world_min;
    const double cell_vol_cm3 = std::max(1.0, (ext.X / cfg_.nx) * (ext.Y / cfg_.ny) * (ext.Z / cfg_.nz));
    const double cell_cm = std::cbrt(cell_vol_cm3);

    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const uint32_t i0 = tris[t], i1 = tris[t + 1], i2 = tris[t + 2];
        if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
        const FVector c = (pos[i0] + pos[i1] + pos[i2]) * (1.0 / 3.0);
        float gx, gy, gz;
        if (!WorldToGrid(c, gx, gy, gz)) continue;
        const FVector vc = (vel[i0] + vel[i1] + vel[i2]) * (1.0 / 3.0);
        const FVector vf_world = SampleVelocityWorldCmS(c);
        const FVector v_slip = vc - vf_world;
        if (v_slip.SizeSquared() < 1e-4) continue;

        const FVector cross_e = FVector::CrossProduct(pos[i1] - pos[i0], pos[i2] - pos[i0]);
        const double area = 0.5 * cross_e.Size();
        if (area <= 1e-4) continue;
        const FVector n = cross_e / (2.0 * area);

        const int ix = std::clamp(static_cast<int>(gx), 0, cfg_.nx - 1);
        const int iy = std::clamp(static_cast<int>(gy), 0, cfg_.ny - 1);
        const int iz = std::clamp(static_cast<int>(gz), 0, cfg_.nz - 1);
        const size_t idx = Idx(ix, iy, iz);
        if (solid_[idx] != 0u) continue;

        const double area_ratio = std::clamp(area / (cell_cm * cell_cm), 0.08, 1.0);
        const double blend = std::clamp(static_cast<double>(cfg.cloth_feedback_scale) * area_ratio * 0.55, 0.0, 0.75);
        // Normal sweep pushes air strongly; tangential motion adds shear wake vorticity
        const FVector n_push = n * FVector::DotProduct(v_slip, n);
        const FVector dv_world = (n_push * 0.85 + v_slip * 0.35) * blend;
        const FVector dv_g = WorldToGridVelocity(dv_world);
        const float ax = static_cast<float>(dv_g.X);
        const float ay = static_cast<float>(dv_g.Y);
        const float az = static_cast<float>(dv_g.Z);
        vx_[idx] += ax; vy_[idx] += ay; vz_[idx] += az;
        u_face_[UIdx(ix, iy, iz)] += 0.5f * ax; u_face_[UIdx(ix + 1, iy, iz)] += 0.5f * ax;
        v_face_[VIdx(ix, iy, iz)] += 0.5f * ay; v_face_[VIdx(ix, iy + 1, iz)] += 0.5f * ay;
        w_face_[WIdx(ix, iy, iz)] += 0.5f * az; w_face_[WIdx(ix, iy, iz + 1)] += 0.5f * az;
    }
}

void FVioFluidSim3D::ApplyFluidForcesToCloth(FVioClothSim& cloth, float dt, const FVioFluidCouplingConfig& cfg) const {
    if (dt <= 0.0f || cloth.ParticleCount() == 0) return;
    const auto& pos = cloth.Positions();
    const auto& vel = cloth.Velocities();
    const auto& tris = cloth.TriangleIndices();
    const auto& inv_m = cloth.InvMasses();
    const double rho_kg_cm3 = static_cast<double>(cfg_.fluid_density_kg_m3) * 1.0e-6;
    const double drag_c = std::max(cloth.DragCoefficient, 0.5 * rho_kg_cm3 * 1.2) * static_cast<double>(cfg.cloth_drag_scale);
    const double lift_c = std::max(cloth.LiftCoefficient, 0.5 * rho_kg_cm3 * 0.45) * static_cast<double>(cfg.cloth_drag_scale);
    const double max_v_force = cloth.ParticleMass * static_cast<double>(cfg.max_cloth_accel_cm_s2);

    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const uint32_t i0 = tris[t], i1 = tris[t + 1], i2 = tris[t + 2];
        if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
        const FVector c = (pos[i0] + pos[i1] + pos[i2]) * (1.0 / 3.0);
        float gx, gy, gz;
        if (!WorldToGrid(c, gx, gy, gz)) continue;

        const FVector cross_e = FVector::CrossProduct(pos[i1] - pos[i0], pos[i2] - pos[i0]);
        const double double_area = cross_e.Size();
        if (double_area <= 1e-8) continue;
        const double area = 0.5 * double_area;
        const FVector normal = cross_e / double_area;

        const FVector vc = (vel[i0] + vel[i1] + vel[i2]) * (1.0 / 3.0);
        const FVector vf = SampleVelocityWorldCmS(c);
        const FVector v_rel = vf - vc;
        const double v_mag = v_rel.Size();

        FVector f_tri = FVector::ZeroVector;
        if (v_mag > 1e-5) {
            const double vn = FVector::DotProduct(v_rel, normal);
            const double cos_a = vn / v_mag;
            f_tri += (normal * vn + v_rel * 0.25) * (drag_c * area * v_mag);
            if (lift_c > 1e-12) {
                const FVector lift_dir = normal * (v_mag * v_mag) - v_rel * vn;
                const double ll = lift_dir.Size();
                if (ll > 1e-6) {
                    f_tri += (lift_dir / ll) * (lift_c * area * v_mag * v_mag * std::fabs(cos_a));
                }
            }
        }

        // Shockwave pressure-gradient push + thermal buoyancy updraft
        const FVector grad_p = SamplePressureGradientWorld(c);
        const double eff_thickness = std::max(cloth.ClothThickness, 2.0);
        f_tri += -grad_p * (area * eff_thickness * static_cast<double>(cfg.cloth_pressure_scale));

        const float temp_c = SampleTemperatureAtWorld(c);
        if (temp_c > 1e-4f) {
            f_tri.Z += rho_kg_cm3 * area * eff_thickness * 980.0 * static_cast<double>(temp_c) *
                       static_cast<double>(cfg_.buoyancy) * static_cast<double>(cfg.buoyancy_force_scale);
        }

        const FVector f_third = ClampVectorMagnitude(f_tri * (1.0 / 3.0), max_v_force);
        if (inv_m[i0] > 0.0) cloth.AddExternalVertexForce(i0, f_third);
        if (inv_m[i1] > 0.0) cloth.AddExternalVertexForce(i1, f_third);
        if (inv_m[i2] > 0.0) cloth.AddExternalVertexForce(i2, f_third);
    }
}

void FVioFluidSim3D::CoupleCloth(FVioClothSim& cloth, float dt, const FVioFluidCouplingConfig& cfg) {
    InjectClothToFluid(cloth, dt, cfg);
    ApplyFluidForcesToCloth(cloth, dt, cfg);
}

void FVioFluidSim3D::InjectGroomToFluid(const UVioGroomComponent& groom, float dt, const FVioFluidCouplingConfig& cfg) {
    if (dt <= 1e-5f) return;
    groom.SyncFromGpuIfNeeded();
    if (groom.SimStrands.empty()) return;
    const FTransform comp_xf = groom.GetComponentTransform();
    const double inv_dt = 1.0 / static_cast<double>(dt);

    for (const auto& strand : groom.SimStrands) {
        const size_t n = strand.points.size();
        if (n < 2 || strand.prev_points.size() != n) continue;
        for (size_t i = 1; i < n; ++i) {
            const FVector p_w = comp_xf.TransformPosition(FVector(strand.points[i].X, strand.points[i].Y, strand.points[i].Z));
            float gx, gy, gz;
            if (!WorldToGrid(p_w, gx, gy, gz)) continue;
            const FVector prev_w = comp_xf.TransformPosition(FVector(strand.prev_points[i].X, strand.prev_points[i].Y, strand.prev_points[i].Z));
            const FVector v_w = (p_w - prev_w) * inv_dt;
            const FVector vf_w = SampleVelocityWorldCmS(p_w);
            const FVector v_slip = v_w - vf_w;
            if (v_slip.SizeSquared() < 1.0) continue;

            const int ix = std::clamp(static_cast<int>(gx), 0, cfg_.nx - 1);
            const int iy = std::clamp(static_cast<int>(gy), 0, cfg_.ny - 1);
            const int iz = std::clamp(static_cast<int>(gz), 0, cfg_.nz - 1);
            const size_t idx = Idx(ix, iy, iz);
            if (solid_[idx] != 0u) continue;

            const double blend = std::clamp(static_cast<double>(cfg.groom_feedback_scale) * 0.08, 0.0, 0.35);
            const FVector dv_g = WorldToGridVelocity(v_slip * blend);
            const float ax = static_cast<float>(dv_g.X);
            const float ay = static_cast<float>(dv_g.Y);
            const float az = static_cast<float>(dv_g.Z);
            vx_[idx] += ax; vy_[idx] += ay; vz_[idx] += az;
            u_face_[UIdx(ix, iy, iz)] += 0.5f * ax; u_face_[UIdx(ix + 1, iy, iz)] += 0.5f * ax;
            v_face_[VIdx(ix, iy, iz)] += 0.5f * ay; v_face_[VIdx(ix, iy + 1, iz)] += 0.5f * ay;
            w_face_[WIdx(ix, iy, iz)] += 0.5f * az; w_face_[WIdx(ix, iy, iz + 1)] += 0.5f * az;
        }
    }
}

void FVioFluidSim3D::ApplyFluidForcesToGroom(UVioGroomComponent& groom, float dt, const FVioFluidCouplingConfig& cfg) const {
    if (dt <= 1e-5f) return;
    groom.SyncFromGpuIfNeeded();
    if (groom.SimStrands.empty()) return;

    const float clamped_dt = std::min(dt, 0.05f);
    const double dt_d = static_cast<double>(clamped_dt);
    const double inv_dt = 1.0 / dt_d;
    const FTransform comp_xf = groom.GetComponentTransform();
    const FQuat inv_rot = comp_xf.GetRotation().Inverse();
    const auto& rest_lens = groom.GetRestSegmentLengths();
    const auto& rest_pos = groom.GetRestPositions();
    bool any_modified = false;

    for (size_t s = 0; s < groom.SimStrands.size(); ++s) {
        auto& st = groom.SimStrands[s];
        const size_t n = st.points.size();
        if (n < 2) continue;
        if (st.prev_points.size() != n) st.prev_points = st.points;
        const float inv_nm1 = 1.0f / static_cast<float>(n - 1);
        bool strand_hit = false;

        for (size_t i = 1; i < n; ++i) {
            const FVector p_w = comp_xf.TransformPosition(FVector(st.points[i].X, st.points[i].Y, st.points[i].Z));
            float gx, gy, gz;
            if (!WorldToGrid(p_w, gx, gy, gz)) continue;
            const FVector prev_w = comp_xf.TransformPosition(FVector(st.prev_points[i].X, st.prev_points[i].Y, st.prev_points[i].Z));
            const FVector v_pt = (p_w - prev_w) * inv_dt;

            const FVector vf = SampleVelocityWorldCmS(p_w);
            const FVector grad_p = SamplePressureGradientWorld(p_w);
            const float temp_c = SampleTemperatureAtWorld(p_w);

            const double tip_w = 0.35 + 0.65 * static_cast<double>(static_cast<float>(i) * inv_nm1);
            // Aerodynamic strand drag + blast shockwave pressure gradient + thermal buoyancy updraft
            const FVector v_rel = vf - v_pt;
            FVector acc_w = v_rel * (3.8 * tip_w * static_cast<double>(cfg.groom_drag_scale));
            // Hair strand mass per unit volume ~ 0.0013 kg/cm^3 -> a_press = -grad_P / rho_hair
            acc_w += (-grad_p / 0.0013) * (tip_w * static_cast<double>(cfg.groom_pressure_scale));
            if (temp_c > 1e-4f) {
                acc_w.Z += 650.0 * static_cast<double>(temp_c) * tip_w * static_cast<double>(cfg.buoyancy_force_scale);
            }
            acc_w = ClampVectorMagnitude(acc_w, static_cast<double>(cfg.max_groom_accel_cm_s2));

            if (acc_w.SizeSquared() > 1e-4) {
                const FVector acc_loc = inv_rot.RotateVector(acc_w);
                const float dx_l = static_cast<float>(acc_loc.X * dt_d * dt_d);
                const float dy_l = static_cast<float>(acc_loc.Y * dt_d * dt_d);
                const float dz_l = static_cast<float>(acc_loc.Z * dt_d * dt_d);
                st.points[i].X += dx_l;
                st.points[i].Y += dy_l;
                st.points[i].Z += dz_l;
                strand_hit = true;
            }
        }

        // Preserve exact root pinning & FTL segment inextensibility after fluid impulse
        if (strand_hit) {
            any_modified = true;
            if (s < rest_pos.size() && !rest_pos[s].empty()) {
                st.points[0] = rest_pos[s][0];
                st.prev_points[0] = rest_pos[s][0];
            }
            if (s < rest_lens.size() && rest_lens[s].size() + 1 == n) {
                for (size_t i = 0; i + 1 < n; ++i) {
                    const FVector3f& p0 = st.points[i];
                    const FVector3f& p1 = st.points[i + 1];
                    const float dx = p1.X - p0.X;
                    const float dy = p1.Y - p0.Y;
                    const float dz = p1.Z - p0.Z;
                    const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const float target = rest_lens[s][i];
                    if (len > 1e-6f) {
                        const float sc = target / len;
                        st.points[i + 1] = FVector3f(p0.X + dx * sc, p0.Y + dy * sc, p0.Z + dz * sc);
                    }
                }
            }
        }
    }

    if (any_modified) {
        ++groom.CpuStateRevision;
        ++groom.SimStepRevision;
        ++groom.GeometryRevision;
        groom.UpdateBounds();
        groom.MarkRenderStateDirty();
    }
}

void FVioFluidSim3D::CoupleGroom(UVioGroomComponent& groom, float dt, const FVioFluidCouplingConfig& cfg) {
    InjectGroomToFluid(groom, dt, cfg);
    ApplyFluidForcesToGroom(groom, dt, cfg);
}

void FVioFluidSim3D::StepCoupled(float dt,
                                 VioPhysicsWorld* physics_world,
                                 VioArticulatedWorld* articulated_world,
                                 const std::vector<FVioClothSim*>& cloth_sims,
                                 const std::vector<UVioGroomComponent*>& groom_comps,
                                 const CollisionWorld* static_world,
                                 const FVioFluidCouplingConfig& cfg) {
    dt = std::clamp(dt, 1e-4f, 0.05f);

    // 1. Solid / Cloth / Groom -> Fluid (obstacle rasterization + wake vorticity before pressure projection)
    ClearObstacles(false);
    if (physics_world) InjectRigidBodiesToFluid(*physics_world, cfg);
    if (articulated_world) InjectRigidBodiesToFluid(*articulated_world, cfg);
    for (FVioClothSim* c : cloth_sims) {
        if (c) InjectClothToFluid(*c, dt, cfg);
    }
    for (UVioGroomComponent* g : groom_comps) {
        if (g) InjectGroomToFluid(*g, dt, cfg);
    }

    // 2. Step 3D Navier-Stokes with V-Cycle Geometric Multigrid (exact Neumann solid BCs!)
    Step(dt);

    // 3. Fluid -> Rigid Bodies / Cloth / Groom (drag, lift, pressure-gradient shockwave, buoyancy)
    if (physics_world) ApplyFluidForcesToRigidBodies(*physics_world, dt, cfg);
    if (articulated_world) ApplyFluidForcesToRigidBodies(*articulated_world, dt, cfg);
    for (FVioClothSim* c : cloth_sims) {
        if (c) ApplyFluidForcesToCloth(*c, dt, cfg);
    }
    for (UVioGroomComponent* g : groom_comps) {
        if (g) ApplyFluidForcesToGroom(*g, dt, cfg);
    }

    // 4. Advance coupled rigid, cloth, and groom solvers
    if (physics_world) physics_world->Step(static_cast<double>(dt), static_world, 2);
    if (articulated_world) articulated_world->Step(static_cast<double>(dt), static_world, 4, 8);
    for (FVioClothSim* c : cloth_sims) {
        if (c) c->Step(static_cast<double>(dt), static_world, 4);
    }
    for (UVioGroomComponent* g : groom_comps) {
        if (g) g->TickGroom(dt, FVector::ZeroVector);
    }
}

void FVioFluidSim3D::StepCoupledWorld(UWorld& world, float dt, const FVioFluidCouplingConfig& cfg) {
    coupled_cloths_scratch_.clear();
    coupled_cloth_comps_scratch_.clear();
    coupled_grooms_scratch_.clear();

    for (UPrimitiveComponent* pc : world.PrimitiveComponents) {
        if (!pc) continue;
        if (auto* cc = Cast<UVioClothComponent>(pc)) {
            cc->SyncFromGpuIfNeeded();
            coupled_cloths_scratch_.push_back(&cc->Sim);
            coupled_cloth_comps_scratch_.push_back(cc);
        } else if (auto* gc = Cast<UVioGroomComponent>(pc)) {
            coupled_grooms_scratch_.push_back(gc);
        }
    }

    StepCoupled(dt, &world.PhysicsSim, &world.GetArticulatedPhysics(),
                coupled_cloths_scratch_, coupled_grooms_scratch_, &world.Collision, cfg);

    for (UVioClothComponent* cc : coupled_cloth_comps_scratch_) {
        ++cc->CpuStateRevision;
        ++cc->SimStepRevision;
        cc->SyncMeshSectionFromSim();
    }
}

void FVioFluidSim3D::PackVolumeRGBA32F(std::vector<float>& out_rgba) const {
    const size_t n = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz);
    out_rgba.resize(n * 4u);
    for (size_t i = 0; i < n; ++i) {
        out_rgba[i * 4 + 0] = density_[i];
        out_rgba[i * 4 + 1] = temp_[i];
        out_rgba[i * 4 + 2] = fuel_[i];
        out_rgba[i * 4 + 3] = std::sqrt(vx_[i] * vx_[i] + vy_[i] * vy_[i] + vz_[i] * vz_[i]);
    }
}

GpuFluidVolumeUniforms FVioFluidSim3D::MakeGpuUniforms(float density_scale, float fire_intensity) const {
    GpuFluidVolumeUniforms u{};
    u.bounds_min[0] = static_cast<float>(cfg_.world_min.X);
    u.bounds_min[1] = static_cast<float>(cfg_.world_min.Y);
    u.bounds_min[2] = static_cast<float>(cfg_.world_min.Z);
    u.bounds_min[3] = 1.0f; // enabled
    u.bounds_max[0] = static_cast<float>(cfg_.world_max.X);
    u.bounds_max[1] = static_cast<float>(cfg_.world_max.Y);
    u.bounds_max[2] = static_cast<float>(cfg_.world_max.Z);
    u.bounds_max[3] = density_scale;
    u.params[0] = fire_intensity;
    u.params[1] = cfg_.buoyancy;
    u.params[2] = cfg_.vorticity_strength;
    u.params[3] = static_cast<float>(cfg_.nx);
    return u;
}

// ============================================================================
// FVioOceanFftSim — Tessendorf Phillips-Spectrum 2D Radix-2 FFT Ocean
// ============================================================================
FVioOceanFftSim::FVioOceanFftSim(const FVioOceanFftConfig& cfg)
    : ocean_id_(Uuid7::New()), cfg_(cfg) {
    int n = 64;
    if (cfg_.grid_size >= 128) n = 128;
    else if (cfg_.grid_size <= 32) n = 32;
    cfg_.grid_size = n;
    InitPhillipsSpectrum();
    Step(0.0f);
}

void FVioOceanFftSim::InitPhillipsSpectrum() {
    const int N = cfg_.grid_size;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    h0_re_.assign(total, 0.0f);
    h0_im_.assign(total, 0.0f);
    h0_conj_re_.assign(total, 0.0f);
    h0_conj_im_.assign(total, 0.0f);
    omega_.assign(total, 0.0f);
    height_cm_.assign(total, 0.0f);
    disp_x_cm_.assign(total, 0.0f);
    disp_y_cm_.assign(total, 0.0f);
    grad_x_.assign(total, 0.0f);
    grad_y_.assign(total, 0.0f);
    foam_.assign(total, 0.0f);
    fft_h_re_.assign(total, 0.0f);
    fft_h_im_.assign(total, 0.0f);
    fft_dxy_re_.assign(total, 0.0f);
    fft_dxy_im_.assign(total, 0.0f);
    fft_sxy_re_.assign(total, 0.0f);
    fft_sxy_im_.assign(total, 0.0f);
    fft_col_re_.assign(static_cast<size_t>(N), 0.0f);
    fft_col_im_.assign(static_cast<size_t>(N), 0.0f);

    const float L_m = std::max(1.0f, cfg_.patch_size_cm * 0.01f);
    const float g = 9.81f;
    const float V = std::max(0.5f, cfg_.wind_speed_mps);
    const float L_wave = (V * V) / g;
    const float wlen = std::sqrt(cfg_.wind_dir_x * cfg_.wind_dir_x + cfg_.wind_dir_y * cfg_.wind_dir_y) + 1e-6f;
    const float wx = cfg_.wind_dir_x / wlen;
    const float wy = cfg_.wind_dir_y / wlen;
    const float small_l = L_m * 0.001f;

    auto phillips = [&](float kx, float ky) -> float {
        const float k2 = kx * kx + ky * ky;
        if (k2 < 1e-8f) return 0.0f;
        const float k4 = k2 * k2;
        const float k = std::sqrt(k2);
        const float k_dot_w = (kx * wx + ky * wy) / k;
        const float kw2 = k_dot_w * k_dot_w;
        const float damp = std::exp(-k2 * small_l * small_l);
        return cfg_.amplitude * (std::exp(-1.0f / (k2 * L_wave * L_wave)) / k4) * kw2 * damp;
    };

    auto gaussPair = [&](int x, int y, float& g0, float& g1) {
        const float u1 = std::max(1e-6f, Hash3f(x, y, 1, cfg_.seed));
        const float u2 = Hash3f(x, y, 2, cfg_.seed + 997u);
        const float mag = std::sqrt(-2.0f * std::log(u1));
        g0 = mag * std::cos(kTwoPiF * u2);
        g1 = mag * std::sin(kTwoPiF * u2);
    };

    for (int m = 0; m < N; ++m) {
        const float ky = kTwoPiF * static_cast<float>(m - N / 2) / L_m;
        for (int n = 0; n < N; ++n) {
            const float kx = kTwoPiF * static_cast<float>(n - N / 2) / L_m;
            const size_t i = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
            const float p = std::sqrt(std::max(0.0f, phillips(kx, ky)) * 0.5f);
            float r0 = 0.0f, r1 = 0.0f;
            gaussPair(n, m, r0, r1);
            h0_re_[i] = r0 * p;
            h0_im_[i] = r1 * p;

            const float pm = std::sqrt(std::max(0.0f, phillips(-kx, -ky)) * 0.5f);
            float rm0 = 0.0f, rm1 = 0.0f;
            gaussPair((N - n) % N, (N - m) % N, rm0, rm1);
            h0_conj_re_[i] = rm0 * pm;
            h0_conj_im_[i] = -rm1 * pm;

            omega_[i] = std::sqrt(g * std::sqrt(kx * kx + ky * ky));
        }
    }
}

void FVioOceanFftSim::Fft1DInPlace(float* re, float* im, size_t n, bool inverse) {
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const float sign = inverse ? 1.0f : -1.0f;
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = sign * kTwoPiF / static_cast<float>(len);
        const float wlen_re = std::cos(ang);
        const float wlen_im = std::sin(ang);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (size_t j = 0; j < half; ++j) {
                const size_t u = i + j;
                const size_t v = u + half;
                const float vr = re[v] * w_re - im[v] * w_im;
                const float vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const float next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
    }
}

void FVioOceanFftSim::Fft1D(std::vector<float>& re, std::vector<float>& im, bool inverse) {
    Fft1DInPlace(re.data(), im.data(), re.size(), inverse);
}

void FVioOceanFftSim::Fft2D(int n, std::vector<float>& re, std::vector<float>& im, bool inverse,
                            std::vector<float>& col_re, std::vector<float>& col_im) {
    const size_t nu = static_cast<size_t>(n);
    // In-place row FFTs (zero copy!)
    for (int y = 0; y < n; ++y) {
        const size_t off = static_cast<size_t>(y) * nu;
        Fft1DInPlace(re.data() + off, im.data() + off, nu, inverse);
    }
    // Column FFTs using pre-allocated scratch buffers (zero heap allocation!)
    col_re.resize(nu);
    col_im.resize(nu);
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) {
            const size_t idx = static_cast<size_t>(y) * nu + static_cast<size_t>(x);
            col_re[static_cast<size_t>(y)] = re[idx];
            col_im[static_cast<size_t>(y)] = im[idx];
        }
        Fft1DInPlace(col_re.data(), col_im.data(), nu, inverse);
        for (int y = 0; y < n; ++y) {
            const size_t idx = static_cast<size_t>(y) * nu + static_cast<size_t>(x);
            re[idx] = col_re[static_cast<size_t>(y)];
            im[idx] = col_im[static_cast<size_t>(y)];
        }
    }
}

void FVioOceanFftSim::Step(float time_s) {
    time_s_ = time_s;
    const int N = cfg_.grid_size;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    const float L_m = std::max(1.0f, cfg_.patch_size_cm * 0.01f);
    const float k_scale = kTwoPiF / L_m;

    if (fft_h_re_.size() != total) {
        fft_h_re_.resize(total); fft_h_im_.resize(total);
        fft_dxy_re_.resize(total); fft_dxy_im_.resize(total);
        fft_sxy_re_.resize(total); fft_sxy_im_.resize(total);
    }

    // Complex-pair spectrum packing: pack real spatial fields (dx, dy) into dx_hat + i*dy_hat
    // and (sx, sy) into sx_hat + i*sy_hat, reducing 5x 2D FFTs to 3x 2D FFTs.
    // Zeroing the anti-Hermitian Nyquist derivative row (m==0 for ky) and col (n==0 for kx)
    // guarantees strict Hermitian symmetry (exact discrete derivative d/dx cos(pi*x) = 0, zero imaginary cross-talk!).
    for (int m = 0; m < N; ++m) {
        const float ky = (m == 0) ? 0.0f : (k_scale * static_cast<float>(m - N / 2));
        const size_t row = static_cast<size_t>(m) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            const float kx = (n == 0) ? 0.0f : (k_scale * static_cast<float>(n - N / 2));
            const size_t i = row + static_cast<size_t>(n);
            const float wt = omega_[i] * time_s;
            const float c = std::cos(wt);
            const float s = std::sin(wt);
            // h(k,t) = h0(k) * e^{i*w*t} + h0*(-k) * e^{-i*w*t}
            const float hr = (h0_re_[i] * c - h0_im_[i] * s) + (h0_conj_re_[i] * c + h0_conj_im_[i] * s);
            const float hi = (h0_re_[i] * s + h0_im_[i] * c) + (-h0_conj_re_[i] * s + h0_conj_im_[i] * c);
            fft_h_re_[i] = hr;
            fft_h_im_[i] = hi;

            const float k2 = kx * kx + ky * ky;
            if (k2 > 1e-12f) {
                const float inv_k = 1.0f / std::sqrt(k2);
                const float nx_k = kx * inv_k;
                const float ny_k = ky * inv_k;
                // dx_hat = (hi*nx, -hr*nx), dy_hat = (hi*ny, -hr*ny) -> dx_hat + i*dy_hat = (hi*nx + hr*ny, -hr*nx + hi*ny)
                fft_dxy_re_[i] = hi * nx_k + hr * ny_k;
                fft_dxy_im_[i] = -hr * nx_k + hi * ny_k;
            } else {
                fft_dxy_re_[i] = 0.0f;
                fft_dxy_im_[i] = 0.0f;
            }
            // sx_hat = (-hi*kx, hr*kx), sy_hat = (-hi*ky, hr*ky) -> sx_hat + i*sy_hat = (-hi*kx - hr*ky, hr*kx - hi*ky)
            fft_sxy_re_[i] = -hi * kx - hr * ky;
            fft_sxy_im_[i] = hr * kx - hi * ky;
        }
    }

    Fft2D(N, fft_h_re_, fft_h_im_, true, fft_col_re_, fft_col_im_);
    Fft2D(N, fft_dxy_re_, fft_dxy_im_, true, fft_col_re_, fft_col_im_);
    Fft2D(N, fft_sxy_re_, fft_sxy_im_, true, fft_col_re_, fft_col_im_);

    max_height_cm_ = 0.0f;
    max_foam_ = 0.0f;
    const float to_cm = 100.0f;
    const float chop_cm = cfg_.choppiness * to_cm;
    for (int y = 0; y < N; ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(N);
        for (int x = 0; x < N; ++x) {
            const size_t i = row + static_cast<size_t>(x);
            const float sign = ((x + y) & 1) ? -1.0f : 1.0f;
            height_cm_[i] = fft_h_re_[i] * sign * to_cm;
            disp_x_cm_[i] = fft_dxy_re_[i] * sign * chop_cm;
            disp_y_cm_[i] = fft_dxy_im_[i] * sign * chop_cm;
            grad_x_[i] = fft_sxy_re_[i] * sign;
            grad_y_[i] = fft_sxy_im_[i] * sign;
            max_height_cm_ = std::max(max_height_cm_, std::fabs(height_cm_[i]));
        }
    }

    // Compute Jacobian determinant J = (1 + dDx/dx)(1 + dDy/dy) - (dDx/dy)(dDy/dx) for folding whitecaps
    const float cell_cm = cfg_.patch_size_cm / static_cast<float>(N);
    const float inv_2cell = 0.5f / std::max(1.0f, cell_cm);
    for (int y = 0; y < N; ++y) {
        const int ym = (y + N - 1) % N;
        const int yp = (y + 1) % N;
        for (int x = 0; x < N; ++x) {
            const int xm = (x + N - 1) % N;
            const int xp = (x + 1) % N;
            const size_t i = static_cast<size_t>(y * N + x);
            const float jxx = 1.0f + (disp_x_cm_[static_cast<size_t>(y * N + xp)] - disp_x_cm_[static_cast<size_t>(y * N + xm)]) * inv_2cell;
            const float jyy = 1.0f + (disp_y_cm_[static_cast<size_t>(yp * N + x)] - disp_y_cm_[static_cast<size_t>(ym * N + x)]) * inv_2cell;
            const float jxy = (disp_x_cm_[static_cast<size_t>(yp * N + x)] - disp_x_cm_[static_cast<size_t>(ym * N + x)]) * inv_2cell;
            const float jyx = (disp_y_cm_[static_cast<size_t>(y * N + xp)] - disp_y_cm_[static_cast<size_t>(y * N + xm)]) * inv_2cell;
            const float J = jxx * jyy - jxy * jyx;
            const float crest_boost = std::clamp(height_cm_[i] / std::max(30.0f, max_height_cm_), 0.0f, 1.0f) * 0.45f;
            const float f = std::clamp((1.0f - J) * 1.35f + crest_boost - cfg_.foam_threshold, 0.0f, 1.0f);
            foam_[i] = f;
            max_foam_ = std::max(max_foam_, f);
        }
    }
}

FVioOceanSample FVioOceanFftSim::SampleAtWorld(double world_x_cm, double world_y_cm, double sea_level_z_cm) const {
    const int N = cfg_.grid_size;
    const double inv_patch = 1.0 / std::max(1.0, static_cast<double>(cfg_.patch_size_cm));
    double u = std::fmod(world_x_cm * inv_patch, 1.0); if (u < 0.0) u += 1.0;
    double v = std::fmod(world_y_cm * inv_patch, 1.0); if (v < 0.0) v += 1.0;
    const double gx = u * static_cast<double>(N);
    const double gy = v * static_cast<double>(N);
    const int x0 = static_cast<int>(std::floor(gx)) % N;
    const int y0 = static_cast<int>(std::floor(gy)) % N;
    const int x1 = (x0 + 1) % N;
    const int y1 = (y0 + 1) % N;
    const float fx = static_cast<float>(gx - std::floor(gx));
    const float fy = static_cast<float>(gy - std::floor(gy));

    auto bilerp = [&](const std::vector<float>& arr) -> float {
        const float a = arr[static_cast<size_t>(y0 * N + x0)] * (1.0f - fx) + arr[static_cast<size_t>(y0 * N + x1)] * fx;
        const float b = arr[static_cast<size_t>(y1 * N + x0)] * (1.0f - fx) + arr[static_cast<size_t>(y1 * N + x1)] * fx;
        return a * (1.0f - fy) + b * fy;
    };

    FVioOceanSample s{};
    s.height_cm = static_cast<float>(sea_level_z_cm) + bilerp(height_cm_);
    s.disp_x_cm = bilerp(disp_x_cm_);
    s.disp_y_cm = bilerp(disp_y_cm_);
    const float sx = bilerp(grad_x_);
    const float sy = bilerp(grad_y_);
    s.normal = FVector(-sx, -sy, 1.0).GetSafeNormal();
    s.foam = bilerp(foam_);
    return s;
}

void FVioOceanFftSim::BuildDisplacedOceanMesh(float half_extent_cm, float sea_level_z_cm, int mesh_res,
                                              std::vector<GpuVertex>& out_verts,
                                              std::vector<uint32_t>& out_indices) const {
    mesh_res = std::clamp(mesh_res, 8, 160);
    out_verts.clear();
    out_indices.clear();
    const int stride = mesh_res + 1;
    out_verts.reserve(static_cast<size_t>(stride * stride));
    out_indices.reserve(static_cast<size_t>(mesh_res * mesh_res * 6));

    for (int iy = 0; iy <= mesh_res; ++iy) {
        const float ty = static_cast<float>(iy) / static_cast<float>(mesh_res);
        const float wy = -half_extent_cm + ty * (2.0f * half_extent_cm);
        for (int ix = 0; ix <= mesh_res; ++ix) {
            const float tx = static_cast<float>(ix) / static_cast<float>(mesh_res);
            const float wx = -half_extent_cm + tx * (2.0f * half_extent_cm);
            const FVioOceanSample smp = SampleAtWorld(wx, wy, sea_level_z_cm);
            GpuVertex gv{};
            gv.pos[0] = wx + smp.disp_x_cm;
            gv.pos[1] = wy + smp.disp_y_cm;
            gv.pos[2] = smp.height_cm;
            gv.u = tx * 4.0f;
            gv.v = ty * 4.0f;
            gv.normal[0] = PackSNorm16(static_cast<float>(smp.normal.X));
            gv.normal[1] = PackSNorm16(static_cast<float>(smp.normal.Y));
            gv.normal[2] = PackSNorm16(static_cast<float>(smp.normal.Z));
            // Tint deep ocean navy -> turquoise crest -> whitecap foam in vertex colors
            const float h_norm = std::clamp((smp.height_cm - sea_level_z_cm) / std::max(40.0f, max_height_cm_) * 0.5f + 0.5f, 0.0f, 1.0f);
            const float fm = std::clamp(smp.foam, 0.0f, 1.0f);
            const float r = std::clamp((0.03f + 0.08f * h_norm) * (1.0f - fm) + 0.94f * fm, 0.0f, 1.0f);
            const float g = std::clamp((0.18f + 0.28f * h_norm) * (1.0f - fm) + 0.96f * fm, 0.0f, 1.0f);
            const float b = std::clamp((0.34f + 0.24f * h_norm) * (1.0f - fm) + 0.99f * fm, 0.0f, 1.0f);
            gv.color[0] = static_cast<uint8_t>(r * 255.0f);
            gv.color[1] = static_cast<uint8_t>(g * 255.0f);
            gv.color[2] = static_cast<uint8_t>(b * 255.0f);
            gv.color[3] = 255u;
            out_verts.push_back(gv);
        }
    }
    for (int iy = 0; iy < mesh_res; ++iy) {
        for (int ix = 0; ix < mesh_res; ++ix) {
            const uint32_t a = static_cast<uint32_t>(iy * stride + ix);
            const uint32_t b = a + 1u;
            const uint32_t c = static_cast<uint32_t>((iy + 1) * stride + ix);
            const uint32_t d = c + 1u;
            out_indices.push_back(a); out_indices.push_back(b); out_indices.push_back(d);
            out_indices.push_back(a); out_indices.push_back(d); out_indices.push_back(c);
        }
    }
}

void FVioOceanFftSim::PackSurfaceTextureRGBA8(std::vector<uint8_t>& out_rgba) const {
    const int N = cfg_.grid_size;
    out_rgba.resize(static_cast<size_t>(N * N * 4));
    for (int i = 0; i < N * N; ++i) {
        const float h01 = std::clamp(height_cm_[static_cast<size_t>(i)] / std::max(50.0f, max_height_cm_) * 0.5f + 0.5f, 0.0f, 1.0f);
        const float fm = std::clamp(foam_[static_cast<size_t>(i)], 0.0f, 1.0f);
        const float r = (0.04f + 0.07f * h01) * (1.0f - fm) + 0.96f * fm;
        const float g = (0.20f + 0.28f * h01) * (1.0f - fm) + 0.97f * fm;
        const float b = (0.36f + 0.26f * h01) * (1.0f - fm) + 0.99f * fm;
        out_rgba[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
        out_rgba[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
        out_rgba[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
        out_rgba[static_cast<size_t>(i * 4 + 3)] = 255u;
    }
}

GpuOceanComputeParams FVioOceanFftSim::MakeGpuParams() const {
    GpuOceanComputeParams p{};
    p.grid_size = static_cast<uint32_t>(cfg_.grid_size);
    p.patch_size_cm = cfg_.patch_size_cm;
    p.wind_speed_mps = cfg_.wind_speed_mps;
    p.time_s = time_s_;
    p.wind_dir[0] = cfg_.wind_dir_x;
    p.wind_dir[1] = cfg_.wind_dir_y;
    p.choppiness = cfg_.choppiness;
    p.foam_threshold = cfg_.foam_threshold;
    return p;
}

// ============================================================================
// FVioVolumetricCloudField — 3D Perlin-Worley Noise & Cloud Shadow Query
// ============================================================================
FVioVolumetricCloudField::FVioVolumetricCloudField(const FVioVolumetricCloudConfig& cfg)
    : field_id_(Uuid7::New()), cfg_(cfg) {}

void FVioVolumetricCloudField::GeneratePerlinWorleyVolume3D(int res, std::vector<float>& out_density) {
    res = std::clamp(res, 8, 64);
    out_density.resize(static_cast<size_t>(res * res * res));
    for (int z = 0; z < res; ++z) {
        const float uz = static_cast<float>(z) / static_cast<float>(res);
        for (int y = 0; y < res; ++y) {
            const float uy = static_cast<float>(y) / static_cast<float>(res);
            for (int x = 0; x < res; ++x) {
                const float ux = static_cast<float>(x) / static_cast<float>(res);
                const float p0 = ValueNoise3DTileable(ux * 4.0f, uy * 4.0f, uz * 4.0f, 4, 101u);
                const float p1 = ValueNoise3DTileable(ux * 8.0f, uy * 8.0f, uz * 8.0f, 8, 211u);
                const float perlin = p0 * 0.65f + p1 * 0.35f;
                const float w0 = WorleyNoise3DTileable(ux * 4.0f, uy * 4.0f, uz * 4.0f, 4, 307u);
                const float w1 = WorleyNoise3DTileable(ux * 8.0f, uy * 8.0f, uz * 8.0f, 8, 409u);
                const float worley = w0 * 0.70f + w1 * 0.30f;
                const float pw = std::clamp(perlin * 0.55f + worley * 0.45f, 0.0f, 1.0f);
                out_density[static_cast<size_t>((z * res + y) * res + x)] = pw;
            }
        }
    }
}

float FVioVolumetricCloudField::EvaluateCloudShadow(const FVector& world_pos_cm, const FVector& sun_dir) const {
    const FVector s = sun_dir.GetSafeNormal();
    const double sz = std::max(0.15, std::fabs(s.Z));
    const double mid_alt = 0.5 * (static_cast<double>(cfg_.base_altitude_cm) + static_cast<double>(cfg_.top_altitude_cm));
    const double t = std::max(0.0, (mid_alt - world_pos_cm.Z) / sz);
    const double px = world_pos_cm.X + s.X * t + static_cast<double>(cfg_.wind_speed_cm_s * cfg_.time_s);
    const double py = world_pos_cm.Y + s.Y * t;
    const float u = static_cast<float>(px * 0.0000032);
    const float v = static_cast<float>(py * 0.0000032);
    const float n0 = ValueNoise3DTileable(u * 4.0f, v * 4.0f, 0.5f, 16, 101u);
    const float w0 = WorleyNoise3DTileable(u * 4.0f, v * 4.0f, 0.5f, 16, 307u);
    const float d = std::clamp((n0 * 0.55f + w0 * 0.45f) - (1.0f - cfg_.coverage), 0.0f, 1.0f);
    return std::clamp(std::exp(-d * 3.8f * cfg_.shadow_strength), 0.18f, 1.0f);
}

GpuCloudUniforms FVioVolumetricCloudField::MakeGpuUniforms(bool enabled) const {
    GpuCloudUniforms u{};
    u.altitude_coverage[0] = cfg_.base_altitude_cm;
    u.altitude_coverage[1] = cfg_.top_altitude_cm;
    u.altitude_coverage[2] = cfg_.coverage;
    u.altitude_coverage[3] = enabled ? 1.0f : 0.0f;
    u.scattering_wind[0] = cfg_.silver_lining_g;
    u.scattering_wind[1] = cfg_.back_scatter_g;
    u.scattering_wind[2] = cfg_.wind_speed_cm_s * cfg_.time_s;
    u.scattering_wind[3] = cfg_.shadow_strength;
    return u;
}

} // namespace ooo
