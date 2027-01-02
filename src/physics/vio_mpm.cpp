#include "ooo/vio_mpm.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_physics.h"
#include "ooo/vio_volumetrics_fluid.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>

namespace ooo {

namespace {

constexpr float kPiF = 3.14159265358979323846f;

struct MpmSplitMixRng {
    uint64_t state;
    explicit MpmSplitMixRng(uint32_t seed)
        : state(static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL) {}
    uint64_t NextU64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float NextFloat01() {
        return static_cast<float>(NextU64() >> 40) * (1.0f / 16777216.0f);
    }
};

inline void EvalQuadraticBSpline(float fx, float w[3]) {
    const float a = 1.5f - fx;
    const float b = fx - 1.0f;
    const float c = fx - 0.5f;
    w[0] = 0.5f * a * a;
    w[1] = 0.75f - b * b;
    w[2] = 0.5f * c * c;
}

inline void ApplyCoulombBounce(FVector3f& v_node, const FVector3f& v_col,
                               const FVector3f& n, float friction, bool sticky) {
    const FVector3f v_rel(v_node.X - v_col.X, v_node.Y - v_col.Y, v_node.Z - v_col.Z);
    const float vn = v_rel.X * n.X + v_rel.Y * n.Y + v_rel.Z * n.Z;
    if (vn >= 0.0f) return;
    if (sticky) {
        v_node = v_col;
        return;
    }
    const FVector3f vt(v_rel.X - vn * n.X, v_rel.Y - vn * n.Y, v_rel.Z - vn * n.Z);
    const float vt_len = std::sqrt(vt.X * vt.X + vt.Y * vt.Y + vt.Z * vt.Z);
    const float mu = std::clamp(friction, 0.0f, 2.0f);
    if (vt_len <= -mu * vn || vt_len <= 1e-7f) {
        v_node = v_col;
    } else {
        const float scale = 1.0f + (mu * vn) / vt_len;
        v_node = FVector3f(v_col.X + vt.X * scale, v_col.Y + vt.Y * scale, v_col.Z + vt.Z * scale);
    }
}

inline bool TestSphereContact(const FVector& node_pos, const FVector& center, double radius, FVector& out_n) {
    const FVector d = node_pos - center;
    const double d2 = d.SizeSquared();
    if (d2 > radius * radius) return false;
    const double dist = std::sqrt(std::max(d2, 1e-12));
    out_n = (dist > 1e-6) ? (d / dist) : FVector::UpVector;
    return true;
}

inline bool TestBoxContact(const FVector& node_pos, const FVector& center, const FQuat& rot,
                           const FVector& he, FVector& out_n) {
    const FVector loc = rot.UnrotateVector(node_pos - center);
    if (std::fabs(loc.X) > he.X || std::fabs(loc.Y) > he.Y || std::fabs(loc.Z) > he.Z) return false;
    const double dx = he.X - std::fabs(loc.X);
    const double dy = he.Y - std::fabs(loc.Y);
    const double dz = he.Z - std::fabs(loc.Z);
    FVector n_loc = FVector::UpVector;
    if (dx <= dy && dx <= dz) n_loc = FVector(loc.X >= 0.0 ? 1.0 : -1.0, 0.0, 0.0);
    else if (dy <= dz) n_loc = FVector(0.0, loc.Y >= 0.0 ? 1.0 : -1.0, 0.0);
    else n_loc = FVector(0.0, 0.0, loc.Z >= 0.0 ? 1.0 : -1.0);
    out_n = rot.RotateVector(n_loc);
    return true;
}

inline bool TestCapsuleContact(const FVector& node_pos, const FVector& center, const FQuat& rot,
                               double radius, double half_height, FVector& out_n) {
    const double r = std::max(1e-3, radius);
    const double seg_h = std::max(0.0, half_height - r);
    const FVector axis = rot.RotateVector(FVector::UpVector);
    const FVector p0 = center - axis * seg_h;
    const FVector p1 = center + axis * seg_h;
    const FVector ab = p1 - p0;
    const double ab2 = ab.SizeSquared();
    const double t = (ab2 > 1e-8) ? std::clamp(FVector::DotProduct(node_pos - p0, ab) / ab2, 0.0, 1.0) : 0.0;
    const FVector closest = p0 + ab * t;
    const FVector d = node_pos - closest;
    const double d2 = d.SizeSquared();
    if (d2 > r * r) return false;
    const double dist = std::sqrt(std::max(d2, 1e-12));
    out_n = (dist > 1e-6) ? (d / dist) : FVector::UpVector;
    return true;
}

// Exact reduced-mass passive two-body inelastic + Coulomb friction impulse between MPM grid node
// (mass m_node) and rigid body (inv_mass, optional InvInertiaWorld): guarantees exact linear & angular
// momentum conservation and strictly passive dKE <= 0 for ALL mass ratios m_node / M_body!
template <typename InvInertiaFn>
inline bool ApplyTwoBodyCoulombImpulse(FVector3f& v_node, double m_node,
                                       FVector& body_lin_vel, FVector* body_ang_vel,
                                       double body_inv_mass, const FVector& r_arm,
                                       const FVector& n, double friction,
                                       InvInertiaFn&& inv_inertia_world) {
    const FVector v_col = body_ang_vel
        ? (body_lin_vel + FVector::CrossProduct(*body_ang_vel, r_arm))
        : body_lin_vel;
    const FVector vn_vec(static_cast<double>(v_node.X), static_cast<double>(v_node.Y), static_cast<double>(v_node.Z));
    const FVector v_rel = vn_vec - v_col;
    const double vn = FVector::DotProduct(v_rel, n);
    if (vn >= 0.0) return false;

    const double inv_m_node = 1.0 / std::max(m_node, 1e-12);
    double w_body_n = body_inv_mass;
    if (body_ang_vel && body_inv_mass > 0.0) {
        const FVector rn = FVector::CrossProduct(r_arm, n);
        w_body_n += FVector::DotProduct(rn, inv_inertia_world(rn));
    }
    const double j_n = -vn / (inv_m_node + w_body_n);
    FVector J = n * j_n;

    const FVector vt = v_rel - n * vn;
    const double vt_len = vt.Size();
    const double mu = std::clamp(friction, 0.0, 2.0);
    if (vt_len > 1e-7 && mu > 0.0) {
        const FVector t_dir = vt / vt_len;
        double w_body_t = body_inv_mass;
        if (body_ang_vel && body_inv_mass > 0.0) {
            const FVector rt = FVector::CrossProduct(r_arm, t_dir);
            w_body_t += FVector::DotProduct(rt, inv_inertia_world(rt));
        }
        const double j_t = std::min(vt_len / (inv_m_node + w_body_t), mu * j_n);
        J -= t_dir * j_t;
    }

    v_node.X += static_cast<float>(J.X * inv_m_node);
    v_node.Y += static_cast<float>(J.Y * inv_m_node);
    v_node.Z += static_cast<float>(J.Z * inv_m_node);

    if (body_inv_mass > 0.0) {
        body_lin_vel -= J * body_inv_mass;
        if (body_ang_vel) {
            *body_ang_vel -= inv_inertia_world(FVector::CrossProduct(r_arm, J));
        }
    }
    return true;
}

} // namespace

// ============================================================================
// Exact Orientation-Preserving 3x3 SVD (Cyclic Jacobi in Double Precision)
// ============================================================================
void MpmComputeSvd3x3(const FMpmMat3& F, FMpmMat3& out_U, float out_sigma[3], FMpmMat3& out_V) {
    double Fd[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            Fd[i][j] = static_cast<double>(F.m[i][j]);

    // Symmetric S = F^T * F
    double S[3][3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            S[i][j] = Fd[0][i] * Fd[0][j] + Fd[1][i] * Fd[1][j] + Fd[2][i] * Fd[2][j];
        }
    }

    double V[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    const double trace_S = S[0][0] + S[1][1] + S[2][2];
    if (trace_S <= 1e-300 || !std::isfinite(trace_S)) {
        out_U = FMpmMat3::Identity();
        out_V = FMpmMat3::Identity();
        out_sigma[0] = out_sigma[1] = out_sigma[2] = 0.0f;
        return;
    }

    // 8 sweeps of exact scale-invariant Jacobi rotations -> converges to < 1e-14 relative error across all scales!
    const double off_tol = 1e-15 * trace_S;
    const double spq_tol = 1e-18 * trace_S;
    constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 8; ++sweep) {
        double off = std::fabs(S[0][1]) + std::fabs(S[0][2]) + std::fabs(S[1][2]);
        if (off <= off_tol) break;
        for (int k = 0; k < 3; ++k) {
            const int p = kPairs[k][0];
            const int q = kPairs[k][1];
            const double spq = S[p][q];
            if (std::fabs(spq) <= spq_tol) continue;
            const double tau = (S[q][q] - S[p][p]) / (2.0 * spq);
            const double t = (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;

            // Rotate S = G^T S G
            const double spp = S[p][p];
            const double sqq = S[q][q];
            S[p][p] = c * c * spp - 2.0 * s * c * spq + s * s * sqq;
            S[q][q] = s * s * spp + 2.0 * s * c * spq + c * c * sqq;
            S[p][q] = 0.0;
            S[q][p] = 0.0;
            const int r = 3 - p - q;
            const double srp = S[r][p];
            const double srq = S[r][q];
            S[r][p] = S[p][r] = c * srp - s * srq;
            S[r][q] = S[q][r] = s * srp + c * srq;

            // Accumulate V = V * G
            for (int row = 0; row < 3; ++row) {
                const double vp = V[row][p];
                const double vq = V[row][q];
                V[row][p] = c * vp - s * vq;
                V[row][q] = s * vp + c * vq;
            }
        }
    }

    // Sort eigenvalues descending (0 >= 1 >= 2)
    double ev[3] = {S[0][0], S[1][1], S[2][2]};
    int ord[3] = {0, 1, 2};
    if (ev[ord[0]] < ev[ord[1]]) std::swap(ord[0], ord[1]);
    if (ev[ord[1]] < ev[ord[2]]) std::swap(ord[1], ord[2]);
    if (ev[ord[0]] < ev[ord[1]]) std::swap(ord[0], ord[1]);

    double Vs[3][3];
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            Vs[row][col] = V[row][ord[col]];
        }
    }

    // Enforce det(V) = +1
    const double detV =
        Vs[0][0] * (Vs[1][1] * Vs[2][2] - Vs[1][2] * Vs[2][1]) -
        Vs[0][1] * (Vs[1][0] * Vs[2][2] - Vs[1][2] * Vs[2][0]) +
        Vs[0][2] * (Vs[1][0] * Vs[2][1] - Vs[1][1] * Vs[2][0]);
    if (detV < 0.0) {
        Vs[0][2] = -Vs[0][2];
        Vs[1][2] = -Vs[1][2];
        Vs[2][2] = -Vs[2][2];
    }

    // Compute B = F * V (columns of B are orthogonal with norms sigma_0, sigma_1, sigma_2)
    double B[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            B[i][j] = Fd[i][0] * Vs[0][j] + Fd[i][1] * Vs[1][j] + Fd[i][2] * Vs[2][j];
        }
    }

    auto colNorm = [&](const double M[3][3], int col) -> double {
        return std::sqrt(M[0][col] * M[0][col] + M[1][col] * M[1][col] + M[2][col] * M[2][col]);
    };

    const double col_tol = 1e-12 * std::sqrt(trace_S);
    double U[3][3];
    // Column 0 of U
    const double n0 = colNorm(B, 0);
    if (n0 > col_tol) {
        U[0][0] = B[0][0] / n0;
        U[1][0] = B[1][0] / n0;
        U[2][0] = B[2][0] / n0;
    } else {
        U[0][0] = 1.0; U[1][0] = 0.0; U[2][0] = 0.0;
    }

    // Column 1 of U orthogonalized against Column 0
    const double d01 = U[0][0] * B[0][1] + U[1][0] * B[1][1] + U[2][0] * B[2][1];
    double b1p[3] = {B[0][1] - d01 * U[0][0], B[1][1] - d01 * U[1][0], B[2][1] - d01 * U[2][0]};
    const double n1 = std::sqrt(b1p[0] * b1p[0] + b1p[1] * b1p[1] + b1p[2] * b1p[2]);
    if (n1 > col_tol) {
        U[0][1] = b1p[0] / n1;
        U[1][1] = b1p[1] / n1;
        U[2][1] = b1p[2] / n1;
    } else {
        // Pick canonical axis least aligned with U[:,0]
        double ax[3] = {0.0, 1.0, 0.0};
        if (std::fabs(U[1][0]) > 0.8) { ax[0] = 1.0; ax[1] = 0.0; ax[2] = 0.0; }
        const double d = ax[0] * U[0][0] + ax[1] * U[1][0] + ax[2] * U[2][0];
        double t[3] = {ax[0] - d * U[0][0], ax[1] - d * U[1][0], ax[2] - d * U[2][0]};
        const double tn = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
        U[0][1] = t[0] / tn;
        U[1][1] = t[1] / tn;
        U[2][1] = t[2] / tn;
    }

    // Column 2 = cross(U[:,0], U[:,1]) -> strictly guarantees det(U) = +1 (SO(3))
    U[0][2] = U[1][0] * U[2][1] - U[2][0] * U[1][1];
    U[1][2] = U[2][0] * U[0][1] - U[0][0] * U[2][1];
    U[2][2] = U[0][0] * U[1][1] - U[1][0] * U[0][1];

    // Exact signed singular values sigma_k = dot(U[:,k], B[:,k])
    for (int k = 0; k < 3; ++k) {
        const double s = U[0][k] * B[0][k] + U[1][k] * B[1][k] + U[2][k] * B[2][k];
        out_sigma[k] = static_cast<float>(s);
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out_U.m[i][j] = static_cast<float>(U[i][j]);
            out_V.m[i][j] = static_cast<float>(Vs[i][j]);
        }
    }
}

// ============================================================================
// Material Presets
// ============================================================================
FVioMpmMaterialParams FVioMpmMaterialParams::MakeLiquid(float bulk_pa, float visc_pa_s) {
    FVioMpmMaterialParams m;
    m.type = EVioMpmMaterial::Liquid;
    m.density_kg_m3 = 1000.0f;
    m.bulk_modulus_pa = bulk_pa;
    m.viscosity_pa_s = visc_pa_s;
    m.youngs_modulus_pa = bulk_pa;
    m.poissons_ratio = 0.30f;
    m.base_color[0] = 55; m.base_color[1] = 155; m.base_color[2] = 245; m.base_color[3] = 235;
    return m;
}

FVioMpmMaterialParams FVioMpmMaterialParams::MakeSnow(float youngs_pa, float theta_c,
                                                      float theta_s, float hardening) {
    FVioMpmMaterialParams m;
    m.type = EVioMpmMaterial::Snow;
    m.density_kg_m3 = 400.0f;
    m.youngs_modulus_pa = youngs_pa;
    m.poissons_ratio = 0.20f;
    m.snow_critical_compression = theta_c;
    m.snow_critical_stretch = theta_s;
    m.snow_hardening = hardening;
    m.base_color[0] = 235; m.base_color[1] = 244; m.base_color[2] = 255; m.base_color[3] = 255;
    return m;
}

FVioMpmMaterialParams FVioMpmMaterialParams::MakeSand(float friction_angle_deg, float youngs_pa,
                                                      float cohesion) {
    FVioMpmMaterialParams m;
    m.type = EVioMpmMaterial::Sand;
    m.density_kg_m3 = 1600.0f;
    m.youngs_modulus_pa = youngs_pa;
    m.poissons_ratio = 0.30f;
    m.sand_friction_angle_deg = friction_angle_deg;
    m.sand_cohesion = cohesion;
    m.base_color[0] = 218; m.base_color[1] = 182; m.base_color[2] = 122; m.base_color[3] = 255;
    return m;
}

FVioMpmMaterialParams FVioMpmMaterialParams::MakeElastic(float youngs_pa, float poisson,
                                                         float tear_strain) {
    FVioMpmMaterialParams m;
    m.type = EVioMpmMaterial::Elastic;
    m.density_kg_m3 = 1050.0f;
    m.youngs_modulus_pa = youngs_pa;
    m.poissons_ratio = std::clamp(poisson, 0.05f, 0.46f);
    m.tear_strain_threshold = std::max(0.0f, tear_strain);
    m.base_color[0] = 225; m.base_color[1] = 95; m.base_color[2] = 110; m.base_color[3] = 255;
    return m;
}

// ============================================================================
// FVioMpmSolver
// ============================================================================
FVioMpmSolver::FVioMpmSolver(const FVioMpmSolverConfig& cfg)
    : solver_id_(Uuid7::New()), cfg_(cfg) {
    cfg_.nx = std::clamp(cfg_.nx, 8, 128);
    cfg_.ny = std::clamp(cfg_.ny, 8, 128);
    cfg_.nz = std::clamp(cfg_.nz, 8, 128);
    cfg_.world_units_per_meter = std::max(0.01f, cfg_.world_units_per_meter);
    materials_.push_back(FVioMpmMaterialParams::MakeElastic());
    Reset();
}

void FVioMpmSolver::SyncGridMetrics() {
    const FVector ext = cfg_.world_max - cfg_.world_min;
    dx_x_ = static_cast<float>(std::max(1e-3, std::fabs(ext.X) / static_cast<double>(cfg_.nx)));
    dx_y_ = static_cast<float>(std::max(1e-3, std::fabs(ext.Y) / static_cast<double>(cfg_.ny)));
    dx_z_ = static_cast<float>(std::max(1e-3, std::fabs(ext.Z) / static_cast<double>(cfg_.nz)));
    inv_dx_x_ = 1.0f / dx_x_;
    inv_dx_y_ = 1.0f / dx_y_;
    inv_dx_z_ = 1.0f / dx_z_;
    d_inv_x_ = 4.0f * inv_dx_x_ * inv_dx_x_;
    d_inv_y_ = 4.0f * inv_dx_y_ * inv_dx_y_;
    d_inv_z_ = 4.0f * inv_dx_z_ * inv_dx_z_;
    dx_ = std::cbrt(dx_x_ * dx_y_ * dx_z_);
    dx_min_ = std::min({dx_x_, dx_y_, dx_z_});
    built_world_min_ = cfg_.world_min;
    built_world_max_ = cfg_.world_max;
}

void FVioMpmSolver::Reset() {
    SyncGridMetrics();

    const size_t total = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz);
    grid_mass_.assign(total, 0.0f);
    grid_mom_x_.assign(total, 0.0f);
    grid_mom_y_.assign(total, 0.0f);
    grid_mom_z_.assign(total, 0.0f);
    active_nodes_.clear();
    active_nodes_.reserve(total);
    particles_.clear();
    stats_ = {};
}

void FVioMpmSolver::ClearParticles() {
    particles_.clear();
    stats_.particle_count = 0;
    stats_.total_mass = 0.0;
    stats_.total_momentum = FVector::ZeroVector;
    stats_.kinetic_energy = 0.0;
}

uint16_t FVioMpmSolver::AddMaterial(const FVioMpmMaterialParams& mat) {
    const uint16_t idx = static_cast<uint16_t>(materials_.size());
    materials_.push_back(mat);
    return idx;
}

const FVioMpmMaterialParams& FVioMpmSolver::GetMaterial(uint16_t idx) const {
    if (idx < materials_.size()) return materials_[idx];
    return materials_[0];
}

void FVioMpmSolver::AddParticle(const FVioMpmParticle& p) {
    particles_.push_back(p);
}

size_t FVioMpmSolver::SpawnBox(const FVector& box_min, const FVector& box_max,
                               uint16_t material_index, int particles_per_cell_axis,
                               const FVector& initial_vel, uint32_t seed) {
    if (cfg_.world_min != built_world_min_ || cfg_.world_max != built_world_max_) SyncGridMetrics();
    const FVioMpmMaterialParams& mat = GetMaterial(material_index);
    const int ppc = std::clamp(particles_per_cell_axis, 1, 4);
    const double step_x = static_cast<double>(dx_x_) / static_cast<double>(ppc);
    const double step_y = static_cast<double>(dx_y_) / static_cast<double>(ppc);
    const double step_z = static_cast<double>(dx_z_) / static_cast<double>(ppc);
    const double part_vol = step_x * step_y * step_z;
    const double s = static_cast<double>(cfg_.world_units_per_meter);
    const double rho_sim = static_cast<double>(mat.density_kg_m3) / (s * s * s);
    const float part_mass = static_cast<float>(std::max(1e-9, rho_sim * part_vol));

    const FVector lo(std::min(box_min.X, box_max.X), std::min(box_min.Y, box_max.Y), std::min(box_min.Z, box_max.Z));
    const FVector hi(std::max(box_min.X, box_max.X), std::max(box_min.Y, box_max.Y), std::max(box_min.Z, box_max.Z));
    const int nx_p = std::max(1, static_cast<int>(std::floor((hi.X - lo.X) / step_x)));
    const int ny_p = std::max(1, static_cast<int>(std::floor((hi.Y - lo.Y) / step_y)));
    const int nz_p = std::max(1, static_cast<int>(std::floor((hi.Z - lo.Z) / step_z)));

    MpmSplitMixRng rng(seed);
    const size_t before = particles_.size();
    particles_.reserve(before + static_cast<size_t>(nx_p) * static_cast<size_t>(ny_p) * static_cast<size_t>(nz_p));

    for (int iz = 0; iz < nz_p; ++iz) {
        for (int iy = 0; iy < ny_p; ++iy) {
            for (int ix = 0; ix < nx_p; ++ix) {
                const float jx = (rng.NextFloat01() - 0.5f) * 0.25f;
                const float jy = (rng.NextFloat01() - 0.5f) * 0.25f;
                const float jz = (rng.NextFloat01() - 0.5f) * 0.25f;
                FVioMpmParticle p;
                p.pos = FVector3f(
                    static_cast<float>(lo.X + (static_cast<double>(ix) + 0.5 + static_cast<double>(jx)) * step_x),
                    static_cast<float>(lo.Y + (static_cast<double>(iy) + 0.5 + static_cast<double>(jy)) * step_y),
                    static_cast<float>(lo.Z + (static_cast<double>(iz) + 0.5 + static_cast<double>(jz)) * step_z));
                p.vel = FVector3f(static_cast<float>(initial_vel.X),
                                  static_cast<float>(initial_vel.Y),
                                  static_cast<float>(initial_vel.Z));
                p.mass = part_mass;
                p.rest_volume = static_cast<float>(part_vol);
                p.material_index = (material_index < materials_.size()) ? material_index : 0u;
                particles_.push_back(p);
            }
        }
    }
    return particles_.size() - before;
}

size_t FVioMpmSolver::SpawnSphere(const FVector& center, double radius,
                                  uint16_t material_index, int particles_per_cell_axis,
                                  const FVector& initial_vel, uint32_t seed) {
    if (cfg_.world_min != built_world_min_ || cfg_.world_max != built_world_max_) SyncGridMetrics();
    const FVioMpmMaterialParams& mat = GetMaterial(material_index);
    const int ppc = std::clamp(particles_per_cell_axis, 1, 4);
    const double step_x = static_cast<double>(dx_x_) / static_cast<double>(ppc);
    const double step_y = static_cast<double>(dx_y_) / static_cast<double>(ppc);
    const double step_z = static_cast<double>(dx_z_) / static_cast<double>(ppc);
    const double part_vol = step_x * step_y * step_z;
    const double s = static_cast<double>(cfg_.world_units_per_meter);
    const double rho_sim = static_cast<double>(mat.density_kg_m3) / (s * s * s);
    const float part_mass = static_cast<float>(std::max(1e-9, rho_sim * part_vol));

    const double r = std::max(std::min({step_x, step_y, step_z}), radius);
    const double r2 = r * r;
    const int nx_side = std::max(1, static_cast<int>(std::ceil((2.0 * r) / step_x)));
    const int ny_side = std::max(1, static_cast<int>(std::ceil((2.0 * r) / step_y)));
    const int nz_side = std::max(1, static_cast<int>(std::ceil((2.0 * r) / step_z)));
    const FVector lo = center - FVector(r, r, r);

    MpmSplitMixRng rng(seed);
    const size_t before = particles_.size();
    for (int iz = 0; iz < nz_side; ++iz) {
        for (int iy = 0; iy < ny_side; ++iy) {
            for (int ix = 0; ix < nx_side; ++ix) {
                const float jx = (rng.NextFloat01() - 0.5f) * 0.25f;
                const float jy = (rng.NextFloat01() - 0.5f) * 0.25f;
                const float jz = (rng.NextFloat01() - 0.5f) * 0.25f;
                const double px = lo.X + (static_cast<double>(ix) + 0.5 + static_cast<double>(jx)) * step_x;
                const double py = lo.Y + (static_cast<double>(iy) + 0.5 + static_cast<double>(jy)) * step_y;
                const double pz = lo.Z + (static_cast<double>(iz) + 0.5 + static_cast<double>(jz)) * step_z;
                const double dx = px - center.X;
                const double dy = py - center.Y;
                const double dz = pz - center.Z;
                if (dx * dx + dy * dy + dz * dz > r2) continue;

                FVioMpmParticle p;
                p.pos = FVector3f(static_cast<float>(px), static_cast<float>(py), static_cast<float>(pz));
                p.vel = FVector3f(static_cast<float>(initial_vel.X),
                                  static_cast<float>(initial_vel.Y),
                                  static_cast<float>(initial_vel.Z));
                p.mass = part_mass;
                p.rest_volume = static_cast<float>(part_vol);
                p.material_index = (material_index < materials_.size()) ? material_index : 0u;
                particles_.push_back(p);
            }
        }
    }
    return particles_.size() - before;
}

Uuid7 FVioMpmSolver::AddSphereCollider(const FVector& center, double radius,
                                       const FVector& vel, float friction) {
    FVioMpmCollider c;
    c.type = EVioMpmColliderType::Sphere;
    c.center = center;
    c.radius = std::max(1e-3, radius);
    c.velocity = vel;
    c.friction = friction;
    const Uuid7 id = c.collider_id;
    colliders_.push_back(c);
    return id;
}

Uuid7 FVioMpmSolver::AddBoxCollider(const FVector& center, const FVector& half_extents,
                                    const FQuat& rot, const FVector& vel, float friction) {
    FVioMpmCollider c;
    c.type = EVioMpmColliderType::Box;
    c.center = center;
    c.half_extents_or_normal = half_extents;
    c.rotation = rot.GetNormalized();
    c.velocity = vel;
    c.friction = friction;
    const Uuid7 id = c.collider_id;
    colliders_.push_back(c);
    return id;
}

Uuid7 FVioMpmSolver::AddPlaneCollider(const FVector& point, const FVector& normal, float friction) {
    FVioMpmCollider c;
    c.type = EVioMpmColliderType::Plane;
    c.center = point;
    c.half_extents_or_normal = normal.GetSafeNormal(1e-6, FVector::UpVector);
    c.friction = friction;
    const Uuid7 id = c.collider_id;
    colliders_.push_back(c);
    return id;
}

void FVioMpmSolver::ApplyRadialBlast(const FVector& origin_cm, double radius_cm,
                                     double impulse_strength, bool linear_falloff) {
    if (radius_cm <= 1e-6 || std::fabs(impulse_strength) <= 1e-12 || particles_.empty()) return;
    const double r2 = radius_cm * radius_cm;
    for (auto& p : particles_) {
        const double dx = static_cast<double>(p.pos.X) - origin_cm.X;
        const double dy = static_cast<double>(p.pos.Y) - origin_cm.Y;
        const double dz = static_cast<double>(p.pos.Z) - origin_cm.Z;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= r2) continue;
        const double d = std::sqrt(std::max(d2, 0.0));
        const double falloff = linear_falloff ? std::clamp(1.0 - d / radius_cm, 0.0, 1.0) : 1.0;
        const double inv_d = (d > 1e-5) ? (1.0 / d) : 0.0;
        const double dir_x = (d > 1e-5) ? (dx * inv_d) : 0.0;
        const double dir_y = (d > 1e-5) ? (dy * inv_d) : 0.0;
        const double dir_z = (d > 1e-5) ? (dz * inv_d) : 1.0;
        const float dv = static_cast<float>(impulse_strength * falloff);
        p.vel.X += static_cast<float>(dir_x) * dv;
        p.vel.Y += static_cast<float>(dir_y) * dv;
        p.vel.Z += static_cast<float>(dir_z) * dv;
    }
}

void FVioMpmSolver::ComputeMaterialStress(const FVioMpmParticle& p, const FVioMpmMaterialParams& mat,
                                          FMpmMat3& out_tau) const {
    const float inv_s = 1.0f / cfg_.world_units_per_meter; // Pa -> kg / (sim_len * s^2)

    switch (mat.type) {
        case EVioMpmMaterial::Liquid: {
            // Weakly compressible Tait EOS (gamma = 3) + isotropic volume ratio J + dynamic viscosity
            const float J = std::clamp(p.J, 0.55f, 1.50f);
            const float bulk_sim = mat.bulk_modulus_pa * inv_s;
            const float p_eos = std::max(0.0f, (bulk_sim / 3.0f) * (1.0f / (J * J * J) - 1.0f));
            const float visc_sim = mat.viscosity_pa_s * inv_s;
            out_tau = FMpmMat3::FromDiag(-p_eos * J, -p_eos * J, -p_eos * J);
            if (visc_sim > 1e-8f) {
                const float vj = visc_sim * J;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        out_tau.m[i][j] += vj * (p.C.m[i][j] + p.C.m[j][i]);
                    }
                }
            }
            return;
        }
        case EVioMpmMaterial::Snow: {
            // Stomakhin et al. 2013: Fixed-corotated hyperelasticity + exponential plastic hardening
            const float E_sim = mat.youngs_modulus_pa * inv_s;
            const float nu = std::clamp(mat.poissons_ratio, 0.05f, 0.45f);
            const float mu0 = E_sim / (2.0f * (1.0f + nu));
            const float lam0 = (E_sim * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));
            const float hard = std::exp(std::clamp(mat.snow_hardening * (1.0f - p.Jp), -4.0f, 3.5f));
            const float mu = mu0 * hard;
            const float lam = lam0 * hard;

            FMpmMat3 U, V;
            float sig[3];
            MpmComputeSvd3x3(p.F, U, sig, V);
            const FMpmMat3 R = U * V.Transpose();
            const float Je = sig[0] * sig[1] * sig[2];
            const FMpmMat3 F_minus_R = p.F - R;
            out_tau = (F_minus_R * p.F.Transpose()) * (2.0f * mu);
            const float iso = lam * (Je - 1.0f) * Je;
            out_tau.m[0][0] += iso;
            out_tau.m[1][1] += iso;
            out_tau.m[2][2] += iso;
            return;
        }
        case EVioMpmMaterial::Sand: {
            // Klar et al. 2016: Hencky logarithmic strain stress tau = U * diag(2*mu*eps + lam*tr(eps)) * U^T
            const float E_sim = mat.youngs_modulus_pa * inv_s;
            const float nu = std::clamp(mat.poissons_ratio, 0.05f, 0.45f);
            const float mu = E_sim / (2.0f * (1.0f + nu));
            const float lam = (E_sim * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));

            FMpmMat3 U, V;
            float sig[3];
            MpmComputeSvd3x3(p.F, U, sig, V);
            const float e0 = std::log(std::max(sig[0], 1e-4f));
            const float e1 = std::log(std::max(sig[1], 1e-4f));
            const float e2 = std::log(std::max(sig[2], 1e-4f));
            const float tr = e0 + e1 + e2;
            const float s0 = 2.0f * mu * e0 + lam * tr;
            const float s1 = 2.0f * mu * e1 + lam * tr;
            const float s2 = 2.0f * mu * e2 + lam * tr;
            out_tau = U * FMpmMat3::FromDiag(s0, s1, s2) * U.Transpose();
            return;
        }
        case EVioMpmMaterial::Elastic: {
            // Neo-Hookean hyperelasticity with smooth damage degradation for tearing solids
            const float E_sim = mat.youngs_modulus_pa * inv_s;
            const float nu = std::clamp(mat.poissons_ratio, 0.05f, 0.46f);
            const float stiff = (1.0f - p.damage) * (1.0f - p.damage);
            if (stiff <= 1e-5f) {
                out_tau = FMpmMat3::Zero();
                return;
            }
            const float mu = (E_sim / (2.0f * (1.0f + nu))) * stiff;
            const float lam = ((E_sim * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu))) * stiff;
            const float J = std::max(p.F.Det(), 0.05f);
            const float lnJ = std::log(J);
            const FMpmMat3 FFt = p.F * p.F.Transpose();
            out_tau = (FFt - FMpmMat3::Identity()) * mu;
            const float iso = lam * lnJ;
            out_tau.m[0][0] += iso;
            out_tau.m[1][1] += iso;
            out_tau.m[2][2] += iso;
            return;
        }
    }
}

void FVioMpmSolver::ApplyPlasticity(FVioMpmParticle& p, const FVioMpmMaterialParams& mat) const {
    switch (mat.type) {
        case EVioMpmMaterial::Liquid: {
            p.J = std::clamp(p.J, 0.55f, 1.50f);
            const float j_c = std::cbrt(p.J);
            p.F = FMpmMat3::FromDiag(j_c, j_c, j_c);
            return;
        }
        case EVioMpmMaterial::Snow: {
            // Stomakhin SVD singular-value clamping [1 - theta_c, 1 + theta_s]
            FMpmMat3 U, V;
            float sig[3];
            MpmComputeSvd3x3(p.F, U, sig, V);
            const float s_min = std::max(0.1f, 1.0f - mat.snow_critical_compression);
            const float s_max = 1.0f + mat.snow_critical_stretch;
            const float det_before = std::max(1e-5f, std::fabs(sig[0] * sig[1] * sig[2]));
            float sh[3];
            float clamp_err = 0.0f;
            for (int k = 0; k < 3; ++k) {
                sh[k] = std::clamp(sig[k], s_min, s_max);
                clamp_err += std::fabs(sig[k] - sh[k]);
            }
            const float det_after = sh[0] * sh[1] * sh[2];
            p.Jp = std::clamp(p.Jp * (det_before / std::max(det_after, 1e-6f)), 0.1f, 20.0f);
            p.J = det_after;
            p.plastic_strain += clamp_err;
            p.F = U * FMpmMat3::FromDiag(sh[0], sh[1], sh[2]) * V.Transpose();
            return;
        }
        case EVioMpmMaterial::Sand: {
            // Drucker-Prager return mapping in Hencky log-strain space (Klar et al. 2016)
            FMpmMat3 U, V;
            float sig[3];
            MpmComputeSvd3x3(p.F, U, sig, V);
            const float e0 = std::log(std::max(sig[0], 1e-4f));
            const float e1 = std::log(std::max(sig[1], 1e-4f));
            const float e2 = std::log(std::max(sig[2], 1e-4f));
            const float tr = e0 + e1 + e2;
            const float coh = std::max(0.0f, mat.sand_cohesion);

            float en0 = e0, en1 = e1, en2 = e2;
            if (tr > coh) {
                // Case 1: Tension -> project to yield cone apex (granular separation!)
                const float apex = coh * (1.0f / 3.0f);
                en0 = en1 = en2 = apex;
                p.plastic_strain += (tr - coh);
            } else {
                const float mean = tr * (1.0f / 3.0f);
                const float d0 = e0 - mean;
                const float d1 = e1 - mean;
                const float d2 = e2 - mean;
                const float dev_norm = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);

                const float phi = std::clamp(mat.sand_friction_angle_deg, 1.0f, 80.0f) * (kPiF / 180.0f);
                const float sin_phi = std::sin(phi);
                const float alpha = std::sqrt(2.0f / 3.0f) * (2.0f * sin_phi) / (3.0f - sin_phi);
                const float nu = std::clamp(mat.poissons_ratio, 0.05f, 0.45f);
                // (3*lambda + 2*mu) / (2*mu) = (1 + nu) / (1 - 2*nu)
                const float bulk_shear_ratio = (1.0f + nu) / (1.0f - 2.0f * nu);
                const float dg = dev_norm + bulk_shear_ratio * (tr - coh) * alpha;
                if (dg > 0.0f && dev_norm > 1e-8f) {
                    // Case 3: Yielding -> radial projection onto Drucker-Prager cone surface
                    const float proj = dg / dev_norm;
                    en0 = e0 - proj * d0;
                    en1 = e1 - proj * d1;
                    en2 = e2 - proj * d2;
                    p.plastic_strain += dg;
                }
            }
            const float sn0 = std::exp(en0);
            const float sn1 = std::exp(en1);
            const float sn2 = std::exp(en2);
            p.J = sn0 * sn1 * sn2;
            p.F = U * FMpmMat3::FromDiag(sn0, sn1, sn2) * V.Transpose();
            return;
        }
        case EVioMpmMaterial::Elastic: {
            if (p.torn != 0u) {
                p.F = FMpmMat3::Identity();
                p.J = 1.0f;
                return;
            }
            p.J = p.F.Det();
            if (mat.tear_strain_threshold > 1e-4f) {
                FMpmMat3 U, V;
                float sig[3];
                MpmComputeSvd3x3(p.F, U, sig, V);
                const float max_stretch = std::max({sig[0], sig[1], sig[2]}) - 1.0f;
                if (max_stretch > mat.tear_strain_threshold) {
                    const float excess = max_stretch - mat.tear_strain_threshold;
                    const float dmg_step = excess / std::max(0.10f, mat.tear_strain_threshold * 0.45f);
                    p.damage = std::min(1.0f, p.damage + dmg_step);
                    p.plastic_strain += excess;
                    if (p.damage >= 0.999f) {
                        p.torn = 1u;
                    }
                    // Relax elastic strain proportionally to damage so torn faces separate cleanly
                    float sh[3];
                    for (int k = 0; k < 3; ++k) {
                        sh[k] = std::clamp(sig[k] + p.damage * (1.0f - sig[k]), 0.15f, 6.0f);
                    }
                    p.F = U * FMpmMat3::FromDiag(sh[0], sh[1], sh[2]) * V.Transpose();
                    p.J = sh[0] * sh[1] * sh[2];
                }
            } else if (!std::isfinite(p.J) || p.J < 0.05f || p.J > 20.0f) {
                // Guard untorn Neo-Hookean against violent single-substep inversion/overflow
                FMpmMat3 U, V;
                float sig[3];
                MpmComputeSvd3x3(p.F, U, sig, V);
                float sh[3];
                for (int k = 0; k < 3; ++k) {
                    sh[k] = std::clamp(std::isfinite(sig[k]) ? sig[k] : 1.0f, 0.20f, 5.0f);
                }
                p.F = U * FMpmMat3::FromDiag(sh[0], sh[1], sh[2]) * V.Transpose();
                p.J = sh[0] * sh[1] * sh[2];
            }
            return;
        }
    }
}

void FVioMpmSolver::ApplyColliderToGridNode(const FVector& node_pos, FVector3f& node_vel,
                                            const FVioMpmCollider& col) const {
    const FVector3f v_col(static_cast<float>(col.velocity.X),
                          static_cast<float>(col.velocity.Y),
                          static_cast<float>(col.velocity.Z));
    switch (col.type) {
        case EVioMpmColliderType::Sphere: {
            const FVector d = node_pos - col.center;
            const double d2 = d.SizeSquared();
            if (d2 <= col.radius * col.radius) {
                const double dist = std::sqrt(std::max(d2, 1e-12));
                const FVector n = (dist > 1e-6) ? (d / dist) : FVector::UpVector;
                ApplyCoulombBounce(node_vel, v_col,
                                   FVector3f(static_cast<float>(n.X), static_cast<float>(n.Y), static_cast<float>(n.Z)),
                                   col.friction, col.sticky);
            }
            break;
        }
        case EVioMpmColliderType::Box: {
            const FQuat q_inv = col.rotation.Inverse();
            const FVector loc = q_inv.RotateVector(node_pos - col.center);
            const FVector& he = col.half_extents_or_normal;
            if (std::fabs(loc.X) <= he.X && std::fabs(loc.Y) <= he.Y && std::fabs(loc.Z) <= he.Z) {
                const double dx = he.X - std::fabs(loc.X);
                const double dy = he.Y - std::fabs(loc.Y);
                const double dz = he.Z - std::fabs(loc.Z);
                FVector n_loc = FVector::UpVector;
                if (dx <= dy && dx <= dz) n_loc = FVector(loc.X >= 0.0 ? 1.0 : -1.0, 0.0, 0.0);
                else if (dy <= dz) n_loc = FVector(0.0, loc.Y >= 0.0 ? 1.0 : -1.0, 0.0);
                else n_loc = FVector(0.0, 0.0, loc.Z >= 0.0 ? 1.0 : -1.0);
                const FVector n_w = col.rotation.RotateVector(n_loc);
                ApplyCoulombBounce(node_vel, v_col,
                                   FVector3f(static_cast<float>(n_w.X), static_cast<float>(n_w.Y), static_cast<float>(n_w.Z)),
                                   col.friction, col.sticky);
            }
            break;
        }
        case EVioMpmColliderType::Plane: {
            const FVector& n = col.half_extents_or_normal;
            const double dist = FVector::DotProduct(node_pos - col.center, n);
            if (dist <= 0.0) {
                ApplyCoulombBounce(node_vel, v_col,
                                   FVector3f(static_cast<float>(n.X), static_cast<float>(n.Y), static_cast<float>(n.Z)),
                                   col.friction, col.sticky);
            }
            break;
        }
    }
}

void FVioMpmSolver::StepSubstep(float dt,
                                VioPhysicsWorld* physics_world,
                                VioArticulatedWorld* articulated_world,
                                FVioFluidSim3D* fluid_sim) {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const float wmin_x = static_cast<float>(cfg_.world_min.X);
    const float wmin_y = static_cast<float>(cfg_.world_min.Y);
    const float wmin_z = static_cast<float>(cfg_.world_min.Z);

    active_nodes_.clear();

    // ------------------------------------------------------------------------
    // 1. P2G (Particle-to-Grid): Quadratic B-spline weights + APIC affine C + MLS-MPM Stress
    // ------------------------------------------------------------------------
    const float max_gx = static_cast<float>(nx) - 1.5001f;
    const float max_gy = static_cast<float>(ny) - 1.5001f;
    const float max_gz = static_cast<float>(nz) - 1.5001f;

    for (const auto& p : particles_) {
        const float gx = std::clamp((p.pos.X - wmin_x) * inv_dx_x_, 0.5f, max_gx);
        const float gy = std::clamp((p.pos.Y - wmin_y) * inv_dx_y_, 0.5f, max_gy);
        const float gz = std::clamp((p.pos.Z - wmin_z) * inv_dx_z_, 0.5f, max_gz);
        const int bx = std::clamp(static_cast<int>(std::floor(gx - 0.5f)), 0, nx - 3);
        const int by = std::clamp(static_cast<int>(std::floor(gy - 0.5f)), 0, ny - 3);
        const int bz = std::clamp(static_cast<int>(std::floor(gz - 0.5f)), 0, nz - 3);

        const float fx = gx - static_cast<float>(bx);
        const float fy = gy - static_cast<float>(by);
        const float fz = gz - static_cast<float>(bz);
        float wx[3], wy[3], wz[3];
        EvalQuadraticBSpline(fx, wx);
        EvalQuadraticBSpline(fy, wy);
        EvalQuadraticBSpline(fz, wz);

        const FVioMpmMaterialParams& mat = GetMaterial(p.material_index);
        FMpmMat3 tau;
        ComputeMaterialStress(p, mat, tau);

        // Hu et al. 2018 combined affine matrix with exact rectilinear D_p^{-1} = diag(4/dx_x^2, 4/dx_y^2, 4/dx_z^2):
        // A_p = m_p * C_p - dt * V_p^0 * tau_p * D_p^{-1}
        const float sx = -dt * p.rest_volume * d_inv_x_;
        const float sy_s = -dt * p.rest_volume * d_inv_y_;
        const float sz_s = -dt * p.rest_volume * d_inv_z_;
        FMpmMat3 affine;
        for (int r = 0; r < 3; ++r) {
            affine.m[r][0] = p.mass * p.C.m[r][0] + sx * tau.m[r][0];
            affine.m[r][1] = p.mass * p.C.m[r][1] + sy_s * tau.m[r][1];
            affine.m[r][2] = p.mass * p.C.m[r][2] + sz_s * tau.m[r][2];
        }

        const float pm_vx = p.mass * p.vel.X;
        const float pm_vy = p.mass * p.vel.Y;
        const float pm_vz = p.mass * p.vel.Z;

        for (int oz = 0; oz < 3; ++oz) {
            const float dpos_z = (static_cast<float>(oz) - fz) * dx_z_;
            const size_t z_off = static_cast<size_t>(bz + oz) * sz;
            for (int oy = 0; oy < 3; ++oy) {
                const float dpos_y = (static_cast<float>(oy) - fy) * dx_y_;
                const float wyz = wy[oy] * wz[oz];
                const size_t row = z_off + static_cast<size_t>(by + oy) * sy + static_cast<size_t>(bx);
                for (int ox = 0; ox < 3; ++ox) {
                    const float w = wx[ox] * wyz;
                    const float wm = w * p.mass;
                    if (wm <= 0.0f) continue;

                    const size_t idx = row + static_cast<size_t>(ox);
                    if (grid_mass_[idx] == 0.0f) {
                        active_nodes_.push_back(static_cast<uint32_t>(idx));
                    }
                    const float dpos_x = (static_cast<float>(ox) - fx) * dx_x_;
                    const float ax = affine.m[0][0] * dpos_x + affine.m[0][1] * dpos_y + affine.m[0][2] * dpos_z;
                    const float ay = affine.m[1][0] * dpos_x + affine.m[1][1] * dpos_y + affine.m[1][2] * dpos_z;
                    const float az = affine.m[2][0] * dpos_x + affine.m[2][1] * dpos_y + affine.m[2][2] * dpos_z;

                    grid_mass_[idx] += wm;
                    grid_mom_x_[idx] += w * (pm_vx + ax);
                    grid_mom_y_[idx] += w * (pm_vy + ay);
                    grid_mom_z_[idx] += w * (pm_vz + az);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Grid Force / Fluid Coupling / Rigid Collider / Domain Boundary Update
    // ------------------------------------------------------------------------
    const float gx_dt = static_cast<float>(cfg_.gravity.X) * dt;
    const float gy_dt = static_cast<float>(cfg_.gravity.Y) * dt;
    const float gz_dt = static_cast<float>(cfg_.gravity.Z) * dt;
    const float bnd_fric = std::clamp(cfg_.boundary_friction, 0.0f, 2.0f);
    const float cell_vol = dx_x_ * dx_y_ * dx_z_;
    const double s_unit = static_cast<double>(cfg_.world_units_per_meter);
    const double fluid_cell_mass = fluid_sim
        ? std::max(1e-9, (static_cast<double>(fluid_sim->Config().fluid_density_kg_m3) / (s_unit * s_unit * s_unit)) *
                             static_cast<double>(cell_vol))
        : 1.0;
    const int pad = 2;

    for (uint32_t u_idx : active_nodes_) {
        const size_t idx = static_cast<size_t>(u_idx);
        const float m = grid_mass_[idx];
        if (m <= 1e-12f) continue;
        const float inv_m = 1.0f / m;
        FVector3f v(grid_mom_x_[idx] * inv_m + gx_dt,
                    grid_mom_y_[idx] * inv_m + gy_dt,
                    grid_mom_z_[idx] * inv_m + gz_dt);

        const int iz = static_cast<int>(idx / sz);
        const int rem = static_cast<int>(idx - static_cast<size_t>(iz) * sz);
        const int iy = rem / nx;
        const int ix = rem - iy * nx;
        const FVector node_pos(static_cast<double>(wmin_x) + static_cast<double>(ix) * static_cast<double>(dx_x_),
                               static_cast<double>(wmin_y) + static_cast<double>(iy) * static_cast<double>(dx_y_),
                               static_cast<double>(wmin_z) + static_cast<double>(iz) * static_cast<double>(dx_z_));

        // Optional Fluid-to-MPM & MPM-to-Fluid Coupling (mass-consistent Newton 3rd-law drag feedback)
        if (fluid_sim) {
            const FVector vf = fluid_sim->SampleVelocityWorldCmS(node_pos);
            const FVector grad_p = fluid_sim->SamplePressureGradientWorld(node_pos);
            const float drag_a = std::clamp(cfg_.fluid_drag_coeff * dt, 0.0f, 0.75f);
            const FVector3f v_before_drag = v;
            v.X += (static_cast<float>(vf.X) - v.X) * drag_a;
            v.Y += (static_cast<float>(vf.Y) - v.Y) * drag_a;
            v.Z += (static_cast<float>(vf.Z) - v.Z) * drag_a;

            // Two-way drag momentum feedback into fluid scaled by physical mass ratio m_node / (m_node + m_fluid)
            const double mass_ratio = std::clamp(static_cast<double>(m) / (static_cast<double>(m) + fluid_cell_mass), 0.0, 0.5);
            const FVector dv_back(static_cast<double>(v_before_drag.X - v.X) * mass_ratio,
                                  static_cast<double>(v_before_drag.Y - v.Y) * mass_ratio,
                                  static_cast<double>(v_before_drag.Z - v.Z) * mass_ratio);
            if (dv_back.SizeSquared() > 1.0) {
                fluid_sim->InjectWorldVelocityImpulse(node_pos, static_cast<double>(dx_) * 1.1, dv_back, 0.25f);
            }

            // Pressure-gradient shockwave acceleration: a = -gradP * V_cell / m_node
            const float p_scale = -cfg_.fluid_pressure_coupling * cell_vol * inv_m * dt;
            v.X += static_cast<float>(grad_p.X) * p_scale;
            v.Y += static_cast<float>(grad_p.Y) * p_scale;
            v.Z += static_cast<float>(grad_p.Z) * p_scale;
        }

        // Analytic colliders
        for (const auto& col : colliders_) {
            ApplyColliderToGridNode(node_pos, v, col);
        }

        // Exact reduced-mass passive two-way coupling with VioPhysicsWorld rigid bodies
        // (Zero Uuid7::New() calls, zero hash lookups, AABB culled, exact linear momentum conservation & dKE <= 0!)
        if (physics_world) {
            auto zeroInertia = [](const FVector&) { return FVector::ZeroVector; };
            for (auto& kv : physics_world->Bodies()) {
                auto& b = kv.second;
                const double bound_r = (b.shape.kind == CollisionShapeKind::Sphere)
                    ? b.shape.extent.X
                    : ((b.shape.kind == CollisionShapeKind::Capsule)
                           ? std::max(b.shape.extent.X, b.shape.extent.Z)
                           : b.shape.extent.Size());
                if (std::fabs(node_pos.X - b.position.X) > bound_r ||
                    std::fabs(node_pos.Y - b.position.Y) > bound_r ||
                    std::fabs(node_pos.Z - b.position.Z) > bound_r) {
                    continue;
                }
                FVector n = FVector::UpVector;
                bool hit = false;
                if (b.shape.kind == CollisionShapeKind::Sphere) {
                    hit = TestSphereContact(node_pos, b.position, b.shape.extent.X, n);
                } else if (b.shape.kind == CollisionShapeKind::Capsule) {
                    hit = TestCapsuleContact(node_pos, b.position, b.rotation, b.shape.extent.X, b.shape.extent.Z, n);
                } else {
                    hit = TestBoxContact(node_pos, b.position, b.rotation, b.shape.extent, n);
                }
                if (!hit) continue;
                const double body_inv_m = (b.type == VioBodyType::Dynamic && b.inv_mass > 0.0) ? b.inv_mass : 0.0;
                ApplyTwoBodyCoulombImpulse(v, static_cast<double>(m),
                                           b.linear_velocity, nullptr, body_inv_m,
                                           FVector::ZeroVector, n, b.friction, zeroInertia);
            }
        }

        // Exact reduced-mass passive two-way coupling with VioArticulatedWorld rigid bodies
        // (Includes rotational inertia tensor I^{-1}, exact linear & angular momentum conservation & dKE <= 0!)
        if (articulated_world) {
            for (auto& kv : articulated_world->Bodies()) {
                auto& b = kv.second;
                const double bound_r = std::max(1.0, b.shape.BoundingRadius());
                if (std::fabs(node_pos.X - b.position.X) > bound_r ||
                    std::fabs(node_pos.Y - b.position.Y) > bound_r ||
                    std::fabs(node_pos.Z - b.position.Z) > bound_r) {
                    continue;
                }
                FVector n = FVector::UpVector;
                bool hit = false;
                if (b.shape.type == EVioColliderType::Box) {
                    hit = TestBoxContact(node_pos, b.position, b.rotation, b.shape.half_extents, n);
                } else if (b.shape.type == EVioColliderType::Capsule) {
                    hit = TestCapsuleContact(node_pos, b.position, b.rotation, b.shape.radius, b.shape.half_height, n);
                } else {
                    hit = TestSphereContact(node_pos, b.position, bound_r, n);
                }
                if (!hit) continue;
                const double body_inv_m = (b.type == VioBodyType::Dynamic && b.inv_mass > 0.0) ? b.inv_mass : 0.0;
                const FVector r_arm = node_pos - b.position;
                const bool applied = ApplyTwoBodyCoulombImpulse(
                    v, static_cast<double>(m),
                    b.linear_velocity, &b.angular_velocity, body_inv_m,
                    r_arm, n, b.friction,
                    [&b](const FVector& vec) { return b.InvInertiaWorld(vec); });
                if (applied && body_inv_m > 0.0) {
                    b.is_sleeping = false;
                    b.sleep_timer = 0.0;
                }
            }
        }

        // Domain box boundaries with Coulomb friction (separating wall BC)
        if (cfg_.enable_domain_boundaries) {
            const FVector3f v_zero(0.0f, 0.0f, 0.0f);
            if (ix < pad)          ApplyCoulombBounce(v, v_zero, FVector3f( 1.0f, 0.0f, 0.0f), bnd_fric, false);
            if (ix >= nx - pad)    ApplyCoulombBounce(v, v_zero, FVector3f(-1.0f, 0.0f, 0.0f), bnd_fric, false);
            if (iy < pad)          ApplyCoulombBounce(v, v_zero, FVector3f( 0.0f, 1.0f, 0.0f), bnd_fric, false);
            if (iy >= ny - pad)    ApplyCoulombBounce(v, v_zero, FVector3f( 0.0f,-1.0f, 0.0f), bnd_fric, false);
            if (iz < pad)          ApplyCoulombBounce(v, v_zero, FVector3f( 0.0f, 0.0f, 1.0f), bnd_fric, false);
            if (iz >= nz - pad)    ApplyCoulombBounce(v, v_zero, FVector3f( 0.0f, 0.0f,-1.0f), bnd_fric, false);
        }

        // Store updated velocity in momentum buffers (zero extra array needed!)
        grid_mom_x_[idx] = v.X;
        grid_mom_y_[idx] = v.Y;
        grid_mom_z_[idx] = v.Z;
    }

    // ------------------------------------------------------------------------
    // 3. G2P (Grid-to-Particle): APIC velocity + C + Advection + F & SVD Plasticity
    // ------------------------------------------------------------------------
    const float clamp_lo_x = wmin_x + static_cast<float>(pad) * dx_x_;
    const float clamp_hi_x = wmin_x + static_cast<float>(nx - pad - 1) * dx_x_;
    const float clamp_lo_y = wmin_y + static_cast<float>(pad) * dx_y_;
    const float clamp_hi_y = wmin_y + static_cast<float>(ny - pad - 1) * dx_y_;
    const float clamp_lo_z = wmin_z + static_cast<float>(pad) * dx_z_;
    const float clamp_hi_z = wmin_z + static_cast<float>(nz - pad - 1) * dx_z_;

    for (auto& p : particles_) {
        const float gx = std::clamp((p.pos.X - wmin_x) * inv_dx_x_, 0.5f, max_gx);
        const float gy = std::clamp((p.pos.Y - wmin_y) * inv_dx_y_, 0.5f, max_gy);
        const float gz = std::clamp((p.pos.Z - wmin_z) * inv_dx_z_, 0.5f, max_gz);
        const int bx = std::clamp(static_cast<int>(std::floor(gx - 0.5f)), 0, nx - 3);
        const int by = std::clamp(static_cast<int>(std::floor(gy - 0.5f)), 0, ny - 3);
        const int bz = std::clamp(static_cast<int>(std::floor(gz - 0.5f)), 0, nz - 3);

        const float fx = gx - static_cast<float>(bx);
        const float fy = gy - static_cast<float>(by);
        const float fz = gz - static_cast<float>(bz);
        float wx[3], wy[3], wz[3];
        EvalQuadraticBSpline(fx, wx);
        EvalQuadraticBSpline(fy, wy);
        EvalQuadraticBSpline(fz, wz);

        FVector3f new_v(0.0f, 0.0f, 0.0f);
        FMpmMat3 new_C = FMpmMat3::Zero();

        for (int oz = 0; oz < 3; ++oz) {
            const float dpos_z = (static_cast<float>(oz) - fz) * dx_z_;
            const size_t z_off = static_cast<size_t>(bz + oz) * sz;
            for (int oy = 0; oy < 3; ++oy) {
                const float dpos_y = (static_cast<float>(oy) - fy) * dx_y_;
                const float wyz = wy[oy] * wz[oz];
                const size_t row = z_off + static_cast<size_t>(by + oy) * sy + static_cast<size_t>(bx);
                for (int ox = 0; ox < 3; ++ox) {
                    const float w = wx[ox] * wyz;
                    if (w <= 0.0f) continue;
                    const size_t idx = row + static_cast<size_t>(ox);
                    const float vx = grid_mom_x_[idx];
                    const float vy = grid_mom_y_[idx];
                    const float vz = grid_mom_z_[idx];

                    new_v.X += w * vx;
                    new_v.Y += w * vy;
                    new_v.Z += w * vz;

                    const float wdx = w * d_inv_x_ * ((static_cast<float>(ox) - fx) * dx_x_);
                    const float wdy = w * d_inv_y_ * dpos_y;
                    const float wdz = w * d_inv_z_ * dpos_z;
                    new_C.m[0][0] += vx * wdx; new_C.m[0][1] += vx * wdy; new_C.m[0][2] += vx * wdz;
                    new_C.m[1][0] += vy * wdx; new_C.m[1][1] += vy * wdy; new_C.m[1][2] += vy * wdz;
                    new_C.m[2][0] += vz * wdx; new_C.m[2][1] += vz * wdy; new_C.m[2][2] += vz * wdz;
                }
            }
        }

        p.vel = new_v;
        p.C = new_C;
        p.pos.X += dt * new_v.X;
        p.pos.Y += dt * new_v.Y;
        p.pos.Z += dt * new_v.Z;

        if (cfg_.enable_domain_boundaries) {
            p.pos.X = std::clamp(p.pos.X, clamp_lo_x, clamp_hi_x);
            p.pos.Y = std::clamp(p.pos.Y, clamp_lo_y, clamp_hi_y);
            p.pos.Z = std::clamp(p.pos.Z, clamp_lo_z, clamp_hi_z);
        }

        const FVioMpmMaterialParams& mat = GetMaterial(p.material_index);
        if (mat.type == EVioMpmMaterial::Liquid) {
            // Isotropic volume ratio update J^{n+1} = (1 + dt * tr(C)) * J^n
            p.J *= (1.0f + dt * new_C.Trace());
        } else {
            // Elastic deformation gradient update F^{n+1} = (I + dt * C) * F^n
            FMpmMat3 I_plus_dtC = FMpmMat3::Identity();
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    I_plus_dtC.m[r][c] += dt * new_C.m[r][c];
            p.F = I_plus_dtC * p.F;
        }
        ApplyPlasticity(p, mat);
    }

    // 4. Reset ONLY touched active grid nodes (O(active), zero heap allocations!)
    stats_.active_grid_nodes = active_nodes_.size();
    for (uint32_t u_idx : active_nodes_) {
        const size_t idx = static_cast<size_t>(u_idx);
        grid_mass_[idx] = 0.0f;
        grid_mom_x_[idx] = 0.0f;
        grid_mom_y_[idx] = 0.0f;
        grid_mom_z_[idx] = 0.0f;
    }
    active_nodes_.clear();
}

void FVioMpmSolver::Step(float dt,
                         int forced_substeps,
                         VioPhysicsWorld* physics_world,
                         VioArticulatedWorld* articulated_world,
                         FVioFluidSim3D* fluid_sim) {
    if (dt <= 0.0f || particles_.empty()) return;
    if (cfg_.world_min != built_world_min_ || cfg_.world_max != built_world_max_) SyncGridMetrics();
    const auto t0 = std::chrono::steady_clock::now();

    int substeps = forced_substeps;
    if (substeps <= 0) {
        // Compute automatic CFL-safe substep count from particle speed & elastic wave speed
        float max_v = 1.0f;
        for (const auto& p : particles_) {
            const float spd = std::sqrt(p.vel.X * p.vel.X + p.vel.Y * p.vel.Y + p.vel.Z * p.vel.Z);
            if (spd > max_v) max_v = spd;
        }
        float max_c = 1.0f;
        const float s = cfg_.world_units_per_meter;
        for (const auto& mat : materials_) {
            const float rho_sim = std::max(1e-9f, mat.density_kg_m3 / (s * s * s));
            const float mod_pa = (mat.type == EVioMpmMaterial::Liquid) ? mat.bulk_modulus_pa : mat.youngs_modulus_pa;
            const float mod_sim = mod_pa / s;
            const float c_wave = std::sqrt(mod_sim / rho_sim);
            if (c_wave > max_c) max_c = c_wave;
        }
        const float max_sig = std::max(max_v, max_c * 0.65f);
        const float dt_cfl = std::max(1e-5f, std::clamp(cfg_.cfl_factor, 0.05f, 0.8f) * dx_min_ / max_sig);
        substeps = std::clamp(static_cast<int>(std::ceil(dt / dt_cfl)), 1, std::max(1, cfg_.max_substeps));
    }

    const float sub_dt = dt / static_cast<float>(substeps);
    for (int s = 0; s < substeps; ++s) {
        StepSubstep(sub_dt, physics_world, articulated_world, fluid_sim);
        stats_.substep_count++;
    }
    stats_.step_count++;

    const auto t1 = std::chrono::steady_clock::now();
    UpdateStats(std::chrono::duration<double, std::milli>(t1 - t0).count());
}

void FVioMpmSolver::UpdateStats(double step_ms) {
    double mass_sum = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
    double ke = 0.0;
    double j_sum = 0.0;
    float min_j = 1e9f, max_j = -1e9f;
    uint32_t torn_cnt = 0;

    for (const auto& p : particles_) {
        const double m = static_cast<double>(p.mass);
        mass_sum += m;
        px += m * static_cast<double>(p.vel.X);
        py += m * static_cast<double>(p.vel.Y);
        pz += m * static_cast<double>(p.vel.Z);
        ke += 0.5 * m * (static_cast<double>(p.vel.X) * p.vel.X +
                         static_cast<double>(p.vel.Y) * p.vel.Y +
                         static_cast<double>(p.vel.Z) * p.vel.Z);
        min_j = std::min(min_j, p.J);
        max_j = std::max(max_j, p.J);
        j_sum += static_cast<double>(p.J);
        torn_cnt += (p.torn != 0u) ? 1u : 0u;
    }

    stats_.particle_count = particles_.size();
    stats_.total_mass = mass_sum;
    stats_.total_momentum = FVector(px, py, pz);
    stats_.kinetic_energy = ke;
    stats_.min_J = particles_.empty() ? 1.0f : min_j;
    stats_.max_J = particles_.empty() ? 1.0f : max_j;
    stats_.mean_J = particles_.empty() ? 1.0f : static_cast<float>(j_sum / static_cast<double>(particles_.size()));
    stats_.torn_particles = torn_cnt;
    stats_.last_step_ms = step_ms;
}

double FVioMpmSolver::ComputeTotalMass() const {
    double sum = 0.0;
    for (const auto& p : particles_) sum += static_cast<double>(p.mass);
    return sum;
}

FVector FVioMpmSolver::ComputeTotalMomentum() const {
    double px = 0.0, py = 0.0, pz = 0.0;
    for (const auto& p : particles_) {
        const double m = static_cast<double>(p.mass);
        px += m * static_cast<double>(p.vel.X);
        py += m * static_cast<double>(p.vel.Y);
        pz += m * static_cast<double>(p.vel.Z);
    }
    return FVector(px, py, pz);
}

FVector FVioMpmSolver::ComputeCenterOfMass() const {
    double m_sum = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    for (const auto& p : particles_) {
        const double m = static_cast<double>(p.mass);
        m_sum += m;
        cx += m * static_cast<double>(p.pos.X);
        cy += m * static_cast<double>(p.pos.Y);
        cz += m * static_cast<double>(p.pos.Z);
    }
    return (m_sum > 1e-12) ? FVector(cx / m_sum, cy / m_sum, cz / m_sum) : FVector::ZeroVector;
}

// ============================================================================
// Live Particle & Surface-Mesh Pipeline Extraction
// ============================================================================
void FVioMpmSolver::ExtractRenderParticles(FVioParticlePoolSoA& out_pool, float particle_size_cm) const {
    const int32 n = static_cast<int32>(particles_.size());
    if (out_pool.Capacity < n) {
        out_pool.Allocate(std::max(n, 64));
    }
    out_pool.ActiveCount = n;
    const float default_sz = (particle_size_cm > 0.0f) ? particle_size_cm : (dx_ * 0.65f);

    for (int32 i = 0; i < n; ++i) {
        const auto& p = particles_[static_cast<size_t>(i)];
        const auto& mat = GetMaterial(p.material_index);
        out_pool.PosX[static_cast<size_t>(i)] = p.pos.X;
        out_pool.PosY[static_cast<size_t>(i)] = p.pos.Y;
        out_pool.PosZ[static_cast<size_t>(i)] = p.pos.Z;
        out_pool.VelX[static_cast<size_t>(i)] = p.vel.X;
        out_pool.VelY[static_cast<size_t>(i)] = p.vel.Y;
        out_pool.VelZ[static_cast<size_t>(i)] = p.vel.Z;
        out_pool.Age[static_cast<size_t>(i)] = 0.0f;
        out_pool.Lifetime[static_cast<size_t>(i)] = 1.0f;
        out_pool.Size[static_cast<size_t>(i)] = default_sz;

        float r = static_cast<float>(mat.base_color[0]) * (1.0f / 255.0f);
        float g = static_cast<float>(mat.base_color[1]) * (1.0f / 255.0f);
        float b = static_cast<float>(mat.base_color[2]) * (1.0f / 255.0f);
        const float a = static_cast<float>(mat.base_color[3]) * (1.0f / 255.0f);

        if (mat.type == EVioMpmMaterial::Liquid) {
            // Foam whitecap tint on fast splashing droplets
            const float spd = std::sqrt(p.vel.X * p.vel.X + p.vel.Y * p.vel.Y + p.vel.Z * p.vel.Z);
            const float foam = std::clamp(spd / (4.0f * cfg_.world_units_per_meter), 0.0f, 0.75f);
            r = r + (1.0f - r) * foam;
            g = g + (1.0f - g) * foam;
            b = b + (1.0f - b) * foam;
        } else if (mat.type == EVioMpmMaterial::Elastic && p.damage > 0.01f) {
            // Highlight tearing/damaged regions
            r = std::clamp(r + 0.35f * p.damage, 0.0f, 1.0f);
            g *= (1.0f - 0.55f * p.damage);
            b *= (1.0f - 0.55f * p.damage);
        }
        out_pool.ColorR[static_cast<size_t>(i)] = r;
        out_pool.ColorG[static_cast<size_t>(i)] = g;
        out_pool.ColorB[static_cast<size_t>(i)] = b;
        out_pool.ColorA[static_cast<size_t>(i)] = a;
    }
}

void FVioMpmSolver::ExtractRenderParticles(std::vector<FVioMpmRenderParticle>& out_particles) const {
    out_particles.resize(particles_.size());
    const float rad = dx_ * 0.35f;
    for (size_t i = 0; i < particles_.size(); ++i) {
        const auto& p = particles_[i];
        const auto& mat = GetMaterial(p.material_index);
        auto& dst = out_particles[i];
        dst.pos[0] = p.pos.X; dst.pos[1] = p.pos.Y; dst.pos[2] = p.pos.Z;
        dst.vel[0] = p.vel.X; dst.vel[1] = p.vel.Y; dst.vel[2] = p.vel.Z;
        dst.radius = rad;
        dst.damage = p.damage;
        dst.material_type = static_cast<uint32_t>(mat.type);
        dst.color[0] = mat.base_color[0];
        dst.color[1] = mat.base_color[1];
        dst.color[2] = mat.base_color[2];
        dst.color[3] = mat.base_color[3];
    }
}

// Marching Tetrahedra (6 tets per cube) surface extraction directly to GpuVertex triangles
void FVioMpmSolver::ExtractSurfaceMesh(std::vector<GpuVertex>& out_verts,
                                       std::vector<uint32_t>& out_indices,
                                       float iso_threshold) const {
    out_verts.clear();
    out_indices.clear();
    if (particles_.empty()) return;

    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);
    const float wmin_x = static_cast<float>(cfg_.world_min.X);
    const float wmin_y = static_cast<float>(cfg_.world_min.Y);
    const float wmin_z = static_cast<float>(cfg_.world_min.Z);

    // Splat normalized volume fraction phi into reusable scratch scalar field + weighted color
    if (surf_phi_.size() != total) {
        surf_phi_.assign(total, 0.0f);
        surf_cr_.assign(total, 0.0f);
        surf_cg_.assign(total, 0.0f);
        surf_cb_.assign(total, 0.0f);
    } else {
        std::fill(surf_phi_.begin(), surf_phi_.end(), 0.0f);
        std::fill(surf_cr_.begin(), surf_cr_.end(), 0.0f);
        std::fill(surf_cg_.begin(), surf_cg_.end(), 0.0f);
        std::fill(surf_cb_.begin(), surf_cb_.end(), 0.0f);
    }
    auto& phi = surf_phi_;
    auto& cr = surf_cr_;
    auto& cg = surf_cg_;
    auto& cb = surf_cb_;
    const float inv_cell_vol = 1.0f / std::max(1e-9f, dx_x_ * dx_y_ * dx_z_);

    int min_x = nx - 1, max_x = 0;
    int min_y = ny - 1, max_y = 0;
    int min_z = nz - 1, max_z = 0;

    const float max_gx = static_cast<float>(nx) - 1.5001f;
    const float max_gy = static_cast<float>(ny) - 1.5001f;
    const float max_gz = static_cast<float>(nz) - 1.5001f;
    for (const auto& p : particles_) {
        const float gx = std::clamp((p.pos.X - wmin_x) * inv_dx_x_, 0.5f, max_gx);
        const float gy = std::clamp((p.pos.Y - wmin_y) * inv_dx_y_, 0.5f, max_gy);
        const float gz = std::clamp((p.pos.Z - wmin_z) * inv_dx_z_, 0.5f, max_gz);
        const int bx = std::clamp(static_cast<int>(std::floor(gx - 0.5f)), 0, nx - 3);
        const int by = std::clamp(static_cast<int>(std::floor(gy - 0.5f)), 0, ny - 3);
        const int bz = std::clamp(static_cast<int>(std::floor(gz - 0.5f)), 0, nz - 3);
        min_x = std::min(min_x, std::max(0, bx - 1));
        max_x = std::max(max_x, std::min(nx - 2, bx + 3));
        min_y = std::min(min_y, std::max(0, by - 1));
        max_y = std::max(max_y, std::min(ny - 2, by + 3));
        min_z = std::min(min_z, std::max(0, bz - 1));
        max_z = std::max(max_z, std::min(nz - 2, bz + 3));

        float wx[3], wy[3], wz[3];
        EvalQuadraticBSpline(gx - static_cast<float>(bx), wx);
        EvalQuadraticBSpline(gy - static_cast<float>(by), wy);
        EvalQuadraticBSpline(gz - static_cast<float>(bz), wz);
        const float vnorm = p.rest_volume * inv_cell_vol;
        const auto& mat = GetMaterial(p.material_index);
        const float r_c = static_cast<float>(mat.base_color[0]);
        const float g_c = static_cast<float>(mat.base_color[1]);
        const float b_c = static_cast<float>(mat.base_color[2]);

        for (int oz = 0; oz < 3; ++oz) {
            const size_t z_off = static_cast<size_t>(bz + oz) * sz;
            for (int oy = 0; oy < 3; ++oy) {
                const float wyz = wy[oy] * wz[oz];
                const size_t row = z_off + static_cast<size_t>(by + oy) * sy + static_cast<size_t>(bx);
                for (int ox = 0; ox < 3; ++ox) {
                    const float wv = wx[ox] * wyz * vnorm;
                    if (wv <= 0.0f) continue;
                    const size_t idx = row + static_cast<size_t>(ox);
                    phi[idx] += wv;
                    cr[idx] += wv * r_c;
                    cg[idx] += wv * g_c;
                    cb[idx] += wv * b_c;
                }
            }
        }
    }

    auto sampleFieldTrilinear = [&](const std::vector<float>& f, float x, float y, float z) -> float {
        x = std::clamp(x, 0.0f, static_cast<float>(nx - 1) - 1e-4f);
        y = std::clamp(y, 0.0f, static_cast<float>(ny - 1) - 1e-4f);
        z = std::clamp(z, 0.0f, static_cast<float>(nz - 1) - 1e-4f);
        const int x0 = static_cast<int>(x);
        const int y0 = static_cast<int>(y);
        const int z0 = static_cast<int>(z);
        const float tx = x - static_cast<float>(x0);
        const float ty = y - static_cast<float>(y0);
        const float tz = z - static_cast<float>(z0);
        const float ix = 1.0f - tx, iy = 1.0f - ty, iz = 1.0f - tz;
        const size_t b = static_cast<size_t>(z0) * sz + static_cast<size_t>(y0) * sy + static_cast<size_t>(x0);
        return (f[b] * ix + f[b + 1u] * tx) * (iy * iz) +
               (f[b + sy] * ix + f[b + sy + 1u] * tx) * (ty * iz) +
               (f[b + sz] * ix + f[b + sz + 1u] * tx) * (iy * tz) +
               (f[b + sz + sy] * ix + f[b + sz + sy + 1u] * tx) * (ty * tz);
    };

    auto evalNormalAndColor = [&](const FVector3f& gp, FVector3f& out_n, uint8_t out_col[4]) {
        // Smooth physical outward normal = -grad_world(phi) = -(dphi/dx, dphi/dy, dphi/dz)
        const float gx = -(sampleFieldTrilinear(phi, gp.X + 0.5f, gp.Y, gp.Z) -
                           sampleFieldTrilinear(phi, gp.X - 0.5f, gp.Y, gp.Z)) * inv_dx_x_;
        const float gy = -(sampleFieldTrilinear(phi, gp.X, gp.Y + 0.5f, gp.Z) -
                           sampleFieldTrilinear(phi, gp.X, gp.Y - 0.5f, gp.Z)) * inv_dx_y_;
        const float gz = -(sampleFieldTrilinear(phi, gp.X, gp.Y, gp.Z + 0.5f) -
                           sampleFieldTrilinear(phi, gp.X, gp.Y, gp.Z - 0.5f)) * inv_dx_z_;
        const float len = std::sqrt(gx * gx + gy * gy + gz * gz);
        out_n = (len > 1e-6f) ? FVector3f(gx / len, gy / len, gz / len) : FVector3f(0.0f, 0.0f, 1.0f);

        const float w = sampleFieldTrilinear(phi, gp.X, gp.Y, gp.Z);
        if (w > 1e-5f) {
            out_col[0] = static_cast<uint8_t>(std::clamp(sampleFieldTrilinear(cr, gp.X, gp.Y, gp.Z) / w, 0.0f, 255.0f));
            out_col[1] = static_cast<uint8_t>(std::clamp(sampleFieldTrilinear(cg, gp.X, gp.Y, gp.Z) / w, 0.0f, 255.0f));
            out_col[2] = static_cast<uint8_t>(std::clamp(sampleFieldTrilinear(cb, gp.X, gp.Y, gp.Z) / w, 0.0f, 255.0f));
        } else {
            out_col[0] = 200u; out_col[1] = 220u; out_col[2] = 240u;
        }
        out_col[3] = 255u;
    };

    auto emitTri = [&](const FVector3f& g0, const FVector3f& g1, const FVector3f& g2) {
        auto toWorld = [&](const FVector3f& g) -> FVector3f {
            return FVector3f(wmin_x + g.X * dx_x_, wmin_y + g.Y * dx_y_, wmin_z + g.Z * dx_z_);
        };
        FVector3f p0 = toWorld(g0);
        FVector3f p1 = toWorld(g1);
        FVector3f p2 = toWorld(g2);
        FVector3f n0, n1, n2;
        uint8_t c0[4], c1[4], c2[4];
        evalNormalAndColor(g0, n0, c0);
        evalNormalAndColor(g1, n1, c1);
        evalNormalAndColor(g2, n2, c2);

        // Enforce outward CCW winding matching average density-gradient normal
        const FVector3f e1(p1.X - p0.X, p1.Y - p0.Y, p1.Z - p0.Z);
        const FVector3f e2(p2.X - p0.X, p2.Y - p0.Y, p2.Z - p0.Z);
        const FVector3f fn(e1.Y * e2.Z - e1.Z * e2.Y,
                           e1.Z * e2.X - e1.X * e2.Z,
                           e1.X * e2.Y - e1.Y * e2.X);
        const FVector3f avg_n(n0.X + n1.X + n2.X, n0.Y + n1.Y + n2.Y, n0.Z + n1.Z + n2.Z);
        if (fn.X * avg_n.X + fn.Y * avg_n.Y + fn.Z * avg_n.Z < 0.0f) {
            std::swap(p1, p2);
            std::swap(n1, n2);
            for (int k = 0; k < 4; ++k) std::swap(c1[k], c2[k]);
        }

        const uint32_t base = static_cast<uint32_t>(out_verts.size());
        const FVector3f ps[3] = {p0, p1, p2};
        const FVector3f ns[3] = {n0, n1, n2};
        const uint8_t* cs[3] = {c0, c1, c2};
        for (int k = 0; k < 3; ++k) {
            GpuVertex gv{};
            gv.pos[0] = ps[k].X; gv.pos[1] = ps[k].Y; gv.pos[2] = ps[k].Z;
            gv.u = ps[k].X * 0.01f;
            gv.v = ps[k].Y * 0.01f;
            gv.normal[0] = PackSNorm16(ns[k].X);
            gv.normal[1] = PackSNorm16(ns[k].Y);
            gv.normal[2] = PackSNorm16(ns[k].Z);
            gv.normal[3] = 0;
            gv.color[0] = cs[k][0]; gv.color[1] = cs[k][1]; gv.color[2] = cs[k][2]; gv.color[3] = cs[k][3];
            out_verts.push_back(gv);
        }
        out_indices.push_back(base);
        out_indices.push_back(base + 1u);
        out_indices.push_back(base + 2u);
    };

    // Kuhn 6-tetrahedra cube decomposition (watertight across shared cube faces!)
    static constexpr int kCubeOffsets[8][3] = {
        {0,0,0}, {1,0,0}, {1,1,0}, {0,1,0},
        {0,0,1}, {1,0,1}, {1,1,1}, {0,1,1}
    };
    static constexpr int kTets[6][4] = {
        {0, 1, 2, 6}, {0, 2, 3, 6}, {0, 3, 7, 6},
        {0, 7, 4, 6}, {0, 4, 5, 6}, {0, 5, 1, 6}
    };

    auto interpEdge = [&](const FVector3f& a, float va, const FVector3f& b, float vb) -> FVector3f {
        const float denom = vb - va;
        const float t = (std::fabs(denom) > 1e-7f) ? std::clamp((iso_threshold - va) / denom, 0.0f, 1.0f) : 0.5f;
        return FVector3f(a.X + (b.X - a.X) * t, a.Y + (b.Y - a.Y) * t, a.Z + (b.Z - a.Z) * t);
    };

    for (int z = min_z; z <= max_z; ++z) {
        for (int y = min_y; y <= max_y; ++y) {
            for (int x = min_x; x <= max_x; ++x) {
                float cv[8];
                FVector3f cp[8];
                int inside_cnt = 0;
                for (int c = 0; c < 8; ++c) {
                    const int cx = x + kCubeOffsets[c][0];
                    const int cy = y + kCubeOffsets[c][1];
                    const int cz = z + kCubeOffsets[c][2];
                    cv[c] = phi[static_cast<size_t>(cz) * sz + static_cast<size_t>(cy) * sy + static_cast<size_t>(cx)];
                    cp[c] = FVector3f(static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz));
                    if (cv[c] >= iso_threshold) ++inside_cnt;
                }
                if (inside_cnt == 0 || inside_cnt == 8) continue;

                for (int t = 0; t < 6; ++t) {
                    int in_i[4], out_i[4];
                    int ni = 0, no = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int vid = kTets[t][k];
                        if (cv[vid] >= iso_threshold) in_i[ni++] = vid;
                        else out_i[no++] = vid;
                    }
                    if (ni == 0 || no == 0) continue;
                    if (ni == 1) {
                        const int a = in_i[0];
                        emitTri(interpEdge(cp[a], cv[a], cp[out_i[0]], cv[out_i[0]]),
                                interpEdge(cp[a], cv[a], cp[out_i[1]], cv[out_i[1]]),
                                interpEdge(cp[a], cv[a], cp[out_i[2]], cv[out_i[2]]));
                    } else if (ni == 3) {
                        const int a = out_i[0];
                        emitTri(interpEdge(cp[a], cv[a], cp[in_i[0]], cv[in_i[0]]),
                                interpEdge(cp[a], cv[a], cp[in_i[1]], cv[in_i[1]]),
                                interpEdge(cp[a], cv[a], cp[in_i[2]], cv[in_i[2]]));
                    } else {
                        // ni == 2, no == 2 -> quad split into 2 triangles
                        const int a0 = in_i[0], a1 = in_i[1];
                        const int b0 = out_i[0], b1 = out_i[1];
                        const FVector3f p00 = interpEdge(cp[a0], cv[a0], cp[b0], cv[b0]);
                        const FVector3f p01 = interpEdge(cp[a0], cv[a0], cp[b1], cv[b1]);
                        const FVector3f p10 = interpEdge(cp[a1], cv[a1], cp[b0], cv[b0]);
                        const FVector3f p11 = interpEdge(cp[a1], cv[a1], cp[b1], cv[b1]);
                        emitTri(p00, p01, p11);
                        emitTri(p00, p11, p10);
                    }
                }
            }
        }
    }
}

} // namespace ooo
