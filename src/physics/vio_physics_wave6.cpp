#include "ooo/vio_physics_wave6.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace ooo {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kCmToM = 0.01;
constexpr double kMToCm = 100.0;

inline void MakeSkew3(const FVector& v, double out[3][3]) {
    out[0][0] = 0.0;   out[0][1] = -v.Z;  out[0][2] = v.Y;
    out[1][0] = v.Z;   out[1][1] = 0.0;   out[1][2] = -v.X;
    out[2][0] = -v.Y;  out[2][1] = v.X;   out[2][2] = 0.0;
}

inline void QuatToRotMat3(const FQuat& q, double R[3][3]) {
    const FVector c0 = q.RotateVector(FVector(1.0, 0.0, 0.0));
    const FVector c1 = q.RotateVector(FVector(0.0, 1.0, 0.0));
    const FVector c2 = q.RotateVector(FVector(0.0, 0.0, 1.0));
    R[0][0] = c0.X; R[0][1] = c1.X; R[0][2] = c2.X;
    R[1][0] = c0.Y; R[1][1] = c1.Y; R[1][2] = c2.Y;
    R[2][0] = c0.Z; R[2][1] = c1.Z; R[2][2] = c2.Z;
}

inline double Det3x3(const double A[3][3]) {
    return A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
         - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
         + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
}

inline bool Invert3x3(const double A[3][3], double inv[3][3]) {
    const double det = Det3x3(A);
    if (std::fabs(det) < 1e-18) return false;
    const double inv_det = 1.0 / det;
    inv[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) * inv_det;
    inv[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * inv_det;
    inv[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * inv_det;

    inv[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) * inv_det;
    inv[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * inv_det;
    inv[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * inv_det;

    inv[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) * inv_det;
    inv[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * inv_det;
    inv[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * inv_det;
    return true;
}

inline void Mul3x3(const double A[3][3], const double B[3][3], double C[3][3]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
        }
    }
}

struct SortedTriKey {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;

    bool operator==(const SortedTriKey& o) const {
        return a == o.a && b == o.b && c == o.c;
    }
};

struct SortedTriKeyHash {
    size_t operator()(const SortedTriKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.a) * 73856093ULL;
        h ^= static_cast<size_t>(k.b) * 19349663ULL;
        h ^= static_cast<size_t>(k.c) * 83492791ULL;
        return h;
    }
};

inline SortedTriKey MakeSortedTriKey(uint32_t i0, uint32_t i1, uint32_t i2) {
    uint32_t arr[3] = {i0, i1, i2};
    if (arr[0] > arr[1]) std::swap(arr[0], arr[1]);
    if (arr[1] > arr[2]) std::swap(arr[1], arr[2]);
    if (arr[0] > arr[1]) std::swap(arr[0], arr[1]);
    return SortedTriKey{arr[0], arr[1], arr[2]};
}

} // namespace

// ============================================================================
// 1. 6D Spatial Vector Algebra & Featherstone ABA Implementation
// ============================================================================

SpatialMat6 SpatialMat6::SpatialInertia(double mass, const FVector& com, const FVector& inertia_diag) {
    SpatialMat6 I;
    const double m = std::max(mass, 1e-9);
    double C[3][3];
    MakeSkew3(com, C);

    // Parallel-axis theorem at joint origin:
    // I = [[I_c - m * C * C,  m * C],
    //      [-m * C,           m * I_3]]
    double C2[3][3];
    Mul3x3(C, C, C2);

    const double diag[3] = {
        std::max(inertia_diag.X, 0.0),
        std::max(inertia_diag.Y, 0.0),
        std::max(inertia_diag.Z, 0.0)
    };

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            I.m[i][j] = (i == j ? diag[i] : 0.0) - m * C2[i][j];
            I.m[i][j + 3] = m * C[i][j];
            I.m[i + 3][j] = -m * C[i][j];
            I.m[i + 3][j + 3] = (i == j) ? m : 0.0;
        }
    }
    return I;
}

SpatialMat6 SpatialMat6::CrmMatrix(const SpatialVec6& v) {
    SpatialMat6 M;
    double sw[3][3];
    double sv[3][3];
    MakeSkew3(v.Angular(), sw);
    MakeSkew3(v.Linear(), sv);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            M.m[i][j] = sw[i][j];
            M.m[i + 3][j] = sv[i][j];
            M.m[i + 3][j + 3] = sw[i][j];
        }
    }
    return M;
}

SpatialMat6 SpatialMat6::CrfMatrix(const SpatialVec6& v) {
    SpatialMat6 M;
    double sw[3][3];
    double sv[3][3];
    MakeSkew3(v.Angular(), sw);
    MakeSkew3(v.Linear(), sv);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            M.m[i][j] = sw[i][j];
            M.m[i][j + 3] = sv[i][j];
            M.m[i + 3][j + 3] = sw[i][j];
        }
    }
    return M;
}

SpatialMat6 PluckerTransform::ToMotionMatrix() const {
    SpatialMat6 X;
    double Emat[3][3];
    double rx[3][3];
    double neg_E_rx[3][3];
    QuatToRotMat3(E, Emat);
    MakeSkew3(r, rx);
    Mul3x3(Emat, rx, neg_E_rx);

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            X.m[i][j] = Emat[i][j];
            X.m[i + 3][j] = -neg_E_rx[i][j];
            X.m[i + 3][j + 3] = Emat[i][j];
        }
    }
    return X;
}

SpatialMat6 PluckerTransform::TransformInertiaToParent(const SpatialMat6& I_child) const {
    const SpatialMat6 X = ToMotionMatrix();
    return X.Transpose() * I_child * X;
}

size_t FVioFeatherstoneChain::AddLink(const FVioArticulatedLink& desc) {
    FVioArticulatedLink link = desc;
    if (link.link_id.IsNil()) {
        link.link_id = Uuid7::New();
    }
    link.mass = std::max(link.mass, 1e-6);
    link.joint_axis = link.joint_axis.GetSafeNormal(SMALL_NUMBER, FVector(0.0, 1.0, 0.0));
    if (link.parent_index >= static_cast<int>(links_.size())) {
        link.parent_index = static_cast<int>(links_.size()) - 1;
    }
    links_.push_back(link);
    UpdateForwardKinematics();
    return links_.size() - 1;
}

FVioArticulatedLink* FVioFeatherstoneChain::FindLinkById(const Uuid7& id) {
    for (auto& link : links_) {
        if (link.link_id == id) return &link;
    }
    return nullptr;
}

const FVioArticulatedLink* FVioFeatherstoneChain::FindLinkById(const Uuid7& id) const {
    for (const auto& link : links_) {
        if (link.link_id == id) return &link;
    }
    return nullptr;
}

void FVioFeatherstoneChain::ComputeAccelerations(const std::vector<double>& q_state,
                                                 const std::vector<double>& qd_state,
                                                 const FVector& gravity,
                                                 std::vector<double>& out_qdd) const {
    const size_t n = links_.size();
    out_qdd.assign(n, 0.0);
    if (n == 0) return;

    std::vector<PluckerTransform> X_up(n);
    std::vector<SpatialVec6> S(n);
    std::vector<SpatialVec6> v(n);
    std::vector<SpatialVec6> c(n);
    std::vector<SpatialMat6> I_A(n);
    std::vector<SpatialVec6> p_A(n);
    std::vector<SpatialVec6> U(n);
    std::vector<double> D(n, 1.0);
    std::vector<double> u(n, 0.0);
    std::vector<SpatialVec6> a(n);

    // Pass 1 (outward): link kinematics, velocity products, spatial inertia & bias forces
    for (size_t i = 0; i < n; ++i) {
        const FVioArticulatedLink& link = links_[i];
        const int p = link.parent_index;
        const FVector axis = link.joint_axis.GetSafeNormal(SMALL_NUMBER, FVector(0.0, 1.0, 0.0));
        const FQuat q_joint(axis, q_state[i]);

        X_up[i] = PluckerTransform::FromParentToChild(link.parent_to_joint, q_joint);
        S[i] = SpatialVec6(axis, FVector::ZeroVector);

        const SpatialVec6 v_J = S[i] * qd_state[i];
        if (p < 0) {
            v[i] = v_J;
            c[i] = SpatialVec6::Zero();
        } else {
            v[i] = X_up[i].ApplyMotion(v[static_cast<size_t>(p)]) + v_J;
            c[i] = SpatialVec6::CrossMotion(v[i], v_J);
        }

        I_A[i] = SpatialMat6::SpatialInertia(link.mass, link.joint_to_com, link.inertia_diag);
        p_A[i] = SpatialVec6::CrossForce(v[i], I_A[i] * v[i]);
    }

    // Pass 2 (inward): articulated-body inertia I^A and bias force p^A projection to parent
    for (size_t idx = n; idx > 0; --idx) {
        const size_t i = idx - 1;
        const FVioArticulatedLink& link = links_[i];
        const int p = link.parent_index;

        U[i] = I_A[i] * S[i];
        D[i] = std::max(SpatialVec6::Dot(S[i], U[i]), 1e-12);

        const double tau_eff = link.tau - link.damping * qd_state[i] - link.stiffness * q_state[i];
        u[i] = tau_eff - SpatialVec6::Dot(S[i], p_A[i]);

        if (p >= 0) {
            const double inv_D = 1.0 / D[i];
            const SpatialMat6 I_a = I_A[i] - SpatialMat6::OuterProduct(U[i], U[i]) * inv_D;
            const SpatialVec6 p_a = p_A[i] + I_a * c[i] + U[i] * (u[i] * inv_D);

            const size_t pu = static_cast<size_t>(p);
            I_A[pu] += X_up[i].TransformInertiaToParent(I_a);
            p_A[pu] += X_up[i].ApplyForceToParent(p_a);
        }
    }

    // Pass 3 (outward): joint accelerations qdd and link spatial accelerations
    const FVector root_neg_g = root_transform.GetRotation().UnrotateVector(-gravity);
    const SpatialVec6 a_base(FVector::ZeroVector, root_neg_g);

    for (size_t i = 0; i < n; ++i) {
        const int p = links_[i].parent_index;
        const SpatialVec6 a_parent = (p < 0) ? a_base : a[static_cast<size_t>(p)];
        const SpatialVec6 a_prime = X_up[i].ApplyMotion(a_parent) + c[i];

        out_qdd[i] = (u[i] - SpatialVec6::Dot(U[i], a_prime)) / D[i];
        a[i] = a_prime + S[i] * out_qdd[i];
    }
}

void FVioFeatherstoneChain::Step(double dt) {
    Step(dt, 4, FVector(0.0, 0.0, -980.0));
}

void FVioFeatherstoneChain::Step(double dt, const FVector& gravity) {
    Step(dt, 4, gravity);
}

void FVioFeatherstoneChain::Step(double dt, int substeps, const FVector& gravity) {
    const size_t n = links_.size();
    if (n == 0 || dt <= 0.0) return;

    const int steps = std::max(1, substeps);
    const double h = dt / static_cast<double>(steps);

    std::vector<double> q0(n), qd0(n);
    std::vector<double> q_tmp(n), qd_tmp(n);
    std::vector<double> k1_q(n), k1_v(n);
    std::vector<double> k2_q(n), k2_v(n);
    std::vector<double> k3_q(n), k3_v(n);
    std::vector<double> k4_q(n), k4_v(n);

    for (int s = 0; s < steps; ++s) {
        for (size_t i = 0; i < n; ++i) {
            q0[i] = links_[i].q;
            qd0[i] = links_[i].qd;
        }

        // RK4 Stage 1
        ComputeAccelerations(q0, qd0, gravity, k1_v);
        for (size_t i = 0; i < n; ++i) {
            k1_q[i] = qd0[i];
            q_tmp[i] = q0[i] + 0.5 * h * k1_q[i];
            qd_tmp[i] = qd0[i] + 0.5 * h * k1_v[i];
        }

        // RK4 Stage 2
        ComputeAccelerations(q_tmp, qd_tmp, gravity, k2_v);
        for (size_t i = 0; i < n; ++i) {
            k2_q[i] = qd_tmp[i];
            q_tmp[i] = q0[i] + 0.5 * h * k2_q[i];
            qd_tmp[i] = qd0[i] + 0.5 * h * k2_v[i];
        }

        // RK4 Stage 3
        ComputeAccelerations(q_tmp, qd_tmp, gravity, k3_v);
        for (size_t i = 0; i < n; ++i) {
            k3_q[i] = qd_tmp[i];
            q_tmp[i] = q0[i] + h * k3_q[i];
            qd_tmp[i] = qd0[i] + h * k3_v[i];
        }

        // RK4 Stage 4
        ComputeAccelerations(q_tmp, qd_tmp, gravity, k4_v);
        for (size_t i = 0; i < n; ++i) {
            k4_q[i] = qd_tmp[i];
            links_[i].q = q0[i] + (h / 6.0) * (k1_q[i] + 2.0 * k2_q[i] + 2.0 * k3_q[i] + k4_q[i]);
            links_[i].qd = qd0[i] + (h / 6.0) * (k1_v[i] + 2.0 * k2_v[i] + 2.0 * k3_v[i] + k4_v[i]);
            links_[i].qdd = (k1_v[i] + 2.0 * k2_v[i] + 2.0 * k3_v[i] + k4_v[i]) / 6.0;

            // Enforce hard joint limits
            if (links_[i].q < links_[i].q_min) {
                links_[i].q = links_[i].q_min;
                if (links_[i].qd < 0.0) links_[i].qd = 0.0;
            } else if (links_[i].q > links_[i].q_max) {
                links_[i].q = links_[i].q_max;
                if (links_[i].qd > 0.0) links_[i].qd = 0.0;
            }
        }
    }

    UpdateForwardKinematics();
}

void FVioFeatherstoneChain::UpdateForwardKinematics() {
    const size_t n = links_.size();
    std::vector<FVector> joint_world_pos(n, FVector::ZeroVector);

    for (size_t i = 0; i < n; ++i) {
        FVioArticulatedLink& link = links_[i];
        const int p = link.parent_index;
        const FVector axis = link.joint_axis.GetSafeNormal(SMALL_NUMBER, FVector(0.0, 1.0, 0.0));
        const FQuat q_joint(axis, link.q);

        if (p < 0) {
            joint_world_pos[i] = root_transform.GetLocation()
                               + root_transform.GetRotation().RotateVector(link.parent_to_joint);
            link.world_rot = (root_transform.GetRotation() * q_joint).GetNormalized();
        } else {
            const size_t pu = static_cast<size_t>(p);
            joint_world_pos[i] = joint_world_pos[pu]
                               + links_[pu].world_rot.RotateVector(link.parent_to_joint);
            link.world_rot = (links_[pu].world_rot * q_joint).GetNormalized();
        }

        link.world_pos = joint_world_pos[i] + link.world_rot.RotateVector(link.joint_to_com);
    }
}

double FVioFeatherstoneChain::ComputeJointDriftCm() const {
    const size_t n = links_.size();
    double max_drift = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const FVioArticulatedLink& link = links_[i];
        const FVector child_joint_from_link = link.world_pos - link.world_rot.RotateVector(link.joint_to_com);

        FVector expected_joint = FVector::ZeroVector;
        if (link.parent_index < 0) {
            expected_joint = root_transform.GetLocation()
                           + root_transform.GetRotation().RotateVector(link.parent_to_joint);
        } else {
            const FVioArticulatedLink& parent = links_[static_cast<size_t>(link.parent_index)];
            const FVector parent_joint = parent.world_pos - parent.world_rot.RotateVector(parent.joint_to_com);
            expected_joint = parent_joint + parent.world_rot.RotateVector(link.parent_to_joint);
        }

        const double drift = (expected_joint - child_joint_from_link).Size();
        if (drift > max_drift) max_drift = drift;
    }
    return max_drift;
}

double FVioFeatherstoneChain::ComputeTotalEnergy(double gravity_z) const {
    const size_t n = links_.size();
    if (n == 0) return 0.0;

    std::vector<SpatialVec6> v(n);
    double total_energy = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const FVioArticulatedLink& link = links_[i];
        const int p = link.parent_index;
        const FVector axis = link.joint_axis.GetSafeNormal(SMALL_NUMBER, FVector(0.0, 1.0, 0.0));
        const FQuat q_joint(axis, link.q);
        const PluckerTransform X_up = PluckerTransform::FromParentToChild(link.parent_to_joint, q_joint);
        const SpatialVec6 v_J(axis * link.qd, FVector::ZeroVector);

        if (p < 0) {
            v[i] = v_J;
        } else {
            v[i] = X_up.ApplyMotion(v[static_cast<size_t>(p)]) + v_J;
        }

        const SpatialMat6 I_i = SpatialMat6::SpatialInertia(link.mass, link.joint_to_com, link.inertia_diag);
        const double kinetic = 0.5 * SpatialVec6::Dot(v[i], I_i * v[i]);
        const double potential_g = -link.mass * gravity_z * link.world_pos.Z;
        const double potential_s = 0.5 * link.stiffness * link.q * link.q;
        total_energy += kinetic + potential_g + potential_s;
    }
    return total_energy;
}

FTransform FVioFeatherstoneChain::GetLinkWorldTransform(size_t idx) const {
    if (idx >= links_.size()) return FTransform::Identity;
    return FTransform(links_[idx].world_rot, links_[idx].world_pos, FVector::OneVector);
}

FVector FVioFeatherstoneChain::GetJointWorldPosition(size_t idx) const {
    if (idx >= links_.size()) return FVector::ZeroVector;
    const FVioArticulatedLink& link = links_[idx];
    return link.world_pos - link.world_rot.RotateVector(link.joint_to_com);
}

// ============================================================================
// 2. XPBD Neo-Hookean Tetrahedral FEM Soft Bodies
// ============================================================================

void FVioTetSoftBody::CreateBoxLattice(const FVector& origin,
                                       const FVector& half_extents,
                                       int nx, int ny, int nz,
                                       double total_mass,
                                       double youngs_modulus,
                                       double poisson_ratio) {
    nx = std::max(1, nx);
    ny = std::max(1, ny);
    nz = std::max(1, nz);
    total_mass = std::max(total_mass, 1e-4);
    youngs_modulus = std::max(youngs_modulus, 1.0);
    const double nu = FMath::Clamp(poisson_ratio, 0.01, 0.495);

    mu_ = youngs_modulus / (2.0 * (1.0 + nu));
    lambda_ = (youngs_modulus * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    gamma_ = 1.0 + (mu_ / lambda_);

    const int vx = nx + 1;
    const int vy = ny + 1;
    const int vz = nz + 1;
    const size_t num_verts = static_cast<size_t>(vx) * static_cast<size_t>(vy) * static_cast<size_t>(vz);

    positions_.resize(num_verts);
    rest_positions_.resize(num_verts);
    prev_positions_.resize(num_verts);
    velocities_.assign(num_verts, FVector::ZeroVector);
    masses_.assign(num_verts, 0.0);
    inv_masses_.assign(num_verts, 0.0);
    pinned_.assign(num_verts, 0u);
    tets_.clear();
    tets_.reserve(static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz) * 5u);

    auto vid = [vx, vy](int ix, int iy, int iz) -> uint32_t {
        return static_cast<uint32_t>((iz * vy + iy) * vx + ix);
    };

    for (int iz = 0; iz <= nz; ++iz) {
        const double tz = static_cast<double>(iz) / static_cast<double>(nz);
        const double z = origin.Z + (-1.0 + 2.0 * tz) * half_extents.Z;
        for (int iy = 0; iy <= ny; ++iy) {
            const double ty = static_cast<double>(iy) / static_cast<double>(ny);
            const double y = origin.Y + (-1.0 + 2.0 * ty) * half_extents.Y;
            for (int ix = 0; ix <= nx; ++ix) {
                const double tx = static_cast<double>(ix) / static_cast<double>(nx);
                const double x = origin.X + (-1.0 + 2.0 * tx) * half_extents.X;
                const uint32_t id = vid(ix, iy, iz);
                positions_[id] = FVector(x, y, z);
                rest_positions_[id] = positions_[id];
                prev_positions_[id] = positions_[id];
            }
        }
    }

    auto add_tet = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
        FVector e1 = rest_positions_[i1] - rest_positions_[i0];
        FVector e2 = rest_positions_[i2] - rest_positions_[i0];
        FVector e3 = rest_positions_[i3] - rest_positions_[i0];
        double signed_vol6 = FVector::DotProduct(FVector::CrossProduct(e1, e2), e3);
        if (signed_vol6 < 0.0) {
            std::swap(i2, i3);
            e2 = rest_positions_[i2] - rest_positions_[i0];
            e3 = rest_positions_[i3] - rest_positions_[i0];
            signed_vol6 = FVector::DotProduct(FVector::CrossProduct(e1, e2), e3);
        }
        const double V0 = signed_vol6 / 6.0;
        if (V0 <= 1e-12) return;

        double Dm[3][3] = {
            {e1.X, e2.X, e3.X},
            {e1.Y, e2.Y, e3.Y},
            {e1.Z, e2.Z, e3.Z}
        };
        FVioTetElement tet{};
        tet.idx[0] = i0;
        tet.idx[1] = i1;
        tet.idx[2] = i2;
        tet.idx[3] = i3;
        if (!Invert3x3(Dm, tet.dm_inv)) return;
        tet.rest_volume = V0;
        tet.alpha_d = 1.0 / (mu_ * V0);
        tet.alpha_h = 1.0 / (lambda_ * V0);
        tets_.push_back(tet);
    };

    // Split every hex cell into 5 non-overlapping tets with alternating parity so
    // all interior face diagonals conform cleanly across neighbor cells.
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                const uint32_t v000 = vid(ix,     iy,     iz);
                const uint32_t v100 = vid(ix + 1, iy,     iz);
                const uint32_t v010 = vid(ix,     iy + 1, iz);
                const uint32_t v110 = vid(ix + 1, iy + 1, iz);
                const uint32_t v001 = vid(ix,     iy,     iz + 1);
                const uint32_t v101 = vid(ix + 1, iy,     iz + 1);
                const uint32_t v011 = vid(ix,     iy + 1, iz + 1);
                const uint32_t v111 = vid(ix + 1, iy + 1, iz + 1);

                if (((ix + iy + iz) & 1) == 0) {
                    add_tet(v000, v110, v011, v101); // central tet
                    add_tet(v100, v000, v101, v110); // corner 100
                    add_tet(v010, v000, v110, v011); // corner 010
                    add_tet(v001, v000, v011, v101); // corner 001
                    add_tet(v111, v110, v011, v101); // corner 111
                } else {
                    add_tet(v100, v010, v001, v111); // central tet
                    add_tet(v000, v100, v010, v001); // corner 000
                    add_tet(v110, v010, v100, v111); // corner 110
                    add_tet(v101, v100, v001, v111); // corner 101
                    add_tet(v011, v001, v010, v111); // corner 011
                }
            }
        }
    }

    rest_volume_ = 0.0;
    for (const auto& tet : tets_) {
        rest_volume_ += tet.rest_volume;
    }

    const double density = (rest_volume_ > 1e-12) ? (total_mass / rest_volume_) : 1.0;
    for (const auto& tet : tets_) {
        const double quarter_mass = 0.25 * density * tet.rest_volume;
        for (int k = 0; k < 4; ++k) {
            masses_[tet.idx[k]] += quarter_mass;
        }
    }

    for (size_t i = 0; i < num_verts; ++i) {
        inv_masses_[i] = (masses_[i] > 1e-12) ? (1.0 / masses_[i]) : 0.0;
    }

    ExtractBoundarySurface();
}

void FVioTetSoftBody::ExtractBoundarySurface() {
    surface_tris_.clear();
    if (tets_.empty()) return;

    struct FaceRecord {
        FVioSurfaceTri tri;
        int count = 0;
    };

    std::unordered_map<SortedTriKey, FaceRecord, SortedTriKeyHash> face_map;
    face_map.reserve(tets_.size() * 4u);

    // For a positively-oriented tet (v0, v1, v2, v3), these 4 faces have outward normals:
    static constexpr int kTetFaces[4][4] = {
        {0, 2, 1, 3}, // opposite v3
        {0, 1, 3, 2}, // opposite v2
        {0, 3, 2, 1}, // opposite v1
        {1, 2, 3, 0}  // opposite v0
    };

    for (const auto& tet : tets_) {
        for (int f = 0; f < 4; ++f) {
            uint32_t a = tet.idx[kTetFaces[f][0]];
            uint32_t b = tet.idx[kTetFaces[f][1]];
            uint32_t c = tet.idx[kTetFaces[f][2]];
            const uint32_t opp = tet.idx[kTetFaces[f][3]];

            // Verify outward orientation against rest positions
            const FVector n = FVector::CrossProduct(rest_positions_[b] - rest_positions_[a],
                                                    rest_positions_[c] - rest_positions_[a]);
            if (FVector::DotProduct(n, rest_positions_[opp] - rest_positions_[a]) > 0.0) {
                std::swap(b, c);
            }

            const SortedTriKey key = MakeSortedTriKey(a, b, c);
            auto it = face_map.find(key);
            if (it == face_map.end()) {
                FaceRecord rec{};
                rec.tri = FVioSurfaceTri{{a, b, c}};
                rec.count = 1;
                face_map.emplace(key, rec);
            } else {
                it->second.count += 1;
            }
        }
    }

    for (const auto& kv : face_map) {
        if (kv.second.count == 1) {
            surface_tris_.push_back(kv.second.tri);
        }
    }
}

void FVioTetSoftBody::PinVertex(size_t vertex_index, bool pinned) {
    if (vertex_index >= positions_.size()) return;
    pinned_[vertex_index] = pinned ? 1u : 0u;
    if (pinned) {
        inv_masses_[vertex_index] = 0.0;
        velocities_[vertex_index] = FVector::ZeroVector;
    } else {
        inv_masses_[vertex_index] = (masses_[vertex_index] > 1e-12) ? (1.0 / masses_[vertex_index]) : 0.0;
    }
}

bool FVioTetSoftBody::IsVertexPinned(size_t vertex_index) const {
    if (vertex_index >= pinned_.size()) return false;
    return pinned_[vertex_index] != 0u;
}

void FVioTetSoftBody::SetFloor(double z, double friction, double restitution, bool enabled) {
    floor_z = z;
    floor_friction = FMath::Clamp(friction, 0.0, 2.0);
    floor_restitution = FMath::Clamp(restitution, 0.0, 1.0);
    enable_floor = enabled;
}

void FVioTetSoftBody::ApplyVelocityImpulse(const FVector& dv) {
    for (size_t i = 0; i < velocities_.size(); ++i) {
        if (inv_masses_[i] > 0.0) {
            velocities_[i] += dv;
        }
    }
}

void FVioTetSoftBody::ApplyRadialBlastImpulse(const FVector& origin, double radius, double strength, bool linear_falloff) {
    if (radius <= 1e-6 || std::fabs(strength) <= 1e-12) return;
    const double r2 = radius * radius;
    for (size_t i = 0; i < positions_.size(); ++i) {
        if (inv_masses_[i] <= 0.0) continue;
        const FVector delta = positions_[i] - origin;
        const double d2 = delta.SizeSquared();
        if (d2 > r2) continue;
        const double d = std::sqrt(std::max(d2, 0.0));
        const double falloff = linear_falloff ? FMath::Clamp(1.0 - d / radius, 0.0, 1.0) : 1.0;
        const FVector dir = (d > 1e-5) ? (delta / d) : FVector::UpVector;
        velocities_[i] += dir * (strength * falloff * inv_masses_[i]);
    }
}

void FVioTetSoftBody::SolveNeoHookeanConstraints(FVioTetElement& tet, double inv_dt2) {
    const uint32_t ids[4] = {tet.idx[0], tet.idx[1], tet.idx[2], tet.idx[3]};

    const FVector& x0 = positions_[ids[0]];
    const FVector& x1 = positions_[ids[1]];
    const FVector& x2 = positions_[ids[2]];
    const FVector& x3 = positions_[ids[3]];

    const double Ds[3][3] = {
        {x1.X - x0.X, x2.X - x0.X, x3.X - x0.X},
        {x1.Y - x0.Y, x2.Y - x0.Y, x3.Y - x0.Y},
        {x1.Z - x0.Z, x2.Z - x0.Z, x3.Z - x0.Z}
    };

    double F[3][3];
    Mul3x3(Ds, tet.dm_inv, F);

    // Rows of Dm_inv are shape-function gradients q1, q2, q3; q0 = -(q1 + q2 + q3)
    const FVector q[4] = {
        FVector(-(tet.dm_inv[0][0] + tet.dm_inv[1][0] + tet.dm_inv[2][0]),
                -(tet.dm_inv[0][1] + tet.dm_inv[1][1] + tet.dm_inv[2][1]),
                -(tet.dm_inv[0][2] + tet.dm_inv[1][2] + tet.dm_inv[2][2])),
        FVector(tet.dm_inv[0][0], tet.dm_inv[0][1], tet.dm_inv[0][2]),
        FVector(tet.dm_inv[1][0], tet.dm_inv[1][1], tet.dm_inv[1][2]),
        FVector(tet.dm_inv[2][0], tet.dm_inv[2][1], tet.dm_inv[2][2])
    };

    // 1. Deviatoric constraint: C_D = sqrt(tr(F^T F)), stiffness k_D = 1 / alpha_d = mu * V0
    double frob_sq = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            frob_sq += F[r][c] * F[r][c];
        }
    }
    const double C_D = std::sqrt(frob_sq);
    const double k_D = (tet.alpha_d > 1e-24) ? (1.0 / tet.alpha_d) : 0.0;

    // 2. Hydrostatic constraint: C_H = det(F) - (1 + mu / lambda), stiffness k_H = 1 / alpha_h = lambda * V0
    const FVector f0(F[0][0], F[1][0], F[2][0]);
    const FVector f1(F[0][1], F[1][1], F[2][1]);
    const FVector f2(F[0][2], F[1][2], F[2][2]);

    const FVector c0 = FVector::CrossProduct(f1, f2);
    const FVector c1 = FVector::CrossProduct(f2, f0);
    const FVector c2 = FVector::CrossProduct(f0, f1);

    const double J = FVector::DotProduct(f0, c0);
    const double C_H = J - gamma_;
    const double k_H = (tet.alpha_h > 1e-24) ? (1.0 / tet.alpha_h) : 0.0;

    // Track equivalent XPBD Lagrange multipliers for telemetry/state completeness
    tet.lambda_d = -C_D * k_D / inv_dt2;
    tet.lambda_h = -C_H * k_H / inv_dt2;

    // Exact Stable Neo-Hookean nodal forces + hydrostatic gradient g_H:
    // f_k = -k_D * (F * q_k) - k_H * C_H * (cof(F) * q_k)
    // At rest (F = I, J = 1, C_H = -mu/lambda): -mu*V0*q_k + mu*V0*q_k = 0 identically!
    FVector gH[4];
    FVector rhs[4];
    double D_inv[4] = {0.0, 0.0, 0.0, 0.0};

    for (int k = 0; k < 4; ++k) {
        const FVector Fq(
            F[0][0] * q[k].X + F[0][1] * q[k].Y + F[0][2] * q[k].Z,
            F[1][0] * q[k].X + F[1][1] * q[k].Y + F[1][2] * q[k].Z,
            F[2][0] * q[k].X + F[2][1] * q[k].Y + F[2][2] * q[k].Z
        );
        const FVector Cq(
            c0.X * q[k].X + c1.X * q[k].Y + c2.X * q[k].Z,
            c0.Y * q[k].X + c1.Y * q[k].Y + c2.Y * q[k].Z,
            c0.Z * q[k].X + c1.Z * q[k].Y + c2.Z * q[k].Z
        );
        gH[k] = Cq;

        // Residual for implicit Euler / block-XPBD equilibrium: f_k(x) - impulse_k / h^2
        const FVector f_elastic = -(Fq * k_D + Cq * (k_H * C_H));
        rhs[k] = f_elastic - tet.substep_impulse[k] * inv_dt2;

        const double w = inv_masses_[ids[k]];
        if (w > 0.0) {
            // Gershgorin-safe SPD diagonal bound for exact deviatoric Hessian k_D * (Q * Q^T)
            double q_row_sum = 0.0;
            for (int j = 0; j < 4; ++j) {
                q_row_sum += std::fabs(FVector::DotProduct(q[k], q[j]));
            }
            const double m_over_h2 = masses_[ids[k]] * inv_dt2;
            const double diag_stiff = m_over_h2 + k_D * q_row_sum;
            D_inv[k] = (diag_stiff > 1e-18) ? (1.0 / diag_stiff) : 0.0;
        }
    }

    // Exact Sherman-Morrison inversion of (D + k_H * g_H * g_H^T) * dx = rhs:
    // SPD unconditionally (even for inverted tets with det(F) <= 0!)
    FVector u[4];
    FVector v[4];
    double g_dot_u = 0.0;
    double g_dot_v = 0.0;
    for (int k = 0; k < 4; ++k) {
        u[k] = rhs[k] * D_inv[k];
        v[k] = gH[k] * D_inv[k];
        g_dot_u += FVector::DotProduct(gH[k], u[k]);
        g_dot_v += FVector::DotProduct(gH[k], v[k]);
    }

    const double sm_denom = 1.0 + k_H * g_dot_v;
    const double sm_coeff = (sm_denom > 1e-18) ? ((k_H * g_dot_u) / sm_denom) : 0.0;

    for (int k = 0; k < 4; ++k) {
        if (inv_masses_[ids[k]] <= 0.0) continue;
        const FVector dx = u[k] - v[k] * sm_coeff;
        positions_[ids[k]] += dx;
        tet.substep_impulse[k] += dx * masses_[ids[k]];
    }
}

void FVioTetSoftBody::Step(double dt, int substeps, int solver_iters, const FVector& gravity) {
    if (positions_.empty() || dt <= 0.0) return;

    const int steps = std::max(1, substeps);
    const int iters = std::max(1, solver_iters);
    const double h = dt / static_cast<double>(steps);
    const double inv_h = 1.0 / h;
    const double inv_h2 = inv_h * inv_h;
    const double damp_factor = std::max(0.0, 1.0 - velocity_damping * h);

    pre_vel_z_scratch_.resize(positions_.size());
    floor_pen_scratch_.resize(positions_.size());
    auto& pre_vel_z = pre_vel_z_scratch_;
    auto& floor_penetration = floor_pen_scratch_;

    for (int s = 0; s < steps; ++s) {
        // 1. Predict vertex positions
        for (size_t i = 0; i < positions_.size(); ++i) {
            prev_positions_[i] = positions_[i];
            pre_vel_z[i] = velocities_[i].Z;
            floor_penetration[i] = 0.0;
            if (inv_masses_[i] > 0.0) {
                velocities_[i] = (velocities_[i] + gravity * h) * damp_factor;
                positions_[i] += velocities_[i] * h;
            }
        }

        // 2. Reset XPBD Lagrange multipliers & per-tet substep impulses
        for (auto& tet : tets_) {
            tet.lambda_d = 0.0;
            tet.lambda_h = 0.0;
            for (int k = 0; k < 4; ++k) {
                tet.substep_impulse[k] = FVector::ZeroVector;
            }
        }

        // 3. Gauss-Seidel XPBD Neo-Hookean + floor projection iterations
        for (int it = 0; it < iters; ++it) {
            for (auto& tet : tets_) {
                SolveNeoHookeanConstraints(tet, inv_h2);
            }
            if (enable_floor) {
                for (size_t i = 0; i < positions_.size(); ++i) {
                    if (inv_masses_[i] > 0.0 && positions_[i].Z < floor_z) {
                        floor_penetration[i] += (floor_z - positions_[i].Z);
                        positions_[i].Z = floor_z;
                    }
                }
            }
        }

        // 4. Derive velocities and apply floor friction & restitution
        for (size_t i = 0; i < positions_.size(); ++i) {
            if (inv_masses_[i] <= 0.0) {
                velocities_[i] = FVector::ZeroVector;
                continue;
            }
            velocities_[i] = (positions_[i] - prev_positions_[i]) * inv_h;

            if (enable_floor && floor_penetration[i] > 0.0) {
                // Coulomb-like tangential friction proportional to normal correction
                const double v_tan_sq = velocities_[i].X * velocities_[i].X
                                      + velocities_[i].Y * velocities_[i].Y;
                if (v_tan_sq > 1e-12 && floor_friction > 0.0) {
                    const double v_tan = std::sqrt(v_tan_sq);
                    const double max_dv = floor_friction * floor_penetration[i] * inv_h;
                    const double scale = std::max(0.0, 1.0 - max_dv / v_tan);
                    velocities_[i].X *= scale;
                    velocities_[i].Y *= scale;
                }
                // Restitution on downward impact above rest threshold
                if (pre_vel_z[i] < -25.0 && floor_restitution > 0.0) {
                    const double bounce_z = -floor_restitution * pre_vel_z[i];
                    if (velocities_[i].Z < bounce_z) {
                        velocities_[i].Z = bounce_z;
                    }
                }
            }
        }
    }
}

double FVioTetSoftBody::ComputeTotalVolume() const {
    double vol = 0.0;
    for (const auto& tet : tets_) {
        const FVector e1 = positions_[tet.idx[1]] - positions_[tet.idx[0]];
        const FVector e2 = positions_[tet.idx[2]] - positions_[tet.idx[0]];
        const FVector e3 = positions_[tet.idx[3]] - positions_[tet.idx[0]];
        vol += FVector::DotProduct(FVector::CrossProduct(e1, e2), e3) / 6.0;
    }
    return vol;
}

FVector FVioTetSoftBody::ComputeCenterOfMass() const {
    FVector weighted = FVector::ZeroVector;
    double total_m = 0.0;
    for (size_t i = 0; i < positions_.size(); ++i) {
        const double m = masses_[i];
        weighted += positions_[i] * m;
        total_m += m;
    }
    return (total_m > 1e-12) ? (weighted / total_m) : FVector::ZeroVector;
}

void FVioTetSoftBody::BuildSurfaceMesh(std::vector<GpuVertex>& out_verts,
                                       std::vector<uint32_t>& out_indices) const {
    out_verts.clear();
    out_indices.clear();
    if (surface_tris_.empty() || positions_.empty()) return;

    std::vector<int32_t> vert_remap(positions_.size(), -1);
    std::vector<uint32_t> compact_to_full;
    compact_to_full.reserve(positions_.size());
    out_indices.reserve(surface_tris_.size() * 3u);

    for (const auto& tri : surface_tris_) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t full_idx = tri.v[k];
            if (vert_remap[full_idx] < 0) {
                vert_remap[full_idx] = static_cast<int32_t>(compact_to_full.size());
                compact_to_full.push_back(full_idx);
            }
            out_indices.push_back(static_cast<uint32_t>(vert_remap[full_idx]));
        }
    }

    const size_t n_surf = compact_to_full.size();
    std::vector<FVector> accum_normals(n_surf, FVector::ZeroVector);

    for (size_t t = 0; t < out_indices.size(); t += 3) {
        const uint32_t c0 = out_indices[t];
        const uint32_t c1 = out_indices[t + 1];
        const uint32_t c2 = out_indices[t + 2];
        const FVector& p0 = positions_[compact_to_full[c0]];
        const FVector& p1 = positions_[compact_to_full[c1]];
        const FVector& p2 = positions_[compact_to_full[c2]];
        const FVector face_n = FVector::CrossProduct(p1 - p0, p2 - p0);
        accum_normals[c0] += face_n;
        accum_normals[c1] += face_n;
        accum_normals[c2] += face_n;
    }

    // Compute rest-pose bounds for stable UV projection
    FVector bmin = rest_positions_[compact_to_full[0]];
    FVector bmax = bmin;
    for (uint32_t full_idx : compact_to_full) {
        const FVector& rp = rest_positions_[full_idx];
        bmin.X = std::min(bmin.X, rp.X); bmax.X = std::max(bmax.X, rp.X);
        bmin.Y = std::min(bmin.Y, rp.Y); bmax.Y = std::max(bmax.Y, rp.Y);
        bmin.Z = std::min(bmin.Z, rp.Z); bmax.Z = std::max(bmax.Z, rp.Z);
    }
    const FVector span(std::max(bmax.X - bmin.X, 1e-4),
                       std::max(bmax.Y - bmin.Y, 1e-4),
                       std::max(bmax.Z - bmin.Z, 1e-4));

    out_verts.resize(n_surf);
    for (size_t i = 0; i < n_surf; ++i) {
        const uint32_t full_idx = compact_to_full[i];
        const FVector& p = positions_[full_idx];
        const FVector& rp = rest_positions_[full_idx];
        const FVector n = accum_normals[i].GetSafeNormal(SMALL_NUMBER, FVector::UpVector);

        GpuVertex gv{};
        gv.pos[0] = static_cast<float>(p.X);
        gv.pos[1] = static_cast<float>(p.Y);
        gv.pos[2] = static_cast<float>(p.Z);
        gv.u = static_cast<float>((rp.X - bmin.X) / span.X);
        gv.v = static_cast<float>((rp.Z - bmin.Z) / span.Z);
        gv.normal[0] = PackSNorm16(static_cast<float>(n.X));
        gv.normal[1] = PackSNorm16(static_cast<float>(n.Y));
        gv.normal[2] = PackSNorm16(static_cast<float>(n.Z));
        gv.normal[3] = 0;
        gv.color[0] = surface_color[0];
        gv.color[1] = surface_color[1];
        gv.color[2] = surface_color[2];
        gv.color[3] = surface_color[3];
        out_verts[i] = gv;
    }
}

// ============================================================================
// 3. 4-Wheel Pacejka Magic Formula Tire & Suspension Vehicle Physics
// ============================================================================

FVioVehicleSim::FVioVehicleSim()
    : vehicle_id(Uuid7::New()),
      height_fn([](double, double) { return 0.0; }) {
    // Standard 270 cm wheelbase, 160 cm track width, hardpoints 15 cm below CoM
    wheels_[FL].local_hardpoint = FVector(135.0, -80.0, -15.0);
    wheels_[FL].is_front = true;
    wheels_[FL].is_left = true;
    wheels_[FL].is_steerable = true;
    wheels_[FL].is_driven = false;

    wheels_[FR].local_hardpoint = FVector(135.0, 80.0, -15.0);
    wheels_[FR].is_front = true;
    wheels_[FR].is_left = false;
    wheels_[FR].is_steerable = true;
    wheels_[FR].is_driven = false;

    wheels_[RL].local_hardpoint = FVector(-135.0, -80.0, -15.0);
    wheels_[RL].is_front = false;
    wheels_[RL].is_left = true;
    wheels_[RL].is_steerable = false;
    wheels_[RL].is_driven = true;

    wheels_[RR].local_hardpoint = FVector(-135.0, 80.0, -15.0);
    wheels_[RR].is_front = false;
    wheels_[RR].is_left = false;
    wheels_[RR].is_steerable = false;
    wheels_[RR].is_driven = true;
}

void FVioVehicleSim::SetHeightFunction(std::function<double(double, double)> fn) {
    if (fn) {
        height_fn = std::move(fn);
    } else {
        height_fn = [](double, double) { return 0.0; };
    }
}

void FVioVehicleSim::SetControls(double throttle, double brake, double steer_input, bool handbrake) {
    throttle_input_ = FMath::Clamp(throttle, -1.0, 1.0);
    brake_input_ = FMath::Clamp(brake, 0.0, 1.0);
    steer_input_ = FMath::Clamp(steer_input, -1.0, 1.0);
    handbrake_input_ = handbrake;
}

void FVioVehicleSim::SetDrivetrainBias(double front_bias) {
    front_drive_bias = FMath::Clamp(front_bias, 0.0, 1.0);
    wheels_[FL].is_driven = (front_drive_bias > 1e-4);
    wheels_[FR].is_driven = (front_drive_bias > 1e-4);
    wheels_[RL].is_driven = (front_drive_bias < 1.0 - 1e-4);
    wheels_[RR].is_driven = (front_drive_bias < 1.0 - 1e-4);
}

double FVioVehicleSim::EvaluatePacejka(double slip, double B, double C, double D, double E) {
    const double Bx = B * slip;
    const double inner = Bx - E * (Bx - std::atan(Bx));
    return D * std::sin(C * std::atan(inner));
}

double FVioVehicleSim::EvaluateEngineTorqueNm(double rpm) const {
    const double r = FMath::Clamp(rpm, idle_rpm, redline_rpm);
    // Smooth naturally-aspirated/turbo torque curve peaking near 4200 RPM
    const double peak_rpm = 4200.0;
    double factor = 1.0;
    if (r < peak_rpm) {
        const double t = (r - idle_rpm) / std::max(1.0, peak_rpm - idle_rpm);
        factor = 0.62 + 0.38 * std::sin(t * 0.5 * kPi);
    } else {
        const double t = (r - peak_rpm) / std::max(1.0, redline_rpm - peak_rpm);
        factor = 1.0 - 0.28 * t * t;
    }
    return peak_engine_torque_nm * std::max(0.25, factor);
}

void FVioVehicleSim::UpdateAckermannSteering() {
    const double wheelbase_cm = std::max(10.0, wheels_[FL].local_hardpoint.X - wheels_[RL].local_hardpoint.X);
    const double track_cm = std::max(10.0, wheels_[FR].local_hardpoint.Y - wheels_[FL].local_hardpoint.Y);
    const double nominal = steer_input_ * max_steer_rad;

    if (std::fabs(nominal) < 1e-6) {
        wheels_[FL].steer_angle = 0.0;
        wheels_[FR].steer_angle = 0.0;
        wheels_[RL].steer_angle = 0.0;
        wheels_[RR].steer_angle = 0.0;
        return;
    }

    const double abs_nom = std::fabs(nominal);
    const double R = wheelbase_cm / std::tan(abs_nom);
    const double R_in = std::max(25.0, R - 0.5 * track_cm);
    const double R_out = R + 0.5 * track_cm;

    const double delta_in = std::atan(wheelbase_cm / R_in);
    const double delta_out = std::atan(wheelbase_cm / R_out);

    // Positive steer turns right (+Y): FR is inner wheel, FL is outer wheel
    if (nominal > 0.0) {
        wheels_[FR].steer_angle = delta_in;
        wheels_[FL].steer_angle = delta_out;
    } else {
        wheels_[FL].steer_angle = -delta_in;
        wheels_[FR].steer_angle = -delta_out;
    }
    wheels_[RL].steer_angle = 0.0;
    wheels_[RR].steer_angle = 0.0;
}

void FVioVehicleSim::UpdateTransmission(double h, double forward_speed_mps) {
    if (shift_cooldown_s_ > 0.0) {
        shift_cooldown_s_ = std::max(0.0, shift_cooldown_s_ - h);
    }

    // Reverse / Forward engagement
    if (throttle_input_ < -0.05 && forward_speed_mps < 1.5) {
        current_gear_ = -1;
    } else if (throttle_input_ > 0.05 && current_gear_ <= 0 && forward_speed_mps > -1.5) {
        current_gear_ = 1;
    }

    // Compute average driven wheel angular velocity
    double sum_omega = 0.0;
    int driven_count = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (wheels_[i].is_driven) {
            sum_omega += wheels_[i].angular_velocity;
            ++driven_count;
        }
    }
    const double avg_omega = (driven_count > 0) ? (sum_omega / static_cast<double>(driven_count)) : 0.0;

    double gear_ratio = 0.0;
    if (current_gear_ == -1) {
        gear_ratio = reverse_gear_ratio;
    } else if (current_gear_ >= 1 && current_gear_ <= 6) {
        gear_ratio = forward_gear_ratios[static_cast<size_t>(current_gear_ - 1)];
    }

    const double coupled_rpm = std::fabs(avg_omega * gear_ratio * final_drive_ratio) * (60.0 / (2.0 * kPi));
    const double abs_throttle = std::fabs(throttle_input_);
    double target_rpm = idle_rpm;
    if (current_gear_ == 0) {
        target_rpm = idle_rpm + abs_throttle * (redline_rpm - idle_rpm);
    } else {
        // Torque converter / clutch slip floor at low speed so launch RPM climbs smoothly
        const double slip_floor_rpm = idle_rpm + abs_throttle * 1800.0;
        target_rpm = std::max(coupled_rpm, slip_floor_rpm);
    }
    target_rpm = FMath::Clamp(target_rpm, idle_rpm, redline_rpm);

    const double alpha = FMath::Clamp(h / 0.04, 0.0, 1.0);
    engine_rpm_ += (target_rpm - engine_rpm_) * alpha;
    engine_rpm_ = FMath::Clamp(engine_rpm_, idle_rpm, redline_rpm);

    // Automatic forward gear shifts (1..6)
    if (current_gear_ >= 1 && shift_cooldown_s_ <= 0.0) {
        if (engine_rpm_ >= upshift_rpm && current_gear_ < 6 && throttle_input_ > 0.1) {
            ++current_gear_;
            shift_cooldown_s_ = 0.30;
        } else if (engine_rpm_ <= downshift_rpm && current_gear_ > 1) {
            --current_gear_;
            shift_cooldown_s_ = 0.30;
        }
    }
}

FVector FVioVehicleSim::SampleTerrainNormal(double x_cm, double y_cm) const {
    const double eps = 5.0;
    const double hx1 = height_fn(x_cm + eps, y_cm);
    const double hx0 = height_fn(x_cm - eps, y_cm);
    const double hy1 = height_fn(x_cm, y_cm + eps);
    const double hy0 = height_fn(x_cm, y_cm - eps);
    const double dhdx = (hx1 - hx0) / (2.0 * eps);
    const double dhdy = (hy1 - hy0) / (2.0 * eps);
    return FVector(-dhdx, -dhdy, 1.0).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
}

void FVioVehicleSim::Step(double dt, int substeps) {
    if (dt <= 0.0) return;

    const int steps = std::max(1, substeps);
    const double h = dt / static_cast<double>(steps);
    const double radius_m = wheel_radius_cm * kCmToM;
    const double travel_m = std::max(0.05, suspension_travel_cm * kCmToM);
    const double inv_mass = 1.0 / std::max(mass, 1.0);
    const FVector inv_inertia_local(
        1.0 / std::max(inertia_diag_kgm2.X, 1.0),
        1.0 / std::max(inertia_diag_kgm2.Y, 1.0),
        1.0 / std::max(inertia_diag_kgm2.Z, 1.0)
    );

    UpdateAckermannSteering();

    for (int s = 0; s < steps; ++s) {
        const FVector chassis_fwd = rot.RotateVector(FVector::ForwardVector).GetSafeNormal();
        const FVector chassis_up = rot.RotateVector(FVector::UpVector).GetSafeNormal();
        const FVector vel_mps = vel * kCmToM;
        const double forward_speed_mps = FVector::DotProduct(vel_mps, chassis_fwd);

        UpdateTransmission(h, forward_speed_mps);

        // Compute engine & transmission output torque (N*m at wheels before split)
        double gear_ratio = 0.0;
        if (current_gear_ == -1) {
            gear_ratio = reverse_gear_ratio;
        } else if (current_gear_ >= 1 && current_gear_ <= 6) {
            gear_ratio = forward_gear_ratios[static_cast<size_t>(current_gear_ - 1)];
        }

        const double abs_throttle = std::fabs(throttle_input_);
        double drive_throttle = 0.0;
        if (current_gear_ > 0 && throttle_input_ > 0.0) {
            drive_throttle = throttle_input_;
        } else if (current_gear_ < 0 && throttle_input_ < 0.0) {
            drive_throttle = -throttle_input_;
        }

        double engine_torque_nm = 0.0;
        if (drive_throttle > 0.01) {
            engine_torque_nm = EvaluateEngineTorqueNm(engine_rpm_) * drive_throttle;
        } else if (current_gear_ != 0 && engine_rpm_ > idle_rpm + 50.0) {
            // Engine braking torque when coasting off-throttle
            engine_torque_nm = -0.045 * (engine_rpm_ - idle_rpm);
        }

        const double total_wheel_drive_torque_nm =
            engine_torque_nm * gear_ratio * final_drive_ratio * drivetrain_efficiency;

        // 1. Suspension raycasts for all 4 wheels
        std::array<double, 4> comp_m = {0.0, 0.0, 0.0, 0.0};
        std::array<double, 4> base_susp_force = {0.0, 0.0, 0.0, 0.0};
        std::array<FVector, 4> hardpoint_world;

        for (size_t i = 0; i < 4; ++i) {
            FVioVehicleWheelState& w = wheels_[i];
            hardpoint_world[i] = pos + rot.RotateVector(w.local_hardpoint);

            const double gz = height_fn(hardpoint_world[i].X, hardpoint_world[i].Y);
            const FVector gnorm = SampleTerrainNormal(hardpoint_world[i].X, hardpoint_world[i].Y);
            const double cos_tilt = std::max(0.25, FVector::DotProduct(chassis_up, gnorm));
            const double ray_dist_cm = (hardpoint_world[i].Z - gz) / cos_tilt;
            const double susp_len_cm = ray_dist_cm - wheel_radius_cm;

            w.contact_normal = gnorm;
            w.abs_active = false;
            w.tcs_active = false;

            if (susp_len_cm <= suspension_rest_cm) {
                w.grounded = true;
                const double clamped_len_cm = std::max(4.0, susp_len_cm);
                w.compression_cm = std::max(0.0, suspension_rest_cm - susp_len_cm);
                comp_m[i] = w.compression_cm * kCmToM;
                w.compression = FMath::Clamp(comp_m[i] / travel_m, 0.0, 1.25);

                w.world_center = hardpoint_world[i] - chassis_up * clamped_len_cm;
                w.contact_point = FVector(hardpoint_world[i].X, hardpoint_world[i].Y, gz);

                // Hardpoint velocity along suspension axis for smooth damping
                const FVector r_hp_m = (hardpoint_world[i] - pos) * kCmToM;
                const FVector v_hp_mps = vel_mps + FVector::CrossProduct(ang_vel, r_hp_m);
                const double comp_vel_mps = -FVector::DotProduct(v_hp_mps, chassis_up);

                double f_susp = spring_stiffness_npm * comp_m[i] + damper_rate_nspm * comp_vel_mps;
                // Progressive bump stop near full travel
                if (comp_m[i] > travel_m) {
                    const double over = comp_m[i] - travel_m;
                    f_susp += bump_stop_stiffness_npm * over + damper_rate_nspm * 2.0 * std::max(0.0, comp_vel_mps);
                }
                base_susp_force[i] = f_susp;
            } else {
                w.grounded = false;
                w.compression_cm = 0.0;
                w.compression = 0.0;
                w.normal_force_n = 0.0;
                w.slip_ratio = 0.0;
                w.slip_angle = 0.0;
                w.world_center = hardpoint_world[i] - chassis_up * suspension_rest_cm;
                w.contact_point = w.world_center - chassis_up * wheel_radius_cm;
            }
        }

        // 2. Anti-roll bars (front and rear axles)
        std::array<double, 4> arb_force = {0.0, 0.0, 0.0, 0.0};
        if (wheels_[FL].grounded || wheels_[FR].grounded) {
            const double f_front = front_anti_roll_npm * (comp_m[FL] - comp_m[FR]);
            arb_force[FL] = f_front;
            arb_force[FR] = -f_front;
        }
        if (wheels_[RL].grounded || wheels_[RR].grounded) {
            const double f_rear = rear_anti_roll_npm * (comp_m[RL] - comp_m[RR]);
            arb_force[RL] = f_rear;
            arb_force[RR] = -f_rear;
        }

        // 3. Accumulate gravity + aerodynamic drag & downforce + suspension + Pacejka tire forces
        FVector force_total_n = gravity * (mass * kCmToM);
        FVector torque_total_nm = FVector::ZeroVector;

        const double speed_mps = vel_mps.Size();
        if (speed_mps > 1e-4) {
            const double air_rho = 1.225;
            const double dyn_press = 0.5 * air_rho * speed_mps * speed_mps * frontal_area_m2;
            const FVector drag_n = -vel_mps.GetSafeNormal() * (drag_coeff * dyn_press);
            const FVector downforce_n = -chassis_up * (downforce_coeff * dyn_press);
            force_total_n += drag_n + downforce_n;
        }

        for (size_t i = 0; i < 4; ++i) {
            FVioVehicleWheelState& w = wheels_[i];

            // Drive torque split per wheel (front/rear bias + open differential 50/50 L/R)
            double wheel_drive_share = 0.0;
            if (w.is_driven) {
                wheel_drive_share = w.is_front ? (0.5 * front_drive_bias) : (0.5 * (1.0 - front_drive_bias));
            }
            double tau_drive = total_wheel_drive_torque_nm * wheel_drive_share;

            // Brake bias: 65% front, 35% rear, plus handbrake on rear wheels
            const double brake_bias = w.is_front ? 0.65 : 0.35;
            double tau_brake_max = brake_input_ * max_brake_torque_nm * brake_bias;
            if (!w.is_front && handbrake_input_) {
                tau_brake_max += handbrake_torque_nm;
            }

            if (!w.grounded) {
                // Free-spinning airborne wheel
                const double alpha_w = tau_drive / std::max(wheel_inertia_kgm2, 0.1);
                w.angular_velocity += alpha_w * h;
                if (tau_brake_max > 0.0) {
                    const double max_domega = (tau_brake_max / std::max(wheel_inertia_kgm2, 0.1)) * h;
                    if (std::fabs(w.angular_velocity) <= max_domega) {
                        w.angular_velocity = 0.0;
                    } else {
                        w.angular_velocity -= (w.angular_velocity > 0.0 ? 1.0 : -1.0) * max_domega;
                    }
                }
                w.spin_angle += w.angular_velocity * h;
                continue;
            }

            const double fz = std::max(0.0, base_susp_force[i] + arb_force[i]);
            w.normal_force_n = fz;

            // Suspension normal force applied at hardpoint
            const FVector f_susp_vec = w.contact_normal * fz;
            const FVector r_contact_m = (w.contact_point - pos) * kCmToM;
            force_total_n += f_susp_vec;
            torque_total_nm += FVector::CrossProduct((hardpoint_world[i] - pos) * kCmToM, f_susp_vec);

            // Wheel heading projected onto road plane
            const FQuat steer_q(chassis_up, w.steer_angle);
            FVector w_fwd = steer_q.RotateVector(chassis_fwd);
            w_fwd = (w_fwd - w.contact_normal * FVector::DotProduct(w_fwd, w.contact_normal))
                        .GetSafeNormal(SMALL_NUMBER, chassis_fwd);
            const FVector w_right = FVector::CrossProduct(w.contact_normal, w_fwd)
                                        .GetSafeNormal(SMALL_NUMBER, FVector::RightVector);

            // Contact patch velocity in wheel frame (m/s)
            const FVector v_cp_mps = vel_mps + FVector::CrossProduct(ang_vel, r_contact_m);
            const double v_long = FVector::DotProduct(v_cp_mps, w_fwd);
            const double v_lat = FVector::DotProduct(v_cp_mps, w_right);

            // Longitudinal slip ratio kappa & lateral slip angle alpha
            const double v_wheel = w.angular_velocity * radius_m;
            const double v_denom = std::max(std::fabs(v_long), 1.0);
            const double kappa = FMath::Clamp((v_wheel - v_long) / v_denom, -1.5, 1.5);
            const double alpha_slip = -std::atan2(v_lat, std::max(std::fabs(v_long), 0.75));
            w.slip_ratio = kappa;
            w.slip_angle = alpha_slip;

            // TCS: modulate drive torque when longitudinal drive slip exceeds threshold
            if (tcs_enabled && w.is_driven && abs_throttle > 0.05) {
                const double signed_drive_slip = (current_gear_ >= 0) ? kappa : -kappa;
                if (signed_drive_slip > tcs_slip_threshold) {
                    w.tcs_active = true;
                    const double excess = signed_drive_slip - tcs_slip_threshold;
                    const double cut = FMath::Clamp(1.0 - excess * 4.5, 0.08, 1.0);
                    tau_drive *= cut;
                }
            }

            // ABS: prevent wheel lockup under heavy braking
            if (abs_enabled && brake_input_ > 0.05 && !handbrake_input_ && std::fabs(v_long) > 2.5) {
                const double brake_slip = (v_long >= 0.0) ? -kappa : kappa;
                if (brake_slip > abs_slip_threshold) {
                    w.abs_active = true;
                    const double excess = brake_slip - abs_slip_threshold;
                    const double mod = FMath::Clamp(1.0 - excess * 5.0, 0.05, 1.0);
                    tau_brake_max *= mod;
                }
            }

            // Pacejka Magic Formula pure-slip forces
            const double D_peak = tire_params.mu_peak * fz;
            double fx = EvaluatePacejka(kappa, tire_params.B_long, tire_params.C_long, D_peak, tire_params.E_long);
            double fy = EvaluatePacejka(alpha_slip, tire_params.B_lat, tire_params.C_lat, D_peak, tire_params.E_lat);

            // Combined-slip friction ellipse clamping: (fx/D)^2 + (fy/D)^2 <= 1
            if (D_peak > 1e-6) {
                const double comb = std::hypot(fx, fy);
                if (comb > D_peak) {
                    const double scale = D_peak / comb;
                    fx *= scale;
                    fy *= scale;
                }
            } else {
                fx = 0.0;
                fy = 0.0;
            }

            // Rolling resistance opposing forward motion
            double f_roll = 0.0;
            if (std::fabs(v_long) > 0.05) {
                f_roll = -rolling_resistance * fz * (v_long > 0.0 ? 1.0 : -1.0);
            }

            const FVector tire_force_n = w_fwd * (fx + f_roll) + w_right * fy;
            force_total_n += tire_force_n;
            torque_total_nm += FVector::CrossProduct(r_contact_m, tire_force_n);

            // Wheel spin dynamics
            const double tau_tire = -fx * radius_m;
            const double alpha_w = (tau_drive + tau_tire) / std::max(wheel_inertia_kgm2, 0.1);
            w.angular_velocity += alpha_w * h;

            if (tau_brake_max > 0.0) {
                const double max_domega = (tau_brake_max / std::max(wheel_inertia_kgm2, 0.1)) * h;
                if (std::fabs(w.angular_velocity) <= max_domega) {
                    w.angular_velocity = 0.0;
                } else {
                    w.angular_velocity -= (w.angular_velocity > 0.0 ? 1.0 : -1.0) * max_domega;
                }
            }

            // Clamp wheel spin to realistic range
            w.angular_velocity = FMath::Clamp(w.angular_velocity, -260.0, 260.0);
            w.spin_angle += w.angular_velocity * h;
        }

        // 4. Integrate chassis rigid body (semi-implicit Euler)
        const FVector lin_acc_mps2 = force_total_n * inv_mass;
        vel += lin_acc_mps2 * (kMToCm * h);
        pos += vel * h;

        const FVector ang_vel_local = rot.UnrotateVector(ang_vel);
        const FVector L_world = rot.RotateVector(ang_vel_local * inertia_diag_kgm2);
        const FVector net_torque = torque_total_nm - FVector::CrossProduct(ang_vel, L_world);
        const FVector ang_acc_world = rot.RotateVector(rot.UnrotateVector(net_torque) * inv_inertia_local);
        ang_vel += ang_acc_world * h;
        ang_vel *= std::max(0.0, 1.0 - 0.15 * h); // gentle chassis rotational damping

        const FQuat dq(0.5 * h * ang_vel.X, 0.5 * h * ang_vel.Y, 0.5 * h * ang_vel.Z, 0.0);
        const FQuat drot = dq * rot;
        rot = FQuat(rot.X + drot.X, rot.Y + drot.Y, rot.Z + drot.Z, rot.W + drot.W).GetNormalized();
    }
}

double FVioVehicleSim::SpeedKmh() const {
    return vel.Size() * kCmToM * 3.6;
}

double FVioVehicleSim::ForwardSpeedKmh() const {
    const FVector fwd = rot.RotateVector(FVector::ForwardVector).GetSafeNormal();
    return FVector::DotProduct(vel, fwd) * kCmToM * 3.6;
}

} // namespace ooo
