#pragma once

#include "ooo/rhi.h"
#include "ooo/uuid7.h"
#include "ue/CoreMinimal.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace ooo {

// ============================================================================
// 1. Reduced-Coordinate 6D Spatial-Vector Featherstone ABA Articulations
// ============================================================================

// 6D spatial vector: top 3 components = angular (omega / torque),
// bottom 3 components = linear (v_origin / force).
struct SpatialVec6 {
    double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    SpatialVec6() = default;
    SpatialVec6(const FVector& ang, const FVector& lin) {
        v[0] = ang.X; v[1] = ang.Y; v[2] = ang.Z;
        v[3] = lin.X; v[4] = lin.Y; v[5] = lin.Z;
    }
    SpatialVec6(double a0, double a1, double a2, double l0, double l1, double l2) {
        v[0] = a0; v[1] = a1; v[2] = a2;
        v[3] = l0; v[4] = l1; v[5] = l2;
    }

    static SpatialVec6 Zero() { return SpatialVec6(); }

    FVector Angular() const { return FVector(v[0], v[1], v[2]); }
    FVector Linear() const { return FVector(v[3], v[4], v[5]); }

    double& operator[](int idx) { return v[idx]; }
    double operator[](int idx) const { return v[idx]; }

    SpatialVec6 operator+(const SpatialVec6& o) const {
        return SpatialVec6(v[0] + o.v[0], v[1] + o.v[1], v[2] + o.v[2],
                           v[3] + o.v[3], v[4] + o.v[4], v[5] + o.v[5]);
    }
    SpatialVec6 operator-(const SpatialVec6& o) const {
        return SpatialVec6(v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2],
                           v[3] - o.v[3], v[4] - o.v[4], v[5] - o.v[5]);
    }
    SpatialVec6 operator-() const {
        return SpatialVec6(-v[0], -v[1], -v[2], -v[3], -v[4], -v[5]);
    }
    SpatialVec6 operator*(double s) const {
        return SpatialVec6(v[0] * s, v[1] * s, v[2] * s,
                           v[3] * s, v[4] * s, v[5] * s);
    }
    SpatialVec6& operator+=(const SpatialVec6& o) {
        for (int i = 0; i < 6; ++i) v[i] += o.v[i];
        return *this;
    }
    SpatialVec6& operator-=(const SpatialVec6& o) {
        for (int i = 0; i < 6; ++i) v[i] -= o.v[i];
        return *this;
    }

    static double Dot(const SpatialVec6& a, const SpatialVec6& b) {
        return a.v[0] * b.v[0] + a.v[1] * b.v[1] + a.v[2] * b.v[2]
             + a.v[3] * b.v[3] + a.v[4] * b.v[4] + a.v[5] * b.v[5];
    }

    // Spatial cross product for motion vectors: crm(v) * m
    static SpatialVec6 CrossMotion(const SpatialVec6& v_m, const SpatialVec6& m) {
        const FVector w = v_m.Angular();
        const FVector vl = v_m.Linear();
        const FVector mw = m.Angular();
        const FVector ml = m.Linear();
        return SpatialVec6(
            FVector::CrossProduct(w, mw),
            FVector::CrossProduct(w, ml) + FVector::CrossProduct(vl, mw)
        );
    }

    // Spatial cross product for force vectors: crf(v) * f = -crm(v)^T * f
    static SpatialVec6 CrossForce(const SpatialVec6& v_m, const SpatialVec6& f) {
        const FVector w = v_m.Angular();
        const FVector vl = v_m.Linear();
        const FVector ft = f.Angular();
        const FVector fl = f.Linear();
        return SpatialVec6(
            FVector::CrossProduct(w, ft) + FVector::CrossProduct(vl, fl),
            FVector::CrossProduct(w, fl)
        );
    }
};

inline SpatialVec6 operator*(double s, const SpatialVec6& v) { return v * s; }
inline SpatialVec6 crm(const SpatialVec6& v, const SpatialVec6& m) { return SpatialVec6::CrossMotion(v, m); }
inline SpatialVec6 crf(const SpatialVec6& v, const SpatialVec6& f) { return SpatialVec6::CrossForce(v, f); }

// 6x6 spatial matrix (inertia tensors, Plucker transforms, articulated inertias)
struct SpatialMat6 {
    double m[6][6] = {};

    SpatialMat6() = default;

    static SpatialMat6 Zero() { return SpatialMat6(); }
    static SpatialMat6 Identity() {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i) out.m[i][i] = 1.0;
        return out;
    }

    static SpatialMat6 OuterProduct(const SpatialVec6& a, const SpatialVec6& b) {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                out.m[i][j] = a.v[i] * b.v[j];
            }
        }
        return out;
    }

    // Rigid-body spatial inertia expressed at joint frame origin given CoM offset c and
    // diagonal rotational inertia tensor at CoM (in kg*cm^2).
    static SpatialMat6 SpatialInertia(double mass, const FVector& com, const FVector& inertia_diag);

    // Explicit 6x6 motion/force cross-product operator matrices crm(v) and crf(v)
    static SpatialMat6 CrmMatrix(const SpatialVec6& v);
    static SpatialMat6 CrfMatrix(const SpatialVec6& v);

    SpatialMat6 Transpose() const {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                out.m[i][j] = m[j][i];
            }
        }
        return out;
    }

    SpatialMat6 operator+(const SpatialMat6& o) const {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                out.m[i][j] = m[i][j] + o.m[i][j];
        return out;
    }
    SpatialMat6 operator-(const SpatialMat6& o) const {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                out.m[i][j] = m[i][j] - o.m[i][j];
        return out;
    }
    SpatialMat6& operator+=(const SpatialMat6& o) {
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                m[i][j] += o.m[i][j];
        return *this;
    }
    SpatialMat6 operator*(double s) const {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                out.m[i][j] = m[i][j] * s;
        return out;
    }
    SpatialVec6 operator*(const SpatialVec6& x) const {
        SpatialVec6 out;
        for (int i = 0; i < 6; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 6; ++j) sum += m[i][j] * x.v[j];
            out.v[i] = sum;
        }
        return out;
    }
    SpatialMat6 operator*(const SpatialMat6& o) const {
        SpatialMat6 out;
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < 6; ++k) {
                const double aik = m[i][k];
                if (aik == 0.0) continue;
                for (int j = 0; j < 6; ++j) {
                    out.m[i][j] += aik * o.m[k][j];
                }
            }
        }
        return out;
    }
};

// Plucker spatial coordinate transform ^child X_parent:
// E rotates vectors from parent frame into child frame;
// r is the translation from parent origin to child origin expressed in parent frame.
struct PluckerTransform {
    FQuat E = FQuat::Identity;
    FVector r = FVector::ZeroVector;

    PluckerTransform() = default;
    PluckerTransform(const FQuat& in_E, const FVector& in_r) : E(in_E), r(in_r) {}

    static PluckerTransform FromParentToChild(const FVector& parent_to_child,
                                              const FQuat& child_rot_in_parent) {
        return PluckerTransform(child_rot_in_parent.Inverse().GetNormalized(), parent_to_child);
    }

    // ^child X_parent * v_parent
    SpatialVec6 ApplyMotion(const SpatialVec6& v_parent) const {
        const FVector w = v_parent.Angular();
        const FVector v = v_parent.Linear();
        return SpatialVec6(
            E.RotateVector(w),
            E.RotateVector(v - FVector::CrossProduct(r, w))
        );
    }

    // ^parent X_child * v_child
    SpatialVec6 ApplyMotionInverse(const SpatialVec6& v_child) const {
        const FVector w = E.UnrotateVector(v_child.Angular());
        const FVector v = E.UnrotateVector(v_child.Linear()) + FVector::CrossProduct(r, w);
        return SpatialVec6(w, v);
    }

    // ^parent X_child^* * f_child = (^child X_parent)^T * f_child
    SpatialVec6 ApplyForceToParent(const SpatialVec6& f_child) const {
        const FVector tau_p = E.UnrotateVector(f_child.Angular());
        const FVector f_p = E.UnrotateVector(f_child.Linear());
        return SpatialVec6(tau_p + FVector::CrossProduct(r, f_p), f_p);
    }

    SpatialMat6 ToMotionMatrix() const;
    SpatialMat6 ToForceToParentMatrix() const { return ToMotionMatrix().Transpose(); }
    SpatialMat6 TransformInertiaToParent(const SpatialMat6& I_child) const;
};

struct FVioArticulatedLink {
    Uuid7 link_id;
    int parent_index = -1;
    double mass = 1.0;
    FVector inertia_diag = FVector(10.0, 10.0, 10.0);
    FVector parent_to_joint = FVector::ZeroVector;
    FVector joint_to_com = FVector::ZeroVector;
    FVector joint_axis = FVector(0.0, 1.0, 0.0);
    double q = 0.0;
    double qd = 0.0;
    double qdd = 0.0;
    double tau = 0.0;
    double damping = 0.02;
    double stiffness = 0.0;
    double q_min = -3.14159;
    double q_max = 3.14159;
    FVector world_pos = FVector::ZeroVector;
    FQuat world_rot = FQuat::Identity;

    FVioArticulatedLink() : link_id(Uuid7::New()) {}
};

class FVioFeatherstoneChain {
public:
    Uuid7 chain_id;
    FTransform root_transform = FTransform::Identity;

    FVioFeatherstoneChain() : chain_id(Uuid7::New()) {}

    size_t AddLink(const FVioArticulatedLink& desc);
    void Clear() { links_.clear(); }

    // 3-pass Featherstone ABA + RK4 substeps + joint limits + FK update
    void Step(double dt, int substeps, const FVector& gravity = FVector(0.0, 0.0, -980.0));
    void Step(double dt, const FVector& gravity);
    void Step(double dt);

    // Evaluates 3-pass Featherstone ABA forward dynamics for a given (q, qd) state
    void ComputeAccelerations(const std::vector<double>& q_state,
                              const std::vector<double>& qd_state,
                              const FVector& gravity,
                              std::vector<double>& out_qdd) const;

    void UpdateForwardKinematics();

    // Maximum kinematic joint-anchor discrepancy across all parent-child joints (cm).
    // Guaranteed near machine epsilon (< 1e-4 cm) in reduced coordinates even at 100:1 mass ratios.
    double ComputeJointDriftCm() const;

    // Total mechanical energy T + V (+ joint spring potential) in kg*cm^2/s^2
    double ComputeTotalEnergy(double gravity_z = -980.0) const;

    FTransform GetLinkWorldTransform(size_t idx) const;
    FVector GetJointWorldPosition(size_t idx) const;

    size_t LinkCount() const { return links_.size(); }
    const std::vector<FVioArticulatedLink>& Links() const { return links_; }
    std::vector<FVioArticulatedLink>& Links() { return links_; }

    FVioArticulatedLink* FindLinkById(const Uuid7& id);
    const FVioArticulatedLink* FindLinkById(const Uuid7& id) const;

private:
    std::vector<FVioArticulatedLink> links_;
};

// ============================================================================
// 2. XPBD Neo-Hookean Tetrahedral FEM Soft Bodies
// ============================================================================

struct FVioTetElement {
    uint32_t idx[4] = {0, 0, 0, 0};
    double dm_inv[3][3] = {};
    double rest_volume = 0.0;
    double alpha_d = 0.0; // deviatoric compliance: 1 / (mu * V0)
    double alpha_h = 0.0; // hydrostatic compliance: 1 / (lambda * V0)
    double lambda_d = 0.0;
    double lambda_h = 0.0;
    FVector substep_impulse[4] = {
        FVector::ZeroVector, FVector::ZeroVector, FVector::ZeroVector, FVector::ZeroVector
    };
};

struct FVioSurfaceTri {
    uint32_t v[3] = {0, 0, 0};
};

class FVioTetSoftBody {
public:
    Uuid7 body_id;
    bool enable_floor = true;
    double floor_z = 0.0;
    double floor_friction = 0.5;
    double floor_restitution = 0.25;
    double velocity_damping = 0.08;
    uint8_t surface_color[4] = {225, 225, 235, 255};

    FVioTetSoftBody() : body_id(Uuid7::New()) {}

    // Generates a conforming 5-tet-per-hex box lattice with alternating cell parity.
    void CreateBoxLattice(const FVector& origin,
                          const FVector& half_extents,
                          int nx, int ny, int nz,
                          double total_mass,
                          double youngs_modulus = 2.5e5,
                          double poisson_ratio = 0.38);

    void PinVertex(size_t vertex_index, bool pinned = true);
    bool IsVertexPinned(size_t vertex_index) const;

    void SetFloor(double z, double friction = 0.5, double restitution = 0.25, bool enabled = true);
    void ApplyVelocityImpulse(const FVector& dv);
    void ApplyRadialBlastImpulse(const FVector& origin, double radius, double strength, bool linear_falloff = true);

    void Step(double dt,
              int substeps = 6,
              int solver_iters = 4,
              const FVector& gravity = FVector(0.0, 0.0, -980.0));

    double ComputeTotalVolume() const;
    double RestVolume() const { return rest_volume_; }
    FVector ComputeCenterOfMass() const;

    // Extracts boundary surface faces with smooth area-weighted normals packed as SNorm16 GpuVertex.
    void BuildSurfaceMesh(std::vector<GpuVertex>& out_verts,
                          std::vector<uint32_t>& out_indices) const;

    size_t VertexCount() const { return positions_.size(); }
    size_t TetCount() const { return tets_.size(); }
    size_t SurfaceTriangleCount() const { return surface_tris_.size(); }

    const std::vector<FVector>& Positions() const { return positions_; }
    std::vector<FVector>& Positions() { return positions_; }
    const std::vector<FVector>& Velocities() const { return velocities_; }
    std::vector<FVector>& Velocities() { return velocities_; }
    const std::vector<FVioTetElement>& Tets() const { return tets_; }

    double LameMu() const { return mu_; }
    double LameLambda() const { return lambda_; }

private:
    void ExtractBoundarySurface();
    void SolveNeoHookeanConstraints(FVioTetElement& tet, double inv_dt2);

    std::vector<FVector> positions_;
    std::vector<FVector> prev_positions_;
    std::vector<FVector> rest_positions_;
    std::vector<FVector> velocities_;
    std::vector<double> masses_;
    std::vector<double> inv_masses_;
    std::vector<double> pre_vel_z_scratch_;
    std::vector<double> floor_pen_scratch_;
    std::vector<uint8_t> pinned_;
    std::vector<FVioTetElement> tets_;
    std::vector<FVioSurfaceTri> surface_tris_;
    double mu_ = 0.0;
    double lambda_ = 0.0;
    double gamma_ = 1.0; // 1 + mu / lambda
    double rest_volume_ = 0.0;
};

// ============================================================================
// 3. 4-Wheel Pacejka Magic Formula Tire & Suspension Vehicle Physics
// ============================================================================

struct FVioPacejkaParams {
    double B_long = 10.0;
    double C_long = 1.9;
    double E_long = 0.97;
    double B_lat = 9.0;
    double C_lat = 1.65;
    double E_lat = 0.5;
    double mu_peak = 1.15;
};

struct FVioVehicleWheelState {
    Uuid7 wheel_id;
    FVector local_hardpoint = FVector::ZeroVector; // cm, chassis local
    bool is_front = false;
    bool is_left = false;
    bool is_steerable = false;
    bool is_driven = false;

    double compression = 0.0;      // normalized [0, 1]
    double compression_cm = 0.0;   // cm compressed from rest length
    double normal_force_n = 0.0;   // vertical normal load (N)
    double slip_ratio = 0.0;       // longitudinal slip kappa
    double slip_angle = 0.0;       // lateral slip angle alpha (rad)
    double spin_angle = 0.0;       // accumulated wheel roll angle (rad)
    double angular_velocity = 0.0; // wheel angular speed omega (rad/s)
    double steer_angle = 0.0;      // Ackermann steer angle (rad)
    FVector contact_point = FVector::ZeroVector; // world cm
    FVector contact_normal = FVector::UpVector;  // world unit normal
    FVector world_center = FVector::ZeroVector;  // wheel hub world cm
    bool grounded = false;
    bool abs_active = false;
    bool tcs_active = false;

    FVioVehicleWheelState() : wheel_id(Uuid7::New()) {}
};

class FVioVehicleSim {
public:
    enum WheelIndex : size_t {
        FL = 0,
        FR = 1,
        RL = 2,
        RR = 3
    };

    Uuid7 vehicle_id;

    // Chassis rigid-body state (UE cm, cm/s, rad/s, Z-up, X-forward, Y-right)
    FVector pos = FVector(0.0, 0.0, 75.0);
    FQuat rot = FQuat::Identity;
    FVector vel = FVector::ZeroVector;
    FVector ang_vel = FVector::ZeroVector;
    double mass = 1450.0; // kg
    FVector inertia_diag_kgm2 = FVector(620.0, 2450.0, 2750.0);
    FVector gravity = FVector(0.0, 0.0, -980.0);

    // Suspension, steering & tire configuration
    double wheel_radius_cm = 34.0;
    double suspension_rest_cm = 36.0;
    double suspension_travel_cm = 22.0;
    double spring_stiffness_npm = 36000.0;
    double damper_rate_nspm = 4200.0;
    double bump_stop_stiffness_npm = 220000.0;
    double front_anti_roll_npm = 18000.0;
    double rear_anti_roll_npm = 15000.0;
    double max_steer_rad = 0.5585053606; // 32 deg
    double wheel_inertia_kgm2 = 1.25;
    double max_brake_torque_nm = 3200.0;
    double handbrake_torque_nm = 4200.0;
    double drag_coeff = 0.32;
    double frontal_area_m2 = 2.25;
    double downforce_coeff = 0.25;
    double rolling_resistance = 0.015;
    FVioPacejkaParams tire_params{};

    // Engine & 6-speed + Reverse automatic transmission
    std::array<double, 6> forward_gear_ratios = {3.60, 2.25, 1.55, 1.15, 0.90, 0.72};
    double reverse_gear_ratio = -3.20;
    double final_drive_ratio = 3.70;
    double idle_rpm = 900.0;
    double redline_rpm = 7000.0;
    double upshift_rpm = 6000.0;
    double downshift_rpm = 2200.0;
    double peak_engine_torque_nm = 420.0;
    double drivetrain_efficiency = 0.88;
    double front_drive_bias = 0.0; // 0 = RWD, 0.5 = AWD, 1 = FWD

    // Active safety electronics
    bool abs_enabled = true;
    bool tcs_enabled = true;
    double abs_slip_threshold = 0.16;
    double tcs_slip_threshold = 0.16;

    // Terrain height query (world X cm, world Y cm) -> world Z cm
    std::function<double(double, double)> height_fn;

    FVioVehicleSim();

    void SetHeightFunction(std::function<double(double, double)> fn);
    void SetControls(double throttle, double brake, double steer_input, bool handbrake = false);
    void SetAbsEnabled(bool enabled) { abs_enabled = enabled; }
    void SetTcsEnabled(bool enabled) { tcs_enabled = enabled; }
    void SetDrivetrainBias(double front_bias);

    void Step(double dt, int substeps = 4);

    // Telemetry getters
    double SpeedKmh() const;
    double ForwardSpeedKmh() const;
    double EngineRpm() const { return engine_rpm_; }
    int CurrentGear() const { return current_gear_; }
    const std::array<FVioVehicleWheelState, 4>& WheelStates() const { return wheels_; }
    FTransform GetChassisTransform() const { return FTransform(rot, pos, FVector::OneVector); }

    double EvaluateEngineTorqueNm(double rpm) const;
    static double EvaluatePacejka(double slip, double B, double C, double D, double E);

private:
    void UpdateAckermannSteering();
    void UpdateTransmission(double h, double forward_speed_mps);
    FVector SampleTerrainNormal(double x_cm, double y_cm) const;

    std::array<FVioVehicleWheelState, 4> wheels_;
    double throttle_input_ = 0.0;
    double brake_input_ = 0.0;
    double steer_input_ = 0.0;
    bool handbrake_input_ = false;
    double engine_rpm_ = 900.0;
    int current_gear_ = 1;
    double shift_cooldown_s_ = 0.0;
};

} // namespace ooo
