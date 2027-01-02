#pragma once

#include "ooo/bvh.h"
#include "ooo/uuid7.h"
#include "ooo/vio_physics.h"
#include "ooo/vio_physics_advanced.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/SkeletalMesh.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ooo {

enum class EVioJointType : uint8_t {
    BallSocket = 0,
    Hinge      = 1,
    Prismatic  = 2,
    ConeTwist  = 3,
    Fixed      = 4,
    Distance   = 5
};

struct FVioJointDesc {
    Uuid7 joint_id;
    EVioJointType type = EVioJointType::BallSocket;
    Uuid7 body_a;
    Uuid7 body_b;
    FVector local_anchor_a = FVector::ZeroVector;
    FVector local_anchor_b = FVector::ZeroVector;
    FVector local_axis_a = FVector::UpVector;
    FVector local_axis_b = FVector::UpVector;
    bool enable_limits = false;
    double limit_min = 0.0;
    double limit_max = 0.0;
    double swing_limit_rad = 0.7853981633974483; // 45 deg
    double twist_limit_rad = 0.5235987755982988; // 30 deg
    bool enable_motor = false;
    double motor_target_vel = 0.0;
    double motor_max_torque = 1.0e7;
    FQuat target_rel_rot = FQuat::Identity;
    double motor_stiffness = 0.0;
    double motor_damping = 0.0;
    double stiffness = 1.0;
    double damping = 0.1;

    FVioJointDesc() : joint_id(Uuid7::New()) {}
};

struct FVioArticulatedBody {
    Uuid7 body_id;
    Uuid7 ragdoll_group_id = Uuid7::Nil(); // Bodies sharing a non-nil ragdoll group skip intra-ragdoll self-collision
    VioBodyType type = VioBodyType::Dynamic;
    FVioColliderShape shape;
    FVector position = FVector::ZeroVector;
    FQuat rotation = FQuat::Identity;
    FVector linear_velocity = FVector::ZeroVector;
    FVector angular_velocity = FVector::ZeroVector;
    FVector force_accum = FVector::ZeroVector;
    FVector torque_accum = FVector::ZeroVector;
    double mass = 1.0;
    double inv_mass = 1.0;
    FVector local_inv_inertia = FVector::ZeroVector; // Auto-computed from shape & mass if zero
    double restitution = 0.2;
    double friction = 0.5;
    bool enable_ccd = false;
    double linear_damping = 0.02;
    double angular_damping = 0.05;
    bool is_sleeping = false;
    double sleep_timer = 0.0;
    double sleep_linear_thresh = 8.0;   // cm/s
    double sleep_angular_thresh = 0.15; // rad/s
    double sleep_delay_s = 0.45;        // seconds calm before sleeping

    FVioArticulatedBody() : body_id(Uuid7::New()) {}

    FTransform GetTransform() const { return FTransform(rotation, position, FVector::OneVector); }
    FVector InvInertiaWorld(const FVector& v) const;
};

struct VioArticulatedWorldStats {
    uint32_t total_islands = 0;
    uint32_t active_islands = 0;
    uint32_t sleeping_islands = 0;
    uint32_t sleeping_bodies = 0;
    uint32_t warm_started_contacts = 0;
    double parallel_solve_ms = 0.0;
};

class VioArticulatedWorld {
public:
    FVector Gravity = FVector(0.0, 0.0, -980.0); // cm/s^2

    Uuid7 AddBody(const FVioArticulatedBody& desc);
    void RemoveBody(const Uuid7& id);
    FVioArticulatedBody* FindBody(const Uuid7& id);
    const FVioArticulatedBody* FindBody(const Uuid7& id) const;

    Uuid7 AddJoint(const FVioJointDesc& desc);
    void RemoveJoint(const Uuid7& joint_id);
    FVioJointDesc* FindJoint(const Uuid7& joint_id);
    const FVioJointDesc* FindJoint(const Uuid7& joint_id) const;

    void ApplyForce(const Uuid7& id, const FVector& force);
    void ApplyTorque(const Uuid7& id, const FVector& torque);
    void ApplyImpulse(const Uuid7& id, const FVector& impulse, const FVector& world_point = FVector::ZeroVector,
                      bool at_center = true);
    void WakeBody(const Uuid7& id);

    void Step(double dt, const CollisionWorld* static_world = nullptr, int substeps = 4, int solver_iters = 8);

    void SetSleepingEnabled(bool enabled) { sleeping_enabled_ = enabled; }
    bool IsSleepingEnabled() const { return sleeping_enabled_; }
    VioArticulatedWorldStats GetLastStepStats() const { return last_stats_; }

    size_t BodyCount() const { return bodies_.size(); }
    size_t JointCount() const { return joints_.size(); }
    const std::unordered_map<Uuid7, FVioArticulatedBody>& Bodies() const { return bodies_; }
    std::unordered_map<Uuid7, FVioArticulatedBody>& Bodies() { return bodies_; }
    void DisableCollisionPair(const Uuid7& a, const Uuid7& b);
    bool IsCollisionDisabled(const Uuid7& a, const Uuid7& b) const;
    size_t ActiveManifoldCount() const { return manifold_cache_.size(); }

private:
    struct FVioManifoldPoint {
        FVector local_a = FVector::ZeroVector;
        FVector local_b = FVector::ZeroVector;
        FVector normal = FVector::UpVector;
        double normal_impulse = 0.0;
        double tangent_impulse = 0.0;
        uint32_t age = 0;
    };
    struct FVioContactManifoldEntry {
        Uuid7 id_a;
        Uuid7 id_b;
        std::vector<FVioManifoldPoint> points; // up to 4 persistent contact points
    };
    struct UuidPairKey {
        Uuid7 a;
        Uuid7 b;
        bool operator==(const UuidPairKey& o) const { return a == o.a && b == o.b; }
    };
    struct UuidPairHash {
        size_t operator()(const UuidPairKey& k) const noexcept {
            size_t h1 = std::hash<Uuid7>{}(k.a);
            size_t h2 = std::hash<Uuid7>{}(k.b);
            return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
        }
    };
    static UuidPairKey MakeCanonicalPair(const Uuid7& x, const Uuid7& y) {
        return (x < y) ? UuidPairKey{x, y} : UuidPairKey{y, x};
    }

    struct JointRuntime {
        FVioJointDesc desc;
        FQuat ref_rel_rot = FQuat::Identity;
        FVector local_perp_a = FVector::ForwardVector;
        FVector local_perp_b = FVector::ForwardVector;
        double rest_distance = 0.0;
    };

    bool AreDirectlyJoined(const Uuid7& a, const Uuid7& b) const;

    std::unordered_map<Uuid7, FVioArticulatedBody> bodies_;
    std::unordered_map<Uuid7, JointRuntime> joints_;
    std::unordered_map<UuidPairKey, FVioContactManifoldEntry, UuidPairHash> manifold_cache_;
    std::unordered_map<UuidPairKey, bool, UuidPairHash> disabled_pairs_;
    bool sleeping_enabled_ = true;
    VioArticulatedWorldStats last_stats_{};
};

struct FVioRagdollHandle {
    Uuid7 ragdoll_id;
    std::unordered_map<int32, Uuid7> bone_to_body;
    std::vector<Uuid7> joint_ids;

    FVioRagdollHandle() : ragdoll_id(Uuid7::New()) {}
};

FVioRagdollHandle CreateRagdollFromSkeleton(VioArticulatedWorld& world,
                                            const FReferenceSkeleton& ref_skel,
                                            const FTransform& root_xf);

} // namespace ooo
