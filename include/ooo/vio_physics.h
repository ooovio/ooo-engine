#pragma once

#include "ooo/uuid7.h"
#include "ooo/bvh.h"
#include "ue/CoreMinimal.h"

#include <unordered_map>
#include <vector>

namespace ooo {

enum class VioBodyType : uint8_t {
    Static    = 0,
    Kinematic = 1,
    Dynamic   = 2
};

struct VioRigidBody {
    Uuid7 body_id;
    VioBodyType type = VioBodyType::Dynamic;
    CollisionShapeDesc shape;
    FVector position = FVector::ZeroVector;
    FQuat rotation = FQuat::Identity;
    FVector linear_velocity = FVector::ZeroVector;
    FVector angular_velocity = FVector::ZeroVector;
    FVector force_accum = FVector::ZeroVector;
    double mass = 1.0;
    double inv_mass = 1.0;
    double restitution = 0.3;
    double friction = 0.5;
    double linear_damping = 0.01;
    void* user_component = nullptr;
    void* user_actor = nullptr;
};

struct VioDistanceConstraint {
    Uuid7 constraint_id;
    Uuid7 body_a;
    Uuid7 body_b;
    double rest_length = 100.0;
    double stiffness = 0.8;
};

class VioPhysicsWorld {
public:
    FVector Gravity = FVector(0.0, 0.0, -980.0); // cm/s^2 (UE standard)

    Uuid7 AddBody(const VioRigidBody& desc);
    void RemoveBody(const Uuid7& id);
    VioRigidBody* FindBody(const Uuid7& id);
    const VioRigidBody* FindBody(const Uuid7& id) const;

    void AddForce(const Uuid7& id, const FVector& force);
    void AddImpulse(const Uuid7& id, const FVector& impulse);

    Uuid7 AddDistanceConstraint(const Uuid7& body_a, const Uuid7& body_b, double rest_length, double stiffness = 0.8);

    void Step(double dt, const CollisionWorld* static_world = nullptr, int substeps = 2);
    size_t BodyCount() const { return bodies_.size(); }
    const std::unordered_map<Uuid7, VioRigidBody>& Bodies() const { return bodies_; }
    std::unordered_map<Uuid7, VioRigidBody>& Bodies() { return bodies_; }

private:
    std::unordered_map<Uuid7, VioRigidBody> bodies_;
    std::vector<VioDistanceConstraint> constraints_;
};

} // namespace ooo
