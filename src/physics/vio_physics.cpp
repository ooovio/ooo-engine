#include "ooovio/vio_physics.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace ooovio {

static double EffectiveRadius(const CollisionShapeDesc& s) {
    switch (s.kind) {
        case CollisionShapeKind::Sphere:  return s.extent.X;
        case CollisionShapeKind::Capsule: return s.extent.Z; // half-height along Z for vertical support
        case CollisionShapeKind::Box:     return s.extent.Z;
    }
    return 10.0;
}

static double HorizontalRadius(const CollisionShapeDesc& s) {
    switch (s.kind) {
        case CollisionShapeKind::Sphere:  return s.extent.X;
        case CollisionShapeKind::Capsule: return s.extent.X;
        case CollisionShapeKind::Box:     return std::max(s.extent.X, s.extent.Y);
    }
    return 10.0;
}

Uuid7 VioPhysicsWorld::AddBody(const VioRigidBody& desc) {
    VioRigidBody b = desc;
    b.body_id = Uuid7::New();
    if (b.type == VioBodyType::Dynamic && b.mass > 1e-6) {
        b.inv_mass = 1.0 / b.mass;
    } else {
        b.inv_mass = 0.0;
    }
    Uuid7 id = b.body_id;
    bodies_[id] = b;
    return id;
}

void VioPhysicsWorld::RemoveBody(const Uuid7& id) {
    bodies_.erase(id);
}

VioRigidBody* VioPhysicsWorld::FindBody(const Uuid7& id) {
    auto it = bodies_.find(id);
    return it != bodies_.end() ? &it->second : nullptr;
}

const VioRigidBody* VioPhysicsWorld::FindBody(const Uuid7& id) const {
    auto it = bodies_.find(id);
    return it != bodies_.end() ? &it->second : nullptr;
}

void VioPhysicsWorld::AddForce(const Uuid7& id, const FVector& force) {
    if (auto* b = FindBody(id); b && b->type == VioBodyType::Dynamic) {
        b->force_accum += force;
    }
}

void VioPhysicsWorld::AddImpulse(const Uuid7& id, const FVector& impulse) {
    if (auto* b = FindBody(id); b && b->type == VioBodyType::Dynamic) {
        b->linear_velocity += impulse * b->inv_mass;
    }
}

Uuid7 VioPhysicsWorld::AddDistanceConstraint(const Uuid7& body_a, const Uuid7& body_b, double rest_length, double stiffness) {
    VioDistanceConstraint c;
    c.constraint_id = Uuid7::New();
    c.body_a = body_a;
    c.body_b = body_b;
    c.rest_length = rest_length;
    c.stiffness = FMath::Clamp(stiffness, 0.0, 1.0);
    constraints_.push_back(c);
    return c.constraint_id;
}

void VioPhysicsWorld::Step(double dt, const CollisionWorld* static_world, int substeps) {
    if (dt <= 0.0 || bodies_.empty()) return;
    substeps = std::max(1, substeps);
    const double h = dt / static_cast<double>(substeps);
    static const std::unordered_set<const void*> kEmpty;

    std::vector<Uuid7> ids;
    ids.reserve(bodies_.size());
    for (const auto& kv : bodies_) ids.push_back(kv.first);

    for (int sub = 0; sub < substeps; ++sub) {
        // 1. Symplectic Euler integration
        for (const auto& id : ids) {
            auto& b = bodies_[id];
            if (b.type != VioBodyType::Dynamic) continue;
            FVector acc = Gravity + b.force_accum * b.inv_mass;
            b.linear_velocity += acc * h;
            b.linear_velocity *= std::max(0.0, 1.0 - b.linear_damping * h);
            b.position += b.linear_velocity * h;
            if (!b.angular_velocity.IsNearlyZero(1e-6)) {
                double ang = b.angular_velocity.Size() * h;
                FQuat dq(b.angular_velocity.GetSafeNormal(), ang);
                b.rotation = (dq * b.rotation).GetNormalized();
            }
        }

        // 2. Dynamic body vs Static CollisionWorld (BVH) contacts
        if (static_world) {
            for (const auto& id : ids) {
                auto& b = bodies_[id];
                if (b.type != VioBodyType::Dynamic) continue;
                double halfZ = EffectiveRadius(b.shape);
                BVHRayHit hit;
                if (static_world->LineTraceSingle(b.position + FVector(0, 0, halfZ * 0.5),
                                                  b.position - FVector(0, 0, halfZ + 2.0),
                                                  0xFFFFFFFFu, kEmpty, kEmpty, hit) && hit.hit) {
                    double targetZ = hit.impact_point.Z + halfZ;
                    if (b.position.Z < targetZ) {
                        b.position.Z = targetZ;
                        FVector n = hit.impact_normal.GetSafeNormal(1e-6, FVector::UpVector);
                        double vn = FVector::DotProduct(b.linear_velocity, n);
                        if (vn < 0.0) {
                            double j = -(1.0 + b.restitution) * vn;
                            b.linear_velocity += n * j;
                            // Tangential Coulomb friction
                            FVector vt = b.linear_velocity - n * FVector::DotProduct(b.linear_velocity, n);
                            double vt_len = vt.Size();
                            if (vt_len > 1e-6) {
                                double jt = std::min(vt_len, b.friction * std::fabs(j));
                                b.linear_velocity -= (vt / vt_len) * jt;
                            }
                        }
                    }
                }
            }
        }

        // 3. Pairwise dynamic/static rigid-body sphere/bounding collision & impulse resolution
        for (size_t i = 0; i < ids.size(); ++i) {
            auto& A = bodies_[ids[i]];
            for (size_t j = i + 1; j < ids.size(); ++j) {
                auto& B = bodies_[ids[j]];
                if (A.inv_mass == 0.0 && B.inv_mass == 0.0) continue;
                double ra = HorizontalRadius(A.shape);
                double rb = HorizontalRadius(B.shape);
                FVector delta = B.position - A.position;
                double distSq = delta.SizeSquared();
                double minDist = ra + rb;
                if (distSq < minDist * minDist) {
                    double dist = std::sqrt(std::max(distSq, 1e-12));
                    FVector n = (dist > 1e-6) ? (delta / dist) : FVector::UpVector;
                    double pen = minDist - dist;
                    double invSum = A.inv_mass + B.inv_mass;
                    A.position -= n * (pen * (A.inv_mass / invSum));
                    B.position += n * (pen * (B.inv_mass / invSum));

                    FVector rv = B.linear_velocity - A.linear_velocity;
                    double velAlongNormal = FVector::DotProduct(rv, n);
                    if (velAlongNormal < 0.0) {
                        double e = std::min(A.restitution, B.restitution);
                        double imp = -(1.0 + e) * velAlongNormal / invSum;
                        A.linear_velocity -= n * (imp * A.inv_mass);
                        B.linear_velocity += n * (imp * B.inv_mass);
                    }
                }
            }
        }

        // 4. Distance constraints (position-based relaxation)
        for (const auto& c : constraints_) {
            auto* A = FindBody(c.body_a);
            auto* B = FindBody(c.body_b);
            if (!A || !B) continue;
            double invSum = A->inv_mass + B->inv_mass;
            if (invSum <= 0.0) continue;
            FVector delta = B->position - A->position;
            double dist = delta.Size();
            if (dist < 1e-6) continue;
            double diff = (dist - c.rest_length) * c.stiffness;
            FVector corr = (delta / dist) * diff;
            A->position += corr * (A->inv_mass / invSum);
            B->position -= corr * (B->inv_mass / invSum);
        }
    }

    // Clear per-step force accumulators
    for (const auto& id : ids) {
        bodies_[id].force_accum = FVector::ZeroVector;
    }
}

} // namespace ooovio
