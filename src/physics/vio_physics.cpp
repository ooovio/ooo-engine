#include "ooo/vio_physics.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace ooo {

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

    const size_t n_bodies = bodies_.size();
    std::vector<VioRigidBody*> ptrs;
    ptrs.reserve(n_bodies);
    std::unordered_map<Uuid7, size_t> id_to_idx;
    id_to_idx.reserve(n_bodies);
    for (auto& kv : bodies_) {
        id_to_idx[kv.first] = ptrs.size();
        ptrs.push_back(&kv.second);
    }

    // Pre-resolve constraint body pointers once per Step (zero hash lookups inside substep loop)
    struct ResolvedConstraint {
        VioRigidBody* a;
        VioRigidBody* b;
        double rest_length;
        double stiffness;
    };
    std::vector<ResolvedConstraint> resolved_constraints;
    resolved_constraints.reserve(constraints_.size());
    for (const auto& c : constraints_) {
        auto ia = id_to_idx.find(c.body_a);
        auto ib = id_to_idx.find(c.body_b);
        if (ia != id_to_idx.end() && ib != id_to_idx.end()) {
            resolved_constraints.push_back({ptrs[ia->second], ptrs[ib->second], c.rest_length, c.stiffness});
        }
    }

    struct SapEntry {
        double min_v;
        double max_v;
        double rad;
        uint32_t idx;
    };
    std::vector<SapEntry> sap(n_bodies);

    for (int sub = 0; sub < substeps; ++sub) {
        // 1. Symplectic Euler integration + compute axis variance for optimal 1D SAP broadphase
        FVector mean = FVector::ZeroVector;
        FVector m2 = FVector::ZeroVector;
        for (size_t i = 0; i < n_bodies; ++i) {
            auto& b = *ptrs[i];
            if (b.type == VioBodyType::Dynamic) {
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
            const double inv_k = 1.0 / static_cast<double>(i + 1u);
            const FVector delta = b.position - mean;
            mean += delta * inv_k;
            const FVector delta2 = b.position - mean;
            m2.X += delta.X * delta2.X;
            m2.Y += delta.Y * delta2.Y;
            m2.Z += delta.Z * delta2.Z;
        }

        // 2. Dynamic body vs Static CollisionWorld (BVH) contacts
        if (static_world) {
            for (size_t i = 0; i < n_bodies; ++i) {
                auto& b = *ptrs[i];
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

        // 3. Pairwise rigid-body collision via max-variance 1D Sweep-and-Prune (SAP) broadphase + Coulomb friction
        const int axis = (m2.X >= m2.Y && m2.X >= m2.Z) ? 0 : ((m2.Y >= m2.Z) ? 1 : 2);
        for (size_t i = 0; i < n_bodies; ++i) {
            const auto& b = *ptrs[i];
            const double r = HorizontalRadius(b.shape);
            const double c = (axis == 0) ? b.position.X : ((axis == 1) ? b.position.Y : b.position.Z);
            sap[i] = {c - r, c + r, r, static_cast<uint32_t>(i)};
        }
        std::sort(sap.begin(), sap.end(), [](const SapEntry& a, const SapEntry& b) {
            return (a.min_v != b.min_v) ? (a.min_v < b.min_v) : (a.idx < b.idx);
        });

        for (size_t i = 0; i < n_bodies; ++i) {
            const double max_i = sap[i].max_v;
            const double ra = sap[i].rad;
            auto& A = *ptrs[sap[i].idx];
            for (size_t j = i + 1; j < n_bodies; ++j) {
                if (sap[j].min_v > max_i) break;
                auto& B = *ptrs[sap[j].idx];
                if (A.inv_mass == 0.0 && B.inv_mass == 0.0) continue;
                const double rb = sap[j].rad;
                const FVector delta = B.position - A.position;
                const double distSq = delta.SizeSquared();
                const double minDist = ra + rb;
                if (distSq < minDist * minDist) {
                    const double dist = std::sqrt(std::max(distSq, 1e-12));
                    const FVector n = (dist > 1e-6) ? (delta / dist) : FVector::UpVector;
                    const double pen = minDist - dist;
                    const double invSum = A.inv_mass + B.inv_mass;
                    A.position -= n * (pen * (A.inv_mass / invSum));
                    B.position += n * (pen * (B.inv_mass / invSum));

                    const FVector rv = B.linear_velocity - A.linear_velocity;
                    const double velAlongNormal = FVector::DotProduct(rv, n);
                    if (velAlongNormal < 0.0) {
                        const double e = std::max(A.restitution, B.restitution);
                        const double imp = -(1.0 + e) * velAlongNormal / invSum;
                        A.linear_velocity -= n * (imp * A.inv_mass);
                        B.linear_velocity += n * (imp * B.inv_mass);

                        // Pairwise tangential Coulomb friction (geometric mean mu)
                        const FVector rv_post = B.linear_velocity - A.linear_velocity;
                        const FVector vt = rv_post - n * FVector::DotProduct(rv_post, n);
                        const double vt_len = vt.Size();
                        if (vt_len > 1e-6) {
                            const double mu = std::sqrt(std::max(0.0, A.friction * B.friction));
                            const double jt = std::min(vt_len / invSum, mu * std::fabs(imp));
                            const FVector t_dir = vt / vt_len;
                            A.linear_velocity += t_dir * (jt * A.inv_mass);
                            B.linear_velocity -= t_dir * (jt * B.inv_mass);
                        }
                    }
                }
            }
        }

        // 4. Distance constraints (pre-resolved position-based relaxation)
        for (const auto& c : resolved_constraints) {
            const double invSum = c.a->inv_mass + c.b->inv_mass;
            if (invSum <= 0.0) continue;
            const FVector delta = c.b->position - c.a->position;
            const double dist = delta.Size();
            if (dist < 1e-6) continue;
            const double diff = (dist - c.rest_length) * c.stiffness;
            const FVector corr = (delta / dist) * diff;
            c.a->position += corr * (c.a->inv_mass / invSum);
            c.b->position -= corr * (c.b->inv_mass / invSum);
        }
    }

    // Clear per-step force accumulators
    for (size_t i = 0; i < n_bodies; ++i) {
        ptrs[i]->force_accum = FVector::ZeroVector;
    }
}

} // namespace ooo
