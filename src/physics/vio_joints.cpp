#include "ooo/vio_joints.h"
#include "ooo/job_system.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <unordered_set>

namespace ooo {

// ============================================================================
// FVioArticulatedBody helpers
// ============================================================================

FVector FVioArticulatedBody::InvInertiaWorld(const FVector& v) const {
    if (type != VioBodyType::Dynamic) return FVector::ZeroVector;
    FVector local_v = rotation.UnrotateVector(v);
    FVector scaled(local_v.X * local_inv_inertia.X,
                   local_v.Y * local_inv_inertia.Y,
                   local_v.Z * local_inv_inertia.Z);
    return rotation.RotateVector(scaled);
}

namespace {

static FVector MakePerpUnit(const FVector& axis) {
    FVector a = axis.GetSafeNormal(1e-12, FVector::UpVector);
    FVector ref = (std::fabs(a.X) < 0.8) ? FVector::ForwardVector : FVector::RightVector;
    return FVector::CrossProduct(a, ref).GetSafeNormal(1e-12, FVector::RightVector);
}

static FQuat IntegrateDeltaRotation(const FQuat& q, const FVector& dtheta) {
    double ang = dtheta.Size();
    if (ang <= 1e-12) return q;
    // Clamp extreme single-iteration correction for stability
    if (ang > 0.5) {
        FQuat dq(dtheta / ang, 0.5);
        return (dq * q).GetNormalized();
    }
    FQuat dq(dtheta / ang, ang);
    return (dq * q).GetNormalized();
}

static double ComplianceFromStiffness(double stiffness) {
    double s = FMath::Clamp(stiffness, 0.0, 1.0);
    if (s >= 0.9999) return 0.0;
    if (s <= 1e-6) return 1.0;
    return (1.0 - s) / (s * 1000.0);
}

// XPBD positional constraint bringing anchor pa on A toward anchor pb on B by vector err (pb - pa)
static void SolvePositionalCorrection(FVioArticulatedBody& A, FVioArticulatedBody& B,
                                      const FVector& ra, const FVector& rb,
                                      const FVector& err, double compliance, double h) {
    double c = err.Size();
    if (c <= 1e-9) return;
    FVector n = err / c;

    double wA = 0.0;
    if (A.type == VioBodyType::Dynamic) {
        FVector rnA = FVector::CrossProduct(ra, n);
        wA = A.inv_mass + FVector::DotProduct(rnA, A.InvInertiaWorld(rnA));
    }
    double wB = 0.0;
    if (B.type == VioBodyType::Dynamic) {
        FVector rnB = FVector::CrossProduct(rb, n);
        wB = B.inv_mass + FVector::DotProduct(rnB, B.InvInertiaWorld(rnB));
    }
    double alpha = compliance / (h * h);
    double denom = wA + wB + alpha;
    if (denom <= 1e-15) return;

    double lambda = c / denom;
    FVector P = n * lambda;

    if (A.type == VioBodyType::Dynamic) {
        A.position += P * A.inv_mass;
        A.rotation = IntegrateDeltaRotation(A.rotation, A.InvInertiaWorld(FVector::CrossProduct(ra, P)));
    }
    if (B.type == VioBodyType::Dynamic) {
        B.position -= P * B.inv_mass;
        B.rotation = IntegrateDeltaRotation(B.rotation, -B.InvInertiaWorld(FVector::CrossProduct(rb, P)));
    }
}

// XPBD angular constraint rotating A by +dtheta_A and B by -dtheta_B along unit axis
static void SolveAngularCorrection(FVioArticulatedBody& A, FVioArticulatedBody& B,
                                   const FVector& axis, double angle_err,
                                   double compliance, double h) {
    if (std::fabs(angle_err) <= 1e-9) return;
    FVector u = axis.GetSafeNormal(1e-12, FVector::ZeroVector);
    if (u.IsZero()) return;

    double wA = (A.type == VioBodyType::Dynamic) ? FVector::DotProduct(u, A.InvInertiaWorld(u)) : 0.0;
    double wB = (B.type == VioBodyType::Dynamic) ? FVector::DotProduct(u, B.InvInertiaWorld(u)) : 0.0;
    double alpha = compliance / (h * h);
    double denom = wA + wB + alpha;
    if (denom <= 1e-15) return;

    double lambda = angle_err / denom;
    FVector P = u * lambda;

    if (A.type == VioBodyType::Dynamic) {
        A.rotation = IntegrateDeltaRotation(A.rotation, A.InvInertiaWorld(P));
    }
    if (B.type == VioBodyType::Dynamic) {
        B.rotation = IntegrateDeltaRotation(B.rotation, -B.InvInertiaWorld(P));
    }
}

// Lock B's orientation to target = A.rotation * ref_rel_rot
static void SolveOrientationLock(FVioArticulatedBody& A, FVioArticulatedBody& B,
                                 const FQuat& ref_rel_rot, double compliance, double h) {
    FQuat target_b = (A.rotation * ref_rel_rot).GetNormalized();
    // q_err maps target_b to B.rotation: B = q_err * target_b => q_err = B * target_b^-1
    FQuat q_err = (B.rotation * target_b.Inverse()).GetNormalized();
    if (q_err.W < 0.0) {
        q_err = FQuat(-q_err.X, -q_err.Y, -q_err.Z, -q_err.W);
    }
    FVector vec(q_err.X, q_err.Y, q_err.Z);
    double sin_half = vec.Size();
    if (sin_half <= 1e-9) return;
    double angle = 2.0 * std::atan2(sin_half, q_err.W);
    FVector axis = vec / sin_half;
    // B is rotated by +angle relative to target_b -> rotate B by -angle, A by +angle
    SolveAngularCorrection(A, B, axis, angle, compliance, h);
}

struct BodyContact {
    Uuid7 id_a;
    Uuid7 id_b;
    size_t idx_a = SIZE_MAX;
    size_t idx_b = SIZE_MAX;
    bool is_static_world = false;
    bool is_box_manifold = false;
    FVector normal = FVector::UpVector; // A -> B (for static world: points from body into surface)
    FVector point_a = FVector::ZeroVector;
    FVector point_b = FVector::ZeroVector;
    FVector local_a = FVector::ZeroVector;
    FVector local_b = FVector::ZeroVector;
    double penetration = 0.0;
    uint32_t manifold_size = 1;
};

} // namespace

// ============================================================================
// VioArticulatedWorld
// ============================================================================

Uuid7 VioArticulatedWorld::AddBody(const FVioArticulatedBody& desc) {
    FVioArticulatedBody b = desc;
    b.body_id = Uuid7::New();
    b.rotation = b.rotation.GetNormalized();
    if (b.type == VioBodyType::Dynamic && b.mass > 1e-6) {
        b.inv_mass = 1.0 / b.mass;
        if (b.local_inv_inertia.IsNearlyZero(1e-12)) {
            FVector diag = b.shape.ComputeLocalInertiaDiag(b.mass);
            b.local_inv_inertia = FVector(1.0 / std::max(diag.X, 1e-6),
                                          1.0 / std::max(diag.Y, 1e-6),
                                          1.0 / std::max(diag.Z, 1e-6));
        }
    } else {
        b.inv_mass = 0.0;
        b.local_inv_inertia = FVector::ZeroVector;
    }
    Uuid7 id = b.body_id;
    bodies_[id] = b;
    return id;
}

void VioArticulatedWorld::RemoveBody(const Uuid7& id) {
    bodies_.erase(id);
    for (auto it = joints_.begin(); it != joints_.end(); ) {
        if (it->second.desc.body_a == id || it->second.desc.body_b == id) {
            it = joints_.erase(it);
        } else {
            ++it;
        }
    }
}

FVioArticulatedBody* VioArticulatedWorld::FindBody(const Uuid7& id) {
    auto it = bodies_.find(id);
    return it != bodies_.end() ? &it->second : nullptr;
}

const FVioArticulatedBody* VioArticulatedWorld::FindBody(const Uuid7& id) const {
    auto it = bodies_.find(id);
    return it != bodies_.end() ? &it->second : nullptr;
}

Uuid7 VioArticulatedWorld::AddJoint(const FVioJointDesc& desc) {
    JointRuntime rt;
    rt.desc = desc;
    rt.desc.joint_id = Uuid7::New();
    rt.desc.local_axis_a = desc.local_axis_a.GetSafeNormal(1e-12, FVector::UpVector);
    rt.desc.local_axis_b = desc.local_axis_b.GetSafeNormal(1e-12, FVector::UpVector);

    const auto* A = FindBody(desc.body_a);
    const auto* B = FindBody(desc.body_b);
    if (A && B) {
        rt.ref_rel_rot = (A->rotation.Inverse() * B->rotation).GetNormalized();
        FVector wa = A->rotation.RotateVector(rt.desc.local_axis_a).GetSafeNormal(1e-12, FVector::UpVector);
        FVector wb = B->rotation.RotateVector(rt.desc.local_axis_b).GetSafeNormal(1e-12, FVector::UpVector);
        FVector world_perp = MakePerpUnit(wa);
        rt.local_perp_a = A->rotation.UnrotateVector(world_perp).GetSafeNormal(1e-12, FVector::ForwardVector);
        FVector wb_perp = FVector::VectorPlaneProject(world_perp, wb);
        if (wb_perp.SizeSquared() <= 1e-8) wb_perp = MakePerpUnit(wb);
        rt.local_perp_b = B->rotation.UnrotateVector(wb_perp.GetSafeNormal()).GetSafeNormal(1e-12, FVector::ForwardVector);

        FVector pa = A->position + A->rotation.RotateVector(desc.local_anchor_a);
        FVector pb = B->position + B->rotation.RotateVector(desc.local_anchor_b);
        if (!desc.enable_limits && desc.limit_max > 0.0) {
            rt.rest_distance = desc.limit_max;
        } else {
            rt.rest_distance = (pb - pa).Size();
        }
    } else {
        rt.local_perp_a = MakePerpUnit(rt.desc.local_axis_a);
        rt.local_perp_b = MakePerpUnit(rt.desc.local_axis_b);
        rt.rest_distance = desc.limit_max;
    }

    Uuid7 jid = rt.desc.joint_id;
    joints_[jid] = rt;
    return jid;
}

void VioArticulatedWorld::RemoveJoint(const Uuid7& joint_id) {
    joints_.erase(joint_id);
}

FVioJointDesc* VioArticulatedWorld::FindJoint(const Uuid7& joint_id) {
    auto it = joints_.find(joint_id);
    return it != joints_.end() ? &it->second.desc : nullptr;
}

const FVioJointDesc* VioArticulatedWorld::FindJoint(const Uuid7& joint_id) const {
    auto it = joints_.find(joint_id);
    return it != joints_.end() ? &it->second.desc : nullptr;
}

void VioArticulatedWorld::WakeBody(const Uuid7& id) {
    if (auto* b = FindBody(id)) {
        b->is_sleeping = false;
        b->sleep_timer = 0.0;
    }
}

void VioArticulatedWorld::ApplyForce(const Uuid7& id, const FVector& force) {
    if (auto* b = FindBody(id); b && b->type == VioBodyType::Dynamic) {
        b->force_accum += force;
        if (!force.IsNearlyZero(1e-6)) {
            b->is_sleeping = false;
            b->sleep_timer = 0.0;
        }
    }
}

void VioArticulatedWorld::ApplyTorque(const Uuid7& id, const FVector& torque) {
    if (auto* b = FindBody(id); b && b->type == VioBodyType::Dynamic) {
        b->torque_accum += torque;
        if (!torque.IsNearlyZero(1e-6)) {
            b->is_sleeping = false;
            b->sleep_timer = 0.0;
        }
    }
}

void VioArticulatedWorld::ApplyImpulse(const Uuid7& id, const FVector& impulse,
                                       const FVector& world_point, bool at_center) {
    if (auto* b = FindBody(id); b && b->type == VioBodyType::Dynamic) {
        b->linear_velocity += impulse * b->inv_mass;
        if (!at_center) {
            FVector r = world_point - b->position;
            b->angular_velocity += b->InvInertiaWorld(FVector::CrossProduct(r, impulse));
        }
        if (!impulse.IsNearlyZero(1e-6)) {
            b->is_sleeping = false;
            b->sleep_timer = 0.0;
        }
    }
}

void VioArticulatedWorld::DisableCollisionPair(const Uuid7& a, const Uuid7& b) {
    if (!a.IsValid() || !b.IsValid() || a == b) return;
    disabled_pairs_[MakeCanonicalPair(a, b)] = true;
}

bool VioArticulatedWorld::IsCollisionDisabled(const Uuid7& a, const Uuid7& b) const {
    if (!a.IsValid() || !b.IsValid()) return false;
    return disabled_pairs_.find(MakeCanonicalPair(a, b)) != disabled_pairs_.end();
}

bool VioArticulatedWorld::AreDirectlyJoined(const Uuid7& a, const Uuid7& b) const {
    for (const auto& kv : joints_) {
        const auto& d = kv.second.desc;
        if ((d.body_a == a && d.body_b == b) || (d.body_a == b && d.body_b == a)) {
            return true;
        }
    }
    return false;
}

void VioArticulatedWorld::Step(double dt, const CollisionWorld* static_world, int substeps, int solver_iters) {
    last_stats_ = VioArticulatedWorldStats{};
    if (dt <= 0.0 || bodies_.empty()) return;
    substeps = std::max(1, substeps);
    solver_iters = std::max(1, solver_iters);
    const double h = dt / static_cast<double>(substeps);
    static const std::unordered_set<const void*> kEmptySet;

    std::vector<Uuid7> body_ids;
    body_ids.reserve(bodies_.size());
    for (const auto& kv : bodies_) body_ids.push_back(kv.first);
    std::sort(body_ids.begin(), body_ids.end());

    const size_t n_bodies = body_ids.size();
    std::unordered_map<Uuid7, size_t> id_to_idx;
    id_to_idx.reserve(n_bodies);
    std::vector<FVioArticulatedBody*> body_ptrs(n_bodies, nullptr);
    for (size_t i = 0; i < n_bodies; ++i) {
        id_to_idx[body_ids[i]] = i;
        body_ptrs[i] = &bodies_[body_ids[i]];
    }

    std::vector<Uuid7> joint_ids;
    joint_ids.reserve(joints_.size());
    for (const auto& kv : joints_) joint_ids.push_back(kv.first);
    std::sort(joint_ids.begin(), joint_ids.end());

    struct ResolvedJoint {
        const JointRuntime* rt = nullptr;
        size_t idx_a = SIZE_MAX;
        size_t idx_b = SIZE_MAX;
    };
    std::vector<ResolvedJoint> resolved_joints;
    resolved_joints.reserve(joint_ids.size());
    std::unordered_set<uint64_t> joined_index_pairs;
    joined_index_pairs.reserve(joint_ids.size() * 2u + 1u);
    auto makeIdxPairKey = [](size_t a, size_t b) -> uint64_t {
        size_t lo = (a < b) ? a : b;
        size_t hi = (a < b) ? b : a;
        return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
    };
    for (const auto& jid : joint_ids) {
        const auto& rt = joints_[jid];
        auto ia = id_to_idx.find(rt.desc.body_a);
        auto ib = id_to_idx.find(rt.desc.body_b);
        if (ia != id_to_idx.end() && ib != id_to_idx.end()) {
            resolved_joints.push_back({&rt, ia->second, ib->second});
            joined_index_pairs.insert(makeIdxPairKey(ia->second, ib->second));
        }
    }

    std::vector<FVector> prev_pos(n_bodies);
    std::vector<FQuat> prev_rot(n_bodies);
    std::vector<FVector> pre_solve_vel(n_bodies);
    std::vector<FVector> pre_solve_omega(n_bodies);

    struct ConstraintIsland {
        std::vector<size_t> body_indices;
        std::vector<ResolvedJoint> joints;
        std::vector<BodyContact> contacts;
        std::vector<double> accum_jn;
        std::vector<double> pos_lambda_n;
        std::vector<double> accum_jt1;
        std::vector<double> accum_jt2;
        std::vector<FVector> tangent1;
        std::vector<FVector> tangent2;
        bool all_sleeping = true;
        bool has_active_motor = false;
        uint32_t warm_started = 0;
    };

    // Helper: detect contacts for a pair (i, j) and append to `out_contacts`
    auto detectPairContacts = [&](size_t i, size_t j, std::vector<BodyContact>& out_contacts) {
        const auto& A = *body_ptrs[i];
        const auto& B = *body_ptrs[j];
        if (A.type != VioBodyType::Dynamic && B.type != VioBodyType::Dynamic) return;
        if (A.ragdoll_group_id.IsValid() && A.ragdoll_group_id == B.ragdoll_group_id) return;
        if (IsCollisionDisabled(A.body_id, B.body_id)) return;
        if (!joined_index_pairs.empty() && joined_index_pairs.find(makeIdxPairKey(i, j)) != joined_index_pairs.end()) return;

        double sum_r = A.shape.BoundingRadius() + B.shape.BoundingRadius();
        if ((B.position - A.position).SizeSquared() > sum_r * sum_r) return;

        FVioContactManifold m;
        if (VioGjkEpaTest(A.shape, A.GetTransform(), B.shape, B.GetTransform(), m) && m.penetration > 1e-6) {
            size_t added_before = out_contacts.size();
            if (A.shape.type == EVioColliderType::Box && B.shape.type == EVioColliderType::Box) {
                auto collectFaceCorners = [](const FVioArticulatedBody& box_body, const FVector& dir_ws) {
                    const FVector he = box_body.shape.half_extents;
                    std::vector<FVector> corners;
                    double best_proj = -1e30;
                    FVector all_c[8];
                    double projs[8];
                    int idx = 0;
                    for (int sx : {-1, 1}) {
                        for (int sy : {-1, 1}) {
                            for (int sz : {-1, 1}) {
                                FVector lc(sx * he.X, sy * he.Y, sz * he.Z);
                                all_c[idx] = box_body.position + box_body.rotation.RotateVector(lc);
                                projs[idx] = FVector::DotProduct(all_c[idx] - box_body.position, dir_ws);
                                if (projs[idx] > best_proj) best_proj = projs[idx];
                                ++idx;
                            }
                        }
                    }
                    for (int k = 0; k < 8; ++k) {
                        if (projs[k] >= best_proj - 1.0) corners.push_back(all_c[k]);
                    }
                    return corners;
                };
                const auto b_face = collectFaceCorners(B, -m.normal);
                const FVector a_he = A.shape.half_extents;
                const double a_max_n = FVector::DotProduct(A.shape.SupportWorld(m.normal, A.position, A.rotation), m.normal);
                for (const FVector& cb : b_face) {
                    const FVector local_in_a = A.rotation.UnrotateVector(cb - A.position);
                    if (std::fabs(local_in_a.X) <= a_he.X + 1.5 &&
                        std::fabs(local_in_a.Y) <= a_he.Y + 1.5 &&
                        std::fabs(local_in_a.Z) <= a_he.Z + 1.5) {
                        const double pen = a_max_n - FVector::DotProduct(cb, m.normal);
                        if (pen > 1e-6) {
                            BodyContact bc;
                            bc.id_a = A.body_id;
                            bc.id_b = B.body_id;
                            bc.idx_a = i;
                            bc.idx_b = j;
                            bc.is_static_world = false;
                            bc.is_box_manifold = true;
                            bc.normal = m.normal;
                            bc.point_b = cb;
                            bc.point_a = cb + m.normal * pen;
                            bc.local_a = A.rotation.UnrotateVector(bc.point_a - A.position);
                            bc.local_b = B.rotation.UnrotateVector(bc.point_b - B.position);
                            bc.penetration = pen;
                            out_contacts.push_back(bc);
                        }
                    }
                }
            }
            const size_t added_cnt = out_contacts.size() - added_before;
            if (added_cnt > 0u) {
                for (size_t k = added_before; k < out_contacts.size(); ++k) {
                    out_contacts[k].manifold_size = static_cast<uint32_t>(added_cnt);
                }
            } else {
                BodyContact bc;
                bc.id_a = A.body_id;
                bc.id_b = B.body_id;
                bc.idx_a = i;
                bc.idx_b = j;
                bc.is_static_world = false;
                bc.normal = m.normal; // A -> B
                bc.point_a = m.point_a;
                bc.point_b = m.point_b;
                bc.local_a = A.rotation.UnrotateVector(bc.point_a - A.position);
                bc.local_b = B.rotation.UnrotateVector(bc.point_b - B.position);
                bc.penetration = m.penetration;
                out_contacts.push_back(bc);
            }
        }
    };

    auto detectStaticWorldContacts = [&](size_t idx, std::vector<BodyContact>& out_contacts) {
        if (!static_world) return;
        const auto& b = *body_ptrs[idx];
        if (b.type != VioBodyType::Dynamic) return;
        FVector lowest = b.shape.SupportWorld(FVector::DownVector, b.position, b.rotation);
        double extent_z = std::max(1.0, b.position.Z - lowest.Z);
        BVHRayHit rh;
        if (static_world->LineTraceSingle(b.position + FVector(0.0, 0.0, extent_z * 0.5),
                                          FVector(b.position.X, b.position.Y, lowest.Z - 2.0),
                                          0xFFFFFFFFu, kEmptySet, kEmptySet, rh) && rh.hit) {
            FVector n = rh.impact_normal.GetSafeNormal(1e-8, FVector::UpVector);
            if (b.shape.type == EVioColliderType::Box) {
                const FVector he = b.shape.half_extents;
                size_t added_before = out_contacts.size();
                for (int sx : {-1, 1}) {
                    for (int sy : {-1, 1}) {
                        for (int sz : {-1, 1}) {
                            const FVector lc(sx * he.X, sy * he.Y, sz * he.Z);
                            const FVector corner_ws = b.position + b.rotation.RotateVector(lc);
                            const double pen = FVector::DotProduct(rh.impact_point - corner_ws, n);
                            if (pen > 0.0) {
                                BodyContact bc;
                                bc.id_a = b.body_id;
                                bc.idx_a = idx;
                                bc.is_static_world = true;
                                bc.is_box_manifold = true;
                                bc.normal = -n; // A -> Static surface
                                bc.point_a = corner_ws;
                                bc.point_b = corner_ws + n * pen;
                                bc.local_a = lc;
                                bc.penetration = pen;
                                out_contacts.push_back(bc);
                            }
                        }
                    }
                }
                const size_t cnt = out_contacts.size() - added_before;
                for (size_t k = added_before; k < out_contacts.size(); ++k) {
                    out_contacts[k].manifold_size = static_cast<uint32_t>(std::max<size_t>(1u, cnt));
                }
            } else {
                FVector support_in = b.shape.SupportWorld(-n, b.position, b.rotation);
                double pen = FVector::DotProduct(rh.impact_point - support_in, n);
                if (pen > 0.0) {
                    BodyContact bc;
                    bc.id_a = b.body_id;
                    bc.idx_a = idx;
                    bc.is_static_world = true;
                    bc.normal = -n; // A -> Static surface
                    bc.point_a = support_in;
                    bc.point_b = support_in + n * pen;
                    bc.local_a = b.rotation.UnrotateVector(support_in - b.position);
                    bc.penetration = pen;
                    out_contacts.push_back(bc);
                }
            }
        }
    };

    std::vector<ConstraintIsland> last_islands;
    double accum_parallel_solve_ms = 0.0;
    uint32_t accum_warm_started = 0;

    for (int sub = 0; sub < substeps; ++sub) {
        // 1. Predict velocities and poses (skip sleeping bodies; Swept CCD when enabled)
        for (size_t i = 0; i < n_bodies; ++i) {
            auto& b = *body_ptrs[i];
            if (!sleeping_enabled_ && b.is_sleeping) {
                b.is_sleeping = false;
                b.sleep_timer = 0.0;
            }
            prev_pos[i] = b.position;
            prev_rot[i] = b.rotation;

            if (b.type == VioBodyType::Dynamic && !b.is_sleeping) {
                FVector acc = Gravity + b.force_accum * b.inv_mass;
                b.linear_velocity += acc * h;
                b.angular_velocity += b.InvInertiaWorld(b.torque_accum) * h;

                b.linear_velocity *= std::max(0.0, 1.0 - b.linear_damping * h);
                b.angular_velocity *= std::max(0.0, 1.0 - b.angular_damping * h);
            }

            pre_solve_vel[i] = b.linear_velocity;
            pre_solve_omega[i] = b.angular_velocity;

            if (b.type == VioBodyType::Dynamic && !b.is_sleeping) {
                FVector disp = b.linear_velocity * h;

                if (b.enable_ccd && disp.Size() > 0.25 * std::max(b.shape.BoundingRadius(), 1e-3)) {
                    double best_toi = 1.0;
                    FVector hit_normal = FVector::UpVector;
                    bool ccd_hit = false;
                    FTransform start_xf = b.GetTransform();

                    for (size_t oi = 0; oi < n_bodies; ++oi) {
                        if (oi == i || AreDirectlyJoined(b.body_id, body_ids[oi])) continue;
                        const auto& other = *body_ptrs[oi];
                        if (b.ragdoll_group_id.IsValid() && b.ragdoll_group_id == other.ragdoll_group_id) continue;
                        if (IsCollisionDisabled(b.body_id, other.body_id)) continue;
                        double toi = 1.0;
                        FVector pt, n;
                        if (VioSweepCastToi(b.shape, start_xf, disp, other.shape, other.GetTransform(), toi, pt, n)) {
                            if (toi < best_toi) {
                                best_toi = toi;
                                hit_normal = n;
                                ccd_hit = true;
                            }
                        }
                    }

                    if (static_world) {
                        double r = b.shape.BoundingRadius();
                        FVector dir = disp.GetSafeNormal();
                        BVHRayHit rh;
                        if (static_world->LineTraceSingle(b.position, b.position + disp + dir * r,
                                                          0xFFFFFFFFu, kEmptySet, kEmptySet, rh) && rh.hit) {
                            double travel = std::max(0.0, rh.distance - r);
                            double toi = FMath::Clamp(travel / std::max(disp.Size(), 1e-9), 0.0, 1.0);
                            if (toi < best_toi) {
                                best_toi = toi;
                                hit_normal = rh.impact_normal.GetSafeNormal(1e-8, -dir);
                                ccd_hit = true;
                            }
                        }
                    }

                    if (ccd_hit) {
                        double safe_toi = std::max(0.0, best_toi - 1e-3);
                        b.position += disp * safe_toi;
                        double vn = FVector::DotProduct(b.linear_velocity, hit_normal);
                        if (vn < 0.0) {
                            b.linear_velocity -= hit_normal * ((1.0 + b.restitution) * vn);
                        }
                        double rem_h = std::max(0.0, 1.0 - safe_toi) * h;
                        b.position += b.linear_velocity * rem_h;
                        prev_pos[i] = b.position - b.linear_velocity * h;
                        pre_solve_vel[i] = b.linear_velocity;
                    } else {
                        b.position += disp;
                    }
                } else {
                    b.position += disp;
                }

                double w_len = b.angular_velocity.Size();
                if (w_len > 1e-9) {
                    FQuat dq(b.angular_velocity / w_len, w_len * h);
                    b.rotation = (dq * b.rotation).GetNormalized();
                }
            }
        }

        // 2. Contact detection via max-variance 1D Sweep-and-Prune (SAP) broadphase (skip sleeping-vs-sleeping)
        std::vector<BodyContact> contacts;
        contacts.reserve(n_bodies * 2);

        if (n_bodies >= 12u) {
            FVector mean = FVector::ZeroVector;
            FVector m2 = FVector::ZeroVector;
            for (size_t i = 0; i < n_bodies; ++i) {
                const FVector& p = body_ptrs[i]->position;
                const double inv_k = 1.0 / static_cast<double>(i + 1u);
                const FVector d1 = p - mean;
                mean += d1 * inv_k;
                const FVector d2 = p - mean;
                m2.X += d1.X * d2.X; m2.Y += d1.Y * d2.Y; m2.Z += d1.Z * d2.Z;
            }
            const int axis = (m2.X >= m2.Y && m2.X >= m2.Z) ? 0 : ((m2.Y >= m2.Z) ? 1 : 2);
            struct SapBox { double min_v; double max_v; size_t idx; };
            std::vector<SapBox> sap(n_bodies);
            for (size_t i = 0; i < n_bodies; ++i) {
                const double r = body_ptrs[i]->shape.BoundingRadius();
                const double c = (axis == 0) ? body_ptrs[i]->position.X : ((axis == 1) ? body_ptrs[i]->position.Y : body_ptrs[i]->position.Z);
                sap[i] = {c - r, c + r, i};
            }
            std::sort(sap.begin(), sap.end(), [](const SapBox& a, const SapBox& b) {
                return (a.min_v != b.min_v) ? (a.min_v < b.min_v) : (a.idx < b.idx);
            });
            for (size_t si = 0; si < n_bodies; ++si) {
                const size_t i = sap[si].idx;
                const double max_i = sap[si].max_v;
                const auto& A = *body_ptrs[i];
                const bool a_asleep = (A.type != VioBodyType::Dynamic) || A.is_sleeping;
                for (size_t sj = si + 1; sj < n_bodies; ++sj) {
                    if (sap[sj].min_v > max_i) break;
                    const size_t j = sap[sj].idx;
                    const auto& B = *body_ptrs[j];
                    if (A.type != VioBodyType::Dynamic && B.type != VioBodyType::Dynamic) continue;
                    const bool b_asleep = (B.type != VioBodyType::Dynamic) || B.is_sleeping;
                    if (a_asleep && b_asleep) continue;
                    if (i < j) detectPairContacts(i, j, contacts);
                    else detectPairContacts(j, i, contacts);
                }
            }
        } else {
            for (size_t i = 0; i < n_bodies; ++i) {
                const auto& A = *body_ptrs[i];
                for (size_t j = i + 1; j < n_bodies; ++j) {
                    const auto& B = *body_ptrs[j];
                    if (A.type != VioBodyType::Dynamic && B.type != VioBodyType::Dynamic) continue;
                    const bool a_asleep = (A.type != VioBodyType::Dynamic) || A.is_sleeping;
                    const bool b_asleep = (B.type != VioBodyType::Dynamic) || B.is_sleeping;
                    if (a_asleep && b_asleep) continue;
                    detectPairContacts(i, j, contacts);
                }
            }
        }

        if (static_world) {
            for (size_t i = 0; i < n_bodies; ++i) {
                if (body_ptrs[i]->type == VioBodyType::Dynamic && !body_ptrs[i]->is_sleeping) {
                    detectStaticWorldContacts(i, contacts);
                }
            }
        }

        // 2b. Union-Find Constraint Island Partitioning over Dynamic bodies
        std::vector<size_t> uf_parent(n_bodies);
        std::iota(uf_parent.begin(), uf_parent.end(), 0u);
        auto ufFind = [&](size_t x) {
            while (uf_parent[x] != x) {
                uf_parent[x] = uf_parent[uf_parent[x]];
                x = uf_parent[x];
            }
            return x;
        };
        auto ufUnion = [&](size_t a, size_t b) {
            if (body_ptrs[a]->type != VioBodyType::Dynamic || body_ptrs[b]->type != VioBodyType::Dynamic) return;
            size_t ra = ufFind(a);
            size_t rb = ufFind(b);
            if (ra != rb) {
                if (ra < rb) uf_parent[rb] = ra;
                else uf_parent[ra] = rb;
            }
        };

        for (const auto& rj : resolved_joints) {
            ufUnion(rj.idx_a, rj.idx_b);
        }
        for (const auto& c : contacts) {
            if (c.is_static_world) continue;
            if (c.idx_a < n_bodies && c.idx_b < n_bodies) ufUnion(c.idx_a, c.idx_b);
        }
        // Keep sleeping stacks unified via cached manifold pairs so waking one box wakes the whole stack
        for (const auto& kv : manifold_cache_) {
            const auto& entry = kv.second;
            if (!entry.id_b.IsValid()) continue;
            auto ia = id_to_idx.find(entry.id_a);
            auto ib = id_to_idx.find(entry.id_b);
            if (ia != id_to_idx.end() && ib != id_to_idx.end()) ufUnion(ia->second, ib->second);
        }

        std::unordered_map<size_t, size_t> root_to_island;
        std::vector<ConstraintIsland> islands;
        for (size_t i = 0; i < n_bodies; ++i) {
            if (body_ptrs[i]->type != VioBodyType::Dynamic) continue;
            size_t r = ufFind(i);
            auto it = root_to_island.find(r);
            size_t isl_idx = 0;
            if (it == root_to_island.end()) {
                isl_idx = islands.size();
                root_to_island[r] = isl_idx;
                islands.emplace_back();
            } else {
                isl_idx = it->second;
            }
            islands[isl_idx].body_indices.push_back(i);
            if (!body_ptrs[i]->is_sleeping) islands[isl_idx].all_sleeping = false;
        }

        // Assign pre-resolved joints to islands & check active motors
        for (const auto& rj : resolved_joints) {
            const auto& d = rj.rt->desc;
            size_t dyn_idx = (body_ptrs[rj.idx_a]->type == VioBodyType::Dynamic) ? rj.idx_a
                           : ((body_ptrs[rj.idx_b]->type == VioBodyType::Dynamic) ? rj.idx_b : n_bodies);
            if (dyn_idx >= n_bodies) continue;
            auto it = root_to_island.find(ufFind(dyn_idx));
            if (it == root_to_island.end()) continue;
            auto& isl = islands[it->second];
            isl.joints.push_back(rj);
            if (d.enable_motor && (std::fabs(d.motor_target_vel) > 1e-4 || d.motor_stiffness > 1e-6)) {
                isl.has_active_motor = true;
                isl.all_sleeping = false;
            }
        }

        // Assign contacts to islands (direct index lookup, zero hash queries)
        for (const auto& c : contacts) {
            size_t dyn_idx = n_bodies;
            if (c.idx_a < n_bodies && body_ptrs[c.idx_a]->type == VioBodyType::Dynamic) {
                dyn_idx = c.idx_a;
            } else if (!c.is_static_world && c.idx_b < n_bodies && body_ptrs[c.idx_b]->type == VioBodyType::Dynamic) {
                dyn_idx = c.idx_b;
            }
            if (dyn_idx >= n_bodies) continue;
            auto it = root_to_island.find(ufFind(dyn_idx));
            if (it != root_to_island.end()) islands[it->second].contacts.push_back(c);
        }

        // Wake any sleeping body that belongs to an active (non-sleeping) island and gather its contacts
        std::vector<size_t> active_island_indices;
        active_island_indices.reserve(islands.size());
        for (size_t ii = 0; ii < islands.size(); ++ii) {
            auto& isl = islands[ii];
            if (isl.all_sleeping) continue;
            std::vector<size_t> newly_woken;
            for (size_t bi : isl.body_indices) {
                if (body_ptrs[bi]->is_sleeping) {
                    body_ptrs[bi]->is_sleeping = false;
                    body_ptrs[bi]->sleep_timer = 0.0;
                    newly_woken.push_back(bi);
                }
            }
            if (!newly_woken.empty()) {
                for (size_t wb : newly_woken) {
                    detectStaticWorldContacts(wb, isl.contacts);
                    for (size_t other_bi : isl.body_indices) {
                        if (other_bi == wb) continue;
                        if (wb < other_bi) detectPairContacts(wb, other_bi, isl.contacts);
                        else detectPairContacts(other_bi, wb, isl.contacts);
                    }
                }
            }
            const size_t n_c = isl.contacts.size();
            isl.accum_jn.assign(n_c, 0.0);
            isl.pos_lambda_n.assign(n_c, 0.0);
            isl.accum_jt1.assign(n_c, 0.0);
            isl.accum_jt2.assign(n_c, 0.0);
            isl.tangent1.resize(n_c);
            isl.tangent2.resize(n_c);
            for (size_t ci = 0; ci < n_c; ++ci) {
                const FVector n_ref = isl.contacts[ci].is_static_world ? -isl.contacts[ci].normal : isl.contacts[ci].normal;
                const FVector t1 = MakePerpUnit(n_ref);
                isl.tangent1[ci] = t1;
                isl.tangent2[ci] = FVector::CrossProduct(n_ref, t1).GetSafeNormal(1e-12, FVector::RightVector);
            }
            active_island_indices.push_back(ii);
        }

        // 3-6. Parallel Per-Island XPBD + Warm-Started Sequential Impulse Solver (zero inner-loop hash lookups!)
        const double solve_t0 = FPlatformTime::Seconds();
        auto solveIsland = [&](size_t isl_idx) {
            auto& isl = islands[isl_idx];

            // 3. Iterative XPBD Joint + Contact Solver
            for (int iter = 0; iter < solver_iters; ++iter) {
                // 3a. Joint constraints
                for (const auto& rj : isl.joints) {
                    const auto& rt = *rj.rt;
                    const auto& d = rt.desc;
                    auto* A = body_ptrs[rj.idx_a];
                    auto* B = body_ptrs[rj.idx_b];
                    if (A->type != VioBodyType::Dynamic && B->type != VioBodyType::Dynamic) continue;

                    const double compliance = ComplianceFromStiffness(d.stiffness);
                    FVector ra = A->rotation.RotateVector(d.local_anchor_a);
                    FVector rb = B->rotation.RotateVector(d.local_anchor_b);
                    FVector pa = A->position + ra;
                    FVector pb = B->position + rb;

                    switch (d.type) {
                        case EVioJointType::BallSocket: {
                            SolvePositionalCorrection(*A, *B, ra, rb, pb - pa, compliance, h);
                            break;
                        }
                        case EVioJointType::Fixed: {
                            SolvePositionalCorrection(*A, *B, ra, rb, pb - pa, compliance, h);
                            SolveOrientationLock(*A, *B, rt.ref_rel_rot, compliance, h);
                            break;
                        }
                        case EVioJointType::Distance: {
                            FVector diff = pb - pa;
                            double dist = diff.Size();
                            if (dist > 1e-8) {
                                FVector dir = diff / dist;
                                if (d.enable_limits) {
                                    if (dist < d.limit_min) {
                                        SolvePositionalCorrection(*A, *B, ra, rb, dir * (dist - d.limit_min), compliance, h);
                                    } else if (dist > d.limit_max) {
                                        SolvePositionalCorrection(*A, *B, ra, rb, dir * (dist - d.limit_max), compliance, h);
                                    }
                                } else {
                                    SolvePositionalCorrection(*A, *B, ra, rb, dir * (dist - rt.rest_distance), compliance, h);
                                }
                            }
                            break;
                        }
                        case EVioJointType::Hinge: {
                            SolvePositionalCorrection(*A, *B, ra, rb, pb - pa, compliance, h);

                            FVector wa = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::UpVector);
                            FVector wb = B->rotation.RotateVector(d.local_axis_b).GetSafeNormal(1e-12, FVector::UpVector);
                            FVector align_err = FVector::CrossProduct(wa, wb);
                            double sin_ang = align_err.Size();
                            if (sin_ang > 1e-9) {
                                double cos_ang = FMath::Clamp(FVector::DotProduct(wa, wb), -1.0, 1.0);
                                double ang = std::atan2(sin_ang, cos_ang);
                                SolveAngularCorrection(*A, *B, align_err / sin_ang, ang, compliance, h);
                            }

                            if (d.enable_limits) {
                                wa = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::UpVector);
                                FVector pa_ref = FVector::VectorPlaneProject(A->rotation.RotateVector(rt.local_perp_a), wa).GetSafeNormal();
                                FVector pb_ref = FVector::VectorPlaneProject(B->rotation.RotateVector(rt.local_perp_b), wa).GetSafeNormal();
                                if (!pa_ref.IsZero() && !pb_ref.IsZero()) {
                                    double sin_t = FVector::DotProduct(wa, FVector::CrossProduct(pa_ref, pb_ref));
                                    double cos_t = FVector::DotProduct(pa_ref, pb_ref);
                                    double theta = std::atan2(sin_t, cos_t);
                                    if (theta < d.limit_min) {
                                        SolveAngularCorrection(*A, *B, wa, theta - d.limit_min, compliance, h);
                                    } else if (theta > d.limit_max) {
                                        SolveAngularCorrection(*A, *B, wa, theta - d.limit_max, compliance, h);
                                    }
                                }
                            }
                            break;
                        }
                        case EVioJointType::Prismatic: {
                            SolveOrientationLock(*A, *B, rt.ref_rel_rot, compliance, h);

                            ra = A->rotation.RotateVector(d.local_anchor_a);
                            rb = B->rotation.RotateVector(d.local_anchor_b);
                            pa = A->position + ra;
                            pb = B->position + rb;

                            FVector axis = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::ForwardVector);
                            FVector diff = pb - pa;
                            double slide = FVector::DotProduct(diff, axis);
                            FVector perp = diff - axis * slide;

                            SolvePositionalCorrection(*A, *B, ra, rb, perp, compliance, h);

                            if (d.enable_limits) {
                                ra = A->rotation.RotateVector(d.local_anchor_a);
                                rb = B->rotation.RotateVector(d.local_anchor_b);
                                diff = (B->position + rb) - (A->position + ra);
                                slide = FVector::DotProduct(diff, axis);
                                if (slide < d.limit_min) {
                                    SolvePositionalCorrection(*A, *B, ra, rb, axis * (slide - d.limit_min), compliance, h);
                                } else if (slide > d.limit_max) {
                                    SolvePositionalCorrection(*A, *B, ra, rb, axis * (slide - d.limit_max), compliance, h);
                                }
                            }
                            break;
                        }
                        case EVioJointType::ConeTwist: {
                            SolvePositionalCorrection(*A, *B, ra, rb, pb - pa, compliance, h);

                            FVector wa = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::UpVector);
                            FVector wb = B->rotation.RotateVector(d.local_axis_b).GetSafeNormal(1e-12, FVector::UpVector);

                            double cos_swing = FMath::Clamp(FVector::DotProduct(wa, wb), -1.0, 1.0);
                            double swing = std::acos(cos_swing);
                            double max_swing = std::max(0.0, d.swing_limit_rad);
                            if (swing > max_swing) {
                                FVector swing_axis = FVector::CrossProduct(wa, wb);
                                if (swing_axis.SizeSquared() <= 1e-12) swing_axis = MakePerpUnit(wa);
                                SolveAngularCorrection(*A, *B, swing_axis.GetSafeNormal(), swing - max_swing, compliance, h);
                            }

                            wa = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::UpVector);
                            wb = B->rotation.RotateVector(d.local_axis_b).GetSafeNormal(1e-12, FVector::UpVector);
                            FQuat swing_q = FQuat::FindBetweenNormals(wa, wb);
                            FVector pa_swung = FVector::VectorPlaneProject(
                                swing_q.RotateVector(A->rotation.RotateVector(rt.local_perp_a)), wb).GetSafeNormal();
                            FVector pb_ref = FVector::VectorPlaneProject(
                                B->rotation.RotateVector(rt.local_perp_b), wb).GetSafeNormal();
                            if (!pa_swung.IsZero() && !pb_ref.IsZero()) {
                                double sin_tw = FVector::DotProduct(wb, FVector::CrossProduct(pa_swung, pb_ref));
                                double cos_tw = FVector::DotProduct(pa_swung, pb_ref);
                                double twist = std::atan2(sin_tw, cos_tw);
                                double max_twist = std::max(0.0, d.twist_limit_rad);
                                if (twist > max_twist) {
                                    SolveAngularCorrection(*A, *B, wb, twist - max_twist, compliance, h);
                                } else if (twist < -max_twist) {
                                    SolveAngularCorrection(*A, *B, wb, twist + max_twist, compliance, h);
                                }
                            }
                            break;
                        }
                    }
                    if (d.enable_motor && (d.motor_stiffness > 1e-6 || d.motor_damping > 1e-6)) {
                        if (d.motor_stiffness > 1e-6) {
                            const double motor_comp = 1.0 / (std::max(d.motor_stiffness, 1.0) * 1000.0);
                            SolveOrientationLock(*A, *B, d.target_rel_rot, motor_comp, h);
                        }
                        if (d.motor_damping > 1e-6) {
                            const FVector rel_w = B->angular_velocity - A->angular_velocity;
                            const double damp_alpha = std::clamp(d.motor_damping * h * 0.01, 0.0, 0.5);
                            if (A->type == VioBodyType::Dynamic) A->angular_velocity += rel_w * damp_alpha;
                            if (B->type == VioBodyType::Dynamic) B->angular_velocity -= rel_w * damp_alpha;
                        }
                    }
                }

                // 3b. Contact positional projection + XPBD positional normal impulse accumulation (Müller 2020 Eq. 29)
                for (size_t ci = 0; ci < isl.contacts.size(); ++ci) {
                    const auto& c = isl.contacts[ci];
                    if (c.idx_a >= n_bodies) continue;
                    auto* A = body_ptrs[c.idx_a];
                    const double inv_cnt = 1.0 / static_cast<double>(std::max<uint32_t>(1u, c.manifold_size));
                    if (c.is_static_world) {
                        if (A->type != VioBodyType::Dynamic) continue;
                        FVector n_out = -c.normal;
                        if (c.is_box_manifold) {
                            const FVector ra = A->rotation.RotateVector(c.local_a);
                            const FVector pa = A->position + ra;
                            const double pen = FVector::DotProduct(c.point_b - pa, n_out);
                            if (pen > 0.0) {
                                const double dp = pen * std::min(1.0, inv_cnt * 1.5);
                                A->position += n_out * dp;
                                if (A->inv_mass > 1e-12) isl.pos_lambda_n[ci] += dp / A->inv_mass;
                                const FVector torque_arm = FVector::CrossProduct(ra, n_out * (pen * 0.15 * inv_cnt));
                                A->rotation = IntegrateDeltaRotation(A->rotation, A->InvInertiaWorld(torque_arm * A->mass));
                            }
                        } else {
                            FVector sup = A->shape.SupportWorld(-n_out, A->position, A->rotation);
                            double pen = FVector::DotProduct(c.point_b - sup, n_out);
                            if (pen > 0.0) {
                                A->position += n_out * pen;
                                if (A->inv_mass > 1e-12) isl.pos_lambda_n[ci] += pen / A->inv_mass;
                            }
                        }
                    } else {
                        if (c.idx_b >= n_bodies) continue;
                        auto* B = body_ptrs[c.idx_b];
                        if (c.is_box_manifold) {
                            const FVector ra = A->rotation.RotateVector(c.local_a);
                            const FVector rb = B->rotation.RotateVector(c.local_b);
                            const FVector pa = A->position + ra;
                            const FVector pb = B->position + rb;
                            const double pen = FVector::DotProduct(pa - pb, c.normal);
                            if (pen > 0.0) {
                                const double w_sum = A->inv_mass + B->inv_mass;
                                if (w_sum > 1e-12) {
                                    const double corr = pen * std::min(1.0, inv_cnt * 1.5) / w_sum;
                                    isl.pos_lambda_n[ci] += corr;
                                    if (A->type == VioBodyType::Dynamic) A->position -= c.normal * (corr * A->inv_mass);
                                    if (B->type == VioBodyType::Dynamic) B->position += c.normal * (corr * B->inv_mass);
                                }
                            }
                        } else {
                            FVector sup_a = A->shape.SupportWorld(c.normal, A->position, A->rotation);
                            FVector sup_b = B->shape.SupportWorld(-c.normal, B->position, B->rotation);
                            double pen = FVector::DotProduct(sup_a - sup_b, c.normal);
                            if (pen > 0.0) {
                                FVector ra = c.point_a - A->position;
                                FVector rb = c.point_b - B->position;
                                const double w_lin = A->inv_mass + B->inv_mass;
                                if (w_lin > 1e-12) isl.pos_lambda_n[ci] += pen / w_lin;
                                SolvePositionalCorrection(*A, *B, ra, rb, -c.normal * pen, 0.0, h);
                            }
                        }
                    }
                }
            }

            // 4. Derive XPBD velocities from solved poses for bodies in this island
            for (size_t bi : isl.body_indices) {
                auto& b = *body_ptrs[bi];
                if (b.type != VioBodyType::Dynamic) continue;
                b.linear_velocity = (b.position - prev_pos[bi]) / h;
                FQuat qd = (b.rotation * prev_rot[bi].Inverse()).GetNormalized();
                if (qd.W < 0.0) qd = FQuat(-qd.X, -qd.Y, -qd.Z, -qd.W);
                FVector qv(qd.X, qd.Y, qd.Z);
                double sin_half = qv.Size();
                if (sin_half > 1e-12) {
                    double ang = 2.0 * std::atan2(sin_half, qd.W);
                    b.angular_velocity = (qv / sin_half) * (ang / h);
                } else {
                    b.angular_velocity = FVector::ZeroVector;
                }
            }

            // 4b. Persistent Contact Impulse Warm-Starting from manifold_cache_ (read-only thread-safe lookup)
            for (size_t ci = 0; ci < isl.contacts.size(); ++ci) {
                const auto& c = isl.contacts[ci];
                if (c.idx_a >= n_bodies) continue;
                auto* A = body_ptrs[c.idx_a];
                auto* B = (!c.is_static_world && c.idx_b < n_bodies) ? body_ptrs[c.idx_b] : nullptr;
                const Uuid7 id_b = B ? B->body_id : Uuid7::Nil();
                const auto mit = manifold_cache_.find(MakeCanonicalPair(A->body_id, id_b));
                if (mit == manifold_cache_.end()) continue;
                const FVector la = c.is_box_manifold ? c.local_a : A->rotation.UnrotateVector(c.point_a - A->position);
                for (const auto& pt : mit->second.points) {
                    if (pt.normal_impulse > 1e-6 &&
                        (pt.local_a - la).SizeSquared() < 6.25 &&
                        FVector::DotProduct(pt.normal, c.normal) > 0.85) {
                        const double warm_j = pt.normal_impulse * 0.75;
                        isl.accum_jn[ci] = warm_j;
                        isl.warm_started++;
                        if (c.is_static_world) {
                            if (A->type == VioBodyType::Dynamic) {
                                FVector n = -c.normal;
                                FVector ra = c.is_box_manifold ? A->rotation.RotateVector(c.local_a) : (c.point_a - A->position);
                                FVector rn = FVector::CrossProduct(ra, n);
                                A->linear_velocity += n * (warm_j * A->inv_mass);
                                A->angular_velocity += A->InvInertiaWorld(rn * warm_j);
                            }
                        } else if (B) {
                            FVector n = c.normal;
                            FVector ra = c.is_box_manifold ? A->rotation.RotateVector(c.local_a) : (c.point_a - A->position);
                            FVector rb = c.is_box_manifold ? B->rotation.RotateVector(c.local_b) : (c.point_b - B->position);
                            FVector rna = FVector::CrossProduct(ra, n);
                            FVector rnb = FVector::CrossProduct(rb, n);
                            if (A->type == VioBodyType::Dynamic) {
                                A->linear_velocity -= n * (warm_j * A->inv_mass);
                                A->angular_velocity -= A->InvInertiaWorld(rna * warm_j);
                            }
                            if (B->type == VioBodyType::Dynamic) {
                                B->linear_velocity += n * (warm_j * B->inv_mass);
                                B->angular_velocity += B->InvInertiaWorld(rnb * warm_j);
                            }
                        }
                        break;
                    }
                }
            }

            // 5a. Velocity-level normal restitution & non-penetration (4 Gauss-Seidel iterations)
            for (int viter = 0; viter < 4; ++viter) {
                for (size_t ci = 0; ci < isl.contacts.size(); ++ci) {
                    const auto& c = isl.contacts[ci];
                    if (c.idx_a >= n_bodies) continue;
                    const size_t ia = c.idx_a;
                    auto* A = body_ptrs[ia];
                    if (c.is_static_world) {
                        if (A->type != VioBodyType::Dynamic) continue;
                        FVector n = -c.normal;
                        FVector ra = c.is_box_manifold ? A->rotation.RotateVector(c.local_a) : (c.point_a - A->position);
                        FVector v_pre = pre_solve_vel[ia] + FVector::CrossProduct(pre_solve_omega[ia], ra);
                        double vn_pre = FVector::DotProduct(v_pre, n);
                        FVector v_cur = A->linear_velocity + FVector::CrossProduct(A->angular_velocity, ra);
                        double vn_cur = FVector::DotProduct(v_cur, n);

                        double target_vn = (vn_pre < -50.0) ? (-A->restitution * vn_pre) : 0.0;
                        double dvn = target_vn - vn_cur;
                        FVector rn = FVector::CrossProduct(ra, n);
                        double w = A->inv_mass + FVector::DotProduct(rn, A->InvInertiaWorld(rn));
                        if (w > 1e-12) {
                            double old_j = isl.accum_jn[ci];
                            double new_j = std::max(0.0, old_j + dvn / w);
                            double dj = new_j - old_j;
                            isl.accum_jn[ci] = new_j;
                            if (std::fabs(dj) > 1e-12) {
                                A->linear_velocity += n * (dj * A->inv_mass);
                                A->angular_velocity += A->InvInertiaWorld(rn * dj);
                            }
                        }
                    } else {
                        if (c.idx_b >= n_bodies) continue;
                        const size_t ib = c.idx_b;
                        auto* B = body_ptrs[ib];
                        FVector n = c.normal;
                        FVector ra = c.is_box_manifold ? A->rotation.RotateVector(c.local_a) : (c.point_a - A->position);
                        FVector rb = c.is_box_manifold ? B->rotation.RotateVector(c.local_b) : (c.point_b - B->position);
                        FVector va_pre = pre_solve_vel[ia] + FVector::CrossProduct(pre_solve_omega[ia], ra);
                        FVector vb_pre = pre_solve_vel[ib] + FVector::CrossProduct(pre_solve_omega[ib], rb);
                        double vn_pre = FVector::DotProduct(vb_pre - va_pre, n);

                        FVector va = A->linear_velocity + FVector::CrossProduct(A->angular_velocity, ra);
                        FVector vb = B->linear_velocity + FVector::CrossProduct(B->angular_velocity, rb);
                        FVector v_rel = vb - va;
                        double vn = FVector::DotProduct(v_rel, n);

                        double e = std::max(A->restitution, B->restitution);
                        double target_vn = (vn_pre < -50.0) ? (-e * vn_pre) : 0.0;
                        double dvn = target_vn - vn;
                        FVector rna = FVector::CrossProduct(ra, n);
                        FVector rnb = FVector::CrossProduct(rb, n);
                        double w = A->inv_mass + B->inv_mass +
                                   FVector::DotProduct(rna, A->InvInertiaWorld(rna)) +
                                   FVector::DotProduct(rnb, B->InvInertiaWorld(rnb));
                        if (w > 1e-12) {
                            double old_j = isl.accum_jn[ci];
                            double new_j = std::max(0.0, old_j + dvn / w);
                            double dj = new_j - old_j;
                            isl.accum_jn[ci] = new_j;
                            if (std::fabs(dj) > 1e-12) {
                                if (A->type == VioBodyType::Dynamic) {
                                    A->linear_velocity -= n * (dj * A->inv_mass);
                                    A->angular_velocity -= A->InvInertiaWorld(rna * dj);
                                }
                                if (B->type == VioBodyType::Dynamic) {
                                    B->linear_velocity += n * (dj * B->inv_mass);
                                    B->angular_velocity += B->InvInertiaWorld(rnb * dj);
                                }
                            }
                        }
                    }
                }
            }

            // 5b. Decoupled 2-axis exact SPD Coulomb friction pass (Müller 2020 Eq. 29-30: pure dissipation, never excites normal warm-start!)
            for (int fiter = 0; fiter < 2; ++fiter) {
                for (size_t ci = 0; ci < isl.contacts.size(); ++ci) {
                    const auto& c = isl.contacts[ci];
                    if (c.idx_a >= n_bodies) continue;
                    const size_t ia = c.idx_a;
                    auto* A = body_ptrs[ia];
                    const FVector& t1 = isl.tangent1[ci];
                    const FVector& t2 = isl.tangent2[ci];
                    const double eff_jn = std::max(isl.accum_jn[ci], isl.pos_lambda_n[ci] / h);
                    if (eff_jn <= 1e-12) continue;

                    if (c.is_static_world) {
                        if (A->type != VioBodyType::Dynamic) continue;
                        const double max_ft = A->friction * eff_jn;
                        if (max_ft <= 1e-9) continue;
                        FVector ra = c.is_box_manifold ? A->rotation.RotateVector(c.local_a) : (c.point_a - A->position);
                        FVector v_post = A->linear_velocity + FVector::CrossProduct(A->angular_velocity, ra);
                        const FVector rt1 = FVector::CrossProduct(ra, t1);
                        const FVector rt2 = FVector::CrossProduct(ra, t2);
                        const FVector irt1 = A->InvInertiaWorld(rt1);
                        const FVector irt2 = A->InvInertiaWorld(rt2);
                        const double k11 = A->inv_mass + FVector::DotProduct(rt1, irt1);
                        const double k22 = A->inv_mass + FVector::DotProduct(rt2, irt2);
                        const double k12 = FVector::DotProduct(rt1, irt2);
                        const double det = k11 * k22 - k12 * k12;
                        const double vt1 = FVector::DotProduct(v_post, t1);
                        const double vt2 = FVector::DotProduct(v_post, t2);
                        double dj1 = 0.0, dj2 = 0.0;
                        if (det > 1e-12) {
                            dj1 = -(k22 * vt1 - k12 * vt2) / det;
                            dj2 = -(-k12 * vt1 + k11 * vt2) / det;
                        } else {
                            if (k11 > 1e-12) dj1 = -vt1 / k11;
                            if (k22 > 1e-12) dj2 = -vt2 / k22;
                        }
                        double cand1 = isl.accum_jt1[ci] + dj1;
                        double cand2 = isl.accum_jt2[ci] + dj2;
                        const double mag = std::sqrt(cand1 * cand1 + cand2 * cand2);
                        if (mag > max_ft) {
                            const double sc = max_ft / mag;
                            cand1 *= sc;
                            cand2 *= sc;
                        }
                        const double djt1 = cand1 - isl.accum_jt1[ci];
                        const double djt2 = cand2 - isl.accum_jt2[ci];
                        isl.accum_jt1[ci] = cand1;
                        isl.accum_jt2[ci] = cand2;
                        const FVector imp_t = t1 * djt1 + t2 * djt2;
                        if (!imp_t.IsNearlyZero(1e-12)) {
                            A->linear_velocity += imp_t * A->inv_mass;
                            A->angular_velocity += A->InvInertiaWorld(FVector::CrossProduct(ra, imp_t));
                        }
                    } else {
                        if (c.idx_b >= n_bodies) continue;
                        const size_t ib = c.idx_b;
                        auto* B = body_ptrs[ib];
                        const double mu = std::sqrt(std::max(0.0, A->friction * B->friction));
                        const double max_ft = mu * eff_jn;
                        if (max_ft <= 1e-9) continue;
                        FVector ra = c.is_box_manifold ? A->rotation.RotateVector(c.local_a) : (c.point_a - A->position);
                        FVector rb = c.is_box_manifold ? B->rotation.RotateVector(c.local_b) : (c.point_b - B->position);
                        FVector va2 = A->linear_velocity + FVector::CrossProduct(A->angular_velocity, ra);
                        FVector vb2 = B->linear_velocity + FVector::CrossProduct(B->angular_velocity, rb);
                        FVector vr2 = vb2 - va2;
                        const FVector rt1a = FVector::CrossProduct(ra, t1);
                        const FVector rt1b = FVector::CrossProduct(rb, t1);
                        const FVector rt2a = FVector::CrossProduct(ra, t2);
                        const FVector rt2b = FVector::CrossProduct(rb, t2);
                        const FVector irt1a = A->InvInertiaWorld(rt1a);
                        const FVector irt1b = B->InvInertiaWorld(rt1b);
                        const FVector irt2a = A->InvInertiaWorld(rt2a);
                        const FVector irt2b = B->InvInertiaWorld(rt2b);
                        const double k11 = A->inv_mass + B->inv_mass +
                                           FVector::DotProduct(rt1a, irt1a) + FVector::DotProduct(rt1b, irt1b);
                        const double k22 = A->inv_mass + B->inv_mass +
                                           FVector::DotProduct(rt2a, irt2a) + FVector::DotProduct(rt2b, irt2b);
                        const double k12 = FVector::DotProduct(rt1a, irt2a) + FVector::DotProduct(rt1b, irt2b);
                        const double det = k11 * k22 - k12 * k12;
                        const double vt1 = FVector::DotProduct(vr2, t1);
                        const double vt2 = FVector::DotProduct(vr2, t2);
                        double dj1 = 0.0, dj2 = 0.0;
                        if (det > 1e-12) {
                            dj1 = -(k22 * vt1 - k12 * vt2) / det;
                            dj2 = -(-k12 * vt1 + k11 * vt2) / det;
                        } else {
                            if (k11 > 1e-12) dj1 = -vt1 / k11;
                            if (k22 > 1e-12) dj2 = -vt2 / k22;
                        }
                        double cand1 = isl.accum_jt1[ci] + dj1;
                        double cand2 = isl.accum_jt2[ci] + dj2;
                        const double mag = std::sqrt(cand1 * cand1 + cand2 * cand2);
                        if (mag > max_ft) {
                            const double sc = max_ft / mag;
                            cand1 *= sc;
                            cand2 *= sc;
                        }
                        const double djt1 = cand1 - isl.accum_jt1[ci];
                        const double djt2 = cand2 - isl.accum_jt2[ci];
                        isl.accum_jt1[ci] = cand1;
                        isl.accum_jt2[ci] = cand2;
                        const FVector imp_t = t1 * djt1 + t2 * djt2;
                        if (!imp_t.IsNearlyZero(1e-12)) {
                            if (A->type == VioBodyType::Dynamic) {
                                A->linear_velocity -= imp_t * A->inv_mass;
                                A->angular_velocity -= A->InvInertiaWorld(FVector::CrossProduct(ra, imp_t));
                            }
                            if (B->type == VioBodyType::Dynamic) {
                                B->linear_velocity += imp_t * B->inv_mass;
                                B->angular_velocity += B->InvInertiaWorld(FVector::CrossProduct(rb, imp_t));
                            }
                        }
                    }
                }
            }

            // 6. Joint Motors & Velocity Damping (pre-resolved body indices)
            for (const auto& rj : isl.joints) {
                const auto& d = rj.rt->desc;
                auto* A = body_ptrs[rj.idx_a];
                auto* B = body_ptrs[rj.idx_b];
                if (A->type != VioBodyType::Dynamic && B->type != VioBodyType::Dynamic) continue;

                if (d.enable_motor) {
                    if (d.type == EVioJointType::Hinge) {
                        FVector axis = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::UpVector);
                        double w_rel = FVector::DotProduct(B->angular_velocity - A->angular_velocity, axis);
                        double dw = d.motor_target_vel - w_rel;
                        double k = FVector::DotProduct(axis, A->InvInertiaWorld(axis)) +
                                   FVector::DotProduct(axis, B->InvInertiaWorld(axis));
                        if (k > 1e-12) {
                            double max_imp = std::fabs(d.motor_max_torque) * h;
                            double imp = FMath::Clamp(dw / k, -max_imp, max_imp);
                            if (A->type == VioBodyType::Dynamic) A->angular_velocity -= A->InvInertiaWorld(axis * imp);
                            if (B->type == VioBodyType::Dynamic) B->angular_velocity += B->InvInertiaWorld(axis * imp);
                        }
                    } else if (d.type == EVioJointType::Prismatic) {
                        FVector axis = A->rotation.RotateVector(d.local_axis_a).GetSafeNormal(1e-12, FVector::ForwardVector);
                        double v_rel = FVector::DotProduct(B->linear_velocity - A->linear_velocity, axis);
                        double dv = d.motor_target_vel - v_rel;
                        double k = A->inv_mass + B->inv_mass;
                        if (k > 1e-12) {
                            double max_imp = std::fabs(d.motor_max_torque) * h;
                            double imp = FMath::Clamp(dv / k, -max_imp, max_imp);
                            if (A->type == VioBodyType::Dynamic) A->linear_velocity -= axis * (imp * A->inv_mass);
                            if (B->type == VioBodyType::Dynamic) B->linear_velocity += axis * (imp * B->inv_mass);
                        }
                    }
                }

                if (d.damping > 1e-6) {
                    double damp = std::min(0.5, d.damping * h * 10.0);
                    FVector rel_w = B->angular_velocity - A->angular_velocity;
                    double wA = (A->type == VioBodyType::Dynamic) ? A->inv_mass : 0.0;
                    double wB = (B->type == VioBodyType::Dynamic) ? B->inv_mass : 0.0;
                    double w_sum = wA + wB;
                    if (w_sum > 1e-12) {
                        if (A->type == VioBodyType::Dynamic) A->angular_velocity += rel_w * (damp * wA / w_sum);
                        if (B->type == VioBodyType::Dynamic) B->angular_velocity -= rel_w * (damp * wB / w_sum);
                    }
                }
            }
        };

        if (active_island_indices.size() >= 2u) {
            JobSystem::Get().ParallelFor(active_island_indices.size(), 1u, [&](size_t begin, size_t end) {
                for (size_t k = begin; k < end; ++k) {
                    solveIsland(active_island_indices[k]);
                }
            });
        } else if (active_island_indices.size() == 1u) {
            solveIsland(active_island_indices[0]);
        }
        accum_parallel_solve_ms += (FPlatformTime::Seconds() - solve_t0) * 1000.0;

        // 5b. Update Persistent 4-Point Contact Manifold Cache (sequential & deterministic after join)
        for (auto it = manifold_cache_.begin(); it != manifold_cache_.end(); ) {
            auto& entry = it->second;
            auto* A = FindBody(entry.id_a);
            auto* B = entry.id_b.IsValid() ? FindBody(entry.id_b) : nullptr;
            if (!A || (entry.id_b.IsValid() && !B)) {
                it = manifold_cache_.erase(it);
                continue;
            }
            // Keep manifolds alive without aging while both bodies sleep
            const bool both_sleeping = A->is_sleeping && (!B || B->is_sleeping);
            if (!both_sleeping) {
                for (auto pit = entry.points.begin(); pit != entry.points.end(); ) {
                    ++pit->age;
                    const FVector wa = A->position + A->rotation.RotateVector(pit->local_a);
                    const FVector wb = B ? (B->position + B->rotation.RotateVector(pit->local_b)) : pit->local_b;
                    const FVector diff = wa - wb;
                    const FVector tangent_drift = diff - pit->normal * FVector::DotProduct(diff, pit->normal);
                    if (pit->age > 8 || tangent_drift.SizeSquared() > 9.0) {
                        pit = entry.points.erase(pit);
                    } else {
                        ++pit;
                    }
                }
            }
            if (entry.points.empty()) it = manifold_cache_.erase(it);
            else ++it;
        }
        for (size_t ii : active_island_indices) {
            const auto& isl = islands[ii];
            accum_warm_started += isl.warm_started;
            for (size_t ci = 0; ci < isl.contacts.size(); ++ci) {
                const auto& c = isl.contacts[ci];
                auto* A = FindBody(c.id_a);
                if (!A) continue;
                auto* B = c.is_static_world ? nullptr : FindBody(c.id_b);
                const Uuid7 id_b = B ? B->body_id : Uuid7::Nil();
                const UuidPairKey key = MakeCanonicalPair(A->body_id, id_b);
                auto& entry = manifold_cache_[key];
                entry.id_a = A->body_id;
                entry.id_b = id_b;
                const FVector la = c.is_box_manifold ? c.local_a : A->rotation.UnrotateVector(c.point_a - A->position);
                const FVector lb = (B && c.is_box_manifold) ? c.local_b : (B ? B->rotation.UnrotateVector(c.point_b - B->position) : c.point_b);
                bool merged = false;
                for (auto& pt : entry.points) {
                    if ((pt.local_a - la).SizeSquared() < 2.25) {
                        pt.local_a = la;
                        pt.local_b = lb;
                        pt.normal = c.normal;
                        pt.normal_impulse = isl.accum_jn[ci];
                        pt.age = 0;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    FVioManifoldPoint np;
                    np.local_a = la;
                    np.local_b = lb;
                    np.normal = c.normal;
                    np.normal_impulse = isl.accum_jn[ci];
                    np.age = 0;
                    if (entry.points.size() >= 4u) entry.points.erase(entry.points.begin());
                    entry.points.push_back(np);
                }
            }
        }

        if (sub == substeps - 1) {
            last_islands = std::move(islands);
        }
    }

    // 7. Sleeping Island Evaluation & Telemetry Stats
    uint32_t total_isl = static_cast<uint32_t>(last_islands.size());
    uint32_t sleeping_isl = 0;
    uint32_t active_isl = 0;
    uint32_t sleeping_bod = 0;

    for (const auto& isl : last_islands) {
        if (sleeping_enabled_ && !isl.has_active_motor && !isl.body_indices.empty()) {
            bool all_calm = true;
            double min_timer = 1e9;
            double max_delay = 0.0;
            for (size_t bi : isl.body_indices) {
                auto& b = *body_ptrs[bi];
                const double lin_spd = b.linear_velocity.Size();
                const double ang_spd = b.angular_velocity.Size();
                if (lin_spd > b.sleep_linear_thresh || ang_spd > b.sleep_angular_thresh ||
                    !b.force_accum.IsNearlyZero(1e-6) || !b.torque_accum.IsNearlyZero(1e-6)) {
                    all_calm = false;
                    break;
                }
                max_delay = std::max(max_delay, b.sleep_delay_s);
            }
            if (all_calm) {
                for (size_t bi : isl.body_indices) {
                    auto& b = *body_ptrs[bi];
                    if (!b.is_sleeping) b.sleep_timer += dt;
                    min_timer = std::min(min_timer, b.is_sleeping ? (max_delay + 1.0) : b.sleep_timer);
                }
                if (min_timer >= max_delay) {
                    for (size_t bi : isl.body_indices) {
                        auto& b = *body_ptrs[bi];
                        b.is_sleeping = true;
                        b.linear_velocity = FVector::ZeroVector;
                        b.angular_velocity = FVector::ZeroVector;
                        sleeping_bod++;
                    }
                    sleeping_isl++;
                } else {
                    active_isl++;
                }
            } else {
                for (size_t bi : isl.body_indices) {
                    auto& b = *body_ptrs[bi];
                    b.is_sleeping = false;
                    b.sleep_timer = 0.0;
                }
                active_isl++;
            }
        } else {
            active_isl++;
        }
    }

    last_stats_.total_islands = total_isl;
    last_stats_.active_islands = active_isl;
    last_stats_.sleeping_islands = sleeping_isl;
    last_stats_.sleeping_bodies = sleeping_bod;
    last_stats_.warm_started_contacts = accum_warm_started;
    last_stats_.parallel_solve_ms = accum_parallel_solve_ms;

    // Clear per-step force & torque accumulators
    for (size_t i = 0; i < n_bodies; ++i) {
        body_ptrs[i]->force_accum = FVector::ZeroVector;
        body_ptrs[i]->torque_accum = FVector::ZeroVector;
    }
}

// ============================================================================
// Ragdoll Creation from FReferenceSkeleton (strictly bone-index + UUIDv7)
// ============================================================================

FVioRagdollHandle CreateRagdollFromSkeleton(VioArticulatedWorld& world,
                                            const FReferenceSkeleton& ref_skel,
                                            const FTransform& root_xf) {
    FVioRagdollHandle handle;
    const int32 num_bones = ref_skel.GetNum();
    if (num_bones <= 0) return handle;

    const auto& poses = ref_skel.GetRefBonePose();
    std::vector<FTransform> cs_xf(static_cast<size_t>(num_bones), FTransform::Identity);
    std::vector<FTransform> ws_xf(static_cast<size_t>(num_bones), FTransform::Identity);
    std::vector<std::vector<int32>> children(static_cast<size_t>(num_bones));

    for (int32 i = 0; i < num_bones; ++i) {
        int32 parent = ref_skel.GetParentIndex(i);
        FTransform local_pose = (i < poses.Num()) ? poses[i] : FTransform::Identity;
        if (parent >= 0 && parent < i) {
            cs_xf[i] = local_pose * cs_xf[parent];
            children[parent].push_back(i);
        } else {
            cs_xf[i] = local_pose;
        }
        ws_xf[i] = cs_xf[i] * root_xf;
    }

    // Create one articulated capsule body per bone
    for (int32 i = 0; i < num_bones; ++i) {
        double bone_len = 22.0;
        if (!children[i].empty()) {
            double avg_len = 0.0;
            for (int32 ch : children[i]) {
                avg_len += (ws_xf[ch].Translation - ws_xf[i].Translation).Size();
            }
            avg_len /= static_cast<double>(children[i].size());
            if (avg_len > 2.0) bone_len = avg_len;
        } else {
            int32 p = ref_skel.GetParentIndex(i);
            if (p >= 0 && p < num_bones) {
                double plen = (ws_xf[i].Translation - ws_xf[p].Translation).Size();
                if (plen > 2.0) bone_len = plen * 0.6;
            }
        }

        double radius = FMath::Clamp(bone_len * 0.22, 4.0, 14.0);
        double half_h = std::max(radius, bone_len * 0.45);

        FVioArticulatedBody body;
        body.ragdoll_group_id = handle.ragdoll_id;
        body.type = VioBodyType::Dynamic;
        body.shape = FVioColliderShape::MakeCapsule(radius, half_h);
        body.position = ws_xf[i].Translation;
        body.rotation = ws_xf[i].Rotation.GetNormalized();
        body.mass = std::max(2.0, bone_len * 0.25);
        body.restitution = 0.1;
        body.friction = 0.6;
        body.linear_damping = 0.05;
        body.angular_damping = 0.15;

        Uuid7 bid = world.AddBody(body);
        handle.bone_to_body[i] = bid;
    }

    // Connect each child bone to its parent with a ConeTwist joint
    for (int32 i = 0; i < num_bones; ++i) {
        int32 parent = ref_skel.GetParentIndex(i);
        if (parent < 0 || parent >= num_bones) continue;

        auto it_p = handle.bone_to_body.find(parent);
        auto it_c = handle.bone_to_body.find(i);
        if (it_p == handle.bone_to_body.end() || it_c == handle.bone_to_body.end()) continue;

        FVector offset_world = ws_xf[i].Translation - ws_xf[parent].Translation;
        FVector axis_world = offset_world.GetSafeNormal(1e-8, FVector::UpVector);

        FVioJointDesc jd;
        jd.type = EVioJointType::ConeTwist;
        jd.body_a = it_p->second;
        jd.body_b = it_c->second;
        jd.local_anchor_a = ws_xf[parent].Rotation.UnrotateVector(offset_world);
        jd.local_anchor_b = FVector::ZeroVector;
        jd.local_axis_a = ws_xf[parent].Rotation.UnrotateVector(axis_world).GetSafeNormal(1e-8, FVector::UpVector);
        jd.local_axis_b = ws_xf[i].Rotation.UnrotateVector(axis_world).GetSafeNormal(1e-8, FVector::UpVector);
        jd.enable_limits = true;
        jd.swing_limit_rad = 0.75; // ~43 deg
        jd.twist_limit_rad = 0.45; // ~26 deg
        jd.stiffness = 0.95;
        jd.damping = 0.2;

        Uuid7 jid = world.AddJoint(jd);
        handle.joint_ids.push_back(jid);
    }

    return handle;
}

} // namespace ooo
