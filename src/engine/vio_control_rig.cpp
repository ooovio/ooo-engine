#include "ooovio/vio_control_rig.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {

bool IsDescendantBone(const FReferenceSkeleton* RefSkeleton, int32 CandidateBone, int32 AncestorBone) {
    if (!RefSkeleton || RefSkeleton->GetNum() <= 0) return false;
    int32 cur = RefSkeleton->GetParentIndex(CandidateBone);
    int32 guard = 0;
    const int32 max_depth = RefSkeleton->GetNum() + 1;
    while (cur != INDEX_NONE && guard++ < max_depth) {
        if (cur == AncestorBone) return true;
        cur = RefSkeleton->GetParentIndex(cur);
    }
    return false;
}

FVector PickOrthogonalAxis(const FVector& unit_dir) {
    const FVector candidate = (std::fabs(unit_dir.X) < 0.9) ? FVector::ForwardVector : FVector::RightVector;
    return FVector::CrossProduct(unit_dir, candidate).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
}

void ApplyAimSolver(const FReferenceSkeleton* RefSkeleton,
                    const FTransform& ComponentToWorld,
                    int32 BoneIndex,
                    const FVector& AimAxis,
                    const FVector& TargetLocation,
                    bool bTargetInWorldSpace,
                    float Weight,
                    bool bMaintainChildOffsets,
                    TArray<FTransform>& io_poses) {
    if (!io_poses.IsValidIndex(BoneIndex)) return;
    const double w = static_cast<double>(FMath::Clamp(Weight, 0.0f, 1.0f));
    if (w <= 1e-6) return;

    const FVector pivot = io_poses[BoneIndex].GetLocation();
    const FVector target_cs = bTargetInWorldSpace
        ? ComponentToWorld.InverseTransformPosition(TargetLocation)
        : TargetLocation;

    const FVector to_target = target_cs - pivot;
    if (to_target.SizeSquared() <= 1e-10) return;

    const FVector desired_dir = to_target.GetSafeNormal();
    const FVector local_aim_axis = AimAxis.GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
    const FVector current_dir = io_poses[BoneIndex].GetRotation()
        .RotateVector(local_aim_axis)
        .GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);

    const FQuat full_delta = FQuat::FindBetweenNormals(current_dir, desired_dir);
    const FQuat delta = FQuat::Slerp(FQuat::Identity, full_delta, w).GetNormalized();

    io_poses[BoneIndex].Rotation = (delta * io_poses[BoneIndex].Rotation).GetNormalized();

    if (bMaintainChildOffsets && RefSkeleton) {
        const int32 num_bones = io_poses.Num();
        for (int32 i = 0; i < num_bones; ++i) {
            if (i == BoneIndex) continue;
            if (!IsDescendantBone(RefSkeleton, i, BoneIndex)) continue;
            const FVector rel = io_poses[i].Translation - pivot;
            io_poses[i].Translation = pivot + delta.RotateVector(rel);
            io_poses[i].Rotation = (delta * io_poses[i].Rotation).GetNormalized();
        }
    }
}

void ApplyTwoBoneIKSolver(int32 RootBoneIndex,
                          int32 MidBoneIndex,
                          int32 EffectorBoneIndex,
                          const FVector& TargetCS,
                          const FVector& PoleVector,
                          float Weight,
                          TArray<FTransform>& io_poses) {
    if (!io_poses.IsValidIndex(RootBoneIndex) ||
        !io_poses.IsValidIndex(MidBoneIndex) ||
        !io_poses.IsValidIndex(EffectorBoneIndex)) {
        return;
    }
    const double w = static_cast<double>(FMath::Clamp(Weight, 0.0f, 1.0f));
    if (w <= 1e-6) return;

    const FVector A = io_poses[RootBoneIndex].GetLocation();
    const FVector B = io_poses[MidBoneIndex].GetLocation();
    const FVector C = io_poses[EffectorBoneIndex].GetLocation();

    const FVector target_cs = FMath::Lerp(C, TargetCS, w);
    const FVector ab = B - A;
    const FVector bc = C - B;
    const double L1 = ab.Size();
    const double L2 = bc.Size();
    if (L1 <= 1e-4 || L2 <= 1e-4) return;

    const FVector at = target_cs - A;
    const double raw_dist = at.Size();
    const double min_dist = std::fabs(L1 - L2) + 1e-3;
    const double max_dist = (L1 + L2) - 1e-3;
    const double d = FMath::Clamp(raw_dist, min_dist, max_dist);
    const FVector u = (raw_dist > 1e-6) ? (at / raw_dist) : FVector::DownVector;

    FVector pole_proj = PoleVector - u * FVector::DotProduct(PoleVector, u);
    if (pole_proj.SizeSquared() <= 1e-8) {
        pole_proj = ab - u * FVector::DotProduct(ab, u);
    }
    const FVector v = (pole_proj.SizeSquared() > 1e-8)
        ? pole_proj.GetSafeNormal()
        : PickOrthogonalAxis(u);

    const double cos_alpha = FMath::Clamp((L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d), -1.0, 1.0);
    const double sin_alpha = std::sqrt(std::max(0.0, 1.0 - cos_alpha * cos_alpha));

    const FVector new_B = A + u * (L1 * cos_alpha) + v * (L1 * sin_alpha);
    const FVector new_C = A + u * d;

    const FVector old_ab_dir = ab / L1;
    const FVector new_ab_dir = (new_B - A).GetSafeNormal(SMALL_NUMBER, old_ab_dir);
    const FQuat q_root = FQuat::FindBetweenNormals(old_ab_dir, new_ab_dir);
    io_poses[RootBoneIndex].Rotation = (q_root * io_poses[RootBoneIndex].Rotation).GetNormalized();

    const FVector old_bc_dir = bc / L2;
    const FVector new_bc_dir = (new_C - new_B).GetSafeNormal(SMALL_NUMBER, old_bc_dir);
    const FQuat q_mid = FQuat::FindBetweenNormals(old_bc_dir, new_bc_dir);
    io_poses[MidBoneIndex].Translation = new_B;
    io_poses[MidBoneIndex].Rotation = (q_mid * io_poses[MidBoneIndex].Rotation).GetNormalized();

    io_poses[EffectorBoneIndex].Translation = new_C;
}

void ApplyFabrikSolver(const TArray<int32>& Chain,
                       const FVector& TargetCS,
                       int32 MaxIterations,
                       double PrecisionCm,
                       float Weight,
                       TArray<FTransform>& io_poses) {
    const int32 n = Chain.Num();
    if (n < 2) return;
    const double w = static_cast<double>(FMath::Clamp(Weight, 0.0f, 1.0f));
    if (w <= 1e-6) return;

    for (int32 i = 0; i < n; ++i) {
        if (!io_poses.IsValidIndex(Chain[i])) return;
    }

    std::vector<FVector> orig_pos(static_cast<size_t>(n));
    std::vector<FVector> pos(static_cast<size_t>(n));
    std::vector<double> seg_len(static_cast<size_t>(n - 1));
    double total_len = 0.0;

    for (int32 i = 0; i < n; ++i) {
        orig_pos[static_cast<size_t>(i)] = io_poses[Chain[i]].GetLocation();
        pos[static_cast<size_t>(i)] = orig_pos[static_cast<size_t>(i)];
    }
    for (int32 i = 0; i < n - 1; ++i) {
        seg_len[static_cast<size_t>(i)] = (pos[static_cast<size_t>(i + 1)] - pos[static_cast<size_t>(i)]).Size();
        total_len += seg_len[static_cast<size_t>(i)];
    }
    if (total_len <= 1e-4) return;

    const FVector root_pos = pos[0];
    const FVector blended_target = FMath::Lerp(pos[static_cast<size_t>(n - 1)], TargetCS, w);
    const double root_to_target = (blended_target - root_pos).Size();

    if (root_to_target >= total_len) {
        const FVector dir = (blended_target - root_pos).GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        for (int32 i = 0; i < n - 1; ++i) {
            pos[static_cast<size_t>(i + 1)] = pos[static_cast<size_t>(i)] + dir * seg_len[static_cast<size_t>(i)];
        }
    } else {
        const int32 iters = FMath::Max(1, MaxIterations);
        const double tol = std::max(1e-4, PrecisionCm);
        for (int32 it = 0; it < iters; ++it) {
            if ((pos[static_cast<size_t>(n - 1)] - blended_target).Size() <= tol) break;

            // Forward reaching (tip -> root)
            pos[static_cast<size_t>(n - 1)] = blended_target;
            for (int32 i = n - 2; i >= 0; --i) {
                const FVector delta = pos[static_cast<size_t>(i)] - pos[static_cast<size_t>(i + 1)];
                const double dist = delta.Size();
                const FVector dir = (dist > 1e-6) ? (delta / dist) : FVector::UpVector;
                pos[static_cast<size_t>(i)] = pos[static_cast<size_t>(i + 1)] + dir * seg_len[static_cast<size_t>(i)];
            }

            // Backward reaching (root -> tip)
            pos[0] = root_pos;
            for (int32 i = 0; i < n - 1; ++i) {
                const FVector delta = pos[static_cast<size_t>(i + 1)] - pos[static_cast<size_t>(i)];
                const double dist = delta.Size();
                const FVector dir = (dist > 1e-6) ? (delta / dist) : FVector::UpVector;
                pos[static_cast<size_t>(i + 1)] = pos[static_cast<size_t>(i)] + dir * seg_len[static_cast<size_t>(i)];
            }
        }
    }

    // Write solved positions and swing-orientations back to bone poses
    for (int32 i = 0; i < n - 1; ++i) {
        const FVector old_dir = (orig_pos[static_cast<size_t>(i + 1)] - orig_pos[static_cast<size_t>(i)]).GetSafeNormal();
        const FVector new_dir = (pos[static_cast<size_t>(i + 1)] - pos[static_cast<size_t>(i)]).GetSafeNormal();
        io_poses[Chain[i]].Translation = pos[static_cast<size_t>(i)];
        if (!old_dir.IsZero() && !new_dir.IsZero()) {
            const FQuat swing = FQuat::FindBetweenNormals(old_dir, new_dir);
            io_poses[Chain[i]].Rotation = (swing * io_poses[Chain[i]].Rotation).GetNormalized();
        }
    }
    io_poses[Chain[n - 1]].Translation = pos[static_cast<size_t>(n - 1)];
}

void ApplySpringSolver(const FReferenceSkeleton* RefSkeleton,
                       int32 BoneIndex,
                       float Stiffness,
                       float Damping,
                       float Mass,
                       const FVector& Gravity,
                       double MaxDisplacementCm,
                       float Weight,
                       bool& bInitialized,
                       FVector& CurrentPosition,
                       FVector& Velocity,
                       double clamped_dt,
                       TArray<FTransform>& io_poses) {
    if (!io_poses.IsValidIndex(BoneIndex)) return;
    const double w = static_cast<double>(FMath::Clamp(Weight, 0.0f, 1.0f));

    const FVector target_pos = io_poses[BoneIndex].GetLocation();
    if (!bInitialized) {
        CurrentPosition = target_pos;
        Velocity = FVector::ZeroVector;
        bInitialized = true;
        return;
    }

    if (clamped_dt > 0.0) {
        const double mass = std::max(1e-3, static_cast<double>(Mass));
        const double k = std::max(0.0, static_cast<double>(Stiffness));
        const double c = std::max(0.0, static_cast<double>(Damping));
        constexpr double kMaxSubstep = 1.0 / 120.0;
        const int substeps = std::max(1, static_cast<int>(std::ceil(clamped_dt / kMaxSubstep)));
        const double sub_dt = clamped_dt / static_cast<double>(substeps);

        for (int step = 0; step < substeps; ++step) {
            const FVector disp = target_pos - CurrentPosition;
            const FVector force = disp * k - Velocity * c + Gravity * mass;
            Velocity += (force / mass) * sub_dt;
            CurrentPosition += Velocity * sub_dt;

            if (MaxDisplacementCm > 0.0) {
                const FVector offset = CurrentPosition - target_pos;
                const double dist = offset.Size();
                if (dist > MaxDisplacementCm) {
                    const FVector dir = offset / dist;
                    CurrentPosition = target_pos + dir * MaxDisplacementCm;
                    const double outward_v = FVector::DotProduct(Velocity, dir);
                    if (outward_v > 0.0) {
                        Velocity -= dir * outward_v;
                    }
                }
            }
        }
    }

    const FVector final_pos = FMath::Lerp(target_pos, CurrentPosition, w);
    io_poses[BoneIndex].Translation = final_pos;

    if (RefSkeleton) {
        const int32 parent_idx = RefSkeleton->GetParentIndex(BoneIndex);
        if (io_poses.IsValidIndex(parent_idx)) {
            const FVector p_pos = io_poses[parent_idx].GetLocation();
            const FVector old_dir = (target_pos - p_pos).GetSafeNormal();
            const FVector new_dir = (final_pos - p_pos).GetSafeNormal();
            if (!old_dir.IsZero() && !new_dir.IsZero()) {
                const FQuat swing = FQuat::FindBetweenNormals(old_dir, new_dir);
                io_poses[BoneIndex].Rotation = (swing * io_poses[BoneIndex].Rotation).GetNormalized();
            }
        }
    }
}

void BuildTopologicalBoneOrder(const FReferenceSkeleton& ref_skel,
                               int32 num_bones,
                               std::vector<int32>& out_parent,
                               std::vector<int32>& out_order) {
    out_parent.assign(static_cast<size_t>(num_bones), INDEX_NONE);
    std::vector<int32> indegree(static_cast<size_t>(num_bones), 0);
    std::vector<std::vector<int32>> children(static_cast<size_t>(num_bones));

    for (int32 i = 0; i < num_bones; ++i) {
        int32 p = (i < ref_skel.GetNum()) ? ref_skel.GetParentIndex(i) : INDEX_NONE;
        if (p < 0 || p >= num_bones || p == i) p = INDEX_NONE;
        out_parent[static_cast<size_t>(i)] = p;
        if (p != INDEX_NONE) {
            children[static_cast<size_t>(p)].push_back(i);
            indegree[static_cast<size_t>(i)]++;
        }
    }

    std::queue<int32> q;
    for (int32 i = 0; i < num_bones; ++i) {
        if (indegree[static_cast<size_t>(i)] == 0) q.push(i);
    }

    out_order.clear();
    out_order.reserve(static_cast<size_t>(num_bones));
    std::vector<uint8> visited(static_cast<size_t>(num_bones), 0u);
    while (!q.empty()) {
        const int32 u = q.front();
        q.pop();
        visited[static_cast<size_t>(u)] = 1u;
        out_order.push_back(u);
        for (int32 v : children[static_cast<size_t>(u)]) {
            if (--indegree[static_cast<size_t>(v)] == 0) {
                q.push(v);
            }
        }
    }
    for (int32 i = 0; i < num_bones; ++i) {
        if (!visited[static_cast<size_t>(i)]) out_order.push_back(i);
    }
}

void RecomputeCSFromLocal(const std::vector<int32>& parent_of,
                          const std::vector<int32>& topo_order,
                          const TArray<FTransform>& local_pose,
                          TArray<FTransform>& out_cs_pose) {
    const int32 n = local_pose.Num();
    out_cs_pose.SetNum(n);
    for (int32 idx : topo_order) {
        const int32 p = parent_of[static_cast<size_t>(idx)];
        if (p != INDEX_NONE) {
            out_cs_pose[idx] = local_pose[idx] * out_cs_pose[p];
        } else {
            out_cs_pose[idx] = local_pose[idx];
        }
    }
}

void ExtractLocalFromCS(const std::vector<int32>& parent_of,
                        const TArray<FTransform>& cs_pose,
                        TArray<FTransform>& out_local_pose) {
    const int32 n = cs_pose.Num();
    out_local_pose.SetNum(n);
    for (int32 i = 0; i < n; ++i) {
        const int32 p = parent_of[static_cast<size_t>(i)];
        if (p != INDEX_NONE) {
            out_local_pose[i] = cs_pose[i].GetRelativeTransform(cs_pose[p]);
        } else {
            out_local_pose[i] = cs_pose[i];
        }
    }
}

bool SolveSymmetricPositiveDefiniteCholesky(const std::vector<double>& A,
                                            const std::vector<double>& b,
                                            std::vector<double>& out_x,
                                            size_t dim) {
    std::vector<double> L(dim * dim, 0.0);
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = A[i * dim + j];
            for (size_t k = 0; k < j; ++k) {
                sum -= L[i * dim + k] * L[j * dim + k];
            }
            if (i == j) {
                if (sum <= 1e-12) return false;
                L[i * dim + j] = std::sqrt(sum);
            } else {
                L[i * dim + j] = sum / L[j * dim + j];
            }
        }
    }

    std::vector<double> z(dim, 0.0);
    for (size_t i = 0; i < dim; ++i) {
        double sum = b[i];
        for (size_t k = 0; k < i; ++k) {
            sum -= L[i * dim + k] * z[k];
        }
        z[i] = sum / L[i * dim + i];
    }

    out_x.assign(dim, 0.0);
    for (size_t i = dim; i-- > 0;) {
        double sum = z[i];
        for (size_t k = i + 1; k < dim; ++k) {
            sum -= L[k * dim + i] * out_x[k];
        }
        out_x[i] = sum / L[i * dim + i];
    }
    return true;
}

} // namespace

namespace ooovio {

FVioFbikResult FVioFullBodyIKSolver::Solve(const FReferenceSkeleton& ref_skel,
                                           TArray<FTransform>& in_out_cs_pose,
                                           const std::vector<FVioFbikEffector>& effectors,
                                           int32 pelvis_bone,
                                           int max_iterations,
                                           double damping,
                                           double tolerance_cm) const {
    FVioFbikResult result;
    const int32 num_bones = in_out_cs_pose.Num();
    if (num_bones <= 0 || effectors.empty()) {
        return result;
    }

    std::vector<int32> parent_of;
    std::vector<int32> topo_order;
    BuildTopologicalBoneOrder(ref_skel, num_bones, parent_of, topo_order);

    TArray<FTransform> local_pose;
    ExtractLocalFromCS(parent_of, in_out_cs_pose, local_pose);
    TArray<FTransform> cs_pose = in_out_cs_pose;

    // Filter active position effectors
    std::vector<const FVioFbikEffector*> active_pos;
    active_pos.reserve(effectors.size());
    for (const auto& eff : effectors) {
        if (eff.bone_index >= 0 && eff.bone_index < num_bones && eff.pos_weight > 1e-5f) {
            active_pos.push_back(&eff);
        }
    }

    const bool valid_pelvis = (pelvis_bone >= 0 && pelvis_bone < num_bones);
    const size_t K = active_pos.size();

    if (K > 0) {
        std::vector<uint8> is_pelvis_desc(K, 0u);
        std::vector<std::vector<size_t>> joint_to_effectors(static_cast<size_t>(num_bones));
        std::vector<std::vector<int32>> effector_ancestors(K);

        for (size_t k = 0; k < K; ++k) {
            const int32 eb = active_pos[k]->bone_index;
            if (valid_pelvis && eb == pelvis_bone) {
                is_pelvis_desc[k] = 1u;
            }
            int32 cur = parent_of[static_cast<size_t>(eb)];
            int32 guard = 0;
            while (cur != INDEX_NONE && guard++ <= num_bones) {
                effector_ancestors[k].push_back(cur);
                joint_to_effectors[static_cast<size_t>(cur)].push_back(k);
                if (valid_pelvis && cur == pelvis_bone) {
                    is_pelvis_desc[k] = 1u;
                    break; // Pelvis is the mobile root of the full-body IK solve
                }
                cur = parent_of[static_cast<size_t>(cur)];
            }
        }

        // Collect list of active rotating joints and compute scale-invariant joint compliances
        std::vector<int32> active_joints;
        std::vector<double> joint_compliance(static_cast<size_t>(num_bones), 0.0);
        double max_lever = 10.0;
        for (int32 j = 0; j < num_bones; ++j) {
            const auto& eff_list = joint_to_effectors[static_cast<size_t>(j)];
            if (eff_list.empty()) continue;
            active_joints.push_back(j);
            for (size_t k : eff_list) {
                const double dist = (cs_pose[active_pos[k]->bone_index].Translation - cs_pose[j].Translation).Size();
                max_lever = std::max(max_lever, dist);
            }
        }

        const double inv_lever_sq = 1.0 / (max_lever * max_lever);
        for (int32 j : active_joints) {
            const size_t n_eff = joint_to_effectors[static_cast<size_t>(j)].size();
            double mobility = 1.0;
            if (valid_pelvis && j == pelvis_bone) {
                mobility = 0.45;
            } else if (n_eff >= 2u) {
                mobility = 0.70; // Shared spine/torso joints bend slightly less than limbs
            }
            joint_compliance[static_cast<size_t>(j)] = mobility * inv_lever_sq;
        }

        // Check if any active effector is a descendant of pelvis
        bool any_pelvis_desc = false;
        for (size_t k = 0; k < K; ++k) {
            if (is_pelvis_desc[k]) { any_pelvis_desc = true; break; }
        }
        const double pelvis_compliance = (valid_pelvis && any_pelvis_desc) ? 0.65 : 0.0;

        auto evalPoseError = [&](const TArray<FTransform>& pose, double& out_max_err) -> double {
            double w_err_sq = 0.0;
            out_max_err = 0.0;
            for (size_t k = 0; k < K; ++k) {
                const FVector err = active_pos[k]->target_cs - pose[active_pos[k]->bone_index].Translation;
                const double e_len = err.Size();
                const double wk = static_cast<double>(FMath::Clamp(active_pos[k]->pos_weight, 0.0f, 1.0f));
                w_err_sq += wk * err.SizeSquared();
                out_max_err = std::max(out_max_err, e_len);
            }
            return w_err_sq;
        };

        const size_t dim = 3u * K;
        std::vector<double> A_base(dim * dim, 0.0);
        std::vector<double> A_damped(dim * dim, 0.0);
        std::vector<double> rhs(dim, 0.0);
        std::vector<double> y_sol(dim, 0.0);

        const int iters_cap = std::max(1, max_iterations);
        const double base_lambda = std::max(1e-4, damping);
        double adaptive_lambda = base_lambda;
        const double tol = std::max(1e-4, tolerance_cm);

        double cur_max_err = 0.0;
        double cur_err_sq = evalPoseError(cs_pose, cur_max_err);
        result.max_position_error_cm = cur_max_err;

        for (int iter = 0; iter < iters_cap; ++iter) {
            if (cur_max_err <= tol) break;
            result.iterations = iter + 1;

            // Assemble task-space residual e and symmetric Gram matrix A_base = J W^-1 J^T
            std::fill(A_base.begin(), A_base.end(), 0.0);
            for (size_t k = 0; k < K; ++k) {
                const FVector e = active_pos[k]->target_cs - cs_pose[active_pos[k]->bone_index].Translation;
                rhs[3u * k + 0u] = e.X;
                rhs[3u * k + 1u] = e.Y;
                rhs[3u * k + 2u] = e.Z;
            }

            if (pelvis_compliance > 0.0) {
                for (size_t a = 0; a < K; ++a) {
                    if (!is_pelvis_desc[a]) continue;
                    for (size_t b = a; b < K; ++b) {
                        if (!is_pelvis_desc[b]) continue;
                        for (size_t d = 0; d < 3u; ++d) {
                            A_base[(3u * a + d) * dim + (3u * b + d)] += pelvis_compliance;
                            if (a != b) {
                                A_base[(3u * b + d) * dim + (3u * a + d)] += pelvis_compliance;
                            }
                        }
                    }
                }
            }

            for (int32 j : active_joints) {
                const double cj = joint_compliance[static_cast<size_t>(j)];
                const FVector pj = cs_pose[j].Translation;
                const auto& eff_list = joint_to_effectors[static_cast<size_t>(j)];
                const size_t cnt = eff_list.size();
                for (size_t ia = 0; ia < cnt; ++ia) {
                    const size_t a = eff_list[ia];
                    const FVector ra = cs_pose[active_pos[a]->bone_index].Translation - pj;
                    const double ra_v[3] = {ra.X, ra.Y, ra.Z};
                    for (size_t ib = ia; ib < cnt; ++ib) {
                        const size_t b = eff_list[ib];
                        const FVector rb = cs_pose[active_pos[b]->bone_index].Translation - pj;
                        const double rb_v[3] = {rb.X, rb.Y, rb.Z};
                        const double dot_ab = FVector::DotProduct(ra, rb);
                        for (size_t r = 0; r < 3u; ++r) {
                            for (size_t c = 0; c < 3u; ++c) {
                                const double val = cj * (((r == c) ? dot_ab : 0.0) - rb_v[r] * ra_v[c]);
                                A_base[(3u * a + r) * dim + (3u * b + c)] += val;
                                if (a != b) {
                                    A_base[(3u * b + c) * dim + (3u * a + r)] += val;
                                }
                            }
                        }
                    }
                }
            }

            // Levenberg-Marquardt damped step with backtracking guarantee
            bool accepted = false;
            for (int lm_try = 0; lm_try < 5; ++lm_try) {
                A_damped = A_base;
                const double lam_sq = adaptive_lambda * adaptive_lambda;
                for (size_t k = 0; k < K; ++k) {
                    const double wk = std::max(1e-4, static_cast<double>(FMath::Clamp(active_pos[k]->pos_weight, 0.0f, 1.0f)));
                    const double diag_add = lam_sq / wk;
                    A_damped[(3u * k + 0u) * dim + (3u * k + 0u)] += diag_add;
                    A_damped[(3u * k + 1u) * dim + (3u * k + 1u)] += diag_add;
                    A_damped[(3u * k + 2u) * dim + (3u * k + 2u)] += diag_add;
                }

                if (!SolveSymmetricPositiveDefiniteCholesky(A_damped, rhs, y_sol, dim)) {
                    adaptive_lambda = std::min(10.0, adaptive_lambda * 3.0);
                    continue;
                }

                // Recover pelvis translation step delta_p = c_pelvis * sum y_k
                FVector delta_pelvis = FVector::ZeroVector;
                if (pelvis_compliance > 0.0) {
                    for (size_t k = 0; k < K; ++k) {
                        if (!is_pelvis_desc[k]) continue;
                        delta_pelvis.X += y_sol[3u * k + 0u];
                        delta_pelvis.Y += y_sol[3u * k + 1u];
                        delta_pelvis.Z += y_sol[3u * k + 2u];
                    }
                    delta_pelvis *= pelvis_compliance;
                    const double p_len = delta_pelvis.Size();
                    constexpr double kMaxPelvisStepCm = 30.0;
                    if (p_len > kMaxPelvisStepCm) {
                        delta_pelvis *= (kMaxPelvisStepCm / p_len);
                    }
                }

                // Apply candidate pelvis shift + joint rotations in bone-local frame (exact bone-length preservation)
                TArray<FTransform> cand_local = local_pose;
                if (pelvis_compliance > 0.0 && !delta_pelvis.IsNearlyZero(1e-8)) {
                    const int32 p_pelvis = parent_of[static_cast<size_t>(pelvis_bone)];
                    if (p_pelvis != INDEX_NONE) {
                        cand_local[pelvis_bone].Translation += cs_pose[p_pelvis].InverseTransformVector(delta_pelvis);
                    } else {
                        cand_local[pelvis_bone].Translation += delta_pelvis;
                    }
                }

                constexpr double kMaxAngStepRad = 0.55;
                for (int32 j : active_joints) {
                    const double cj = joint_compliance[static_cast<size_t>(j)];
                    const FVector pj = cs_pose[j].Translation;
                    FVector omega = FVector::ZeroVector;
                    for (size_t k : joint_to_effectors[static_cast<size_t>(j)]) {
                        const FVector rk = cs_pose[active_pos[k]->bone_index].Translation - pj;
                        const FVector yk(y_sol[3u * k + 0u], y_sol[3u * k + 1u], y_sol[3u * k + 2u]);
                        omega += FVector::CrossProduct(rk, yk);
                    }
                    omega *= cj;
                    const double ang = omega.Size();
                    if (ang <= 1e-8) continue;
                    const double clamped_ang = std::min(ang, kMaxAngStepRad);
                    const FQuat dq_cs(omega / ang, clamped_ang);

                    const int32 pj_parent = parent_of[static_cast<size_t>(j)];
                    if (pj_parent != INDEX_NONE) {
                        const FQuat r_parent = cs_pose[pj_parent].Rotation;
                        const FQuat dq_local = (r_parent.Inverse() * dq_cs * r_parent).GetNormalized();
                        cand_local[j].Rotation = (dq_local * cand_local[j].Rotation).GetNormalized();
                    } else {
                        cand_local[j].Rotation = (dq_cs * cand_local[j].Rotation).GetNormalized();
                    }
                }

                TArray<FTransform> cand_cs;
                RecomputeCSFromLocal(parent_of, topo_order, cand_local, cand_cs);
                double cand_max_err = 0.0;
                const double cand_err_sq = evalPoseError(cand_cs, cand_max_err);

                if (cand_err_sq <= cur_err_sq + 1e-6) {
                    local_pose = std::move(cand_local);
                    cs_pose = std::move(cand_cs);
                    cur_err_sq = cand_err_sq;
                    cur_max_err = cand_max_err;
                    result.pelvis_shift_cs += delta_pelvis;
                    result.max_position_error_cm = cur_max_err;
                    adaptive_lambda = std::max(base_lambda, adaptive_lambda * 0.65);
                    accepted = true;
                    break;
                }

                adaptive_lambda = std::min(10.0, adaptive_lambda * 2.5);
            }

            if (!accepted) {
                // Break potential straight-limb collinear singularity with a tiny orthogonal mid-joint bend
                bool kicked = false;
                for (size_t k = 0; k < K; ++k) {
                    const FVector e = active_pos[k]->target_cs - cs_pose[active_pos[k]->bone_index].Translation;
                    if (e.Size() <= tol || effector_ancestors[k].empty()) continue;
                    const int32 mid_j = effector_ancestors[k][0];
                    const FVector r = cs_pose[active_pos[k]->bone_index].Translation - cs_pose[mid_j].Translation;
                    if (r.SizeSquared() <= 1e-6) continue;
                    const FVector kick_axis = PickOrthogonalAxis(r.GetSafeNormal());
                    const FQuat dq_cs(kick_axis, 0.03);
                    const int32 pj_parent = parent_of[static_cast<size_t>(mid_j)];
                    if (pj_parent != INDEX_NONE) {
                        const FQuat r_parent = cs_pose[pj_parent].Rotation;
                        const FQuat dq_local = (r_parent.Inverse() * dq_cs * r_parent).GetNormalized();
                        local_pose[mid_j].Rotation = (dq_local * local_pose[mid_j].Rotation).GetNormalized();
                    } else {
                        local_pose[mid_j].Rotation = (dq_cs * local_pose[mid_j].Rotation).GetNormalized();
                    }
                    kicked = true;
                }
                if (kicked) {
                    RecomputeCSFromLocal(parent_of, topo_order, local_pose, cs_pose);
                    cur_err_sq = evalPoseError(cs_pose, cur_max_err);
                    result.max_position_error_cm = cur_max_err;
                    adaptive_lambda = base_lambda;
                } else {
                    break;
                }
            }
        }
    }

    // Apply optional effector target rotations cleanly in component space
    bool any_rot_applied = false;
    for (const auto& eff : effectors) {
        if (!eff.use_rotation || eff.rot_weight <= 1e-5f) continue;
        if (eff.bone_index < 0 || eff.bone_index >= num_bones) continue;
        const double rw = static_cast<double>(FMath::Clamp(eff.rot_weight, 0.0f, 1.0f));
        const FQuat desired_cs = FQuat::Slerp(cs_pose[eff.bone_index].Rotation,
                                              eff.target_rot_cs.GetNormalized(), rw).GetNormalized();
        const int32 p = parent_of[static_cast<size_t>(eff.bone_index)];
        if (p != INDEX_NONE) {
            local_pose[eff.bone_index].Rotation = (cs_pose[p].Rotation.Inverse() * desired_cs).GetNormalized();
        } else {
            local_pose[eff.bone_index].Rotation = desired_cs;
        }
        any_rot_applied = true;
    }
    if (any_rot_applied) {
        RecomputeCSFromLocal(parent_of, topo_order, local_pose, cs_pose);
    }

    in_out_cs_pose = std::move(cs_pose);
    return result;
}

} // namespace ooovio

ooovio::Uuid7 UVioControlRig::AddNode(const FVioRigNode& Node) {
    FVioRigNode copy = Node;
    if (!copy.NodeId.IsValid()) copy.NodeId = ooovio::Uuid7::New();
    const ooovio::Uuid7 id = copy.NodeId;
    Nodes.Add(std::move(copy));
    return id;
}

ooovio::Uuid7 UVioControlRig::AddModifyTransformNode(int32 BoneIndex,
                                                     const FTransform& Transform,
                                                     EVioRigTransformMode Mode,
                                                     float Weight,
                                                     bool bPropagateToChildren) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::ModifyTransform;
    n.BoneIndex = BoneIndex;
    n.Transform = Transform;
    n.TransformMode = Mode;
    n.Weight = Weight;
    n.bPropagateToChildren = bPropagateToChildren;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddTwoBoneIKNode(int32 RootBoneIndex,
                                               int32 MidBoneIndex,
                                               int32 EffectorBoneIndex,
                                               const FVector& EffectorTarget,
                                               const FVector& PoleVector,
                                               float Weight,
                                               bool bTargetInWorldSpace) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::TwoBoneIK;
    n.RootBoneIndex = RootBoneIndex;
    n.MidBoneIndex = MidBoneIndex;
    n.EffectorBoneIndex = EffectorBoneIndex;
    n.EffectorTarget = EffectorTarget;
    n.PoleVector = PoleVector;
    n.Weight = Weight;
    n.bTargetInWorldSpace = bTargetInWorldSpace;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddAimConstraintNode(int32 BoneIndex,
                                                   const FVector& AimAxis,
                                                   const FVector& TargetLocation,
                                                   float Weight,
                                                   bool bTargetInWorldSpace,
                                                   bool bMaintainChildOffsets) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::AimConstraint;
    n.BoneIndex = BoneIndex;
    n.AimAxis = AimAxis;
    n.TargetLocation = TargetLocation;
    n.Weight = Weight;
    n.bTargetInWorldSpace = bTargetInWorldSpace;
    n.bMaintainChildOffsets = bMaintainChildOffsets;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddFabrikNode(const TArray<int32>& ChainBoneIndices,
                                            const FVector& EffectorTarget,
                                            int32 MaxIterations,
                                            double PrecisionCm,
                                            float Weight,
                                            bool bTargetInWorldSpace) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::FABRIK;
    n.ChainBoneIndices = ChainBoneIndices;
    n.EffectorTarget = EffectorTarget;
    n.MaxIterations = MaxIterations;
    n.PrecisionCm = PrecisionCm;
    n.Weight = Weight;
    n.bTargetInWorldSpace = bTargetInWorldSpace;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddSpringInterpolateNode(int32 BoneIndex,
                                                       float Stiffness,
                                                       float Damping,
                                                       float Mass,
                                                       const FVector& Gravity,
                                                       double MaxDisplacementCm,
                                                       float Weight) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::SpringInterpolate;
    n.BoneIndex = BoneIndex;
    n.Stiffness = Stiffness;
    n.Damping = Damping;
    n.Mass = Mass;
    n.Gravity = Gravity;
    n.MaxDisplacementCm = MaxDisplacementCm;
    n.Weight = Weight;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddSlopePelvisAlignNode(int32 PelvisBoneIndex,
                                                      double TraceDistanceCm,
                                                      double MaxTiltDeg,
                                                      float Weight) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::SlopePelvisAlign;
    n.BoneIndex = PelvisBoneIndex;
    n.SlopeTraceDistanceCm = TraceDistanceCm;
    n.SlopeMaxTiltDeg = MaxTiltDeg;
    n.Weight = Weight;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddTransformLerpNode(int32 TargetBoneIndex,
                                                   int32 SourceBoneIndexA,
                                                   int32 SourceBoneIndexB,
                                                   float LerpAlpha,
                                                   float Weight) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::TransformLerp;
    n.BoneIndex = TargetBoneIndex;
    n.SourceBoneIndexA = SourceBoneIndexA;
    n.SourceBoneIndexB = SourceBoneIndexB;
    n.LerpAlpha = std::clamp(LerpAlpha, 0.0f, 1.0f);
    n.Weight = Weight;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddOrientationWarpNode(const ooovio::FVioOrientationWarpingNode& Node,
                                                     float Weight) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::OrientationWarp;
    n.OrientationWarp = Node;
    n.Weight = Weight;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddStrideWarpNode(const ooovio::FVioStrideWarpingNode& Node,
                                                float Weight) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::StrideWarp;
    n.StrideWarp = Node;
    n.Weight = Weight;
    return AddNode(n);
}

ooovio::Uuid7 UVioControlRig::AddFullBodyIKNode(const std::vector<ooovio::FVioFbikEffector>& Effectors,
                                                int32 PelvisBone,
                                                int32 MaxIterations,
                                                double Damping,
                                                double ToleranceCm,
                                                float Weight) {
    FVioRigNode n;
    n.Type = EVioRigNodeType::FullBodyIK;
    n.FbikEffectors = Effectors;
    n.FbikPelvisBone = PelvisBone;
    n.FbikMaxIterations = MaxIterations;
    n.FbikDamping = Damping;
    n.FbikToleranceCm = ToleranceCm;
    n.Weight = Weight;
    return AddNode(n);
}

bool UVioControlRig::AddDependency(const ooovio::Uuid7& NodeId, const ooovio::Uuid7& DependsOnNodeId) {
    if (!NodeId.IsValid() || !DependsOnNodeId.IsValid() || NodeId == DependsOnNodeId) return false;
    FVioRigNode* target = FindNode(NodeId);
    if (!target || !FindNode(DependsOnNodeId)) return false;
    for (const auto& dep : target->DependencyNodeIds) {
        if (dep == DependsOnNodeId) return true;
    }
    target->DependencyNodeIds.Add(DependsOnNodeId);
    return true;
}

FVioRigNode* UVioControlRig::FindNode(const ooovio::Uuid7& NodeId) {
    if (!NodeId.IsValid()) return nullptr;
    for (FVioRigNode& n : Nodes) {
        if (n.NodeId == NodeId) return &n;
    }
    return nullptr;
}

const FVioRigNode* UVioControlRig::FindNode(const ooovio::Uuid7& NodeId) const {
    if (!NodeId.IsValid()) return nullptr;
    for (const FVioRigNode& n : Nodes) {
        if (n.NodeId == NodeId) return &n;
    }
    return nullptr;
}

bool UVioControlRig::RemoveNode(const ooovio::Uuid7& NodeId) {
    if (!NodeId.IsValid()) return false;
    bool removed = false;
    for (int32 i = Nodes.Num() - 1; i >= 0; --i) {
        if (Nodes[i].NodeId == NodeId) {
            Nodes.RemoveAt(i);
            removed = true;
            break;
        }
    }
    if (removed) {
        for (FVioRigNode& n : Nodes) {
            for (int32 j = n.DependencyNodeIds.Num() - 1; j >= 0; --j) {
                if (n.DependencyNodeIds[j] == NodeId) n.DependencyNodeIds.RemoveAt(j);
            }
        }
    }
    return removed;
}

bool UVioControlRig::BuildExecutionOrder(std::vector<ooovio::Uuid7>& OutOrder) const {
    OutOrder.clear();
    const int32 count = Nodes.Num();
    if (count <= 0) return true;

    std::unordered_map<ooovio::Uuid7, int32> id_to_idx;
    id_to_idx.reserve(static_cast<size_t>(count));
    for (int32 i = 0; i < count; ++i) {
        id_to_idx[Nodes[i].NodeId] = i;
    }

    std::vector<int32> indegree(static_cast<size_t>(count), 0);
    std::vector<std::vector<int32>> adj(static_cast<size_t>(count));

    for (int32 i = 0; i < count; ++i) {
        for (const ooovio::Uuid7& dep_id : Nodes[i].DependencyNodeIds) {
            auto it = id_to_idx.find(dep_id);
            if (it == id_to_idx.end()) continue;
            adj[static_cast<size_t>(it->second)].push_back(i);
            indegree[static_cast<size_t>(i)]++;
        }
    }

    // Min-heap by declaration index for deterministic topological ordering
    std::priority_queue<int32, std::vector<int32>, std::greater<int32>> ready;
    for (int32 i = 0; i < count; ++i) {
        if (indegree[static_cast<size_t>(i)] == 0) ready.push(i);
    }

    std::vector<bool> emitted(static_cast<size_t>(count), false);
    OutOrder.reserve(static_cast<size_t>(count));
    while (!ready.empty()) {
        int32 u = ready.top();
        ready.pop();
        emitted[static_cast<size_t>(u)] = true;
        OutOrder.push_back(Nodes[u].NodeId);
        for (int32 v : adj[static_cast<size_t>(u)]) {
            if (--indegree[static_cast<size_t>(v)] == 0) {
                ready.push(v);
            }
        }
    }

    bool acyclic = (static_cast<int32>(OutOrder.size()) == count);
    if (!acyclic) {
        for (int32 i = 0; i < count; ++i) {
            if (!emitted[static_cast<size_t>(i)]) {
                OutOrder.push_back(Nodes[i].NodeId);
            }
        }
    }
    return acyclic;
}

void UVioControlRig::ResetSpringStates() {
    for (FVioBoneSpring& s : BoneSprings) {
        s.bInitialized = false;
        s.Velocity = FVector::ZeroVector;
    }
    for (FVioRigNode& n : Nodes) {
        n.bSpringInitialized = false;
        n.SpringVelocity = FVector::ZeroVector;
    }
}

void UVioControlRig::Evaluate(const FReferenceSkeleton& RefSkeleton,
                              TArray<FTransform>& io_component_space,
                              UWorld* world,
                              float dt) {
    EvaluatePose(io_component_space, dt, &RefSkeleton, world);
}

void UVioControlRig::EvaluatePose(TArray<FTransform>& io_component_space,
                                  float dt,
                                  const FReferenceSkeleton* RefSkeleton,
                                  UWorld* world) {
    const int32 num_bones = io_component_space.Num();
    if (num_bones <= 0) return;

    const double clamped_dt = FMath::Clamp(static_cast<double>(dt), 0.0, 0.25);

    // 1. Direct Aim Constraints
    for (const FVioAimConstraint& aim : AimConstraints) {
        ApplyAimSolver(RefSkeleton, ComponentToWorld, aim.BoneIndex, aim.AimAxis,
                       aim.TargetLocation, aim.bTargetInWorldSpace, aim.Weight,
                       aim.bMaintainChildOffsets, io_component_space);
    }

    // 2. Direct Two-Bone Analytical IK Foot Grounding (via UWorld Raycasts)
    for (FVioFootGroundConstraint& fg : FootGroundConstraints) {
        fg.bLastTraceHit = false;
        if (!world) continue;
        if (!io_component_space.IsValidIndex(fg.ThighBoneIndex) ||
            !io_component_space.IsValidIndex(fg.ShinBoneIndex) ||
            !io_component_space.IsValidIndex(fg.FootBoneIndex)) {
            continue;
        }
        const double w = static_cast<double>(FMath::Clamp(fg.Weight, 0.0f, 1.0f));
        if (w <= 1e-6) continue;

        const FVector C = io_component_space[fg.FootBoneIndex].GetLocation();
        const FVector foot_world = ComponentToWorld.TransformPosition(C);
        const FVector trace_start = foot_world + FVector::UpVector * fg.TraceUpCm;
        const FVector trace_end = foot_world - FVector::UpVector * fg.TraceDownCm;

        FHitResult hit;
        if (!world->LineTraceSingleByChannel(hit, trace_start, trace_end, fg.TraceChannel)) {
            continue;
        }

        fg.bLastTraceHit = true;
        fg.LastGroundPointWorld = hit.ImpactPoint;
        fg.LastGroundNormalWorld = hit.ImpactNormal;

        const FVector target_world = hit.ImpactPoint + FVector::UpVector * fg.FootHeightOffsetCm;
        const FVector target_cs_raw = ComponentToWorld.InverseTransformPosition(target_world);

        ApplyTwoBoneIKSolver(fg.ThighBoneIndex, fg.ShinBoneIndex, fg.FootBoneIndex,
                             target_cs_raw, fg.PoleVector, fg.Weight, io_component_space);

        const FVector normal_cs = ComponentToWorld.InverseTransformVector(hit.ImpactNormal)
            .GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
        const FQuat ground_align = FQuat::Slerp(
            FQuat::Identity,
            FQuat::FindBetweenNormals(FVector::UpVector, normal_cs),
            w).GetNormalized();
        io_component_space[fg.FootBoneIndex].Rotation =
            (ground_align * io_component_space[fg.FootBoneIndex].Rotation).GetNormalized();
    }

    // 3. Direct Spring-Damper Secondary Bone Dynamics
    for (FVioBoneSpring& spring : BoneSprings) {
        ApplySpringSolver(RefSkeleton, spring.BoneIndex, spring.Stiffness, spring.Damping,
                          spring.Mass, spring.Gravity, spring.MaxDisplacementCm, 1.0f,
                          spring.bInitialized, spring.CurrentPosition, spring.Velocity,
                          clamped_dt, io_component_space);
    }

    // 3.5. Optional Motion-Warping & Full-Body IK Direct Stages
    if (RefSkeleton) {
        if (bEnableOrientationWarp) {
            std::vector<int32> parent_of;
            std::vector<int32> topo_order;
            BuildTopologicalBoneOrder(*RefSkeleton, num_bones, parent_of, topo_order);
            TArray<FTransform> local_pose;
            ExtractLocalFromCS(parent_of, io_component_space, local_pose);
            OrientationWarp.Evaluate(*RefSkeleton, local_pose);
            RecomputeCSFromLocal(parent_of, topo_order, local_pose, io_component_space);
        }

        if (bEnableStrideWarp) {
            StrideWarp.Evaluate(*RefSkeleton, io_component_space);
        }

        if (bEnableFootLock) {
            FootLock.Evaluate(world, ComponentToWorld, *RefSkeleton, io_component_space,
                              FootLockPelvisBone,
                              FootLockLeftThigh, FootLockLeftCalf, FootLockLeftFoot,
                              FootLockRightThigh, FootLockRightCalf, FootLockRightFoot,
                              dt, FootLockPlantHeightCm, FootLockReleaseSpeedCmS);
        }

        if (bEnableFullBodyIK && !FullBodyIKEffectors.empty()) {
            LastFullBodyIKResult = FullBodyIK.Solve(*RefSkeleton, io_component_space,
                                                    FullBodyIKEffectors, FullBodyIKPelvisBone,
                                                    FullBodyIKMaxIterations, FullBodyIKDamping,
                                                    FullBodyIKToleranceCm);
        }
    }

    // 4. Control Rig VM DAG Node Execution
    if (!Nodes.IsEmpty()) {
        std::vector<ooovio::Uuid7> order;
        BuildExecutionOrder(order);

        for (const ooovio::Uuid7& node_id : order) {
            FVioRigNode* node = FindNode(node_id);
            if (!node || !node->bEnabled) continue;
            const double w = static_cast<double>(FMath::Clamp(node->Weight, 0.0f, 1.0f));
            if (w <= 1e-6) continue;

            switch (node->Type) {
                case EVioRigNodeType::ModifyTransform: {
                    if (!io_component_space.IsValidIndex(node->BoneIndex)) break;
                    const FTransform orig = io_component_space[node->BoneIndex];
                    FTransform desired = orig;
                    if (node->TransformMode == EVioRigTransformMode::Override) {
                        desired = node->Transform;
                    } else if (node->TransformMode == EVioRigTransformMode::AdditiveLocal) {
                        desired.Translation = orig.Translation + orig.Rotation.RotateVector(node->Transform.Translation);
                        desired.Rotation = (orig.Rotation * node->Transform.Rotation).GetNormalized();
                        desired.Scale3D = orig.Scale3D * node->Transform.Scale3D;
                    } else {
                        // AdditiveGlobal
                        desired.Translation = orig.Translation + node->Transform.Translation;
                        desired.Rotation = (node->Transform.Rotation * orig.Rotation).GetNormalized();
                        desired.Scale3D = orig.Scale3D * node->Transform.Scale3D;
                    }

                    FTransform blended;
                    blended.Translation = FMath::Lerp(orig.Translation, desired.Translation, w);
                    blended.Rotation = FQuat::Slerp(orig.Rotation, desired.Rotation, w).GetNormalized();
                    blended.Scale3D = FMath::Lerp(orig.Scale3D, desired.Scale3D, w);

                    const FVector delta_pos = blended.Translation - orig.Translation;
                    const FQuat delta_rot = (blended.Rotation * orig.Rotation.Inverse()).GetNormalized();
                    io_component_space[node->BoneIndex] = blended;

                    if (node->bPropagateToChildren && RefSkeleton) {
                        for (int32 i = 0; i < num_bones; ++i) {
                            if (i == node->BoneIndex) continue;
                            if (!IsDescendantBone(RefSkeleton, i, node->BoneIndex)) continue;
                            const FVector rel = io_component_space[i].Translation - orig.Translation;
                            io_component_space[i].Translation = blended.Translation + delta_rot.RotateVector(rel);
                            io_component_space[i].Rotation = (delta_rot * io_component_space[i].Rotation).GetNormalized();
                            (void)delta_pos;
                        }
                    }
                    break;
                }

                case EVioRigNodeType::TwoBoneIK: {
                    const FVector target_cs = node->bTargetInWorldSpace
                        ? ComponentToWorld.InverseTransformPosition(node->EffectorTarget)
                        : node->EffectorTarget;
                    ApplyTwoBoneIKSolver(node->RootBoneIndex, node->MidBoneIndex, node->EffectorBoneIndex,
                                         target_cs, node->PoleVector, node->Weight, io_component_space);
                    break;
                }

                case EVioRigNodeType::AimConstraint: {
                    ApplyAimSolver(RefSkeleton, ComponentToWorld, node->BoneIndex, node->AimAxis,
                                   node->TargetLocation, node->bTargetInWorldSpace, node->Weight,
                                   node->bMaintainChildOffsets, io_component_space);
                    break;
                }

                case EVioRigNodeType::FABRIK: {
                    const FVector target_cs = node->bTargetInWorldSpace
                        ? ComponentToWorld.InverseTransformPosition(node->EffectorTarget)
                        : node->EffectorTarget;
                    ApplyFabrikSolver(node->ChainBoneIndices, target_cs, node->MaxIterations,
                                      node->PrecisionCm, node->Weight, io_component_space);
                    break;
                }

                case EVioRigNodeType::SpringInterpolate: {
                    ApplySpringSolver(RefSkeleton, node->BoneIndex, node->Stiffness, node->Damping,
                                      node->Mass, node->Gravity, node->MaxDisplacementCm, node->Weight,
                                      node->bSpringInitialized, node->SpringCurrentPosition, node->SpringVelocity,
                                      clamped_dt, io_component_space);
                    break;
                }

                case EVioRigNodeType::SlopePelvisAlign: {
                    if (!world || !io_component_space.IsValidIndex(node->BoneIndex)) break;
                    const FTransform orig = io_component_space[node->BoneIndex];
                    const FVector ws_pos = ComponentToWorld.TransformPosition(orig.Translation);
                    FHitResult hit;
                    FCollisionQueryParams qp;
                    if (world->LineTraceSingleByChannel(hit,
                            ws_pos + FVector(0.0, 0.0, 50.0),
                            ws_pos - FVector(0.0, 0.0, std::max(10.0, node->SlopeTraceDistanceCm)),
                            ECC_Visibility, qp)) {
                        const FVector n_ws = hit.ImpactNormal.GetSafeNormal(1e-6, FVector::UpVector);
                        const FVector n_cs = ComponentToWorld.GetRotation().UnrotateVector(n_ws).GetSafeNormal(1e-6, FVector::UpVector);
                        FVector axis = FVector::CrossProduct(FVector::UpVector, n_cs);
                        const double axis_len = axis.Size();
                        if (axis_len > 1e-5) {
                            const double raw_ang = std::acos(std::clamp(FVector::DotProduct(FVector::UpVector, n_cs), -1.0, 1.0));
                            const double max_rad = node->SlopeMaxTiltDeg * (3.14159265358979323846 / 180.0);
                            const double tilt = std::min(raw_ang, max_rad) * w;
                            const FQuat dq(axis / axis_len, tilt);
                            io_component_space[node->BoneIndex].Rotation = (dq * orig.Rotation).GetNormalized();
                        }
                    }
                    break;
                }

                case EVioRigNodeType::TransformLerp: {
                    if (!io_component_space.IsValidIndex(node->BoneIndex) ||
                        !io_component_space.IsValidIndex(node->SourceBoneIndexA) ||
                        !io_component_space.IsValidIndex(node->SourceBoneIndexB)) break;
                    const FTransform& a = io_component_space[node->SourceBoneIndexA];
                    const FTransform& b = io_component_space[node->SourceBoneIndexB];
                    const double t = static_cast<double>(std::clamp(node->LerpAlpha, 0.0f, 1.0f));
                    FTransform lerped;
                    lerped.Translation = FMath::Lerp(a.Translation, b.Translation, t);
                    lerped.Rotation = FQuat::Slerp(a.Rotation, b.Rotation, t).GetNormalized();
                    lerped.Scale3D = FMath::Lerp(a.Scale3D, b.Scale3D, t);
                    const FTransform& orig = io_component_space[node->BoneIndex];
                    io_component_space[node->BoneIndex].Translation = FMath::Lerp(orig.Translation, lerped.Translation, w);
                    io_component_space[node->BoneIndex].Rotation = FQuat::Slerp(orig.Rotation, lerped.Rotation, w).GetNormalized();
                    io_component_space[node->BoneIndex].Scale3D = FMath::Lerp(orig.Scale3D, lerped.Scale3D, w);
                    break;
                }

                case EVioRigNodeType::OrientationWarp: {
                    if (!RefSkeleton) break;
                    std::vector<int32> parent_of;
                    std::vector<int32> topo_order;
                    BuildTopologicalBoneOrder(*RefSkeleton, num_bones, parent_of, topo_order);
                    TArray<FTransform> local_pose;
                    ExtractLocalFromCS(parent_of, io_component_space, local_pose);
                    const float saved_alpha = node->OrientationWarp.alpha;
                    node->OrientationWarp.alpha = saved_alpha * static_cast<float>(w);
                    node->OrientationWarp.Evaluate(*RefSkeleton, local_pose);
                    node->OrientationWarp.alpha = saved_alpha;
                    RecomputeCSFromLocal(parent_of, topo_order, local_pose, io_component_space);
                    break;
                }

                case EVioRigNodeType::StrideWarp: {
                    if (!RefSkeleton) break;
                    const float saved_alpha = node->StrideWarp.alpha;
                    node->StrideWarp.alpha = saved_alpha * static_cast<float>(w);
                    node->StrideWarp.Evaluate(*RefSkeleton, io_component_space);
                    node->StrideWarp.alpha = saved_alpha;
                    break;
                }

                case EVioRigNodeType::FullBodyIK: {
                    if (!RefSkeleton || node->FbikEffectors.empty()) break;
                    TArray<FTransform> solved = io_component_space;
                    node->LastFbikResult = node->FullBodyIK.Solve(
                        *RefSkeleton, solved, node->FbikEffectors,
                        node->FbikPelvisBone, node->FbikMaxIterations,
                        node->FbikDamping, node->FbikToleranceCm);
                    if (w >= 1.0 - 1e-6) {
                        io_component_space = std::move(solved);
                    } else {
                        for (int32 i = 0; i < num_bones; ++i) {
                            io_component_space[i].Translation = FMath::Lerp(io_component_space[i].Translation, solved[i].Translation, w);
                            io_component_space[i].Rotation = FQuat::Slerp(io_component_space[i].Rotation, solved[i].Rotation, w).GetNormalized();
                            io_component_space[i].Scale3D = FMath::Lerp(io_component_space[i].Scale3D, solved[i].Scale3D, w);
                        }
                    }
                    break;
                }
            }
        }
    }
}
