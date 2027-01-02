#include "ooo/vio_cloth_fracture.h"
#include "ue/Components/SkeletalMeshComponent.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ooo {

// ============================================================================
// FVioClothSim (XPBD Cloth)
// ============================================================================

void FVioClothSim::CreateGrid(int nx, int ny, double spacing_cm, const FVector& origin, bool pin_top_row) {
    grid_nx_ = std::max(2, nx);
    grid_ny_ = std::max(2, ny);
    const double s = std::max(spacing_cm, 1e-2);
    const size_t count = static_cast<size_t>(grid_nx_) * static_cast<size_t>(grid_ny_);

    positions_.resize(count);
    prev_positions_.resize(count);
    velocities_.assign(count, FVector::ZeroVector);
    inv_masses_.assign(count, 1.0 / std::max(ParticleMass, 1e-6));
    pinned_.assign(count, 0);
    forces_scratch_.assign(count, FVector::ZeroVector);
    external_forces_.assign(count, FVector::ZeroVector);
    size_t self_table = 64u;
    while (self_table < count * 2u) self_table <<= 1u;
    self_col_head_.assign(self_table, -1);
    self_col_next_.assign(count, -1);
    constraints_.clear();
    tri_indices_.clear();

    auto idx = [&](int ix, int iy) -> uint32_t {
        return static_cast<uint32_t>(iy * grid_nx_ + ix);
    };

    for (int iy = 0; iy < grid_ny_; ++iy) {
        for (int ix = 0; ix < grid_nx_; ++ix) {
            uint32_t id = idx(ix, iy);
            FVector p = origin + FVector(static_cast<double>(ix) * s,
                                         static_cast<double>(iy) * s,
                                         0.0);
            positions_[id] = p;
            prev_positions_[id] = p;
            if (pin_top_row && iy == 0) {
                pinned_[id] = 1;
                inv_masses_[id] = 0.0;
            }
        }
    }

    auto add_constraint = [&](uint32_t a, uint32_t b, double compliance) {
        DistanceConstraint c;
        c.i0 = a;
        c.i1 = b;
        c.rest_len = (positions_[b] - positions_[a]).Size();
        c.compliance = compliance;
        c.lambda = 0.0;
        constraints_.push_back(c);
    };

    // Structural, shear, and bending constraints + triangle mesh for aerodynamics
    for (int iy = 0; iy < grid_ny_; ++iy) {
        for (int ix = 0; ix < grid_nx_; ++ix) {
            if (ix + 1 < grid_nx_) {
                add_constraint(idx(ix, iy), idx(ix + 1, iy), StretchCompliance);
            }
            if (iy + 1 < grid_ny_) {
                add_constraint(idx(ix, iy), idx(ix, iy + 1), StretchCompliance);
            }
            if (ix + 1 < grid_nx_ && iy + 1 < grid_ny_) {
                add_constraint(idx(ix, iy), idx(ix + 1, iy + 1), StretchCompliance);
                add_constraint(idx(ix + 1, iy), idx(ix, iy + 1), StretchCompliance);

                uint32_t v00 = idx(ix, iy);
                uint32_t v10 = idx(ix + 1, iy);
                uint32_t v11 = idx(ix + 1, iy + 1);
                uint32_t v01 = idx(ix, iy + 1);
                tri_indices_.push_back(v00); tri_indices_.push_back(v10); tri_indices_.push_back(v11);
                tri_indices_.push_back(v00); tri_indices_.push_back(v11); tri_indices_.push_back(v01);
            }
            if (ix + 2 < grid_nx_) {
                add_constraint(idx(ix, iy), idx(ix + 2, iy), BendCompliance);
            }
            if (iy + 2 < grid_ny_) {
                add_constraint(idx(ix, iy), idx(ix, iy + 2), BendCompliance);
            }
        }
    }
}

void FVioClothSim::SetPin(size_t idx, bool pinned) {
    if (idx >= positions_.size()) return;
    pinned_[idx] = pinned ? 1 : 0;
    inv_masses_[idx] = pinned ? 0.0 : (1.0 / std::max(ParticleMass, 1e-6));
    if (pinned) velocities_[idx] = FVector::ZeroVector;
}

bool FVioClothSim::IsPinned(size_t idx) const {
    return idx < pinned_.size() && pinned_[idx] != 0;
}

void FVioClothSim::SetWind(const FVector& wind) {
    wind_ = wind;
}

void FVioClothSim::ApplyRadialImpulse(const FVector& origin, double radius, double strength, bool linear_falloff) {
    if (radius <= 1e-6 || std::fabs(strength) <= 1e-12 || positions_.empty()) return;
    FlushPendingGpuRead();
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

void FVioClothSim::ApplyVertexImpulse(size_t idx, const FVector& impulse) {
    if (idx >= positions_.size() || inv_masses_[idx] <= 0.0) return;
    FlushPendingGpuRead();
    velocities_[idx] += impulse * inv_masses_[idx];
}

void FVioClothSim::AddExternalVertexForce(size_t idx, const FVector& force) {
    if (idx >= positions_.size() || inv_masses_[idx] <= 0.0) return;
    if (external_forces_.size() != positions_.size()) {
        external_forces_.assign(positions_.size(), FVector::ZeroVector);
    }
    external_forces_[idx] += force;
}

void FVioClothSim::ClearExternalVertexForces() {
    std::fill(external_forces_.begin(), external_forces_.end(), FVector::ZeroVector);
}

Uuid7 FVioClothSim::AddSphereCollider(const FVector& center, double radius) {
    FVioClothSphereCollider sc;
    sc.center = center;
    sc.radius = std::max(radius, 1e-3);
    Uuid7 id = sc.collider_id;
    sphere_colliders_.push_back(sc);
    return id;
}

Uuid7 FVioClothSim::AddCapsuleCollider(const FVector& p0, const FVector& p1, double radius) {
    FVioClothCapsuleCollider cc;
    cc.p0 = p0;
    cc.p1 = p1;
    cc.radius = std::max(radius, 1e-3);
    Uuid7 id = cc.collider_id;
    capsule_colliders_.push_back(cc);
    return id;
}

void FVioClothSim::Step(double dt, const CollisionWorld* world, int substeps) {
    if (dt <= 0.0 || positions_.empty()) return;
    substeps = std::max(1, substeps);
    const int iters = std::max(1, ConstraintIterations);
    const double h = dt / static_cast<double>(substeps);
    const double inv_h2 = 1.0 / (h * h);
    static const std::unordered_set<const void*> kEmptySet;

    const size_t n = positions_.size();
    forces_scratch_.resize(n);
    const double mu_fric = std::clamp(FrictionCoefficient, 0.0, 1.0);

    // Helper: apply Coulomb contact friction along tangent plane of contact normal
    auto applyContactFriction = [&](size_t i, const FVector& n_out, double pen) {
        if (mu_fric <= 1e-5 || pen <= 1e-9) return;
        const FVector disp = positions_[i] - prev_positions_[i];
        const FVector tang = disp - n_out * FVector::DotProduct(disp, n_out);
        const double tang_len = tang.Size();
        if (tang_len > 1e-7) {
            const double max_stop = mu_fric * pen;
            const double scale = (tang_len <= max_stop) ? 0.0 : (1.0 - max_stop / tang_len);
            positions_[i] -= tang * (1.0 - scale);
        }
    };

    for (int sub = 0; sub < substeps; ++sub) {
        sim_time_ += h;
        std::fill(forces_scratch_.begin(), forces_scratch_.end(), FVector::ZeroVector);

        // 1. Gravity + coupled external fluid/blast forces
        const FVector grav_f = Gravity * ParticleMass;
        const bool has_ext = (external_forces_.size() == n);
        for (size_t i = 0; i < n; ++i) {
            if (inv_masses_[i] > 0.0) {
                forces_scratch_[i] += grav_f;
                if (has_ext) {
                    forces_scratch_[i] += external_forces_[i];
                }
            }
        }

        // 2. Per-triangle aerodynamic wind (normal drag + tangential shear + Bernoulli cross-flow lift + curl gusts)
        for (size_t t = 0; t + 2 < tri_indices_.size(); t += 3) {
            uint32_t i0 = tri_indices_[t];
            uint32_t i1 = tri_indices_[t + 1];
            uint32_t i2 = tri_indices_[t + 2];

            FVector v_avg = (velocities_[i0] + velocities_[i1] + velocities_[i2]) * (1.0 / 3.0);
            FVector eff_wind = wind_;
            if (TurbulenceStrength > 1e-4) {
                const FVector tc = (positions_[i0] + positions_[i1] + positions_[i2]) * (1.0 / 3.0);
                const double ph = sim_time_ * 4.5 + tc.X * 0.03 + tc.Y * 0.04 + tc.Z * 0.02;
                eff_wind += FVector(std::sin(ph), std::cos(ph * 1.37), std::sin(ph * 0.73)) * TurbulenceStrength;
            }
            FVector v_rel = eff_wind - v_avg;
            double v_rel_len = v_rel.Size();
            if (v_rel_len <= 1e-6) continue;

            FVector cross_e = FVector::CrossProduct(positions_[i1] - positions_[i0],
                                                    positions_[i2] - positions_[i0]);
            double double_area = cross_e.Size();
            if (double_area <= 1e-9) continue;

            double area = 0.5 * double_area;
            FVector normal = cross_e / double_area;
            double vn = FVector::DotProduct(v_rel, normal);
            double cos_a = vn / v_rel_len;

            // Normal aerodynamic pressure + tangential viscous drag + exact orthogonal cross-flow lift
            FVector f_aero = (normal * vn + v_rel * 0.15) * (DragCoefficient * area * v_rel_len);
            if (LiftCoefficient > 1e-12) {
                FVector lift_dir = normal * (v_rel_len * v_rel_len) - v_rel * vn;
                double lift_len = lift_dir.Size();
                if (lift_len > 1e-6) {
                    f_aero += (lift_dir / lift_len) * (LiftCoefficient * area * v_rel_len * v_rel_len * std::fabs(cos_a));
                }
            }
            FVector f_third = f_aero * (1.0 / 3.0);
            forces_scratch_[i0] += f_third;
            forces_scratch_[i1] += f_third;
            forces_scratch_[i2] += f_third;
        }

        // 3. Symplectic prediction
        for (size_t i = 0; i < n; ++i) {
            prev_positions_[i] = positions_[i];
            if (inv_masses_[i] <= 0.0) {
                velocities_[i] = FVector::ZeroVector;
                continue;
            }
            velocities_[i] += forces_scratch_[i] * (inv_masses_[i] * h);
            velocities_[i] *= std::max(0.0, 1.0 - LinearDamping * h);
            positions_[i] += velocities_[i] * h;
        }

        // 4. XPBD distance + bending constraint relaxation
        for (auto& c : constraints_) c.lambda = 0.0;

        for (int iter = 0; iter < iters; ++iter) {
            for (auto& c : constraints_) {
                double w0 = inv_masses_[c.i0];
                double w1 = inv_masses_[c.i1];
                double w_sum = w0 + w1;
                if (w_sum <= 0.0) continue;

                FVector delta = positions_[c.i1] - positions_[c.i0];
                double len = delta.Size();
                if (len <= 1e-9) continue;

                double C = len - c.rest_len;
                double alpha = c.compliance * inv_h2;
                double dlambda = (-C - alpha * c.lambda) / (w_sum + alpha);
                c.lambda += dlambda;

                FVector corr = (delta / len) * dlambda;
                if (w0 > 0.0) positions_[c.i0] -= corr * w0;
                if (w1 > 0.0) positions_[c.i1] += corr * w1;
            }

            // 5. Sphere, capsule, and static BVH collisions with Coulomb surface friction
            for (size_t i = 0; i < n; ++i) {
                if (inv_masses_[i] <= 0.0) continue;

                for (const auto& sc : sphere_colliders_) {
                    FVector diff = positions_[i] - sc.center;
                    double min_r = sc.radius + ClothThickness;
                    double d2 = diff.SizeSquared();
                    if (d2 < min_r * min_r) {
                        double d = std::sqrt(std::max(d2, 1e-12));
                        FVector dir = (d > 1e-6) ? (diff / d) : FVector::UpVector;
                        double pen = min_r - d;
                        positions_[i] = sc.center + dir * min_r;
                        applyContactFriction(i, dir, pen);
                    }
                }

                for (const auto& cc : capsule_colliders_) {
                    const FVector ab = cc.p1 - cc.p0;
                    const double ab_len2 = ab.SizeSquared();
                    const double t_seg = (ab_len2 > 1e-9)
                        ? std::clamp(FVector::DotProduct(positions_[i] - cc.p0, ab) / ab_len2, 0.0, 1.0)
                        : 0.0;
                    const FVector closest = cc.p0 + ab * t_seg;
                    const FVector diff = positions_[i] - closest;
                    const double min_r = cc.radius + ClothThickness;
                    const double d2 = diff.SizeSquared();
                    if (d2 < min_r * min_r) {
                        const double d = std::sqrt(std::max(d2, 1e-12));
                        const FVector dir = (d > 1e-6) ? (diff / d) : FVector::RightVector;
                        const double pen = min_r - d;
                        positions_[i] = closest + dir * min_r;
                        applyContactFriction(i, dir, pen);
                    }
                }

                if (world) {
                    FVector seg = positions_[i] - prev_positions_[i];
                    if (seg.SizeSquared() > 1e-10) {
                        BVHRayHit rh;
                        if (world->LineTraceSingle(prev_positions_[i], positions_[i],
                                                   0xFFFFFFFFu, kEmptySet, kEmptySet, rh) && rh.hit) {
                            FVector n_out = rh.impact_normal.GetSafeNormal(1e-8, FVector::UpVector);
                            FVector target = rh.impact_point + n_out * ClothThickness;
                            double pen = FVector::DotProduct(target - positions_[i], n_out);
                            positions_[i] = target;
                            applyContactFriction(i, n_out, std::max(pen, 0.0));
                        }
                    }
                }
            }
        }

        // 5b. Zero-Allocation O(N) Spatial-Hash Cloth Self-Collision Repulsion (including against pinned top-row anchors!)
        if (EnableSelfCollision && ClothThickness > 1e-3 && n >= 16u && grid_nx_ >= 2 && grid_ny_ >= 2) {
            const double min_sep = ClothThickness * 1.85;
            const double min_sep2 = min_sep * min_sep;
            const double inv_cell = 1.0 / std::max(min_sep, 0.5);
            size_t table_size = 64u;
            while (table_size < n * 2u) table_size <<= 1u;
            const size_t table_mask = table_size - 1u;
            auto bucketOf = [table_mask](int cx, int cy, int cz) -> size_t {
                uint64_t h0 = static_cast<uint64_t>(static_cast<uint32_t>(cx)) * 73856093ULL;
                uint64_t h1 = static_cast<uint64_t>(static_cast<uint32_t>(cy)) * 19349663ULL;
                uint64_t h2 = static_cast<uint64_t>(static_cast<uint32_t>(cz)) * 83492791ULL;
                return static_cast<size_t>((h0 ^ h1 ^ h2) & table_mask);
            };
            self_col_head_.assign(table_size, -1);
            self_col_next_.assign(n, -1);
            for (size_t i = 0; i < n; ++i) {
                const int cx = static_cast<int>(std::floor(positions_[i].X * inv_cell));
                const int cy = static_cast<int>(std::floor(positions_[i].Y * inv_cell));
                const int cz = static_cast<int>(std::floor(positions_[i].Z * inv_cell));
                const size_t b = bucketOf(cx, cy, cz);
                self_col_next_[i] = self_col_head_[b];
                self_col_head_[b] = static_cast<int32_t>(i);
            }
            for (size_t i = 0; i < n; ++i) {
                const int ix = static_cast<int>(i) % grid_nx_;
                const int iy = static_cast<int>(i) / grid_nx_;
                const int cx = static_cast<int>(std::floor(positions_[i].X * inv_cell));
                const int cy = static_cast<int>(std::floor(positions_[i].Y * inv_cell));
                const int cz = static_cast<int>(std::floor(positions_[i].Z * inv_cell));
                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const size_t b = bucketOf(cx + dx, cy + dy, cz + dz);
                            for (int32_t ji = self_col_head_[b]; ji >= 0; ji = self_col_next_[static_cast<size_t>(ji)]) {
                                const size_t j = static_cast<size_t>(ji);
                                if (j <= i) continue;
                                const int jx = static_cast<int>(j) % grid_nx_;
                                const int jy = static_cast<int>(j) / grid_nx_;
                                // Skip topologically adjacent structural/shear/bend neighbors
                                if (std::abs(ix - jx) <= 2 && std::abs(iy - jy) <= 2) continue;
                                const double w_sum = inv_masses_[i] + inv_masses_[j];
                                if (w_sum <= 0.0) continue;
                                const FVector diff = positions_[j] - positions_[i];
                                const double d2 = diff.SizeSquared();
                                if (d2 < min_sep2 && d2 > 1e-12) {
                                    const double d = std::sqrt(d2);
                                    const double pen = (min_sep - d) * 0.5;
                                    const FVector corr = (diff / d) * (pen / w_sum);
                                    positions_[i] -= corr * inv_masses_[i];
                                    positions_[j] += corr * inv_masses_[j];
                                }
                            }
                        }
                    }
                }
            }
        }

        // 6. Update velocities from XPBD displacement
        for (size_t i = 0; i < n; ++i) {
            if (inv_masses_[i] <= 0.0) {
                velocities_[i] = FVector::ZeroVector;
            } else {
                velocities_[i] = (positions_[i] - prev_positions_[i]) / h;
            }
        }
    }

    // Clear per-step external force accumulators (matching VioPhysicsWorld semantics)
    if (!external_forces_.empty()) {
        std::fill(external_forces_.begin(), external_forces_.end(), FVector::ZeroVector);
    }
}

// ============================================================================
// Exact 3D Voronoi Half-Space Plane Clipping Fracture (Sutherland-Hodgman 3D)
// ============================================================================

namespace {

struct PolyFace {
    std::vector<FVector> verts; // CCW when viewed from +normal
    FVector normal = FVector::UpVector;
};

struct SplitMixRng {
    uint64_t state;
    explicit SplitMixRng(uint32_t seed) : state(static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL) {}
    uint64_t NextU64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double NextUnit() {
        return static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

static std::vector<PolyFace> MakeBoxPolyhedron(const FVector& h) {
    FVector v000(-h.X, -h.Y, -h.Z);
    FVector v100( h.X, -h.Y, -h.Z);
    FVector v110( h.X,  h.Y, -h.Z);
    FVector v010(-h.X,  h.Y, -h.Z);
    FVector v001(-h.X, -h.Y,  h.Z);
    FVector v101( h.X, -h.Y,  h.Z);
    FVector v111( h.X,  h.Y,  h.Z);
    FVector v011(-h.X,  h.Y,  h.Z);

    return {
        {{v001, v101, v111, v011}, FVector( 0.0,  0.0,  1.0)}, // +Z
        {{v000, v010, v110, v100}, FVector( 0.0,  0.0, -1.0)}, // -Z
        {{v100, v110, v111, v101}, FVector( 1.0,  0.0,  0.0)}, // +X
        {{v000, v001, v011, v010}, FVector(-1.0,  0.0,  0.0)}, // -X
        {{v010, v011, v111, v110}, FVector( 0.0,  1.0,  0.0)}, // +Y
        {{v000, v100, v101, v001}, FVector( 0.0, -1.0,  0.0)}  // -Y
    };
}

// Keeps half-space dot(p - plane_pt, plane_n) <= 0 via exact 3D Sutherland-Hodgman clipping
static void ClipPolyhedronByPlane(std::vector<PolyFace>& faces,
                                  const FVector& plane_pt,
                                  const FVector& plane_n) {
    if (faces.empty()) return;
    constexpr double kEps = 1e-6;

    bool any_clipped = false;
    bool any_kept = false;
    for (const auto& f : faces) {
        for (const auto& v : f.verts) {
            double d = FVector::DotProduct(v - plane_pt, plane_n);
            if (d > kEps) any_clipped = true;
            if (d < -kEps) any_kept = true;
        }
    }

    if (!any_kept) {
        faces.clear();
        return;
    }
    if (!any_clipped) {
        return; // Entire polyhedron lies strictly inside the kept half-space
    }

    std::vector<PolyFace> next_faces;
    next_faces.reserve(faces.size() + 1);
    std::vector<FVector> cap_pts;
    cap_pts.reserve(16);

    auto add_cap_pt = [&](const FVector& pt) {
        for (const auto& existing : cap_pts) {
            if ((existing - pt).SizeSquared() <= 1e-8) return;
        }
        cap_pts.push_back(pt);
    };

    for (const auto& f : faces) {
        const size_t nv = f.verts.size();
        if (nv < 3) continue;

        std::vector<FVector> clipped;
        clipped.reserve(nv + 2);

        for (size_t i = 0; i < nv; ++i) {
            const FVector& curr = f.verts[i];
            const FVector& next = f.verts[(i + 1) % nv];
            double d_curr = FVector::DotProduct(curr - plane_pt, plane_n);
            double d_next = FVector::DotProduct(next - plane_pt, plane_n);

            bool curr_in = (d_curr <= kEps);

            if (curr_in) {
                clipped.push_back(curr);
                if (std::fabs(d_curr) <= kEps) {
                    add_cap_pt(curr);
                }
            }

            if ((d_curr < -kEps && d_next > kEps) || (d_curr > kEps && d_next < -kEps)) {
                double t = d_curr / (d_curr - d_next);
                FVector inter = curr + (next - curr) * t;
                clipped.push_back(inter);
                add_cap_pt(inter);
            }
        }

        // Deduplicate consecutive vertices
        std::vector<FVector> clean;
        clean.reserve(clipped.size());
        for (const auto& p : clipped) {
            if (clean.empty() || (clean.back() - p).SizeSquared() > 1e-10) {
                clean.push_back(p);
            }
        }
        if (clean.size() >= 2 && (clean.front() - clean.back()).SizeSquared() <= 1e-10) {
            clean.pop_back();
        }
        if (clean.size() >= 3) {
            next_faces.push_back({std::move(clean), f.normal});
        }
    }

    // Build CCW cap face from intersection points lying on the clipping plane
    if (cap_pts.size() >= 3) {
        FVector c_cap = FVector::ZeroVector;
        for (const auto& p : cap_pts) c_cap += p;
        c_cap /= static_cast<double>(cap_pts.size());

        FVector ref = (std::fabs(plane_n.X) < 0.8) ? FVector::ForwardVector : FVector::RightVector;
        FVector u = FVector::CrossProduct(plane_n, ref).GetSafeNormal(1e-12, FVector::RightVector);
        FVector v = FVector::CrossProduct(plane_n, u).GetSafeNormal(1e-12, FVector::UpVector);

        std::sort(cap_pts.begin(), cap_pts.end(), [&](const FVector& a, const FVector& b) {
            double ang_a = std::atan2(FVector::DotProduct(a - c_cap, v), FVector::DotProduct(a - c_cap, u));
            double ang_b = std::atan2(FVector::DotProduct(b - c_cap, v), FVector::DotProduct(b - c_cap, u));
            return ang_a < ang_b;
        });

        // Remove near-collinear/duplicate vertices on the cap boundary
        std::vector<FVector> cap_clean;
        cap_clean.reserve(cap_pts.size());
        for (const auto& p : cap_pts) {
            if (cap_clean.empty() || (cap_clean.back() - p).SizeSquared() > 1e-10) {
                cap_clean.push_back(p);
            }
        }
        if (cap_clean.size() >= 2 && (cap_clean.front() - cap_clean.back()).SizeSquared() <= 1e-10) {
            cap_clean.pop_back();
        }

        if (cap_clean.size() >= 3) {
            // Verify CCW orientation matches plane_n
            FVector fn = FVector::CrossProduct(cap_clean[1] - cap_clean[0], cap_clean[2] - cap_clean[0]);
            if (FVector::DotProduct(fn, plane_n) < 0.0) {
                std::reverse(cap_clean.begin(), cap_clean.end());
            }
            next_faces.push_back({std::move(cap_clean), plane_n});
        }
    }

    faces = std::move(next_faces);
}

static bool IsPointInsidePolyhedron(const std::vector<PolyFace>& faces, const FVector& p) {
    for (const auto& f : faces) {
        if (f.verts.empty()) continue;
        if (FVector::DotProduct(p - f.verts[0], f.normal) > 1e-5) return false;
    }
    return true;
}

static bool BuildChunkFromPolyhedron(const std::vector<PolyFace>& poly, FVioFractureChunk& out) {
    if (poly.size() < 4) return false;

    out = FVioFractureChunk{};
    auto add_vertex = [&](const FVector& p) -> uint32_t {
        for (size_t i = 0; i < out.vertices.size(); ++i) {
            if ((out.vertices[i] - p).SizeSquared() <= 1e-8) {
                return static_cast<uint32_t>(i);
            }
        }
        uint32_t idx = static_cast<uint32_t>(out.vertices.size());
        out.vertices.push_back(p);
        return idx;
    };

    for (const auto& f : poly) {
        if (f.verts.size() < 3) continue;
        std::vector<uint32_t> ring;
        ring.reserve(f.verts.size());
        for (const auto& v : f.verts) {
            uint32_t idx = add_vertex(v);
            if (ring.empty() || ring.back() != idx) {
                ring.push_back(idx);
            }
        }
        if (ring.size() >= 2 && ring.front() == ring.back()) ring.pop_back();
        if (ring.size() < 3) continue;

        for (size_t k = 1; k + 1 < ring.size(); ++k) {
            uint32_t i0 = ring[0], i1 = ring[k], i2 = ring[k + 1];
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;
            FVector fn = FVector::CrossProduct(out.vertices[i1] - out.vertices[i0],
                                               out.vertices[i2] - out.vertices[i0]);
            if (fn.SizeSquared() <= 1e-12) continue;
            if (FVector::DotProduct(fn, f.normal) < 0.0) {
                std::swap(i1, i2);
            }
            out.indices.push_back(i0);
            out.indices.push_back(i1);
            out.indices.push_back(i2);
        }
    }

    if (out.vertices.size() < 4 || out.indices.size() < 12) return false;

    // Exact signed volume & centroid via tetrahedra relative to vertex[0]
    const FVector ref = out.vertices[0];
    double vol6 = 0.0;
    FVector weighted_c = FVector::ZeroVector;
    for (size_t t = 0; t + 2 < out.indices.size(); t += 3) {
        FVector a = out.vertices[out.indices[t]] - ref;
        FVector b = out.vertices[out.indices[t + 1]] - ref;
        FVector c = out.vertices[out.indices[t + 2]] - ref;
        double v6 = FVector::DotProduct(a, FVector::CrossProduct(b, c));
        vol6 += v6;
        weighted_c += (a + b + c) * (v6 * 0.25);
    }

    out.volume = std::fabs(vol6) / 6.0;
    if (out.volume <= 1e-6) return false;
    out.centroid = ref + (weighted_c / vol6);
    out.hull = MakeConvexHullFromPoints(out.vertices);
    return true;
}

static std::vector<FVioFractureChunk> FractureConvexPolyhedron(const std::vector<PolyFace>& base_poly,
                                                               const FVector& bmin,
                                                               const FVector& bmax,
                                                               int num_cells,
                                                               uint32_t seed) {
    std::vector<FVioFractureChunk> chunks;
    if (base_poly.size() < 4 || num_cells <= 0) return chunks;

    if (num_cells == 1) {
        FVioFractureChunk c;
        if (BuildChunkFromPolyhedron(base_poly, c)) chunks.push_back(std::move(c));
        return chunks;
    }

    SplitMixRng rng(seed);
    std::vector<FVector> sites;
    sites.reserve(static_cast<size_t>(num_cells));

    // Compute polyhedron centroid as fallback anchor
    FVector center = FVector::ZeroVector;
    size_t vcount = 0;
    for (const auto& f : base_poly) {
        for (const auto& v : f.verts) { center += v; ++vcount; }
    }
    if (vcount > 0) center /= static_cast<double>(vcount);

    FVector extent = bmax - bmin;
    const int max_attempts = num_cells * 64;
    for (int attempt = 0; attempt < max_attempts && static_cast<int>(sites.size()) < num_cells; ++attempt) {
        FVector candidate(bmin.X + rng.NextUnit() * extent.X,
                          bmin.Y + rng.NextUnit() * extent.Y,
                          bmin.Z + rng.NextUnit() * extent.Z);
        if (!IsPointInsidePolyhedron(base_poly, candidate)) continue;
        bool too_close = false;
        for (const auto& s : sites) {
            if ((s - candidate).SizeSquared() <= 1e-4) {
                too_close = true;
                break;
            }
        }
        if (!too_close) sites.push_back(candidate);
    }

    // Fallback jittered points around centroid if mesh is very thin
    while (static_cast<int>(sites.size()) < num_cells) {
        FVector jitter((rng.NextUnit() - 0.5) * 0.2 * extent.X,
                       (rng.NextUnit() - 0.5) * 0.2 * extent.Y,
                       (rng.NextUnit() - 0.5) * 0.2 * extent.Z);
        sites.push_back(center + jitter);
    }

    chunks.reserve(sites.size());
    for (size_t i = 0; i < sites.size(); ++i) {
        std::vector<PolyFace> cell = base_poly;
        for (size_t j = 0; j < sites.size(); ++j) {
            if (i == j) continue;
            FVector delta = sites[j] - sites[i];
            double dist = delta.Size();
            if (dist <= 1e-8) continue;
            FVector mid = (sites[i] + sites[j]) * 0.5;
            FVector n = delta / dist; // outward normal pointing toward site j
            ClipPolyhedronByPlane(cell, mid, n);
            if (cell.empty()) break;
        }
        FVioFractureChunk chunk;
        if (BuildChunkFromPolyhedron(cell, chunk)) {
            chunks.push_back(std::move(chunk));
        }
    }

    return chunks;
}

// Builds outward convex polyhedron faces from an arbitrary point cloud (for VioFractureMesh)
static std::vector<PolyFace> BuildConvexPolyhedronFromMesh(const std::vector<FVector>& verts,
                                                           const std::vector<uint32_t>& indices,
                                                           FVector& out_min,
                                                           FVector& out_max) {
    out_min = FVector(1e30, 1e30, 1e30);
    out_max = FVector(-1e30, -1e30, -1e30);
    for (const auto& v : verts) {
        out_min.X = std::min(out_min.X, v.X); out_min.Y = std::min(out_min.Y, v.Y); out_min.Z = std::min(out_min.Z, v.Z);
        out_max.X = std::max(out_max.X, v.X); out_max.Y = std::max(out_max.Y, v.Y); out_max.Z = std::max(out_max.Z, v.Z);
    }

    // Start from bounding box and clip by all outward-oriented mesh face planes if mesh is convex,
    // or use convex hull faces directly.
    FVector center = (out_min + out_max) * 0.5;
    FVector half_ext = (out_max - out_min) * 0.5;
    if (half_ext.X <= 1e-6 || half_ext.Y <= 1e-6 || half_ext.Z <= 1e-6) {
        return {};
    }

    // Start from a slightly padded AABB around the mesh centered at `center`
    FVector pad = half_ext + FVector(1.0, 1.0, 1.0);
    std::vector<PolyFace> poly = MakeBoxPolyhedron(pad);
    for (auto& f : poly) {
        for (auto& v : f.verts) v += center;
    }

    // Build hull vertices and compute convex hull faces via clipping or direct triangle planes
    FVioConvexHull hull = MakeConvexHullFromPoints(verts);
    if (hull.vertices.size() < 4) return {};

    // Collect candidate planes from input triangles (or hull point triplets) that support the entire hull on <= 0 side
    auto try_clip_support_plane = [&](const FVector& p0, const FVector& p1, const FVector& p2) {
        FVector n = FVector::CrossProduct(p1 - p0, p2 - p0);
        double len = n.Size();
        if (len <= 1e-10) return;
        n /= len;
        if (FVector::DotProduct(n, hull.center - p0) > 0.0) n = -n;
        // Verify all hull vertices lie on the negative side (supporting half-space of convex hull)
        double max_d = -1e30;
        for (const auto& hv : hull.vertices) {
            max_d = std::max(max_d, FVector::DotProduct(hv - p0, n));
        }
        if (max_d <= 1e-4) {
            ClipPolyhedronByPlane(poly, p0, n);
        }
    };

    if (indices.size() >= 12) {
        for (size_t t = 0; t + 2 < indices.size(); t += 3) {
            uint32_t i0 = indices[t], i1 = indices[t + 1], i2 = indices[t + 2];
            if (i0 < verts.size() && i1 < verts.size() && i2 < verts.size()) {
                try_clip_support_plane(verts[i0], verts[i1], verts[i2]);
            }
        }
    } else {
        const size_t hv_n = hull.vertices.size();
        for (size_t i = 0; i < hv_n; ++i) {
            for (size_t j = i + 1; j < hv_n; ++j) {
                for (size_t k = j + 1; k < hv_n; ++k) {
                    try_clip_support_plane(hull.vertices[i], hull.vertices[j], hull.vertices[k]);
                }
            }
        }
    }

    return poly;
}

} // namespace

std::vector<FVioFractureChunk> VioFractureBox(const FVector& half_extents,
                                              int num_cells,
                                              uint32_t seed) {
    FVector h(std::max(std::fabs(half_extents.X), 1e-3),
              std::max(std::fabs(half_extents.Y), 1e-3),
              std::max(std::fabs(half_extents.Z), 1e-3));
    std::vector<PolyFace> box = MakeBoxPolyhedron(h);
    return FractureConvexPolyhedron(box, -h, h, num_cells, seed);
}

std::vector<FVioFractureChunk> VioFractureMesh(const std::vector<FVector>& verts,
                                               const std::vector<uint32_t>& indices,
                                               int num_cells,
                                               uint32_t seed) {
    if (verts.size() < 4 || num_cells <= 0) return {};
    FVector bmin, bmax;
    std::vector<PolyFace> poly = BuildConvexPolyhedronFromMesh(verts, indices, bmin, bmax);
    if (poly.size() < 4) return {};
    return FractureConvexPolyhedron(poly, bmin, bmax, num_cells, seed);
}

} // namespace ooo

// ============================================================================
// UVioVehicleMovementComponent (Raycast Suspension + Pacejka Tire Model)
// ============================================================================

namespace {

// Pacejka Magic Formula: D * sin(C * atan(B * x - E * (B * x - atan(B * x))))
static double PacejkaMagic(double x, double B, double C, double D, double E) {
    double bx = B * x;
    double shaped = bx - E * (bx - std::atan(bx));
    return D * std::sin(C * std::atan(shaped));
}

} // namespace

UVioVehicleMovementComponent::UVioVehicleMovementComponent()
    : VehicleId(ooo::Uuid7::New()) {
    Wheels.resize(4);

    // Front-Left (steerable)
    Wheels[0].local_offset = FVector(140.0, -85.0, 0.0);
    Wheels[0].is_steerable = true;
    Wheels[0].is_driven = false;

    // Front-Right (steerable)
    Wheels[1].local_offset = FVector(140.0, 85.0, 0.0);
    Wheels[1].is_steerable = true;
    Wheels[1].is_driven = false;

    // Rear-Left (driven)
    Wheels[2].local_offset = FVector(-140.0, -85.0, 0.0);
    Wheels[2].is_steerable = false;
    Wheels[2].is_driven = true;

    // Rear-Right (driven)
    Wheels[3].local_offset = FVector(-140.0, 85.0, 0.0);
    Wheels[3].is_steerable = false;
    Wheels[3].is_driven = true;
}

int32 UVioVehicleMovementComponent::GetGroundedWheelCount() const {
    int32 count = 0;
    for (const auto& w : Wheels) {
        if (w.grounded) ++count;
    }
    return count;
}

void UVioVehicleMovementComponent::TickVehicle(UWorld* world, float dt) {
    if (dt <= 0.0f || Wheels.empty()) return;

    AActor* owner = GetOwner();
    if (owner && owner->GetRootComponent()) {
        ChassisPosition = owner->GetActorLocation();
        ChassisRotation = owner->GetActorRotation().Quaternion().GetNormalized();
    }

    const int substeps = std::max(1, static_cast<int>(std::ceil(static_cast<double>(dt) * 120.0)));
    const double h = static_cast<double>(dt) / static_cast<double>(substeps);
    const double mass = std::max(ChassisMass, 1.0);
    const double yaw_I = std::max(YawInertia, 1.0);

    int num_driven = 0;
    for (const auto& w : Wheels) {
        if (w.is_driven) ++num_driven;
    }
    if (num_driven == 0) num_driven = static_cast<int>(Wheels.size());
    const double num_wheels = static_cast<double>(Wheels.size());

    FCollisionQueryParams params(FName(TEXT("VioVehicleWheelTrace")), false, owner);

    for (int sub = 0; sub < substeps; ++sub) {
        FVector fwd = ChassisRotation.RotateVector(FVector::ForwardVector).GetSafeNormal(1e-8, FVector::ForwardVector);
        FVector right = ChassisRotation.RotateVector(FVector::RightVector).GetSafeNormal(1e-8, FVector::RightVector);
        FVector up = ChassisRotation.RotateVector(FVector::UpVector).GetSafeNormal(1e-8, FVector::UpVector);

        FVector total_force(0.0, 0.0, Gravity * mass);
        double yaw_torque = 0.0;

        for (auto& w : Wheels) {
            FVector mount_world = ChassisPosition + ChassisRotation.RotateVector(w.local_offset);
            double max_ray = SuspensionRestLength + WheelRadius;
            FVector trace_start = mount_world;
            FVector trace_end = mount_world - up * max_ray;

            FHitResult hit;
            bool blocked = world && world->LineTraceSingleByChannel(hit, trace_start, trace_end, ECC_WorldStatic, params);

            if (blocked && hit.bBlockingHit) {
                w.grounded = true;
                w.contact_point = hit.ImpactPoint;
                w.contact_normal = hit.ImpactNormal.GetSafeNormal(1e-8, FVector::UpVector);

                double current_len = FMath::Clamp(static_cast<double>(hit.Distance) - WheelRadius, 0.0, SuspensionRestLength);
                double compression = SuspensionRestLength - current_len;
                double comp_vel = (compression - w.prev_compression) / h;
                w.prev_compression = compression;
                w.suspension_compression = compression;

                double f_susp = std::max(0.0, SuspensionStiffness * compression + SuspensionDamping * comp_vel);
                w.suspension_force = f_susp;
                total_force += w.contact_normal * f_susp;

                // Ackermann inner/outer steering geometry for steerable front wheels
                if (w.is_steerable) {
                    const double base_rad = FMath::DegreesToRadians(SteeringInput * MaxSteerDeg);
                    if (std::fabs(base_rad) > 1e-4 && WheelbaseCm > 1.0 && TrackWidthCm > 1.0) {
                        const double turn_r = WheelbaseCm / std::tan(std::fabs(base_rad));
                        const bool is_right_wheel = (w.local_offset.Y > 0.0);
                        const bool turning_right = (base_rad > 0.0);
                        const bool is_inner = (is_right_wheel == turning_right);
                        const double wheel_r = std::max(10.0, turn_r + (is_inner ? -0.5 * TrackWidthCm : 0.5 * TrackWidthCm));
                        const double ack = std::atan(WheelbaseCm / wheel_r);
                        w.steer_angle_rad = (base_rad >= 0.0) ? ack : -ack;
                    } else {
                        w.steer_angle_rad = base_rad;
                    }
                } else {
                    w.steer_angle_rad = 0.0;
                }
                double cs = std::cos(w.steer_angle_rad);
                double sn = std::sin(w.steer_angle_rad);
                FVector wheel_fwd = (fwd * cs + right * sn);
                wheel_fwd = FVector::VectorPlaneProject(wheel_fwd, w.contact_normal).GetSafeNormal(1e-8, fwd);
                FVector wheel_right = FVector::CrossProduct(w.contact_normal, wheel_fwd).GetSafeNormal(1e-8, right);

                // Contact patch velocity including yaw rotation
                FVector r = w.contact_point - ChassisPosition;
                FVector v_patch = Velocity + FVector::CrossProduct(FVector(0.0, 0.0, YawRate), r);
                double v_long = FVector::DotProduct(v_patch, wheel_fwd);
                double v_lat = FVector::DotProduct(v_patch, wheel_right);

                // Pacejka longitudinal traction / braking (using configurable B, C, D, E coefficients)
                const double kMuLong = std::max(0.1, PacejkaD);
                const double kBLong = std::max(1.0, PacejkaB);
                const double kCLong = std::max(0.5, PacejkaC);
                const double kELong = PacejkaE;
                double max_long = kMuLong * f_susp;

                double f_drive = w.is_driven ? (ThrottleInput * EngineForce / static_cast<double>(num_driven)) : 0.0;
                double f_brake = (BrakeInput > 1e-4)
                    ? (-BrakeInput * (BrakeForce / num_wheels) * std::tanh(v_long / 40.0))
                    : 0.0;
                double f_roll = -0.015 * f_susp * std::tanh(v_long / 20.0);
                double raw_long = f_drive + f_brake + f_roll;

                // Map commanded force to Pacejka slip ratio so low forces are linear and high forces saturate smoothly
                double slip_ratio = raw_long / std::max(kBLong * kCLong * max_long, 1.0);
                slip_ratio = FMath::Clamp(slip_ratio, -1.5, 1.5);
                w.slip_ratio = slip_ratio;
                double f_long = PacejkaMagic(slip_ratio, kBLong, kCLong, max_long, kELong);

                // Pacejka lateral cornering grip
                constexpr double kMuLat = 1.25;
                constexpr double kBLat = 8.0;
                constexpr double kCLat = 1.3;
                constexpr double kELat = -1.0;
                double slip_angle = -std::atan2(v_lat, std::max(std::fabs(v_long), 30.0));
                w.slip_angle = slip_angle;
                double f_lat = PacejkaMagic(slip_angle, kBLat, kCLat, kMuLat * f_susp, kELat);

                // Prevent lateral friction from overshooting zero lateral speed at low speeds
                double max_lat_no_reverse = (mass * std::fabs(v_lat)) / (num_wheels * h);
                if (std::fabs(v_long) < 50.0 && std::fabs(f_lat) > max_lat_no_reverse) {
                    f_lat = (f_lat >= 0.0 ? 1.0 : -1.0) * max_lat_no_reverse;
                }

                FVector f_tire = wheel_fwd * f_long + wheel_right * f_lat;
                total_force += f_tire;
                yaw_torque += FVector::CrossProduct(r, f_tire).Z;

                w.angular_velocity = v_long / std::max(WheelRadius, 1.0);
                w.spin_angle_rad += w.angular_velocity * h;
            } else {
                w.grounded = false;
                w.suspension_compression = 0.0;
                w.prev_compression = 0.0;
                w.suspension_force = 0.0;
                w.slip_ratio = 0.0;
                w.slip_angle = 0.0;
            }
        }

        // Anti-roll bar force transfer across left/right wheel pairs (front & rear axles)
        if (AntiRollStiffness > 1e-3 && Wheels.size() >= 4u) {
            for (size_t pair = 0; pair + 1 < Wheels.size(); pair += 2) {
                auto& wl = Wheels[pair];
                auto& wr = Wheels[pair + 1];
                const double diff = wl.suspension_compression - wr.suspension_compression;
                const double arb_f = diff * AntiRollStiffness;
                if (wl.grounded) wl.suspension_force = std::max(0.0, wl.suspension_force - arb_f);
                if (wr.grounded) wr.suspension_force = std::max(0.0, wr.suspension_force + arb_f);
            }
        }

        // Aerodynamic drag
        double speed = Velocity.Size();
        if (speed > 1e-4) {
            total_force -= Velocity * (DragCoeff * speed * 0.001);
        }

        // Integrate chassis linear motion and yaw
        Velocity += (total_force / mass) * h;
        ChassisPosition += Velocity * h;

        YawRate += (yaw_torque / yaw_I) * h;
        YawRate *= std::max(0.0, 1.0 - 1.5 * h);
        if (std::fabs(YawRate) > 1e-9) {
            FQuat dq(FVector::UpVector, YawRate * h);
            ChassisRotation = (dq * ChassisRotation).GetNormalized();
        }
    }

    if (owner && owner->GetRootComponent()) {
        owner->SetActorLocationAndRotation(ChassisPosition, ChassisRotation);
    }
}

size_t UVioVehicleMovementComponent::SyncWheelBonesToSkeleton(USkeletalMeshComponent* SkelMesh,
                                                              const std::vector<FName>& WheelBoneNames) const {
    if (!SkelMesh || !SkelMesh->SkinnedAsset) return 0;
    const FReferenceSkeleton& ref_skel = SkelMesh->SkinnedAsset->GetRefSkeleton();
    const int32 num_bones = ref_skel.GetNum();
    if (SkelMesh->BoneSpaceTransforms.Num() != num_bones) {
        SkelMesh->BoneSpaceTransforms = ref_skel.GetRefBonePose();
    }
    size_t synced = 0;
    const size_t n = std::min(Wheels.size(), WheelBoneNames.size());
    for (size_t i = 0; i < n; ++i) {
        const int32 bi = ref_skel.FindBoneIndex(WheelBoneNames[i]);
        if (bi == INDEX_NONE || !SkelMesh->BoneSpaceTransforms.IsValidIndex(bi)) continue;
        const FTransform& rest = ref_skel.GetRefBonePose()[bi];
        const double steer_deg = FMath::RadiansToDegrees(Wheels[i].steer_angle_rad);
        const double spin_deg = FMath::RadiansToDegrees(Wheels[i].spin_angle_rad);
        const FQuat q_steer = FRotator(0.0, steer_deg, 0.0).Quaternion();
        const FQuat q_spin = FRotator(-spin_deg, 0.0, 0.0).Quaternion();
        SkelMesh->BoneSpaceTransforms[bi].Rotation = (q_steer * q_spin * rest.Rotation).GetNormalized();
        SkelMesh->BoneSpaceTransforms[bi].Translation = rest.Translation + FVector(0.0, 0.0, Wheels[i].suspension_compression);
        ++synced;
    }
    if (synced > 0) SkelMesh->RefreshBoneTransforms();
    return synced;
}
