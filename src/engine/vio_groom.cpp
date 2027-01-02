#include "ooo/vio_groom.h"

#include <algorithm>
#include <cmath>

namespace {

inline uint8 FloatToColorByte(float v) {
    float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8>(std::lrint(c * 255.0f));
}

inline float Vec3fLen(const FVector3f& v) {
    return std::sqrt(v.X * v.X + v.Y * v.Y + v.Z * v.Z);
}

inline FVector3f Vec3fNormalize(const FVector3f& v, const FVector3f& fallback) {
    float len = Vec3fLen(v);
    if (len < 1e-6f) return fallback;
    float inv = 1.0f / len;
    return FVector3f(v.X * inv, v.Y * inv, v.Z * inv);
}

inline float SanitizeFiniteFloat(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

inline double SanitizeFiniteDouble(double v) {
    return std::isfinite(v) ? v : 0.0;
}

inline bool IsFiniteVec3f(const FVector3f& v) {
    return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
}

// Emitted ribbon positions are stored in 32-bit FVector3f; widen world AABB faces outward
// by at most half a float32 ULP so IEEE-754 double->float rounding never pushes an emitted
// vertex outside double-precision Bounds even at large world coordinates.
inline double WidenMinForFloat32(double v) {
    if (!std::isfinite(v) || std::fabs(v) <= 1e-6) return v;
    const double eps = std::fabs(v) * 1e-12;
    const float f = static_cast<float>(v - eps);
    return std::isfinite(f) ? std::min(v, static_cast<double>(f)) : v;
}

inline double WidenMaxForFloat32(double v) {
    if (!std::isfinite(v) || std::fabs(v) <= 1e-6) return v;
    const double eps = std::fabs(v) * 1e-12;
    const float f = static_cast<float>(v + eps);
    return std::isfinite(f) ? std::max(v, static_cast<double>(f)) : v;
}

inline float EvalStrandRadius(float root_radius, float tip_radius, float t) {
    const float rr = SanitizeFiniteFloat(root_radius);
    const float tr = SanitizeFiniteFloat(tip_radius);
    const float r = rr + (tr - rr) * t;
    return (std::isfinite(r) && r > 0.0f) ? r : 0.0f;
}

inline float EvalStrandMaxRadius(float root_radius, float tip_radius) {
    const float rr = SanitizeFiniteFloat(root_radius);
    const float tr = SanitizeFiniteFloat(tip_radius);
    return std::max({0.0f, rr, tr});
}

inline FVector SanitizeScale3D(const FVector& sc) {
    return FVector(SanitizeFiniteDouble(sc.X),
                   SanitizeFiniteDouble(sc.Y),
                   SanitizeFiniteDouble(sc.Z));
}

inline FTransform MakeSafeGroomTransform(const FTransform& comp_xf) {
    const FQuat q = comp_xf.GetRotation();
    const FQuat R_norm = (std::isfinite(q.X) && std::isfinite(q.Y) && std::isfinite(q.Z) && std::isfinite(q.W))
        ? q.GetNormalized()
        : FQuat::Identity;
    const FVector t = comp_xf.GetTranslation();
    const FVector T_clean(SanitizeFiniteDouble(t.X), SanitizeFiniteDouble(t.Y), SanitizeFiniteDouble(t.Z));
    return FTransform(R_norm, T_clean, SanitizeScale3D(comp_xf.GetScale3D()));
}

inline FVector Vec3NormalizeDouble(const FVector& v, const FVector& fallback) {
    const double len_sq = v.X * v.X + v.Y * v.Y + v.Z * v.Z;
    if (!(len_sq > 1e-12) || !std::isfinite(len_sq)) return fallback;
    const double inv = 1.0 / std::sqrt(len_sq);
    return FVector(v.X * inv, v.Y * inv, v.Z * inv);
}

// Per-unit-radius world AABB half-extents (kx, ky, kz) for cross-section sphere:
// - LocalSpace: ext_j = || S * R^T * e_j ||_2 for world coordinate axes e_x, e_y, e_z
// - WorldSpace: (1, 1, 1)
inline FVector ComputeWorldRadiusAxisScales(const FTransform& comp_xf, EVioGroomRadiusSpace radius_space) {
    if (radius_space == EVioGroomRadiusSpace::WorldSpace) {
        return FVector(1.0, 1.0, 1.0);
    }
    const FQuat R = comp_xf.GetRotation().GetNormalized();
    const FVector S = SanitizeScale3D(comp_xf.GetScale3D());
    auto axis_scale = [&](const FVector& world_axis) -> double {
        const FVector local_axis = R.UnrotateVector(world_axis);
        const double x = S.X * local_axis.X;
        const double y = S.Y * local_axis.Y;
        const double z = S.Z * local_axis.Z;
        return std::sqrt(x * x + y * y + z * z);
    };
    return FVector(
        axis_scale(FVector(1.0, 0.0, 0.0)),
        axis_scale(FVector(0.0, 1.0, 0.0)),
        axis_scale(FVector(0.0, 0.0, 1.0)));
}

// Exact silhouette support vector of cross-section sphere { R * S * u : ||u|| <= radius }
// along unit world side vector `side_unit` (LocalSpace), or `side_unit * radius` (WorldSpace).
inline FVector ComputeRibbonHalfWidthWorld(const FQuat& R_norm,
                                           const FVector& S_clean,
                                           EVioGroomRadiusSpace radius_space,
                                           const FVector& side_unit,
                                           double radius) {
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        return FVector::ZeroVector;
    }
    if (radius_space == EVioGroomRadiusSpace::WorldSpace) {
        return side_unit * radius;
    }
    const FVector s_local = R_norm.UnrotateVector(side_unit);
    const FVector scaled(S_clean.X * s_local.X, S_clean.Y * s_local.Y, S_clean.Z * s_local.Z);
    const double denom = std::sqrt(scaled.X * scaled.X + scaled.Y * scaled.Y + scaled.Z * scaled.Z);
    if (denom < 1e-8) {
        return FVector::ZeroVector;
    }
    const double inv_denom = radius / denom;
    const FVector u_star(scaled.X * inv_denom, scaled.Y * inv_denom, scaled.Z * inv_denom);
    const FVector su_star(S_clean.X * u_star.X, S_clean.Y * u_star.Y, S_clean.Z * u_star.Z);
    return R_norm.RotateVector(su_star);
}

FBox ComputeStrandsWorldBox(const std::vector<FVioHairStrand>& strands,
                            const FTransform& xf,
                            EVioGroomRadiusSpace radius_space,
                            float* out_max_radius = nullptr) {
    FBox box;
    const FVector rad_k = ComputeWorldRadiusAxisScales(xf, radius_space);
    float max_rad = 0.0f;
    for (const auto& st : strands) {
        const size_t n = st.points.size();
        if (n == 0) continue;
        max_rad = std::max(max_rad, EvalStrandMaxRadius(st.root_radius, st.tip_radius));
        const float inv_nm1 = (n >= 2) ? (1.0f / static_cast<float>(n - 1)) : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (!IsFiniteVec3f(st.points[i])) continue;
            const FVector wp = xf.TransformPosition(FVector(st.points[i].X, st.points[i].Y, st.points[i].Z));
            const double radius = static_cast<double>(
                (n == 1)
                    ? EvalStrandMaxRadius(st.root_radius, st.tip_radius)
                    : EvalStrandRadius(st.root_radius, st.tip_radius, static_cast<float>(i) * inv_nm1));
            const FVector ext(radius * rad_k.X, radius * rad_k.Y, radius * rad_k.Z);
            const FVector lo = wp - ext;
            const FVector hi = wp + ext;
            box += FVector(WidenMinForFloat32(lo.X), WidenMinForFloat32(lo.Y), WidenMinForFloat32(lo.Z));
            box += FVector(WidenMaxForFloat32(hi.X), WidenMaxForFloat32(hi.Y), WidenMaxForFloat32(hi.Z));
        }
    }
    if (out_max_radius) {
        *out_max_radius = max_rad;
    }
    return box;
}

} // namespace

// ============================================================================
// UVioGroomAsset
// ============================================================================
void UVioGroomAsset::GenerateProceduralGroom(int strand_count, int points_per_strand,
                                             float length_cm, float crown_radius_cm) {
    Strands.clear();
    const int sc = std::max(1, strand_count);
    const int pps = std::max(2, points_per_strand);
    const float len = std::max(1.0f, length_cm);
    const float rad = std::max(0.5f, crown_radius_cm);

    Strands.reserve(static_cast<size_t>(sc));
    const float golden_angle = 2.39996323f;
    const float seg_len = len / static_cast<float>(pps - 1);

    for (int s = 0; s < sc; ++s) {
        // Fibonacci dome distribution over upper scalp cap (elevation 25..90 deg)
        const float u = (static_cast<float>(s) + 0.5f) / static_cast<float>(sc);
        const float z_norm = 0.25f + 0.75f * (1.0f - u);
        const float ring = std::sqrt(std::max(0.0f, 1.0f - z_norm * z_norm));
        const float theta = static_cast<float>(s) * golden_angle;

        const float rx = std::cos(theta) * ring;
        const float ry = std::sin(theta) * ring;
        const float rz = z_norm;

        const FVector3f root(rx * rad, ry * rad, rz * rad);
        // Outward radial drape direction (fallback +X near exact crown apex)
        FVector3f outward = Vec3fNormalize(FVector3f(rx, ry, 0.0f), FVector3f(std::cos(theta), std::sin(theta), 0.0f));
        FVector3f side(-outward.Y, outward.X, 0.0f);

        FVioHairStrand strand;
        strand.points.resize(static_cast<size_t>(pps));
        strand.prev_points.resize(static_cast<size_t>(pps));
        strand.root_radius = 0.35f;
        strand.tip_radius = 0.08f;

        // Subtle strand-to-strand melanin color variation
        const float tint = 0.88f + 0.24f * (0.5f + 0.5f * std::sin(static_cast<float>(s) * 1.618f));
        strand.root_color = FLinearColor(0.08f * tint, 0.05f * tint, 0.03f * tint, 1.0f);
        strand.tip_color = FLinearColor(0.28f * tint, 0.19f * tint, 0.12f * tint, 1.0f);

        FVector3f cur = root;
        strand.points[0] = cur;
        strand.prev_points[0] = cur;

        for (int p = 1; p < pps; ++p) {
            const float t = static_cast<float>(p) / static_cast<float>(pps - 1);
            // Smooth curve from crown outward into gravity-draped fall with gentle wave
            const float out_w = std::max(0.12f, 1.0f - t * 1.15f);
            const float down_w = 0.25f + t * 1.45f;
            const float wave = 0.12f * std::sin(t * 9.42477f + theta * 2.0f);
            FVector3f dir(
                outward.X * out_w + side.X * wave,
                outward.Y * out_w + side.Y * wave,
                (1.0f - t) * rz * 0.35f - down_w);
            dir = Vec3fNormalize(dir, FVector3f(0.0f, 0.0f, -1.0f));
            cur = FVector3f(cur.X + dir.X * seg_len, cur.Y + dir.Y * seg_len, cur.Z + dir.Z * seg_len);
            strand.points[static_cast<size_t>(p)] = cur;
            strand.prev_points[static_cast<size_t>(p)] = cur;
        }
        Strands.push_back(std::move(strand));
    }
}

FBox UVioGroomAsset::ComputeBounds() const {
    FBox b;
    for (const auto& st : Strands) {
        const size_t n = st.points.size();
        if (n == 0) continue;
        const float inv_nm1 = (n >= 2) ? (1.0f / static_cast<float>(n - 1)) : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (!IsFiniteVec3f(st.points[i])) continue;
            const double radius = static_cast<double>(
                (n == 1)
                    ? EvalStrandMaxRadius(st.root_radius, st.tip_radius)
                    : EvalStrandRadius(st.root_radius, st.tip_radius, static_cast<float>(i) * inv_nm1));
            const FVector p(st.points[i].X, st.points[i].Y, st.points[i].Z);
            const FVector ext(radius, radius, radius);
            b += (p - ext);
            b += (p + ext);
        }
    }
    return b;
}

// ============================================================================
// UVioGroomComponent
// ============================================================================
UVioGroomComponent::UVioGroomComponent() {
    PrimitiveKind = EPrimitiveKind::Groom;
    CollisionEnabled = ECollisionEnabled::NoCollision;
    bCastShadow = true;
}

void UVioGroomComponent::SetGroomAsset(UVioGroomAsset* InAsset) {
    GroomAsset = InAsset;
    SimStrands.clear();
    RestPositions_.clear();
    RestSegmentLengths_.clear();
    RestRootLocalBox_ = FBox();
    MaxStrandLengthCm_ = 0.0f;
    MaxStrandRadiusCm_ = 0.0f;
    SimTime_ = 0.0f;

    if (GroomAsset) {
        SimStrands = GroomAsset->Strands;
        RestPositions_.resize(SimStrands.size());
        RestSegmentLengths_.resize(SimStrands.size());
        for (size_t s = 0; s < SimStrands.size(); ++s) {
            auto& st = SimStrands[s];
            if (st.prev_points.size() != st.points.size()) {
                st.prev_points = st.points;
            }
            RestPositions_[s] = st.points;
            const size_t n = st.points.size();
            if (n >= 1) {
                if (IsFiniteVec3f(st.points[0])) {
                    RestRootLocalBox_ += FVector(st.points[0].X, st.points[0].Y, st.points[0].Z);
                }
                MaxStrandRadiusCm_ = std::max(MaxStrandRadiusCm_, EvalStrandMaxRadius(st.root_radius, st.tip_radius));
            }
            if (n >= 2) {
                RestSegmentLengths_[s].resize(n - 1);
                float total_len = 0.0f;
                for (size_t i = 0; i + 1 < n; ++i) {
                    const FVector3f d = st.points[i + 1] - st.points[i];
                    const float raw_len = Vec3fLen(d);
                    const float seg = (std::isfinite(raw_len) && raw_len > 1e-3f) ? raw_len : 1e-3f;
                    RestSegmentLengths_[s][i] = seg;
                    total_len += seg;
                }
                MaxStrandLengthCm_ = std::max(MaxStrandLengthCm_, total_len);
            }
        }
    }

    bGpuStatePendingSync = false;
    PendingGpuSyncFn = nullptr;
    ++CpuStateRevision;
    ++SimStepRevision;
    ++GeometryRevision;
    UpdateBounds();
    MarkRenderStateDirty();
}

void UVioGroomComponent::TickGroom(float dt, const FVector& wind_cm_s) {
    SyncFromGpuIfNeeded();
    if (SimStrands.empty() || dt <= 0.0f) return;

    const float clamped_dt = std::min(dt, 0.05f);
    const float dt2 = clamped_dt * clamped_dt;
    const float damp = std::clamp(Damping, 0.0f, 0.999f);
    const float stiff = std::clamp(Stiffness, 0.0f, 1.0f);
    SimTime_ += clamped_dt;

    // Transform world gravity & wind into local component space so simulation stays attached to the head/actor
    const FQuat inv_rot = GetComponentQuat().Inverse();
    const FVector local_grav = inv_rot.RotateVector(Gravity);
    const FVector local_wind = inv_rot.RotateVector(wind_cm_s);
    const float gx = static_cast<float>(local_grav.X);
    const float gy = static_cast<float>(local_grav.Y);
    const float gz = static_cast<float>(local_grav.Z);
    const float wx = static_cast<float>(local_wind.X);
    const float wy = static_cast<float>(local_wind.Y);
    const float wz = static_cast<float>(local_wind.Z);
    const float wind_mag = std::sqrt(wx * wx + wy * wy + wz * wz);

    // Dynamic Follow-The-Leader (FTL) with velocity correction damping (Müller et al., 2012):
    // guarantees exact rest segment inextensibility in a single O(n) pass with silky natural swing inertia!
    const float ftl_vel_damp = std::clamp(0.68f + 0.02f * static_cast<float>(std::clamp(ConstraintIterations, 1, 12)), 0.50f, 0.90f);

    for (size_t s = 0; s < SimStrands.size(); ++s) {
        auto& st = SimStrands[s];
        const size_t n = st.points.size();
        if (n < 2) continue;
        if (st.prev_points.size() != n) st.prev_points = st.points;
        const auto& rest = RestPositions_[s];
        const auto& seg_lens = RestSegmentLengths_[s];

        // Pin root vertex 0 strictly to its rest position
        st.points[0] = rest[0];
        st.prev_points[0] = rest[0];

        // 1. Verlet integration + 3D divergence-free curl wind turbulence + rest-pose elastic attraction
        const float phase = static_cast<float>(s) * 0.73f;
        const float inv_nm1 = 1.0f / static_cast<float>(n - 1);
        for (size_t i = 1; i < n; ++i) {
            const FVector3f cur = st.points[i];
            const FVector3f prev = st.prev_points[i];
            const float t = static_cast<float>(i) * inv_nm1;

            const float vx = (cur.X - prev.X) * damp;
            const float vy = (cur.Y - prev.Y) * damp;
            const float vz = (cur.Z - prev.Z) * damp;

            // Smooth 3D swirling curl wind gusts scaling cleanly toward tips
            float ax = gx;
            float ay = gy;
            float az = gz;
            if (wind_mag > 1e-3f) {
                const float wt = SimTime_ * 5.8f + phase + t * 3.14159f;
                const float sp = cur.X * 0.045f + cur.Y * 0.038f + cur.Z * 0.032f;
                const float flutter = 1.0f + 0.28f * std::sin(wt + sp);
                const float wind_drag = (0.35f + 0.65f * t) * 3.5f * flutter;
                const float curl_amp = wind_mag * (0.18f * t);
                const float swirl_x = std::cos(wt * 1.13f + cur.Y * 0.06f) * curl_amp;
                const float swirl_y = std::sin(wt * 0.91f + cur.Z * 0.06f) * curl_amp;
                const float swirl_z = std::sin(wt * 1.37f + cur.X * 0.05f) * (curl_amp * 0.45f);
                ax += wx * wind_drag + swirl_x;
                ay += wy * wind_drag + swirl_y;
                az += wz * wind_drag + swirl_z;
            }

            FVector3f next(cur.X + vx + ax * dt2,
                           cur.Y + vy + ay * dt2,
                           cur.Z + vz + az * dt2);

            // Rest-pose elastic attraction (stronger near root, softer at tip)
            if (stiff > 0.0f) {
                const float k = stiff * (1.0f - 0.65f * t) * clamped_dt * 8.0f;
                const float alpha = std::clamp(k, 0.0f, 0.5f);
                next.X += (rest[i].X - next.X) * alpha;
                next.Y += (rest[i].Y - next.Y) * alpha;
                next.Z += (rest[i].Z - next.Z) * alpha;
            }

            st.prev_points[i] = cur;
            st.points[i] = next;
        }

        // 2. Dynamic Follow-The-Leader (FTL) single-pass exact inextensibility + curvature bending + velocity correction
        const float bend_alpha = std::clamp(stiff * 0.22f, 0.0f, 0.22f);
        for (size_t i = 0; i + 1 < n; ++i) {
            const FVector3f& p0 = st.points[i];
            FVector3f p1_old = st.points[i + 1];
            float dx = p1_old.X - p0.X;
            float dy = p1_old.Y - p0.Y;
            float dz = p1_old.Z - p0.Z;

            // Gentle local curvature preservation toward rest segment direction
            if (bend_alpha > 1e-4f) {
                const float rdx = rest[i + 1].X - rest[i].X;
                const float rdy = rest[i + 1].Y - rest[i].Y;
                const float rdz = rest[i + 1].Z - rest[i].Z;
                const float seg_w = bend_alpha * (1.0f - 0.5f * static_cast<float>(i) * inv_nm1);
                dx += (rdx - dx) * seg_w;
                dy += (rdy - dy) * seg_w;
                dz += (rdz - dz) * seg_w;
            }

            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            const float target = seg_lens[i];
            FVector3f p1_new;
            if (dist > 1e-6f) {
                const float scale = target / dist;
                p1_new = FVector3f(p0.X + dx * scale, p0.Y + dy * scale, p0.Z + dz * scale);
            } else {
                p1_new = FVector3f(p0.X, p0.Y, p0.Z - target);
            }
            st.points[i + 1] = p1_new;

            // FTL Müller velocity correction: propagate constraint pull back into parent's previous position
            // so energy isn't artificially injected into child segments (eliminates stiff snapping!)
            if (i > 0) {
                const float corr_x = (p1_new.X - p1_old.X) * ftl_vel_damp;
                const float corr_y = (p1_new.Y - p1_old.Y) * ftl_vel_damp;
                const float corr_z = (p1_new.Z - p1_old.Z) * ftl_vel_damp;
                st.prev_points[i].X += corr_x;
                st.prev_points[i].Y += corr_y;
                st.prev_points[i].Z += corr_z;
            }
        }
        st.points[0] = rest[0];
        st.prev_points[0] = rest[0];
    }

    ++CpuStateRevision;
    ++SimStepRevision;
    ++GeometryRevision;
    UpdateBounds();
    MarkRenderStateDirty();
}

void UVioGroomComponent::BuildStrandRibbonGeometry(const FVector& cam_pos,
                                                   std::vector<FVector3f>& out_pos,
                                                   std::vector<FVector3f>& out_tan,
                                                   std::vector<FVector2f>& out_uv,
                                                   std::vector<FColor>& out_col,
                                                   std::vector<uint32>& out_idx) const {
    SyncFromGpuIfNeeded();
    out_pos.clear();
    out_tan.clear();
    out_uv.clear();
    out_col.clear();
    out_idx.clear();
    if (SimStrands.empty()) return;

    size_t total_verts = 0;
    size_t total_indices = 0;
    for (const auto& st : SimStrands) {
        if (st.points.size() >= 2) {
            total_verts += st.points.size() * 2u;
            total_indices += (st.points.size() - 1u) * 6u;
        }
    }
    out_pos.reserve(total_verts);
    out_tan.reserve(total_verts);
    out_uv.reserve(total_verts);
    out_col.reserve(total_verts);
    out_idx.reserve(total_indices);

    const FTransform comp_xf = MakeSafeGroomTransform(GetComponentTransform());
    const FQuat R_norm = comp_xf.GetRotation();
    const FVector S_clean = comp_xf.GetScale3D();

    std::vector<FVector> world_pts;
    for (const auto& st : SimStrands) {
        const size_t n = st.points.size();
        if (n < 2) continue;

        world_pts.resize(n);
        bool all_finite = true;
        for (size_t i = 0; i < n; ++i) {
            if (!IsFiniteVec3f(st.points[i])) {
                all_finite = false;
                break;
            }
            world_pts[i] = comp_xf.TransformPosition(FVector(st.points[i].X, st.points[i].Y, st.points[i].Z));
        }
        if (!all_finite) continue;

        const uint32 strand_base = static_cast<uint32>(out_pos.size());
        const float inv_nm1 = 1.0f / static_cast<float>(n - 1);

        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) * inv_nm1;

            // Compute smooth unit tangent along strand
            FVector raw_tan;
            if (i == 0) {
                raw_tan = world_pts[1] - world_pts[0];
            } else if (i + 1 == n) {
                raw_tan = world_pts[i] - world_pts[i - 1];
            } else {
                raw_tan = world_pts[i + 1] - world_pts[i - 1];
            }
            const FVector tan_d = Vec3NormalizeDouble(raw_tan, FVector(0.0, 0.0, -1.0));
            const FVector3f tan(static_cast<float>(tan_d.X), static_cast<float>(tan_d.Y), static_cast<float>(tan_d.Z));

            // Camera-facing ribbon width axis perpendicular to strand tangent
            const FVector& p = world_pts[i];
            const FVector to_cam = Vec3NormalizeDouble(cam_pos - p, FVector(1.0, 0.0, 0.0));
            FVector side = FVector::CrossProduct(tan_d, to_cam);
            if (side.SizeSquared() < 1e-8) {
                const FVector alt = (std::fabs(tan_d.Z) < 0.9) ? FVector(0.0, 0.0, 1.0) : FVector(1.0, 0.0, 0.0);
                side = FVector::CrossProduct(tan_d, alt);
            }
            side = Vec3NormalizeDouble(side, FVector(1.0, 0.0, 0.0));

            const float radius = EvalStrandRadius(st.root_radius, st.tip_radius, t);
            const FVector half_width = ComputeRibbonHalfWidthWorld(
                R_norm, S_clean, RadiusSpace, side, static_cast<double>(radius));

            const float r = st.root_color.R + (st.tip_color.R - st.root_color.R) * t;
            const float g = st.root_color.G + (st.tip_color.G - st.root_color.G) * t;
            const float b = st.root_color.B + (st.tip_color.B - st.root_color.B) * t;
            const float a = st.root_color.A + (st.tip_color.A - st.root_color.A) * t;
            const FColor col(FloatToColorByte(r), FloatToColorByte(g), FloatToColorByte(b), FloatToColorByte(a));

            const FVector p_left = p - half_width;
            const FVector p_right = p + half_width;
            out_pos.emplace_back(static_cast<float>(p_left.X), static_cast<float>(p_left.Y), static_cast<float>(p_left.Z));
            out_pos.emplace_back(static_cast<float>(p_right.X), static_cast<float>(p_right.Y), static_cast<float>(p_right.Z));

            out_tan.push_back(tan);
            out_tan.push_back(tan);

            out_uv.emplace_back(0.0f, t);
            out_uv.emplace_back(1.0f, t);

            out_col.push_back(col);
            out_col.push_back(col);
        }

        for (size_t i = 0; i + 1 < n; ++i) {
            const uint32 v0 = strand_base + static_cast<uint32>(i * 2u);
            const uint32 v1 = v0 + 1u;
            const uint32 v2 = v0 + 2u;
            const uint32 v3 = v0 + 3u;
            out_idx.push_back(v0);
            out_idx.push_back(v1);
            out_idx.push_back(v2);
            out_idx.push_back(v1);
            out_idx.push_back(v3);
            out_idx.push_back(v2);
        }
    }
}

void UVioGroomComponent::UpdateBounds() {
    SyncFromGpuIfNeeded();
    const FTransform xf = MakeSafeGroomTransform(GetComponentTransform());
    float observed_max_rad = 0.0f;
    const FBox box = ComputeStrandsWorldBox(SimStrands, xf, RadiusSpace, &observed_max_rad);
    MaxStrandRadiusCm_ = observed_max_rad;
    LastBoundsRadiusSpace_ = RadiusSpace;
    if (box.IsValid) {
        Bounds = FBoxSphereBounds(box);
        bBoundsValid = true;
    } else {
        USceneComponent::UpdateBounds();
    }
}

FBoxSphereBounds UVioGroomComponent::GetConservativeBoundsNoGpuSync() const {
    const FTransform xf = MakeSafeGroomTransform(GetComponentTransform());

    // Strand cross-section radii live on CPU metadata and are never modified by GPU simulation,
    // so scanning them requires zero GPU->CPU readbacks even when bGpuStatePendingSync == true.
    float max_rad = std::max(0.0f, SanitizeFiniteFloat(MaxStrandRadiusCm_));
    if (!SimStrands.empty()) {
        float sim_max_rad = 0.0f;
        for (const auto& st : SimStrands) {
            if (!st.points.empty()) {
                sim_max_rad = std::max(sim_max_rad, EvalStrandMaxRadius(st.root_radius, st.tip_radius));
            }
        }
        max_rad = sim_max_rad;
    }

    FBox world_box;
    if (RestRootLocalBox_.IsValid) {
        const FVector corners[8] = {
            FVector(RestRootLocalBox_.Min.X, RestRootLocalBox_.Min.Y, RestRootLocalBox_.Min.Z),
            FVector(RestRootLocalBox_.Max.X, RestRootLocalBox_.Min.Y, RestRootLocalBox_.Min.Z),
            FVector(RestRootLocalBox_.Min.X, RestRootLocalBox_.Max.Y, RestRootLocalBox_.Min.Z),
            FVector(RestRootLocalBox_.Max.X, RestRootLocalBox_.Max.Y, RestRootLocalBox_.Min.Z),
            FVector(RestRootLocalBox_.Min.X, RestRootLocalBox_.Min.Y, RestRootLocalBox_.Max.Z),
            FVector(RestRootLocalBox_.Max.X, RestRootLocalBox_.Min.Y, RestRootLocalBox_.Max.Z),
            FVector(RestRootLocalBox_.Min.X, RestRootLocalBox_.Max.Y, RestRootLocalBox_.Max.Z),
            FVector(RestRootLocalBox_.Max.X, RestRootLocalBox_.Max.Y, RestRootLocalBox_.Max.Z),
        };
        for (const FVector& c : corners) {
            world_box += xf.TransformPosition(c);
        }
        const FVector sc = SanitizeScale3D(xf.GetScale3D());
        const double max_scale = std::max({std::fabs(sc.X), std::fabs(sc.Y), std::fabs(sc.Z)});
        const double len_pad = static_cast<double>(std::max(0.0f, SanitizeFiniteFloat(MaxStrandLengthCm_))) * max_scale
                             + 4.0 * std::max(1.0, max_scale);
        const FVector rad_k = ComputeWorldRadiusAxisScales(xf, RadiusSpace);
        const FVector total_pad(
            len_pad + static_cast<double>(max_rad) * rad_k.X,
            len_pad + static_cast<double>(max_rad) * rad_k.Y,
            len_pad + static_cast<double>(max_rad) * rad_k.Z);
        world_box.Min -= total_pad;
        world_box.Max += total_pad;
        world_box.Min = FVector(
            WidenMinForFloat32(world_box.Min.X),
            WidenMinForFloat32(world_box.Min.Y),
            WidenMinForFloat32(world_box.Min.Z));
        world_box.Max = FVector(
            WidenMaxForFloat32(world_box.Max.X),
            WidenMaxForFloat32(world_box.Max.Y),
            WidenMaxForFloat32(world_box.Max.Z));
    }

    // When CPU strand state is authoritative, union with exact strand+radius bounds so directly
    // edited/animated endpoints beyond rest length are enclosed with zero GPU readback.
    if (!bGpuStatePendingSync && !SimStrands.empty()) {
        const FBox cur_box = ComputeStrandsWorldBox(SimStrands, xf, RadiusSpace);
        if (cur_box.IsValid) {
            world_box += cur_box;
        }
    }

    if (world_box.IsValid) {
        return FBoxSphereBounds(world_box);
    }
    if (bBoundsValid && !AreBoundsStaleForRadiusSpace() && Bounds.SphereRadius > 0.0) {
        return Bounds;
    }
    return FBoxSphereBounds(GetComponentLocation(), FVector(50.0, 50.0, 50.0), 87.0);
}
