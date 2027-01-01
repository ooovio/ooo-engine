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

inline FVector3f Vec3fCross(const FVector3f& a, const FVector3f& b) {
    return FVector3f(
        a.Y * b.Z - a.Z * b.Y,
        a.Z * b.X - a.X * b.Z,
        a.X * b.Y - a.Y * b.X);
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
        for (const auto& pt : st.points) {
            b += FVector(pt.X, pt.Y, pt.Z);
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
                RestRootLocalBox_ += FVector(st.points[0].X, st.points[0].Y, st.points[0].Z);
            }
            if (n >= 2) {
                RestSegmentLengths_[s].resize(n - 1);
                float total_len = 0.0f;
                for (size_t i = 0; i + 1 < n; ++i) {
                    const FVector3f d = st.points[i + 1] - st.points[i];
                    const float seg = std::max(Vec3fLen(d), 1e-3f);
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

    const FTransform comp_xf = GetComponentTransform();
    const FVector3f cam_f(static_cast<float>(cam_pos.X),
                          static_cast<float>(cam_pos.Y),
                          static_cast<float>(cam_pos.Z));

    std::vector<FVector3f> world_pts;
    for (const auto& st : SimStrands) {
        const size_t n = st.points.size();
        if (n < 2) continue;

        world_pts.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const FVector wp = comp_xf.TransformPosition(FVector(st.points[i].X, st.points[i].Y, st.points[i].Z));
            world_pts[i] = FVector3f(static_cast<float>(wp.X), static_cast<float>(wp.Y), static_cast<float>(wp.Z));
        }

        const uint32 strand_base = static_cast<uint32>(out_pos.size());
        const float inv_nm1 = 1.0f / static_cast<float>(n - 1);

        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) * inv_nm1;

            // Compute smooth unit tangent along strand
            FVector3f raw_tan;
            if (i == 0) {
                raw_tan = FVector3f(world_pts[1].X - world_pts[0].X,
                                    world_pts[1].Y - world_pts[0].Y,
                                    world_pts[1].Z - world_pts[0].Z);
            } else if (i + 1 == n) {
                raw_tan = FVector3f(world_pts[i].X - world_pts[i - 1].X,
                                    world_pts[i].Y - world_pts[i - 1].Y,
                                    world_pts[i].Z - world_pts[i - 1].Z);
            } else {
                raw_tan = FVector3f(world_pts[i + 1].X - world_pts[i - 1].X,
                                    world_pts[i + 1].Y - world_pts[i - 1].Y,
                                    world_pts[i + 1].Z - world_pts[i - 1].Z);
            }
            const FVector3f tan = Vec3fNormalize(raw_tan, FVector3f(0.0f, 0.0f, -1.0f));

            // Camera-facing ribbon width axis perpendicular to strand tangent
            const FVector3f to_cam = Vec3fNormalize(
                FVector3f(cam_f.X - world_pts[i].X, cam_f.Y - world_pts[i].Y, cam_f.Z - world_pts[i].Z),
                FVector3f(1.0f, 0.0f, 0.0f));
            FVector3f side = Vec3fCross(tan, to_cam);
            if (Vec3fLen(side) < 1e-4f) {
                const FVector3f alt = (std::fabs(tan.Z) < 0.9f) ? FVector3f(0.0f, 0.0f, 1.0f) : FVector3f(1.0f, 0.0f, 0.0f);
                side = Vec3fCross(tan, alt);
            }
            side = Vec3fNormalize(side, FVector3f(1.0f, 0.0f, 0.0f));

            const float radius = st.root_radius + (st.tip_radius - st.root_radius) * t;
            const FVector3f& p = world_pts[i];

            const float r = st.root_color.R + (st.tip_color.R - st.root_color.R) * t;
            const float g = st.root_color.G + (st.tip_color.G - st.root_color.G) * t;
            const float b = st.root_color.B + (st.tip_color.B - st.root_color.B) * t;
            const float a = st.root_color.A + (st.tip_color.A - st.root_color.A) * t;
            const FColor col(FloatToColorByte(r), FloatToColorByte(g), FloatToColorByte(b), FloatToColorByte(a));

            out_pos.emplace_back(p.X - side.X * radius, p.Y - side.Y * radius, p.Z - side.Z * radius);
            out_pos.emplace_back(p.X + side.X * radius, p.Y + side.Y * radius, p.Z + side.Z * radius);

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
    FBox box;
    const FTransform xf = GetComponentTransform();
    for (const auto& st : SimStrands) {
        for (const auto& pt : st.points) {
            box += xf.TransformPosition(FVector(pt.X, pt.Y, pt.Z));
        }
    }
    if (box.IsValid) {
        Bounds = FBoxSphereBounds(box);
        bBoundsValid = true;
    } else {
        USceneComponent::UpdateBounds();
    }
}

FBoxSphereBounds UVioGroomComponent::GetConservativeBoundsNoGpuSync() const {
    if (RestRootLocalBox_.IsValid) {
        const FTransform xf = GetComponentTransform();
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
        FBox world_box;
        for (const FVector& c : corners) {
            world_box += xf.TransformPosition(c);
        }
        const FVector sc = xf.GetScale3D();
        const double max_scale = std::max({std::fabs(sc.X), std::fabs(sc.Y), std::fabs(sc.Z), 1.0});
        const double pad = static_cast<double>(MaxStrandLengthCm_) * max_scale + 4.0;
        world_box.Min -= FVector(pad, pad, pad);
        world_box.Max += FVector(pad, pad, pad);
        return FBoxSphereBounds(world_box);
    }
    if (bBoundsValid && Bounds.SphereRadius > 0.0) {
        return Bounds;
    }
    return FBoxSphereBounds(GetComponentLocation(), FVector(50.0, 50.0, 50.0), 87.0);
}
