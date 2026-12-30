#include "ooovio/vio_physics_advanced.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ooovio {

// ============================================================================
// Convex Hull Utilities & 3D Incremental Quickhull
// ============================================================================

namespace {

struct HullFace {
    int v0 = 0;
    int v1 = 0;
    int v2 = 0;
    FVector normal = FVector::ZeroVector;
    double offset = 0.0;
    bool alive = true;
};

static bool MakeOutwardFace(const std::vector<FVector>& pts,
                            int a, int b, int c,
                            const FVector& interior,
                            HullFace& out) {
    FVector ab = pts[b] - pts[a];
    FVector ac = pts[c] - pts[a];
    FVector n = FVector::CrossProduct(ab, ac);
    double len = n.Size();
    if (len <= 1e-12) return false;
    n /= len;
    if (FVector::DotProduct(n, interior - pts[a]) > 0.0) {
        std::swap(b, c);
        n = -n;
    }
    out.v0 = a;
    out.v1 = b;
    out.v2 = c;
    out.normal = n;
    out.offset = FVector::DotProduct(n, pts[a]);
    out.alive = true;
    return true;
}

static void ComputeHullMassProperties(const std::vector<FVector>& pts,
                                      const std::vector<HullFace>& faces,
                                      FVector& out_center,
                                      double& out_volume,
                                      FVector& out_inertia_diag) {
    double vol6_sum = 0.0;
    FVector weighted_centroid = FVector::ZeroVector;

    // Accumulate signed tetrahedron volume and centroid relative to origin
    for (const auto& f : faces) {
        if (!f.alive) continue;
        const FVector& a = pts[f.v0];
        const FVector& b = pts[f.v1];
        const FVector& c = pts[f.v2];
        double vol6 = FVector::DotProduct(a, FVector::CrossProduct(b, c));
        vol6_sum += vol6;
        weighted_centroid += (a + b + c) * (vol6 * 0.25);
    }

    if (std::fabs(vol6_sum) <= 1e-12) {
        FVector mn(1e30, 1e30, 1e30), mx(-1e30, -1e30, -1e30);
        FVector sum = FVector::ZeroVector;
        for (const auto& p : pts) {
            sum += p;
            mn.X = std::min(mn.X, p.X); mn.Y = std::min(mn.Y, p.Y); mn.Z = std::min(mn.Z, p.Z);
            mx.X = std::max(mx.X, p.X); mx.Y = std::max(mx.Y, p.Y); mx.Z = std::max(mx.Z, p.Z);
        }
        out_center = pts.empty() ? FVector::ZeroVector : (sum / static_cast<double>(pts.size()));
        out_volume = 0.0;
        FVector ext = (mx - mn) * 0.5;
        double hx = std::max(ext.X, 1.0), hy = std::max(ext.Y, 1.0), hz = std::max(ext.Z, 1.0);
        out_inertia_diag = FVector((hy * hy + hz * hz) / 3.0,
                                   (hx * hx + hz * hz) / 3.0,
                                   (hx * hx + hy * hy) / 3.0);
        return;
    }

    out_volume = std::fabs(vol6_sum) / 6.0;
    out_center = weighted_centroid / vol6_sum;

    // Exact unit-density inertia about centroid via canonical tetrahedra (Tonon / Mirtich)
    double ixx = 0.0, iyy = 0.0, izz = 0.0;
    const double sign = (vol6_sum >= 0.0) ? 1.0 : -1.0;
    for (const auto& f : faces) {
        if (!f.alive) continue;
        FVector a = pts[f.v0] - out_center;
        FVector b = pts[f.v1] - out_center;
        FVector c = pts[f.v2] - out_center;
        double detJ = sign * FVector::DotProduct(a, FVector::CrossProduct(b, c));
        double x_term = a.X * a.X + a.X * b.X + b.X * b.X + a.X * c.X + b.X * c.X + c.X * c.X;
        double y_term = a.Y * a.Y + a.Y * b.Y + b.Y * b.Y + a.Y * c.Y + b.Y * c.Y + c.Y * c.Y;
        double z_term = a.Z * a.Z + a.Z * b.Z + b.Z * b.Z + a.Z * c.Z + b.Z * c.Z + c.Z * c.Z;
        ixx += detJ * (y_term + z_term) / 60.0;
        iyy += detJ * (x_term + z_term) / 60.0;
        izz += detJ * (x_term + y_term) / 60.0;
    }

    out_inertia_diag = FVector(
        std::max(ixx / out_volume, 1e-4),
        std::max(iyy / out_volume, 1e-4),
        std::max(izz / out_volume, 1e-4)
    );
}

static uint64_t EdgeKey(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

} // namespace

FVector FVioConvexHull::SupportLocal(const FVector& dir) const {
    if (vertices.empty()) return FVector::ZeroVector;
    double best_dot = -std::numeric_limits<double>::infinity();
    size_t best_idx = 0;
    for (size_t i = 0; i < vertices.size(); ++i) {
        double d = FVector::DotProduct(vertices[i], dir);
        if (d > best_dot) {
            best_dot = d;
            best_idx = i;
        }
    }
    return vertices[best_idx];
}

FVioConvexHull FVioConvexHull::MakeBoxHull(const FVector& half_extents) {
    FVector h(std::max(std::fabs(half_extents.X), 1e-4),
              std::max(std::fabs(half_extents.Y), 1e-4),
              std::max(std::fabs(half_extents.Z), 1e-4));
    FVioConvexHull hull;
    hull.vertices = {
        {-h.X, -h.Y, -h.Z}, { h.X, -h.Y, -h.Z}, { h.X,  h.Y, -h.Z}, {-h.X,  h.Y, -h.Z},
        {-h.X, -h.Y,  h.Z}, { h.X, -h.Y,  h.Z}, { h.X,  h.Y,  h.Z}, {-h.X,  h.Y,  h.Z}
    };
    hull.center = FVector::ZeroVector;
    hull.volume = 8.0 * h.X * h.Y * h.Z;
    hull.inertia_diag = FVector((h.Y * h.Y + h.Z * h.Z) / 3.0,
                                (h.X * h.X + h.Z * h.Z) / 3.0,
                                (h.X * h.X + h.Y * h.Y) / 3.0);
    return hull;
}

FVioConvexHull FVioConvexHull::MakeTetraHull(double size) {
    double s = std::max(std::fabs(size), 1e-4);
    // Regular tetrahedron inscribed in cube [-s, s]^3 scaled by 1/sqrt(3) so circumradius == s
    double a = s / std::sqrt(3.0);
    std::vector<FVector> pts = {
        { a,  a,  a},
        { a, -a, -a},
        {-a,  a, -a},
        {-a, -a,  a}
    };
    return MakeConvexHullFromPoints(pts);
}

FVioConvexHull FVioConvexHull::MakeConvexHullFromPoints(const std::vector<FVector>& input_pts) {
    FVioConvexHull hull;
    if (input_pts.empty()) return hull;

    // 1. Deduplicate near-identical points
    std::vector<FVector> pts;
    pts.reserve(input_pts.size());
    for (const auto& p : input_pts) {
        bool dup = false;
        for (const auto& q : pts) {
            if ((p - q).SizeSquared() <= 1e-12) {
                dup = true;
                break;
            }
        }
        if (!dup) pts.push_back(p);
    }

    if (pts.size() < 4) {
        hull.vertices = pts;
        std::vector<HullFace> empty_faces;
        ComputeHullMassProperties(pts, empty_faces, hull.center, hull.volume, hull.inertia_diag);
        return hull;
    }

    // 2. Find initial non-degenerate tetrahedron from extreme points
    int i_min_x = 0, i_max_x = 0;
    for (int i = 1; i < static_cast<int>(pts.size()); ++i) {
        if (pts[i].X < pts[i_min_x].X) i_min_x = i;
        if (pts[i].X > pts[i_max_x].X) i_max_x = i;
    }
    int i0 = i_min_x;
    int i1 = i_max_x;
    if (i0 == i1) {
        double max_d2 = -1.0;
        for (int i = 1; i < static_cast<int>(pts.size()); ++i) {
            double d2 = (pts[i] - pts[0]).SizeSquared();
            if (d2 > max_d2) { max_d2 = d2; i1 = i; }
        }
    }

    // Farthest point from line (i0, i1)
    FVector line_dir = (pts[i1] - pts[i0]).GetSafeNormal(1e-12, FVector::ForwardVector);
    int i2 = -1;
    double max_line_d2 = 1e-12;
    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        if (i == i0 || i == i1) continue;
        FVector v = pts[i] - pts[i0];
        FVector perp = v - line_dir * FVector::DotProduct(v, line_dir);
        double d2 = perp.SizeSquared();
        if (d2 > max_line_d2) { max_line_d2 = d2; i2 = i; }
    }
    if (i2 < 0) {
        hull.vertices = pts;
        std::vector<HullFace> empty_faces;
        ComputeHullMassProperties(pts, empty_faces, hull.center, hull.volume, hull.inertia_diag);
        return hull;
    }

    // Farthest point from plane (i0, i1, i2)
    FVector plane_n = FVector::CrossProduct(pts[i1] - pts[i0], pts[i2] - pts[i0]).GetSafeNormal();
    int i3 = -1;
    double max_plane_d = 1e-9;
    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        if (i == i0 || i == i1 || i == i2) continue;
        double d = std::fabs(FVector::DotProduct(pts[i] - pts[i0], plane_n));
        if (d > max_plane_d) { max_plane_d = d; i3 = i; }
    }
    if (i3 < 0) {
        hull.vertices = pts;
        std::vector<HullFace> empty_faces;
        ComputeHullMassProperties(pts, empty_faces, hull.center, hull.volume, hull.inertia_diag);
        return hull;
    }

    FVector interior = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    std::vector<HullFace> faces;
    faces.reserve(64);
    HullFace f;
    if (MakeOutwardFace(pts, i0, i1, i2, interior, f)) faces.push_back(f);
    if (MakeOutwardFace(pts, i0, i1, i3, interior, f)) faces.push_back(f);
    if (MakeOutwardFace(pts, i1, i2, i3, interior, f)) faces.push_back(f);
    if (MakeOutwardFace(pts, i2, i0, i3, interior, f)) faces.push_back(f);

    // Compute scale-dependent epsilon
    double scale = 1.0;
    for (const auto& p : pts) {
        scale = std::max(scale, (p - interior).Size());
    }
    const double eps = 1e-7 * scale;

    // 3. Incremental beneath-beyond expansion
    std::vector<bool> processed(pts.size(), false);
    processed[i0] = processed[i1] = processed[i2] = processed[i3] = true;

    for (size_t iter = 0; iter < pts.size(); ++iter) {
        // Pick the farthest outside point across all alive faces
        int best_pt = -1;
        double best_dist = eps;
        for (int p_idx = 0; p_idx < static_cast<int>(pts.size()); ++p_idx) {
            if (processed[p_idx]) continue;
            for (const auto& fc : faces) {
                if (!fc.alive) continue;
                double d = FVector::DotProduct(fc.normal, pts[p_idx]) - fc.offset;
                if (d > best_dist) {
                    best_dist = d;
                    best_pt = p_idx;
                }
            }
        }
        if (best_pt < 0) break;
        processed[best_pt] = true;

        // Collect all faces visible from pts[best_pt]
        std::vector<std::pair<int, int>> edges;
        std::unordered_set<uint64_t> edge_set;
        int visible_count = 0;
        for (auto& fc : faces) {
            if (!fc.alive) continue;
            double d = FVector::DotProduct(fc.normal, pts[best_pt]) - fc.offset;
            if (d > eps * 0.5) {
                fc.alive = false;
                ++visible_count;
                const std::pair<int, int> fe[3] = {{fc.v0, fc.v1}, {fc.v1, fc.v2}, {fc.v2, fc.v0}};
                for (const auto& e : fe) {
                    uint64_t rev = EdgeKey(e.second, e.first);
                    if (edge_set.count(rev)) {
                        edge_set.erase(rev);
                    } else {
                        edge_set.insert(EdgeKey(e.first, e.second));
                    }
                }
            }
        }
        if (visible_count == 0) continue;

        for (uint64_t k : edge_set) {
            int ea = static_cast<int>(k >> 32);
            int eb = static_cast<int>(k & 0xFFFFFFFFu);
            HullFace nf;
            if (MakeOutwardFace(pts, ea, eb, best_pt, interior, nf)) {
                faces.push_back(nf);
            }
        }
    }

    // 4. Compact hull vertices and compute mass properties
    std::unordered_map<int, int> remap;
    std::vector<HullFace> final_faces;
    for (const auto& fc : faces) {
        if (!fc.alive) continue;
        auto get_idx = [&](int old_idx) -> int {
            auto it = remap.find(old_idx);
            if (it != remap.end()) return it->second;
            int ni = static_cast<int>(hull.vertices.size());
            hull.vertices.push_back(pts[old_idx]);
            remap[old_idx] = ni;
            return ni;
        };
        HullFace nf = fc;
        nf.v0 = get_idx(fc.v0);
        nf.v1 = get_idx(fc.v1);
        nf.v2 = get_idx(fc.v2);
        final_faces.push_back(nf);
    }

    if (hull.vertices.empty()) {
        hull.vertices = pts;
    }
    ComputeHullMassProperties(hull.vertices, final_faces, hull.center, hull.volume, hull.inertia_diag);
    return hull;
}

FVioConvexHull MakeBoxHull(const FVector& half_extents) {
    return FVioConvexHull::MakeBoxHull(half_extents);
}

FVioConvexHull MakeTetraHull(double size) {
    return FVioConvexHull::MakeTetraHull(size);
}

FVioConvexHull MakeConvexHullFromPoints(const std::vector<FVector>& pts) {
    return FVioConvexHull::MakeConvexHullFromPoints(pts);
}

// ============================================================================
// FVioColliderShape
// ============================================================================

FVioColliderShape FVioColliderShape::MakeSphere(double r) {
    FVioColliderShape s;
    s.type = EVioColliderType::Sphere;
    s.radius = std::max(r, 1e-4);
    return s;
}

FVioColliderShape FVioColliderShape::MakeBox(const FVector& half_ext) {
    FVioColliderShape s;
    s.type = EVioColliderType::Box;
    s.half_extents = FVector(std::max(std::fabs(half_ext.X), 1e-4),
                             std::max(std::fabs(half_ext.Y), 1e-4),
                             std::max(std::fabs(half_ext.Z), 1e-4));
    return s;
}

FVioColliderShape FVioColliderShape::MakeCapsule(double r, double half_h) {
    FVioColliderShape s;
    s.type = EVioColliderType::Capsule;
    s.radius = std::max(r, 1e-4);
    s.half_height = std::max(half_h, s.radius);
    return s;
}

FVioColliderShape FVioColliderShape::MakeConvexHull(const FVioConvexHull& h) {
    FVioColliderShape s;
    s.type = EVioColliderType::ConvexHull;
    s.hull = h;
    return s;
}

FVector FVioColliderShape::SupportLocal(const FVector& dir) const {
    switch (type) {
        case EVioColliderType::Sphere: {
            FVector n = dir.GetSafeNormal(1e-12, FVector::ForwardVector);
            return n * radius;
        }
        case EVioColliderType::Box: {
            return FVector(dir.X >= 0.0 ? half_extents.X : -half_extents.X,
                           dir.Y >= 0.0 ? half_extents.Y : -half_extents.Y,
                           dir.Z >= 0.0 ? half_extents.Z : -half_extents.Z);
        }
        case EVioColliderType::Capsule: {
            FVector n = dir.GetSafeNormal(1e-12, FVector::UpVector);
            double half_seg = std::max(0.0, half_height - radius);
            double z_seg = (n.Z > 0.0) ? half_seg : ((n.Z < 0.0) ? -half_seg : 0.0);
            return FVector(0.0, 0.0, z_seg) + n * radius;
        }
        case EVioColliderType::ConvexHull: {
            return hull.SupportLocal(dir);
        }
    }
    return FVector::ZeroVector;
}

FVector FVioColliderShape::SupportWorld(const FVector& dir, const FVector& pos, const FQuat& rot) const {
    FVector local_dir = rot.UnrotateVector(dir);
    FVector local_pt = SupportLocal(local_dir);
    return pos + rot.RotateVector(local_pt);
}

FVector FVioColliderShape::ComputeLocalInertiaDiag(double mass) const {
    double m = std::max(mass, 1e-6);
    switch (type) {
        case EVioColliderType::Sphere: {
            double i = 0.4 * m * radius * radius;
            return FVector(i, i, i);
        }
        case EVioColliderType::Box: {
            double x2 = half_extents.X * half_extents.X;
            double y2 = half_extents.Y * half_extents.Y;
            double z2 = half_extents.Z * half_extents.Z;
            return FVector(m * (y2 + z2) / 3.0,
                           m * (x2 + z2) / 3.0,
                           m * (x2 + y2) / 3.0);
        }
        case EVioColliderType::Capsule: {
            double r = radius;
            double h_cyl = 2.0 * std::max(0.0, half_height - r);
            double vol_cyl = PI * r * r * h_cyl;
            double vol_sph = (4.0 / 3.0) * PI * r * r * r;
            double vol_tot = std::max(vol_cyl + vol_sph, 1e-9);
            double m_cyl = m * (vol_cyl / vol_tot);
            double m_sph = m * (vol_sph / vol_tot);
            double iz = 0.5 * m_cyl * r * r + 0.4 * m_sph * r * r;
            double ix = m_cyl * (0.25 * r * r + (h_cyl * h_cyl) / 12.0) +
                        m_sph * (0.4 * r * r + 0.25 * h_cyl * h_cyl + 0.375 * r * h_cyl);
            return FVector(std::max(ix, 1e-4), std::max(ix, 1e-4), std::max(iz, 1e-4));
        }
        case EVioColliderType::ConvexHull: {
            return FVector(std::max(m * hull.inertia_diag.X, 1e-4),
                           std::max(m * hull.inertia_diag.Y, 1e-4),
                           std::max(m * hull.inertia_diag.Z, 1e-4));
        }
    }
    return FVector(m, m, m);
}

double FVioColliderShape::BoundingRadius() const {
    switch (type) {
        case EVioColliderType::Sphere:
            return radius;
        case EVioColliderType::Box:
            return half_extents.Size();
        case EVioColliderType::Capsule:
            return std::max(radius, half_height);
        case EVioColliderType::ConvexHull: {
            double r2 = 0.0;
            for (const auto& v : hull.vertices) {
                r2 = std::max(r2, v.SizeSquared());
            }
            return std::sqrt(r2);
        }
    }
    return 1.0;
}

// ============================================================================
// 3D GJK (Distance + Intersection) & EPA (Penetration Depth / Normal / Points)
// ============================================================================

namespace {

struct SupportPt {
    FVector p = FVector::ZeroVector; // a - b
    FVector a = FVector::ZeroVector; // point on shape A in world space
    FVector b = FVector::ZeroVector; // point on shape B in world space
};

static FVector SupportTransform(const FVioColliderShape& s, const FTransform& xf, const FVector& dir) {
    FVector local_dir = xf.Rotation.UnrotateVector(dir) * xf.Scale3D;
    FVector local_pt = s.SupportLocal(local_dir) * xf.Scale3D;
    return xf.Translation + xf.Rotation.RotateVector(local_pt);
}

static SupportPt MinkowskiSupport(const FVioColliderShape& a, const FTransform& xf_a,
                                  const FVioColliderShape& b, const FTransform& xf_b,
                                  const FVector& dir) {
    SupportPt sp;
    sp.a = SupportTransform(a, xf_a, dir);
    sp.b = SupportTransform(b, xf_b, -dir);
    sp.p = sp.a - sp.b;
    return sp;
}

struct GjkSimplex {
    std::array<SupportPt, 4> pts;
    std::array<double, 4> weights{};
    int count = 0;

    void Clear() { count = 0; }
    void Push(const SupportPt& sp) {
        if (count < 4) {
            pts[count] = sp;
            weights[count] = 0.0;
            ++count;
        }
    }
};

// Exact closest point to origin on a 2-simplex (segment AB)
static FVector ClosestPointSegment(GjkSimplex& s) {
    const SupportPt A = s.pts[0];
    const SupportPt B = s.pts[1];
    const FVector ab = B.p - A.p;
    const double len2 = ab.SizeSquared();
    if (len2 <= 1e-18) {
        s.count = 1;
        s.weights[0] = 1.0;
        return A.p;
    }
    double t = -FVector::DotProduct(A.p, ab) / len2;
    if (t <= 0.0) {
        s.count = 1;
        s.weights[0] = 1.0;
        return A.p;
    }
    if (t >= 1.0) {
        s.pts[0] = B;
        s.count = 1;
        s.weights[0] = 1.0;
        return B.p;
    }
    s.weights[0] = 1.0 - t;
    s.weights[1] = t;
    return A.p * (1.0 - t) + B.p * t;
}

// Exact Voronoi region closest point to origin on triangle ABC (Ericson RTCD)
static FVector ClosestPointTriangle(GjkSimplex& s) {
    const SupportPt A = s.pts[0];
    const SupportPt B = s.pts[1];
    const SupportPt C = s.pts[2];

    const FVector ab = B.p - A.p;
    const FVector ac = C.p - A.p;
    const FVector ao = -A.p;

    const double d1 = FVector::DotProduct(ab, ao);
    const double d2 = FVector::DotProduct(ac, ao);
    if (d1 <= 0.0 && d2 <= 0.0) {
        s.pts[0] = A;
        s.count = 1;
        s.weights[0] = 1.0;
        return A.p;
    }

    const FVector bo = -B.p;
    const double d3 = FVector::DotProduct(ab, bo);
    const double d4 = FVector::DotProduct(ac, bo);
    if (d3 >= 0.0 && d4 <= d3) {
        s.pts[0] = B;
        s.count = 1;
        s.weights[0] = 1.0;
        return B.p;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3);
        s.pts[0] = A; s.pts[1] = B;
        s.count = 2;
        s.weights[0] = 1.0 - v;
        s.weights[1] = v;
        return A.p + ab * v;
    }

    const FVector co = -C.p;
    const double d5 = FVector::DotProduct(ab, co);
    const double d6 = FVector::DotProduct(ac, co);
    if (d6 >= 0.0 && d5 <= d6) {
        s.pts[0] = C;
        s.count = 1;
        s.weights[0] = 1.0;
        return C.p;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6);
        s.pts[0] = A; s.pts[1] = C;
        s.count = 2;
        s.weights[0] = 1.0 - w;
        s.weights[1] = w;
        return A.p + ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s.pts[0] = B; s.pts[1] = C;
        s.count = 2;
        s.weights[0] = 1.0 - w;
        s.weights[1] = w;
        return B.p + (C.p - B.p) * w;
    }

    const double denom = va + vb + vc;
    if (std::fabs(denom) <= 1e-18) {
        // Degenerate triangle; fall back to closest of 3 edges
        GjkSimplex best_s;
        double best_d2 = std::numeric_limits<double>::infinity();
        const std::pair<SupportPt, SupportPt> edges[3] = {{A, B}, {B, C}, {C, A}};
        FVector best_p = A.p;
        for (const auto& e : edges) {
            GjkSimplex tmp;
            tmp.Push(e.first);
            tmp.Push(e.second);
            FVector cp = ClosestPointSegment(tmp);
            double d2_val = cp.SizeSquared();
            if (d2_val < best_d2) {
                best_d2 = d2_val;
                best_p = cp;
                best_s = tmp;
            }
        }
        s = best_s;
        return best_p;
    }

    const double inv_denom = 1.0 / denom;
    const double v = vb * inv_denom;
    const double w = vc * inv_denom;
    const double u = 1.0 - v - w;
    s.weights[0] = u;
    s.weights[1] = v;
    s.weights[2] = w;
    return A.p * u + B.p * v + C.p * w;
}

static bool OriginOutsidePlane(const FVector& a, const FVector& b, const FVector& c, const FVector& d) {
    FVector n = FVector::CrossProduct(b - a, c - a);
    double sign_o = FVector::DotProduct(-a, n);
    double sign_d = FVector::DotProduct(d - a, n);
    return (sign_o * sign_d) < -1e-15;
}

// Returns true if origin is inside tetrahedron; otherwise reduces simplex to closest sub-feature
static bool ClosestPointTetrahedron(GjkSimplex& s, FVector& out_closest) {
    const SupportPt A = s.pts[0];
    const SupportPt B = s.pts[1];
    const SupportPt C = s.pts[2];
    const SupportPt D = s.pts[3];

    const bool out_abc = OriginOutsidePlane(A.p, B.p, C.p, D.p);
    const bool out_acd = OriginOutsidePlane(A.p, C.p, D.p, B.p);
    const bool out_adb = OriginOutsidePlane(A.p, D.p, B.p, C.p);
    const bool out_bdc = OriginOutsidePlane(B.p, D.p, C.p, A.p);

    if (!out_abc && !out_acd && !out_adb && !out_bdc) {
        out_closest = FVector::ZeroVector;
        return true; // Origin enclosed!
    }

    double best_d2 = std::numeric_limits<double>::infinity();
    GjkSimplex best_s;
    FVector best_p = FVector::ZeroVector;

    auto test_face = [&](bool outside, const SupportPt& p0, const SupportPt& p1, const SupportPt& p2) {
        if (!outside) return;
        GjkSimplex tmp;
        tmp.Push(p0);
        tmp.Push(p1);
        tmp.Push(p2);
        FVector cp = ClosestPointTriangle(tmp);
        double d2 = cp.SizeSquared();
        if (d2 < best_d2) {
            best_d2 = d2;
            best_p = cp;
            best_s = tmp;
        }
    };

    test_face(out_abc, A, B, C);
    test_face(out_acd, A, C, D);
    test_face(out_adb, A, D, B);
    test_face(out_bdc, B, D, C);

    s = best_s;
    out_closest = best_p;
    return false;
}

static bool EvaluateSimplex(GjkSimplex& s, FVector& out_closest) {
    if (s.count == 1) {
        s.weights[0] = 1.0;
        out_closest = s.pts[0].p;
        return out_closest.SizeSquared() <= 1e-18;
    }
    if (s.count == 2) {
        out_closest = ClosestPointSegment(s);
        return out_closest.SizeSquared() <= 1e-18;
    }
    if (s.count == 3) {
        out_closest = ClosestPointTriangle(s);
        return out_closest.SizeSquared() <= 1e-18;
    }
    return ClosestPointTetrahedron(s, out_closest);
}

// Compute barycentric coordinates of point p projected onto triangle (a, b, c)
static void BarycentricOnTriangle(const FVector& p, const FVector& a, const FVector& b, const FVector& c,
                                  double& u, double& v, double& w) {
    FVector v0 = b - a;
    FVector v1 = c - a;
    FVector v2 = p - a;
    double d00 = FVector::DotProduct(v0, v0);
    double d01 = FVector::DotProduct(v0, v1);
    double d11 = FVector::DotProduct(v1, v1);
    double d20 = FVector::DotProduct(v2, v0);
    double d21 = FVector::DotProduct(v2, v1);
    double denom = d00 * d11 - d01 * d01;
    if (std::fabs(denom) <= 1e-18) {
        u = 1.0 / 3.0; v = 1.0 / 3.0; w = 1.0 / 3.0;
        return;
    }
    v = (d11 * d20 - d01 * d21) / denom;
    w = (d00 * d21 - d01 * d20) / denom;
    u = 1.0 - v - w;

    // Clamp to triangle if numerical drift pushes slightly outside
    if (u < 0.0 || v < 0.0 || w < 0.0) {
        u = std::max(0.0, u);
        v = std::max(0.0, v);
        w = std::max(0.0, w);
        double sum = u + v + w;
        if (sum > 1e-12) {
            u /= sum; v /= sum; w /= sum;
        } else {
            u = 1.0 / 3.0; v = 1.0 / 3.0; w = 1.0 / 3.0;
        }
    }
}

struct EpaFace {
    int i0 = 0;
    int i1 = 0;
    int i2 = 0;
    FVector normal = FVector::ZeroVector;
    double dist = 0.0;
    bool alive = true;
};

static bool MakeEpaFace(const std::vector<SupportPt>& verts,
                        int a, int b, int c,
                        const FVector& interior,
                        EpaFace& out) {
    FVector ab = verts[b].p - verts[a].p;
    FVector ac = verts[c].p - verts[a].p;
    FVector n = FVector::CrossProduct(ab, ac);
    double len = n.Size();
    if (len <= 1e-12) return false;
    n /= len;
    if (FVector::DotProduct(n, interior - verts[a].p) > 0.0) {
        std::swap(b, c);
        n = -n;
    }
    double dist = FVector::DotProduct(n, verts[a].p);
    // If origin is very slightly outside due to degeneracy, check flip if interior agrees
    out.i0 = a;
    out.i1 = b;
    out.i2 = c;
    out.normal = n;
    out.dist = dist;
    out.alive = true;
    return true;
}

static bool ExpandSimplexToTetrahedron(GjkSimplex& simplex,
                                       const FVioColliderShape& a, const FTransform& xf_a,
                                       const FVioColliderShape& b, const FTransform& xf_b) {
    static const FVector kSearchDirs[6] = {
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}
    };

    if (simplex.count == 1) {
        for (const auto& d : kSearchDirs) {
            SupportPt sp = MinkowskiSupport(a, xf_a, b, xf_b, d);
            if ((sp.p - simplex.pts[0].p).SizeSquared() > 1e-10) {
                simplex.Push(sp);
                break;
            }
        }
    }

    if (simplex.count == 2) {
        FVector ab = simplex.pts[1].p - simplex.pts[0].p;
        FVector ref = (std::fabs(ab.X) < std::fabs(ab.Y)) ? FVector::ForwardVector : FVector::RightVector;
        FVector perp1 = FVector::CrossProduct(ab, ref).GetSafeNormal(1e-12, FVector::UpVector);
        FVector perp2 = FVector::CrossProduct(ab, perp1).GetSafeNormal(1e-12, FVector::RightVector);
        const FVector cands[4] = {perp1, -perp1, perp2, -perp2};
        for (const auto& d : cands) {
            SupportPt sp = MinkowskiSupport(a, xf_a, b, xf_b, d);
            if (FVector::CrossProduct(ab, sp.p - simplex.pts[0].p).SizeSquared() > 1e-10) {
                simplex.Push(sp);
                break;
            }
        }
    }

    if (simplex.count == 3) {
        FVector n = FVector::CrossProduct(simplex.pts[1].p - simplex.pts[0].p,
                                          simplex.pts[2].p - simplex.pts[0].p);
        double nlen = n.Size();
        if (nlen > 1e-12) {
            n /= nlen;
            SupportPt sp_pos = MinkowskiSupport(a, xf_a, b, xf_b, n);
            SupportPt sp_neg = MinkowskiSupport(a, xf_a, b, xf_b, -n);
            double d_pos = std::fabs(FVector::DotProduct(sp_pos.p - simplex.pts[0].p, n));
            double d_neg = std::fabs(FVector::DotProduct(sp_neg.p - simplex.pts[0].p, n));
            if (d_pos >= d_neg && d_pos > 1e-8) {
                simplex.Push(sp_pos);
            } else if (d_neg > 1e-8) {
                simplex.Push(sp_neg);
            }
        }
    }

    if (simplex.count < 4) return false;
    // Verify non-zero signed volume
    double vol6 = std::fabs(FVector::DotProduct(
        simplex.pts[1].p - simplex.pts[0].p,
        FVector::CrossProduct(simplex.pts[2].p - simplex.pts[0].p,
                              simplex.pts[3].p - simplex.pts[0].p)));
    return vol6 > 1e-12;
}

static bool RunEpa(const GjkSimplex& initial_simplex,
                   const FVioColliderShape& a, const FTransform& xf_a,
                   const FVioColliderShape& b, const FTransform& xf_b,
                   FVioContactManifold& out) {
    GjkSimplex tet = initial_simplex;
    if (!ExpandSimplexToTetrahedron(tet, a, xf_a, b, xf_b)) {
        // Degenerate zero-volume overlap (touching at boundary)
        FVector dir = (xf_b.Translation - xf_a.Translation).GetSafeNormal(1e-8, FVector::UpVector);
        out.hit = true;
        out.normal = dir;
        out.penetration = 0.0;
        out.point_a = SupportTransform(a, xf_a, dir);
        out.point_b = SupportTransform(b, xf_b, -dir);
        out.distance = 0.0;
        return true;
    }

    std::vector<SupportPt> verts = {tet.pts[0], tet.pts[1], tet.pts[2], tet.pts[3]};
    verts.reserve(96);

    // Interior point strictly inside the tetrahedron (centroid of the 4 vertices)
    FVector interior = (verts[0].p + verts[1].p + verts[2].p + verts[3].p) * 0.25;

    std::vector<EpaFace> faces;
    faces.reserve(192);
    EpaFace ef;
    if (MakeEpaFace(verts, 0, 1, 2, interior, ef)) faces.push_back(ef);
    if (MakeEpaFace(verts, 0, 1, 3, interior, ef)) faces.push_back(ef);
    if (MakeEpaFace(verts, 1, 2, 3, interior, ef)) faces.push_back(ef);
    if (MakeEpaFace(verts, 2, 0, 3, interior, ef)) faces.push_back(ef);

    if (faces.size() < 4) {
        FVector dir = (xf_b.Translation - xf_a.Translation).GetSafeNormal(1e-8, FVector::UpVector);
        out.hit = true;
        out.normal = dir;
        out.penetration = 0.0;
        out.point_a = SupportTransform(a, xf_a, dir);
        out.point_b = SupportTransform(b, xf_b, -dir);
        out.distance = 0.0;
        return true;
    }

    int best_face_idx = 0;
    constexpr int kMaxEpaIters = 64;
    constexpr double kEpaTol = 1e-5;

    for (int iter = 0; iter < kMaxEpaIters; ++iter) {
        best_face_idx = -1;
        double min_dist = std::numeric_limits<double>::infinity();
        for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
            if (!faces[i].alive) continue;
            if (faces[i].dist < min_dist) {
                min_dist = faces[i].dist;
                best_face_idx = i;
            }
        }
        if (best_face_idx < 0) break;

        const EpaFace closest = faces[best_face_idx];
        SupportPt w = MinkowskiSupport(a, xf_a, b, xf_b, closest.normal);
        double w_dist = FVector::DotProduct(w.p, closest.normal);

        if (w_dist - closest.dist <= kEpaTol) {
            break; // Converged to exact Minkowski boundary
        }

        // Duplicate support check
        bool duplicate = false;
        for (const auto& vp : verts) {
            if ((vp.p - w.p).SizeSquared() <= 1e-12) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) break;

        int new_idx = static_cast<int>(verts.size());
        verts.push_back(w);

        // Remove all faces visible from w and build horizon edge loop
        std::unordered_set<uint64_t> horizon;
        for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
            auto& fc = faces[i];
            if (!fc.alive) continue;
            double side = FVector::DotProduct(fc.normal, w.p - verts[fc.i0].p);
            if (side > 1e-9 || i == best_face_idx) {
                fc.alive = false;
                const std::pair<int, int> fe[3] = {{fc.i0, fc.i1}, {fc.i1, fc.i2}, {fc.i2, fc.i0}};
                for (const auto& e : fe) {
                    uint64_t rev = EdgeKey(e.second, e.first);
                    if (horizon.count(rev)) {
                        horizon.erase(rev);
                    } else {
                        horizon.insert(EdgeKey(e.first, e.second));
                    }
                }
            }
        }

        if (horizon.empty()) break;

        size_t added = 0;
        for (uint64_t k : horizon) {
            int ea = static_cast<int>(k >> 32);
            int eb = static_cast<int>(k & 0xFFFFFFFFu);
            EpaFace nf;
            if (MakeEpaFace(verts, ea, eb, new_idx, interior, nf)) {
                faces.push_back(nf);
                ++added;
            }
        }
        if (added == 0) break;
    }

    // Re-pick closest alive face for final extraction
    best_face_idx = -1;
    double min_dist = std::numeric_limits<double>::infinity();
    for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
        if (!faces[i].alive) continue;
        if (faces[i].dist < min_dist) {
            min_dist = faces[i].dist;
            best_face_idx = i;
        }
    }

    if (best_face_idx < 0) {
        FVector dir = (xf_b.Translation - xf_a.Translation).GetSafeNormal(1e-8, FVector::UpVector);
        out.hit = true;
        out.normal = dir;
        out.penetration = 0.0;
        out.point_a = SupportTransform(a, xf_a, dir);
        out.point_b = SupportTransform(b, xf_b, -dir);
        out.distance = 0.0;
        return true;
    }

    const EpaFace& best = faces[best_face_idx];
    const SupportPt& s0 = verts[best.i0];
    const SupportPt& s1 = verts[best.i1];
    const SupportPt& s2 = verts[best.i2];

    FVector proj = best.normal * best.dist;
    double u = 0.0, v = 0.0, w = 0.0;
    BarycentricOnTriangle(proj, s0.p, s1.p, s2.p, u, v, w);

    out.hit = true;
    out.normal = best.normal;
    out.penetration = std::max(0.0, best.dist);
    out.point_a = s0.a * u + s1.a * v + s2.a * w;
    out.point_b = s0.b * u + s1.b * v + s2.b * w;
    out.distance = 0.0;
    return true;
}

} // namespace

bool VioGjkEpaTest(const FVioColliderShape& a, const FTransform& xf_a,
                   const FVioColliderShape& b, const FTransform& xf_b,
                   FVioContactManifold& out) {
    out = FVioContactManifold{};

    FVector dir = xf_b.Translation - xf_a.Translation;
    if (dir.SizeSquared() <= 1e-12) {
        dir = FVector::ForwardVector;
    }

    GjkSimplex simplex;
    SupportPt first = MinkowskiSupport(a, xf_a, b, xf_b, dir);
    simplex.Push(first);

    FVector closest = first.p;
    simplex.weights[0] = 1.0;

    if (closest.SizeSquared() <= 1e-18) {
        return RunEpa(simplex, a, xf_a, b, xf_b, out);
    }

    constexpr int kMaxGjkIters = 64;
    for (int iter = 0; iter < kMaxGjkIters; ++iter) {
        FVector search_dir = -closest;
        double closest_len2 = search_dir.SizeSquared();
        if (closest_len2 <= 1e-18) {
            return RunEpa(simplex, a, xf_a, b, xf_b, out);
        }

        SupportPt w = MinkowskiSupport(a, xf_a, b, xf_b, search_dir);

        // Termination check: did new support advance strictly closer to origin along search_dir?
        // progress = dot(w.p, -closest) - dot(closest, -closest) = dot(closest - w.p, closest)
        double progress = FVector::DotProduct(w.p - closest, search_dir);
        if (progress <= 1e-8 * std::max(1.0, closest_len2)) {
            break; // Separated!
        }

        // Duplicate simplex vertex check
        bool duplicate = false;
        for (int i = 0; i < simplex.count; ++i) {
            if ((simplex.pts[i].p - w.p).SizeSquared() <= 1e-12) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) break;

        simplex.Push(w);
        if (EvaluateSimplex(simplex, closest)) {
            return RunEpa(simplex, a, xf_a, b, xf_b, out);
        }
    }

    // Separated: reconstruct exact closest points on A and B
    FVector pa = FVector::ZeroVector;
    FVector pb = FVector::ZeroVector;
    for (int i = 0; i < simplex.count; ++i) {
        pa += simplex.pts[i].a * simplex.weights[i];
        pb += simplex.pts[i].b * simplex.weights[i];
    }

    FVector diff = pb - pa;
    double dist = diff.Size();
    out.hit = false;
    out.distance = dist;
    out.penetration = 0.0;
    out.point_a = pa;
    out.point_b = pb;
    out.normal = (dist > 1e-12) ? (diff / dist) : (xf_b.Translation - xf_a.Translation).GetSafeNormal(1e-8, FVector::UpVector);
    return false;
}

// ============================================================================
// Swept CCD: Conservative Advancement TOI
// ============================================================================

bool VioSweepCastToi(const FVioColliderShape& a, const FTransform& start_a, const FVector& delta_a,
                     const FVioColliderShape& b, const FTransform& xf_b,
                     double& out_toi, FVector& out_point, FVector& out_normal) {
    out_toi = 1.0;
    out_point = FVector::ZeroVector;
    out_normal = FVector::UpVector;

    FVioContactManifold m;
    if (VioGjkEpaTest(a, start_a, b, xf_b, m)) {
        out_toi = 0.0;
        out_point = 0.5 * (m.point_a + m.point_b);
        out_normal = (-m.normal).GetSafeNormal(1e-8, FVector::UpVector);
        return true;
    }

    const double move_len = delta_a.Size();
    if (move_len <= 1e-12) {
        return false;
    }

    double t = 0.0;
    constexpr int kMaxCaIters = 64;
    const double contact_tol = 1e-4;

    for (int iter = 0; iter < kMaxCaIters; ++iter) {
        // m.normal points A -> B, so closing speed along separating axis is dot(delta_a, m.normal)
        double v_close = FVector::DotProduct(delta_a, m.normal);
        if (v_close <= 1e-12) {
            return false; // Moving away from or parallel to separating plane: cannot hit
        }

        double dt = m.distance / v_close;
        t += dt;
        if (t > 1.0) {
            return false;
        }

        FTransform cur_a = start_a;
        cur_a.Translation = start_a.Translation + delta_a * t;

        bool hit = VioGjkEpaTest(a, cur_a, b, xf_b, m);
        if (hit || m.distance <= contact_tol) {
            out_toi = FMath::Clamp(t, 0.0, 1.0);
            out_point = 0.5 * (m.point_a + m.point_b);
            out_normal = (-m.normal).GetSafeNormal(1e-8, (-delta_a / move_len));
            return true;
        }
    }

    if (m.distance <= 1e-2 && t <= 1.0) {
        out_toi = FMath::Clamp(t, 0.0, 1.0);
        out_point = 0.5 * (m.point_a + m.point_b);
        out_normal = (-m.normal).GetSafeNormal(1e-8, (-delta_a / move_len));
        return true;
    }
    return false;
}

} // namespace ooovio
