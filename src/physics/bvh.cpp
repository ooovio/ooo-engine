#include "ooovio/bvh.h"
#include "ooovio/ddc.h"
#include "ooovio/job_system.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace ooovio {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr int kMaxDepth = 48;
constexpr uint32_t kLeafSize = 4;
constexpr int kSahBins = 8;

inline void ExpandAabb(float bmin[3], float bmax[3], const float p[3]) {
    if (p[0] < bmin[0]) bmin[0] = p[0];
    if (p[1] < bmin[1]) bmin[1] = p[1];
    if (p[2] < bmin[2]) bmin[2] = p[2];
    if (p[0] > bmax[0]) bmax[0] = p[0];
    if (p[1] > bmax[1]) bmax[1] = p[1];
    if (p[2] > bmax[2]) bmax[2] = p[2];
}

inline float HalfArea(const float bmin[3], const float bmax[3]) {
    float ex = bmax[0] - bmin[0];
    float ey = bmax[1] - bmin[1];
    float ez = bmax[2] - bmin[2];
    if (ex < 0.f || ey < 0.f || ez < 0.f) return 0.f;
    return ex * ey + ey * ez + ez * ex;
}

inline bool IntersectRayAabb(const double orig[3], const double dir[3], const double inv_dir[3], double max_t,
                             const float bmin[3], const float bmax[3], double& out_tmin) {
    constexpr double kAabbPad = 1e-3; // 10 microns absorbs float32 AABB quantization at 50km+ coordinates
    double tmin = 0.0;
    double tmax = max_t;
    for (int a = 0; a < 3; ++a) {
        double lo = static_cast<double>(bmin[a]) - kAabbPad;
        double hi = static_cast<double>(bmax[a]) + kAabbPad;
        if (std::fabs(dir[a]) < 1e-12) {
            if (orig[a] < lo || orig[a] > hi) return false;
            continue;
        }
        double t0 = (lo - orig[a]) * inv_dir[a];
        double t1 = (hi - orig[a]) * inv_dir[a];
        if (t0 > t1) std::swap(t0, t1);
        tmin = t0 > tmin ? t0 : tmin;
        tmax = t1 < tmax ? t1 : tmax;
        if (tmax < tmin) return false;
    }
    out_tmin = tmin;
    return true;
}

// Double-sided Möller-Trumbore ray-triangle intersection (watertight edge tolerance)
inline bool IntersectRayTriangle(const FVector& orig, const FVector& dir, double max_t,
                                 const BVHTriangle& tri, double& out_t, FVector& out_n) {
    const FVector v0(tri.v0[0], tri.v0[1], tri.v0[2]);
    const FVector v1(tri.v1[0], tri.v1[1], tri.v1[2]);
    const FVector v2(tri.v2[0], tri.v2[1], tri.v2[2]);
    const FVector e1 = v1 - v0;
    const FVector e2 = v2 - v0;
    const FVector h = FVector::CrossProduct(dir, e2);
    const double det = FVector::DotProduct(e1, h);
    if (std::fabs(det) < 1e-12) return false;
    const double inv_det = 1.0 / det;
    const FVector s = orig - v0;
    const double u = FVector::DotProduct(s, h) * inv_det;
    if (u < -1e-5 || u > 1.0 + 1e-5) return false;
    const FVector q = FVector::CrossProduct(s, e1);
    const double v = FVector::DotProduct(dir, q) * inv_det;
    if (v < -1e-5 || u + v > 1.0 + 1e-5) return false;
    const double t = FVector::DotProduct(e2, q) * inv_det;
    if (t < 0.0 || t > max_t) return false;
    out_t = t;
    FVector n = FVector::CrossProduct(e1, e2).GetSafeNormal(1e-14, FVector::UpVector);
    // Orient normal against incoming ray so ImpactNormal faces the tracer
    if (FVector::DotProduct(n, dir) > 0.0) n = -n;
    out_n = n;
    return true;
}

// Closest point on triangle ABC to point P (Real-Time Collision Detection, Ericson)
static FVector ClosestPointOnTriangle(const FVector& p, const FVector& a, const FVector& b, const FVector& c) {
    const FVector ab = b - a;
    const FVector ac = c - a;
    const FVector ap = p - a;
    const double d1 = FVector::DotProduct(ab, ap);
    const double d2 = FVector::DotProduct(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;

    const FVector bp = p - b;
    const double d3 = FVector::DotProduct(ab, bp);
    const double d4 = FVector::DotProduct(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        return a + ab * v;
    }

    const FVector cp = p - c;
    const double d5 = FVector::DotProduct(ab, cp);
    const double d6 = FVector::DotProduct(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        return a + ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom;
    const double w = vc * denom;
    return a + ab * v + ac * w;
}

// Closest squared distance between segment P0-P1 and segment Q0-Q1
static double SegmentSegmentDistSq(const FVector& p0, const FVector& p1, const FVector& q0, const FVector& q1) {
    const FVector d1 = p1 - p0;
    const FVector d2 = q1 - q0;
    const FVector r = p0 - q0;
    const double a = FVector::DotProduct(d1, d1);
    const double e = FVector::DotProduct(d2, d2);
    const double f = FVector::DotProduct(d2, r);
    double s = 0.0, t = 0.0;
    if (a <= 1e-12 && e <= 1e-12) return r.SizeSquared();
    if (a <= 1e-12) {
        t = FMath::Clamp(f / e, 0.0, 1.0);
    } else {
        const double c = FVector::DotProduct(d1, r);
        if (e <= 1e-12) {
            s = FMath::Clamp(-c / a, 0.0, 1.0);
        } else {
            const double b = FVector::DotProduct(d1, d2);
            const double denom = a * e - b * b;
            s = (denom > 1e-12) ? FMath::Clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = FMath::Clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = FMath::Clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return ((p0 + d1 * s) - (q0 + d2 * t)).SizeSquared();
}

static bool SegmentIntersectsTriangle(const FVector& p0, const FVector& p1, const BVHTriangle& tri) {
    FVector d = p1 - p0;
    double len = d.Size();
    if (len < 1e-12) return false;
    double t = 0.0;
    FVector n;
    return IntersectRayTriangle(p0, d / len, len, tri, t, n);
}

static double SegmentTriangleDistSq(const FVector& p0, const FVector& p1, const BVHTriangle& tri) {
    if (SegmentIntersectsTriangle(p0, p1, tri)) return 0.0;
    const FVector a(tri.v0[0], tri.v0[1], tri.v0[2]);
    const FVector b(tri.v1[0], tri.v1[1], tri.v1[2]);
    const FVector c(tri.v2[0], tri.v2[1], tri.v2[2]);

    double best = (p0 - ClosestPointOnTriangle(p0, a, b, c)).SizeSquared();
    best = std::min(best, (p1 - ClosestPointOnTriangle(p1, a, b, c)).SizeSquared());
    best = std::min(best, SegmentSegmentDistSq(p0, p1, a, b));
    best = std::min(best, SegmentSegmentDistSq(p0, p1, b, c));
    best = std::min(best, SegmentSegmentDistSq(p0, p1, c, a));
    return best;
}

static bool AabbIntersectsAabb(const float amin[3], const float amax[3],
                               const FVector& bmin, const FVector& bmax) {
    return amin[0] <= bmax.X && amax[0] >= bmin.X &&
           amin[1] <= bmax.Y && amax[1] >= bmin.Y &&
           amin[2] <= bmax.Z && amax[2] >= bmin.Z;
}

// SAT Box-Triangle intersection
static bool BoxTriangleOverlap(const FVector& center, const FVector& h, const BVHTriangle& tri) {
    const FVector v0 = FVector(tri.v0[0], tri.v0[1], tri.v0[2]) - center;
    const FVector v1 = FVector(tri.v1[0], tri.v1[1], tri.v1[2]) - center;
    const FVector v2 = FVector(tri.v2[0], tri.v2[1], tri.v2[2]) - center;

    // 1. Box face axes
    if (FMath::Min3(v0.X, v1.X, v2.X) > h.X || FMath::Max3(v0.X, v1.X, v2.X) < -h.X) return false;
    if (FMath::Min3(v0.Y, v1.Y, v2.Y) > h.Y || FMath::Max3(v0.Y, v1.Y, v2.Y) < -h.Y) return false;
    if (FMath::Min3(v0.Z, v1.Z, v2.Z) > h.Z || FMath::Max3(v0.Z, v1.Z, v2.Z) < -h.Z) return false;

    const FVector e[3] = {v1 - v0, v2 - v1, v0 - v2};
    // 2. Triangle normal axis
    const FVector n = FVector::CrossProduct(e[0], v2 - v0);
    const double r = h.X * std::fabs(n.X) + h.Y * std::fabs(n.Y) + h.Z * std::fabs(n.Z);
    const double s = FVector::DotProduct(n, v0);
    if (std::fabs(s) > r) return false;

    // 3. 9 edge cross-product axes
    const FVector axes[3] = {FVector(1, 0, 0), FVector(0, 1, 0), FVector(0, 0, 1)};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            FVector ax = FVector::CrossProduct(axes[i], e[j]);
            double p0 = FVector::DotProduct(v0, ax);
            double p1 = FVector::DotProduct(v1, ax);
            double p2 = FVector::DotProduct(v2, ax);
            double rad = h.X * std::fabs(ax.X) + h.Y * std::fabs(ax.Y) + h.Z * std::fabs(ax.Z);
            if (FMath::Min3(p0, p1, p2) > rad || FMath::Max3(p0, p1, p2) < -rad) return false;
        }
    }
    return true;
}

} // namespace

void BVHMesh::Build(std::vector<BVHTriangle>&& triangles) {
    tris_ = std::move(triangles);
    tri_indices_.clear();
    nodes_.clear();
    if (tris_.empty()) return;

    constexpr uint32_t kDdcBvhMagic = 0x42564831u; // "BVH1"
    std::string bvh_ddc_key;
    const bool use_ddc = (tris_.size() >= 4096u) && DerivedDataCache::Get().IsEnabled();
    if (use_ddc) {
        bvh_ddc_key = DerivedDataCache::ComputeKey(
            "bvh_ddc_v1", tris_.data(), tris_.size() * sizeof(BVHTriangle),
            static_cast<uint64_t>(tris_.size()), sizeof(BVHNode));
        std::vector<uint8_t> blob;
        if (DerivedDataCache::Get().Get(bvh_ddc_key, blob) && blob.size() >= 12u) {
            uint32_t hdr[3]{};
            std::memcpy(hdr, blob.data(), sizeof(hdr));
            const uint32_t tc = hdr[1], nc = hdr[2];
            const size_t expected = 12u + static_cast<size_t>(tc) * sizeof(uint32_t) + static_cast<size_t>(nc) * sizeof(BVHNode);
            if (hdr[0] == kDdcBvhMagic && tc == static_cast<uint32_t>(tris_.size()) && nc > 0u && blob.size() == expected) {
                tri_indices_.resize(tc);
                nodes_.resize(nc);
                size_t off = 12u;
                std::memcpy(tri_indices_.data(), blob.data() + off, static_cast<size_t>(tc) * sizeof(uint32_t));
                off += static_cast<size_t>(tc) * sizeof(uint32_t);
                std::memcpy(nodes_.data(), blob.data() + off, static_cast<size_t>(nc) * sizeof(BVHNode));
                return;
            }
        }
    }

    tri_indices_.resize(tris_.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(tris_.size()); ++i) tri_indices_[i] = i;

    nodes_.reserve(tris_.size() * 2);
    BVHNode root{};
    root.left_or_first = 0;
    root.count = static_cast<uint32_t>(tris_.size());
    nodes_.push_back(root);
    UpdateBounds(0);

    auto saveBvhToDdc = [&]() {
        if (!use_ddc || bvh_ddc_key.empty() || nodes_.empty()) return;
        const uint32_t tc = static_cast<uint32_t>(tri_indices_.size());
        const uint32_t nc = static_cast<uint32_t>(nodes_.size());
        const size_t total = 12u + static_cast<size_t>(tc) * sizeof(uint32_t) + static_cast<size_t>(nc) * sizeof(BVHNode);
        std::vector<uint8_t> blob(total);
        uint32_t hdr[3] = {kDdcBvhMagic, tc, nc};
        std::memcpy(blob.data(), hdr, sizeof(hdr));
        size_t off = 12u;
        std::memcpy(blob.data() + off, tri_indices_.data(), static_cast<size_t>(tc) * sizeof(uint32_t));
        off += static_cast<size_t>(tc) * sizeof(uint32_t);
        std::memcpy(blob.data() + off, nodes_.data(), static_cast<size_t>(nc) * sizeof(BVHNode));
        DerivedDataCache::Get().Put(bvh_ddc_key, blob.data(), blob.size());
    };

    if (tris_.size() < 16384u) {
        Subdivide(0, 0);
        saveBvhToDdc();
        return;
    }

    // Parallel BVH build via VioJobs: split top 3 levels sequentially into <=8 disjoint subtrees,
    // build each subtree concurrently into thread-local node arrays, then stitch deterministically!
    auto splitOnce = [&](uint32_t node_idx, std::vector<BVHNode>& arr) -> bool {
        const uint32_t first = arr[node_idx].left_or_first;
        const uint32_t count = arr[node_idx].count;
        if (count <= kLeafSize) return false;
        float cmin[3] = {kInf, kInf, kInf}, cmax[3] = {-kInf, -kInf, -kInf};
        for (uint32_t i = 0; i < count; ++i) {
            const BVHTriangle& t = tris_[tri_indices_[first + i]];
            float c[3] = {(t.v0[0]+t.v1[0]+t.v2[0])*(1.f/3.f), (t.v0[1]+t.v1[1]+t.v2[1])*(1.f/3.f), (t.v0[2]+t.v1[2]+t.v2[2])*(1.f/3.f)};
            ExpandAabb(cmin, cmax, c);
        }
        int best_axis = -1;
        float best_pos = 0.f;
        float best_cost = HalfArea(arr[node_idx].bmin, arr[node_idx].bmax) * static_cast<float>(count);
        struct Bin { float bmin[3] = {kInf, kInf, kInf}; float bmax[3] = {-kInf, -kInf, -kInf}; uint32_t count = 0; };
        for (int axis = 0; axis < 3; ++axis) {
            float span = cmax[axis] - cmin[axis];
            if (span < 1e-6f) continue;
            Bin bins[kSahBins];
            float scale = static_cast<float>(kSahBins) / span;
            for (uint32_t i = 0; i < count; ++i) {
                const BVHTriangle& t = tris_[tri_indices_[first + i]];
                float c = (t.v0[axis] + t.v1[axis] + t.v2[axis]) * (1.f / 3.f);
                int bi = std::min(kSahBins - 1, std::max(0, static_cast<int>((c - cmin[axis]) * scale)));
                bins[bi].count++;
                ExpandAabb(bins[bi].bmin, bins[bi].bmax, t.v0);
                ExpandAabb(bins[bi].bmin, bins[bi].bmax, t.v1);
                ExpandAabb(bins[bi].bmin, bins[bi].bmax, t.v2);
            }
            float left_area[kSahBins - 1], right_area[kSahBins - 1];
            uint32_t left_cnt[kSahBins - 1], right_cnt[kSahBins - 1];
            float lmin[3] = {kInf, kInf, kInf}, lmax[3] = {-kInf, -kInf, -kInf};
            float rmin[3] = {kInf, kInf, kInf}, rmax[3] = {-kInf, -kInf, -kInf};
            uint32_t lsum = 0, rsum = 0;
            for (int i = 0; i < kSahBins - 1; ++i) {
                lsum += bins[i].count; left_cnt[i] = lsum;
                if (bins[i].count > 0) { ExpandAabb(lmin, lmax, bins[i].bmin); ExpandAabb(lmin, lmax, bins[i].bmax); }
                left_area[i] = HalfArea(lmin, lmax);
                int j = kSahBins - 1 - i;
                rsum += bins[j].count; right_cnt[j - 1] = rsum;
                if (bins[j].count > 0) { ExpandAabb(rmin, rmax, bins[j].bmin); ExpandAabb(rmin, rmax, bins[j].bmax); }
                right_area[j - 1] = HalfArea(rmin, rmax);
            }
            float step = span / static_cast<float>(kSahBins);
            for (int i = 0; i < kSahBins - 1; ++i) {
                if (left_cnt[i] == 0 || right_cnt[i] == 0) continue;
                float cost = left_cnt[i] * left_area[i] + right_cnt[i] * right_area[i];
                if (cost < best_cost) { best_cost = cost; best_axis = axis; best_pos = cmin[axis] + step * static_cast<float>(i + 1); }
            }
        }
        if (best_axis < 0) return false;
        uint32_t i = first, j = first + count - 1;
        while (i <= j) {
            const BVHTriangle& t = tris_[tri_indices_[i]];
            float c = (t.v0[best_axis] + t.v1[best_axis] + t.v2[best_axis]) * (1.f / 3.f);
            if (c < best_pos) { ++i; }
            else { std::swap(tri_indices_[i], tri_indices_[j]); if (j == 0) break; --j; }
        }
        uint32_t lc = i - first;
        if (lc == 0 || lc == count) return false;
        uint32_t li = static_cast<uint32_t>(arr.size());
        BVHNode ln{}, rn{};
        ln.left_or_first = first; ln.count = lc;
        rn.left_or_first = i; rn.count = count - lc;
        arr.push_back(ln); arr.push_back(rn);
        arr[node_idx].left_or_first = li;
        arr[node_idx].count = 0;
        auto upd = [&](uint32_t idx) {
            BVHNode& nd = arr[idx];
            nd.bmin[0] = nd.bmin[1] = nd.bmin[2] = kInf;
            nd.bmax[0] = nd.bmax[1] = nd.bmax[2] = -kInf;
            for (uint32_t k = 0; k < nd.count; ++k) {
                const BVHTriangle& t = tris_[tri_indices_[nd.left_or_first + k]];
                ExpandAabb(nd.bmin, nd.bmax, t.v0); ExpandAabb(nd.bmin, nd.bmax, t.v1); ExpandAabb(nd.bmin, nd.bmax, t.v2);
            }
        };
        upd(li); upd(li + 1);
        return true;
    };

    std::vector<uint32_t> frontier = {0};
    for (int lvl = 0; lvl < 3; ++lvl) {
        std::vector<uint32_t> next_frontier;
        for (uint32_t ni : frontier) {
            if (splitOnce(ni, nodes_)) {
                next_frontier.push_back(nodes_[ni].left_or_first);
                next_frontier.push_back(nodes_[ni].left_or_first + 1);
            }
        }
        if (next_frontier.empty()) break;
        frontier = std::move(next_frontier);
    }

    std::vector<std::vector<BVHNode>> sub_nodes(frontier.size());
    JobSystem::Get().ParallelFor(frontier.size(), 1, [&](size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
            auto& local = sub_nodes[idx];
            local.reserve(static_cast<size_t>(nodes_[frontier[idx]].count) * 2 + 1);
            local.push_back(nodes_[frontier[idx]]);
            // Iterative DFS subdivision in thread-local node vector
            std::vector<std::pair<uint32_t, int>> stack;
            stack.reserve(64);
            stack.push_back({0u, 3});
            while (!stack.empty()) {
                auto [ni, dep] = stack.back();
                stack.pop_back();
                if (dep >= kMaxDepth) continue;
                if (splitOnce(ni, local)) {
                    uint32_t li = local[ni].left_or_first;
                    stack.push_back({li + 1, dep + 1});
                    stack.push_back({li, dep + 1});
                }
            }
        }
    });

    // Stitch thread-local subtrees into nodes_
    for (size_t idx = 0; idx < frontier.size(); ++idx) {
        auto& local = sub_nodes[idx];
        if (local.size() <= 1) continue;
        uint32_t base = static_cast<uint32_t>(nodes_.size()) - 1u; // local[0] maps to frontier[idx]; local[1..] start at nodes_.size()
        nodes_[frontier[idx]] = local[0];
        if (nodes_[frontier[idx]].count == 0) {
            nodes_[frontier[idx]].left_or_first += base;
        }
        for (size_t k = 1; k < local.size(); ++k) {
            BVHNode nd = local[k];
            if (nd.count == 0) nd.left_or_first += base;
            nodes_.push_back(nd);
        }
    }
    saveBvhToDdc();
}

void BVHMesh::UpdateBounds(uint32_t node_idx) {
    BVHNode& node = nodes_[node_idx];
    node.bmin[0] = node.bmin[1] = node.bmin[2] = kInf;
    node.bmax[0] = node.bmax[1] = node.bmax[2] = -kInf;
    for (uint32_t i = 0; i < node.count; ++i) {
        const BVHTriangle& t = tris_[tri_indices_[node.left_or_first + i]];
        ExpandAabb(node.bmin, node.bmax, t.v0);
        ExpandAabb(node.bmin, node.bmax, t.v1);
        ExpandAabb(node.bmin, node.bmax, t.v2);
    }
}

void BVHMesh::Subdivide(uint32_t node_idx, int depth) {
    const uint32_t first = nodes_[node_idx].left_or_first;
    const uint32_t count = nodes_[node_idx].count;
    if (count <= kLeafSize || depth >= kMaxDepth) return;

    // Centroid bounds
    float cmin[3] = {kInf, kInf, kInf};
    float cmax[3] = {-kInf, -kInf, -kInf};
    for (uint32_t i = 0; i < count; ++i) {
        const BVHTriangle& t = tris_[tri_indices_[first + i]];
        float c[3] = {
            (t.v0[0] + t.v1[0] + t.v2[0]) * (1.f / 3.f),
            (t.v0[1] + t.v1[1] + t.v2[1]) * (1.f / 3.f),
            (t.v0[2] + t.v1[2] + t.v2[2]) * (1.f / 3.f)
        };
        ExpandAabb(cmin, cmax, c);
    }

    int best_axis = -1;
    float best_pos = 0.f;
    float parent_cost = HalfArea(nodes_[node_idx].bmin, nodes_[node_idx].bmax) * static_cast<float>(count);
    float best_cost = parent_cost;

    struct Bin {
        float bmin[3] = {kInf, kInf, kInf};
        float bmax[3] = {-kInf, -kInf, -kInf};
        uint32_t count = 0;
    };

    for (int axis = 0; axis < 3; ++axis) {
        float span = cmax[axis] - cmin[axis];
        if (span < 1e-6f) continue;

        Bin bins[kSahBins];
        float scale = static_cast<float>(kSahBins) / span;
        for (uint32_t i = 0; i < count; ++i) {
            const BVHTriangle& t = tris_[tri_indices_[first + i]];
            float c = (t.v0[axis] + t.v1[axis] + t.v2[axis]) * (1.f / 3.f);
            int bi = std::min(kSahBins - 1, std::max(0, static_cast<int>((c - cmin[axis]) * scale)));
            bins[bi].count++;
            ExpandAabb(bins[bi].bmin, bins[bi].bmax, t.v0);
            ExpandAabb(bins[bi].bmin, bins[bi].bmax, t.v1);
            ExpandAabb(bins[bi].bmin, bins[bi].bmax, t.v2);
        }

        float left_area[kSahBins - 1], right_area[kSahBins - 1];
        uint32_t left_cnt[kSahBins - 1], right_cnt[kSahBins - 1];
        float lmin[3] = {kInf, kInf, kInf}, lmax[3] = {-kInf, -kInf, -kInf};
        float rmin[3] = {kInf, kInf, kInf}, rmax[3] = {-kInf, -kInf, -kInf};
        uint32_t lsum = 0, rsum = 0;
        for (int i = 0; i < kSahBins - 1; ++i) {
            lsum += bins[i].count;
            left_cnt[i] = lsum;
            if (bins[i].count > 0) {
                ExpandAabb(lmin, lmax, bins[i].bmin);
                ExpandAabb(lmin, lmax, bins[i].bmax);
            }
            left_area[i] = HalfArea(lmin, lmax);

            int j = kSahBins - 1 - i;
            rsum += bins[j].count;
            right_cnt[j - 1] = rsum;
            if (bins[j].count > 0) {
                ExpandAabb(rmin, rmax, bins[j].bmin);
                ExpandAabb(rmin, rmax, bins[j].bmax);
            }
            right_area[j - 1] = HalfArea(rmin, rmax);
        }

        float step = span / static_cast<float>(kSahBins);
        for (int i = 0; i < kSahBins - 1; ++i) {
            if (left_cnt[i] == 0 || right_cnt[i] == 0) continue;
            float cost = left_cnt[i] * left_area[i] + right_cnt[i] * right_area[i];
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_pos = cmin[axis] + step * static_cast<float>(i + 1);
            }
        }
    }

    if (best_axis < 0) return;

    uint32_t i = first;
    uint32_t j = first + count - 1;
    while (i <= j) {
        const BVHTriangle& t = tris_[tri_indices_[i]];
        float c = (t.v0[best_axis] + t.v1[best_axis] + t.v2[best_axis]) * (1.f / 3.f);
        if (c < best_pos) {
            ++i;
        } else {
            std::swap(tri_indices_[i], tri_indices_[j]);
            if (j == 0) break;
            --j;
        }
    }

    uint32_t left_count = i - first;
    if (left_count == 0 || left_count == count) return;

    uint32_t left_idx = static_cast<uint32_t>(nodes_.size());
    BVHNode left_node{}, right_node{};
    left_node.left_or_first = first;
    left_node.count = left_count;
    right_node.left_or_first = i;
    right_node.count = count - left_count;
    nodes_.push_back(left_node);
    nodes_.push_back(right_node);

    nodes_[node_idx].left_or_first = left_idx;
    nodes_[node_idx].count = 0;

    UpdateBounds(left_idx);
    UpdateBounds(left_idx + 1);
    Subdivide(left_idx, depth + 1);
    Subdivide(left_idx + 1, depth + 1);
}

FBox BVHMesh::LocalBounds() const {
    if (nodes_.empty()) return FBox();
    const auto& r = nodes_[0];
    return FBox(FVector(r.bmin[0], r.bmin[1], r.bmin[2]), FVector(r.bmax[0], r.bmax[1], r.bmax[2]));
}

bool BVHMesh::RaycastLocal(const FVector& origin, const FVector& dir_unit, double max_dist,
                           double& out_t, FVector& out_normal, uint32_t& out_sec, uint32_t& out_tri) const {
    if (nodes_.empty()) return false;
    const double orig[3] = {origin.X, origin.Y, origin.Z};
    const double dir[3] = {dir_unit.X, dir_unit.Y, dir_unit.Z};
    const double inv_dir[3] = {
        std::fabs(dir_unit.X) > 1e-12 ? 1.0 / dir_unit.X : 0.0,
        std::fabs(dir_unit.Y) > 1e-12 ? 1.0 / dir_unit.Y : 0.0,
        std::fabs(dir_unit.Z) > 1e-12 ? 1.0 / dir_unit.Z : 0.0
    };

    double tmin_root = 0.0;
    if (!IntersectRayAabb(orig, dir, inv_dir, max_dist, nodes_[0].bmin, nodes_[0].bmax, tmin_root)) return false;

    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;

    bool hit = false;
    double best_t = max_dist;
    FVector best_n = FVector::UpVector;
    uint32_t best_sec = 0;
    uint32_t best_tri = 0;

    while (sp > 0) {
        const BVHNode& node = nodes_[stack[--sp]];
        if (node.count > 0) {
            for (uint32_t i = 0; i < node.count; ++i) {
                uint32_t tid = tri_indices_[node.left_or_first + i];
                const BVHTriangle& tri = tris_[tid];
                double t = 0.0;
                FVector n;
                if (IntersectRayTriangle(origin, dir_unit, best_t, tri, t, n)) {
                    hit = true;
                    best_t = t;
                    best_n = n;
                    best_sec = tri.section_index;
                    best_tri = tid;
                }
            }
        } else {
            uint32_t l = node.left_or_first;
            uint32_t r = l + 1;
            double tl = 0.0, tr = 0.0;
            bool hl = IntersectRayAabb(orig, dir, inv_dir, best_t, nodes_[l].bmin, nodes_[l].bmax, tl);
            bool hr = IntersectRayAabb(orig, dir, inv_dir, best_t, nodes_[r].bmin, nodes_[r].bmax, tr);
            if (hl && hr) {
                if (tl < tr) {
                    if (sp < 64) stack[sp++] = r;
                    if (sp < 64) stack[sp++] = l;
                } else {
                    if (sp < 64) stack[sp++] = l;
                    if (sp < 64) stack[sp++] = r;
                }
            } else if (hl) {
                if (sp < 64) stack[sp++] = l;
            } else if (hr) {
                if (sp < 64) stack[sp++] = r;
            }
        }
    }

    if (hit) {
        out_t = best_t;
        out_normal = best_n;
        out_sec = best_sec;
        out_tri = best_tri;
    }
    return hit;
}

bool BVHMesh::OverlapSphereLocal(const FVector& center, double radius) const {
    if (nodes_.empty()) return false;
    const FVector rvec(radius, radius, radius);
    const FVector qmin = center - rvec;
    const FVector qmax = center + rvec;
    const double r2 = radius * radius;

    uint32_t stack[64];
    int sp = 0;
    if (!AabbIntersectsAabb(nodes_[0].bmin, nodes_[0].bmax, qmin, qmax)) return false;
    stack[sp++] = 0;

    while (sp > 0) {
        const BVHNode& node = nodes_[stack[--sp]];
        if (node.count > 0) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const BVHTriangle& t = tris_[tri_indices_[node.left_or_first + i]];
                const FVector a(t.v0[0], t.v0[1], t.v0[2]);
                const FVector b(t.v1[0], t.v1[1], t.v1[2]);
                const FVector c(t.v2[0], t.v2[1], t.v2[2]);
                if ((center - ClosestPointOnTriangle(center, a, b, c)).SizeSquared() <= r2) return true;
            }
        } else {
            uint32_t l = node.left_or_first;
            if (AabbIntersectsAabb(nodes_[l].bmin, nodes_[l].bmax, qmin, qmax) && sp < 64) stack[sp++] = l;
            if (AabbIntersectsAabb(nodes_[l + 1].bmin, nodes_[l + 1].bmax, qmin, qmax) && sp < 64) stack[sp++] = l + 1;
        }
    }
    return false;
}

bool BVHMesh::OverlapCapsuleLocal(const FVector& seg_a, const FVector& seg_b, double radius) const {
    if (nodes_.empty()) return false;
    const FVector rvec(radius, radius, radius);
    const FVector qmin(FMath::Min(seg_a.X, seg_b.X) - radius,
                       FMath::Min(seg_a.Y, seg_b.Y) - radius,
                       FMath::Min(seg_a.Z, seg_b.Z) - radius);
    const FVector qmax(FMath::Max(seg_a.X, seg_b.X) + radius,
                       FMath::Max(seg_a.Y, seg_b.Y) + radius,
                       FMath::Max(seg_a.Z, seg_b.Z) + radius);
    const double r2 = radius * radius;
    (void)rvec;

    uint32_t stack[64];
    int sp = 0;
    if (!AabbIntersectsAabb(nodes_[0].bmin, nodes_[0].bmax, qmin, qmax)) return false;
    stack[sp++] = 0;

    while (sp > 0) {
        const BVHNode& node = nodes_[stack[--sp]];
        if (node.count > 0) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const BVHTriangle& t = tris_[tri_indices_[node.left_or_first + i]];
                if (SegmentTriangleDistSq(seg_a, seg_b, t) <= r2) return true;
            }
        } else {
            uint32_t l = node.left_or_first;
            if (AabbIntersectsAabb(nodes_[l].bmin, nodes_[l].bmax, qmin, qmax) && sp < 64) stack[sp++] = l;
            if (AabbIntersectsAabb(nodes_[l + 1].bmin, nodes_[l + 1].bmax, qmin, qmax) && sp < 64) stack[sp++] = l + 1;
        }
    }
    return false;
}

bool BVHMesh::OverlapCapsuleWorld(const FVector& world_a, const FVector& world_b, double world_radius,
                                  const FTransform& world_xform) const {
    if (nodes_.empty()) return false;
    const FVector s = world_xform.GetScale3D().GetAbs();
    const double min_scale = std::max(1e-6, FMath::Min3(s.X, s.Y, s.Z));
    const double local_r = world_radius / min_scale;
    const FVector la = world_xform.InverseTransformPosition(world_a);
    const FVector lb = world_xform.InverseTransformPosition(world_b);
    const FVector qmin(FMath::Min(la.X, lb.X) - local_r,
                       FMath::Min(la.Y, lb.Y) - local_r,
                       FMath::Min(la.Z, lb.Z) - local_r);
    const FVector qmax(FMath::Max(la.X, lb.X) + local_r,
                       FMath::Max(la.Y, lb.Y) + local_r,
                       FMath::Max(la.Z, lb.Z) + local_r);
    const double wr2 = world_radius * world_radius;

    uint32_t stack[64];
    int sp = 0;
    if (!AabbIntersectsAabb(nodes_[0].bmin, nodes_[0].bmax, qmin, qmax)) return false;
    stack[sp++] = 0;

    while (sp > 0) {
        const BVHNode& node = nodes_[stack[--sp]];
        if (node.count > 0) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const BVHTriangle& lt = tris_[tri_indices_[node.left_or_first + i]];
                const FVector w0 = world_xform.TransformPosition(FVector(lt.v0[0], lt.v0[1], lt.v0[2]));
                const FVector w1 = world_xform.TransformPosition(FVector(lt.v1[0], lt.v1[1], lt.v1[2]));
                const FVector w2 = world_xform.TransformPosition(FVector(lt.v2[0], lt.v2[1], lt.v2[2]));
                BVHTriangle wt{};
                wt.v0[0] = static_cast<float>(w0.X); wt.v0[1] = static_cast<float>(w0.Y); wt.v0[2] = static_cast<float>(w0.Z);
                wt.v1[0] = static_cast<float>(w1.X); wt.v1[1] = static_cast<float>(w1.Y); wt.v1[2] = static_cast<float>(w1.Z);
                wt.v2[0] = static_cast<float>(w2.X); wt.v2[1] = static_cast<float>(w2.Y); wt.v2[2] = static_cast<float>(w2.Z);
                if (SegmentTriangleDistSq(world_a, world_b, wt) <= wr2) return true;
            }
        } else {
            uint32_t l = node.left_or_first;
            if (AabbIntersectsAabb(nodes_[l].bmin, nodes_[l].bmax, qmin, qmax) && sp < 64) stack[sp++] = l;
            if (AabbIntersectsAabb(nodes_[l + 1].bmin, nodes_[l + 1].bmax, qmin, qmax) && sp < 64) stack[sp++] = l + 1;
        }
    }
    return false;
}

bool BVHMesh::OverlapBoxLocal(const FVector& center, const FVector& half_extents) const {
    if (nodes_.empty()) return false;
    const FVector qmin = center - half_extents;
    const FVector qmax = center + half_extents;

    uint32_t stack[64];
    int sp = 0;
    if (!AabbIntersectsAabb(nodes_[0].bmin, nodes_[0].bmax, qmin, qmax)) return false;
    stack[sp++] = 0;

    while (sp > 0) {
        const BVHNode& node = nodes_[stack[--sp]];
        if (node.count > 0) {
            for (uint32_t i = 0; i < node.count; ++i) {
                const BVHTriangle& t = tris_[tri_indices_[node.left_or_first + i]];
                if (BoxTriangleOverlap(center, half_extents, t)) return true;
            }
        } else {
            uint32_t l = node.left_or_first;
            if (AabbIntersectsAabb(nodes_[l].bmin, nodes_[l].bmax, qmin, qmax) && sp < 64) stack[sp++] = l;
            if (AabbIntersectsAabb(nodes_[l + 1].bmin, nodes_[l + 1].bmax, qmin, qmax) && sp < 64) stack[sp++] = l + 1;
        }
    }
    return false;
}

// ============================================================================
// CollisionWorld (UUIDv7-indexed)
// ============================================================================
FBox CollisionWorld::ComputeWorldBounds(const FBox& local, const FTransform& xf) {
    if (!local.IsValid) return FBox();
    FBox out;
    for (int i = 0; i < 8; ++i) {
        FVector c((i & 1) ? local.Max.X : local.Min.X,
                  (i & 2) ? local.Max.Y : local.Min.Y,
                  (i & 4) ? local.Max.Z : local.Min.Z);
        out += xf.TransformPosition(c);
    }
    return out;
}

Uuid7 CollisionWorld::AddOrUpdateBody(const Uuid7& existing_id, std::shared_ptr<BVHMesh> mesh,
                                      const FTransform& world_xform, bool enabled,
                                      uint32_t channel_block_mask, void* user_component, void* user_actor) {
    Uuid7 id = existing_id.IsValid() ? existing_id : Uuid7::New();
    CollisionBody body;
    body.body_id = id;
    body.mesh = std::move(mesh);
    body.local_bounds = body.mesh ? body.mesh->LocalBounds() : FBox();
    body.world_transform = world_xform;
    body.world_bounds = ComputeWorldBounds(body.local_bounds, world_xform);
    body.enabled = enabled;
    body.channel_block_mask = channel_block_mask;
    body.user_component = user_component;
    body.user_actor = user_actor;
    bodies_[id] = std::move(body);
    return id;
}

Uuid7 CollisionWorld::AddOrUpdateLazyBody(const Uuid7& existing_id,
                                          const FBox& local_bounds,
                                          std::function<std::shared_ptr<BVHMesh>()> builder,
                                          const FTransform& world_xform,
                                          bool enabled,
                                          uint32_t channel_block_mask,
                                          void* user_component,
                                          void* user_actor) {
    Uuid7 id = existing_id.IsValid() ? existing_id : Uuid7::New();
    CollisionBody body;
    body.body_id = id;
    body.lazy_builder = std::move(builder);
    body.local_bounds = local_bounds;
    body.world_transform = world_xform;
    body.world_bounds = ComputeWorldBounds(local_bounds, world_xform);
    body.enabled = enabled;
    body.channel_block_mask = channel_block_mask;
    body.user_component = user_component;
    body.user_actor = user_actor;
    bodies_[id] = std::move(body);
    return id;
}

std::shared_ptr<BVHMesh> CollisionWorld::ResolveMesh(const CollisionBody& body) const {
    if (body.mesh) return body.mesh;
    if (!body.lazy_builder) return nullptr;
    std::lock_guard<std::mutex> lk(lazy_mutex_);
    if (!body.mesh && body.lazy_builder) {
        body.mesh = body.lazy_builder();
    }
    return body.mesh;
}

void CollisionWorld::UpdateBodyTransform(const Uuid7& body_id, const FTransform& world_xform) {
    auto it = bodies_.find(body_id);
    if (it == bodies_.end()) return;
    it->second.world_transform = world_xform;
    FBox lb = it->second.mesh ? it->second.mesh->LocalBounds() : it->second.local_bounds;
    it->second.world_bounds = ComputeWorldBounds(lb, world_xform);
}

void CollisionWorld::UpdateBodyState(const Uuid7& body_id, bool enabled, uint32_t channel_block_mask) {
    auto it = bodies_.find(body_id);
    if (it == bodies_.end()) return;
    it->second.enabled = enabled;
    it->second.channel_block_mask = channel_block_mask;
}

void CollisionWorld::RemoveBody(const Uuid7& body_id) {
    bodies_.erase(body_id);
}

const CollisionBody* CollisionWorld::FindBody(const Uuid7& body_id) const {
    auto it = bodies_.find(body_id);
    return it != bodies_.end() ? &it->second : nullptr;
}

static bool RaycastBodyImpl(const CollisionWorld& cw_ref, const CollisionBody& body,
                            const std::function<std::shared_ptr<BVHMesh>(const CollisionBody&)>& resolve,
                            const FVector& start, const FVector& end,
                            double world_len, double max_world_t, BVHRayHit& out_hit) {
    (void)cw_ref;
    if (!body.mesh && !body.lazy_builder) return false;
    // Broad-phase world AABB check BEFORE resolving lazy BVH!
    if (body.world_bounds.IsValid) {
        const FVector wdir = (end - start) / world_len;
        const double orig[3] = {start.X, start.Y, start.Z};
        const double dir[3] = {wdir.X, wdir.Y, wdir.Z};
        const double inv_dir[3] = {
            std::fabs(wdir.X) > 1e-12 ? 1.0 / wdir.X : 0.0,
            std::fabs(wdir.Y) > 1e-12 ? 1.0 / wdir.Y : 0.0,
            std::fabs(wdir.Z) > 1e-12 ? 1.0 / wdir.Z : 0.0
        };
        float bmin[3] = {static_cast<float>(body.world_bounds.Min.X),
                         static_cast<float>(body.world_bounds.Min.Y),
                         static_cast<float>(body.world_bounds.Min.Z)};
        float bmax[3] = {static_cast<float>(body.world_bounds.Max.X),
                         static_cast<float>(body.world_bounds.Max.Y),
                         static_cast<float>(body.world_bounds.Max.Z)};
        double tmin = 0.0;
        if (!IntersectRayAabb(orig, dir, inv_dir, max_world_t, bmin, bmax, tmin)) return false;
    }

    auto mesh = body.mesh ? body.mesh : resolve(body);
    if (!mesh || mesh->IsEmpty()) return false;

    FVector local_start = body.world_transform.InverseTransformPosition(start);
    FVector local_end = body.world_transform.InverseTransformPosition(end);
    FVector local_delta = local_end - local_start;
    double local_len = local_delta.Size();
    if (local_len < 1e-12) return false;
    FVector local_dir = local_delta / local_len;
    double max_local_t = local_len * (max_world_t / world_len);

    double local_t = 0.0;
    FVector local_n;
    uint32_t sec = 0, tri = 0;
    if (!mesh->RaycastLocal(local_start, local_dir, max_local_t, local_t, local_n, sec, tri)) {
        return false;
    }

    double frac = local_t / local_len;
    double world_dist = frac * world_len;
    if (world_dist > max_world_t) return false;

    out_hit.hit = true;
    out_hit.distance = world_dist;
    out_hit.time = frac;
    out_hit.impact_point = start + (end - start) * frac;
    out_hit.impact_normal = body.world_transform.TransformVectorNoScale(local_n).GetSafeNormal(1e-14, FVector::UpVector);
    out_hit.body_id = body.body_id;
    out_hit.section_index = sec;
    out_hit.triangle_index = tri;
    out_hit.user_component = body.user_component;
    out_hit.user_actor = body.user_actor;
    return true;
}

bool CollisionWorld::LineTraceSingle(const FVector& start, const FVector& end, uint32_t channel_bit,
                                     const std::unordered_set<const void*>& ignored_components,
                                     const std::unordered_set<const void*>& ignored_actors,
                                     BVHRayHit& out_hit) const {
    out_hit = BVHRayHit{};
    double world_len = (end - start).Size();
    if (world_len < 1e-12) return false;

    double best_dist = world_len;
    bool found = false;
    auto resolver = [this](const CollisionBody& b) { return ResolveMesh(b); };
    for (const auto& [id, body] : bodies_) {
        if (!body.enabled) continue;
        if ((body.channel_block_mask & channel_bit) == 0) continue;
        if (ignored_components.count(body.user_component) || ignored_actors.count(body.user_actor)) continue;
        BVHRayHit cand;
        if (RaycastBodyImpl(*this, body, resolver, start, end, world_len, best_dist, cand)) {
            if (!found || cand.distance < best_dist) {
                found = true;
                best_dist = cand.distance;
                out_hit = cand;
            }
        }
    }
    return found;
}

bool CollisionWorld::LineTraceTest(const FVector& start, const FVector& end, uint32_t channel_bit,
                                   const std::unordered_set<const void*>& ignored_components,
                                   const std::unordered_set<const void*>& ignored_actors) const {
    double world_len = (end - start).Size();
    if (world_len < 1e-12) return false;
    auto resolver = [this](const CollisionBody& b) { return ResolveMesh(b); };
    for (const auto& [id, body] : bodies_) {
        if (!body.enabled) continue;
        if ((body.channel_block_mask & channel_bit) == 0) continue;
        if (ignored_components.count(body.user_component) || ignored_actors.count(body.user_actor)) continue;
        BVHRayHit cand;
        if (RaycastBodyImpl(*this, body, resolver, start, end, world_len, world_len, cand)) return true;
    }
    return false;
}

bool CollisionWorld::LineTraceBody(const Uuid7& body_id, const FVector& start, const FVector& end,
                                   BVHRayHit& out_hit) const {
    out_hit = BVHRayHit{};
    const CollisionBody* body = FindBody(body_id);
    if (!body || !body->enabled) return false;
    double world_len = (end - start).Size();
    if (world_len < 1e-12) return false;
    auto resolver = [this](const CollisionBody& b) { return ResolveMesh(b); };
    return RaycastBodyImpl(*this, *body, resolver, start, end, world_len, world_len, out_hit);
}

static bool TestBodyOverlap(const CollisionBody& body,
                            const std::function<std::shared_ptr<BVHMesh>(const CollisionBody&)>& resolve,
                            const FVector& pos, const FQuat& rot,
                            const CollisionShapeDesc& shape) {
    if (!body.mesh && !body.lazy_builder) return false;
    // Transform query into body local space
    const FVector s = body.world_transform.GetScale3D().GetAbs();
    const double min_scale = std::max(1e-6, FMath::Min3(s.X, s.Y, s.Z));

    // Quick world AABB reject BEFORE resolving lazy BVH!
    double bound_r = 0.0;
    if (shape.kind == CollisionShapeKind::Sphere) bound_r = shape.extent.X;
    else if (shape.kind == CollisionShapeKind::Capsule) bound_r = std::max(shape.extent.X, shape.extent.Z);
    else bound_r = shape.extent.Size();
    if (body.world_bounds.IsValid) {
        if (pos.X + bound_r < body.world_bounds.Min.X || pos.X - bound_r > body.world_bounds.Max.X ||
            pos.Y + bound_r < body.world_bounds.Min.Y || pos.Y - bound_r > body.world_bounds.Max.Y ||
            pos.Z + bound_r < body.world_bounds.Min.Z || pos.Z - bound_r > body.world_bounds.Max.Z) {
            return false;
        }
    }

    auto mesh = body.mesh ? body.mesh : resolve(body);
    if (!mesh || mesh->IsEmpty()) return false;

    if (shape.kind == CollisionShapeKind::Sphere) {
        if (std::fabs(s.X - s.Y) > 1e-4 || std::fabs(s.X - s.Z) > 1e-4) {
            return mesh->OverlapCapsuleWorld(pos, pos, shape.extent.X, body.world_transform);
        }
        FVector lc = body.world_transform.InverseTransformPosition(pos);
        return mesh->OverlapSphereLocal(lc, shape.extent.X / min_scale);
    } else if (shape.kind == CollisionShapeKind::Capsule) {
        double radius = shape.extent.X;
        double half_seg = std::max(0.0, shape.extent.Z - radius);
        FVector up = rot.RotateVector(FVector::UpVector);
        FVector wa = pos - up * half_seg;
        FVector wb = pos + up * half_seg;
        if (std::fabs(s.X - s.Y) > 1e-4 || std::fabs(s.X - s.Z) > 1e-4) {
            return mesh->OverlapCapsuleWorld(wa, wb, radius, body.world_transform);
        }
        FVector la = body.world_transform.InverseTransformPosition(wa);
        FVector lb = body.world_transform.InverseTransformPosition(wb);
        return mesh->OverlapCapsuleLocal(la, lb, radius / min_scale);
    } else {
        FVector lc = body.world_transform.InverseTransformPosition(pos);
        FVector lh(shape.extent.X / std::max(1e-6, s.X),
                   shape.extent.Y / std::max(1e-6, s.Y),
                   shape.extent.Z / std::max(1e-6, s.Z));
        return mesh->OverlapBoxLocal(lc, lh);
    }
}

bool CollisionWorld::OverlapMulti(const FVector& pos, const FQuat& rot, const CollisionShapeDesc& shape,
                                  uint32_t channel_bit,
                                  const std::unordered_set<const void*>& ignored_components,
                                  const std::unordered_set<const void*>& ignored_actors,
                                  std::vector<BVHOverlap>& out_overlaps) const {
    out_overlaps.clear();
    auto resolver = [this](const CollisionBody& b) { return ResolveMesh(b); };
    for (const auto& [id, body] : bodies_) {
        if (!body.enabled) continue;
        if ((body.channel_block_mask & channel_bit) == 0) continue;
        if (ignored_components.count(body.user_component) || ignored_actors.count(body.user_actor)) continue;
        if (TestBodyOverlap(body, resolver, pos, rot, shape)) {
            out_overlaps.push_back({body.body_id, body.user_component, body.user_actor});
        }
    }
    return !out_overlaps.empty();
}

bool CollisionWorld::OverlapBlockingTest(const FVector& pos, const FQuat& rot, const CollisionShapeDesc& shape,
                                         uint32_t channel_bit,
                                         const std::unordered_set<const void*>& ignored_components,
                                         const std::unordered_set<const void*>& ignored_actors) const {
    auto resolver = [this](const CollisionBody& b) { return ResolveMesh(b); };
    for (const auto& [id, body] : bodies_) {
        if (!body.enabled) continue;
        if ((body.channel_block_mask & channel_bit) == 0) continue;
        if (ignored_components.count(body.user_component) || ignored_actors.count(body.user_actor)) continue;
        if (TestBodyOverlap(body, resolver, pos, rot, shape)) return true;
    }
    return false;
}

} // namespace ooovio
