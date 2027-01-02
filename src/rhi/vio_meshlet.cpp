#include "ooo/vio_meshlet.h"
#include "ue/Hash/Blake3.h"

#include <cstring>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ooo {

namespace {

struct Vec3f {
    float x = 0.f, y = 0.f, z = 0.f;

    Vec3f() = default;
    Vec3f(float ix, float iy, float iz) : x(ix), y(iy), z(iz) {}
    explicit Vec3f(const FVector3f& v) : x(v.X), y(v.Y), z(v.Z) {}

    Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3f& operator+=(const Vec3f& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

inline float Dot3(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3f Cross3(const Vec3f& a, const Vec3f& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float LenSq3(const Vec3f& v) {
    return Dot3(v, v);
}

inline float Len3(const Vec3f& v) {
    return std::sqrt(LenSq3(v));
}

inline uint32_t ExpandBits10(uint32_t v) {
    v &= 0x000003FFu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8))  & 0x0300F00Fu;
    v = (v | (v << 4))  & 0x030C30C3u;
    v = (v | (v << 2))  & 0x09249249u;
    return v;
}

inline uint32_t Morton3D(float nx, float ny, float nz) {
    const uint32_t qx = static_cast<uint32_t>(std::clamp(nx, 0.f, 1.f) * 1023.f);
    const uint32_t qy = static_cast<uint32_t>(std::clamp(ny, 0.f, 1.f) * 1023.f);
    const uint32_t qz = static_cast<uint32_t>(std::clamp(nz, 0.f, 1.f) * 1023.f);
    return (ExpandBits10(qx) << 2) | (ExpandBits10(qy) << 1) | ExpandBits10(qz);
}

// Computes tight bounding sphere via Ritter's algorithm compared against AABB-center sphere.
void ComputeTightBoundingSphere(const std::vector<Vec3f>& pts, float out_center[3], float& out_radius) {
    if (pts.empty()) {
        out_center[0] = out_center[1] = out_center[2] = 0.f;
        out_radius = 0.f;
        return;
    }

    size_t min_idx[3] = {0, 0, 0};
    size_t max_idx[3] = {0, 0, 0};
    Vec3f bmin = pts[0];
    Vec3f bmax = pts[0];

    for (size_t i = 1; i < pts.size(); ++i) {
        const Vec3f& p = pts[i];
        if (p.x < bmin.x) { bmin.x = p.x; min_idx[0] = i; }
        if (p.x > bmax.x) { bmax.x = p.x; max_idx[0] = i; }
        if (p.y < bmin.y) { bmin.y = p.y; min_idx[1] = i; }
        if (p.y > bmax.y) { bmax.y = p.y; max_idx[1] = i; }
        if (p.z < bmin.z) { bmin.z = p.z; min_idx[2] = i; }
        if (p.z > bmax.z) { bmax.z = p.z; max_idx[2] = i; }
    }

    // Candidate 1: Ritter's bounding sphere seeded from extremal axis pair
    int best_axis = 0;
    float best_span_sq = -1.f;
    for (int a = 0; a < 3; ++a) {
        float d2 = LenSq3(pts[max_idx[a]] - pts[min_idx[a]]);
        if (d2 > best_span_sq) {
            best_span_sq = d2;
            best_axis = a;
        }
    }

    Vec3f r_center = (pts[min_idx[best_axis]] + pts[max_idx[best_axis]]) * 0.5f;
    float r_radius = std::sqrt(std::max(0.f, best_span_sq)) * 0.5f;

    for (const Vec3f& p : pts) {
        Vec3f d = p - r_center;
        float dist_sq = LenSq3(d);
        if (dist_sq > r_radius * r_radius) {
            float dist = std::sqrt(dist_sq);
            float new_r = 0.5f * (r_radius + dist);
            float shift = (new_r - r_radius) / std::max(dist, 1e-12f);
            r_center += d * shift;
            r_radius = new_r;
        }
    }
    // Exact containment pass for Ritter sphere
    for (const Vec3f& p : pts) {
        float dist = Len3(p - r_center);
        if (dist > r_radius) r_radius = dist;
    }

    // Candidate 2: AABB-centered bounding sphere
    Vec3f a_center = (bmin + bmax) * 0.5f;
    float a_radius_sq = 0.f;
    for (const Vec3f& p : pts) {
        a_radius_sq = std::max(a_radius_sq, LenSq3(p - a_center));
    }
    float a_radius = std::sqrt(a_radius_sq);

    if (a_radius < r_radius) {
        out_center[0] = a_center.x;
        out_center[1] = a_center.y;
        out_center[2] = a_center.z;
        out_radius = a_radius;
    } else {
        out_center[0] = r_center.x;
        out_center[1] = r_center.y;
        out_center[2] = r_center.z;
        out_radius = r_radius;
    }
}

// Computes backface culling normal cone (axis + sin(half_angle) cutoff; 1.0f disables culling).
void ComputeNormalCone(const std::vector<Vec3f>& tri_normals, float out_axis[3], float& out_cutoff) {
    if (tri_normals.empty()) {
        out_axis[0] = 0.f; out_axis[1] = 0.f; out_axis[2] = 1.f;
        out_cutoff = 1.0f;
        return;
    }

    // Bounding-box midpoint of unit normals produces a tighter cone axis than raw unweighted mean.
    Vec3f nmin = tri_normals[0];
    Vec3f nmax = tri_normals[0];
    for (size_t i = 1; i < tri_normals.size(); ++i) {
        const Vec3f& n = tri_normals[i];
        nmin.x = std::min(nmin.x, n.x); nmin.y = std::min(nmin.y, n.y); nmin.z = std::min(nmin.z, n.z);
        nmax.x = std::max(nmax.x, n.x); nmax.y = std::max(nmax.y, n.y); nmax.z = std::max(nmax.z, n.z);
    }

    Vec3f axis = (nmin + nmax) * 0.5f;
    float axis_len = Len3(axis);
    if (axis_len < 1e-5f) {
        out_axis[0] = 0.f; out_axis[1] = 0.f; out_axis[2] = 1.f;
        out_cutoff = 1.0f;
        return;
    }
    axis = axis * (1.f / axis_len);

    float min_dot = 1.f;
    for (const Vec3f& n : tri_normals) {
        min_dot = std::min(min_dot, Dot3(n, axis));
    }

    out_axis[0] = axis.x;
    out_axis[1] = axis.y;
    out_axis[2] = axis.z;

    // Normals span >= hemisphere: cannot backface-cull from any viewpoint.
    if (min_dot <= 1e-4f) {
        out_cutoff = 1.0f;
        return;
    }

    // sin(half_angle) = sqrt(1 - cos^2(half_angle)) = -cos(half_angle + pi/2)
    float sin_half = std::sqrt(std::max(0.f, 1.f - min_dot * min_dot));
    out_cutoff = std::clamp(sin_half, 0.f, 1.f);
}

// Internal builder operating on a vertex slice already stored in `out.lod_positions[base_vertex .. base_vertex + vertex_count)`.
uint32_t BuildMeshletsIntoPool(FVioMeshletMesh& out,
                               uint32_t base_vertex,
                               uint32_t vertex_count,
                               const uint32_t* indices,
                               uint32_t index_count,
                               uint32_t max_verts,
                               uint32_t max_tris,
                               uint16_t lod_level,
                               float lod_error,
                               float parent_error,
                               uint16_t material_index,
                               uint32_t base_group_id,
                               const std::atomic<bool>* cancel_flag = nullptr) {
    if (!indices || vertex_count == 0 || index_count < 3) return 0;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return 0;

    max_verts = std::clamp(max_verts, 3u, 256u);
    max_tris  = std::max(max_tris, 1u);

    const uint32_t raw_tri_count = index_count / 3;
    const FVector3f* pos = out.lod_positions.data() + base_vertex;

    // Collect valid triangles (indices within bounds)
    struct TriRef {
        uint32_t v[3];
        Vec3f centroid;
        uint32_t morton;
    };

    std::vector<TriRef> tris;
    tris.reserve(raw_tri_count);

    Vec3f bmin(std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max(),
               std::numeric_limits<float>::max());
    Vec3f bmax(-std::numeric_limits<float>::max(),
               -std::numeric_limits<float>::max(),
               -std::numeric_limits<float>::max());

    for (uint32_t i = 0; i < vertex_count; ++i) {
        const Vec3f p(pos[i]);
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }

    const Vec3f inv_ext(
        (bmax.x - bmin.x) > 1e-6f ? 1.f / (bmax.x - bmin.x) : 0.f,
        (bmax.y - bmin.y) > 1e-6f ? 1.f / (bmax.y - bmin.y) : 0.f,
        (bmax.z - bmin.z) > 1e-6f ? 1.f / (bmax.z - bmin.z) : 0.f
    );

    for (uint32_t t = 0; t < raw_tri_count; ++t) {
        const uint32_t i0 = indices[t * 3 + 0];
        const uint32_t i1 = indices[t * 3 + 1];
        const uint32_t i2 = indices[t * 3 + 2];
        if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count) continue;
        Vec3f c = (Vec3f(pos[i0]) + Vec3f(pos[i1]) + Vec3f(pos[i2])) * (1.f / 3.f);
        uint32_t m = Morton3D((c.x - bmin.x) * inv_ext.x,
                              (c.y - bmin.y) * inv_ext.y,
                              (c.z - bmin.z) * inv_ext.z);
        tris.push_back({{i0, i1, i2}, c, m});
    }

    const uint32_t tri_count = static_cast<uint32_t>(tris.size());
    if (tri_count == 0) return 0;

    // Build CSR vertex -> incident triangles adjacency table
    std::vector<uint32_t> vert_tri_count(vertex_count, 0u);
    for (uint32_t t = 0; t < tri_count; ++t) {
        vert_tri_count[tris[t].v[0]]++;
        vert_tri_count[tris[t].v[1]]++;
        vert_tri_count[tris[t].v[2]]++;
    }
    std::vector<uint32_t> vert_tri_offset(vertex_count + 1, 0u);
    for (uint32_t v = 0; v < vertex_count; ++v) {
        vert_tri_offset[v + 1] = vert_tri_offset[v] + vert_tri_count[v];
    }
    std::vector<uint32_t> vert_tri_list(vert_tri_offset[vertex_count], 0u);
    std::vector<uint32_t> vert_cursor = vert_tri_offset;
    for (uint32_t t = 0; t < tri_count; ++t) {
        for (int k = 0; k < 3; ++k) {
            vert_tri_list[vert_cursor[tris[t].v[k]]++] = t;
        }
    }

    // Spatial seed order via 30-bit Morton codes
    std::vector<uint32_t> morton_order(tri_count);
    std::iota(morton_order.begin(), morton_order.end(), 0u);
    std::sort(morton_order.begin(), morton_order.end(), [&](uint32_t a, uint32_t b) {
        return tris[a].morton < tris[b].morton;
    });

    std::vector<uint8_t>  tri_emitted(tri_count, 0u);
    std::vector<uint32_t> vert_stamp(vertex_count, 0u);
    std::vector<uint8_t>  vert_local(vertex_count, 0u);
    std::vector<uint32_t> cand_stamp(tri_count, 0u);

    std::vector<uint32_t> local_verts;
    std::vector<uint8_t>  local_tris;
    std::vector<uint32_t> candidates;
    std::vector<Vec3f>    cluster_pts;
    std::vector<Vec3f>    cluster_normals;
    local_verts.reserve(max_verts);
    local_tris.reserve(max_tris * 3);
    candidates.reserve(256);
    cluster_pts.reserve(max_verts);
    cluster_normals.reserve(max_tris);

    uint32_t current_stamp = 0;
    uint32_t morton_cursor = 0;
    uint32_t emitted_total = 0;
    uint32_t meshlets_created = 0;

    auto add_triangle_to_meshlet = [&](uint32_t tid, Vec3f& centroid_sum, uint32_t& tri_in_meshlet) {
        tri_emitted[tid] = 1u;
        ++emitted_total;
        ++tri_in_meshlet;
        centroid_sum += tris[tid].centroid;

        for (int k = 0; k < 3; ++k) {
            uint32_t gv = tris[tid].v[k];
            uint8_t lv = 0;
            if (vert_stamp[gv] != current_stamp) {
                lv = static_cast<uint8_t>(local_verts.size());
                vert_stamp[gv] = current_stamp;
                vert_local[gv] = lv;
                local_verts.push_back(gv);

                // Expand frontier candidates from newly added vertex
                const uint32_t begin = vert_tri_offset[gv];
                const uint32_t end   = vert_tri_offset[gv + 1];
                for (uint32_t j = begin; j < end; ++j) {
                    uint32_t nt = vert_tri_list[j];
                    if (!tri_emitted[nt] && cand_stamp[nt] != current_stamp) {
                        cand_stamp[nt] = current_stamp;
                        candidates.push_back(nt);
                    }
                }
            } else {
                lv = vert_local[gv];
            }
            local_tris.push_back(lv);
        }
    };

    while (emitted_total < tri_count) {
        if (cancel_flag && (meshlets_created & 3u) == 0u && cancel_flag->load(std::memory_order_acquire)) {
            return 0u;
        }
        while (morton_cursor < tri_count && tri_emitted[morton_order[morton_cursor]]) {
            ++morton_cursor;
        }
        if (morton_cursor >= tri_count) break;

        ++current_stamp;
        local_verts.clear();
        local_tris.clear();
        candidates.clear();

        Vec3f centroid_sum(0.f, 0.f, 0.f);
        uint32_t tri_in_meshlet = 0;

        add_triangle_to_meshlet(morton_order[morton_cursor], centroid_sum, tri_in_meshlet);

        while (tri_in_meshlet < max_tris) {
            const Vec3f cluster_centroid = centroid_sum * (1.f / static_cast<float>(tri_in_meshlet));
            uint32_t best_tri = 0xFFFFFFFFu;
            uint32_t best_new_verts = 4u;
            float best_dist_sq = std::numeric_limits<float>::max();

            // Compact candidate list while scoring adjacent unemitted triangles
            size_t write_idx = 0;
            for (size_t ci = 0; ci < candidates.size(); ++ci) {
                uint32_t ct = candidates[ci];
                if (tri_emitted[ct]) continue;
                candidates[write_idx++] = ct;

                uint32_t nv = 0;
                const uint32_t* tv = tris[ct].v;
                if (vert_stamp[tv[0]] != current_stamp) ++nv;
                if (vert_stamp[tv[1]] != current_stamp && tv[1] != tv[0]) ++nv;
                if (vert_stamp[tv[2]] != current_stamp && tv[2] != tv[0] && tv[2] != tv[1]) ++nv;

                if (local_verts.size() + nv > max_verts) continue;

                const float d2 = LenSq3(tris[ct].centroid - cluster_centroid);
                if (nv < best_new_verts || (nv == best_new_verts && d2 < best_dist_sq)) {
                    best_new_verts = nv;
                    best_dist_sq = d2;
                    best_tri = ct;
                }
            }
            candidates.resize(write_idx);

            if (best_tri == 0xFFFFFFFFu) {
                break;
            }
            add_triangle_to_meshlet(best_tri, centroid_sum, tri_in_meshlet);
        }

        // Compute tight bounding sphere and normal cone for this meshlet
        cluster_pts.clear();
        for (uint32_t gv : local_verts) {
            cluster_pts.emplace_back(pos[gv]);
        }

        cluster_normals.clear();
        for (uint32_t t = 0; t < tri_in_meshlet; ++t) {
            const Vec3f& p0 = cluster_pts[local_tris[t * 3 + 0]];
            const Vec3f& p1 = cluster_pts[local_tris[t * 3 + 1]];
            const Vec3f& p2 = cluster_pts[local_tris[t * 3 + 2]];
            Vec3f fn = Cross3(p1 - p0, p2 - p0);
            float flen = Len3(fn);
            if (flen > 1e-8f) {
                cluster_normals.push_back(fn * (1.f / flen));
            }
        }

        FVioMeshlet m{};
        m.vertex_offset   = static_cast<uint32_t>(out.meshlet_vertices.size());
        m.vertex_count    = static_cast<uint32_t>(local_verts.size());
        m.triangle_offset = static_cast<uint32_t>(out.meshlet_triangles.size());
        m.triangle_count  = tri_in_meshlet;
        ComputeTightBoundingSphere(cluster_pts, m.bound_center, m.bound_radius);
        ComputeNormalCone(cluster_normals, m.cone_axis, m.cone_cutoff);
        m.lod_error      = lod_error;
        m.parent_error   = parent_error;
        m.lod_level      = lod_level;
        m.material_index = material_index;
        m.group_id       = base_group_id + (meshlets_created / 4u);

        for (uint32_t gv : local_verts) {
            out.meshlet_vertices.push_back(base_vertex + gv);
        }
        out.meshlet_triangles.insert(out.meshlet_triangles.end(), local_tris.begin(), local_tris.end());
        out.meshlets.push_back(m);
        ++meshlets_created;
    }

    return meshlets_created;
}

// Symmetric 4x4 Quadric Error Metric accumulator (10 unique entries)
struct Quadric {
    double q00 = 0.0, q01 = 0.0, q02 = 0.0, q03 = 0.0;
    double q11 = 0.0, q12 = 0.0, q13 = 0.0;
    double q22 = 0.0, q23 = 0.0;
    double q33 = 0.0;

    void AddPlane(double a, double b, double c, double d, double weight) {
        q00 += weight * a * a; q01 += weight * a * b; q02 += weight * a * c; q03 += weight * a * d;
        q11 += weight * b * b; q12 += weight * b * c; q13 += weight * b * d;
        q22 += weight * c * c; q23 += weight * c * d;
        q33 += weight * d * d;
    }

    bool SolveOptimal(Vec3f& out_pos) const {
        const double det =
            q00 * (q11 * q22 - q12 * q12)
          - q01 * (q01 * q22 - q12 * q02)
          + q02 * (q01 * q12 - q11 * q02);
        const double trace = q00 + q11 + q22;
        if (trace <= 1e-12 || std::fabs(det) <= 1e-6 * trace * trace * trace) {
            return false;
        }
        const double inv_det = 1.0 / det;
        const double c00 =  (q11 * q22 - q12 * q12);
        const double c01 = -(q01 * q22 - q02 * q12);
        const double c02 =  (q01 * q12 - q02 * q11);
        const double c11 =  (q00 * q22 - q02 * q02);
        const double c12 = -(q00 * q12 - q01 * q02);
        const double c22 =  (q00 * q11 - q01 * q01);

        out_pos.x = static_cast<float>(-(c00 * q03 + c01 * q13 + c02 * q23) * inv_det);
        out_pos.y = static_cast<float>(-(c01 * q03 + c11 * q13 + c12 * q23) * inv_det);
        out_pos.z = static_cast<float>(-(c02 * q03 + c12 * q13 + c22 * q23) * inv_det);
        return std::isfinite(out_pos.x) && std::isfinite(out_pos.y) && std::isfinite(out_pos.z);
    }
};

struct VoxelKey {
    int32_t x, y, z;
    int8_t  nx, ny, nz;
    bool operator==(const VoxelKey& o) const {
        return x == o.x && y == o.y && z == o.z && nx == o.nx && ny == o.ny && nz == o.nz;
    }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ULL
                   ^ static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ULL
                   ^ static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ULL;
        uint64_t nh = (static_cast<uint64_t>(static_cast<uint8_t>(k.nx)) << 16)
                    | (static_cast<uint64_t>(static_cast<uint8_t>(k.ny)) << 8)
                    | static_cast<uint64_t>(static_cast<uint8_t>(k.nz));
        return static_cast<size_t>(h ^ (nh * 0x9E3779B185EBCA87ULL));
    }
};

struct TriKey {
    uint32_t a, b, c;
    bool operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
};

struct TriKeyHash {
    size_t operator()(const TriKey& t) const noexcept {
        uint64_t h = static_cast<uint64_t>(t.a) * 0x9E3779B185EBCA87ULL
                   ^ static_cast<uint64_t>(t.b) * 0xC2B2AE3D27D4EB4FULL
                   ^ static_cast<uint64_t>(t.c) * 0x165667B19E3779F9ULL;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

struct SimplifiedLevel {
    std::vector<FVector3f> positions;
    std::vector<FVector3f> normals;
    std::vector<FVector2f> uvs;
    std::vector<FColor>    colors;
    std::vector<uint32_t>  indices;
    float measured_error = 0.f;
};

float ComputeAverageEdgeLength(const std::vector<FVector3f>& positions, const std::vector<uint32_t>& indices) {
    const size_t tri_count = indices.size() / 3;
    if (tri_count == 0) return 0.f;
    double sum = 0.0;
    size_t count = 0;
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = indices[t * 3 + 0];
        const uint32_t i1 = indices[t * 3 + 1];
        const uint32_t i2 = indices[t * 3 + 2];
        if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) continue;
        const Vec3f p0(positions[i0]);
        const Vec3f p1(positions[i1]);
        const Vec3f p2(positions[i2]);
        const float e0 = Len3(p1 - p0);
        const float e1 = Len3(p2 - p1);
        const float e2 = Len3(p0 - p2);
        if (e0 > 1e-6f) { sum += e0; ++count; }
        if (e1 > 1e-6f) { sum += e1; ++count; }
        if (e2 > 1e-6f) { sum += e2; ++count; }
    }
    return count > 0 ? static_cast<float>(sum / static_cast<double>(count)) : 0.f;
}

bool SimplifyVoxelQuadric(const SimplifiedLevel& src, float cell_size, SimplifiedLevel& dst) {
    dst.positions.clear();
    dst.normals.clear();
    dst.uvs.clear();
    dst.colors.clear();
    dst.indices.clear();
    dst.measured_error = 0.f;

    if (src.positions.empty() || src.indices.size() < 3 || cell_size <= 1e-6f) return false;

    Vec3f bmin(src.positions[0]);
    for (const FVector3f& p : src.positions) {
        bmin.x = std::min(bmin.x, p.X);
        bmin.y = std::min(bmin.y, p.Y);
        bmin.z = std::min(bmin.z, p.Z);
    }

    const float inv_cell = 1.f / cell_size;

    struct CellAccum {
        Quadric q;
        Vec3f pos_sum{0.f, 0.f, 0.f};
        Vec3f norm_sum{0.f, 0.f, 0.f};
        float u_sum = 0.f;
        float v_sum = 0.f;
        float r_sum = 0.f;
        float g_sum = 0.f;
        float b_sum = 0.f;
        float a_sum = 0.f;
        uint32_t count = 0;
        Vec3f boundary_pos_sum{0.f, 0.f, 0.f};
        uint32_t boundary_count = 0;
        Vec3f cell_min{std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max()};
        Vec3f cell_max{-std::numeric_limits<float>::max(),
                       -std::numeric_limits<float>::max(),
                       -std::numeric_limits<float>::max()};
    };

    // Detect open boundary edges (count == 1) in a flat open-addressed table so Garland-Heckbert
    // boundary constraint planes preserve exact silhouette edges across all simplified LODs.
    const size_t tri_count = src.indices.size() / 3;
    size_t edge_cap = 16u;
    const size_t edge_min_cap = std::max<size_t>(16u, tri_count * 4u);
    while (edge_cap < edge_min_cap) edge_cap <<= 1u;
    const size_t edge_mask = edge_cap - 1u;
    constexpr uint64_t kEmptyEdge = 0xFFFFFFFFFFFFFFFFULL;
    std::vector<uint64_t> edge_keys(edge_cap, kEmptyEdge);
    std::vector<uint32_t> edge_counts(edge_cap, 0u);

    auto packEdge = [](uint32_t a, uint32_t b) -> uint64_t {
        const uint32_t lo = (a < b) ? a : b;
        const uint32_t hi = (a < b) ? b : a;
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };
    auto hashEdge = [edge_mask](uint64_t k) -> size_t {
        k ^= (k >> 33);
        k *= 0xFF51AFD7ED558CCDULL;
        k ^= (k >> 33);
        return static_cast<size_t>(k) & edge_mask;
    };
    auto insertEdge = [&](uint32_t a, uint32_t b) {
        if (a == b) return;
        const uint64_t k = packEdge(a, b);
        size_t slot = hashEdge(k);
        while (edge_keys[slot] != kEmptyEdge && edge_keys[slot] != k) {
            slot = (slot + 1u) & edge_mask;
        }
        edge_keys[slot] = k;
        edge_counts[slot]++;
    };
    auto isBoundaryEdge = [&](uint32_t a, uint32_t b) -> bool {
        if (a == b) return false;
        const uint64_t k = packEdge(a, b);
        size_t slot = hashEdge(k);
        while (edge_keys[slot] != kEmptyEdge) {
            if (edge_keys[slot] == k) return edge_counts[slot] == 1u;
            slot = (slot + 1u) & edge_mask;
        }
        return false;
    };

    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = src.indices[t * 3 + 0];
        const uint32_t i1 = src.indices[t * 3 + 1];
        const uint32_t i2 = src.indices[t * 3 + 2];
        if (i0 >= src.positions.size() || i1 >= src.positions.size() || i2 >= src.positions.size()) continue;
        insertEdge(i0, i1);
        insertEdge(i1, i2);
        insertEdge(i2, i0);
    }

    std::vector<uint8_t> is_boundary_vert(src.positions.size(), 0u);
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = src.indices[t * 3 + 0];
        const uint32_t i1 = src.indices[t * 3 + 1];
        const uint32_t i2 = src.indices[t * 3 + 2];
        if (i0 >= src.positions.size() || i1 >= src.positions.size() || i2 >= src.positions.size()) continue;
        if (isBoundaryEdge(i0, i1)) { is_boundary_vert[i0] = 1u; is_boundary_vert[i1] = 1u; }
        if (isBoundaryEdge(i1, i2)) { is_boundary_vert[i1] = 1u; is_boundary_vert[i2] = 1u; }
        if (isBoundaryEdge(i2, i0)) { is_boundary_vert[i2] = 1u; is_boundary_vert[i0] = 1u; }
    }

    std::unordered_map<VoxelKey, uint32_t, VoxelKeyHash> cell_map;
    cell_map.reserve(src.positions.size());
    std::vector<CellAccum> cells;
    cells.reserve(src.positions.size() / 2 + 1);
    std::vector<uint32_t> vert_to_cell(src.positions.size(), 0u);

    for (size_t i = 0; i < src.positions.size(); ++i) {
        const Vec3f p(src.positions[i]);
        const Vec3f n(i < src.normals.size() ? src.normals[i] : FVector3f(0.f, 0.f, 1.f));
        VoxelKey key{
            static_cast<int32_t>(std::floor((p.x - bmin.x) * inv_cell)),
            static_cast<int32_t>(std::floor((p.y - bmin.y) * inv_cell)),
            static_cast<int32_t>(std::floor((p.z - bmin.z) * inv_cell)),
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(n.x * 2.0f)), -2, 2)),
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(n.y * 2.0f)), -2, 2)),
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(n.z * 2.0f)), -2, 2))
        };
        auto it = cell_map.find(key);
        uint32_t cid = 0;
        if (it == cell_map.end()) {
            cid = static_cast<uint32_t>(cells.size());
            cell_map.emplace(key, cid);
            cells.emplace_back();
        } else {
            cid = it->second;
        }
        vert_to_cell[i] = cid;
        CellAccum& c = cells[cid];
        c.pos_sum += p;
        c.norm_sum += Vec3f(src.normals[i]);
        c.u_sum += src.uvs[i].X;
        c.v_sum += src.uvs[i].Y;
        if (i < src.colors.size()) {
            c.r_sum += static_cast<float>(src.colors[i].R);
            c.g_sum += static_cast<float>(src.colors[i].G);
            c.b_sum += static_cast<float>(src.colors[i].B);
            c.a_sum += static_cast<float>(src.colors[i].A);
        } else {
            c.r_sum += 255.f; c.g_sum += 255.f; c.b_sum += 255.f; c.a_sum += 255.f;
        }
        c.count++;
        if (is_boundary_vert[i] != 0u) {
            c.boundary_pos_sum += p;
            c.boundary_count++;
        }
        c.cell_min.x = std::min(c.cell_min.x, p.x); c.cell_min.y = std::min(c.cell_min.y, p.y); c.cell_min.z = std::min(c.cell_min.z, p.z);
        c.cell_max.x = std::max(c.cell_max.x, p.x); c.cell_max.y = std::max(c.cell_max.y, p.y); c.cell_max.z = std::max(c.cell_max.z, p.z);
    }

    // Accumulate area-weighted triangle plane quadrics + open boundary constraint planes
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = src.indices[t * 3 + 0];
        const uint32_t i1 = src.indices[t * 3 + 1];
        const uint32_t i2 = src.indices[t * 3 + 2];
        const Vec3f p0(src.positions[i0]);
        const Vec3f p1(src.positions[i1]);
        const Vec3f p2(src.positions[i2]);
        Vec3f cr = Cross3(p1 - p0, p2 - p0);
        float len = Len3(cr);
        if (len <= 1e-8f) continue;
        const double area = 0.5 * static_cast<double>(len);
        const double nx = static_cast<double>(cr.x) / static_cast<double>(len);
        const double ny = static_cast<double>(cr.y) / static_cast<double>(len);
        const double nz = static_cast<double>(cr.z) / static_cast<double>(len);
        const double d  = -(nx * p0.x + ny * p0.y + nz * p0.z);

        const uint32_t c0 = vert_to_cell[i0];
        const uint32_t c1 = vert_to_cell[i1];
        const uint32_t c2 = vert_to_cell[i2];
        cells[c0].q.AddPlane(nx, ny, nz, d, area);
        if (c1 != c0) cells[c1].q.AddPlane(nx, ny, nz, d, area);
        if (c2 != c0 && c2 != c1) cells[c2].q.AddPlane(nx, ny, nz, d, area);

        const uint32_t e_pairs[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        const Vec3f fn(static_cast<float>(nx), static_cast<float>(ny), static_cast<float>(nz));
        for (int ei = 0; ei < 3; ++ei) {
            const uint32_t ea = e_pairs[ei][0], eb = e_pairs[ei][1];
            if (!isBoundaryEdge(ea, eb)) continue;
            const Vec3f pa(src.positions[ea]);
            const Vec3f pb(src.positions[eb]);
            const Vec3f bcr = Cross3(pb - pa, fn);
            const float blen = Len3(bcr);
            if (blen <= 1e-8f) continue;
            const double bnx = static_cast<double>(bcr.x) / static_cast<double>(blen);
            const double bny = static_cast<double>(bcr.y) / static_cast<double>(blen);
            const double bnz = static_cast<double>(bcr.z) / static_cast<double>(blen);
            const double bd  = -(bnx * pa.x + bny * pa.y + bnz * pa.z);
            const double bw  = 2.0 * area;
            const uint32_t ca = vert_to_cell[ea];
            const uint32_t cb = vert_to_cell[eb];
            cells[ca].q.AddPlane(bnx, bny, bnz, bd, bw);
            if (cb != ca) cells[cb].q.AddPlane(bnx, bny, bnz, bd, bw);
        }
    }

    // Solve optimal representative vertex per voxel cell
    std::vector<FVector3f> cell_pos(cells.size());
    std::vector<FVector3f> cell_norm(cells.size());
    std::vector<FVector2f> cell_uv(cells.size());
    std::vector<FColor>    cell_col(cells.size());

    for (size_t ci = 0; ci < cells.size(); ++ci) {
        const CellAccum& c = cells[ci];
        const float inv_n = 1.f / static_cast<float>(std::max(1u, c.count));
        Vec3f avg_p = c.pos_sum * inv_n;
        Vec3f fallback_p = (c.boundary_count > 0u)
            ? (c.boundary_pos_sum * (1.f / static_cast<float>(c.boundary_count)))
            : avg_p;

        Vec3f opt_p = fallback_p;
        if (c.q.SolveOptimal(opt_p)) {
            // Keep optimal QEM position bounded inside padded cell extent to prevent spikes
            const float pad = cell_size * 0.5f;
            if (opt_p.x < c.cell_min.x - pad || opt_p.x > c.cell_max.x + pad ||
                opt_p.y < c.cell_min.y - pad || opt_p.y > c.cell_max.y + pad ||
                opt_p.z < c.cell_min.z - pad || opt_p.z > c.cell_max.z + pad) {
                opt_p = fallback_p;
            }
        } else {
            opt_p = fallback_p;
        }
        cell_pos[ci] = FVector3f(opt_p.x, opt_p.y, opt_p.z);

        Vec3f n = c.norm_sum;
        float nlen = Len3(n);
        if (nlen > 1e-6f) {
            n = n * (1.f / nlen);
        } else {
            n = Vec3f(0.f, 0.f, 1.f);
        }
        cell_norm[ci] = FVector3f(n.x, n.y, n.z);
        cell_uv[ci]   = FVector2f(c.u_sum * inv_n, c.v_sum * inv_n);
        cell_col[ci]  = FColor(
            static_cast<uint8>(std::clamp(c.r_sum * inv_n + 0.5f, 0.f, 255.f)),
            static_cast<uint8>(std::clamp(c.g_sum * inv_n + 0.5f, 0.f, 255.f)),
            static_cast<uint8>(std::clamp(c.b_sum * inv_n + 0.5f, 0.f, 255.f)),
            static_cast<uint8>(std::clamp(c.a_sum * inv_n + 0.5f, 0.f, 255.f)));
    }

    // Remap triangles, removing degenerate and duplicate faces
    std::unordered_set<TriKey, TriKeyHash> seen_tris;
    seen_tris.reserve(tri_count);
    std::vector<uint32_t> raw_indices;
    raw_indices.reserve(src.indices.size());

    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t c0 = vert_to_cell[src.indices[t * 3 + 0]];
        const uint32_t c1 = vert_to_cell[src.indices[t * 3 + 1]];
        const uint32_t c2 = vert_to_cell[src.indices[t * 3 + 2]];
        if (c0 == c1 || c1 == c2 || c2 == c0) continue;

        uint32_t s0 = c0, s1 = c1, s2 = c2;
        if (s0 > s1) std::swap(s0, s1);
        if (s1 > s2) std::swap(s1, s2);
        if (s0 > s1) std::swap(s0, s1);
        if (!seen_tris.insert(TriKey{s0, s1, s2}).second) continue;

        raw_indices.push_back(c0);
        raw_indices.push_back(c1);
        raw_indices.push_back(c2);
    }

    if (raw_indices.empty()) return false;

    // Compact referenced cells into final vertex list
    std::vector<uint32_t> compact_remap(cells.size(), 0xFFFFFFFFu);
    dst.indices.resize(raw_indices.size());
    for (size_t i = 0; i < raw_indices.size(); ++i) {
        uint32_t cid = raw_indices[i];
        if (compact_remap[cid] == 0xFFFFFFFFu) {
            compact_remap[cid] = static_cast<uint32_t>(dst.positions.size());
            dst.positions.push_back(cell_pos[cid]);
            dst.normals.push_back(cell_norm[cid]);
            dst.uvs.push_back(cell_uv[cid]);
            dst.colors.push_back(cell_col[cid]);
        }
        dst.indices[i] = compact_remap[cid];
    }

    // Measure RMS vertex displacement error introduced by this simplification step
    double err_sq_sum = 0.0;
    for (size_t i = 0; i < src.positions.size(); ++i) {
        const Vec3f orig(src.positions[i]);
        const Vec3f rep(cell_pos[vert_to_cell[i]]);
        err_sq_sum += static_cast<double>(LenSq3(orig - rep));
    }
    dst.measured_error = static_cast<float>(std::sqrt(err_sq_sum / static_cast<double>(src.positions.size())));
    return true;
}

void ComputeSmoothNormals(const std::vector<FVector3f>& positions,
                          const std::vector<uint32_t>& indices,
                          std::vector<FVector3f>& out_normals) {
    out_normals.assign(positions.size(), FVector3f(0.f, 0.f, 0.f));
    const size_t tri_count = indices.size() / 3;
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = indices[t * 3 + 0];
        const uint32_t i1 = indices[t * 3 + 1];
        const uint32_t i2 = indices[t * 3 + 2];
        if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) continue;
        Vec3f fn = Cross3(Vec3f(positions[i1]) - Vec3f(positions[i0]),
                          Vec3f(positions[i2]) - Vec3f(positions[i0]));
        out_normals[i0].X += fn.x; out_normals[i0].Y += fn.y; out_normals[i0].Z += fn.z;
        out_normals[i1].X += fn.x; out_normals[i1].Y += fn.y; out_normals[i1].Z += fn.z;
        out_normals[i2].X += fn.x; out_normals[i2].Y += fn.y; out_normals[i2].Z += fn.z;
    }
    for (FVector3f& n : out_normals) {
        float l = std::sqrt(n.X * n.X + n.Y * n.Y + n.Z * n.Z);
        if (l > 1e-6f) {
            n.X /= l; n.Y /= l; n.Z /= l;
        } else {
            n = FVector3f(0.f, 0.f, 1.f);
        }
    }
}

} // namespace

std::string FVioMeshletMesh::ToStatsJson() const {
    const uint32_t levels = std::max(1u, lod_count);
    std::vector<uint32_t> per_lod_meshlets(levels, 0u);
    std::vector<uint32_t> per_lod_triangles(levels, 0u);

    for (const FVioMeshlet& m : meshlets) {
        if (m.lod_level < levels) {
            per_lod_meshlets[m.lod_level]++;
            per_lod_triangles[m.lod_level] += m.triangle_count;
        }
    }

    std::ostringstream oss;
    oss << "{\"meshlet_mesh_id\":\"" << meshlet_mesh_id.ToString() << "\""
        << ",\"lod_count\":" << lod_count
        << ",\"meshlet_count\":" << meshlets.size()
        << ",\"meshlet_vertex_count\":" << meshlet_vertices.size()
        << ",\"meshlet_triangle_count\":" << (meshlet_triangles.size() / 3)
        << ",\"lod_vertex_count\":" << lod_positions.size()
        << ",\"per_lod_meshlets\":[";
    for (uint32_t i = 0; i < levels; ++i) {
        if (i > 0) oss << ",";
        oss << per_lod_meshlets[i];
    }
    oss << "],\"per_lod_triangles\":[";
    for (uint32_t i = 0; i < levels; ++i) {
        if (i > 0) oss << ",";
        oss << per_lod_triangles[i];
    }
    oss << "]}";
    return oss.str();
}

void BuildMeshlets(const FVector3f* positions,
                   uint32_t vertex_count,
                   const uint32_t* indices,
                   uint32_t index_count,
                   FVioMeshletMesh& out,
                   uint32_t max_verts,
                   uint32_t max_tris,
                   uint16_t lod_level,
                   float lod_error,
                   float parent_error,
                   uint16_t material_index) {
    if (!positions || !indices || vertex_count == 0 || index_count < 3) return;
    if (out.meshlet_mesh_id.IsNil()) {
        out.meshlet_mesh_id = Uuid7::New();
    }

    const uint32_t base_vertex = static_cast<uint32_t>(out.lod_positions.size());
    out.lod_positions.insert(out.lod_positions.end(), positions, positions + vertex_count);

    const uint32_t base_group = static_cast<uint32_t>(out.meshlets.size());
    BuildMeshletsIntoPool(out, base_vertex, vertex_count, indices, index_count,
                          max_verts, max_tris, lod_level, lod_error, parent_error,
                          material_index, base_group);

    out.lod_count = std::max(out.lod_count, static_cast<uint32_t>(lod_level) + 1u);
}

void BuildMeshletLodHierarchy(const FVector3f* positions,
                              const FVector3f* normals,
                              const FVector2f* uvs,
                              uint32_t vertex_count,
                              const uint32_t* indices,
                              uint32_t index_count,
                              FVioMeshletMesh& out,
                              uint32_t max_lods,
                              const FColor* colors,
                              const std::atomic<bool>* cancel_flag) {
    out.meshlets.clear();
    out.groups.clear();
    out.meshlet_vertices.clear();
    out.meshlet_triangles.clear();
    out.lod_positions.clear();
    out.lod_normals.clear();
    out.lod_uvs.clear();
    out.lod_colors.clear();
    out.lod_count = 0;
    if (out.meshlet_mesh_id.IsNil()) {
        out.meshlet_mesh_id = Uuid7::New();
    }

    if (!positions || !indices || vertex_count == 0 || index_count < 3) {
        out.lod_count = 1;
        return;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        out.lod_count = 1;
        return;
    }

    max_lods = std::max(1u, max_lods);

    // Prepare LOD 0 source level
    std::vector<SimplifiedLevel> levels;
    levels.reserve(max_lods);

    SimplifiedLevel lod0;
    lod0.positions.assign(positions, positions + vertex_count);
    lod0.indices.assign(indices, indices + (index_count / 3) * 3);
    if (normals) {
        lod0.normals.assign(normals, normals + vertex_count);
    } else {
        ComputeSmoothNormals(lod0.positions, lod0.indices, lod0.normals);
    }
    if (uvs) {
        lod0.uvs.assign(uvs, uvs + vertex_count);
    } else {
        lod0.uvs.assign(vertex_count, FVector2f(0.f, 0.f));
    }
    if (colors) {
        lod0.colors.assign(colors, colors + vertex_count);
    } else {
        lod0.colors.assign(vertex_count, FColor::White);
    }
    lod0.measured_error = 0.f;
    levels.push_back(std::move(lod0));

    // Iteratively generate simplified LOD 1..max_lods-1 via quadric-guided voxel clustering
    std::vector<float> level_errors;
    level_errors.reserve(max_lods);
    level_errors.push_back(0.f);

    float cumulative_error = 0.f;
    for (uint32_t lod = 1; lod < max_lods; ++lod) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            out = FVioMeshletMesh{};
            return;
        }
        const SimplifiedLevel& prev = levels.back();
        const size_t prev_tris = prev.indices.size() / 3;
        if (prev_tris <= 12) break;

        float avg_edge = ComputeAverageEdgeLength(prev.positions, prev.indices);
        if (avg_edge <= 1e-6f) break;

        float cell_size = avg_edge * 1.85f;
        SimplifiedLevel candidate;
        bool simplified = false;

        for (int attempt = 0; attempt < 4; ++attempt) {
            SimplifiedLevel trial;
            if (SimplifyVoxelQuadric(prev, cell_size, trial)) {
                const size_t trial_tris = trial.indices.size() / 3;
                if (trial_tris > 0 && trial_tris < prev_tris) {
                    candidate = std::move(trial);
                    simplified = true;
                    // Accept once triangle count drops meaningfully (<= 75% of previous LOD)
                    if (trial_tris * 4 <= prev_tris * 3) {
                        break;
                    }
                }
            }
            cell_size *= 1.5f;
        }

        if (!simplified) break;

        // Strictly monotonic conservative geometric error ensures zero-hole DAG cuts and prevents foreground pop-in
        const float step_err = std::max(candidate.measured_error, cell_size * 0.45f);
        cumulative_error = std::max(cumulative_error * 1.35f + 1e-3f, cumulative_error + step_err);
        level_errors.push_back(cumulative_error);
        levels.push_back(std::move(candidate));
    }

    const uint32_t actual_lods = static_cast<uint32_t>(levels.size());
    out.lod_count = actual_lods;

    for (uint32_t lod = 0; lod < actual_lods; ++lod) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            out = FVioMeshletMesh{};
            return;
        }
        const SimplifiedLevel& lv = levels[lod];
        const float lod_err    = level_errors[lod];
        const float parent_err = (lod + 1u < actual_lods) ? level_errors[lod + 1u] : 1e30f;

        const uint32_t base_vertex = static_cast<uint32_t>(out.lod_positions.size());
        out.lod_positions.insert(out.lod_positions.end(), lv.positions.begin(), lv.positions.end());
        out.lod_normals.insert(out.lod_normals.end(), lv.normals.begin(), lv.normals.end());
        out.lod_uvs.insert(out.lod_uvs.end(), lv.uvs.begin(), lv.uvs.end());
        out.lod_colors.insert(out.lod_colors.end(), lv.colors.begin(), lv.colors.end());

        const uint32_t lod_first_meshlet = static_cast<uint32_t>(out.meshlets.size());
        const uint32_t base_group_idx = static_cast<uint32_t>(out.groups.size());
        const uint32_t created = BuildMeshletsIntoPool(
            out,
            base_vertex,
            static_cast<uint32_t>(lv.positions.size()),
            lv.indices.data(),
            static_cast<uint32_t>(lv.indices.size()),
            64u,
            128u,
            static_cast<uint16_t>(lod),
            lod_err,
            parent_err,
            0u,
            base_group_idx,
            cancel_flag);
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            out = FVioMeshletMesh{};
            return;
        }

        // Partition this LOD's Morton-ordered meshlets into spatial cluster groups of 4-8 siblings
        // sharing a tight parent bounding sphere and strictly monotonic LOD error interval.
        constexpr uint32_t kGroupSize = 6u;
        for (uint32_t off = 0u; off < created; off += kGroupSize) {
            const uint32_t gcnt = std::min(kGroupSize, created - off);
            const uint32_t gidx = static_cast<uint32_t>(out.groups.size());
            const uint32_t first_m = lod_first_meshlet + off;

            // Compute tight enclosing sphere over sibling meshlet bounding spheres
            Vec3f gcenter(0.f, 0.f, 0.f);
            for (uint32_t k = 0u; k < gcnt; ++k) {
                const FVioMeshlet& cm = out.meshlets[first_m + k];
                gcenter.x += cm.bound_center[0];
                gcenter.y += cm.bound_center[1];
                gcenter.z += cm.bound_center[2];
            }
            const float inv_g = 1.f / static_cast<float>(std::max(1u, gcnt));
            gcenter = gcenter * inv_g;
            float grad = 0.f;
            for (uint32_t k = 0u; k < gcnt; ++k) {
                FVioMeshlet& cm = out.meshlets[first_m + k];
                cm.group_id = gidx;
                Vec3f c(cm.bound_center[0], cm.bound_center[1], cm.bound_center[2]);
                grad = std::max(grad, Len3(c - gcenter) + cm.bound_radius);
            }
            FVioMeshletGroup grp{};
            grp.parent_bound_center[0] = gcenter.x;
            grp.parent_bound_center[1] = gcenter.y;
            grp.parent_bound_center[2] = gcenter.z;
            grp.parent_bound_radius    = grad;
            grp.group_error            = lod_err;
            grp.parent_error           = parent_err;
            grp.first_meshlet          = first_m;
            grp.meshlet_count          = gcnt;
            out.groups.push_back(grp);
        }
    }
}

void CullMeshlets(const FVioMeshletMesh& mesh,
                  const FTransform& world_xf,
                  const float frustum_planes[6][4],
                  const FVector& camera_pos,
                  float screen_error_threshold_px,
                  float fov_y_rad,
                  float viewport_height_px,
                  std::vector<uint32_t>& out_visible_indices,
                  FVioMeshletCullStats* out_stats) {
    out_visible_indices.clear();
    FVioMeshletCullStats stats{};
    stats.total_meshlets = static_cast<uint32_t>(mesh.meshlets.size());

    if (mesh.meshlets.empty()) {
        if (out_stats) *out_stats = stats;
        return;
    }

    const FVector scale = world_xf.GetScale3D();
    const float max_scale = static_cast<float>(
        FMath::Max3(std::fabs(scale.X), std::fabs(scale.Y), std::fabs(scale.Z)));
    const bool negative_det = (scale.X * scale.Y * scale.Z) < 0.0;

    const float half_fov = std::max(1e-4f, fov_y_rad * 0.5f);
    const float proj_factor = (0.5f * viewport_height_px) / std::tan(half_fov);

    float plane_lens[6];
    for (int p = 0; p < 6; ++p) {
        const float nx = frustum_planes[p][0];
        const float ny = frustum_planes[p][1];
        const float nz = frustum_planes[p][2];
        plane_lens[p] = std::sqrt(nx * nx + ny * ny + nz * nz);
    }

    out_visible_indices.reserve(mesh.meshlets.size());

    for (uint32_t i = 0; i < stats.total_meshlets; ++i) {
        const FVioMeshlet& m = mesh.meshlets[i];

        const FVector local_center(m.bound_center[0], m.bound_center[1], m.bound_center[2]);
        const FVector world_center = world_xf.TransformPosition(local_center);
        const float world_radius   = m.bound_radius * max_scale;

        const FVector cam_to_center = world_center - camera_pos;
        const float dist_to_center  = static_cast<float>(cam_to_center.Size());
        const float effective_dist  = std::max(1e-3f, dist_to_center - world_radius);

        // 1. Screen-space LOD DAG cut: projected(lod_error) <= threshold < projected(parent_error)
        const float proj_lod = (m.lod_error <= 0.f) ? 0.f
            : (m.lod_error >= 1e29f ? 1e30f : (m.lod_error * max_scale / effective_dist) * proj_factor);
        const float proj_parent = (m.parent_error <= 0.f) ? 0.f
            : (m.parent_error >= 1e29f ? 1e30f : (m.parent_error * max_scale / effective_dist) * proj_factor);

        if (!(proj_lod <= screen_error_threshold_px && screen_error_threshold_px < proj_parent)) {
            stats.lod_culled++;
            continue;
        }

        // 2. World-space 6-plane frustum sphere test (inward-pointing planes: n.p + d >= -r)
        bool in_frustum = true;
        const float wcx = static_cast<float>(world_center.X);
        const float wcy = static_cast<float>(world_center.Y);
        const float wcz = static_cast<float>(world_center.Z);
        for (int p = 0; p < 6; ++p) {
            const float signed_dist = frustum_planes[p][0] * wcx
                                    + frustum_planes[p][1] * wcy
                                    + frustum_planes[p][2] * wcz
                                    + frustum_planes[p][3];
            if (signed_dist < -world_radius * plane_lens[p]) {
                in_frustum = false;
                break;
            }
        }
        if (!in_frustum) {
            stats.frustum_culled++;
            continue;
        }

        // 3. Conservative normal-cone backface culling
        if (m.cone_cutoff < 1.0f && dist_to_center > world_radius && dist_to_center > 1e-5f) {
            const FVector inv_scaled_axis(
                std::fabs(scale.X) > 1e-6 ? (m.cone_axis[0] / scale.X) : m.cone_axis[0],
                std::fabs(scale.Y) > 1e-6 ? (m.cone_axis[1] / scale.Y) : m.cone_axis[1],
                std::fabs(scale.Z) > 1e-6 ? (m.cone_axis[2] / scale.Z) : m.cone_axis[2]);
            FVector world_axis = world_xf.GetRotation().RotateVector(inv_scaled_axis).GetSafeNormal();
            if (negative_det) {
                world_axis = -world_axis;
            }
            const FVector view_dir = cam_to_center / static_cast<double>(dist_to_center);
            const float ndotv = static_cast<float>(FVector::DotProduct(view_dir, world_axis));
            if (ndotv >= m.cone_cutoff + (world_radius / dist_to_center)) {
                stats.cone_culled++;
                continue;
            }
        }

        out_visible_indices.push_back(i);
        stats.visible_meshlets++;
    }

    if (out_stats) *out_stats = stats;
}

bool SerializeMeshletMesh(const FVioMeshletMesh& in, std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    if (in.meshlets.empty() || in.lod_positions.empty()) return false;
    const FVioMeshletBuildSettings def_settings{};
    const uint32_t hdr[14] = {
        kVioMeshletFormatMagic,   // "MLT4" (invalidates legacy "MLT3" prefix-keyed entries)
        kVioMeshletFormatVersion, // 4
        def_settings.max_verts,
        def_settings.max_tris,
        def_settings.group_size,
        in.lod_count,
        static_cast<uint32_t>(in.meshlets.size()),
        static_cast<uint32_t>(in.meshlet_vertices.size()),
        static_cast<uint32_t>(in.meshlet_triangles.size()),
        static_cast<uint32_t>(in.lod_positions.size()),
        static_cast<uint32_t>(in.lod_normals.size()),
        static_cast<uint32_t>(in.lod_uvs.size()),
        static_cast<uint32_t>(in.lod_colors.size()),
        static_cast<uint32_t>(in.groups.size()),
    };
    const uint64_t total64 = static_cast<uint64_t>(sizeof(hdr))
        + static_cast<uint64_t>(in.meshlets.size()) * sizeof(FVioMeshlet)
        + static_cast<uint64_t>(in.meshlet_vertices.size()) * sizeof(uint32_t)
        + static_cast<uint64_t>(in.meshlet_triangles.size()) * sizeof(uint8_t)
        + static_cast<uint64_t>(in.lod_positions.size()) * sizeof(FVector3f)
        + static_cast<uint64_t>(in.lod_normals.size()) * sizeof(FVector3f)
        + static_cast<uint64_t>(in.lod_uvs.size()) * sizeof(FVector2f)
        + static_cast<uint64_t>(in.lod_colors.size()) * sizeof(FColor)
        + static_cast<uint64_t>(in.groups.size()) * sizeof(FVioMeshletGroup);
    if (total64 > (512ULL * 1024ULL * 1024ULL)) return false;
    const size_t total = static_cast<size_t>(total64);
    out_blob.resize(total);
    size_t off = 0;
    auto push = [&](const void* ptr, size_t bytes) {
        if (bytes > 0) {
            std::memcpy(out_blob.data() + off, ptr, bytes);
            off += bytes;
        }
    };
    push(hdr, sizeof(hdr));
    push(in.meshlets.data(), in.meshlets.size() * sizeof(FVioMeshlet));
    push(in.meshlet_vertices.data(), in.meshlet_vertices.size() * sizeof(uint32_t));
    push(in.meshlet_triangles.data(), in.meshlet_triangles.size() * sizeof(uint8_t));
    push(in.lod_positions.data(), in.lod_positions.size() * sizeof(FVector3f));
    push(in.lod_normals.data(), in.lod_normals.size() * sizeof(FVector3f));
    push(in.lod_uvs.data(), in.lod_uvs.size() * sizeof(FVector2f));
    push(in.lod_colors.data(), in.lod_colors.size() * sizeof(FColor));
    push(in.groups.data(), in.groups.size() * sizeof(FVioMeshletGroup));
    return off == total;
}

bool ValidateMeshletBlobHeader(const uint8_t* data, size_t size) {
    if (!data || size < 14u * sizeof(uint32_t)) return false;
    uint32_t hdr[14]{};
    std::memcpy(hdr, data, sizeof(hdr));
    if (hdr[0] != kVioMeshletFormatMagic || hdr[1] != kVioMeshletFormatVersion ||
        hdr[6] == 0u || hdr[9] == 0u) {
        return false;
    }
    const uint64_t expected64 = static_cast<uint64_t>(sizeof(hdr))
        + static_cast<uint64_t>(hdr[6]) * sizeof(FVioMeshlet)
        + static_cast<uint64_t>(hdr[7]) * sizeof(uint32_t)
        + static_cast<uint64_t>(hdr[8]) * sizeof(uint8_t)
        + static_cast<uint64_t>(hdr[9]) * sizeof(FVector3f)
        + static_cast<uint64_t>(hdr[10]) * sizeof(FVector3f)
        + static_cast<uint64_t>(hdr[11]) * sizeof(FVector2f)
        + static_cast<uint64_t>(hdr[12]) * sizeof(FColor)
        + static_cast<uint64_t>(hdr[13]) * sizeof(FVioMeshletGroup);
    return expected64 == static_cast<uint64_t>(size);
}

bool DeserializeMeshletMesh(const uint8_t* data, size_t size, FVioMeshletMesh& out) {
    if (!data || size < 14u * sizeof(uint32_t)) return false;
    uint32_t hdr[14]{};
    std::memcpy(hdr, data, sizeof(hdr));
    if (hdr[0] != kVioMeshletFormatMagic || hdr[1] != kVioMeshletFormatVersion ||
        hdr[6] == 0u || hdr[9] == 0u) {
        return false;
    }
    const uint64_t expected64 = static_cast<uint64_t>(sizeof(hdr))
        + static_cast<uint64_t>(hdr[6]) * sizeof(FVioMeshlet)
        + static_cast<uint64_t>(hdr[7]) * sizeof(uint32_t)
        + static_cast<uint64_t>(hdr[8]) * sizeof(uint8_t)
        + static_cast<uint64_t>(hdr[9]) * sizeof(FVector3f)
        + static_cast<uint64_t>(hdr[10]) * sizeof(FVector3f)
        + static_cast<uint64_t>(hdr[11]) * sizeof(FVector2f)
        + static_cast<uint64_t>(hdr[12]) * sizeof(FColor)
        + static_cast<uint64_t>(hdr[13]) * sizeof(FVioMeshletGroup);
    if (expected64 != static_cast<uint64_t>(size)) return false;

    FVioMeshletMesh tmp{};
    tmp.lod_count = std::max(1u, hdr[5]);
    tmp.meshlets.resize(hdr[6]);
    tmp.meshlet_vertices.resize(hdr[7]);
    tmp.meshlet_triangles.resize(hdr[8]);
    tmp.lod_positions.resize(hdr[9]);
    tmp.lod_normals.resize(hdr[10]);
    tmp.lod_uvs.resize(hdr[11]);
    tmp.lod_colors.resize(hdr[12]);
    tmp.groups.resize(hdr[13]);
    size_t off = sizeof(hdr);
    auto pull = [&](void* ptr, size_t bytes) {
        if (bytes > 0) {
            std::memcpy(ptr, data + off, bytes);
            off += bytes;
        }
    };
    pull(tmp.meshlets.data(), tmp.meshlets.size() * sizeof(FVioMeshlet));
    pull(tmp.meshlet_vertices.data(), tmp.meshlet_vertices.size() * sizeof(uint32_t));
    pull(tmp.meshlet_triangles.data(), tmp.meshlet_triangles.size() * sizeof(uint8_t));
    pull(tmp.lod_positions.data(), tmp.lod_positions.size() * sizeof(FVector3f));
    pull(tmp.lod_normals.data(), tmp.lod_normals.size() * sizeof(FVector3f));
    pull(tmp.lod_uvs.data(), tmp.lod_uvs.size() * sizeof(FVector2f));
    pull(tmp.lod_colors.data(), tmp.lod_colors.size() * sizeof(FColor));
    pull(tmp.groups.data(), tmp.groups.size() * sizeof(FVioMeshletGroup));
    if (off != size) return false;

    // Validate index ranges so a malformed/corrupt entry cannot cause out-of-bounds GPU reads
    const size_t mv_sz = tmp.meshlet_vertices.size();
    const size_t mt_sz = tmp.meshlet_triangles.size();
    const size_t ml_sz = tmp.meshlets.size();
    for (const FVioMeshlet& m : tmp.meshlets) {
        if (static_cast<uint64_t>(m.vertex_offset) + static_cast<uint64_t>(m.vertex_count) > mv_sz) return false;
        if (static_cast<uint64_t>(m.triangle_offset) + static_cast<uint64_t>(m.triangle_count) * 3ULL > mt_sz) return false;
    }
    for (const FVioMeshletGroup& g : tmp.groups) {
        if (static_cast<uint64_t>(g.first_meshlet) + static_cast<uint64_t>(g.meshlet_count) > ml_sz) return false;
    }
    out = std::move(tmp);
    return true;
}

namespace {

struct SpatialCellKey64 {
    int64_t x = 0, y = 0, z = 0;
    bool operator==(const SpatialCellKey64& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct SpatialCellKey64Hash {
    size_t operator()(const SpatialCellKey64& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL
                   ^ static_cast<uint64_t>(k.y) * 19349663ULL
                   ^ static_cast<uint64_t>(k.z) * 83492791ULL;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

struct MatVoxelKey {
    uint32_t material_slot = 0;
    int32_t  x = 0, y = 0, z = 0;
    int8_t   nx = 0, ny = 0, nz = 0;
    bool operator==(const MatVoxelKey& o) const {
        return material_slot == o.material_slot &&
               x == o.x && y == o.y && z == o.z &&
               nx == o.nx && ny == o.ny && nz == o.nz;
    }
};

struct MatVoxelKeyHash {
    size_t operator()(const MatVoxelKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.material_slot) * 0x9E3779B185EBCA87ULL
                   ^ static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ULL
                   ^ static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ULL
                   ^ static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ULL;
        uint64_t nh = (static_cast<uint64_t>(static_cast<uint8_t>(k.nx)) << 16)
                    | (static_cast<uint64_t>(static_cast<uint8_t>(k.ny)) << 8)
                    | static_cast<uint64_t>(static_cast<uint8_t>(k.nz));
        return static_cast<size_t>(h ^ (nh * 0xC2B2AE3D27D4EB4FULL));
    }
};

struct MatTriKey {
    uint32_t mat = 0;
    uint32_t a = 0, b = 0, c = 0;
    bool operator==(const MatTriKey& o) const {
        return mat == o.mat && a == o.a && b == o.b && c == o.c;
    }
};

struct MatTriKeyHash {
    size_t operator()(const MatTriKey& t) const noexcept {
        uint64_t h = static_cast<uint64_t>(t.mat) * 0x517CC1B727220A95ULL
                   ^ static_cast<uint64_t>(t.a) * 0x9E3779B185EBCA87ULL
                   ^ static_cast<uint64_t>(t.b) * 0xC2B2AE3D27D4EB4FULL
                   ^ static_cast<uint64_t>(t.c) * 0x165667B19E3779F9ULL;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

struct MultiMatLevel {
    std::vector<FVector3f> positions;
    std::vector<FVector3f> normals;
    std::vector<FVector2f> uvs;
    std::vector<FColor>    colors;
    std::vector<uint8_t>   is_seam;
    std::vector<uint32_t>  vert_material_slot;
    std::vector<uint32_t>  tri_indices;
    std::vector<uint32_t>  tri_materials;
    float                  measured_error = 0.f;
};

bool SimplifyMultiMaterialSeamPinned(const MultiMatLevel& src, float cell_size, MultiMatLevel& dst) {
    dst = MultiMatLevel{};
    if (src.positions.empty() || src.tri_indices.size() < 3 || cell_size <= 1e-6f) {
        return false;
    }

    Vec3f bmin(src.positions[0]);
    for (const FVector3f& p : src.positions) {
        bmin.x = std::min(bmin.x, p.X);
        bmin.y = std::min(bmin.y, p.Y);
        bmin.z = std::min(bmin.z, p.Z);
    }

    const float inv_cell = 1.f / cell_size;

    struct CellAccum {
        bool     pinned        = false;
        uint32_t material_slot = 0;
        FVector3f exact_pos    = FVector3f(0.f, 0.f, 0.f);
        FVector3f exact_norm   = FVector3f(0.f, 0.f, 1.f);
        FVector2f exact_uv     = FVector2f(0.f, 0.f);
        FColor    exact_col    = FColor::White;

        Quadric  q;
        Vec3f    pos_sum{0.f, 0.f, 0.f};
        Vec3f    norm_sum{0.f, 0.f, 0.f};
        float    u_sum = 0.f;
        float    v_sum = 0.f;
        float    r_sum = 0.f;
        float    g_sum = 0.f;
        float    b_sum = 0.f;
        float    a_sum = 0.f;
        uint32_t count = 0;
        Vec3f    cell_min{std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max()};
        Vec3f    cell_max{-std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max()};
    };

    std::unordered_map<MatVoxelKey, uint32_t, MatVoxelKeyHash> interior_cell_map;
    interior_cell_map.reserve(src.positions.size());
    std::vector<CellAccum> cells;
    cells.reserve(src.positions.size());
    std::vector<uint32_t> vert_to_cell(src.positions.size(), 0u);

    for (size_t i = 0; i < src.positions.size(); ++i) {
        if (src.is_seam[i] != 0u) {
            // Strictly isolate every pinned seam/boundary vertex in its own singleton cell
            // so it can never move or collapse into another vertex across any LOD level.
            const uint32_t cid = static_cast<uint32_t>(cells.size());
            CellAccum c{};
            c.pinned        = true;
            c.material_slot = src.vert_material_slot[i];
            c.exact_pos     = src.positions[i];
            c.exact_norm    = src.normals[i];
            c.exact_uv      = src.uvs[i];
            c.exact_col     = src.colors[i];
            c.count         = 1u;
            cells.push_back(c);
            vert_to_cell[i] = cid;
            continue;
        }

        const Vec3f p(src.positions[i]);
        const Vec3f n(src.normals[i]);
        MatVoxelKey key{
            src.vert_material_slot[i],
            static_cast<int32_t>(std::floor((p.x - bmin.x) * inv_cell)),
            static_cast<int32_t>(std::floor((p.y - bmin.y) * inv_cell)),
            static_cast<int32_t>(std::floor((p.z - bmin.z) * inv_cell)),
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(n.x * 2.0f)), -2, 2)),
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(n.y * 2.0f)), -2, 2)),
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(n.z * 2.0f)), -2, 2))
        };

        auto it = interior_cell_map.find(key);
        uint32_t cid = 0;
        if (it == interior_cell_map.end()) {
            cid = static_cast<uint32_t>(cells.size());
            interior_cell_map.emplace(key, cid);
            CellAccum c{};
            c.pinned        = false;
            c.material_slot = src.vert_material_slot[i];
            cells.push_back(c);
        } else {
            cid = it->second;
        }

        vert_to_cell[i] = cid;
        CellAccum& c = cells[cid];
        c.pos_sum += p;
        c.norm_sum += n;
        c.u_sum += src.uvs[i].X;
        c.v_sum += src.uvs[i].Y;
        c.r_sum += static_cast<float>(src.colors[i].R);
        c.g_sum += static_cast<float>(src.colors[i].G);
        c.b_sum += static_cast<float>(src.colors[i].B);
        c.a_sum += static_cast<float>(src.colors[i].A);
        c.count++;
        c.cell_min.x = std::min(c.cell_min.x, p.x);
        c.cell_min.y = std::min(c.cell_min.y, p.y);
        c.cell_min.z = std::min(c.cell_min.z, p.z);
        c.cell_max.x = std::max(c.cell_max.x, p.x);
        c.cell_max.y = std::max(c.cell_max.y, p.y);
        c.cell_max.z = std::max(c.cell_max.z, p.z);
    }

    // Accumulate area-weighted triangle plane quadrics into unpinned interior cells
    const size_t tri_count = src.tri_materials.size();
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = src.tri_indices[t * 3 + 0];
        const uint32_t i1 = src.tri_indices[t * 3 + 1];
        const uint32_t i2 = src.tri_indices[t * 3 + 2];
        const Vec3f p0(src.positions[i0]);
        const Vec3f p1(src.positions[i1]);
        const Vec3f p2(src.positions[i2]);
        Vec3f cr = Cross3(p1 - p0, p2 - p0);
        const float len = Len3(cr);
        if (len <= 1e-8f) continue;

        const double area = 0.5 * static_cast<double>(len);
        const double nx = static_cast<double>(cr.x) / static_cast<double>(len);
        const double ny = static_cast<double>(cr.y) / static_cast<double>(len);
        const double nz = static_cast<double>(cr.z) / static_cast<double>(len);
        const double d  = -(nx * p0.x + ny * p0.y + nz * p0.z);

        const uint32_t c0 = vert_to_cell[i0];
        const uint32_t c1 = vert_to_cell[i1];
        const uint32_t c2 = vert_to_cell[i2];
        if (!cells[c0].pinned) cells[c0].q.AddPlane(nx, ny, nz, d, area);
        if (c1 != c0 && !cells[c1].pinned) cells[c1].q.AddPlane(nx, ny, nz, d, area);
        if (c2 != c0 && c2 != c1 && !cells[c2].pinned) cells[c2].q.AddPlane(nx, ny, nz, d, area);
    }

    // Solve representative vertices (exact bit-identical preservation for pinned seam cells)
    std::vector<FVector3f> cell_pos(cells.size());
    std::vector<FVector3f> cell_norm(cells.size());
    std::vector<FVector2f> cell_uv(cells.size());
    std::vector<FColor>    cell_col(cells.size());

    for (size_t ci = 0; ci < cells.size(); ++ci) {
        const CellAccum& c = cells[ci];
        if (c.pinned) {
            cell_pos[ci]  = c.exact_pos;
            cell_norm[ci] = c.exact_norm;
            cell_uv[ci]   = c.exact_uv;
            cell_col[ci]  = c.exact_col;
            continue;
        }

        const float inv_n = 1.f / static_cast<float>(std::max(1u, c.count));
        Vec3f avg_p = c.pos_sum * inv_n;
        Vec3f opt_p = avg_p;
        if (c.q.SolveOptimal(opt_p)) {
            const float pad = cell_size * 0.5f;
            if (opt_p.x < c.cell_min.x - pad || opt_p.x > c.cell_max.x + pad ||
                opt_p.y < c.cell_min.y - pad || opt_p.y > c.cell_max.y + pad ||
                opt_p.z < c.cell_min.z - pad || opt_p.z > c.cell_max.z + pad) {
                opt_p = avg_p;
            }
        } else {
            opt_p = avg_p;
        }
        cell_pos[ci] = FVector3f(opt_p.x, opt_p.y, opt_p.z);

        Vec3f n = c.norm_sum;
        const float nlen = Len3(n);
        if (nlen > 1e-6f) {
            n = n * (1.f / nlen);
        } else {
            n = Vec3f(0.f, 0.f, 1.f);
        }
        cell_norm[ci] = FVector3f(n.x, n.y, n.z);
        cell_uv[ci]   = FVector2f(c.u_sum * inv_n, c.v_sum * inv_n);
        cell_col[ci]  = FColor(
            static_cast<uint8>(std::clamp(c.r_sum * inv_n + 0.5f, 0.f, 255.f)),
            static_cast<uint8>(std::clamp(c.g_sum * inv_n + 0.5f, 0.f, 255.f)),
            static_cast<uint8>(std::clamp(c.b_sum * inv_n + 0.5f, 0.f, 255.f)),
            static_cast<uint8>(std::clamp(c.a_sum * inv_n + 0.5f, 0.f, 255.f)));
    }

    // Remap triangles while strictly preserving material slot ownership and removing degenerates/dups
    std::unordered_set<MatTriKey, MatTriKeyHash> seen_tris;
    seen_tris.reserve(tri_count);
    std::vector<uint32_t> raw_indices;
    std::vector<uint32_t> raw_materials;
    raw_indices.reserve(src.tri_indices.size());
    raw_materials.reserve(tri_count);

    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t c0 = vert_to_cell[src.tri_indices[t * 3 + 0]];
        const uint32_t c1 = vert_to_cell[src.tri_indices[t * 3 + 1]];
        const uint32_t c2 = vert_to_cell[src.tri_indices[t * 3 + 2]];
        if (c0 == c1 || c1 == c2 || c2 == c0) continue;

        const uint32_t mat = src.tri_materials[t];
        uint32_t s0 = c0, s1 = c1, s2 = c2;
        if (s0 > s1) std::swap(s0, s1);
        if (s1 > s2) std::swap(s1, s2);
        if (s0 > s1) std::swap(s0, s1);
        if (!seen_tris.insert(MatTriKey{mat, s0, s1, s2}).second) continue;

        raw_indices.push_back(c0);
        raw_indices.push_back(c1);
        raw_indices.push_back(c2);
        raw_materials.push_back(mat);
    }

    if (raw_materials.empty()) return false;

    // Compact referenced cells into final destination vertex buffers
    std::vector<uint32_t> compact_remap(cells.size(), 0xFFFFFFFFu);
    dst.tri_indices.resize(raw_indices.size());
    dst.tri_materials = std::move(raw_materials);

    for (size_t i = 0; i < raw_indices.size(); ++i) {
        const uint32_t cid = raw_indices[i];
        if (compact_remap[cid] == 0xFFFFFFFFu) {
            compact_remap[cid] = static_cast<uint32_t>(dst.positions.size());
            dst.positions.push_back(cell_pos[cid]);
            dst.normals.push_back(cell_norm[cid]);
            dst.uvs.push_back(cell_uv[cid]);
            dst.colors.push_back(cell_col[cid]);
            dst.is_seam.push_back(cells[cid].pinned ? 1u : 0u);
            dst.vert_material_slot.push_back(cells[cid].material_slot);
        }
        dst.tri_indices[i] = compact_remap[cid];
    }

    double err_sq_sum = 0.0;
    for (size_t i = 0; i < src.positions.size(); ++i) {
        const Vec3f orig(src.positions[i]);
        const Vec3f rep(cell_pos[vert_to_cell[i]]);
        err_sq_sum += static_cast<double>(LenSq3(orig - rep));
    }
    dst.measured_error = static_cast<float>(std::sqrt(err_sq_sum / static_cast<double>(src.positions.size())));
    return true;
}

} // namespace

VioMeshletHierarchy BuildMultiMaterialMeshletLodHierarchy(
    const std::vector<GpuVertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<VioMeshletMaterialSection>& sections,
    uint32_t max_lod_levels,
    const std::atomic<bool>* cancel_flag) {
    VioMeshletHierarchy out;
    out.lod_count = 1u;

    if (vertices.empty() || indices.size() < 3u) {
        out.sections = sections;
        out.material_section_count = static_cast<uint32_t>(sections.size());
        return out;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return out;
    }

    max_lod_levels = std::max(1u, max_lod_levels);

    std::vector<VioMeshletMaterialSection> active_sections = sections;
    if (active_sections.empty()) {
        VioMeshletMaterialSection def_sec{};
        def_sec.material_slot = 0u;
        def_sec.first_index   = 0u;
        def_sec.index_count   = static_cast<uint32_t>((indices.size() / 3u) * 3u);
        active_sections.push_back(def_sec);
    }
    out.sections = active_sections;
    out.material_section_count = static_cast<uint32_t>(active_sections.size());

    const uint32_t vertex_count = static_cast<uint32_t>(vertices.size());

    // Unpack GpuVertex attributes into LOD 0 buffers
    MultiMatLevel lod0;
    lod0.positions.resize(vertex_count);
    lod0.normals.resize(vertex_count);
    lod0.uvs.resize(vertex_count);
    lod0.colors.resize(vertex_count);
    lod0.is_seam.assign(vertex_count, 0u);
    lod0.vert_material_slot.assign(vertex_count, 0u);

    bool any_missing_normal = false;
    for (uint32_t i = 0; i < vertex_count; ++i) {
        const GpuVertex& gv = vertices[i];
        lod0.positions[i] = FVector3f(gv.pos[0], gv.pos[1], gv.pos[2]);
        const float nx = UnpackSNorm16(gv.normal[0]);
        const float ny = UnpackSNorm16(gv.normal[1]);
        const float nz = UnpackSNorm16(gv.normal[2]);
        const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nlen > 1e-4f) {
            lod0.normals[i] = FVector3f(nx / nlen, ny / nlen, nz / nlen);
        } else {
            lod0.normals[i] = FVector3f(0.f, 0.f, 0.f);
            any_missing_normal = true;
        }
        lod0.uvs[i]    = FVector2f(gv.u, gv.v);
        lod0.colors[i] = FColor(gv.color[0], gv.color[1], gv.color[2], gv.color[3]);
    }

    // Collect valid triangles tagged with material_slot and preserve section slot ordering
    std::vector<uint32_t> ordered_slots;
    std::unordered_set<uint32_t> seen_slots;
    std::vector<uint8_t>  vert_used(vertex_count, 0u);
    std::vector<uint32_t> vert_first_mat(vertex_count, 0xFFFFFFFFu);
    std::vector<uint8_t>  vert_multi_mat(vertex_count, 0u);
    std::unordered_map<uint64_t, uint32_t> edge_counts;
    edge_counts.reserve(indices.size());

    auto make_edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        const uint32_t lo = std::min(a, b);
        const uint32_t hi = std::max(a, b);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };

    for (const VioMeshletMaterialSection& sec : active_sections) {
        if (seen_slots.insert(sec.material_slot).second) {
            ordered_slots.push_back(sec.material_slot);
        }
        if (sec.first_index >= indices.size() || sec.index_count < 3u) continue;
        const size_t avail = std::min(static_cast<size_t>(sec.index_count),
                                      indices.size() - static_cast<size_t>(sec.first_index));
        const size_t tri_cnt = avail / 3u;
        for (size_t t = 0; t < tri_cnt; ++t) {
            const uint32_t i0 = indices[sec.first_index + t * 3u + 0u];
            const uint32_t i1 = indices[sec.first_index + t * 3u + 1u];
            const uint32_t i2 = indices[sec.first_index + t * 3u + 2u];
            if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count) continue;
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;

            lod0.tri_indices.push_back(i0);
            lod0.tri_indices.push_back(i1);
            lod0.tri_indices.push_back(i2);
            lod0.tri_materials.push_back(sec.material_slot);

            const uint32_t tv[3] = {i0, i1, i2};
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = tv[k];
                if (!vert_used[v]) {
                    vert_used[v] = 1u;
                    vert_first_mat[v] = sec.material_slot;
                    lod0.vert_material_slot[v] = sec.material_slot;
                } else if (vert_first_mat[v] != sec.material_slot) {
                    vert_multi_mat[v] = 1u;
                }
            }

            edge_counts[make_edge_key(i0, i1)]++;
            edge_counts[make_edge_key(i1, i2)]++;
            edge_counts[make_edge_key(i2, i0)]++;
        }
    }

    if (lod0.tri_materials.empty()) {
        return out;
    }

    if (any_missing_normal) {
        std::vector<FVector3f> smooth_normals;
        ComputeSmoothNormals(lod0.positions, lod0.tri_indices, smooth_normals);
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const FVector3f& n = lod0.normals[i];
            if (n.X * n.X + n.Y * n.Y + n.Z * n.Z < 1e-6f) {
                lod0.normals[i] = smooth_normals[i];
            }
        }
    }

    // 1. Seam rule A: vertices shared between 2+ distinct material_slots
    for (uint32_t v = 0; v < vertex_count; ++v) {
        if (vert_multi_mat[v]) {
            lod0.is_seam[v] = 1u;
        }
    }

    // 2. Seam rule B: open mesh boundary edges used by only 1 triangle
    for (const auto& kv : edge_counts) {
        if (kv.second == 1u) {
            const uint32_t u = static_cast<uint32_t>(kv.first >> 32);
            const uint32_t w = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
            lod0.is_seam[u] = 1u;
            lod0.is_seam[w] = 1u;
        }
    }

    // 3. Seam rule C: spatial position-matched vertices across material boundaries within 1e-4
    constexpr float kSeamMatchEps   = 1e-4f;
    constexpr float kSeamMatchEpsSq = 1.0001e-8f;
    constexpr double kInvSeamEps    = 10000.0;

    std::unordered_map<SpatialCellKey64, std::vector<uint32_t>, SpatialCellKey64Hash> spatial_cells;
    spatial_cells.reserve(vertex_count);
    for (uint32_t v = 0; v < vertex_count; ++v) {
        if (!vert_used[v]) continue;
        const FVector3f& p = lod0.positions[v];
        SpatialCellKey64 ck{
            static_cast<int64_t>(std::floor(static_cast<double>(p.X) * kInvSeamEps)),
            static_cast<int64_t>(std::floor(static_cast<double>(p.Y) * kInvSeamEps)),
            static_cast<int64_t>(std::floor(static_cast<double>(p.Z) * kInvSeamEps))
        };
        spatial_cells[ck].push_back(v);
    }

    for (uint32_t v = 0; v < vertex_count; ++v) {
        if (!vert_used[v]) continue;
        const Vec3f pv(lod0.positions[v]);
        const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(pv.x) * kInvSeamEps));
        const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(pv.y) * kInvSeamEps));
        const int64_t cz = static_cast<int64_t>(std::floor(static_cast<double>(pv.z) * kInvSeamEps));

        for (int64_t dz = -1; dz <= 1; ++dz) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    auto it = spatial_cells.find(SpatialCellKey64{cx + dx, cy + dy, cz + dz});
                    if (it == spatial_cells.end()) continue;
                    for (uint32_t u : it->second) {
                        if (u <= v) continue;
                        if (LenSq3(pv - Vec3f(lod0.positions[u])) <= kSeamMatchEpsSq) {
                            const bool cross_mat = (vert_multi_mat[v] != 0u) ||
                                                   (vert_multi_mat[u] != 0u) ||
                                                   (vert_first_mat[v] != vert_first_mat[u]);
                            if (cross_mat) {
                                lod0.is_seam[v] = 1u;
                                lod0.is_seam[u] = 1u;
                            }
                        }
                    }
                }
            }
        }
    }
    (void)kSeamMatchEps;

    // Record exact pinned seam vertices & positions from LOD 0
    for (uint32_t v = 0; v < vertex_count; ++v) {
        if (lod0.is_seam[v] != 0u) {
            out.pinned_seam_vertex_indices.push_back(v);
            out.seam_vertex_positions.push_back(lod0.positions[v]);
        }
    }
    out.seam_vertices_pinned = static_cast<uint32_t>(out.pinned_seam_vertex_indices.size());

    // Iteratively generate simplified seam-pinned LOD levels 1..max_lod_levels-1
    std::vector<MultiMatLevel> levels;
    levels.reserve(max_lod_levels);
    levels.push_back(std::move(lod0));

    std::vector<float> level_errors;
    level_errors.reserve(max_lod_levels);
    level_errors.push_back(0.f);

    float cumulative_error = 0.f;
    for (uint32_t lod = 1; lod < max_lod_levels; ++lod) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return VioMeshletHierarchy{};
        }
        const MultiMatLevel& prev = levels.back();
        const size_t prev_tris = prev.tri_materials.size();
        if (prev_tris <= 4u) break;

        const float avg_edge = ComputeAverageEdgeLength(prev.positions, prev.tri_indices);
        if (avg_edge <= 1e-6f) break;

        float cell_size = avg_edge * 1.85f;
        MultiMatLevel candidate;
        bool simplified = false;

        for (int attempt = 0; attempt < 5; ++attempt) {
            MultiMatLevel trial;
            if (SimplifyMultiMaterialSeamPinned(prev, cell_size, trial)) {
                const size_t trial_tris = trial.tri_materials.size();
                if (trial_tris > 0u && trial_tris < prev_tris) {
                    candidate = std::move(trial);
                    simplified = true;
                    if (trial_tris * 4u <= prev_tris * 3u) {
                        break;
                    }
                }
            }
            cell_size *= 1.6f;
        }

        if (!simplified) break;

        const float step_err = std::max(candidate.measured_error, cell_size * 0.45f);
        cumulative_error = std::max(cumulative_error * 1.35f + 1e-3f, cumulative_error + step_err);
        level_errors.push_back(cumulative_error);
        levels.push_back(std::move(candidate));
    }

    const uint32_t actual_lods = static_cast<uint32_t>(levels.size());
    out.lod_count = actual_lods;
    out.gpu_mesh.lod_count = actual_lods;

    // Build per-LOD, per-material-slot meshlets and populate both CPU VioMeshlet and GPU FVioMeshletMesh
    for (uint32_t lod = 0; lod < actual_lods; ++lod) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return VioMeshletHierarchy{};
        }
        const MultiMatLevel& lv = levels[lod];
        const float lod_err     = level_errors[lod];
        const float parent_err  = (lod + 1u < actual_lods) ? level_errors[lod + 1u] : 1e30f;

        const uint32_t base_vertex = static_cast<uint32_t>(out.gpu_mesh.lod_positions.size());
        out.gpu_mesh.lod_positions.insert(out.gpu_mesh.lod_positions.end(), lv.positions.begin(), lv.positions.end());
        out.gpu_mesh.lod_normals.insert(out.gpu_mesh.lod_normals.end(), lv.normals.begin(), lv.normals.end());
        out.gpu_mesh.lod_uvs.insert(out.gpu_mesh.lod_uvs.end(), lv.uvs.begin(), lv.uvs.end());
        out.gpu_mesh.lod_colors.insert(out.gpu_mesh.lod_colors.end(), lv.colors.begin(), lv.colors.end());

        // Partition this LOD's triangles by material_slot
        std::unordered_map<uint32_t, std::vector<uint32_t>> per_mat_indices;
        per_mat_indices.reserve(ordered_slots.size());
        for (size_t t = 0; t < lv.tri_materials.size(); ++t) {
            auto& dst_idx = per_mat_indices[lv.tri_materials[t]];
            dst_idx.push_back(lv.tri_indices[t * 3u + 0u]);
            dst_idx.push_back(lv.tri_indices[t * 3u + 1u]);
            dst_idx.push_back(lv.tri_indices[t * 3u + 2u]);
        }

        for (uint32_t mat_slot : ordered_slots) {
            auto it = per_mat_indices.find(mat_slot);
            if (it == per_mat_indices.end() || it->second.size() < 3u) continue;
            const std::vector<uint32_t>& mat_idx = it->second;

            const uint32_t first_m        = static_cast<uint32_t>(out.gpu_mesh.meshlets.size());
            const uint32_t base_group_idx = static_cast<uint32_t>(out.gpu_mesh.groups.size());
            const uint32_t created = BuildMeshletsIntoPool(
                out.gpu_mesh,
                base_vertex,
                static_cast<uint32_t>(lv.positions.size()),
                mat_idx.data(),
                static_cast<uint32_t>(mat_idx.size()),
                64u,
                128u,
                static_cast<uint16_t>(lod),
                lod_err,
                parent_err,
                static_cast<uint16_t>(mat_slot & 0xFFFFu),
                base_group_idx,
                cancel_flag);
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                return VioMeshletHierarchy{};
            }

            constexpr uint32_t kGroupSize = 6u;
            for (uint32_t off = 0u; off < created; off += kGroupSize) {
                const uint32_t gcnt  = std::min(kGroupSize, created - off);
                const uint32_t gidx  = static_cast<uint32_t>(out.gpu_mesh.groups.size());
                const uint32_t g_m0  = first_m + off;

                Vec3f gcenter(0.f, 0.f, 0.f);
                for (uint32_t k = 0u; k < gcnt; ++k) {
                    const FVioMeshlet& cm = out.gpu_mesh.meshlets[g_m0 + k];
                    gcenter.x += cm.bound_center[0];
                    gcenter.y += cm.bound_center[1];
                    gcenter.z += cm.bound_center[2];
                }
                gcenter = gcenter * (1.f / static_cast<float>(std::max(1u, gcnt)));
                float grad = 0.f;
                for (uint32_t k = 0u; k < gcnt; ++k) {
                    FVioMeshlet& cm = out.gpu_mesh.meshlets[g_m0 + k];
                    cm.group_id = gidx;
                    Vec3f c(cm.bound_center[0], cm.bound_center[1], cm.bound_center[2]);
                    grad = std::max(grad, Len3(c - gcenter) + cm.bound_radius);
                }

                FVioMeshletGroup grp{};
                grp.parent_bound_center[0] = gcenter.x;
                grp.parent_bound_center[1] = gcenter.y;
                grp.parent_bound_center[2] = gcenter.z;
                grp.parent_bound_radius    = grad;
                grp.group_error            = lod_err;
                grp.parent_error           = parent_err;
                grp.first_meshlet          = g_m0;
                grp.meshlet_count          = gcnt;
                out.gpu_mesh.groups.push_back(grp);
            }

            // Mirror each GPU meshlet into CPU VioMeshlet with exact per-meshlet seam count & material_slot
            for (uint32_t k = 0u; k < created; ++k) {
                const FVioMeshlet& gm = out.gpu_mesh.meshlets[first_m + k];
                uint32_t seam_cnt = 0u;
                for (uint32_t vi = 0u; vi < gm.vertex_count; ++vi) {
                    const uint32_t global_v = out.gpu_mesh.meshlet_vertices[gm.vertex_offset + vi];
                    const uint32_t local_v  = global_v - base_vertex;
                    if (local_v < lv.is_seam.size() && lv.is_seam[local_v] != 0u) {
                        ++seam_cnt;
                    }
                }

                VioMeshlet vm;
                vm.vertex_offset     = gm.vertex_offset;
                vm.vertex_count      = gm.vertex_count;
                vm.triangle_offset   = gm.triangle_offset;
                vm.triangle_count    = gm.triangle_count;
                vm.bound_center[0]   = gm.bound_center[0];
                vm.bound_center[1]   = gm.bound_center[1];
                vm.bound_center[2]   = gm.bound_center[2];
                vm.bound_radius      = gm.bound_radius;
                vm.cone_axis[0]      = gm.cone_axis[0];
                vm.cone_axis[1]      = gm.cone_axis[1];
                vm.cone_axis[2]      = gm.cone_axis[2];
                vm.cone_cutoff       = gm.cone_cutoff;
                vm.cluster_error     = lod_err;
                vm.parent_error      = parent_err;
                vm.lod_level         = lod;
                vm.material_slot     = mat_slot;
                vm.seam_vertex_count = seam_cnt;
                vm.group_id          = gm.group_id;
                out.meshlets.push_back(std::move(vm));
            }
        }
    }

    out.meshlet_vertices  = out.gpu_mesh.meshlet_vertices;
    out.meshlet_triangles = out.gpu_mesh.meshlet_triangles;
    out.lod_positions     = out.gpu_mesh.lod_positions;
    out.lod_normals       = out.gpu_mesh.lod_normals;
    out.lod_uvs           = out.gpu_mesh.lod_uvs;
    out.lod_colors        = out.gpu_mesh.lod_colors;
    return out;
}

std::string ComputeMeshletDdcKey(const char* domain,
                                 const FVector3f* positions,
                                 uint32_t vertex_count,
                                 const FVector3f* normals,
                                 uint32_t normal_count,
                                 const FVector2f* uvs,
                                 uint32_t uv_count,
                                 const FColor* colors,
                                 uint32_t color_count,
                                 const uint32_t* indices,
                                 uint32_t index_count,
                                 const VioMeshletMaterialSection* sections,
                                 uint32_t section_count,
                                 const FVioMeshletBuildSettings& settings) {
    OooBlake3Hasher h;
    ooo_blake3_init(&h);

    auto feedU32 = [&](uint32_t v) {
        ooo_blake3_update(&h, &v, sizeof(v));
    };

    if (domain && *domain) {
        ooo_blake3_update(&h, domain, std::strlen(domain));
    }
    const uint8_t sep = 0x1Fu;
    ooo_blake3_update(&h, &sep, 1u);

    // Build settings & format version
    feedU32(settings.format_version);
    feedU32(settings.max_lods);
    feedU32(settings.max_verts);
    feedU32(settings.max_tris);
    feedU32(settings.group_size);

    const uint32_t eff_nrm_cnt = (normals && normal_count > 0u) ? normal_count : 0u;
    const uint32_t eff_uv_cnt  = (uvs && uv_count > 0u) ? uv_count : 0u;
    const uint32_t eff_col_cnt = (colors && color_count > 0u) ? color_count : 0u;
    const uint32_t eff_sec_cnt = (sections && section_count > 0u) ? section_count : 0u;
    const uint32_t stream_flags =
        (eff_nrm_cnt > 0u ? 1u : 0u) |
        (eff_uv_cnt  > 0u ? 2u : 0u) |
        (eff_col_cnt > 0u ? 4u : 0u) |
        (eff_sec_cnt > 0u ? 8u : 0u);

    feedU32(vertex_count);
    feedU32(index_count);
    feedU32(stream_flags);

    // Complete position stream (never prefix-truncated!)
    if (positions && vertex_count > 0u) {
        ooo_blake3_update(&h, positions, static_cast<size_t>(vertex_count) * sizeof(FVector3f));
    }
    // Complete index stream in exact order
    if (indices && index_count > 0u) {
        ooo_blake3_update(&h, indices, static_cast<size_t>(index_count) * sizeof(uint32_t));
    }
    // Complete normal stream
    feedU32(eff_nrm_cnt);
    if (eff_nrm_cnt > 0u) {
        ooo_blake3_update(&h, normals, static_cast<size_t>(eff_nrm_cnt) * sizeof(FVector3f));
    }
    // Complete UV stream
    feedU32(eff_uv_cnt);
    if (eff_uv_cnt > 0u) {
        ooo_blake3_update(&h, uvs, static_cast<size_t>(eff_uv_cnt) * sizeof(FVector2f));
    }
    // Complete vertex color stream
    feedU32(eff_col_cnt);
    if (eff_col_cnt > 0u) {
        ooo_blake3_update(&h, colors, static_cast<size_t>(eff_col_cnt) * sizeof(FColor));
    }
    // Complete material section layout
    feedU32(eff_sec_cnt);
    for (uint32_t si = 0u; si < eff_sec_cnt; ++si) {
        feedU32(sections[si].material_slot);
        feedU32(sections[si].first_index);
        feedU32(sections[si].index_count);
    }

    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    return FBlake3Hash(digest).ToHexStd();
}

void PartitionMeshletMeshByMaterial(const FVioMeshletMesh& combined,
                                    std::vector<FVioMultiMaterialSlotMesh>& out_slots) {
    out_slots.clear();
    if (combined.meshlets.empty()) return;

    std::map<uint32_t, std::vector<uint32_t>> by_slot;
    for (uint32_t mi = 0u; mi < static_cast<uint32_t>(combined.meshlets.size()); ++mi) {
        by_slot[static_cast<uint32_t>(combined.meshlets[mi].material_index)].push_back(mi);
    }

    out_slots.reserve(by_slot.size());
    for (auto& [slot_idx, slot_indices] : by_slot) {
        std::stable_sort(slot_indices.begin(), slot_indices.end(),
                         [&](uint32_t a, uint32_t b) {
                             return combined.meshlets[a].lod_level < combined.meshlets[b].lod_level;
                         });

        std::vector<FVioMeshlet> slot_mls;
        slot_mls.reserve(slot_indices.size());
        uint32_t slot_lod0_tris = 0u;
        uint32_t slot_all_tris  = 0u;
        for (uint32_t mi : slot_indices) {
            const FVioMeshlet& ml = combined.meshlets[mi];
            slot_all_tris += ml.triangle_count;
            if (ml.lod_level == 0u) slot_lod0_tris += ml.triangle_count;
            slot_mls.push_back(ml);
        }

        FVioMultiMaterialSlotMesh entry;
        entry.material_slot = slot_idx;
        entry.index_count   = (slot_lod0_tris > 0u ? slot_lod0_tris : slot_all_tris) * 3u;
        entry.mesh.lod_positions     = combined.lod_positions;
        entry.mesh.lod_normals       = combined.lod_normals;
        entry.mesh.lod_uvs           = combined.lod_uvs;
        entry.mesh.lod_colors        = combined.lod_colors;
        entry.mesh.meshlet_vertices  = combined.meshlet_vertices;
        entry.mesh.meshlet_triangles = combined.meshlet_triangles;
        entry.mesh.meshlets          = std::move(slot_mls);
        entry.mesh.lod_count         = std::max(1u, combined.lod_count);

        // Rebuild per-slot watertight cluster groups (6 siblings per group within each LOD)
        constexpr uint32_t kGroupSize = 6u;
        const uint32_t total_m = static_cast<uint32_t>(entry.mesh.meshlets.size());
        uint32_t i = 0u;
        while (i < total_m) {
            const uint16_t lod = entry.mesh.meshlets[i].lod_level;
            uint32_t lod_end = i;
            while (lod_end < total_m && entry.mesh.meshlets[lod_end].lod_level == lod) {
                ++lod_end;
            }
            const float lod_err    = entry.mesh.meshlets[i].lod_error;
            const float parent_err = entry.mesh.meshlets[i].parent_error;
            for (uint32_t off = i; off < lod_end; off += kGroupSize) {
                const uint32_t gcnt = std::min(kGroupSize, lod_end - off);
                const uint32_t gidx = static_cast<uint32_t>(entry.mesh.groups.size());
                Vec3f gcenter(0.f, 0.f, 0.f);
                for (uint32_t k = 0u; k < gcnt; ++k) {
                    const FVioMeshlet& cm = entry.mesh.meshlets[off + k];
                    gcenter.x += cm.bound_center[0];
                    gcenter.y += cm.bound_center[1];
                    gcenter.z += cm.bound_center[2];
                }
                gcenter = gcenter * (1.f / static_cast<float>(std::max(1u, gcnt)));
                float grad = 0.f;
                for (uint32_t k = 0u; k < gcnt; ++k) {
                    FVioMeshlet& cm = entry.mesh.meshlets[off + k];
                    cm.group_id = gidx;
                    Vec3f c(cm.bound_center[0], cm.bound_center[1], cm.bound_center[2]);
                    grad = std::max(grad, Len3(c - gcenter) + cm.bound_radius);
                }
                FVioMeshletGroup grp{};
                grp.parent_bound_center[0] = gcenter.x;
                grp.parent_bound_center[1] = gcenter.y;
                grp.parent_bound_center[2] = gcenter.z;
                grp.parent_bound_radius    = grad;
                grp.group_error            = lod_err;
                grp.parent_error           = parent_err;
                grp.first_meshlet          = off;
                grp.meshlet_count          = gcnt;
                entry.mesh.groups.push_back(grp);
            }
            i = lod_end;
        }

        out_slots.push_back(std::move(entry));
    }
}

} // namespace ooo
