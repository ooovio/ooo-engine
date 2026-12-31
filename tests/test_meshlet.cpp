#include "test_framework.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/rhi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

void BuildUvSphere(uint32_t rings,
                   uint32_t segs,
                   float radius,
                   std::vector<FVector3f>& out_pos,
                   std::vector<FVector3f>& out_norm,
                   std::vector<FVector2f>& out_uv,
                   std::vector<uint32_t>& out_idx) {
    out_pos.clear();
    out_norm.clear();
    out_uv.clear();
    out_idx.clear();

    const uint32_t stride = segs + 1u;
    out_pos.reserve((rings + 1u) * stride);
    out_norm.reserve((rings + 1u) * stride);
    out_uv.reserve((rings + 1u) * stride);
    out_idx.reserve(rings * segs * 6u);

    for (uint32_t r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float theta = v * static_cast<float>(PI);
        const float st = std::sin(theta);
        const float ct = std::cos(theta);
        for (uint32_t s = 0; s <= segs; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(segs);
            const float phi = u * static_cast<float>(2.0 * PI);
            const float nx = st * std::cos(phi);
            const float ny = st * std::sin(phi);
            const float nz = ct;
            out_pos.emplace_back(nx * radius, ny * radius, nz * radius);
            out_norm.emplace_back(nx, ny, nz);
            out_uv.emplace_back(u, v);
        }
    }

    // CCW outward winding in Z-up space: cross(p1 - p0, p2 - p0) points radially outward
    for (uint32_t r = 0; r < rings; ++r) {
        for (uint32_t s = 0; s < segs; ++s) {
            const uint32_t i00 = r * stride + s;
            const uint32_t i10 = (r + 1u) * stride + s;
            const uint32_t i11 = (r + 1u) * stride + (s + 1u);
            const uint32_t i01 = r * stride + (s + 1u);

            out_idx.push_back(i00);
            out_idx.push_back(i10);
            out_idx.push_back(i11);

            out_idx.push_back(i00);
            out_idx.push_back(i11);
            out_idx.push_back(i01);
        }
    }
}

void ExtractClipFrustumPlanes(const ooovio::GpuMat4& vp, float out_planes[6][4]) {
    auto row = [&](int r, float& x, float& y, float& z, float& w) {
        x = vp.m[0 * 4 + r];
        y = vp.m[1 * 4 + r];
        z = vp.m[2 * 4 + r];
        w = vp.m[3 * 4 + r];
    };
    float r0x, r0y, r0z, r0w; row(0, r0x, r0y, r0z, r0w);
    float r1x, r1y, r1z, r1w; row(1, r1x, r1y, r1z, r1w);
    float r2x, r2y, r2z, r2w; row(2, r2x, r2y, r2z, r2w);
    float r3x, r3y, r3z, r3w; row(3, r3x, r3y, r3z, r3w);

    const float raw[6][4] = {
        {r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w}, // Left
        {r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w}, // Right
        {r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w}, // Bottom
        {r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w}, // Top
        {r2x,       r2y,       r2z,       r2w},       // Near (z >= 0)
        {r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w}  // Far  (z <= w)
    };

    for (int i = 0; i < 6; ++i) {
        const float len = std::sqrt(raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]);
        const float inv = (len > 1e-7f) ? (1.f / len) : 1.f;
        out_planes[i][0] = raw[i][0] * inv;
        out_planes[i][1] = raw[i][1] * inv;
        out_planes[i][2] = raw[i][2] * inv;
        out_planes[i][3] = raw[i][3] * inv;
    }
}

void MakeCameraFrustum(const FVector& eye,
                       const FRotator& rot,
                       float hfov_deg,
                       float aspect,
                       float near_z,
                       float far_z,
                       float out_planes[6][4]) {
    const ooovio::GpuMat4 view = ooovio::MakeViewMatrixZUp(eye, rot);
    const ooovio::GpuMat4 proj = ooovio::MakePerspectiveMatrixZUp(hfov_deg, aspect, near_z, far_z);
    const ooovio::GpuMat4 vp   = ooovio::MultiplyMat4(proj, view);
    ExtractClipFrustumPlanes(vp, out_planes);
}

} // namespace

OOOVIO_TEST(viomeshlet_cluster_build_lod_hierarchy_and_culling) {
    using namespace ooovio;

    // 1. Exact 64-byte POD layout guarantee
    static_assert(sizeof(FVioMeshlet) == 64, "FVioMeshlet must be 64 bytes");
    CHECK_EQ(sizeof(FVioMeshlet), 64u);

    // 2. Build 48x48 UV sphere (4,608 triangles, radius 100 cm)
    std::vector<FVector3f> pos;
    std::vector<FVector3f> norm;
    std::vector<FVector2f> uv;
    std::vector<uint32_t>  idx;
    BuildUvSphere(48u, 48u, 100.f, pos, norm, uv, idx);
    const uint32_t expected_lod0_tris = 48u * 48u * 2u;
    CHECK_EQ(idx.size() / 3u, static_cast<size_t>(expected_lod0_tris));

    FVioMeshletMesh mesh;
    BuildMeshletLodHierarchy(pos.data(), norm.data(), uv.data(),
                             static_cast<uint32_t>(pos.size()),
                             idx.data(), static_cast<uint32_t>(idx.size()),
                             mesh, 4u);

    // RFC 9562 UUIDv7 validation
    CHECK(mesh.meshlet_mesh_id.IsValid());
    CHECK_EQ((mesh.meshlet_mesh_id.raw.bytes[6] >> 4), 7);
    CHECK_EQ((mesh.meshlet_mesh_id.raw.bytes[8] >> 6), 2);

    // Multi-level LOD hierarchy invariants
    CHECK(mesh.lod_count >= 2u);
    CHECK(mesh.meshlets.size() > 0u);
    CHECK_EQ(mesh.lod_positions.size(), mesh.lod_normals.size());
    CHECK_EQ(mesh.lod_positions.size(), mesh.lod_uvs.size());

    std::vector<uint32_t> tris_per_lod(mesh.lod_count, 0u);
    std::vector<uint32_t> meshlets_per_lod(mesh.lod_count, 0u);

    for (const FVioMeshlet& m : mesh.meshlets) {
        CHECK(m.vertex_count > 0u && m.vertex_count <= 64u);
        CHECK(m.triangle_count > 0u && m.triangle_count <= 128u);
        CHECK(m.vertex_offset + m.vertex_count <= mesh.meshlet_vertices.size());
        CHECK(m.triangle_offset + m.triangle_count * 3u <= mesh.meshlet_triangles.size());
        CHECK(m.lod_level < mesh.lod_count);
        CHECK(m.bound_radius >= 0.f && std::isfinite(m.bound_radius));
        CHECK(m.lod_error < m.parent_error);
        CHECK(m.cone_cutoff >= 0.f && m.cone_cutoff <= 1.0f);

        // Verify tight bounding sphere encloses every local vertex of this meshlet
        for (uint32_t lv = 0; lv < m.vertex_count; ++lv) {
            const uint32_t gv = mesh.meshlet_vertices[m.vertex_offset + lv];
            CHECK(gv < mesh.lod_positions.size());
            const FVector3f& vp = mesh.lod_positions[gv];
            const float dx = vp.X - m.bound_center[0];
            const float dy = vp.Y - m.bound_center[1];
            const float dz = vp.Z - m.bound_center[2];
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            CHECK(dist <= m.bound_radius + 1e-3f);
        }

        // Verify every local triangle index is within [0, vertex_count)
        for (uint32_t t = 0; t < m.triangle_count; ++t) {
            CHECK(mesh.meshlet_triangles[m.triangle_offset + t * 3u + 0u] < m.vertex_count);
            CHECK(mesh.meshlet_triangles[m.triangle_offset + t * 3u + 1u] < m.vertex_count);
            CHECK(mesh.meshlet_triangles[m.triangle_offset + t * 3u + 2u] < m.vertex_count);
        }

        tris_per_lod[m.lod_level] += m.triangle_count;
        meshlets_per_lod[m.lod_level] += 1u;
    }

    // Exact LOD 0 triangle coverage and monotonic LOD triangle reduction
    CHECK_EQ(tris_per_lod[0], expected_lod0_tris);
    for (uint32_t l = 1u; l < mesh.lod_count; ++l) {
        CHECK(tris_per_lod[l] > 0u);
        CHECK(tris_per_lod[l] < tris_per_lod[l - 1u]);
    }

    // Stats JSON check
    const std::string stats_json = mesh.ToStatsJson();
    CHECK(stats_json.find(mesh.meshlet_mesh_id.ToString()) != std::string::npos);
    CHECK(stats_json.find("\"lod_count\"") != std::string::npos);
    CHECK(stats_json.find("\"meshlet_count\"") != std::string::npos);

    const FTransform world_xf = FTransform::Identity;
    const float hfov_deg = 90.f;
    const float aspect = 16.f / 9.f;
    const float fov_y_rad = 2.f * std::atan(std::tan(FMath::DegreesToRadians(hfov_deg * 0.5f)) / aspect);
    const float viewport_h = 1080.f;
    const float err_thresh_px = 1.0f;

    // 3. Frustum culling: sphere completely behind camera -> 0 visible
    {
        const FVector cam_pos(300.0, 0.0, 0.0);
        const FRotator cam_rot(0.0, 0.0, 0.0); // Looking along +X, sphere is at origin (behind camera)
        float planes[6][4];
        MakeCameraFrustum(cam_pos, cam_rot, hfov_deg, aspect, 10.f, 100000.f, planes);

        std::vector<uint32_t> visible;
        FVioMeshletCullStats stats{};
        CullMeshlets(mesh, world_xf, planes, cam_pos, err_thresh_px, fov_y_rad, viewport_h, visible, &stats);
        CHECK_EQ(visible.size(), 0u);
        CHECK_EQ(stats.visible_meshlets, 0u);
        CHECK(stats.frustum_culled > 0u);
        CHECK_EQ(stats.visible_meshlets + stats.frustum_culled + stats.cone_culled + stats.lod_culled,
                 stats.total_meshlets);
    }

    // 4. Close-up camera looking directly at sphere: LOD 0 selected + normal-cone backface culling active
    uint32_t close_visible_count = 0;
    uint32_t close_visible_tris = 0;
    {
        const FVector cam_pos(-350.0, 0.0, 0.0);
        const FRotator cam_rot(0.0, 0.0, 0.0); // Looking along +X toward origin
        float planes[6][4];
        MakeCameraFrustum(cam_pos, cam_rot, hfov_deg, aspect, 10.f, 100000.f, planes);

        std::vector<uint32_t> visible;
        FVioMeshletCullStats stats{};
        CullMeshlets(mesh, world_xf, planes, cam_pos, err_thresh_px, fov_y_rad, viewport_h, visible, &stats);

        CHECK(visible.size() > 0u);
        CHECK(stats.cone_culled > 0u);
        CHECK(visible.size() < meshlets_per_lod[0]); // Back-hemisphere meshlets were cone-culled
        CHECK_EQ(stats.visible_meshlets + stats.frustum_culled + stats.cone_culled + stats.lod_culled,
                 stats.total_meshlets);

        for (uint32_t mid : visible) {
            CHECK_EQ(mesh.meshlets[mid].lod_level, 0u);
            close_visible_tris += mesh.meshlets[mid].triangle_count;
        }
        close_visible_count = stats.visible_meshlets;
    }

    // 5. Far-away camera: switches to coarsest LOD with dramatically fewer visible triangles
    {
        const FVector cam_pos(-60000.0, 0.0, 0.0);
        const FRotator cam_rot(0.0, 0.0, 0.0);
        float planes[6][4];
        MakeCameraFrustum(cam_pos, cam_rot, hfov_deg, aspect, 10.f, 200000.f, planes);

        std::vector<uint32_t> visible;
        FVioMeshletCullStats stats{};
        CullMeshlets(mesh, world_xf, planes, cam_pos, err_thresh_px, fov_y_rad, viewport_h, visible, &stats);

        CHECK(visible.size() > 0u);
        uint32_t far_visible_tris = 0;
        uint32_t max_lod_seen = 0;
        for (uint32_t mid : visible) {
            max_lod_seen = std::max<uint32_t>(max_lod_seen, mesh.meshlets[mid].lod_level);
            far_visible_tris += mesh.meshlets[mid].triangle_count;
        }
        CHECK_EQ(max_lod_seen, mesh.lod_count - 1u);
        CHECK(far_visible_tris < close_visible_tris);
        CHECK(stats.visible_meshlets < close_visible_count);
    }

    // 6. Direct BuildMeshlets check on a flat front-facing quad (cone_cutoff ~ 0)
    {
        const FVector3f quad_pos[4] = {
            {0.f, -50.f, -50.f},
            {0.f,  50.f, -50.f},
            {0.f,  50.f,  50.f},
            {0.f, -50.f,  50.f}
        };
        // Winding so cross(p1 - p0, p2 - p0) = (-1, 0, 0) pointing toward -X
        const uint32_t quad_idx[6] = {0, 2, 1, 0, 3, 2};

        FVioMeshletMesh flat_mesh;
        BuildMeshlets(quad_pos, 4u, quad_idx, 6u, flat_mesh);
        CHECK_EQ(flat_mesh.meshlets.size(), 1u);
        CHECK_EQ(flat_mesh.meshlets[0].vertex_count, 4u);
        CHECK_EQ(flat_mesh.meshlets[0].triangle_count, 2u);
        CHECK_NEAR(flat_mesh.meshlets[0].cone_axis[0], -1.0, 1e-5);
        CHECK_NEAR(flat_mesh.meshlets[0].cone_cutoff, 0.0, 1e-5);

        // Camera at -X looking +X sees front of quad -> visible
        float planes_front[6][4];
        MakeCameraFrustum(FVector(-300.0, 0.0, 0.0), FRotator(0.0, 0.0, 0.0), hfov_deg, aspect, 10.f, 10000.f, planes_front);
        std::vector<uint32_t> vis_front;
        CullMeshlets(flat_mesh, FTransform::Identity, planes_front, FVector(-300.0, 0.0, 0.0),
                     1.0f, fov_y_rad, viewport_h, vis_front);
        CHECK_EQ(vis_front.size(), 1u);

        // Camera at +X looking -X sees back of quad -> normal-cone culled!
        float planes_back[6][4];
        MakeCameraFrustum(FVector(300.0, 0.0, 0.0), FRotator(0.0, 180.0, 0.0), hfov_deg, aspect, 10.f, 10000.f, planes_back);
        std::vector<uint32_t> vis_back;
        FVioMeshletCullStats back_stats{};
        CullMeshlets(flat_mesh, FTransform::Identity, planes_back, FVector(300.0, 0.0, 0.0),
                     1.0f, fov_y_rad, viewport_h, vis_back, &back_stats);
        CHECK_EQ(vis_back.size(), 0u);
        CHECK_EQ(back_stats.cone_culled, 1u);
    }
}
