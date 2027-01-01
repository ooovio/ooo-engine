#include "test_framework.h"
#include "ooo/rhi.h"
#include "ooo/vio_meshlet.h"
#include "ue/Engine/Engine.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ooo;

#if defined(__APPLE__)
namespace {

void BuildGridTileMesh126(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, FVioMeshletMesh& mm,
                          int cols, int rows, float half_y, float half_z, float force_bound_radius = 0.0f) {
    verts.clear();
    idx.clear();
    mm = FVioMeshletMesh{};
    mm.lod_count = 1u;

    const size_t total_cells = static_cast<size_t>(cols) * static_cast<size_t>(rows);
    verts.reserve(total_cells * 4u);
    idx.reserve(total_cells * 6u);
    mm.meshlets.reserve(total_cells);
    mm.meshlet_vertices.reserve(total_cells * 4u);
    mm.meshlet_triangles.reserve(total_cells * 6u);
    mm.lod_positions.reserve(total_cells * 4u);
    mm.lod_normals.reserve(total_cells * 4u);
    mm.lod_uvs.reserve(total_cells * 4u);
    mm.lod_colors.reserve(total_cells * 4u);

    const float cell_y = (2.0f * half_y) / static_cast<float>(cols);
    const float cell_z = (2.0f * half_z) / static_cast<float>(rows);
    const float tight_r = 0.5f * std::sqrt(cell_y * cell_y + cell_z * cell_z);
    const float ml_r = (force_bound_radius > tight_r) ? force_bound_radius : tight_r;
    const FVector3f n(-1.0f, 0.0f, 0.0f);

    for (int r = 0; r < rows; ++r) {
        const float z0 = -half_z + static_cast<float>(r) * cell_z;
        const float z1 = z0 + cell_z;
        for (int c = 0; c < cols; ++c) {
            const float y0 = -half_y + static_cast<float>(c) * cell_y;
            const float y1 = y0 + cell_y;

            const uint32_t vbase = static_cast<uint32_t>(verts.size());
            const float ys[4] = {y0, y1, y1, y0};
            const float zs[4] = {z0, z0, z1, z1};
            const float us[4] = {0.f, 1.f, 1.f, 0.f};
            const float vs[4] = {0.f, 0.f, 1.f, 1.f};
            for (int k = 0; k < 4; ++k) {
                GpuVertex gv{};
                gv.pos[0] = 0.0f;
                gv.pos[1] = ys[k];
                gv.pos[2] = zs[k];
                gv.u = us[k];
                gv.v = vs[k];
                gv.normal[0] = PackSNorm16(n.X);
                gv.normal[1] = PackSNorm16(n.Y);
                gv.normal[2] = PackSNorm16(n.Z);
                gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
                verts.push_back(gv);

                mm.lod_positions.push_back(FVector3f(0.0f, ys[k], zs[k]));
                mm.lod_normals.push_back(n);
                mm.lod_uvs.push_back(FVector2f(us[k], vs[k]));
                mm.lod_colors.push_back(FColor(255, 255, 255, 255));
            }
            idx.push_back(vbase + 0u); idx.push_back(vbase + 2u); idx.push_back(vbase + 1u);
            idx.push_back(vbase + 0u); idx.push_back(vbase + 3u); idx.push_back(vbase + 2u);

            FVioMeshlet ml{};
            ml.vertex_offset = static_cast<uint32_t>(mm.meshlet_vertices.size());
            ml.vertex_count = 4u;
            ml.triangle_offset = static_cast<uint32_t>(mm.meshlet_triangles.size());
            ml.triangle_count = 2u;
            ml.bound_center[0] = 0.0f;
            ml.bound_center[1] = 0.5f * (y0 + y1);
            ml.bound_center[2] = 0.5f * (z0 + z1);
            ml.bound_radius = ml_r;
            ml.cone_axis[0] = n.X; ml.cone_axis[1] = n.Y; ml.cone_axis[2] = n.Z;
            ml.cone_cutoff = 1.0f;
            ml.lod_error = 0.0f;
            ml.parent_error = 1e30f;
            ml.lod_level = 0u;
            ml.group_id = static_cast<uint32_t>(mm.meshlets.size());
            mm.meshlets.push_back(ml);

            for (uint32_t k = 0; k < 4u; ++k) mm.meshlet_vertices.push_back(vbase + k);
            mm.meshlet_triangles.push_back(0u);
            mm.meshlet_triangles.push_back(2u);
            mm.meshlet_triangles.push_back(1u);
            mm.meshlet_triangles.push_back(0u);
            mm.meshlet_triangles.push_back(3u);
            mm.meshlet_triangles.push_back(2u);
        }
    }

    if (!mm.meshlets.empty()) {
        FVioMeshletGroup grp{};
        grp.parent_bound_radius = std::sqrt(half_y * half_y + half_z * half_z);
        grp.parent_error = 1e30f;
        grp.first_meshlet = 0u;
        grp.meshlet_count = static_cast<uint32_t>(mm.meshlets.size());
        mm.groups.push_back(grp);
    }
}

GpuFrameConstants MakeFrame126(int w, int h) {
    GpuFrameConstants f{};
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const GpuMat4 view = MakeLookAtMatrixZUp(FVector(0.0, 0.0, 0.0), FVector(100.0, 0.0, 0.0), FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(90.0f, aspect, 10.0f, 10000.0f);
    f.view_proj = MultiplyMat4(proj, view);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[3] = 1.0f;
    f.sun_dir[0] = -0.80f; f.sun_dir[1] = 0.0f; f.sun_dir[2] = 0.60f; f.sun_dir[3] = 2.8f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.98f; f.sun_color[2] = 0.95f; f.sun_color[3] = 1.2f;
    f.sky_color[0] = 0.10f; f.sky_color[1] = 0.20f; f.sky_color[2] = 0.85f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.pp_fade_color[3] = 1.0f;
    f.post_params[2] = 2.0f;
    f.jitter_params[3] = 0.0f; // Jitter & post effects OFF
    return f;
}

RenderDrawItem MakeTileDraw126(const Uuid7& mesh_id, float x, float y, float z, float bound_r) {
    RenderDrawItem d{};
    d.mesh_id = mesh_id;
    d.meshlet_id = mesh_id;
    d.use_meshlet_shader = true;
    d.uniforms.model = MakeModelMatrix(FTransform(FVector(x, y, z)));
    d.prev_model = d.uniforms.model;
    d.uniforms.base_color[0] = 0.92f;
    d.uniforms.base_color[1] = 0.10f;
    d.uniforms.base_color[2] = 0.08f;
    d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = 0.75f;
    d.uniforms.material_params[1] = 0.0f;
    d.uniforms.material_flags[3] = 0.0f;
    d.bound_origin[0] = x;
    d.bound_origin[1] = y;
    d.bound_origin[2] = z;
    d.bound_radius = bound_r;
    d.cast_shadow = false;
    return d;
}

struct MaskCompare126 {
    size_t ref_fg = 0;
    size_t vb_fg = 0;
    size_t missing_fg = 0;
    size_t extra_fg = 0;
    double missing_ratio = 0.0;
};

MaskCompare126 CompareForegroundMasks126(const std::vector<uint8_t>& ref_rgba, const std::vector<uint8_t>& vb_rgba) {
    MaskCompare126 out{};
    const size_t n = std::min(ref_rgba.size(), vb_rgba.size()) / 4u;
    for (size_t i = 0; i < n; ++i) {
        const size_t o = i * 4u;
        const bool r_fg = (static_cast<int>(ref_rgba[o + 0]) > static_cast<int>(ref_rgba[o + 2]) + 30);
        const bool v_fg = (static_cast<int>(vb_rgba[o + 0])  > static_cast<int>(vb_rgba[o + 2])  + 30);
        if (r_fg) out.ref_fg++;
        if (v_fg) out.vb_fg++;
        if (r_fg && !v_fg) out.missing_fg++;
        if (!r_fg && v_fg) out.extra_fg++;
    }
    out.missing_ratio = (out.ref_fg > 0u) ? (static_cast<double>(out.missing_fg) / static_cast<double>(out.ref_fg)) : 0.0;
    return out;
}

size_t CountDiffPixels126(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return a.size();
    size_t diff = 0;
    const size_t n = a.size() / 4u;
    for (size_t i = 0; i < n; ++i) {
        const size_t o = i * 4u;
        if (a[o + 0] != b[o + 0] || a[o + 1] != b[o + 1] || a[o + 2] != b[o + 2]) diff++;
    }
    return diff;
}

void AssertNoSilentTaskLoss126(const GpuVisBufStats& st) {
    CHECK_EQ(st.tasks_dropped_overflow, 0u);
    CHECK_EQ(st.tasks_hw_emitted, st.tasks_hw_requested);
    CHECK_EQ(st.tasks_sw_emitted, st.tasks_sw_requested);
    CHECK_EQ(st.meshlets_hw, st.tasks_hw_emitted);
    CHECK_EQ(st.meshlets_sw, st.tasks_sw_emitted);
    CHECK(st.tasks_accepted_meshlets <= st.tasks_capacity);
}

} // namespace

OOO_TEST(Issue126_Metal3_VisBufCapacityReservationOverflowRerouteAndZeroFlicker) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3) {
        return;
    }

    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320;
    const int H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));
    CHECK(dev->SupportsVisibilityBuffer());

    const GpuFrameConstants fc = MakeFrame126(W, H);

    // 1. Upload SW tile mesh (16x8 = 128 subpixel meshlets per tile, bound_r ~ 0.9cm -> 100% SW at X=500)
    const Uuid7 id_sw_tile = Uuid7::New();
    {
        std::vector<GpuVertex> v;
        std::vector<uint32_t> idx;
        FVioMeshletMesh mm;
        BuildGridTileMesh126(v, idx, mm, 16, 8, 9.5f, 7.5f, 0.0f);
        CHECK_EQ(mm.meshlets.size(), 128u);
        CHECK(dev->UploadStaticMesh(id_sw_tile, v.data(), static_cast<uint32_t>(v.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev->UploadMeshletMesh(id_sw_tile, mm));
    }

    // 2. Upload HW tile mesh (16x8 = 128 meshlets per tile with conservative bound_r=50cm -> avg_tri_px >= 22px -> 100% HW at X=500)
    const Uuid7 id_hw_tile = Uuid7::New();
    {
        std::vector<GpuVertex> v;
        std::vector<uint32_t> idx;
        FVioMeshletMesh mm;
        BuildGridTileMesh126(v, idx, mm, 16, 8, 9.5f, 7.5f, 50.0f);
        CHECK_EQ(mm.meshlets.size(), 128u);
        CHECK(dev->UploadStaticMesh(id_hw_tile, v.data(), static_cast<uint32_t>(v.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev->UploadMeshletMesh(id_hw_tile, mm));
    }

    // 3. Upload single oversized mesh (300x220 = 66,000 meshlets > 65,536 capacity!)
    const Uuid7 id_oversized = Uuid7::New();
    {
        std::vector<GpuVertex> v;
        std::vector<uint32_t> idx;
        FVioMeshletMesh mm;
        BuildGridTileMesh126(v, idx, mm, 300, 220, 280.0f, 160.0f, 0.0f);
        CHECK_EQ(mm.meshlets.size(), 66000u);
        CHECK(dev->UploadStaticMesh(id_oversized, v.data(), static_cast<uint32_t>(v.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev->UploadMeshletMesh(id_oversized, mm));
    }

    // Build non-overlapping rectangular grid draws facing the static camera at X=500
    auto makeGridDraws = [&](int cols, int rows, int hw_cols_count) {
        std::vector<RenderDrawItem> draws;
        draws.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows));
        const float pitch_y = 840.0f / static_cast<float>(std::max(1, cols));
        const float pitch_z = 460.0f / static_cast<float>(std::max(1, rows));
        for (int r = 0; r < rows; ++r) {
            const float z = -230.0f + (static_cast<float>(r) + 0.5f) * pitch_z;
            for (int c = 0; c < cols; ++c) {
                const float y = -420.0f + (static_cast<float>(c) + 0.5f) * pitch_y;
                const bool use_hw = (c < hw_cols_count);
                draws.push_back(MakeTileDraw126(use_hw ? id_hw_tile : id_sw_tile, 500.0f, y, z, 52.0f));
            }
        }
        return draws;
    };

    auto runAndVerify = [&](const char* label, const std::vector<RenderDrawItem>& draws,
                            bool expect_reroute, bool expect_hw, bool expect_sw,
                            uint32_t exp_accepted_meshlets, uint32_t exp_rerouted_draws, uint32_t exp_rerouted_meshlets) {
        // Ordinary baseline (VisBuf OFF)
        dev->SetVisibilityBufferEnabled(false);
        CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
        dev->WaitForGpuPassTimings();
        std::vector<uint8_t> ref_rgba;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(ref_rgba, rw, rh) && rw == W && rh == H);

        // VisBuf ON — run 4 repeated frames on static camera to verify ZERO flicker / moving holes!
        dev->SetVisibilityBufferEnabled(true);
        dev->SetVisBufTileClassificationEnabled(true);
        dev->SetVisBufDepthResolveEnabled(true);

        std::vector<uint8_t> first_vb_rgba;
        GpuVisBufStats st{};
        for (int f = 0; f < 4; ++f) {
            CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
            dev->WaitForGpuPassTimings();
            st = dev->LastVisBufStats();
            AssertNoSilentTaskLoss126(st);

            std::vector<uint8_t> cur_rgba;
            CHECK(dev->ReadbackColorRGBA8(cur_rgba, rw, rh) && rw == W && rh == H);
            if (f == 0) {
                first_vb_rgba = cur_rgba;
            } else {
                const size_t flicker_px = CountDiffPixels126(first_vb_rgba, cur_rgba);
                CHECK_EQ(flicker_px, 0u);
            }
        }

        CHECK_EQ(st.tasks_capacity, 65536u);
        CHECK_EQ(st.tasks_accepted_meshlets, exp_accepted_meshlets);
        CHECK_EQ(st.draws_rerouted_overflow, exp_rerouted_draws);
        CHECK_EQ(st.meshlets_rerouted_overflow, exp_rerouted_meshlets);
        if (expect_reroute) CHECK(st.draws_rerouted_overflow > 0u);
        else                CHECK_EQ(st.draws_rerouted_overflow, 0u);
        if (expect_hw)      CHECK(st.tasks_hw_emitted > 0u);
        if (expect_sw)      CHECK(st.tasks_sw_emitted > 0u);

        const MaskCompare126 mc = CompareForegroundMasks126(ref_rgba, first_vb_rgba);
        CHECK(mc.ref_fg > 2000u);
        // Zero dropped tiles or moving holes: coverage matches ordinary rendering (tiny subpixel edge rounding <= 2%)
        CHECK(mc.missing_ratio < 0.02);

        std::printf("  [Issue126 %s] accepted=%u hw=%u/%u sw=%u/%u culled=%u dropped=%u rerouted=%u(%u) fg=%zu/%zu(miss=%.4f)\n",
                    label, st.tasks_accepted_meshlets,
                    st.tasks_hw_emitted, st.tasks_hw_requested,
                    st.tasks_sw_emitted, st.tasks_sw_requested,
                    st.tasks_culled, st.tasks_dropped_overflow,
                    st.draws_rerouted_overflow, st.meshlets_rerouted_overflow,
                    mc.vb_fg, mc.ref_fg, mc.missing_ratio);
    };

    // Case 1: Below cap (SW) — 16x8 = 128 tiles * 128 meshlets = 16,384 SW meshlets < 65,536
    runAndVerify("SW_BelowCap", makeGridDraws(16, 8, 0), false, false, true, 16384u, 0u, 0u);

    // Case 2: Above cap (SW-heavy) — 30x20 = 600 tiles * 128 meshlets = 76,800 SW meshlets > 65,536
    // First 512 tiles (65,536 meshlets) in VisBuf SW; remaining 88 tiles (11,264 meshlets) rerouted to ordinary path!
    runAndVerify("SW_AboveCap", makeGridDraws(30, 20, 0), true, false, true, 65536u, 88u, 11264u);

    // Case 3: Single oversized mesh — 1 mesh with 66,000 meshlets > 65,536 (100% rerouted intact!)
    runAndVerify("SingleOversized", {MakeTileDraw126(id_oversized, 500.0f, 0.0f, 0.0f, 360.0f)},
                 true, false, false, 0u, 1u, 66000u);

    // Case 4: HW-heavy above cap — 30x20 = 600 HW tiles * 128 meshlets = 76,800 > 65,536
    runAndVerify("HW_AboveCap", makeGridDraws(30, 20, 30), true, true, false, 65536u, 88u, 11264u);

    // Case 5: Mixed HW + SW above cap — 15 HW cols + 15 SW cols * 20 rows = 600 tiles (76,800 > 65,536)
    runAndVerify("Mixed_AboveCap", makeGridDraws(30, 20, 15), true, true, true, 65536u, 88u, 11264u);

    dev->Shutdown();
}
#endif
