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

struct ScopedCvarInt125 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt125(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt125() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

void BuildSubdividedPlane125(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, FVioMeshletMesh* out_mm,
                             int cols, int rows, float half_y, float half_z, const FVector3f& norm_in,
                             float force_bound_radius = 0.0f) {
    verts.clear();
    idx.clear();
    FVector3f n = norm_in;
    const float nlen = std::sqrt(n.X * n.X + n.Y * n.Y + n.Z * n.Z);
    if (nlen > 1e-6f) { n.X /= nlen; n.Y /= nlen; n.Z /= nlen; }

    if (out_mm) {
        *out_mm = FVioMeshletMesh{};
        out_mm->lod_count = 1u;
    }

    const float cell_y = (2.0f * half_y) / static_cast<float>(cols);
    const float cell_z = (2.0f * half_z) / static_cast<float>(rows);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float y0 = -half_y + static_cast<float>(c) * cell_y;
            const float y1 = y0 + cell_y;
            const float z0 = -half_z + static_cast<float>(r) * cell_z;
            const float z1 = z0 + cell_z;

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
                if (out_mm) {
                    out_mm->lod_positions.push_back(FVector3f(0.0f, ys[k], zs[k]));
                    out_mm->lod_normals.push_back(n);
                    out_mm->lod_uvs.push_back(FVector2f(us[k], vs[k]));
                    out_mm->lod_colors.push_back(FColor(255, 255, 255, 255));
                }
            }
            // Front winding facing -X
            idx.push_back(vbase + 0u); idx.push_back(vbase + 2u); idx.push_back(vbase + 1u);
            idx.push_back(vbase + 0u); idx.push_back(vbase + 3u); idx.push_back(vbase + 2u);

            if (out_mm) {
                FVioMeshlet ml{};
                ml.vertex_offset = static_cast<uint32_t>(out_mm->meshlet_vertices.size());
                ml.vertex_count = 4u;
                ml.triangle_offset = static_cast<uint32_t>(out_mm->meshlet_triangles.size());
                ml.triangle_count = 2u;
                ml.bound_center[0] = 0.0f;
                ml.bound_center[1] = 0.5f * (y0 + y1);
                ml.bound_center[2] = 0.5f * (z0 + z1);
                const float tight_r = 0.5f * std::sqrt(cell_y * cell_y + cell_z * cell_z);
                ml.bound_radius = (force_bound_radius > tight_r) ? force_bound_radius : tight_r;
                ml.cone_axis[0] = n.X; ml.cone_axis[1] = n.Y; ml.cone_axis[2] = n.Z;
                ml.cone_cutoff = 1.0f;
                ml.lod_error = 0.0f;
                ml.parent_error = 1e30f;
                ml.lod_level = 0u;
                ml.group_id = static_cast<uint32_t>(out_mm->meshlets.size());
                out_mm->meshlets.push_back(ml);

                for (uint32_t k = 0; k < 4u; ++k) out_mm->meshlet_vertices.push_back(vbase + k);
                out_mm->meshlet_triangles.push_back(0u);
                out_mm->meshlet_triangles.push_back(2u);
                out_mm->meshlet_triangles.push_back(1u);
                out_mm->meshlet_triangles.push_back(0u);
                out_mm->meshlet_triangles.push_back(3u);
                out_mm->meshlet_triangles.push_back(2u);
            }
        }
    }
    if (out_mm && !out_mm->meshlets.empty()) {
        FVioMeshletGroup grp{};
        grp.parent_bound_center[0] = 0.0f;
        grp.parent_bound_center[1] = 0.0f;
        grp.parent_bound_center[2] = 0.0f;
        grp.parent_bound_radius = std::sqrt(half_y * half_y + half_z * half_z);
        grp.group_error = 0.0f;
        grp.parent_error = 1e30f;
        grp.first_meshlet = 0u;
        grp.meshlet_count = static_cast<uint32_t>(out_mm->meshlets.size());
        out_mm->groups.push_back(grp);
    }
}

GpuFrameConstants MakeFrame125(int w, int h, float near_z = 10.0f, float far_z = 10000.0f, float fov_deg = 50.0f) {
    GpuFrameConstants f{};
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const FVector eye(0.0, 0.0, 0.0);
    const FVector tgt(100.0, 0.0, 0.0);
    const GpuMat4 view = MakeLookAtMatrixZUp(eye, tgt, FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(fov_deg, aspect, near_z, far_z);
    f.view_proj = MultiplyMat4(proj, view);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = 0.0f; f.camera_pos[1] = 0.0f; f.camera_pos[2] = 0.0f; f.camera_pos[3] = 1.0f;
    f.sun_dir[0] = -0.80f; f.sun_dir[1] = 0.0f; f.sun_dir[2] = 0.60f; f.sun_dir[3] = 2.8f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.98f; f.sun_color[2] = 0.95f; f.sun_color[3] = 1.2f;
    f.sky_color[0] = 0.25f; f.sky_color[1] = 0.45f; f.sky_color[2] = 0.85f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.pp_fade_color[3] = 1.0f;
    f.post_params[2] = 2.0f;
    f.jitter_params[3] = 0.0f; // All post effects & TAA disabled
    return f;
}

RenderDrawItem MakePlaneDraw125(const Uuid7& mesh_id, float x_pos, float r, float g, float b, bool use_meshlet) {
    RenderDrawItem d{};
    d.mesh_id = mesh_id;
    d.meshlet_id = use_meshlet ? mesh_id : Uuid7{};
    d.use_meshlet_shader = use_meshlet;
    d.uniforms.model = MakeModelMatrix(FTransform(FVector(x_pos, 0.0, 0.0)));
    d.prev_model = d.uniforms.model;
    d.uniforms.base_color[0] = r;
    d.uniforms.base_color[1] = g;
    d.uniforms.base_color[2] = b;
    d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = 0.75f; // roughness
    d.uniforms.material_params[1] = 0.0f;  // metallic
    d.uniforms.material_params[2] = 0.0f;
    d.uniforms.material_flags[3] = 0.0f;
    d.bound_origin[0] = x_pos;
    d.bound_radius = 400.0f;
    d.cast_shadow = false;
    return d;
}

struct PatchRgb125 {
    double r = 0.0, g = 0.0, b = 0.0;
};

PatchRgb125 SampleRgba8Patch125(const std::vector<uint8_t>& img, int w, int h, int x0, int y0, int x1, int y1) {
    PatchRgb125 out{};
    size_t n = 0;
    for (int y = std::max(0, y0); y < std::min(h, y1); ++y) {
        for (int x = std::max(0, x0); x < std::min(w, x1); ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            out.r += img[o + 0];
            out.g += img[o + 1];
            out.b += img[o + 2];
            n++;
        }
    }
    if (n > 0) {
        out.r /= static_cast<double>(n);
        out.g /= static_cast<double>(n);
        out.b /= static_cast<double>(n);
    }
    return out;
}

PatchRgb125 SampleHdrPatch125(const std::vector<float>& hdr, int w, int h, int x0, int y0, int x1, int y1) {
    PatchRgb125 out{};
    size_t n = 0;
    for (int y = std::max(0, y0); y < std::min(h, y1); ++y) {
        for (int x = std::max(0, x0); x < std::min(w, x1); ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            out.r += hdr[o + 0];
            out.g += hdr[o + 1];
            out.b += hdr[o + 2];
            n++;
        }
    }
    if (n > 0) {
        out.r /= static_cast<double>(n);
        out.g /= static_cast<double>(n);
        out.b /= static_cast<double>(n);
    }
    return out;
}

} // namespace

OOO_TEST(Issue125_Metal3_VisBufSwDepthAgainstConventionalDrawsAndTiePolicy) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3) {
        return;
    }

    // Force conventional direct draws (direct_submitted > 0) as in Issue #125 repro
    ScopedCvarInt125 cv_ind("r.GpuDriven.IndirectDraw", 0);

    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320;
    const int H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));
    CHECK(dev->SupportsVisibilityBuffer());

    // 1. Conventional opaque blue box (NO meshlet mesh -> always stays on Pass 2A conventional draw path!)
    const Uuid7 id_blue_conv = Uuid7::New();
    {
        std::vector<GpuVertex> v;
        std::vector<uint32_t> idx;
        BuildSubdividedPlane125(v, idx, nullptr, 1, 1, 35.0f, 35.0f, FVector3f(-1.0f, 0.38f, 0.25f));
        CHECK(dev->UploadStaticMesh(id_blue_conv, v.data(), static_cast<uint32_t>(v.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
    }

    // 2. Dense red subpixel-triangle SW VisBuf plane (80x50 = 4000 micro-quad meshlets -> 100% SW raster even at X=115cm)
    const Uuid7 id_red_sw = Uuid7::New();
    {
        std::vector<GpuVertex> v;
        std::vector<uint32_t> idx;
        FVioMeshletMesh mm;
        BuildSubdividedPlane125(v, idx, &mm, 80, 50, 160.0f, 100.0f, FVector3f(-1.0f, -0.38f, -0.25f));
        CHECK(dev->UploadStaticMesh(id_red_sw, v.data(), static_cast<uint32_t>(v.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev->UploadMeshletMesh(id_red_sw, mm));
    }

    // 3. Large-triangle green HW VisBuf plane (1 large meshlet -> 100% HW VisBuf ICB)
    const Uuid7 id_green_hw = Uuid7::New();
    {
        std::vector<GpuVertex> v;
        std::vector<uint32_t> idx;
        FVioMeshletMesh mm;
        BuildSubdividedPlane125(v, idx, &mm, 1, 1, 80.0f, 60.0f, FVector3f(-1.0f, 0.0f, 0.45f), 95.0f);
        CHECK(dev->UploadStaticMesh(id_green_hw, v.data(), static_cast<uint32_t>(v.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev->UploadMeshletMesh(id_green_hw, mm));
    }

    // Center region lies strictly inside the foreground blue box; wing region lies on the red SW plane outside the box
    const int cx0 = 148, cy0 = 78, cx1 = 172, cy1 = 102;
    const int wx0 = 60,  wy0 = 78, wx1 = 84,  wy1 = 102;
    // Corresponding patches in 2x2 GBuffer contact sheet (W x H -> each quadrant is 160 x 90):
    // Top-right = normals (offset +160, +0), Bottom-left = depth (offset +0, +90)
    const int nx0 = 160 + 74, ny0 = 39, nx1 = 160 + 86, ny1 = 51;
    const int dx0 = 74,       dy0 = 90 + 39, dx1 = 86,  dy1 = 90 + 51;

    auto renderAndCapture = [&](bool vb_on, bool tile_cls, const GpuFrameConstants& fc,
                                const std::vector<RenderDrawItem>& draws,
                                std::vector<uint8_t>& out_srgb, std::vector<float>& out_hdr,
                                std::vector<uint8_t>& out_sheet,
                                GpuVisBufStats& out_vb, GpuIndirectStats& out_ind) {
        dev->SetVisibilityBufferEnabled(vb_on);
        dev->SetVisBufTileClassificationEnabled(tile_cls);
        dev->SetVisBufDepthResolveEnabled(true);
        CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
        dev->WaitForGpuPassTimings();
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(out_srgb, rw, rh) && rw == W && rh == H);
        CHECK(dev->ReadbackHdrColorRGBA16F(out_hdr, rw, rh) && rw == W && rh == H);
        CHECK(dev->ReadbackGBufferContactSheetRGBA8(out_sheet, rw, rh) && rw == W && rh == H);
        out_vb = dev->LastVisBufStats();
        out_ind = dev->LastGpuDrivenStats();
    };

    const GpuFrameConstants fc = MakeFrame125(W, H, 10.0f, 10000.0f);

    // ------------------------------------------------------------------------
    // Case 1: Ordinary blue box IN FRONT (X=200), dense red SW plane BEHIND (X=400)
    // Verify BOTH submission orders and tile classification ON & OFF preserve blue color, normal, and depth!
    // ------------------------------------------------------------------------
    {
        const RenderDrawItem box_front = MakePlaneDraw125(id_blue_conv, 200.0f, 0.08f, 0.14f, 0.92f, false);
        const RenderDrawItem sw_behind = MakePlaneDraw125(id_red_sw,    400.0f, 0.92f, 0.08f, 0.08f, true);

        std::vector<uint8_t> ref_srgb, ref_sheet;
        std::vector<float> ref_hdr;
        GpuVisBufStats ref_vb{};
        GpuIndirectStats ref_ind{};
        renderAndCapture(false, true, fc, {box_front, sw_behind}, ref_srgb, ref_hdr, ref_sheet, ref_vb, ref_ind);
        const PatchRgb125 ref_c_srgb = SampleRgba8Patch125(ref_srgb, W, H, cx0, cy0, cx1, cy1);
        const PatchRgb125 ref_c_hdr  = SampleHdrPatch125(ref_hdr, W, H, cx0, cy0, cx1, cy1);
        const PatchRgb125 ref_c_norm = SampleRgba8Patch125(ref_sheet, W, H, nx0, ny0, nx1, ny1);
        const PatchRgb125 ref_c_dep  = SampleRgba8Patch125(ref_sheet, W, H, dx0, dy0, dx1, dy1);
        CHECK(ref_c_srgb.b > ref_c_srgb.r + 60.0); // Reference center is unmistakably blue

        for (int order = 0; order < 2; ++order) {
            const std::vector<RenderDrawItem> draws = (order == 0)
                ? std::vector<RenderDrawItem>{box_front, sw_behind}
                : std::vector<RenderDrawItem>{sw_behind, box_front};
            for (bool tile_cls : {true, false}) {
                std::vector<uint8_t> vb_srgb, vb_sheet;
                std::vector<float> vb_hdr;
                GpuVisBufStats vb_st{};
                GpuIndirectStats ind_st{};
                renderAndCapture(true, tile_cls, fc, draws, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);

                CHECK(ind_st.direct_submitted > 0u);
                CHECK(vb_st.meshlets_sw > 0u);
                CHECK(vb_st.sw_tris_rasterized > 0u);
                CHECK_EQ(vb_st.tasks_dropped_overflow, 0u);

                const PatchRgb125 c_srgb = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
                const PatchRgb125 c_hdr  = SampleHdrPatch125(vb_hdr, W, H, cx0, cy0, cx1, cy1);
                const PatchRgb125 c_norm = SampleRgba8Patch125(vb_sheet, W, H, nx0, ny0, nx1, ny1);
                const PatchRgb125 c_dep  = SampleRgba8Patch125(vb_sheet, W, H, dx0, dy0, dx1, dy1);
                const PatchRgb125 w_srgb = SampleRgba8Patch125(vb_srgb, W, H, wx0, wy0, wx1, wy1);

                // Foreground blue box color, HDR, normal, and depth MUST be preserved!
                CHECK(c_srgb.b > c_srgb.r + 60.0);
                CHECK_NEAR(c_srgb.r, ref_c_srgb.r, 2.0);
                CHECK_NEAR(c_srgb.g, ref_c_srgb.g, 2.0);
                CHECK_NEAR(c_srgb.b, ref_c_srgb.b, 2.0);
                CHECK_NEAR(c_hdr.r,  ref_c_hdr.r,  0.01);
                CHECK_NEAR(c_hdr.b,  ref_c_hdr.b,  0.01);
                CHECK_NEAR(c_norm.r, ref_c_norm.r, 2.0);
                CHECK_NEAR(c_norm.g, ref_c_norm.g, 2.0);
                CHECK_NEAR(c_norm.b, ref_c_norm.b, 2.0);
                CHECK_NEAR(c_dep.r,  ref_c_dep.r,  2.0);
                // Surrounding unoccluded SW plane pixels MUST be red!
                CHECK(w_srgb.r > w_srgb.b + 60.0);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Case 2: Reversed depth — dense red SW plane IN FRONT (X=200), blue box BEHIND (X=400)
    // Center MUST turn red with SW plane's normal and nearer depth across both orders & tile_cls on/off!
    // ------------------------------------------------------------------------
    {
        const RenderDrawItem box_behind = MakePlaneDraw125(id_blue_conv, 400.0f, 0.08f, 0.14f, 0.92f, false);
        const RenderDrawItem sw_front   = MakePlaneDraw125(id_red_sw,    200.0f, 0.92f, 0.08f, 0.08f, true);

        std::vector<uint8_t> ref_srgb, ref_sheet;
        std::vector<float> ref_hdr;
        GpuVisBufStats ref_vb{};
        GpuIndirectStats ref_ind{};
        renderAndCapture(false, true, fc, {box_behind, sw_front}, ref_srgb, ref_hdr, ref_sheet, ref_vb, ref_ind);
        const PatchRgb125 ref_c_srgb = SampleRgba8Patch125(ref_srgb, W, H, cx0, cy0, cx1, cy1);
        const PatchRgb125 ref_c_norm = SampleRgba8Patch125(ref_sheet, W, H, nx0, ny0, nx1, ny1);
        const PatchRgb125 ref_c_dep  = SampleRgba8Patch125(ref_sheet, W, H, dx0, dy0, dx1, dy1);
        CHECK(ref_c_srgb.r > ref_c_srgb.b + 60.0);

        for (int order = 0; order < 2; ++order) {
            const std::vector<RenderDrawItem> draws = (order == 0)
                ? std::vector<RenderDrawItem>{box_behind, sw_front}
                : std::vector<RenderDrawItem>{sw_front, box_behind};
            for (bool tile_cls : {true, false}) {
                std::vector<uint8_t> vb_srgb, vb_sheet;
                std::vector<float> vb_hdr;
                GpuVisBufStats vb_st{};
                GpuIndirectStats ind_st{};
                renderAndCapture(true, tile_cls, fc, draws, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);

                CHECK(vb_st.meshlets_sw > 0u);
                CHECK(vb_st.sw_tris_rasterized > 0u);
                CHECK_EQ(vb_st.tasks_dropped_overflow, 0u);

                const PatchRgb125 c_srgb = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
                const PatchRgb125 c_norm = SampleRgba8Patch125(vb_sheet, W, H, nx0, ny0, nx1, ny1);
                const PatchRgb125 c_dep  = SampleRgba8Patch125(vb_sheet, W, H, dx0, dy0, dx1, dy1);
                CHECK(c_srgb.r > c_srgb.b + 60.0);
                CHECK_NEAR(c_norm.g, ref_c_norm.g, 3.0);
                CHECK_NEAR(c_dep.r,  ref_c_dep.r,  2.0);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Case 3: Clear depth (only red SW plane against empty sky)
    // ------------------------------------------------------------------------
    {
        const RenderDrawItem sw_only = MakePlaneDraw125(id_red_sw, 600.0f, 0.92f, 0.08f, 0.08f, true);
        std::vector<uint8_t> vb_srgb, vb_sheet;
        std::vector<float> vb_hdr;
        GpuVisBufStats vb_st{};
        GpuIndirectStats ind_st{};
        renderAndCapture(true, true, fc, {sw_only}, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);
        CHECK(vb_st.meshlets_sw > 0u && vb_st.tasks_dropped_overflow == 0u);
        const PatchRgb125 c_srgb = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
        const PatchRgb125 sky_srgb = SampleRgba8Patch125(vb_srgb, W, H, 4, 4, 16, 16);
        CHECK(c_srgb.r > c_srgb.b + 60.0);
        CHECK(sky_srgb.b > sky_srgb.r + 10.0);
    }

    // ------------------------------------------------------------------------
    // Case 4: Hardware VisBuf meshlets (green HW vs red SW vs blue conventional)
    // ------------------------------------------------------------------------
    {
        const RenderDrawItem hw_front = MakePlaneDraw125(id_green_hw, 260.0f, 0.08f, 0.88f, 0.12f, true);
        const RenderDrawItem sw_back  = MakePlaneDraw125(id_red_sw,   400.0f, 0.92f, 0.08f, 0.08f, true);
        const RenderDrawItem box_near = MakePlaneDraw125(id_blue_conv, 180.0f, 0.08f, 0.14f, 0.92f, false);

        std::vector<uint8_t> vb_srgb, vb_sheet;
        std::vector<float> vb_hdr;
        GpuVisBufStats vb_st{};
        GpuIndirectStats ind_st{};

        // 4a. Blue conv (180) < Green HW (260) < Red SW (400)
        renderAndCapture(true, true, fc, {box_near, hw_front, sw_back}, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);
        CHECK(vb_st.meshlets_hw > 0u && vb_st.meshlets_sw > 0u && vb_st.tasks_dropped_overflow == 0u);
        const PatchRgb125 c_blue  = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
        const PatchRgb125 m_green = SampleRgba8Patch125(vb_srgb, W, H, 64,  82, 82,  98);
        const PatchRgb125 w_red   = SampleRgba8Patch125(vb_srgb, W, H, 28,  82, 44,  98);
        CHECK(c_blue.b > c_blue.r + 60.0 && c_blue.b > c_blue.g + 40.0);
        CHECK(m_green.g > m_green.r + 40.0 && m_green.g > m_green.b + 40.0);
        CHECK(w_red.r > w_red.g + 60.0 && w_red.r > w_red.b + 60.0);

        // 4b. Red SW (220) in front of Green HW (300)
        const RenderDrawItem sw_in_front = MakePlaneDraw125(id_red_sw,   220.0f, 0.92f, 0.08f, 0.08f, true);
        const RenderDrawItem hw_behind   = MakePlaneDraw125(id_green_hw, 300.0f, 0.08f, 0.88f, 0.12f, true);
        renderAndCapture(true, true, fc, {sw_in_front, hw_behind}, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);
        CHECK(vb_st.meshlets_hw > 0u && vb_st.meshlets_sw > 0u && vb_st.tasks_dropped_overflow == 0u);
        const PatchRgb125 c_red = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
        CHECK(c_red.r > c_red.g + 60.0);
    }

    // ------------------------------------------------------------------------
    // Case 5: Depth quantization / boundary tie policy
    // Use near=100, far=2000 so at X=115cm NDC z ≈ 0.137 (float32 ULP = 1.49e-8, 4x finer than 24-bit 5.96e-8).
    // Test exact coplanar tie, sub-24-bit-ULP SW behind (+2.5e-8 NDC), and strictly in front!
    // ------------------------------------------------------------------------
    {
        const GpuFrameConstants fc_tie = MakeFrame125(W, H, 100.0f, 2000.0f, 90.0f);
        const float x_conv = 115.0f;
        // dz/dx = near*far / ((far-near) * x^2) = 200000 / (1900 * 13225) ≈ 7.959e-3 per cm
        // +3.0e-8 NDC depth -> dx ≈ +3.77e-6 cm (strictly behind in float32, yet < 0.52 of a 24-bit step 5.96e-8!)
        const float x_sw_sub24_behind = x_conv + 0.000005f;
        const float x_sw_strict_front = x_conv - 0.1f;

        // 5a. Exact coplanar tie: conventional foreground MUST be preserved
        {
            const RenderDrawItem conv = MakePlaneDraw125(id_blue_conv, x_conv, 0.08f, 0.14f, 0.92f, false);
            const RenderDrawItem sw   = MakePlaneDraw125(id_red_sw,    x_conv, 0.92f, 0.08f, 0.08f, true);
            std::vector<uint8_t> vb_srgb, vb_sheet;
            std::vector<float> vb_hdr;
            GpuVisBufStats vb_st{};
            GpuIndirectStats ind_st{};
            renderAndCapture(true, true, fc_tie, {conv, sw}, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);
            CHECK(vb_st.meshlets_sw > 0u);
            const PatchRgb125 c = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
            CHECK(c.b > c.r + 60.0);
        }

        // 5b. Sub-24-bit-ULP behind: exact float32 SW packing prevents 24-bit floor-truncation breakthrough!
        {
            const RenderDrawItem conv = MakePlaneDraw125(id_blue_conv, x_conv,            0.08f, 0.14f, 0.92f, false);
            const RenderDrawItem sw   = MakePlaneDraw125(id_red_sw,    x_sw_sub24_behind, 0.92f, 0.08f, 0.08f, true);
            std::vector<uint8_t> vb_srgb, vb_sheet;
            std::vector<float> vb_hdr;
            GpuVisBufStats vb_st{};
            GpuIndirectStats ind_st{};
            renderAndCapture(true, true, fc_tie, {conv, sw}, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);
            CHECK(vb_st.meshlets_sw > 0u);
            const PatchRgb125 c = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
            CHECK(c.b > c.r + 60.0);
        }

        // 5c. Strictly in front: SW wins cleanly
        {
            const RenderDrawItem conv = MakePlaneDraw125(id_blue_conv, x_conv,            0.08f, 0.14f, 0.92f, false);
            const RenderDrawItem sw   = MakePlaneDraw125(id_red_sw,    x_sw_strict_front, 0.92f, 0.08f, 0.08f, true);
            std::vector<uint8_t> vb_srgb, vb_sheet;
            std::vector<float> vb_hdr;
            GpuVisBufStats vb_st{};
            GpuIndirectStats ind_st{};
            renderAndCapture(true, true, fc_tie, {conv, sw}, vb_srgb, vb_hdr, vb_sheet, vb_st, ind_st);
            CHECK(vb_st.meshlets_sw > 0u);
            const PatchRgb125 c = SampleRgba8Patch125(vb_srgb, W, H, cx0, cy0, cx1, cy1);
            CHECK(c.r > c.b + 60.0);
        }
    }

    std::printf("  [Issue125 Metal3] Verified SW-vs-conventional depth, HW/SW/conv layering, orders, tile_cls, and exact float32 tie policy\n");
    dev->Shutdown();
}
#endif
