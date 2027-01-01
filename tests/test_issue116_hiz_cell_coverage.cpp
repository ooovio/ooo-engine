#include "test_framework.h"
#include "ooo/rhi.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif
#include "ue/Engine/Engine.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace ooo;

namespace {

void BuildBox116(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
    verts.clear();
    idx.clear();
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 1,0,0}, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {{-1,0,0}, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}},
        {{0, 1,0}, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}},
        {{0,-1,0}, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}},
        {{0,0, 1}, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        {{0,0,-1}, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}},
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int c = 0; c < 4; ++c) {
            GpuVertex v{};
            v.pos[0] = faces[f].p[c][0];
            v.pos[1] = faces[f].p[c][1];
            v.pos[2] = faces[f].p[c][2];
            v.u = uvs[c][0];
            v.v = uvs[c][1];
            v.normal[0] = PackSNorm16(faces[f].n[0]);
            v.normal[1] = PackSNorm16(faces[f].n[1]);
            v.normal[2] = PackSNorm16(faces[f].n[2]);
            v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
            verts.push_back(v);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

GpuMat4 MulMat4_116(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = s;
        }
    }
    return r;
}

GpuFrameConstants MakeFrame116(const FVector& cam_pos, const FVector& look_at, float aspect) {
    GpuFrameConstants f{};
    GpuMat4 V = MakeLookAtMatrixZUp(cam_pos, look_at, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(50.0f, aspect, 10.0f, 10000.0f);
    f.view_proj = MulMat4_116(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = static_cast<float>(cam_pos.X);
    f.camera_pos[1] = static_cast<float>(cam_pos.Y);
    f.camera_pos[2] = static_cast<float>(cam_pos.Z);
    f.sun_dir[0] = -0.6f; f.sun_dir[1] = -0.3f; f.sun_dir[2] = 0.74f; f.sun_dir[3] = 2.5f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 1.0f; f.sun_color[2] = 1.0f; f.sun_color[3] = 1.0f;
    f.sky_color[0] = 0.2f; f.sky_color[1] = 0.3f; f.sky_color[2] = 0.5f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.jitter_params[2] = 0.0f;
    f.jitter_params[3] = 0.0f; // Disable TAA/GTAO/Bloom/RT/Shadows for deterministic pixel parity
    return f;
}

int CountBrightRedPixels(const std::vector<uint8_t>& rgba) {
    int cnt = 0;
    for (size_t i = 0; i + 3 < rgba.size(); i += 4) {
        const int r = static_cast<int>(rgba[i + 0]);
        const int g = static_cast<int>(rgba[i + 1]);
        const int b = static_cast<int>(rgba[i + 2]);
        if (r > g + 50 && r > b + 50) cnt++;
    }
    return cnt;
}

} // namespace

// Cross-OS analytic unit test directly reproducing Issue #116's 16x16 opening/solid-wall test,
// subpixel shifts, odd trailing row/column reduction, near/far fallbacks, and truncated mip chains.
OOO_TEST(Issue116_AnalyticHiZCellCoverageAndOddDimensions) {
    // 1. Exact Issue #116 analytic test: 16x16 depth map = 0.2 except vertical strip x in [4, 8) = 1.0
    {
        const uint32_t W = 16u, H = 16u;
        std::vector<float> depth_open(W * H, 0.2f);
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 4u; x < 8u; ++x) {
                depth_open[y * W + x] = 1.0f;
            }
        }
        HiZPyramidCpu pyr_open;
        pyr_open.BuildFromDepthMip0(W, H, depth_open);

        uint32_t chosen_mip = 99u;
        uint32_t cells_read = 0u;
        // Projected rectangle [3, 9] x [3, 9] with nearest depth 0.6 MUST remain visible (not occluded!)
        CHECK(!TestProjectedRectHiZOccludedCpu(pyr_open, 3.0f, 3.0f, 9.0f, 9.0f, 0.6f, 0.0025f, &chosen_mip, &cells_read));
        // Must step past mip 2 (where endpoints span columns 0..2, diff=2) to mip 3 (diff=1)!
        CHECK_EQ(chosen_mip, 3u);

        // Replacing the strip with 0.2 (solid wall) MUST permit rejection!
        std::vector<float> depth_solid(W * H, 0.2f);
        HiZPyramidCpu pyr_solid;
        pyr_solid.BuildFromDepthMip0(W, H, depth_solid);
        CHECK(TestProjectedRectHiZOccludedCpu(pyr_solid, 3.0f, 3.0f, 9.0f, 9.0f, 0.6f, 0.0025f, &chosen_mip, &cells_read));
        CHECK_EQ(chosen_mip, 3u);
        CHECK_EQ(cells_read, 4u);

        // Subpixel shifts of the rectangle around [3, 9] must also stay visible with opening and cull with solid wall
        const float rects[][4] = {
            {3.01f, 3.01f, 8.99f, 8.99f},
            {2.99f, 2.99f, 9.01f, 9.01f},
            {3.5f,  3.5f,  8.5f,  8.5f},
            {3.2f,  7.1f,  8.8f,  7.9f}
        };
        for (const auto& rc : rects) {
            CHECK(!TestProjectedRectHiZOccludedCpu(pyr_open,  rc[0], rc[1], rc[2], rc[3], 0.6f));
            CHECK( TestProjectedRectHiZOccludedCpu(pyr_solid, rc[0], rc[1], rc[2], rc[3], 0.6f));
        }

        // Truncated mip pyramid (only 2 mips: 16x16 and 8x8 -> at mip 1, [3..9] maps to [1..4], diff=3):
        // Enumerating ALL covered cells must STILL detect the interior opening!
        HiZPyramidCpu pyr_trunc;
        pyr_trunc.BuildFromDepthMip0(W, H, depth_open, 2u);
        CHECK(!TestProjectedRectHiZOccludedCpu(pyr_trunc, 3.0f, 3.0f, 9.0f, 9.0f, 0.6f, 0.0025f, &chosen_mip, &cells_read));
        CHECK_EQ(chosen_mip, 1u);

        HiZPyramidCpu pyr_trunc_solid;
        pyr_trunc_solid.BuildFromDepthMip0(W, H, depth_solid, 2u);
        CHECK(TestProjectedRectHiZOccludedCpu(pyr_trunc_solid, 3.0f, 3.0f, 9.0f, 9.0f, 0.6f, 0.0025f, &chosen_mip, &cells_read));
        CHECK_EQ(cells_read, 16u); // 4x4 covered cells at mip 1
    }

    // 2. Single-pixel horizontal slit & 1-pixel vertical slit
    {
        const uint32_t W = 16u, H = 16u;
        std::vector<float> depth_h(W * H, 0.2f);
        for (uint32_t x = 0u; x < W; ++x) depth_h[6u * W + x] = 1.0f;
        HiZPyramidCpu pyr_h;
        pyr_h.BuildFromDepthMip0(W, H, depth_h);
        CHECK(!TestProjectedRectHiZOccludedCpu(pyr_h, 2.0f, 3.0f, 10.0f, 9.0f, 0.6f));
        // Object strictly above the slit [0, 3] is still occluded
        CHECK(TestProjectedRectHiZOccludedCpu(pyr_h, 2.0f, 0.0f, 5.0f, 3.0f, 0.6f));
    }

    // 3. Odd viewport dimensions (15x15, 17x13, 333x187): opening in trailing odd column/row MUST never be lost!
    {
        struct OddDim { uint32_t w; uint32_t h; };
        const OddDim dims[] = {{15u, 15u}, {17u, 13u}, {333u, 187u}};
        for (const auto& d : dims) {
            std::vector<float> solid(d.w * d.h, 0.2f);
            HiZPyramidCpu pyr_solid;
            pyr_solid.BuildFromDepthMip0(d.w, d.h, solid);

            // Opening in the very last (odd trailing) column x = w - 1
            std::vector<float> open_col = solid;
            for (uint32_t y = 0u; y < d.h; ++y) open_col[y * d.w + (d.w - 1u)] = 1.0f;
            HiZPyramidCpu pyr_col;
            pyr_col.BuildFromDepthMip0(d.w, d.h, open_col);

            const float x0 = static_cast<float>(d.w - 5u);
            const float x1 = static_cast<float>(d.w - 1u) + 0.5f;
            const float y0 = 2.0f;
            const float y1 = 8.0f;
            CHECK(!TestProjectedRectHiZOccludedCpu(pyr_col,   x0, y0, x1, y1, 0.6f));
            CHECK( TestProjectedRectHiZOccludedCpu(pyr_solid, x0, y0, x1, y1, 0.6f));

            // Opening in the very last (odd trailing) row y = h - 1
            std::vector<float> open_row = solid;
            for (uint32_t x = 0u; x < d.w; ++x) open_row[(d.h - 1u) * d.w + x] = 1.0f;
            HiZPyramidCpu pyr_row;
            pyr_row.BuildFromDepthMip0(d.w, d.h, open_row);

            const float ry0 = static_cast<float>(d.h - 5u);
            const float ry1 = static_cast<float>(d.h - 1u) + 0.5f;
            CHECK(!TestProjectedRectHiZOccludedCpu(pyr_row,   2.0f, ry0, 8.0f, ry1, 0.6f));
            CHECK( TestProjectedRectHiZOccludedCpu(pyr_solid, 2.0f, ry0, 8.0f, ry1, 0.6f));
        }
    }

    // 4. Conservative near-plane & far-plane fallbacks
    {
        std::vector<float> solid(16u * 16u, 0.2f);
        HiZPyramidCpu pyr;
        pyr.BuildFromDepthMip0(16u, 16u, solid);
        CHECK(!TestProjectedRectHiZOccludedCpu(pyr, 3.0f, 3.0f, 9.0f, 9.0f, 0.0f));
        CHECK(!TestProjectedRectHiZOccludedCpu(pyr, 3.0f, 3.0f, 9.0f, 9.0f, -0.1f));
        CHECK(!TestProjectedRectHiZOccludedCpu(pyr, 3.0f, 3.0f, 9.0f, 9.0f, 1.0f));
    }
}

// Live Apple Silicon Metal 3 GPU Two-Phase Hi-Z indirect vs direct draw parity test:
// exercises opening, solid wall (actual culling rejection), subpixel camera shifts, odd viewports, and camera cut.
OOO_TEST(Issue116_Metal3HiZOpeningSolidWallSubpixelOddViewportAndCameraCut) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Issue116_Metal3HiZOpeningSolidWallSubpixelOddViewportAndCameraCut: Metal 3 host required");
#else
    auto setInd = [](int val) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            cv->Set(val);
        }
    };
    const int saved_ind = [&]() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            return cv->GetInt();
        }
        return 1;
    }();

    struct ViewportCase { int w; int h; };
    const ViewportCase viewports[] = {{320, 180}, {333, 187}, {319, 179}};

    for (const auto& vp : viewports) {
        auto dev = CreateMetalRHIDevice();
        if (!dev || !dev->Initialize(vp.w, vp.h, true, nullptr)) {
            setInd(saved_ind);
            OOO_SKIP_TEST("Issue116_Metal3HiZOpeningSolidWallSubpixelOddViewportAndCameraCut: live Metal 3 unavailable");
        }

        std::vector<GpuVertex> half_wall_v, solid_wall_v, tgt_v;
        std::vector<uint32_t> half_wall_i, solid_wall_i, tgt_i;
        // Two foreground wall halves (each Y half-extent 180) leaving a narrow central vertical slit opening
        BuildBox116(half_wall_v, half_wall_i, 8.f, 180.f, 220.f);
        // Solid foreground wall closing the opening completely
        BuildBox116(solid_wall_v, solid_wall_i, 8.f, 400.f, 220.f);
        // Target cube behind the foreground walls (wider than the narrow slit so its projected bound straddles both walls + the slit!)
        BuildBox116(tgt_v, tgt_i, 18.f, 38.f, 38.f);

        const Uuid7 hw_id = Uuid7::New();
        const Uuid7 sw_id = Uuid7::New();
        const Uuid7 tg_id = Uuid7::New();
        CHECK(dev->UploadStaticMesh(hw_id, half_wall_v.data(), static_cast<uint32_t>(half_wall_v.size()),
                                    half_wall_i.data(), static_cast<uint32_t>(half_wall_i.size()), 1u));
        CHECK(dev->UploadStaticMesh(sw_id, solid_wall_v.data(), static_cast<uint32_t>(solid_wall_v.size()),
                                    solid_wall_i.data(), static_cast<uint32_t>(solid_wall_i.size()), 1u));
        CHECK(dev->UploadStaticMesh(tg_id, tgt_v.data(), static_cast<uint32_t>(tgt_v.size()),
                                    tgt_i.data(), static_cast<uint32_t>(tgt_i.size()), 1u));

        auto makeWall = [&](const Uuid7& id, uint32_t ic, const FVector& pos, float br) {
            RenderDrawItem d{};
            d.mesh_id = id;
            d.index_count = ic;
            d.uniforms.model = MakeModelMatrix(FTransform(pos));
            d.uniforms.base_color[0] = 0.25f; d.uniforms.base_color[1] = 0.25f;
            d.uniforms.base_color[2] = 0.28f; d.uniforms.base_color[3] = 1.0f;
            d.uniforms.material_params[0] = 0.85f;
            d.bound_origin[0] = static_cast<float>(pos.X);
            d.bound_origin[1] = static_cast<float>(pos.Y);
            d.bound_origin[2] = static_cast<float>(pos.Z);
            d.bound_radius = br;
            return d;
        };

        auto makeTarget = [&](const FVector& pos) {
            RenderDrawItem d{};
            d.mesh_id = tg_id;
            d.index_count = static_cast<uint32_t>(tgt_i.size());
            d.uniforms.model = MakeModelMatrix(FTransform(pos));
            d.uniforms.base_color[0] = 0.96f; d.uniforms.base_color[1] = 0.04f;
            d.uniforms.base_color[2] = 0.04f; d.uniforms.base_color[3] = 1.0f;
            d.uniforms.material_params[0] = 0.5f;
            d.bound_origin[0] = static_cast<float>(pos.X);
            d.bound_origin[1] = static_cast<float>(pos.Y);
            d.bound_origin[2] = static_cast<float>(pos.Z);
            d.bound_radius = 60.0f;
            return d;
        };

        const float aspect = static_cast<float>(vp.w) / static_cast<float>(vp.h);
        const FVector cam_pos(-360.0, 0.0, 60.0);
        const FVector cam_look(60.0, 0.0, 60.0);
        GpuFrameConstants frame = MakeFrame116(cam_pos, cam_look, aspect);

        // 1. Opening scene: left wall [-368..-8], right wall [+8..+368] => 16 cm vertical slit at Y in [-8, +8] (~9 px wide)
        // Target at X=+80, Y=0 has half-width 38 cm (~40 px wide), so its projected bound straddles BOTH walls AND the central slit!
        std::vector<RenderDrawItem> open_draws = {
            makeWall(hw_id, static_cast<uint32_t>(half_wall_i.size()), FVector(-120.0, -188.0, 60.0), 290.f),
            makeWall(hw_id, static_cast<uint32_t>(half_wall_i.size()), FVector(-120.0,  188.0, 60.0), 290.f),
            makeTarget(FVector(80.0, 0.0, 60.0))
        };

        auto renderAndCountRed = [&](int ind_mode, const GpuFrameConstants& f, const std::vector<RenderDrawItem>& ds, int frames_n) {
            setInd(ind_mode);
            std::vector<GpuHudQuad> hud;
            for (int i = 0; i < frames_n; ++i) {
                CHECK(dev->RenderFrame(f, ds, hud, nullptr));
            }
            std::vector<uint8_t> rgba;
            int rw = 0, rh = 0;
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
            CHECK_EQ(rw, vp.w);
            CHECK_EQ(rh, vp.h);
            return CountBrightRedPixels(rgba);
        };

        const int direct_open_red = renderAndCountRed(0, frame, open_draws, 2);
        const int indirect_open_red = renderAndCountRed(1, frame, open_draws, 3);
        CHECK(direct_open_red > 20);
        CHECK_EQ(indirect_open_red, direct_open_red);

        // 2. Solid wall scene: target completely occluded behind wall -> MUST be rejected by Hi-Z!
        std::vector<RenderDrawItem> solid_draws = {
            makeWall(sw_id, static_cast<uint32_t>(solid_wall_i.size()), FVector(-120.0, 0.0, 60.0), 460.f),
            makeTarget(FVector(80.0, 0.0, 60.0))
        };
        const int direct_solid_red = renderAndCountRed(0, frame, solid_draws, 2);
        const int indirect_solid_red = renderAndCountRed(1, frame, solid_draws, 3);
        const GpuIndirectStats solid_gs = dev->LastGpuDrivenStats();
        CHECK_EQ(direct_solid_red, 0);
        CHECK_EQ(indirect_solid_red, 0);
        CHECK(solid_gs.indirect_submitted >= 2u);
        CHECK(solid_gs.indirect_culled >= 1u);
        CHECK_EQ(solid_gs.two_phase_rescued, 0u);

        // 3. Subpixel camera shifts on odd viewport 333x187 (fractional Y/Z offsets across slit)
        if (vp.w == 333 && vp.h == 187) {
            const double shifts[] = {-0.75, -0.33, -0.11, 0.17, 0.42, 0.85};
            for (double sy : shifts) {
                GpuFrameConstants fs = MakeFrame116(FVector(cam_pos.X, cam_pos.Y + sy, cam_pos.Z + sy * 0.5),
                                                    FVector(cam_look.X, cam_look.Y + sy, cam_look.Z + sy * 0.5), aspect);
                const int d_red = renderAndCountRed(0, fs, open_draws, 1);
                const int i_red = renderAndCountRed(1, fs, open_draws, 3);
                CHECK(d_red > 20);
                CHECK_EQ(i_red, d_red);
            }

            // 4. Odd trailing right-edge opening near X = vp.w - 1
            // MakePerspectiveMatrixZUp uses 50 deg horizontal FOV -> right frustum edge is ~112cm at X=-120 and ~205cm at X=+80.
            // Wall at Y=-78 (hy=180) ends at Y=+102 (projects to Y=+187 at X=+80), leaving an ~18cm opening at the trailing right edge.
            std::vector<RenderDrawItem> edge_draws = {
                makeWall(hw_id, static_cast<uint32_t>(half_wall_i.size()), FVector(-120.0, -78.0, 60.0), 290.f),
                makeTarget(FVector(80.0, 195.0, 60.0))
            };
            const int d_edge = renderAndCountRed(0, frame, edge_draws, 1);
            const int i_edge = renderAndCountRed(1, frame, edge_draws, 3);
            CHECK(d_edge > 10);
            CHECK_EQ(i_edge, d_edge);

            // 5. Camera cut: populate Hi-Z with solid wall, then abruptly cut camera to face unoccluded target!
            (void)renderAndCountRed(1, frame, solid_draws, 2);
            // Cut camera behind the wall looking directly at target (prev_view_proj == view_proj, jitter_params[2] == 0)
            GpuFrameConstants cut_frame = MakeFrame116(FVector(-60.0, 0.0, 60.0), FVector(80.0, 0.0, 60.0), aspect);
            const int i_cut_red = renderAndCountRed(1, cut_frame, solid_draws, 1);
            const int d_cut_red = renderAndCountRed(0, cut_frame, solid_draws, 1);
            CHECK(d_cut_red > 100);
            CHECK_EQ(i_cut_red, d_cut_red);
        }

        std::printf("  [Issue116 Metal3 %dx%d] open(direct=%d,ind=%d) solid(direct=%d,ind=%d,culled=%u,rescued=%u)\n",
                    vp.w, vp.h, direct_open_red, indirect_open_red,
                    direct_solid_red, indirect_solid_red, solid_gs.indirect_culled, solid_gs.two_phase_rescued);

        dev->Shutdown();
    }

    setInd(saved_ind);
#endif
}
