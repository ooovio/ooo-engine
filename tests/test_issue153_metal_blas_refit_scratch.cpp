#include "test_framework.h"
#include "ooo/rhi.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

using namespace ooo;

namespace {

#if defined(__APPLE__)
struct SectionColor153 {
    float r, g, b;
};

constexpr SectionColor153 kSectionColors153[12] = {
    {0.92f, 0.12f, 0.12f}, // 0: red
    {0.12f, 0.88f, 0.16f}, // 1: green
    {0.14f, 0.24f, 0.94f}, // 2: blue
    {0.94f, 0.84f, 0.10f}, // 3: yellow
    {0.10f, 0.86f, 0.90f}, // 4: cyan
    {0.90f, 0.14f, 0.84f}, // 5: magenta
    {0.95f, 0.45f, 0.10f}, // 6: orange
    {0.48f, 0.92f, 0.14f}, // 7: lime
    {0.45f, 0.20f, 0.92f}, // 8: violet
    {0.92f, 0.16f, 0.46f}, // 9: rose
    {0.14f, 0.72f, 0.52f}, // 10: teal
    {0.88f, 0.88f, 0.88f}, // 11: light gray
};

void BuildDeformingMultiSectionMesh153(int pose_idx,
                                       std::vector<GpuVertex>& out_verts,
                                       std::vector<uint32_t>& out_indices,
                                       std::vector<std::pair<uint32_t, uint32_t>>& out_ranges) {
    out_verts.clear();
    out_indices.clear();
    out_ranges.clear();

    constexpr int kSections = 12;
    constexpr int kSubX = 2; // 2 columns per strip
    constexpr int kSubZ = 4; // 4 rows per strip -> 16 tris / 48 indices per section
    const float phase = static_cast<float>(pose_idx) * 0.19f;
    const float total_width = 360.0f;
    const float sec_w = total_width / static_cast<float>(kSections);

    for (int s = 0; s < kSections; ++s) {
        const uint32_t first_index = static_cast<uint32_t>(out_indices.size());
        const uint32_t base_v = static_cast<uint32_t>(out_verts.size());

        const float y0 = -0.5f * total_width + static_cast<float>(s) * sec_w + 1.0f;
        const float y1 = y0 + sec_w - 2.0f;
        const float z_wave = 18.0f * std::sin(phase + static_cast<float>(s) * 0.55f);
        const float x_wave = 26.0f * std::cos(phase * 0.7f + static_cast<float>(s) * 0.42f);

        for (int iz = 0; iz <= kSubZ; ++iz) {
            const float tz = static_cast<float>(iz) / static_cast<float>(kSubZ);
            for (int iy = 0; iy <= kSubX; ++iy) {
                const float ty = static_cast<float>(iy) / static_cast<float>(kSubX);
                const float y = y0 + (y1 - y0) * ty;
                const float bend_x = 12.0f * std::sin(phase * 1.3f + tz * 3.14159f + static_cast<float>(s) * 0.3f);
                const float x = 230.0f + x_wave + bend_x;
                const float z = 36.0f + z_wave + tz * 130.0f;

                GpuVertex v{};
                v.pos[0] = x;
                v.pos[1] = y;
                v.pos[2] = z;
                v.u = ty;
                v.v = tz;
                v.normal[0] = PackSNorm16(-1.0f);
                v.normal[1] = PackSNorm16(0.0f);
                v.normal[2] = PackSNorm16(0.0f);
                v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
                out_verts.push_back(v);
            }
        }

        const uint32_t stride = static_cast<uint32_t>(kSubX + 1);
        for (int iz = 0; iz < kSubZ; ++iz) {
            for (int iy = 0; iy < kSubX; ++iy) {
                const uint32_t v00 = base_v + static_cast<uint32_t>(iz) * stride + static_cast<uint32_t>(iy);
                const uint32_t v10 = v00 + 1u;
                const uint32_t v01 = v00 + stride;
                const uint32_t v11 = v01 + 1u;
                out_indices.push_back(v00);
                out_indices.push_back(v01);
                out_indices.push_back(v11);
                out_indices.push_back(v00);
                out_indices.push_back(v11);
                out_indices.push_back(v10);
            }
        }

        const uint32_t idx_count = static_cast<uint32_t>(out_indices.size()) - first_index;
        out_ranges.push_back({first_index, idx_count});
    }
}

void BuildFloorQuad153(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx) {
    verts.clear();
    idx.clear();
    const float pts[4][3] = {
        {-100.0f, -450.0f, 0.0f},
        { 500.0f, -450.0f, 0.0f},
        { 500.0f,  450.0f, 0.0f},
        {-100.0f,  450.0f, 0.0f},
    };
    for (int i = 0; i < 4; ++i) {
        GpuVertex v{};
        v.pos[0] = pts[i][0];
        v.pos[1] = pts[i][1];
        v.pos[2] = pts[i][2];
        v.u = (i == 1 || i == 2) ? 1.0f : 0.0f;
        v.v = (i >= 2) ? 1.0f : 0.0f;
        v.normal[0] = PackSNorm16(0.0f);
        v.normal[1] = PackSNorm16(0.0f);
        v.normal[2] = PackSNorm16(1.0f);
        v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
        verts.push_back(v);
    }
    idx = {0u, 1u, 2u, 0u, 2u, 3u};
}

GpuFrameConstants MakeFrame153(int w, int h) {
    GpuFrameConstants fc{};
    const FVector eye(-90.0, 0.0, 95.0);
    const FVector tgt(230.0, 0.0, 82.0);
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const GpuMat4 view = MakeLookAtMatrixZUp(eye, tgt, FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(74.0f, aspect, 5.0f, 15000.0f);
    fc.view_proj = MultiplyMat4(proj, view);
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.camera_pos[3] = 1.0f;
    fc.sun_dir[0] = -0.60f;
    fc.sun_dir[1] = 0.22f;
    fc.sun_dir[2] = 0.77f;
    fc.sun_dir[3] = 3.2f;
    fc.sun_color[0] = 1.0f;
    fc.sun_color[1] = 0.97f;
    fc.sun_color[2] = 0.92f;
    fc.sun_color[3] = 1.5f;
    fc.sky_color[0] = 0.65f;
    fc.sky_color[1] = 0.80f;
    fc.sky_color[2] = 1.0f;
    fc.sky_color[3] = 0.0f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.pp_grade[1] = 1.0f;
    fc.pp_grade[2] = 1.0f;
    fc.pp_fade_color[3] = 1.0f;
    fc.post_params[2] = 2.0f;
    // Enable HW RT + MultiBounce + Denoise + VioGI (no TAA so poses read back crisply)
    const uint32_t aaa_flags = 2u | 64u | 512u | 1024u;
    fc.jitter_params[2] = 0.0f;
    fc.jitter_params[3] = static_cast<float>(aaa_flags);
    return fc;
}

void SamplePatchRgb153(const std::vector<uint8_t>& rgba, int w, int h,
                       int x0, int y0, int x1, int y1,
                       double& out_r, double& out_g, double& out_b) {
    out_r = out_g = out_b = 0.0;
    const int cx0 = std::clamp(x0, 0, w);
    const int cy0 = std::clamp(y0, 0, h);
    const int cx1 = std::clamp(x1, cx0, w);
    const int cy1 = std::clamp(y1, cy0, h);
    size_t count = 0u;
    for (int y = cy0; y < cy1; ++y) {
        for (int x = cx0; x < cx1; ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            out_r += rgba[o + 0];
            out_g += rgba[o + 1];
            out_b += rgba[o + 2];
            ++count;
        }
    }
    if (count > 0u) {
        out_r /= static_cast<double>(count);
        out_g /= static_cast<double>(count);
        out_b /= static_cast<double>(count);
    }
}

double MeanAbsRgbDiff153(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    const size_t px = a.size() / 4u;
    for (size_t i = 0; i < px; ++i) {
        const size_t o = i * 4u;
        sum += std::abs(static_cast<double>(a[o + 0]) - static_cast<double>(b[o + 0]));
        sum += std::abs(static_cast<double>(a[o + 1]) - static_cast<double>(b[o + 1]));
        sum += std::abs(static_cast<double>(a[o + 2]) - static_cast<double>(b[o + 2]));
    }
    return sum / static_cast<double>(px * 3u);
}
#endif

} // namespace

OOO_TEST(Issue153_PlanBlasRefitScratchBatches_DisjointAlignmentAndMultiBatch) {
    // 1. Exact Issue #153 probe: parent BLAS + 12 subrange BLASes (13 ops) with tricky non-aligned scratch sizes
    {
        const std::vector<size_t> sizes = {
            4097u, 0u, 1u, 255u, 256u, 257u, 511u, 512u, 1025u, 2048u, 3333u, 6000u, 16385u
        };
        GpuBlasRefitScratchPlan plan{};
        CHECK(PlanBlasRefitScratchBatches(sizes, 256ull * 1024ull * 1024ull, plan, 256u));
        CHECK_EQ(plan.assignments.size(), sizes.size());
        CHECK_EQ(plan.batch_totals.size(), 1u);
        CHECK_EQ(plan.overlap_count, 0u);

        size_t running = 0u;
        for (size_t i = 0u; i < sizes.size(); ++i) {
            const auto& a = plan.assignments[i];
            CHECK_EQ(a.op_index, i);
            CHECK_EQ(a.batch_index, 0u);
            CHECK_EQ(a.offset % 256u, 0u);
            CHECK_EQ(a.aligned_size % 256u, 0u);
            CHECK(a.aligned_size >= std::max<size_t>(sizes[i], 256u));
            CHECK_EQ(a.offset, running);
            running += a.aligned_size;
        }
        CHECK_EQ(plan.batch_totals[0], running);
        CHECK_EQ(plan.max_batch_bytes, running);
    }

    // 2. Tight max_buffer_length forces deterministic multi-batch splitting with 0 overlaps per encoder
    {
        const std::vector<size_t> sizes(13u, 500u); // Each aligns to 512 bytes; 13 * 512 = 6656 bytes
        GpuBlasRefitScratchPlan plan{};
        // Cap at 2048 bytes -> 4 ops per batch -> 4 batches (4 + 4 + 4 + 1 = 13)
        CHECK(PlanBlasRefitScratchBatches(sizes, 2048u, plan, 256u));
        CHECK_EQ(plan.assignments.size(), 13u);
        CHECK_EQ(plan.batch_totals.size(), 4u);
        CHECK_EQ(plan.overlap_count, 0u);
        CHECK_EQ(plan.batch_totals[0], 2048u);
        CHECK_EQ(plan.batch_totals[1], 2048u);
        CHECK_EQ(plan.batch_totals[2], 2048u);
        CHECK_EQ(plan.batch_totals[3], 512u);
        CHECK_EQ(plan.max_batch_bytes, 2048u);

        // Verify offsets restart at 0 for each batch and stay strictly disjoint inside each batch
        for (size_t b = 0u; b < plan.batch_totals.size(); ++b) {
            size_t expected_off = 0u;
            for (const auto& a : plan.assignments) {
                if (a.batch_index != b) continue;
                CHECK_EQ(a.offset, expected_off);
                CHECK_EQ(a.aligned_size, 512u);
                expected_off += a.aligned_size;
            }
            CHECK_EQ(expected_off, plan.batch_totals[b]);
            CHECK(plan.batch_totals[b] <= 2048u);
        }
    }

    // 3. Failure & boundary cases: overflow, single op exceeding max_buffer_length, invalid alignment, empty input
    {
        GpuBlasRefitScratchPlan plan{};
        // Empty input succeeds cleanly
        CHECK(PlanBlasRefitScratchBatches({}, 4096u, plan, 256u));
        CHECK(plan.assignments.empty());
        CHECK(plan.batch_totals.empty());
        CHECK_EQ(plan.overlap_count, 0u);

        // Single op exceeds max_buffer_length -> must fail cleanly
        CHECK(!PlanBlasRefitScratchBatches({256u, 4097u, 256u}, 4096u, plan, 256u));
        CHECK(plan.assignments.empty());

        // Align-up integer overflow guard
        const size_t near_max = std::numeric_limits<size_t>::max() - 16u;
        CHECK(!PlanBlasRefitScratchBatches({near_max}, std::numeric_limits<size_t>::max(), plan, 256u));

        // max_buffer_length smaller than alignment -> must fail
        CHECK(!PlanBlasRefitScratchBatches({128u}, 128u, plan, 256u));

        // Non-power-of-two alignment -> must fail
        CHECK(!PlanBlasRefitScratchBatches({256u}, 4096u, plan, 300u));
    }
}

#if defined(__APPLE__)
OOO_TEST(Issue153_Metal3_MultiSectionDeformingBlasRefit_12Subranges_200Poses) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320;
    const int H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));

    const Uuid7 multi_mesh_id = Uuid7::New();
    const Uuid7 floor_mesh_id = Uuid7::New();

    // Upload glossy floor mirror so hardware RT queries actively intersect all 12 refit submesh BLASes
    std::vector<GpuVertex> floor_verts;
    std::vector<uint32_t> floor_indices;
    BuildFloorQuad153(floor_verts, floor_indices);
    CHECK(dev->UploadStaticMesh(floor_mesh_id,
                                floor_verts.data(), static_cast<uint32_t>(floor_verts.size()),
                                floor_indices.data(), static_cast<uint32_t>(floor_indices.size()), 1u));
    CHECK(dev->BuildRayTracingBLAS(floor_mesh_id));

    // Upload initial pose (pose 0) of 12-subrange deforming mesh, build parent BLAS + 12 cached submesh BLASes
    std::vector<GpuVertex> mesh_verts;
    std::vector<uint32_t> mesh_indices;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    BuildDeformingMultiSectionMesh153(0, mesh_verts, mesh_indices, ranges);
    CHECK_EQ(ranges.size(), 12u);

    CHECK(dev->UploadStaticMesh(multi_mesh_id,
                                mesh_verts.data(), static_cast<uint32_t>(mesh_verts.size()),
                                mesh_indices.data(), static_cast<uint32_t>(mesh_indices.size()), 1u));
    CHECK(dev->BuildRayTracingBLAS(multi_mesh_id));

    auto buildSceneItems = [&]() {
        std::vector<RenderDrawItem> draws;
        std::vector<RtInstanceDesc> rt_insts;
        draws.reserve(13u);
        rt_insts.reserve(13u);

        // Floor
        {
            RenderDrawItem fd{};
            fd.mesh_id = floor_mesh_id;
            fd.uniforms.model = MakeModelMatrix(FTransform::Identity);
            fd.prev_model = fd.uniforms.model;
            fd.uniforms.base_color[0] = 0.85f;
            fd.uniforms.base_color[1] = 0.85f;
            fd.uniforms.base_color[2] = 0.88f;
            fd.uniforms.base_color[3] = 1.0f;
            fd.uniforms.material_params[0] = 0.04f; // sharp mirror floor
            fd.uniforms.material_params[1] = 0.92f;
            fd.bound_radius = 1200.0f;
            draws.push_back(fd);

            RtInstanceDesc fi{};
            fi.mesh_id = floor_mesh_id;
            fi.transform = fd.uniforms.model;
            fi.mask = 0x01u;
            fi.albedo[0] = 0.85f; fi.albedo[1] = 0.85f; fi.albedo[2] = 0.88f;
            fi.roughness = 0.04f;
            rt_insts.push_back(fi);
        }

        // 12 subranges of the single deforming mesh
        for (size_t s = 0u; s < ranges.size(); ++s) {
            const auto& col = kSectionColors153[s];
            RenderDrawItem d{};
            d.mesh_id = multi_mesh_id;
            d.first_index = ranges[s].first;
            d.index_count = ranges[s].second;
            d.uniforms.model = MakeModelMatrix(FTransform::Identity);
            d.prev_model = d.uniforms.model;
            d.uniforms.base_color[0] = col.r;
            d.uniforms.base_color[1] = col.g;
            d.uniforms.base_color[2] = col.b;
            d.uniforms.base_color[3] = 1.0f;
            d.uniforms.material_params[0] = 0.55f;
            d.uniforms.material_params[1] = 0.0f;
            d.bound_radius = 600.0f;
            draws.push_back(d);

            RtInstanceDesc ri{};
            ri.mesh_id = multi_mesh_id;
            ri.first_index = ranges[s].first;
            ri.index_count = ranges[s].second;
            ri.transform = d.uniforms.model;
            ri.mask = 0x01u;
            ri.albedo[0] = col.r; ri.albedo[1] = col.g; ri.albedo[2] = col.b;
            ri.roughness = 0.55f;
            rt_insts.push_back(ri);
        }
        return std::make_pair(std::move(draws), std::move(rt_insts));
    };

    auto [draws, rt_insts] = buildSceneItems();
    CHECK(dev->BuildRayTracingTLAS(rt_insts));
    const GpuFrameConstants fc = MakeFrame153(W, H);
    CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));

    // Stress-test 200 changing poses: deform mesh, refit parent + 12 subranges, rebuild TLAS, render, verify readbacks
    constexpr int kTotalPoses = 200;
    const auto t_loop0 = std::chrono::steady_clock::now();
    double max_readback_ms = 0.0;
    std::vector<uint8_t> pose1_img, pose100_img, pose200_img;

    for (int pose = 1; pose <= kTotalPoses; ++pose) {
        BuildDeformingMultiSectionMesh153(pose, mesh_verts, mesh_indices, ranges);
        CHECK(dev->UploadStaticMesh(multi_mesh_id,
                                    mesh_verts.data(), static_cast<uint32_t>(mesh_verts.size()),
                                    mesh_indices.data(), static_cast<uint32_t>(mesh_indices.size()),
                                    static_cast<uint64_t>(pose + 1)));

        CHECK(dev->RefitRayTracingBLAS(multi_mesh_id));
        const GpuBlasRefitStats rs = dev->LastBlasRefitStats();
        CHECK_EQ(rs.op_count, 13u);     // 1 parent + 12 cached subranges
        CHECK(rs.batch_count >= 1u);
        CHECK_EQ(rs.overlap_count, 0u); // Strictly disjoint 256B-aligned scratch ranges!
        CHECK(rs.scratch_bytes >= 13u * 256u);
        CHECK_EQ(rs.error_cb_count, 0u);

        CHECK(dev->BuildRayTracingTLAS(rt_insts));
        CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));

        if (pose == 1 || pose == 50 || pose == 100 || pose == 150 || pose == 200) {
            std::vector<uint8_t> rgba;
            int rw = 0, rh = 0;
            const auto t_rb0 = std::chrono::steady_clock::now();
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
            const double rb_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_rb0).count();
            max_readback_ms = std::max(max_readback_ms, rb_ms);
            CHECK_EQ(rw, W);
            CHECK_EQ(rh, H);
            CHECK(rb_ms < 2500.0); // Bounded readback latency (no GPU hang/timeout stall)

            const GpuBlasRefitStats rs_done = dev->LastBlasRefitStats();
            CHECK_EQ(rs_done.error_cb_count, 0u);

            // Verify primary + secondary section colors (red, green, blue, yellow, cyan, magenta) remain distinct
            // across pose changes.
            int red_px = 0, green_px = 0, blue_px = 0, yellow_px = 0, cyan_px = 0, magenta_px = 0;
            for (int y = H / 4; y < (H * 3) / 4; ++y) {
                for (int x = W / 8; x < (W * 7) / 8; ++x) {
                    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
                    const int r = rgba[o + 0], g = rgba[o + 1], b = rgba[o + 2];
                    if (r > g + 40 && r > b + 40) ++red_px;
                    if (g > r + 40 && g > b + 40) ++green_px;
                    if (b > r + 40 && b > g + 40) ++blue_px;
                    if (r > b + 40 && g > b + 40 && std::abs(r - g) < 55) ++yellow_px;
                    if (g > r + 40 && b > r + 40 && std::abs(g - b) < 55) ++cyan_px;
                    if (r > g + 40 && b > g + 40 && std::abs(r - b) < 55) ++magenta_px;
                }
            }
            CHECK(red_px > 50);
            CHECK(green_px > 50);
            CHECK(blue_px > 50);
            CHECK(yellow_px > 30);
            CHECK(cyan_px > 30);
            CHECK(magenta_px > 30);

            // Verify mirror floor reflection band (lower strip y in [3*H/4, H-4)) where ONLY hardware RT rays
            // hitting the 12 refit submesh BLASes can produce the colorful red/green/blue reflections!
            int refl_red_px = 0, refl_green_px = 0, refl_blue_px = 0;
            for (int y = (H * 3) / 4; y < H - 4; ++y) {
                for (int x = W / 8; x < (W * 7) / 8; ++x) {
                    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
                    const int r = rgba[o + 0], g = rgba[o + 1], b = rgba[o + 2];
                    if (r > g + 25 && r > b + 25) ++refl_red_px;
                    if (g > r + 25 && g > b + 25) ++refl_green_px;
                    if (b > r + 25 && b > g + 25) ++refl_blue_px;
                }
            }
            CHECK(refl_red_px > 10);
            CHECK(refl_green_px > 10);
            CHECK(refl_blue_px > 10);

            if (pose == 1) pose1_img = std::move(rgba);
            else if (pose == 100) pose100_img = std::move(rgba);
            else if (pose == 200) pose200_img = std::move(rgba);
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_loop0).count();

    const GpuBlasRefitStats final_stats = dev->LastBlasRefitStats();
    CHECK_EQ(final_stats.op_count, 13u);
    CHECK_EQ(final_stats.overlap_count, 0u);
    CHECK_EQ(final_stats.completed_cb_count, static_cast<uint64_t>(kTotalPoses));
    CHECK_EQ(final_stats.error_cb_count, 0u);

    // Live Metal 3 multi-batch GPU refit verification: cap scratch per encoder to 1024B so the 13 ops
    // split across >= 4 sequential MTLAccelerationStructureCommandEncoders reusing one scratch buffer from offset 0!
    {
        dev->SetRayTracingRefitScratchBudgetCap(1024u);
        BuildDeformingMultiSectionMesh153(kTotalPoses, mesh_verts, mesh_indices, ranges);
        CHECK(dev->UploadStaticMesh(multi_mesh_id,
                                    mesh_verts.data(), static_cast<uint32_t>(mesh_verts.size()),
                                    mesh_indices.data(), static_cast<uint32_t>(mesh_indices.size()),
                                    static_cast<uint64_t>(kTotalPoses + 2)));
        CHECK(dev->RefitRayTracingBLAS(multi_mesh_id));
        CHECK(dev->BuildRayTracingTLAS(rt_insts));
        CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
        std::vector<uint8_t> mb_img;
        int mb_w = 0, mb_h = 0;
        CHECK(dev->ReadbackColorRGBA8(mb_img, mb_w, mb_h));

        const GpuBlasRefitStats mb_stats = dev->LastBlasRefitStats();
        CHECK_EQ(mb_stats.op_count, 13u);
        CHECK(mb_stats.batch_count >= 4u);
        CHECK_EQ(mb_stats.overlap_count, 0u);
        CHECK(mb_stats.scratch_bytes <= 1024u);
        CHECK_EQ(mb_stats.completed_cb_count, static_cast<uint64_t>(kTotalPoses + 1));
        CHECK_EQ(mb_stats.error_cb_count, 0u);

        // Multi-batch refit of identical pose 200 must match single-batch pose 200 visually (only tiny RT noise)!
        const double mb_diff = MeanAbsRgbDiff153(pose200_img, mb_img);
        CHECK(mb_diff < 5.0);

        // Live single-op overflow guard: cap < 256B must fail cleanly without GPU error
        dev->SetRayTracingRefitScratchBudgetCap(128u);
        CHECK(!dev->RefitRayTracingBLAS(multi_mesh_id));
        CHECK_EQ(dev->LastBlasRefitStats().error_cb_count, 0u);
        dev->SetRayTracingRefitScratchBudgetCap(0u);

        std::printf("  [Issue153 Metal3 MultiBatch] ops=%u batches=%u overlaps=%u scratch=%lluB completed=%llu errors=%llu diff_vs_single=%.2f\n",
                    mb_stats.op_count, mb_stats.batch_count, mb_stats.overlap_count,
                    static_cast<unsigned long long>(mb_stats.scratch_bytes),
                    static_cast<unsigned long long>(mb_stats.completed_cb_count),
                    static_cast<unsigned long long>(mb_stats.error_cb_count), mb_diff);
    }

    // Poses must visibly change rendered geometry/reflections (not stuck on pose 0!), including inside the RT mirror band
    const double diff_1_100 = MeanAbsRgbDiff153(pose1_img, pose100_img);
    const double diff_100_200 = MeanAbsRgbDiff153(pose100_img, pose200_img);
    CHECK(diff_1_100 > 1.5);
    CHECK(diff_100_200 > 1.5);

    double mirror_diff = 0.0;
    {
        size_t cnt = 0u;
        for (int y = (H * 3) / 4; y < H - 4; ++y) {
            for (int x = W / 8; x < (W * 7) / 8; ++x) {
                const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
                mirror_diff += std::abs(static_cast<double>(pose1_img[o + 0]) - static_cast<double>(pose100_img[o + 0]));
                mirror_diff += std::abs(static_cast<double>(pose1_img[o + 1]) - static_cast<double>(pose100_img[o + 1]));
                mirror_diff += std::abs(static_cast<double>(pose1_img[o + 2]) - static_cast<double>(pose100_img[o + 2]));
                ++cnt;
            }
        }
        mirror_diff /= static_cast<double>(std::max<size_t>(cnt * 3u, 1u));
    }
    CHECK(mirror_diff > 1.0);

    double r0 = 0, g0 = 0, b0 = 0;
    SamplePatchRgb153(pose200_img, W, H, W / 4, H / 3, (W * 3) / 4, (H * 2) / 3, r0, g0, b0);
    CHECK(r0 + g0 + b0 > 30.0);

    std::printf("  [Issue153 Metal3] 12 subranges x %d poses: ops=%u batches=%u overlaps=%u scratch=%lluB completed=%llu errors=%llu max_rb=%.1fms total=%.1fms diff(1->100)=%.2f diff(100->200)=%.2f rt_mirror_diff=%.2f\n",
                kTotalPoses, final_stats.op_count, final_stats.batch_count, final_stats.overlap_count,
                static_cast<unsigned long long>(final_stats.scratch_bytes),
                static_cast<unsigned long long>(final_stats.completed_cb_count),
                static_cast<unsigned long long>(final_stats.error_cb_count),
                max_readback_ms, total_ms, diff_1_100, diff_100_200, mirror_diff);

    dev->Shutdown();
}
#endif
