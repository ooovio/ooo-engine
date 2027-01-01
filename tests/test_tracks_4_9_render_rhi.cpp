#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/rhi.h"
#include "ooo/rhi_metal.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/rhi_cuda.h"
#include "ooo/bvh.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using namespace ooo;

namespace {

static void MakeUnitCubeMesh(std::vector<GpuVertex>& verts, std::vector<uint32_t>& indices, float half_ext = 50.0f) {
    verts.clear();
    indices.clear();
    struct Face { float n[3]; float p[4][3]; };
    const float h = half_ext;
    const Face faces[6] = {
        {{0,0,1},  {{-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h}}},
        {{0,0,-1}, {{-h,h,-h},{h,h,-h},{h,-h,-h},{-h,-h,-h}}},
        {{1,0,0},  {{h,-h,-h},{h,h,-h},{h,h,h},{h,-h,h}}},
        {{-1,0,0}, {{-h,h,-h},{-h,-h,-h},{-h,-h,h},{-h,h,h}}},
        {{0,1,0},  {{h,h,-h},{-h,h,-h},{-h,h,h},{h,h,h}}},
        {{0,-1,0}, {{-h,-h,-h},{h,-h,-h},{h,-h,h},{-h,-h,h}}}
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int c = 0; c < 4; ++c) {
            GpuVertex v{};
            v.pos[0] = faces[f].p[c][0];
            v.pos[1] = faces[f].p[c][1];
            v.pos[2] = faces[f].p[c][2];
            v.u = uvs[c][0];
            v.v = uvs[c][1];
            v.normal[0] = static_cast<int16_t>(faces[f].n[0] * 32767.0f);
            v.normal[1] = static_cast<int16_t>(faces[f].n[1] * 32767.0f);
            v.normal[2] = static_cast<int16_t>(faces[f].n[2] * 32767.0f);
            v.normal[3] = 0;
            v.color[0] = 255; v.color[1] = 255; v.color[2] = 255; v.color[3] = 255;
            verts.push_back(v);
        }
        indices.push_back(base + 0); indices.push_back(base + 1); indices.push_back(base + 2);
        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 3);
    }
}

} // namespace

OOO_TEST(Track4_MultiScatterGGXClearCoatContactShadowsEmissiveHWRTAndBlasRefit) {
    static_assert(sizeof(GpuRtInstanceMeta) == 32, "GpuRtInstanceMeta size");
    static_assert(sizeof(GpuFrameConstants) == 2240, "GpuFrameConstants size");
    static_assert(sizeof(GpuDrawUniforms) == 128, "GpuDrawUniforms size");
    static_assert(sizeof(BVHNode) == 32, "BVHNode size");

    OOO_SKIP_IF_NO_PLATFORM_GPU("Track4_MultiScatterGGXClearCoatContactShadowsEmissiveHWRTAndBlasRefit");
    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(256, 144, true, nullptr));

    std::vector<GpuVertex> cube_v;
    std::vector<uint32_t> cube_i;
    MakeUnitCubeMesh(cube_v, cube_i, 50.0f);

    const Uuid7 floor_id = Uuid7::New();
    const Uuid7 emissive_id = Uuid7::New();
    const Uuid7 coat_id = Uuid7::New();

    CHECK(dev->UploadStaticMesh(floor_id, cube_v.data(), static_cast<uint32_t>(cube_v.size()),
                                cube_i.data(), static_cast<uint32_t>(cube_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(emissive_id, cube_v.data(), static_cast<uint32_t>(cube_v.size()),
                                cube_i.data(), static_cast<uint32_t>(cube_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(coat_id, cube_v.data(), static_cast<uint32_t>(cube_v.size()),
                                cube_i.data(), static_cast<uint32_t>(cube_i.size()), 1u));

    if (dev->SupportsRayTracingApi()) {
        CHECK(dev->BuildRayTracingBLAS(floor_id));
        CHECK(dev->BuildRayTracingBLAS(emissive_id));
        CHECK(dev->BuildRayTracingBLAS(coat_id));

        // Deform coat mesh slightly and verify in-place BLAS refit succeeds
        std::vector<GpuVertex> deformed_v = cube_v;
        for (auto& v : deformed_v) v.pos[2] += 10.0f;
        CHECK(dev->UploadStaticMesh(coat_id, deformed_v.data(), static_cast<uint32_t>(deformed_v.size()),
                                    cube_i.data(), static_cast<uint32_t>(cube_i.size()), 2u));
        CHECK(dev->RefitRayTracingBLAS(coat_id));

        std::vector<RtInstanceDesc> rt_insts;
        {
            RtInstanceDesc d{};
            d.mesh_id = floor_id;
            d.transform = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(0, 0, -50), FVector(12, 12, 1)));
            d.albedo[0] = 0.7f; d.albedo[1] = 0.7f; d.albedo[2] = 0.7f;
            d.roughness = 0.75f;
            rt_insts.push_back(d);
        }
        {
            RtInstanceDesc d{};
            d.mesh_id = emissive_id;
            d.transform = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(180, 120, 60), FVector(1.2, 2.5, 2.0)));
            d.albedo[0] = 0.1f; d.albedo[1] = 0.9f; d.albedo[2] = 1.0f;
            d.roughness = 0.25f;
            d.emissive[0] = 0.0f; d.emissive[1] = 6.0f; d.emissive[2] = 8.0f;
            rt_insts.push_back(d);
        }
        {
            RtInstanceDesc d{};
            d.mesh_id = coat_id;
            d.transform = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(220, -40, 50), FVector(1.0, 1.0, 1.0)));
            d.albedo[0] = 0.85f; d.albedo[1] = 0.25f; d.albedo[2] = 0.15f;
            d.roughness = 0.45f;
            rt_insts.push_back(d);
        }
        CHECK(dev->BuildRayTracingTLAS(rt_insts));
        CHECK(dev->HasRayTracingTLAS());
    }

    GpuFrameConstants frame{};
    const FVector cam_pos(-260.0, 0.0, 150.0);
    const FVector look_at(180.0, 0.0, 50.0);
    GpuMat4 view = MakeLookAtMatrixZUp(cam_pos, look_at, FVector(0, 0, 1));
    GpuMat4 proj = MakePerspectiveMatrixZUp(60.0f, 256.0f / 144.0f, 10.0f, 50000.0f);
    frame.view_proj = MultiplyMat4(proj, view);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.camera_pos[0] = static_cast<float>(cam_pos.X);
    frame.camera_pos[1] = static_cast<float>(cam_pos.Y);
    frame.camera_pos[2] = static_cast<float>(cam_pos.Z);
    frame.camera_pos[3] = 1.0f;
    frame.sun_dir[0] = 0.45f; frame.sun_dir[1] = -0.35f; frame.sun_dir[2] = 0.82f; frame.sun_dir[3] = 3.2f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.96f; frame.sun_color[2] = 0.88f; frame.sun_color[3] = 1.0f;
    frame.sky_color[0] = 0.40f; frame.sky_color[1] = 0.62f; frame.sky_color[2] = 0.92f; frame.sky_color[3] = 0.0f;
    frame.scene_tint[0] = 1.0f; frame.scene_tint[1] = 1.0f; frame.scene_tint[2] = 1.0f; frame.scene_tint[3] = 1.0f;
    frame.post_params[0] = 0.0f; frame.post_params[1] = 0.25f; frame.post_params[2] = 10.0f; frame.post_params[3] = 0.0f;
    frame.pp_grade[0] = 0.0f; frame.pp_grade[1] = 1.0f; frame.pp_grade[2] = 1.0f; frame.pp_grade[3] = 0.0f;
    frame.shadow_params[0] = 1.0f;
    // Enable GTAO(1) + VioGI(2) + Bloom(4) + RT(64) + Clouds(256) + MultiBounce(512) + SVGF(1024) + ContactShadows(4096)
    const uint32_t flags = 1u | 2u | 4u | 64u | 256u | 512u | 1024u | 4096u;
    frame.jitter_params[3] = static_cast<float>(flags);

    std::vector<RenderDrawItem> draws;
    auto pushDraw = [&](const Uuid7& mid, const FTransform& xf, float r, float g, float b, float rough, float met, float wet) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.vertex_count = static_cast<uint32_t>(cube_v.size());
        d.index_count = static_cast<uint32_t>(cube_i.size());
        d.uniforms.model = MakeModelMatrix(xf);
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = rough;
        d.uniforms.material_params[1] = met;
        d.uniforms.material_params[2] = wet;
        d.geometry_revision = 1u;
        draws.push_back(d);
    };
    pushDraw(floor_id, FTransform(FRotator::ZeroRotator, FVector(0, 0, -50), FVector(12, 12, 1)), 0.7f, 0.7f, 0.7f, 0.75f, 0.0f, 0.0f);
    pushDraw(emissive_id, FTransform(FRotator::ZeroRotator, FVector(180, 120, 60), FVector(1.2, 2.5, 2.0)), 0.1f, 3.0f, 3.5f, 0.25f, 0.0f, 0.0f);
    pushDraw(coat_id, FTransform(FRotator::ZeroRotator, FVector(220, -40, 50), FVector(1.0, 1.0, 1.0)), 0.85f, 0.25f, 0.15f, 0.55f, 0.85f, 0.90f);

    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 256);
    CHECK_EQ(rh, 144);
    uint64_t luma_sum = 0;
    for (size_t i = 0; i < rgba.size(); i += 4) luma_sum += rgba[i] + rgba[i + 1] + rgba[i + 2];
    CHECK(luma_sum > 100000ULL);

    auto timings = dev->LastPassTimings();
    CHECK(timings.size() > 3u);
    auto vram = dev->GetGpuMemoryBreakdown();
    CHECK(vram.size() > 2u);

    // 10,000-instance GPU-driven indirect culling stress test (6,000 visible in front, 4,000 behind camera)
    if (dev->SupportsIndirectDraw()) {
        std::vector<GpuIndirectDrawRecord> recs;
        recs.reserve(10000);
        for (uint32_t i = 0; i < 10000u; ++i) {
            GpuIndirectDrawRecord r{};
            r.model = MakeModelMatrix(FTransform::Identity);
            if (i < 6000u) {
                r.bound_center_radius[0] = 300.0f + static_cast<float>(i % 100u) * 5.0f;
                r.bound_center_radius[1] = static_cast<float>((static_cast<int>(i % 20u) - 10) * 10);
                r.bound_center_radius[2] = 60.0f;
                r.bound_center_radius[3] = 25.0f;
            } else {
                r.bound_center_radius[0] = -2500.0f - static_cast<float>(i % 100u) * 10.0f;
                r.bound_center_radius[1] = 0.0f;
                r.bound_center_radius[2] = 60.0f;
                r.bound_center_radius[3] = 10.0f;
            }
            r.index_count = 36u;
            r.mesh_slot = i;
            recs.push_back(r);
        }
        uint32_t vis_count = 0u;
        CHECK(dev->ExecuteIndirectCullAndCount(frame, recs, vis_count));
        CHECK_EQ(vis_count, 6000u);
    }

    dev->Shutdown();
}

OOO_TEST(Track9_DX12VulkanFullShaderParityAndCudaBvhRefitXpbdCloth) {
    // 1. DX12 HLSL SM 6.x parity (now includes GpuRtInstanceMeta, FmsEms, coat_spec, ContactShadows 4096u)
    std::string dx_rep;
    CHECK(ValidateDX12ShaderParity(&dx_rep));
    CHECK(dx_rep.find("VERIFIED") != std::string::npos);

    // 2. Vulkan 1.3 GLSL 4.60 full 14-stage parity + RHI RT/Indirect/MemoryBreakdown/Timings
    std::string vk_rep;
    CHECK(ValidateVulkanShaderParity(&vk_rep));
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    CHECK(vk->Initialize(128, 72, true, nullptr));

    std::vector<GpuVertex> cv;
    std::vector<uint32_t> ci;
    MakeUnitCubeMesh(cv, ci, 30.0f);
    const Uuid7 vk_mesh = Uuid7::New();
    CHECK(vk->UploadStaticMesh(vk_mesh, cv.data(), static_cast<uint32_t>(cv.size()),
                               ci.data(), static_cast<uint32_t>(ci.size()), 1u));
    const auto vk_rt_cap = vk->GetRayTracingCapabilities();
    if (!vk_rt_cap.api_supported) {
        CHECK(!vk_rt_cap.HasDedicatedAcceleration());
    }
    CHECK(vk->BuildRayTracingBLAS(vk_mesh));
    CHECK(vk->RefitRayTracingBLAS(vk_mesh));
    RtInstanceDesc inst{};
    inst.mesh_id = vk_mesh;
    inst.transform = MakeModelMatrix(FTransform::Identity);
    inst.emissive[0] = 2.0f;
    CHECK(vk->BuildRayTracingTLAS({inst}));
    CHECK(vk->HasRayTracingTLAS());

    GpuFrameConstants frame{};
    GpuMat4 view = MakeLookAtMatrixZUp(FVector(-300, 0, 120), FVector(200, 0, 60), FVector(0, 0, 1));
    GpuMat4 proj = MakePerspectiveMatrixZUp(60.0f, 16.0f / 9.0f, 10.0f, 50000.0f);
    frame.view_proj = MultiplyMat4(proj, view);
    frame.sky_color[0] = 0.35f; frame.sky_color[1] = 0.55f; frame.sky_color[2] = 0.85f;
    CHECK(vk->RenderFrame(frame, {}, {}, nullptr));
    CHECK(vk->LastPassTimings().size() > 0u);
    CHECK(vk->GetGpuMemoryBreakdown().size() > 2u);

    std::vector<GpuIndirectDrawRecord> vkrecs(10000);
    for (uint32_t i = 0; i < 10000u; ++i) {
        vkrecs[i].model = MakeModelMatrix(FTransform::Identity);
        vkrecs[i].bound_center_radius[0] = (i < 5500u) ? 400.0f : -3000.0f;
        vkrecs[i].bound_center_radius[1] = 0.0f;
        vkrecs[i].bound_center_radius[2] = 60.0f;
        vkrecs[i].bound_center_radius[3] = 20.0f;
        vkrecs[i].index_count = 36u;
    }
    uint32_t vk_vis = 0u;
    CHECK(vk->ExecuteIndirectCullAndCount(frame, vkrecs, vk_vis));
    CHECK_EQ(vk_vis, 5500u);
    vk->Shutdown();

    // 3. CUDA 12-kernel parity + Dynamic BVH Refit + XPBD Cloth Solver
    std::string cuda_rep;
    CHECK(ValidateCudaKernelParity(&cuda_rep));
    CHECK(cuda_rep.find("12/12 kernels") != std::string::npos);

    // Build a 16-triangle BVH, deform vertices upward by +250cm, refit and verify AABB + bit-exact parity
    std::vector<BVHTriangle> tris;
    for (int i = 0; i < 16; ++i) {
        BVHTriangle t{};
        float ox = static_cast<float>(i) * 40.0f;
        t.v0[0] = ox;        t.v0[1] = 0.0f;  t.v0[2] = 0.0f;
        t.v1[0] = ox + 30.f; t.v1[1] = 0.0f;  t.v1[2] = 0.0f;
        t.v2[0] = ox;        t.v2[1] = 30.0f; t.v2[2] = 10.0f;
        tris.push_back(t);
    }
    BVHMesh bvh;
    std::vector<BVHTriangle> tris_copy = tris;
    bvh.Build(std::move(tris_copy));
    CHECK(!bvh.IsEmpty());

    std::vector<BVHTriangle> deformed = bvh.Triangles();
    for (auto& t : deformed) {
        t.v0[2] += 250.0f;
        t.v1[2] += 250.0f;
        t.v2[2] += 250.0f;
    }
    std::vector<BVHNode> nodes_cpu = bvh.Nodes();
    std::vector<BVHNode> nodes_cuda = bvh.Nodes();
    CpuReferenceRefitBvh(nodes_cpu, deformed, bvh.TriIndices());
    CHECK(CudaRefitBvh(nodes_cuda, deformed, bvh.TriIndices()));
    CHECK_NEAR(nodes_cuda[0].bmin[2], 250.0f, 1e-3f);
    CHECK_NEAR(nodes_cuda[0].bmax[2], 260.0f, 1e-3f);
    CHECK_EQ(std::memcmp(nodes_cpu.data(), nodes_cuda.data(), nodes_cpu.size() * sizeof(BVHNode)), 0);

    // XPBD Cloth 4x4 grid pinned along top row (z=200), stepped 20 frames with gravity + wind
    constexpr int kN = 4;
    std::vector<float> pos_cpu(kN * kN * 4, 0.0f);
    std::vector<float> vel_cpu(kN * kN * 3, 0.0f);
    for (int y = 0; y < kN; ++y) {
        for (int x = 0; x < kN; ++x) {
            const size_t id = static_cast<size_t>(y * kN + x);
            pos_cpu[id * 4 + 0] = static_cast<float>(x) * 20.0f;
            pos_cpu[id * 4 + 1] = 0.0f;
            pos_cpu[id * 4 + 2] = 200.0f - static_cast<float>(y) * 20.0f;
            pos_cpu[id * 4 + 3] = (y == 0) ? 0.0f : 1.0f; // pin top row
        }
    }
    std::vector<FVioCudaClothConstraint> cons;
    for (int y = 0; y < kN; ++y) {
        for (int x = 0; x < kN; ++x) {
            uint32_t id = static_cast<uint32_t>(y * kN + x);
            if (x + 1 < kN) cons.push_back({id, id + 1u, 20.0f, 1e-5f});
            if (y + 1 < kN) cons.push_back({id, id + static_cast<uint32_t>(kN), 20.0f, 1e-5f});
        }
    }
    auto pos_cuda = pos_cpu;
    auto vel_cuda = vel_cpu;
    const float grav[3] = {0.0f, 0.0f, -980.0f};
    const float wind[3] = {0.0f, 420.0f, 0.0f};
    for (int step = 0; step < 20; ++step) {
        CpuReferenceStepXpbdCloth(pos_cpu, vel_cpu, cons, grav, wind, 1.0f / 60.0f, 4);
        CHECK(CudaStepXpbdCloth(pos_cuda, vel_cuda, cons, grav, wind, 1.0f / 60.0f, 4));
    }
    // Top row stayed pinned at z=200, y=0; bottom row swayed in +Y under wind
    CHECK_NEAR(pos_cuda[2], 200.0f, 1e-4f);
    CHECK(pos_cuda[(3 * kN + 1) * 4 + 1] > 2.0f);
    float max_err = 0.0f;
    for (size_t i = 0; i < pos_cpu.size(); ++i) {
        max_err = std::max(max_err, std::fabs(pos_cpu[i] - pos_cuda[i]));
    }
    CHECK(max_err < 1e-3f);
}
