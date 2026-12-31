#include "test_framework.h"

#include "ooovio/rhi_cuda.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

class MockTemporalUpscaler final : public ooovio::IVioTemporalUpscalerProvider {
public:
    MockTemporalUpscaler(ooovio::EVioTemporalUpscalerKind kind, std::string name)
        : id_(ooovio::Uuid7::New()), kind_(kind), name_(std::move(name)) {}

    ooovio::Uuid7 ProviderId() const override { return id_; }
    ooovio::EVioTemporalUpscalerKind Kind() const override { return kind_; }
    std::string Name() const override { return name_; }
    bool IsAvailable() const override { return true; }

    bool ExecuteUpscale(const ooovio::FVioTemporalUpscalerDispatchDesc& desc) override {
        if (!desc.input_rgba8 || !desc.output_rgba8 ||
            desc.input_width <= 0 || desc.input_height <= 0 ||
            desc.output_width <= 0 || desc.output_height <= 0) {
            return false;
        }
        ++dispatch_count;
        for (int y = 0; y < desc.output_height; ++y) {
            const int sy = (y * desc.input_height) / desc.output_height;
            for (int x = 0; x < desc.output_width; ++x) {
                const int sx = (x * desc.input_width) / desc.output_width;
                const size_t src = (static_cast<size_t>(sy) * desc.input_width + sx) * 4u;
                const size_t dst = (static_cast<size_t>(y) * desc.output_width + x) * 4u;
                desc.output_rgba8[dst + 0] = desc.input_rgba8[src + 0];
                desc.output_rgba8[dst + 1] = desc.input_rgba8[src + 1];
                desc.output_rgba8[dst + 2] = desc.input_rgba8[src + 2];
                desc.output_rgba8[dst + 3] = 255u;
            }
        }
        return true;
    }

    uint32_t dispatch_count = 0;

private:
    ooovio::Uuid7 id_;
    ooovio::EVioTemporalUpscalerKind kind_;
    std::string name_;
};

} // namespace

// ============================================================================
// Issue #16: Per-Frame CUDA Graph Simulation Chain & Temporal Upscaler Hook
// ============================================================================

OOOVIO_TEST(Issue16_CudaSimGraphChainCaptureReplayAndParity) {
    // 1. Build a 4-vertex quad mesh with 2 bones, 1 morph delta, 6 indices
    std::vector<ooovio::GpuSkinVertex> in_verts(4);
    const float coords[4][3] = {
        {0.0f, 0.0f, 0.0f},
        {100.0f, 0.0f, 0.0f},
        {100.0f, 100.0f, 0.0f},
        {0.0f, 100.0f, 0.0f},
    };
    for (uint32_t i = 0; i < 4u; ++i) {
        in_verts[i].pos[0] = coords[i][0];
        in_verts[i].pos[1] = coords[i][1];
        in_verts[i].pos[2] = coords[i][2];
        in_verts[i].source_vertex_id = i;
        in_verts[i].normal[2] = ooovio::PackSNorm16(1.0f);
        in_verts[i].bone_indices[0] = 0;
        in_verts[i].bone_weights[0] = ooovio::PackUNorm8(1.0f);
    }
    std::vector<ooovio::GpuMat4> bones(2);
    bones[0] = ooovio::MakeModelMatrix(FTransform(FRotator(0.0, 0.0, 0.0), FVector(10.0, 20.0, 30.0)));
    bones[1] = ooovio::MakeModelMatrix(FTransform::Identity);
    std::vector<ooovio::GpuMorphDelta> deltas(1);
    deltas[0] = {{0.0f, 0.0f, 5.0f}, 1u, {0.0f, 0.0f, 0.0f}, 1.0f};
    const std::vector<uint32_t> indices = {0, 1, 2, 0, 2, 3};
    std::vector<ooovio::GpuVertex> out_verts(4);

    // 2. 8-particle cloth patch (top row pinned inv_mass=0, bottom row dynamic inv_mass=1)
    std::vector<float> cloth_pos(8u * 4u, 0.0f);
    std::vector<float> cloth_vel(8u * 3u, 0.0f);
    for (uint32_t i = 0; i < 8u; ++i) {
        cloth_pos[i * 4u + 0u] = static_cast<float>(i % 4u) * 25.0f;
        cloth_pos[i * 4u + 1u] = static_cast<float>(i / 4u) * 25.0f;
        cloth_pos[i * 4u + 2u] = 200.0f;
        cloth_pos[i * 4u + 3u] = (i < 4u) ? 0.0f : 1.0f;
    }
    std::vector<ooovio::FVioCudaClothConstraint> constraints;
    for (uint32_t x = 0; x < 4u; ++x) {
        constraints.push_back({x, x + 4u, 25.0f, 0.001f});
    }

    // 3. Minimal 4x4x4 SDF GI volume
    ooovio::CollisionWorld cw;
    ooovio::FVioGlobalSDF sdf;
    sdf.BuildFromCollisionWorld(cw, FVector(-200.0, -200.0, -200.0), FVector(200.0, 200.0, 200.0), 4, 4, 4);
    ooovio::GpuFrameConstants frame{};
    frame.sun_dir[0] = 0.0f; frame.sun_dir[1] = 0.0f; frame.sun_dir[2] = 1.0f; frame.sun_dir[3] = 3.0f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.95f; frame.sun_color[2] = 0.9f; frame.sun_color[3] = 1.0f;
    frame.sky_color[0] = 0.4f; frame.sky_color[1] = 0.6f; frame.sky_color[2] = 0.9f; frame.sky_color[3] = 1.0f;
    std::vector<ooovio::FVioSHIrradiance> gi_probes;

    ooovio::FVioCudaSimGraphChain chain;
    CHECK(chain.ChainId().IsValid());

    ooovio::FVioCudaSimChainDesc desc{};
    desc.in_verts = in_verts.data();
    desc.vertex_count = 4u;
    desc.bones = bones.data();
    desc.bone_count = 2u;
    desc.morph_deltas = deltas.data();
    desc.morph_delta_count = 1u;
    desc.out_verts = out_verts.data();
    desc.indices = indices.data();
    desc.index_count = static_cast<uint32_t>(indices.size());
    desc.cloth_pos_inv_mass = &cloth_pos;
    desc.cloth_vel = &cloth_vel;
    desc.cloth_constraints = &constraints;
    desc.gi_sdf = &sdf;
    desc.gi_frame = &frame;
    desc.gi_bounds_min = sdf.BoundsMin();
    desc.gi_bounds_max = sdf.BoundsMax();
    desc.gi_nx = 2; desc.gi_ny = 2; desc.gi_nz = 2;
    desc.out_gi_probes = &gi_probes;

    const float initial_free_z = cloth_pos[4u * 4u + 2u];
    for (int f = 0; f < 4; ++f) {
        CHECK(chain.ExecuteFrame(desc));
    }

    const ooovio::FVioCudaSimGraphStats st = chain.GetStats();
    CHECK_EQ(st.chain_id, chain.ChainId());
    CHECK_EQ(st.capture_count, 1u);
    CHECK_EQ(st.replay_count, 3u);
    CHECK((st.active_stage_mask & ooovio::VioCudaSimStage_Skinning) != 0u);
    CHECK((st.active_stage_mask & ooovio::VioCudaSimStage_Normals) != 0u);
    CHECK((st.active_stage_mask & ooovio::VioCudaSimStage_XpbdCloth) != 0u);
    CHECK((st.active_stage_mask & ooovio::VioCudaSimStage_GiProbeUpdate) != 0u);

    // Verify skinning parity against CPU reference & gravity motion on dynamic cloth particle
    std::vector<ooovio::GpuVertex> ref_verts(4);
    ooovio::CpuReferenceSkinAndMorph(in_verts.data(), 4u, bones.data(), 2u, deltas.data(), 1u, ref_verts.data());
    for (uint32_t i = 0; i < 4u; ++i) {
        CHECK_NEAR(out_verts[i].pos[0], ref_verts[i].pos[0], 1e-3);
        CHECK_NEAR(out_verts[i].pos[1], ref_verts[i].pos[1], 1e-3);
        CHECK_NEAR(out_verts[i].pos[2], ref_verts[i].pos[2], 1e-3);
    }
    CHECK(cloth_pos[4u * 4u + 2u] < initial_free_z);
    CHECK_EQ(gi_probes.size(), 8u);

    // Topology change (8 vertices) triggers clean graph re-capture
    in_verts.resize(8, in_verts[0]);
    out_verts.resize(8);
    desc.in_verts = in_verts.data();
    desc.vertex_count = 8u;
    desc.out_verts = out_verts.data();
    CHECK(chain.ExecuteFrame(desc));
    CHECK_EQ(chain.GetStats().capture_count, 2u);
}

OOOVIO_TEST(Issue16_TemporalUpscalerHookAndProviderRegistry) {
    CHECK(ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::UltraQuality) >
          ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::Quality));
    CHECK(ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::Quality) >
          ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::Balanced));
    CHECK(ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::Balanced) >
          ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::Performance));
    CHECK(ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::Performance) >
          ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::UltraPerformance));

    auto& reg = ooovio::FVioTemporalUpscalerRegistry::Get();
    const auto base_providers = reg.QueryAvailableProviders();
    bool has_builtin_taa = false;
    for (const auto& info : base_providers) {
        if (info.kind == ooovio::EVioTemporalUpscalerKind::BuiltInVioTaa && info.available) {
            has_builtin_taa = true;
        }
    }
    CHECK(has_builtin_taa);

    auto mock_dlss = std::make_shared<MockTemporalUpscaler>(
        ooovio::EVioTemporalUpscalerKind::NvidiaDlssStreamline, "Mock DLSS Streamline");
    auto mock_fsr3 = std::make_shared<MockTemporalUpscaler>(
        ooovio::EVioTemporalUpscalerKind::AmdFsr3, "Mock AMD FSR 3");

    const ooovio::Uuid7 dlss_id = reg.RegisterProvider(mock_dlss);
    const ooovio::Uuid7 fsr3_id = reg.RegisterProvider(mock_fsr3);
    CHECK(dlss_id.IsValid());
    CHECK(fsr3_id.IsValid());
    CHECK(dlss_id != fsr3_id);

    auto found_dlss = reg.FindProviderById(dlss_id);
    auto found_fsr3 = reg.FindProviderById(fsr3_id);
    CHECK(found_dlss != nullptr);
    CHECK(found_fsr3 != nullptr);

    std::vector<uint8_t> in_img(8u * 8u * 4u, 180u);
    std::vector<uint8_t> out_img(16u * 16u * 4u, 0u);
    ooovio::FVioTemporalUpscalerDispatchDesc d{};
    d.input_width = 8; d.input_height = 8;
    d.output_width = 16; d.output_height = 16;
    d.input_rgba8 = in_img.data();
    d.output_rgba8 = out_img.data();

    CHECK(found_dlss->ExecuteUpscale(d));
    CHECK_EQ(mock_dlss->dispatch_count, 1u);
    CHECK_EQ(out_img[0], 180u);
    CHECK_EQ(out_img[3], 255u);

    CHECK(found_fsr3->ExecuteUpscale(d));
    CHECK_EQ(mock_fsr3->dispatch_count, 1u);

    CHECK(reg.UnregisterProvider(dlss_id));
    CHECK(reg.UnregisterProvider(fsr3_id));
    CHECK(reg.FindProviderById(dlss_id) == nullptr);
    CHECK(reg.FindProviderById(fsr3_id) == nullptr);
}

OOOVIO_TEST(Issue16_LiveCudaGraph5StageReplayAnd1080p4kProfile) {
    const auto cuda_info = ooovio::QueryCudaDeviceInfo();
    if (!cuda_info.available) {
        OOOVIO_SKIP_TEST("Live CUDA GPU unavailable on this host");
    }

    // 1. Build all 5 active simulation stages
    constexpr uint32_t kVerts = 256u;
    std::vector<ooovio::GpuSkinVertex> in_verts(kVerts);
    for (uint32_t i = 0; i < kVerts; ++i) {
        in_verts[i].pos[0] = static_cast<float>(i % 16u) * 20.0f;
        in_verts[i].pos[1] = static_cast<float>(i / 16u) * 20.0f;
        in_verts[i].pos[2] = 0.0f;
        in_verts[i].source_vertex_id = i;
        in_verts[i].normal[2] = ooovio::PackSNorm16(1.0f);
        in_verts[i].bone_indices[0] = 0;
        in_verts[i].bone_weights[0] = ooovio::PackUNorm8(1.0f);
    }
    std::vector<ooovio::GpuMat4> bones(2);
    bones[0] = ooovio::MakeModelMatrix(FTransform(FRotator(0.0, 0.0, 0.0), FVector(5.0, -3.0, 12.0)));
    bones[1] = ooovio::MakeModelMatrix(FTransform::Identity);
    std::vector<ooovio::GpuMorphDelta> deltas(1);
    deltas[0] = {{0.0f, 0.0f, 2.5f}, 1u, {0.0f, 0.0f, 0.0f}, 1.0f};
    std::vector<uint32_t> indices;
    for (uint32_t y = 0; y < 15u; ++y) {
        for (uint32_t x = 0; x < 15u; ++x) {
            const uint32_t a = y * 16u + x;
            indices.push_back(a); indices.push_back(a + 1u); indices.push_back(a + 16u);
            indices.push_back(a + 1u); indices.push_back(a + 17u); indices.push_back(a + 16u);
        }
    }
    std::vector<ooovio::GpuVertex> out_verts(kVerts);

    // Stage 3: 2-leaf BVH (root + 2 leaves)
    std::vector<ooovio::BVHTriangle> bvh_tris(2);
    bvh_tris[0] = ooovio::BVHTriangle{{-10.0f, -10.0f, 0.0f}, {20.0f, -10.0f, 0.0f}, {0.0f, 30.0f, 15.0f}, 0u};
    bvh_tris[1] = ooovio::BVHTriangle{{50.0f, 0.0f, -5.0f}, {90.0f, 10.0f, 5.0f}, {60.0f, 40.0f, 25.0f}, 0u};
    std::vector<uint32_t> bvh_tidx = {0u, 1u};
    std::vector<ooovio::BVHNode> bvh_nodes_gpu(3);
    bvh_nodes_gpu[0].left_or_first = 1u; bvh_nodes_gpu[0].count = 0u;
    bvh_nodes_gpu[1].left_or_first = 0u; bvh_nodes_gpu[1].count = 1u;
    bvh_nodes_gpu[2].left_or_first = 1u; bvh_nodes_gpu[2].count = 1u;
    auto bvh_nodes_ref = bvh_nodes_gpu;
    ooovio::CpuReferenceRefitBvh(bvh_nodes_ref, bvh_tris, bvh_tidx);

    // Stage 4: 16-particle XPBD cloth
    std::vector<float> cloth_pos_gpu(16u * 4u, 0.0f);
    std::vector<float> cloth_vel_gpu(16u * 3u, 0.0f);
    for (uint32_t i = 0; i < 16u; ++i) {
        cloth_pos_gpu[i * 4u + 0u] = static_cast<float>(i % 4u) * 25.0f;
        cloth_pos_gpu[i * 4u + 1u] = static_cast<float>(i / 4u) * 25.0f;
        cloth_pos_gpu[i * 4u + 2u] = 200.0f;
        cloth_pos_gpu[i * 4u + 3u] = (i < 4u) ? 0.0f : 1.0f;
    }
    std::vector<ooovio::FVioCudaClothConstraint> constraints;
    for (uint32_t x = 0; x < 4u; ++x) {
        for (uint32_t y = 0; y < 3u; ++y) {
            constraints.push_back({y * 4u + x, (y + 1u) * 4u + x, 25.0f, 0.001f});
        }
    }
    auto cloth_pos_ref = cloth_pos_gpu;
    auto cloth_vel_ref = cloth_vel_gpu;

    // Stage 5: 4x4x4 SDF GI volume
    ooovio::CollisionWorld cw;
    ooovio::FVioGlobalSDF sdf;
    sdf.BuildFromCollisionWorld(cw, FVector(-200.0, -200.0, -200.0), FVector(200.0, 200.0, 200.0), 4, 4, 4);
    ooovio::GpuFrameConstants frame{};
    frame.sun_dir[0] = 0.3f; frame.sun_dir[1] = 0.2f; frame.sun_dir[2] = 0.93f; frame.sun_dir[3] = 3.0f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.95f; frame.sun_color[2] = 0.88f; frame.sun_color[3] = 1.0f;
    frame.sky_color[0] = 0.35f; frame.sky_color[1] = 0.55f; frame.sky_color[2] = 0.9f; frame.sky_color[3] = 1.0f;
    std::vector<ooovio::FVioSHIrradiance> gi_probes_gpu;
    std::vector<ooovio::FVioSHIrradiance> gi_probes_ref;
    ooovio::CpuReferenceTraceSdfGIProbes(sdf, frame, sdf.BoundsMin(), sdf.BoundsMax(), 2, 2, 2, gi_probes_ref);

    ooovio::FVioCudaSimGraphChain chain;
    ooovio::FVioCudaSimChainDesc desc{};
    desc.in_verts = in_verts.data();
    desc.vertex_count = kVerts;
    desc.bones = bones.data();
    desc.bone_count = 2u;
    desc.morph_deltas = deltas.data();
    desc.morph_delta_count = 1u;
    desc.out_verts = out_verts.data();
    desc.indices = indices.data();
    desc.index_count = static_cast<uint32_t>(indices.size());
    desc.bvh_nodes = &bvh_nodes_gpu;
    desc.bvh_tris = &bvh_tris;
    desc.bvh_tri_indices = &bvh_tidx;
    desc.cloth_pos_inv_mass = &cloth_pos_gpu;
    desc.cloth_vel = &cloth_vel_gpu;
    desc.cloth_constraints = &constraints;
    desc.gi_sdf = &sdf;
    desc.gi_frame = &frame;
    desc.gi_bounds_min = sdf.BoundsMin();
    desc.gi_bounds_max = sdf.BoundsMax();
    desc.gi_nx = 2; desc.gi_ny = 2; desc.gi_nz = 2;
    desc.out_gi_probes = &gi_probes_gpu;

    // 1 capture + 15 replays
    double replay_ms_sum = 0.0;
    for (int f = 0; f < 16; ++f) {
        CHECK(chain.ExecuteFrame(desc));
        if (f > 0) replay_ms_sum += chain.GetStats().last_exec_ms;
        ooovio::CpuReferenceStepXpbdCloth(cloth_pos_ref, cloth_vel_ref, constraints,
                                          desc.cloth_gravity, desc.cloth_wind,
                                          desc.cloth_dt, desc.cloth_solver_iterations);
    }

    const ooovio::FVioCudaSimGraphStats st = chain.GetStats();
    CHECK(st.used_cuda_graph_exec);
    CHECK_EQ(st.capture_count, 1u);
    CHECK_EQ(st.replay_count, 15u);
    CHECK_EQ(st.active_stage_mask, 0x1Fu);

    // Parity checks (< 1e-4) against CPU references
    std::vector<ooovio::GpuVertex> ref_verts(kVerts);
    ooovio::CpuReferenceSkinAndMorph(in_verts.data(), kVerts, bones.data(), 2u, deltas.data(), 1u, ref_verts.data());
    double max_skin_err = 0.0;
    for (uint32_t i = 0; i < kVerts; ++i) {
        for (int a = 0; a < 3; ++a) {
            max_skin_err = std::max(max_skin_err,
                                    static_cast<double>(std::fabs(out_verts[i].pos[a] - ref_verts[i].pos[a])));
        }
    }
    CHECK(max_skin_err < 1e-4);

    double max_bvh_err = 0.0;
    for (size_t i = 0; i < bvh_nodes_gpu.size(); ++i) {
        for (int a = 0; a < 3; ++a) {
            max_bvh_err = std::max(max_bvh_err,
                                   static_cast<double>(std::fabs(bvh_nodes_gpu[i].bmin[a] - bvh_nodes_ref[i].bmin[a])));
            max_bvh_err = std::max(max_bvh_err,
                                   static_cast<double>(std::fabs(bvh_nodes_gpu[i].bmax[a] - bvh_nodes_ref[i].bmax[a])));
        }
    }
    CHECK(max_bvh_err < 1e-4);

    double max_cloth_err = 0.0;
    for (size_t i = 0; i < cloth_pos_gpu.size(); ++i) {
        max_cloth_err = std::max(max_cloth_err,
                                 static_cast<double>(std::fabs(cloth_pos_gpu[i] - cloth_pos_ref[i])));
    }
    CHECK(max_cloth_err < 1e-4);

    CHECK_EQ(gi_probes_gpu.size(), gi_probes_ref.size());
    double max_gi_err = 0.0;
    for (size_t i = 0; i < gi_probes_gpu.size(); ++i) {
        const auto* gp = reinterpret_cast<const float*>(&gi_probes_gpu[i]);
        const auto* rp = reinterpret_cast<const float*>(&gi_probes_ref[i]);
        for (int k = 0; k < 16; ++k) {
            max_gi_err = std::max(max_gi_err, static_cast<double>(std::fabs(gp[k] - rp[k])));
        }
    }
    CHECK(max_gi_err < 1e-4);

    std::printf("  [Issue16 CUDA Graph 5-Stage] %s avg_replay=%.3fms max_err(skin=%.2e bvh=%.2e cloth=%.2e gi=%.2e)\n",
                cuda_info.device_name.c_str(), replay_ms_sum / 15.0,
                max_skin_err, max_bvh_err, max_cloth_err, max_gi_err);

    // 2. Live 1920x1080 and 3840x2160 10-frame profile on CudaRHIDevice
    auto profileRes = [&](int w, int h) -> double {
        auto rhi = ooovio::CreateCudaRHIDevice();
        CHECK(rhi != nullptr);
        CHECK(rhi->Initialize(w, h, true, nullptr));

        std::vector<ooovio::GpuVertex> qv(4);
        const float qp[4][3] = {{-200,-200,0},{200,-200,0},{200,200,0},{-200,200,0}};
        for (int i = 0; i < 4; ++i) {
            qv[i].pos[0] = qp[i][0]; qv[i].pos[1] = qp[i][1]; qv[i].pos[2] = qp[i][2];
            qv[i].normal[2] = ooovio::PackSNorm16(1.0f);
            qv[i].color[0] = 180; qv[i].color[1] = 200; qv[i].color[2] = 140; qv[i].color[3] = 255;
        }
        const std::vector<uint32_t> qi = {0, 1, 2, 0, 2, 3};
        ooovio::RenderDrawItem item{};
        item.mesh_id = ooovio::Uuid7::New();
        item.uniforms.model = ooovio::MakeModelMatrix(FTransform::Identity);
        item.uniforms.base_color[0] = 0.7f; item.uniforms.base_color[1] = 0.8f;
        item.uniforms.base_color[2] = 0.55f; item.uniforms.base_color[3] = 1.0f;
        item.uniforms.material_params[0] = 0.5f; item.uniforms.material_params[1] = 0.0f;
        item.uniforms.material_params[2] = 0.0f; item.uniforms.material_params[3] = 0.0f;
        item.vertices = qv.data(); item.vertex_count = 4u;
        item.indices = qi.data(); item.index_count = 6u;
        item.cast_shadow = true; item.in_shadow_range = true;

        ooovio::GpuFrameConstants fc{};
        fc.view_proj = ooovio::MakeModelMatrix(FTransform::Identity);
        fc.camera_pos[2] = 300.0f;
        fc.sun_dir[0] = 0.4f; fc.sun_dir[1] = 0.3f; fc.sun_dir[2] = 0.86f; fc.sun_dir[3] = 3.0f;
        fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.90f; fc.sun_color[3] = 1.0f;
        fc.sky_color[0] = 0.4f; fc.sky_color[1] = 0.6f; fc.sky_color[2] = 0.9f; fc.sky_color[3] = 1.0f;
        fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;

        // Warmup
        rhi->RenderFrame(fc, {item}, {}, nullptr);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) rhi->RenderFrame(fc, {item}, {}, nullptr);
        const double avg_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / 10.0;
        const double gpu_ms = rhi->LastFrameGpuMs();
        rhi->Shutdown();
        std::printf("  [Issue16 CUDA Profile] %dx%d avg_frame=%.3fms (%.1f FPS) last_gpu=%.3fms\n",
                    w, h, avg_ms, avg_ms > 0.0 ? 1000.0 / avg_ms : 0.0, gpu_ms);
        return avg_ms;
    };
    const double ms_1080p = profileRes(1920, 1080);
    const double ms_4k = profileRes(3840, 2160);
    CHECK(ms_1080p > 0.0 && ms_4k > 0.0);

    // 3. Verify temporal upscaler presets are ordered & positive
    CHECK(ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::UltraPerformance) > 0.0f);
    CHECK(ooovio::RecommendedUpscalerRenderScale(ooovio::EVioUpscalerQualityPreset::UltraQuality) < 1.0f);
}
