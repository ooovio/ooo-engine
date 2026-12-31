#include "test_framework.h"

#include "ooovio/rhi_cuda.h"

#include <cmath>
#include <cstdint>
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
