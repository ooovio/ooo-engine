#include "test_framework.h"
#include "ooo/rhi.h"
#include "ooo/mcp_server.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt123 {
    std::string name;
    int prev = 0;
    bool had = false;
    ScopedCvarInt123(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt123() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

TSharedPtr<FJsonObject> CallMcp123(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
    const std::string req =
        "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
        ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + tool +
        "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) return nullptr;
    const TSharedPtr<FJsonObject>* result = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), result) || !result || !*result) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*result)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
    FString txt;
    if (!(*content)[0] || (*content)[0]->Type != EJson::Object ||
        !(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), payload)) return nullptr;
    return payload;
}

bool InitMcp123(McpServer& srv) {
    const std::string init_req =
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue123-test","version":"1.0"}}})";
    const std::string r = srv.HandleJsonRpcMessage(init_req);
    return r.find("\"serverInfo\"") != std::string::npos;
}

#if defined(__APPLE__)
void BuildQuadMesh123(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx,
                      const FVector& center, const FVector& tangent_u, const FVector& tangent_v,
                      const FVector& normal, float half_u, float half_v) {
    verts.clear();
    idx.clear();
    const FVector p0 = center - tangent_u * half_u - tangent_v * half_v;
    const FVector p1 = center + tangent_u * half_u - tangent_v * half_v;
    const FVector p2 = center + tangent_u * half_u + tangent_v * half_v;
    const FVector p3 = center - tangent_u * half_u + tangent_v * half_v;

    auto makeV = [&](const FVector& p, float u, float v) {
        GpuVertex gv{};
        gv.pos[0] = static_cast<float>(p.X);
        gv.pos[1] = static_cast<float>(p.Y);
        gv.pos[2] = static_cast<float>(p.Z);
        gv.u = u;
        gv.v = v;
        gv.normal[0] = PackSNorm16(static_cast<float>(normal.X));
        gv.normal[1] = PackSNorm16(static_cast<float>(normal.Y));
        gv.normal[2] = PackSNorm16(static_cast<float>(normal.Z));
        gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
        return gv;
    };
    verts.push_back(makeV(p0, 0.f, 0.f));
    verts.push_back(makeV(p1, 1.f, 0.f));
    verts.push_back(makeV(p2, 1.f, 1.f));
    verts.push_back(makeV(p3, 0.f, 1.f));

    // Include both windings so rasterization and RT intersection always register hits regardless of face culling
    idx = {0u, 1u, 2u, 0u, 2u, 3u, 0u, 2u, 1u, 0u, 3u, 2u};
}

GpuFrameConstants MakeTestFrame123(int w, int h, const FVector& eye, const FVector& target, uint32_t aaa_flags) {
    GpuFrameConstants fc{};
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const GpuMat4 view = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(60.0f, aspect, 10.0f, 20000.0f);
    fc.view_proj = MultiplyMat4(proj, view);
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.camera_pos[3] = 1.0f;
    fc.sun_dir[0] = 0.45f;
    fc.sun_dir[1] = 0.35f;
    fc.sun_dir[2] = 0.82f;
    fc.sun_dir[3] = 3.0f;
    fc.sun_color[0] = 1.0f;
    fc.sun_color[1] = 0.96f;
    fc.sun_color[2] = 0.90f;
    fc.sun_color[3] = 1.4f;
    fc.sky_color[0] = 0.65f;
    fc.sky_color[1] = 0.80f;
    fc.sky_color[2] = 1.0f;
    fc.sky_color[3] = 0.0f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.pp_grade[1] = 1.0f;
    fc.pp_grade[2] = 1.0f;
    fc.pp_fade_color[3] = 1.0f;
    fc.post_params[2] = 2.0f;
    fc.jitter_params[2] = 1.0f; // Enable history validity where applicable
    fc.jitter_params[3] = static_cast<float>(aaa_flags);
    return fc;
}

RenderDrawItem MakeQuadDrawItem123(const Uuid7& mesh_id, float r, float g, float b, float metallic, float roughness) {
    RenderDrawItem d{};
    d.mesh_id = mesh_id;
    d.uniforms.model = MakeModelMatrix(FTransform::Identity);
    d.prev_model = d.uniforms.model;
    d.uniforms.base_color[0] = r;
    d.uniforms.base_color[1] = g;
    d.uniforms.base_color[2] = b;
    d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = roughness;
    d.uniforms.material_params[1] = metallic;
    d.uniforms.material_params[2] = 0.0f;
    d.uniforms.material_flags[3] = 0.0f;
    d.bound_radius = 2000.0f;
    d.cast_shadow = false;
    return d;
}

RtInstanceDesc MakeRtInst123(const Uuid7& mesh_id, float r, float g, float b, float roughness) {
    RtInstanceDesc inst{};
    inst.mesh_id = mesh_id;
    inst.transform = MakeModelMatrix(FTransform::Identity);
    inst.mask = 0xFFu;
    inst.albedo[0] = r;
    inst.albedo[1] = g;
    inst.albedo[2] = b;
    inst.roughness = roughness;
    return inst;
}

double MeanRgbDiff123(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double sum = 0.0;
    const size_t px = a.size() / 4u;
    for (size_t i = 0; i < px; ++i) {
        const size_t o = i * 4u;
        const double dr = std::abs(static_cast<double>(a[o + 0]) - static_cast<double>(b[o + 0]));
        const double dg = std::abs(static_cast<double>(a[o + 1]) - static_cast<double>(b[o + 1]));
        const double db = std::abs(static_cast<double>(a[o + 2]) - static_cast<double>(b[o + 2]));
        sum += (dr + dg + db) / 3.0;
    }
    return sum / static_cast<double>(px);
}
#endif

} // namespace

OOO_TEST(Issue123_RtRayBudgetHonestUpperBoundsAndSeparatedPurposes) {
    GpuRayTracingProbeInput probe{};
    probe.backend = RHIBackendType::Metal3;
    probe.device_name = "Apple M2 Ultra";
    probe.available = true;
    probe.api_supported = true;
    probe.is_apple_gpu = true;
    probe.supports_apple9_plus = false;
    const GpuRayTracingCapabilities cap = ClassifyRayTracingCapabilities(probe);

    auto eval = [&](int q_override, bool mb, bool restir, uint32_t rw = 1280u, uint32_t rh = 720u) {
        GpuRtBudgetInput in{};
        in.caps = cap;
        in.rt_cvar_mode = 1;
        in.quality_override = q_override;
        in.allow_multibounce = mb;
        in.allow_restir = restir;
        in.allow_denoise = true;
        in.render_width = rw;
        in.render_height = rh;
        return SelectRayTracingBudget(in);
    };

    // 1. Off: zero queries everywhere
    {
        const GpuRtBudget b = eval(0, true, true);
        CHECK(b.tier == ERayTracingQualityTier::Off);
        CHECK_EQ(b.sky_visibility_rays_per_sample, 0u);
        CHECK_EQ(b.short_ao_rays_per_sample, 0u);
        CHECK_EQ(b.shadow_rays_per_px, 0u);
        CHECK_EQ(b.refl_rays_per_px, 0u);
        CHECK_EQ(b.max_reflection_bounces, 0u);
        CHECK_EQ(b.gi_candidates_per_px, 0u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 0u);
        CHECK_EQ(b.max_rays_per_internal_sample, 0u);
        CHECK_EQ(b.max_rays_per_pixel, 0u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 0.0, 1e-6);
    }

    // 2. Low (quarter-res 320x180): 1 sky vis + 1 short AO + 1 primary refl = 3 rays/internal sample (0.1875/display px)
    {
        const GpuRtBudget b = eval(1, true, true);
        CHECK(b.tier == ERayTracingQualityTier::Low);
        CHECK_EQ(b.resolution_divisor, 4u);
        CHECK_EQ(b.internal_width, 320u);
        CHECK_EQ(b.internal_height, 180u);
        CHECK_EQ(b.sky_visibility_rays_per_sample, 1u);
        CHECK_EQ(b.short_ao_rays_per_sample, 1u);
        CHECK_EQ(b.shadow_rays_per_px, 2u);
        CHECK_EQ(b.refl_rays_per_px, 1u);
        CHECK_EQ(b.max_reflection_bounces, 1u);
        CHECK_EQ(b.gi_candidates_per_px, 0u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 0u);
        CHECK_EQ(b.max_bounces, 1u);
        CHECK(!b.multibounce_enabled);
        CHECK_EQ(b.max_rays_per_internal_sample, 3u);
        CHECK_EQ(b.max_rays_per_pixel, 3u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 3.0 / 16.0, 1e-6);
    }

    // 3. Medium with multi-bounce enabled (half-res 640x360): 1 sky + 1 AO + 1 refl (1-bounce cap!) + 1 GI + 2 sec vis = 6
    {
        const GpuRtBudget b = eval(2, true, true);
        CHECK(b.tier == ERayTracingQualityTier::Medium);
        CHECK_EQ(b.resolution_divisor, 2u);
        CHECK_EQ(b.internal_width, 640u);
        CHECK_EQ(b.internal_height, 360u);
        CHECK_EQ(b.sky_visibility_rays_per_sample, 1u);
        CHECK_EQ(b.short_ao_rays_per_sample, 1u);
        CHECK_EQ(b.shadow_rays_per_px, 2u);
        CHECK_EQ(b.refl_rays_per_px, 1u);
        CHECK_EQ(b.max_reflection_bounces, 1u);
        CHECK_EQ(b.max_bounces, 1u);
        CHECK_EQ(b.gi_candidates_per_px, 1u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 2u);
        CHECK(b.multibounce_enabled);
        CHECK(!b.restir_enabled);
        CHECK_EQ(b.max_rays_per_internal_sample, 6u);
        CHECK_EQ(b.max_rays_per_pixel, 6u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 6.0 / 4.0, 1e-6);
    }

    // 4. Medium with multi-bounce disabled: drops cleanly to simple 3-ray kernel budget
    {
        const GpuRtBudget b = eval(2, false, true);
        CHECK(b.tier == ERayTracingQualityTier::Medium);
        CHECK_EQ(b.max_reflection_bounces, 1u);
        CHECK_EQ(b.gi_candidates_per_px, 0u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 0u);
        CHECK(!b.multibounce_enabled);
        CHECK_EQ(b.max_rays_per_internal_sample, 3u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 3.0 / 4.0, 1e-6);
    }

    // 5. High with multi-bounce + ReSTIR: 1 sky + 1 AO + 2 refl (2-bounce) + 2 GI + 3 sec vis = 9 (2.25/display px)
    {
        const GpuRtBudget b = eval(3, true, true);
        CHECK(b.tier == ERayTracingQualityTier::High);
        CHECK_EQ(b.sky_visibility_rays_per_sample, 1u);
        CHECK_EQ(b.short_ao_rays_per_sample, 1u);
        CHECK_EQ(b.shadow_rays_per_px, 2u);
        CHECK_EQ(b.refl_rays_per_px, 2u);
        CHECK_EQ(b.max_reflection_bounces, 2u);
        CHECK_EQ(b.max_bounces, 2u);
        CHECK_EQ(b.gi_candidates_per_px, 2u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 3u);
        CHECK(b.multibounce_enabled);
        CHECK(b.restir_enabled);
        CHECK_EQ(b.max_rays_per_internal_sample, 9u);
        CHECK_EQ(b.max_rays_per_pixel, 9u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 9.0 / 4.0, 1e-6);
    }

    // 6. High with multi-bounce enabled & ReSTIR disabled: 1 sky + 1 AO + 2 refl + 1 GI + 2 sec vis = 7 (1.75/display px)
    {
        const GpuRtBudget b = eval(3, true, false);
        CHECK(b.tier == ERayTracingQualityTier::High);
        CHECK_EQ(b.refl_rays_per_px, 2u);
        CHECK_EQ(b.max_reflection_bounces, 2u);
        CHECK_EQ(b.gi_candidates_per_px, 1u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 2u);
        CHECK(b.multibounce_enabled);
        CHECK(!b.restir_enabled);
        CHECK_EQ(b.max_rays_per_internal_sample, 7u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 7.0 / 4.0, 1e-6);
    }

    // 7. High with multi-bounce disabled: 1-bounce cap + 0 GI + 0 sec vis = 3 (0.75/display px)
    {
        const GpuRtBudget b = eval(3, false, true);
        CHECK(b.tier == ERayTracingQualityTier::High);
        CHECK_EQ(b.refl_rays_per_px, 1u);
        CHECK_EQ(b.max_reflection_bounces, 1u);
        CHECK_EQ(b.gi_candidates_per_px, 0u);
        CHECK_EQ(b.secondary_visibility_rays_per_sample, 0u);
        CHECK(!b.multibounce_enabled);
        CHECK(!b.restir_enabled);
        CHECK_EQ(b.max_rays_per_internal_sample, 3u);
        CHECK_NEAR(b.max_rays_per_display_pixel_avg, 3.0 / 4.0, 1e-6);
    }
}

#if defined(__APPLE__)
OOO_TEST(Issue123_Metal3_DiagnosticQueryCountsAndBounceCapEnforcement) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320;
    const int H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));

    // Normal hot path starts with diagnostics disabled
    CHECK(!dev->IsRayTracingDiagnosticsEnabled());

    // Opt in to diagnostic counter pipelines (lazily compiled with OOO_RT_DIAG_COUNTERS=1)
    dev->SetRayTracingDiagnosticsEnabled(true);
    CHECK(dev->IsRayTracingDiagnosticsEnabled());

    // Upload reusable scene quads keyed by UUIDv7
    const Uuid7 id_sky_behind = Uuid7::New();
    const Uuid7 id_diffuse_plane = Uuid7::New();
    const Uuid7 id_mirror_a = Uuid7::New();
    const Uuid7 id_mirror_b = Uuid7::New();
    const Uuid7 id_floor = Uuid7::New();
    const Uuid7 id_offscreen_wall = Uuid7::New();

    auto uploadQuad = [&](const Uuid7& id, const FVector& c, const FVector& u, const FVector& v,
                          const FVector& n, float hu, float hv) {
        std::vector<GpuVertex> verts;
        std::vector<uint32_t> idx;
        BuildQuadMesh123(verts, idx, c, u, v, n, hu, hv);
        CHECK(dev->UploadStaticMesh(id, verts.data(), static_cast<uint32_t>(verts.size()),
                                    idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev->BuildRayTracingBLAS(id));
    };

    // Distant mesh behind camera (keeps TLAS active for sky-only frame)
    uploadQuad(id_sky_behind, FVector(-600.0, 0.0, 100.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
               FVector(1.0, 0.0, 0.0), 100.0f, 100.0f);

    // Diffuse plane directly in front of camera (at X=+150 facing -X, open sky behind camera)
    uploadQuad(id_diffuse_plane, FVector(150.0, 0.0, 100.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
               FVector(-1.0, 0.0, 0.0), 600.0f, 500.0f);

    // Opposing mirrors: Mirror A at X=+150 facing -X; Mirror B at X=-150 facing +X (behind camera!)
    uploadQuad(id_mirror_a, FVector(150.0, 0.0, 100.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
               FVector(-1.0, 0.0, 0.0), 600.0f, 500.0f);
    uploadQuad(id_mirror_b, FVector(-150.0, 0.0, 100.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
               FVector(1.0, 0.0, 0.0), 900.0f, 700.0f);

    // Floor + behind-camera offscreen blocker wall for offscreen secondary visibility verification
    uploadQuad(id_floor, FVector(200.0, 0.0, 0.0), FVector(1.0, 0.0, 0.0), FVector(0.0, 1.0, 0.0),
               FVector(0.0, 0.0, 1.0), 800.0f, 800.0f);
    uploadQuad(id_offscreen_wall, FVector(-140.0, 0.0, 200.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
               FVector(1.0, 0.0, 0.0), 1000.0f, 600.0f);

    auto runDiagnosticFrame = [&](uint32_t div, uint32_t max_refl, uint32_t gi_cands, uint32_t aaa_flags,
                                  const FVector& eye, const FVector& target,
                                  const std::vector<RenderDrawItem>& draws,
                                  const std::vector<RtInstanceDesc>& rt_insts) -> GpuRtDiagnosticQueryCounts {
        dev->SetRayTracingResolutionDivisor(div);
        GpuRtDispatchLimits lim{};
        lim.max_reflection_bounces = max_refl;
        lim.gi_candidates_per_sample = gi_cands;
        dev->SetRayTracingDispatchLimits(lim);
        CHECK(dev->BuildRayTracingTLAS(rt_insts));
        const GpuFrameConstants fc = MakeTestFrame123(W, H, eye, target, aaa_flags);
        CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
        dev->WaitForGpuPassTimings();
        return dev->LastRayTracingDiagnosticQueryCounts();
    };

    const FVector cam_eye(0.0, 0.0, 100.0);
    const FVector cam_fwd(200.0, 0.0, 100.0);

    // ------------------------------------------------------------------------
    // Case 1: Sky-only frame (camera looks at clear sky; TLAS exists behind camera)
    // ------------------------------------------------------------------------
    {
        const std::vector<RenderDrawItem> draws = {MakeQuadDrawItem123(id_sky_behind, 0.5f, 0.5f, 0.5f, 0.0f, 0.85f)};
        const std::vector<RtInstanceDesc> insts = {MakeRtInst123(id_sky_behind, 0.5f, 0.5f, 0.5f, 0.85f)};
        const auto c_low = runDiagnosticFrame(4u, 1u, 0u, 64u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_low.valid);
        CHECK(!c_low.used_multibounce_kernel);
        CHECK_EQ(c_low.dispatch_width, 80u);
        CHECK_EQ(c_low.dispatch_height, 45u);
        CHECK_EQ(c_low.active_surface_samples, 0u);
        CHECK_EQ(c_low.TotalQueries(), 0ULL);
        CHECK_EQ(c_low.max_queries_single_sample, 0u);

        const auto c_hi = runDiagnosticFrame(2u, 2u, 2u, 64u | 512u | 8192u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_hi.valid);
        CHECK(c_hi.used_multibounce_kernel);
        CHECK_EQ(c_hi.dispatch_width, 160u);
        CHECK_EQ(c_hi.dispatch_height, 90u);
        CHECK_EQ(c_hi.active_surface_samples, 0u);
        CHECK_EQ(c_hi.TotalQueries(), 0ULL);
        CHECK_EQ(c_hi.max_queries_single_sample, 0u);
    }

    // ------------------------------------------------------------------------
    // Case 2: Diffuse plane (roughness 0.85, open sky behind camera)
    // ------------------------------------------------------------------------
    {
        const std::vector<RenderDrawItem> draws = {MakeQuadDrawItem123(id_diffuse_plane, 0.65f, 0.60f, 0.55f, 0.0f, 0.85f)};
        const std::vector<RtInstanceDesc> insts = {MakeRtInst123(id_diffuse_plane, 0.65f, 0.60f, 0.55f, 0.85f)};

        // Low (quarter-res, simple 3-ray kernel): exactly 3 queries per active surface sample (1 sky + 1 AO + 1 refl)
        const auto c_low = runDiagnosticFrame(4u, 1u, 0u, 64u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_low.valid && !c_low.used_multibounce_kernel);
        CHECK(c_low.active_surface_samples > 1000u);
        CHECK_EQ(c_low.sky_vis_queries, c_low.active_surface_samples);
        CHECK_EQ(c_low.short_ao_queries, c_low.active_surface_samples);
        CHECK_EQ(c_low.refl_primary_queries, c_low.active_surface_samples);
        CHECK_EQ(c_low.refl_second_bounce_queries, 0u);
        CHECK_EQ(c_low.gi_candidate_queries, 0u);
        CHECK_EQ(c_low.secondary_vis_queries, 0u);
        CHECK_EQ(c_low.max_queries_single_sample, 3u);
        CHECK(c_low.max_queries_single_sample <= 3u);

        // Medium (MB=1, 1-bounce cap, 1 GI candidate)
        const auto c_med = runDiagnosticFrame(2u, 1u, 1u, 64u | 512u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_med.valid && c_med.used_multibounce_kernel);
        CHECK(c_med.active_surface_samples > 4000u);
        CHECK_EQ(c_med.sky_vis_queries, c_med.active_surface_samples);
        CHECK_EQ(c_med.short_ao_queries, c_med.active_surface_samples);
        CHECK_EQ(c_med.refl_primary_queries, c_med.active_surface_samples);
        CHECK_EQ(c_med.refl_second_bounce_queries, 0u);
        CHECK_EQ(c_med.gi_candidate_queries, c_med.active_surface_samples);
        CHECK(c_med.max_queries_single_sample <= 6u);

        // High (MB=1, ReSTIR=1, 2-bounce cap, 2 GI candidates)
        const auto c_hi = runDiagnosticFrame(2u, 2u, 2u, 64u | 512u | 8192u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_hi.valid && c_hi.used_multibounce_kernel);
        CHECK_EQ(c_hi.refl_second_bounce_queries, 0u); // open sky miss -> no 2nd bounce
        CHECK_EQ(c_hi.gi_candidate_queries, c_hi.active_surface_samples * 2u);
        CHECK(c_hi.max_queries_single_sample <= 9u);
    }

    // ------------------------------------------------------------------------
    // Case 3: Opposing glossy mirrors (Mirror A faces Mirror B with hit_rough=0.05 < 0.45)
    // Proves:
    //  - Low & Medium honor 1-bounce cap (refl_second_bounce_queries == 0!)
    //  - High w/ MultiBounce fires 2nd specular bounce (refl_second_bounce_queries > 0!)
    //  - Disabling MultiBounce on High eliminates 2nd specular bounce on glossy materials!
    //  - Reflection depth limit and GI candidate count are gated independently!
    // ------------------------------------------------------------------------
    {
        const std::vector<RenderDrawItem> draws = {
            MakeQuadDrawItem123(id_mirror_a, 0.92f, 0.92f, 0.95f, 0.95f, 0.05f),
            MakeQuadDrawItem123(id_mirror_b, 0.92f, 0.95f, 0.92f, 0.95f, 0.05f)
        };
        const std::vector<RtInstanceDesc> insts = {
            MakeRtInst123(id_mirror_a, 0.92f, 0.92f, 0.95f, 0.05f),
            MakeRtInst123(id_mirror_b, 0.92f, 0.95f, 0.92f, 0.05f)
        };

        // 3a. Low: 1-bounce cap, simple 3-ray kernel
        const auto c_low = runDiagnosticFrame(4u, 1u, 0u, 64u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_low.valid && !c_low.used_multibounce_kernel);
        CHECK(c_low.active_surface_samples > 1000u);
        CHECK_EQ(c_low.refl_second_bounce_queries, 0u);
        CHECK_EQ(c_low.gi_candidate_queries, 0u);
        CHECK_EQ(c_low.secondary_vis_queries, 0u);
        CHECK_EQ(c_low.max_queries_single_sample, 3u);

        // 3b. Medium (MB=1): MUST honor 1-bounce cap even though Mirror B has roughness 0.05 < 0.45!
        const auto c_med = runDiagnosticFrame(2u, 1u, 1u, 64u | 512u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_med.valid && c_med.used_multibounce_kernel);
        CHECK(c_med.active_surface_samples > 4000u);
        CHECK_EQ(c_med.refl_second_bounce_queries, 0u);
        CHECK_EQ(c_med.gi_candidate_queries, c_med.active_surface_samples);
        CHECK(c_med.secondary_vis_queries > 0u); // Mirror B is behind camera (offscreen) -> triggers rsray/hsray
        CHECK(c_med.max_queries_single_sample <= 6u);

        // 3c. High (MB=1, ReSTIR=1): 2nd specular bounce fires on opposing mirrors; bounded by 9
        const auto c_hi = runDiagnosticFrame(2u, 2u, 2u, 64u | 512u | 8192u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_hi.valid && c_hi.used_multibounce_kernel);
        CHECK(c_hi.refl_second_bounce_queries > 1000u);
        CHECK_EQ(c_hi.gi_candidate_queries, c_hi.active_surface_samples * 2u);
        CHECK(c_hi.secondary_vis_queries > 0u);
        CHECK(c_hi.max_queries_single_sample <= 9u);

        // 3d. Disabling MultiBounce on High -> drops to simple 3-ray kernel, 0 second specular bounces!
        const auto c_hi_nomb = runDiagnosticFrame(2u, 1u, 0u, 64u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_hi_nomb.valid && !c_hi_nomb.used_multibounce_kernel);
        CHECK_EQ(c_hi_nomb.refl_second_bounce_queries, 0u);
        CHECK_EQ(c_hi_nomb.gi_candidate_queries, 0u);
        CHECK_EQ(c_hi_nomb.secondary_vis_queries, 0u);
        CHECK_EQ(c_hi_nomb.max_queries_single_sample, 3u);

        // 3e. Independent gating proof: max_reflection_bounces=2 with gi_candidates=0
        const auto c_refl2_gi0 = runDiagnosticFrame(2u, 2u, 0u, 64u | 512u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_refl2_gi0.valid && c_refl2_gi0.used_multibounce_kernel);
        CHECK(c_refl2_gi0.refl_second_bounce_queries > 1000u);
        CHECK_EQ(c_refl2_gi0.gi_candidate_queries, 0u);
        CHECK(c_refl2_gi0.max_queries_single_sample <= 5u); // 1 sky + 1 AO + 2 refl + 1 rsray

        // 3f. Independent gating proof: max_reflection_bounces=1 with gi_candidates=2
        const auto c_refl1_gi2 = runDiagnosticFrame(2u, 1u, 2u, 64u | 512u | 8192u, cam_eye, cam_fwd, draws, insts);
        CHECK(c_refl1_gi2.valid && c_refl1_gi2.used_multibounce_kernel);
        CHECK_EQ(c_refl1_gi2.refl_second_bounce_queries, 0u);
        CHECK_EQ(c_refl1_gi2.gi_candidate_queries, c_refl1_gi2.active_surface_samples * 2u);
        CHECK(c_refl1_gi2.max_queries_single_sample <= 8u); // 1 sky + 1 AO + 1 refl + 2 GI + 3 sec vis

        std::printf("  [Issue123 Mirrors] low_max=%u med_r2=%u(max=%u) hi_r2=%u(max=%u) r2gi0=(%u,%u) r1gi2=(%u,%u)\n",
                    c_low.max_queries_single_sample,
                    c_med.refl_second_bounce_queries, c_med.max_queries_single_sample,
                    c_hi.refl_second_bounce_queries, c_hi.max_queries_single_sample,
                    c_refl2_gi0.refl_second_bounce_queries, c_refl2_gi0.gi_candidate_queries,
                    c_refl1_gi2.refl_second_bounce_queries, c_refl1_gi2.gi_candidate_queries);
    }

    // ------------------------------------------------------------------------
    // Case 4: Offscreen hit (diffuse floor viewed by camera + diffuse wall behind camera)
    // ------------------------------------------------------------------------
    {
        const std::vector<RenderDrawItem> draws = {
            MakeQuadDrawItem123(id_floor, 0.65f, 0.65f, 0.65f, 0.0f, 0.85f),
            MakeQuadDrawItem123(id_offscreen_wall, 0.80f, 0.35f, 0.25f, 0.0f, 0.85f)
        };
        const std::vector<RtInstanceDesc> insts = {
            MakeRtInst123(id_floor, 0.65f, 0.65f, 0.65f, 0.85f),
            MakeRtInst123(id_offscreen_wall, 0.80f, 0.35f, 0.25f, 0.85f)
        };
        const FVector off_eye(0.0, 0.0, 120.0);
        const FVector off_tgt(220.0, 0.0, 10.0);

        const auto c_med = runDiagnosticFrame(2u, 1u, 1u, 64u | 512u, off_eye, off_tgt, draws, insts);
        CHECK(c_med.valid && c_med.used_multibounce_kernel);
        CHECK(c_med.active_surface_samples > 1000u);
        CHECK_EQ(c_med.refl_second_bounce_queries, 0u);
        CHECK(c_med.secondary_vis_queries > 0u);
        CHECK(c_med.max_queries_single_sample <= 6u);

        const auto c_hi = runDiagnosticFrame(2u, 2u, 2u, 64u | 512u | 8192u, off_eye, off_tgt, draws, insts);
        CHECK(c_hi.valid && c_hi.used_multibounce_kernel);
        CHECK(c_hi.secondary_vis_queries > 0u);
        CHECK(c_hi.max_queries_single_sample <= 9u);

        std::printf("  [Issue123 Offscreen] med_sec=%u(max=%u<=6) hi_sec=%u(max=%u<=9)\n",
                    c_med.secondary_vis_queries, c_med.max_queries_single_sample,
                    c_hi.secondary_vis_queries, c_hi.max_queries_single_sample);
    }

    // Turn diagnostics OFF and confirm normal hot-path mode restores cleanly
    dev->SetRayTracingDiagnosticsEnabled(false);
    CHECK(!dev->IsRayTracingDiagnosticsEnabled());
    dev->Shutdown();
}

OOO_TEST(Issue123_Metal3_McpTelemetryAndEqualResolutionBenchmark) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    // 1. Live MCP telemetry check across Low, Medium, High, and Off (both introspect_runtime and profiler_pass_breakdown)
    {
        ScopedCvarInt123 cv_rt("r.RayTracing", 1);
        ScopedCvarInt123 cv_rq("r.RayTracing.Quality", 1);
        ScopedCvarInt123 cv_mb("r.RayTracing.MultiBounce", 1);
        ScopedCvarInt123 cv_rs("r.RayTracing.ReSTIR", 1);

        McpServerConfig cfg;
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 360;
        cfg.rhi_backend = RHIBackendPreference::Metal3;

        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp123(srv));
        int req_id = 100;

        auto verifyTierMcp = [&](int q, bool mb, int exp_iw, int exp_ih, int exp_sky, int exp_ao,
                                 int exp_refl, int exp_rb, int exp_gi, int exp_sec, int exp_max, double exp_avg) {
            IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->Set(q, ECVF_SetByCode);
            IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.MultiBounce"))->Set(mb ? 1 : 0, ECVF_SetByCode);
            CHECK(CallMcp123(srv, ++req_id, "render_hardware_benchmark", R"({"frames":1,"warmup_frames":0})") != nullptr);

            auto intr = CallMcp123(srv, ++req_id, "introspect_runtime", "{}");
            const TSharedPtr<FJsonObject>* rhi = nullptr;
            const TSharedPtr<FJsonObject>* rt = nullptr;
            CHECK(intr && intr->TryGetObjectField(TEXT("rhi"), rhi) && rhi && *rhi);
            CHECK((*rhi)->TryGetObjectField(TEXT("ray_tracing"), rt) && rt && *rt);

            auto prof = CallMcp123(srv, ++req_id, "profiler_pass_breakdown", R"({"render_fresh_frame":false})");
            const TSharedPtr<FJsonObject>* prt = nullptr;
            CHECK(prof && prof->TryGetObjectField(TEXT("ray_tracing"), prt) && prt && *prt);

            auto checkObj = [&](const TSharedPtr<FJsonObject>& obj) {
                double iw = -1, ih = -1, dw = -1, dh = -1;
                double sky = -1, ao = -1, sh = -1, refl = -1, rb = -1, gi = -1, sec = -1, mx = -1, mpx = -1, avg = -1;
                CHECK(obj->TryGetNumberField(TEXT("internal_width"), iw) && static_cast<int>(iw) == exp_iw);
                CHECK(obj->TryGetNumberField(TEXT("internal_height"), ih) && static_cast<int>(ih) == exp_ih);
                CHECK(obj->TryGetNumberField(TEXT("display_width"), dw) && static_cast<int>(dw) == 640);
                CHECK(obj->TryGetNumberField(TEXT("display_height"), dh) && static_cast<int>(dh) == 360);
                CHECK(obj->TryGetNumberField(TEXT("sky_visibility_rays_per_sample"), sky) && static_cast<int>(sky) == exp_sky);
                CHECK(obj->TryGetNumberField(TEXT("short_ao_rays_per_sample"), ao) && static_cast<int>(ao) == exp_ao);
                CHECK(obj->TryGetNumberField(TEXT("shadow_rays_per_pixel"), sh) && static_cast<int>(sh) == (exp_sky + exp_ao));
                CHECK(obj->TryGetNumberField(TEXT("reflection_rays_per_pixel"), refl) && static_cast<int>(refl) == exp_refl);
                CHECK(obj->TryGetNumberField(TEXT("max_reflection_bounces"), rb) && static_cast<int>(rb) == exp_rb);
                CHECK(obj->TryGetNumberField(TEXT("gi_candidates_per_pixel"), gi) && static_cast<int>(gi) == exp_gi);
                CHECK(obj->TryGetNumberField(TEXT("secondary_visibility_rays_per_sample"), sec) && static_cast<int>(sec) == exp_sec);
                CHECK(obj->TryGetNumberField(TEXT("max_rays_per_internal_sample"), mx) && static_cast<int>(mx) == exp_max);
                CHECK(obj->TryGetNumberField(TEXT("max_rays_per_pixel"), mpx) && static_cast<int>(mpx) == exp_max);
                CHECK(obj->TryGetNumberField(TEXT("max_rays_per_display_pixel_avg"), avg) && std::abs(avg - exp_avg) < 1e-4);
            };
            checkObj(*rt);
            checkObj(*prt);
        };

        verifyTierMcp(1, true,  160,  90, 1, 1, 1, 1, 0, 0, 3, 3.0 / 16.0);
        verifyTierMcp(2, true,  320, 180, 1, 1, 1, 1, 1, 2, 6, 6.0 / 4.0);
        verifyTierMcp(3, true,  320, 180, 1, 1, 2, 2, 2, 3, 9, 9.0 / 4.0);
        verifyTierMcp(3, false, 320, 180, 1, 1, 1, 1, 0, 0, 3, 3.0 / 4.0);
        verifyTierMcp(0, true,    0,   0, 0, 0, 0, 0, 0, 0, 0, 0.0);

        srv.Shutdown();
    }

    // 2. Equal-resolution (1280x720) normal hot-path GPU frame time & temporal stability comparison (diagnostics OFF!)
    {
        auto dev = CreateMetalRHIDevice();
        CHECK(dev != nullptr);
        const int W = 1280;
        const int H = 720;
        CHECK(dev->Initialize(W, H, true, nullptr));
        CHECK(!dev->IsRayTracingDiagnosticsEnabled());

        const Uuid7 id_a = Uuid7::New();
        const Uuid7 id_b = Uuid7::New();
        std::vector<GpuVertex> va, vb;
        std::vector<uint32_t> ia, ib;
        BuildQuadMesh123(va, ia, FVector(150.0, 0.0, 100.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
                         FVector(-1.0, 0.0, 0.0), 600.0f, 500.0f);
        BuildQuadMesh123(vb, ib, FVector(-150.0, 0.0, 100.0), FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0),
                         FVector(1.0, 0.0, 0.0), 900.0f, 700.0f);
        CHECK(dev->UploadStaticMesh(id_a, va.data(), static_cast<uint32_t>(va.size()), ia.data(), static_cast<uint32_t>(ia.size()), 1u));
        CHECK(dev->UploadStaticMesh(id_b, vb.data(), static_cast<uint32_t>(vb.size()), ib.data(), static_cast<uint32_t>(ib.size()), 1u));
        CHECK(dev->BuildRayTracingBLAS(id_a));
        CHECK(dev->BuildRayTracingBLAS(id_b));

        const std::vector<RenderDrawItem> draws = {
            MakeQuadDrawItem123(id_a, 0.85f, 0.85f, 0.90f, 0.85f, 0.12f),
            MakeQuadDrawItem123(id_b, 0.75f, 0.85f, 0.95f, 0.85f, 0.12f)
        };
        const std::vector<RtInstanceDesc> insts = {
            MakeRtInst123(id_a, 0.85f, 0.85f, 0.90f, 0.12f),
            MakeRtInst123(id_b, 0.75f, 0.85f, 0.95f, 0.12f)
        };
        CHECK(dev->BuildRayTracingTLAS(insts));

        auto benchConfig = [&](uint32_t div, uint32_t max_refl, uint32_t gi_cands, uint32_t flags,
                               double& out_avg_gpu_ms, double& out_temp_diff) {
            dev->SetRayTracingResolutionDivisor(div);
            GpuRtDispatchLimits lim{};
            lim.max_reflection_bounces = max_refl;
            lim.gi_candidates_per_sample = gi_cands;
            dev->SetRayTracingDispatchLimits(lim);
            const GpuFrameConstants fc = MakeTestFrame123(W, H, FVector(0.0, 0.0, 100.0), FVector(200.0, 0.0, 100.0), flags);

            for (int w = 0; w < 3; ++w) {
                CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
            }
            dev->WaitForGpuPassTimings();

            const uint64_t s0 = dev->SubmittedFrameSequence() + 1u;
            std::vector<uint8_t> img_prev, img_cur;
            int rw = 0, rh = 0;
            for (int f = 0; f < 6; ++f) {
                CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
                if (f == 4) {
                    CHECK(dev->ReadbackColorRGBA8(img_prev, rw, rh));
                } else if (f == 5) {
                    CHECK(dev->ReadbackColorRGBA8(img_cur, rw, rh));
                }
            }
            const uint64_t s1 = dev->SubmittedFrameSequence();
            std::vector<double> gtimes;
            CHECK(dev->CollectCompletedGpuFrameTimes(s0, s1, gtimes) && !gtimes.empty());
            double sum = 0.0;
            for (double t : gtimes) sum += t;
            out_avg_gpu_ms = sum / static_cast<double>(gtimes.size());
            out_temp_diff = MeanRgbDiff123(img_prev, img_cur);
        };

        double low_q_ms = 0, low_q_diff = 0;
        double low_h_ms = 0, low_h_diff = 0;
        double med_h_ms = 0, med_h_diff = 0;
        double hi_h_ms = 0, hi_h_diff = 0;

        const uint32_t base_denoise = 64u | 1024u;
        benchConfig(4u, 1u, 0u, base_denoise,                  low_q_ms, low_q_diff);
        benchConfig(2u, 1u, 0u, base_denoise,                  low_h_ms, low_h_diff);
        benchConfig(2u, 1u, 1u, base_denoise | 512u,           med_h_ms, med_h_diff);
        benchConfig(2u, 2u, 2u, base_denoise | 512u | 8192u,   hi_h_ms,  hi_h_diff);

        CHECK(low_q_ms > 0.0 && low_h_ms > 0.0 && med_h_ms > 0.0 && hi_h_ms > 0.0);
        CHECK(low_q_diff < 12.0 && low_h_diff < 12.0 && med_h_diff < 12.0 && hi_h_diff < 12.0);

        std::printf("  [Issue123 1280x720 HotPath] low(1/4)=%.2fms(d=%.2f) low(1/2)=%.2fms(d=%.2f) med(1/2)=%.2fms(d=%.2f) hi(1/2)=%.2fms(d=%.2f)\n",
                    low_q_ms, low_q_diff, low_h_ms, low_h_diff, med_h_ms, med_h_diff, hi_h_ms, hi_h_diff);

        dev->Shutdown();
    }
}
#endif
