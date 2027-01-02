#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt152 {
    std::string name;
    int prev = 0;
    bool had = false;
    ScopedCvarInt152(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt152() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

void SetCvarInt152(const char* name, int val) {
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
        cv->Set(val, ECVF_SetByCode);
    }
}

bool InitMcp152(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue152-test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp152(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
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

struct PatchLumas152 {
    double dark  = 0.0;
    double mid   = 0.0;
    double light = 0.0;
};

double MeasurePatchLuma152(const std::vector<uint8_t>& rgba, int w, int h, int cx) {
    const int x0 = std::clamp(cx - 34, 0, w);
    const int x1 = std::clamp(cx + 34, x0, w);
    const int y0 = std::clamp(316, 0, h);
    const int y1 = std::clamp(354, y0, h);
    double sum = 0.0;
    size_t cnt = 0u;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sum += 0.2126 * rgba[o + 0] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
            ++cnt;
        }
    }
    return (cnt > 0u) ? (sum / static_cast<double>(cnt)) : 0.0;
}

PatchLumas152 MeasureThreeSpherePatches152(const std::vector<uint8_t>& rgba, int w, int h) {
    PatchLumas152 p{};
    p.dark  = MeasurePatchLuma152(rgba, w, h, 192);
    p.mid   = MeasurePatchLuma152(rgba, w, h, 480);
    p.light = MeasurePatchLuma152(rgba, w, h, 768);
    return p;
}

double MaxPatchDelta152(const PatchLumas152& a, const PatchLumas152& b) {
    return std::max({std::abs(a.dark - b.dark), std::abs(a.mid - b.mid), std::abs(a.light - b.light)});
}

int CountPixelsExceedingDelta152(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, double thresh) {
    if (a.size() != b.size()) return -1;
    int cnt = 0;
    const size_t n = a.size() / 4u;
    for (size_t i = 0u; i < n; ++i) {
        const size_t o = i * 4u;
        const double la = 0.2126 * a[o + 0] + 0.7152 * a[o + 1] + 0.0722 * a[o + 2];
        const double lb = 0.2126 * b[o + 0] + 0.7152 * b[o + 1] + 0.0722 * b[o + 2];
        if (std::abs(la - lb) > thresh) ++cnt;
    }
    return cnt;
}

bool SetupIssue152Scene(McpServer& srv, int& req_id) {
    // Exact Issue #152 camera: [0, 0, 740], rot [-2, 0, 0], FOV 57
    if (!CallMcp152(srv, ++req_id, "camera_set_view",
        R"({"location":[0,0,740],"rotation":[-2,0,0],"fov":57,"exposure":0,"bloom":0,"vignette":0})")) return false;
    // Exact Issue #152 warm tan ground plane: [450, 0, 670], 3600cm, [0.46, 0.343, 0.248], rough 0.76
    if (!CallMcp152(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"plane","location":[450,0,670],"size_cm":3600,"roughness":0.76,"color":[0.46,0.343,0.248,1]})")) return false;
    // Exact Issue #152 3 neutral spheres: [450, -143/0/+143, 735], 130cm, rough 0.77, RGB 0.065 / 0.27 / 0.65
    if (!CallMcp152(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","location":[450,-143,735],"size_cm":130,"roughness":0.77,"color":[0.065,0.065,0.065,1]})")) return false;
    if (!CallMcp152(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","location":[450,0,735],"size_cm":130,"roughness":0.77,"color":[0.27,0.27,0.27,1]})")) return false;
    if (!CallMcp152(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","location":[450,143,735],"size_cm":130,"roughness":0.77,"color":[0.65,0.65,0.65,1]})")) return false;
    return true;
}

} // namespace

#if defined(__APPLE__)
OOO_TEST(Issue152_Metal3_Exact3SphereReproducerAnd6RowTable) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    ScopedCvarInt152 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt152 cv_vf("r.VolumetricFog", 0);
    ScopedCvarInt152 cv_bl("r.Bloom", 0);
    ScopedCvarInt152 cv_taa("r.VioTAA", 0);
    ScopedCvarInt152 cv_rt("r.RayTracing", 1);
    ScopedCvarInt152 cv_gi("r.VioGI", 1);
    ScopedCvarInt152 cv_ao("r.GTAO", 1);
    ScopedCvarInt152 cv_sh("r.Shadow.Enable", 1);
    ScopedCvarInt152 cv_rq("r.RayTracing.Quality", 1);
    ScopedCvarInt152 cv_mb("r.RayTracing.MultiBounce", 1);
    ScopedCvarInt152 cv_dn("r.RayTracing.Denoise", 1);

    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 960;
    cfg.height = 540;
    cfg.rhi_backend = RHIBackendPreference::Metal3;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp152(srv));
    int req_id = 10;
    CHECK(SetupIssue152Scene(srv, req_id));

    UWorld* world = srv.World();
    Renderer* renderer = srv.GetRenderer();
    CHECK(world != nullptr && renderer != nullptr);

    auto renderAndCapture = [&](int frames, std::vector<uint8_t>& out_rgba) -> PatchLumas152 {
        FrameMetrics fm{};
        for (int f = 0; f < frames; ++f) {
            world->Tick(1.0f / 60.0f);
            CHECK(renderer->RenderWorld(world, nullptr, nullptr, fm));
        }
        int rw = 0, rh = 0;
        CHECK(renderer->ReadbackRGBA8(out_rgba, rw, rh));
        CHECK_EQ(rw, 960);
        CHECK_EQ(rh, 540);
        return MeasureThreeSpherePatches152(out_rgba, rw, rh);
    };

    // Row 1: Q=1 (Low), MB=1 — warm up & settle
    SetCvarInt152("r.RayTracing.Quality", 1);
    SetCvarInt152("r.RayTracing.MultiBounce", 1);
    SetCvarInt152("r.RayTracing.Denoise", 1);
    std::vector<uint8_t> img_r1;
    const PatchLumas152 r1 = renderAndCapture(16, img_r1);

    // Row 2: Q=2 (Medium), MB=1 — capture BOTH first frame after Low->Medium switch AND settled frame
    SetCvarInt152("r.RayTracing.Quality", 2);
    std::vector<uint8_t> img_r2_f1, img_r2;
    const PatchLumas152 r2_f1 = renderAndCapture(1, img_r2_f1);
    const PatchLumas152 r2    = renderAndCapture(15, img_r2);

    // Direct Medium -> Low transition check (first frame AND settled)
    SetCvarInt152("r.RayTracing.Quality", 1);
    std::vector<uint8_t> img_m2l_f1, img_m2l;
    const PatchLumas152 m2l_f1 = renderAndCapture(1, img_m2l_f1);
    const PatchLumas152 m2l    = renderAndCapture(15, img_m2l);

    // Row 3: Q=2 (Medium), MB=0
    SetCvarInt152("r.RayTracing.Quality", 2);
    SetCvarInt152("r.RayTracing.MultiBounce", 0);
    std::vector<uint8_t> img_r3;
    const PatchLumas152 r3 = renderAndCapture(12, img_r3);

    // Row 4: Q=1 (Low), MB=0
    SetCvarInt152("r.RayTracing.Quality", 1);
    SetCvarInt152("r.RayTracing.MultiBounce", 0);
    std::vector<uint8_t> img_r4;
    const PatchLumas152 r4 = renderAndCapture(12, img_r4);

    // Row 5: Q=1 (Low), MB=1 (re-enable after MB=0!)
    SetCvarInt152("r.RayTracing.Quality", 1);
    SetCvarInt152("r.RayTracing.MultiBounce", 1);
    std::vector<uint8_t> img_r5_f1, img_r5;
    const PatchLumas152 r5_f1 = renderAndCapture(1, img_r5_f1);
    const PatchLumas152 r5    = renderAndCapture(15, img_r5);

    // Row 6: Q=2 (Medium), MB=1 (first frame AND settled)
    SetCvarInt152("r.RayTracing.Quality", 2);
    std::vector<uint8_t> img_r6_f1, img_r6;
    const PatchLumas152 r6_f1 = renderAndCapture(1, img_r6_f1);
    const PatchLumas152 r6    = renderAndCapture(15, img_r6);

    // Row 7: Q=3 (High), MB=1 (first frame AND settled)
    SetCvarInt152("r.RayTracing.Quality", 3);
    std::vector<uint8_t> img_r7_f1, img_r7;
    const PatchLumas152 r7_f1 = renderAndCapture(1, img_r7_f1);
    const PatchLumas152 r7    = renderAndCapture(15, img_r7);

    // Denoise=0 verification: BOTH directions (Med -> Low AND Low -> Med, first frame & settled!)
    SetCvarInt152("r.RayTracing.Denoise", 0);
    SetCvarInt152("r.RayTracing.Quality", 2);
    std::vector<uint8_t> img_nd_med, img_nd_low_f1, img_nd_low, img_nd_l2m_f1, img_nd_l2m;
    const PatchLumas152 nd_med = renderAndCapture(6, img_nd_med);
    SetCvarInt152("r.RayTracing.Quality", 1);
    const PatchLumas152 nd_low_f1 = renderAndCapture(1, img_nd_low_f1);
    const PatchLumas152 nd_low    = renderAndCapture(5, img_nd_low);
    SetCvarInt152("r.RayTracing.Quality", 2);
    const PatchLumas152 nd_l2m_f1 = renderAndCapture(1, img_nd_l2m_f1);
    const PatchLumas152 nd_l2m    = renderAndCapture(5, img_nd_l2m);

    const int px_gt10_r1_r2 = CountPixelsExceedingDelta152(img_r1, img_r2, 10.0);
    const int px_gt10_r5_r6 = CountPixelsExceedingDelta152(img_r5, img_r6, 10.0);

    std::printf("  [Issue152 6-Row Table (960x540 Metal3)]\n");
    std::printf("    Row1 Q=1 MB=1 (settled): Dark=%.2f  Mid=%.2f  Light=%.2f\n", r1.dark, r1.mid, r1.light);
    std::printf("    Row2 Q=2 MB=1 (f1/set):  Dark=%.2f/%.2f  Mid=%.2f/%.2f  Light=%.2f/%.2f\n", r2_f1.dark, r2.dark, r2_f1.mid, r2.mid, r2_f1.light, r2.light);
    std::printf("    M->L Q=1 MB=1 (f1/set):  Dark=%.2f/%.2f  Mid=%.2f/%.2f  Light=%.2f/%.2f\n", m2l_f1.dark, m2l.dark, m2l_f1.mid, m2l.mid, m2l_f1.light, m2l.light);
    std::printf("    Row3 Q=2 MB=0 (settled): Dark=%.2f  Mid=%.2f  Light=%.2f\n", r3.dark, r3.mid, r3.light);
    std::printf("    Row4 Q=1 MB=0 (settled): Dark=%.2f  Mid=%.2f  Light=%.2f\n", r4.dark, r4.mid, r4.light);
    std::printf("    Row5 Q=1 MB=1 (f1/set):  Dark=%.2f/%.2f  Mid=%.2f/%.2f  Light=%.2f/%.2f\n", r5_f1.dark, r5.dark, r5_f1.mid, r5.mid, r5_f1.light, r5.light);
    std::printf("    Row6 Q=2 MB=1 (f1/set):  Dark=%.2f/%.2f  Mid=%.2f/%.2f  Light=%.2f/%.2f\n", r6_f1.dark, r6.dark, r6_f1.mid, r6.mid, r6_f1.light, r6.light);
    std::printf("    Row7 Q=3 MB=1 (f1/set):  Dark=%.2f/%.2f  Mid=%.2f/%.2f  Light=%.2f/%.2f\n", r7_f1.dark, r7.dark, r7_f1.mid, r7.mid, r7_f1.light, r7.light);
    std::printf("    Denoise=0 Med->Low(f1/set): Dark=%.2f vs %.2f/%.2f  Mid=%.2f vs %.2f/%.2f  Light=%.2f vs %.2f/%.2f\n",
                nd_med.dark, nd_low_f1.dark, nd_low.dark, nd_med.mid, nd_low_f1.mid, nd_low.mid, nd_med.light, nd_low_f1.light, nd_low.light);
    std::printf("    Denoise=0 Low->Med(f1/set): Dark=%.2f vs %.2f/%.2f  Mid=%.2f vs %.2f/%.2f  Light=%.2f vs %.2f/%.2f\n",
                nd_low.dark, nd_l2m_f1.dark, nd_l2m.dark, nd_low.mid, nd_l2m_f1.mid, nd_l2m.mid, nd_low.light, nd_l2m_f1.light, nd_l2m.light);
    std::printf("    Pixels |delta|>10 levels: R1<->R2=%d  R5<->R6=%d\n", px_gt10_r1_r2, px_gt10_r5_r6);

    // Sanity ordering: Dark < Mid < Light on all rows
    CHECK(r1.dark < r1.mid && r1.mid < r1.light);
    CHECK(r2.dark < r2.mid && r2.mid < r2.light);
    CHECK(r3.dark < r3.mid && r3.mid < r3.light);

    // Core Issue #152 acceptance: < 5.0 display levels between Low and Medium on EVERY patch,
    // on BOTH first frame after switching (both directions!) AND settled frames!
    CHECK(MaxPatchDelta152(r1, r2_f1)  < 5.0);
    CHECK(MaxPatchDelta152(r1, r2)     < 5.0);
    CHECK(MaxPatchDelta152(r2, m2l_f1) < 5.0);
    CHECK(MaxPatchDelta152(r2, m2l)    < 5.0);
    CHECK(MaxPatchDelta152(r5, r6_f1)  < 5.0);
    CHECK(MaxPatchDelta152(r5, r6)     < 5.0);
    CHECK(MaxPatchDelta152(r5_f1, r5)  < 5.0);
    CHECK(MaxPatchDelta152(r6, r7_f1)  < 5.0);
    CHECK(MaxPatchDelta152(r6, r7)     < 5.0);

    // Denoise=0 continuity on both first frame and settled frame in BOTH directions
    CHECK(MaxPatchDelta152(nd_med, nd_low_f1) < 5.0);
    CHECK(MaxPatchDelta152(nd_med, nd_low)    < 5.0);
    CHECK(MaxPatchDelta152(nd_low, nd_l2m_f1) < 5.0);
    CHECK(MaxPatchDelta152(nd_low, nd_l2m)    < 5.0);

    // MB=0 stays dark and consistent across Low <-> Medium, and clearly darker than MB=1
    CHECK(MaxPatchDelta152(r3, r4) < 5.0);
    CHECK(r2.light > r3.light + 8.0);
    CHECK(r1.light > r4.light + 8.0);
    CHECK(r5.mid   > r4.mid   + 5.0);

    // Huge pixel pop (>52k pixels changing by >10 levels before fix!) must be eliminated
    CHECK(px_gt10_r1_r2 < 5000);
    CHECK(px_gt10_r5_r6 < 5000);

    srv.Shutdown();
}

OOO_TEST(Issue152_Metal3_AutoBudgetDemotionRecoveryAndRayCap) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    // 1. Verify SelectRayTracingBudgetAdaptive automatic Medium -> Low demotion & Low -> Medium recovery
    //    AND strict preservation of Low ray budget caps (gi_candidates==0, sec==0, max==3)!
    {
        GpuRayTracingProbeInput probe{};
        probe.backend = RHIBackendType::Metal3;
        probe.device_name = "Apple M2";
        probe.available = true;
        probe.api_supported = true;
        probe.is_apple_gpu = true;
        probe.supports_apple9_plus = false;
        const GpuRayTracingCapabilities sim_cap = ClassifyRayTracingCapabilities(probe);

        GpuRtQualityControllerState ctrl{};
        GpuRtBudgetInput in{};
        in.caps = sim_cap;
        in.rt_cvar_mode = 1;
        in.quality_override = -1;
        in.allow_multibounce = true;
        in.allow_restir = true;
        in.allow_denoise = true;
        in.render_width = 960u;
        in.render_height = 540u;
        in.target_frame_ms = 16.6;

        // Start within budget -> Medium
        in.measured_gpu_ms = 12.0;
        const GpuRtBudget b_init = SelectRayTracingBudgetAdaptive(in, 0.0, ctrl);
        CHECK(b_init.tier == ERayTracingQualityTier::Medium);
        CHECK_EQ(b_init.gi_candidates_per_px, 1u);

        // Sustained GPU ms spike (> 1.15 * 16.6) forces automatic demotion Medium -> Low
        in.measured_gpu_ms = 24.0;
        GpuRtBudget b_demoted = b_init;
        double demote_t = 0.0;
        for (int step = 1; step <= 40; ++step) {
            const double t = static_cast<double>(step) * 0.25;
            b_demoted = SelectRayTracingBudgetAdaptive(in, t, ctrl);
            if (b_demoted.tier == ERayTracingQualityTier::Low) {
                demote_t = t;
                break;
            }
        }
        CHECK(b_demoted.tier == ERayTracingQualityTier::Low);
        CHECK(demote_t > 0.0 && demote_t <= 5.0);
        // Low ray budget caps MUST remain strictly unchanged!
        CHECK_EQ(b_demoted.resolution_divisor, 4u);
        CHECK_EQ(b_demoted.sky_visibility_rays_per_sample, 1u);
        CHECK_EQ(b_demoted.short_ao_rays_per_sample, 1u);
        CHECK_EQ(b_demoted.refl_rays_per_px, 1u);
        CHECK_EQ(b_demoted.gi_candidates_per_px, 0u);
        CHECK_EQ(b_demoted.secondary_visibility_rays_per_sample, 0u);
        CHECK_EQ(b_demoted.max_rays_per_internal_sample, 3u);
        CHECK(!b_demoted.multibounce_enabled);
        CHECK(!b_demoted.restir_enabled);

        // Heavy load persists on Low for settle window (captures ~15ms lower baseline vs 24ms Medium -> 1.6x ratio)
        double cur_t = demote_t;
        in.measured_gpu_ms = 15.0;
        for (int step = 1; step <= 8; ++step) {
            cur_t += 0.1;
            const GpuRtBudget b_settle = SelectRayTracingBudgetAdaptive(in, cur_t, ctrl);
            CHECK(b_settle.tier == ERayTracingQualityTier::Low);
        }

        // Workload clears -> Low drops to 8.0ms (predicted Medium = 8.0 * 1.6 = 12.8ms <= 0.90 * 16.6ms) -> recovers!
        in.measured_gpu_ms = 8.0;
        const double clear_t = cur_t;
        GpuRtBudget b_rec = b_demoted;
        double recover_dt = 0.0;
        for (int step = 1; step <= 60; ++step) {
            cur_t += 0.15;
            b_rec = SelectRayTracingBudgetAdaptive(in, cur_t, ctrl);
            if (b_rec.tier == ERayTracingQualityTier::Medium) {
                recover_dt = cur_t - clear_t;
                break;
            }
        }
        CHECK(b_rec.tier == ERayTracingQualityTier::Medium);
        CHECK(recover_dt > 0.0 && recover_dt <= 10.0);
        std::printf("  [Issue152 AutoBudget] demote_t=%.2fs (Low max_rays=%u gi=%u sec=%u) recover_dt=%.2fs\n",
                    demote_t, b_demoted.max_rays_per_internal_sample,
                    b_demoted.gi_candidates_per_px, b_demoted.secondary_visibility_rays_per_sample, recover_dt);
    }

    // 2. Live Metal 3 diagnostic query counter check with kRhiAaaFlagRtDiffuseFillPreserve on Low:
    //    proves ZERO extra rays (d_gi == 0, d_sec == 0, max_queries_single_sample <= 3)!
    {
        ScopedCvarInt152 cv_ae("r.AutoExposure", 0);
        ScopedCvarInt152 cv_vf("r.VolumetricFog", 0);
        ScopedCvarInt152 cv_bl("r.Bloom", 0);
        ScopedCvarInt152 cv_taa("r.VioTAA", 0);
        ScopedCvarInt152 cv_rt("r.RayTracing", 1);
        ScopedCvarInt152 cv_gi("r.VioGI", 1);
        ScopedCvarInt152 cv_ao("r.GTAO", 1);
        ScopedCvarInt152 cv_sh("r.Shadow.Enable", 1);
        ScopedCvarInt152 cv_rq("r.RayTracing.Quality", 1);
        ScopedCvarInt152 cv_mb("r.RayTracing.MultiBounce", 1);
        ScopedCvarInt152 cv_dn("r.RayTracing.Denoise", 1);

        McpServerConfig cfg;
        cfg.headless = true;
        cfg.width = 480;
        cfg.height = 270;
        cfg.rhi_backend = RHIBackendPreference::Metal3;

        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp152(srv));
        int req_id = 100;
        CHECK(SetupIssue152Scene(srv, req_id));

        IRHIDevice* dev = srv.GetRenderer()->Device();
        CHECK(dev != nullptr);
        dev->SetRayTracingDiagnosticsEnabled(true);
        CHECK(dev->IsRayTracingDiagnosticsEnabled());

        FrameMetrics fm{};
        for (int f = 0; f < 3; ++f) {
            srv.World()->Tick(1.0f / 60.0f);
            CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
        }
        dev->WaitForGpuPassTimings();
        const GpuRtDiagnosticQueryCounts counts = dev->LastRayTracingDiagnosticQueryCounts();
        CHECK(counts.valid);
        CHECK(!counts.used_multibounce_kernel);
        CHECK(counts.active_surface_samples > 500u);
        CHECK_EQ(counts.gi_candidate_queries, 0u);
        CHECK_EQ(counts.secondary_vis_queries, 0u);
        CHECK_EQ(counts.refl_second_bounce_queries, 0u);
        CHECK(counts.max_queries_single_sample <= 3u);

        std::printf("  [Issue152 DiagRayCap Low+MB=1] samples=%u sky=%u ao=%u r1=%u gi=%u sec=%u max=%u\n",
                    counts.active_surface_samples, counts.sky_vis_queries, counts.short_ao_queries,
                    counts.refl_primary_queries, counts.gi_candidate_queries,
                    counts.secondary_vis_queries, counts.max_queries_single_sample);

        dev->SetRayTracingDiagnosticsEnabled(false);
        srv.Shutdown();
    }
}

OOO_TEST(Issue152_Metal3_MovingOccluderResponsivenessOnLowAndTransition) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    ScopedCvarInt152 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt152 cv_vf("r.VolumetricFog", 0);
    ScopedCvarInt152 cv_bl("r.Bloom", 0);
    ScopedCvarInt152 cv_taa("r.VioTAA", 0);
    ScopedCvarInt152 cv_rt("r.RayTracing", 1);
    ScopedCvarInt152 cv_gi("r.VioGI", 1);
    ScopedCvarInt152 cv_ao("r.GTAO", 1);
    ScopedCvarInt152 cv_sh("r.Shadow.Enable", 1);
    ScopedCvarInt152 cv_rq("r.RayTracing.Quality", 1);
    ScopedCvarInt152 cv_mb("r.RayTracing.MultiBounce", 1);
    ScopedCvarInt152 cv_dn("r.RayTracing.Denoise", 1);

    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 960;
    cfg.height = 540;
    cfg.rhi_backend = RHIBackendPreference::Metal3;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp152(srv));
    int req_id = 200;
    CHECK(SetupIssue152Scene(srv, req_id));

    UWorld* world = srv.World();
    Renderer* renderer = srv.GetRenderer();
    CHECK(world != nullptr && renderer != nullptr);

    // Spawn a large movable roof/occluder slab initially far away (out of sun & bounce path)
    CHECK(CallMcp152(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"cube","location":[-6000,0,0],"size_cm":100,"roughness":0.90,"color":[0.05,0.05,0.05,1]})") != nullptr);
    CHECK(world->Actors.Num() > 0);
    AActor* occluder = world->Actors[world->Actors.Num() - 1];
    CHECK(occluder != nullptr);
    occluder->SetActorScale3D(FVector(24.0, 24.0, 0.5)); // 2400cm x 2400cm x 50cm dark roof slab
    occluder->SetActorLocation(FVector(-6000.0, 0.0, 0.0)); // Parked far away initially

    auto renderPatch = [&](int frames) -> PatchLumas152 {
        FrameMetrics fm{};
        for (int f = 0; f < frames; ++f) {
            world->Tick(1.0f / 60.0f);
            CHECK(renderer->RenderWorld(world, nullptr, nullptr, fm));
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(renderer->ReadbackRGBA8(rgba, rw, rh));
        return MeasureThreeSpherePatches152(rgba, rw, rh);
    };

    // 1. Settle on Low (Q=1, MB=1) with open sunlit bounce plane
    const PatchLumas152 open_low = renderPatch(16);

    // 2. Move the dark roof occluder directly over the spheres & plane (Z=1200, blocking sun onto bounce plane & sky!)
    //    while staying on Low (Q=1, MB=1) — verify shadow/bounce drops promptly without stuck indirect light!
    occluder->SetActorLocation(FVector(650.0, -250.0, 1180.0));
    const PatchLumas152 occ_low_f4  = renderPatch(4);
    const PatchLumas152 occ_low_f16 = renderPatch(12);

    // 3. Switch Low -> Medium while occluded and verify continuity (< 5 levels)
    SetCvarInt152("r.RayTracing.Quality", 2);
    const PatchLumas152 occ_med_f1  = renderPatch(1);
    const PatchLumas152 occ_med_f12 = renderPatch(11);

    // 4. Move occluder away AND transition Medium -> Low simultaneously — verify prompt brightness recovery!
    occluder->SetActorLocation(FVector(-6000.0, 0.0, 0.0));
    SetCvarInt152("r.RayTracing.Quality", 1);
    const PatchLumas152 rec_low_f16 = renderPatch(16);

    std::printf("  [Issue152 MovingOccluder] open_low=(%.2f,%.2f,%.2f) occ_low_f4=(%.2f,%.2f,%.2f) occ_low_f16=(%.2f,%.2f,%.2f) occ_med_f1=(%.2f,%.2f,%.2f) occ_med_f12=(%.2f,%.2f,%.2f) rec_low=(%.2f,%.2f,%.2f)\n",
                open_low.dark, open_low.mid, open_low.light,
                occ_low_f4.dark, occ_low_f4.mid, occ_low_f4.light,
                occ_low_f16.dark, occ_low_f16.mid, occ_low_f16.light,
                occ_med_f1.dark, occ_med_f1.mid, occ_med_f1.light,
                occ_med_f12.dark, occ_med_f12.mid, occ_med_f12.light,
                rec_low_f16.dark, rec_low_f16.mid, rec_low_f16.light);

    // Occluder must promptly darken the bounce-lit shadow side on Low (no stuck/lagged GI!)
    CHECK(occ_low_f4.light  < open_low.light - 5.0);
    CHECK(occ_low_f16.light < open_low.light - 12.0);
    CHECK(occ_low_f16.mid   < open_low.mid   - 8.0);
    // Low <-> Medium continuity holds even while occluded
    CHECK(MaxPatchDelta152(occ_low_f16, occ_med_f1)  < 5.0);
    CHECK(MaxPatchDelta152(occ_low_f16, occ_med_f12) < 5.0);
    // Removing occluder while transitioning Medium -> Low promptly recovers original brightness
    CHECK(MaxPatchDelta152(open_low, rec_low_f16) < 5.0);

    // 5. Disable RT -> move occluder in -> re-enable RT: frame 1 MUST NOT bleed stale bright pre-disable history!
    SetCvarInt152("r.RayTracing", 0);
    occluder->SetActorLocation(FVector(650.0, -250.0, 1180.0));
    (void)renderPatch(2);
    SetCvarInt152("r.RayTracing", 1);
    SetCvarInt152("r.RayTracing.Quality", 1);
    const PatchLumas152 reenable_occ_f1  = renderPatch(1);
    const PatchLumas152 reenable_occ_f12 = renderPatch(12);
    std::printf("  [Issue152 RT Re-enable Occ] f1=(%.2f,%.2f,%.2f) f12=(%.2f,%.2f,%.2f)\n",
                reenable_occ_f1.dark, reenable_occ_f1.mid, reenable_occ_f1.light,
                reenable_occ_f12.dark, reenable_occ_f12.mid, reenable_occ_f12.light);
    CHECK(reenable_occ_f1.light < open_low.light - 25.0);
    CHECK(reenable_occ_f1.mid   < open_low.mid   - 20.0);
    CHECK(MaxPatchDelta152(reenable_occ_f1, reenable_occ_f12) < 5.0);

    srv.Shutdown();
}
#endif
