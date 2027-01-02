#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_metal.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt143 {
    std::string name;
    int saved = 0;
    bool had = false;
    ScopedCvarInt143(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) {
            saved = cv->GetInt();
            had = true;
            cv->Set(val);
        }
    }
    ~ScopedCvarInt143() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(saved);
            }
        }
    }
};

bool InitMcp143(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue143_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp143(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                            ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                            "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) {
        return nullptr;
    }
    const TSharedPtr<FJsonObject>* result_obj = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), result_obj) || !result_obj || !(*result_obj)) {
        return nullptr;
    }
    const TArray<TSharedPtr<FJsonValue>>* content_arr = nullptr;
    if (!(*result_obj)->TryGetArrayField(TEXT("content"), content_arr) || !content_arr || content_arr->Num() == 0) {
        return nullptr;
    }
    FString text_payload;
    if (!(*content_arr)[0] || (*content_arr)[0]->Type != EJson::Object ||
        !(*content_arr)[0]->AsObject()->TryGetStringField(TEXT("text"), text_payload)) {
        return nullptr;
    }
    TSharedPtr<FJsonObject> parsed;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(text_payload), parsed)) {
        return nullptr;
    }
    return parsed;
}

#if defined(__APPLE__)
double MeanCenterLuma143(const std::vector<uint8_t>& rgba, int w, int h) {
    const int x0 = w / 4, x1 = (w * 3) / 4;
    const int y0 = h / 4, y1 = (h * 3) / 4;
    double sum = 0.0;
    int cnt = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sum += 0.2126 * rgba[i + 0] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
}
#endif

} // namespace

// ============================================================================
// Issue #143 (Cross-OS Contract):
//  1. kRhiAaaFlagCameraCut is distinct from all RT flags and exact in float32.
//  2. Shortest-arc quaternion angle handles FRotator::Quaternion() sign flip across ±180°.
//  3. UWorld::Tick(dt) stores DeltaSeconds accurately across 30/60/120 Hz.
// ============================================================================
OOO_TEST(Issue143_ShortestArcYawSeamCameraCutFlagAndDtContract) {
    // 1. Flag bit disjointness & IEEE-754 float32 exactness
    CHECK((kRhiAaaFlagCameraCut & kRhiAaaFlagRtSoftShadows) == 0u);
    CHECK((kRhiAaaFlagCameraCut & kRhiAaaFlagRtRestirDI) == 0u);
    CHECK_EQ(static_cast<uint32_t>(static_cast<float>(kRhiAaaFlagCameraCut)), kRhiAaaFlagCameraCut);

    // 2. Shortest-arc quaternion dot product across ±180° yaw seam
    auto shortestArcAngleDeg = [](const FRotator& a, const FRotator& b) -> double {
        FQuat qa = a.Quaternion();
        FQuat qb = b.Quaternion();
        const double la = std::sqrt(qa.X * qa.X + qa.Y * qa.Y + qa.Z * qa.Z + qa.W * qa.W);
        const double lb = std::sqrt(qb.X * qb.X + qb.Y * qb.Y + qb.Z * qb.Z + qb.W * qb.W);
        if (la > 1e-12) { qa.X /= la; qa.Y /= la; qa.Z /= la; qa.W /= la; }
        if (lb > 1e-12) { qb.X /= lb; qb.Y /= lb; qb.Z /= lb; qb.W /= lb; }
        const double qdot = std::clamp(std::fabs(qa.X * qb.X + qa.Y * qb.Y + qa.Z * qb.Z + qa.W * qb.W), 0.0, 1.0);
        return 2.0 * std::acos(qdot) * (180.0 / 3.14159265358979323846);
    };
    const double d_noseam = shortestArcAngleDeg(FRotator(0, 179.625, 0), FRotator(0, 179.875, 0));
    const double d_seam   = shortestArcAngleDeg(FRotator(0, -179.875, 0), FRotator(0, 179.875, 0));
    const double d_cut    = shortestArcAngleDeg(FRotator(0, 0.0, 0), FRotator(0, 45.0, 0));
    CHECK(std::fabs(d_noseam - 0.25) < 1e-3);
    CHECK(std::fabs(d_seam - 0.25) < 1e-3);
    CHECK(d_cut > 44.9 && d_cut < 45.1);

    // 3. UWorld::Tick stores DeltaSeconds cleanly across 30/60/120 Hz
    UWorld w;
    w.Tick(1.0f / 30.0f);
    CHECK(std::fabs(w.GetDeltaSeconds() - (1.0f / 30.0f)) < 1e-6f);
    w.Tick(1.0f / 60.0f);
    CHECK(std::fabs(w.GetDeltaSeconds() - (1.0f / 60.0f)) < 1e-6f);
    w.Tick(1.0f / 120.0f);
    CHECK(std::fabs(w.GetDeltaSeconds() - (1.0f / 120.0f)) < 1e-6f);

    // 4. Exponential adaptation formula equivalence across 30/60/120 Hz over 1/15s
    auto stepAlpha = [](double dt, int steps) -> double {
        double e = 0.5;
        const double target = 2.0;
        const double a = 1.0 - std::exp(-dt * 25.846974);
        for (int i = 0; i < steps; ++i) e = e + (target - e) * a;
        return e;
    };
    const double e30  = stepAlpha(1.0 / 30.0, 2);
    const double e60  = stepAlpha(1.0 / 60.0, 4);
    const double e120 = stepAlpha(1.0 / 120.0, 8);
    CHECK(std::fabs(e30 - e60) < 1e-6);
    CHECK(std::fabs(e120 - e60) < 1e-6);
    // Exact 0.35 per-frame blend at 60 Hz!
    CHECK(std::fabs((1.0 - std::exp(-(1.0 / 60.0) * 25.846974)) - 0.35) < 1e-5);
}

// ============================================================================
// Issue #143 (Live Metal 3 GPU):
//  1. Exact ±180° yaw seam crossing matches non-seam step within <= 1.0 sRGB code value.
//  2. r.VioTAA=0 stationary scene smoothly adapts eye exposure (neither frozen nor instant-snapped).
//  3. Genuine hard cut snaps eye exposure immediately.
//  4. 30 / 60 / 120 Hz dt exponential eye adaptation matches over equal wall time.
// ============================================================================
OOO_TEST(Issue143_Metal3_YawSeamExposure_TaaOffAdapt_AndFrameRateAlignment) {
#if !defined(__APPLE__)
    return;
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    ScopedCvarInt143 cv_ae("r.AutoExposure", 1);
    ScopedCvarInt143 cv_taa("r.VioTAA", 1);
    ScopedCvarInt143 cv_rt("r.RayTracing", 0);
    ScopedCvarInt143 cv_bl("r.Bloom", 0);
    ScopedCvarInt143 cv_gi("r.VioGI", 0);
    ScopedCvarInt143 cv_sh("r.Shadow.Enable", 0);

    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
    cfg.rhi_backend = RHIBackendPreference::Metal3;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp143(srv));
    int req_id = 10;

    // Disable McpServer default directional sun & sky light so ONLY our controlled point lights drive exposure!
    UWorld* w = srv.World();
    CHECK(w != nullptr);
    for (USceneComponent* sc : w->SceneComponents) {
        if (auto* dl = Cast<UDirectionalLightComponent>(sc)) {
            dl->SetIntensity(0.0f);
            dl->SetVisibility(false);
        } else if (auto* sl = Cast<USkyLightComponent>(sc)) {
            sl->SetIntensity(0.0f);
            sl->SetVisibility(false);
        }
    }

    // Wall cube at -X (facing yaw = ±180°, front face at x = -280 + 200 = -80) and bright cube at +X (facing yaw = 0°)
    CHECK(CallMcp143(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"cube","location":[-380,0,120],"size_cm":400,"roughness":0.85,"color":[0.65,0.65,0.65,1]})") != nullptr);
    CHECK(CallMcp143(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"cube","location":[380,0,120],"size_cm":400,"roughness":0.85,"color":[0.85,0.85,0.85,1]})") != nullptr);

    AActor* west_light_actor = w->SpawnActor<AActor>();
    auto* west_light = NewObject<UPointLightComponent>(west_light_actor, TEXT("WestLight143"));
    west_light->SetRelativeLocation(FVector(-60, 0, 120));
    west_light->AttenuationRadius = 240.0f; // Isolated to west wall at x = -180 (distance 120 cm; east wall at +180 is 240+ cm away)
    west_light->IntensityUnits = 1u; // candela
    west_light->Intensity = 12.0f;
    west_light->LightColor = FLinearColor(1.0f, 1.0f, 1.0f, 1.0f);
    west_light->RegisterComponent();
    west_light_actor->RootComponent = west_light;

    AActor* east_light_actor = w->SpawnActor<AActor>();
    auto* east_light = NewObject<UPointLightComponent>(east_light_actor, TEXT("EastLight143"));
    east_light->SetRelativeLocation(FVector(60, 0, 120));
    east_light->AttenuationRadius = 220.0f; // Strictly isolated from west wall at x = -180 (distance 240 cm > 220 cm!)
    east_light->IntensityUnits = 1u; // candela
    east_light->Intensity = 20.0f;
    east_light->LightColor = FLinearColor(1.0f, 1.0f, 1.0f, 1.0f);
    east_light->RegisterComponent();
    east_light_actor->RootComponent = east_light;

    auto renderFrameAndLuma = [&](double yaw_deg, float dt) -> double {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      R"({"location":[0,0,120],"rotation":[0,%.4f,0],"fov":45,"exposure":0,"bloom":0,"vignette":0})",
                      yaw_deg);
        CHECK(CallMcp143(srv, ++req_id, "camera_set_view", buf) != nullptr);
        w->Tick(dt);
        FrameMetrics fm{};
        CHECK(srv.GetRenderer() && srv.GetRenderer()->RenderWorld(w, nullptr, nullptr, fm));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, rw, rh));
        return MeanCenterLuma143(rgba, rw, rh);
    };

    // --- Part A: Exact ±180° yaw seam parity (+179.625 -> +179.875 vs -179.875 -> +179.875) ---
    auto runSeamProbe = [&](double start_yaw, double end_yaw) -> double {
        // Hard cut to east bright wall so we always start from identical clean state
        for (int i = 0; i < 4; ++i) renderFrameAndLuma(0.0, 1.0f / 60.0f);
        // Set west wall bright so exposure adapts low (~0.45) at start_yaw
        west_light->SetIntensity(12.0f);
        for (int i = 0; i < 12; ++i) renderFrameAndLuma(start_yaw, 1.0f / 60.0f);
        // Drop west wall brightness sharply (target exposure ~2.5+), then take 1 small 0.25° yaw step to end_yaw:
        // If ±180° seam falsely triggers camera_cut, exposure snaps immediately much brighter!
        west_light->SetIntensity(0.20f);
        return renderFrameAndLuma(end_yaw, 1.0f / 60.0f);
    };

    const double luma_no_seam = runSeamProbe(179.625, 179.875);
    const double luma_cross_seam = runSeamProbe(-179.875, 179.875);
    std::printf("  [Issue143 Metal3 Seam] +179.625->+179.875=%.2f  -179.875->+179.875=%.2f  diff=%.2f\n",
                luma_no_seam, luma_cross_seam, std::fabs(luma_no_seam - luma_cross_seam));
    CHECK(std::fabs(luma_no_seam - luma_cross_seam) <= 1.0);

    // --- Part B: Stationary adaptation works smoothly with r.VioTAA=0 ---
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioTAA"))->Set(0);
    west_light->SetIntensity(12.0f);
    for (int i = 0; i < 12; ++i) renderFrameAndLuma(180.0, 1.0f / 60.0f);
    west_light->SetIntensity(0.20f);
    const double taa0_f1 = renderFrameAndLuma(180.0, 1.0f / 60.0f);
    const double taa0_f2 = renderFrameAndLuma(180.0, 1.0f / 60.0f);
    double taa0_f12 = taa0_f2;
    for (int i = 0; i < 10; ++i) taa0_f12 = renderFrameAndLuma(180.0, 1.0f / 60.0f);
    std::printf("  [Issue143 Metal3 TAA=0] f1=%.2f f2=%.2f f12=%.2f\n", taa0_f1, taa0_f2, taa0_f12);
    CHECK(taa0_f2 > taa0_f1 + 3.0);
    CHECK(taa0_f12 > taa0_f2 + 3.0);

    // --- Part C: Genuine hard cut snaps immediately even with r.VioTAA=0 ---
    for (int i = 0; i < 6; ++i) renderFrameAndLuma(0.0, 1.0f / 60.0f);
    west_light->SetIntensity(0.20f);
    const double cut_f1 = renderFrameAndLuma(180.0, 1.0f / 60.0f);
    double cut_steady = cut_f1;
    for (int i = 0; i < 8; ++i) cut_steady = renderFrameAndLuma(180.0, 1.0f / 60.0f);
    std::printf("  [Issue143 Metal3 HardCut] f1=%.2f steady=%.2f diff=%.2f\n",
                cut_f1, cut_steady, std::fabs(cut_f1 - cut_steady));
    CHECK(std::fabs(cut_f1 - cut_steady) <= 2.5);

    // --- Part D: 30 / 60 / 120 Hz dt response alignment over equal wall-clock time (1/15 s) ---
    auto runRateProbe = [&](int frames, float dt) -> double {
        west_light->SetIntensity(12.0f);
        for (int i = 0; i < 12; ++i) renderFrameAndLuma(180.0, 1.0f / 60.0f);
        west_light->SetIntensity(0.20f);
        double out = 0.0;
        for (int i = 0; i < frames; ++i) out = renderFrameAndLuma(180.0, dt);
        return out;
    };
    const double hz30  = runRateProbe(2, 1.0f / 30.0f);
    const double hz60  = runRateProbe(4, 1.0f / 60.0f);
    const double hz120 = runRateProbe(8, 1.0f / 120.0f);
    std::printf("  [Issue143 Metal3 dt-align 66.7ms] 30Hz=%.2f 60Hz=%.2f 120Hz=%.2f\n", hz30, hz60, hz120);
    CHECK(std::fabs(hz30 - hz60) <= 3.0);
    CHECK(std::fabs(hz120 - hz60) <= 3.0);

    srv.Shutdown();
#endif
}
