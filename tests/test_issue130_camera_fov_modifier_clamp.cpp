#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/vio_framework_ext.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

#if defined(__APPLE__)
struct ScopedCvarInt130 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt130(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt130() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

bool InitMcp130(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue130-test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp130(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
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

struct ScanlineWidth130 {
    int color_width_px = 0;
    int pick_width_px = 0;
};

ScanlineWidth130 MeasureCenterScanlineBoxWidth130(const std::vector<uint8_t>& rgba, int w, int h,
                                                  const std::vector<uint32_t>& picks, int pw, int ph) {
    ScanlineWidth130 out{};
    const int cy = h / 2;
    const uint32_t center_pick = (!picks.empty() && pw == w && ph == h)
        ? picks[static_cast<size_t>(cy) * static_cast<size_t>(pw) + static_cast<size_t>(w / 2)] : 0u;
    for (int x = 0; x < w; ++x) {
        const size_t idx = (static_cast<size_t>(cy) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
        const int r = static_cast<int>(rgba[idx + 0u]);
        const int g = static_cast<int>(rgba[idx + 1u]);
        const int b = static_cast<int>(rgba[idx + 2u]);
        if (r > g + 40 && r > b + 40) out.color_width_px++;
        if (center_pick != 0u && pw == w && ph == h) {
            if (picks[static_cast<size_t>(cy) * static_cast<size_t>(pw) + static_cast<size_t>(x)] == center_pick) {
                out.pick_width_px++;
            }
        }
    }
    return out;
}
#endif

} // namespace

OOO_TEST(Issue130_SafeFovPolicyAndModifierStackParity) {
    // 1. Canonical safe FOV bounds preserve narrow telephoto (8°, 12°, 17°), standard (20°, 35°), and wide (120°, 150°)
    const float valid_fovs[] = {1.0f, 8.0f, 12.0f, 17.0f, 20.0f, 35.0f, 90.0f, 120.0f, 150.0f, 170.0f};
    for (float f : valid_fovs) {
        CHECK_NEAR(ClampSafeHorizontalFovDeg(f), f, 1e-6f);
        const GpuMat4 P = MakePerspectiveMatrixZUp(f, 16.0f / 9.0f, 2.0f, 250000.0f);
        const float expected_sx = 1.0f / std::tan(f * 0.5f * static_cast<float>(PI / 180.0));
        CHECK_NEAR(P.m[0], expected_sx, 1e-4f);
    }

    // 2. Unsafe extremes & NaN clamp safely to [kMinSafeHorizontalFovDeg, kMaxSafeHorizontalFovDeg]
    CHECK_NEAR(ClampSafeHorizontalFovDeg(0.0f), kMinSafeHorizontalFovDeg, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(-15.0f), kMinSafeHorizontalFovDeg, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(180.0f), kMaxSafeHorizontalFovDeg, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(250.0f), kMaxSafeHorizontalFovDeg, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(std::numeric_limits<float>::quiet_NaN()), 78.0f, 1e-6f);

    // 3. Empty/expired camera modifier stack contributes exact 0.0 FovOffset
    UWorld world;
    auto& mods = world.GetCameraModifiers();
    auto* zero_shake = NewObject<UCameraShakeBase>(&world);
    zero_shake->Duration = 0.015f;
    zero_shake->Scale = 0.0f;
    mods.StartCameraShake(zero_shake, 0.0f);
    for (int i = 0; i < 10; ++i) mods.Tick(1.0f / 30.0f);
    const FVioCameraModifierResult res = mods.Evaluate();
    CHECK_NEAR(res.FovOffset, 0.0f, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(8.0f + res.FovOffset), 8.0f, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(12.0f + res.FovOffset), 12.0f, 1e-6f);
    CHECK_NEAR(ClampSafeHorizontalFovDeg(17.0f + res.FovOffset), 17.0f, 1e-6f);
}

#if defined(__APPLE__)
OOO_TEST(Issue130_McpTelephotoShakeLifetimeNonzeroAndWideControl) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3) {
        return;
    }

    ScopedCvarInt130 cv_rt("r.RayTracing", 0);
    ScopedCvarInt130 cv_taa("r.VioTAA", 0);
    ScopedCvarInt130 cv_bl("r.Bloom", 0);
    ScopedCvarInt130 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt130 cv_gtao("r.GTAO", 0);
    ScopedCvarInt130 cv_gi("r.VioGI", 0);

    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.rhi_backend = RHIBackendPreference::Metal3;
    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp130(srv));
    CHECK(srv.GetRenderer() && srv.GetRenderer()->Device());

    int req_id = 10;
    const char* zero_cvars[] = {"r.RayTracing", "r.VioTAA", "r.Bloom", "r.AutoExposure", "r.GTAO", "r.VioGI"};
    for (const char* cname : zero_cvars) {
        auto r = CallMcp130(srv, req_id++, "console_set_cvar",
                            std::string("{\"name\":\"") + cname + "\",\"value\":\"0\"}");
        CHECK(r != nullptr);
    }

    // Spawn opaque red box (size_cm=40 -> 40cm cube, front face at forward_distance = 600 - 20 = 580cm)
    const double box_size_cm = 40.0;
    const double center_dist_cm = 600.0;
    const double front_dist_cm = center_dist_cm - box_size_cm * 0.5;
    auto spawn_r = CallMcp130(srv, req_id++, "actor_spawn",
        R"({"kind":"static_mesh","shape":"box","location":[600,0,200],"size_cm":40,"roughness":0.8,"color":[1,0.02,0.02,1]})");
    CHECK(spawn_r && spawn_r->GetBoolField(TEXT("ok")));

    const fs::path tmp_dir = fs::temp_directory_path() / "ooo_issue130_mcp_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    // 8°, 12°, 17° telephoto + 20°, 35° standard + 120° wide-angle control
    const double test_fovs[6] = {8.0, 12.0, 17.0, 20.0, 35.0, 120.0};
    int pre_widths[6] = {};

    auto captureAtFov = [&](double fov_deg, const char* tag) -> ScanlineWidth130 {
        char cam_args[320];
        std::snprintf(cam_args, sizeof(cam_args),
            R"({"location":[0,0,200],"look_at":[600,0,200],"fov":%.3f,"exposure":0,"bloom":0,"vignette":0})",
            fov_deg);
        auto cr = CallMcp130(srv, req_id++, "camera_set_view", cam_args);
        CHECK(cr && cr->GetBoolField(TEXT("ok")));
        CHECK_NEAR(static_cast<float>(cr->GetNumberField(TEXT("requested_fov"))), static_cast<float>(fov_deg), 1e-3f);
        CHECK_NEAR(static_cast<float>(cr->GetNumberField(TEXT("effective_fov"))), static_cast<float>(fov_deg), 1e-3f);

        const std::string out_png = (tmp_dir / (std::string(tag) + ".png")).string();
        auto fr = CallMcp130(srv, req_id++, "render_frame_and_capture",
                             "{\"width\":1280,\"height\":720,\"output_path\":\"" + out_png + "\"}");
        CHECK(fr && fr->GetBoolField(TEXT("ok")));
        CHECK_NEAR(srv.GetRenderer()->LastRequestedFovDeg(), static_cast<float>(fov_deg), 1e-3f);
        CHECK_NEAR(srv.GetRenderer()->LastEffectiveFovDeg(), static_cast<float>(fov_deg), 1e-3f);

        std::vector<uint8_t> rgba; int rw = 0, rh = 0;
        std::vector<uint32_t> picks; int pw = 0, ph = 0;
        CHECK(srv.GetRenderer()->Device()->ReadbackColorRGBA8(rgba, rw, rh) && rw == 1280 && rh == 720);
        CHECK(srv.GetRenderer()->Device()->ReadbackActorPickIds(picks, pw, ph) && pw == 1280 && ph == 720);
        return MeasureCenterScanlineBoxWidth130(rgba, rw, rh, picks, pw, ph);
    };

    // Step 1: Capture BEFORE camera modifier stack exists
    for (int i = 0; i < 6; ++i) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "pre_%.0f", test_fovs[i]);
        const ScanlineWidth130 sw = captureAtFov(test_fovs[i], tag);
        const double expected_px = 1280.0 * box_size_cm /
            (2.0 * front_dist_cm * std::tan(test_fovs[i] * 0.5 * (PI / 180.0)));
        std::printf("  [Issue130 pre  fov=%5.1f] color_w=%d pick_w=%d expected=%.1f\n",
                    test_fovs[i], sw.color_width_px, sw.pick_width_px, expected_px);
        CHECK(std::abs(static_cast<double>(sw.color_width_px) - expected_px) <= 3.0);
        CHECK(std::abs(sw.color_width_px - sw.pick_width_px) <= 2);
        pre_widths[i] = sw.color_width_px;
    }

    // Step 2: Trigger zero-amplitude camera_shake (lazily instantiates world->CameraModifiers) and expire over 10 ticks @ 30Hz
    auto sh = CallMcp130(srv, req_id++, "camera_shake",
                         R"({"duration_s":0.015,"scale":0,"amplitude_cm":0,"rot_amplitude_deg":0,"trauma":0})");
    CHECK(sh && sh->GetBoolField(TEXT("ok")));
    auto tk = CallMcp130(srv, req_id++, "world_tick", R"({"steps":10,"dt_s":0.0333333})");
    CHECK(tk != nullptr);

    // Step 3: Reapply identical views — ALL lenses (including 8°, 12°, 17° telephoto and 120° wide) MUST match pre-shake widths!
    for (int i = 0; i < 6; ++i) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "post_%.0f", test_fovs[i]);
        const ScanlineWidth130 sw = captureAtFov(test_fovs[i], tag);
        const double expected_px = 1280.0 * box_size_cm /
            (2.0 * front_dist_cm * std::tan(test_fovs[i] * 0.5 * (PI / 180.0)));
        std::printf("  [Issue130 post fov=%5.1f] color_w=%d pick_w=%d pre=%d expected=%.1f\n",
                    test_fovs[i], sw.color_width_px, sw.pick_width_px, pre_widths[i], expected_px);
        CHECK(std::abs(sw.color_width_px - pre_widths[i]) <= 1);
        CHECK(std::abs(static_cast<double>(sw.color_width_px) - expected_px) <= 3.0);
        CHECK(std::abs(sw.color_width_px - sw.pick_width_px) <= 2);
    }

    // Step 4: Nonzero FOV shake on 12° telephoto lens -> verify wider effective FOV narrows box during shake,
    //         then expires and settles cleanly back to original 12° telephoto framing!
    {
        auto cr = CallMcp130(srv, req_id++, "camera_set_view",
                             R"({"location":[0,0,200],"look_at":[600,0,200],"fov":12,"exposure":0,"bloom":0,"vignette":0})");
        CHECK(cr && cr->GetBoolField(TEXT("ok")));

        // Inject a pure FOV camera shake (+6° peak at initial phase pi/2, 0.2s duration)
        UWorld* world = srv.World();
        CHECK(world != nullptr);
        auto* fov_shake = NewObject<UCameraShakeBase>(world);
        fov_shake->Duration = 0.20f;
        fov_shake->BlendInTime = 0.0f;
        fov_shake->BlendOutTime = 0.05f;
        fov_shake->Scale = 1.0f;
        fov_shake->FovOsc = {6.0f, 1.0f, static_cast<float>(PI * 0.5)}; // +6° peak at t=0.02s
        world->GetCameraModifiers().StartCameraShake(fov_shake, 1.0f);
        world->GetCameraModifiers().Tick(0.02f);

        const std::string p_active = (tmp_dir / "fov_shake_active.png").string();
        auto fa = CallMcp130(srv, req_id++, "render_frame_and_capture",
                             "{\"width\":1280,\"height\":720,\"output_path\":\"" + p_active + "\"}");
        CHECK(fa && fa->GetBoolField(TEXT("ok")));
        CHECK_NEAR(srv.GetRenderer()->LastRequestedFovDeg(), 12.0f, 1e-3f);
        CHECK(srv.GetRenderer()->LastEffectiveFovDeg() > 17.0f && srv.GetRenderer()->LastEffectiveFovDeg() < 19.0f);
        std::vector<uint8_t> rgba_a; int rwa = 0, rha = 0;
        std::vector<uint32_t> picks_a; int pwa = 0, pha = 0;
        CHECK(srv.GetRenderer()->Device()->ReadbackColorRGBA8(rgba_a, rwa, rha));
        CHECK(srv.GetRenderer()->Device()->ReadbackActorPickIds(picks_a, pwa, pha));
        const ScanlineWidth130 sw_active = MeasureCenterScanlineBoxWidth130(rgba_a, rwa, rha, picks_a, pwa, pha);
        // Active +6° FOV widens lens from 12° to ~18°, so box MUST be noticeably narrower than 12° pre_widths[1]
        CHECK(sw_active.color_width_px < pre_widths[1] - 80);

        // Expire the shake completely and verify exact return to original 12° telephoto framing!
        auto tk2 = CallMcp130(srv, req_id++, "world_tick", R"({"steps":12,"dt_s":0.0333333})");
        CHECK(tk2 != nullptr);
        const ScanlineWidth130 sw_settled = captureAtFov(12.0, "fov_shake_settled");
        CHECK(std::abs(sw_settled.color_width_px - pre_widths[1]) <= 1);
    }

    fs::remove_all(tmp_dir, ec);
}
#endif
