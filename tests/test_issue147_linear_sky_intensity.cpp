#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_metal.h"
#include "ooo/rhi_vulkan.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt147 {
    std::string name;
    int saved = 0;
    bool had = false;
    ScopedCvarInt147(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) {
            saved = cv->GetInt();
            had = true;
            cv->Set(val);
        }
    }
    ~ScopedCvarInt147() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(saved);
            }
        }
    }
};

bool InitMcp147(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue147_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp147(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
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

double MeanCenterPatchLuma147(const std::vector<uint8_t>& rgba, int w, int h, int box) {
    const int x0 = (w - box) / 2;
    const int y0 = (h - box) / 2;
    double sum = 0.0;
    int cnt = 0;
    for (int y = y0; y < y0 + box; ++y) {
        for (int x = x0; x < x0 + box; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sum += 0.2126 * rgba[i + 0] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
}

void RunSkyIntensityLadder147(RHIBackendPreference backend_pref, const char* backend_tag) {
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
    cfg.rhi_backend = backend_pref;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp147(srv));
    int req_id = 10;

    CHECK(CallMcp147(srv, ++req_id, "camera_set_view",
        R"({"location":[-220,0,120],"look_at":[0,0,120],"fov":45,"exposure":0,"bloom":0,"vignette":0})") != nullptr);
    CHECK(CallMcp147(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","location":[0,0,120],"size_cm":140,"roughness":0.78,"color":[0.55,0.55,0.55,1]})") != nullptr);

    UWorld* w = srv.World();
    CHECK(w != nullptr);
    // Disable default directional sun & default sky light from McpServer::SetupDefaultScene()
    // so ONLY our controlled sky light actor drives the scene!
    for (USceneComponent* sc : w->SceneComponents) {
        if (auto* dl = Cast<UDirectionalLightComponent>(sc)) {
            dl->SetIntensity(0.0f);
            dl->SetVisibility(false);
        } else if (auto* sl = Cast<USkyLightComponent>(sc)) {
            sl->SetIntensity(0.0f);
            sl->SetVisibility(false);
        }
    }
    AActor* sky_actor = w->SpawnActor<AActor>();
    auto* sky_comp = NewObject<USkyLightComponent>(sky_actor, TEXT("SkyLight147"));
    sky_comp->SetLightColor(FLinearColor(0.55f, 0.72f, 1.0f, 1.0f));
    sky_comp->SetIntensity(0.0f);
    sky_comp->RegisterComponent();
    sky_actor->RootComponent = sky_comp;

    auto measureAt = [&](float intensity, bool hidden) -> double {
        sky_actor->SetActorHiddenInGame(hidden);
        sky_comp->SetIntensity(intensity);
        FrameMetrics fm{};
        for (int f = 0; f < 3; ++f) {
            w->Tick(1.0f / 60.0f);
            CHECK(srv.GetRenderer() && srv.GetRenderer()->RenderWorld(w, nullptr, nullptr, fm));
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, rw, rh));
        return MeanCenterPatchLuma147(rgba, rw, rh, 64);
    };

    const double l_hidden = measureAt(1.8f, true);
    const double l_0      = measureAt(0.0f, false);
    const double l_05     = measureAt(0.5f, false);
    const double l_1      = measureAt(1.0f, false);
    const double l_4      = measureAt(4.0f, false);
    const double l_8      = measureAt(8.0f, false);

    std::printf("  [Issue147 %s] hidden=%.2f  0=%.2f  0.5=%.2f  1.0=%.2f  4.0=%.2f  8.0=%.2f\n",
                backend_tag, l_hidden, l_0, l_05, l_1, l_4, l_8);

    // 1. sky_intensity == 0 must equal hidden ASkyLight and leave zero ambient residual!
    CHECK(std::fabs(l_0 - l_hidden) <= 0.5);
    CHECK(l_0 <= 1.0);
    CHECK(l_hidden <= 1.0);

    // 2. Strictly monotonic across the entire 0 < 0.5 < 1 < 4 < 8 range (no [0.35, 4.0] clamp!)
    CHECK(l_05 > l_0 + 5.0);
    CHECK(l_1  > l_05 + 5.0);
    CHECK(l_4  > l_1 + 15.0);
    CHECK(l_8  > l_4 + 5.0);

    srv.Shutdown();
}

} // namespace

// ============================================================================
// Issue #147: Linear Sky Intensity Scaling & Zero-Residual at 0 / Hidden Sky
// Verifies Metal 3 (non-RT & HW RT when supported) and live Vulkan 1.3 (when ICD present).
// ============================================================================
OOO_TEST(Issue147_LinearSkyIntensityAndZeroResidual) {
    ScopedCvarInt147 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt147 cv_taa("r.VioTAA", 0);
    ScopedCvarInt147 cv_rt("r.RayTracing", 0);
    ScopedCvarInt147 cv_bl("r.Bloom", 0);
    ScopedCvarInt147 cv_gi("r.VioGI", 1);
    ScopedCvarInt147 cv_sh("r.Shadow.Enable", 0);

#if defined(__APPLE__)
    const auto cap = ProbeMetalDeviceCapabilities();
    if (cap.available && !cap.is_paravirtual) {
        RunSkyIntensityLadder147(RHIBackendPreference::Metal3, "Metal3_NoRT");
        auto rt_probe = CreateMetalRHIDevice();
        if (rt_probe && rt_probe->Initialize(64, 64, true, nullptr)) {
            const bool hw_rt = rt_probe->GetRayTracingCapabilities().api_supported;
            rt_probe->Shutdown();
            if (hw_rt) {
                ScopedCvarInt147 cv_rt_on("r.RayTracing", 1);
                RunSkyIntensityLadder147(RHIBackendPreference::Metal3, "Metal3_RT");
            }
        }
    }
#endif

    // Also run on live Vulkan 1.3 whenever a Vulkan ICD + glslangValidator is present!
    const auto vk_info = QueryVulkanDeviceInfo();
    if (vk_info.available) {
        auto vk_dev = CreateVulkanRHIDevice();
        if (vk_dev && vk_dev->Initialize(64, 64, true, nullptr)) {
            const bool live_ok = (GetVulkanRuntimeStats(vk_dev.get()).spirv_modules_compiled > 0u);
            vk_dev->Shutdown();
            if (live_ok) {
                RunSkyIntensityLadder147(RHIBackendPreference::Vulkan, "Vulkan13");
            }
        }
    }
}
