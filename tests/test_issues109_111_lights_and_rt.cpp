#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

bool InitMcp109(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issues109_111_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp109(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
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

TSharedPtr<FJsonObject> ReadMcpResource109(McpServer& srv, int id, const std::string& uri) {
    const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                            ",\"method\":\"resources/read\",\"params\":{\"uri\":\"" + uri + "\"}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) {
        return nullptr;
    }
    const TSharedPtr<FJsonObject>* result_obj = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), result_obj) || !result_obj || !(*result_obj)) {
        return nullptr;
    }
    const TArray<TSharedPtr<FJsonValue>>* contents = nullptr;
    if (!(*result_obj)->TryGetArrayField(TEXT("contents"), contents) || !contents || contents->Num() == 0) {
        return nullptr;
    }
    FString text_payload;
    if (!(*contents)[0] || (*contents)[0]->Type != EJson::Object ||
        !(*contents)[0]->AsObject()->TryGetStringField(TEXT("text"), text_payload)) {
        return nullptr;
    }
    TSharedPtr<FJsonObject> parsed;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(text_payload), parsed)) {
        return nullptr;
    }
    return parsed;
}

std::string ActorId109(const TSharedPtr<FJsonObject>& obj) {
    if (!obj) return {};
    FString s;
    return obj->TryGetStringField(TEXT("actor_id"), s) ? s.Std() : std::string{};
}

struct ScopedCvarInt109 {
    std::string name;
    int saved = 0;
    bool had = false;
    ScopedCvarInt109(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) {
            saved = cv->GetInt();
            had = true;
            cv->Set(val);
        }
    }
    ~ScopedCvarInt109() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(saved);
            }
        }
    }
};

struct ScopedCvarFloat109 {
    std::string name;
    float saved = 0.0f;
    bool had = false;
    ScopedCvarFloat109(const char* n, float val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) {
            saved = cv->GetFloat();
            had = true;
            cv->Set(val);
        }
    }
    ~ScopedCvarFloat109() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(saved);
            }
        }
    }
};

} // namespace

// ============================================================================
// Issue #109: active_render_lights matches r.ClusteredLights selection policy
// (disabled=0, automatic=1, forced>=2) while world inventory retains all lights.
// ============================================================================
OOO_TEST(Issue109_ActiveRenderLightsMatchesClusteredModePolicy) {
    ScopedCvarInt109 cv_cl("r.ClusteredLights", 0);

    // 1. Cross-OS MCP inventory & active render selection across disabled / auto / forced clustered modes
    {
        McpServerConfig cfg;
        cfg.headless = true;
        cfg.width = 64;
        cfg.height = 64;

        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp109(srv));
        int req_id = 10;

        std::vector<std::string> pt_ids;
        for (int i = 0; i < 17; ++i) {
            auto r = CallMcp109(srv, ++req_id, "actor_spawn",
                "{\"kind\":\"point_light\",\"location\":[" + std::to_string(3000 + 50 * i) + ",0,1100],\"radius\":30}");
            const std::string id = ActorId109(r);
            CHECK(!id.empty());
            pt_ids.push_back(id);
        }

        auto getLightCounts = [&](int& w_pt, int& a_pt, int& w_sp, int& a_sp, bool& cl_active) {
            auto obj = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
            CHECK(obj != nullptr);
            const TSharedPtr<FJsonObject>* lo = nullptr;
            const TSharedPtr<FJsonObject>* ao = nullptr;
            CHECK(obj->TryGetObjectField(TEXT("lights"), lo) && lo && *lo);
            CHECK(obj->TryGetObjectField(TEXT("active_render_lights"), ao) && ao && *ao);
            double v = 0.0;
            CHECK((*lo)->TryGetNumberField(TEXT("point"), v)); w_pt = static_cast<int>(v);
            CHECK((*ao)->TryGetNumberField(TEXT("point"), v)); a_pt = static_cast<int>(v);
            CHECK((*lo)->TryGetNumberField(TEXT("spot"), v));  w_sp = static_cast<int>(v);
            CHECK((*ao)->TryGetNumberField(TEXT("spot"), v));  a_sp = static_cast<int>(v);
            CHECK((*ao)->TryGetBoolField(TEXT("clustered_lights_active"), cl_active));
        };

        int w_pt = 0, a_pt = 0, w_sp = 0, a_sp = 0;
        bool cl_active = false;

        // Mode 0 (disabled): 17 point lights in world, only 16 direct active!
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(0);
        getLightCounts(w_pt, a_pt, w_sp, a_sp, cl_active);
        CHECK_EQ(w_pt, 17);
        CHECK_EQ(a_pt, 16);
        CHECK(!cl_active);

        // Mode 1 (automatic): 17 > 16 triggers clustered path -> all 17 active!
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(1);
        getLightCounts(w_pt, a_pt, w_sp, a_sp, cl_active);
        CHECK_EQ(w_pt, 17);
        CHECK_EQ(a_pt, 17);
        CHECK(cl_active);

        // Back to Mode 0 + destroy 1 far light -> 16 in world, 16 direct active!
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(0);
        CHECK(CallMcp109(srv, ++req_id, "actor_destroy", "{\"actor_id\":\"" + pt_ids[0] + "\"}") != nullptr);
        getLightCounts(w_pt, a_pt, w_sp, a_sp, cl_active);
        CHECK_EQ(w_pt, 16);
        CHECK_EQ(a_pt, 16);
        CHECK(!cl_active);

        // Destroy all remaining point lights, then test 10 non-shadow spots + 1 shadow spot across modes 0, 1, 2
        for (size_t i = 1; i < pt_ids.size(); ++i) {
            CHECK(CallMcp109(srv, ++req_id, "actor_destroy", "{\"actor_id\":\"" + pt_ids[i] + "\"}") != nullptr);
        }
        UWorld* w = srv.World();
        CHECK(w != nullptr);
        // Spawn 1 shadow spot first (fits in direct spot/shadow slots), then 10 non-shadow spots
        {
            AActor* ssa = w->SpawnActor<AActor>();
            auto* ssp = NewObject<USpotLightComponent>(ssa, TEXT("ShadowSpot"));
            ssp->bCastShadows = true;
            ssp->RegisterComponent();
            ssa->RootComponent = ssp;
        }
        for (int i = 0; i < 10; ++i) {
            AActor* sa = w->SpawnActor<AActor>();
            auto* sp = NewObject<USpotLightComponent>(sa, TEXT("NonShadowSpot"));
            sp->bCastShadows = false;
            sp->RegisterComponent();
            sa->RootComponent = sp;
        }

        // Mode 0 (disabled): direct spot cap = 8
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(0);
        getLightCounts(w_pt, a_pt, w_sp, a_sp, cl_active);
        CHECK_EQ(w_sp, 11);
        CHECK_EQ(a_sp, 8);
        CHECK(!cl_active);

        // Mode 1 (auto): 10 clustered candidates <= 16 -> stays direct (cap = 8)
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(1);
        getLightCounts(w_pt, a_pt, w_sp, a_sp, cl_active);
        CHECK_EQ(w_sp, 11);
        CHECK_EQ(a_sp, 8);
        CHECK(!cl_active);

        // Mode 2 (forced): 10 clustered non-shadow spots + 1 kept shadow spot = 11 active!
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(2);
        getLightCounts(w_pt, a_pt, w_sp, a_sp, cl_active);
        CHECK_EQ(w_sp, 11);
        CHECK_EQ(a_sp, 11);
        CHECK(cl_active);

        srv.Shutdown();
    }

#if defined(__APPLE__)
    // 2. Exact bare-metal Apple Silicon Metal 3 visual repro from Issue #109 at 1920x1080
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    ScopedCvarInt109 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt109 cv_bl("r.Bloom", 0);
    ScopedCvarInt109 cv_rt("r.RayTracing", 0);
    ScopedCvarInt109 cv_taa("r.VioTAA", 0);
    ScopedCvarInt109 cv_gi("r.VioGI", 0);
    ScopedCvarInt109 cv_sh("r.Shadow.Enable", 0);
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(0);

    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 1920;
    cfg.height = 1080;
    cfg.rhi_backend = RHIBackendPreference::Metal3;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp109(srv));
    int req_id = 100;

    CHECK(CallMcp109(srv, ++req_id, "camera_set_view",
        R"({"location":[-280,0,285],"look_at":[0,0,285],"fov":40,"exposure":0,"bloom":0,"vignette":0})") != nullptr);
    CHECK(!ActorId109(CallMcp109(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","location":[0,0,285],"size_cm":94,"roughness":0.76,"color":[0.65,0.65,0.65,1]})")).empty());

    std::vector<std::string> far_ids;
    for (int i = 0; i < 16; ++i) {
        auto r = CallMcp109(srv, ++req_id, "actor_spawn",
            "{\"kind\":\"point_light\",\"location\":[" + std::to_string(3000 + 50 * i) + ",0,1100],\"radius\":30,\"intensity\":450}");
        const std::string id = ActorId109(r);
        CHECK(!id.empty());
        far_ids.push_back(id);
    }

    auto meanCenterRed = [&]() -> double {
        CHECK(CallMcp109(srv, ++req_id, "render_hardware_benchmark", R"({"frames":2,"warmup_frames":1})") != nullptr);
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(srv.GetRenderer() && srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
        const int x0 = (w - 300) / 2, y0 = (h - 300) / 2;
        double sr = 0.0;
        for (int y = y0; y < y0 + 300; ++y) {
            for (int x = x0; x < x0 + 300; ++x) {
                sr += rgba[(static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u];
            }
        }
        return sr / (300.0 * 300.0);
    };

    const double ctrl_16_red = meanCenterRed();

    // Add 17th red point light near sphere
    const std::string red_id = ActorId109(CallMcp109(srv, ++req_id, "actor_spawn",
        R"({"kind":"point_light","location":[-100,0,285],"radius":510,"intensity":450,"color":[1,0.01,0.01,1]})"));
    CHECK(!red_id.empty());

    // Clustered disabled (0): 17th light dropped -> active=16, mean red matches 16-light control
    auto intr_0 = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    const TSharedPtr<FJsonObject>* ao0 = nullptr;
    CHECK(intr_0 && intr_0->TryGetObjectField(TEXT("active_render_lights"), ao0) && ao0 && *ao0);
    double ap0 = 0.0;
    CHECK((*ao0)->TryGetNumberField(TEXT("point"), ap0));
    CHECK_EQ(static_cast<int>(ap0), 16);
    const double red_cl0 = meanCenterRed();
    CHECK(std::fabs(red_cl0 - ctrl_16_red) <= 0.5);

    // Clustered auto (1): 17 > 16 enables clustered -> active=17, mean red rises!
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(1);
    auto intr_1 = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    const TSharedPtr<FJsonObject>* ao1 = nullptr;
    CHECK(intr_1 && intr_1->TryGetObjectField(TEXT("active_render_lights"), ao1) && ao1 && *ao1);
    double ap1 = 0.0;
    CHECK((*ao1)->TryGetNumberField(TEXT("point"), ap1));
    CHECK_EQ(static_cast<int>(ap1), 17);
    const double red_cl1 = meanCenterRed();
    CHECK(red_cl1 > ctrl_16_red + 5.0);

    // Back to disabled (0) + destroy 1 far light -> red light enters direct slot 16 -> active=16, mean red rises!
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(0);
    CHECK(CallMcp109(srv, ++req_id, "actor_destroy", "{\"actor_id\":\"" + far_ids[0] + "\"}") != nullptr);
    const double red_cl0_slot16 = meanCenterRed();
    CHECK(red_cl0_slot16 > ctrl_16_red + 5.0);
    CHECK(std::fabs(red_cl0_slot16 - red_cl1) <= 1.0);

    std::printf("  [Issue109 Metal3 300x300 Mean R] ctrl16=%.2f cl0_17=%.2f cl1_17=%.2f cl0_slot16=%.2f\n",
                ctrl_16_red, red_cl0, red_cl1, red_cl0_slot16);

    srv.Shutdown();
#endif
}

// ============================================================================
// Issue #111: Distinguish RT API support, dedicated hardware ray intersection
// acceleration tier, live TLAS presence, and active frame pass state/budget.
// ============================================================================
OOO_TEST(Issue111_RayTracingCapabilitiesAccelerationTierAndActivePassState) {
    // 1. Pure cross-OS capability classification & automatic budget policy checks
    // 1a. Pre-family-9 Apple GPU (e.g. Apple M2 Ultra): API supported, NO dedicated RT intersector
    {
        GpuRayTracingProbeInput in{};
        in.backend = RHIBackendType::Metal3;
        in.device_name = "Apple M2 Ultra";
        in.available = true;
        in.api_supported = true;
        in.is_apple_gpu = true;
        in.supports_apple9_plus = false;

        const GpuRayTracingCapabilities cap = ClassifyRayTracingCapabilities(in);
        CHECK(cap.api_supported);
        CHECK(!cap.HasDedicatedAcceleration());
        CHECK(cap.acceleration_tier == ERayTracingAccelerationTier::ShaderEmulated);
        CHECK_EQ(cap.api_name, std::string("metal_raytracing"));
        CHECK_EQ(cap.acceleration_reason, std::string("metal_pre_apple9_shader_intersection"));

        // Auto budget within frame time -> Medium (half-res, no ReSTIR)
        GpuRtBudgetInput bi{};
        bi.caps = cap;
        bi.rt_cvar_mode = 1;
        bi.quality_override = -1;
        bi.render_width = 1920u;
        bi.render_height = 1080u;
        bi.measured_gpu_ms = 5.0;
        bi.target_frame_ms = 16.6;
        const GpuRtBudget b_auto = SelectRayTracingBudget(bi);
        CHECK(b_auto.tier == ERayTracingQualityTier::Medium);
        CHECK_EQ(b_auto.resolution_divisor, 2u);
        CHECK_EQ(b_auto.internal_width, 960u);
        CHECK_EQ(b_auto.internal_height, 540u);
        CHECK(!b_auto.restir_enabled);

        // Over frame budget -> automatic downgrade to Low (quarter-res)
        bi.measured_gpu_ms = 22.0;
        const GpuRtBudget b_slow = SelectRayTracingBudget(bi);
        CHECK(b_slow.tier == ERayTracingQualityTier::Low);
        CHECK_EQ(b_slow.resolution_divisor, 4u);
        CHECK_EQ(b_slow.internal_width, 480u);
        CHECK_EQ(b_slow.internal_height, 270u);

        // Explicit user override still activates High on M2!
        bi.quality_override = 3;
        const GpuRtBudget b_override = SelectRayTracingBudget(bi);
        CHECK(b_override.tier == ERayTracingQualityTier::High);
        CHECK(b_override.restir_enabled);
        CHECK_EQ(b_override.sky_visibility_rays_per_sample, 1u);
        CHECK_EQ(b_override.short_ao_rays_per_sample, 1u);
        CHECK_EQ(b_override.shadow_rays_per_px, 2u);
        CHECK_EQ(b_override.refl_rays_per_px, 2u);
        CHECK_EQ(b_override.max_reflection_bounces, 2u);
        CHECK_EQ(b_override.gi_candidates_per_px, 2u);
        CHECK_EQ(b_override.secondary_visibility_rays_per_sample, 3u);
        CHECK_EQ(b_override.max_rays_per_internal_sample, 9u);
        CHECK_EQ(b_override.max_rays_per_pixel, 9u);
    }

    // 1b. Apple family 9+ GPU (M3/M4): API supported + dedicated intersector hardware
    {
        GpuRayTracingProbeInput in{};
        in.backend = RHIBackendType::Metal3;
        in.device_name = "Apple M3 Max";
        in.available = true;
        in.api_supported = true;
        in.is_apple_gpu = true;
        in.supports_apple9_plus = true;

        const GpuRayTracingCapabilities cap = ClassifyRayTracingCapabilities(in);
        CHECK(cap.api_supported);
        CHECK(cap.HasDedicatedAcceleration());
        CHECK(cap.acceleration_tier == ERayTracingAccelerationTier::DedicatedHardware);
        CHECK_EQ(cap.acceleration_reason, std::string("metal_apple9_dedicated_intersector"));

        GpuRtBudgetInput bi{};
        bi.caps = cap;
        bi.rt_cvar_mode = 1;
        bi.quality_override = -1;
        bi.render_width = 1920u;
        bi.render_height = 1080u;
        bi.measured_gpu_ms = 8.0;
        bi.target_frame_ms = 16.6;
        const GpuRtBudget b_auto = SelectRayTracingBudget(bi);
        CHECK(b_auto.tier == ERayTracingQualityTier::High);
        CHECK(b_auto.restir_enabled);
        CHECK_EQ(b_auto.max_rays_per_internal_sample, 9u);
        CHECK_EQ(b_auto.max_rays_per_pixel, 9u);

        // Heavy frame time downgrades dedicated HW automatically
        bi.measured_gpu_ms = 19.0;
        CHECK(SelectRayTracingBudget(bi).tier == ERayTracingQualityTier::Medium);
        bi.measured_gpu_ms = 28.0;
        CHECK(SelectRayTracingBudget(bi).tier == ERayTracingQualityTier::Low);
    }

    // 1c. Supported NVIDIA DXR 1.1 adapter (RTX dedicated vs GTX shader-emulated vs unrecognized unknown)
    {
        GpuRayTracingProbeInput rtx{};
        rtx.backend = RHIBackendType::DirectX12;
        rtx.device_name = "NVIDIA GeForce RTX 4090";
        rtx.available = true;
        rtx.api_supported = true;
        rtx.dxr_tier = 11u;
        rtx.vendor_id = 0x10DEu;
        const GpuRayTracingCapabilities cap_rtx = ClassifyRayTracingCapabilities(rtx);
        CHECK(cap_rtx.api_supported);
        CHECK(cap_rtx.HasDedicatedAcceleration());
        CHECK(cap_rtx.acceleration_tier == ERayTracingAccelerationTier::DedicatedHardware);
        CHECK_EQ(cap_rtx.api_name, std::string("dxr_1_1"));

        GpuRtBudgetInput bi{};
        bi.caps = cap_rtx;
        bi.render_width = 1920u;
        bi.render_height = 1080u;
        bi.measured_gpu_ms = 6.0;
        const GpuRtBudget b_rtx = SelectRayTracingBudget(bi);
        CHECK(b_rtx.tier == ERayTracingQualityTier::High);
        CHECK(b_rtx.restir_enabled);

        GpuRayTracingProbeInput gtx = rtx;
        gtx.device_name = "NVIDIA GeForce GTX 1080 Ti";
        const GpuRayTracingCapabilities cap_gtx = ClassifyRayTracingCapabilities(gtx);
        CHECK(cap_gtx.api_supported);
        CHECK(!cap_gtx.HasDedicatedAcceleration());
        CHECK(cap_gtx.acceleration_tier == ERayTracingAccelerationTier::ShaderEmulated);

        GpuRayTracingProbeInput unk = rtx;
        unk.device_name = "FutureVendor DXR Accelerator 9000";
        unk.vendor_id = 0x9999u;
        const GpuRayTracingCapabilities cap_unk = ClassifyRayTracingCapabilities(unk);
        CHECK(cap_unk.api_supported);
        CHECK(!cap_unk.HasDedicatedAcceleration());
        CHECK(cap_unk.acceleration_tier == ERayTracingAccelerationTier::Unknown);
        bi.caps = cap_unk;
        CHECK(SelectRayTracingBudget(bi).tier == ERayTracingQualityTier::Low);
    }

    // 1d. Non-tracing fallbacks (Paravirtual Metal, DX12 WARP, Vulkan software, CUDA)
    {
        GpuRayTracingProbeInput pv{};
        pv.backend = RHIBackendType::Metal3;
        pv.device_name = "Apple Paravirtual device";
        pv.available = true;
        pv.is_paravirtual = true;
        pv.api_supported = true;
        const GpuRayTracingCapabilities cap_pv = ClassifyRayTracingCapabilities(pv);
        CHECK(!cap_pv.api_supported);
        CHECK(!cap_pv.HasDedicatedAcceleration());
        CHECK(cap_pv.acceleration_tier == ERayTracingAccelerationTier::Unsupported);

        GpuRayTracingProbeInput warp{};
        warp.backend = RHIBackendType::DirectX12;
        warp.device_name = "Microsoft Basic Render Driver (D3D12 WARP)";
        warp.available = true;
        warp.is_software_adapter = true;
        warp.api_supported = true;
        warp.dxr_tier = 11u;
        const GpuRayTracingCapabilities cap_warp = ClassifyRayTracingCapabilities(warp);
        CHECK(!cap_warp.api_supported);
        CHECK(cap_warp.acceleration_tier == ERayTracingAccelerationTier::Unsupported);

        // Even with forced override, non-tracing backend stays Off!
        GpuRtBudgetInput bi{};
        bi.caps = cap_warp;
        bi.rt_cvar_mode = 2;
        bi.quality_override = 3;
        const GpuRtBudget b_off = SelectRayTracingBudget(bi);
        CHECK(b_off.tier == ERayTracingQualityTier::Off);
        CHECK_EQ(b_off.max_rays_per_pixel, 0u);
    }

#if defined(__APPLE__)
    // 2. Live bare-metal Apple Silicon Metal 3 MCP + Renderer verification
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    // On Apple M1/M2 (pre-Apple9), API is supported while dedicated hardware acceleration is false;
    // on Apple M3/M4+ (Apple9+), both are true.
    CHECK(cap.supports_raytracing_api);
    const bool is_m1_or_m2 = (cap.device_name.find("Apple M1") != std::string::npos ||
                              cap.device_name.find("Apple M2") != std::string::npos);
    if (is_m1_or_m2) {
        CHECK(!cap.supports_dedicated_raytracing_hardware);
        CHECK(cap.raytracing_acceleration_tier == ERayTracingAccelerationTier::ShaderEmulated);
    }

    ScopedCvarInt109 cv_rt("r.RayTracing", 1);
    ScopedCvarInt109 cv_rq("r.RayTracing.Quality", -1);
    ScopedCvarFloat109 cv_tf("r.RayTracing.TargetFrameMs", 16.6f);

    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 640;
    cfg.height = 360;
    cfg.rhi_backend = RHIBackendPreference::Metal3;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp109(srv));
    int req_id = 200;

    // 2a. Fresh default world before any frame renders: API=true, dedicated=false (on M2), has_tlas=false, pass_enabled=false
    auto intr0 = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    CHECK(intr0 != nullptr);
    const TSharedPtr<FJsonObject>* rhi0 = nullptr;
    CHECK(intr0->TryGetObjectField(TEXT("rhi"), rhi0) && rhi0 && *rhi0);
    bool api_sup = false, ded_hw = true, legacy_hw = true, has_tlas = true;
    FString tier_str, api_str;
    CHECK((*rhi0)->TryGetBoolField(TEXT("raytracing_api_supported"), api_sup) && api_sup);
    CHECK((*rhi0)->TryGetBoolField(TEXT("dedicated_raytracing_hardware"), ded_hw));
    CHECK((*rhi0)->TryGetBoolField(TEXT("hardware_raytracing"), legacy_hw));
    CHECK_EQ(ded_hw, legacy_hw);
    CHECK((*rhi0)->TryGetStringField(TEXT("raytracing_acceleration_tier"), tier_str));
    CHECK((*rhi0)->TryGetStringField(TEXT("raytracing_api"), api_str));
    CHECK_EQ(api_str.Std(), std::string("metal_raytracing"));
    CHECK((*rhi0)->TryGetBoolField(TEXT("has_rt_tlas"), has_tlas) && !has_tlas);
    if (is_m1_or_m2) {
        CHECK(!ded_hw);
        CHECK_EQ(tier_str.Std(), std::string("shader_emulated"));
    }

    const TSharedPtr<FJsonObject>* rt0 = nullptr;
    CHECK((*rhi0)->TryGetObjectField(TEXT("ray_tracing"), rt0) && rt0 && *rt0);
    bool pass_on = true;
    CHECK((*rt0)->TryGetBoolField(TEXT("pass_enabled"), pass_on) && !pass_on);

    // Verify ooo://rhi/info matches introspect_runtime
    auto rhi_info = ReadMcpResource109(srv, ++req_id, "ooo://rhi/info");
    CHECK(rhi_info != nullptr);
    bool info_api = false, info_ded = true;
    CHECK(rhi_info->TryGetBoolField(TEXT("raytracing_api_supported"), info_api) && info_api);
    CHECK(rhi_info->TryGetBoolField(TEXT("dedicated_raytracing_hardware"), info_ded) && info_ded == ded_hw);

    // 2b. Render frame with default auto RT -> TLAS builds & pass executes at auto tier
    CHECK(CallMcp109(srv, ++req_id, "render_hardware_benchmark", R"({"frames":2,"warmup_frames":1})") != nullptr);
    auto intr1 = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    const TSharedPtr<FJsonObject>* rhi1 = nullptr;
    const TSharedPtr<FJsonObject>* rt1 = nullptr;
    CHECK(intr1 && intr1->TryGetObjectField(TEXT("rhi"), rhi1) && rhi1 && *rhi1);
    CHECK((*rhi1)->TryGetObjectField(TEXT("ray_tracing"), rt1) && rt1 && *rt1);
    CHECK((*rhi1)->TryGetBoolField(TEXT("has_rt_tlas"), has_tlas) && has_tlas);
    CHECK((*rt1)->TryGetBoolField(TEXT("pass_enabled"), pass_on) && pass_on);
    FString qtier1, qreason1;
    double iw1 = 0, ih1 = 0, rays1 = 0;
    CHECK((*rt1)->TryGetStringField(TEXT("quality_tier"), qtier1));
    CHECK((*rt1)->TryGetStringField(TEXT("quality_reason"), qreason1) && !qreason1.IsEmpty());
    CHECK((*rt1)->TryGetNumberField(TEXT("internal_width"), iw1));
    CHECK((*rt1)->TryGetNumberField(TEXT("internal_height"), ih1));
    CHECK((*rt1)->TryGetNumberField(TEXT("max_rays_per_pixel"), rays1));
    CHECK(rays1 >= 2.0);
    if (is_m1_or_m2) {
        CHECK_EQ(qtier1.Std(), std::string("medium"));
        CHECK_EQ(static_cast<int>(iw1), 320);
        CHECK_EQ(static_cast<int>(ih1), 180);
    }

    // 2c. User override r.RayTracing.Quality = 1 (Low -> quarter-res 160x90)
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->Set(1);
    CHECK(CallMcp109(srv, ++req_id, "render_hardware_benchmark", R"({"frames":1,"warmup_frames":0})") != nullptr);
    auto intr_low = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    const TSharedPtr<FJsonObject>* rhi_low = nullptr;
    const TSharedPtr<FJsonObject>* rt_low = nullptr;
    CHECK(intr_low && intr_low->TryGetObjectField(TEXT("rhi"), rhi_low) && rhi_low && *rhi_low);
    CHECK((*rhi_low)->TryGetObjectField(TEXT("ray_tracing"), rt_low) && rt_low && *rt_low);
    FString qtier_low;
    double iw_low = 0, ih_low = 0;
    CHECK((*rt_low)->TryGetBoolField(TEXT("pass_enabled"), pass_on) && pass_on);
    CHECK((*rt_low)->TryGetStringField(TEXT("quality_tier"), qtier_low) && qtier_low.Std() == "low");
    CHECK((*rt_low)->TryGetNumberField(TEXT("internal_width"), iw_low) && static_cast<int>(iw_low) == 160);
    CHECK((*rt_low)->TryGetNumberField(TEXT("internal_height"), ih_low) && static_cast<int>(ih_low) == 90);

    // 2d. User override r.RayTracing.Quality = 3 (High -> half-res 320x180, ReSTIR on, 9 max rays/internal sample)
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->Set(3);
    CHECK(CallMcp109(srv, ++req_id, "render_hardware_benchmark", R"({"frames":1,"warmup_frames":0})") != nullptr);
    auto intr_hi = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    const TSharedPtr<FJsonObject>* rhi_hi = nullptr;
    const TSharedPtr<FJsonObject>* rt_hi = nullptr;
    CHECK(intr_hi && intr_hi->TryGetObjectField(TEXT("rhi"), rhi_hi) && rhi_hi && *rhi_hi);
    CHECK((*rhi_hi)->TryGetObjectField(TEXT("ray_tracing"), rt_hi) && rt_hi && *rt_hi);
    FString qtier_hi;
    bool restir_hi = false;
    double iw_hi = 0, ih_hi = 0, rays_hi = 0, rays_int_hi = 0, rays_disp_hi = 0;
    CHECK((*rt_hi)->TryGetBoolField(TEXT("pass_enabled"), pass_on) && pass_on);
    CHECK((*rt_hi)->TryGetStringField(TEXT("quality_tier"), qtier_hi) && qtier_hi.Std() == "high");
    CHECK((*rt_hi)->TryGetBoolField(TEXT("restir_enabled"), restir_hi) && restir_hi);
    CHECK((*rt_hi)->TryGetNumberField(TEXT("internal_width"), iw_hi) && static_cast<int>(iw_hi) == 320);
    CHECK((*rt_hi)->TryGetNumberField(TEXT("internal_height"), ih_hi) && static_cast<int>(ih_hi) == 180);
    CHECK((*rt_hi)->TryGetNumberField(TEXT("max_rays_per_internal_sample"), rays_int_hi) && static_cast<int>(rays_int_hi) == 9);
    CHECK((*rt_hi)->TryGetNumberField(TEXT("max_rays_per_pixel"), rays_hi) && static_cast<int>(rays_hi) == 9);
    CHECK((*rt_hi)->TryGetNumberField(TEXT("max_rays_per_display_pixel_avg"), rays_disp_hi) && std::abs(rays_disp_hi - 2.25) < 0.01);

    // 2e. Disable pass (r.RayTracing = 0) -> live TLAS stays tracked separately from capability & active pass!
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->Set(0);
    CHECK(CallMcp109(srv, ++req_id, "render_hardware_benchmark", R"({"frames":1,"warmup_frames":0})") != nullptr);
    auto intr_off = CallMcp109(srv, ++req_id, "introspect_runtime", "{}");
    const TSharedPtr<FJsonObject>* rhi_off = nullptr;
    const TSharedPtr<FJsonObject>* rt_off = nullptr;
    CHECK(intr_off && intr_off->TryGetObjectField(TEXT("rhi"), rhi_off) && rhi_off && *rhi_off);
    CHECK((*rhi_off)->TryGetObjectField(TEXT("ray_tracing"), rt_off) && rt_off && *rt_off);
    CHECK((*rhi_off)->TryGetBoolField(TEXT("raytracing_api_supported"), api_sup) && api_sup);
    CHECK((*rhi_off)->TryGetBoolField(TEXT("has_rt_tlas"), has_tlas) && has_tlas); // Live TLAS still present!
    CHECK((*rt_off)->TryGetBoolField(TEXT("pass_enabled"), pass_on) && !pass_on); // Pass OFF!
    FString qtier_off;
    double iw_off = 1, rays_off = 1;
    CHECK((*rt_off)->TryGetStringField(TEXT("quality_tier"), qtier_off) && qtier_off.Std() == "off");
    CHECK((*rt_off)->TryGetNumberField(TEXT("internal_width"), iw_off) && static_cast<int>(iw_off) == 0);
    CHECK((*rt_off)->TryGetNumberField(TEXT("max_rays_per_pixel"), rays_off) && static_cast<int>(rays_off) == 0);

    // Verify profiler_pass_breakdown agrees with introspect_runtime
    auto prof = CallMcp109(srv, ++req_id, "profiler_pass_breakdown", R"({"render_fresh_frame":false})");
    const TSharedPtr<FJsonObject>* prt = nullptr;
    CHECK(prof && prof->TryGetObjectField(TEXT("ray_tracing"), prt) && prt && *prt);
    bool p_api = false, p_ded = true, p_tlas = false, p_pass = true;
    CHECK((*prt)->TryGetBoolField(TEXT("api_supported"), p_api) && p_api);
    CHECK((*prt)->TryGetBoolField(TEXT("dedicated_hardware"), p_ded) && p_ded == ded_hw);
    CHECK((*prt)->TryGetBoolField(TEXT("has_tlas"), p_tlas) && p_tlas);
    CHECK((*prt)->TryGetBoolField(TEXT("pass_enabled"), p_pass) && !p_pass);

    std::printf("  [Issue111 Metal3 Live] device=%s api=%d dedicated=%d tier=%s auto_q=%s(%dx%d)\n",
                cap.device_name.c_str(), api_sup ? 1 : 0, ded_hw ? 1 : 0,
                tier_str.Std().c_str(), qtier1.Std().c_str(),
                static_cast<int>(iw1), static_cast<int>(ih1));

    srv.Shutdown();
#endif
}
