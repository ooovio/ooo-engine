#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

bool InitMcp108(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue108_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp108(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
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

struct LightSnap108 {
    int dir = -1, point = -1, spot = -1, rect = -1, sky = -1, total = -1;
    int act_dir = -1, act_point = -1, act_spot = -1, act_rect = -1, act_sky = -1, act_total = -1;
};

bool IntrospectLights108(McpServer& srv, int& req_id, LightSnap108& out) {
    auto obj = CallMcp108(srv, ++req_id, "introspect_runtime", "{}");
    if (!obj) return false;
    bool ok = false;
    if (!obj->TryGetBoolField(TEXT("ok"), ok) || !ok) return false;
    double v = 0.0;
    const TSharedPtr<FJsonObject>* lo = nullptr;
    const TSharedPtr<FJsonObject>* ao = nullptr;
    if (!obj->TryGetObjectField(TEXT("lights"), lo) || !lo || !(*lo)) return false;
    if (!obj->TryGetObjectField(TEXT("active_render_lights"), ao) || !ao || !(*ao)) return false;
    if (!(*lo)->TryGetNumberField(TEXT("directional"), v)) return false; out.dir = static_cast<int>(v);
    if (!(*lo)->TryGetNumberField(TEXT("point"), v)) return false;       out.point = static_cast<int>(v);
    if (!(*lo)->TryGetNumberField(TEXT("spot"), v)) return false;        out.spot = static_cast<int>(v);
    if (!(*lo)->TryGetNumberField(TEXT("rect"), v)) return false;        out.rect = static_cast<int>(v);
    if (!(*lo)->TryGetNumberField(TEXT("sky"), v)) return false;         out.sky = static_cast<int>(v);
    if (!(*lo)->TryGetNumberField(TEXT("total"), v)) return false;       out.total = static_cast<int>(v);
    if (!(*ao)->TryGetNumberField(TEXT("directional"), v)) return false; out.act_dir = static_cast<int>(v);
    if (!(*ao)->TryGetNumberField(TEXT("point"), v)) return false;       out.act_point = static_cast<int>(v);
    if (!(*ao)->TryGetNumberField(TEXT("spot"), v)) return false;        out.act_spot = static_cast<int>(v);
    if (!(*ao)->TryGetNumberField(TEXT("rect"), v)) return false;        out.act_rect = static_cast<int>(v);
    if (!(*ao)->TryGetNumberField(TEXT("sky"), v)) return false;         out.act_sky = static_cast<int>(v);
    if (!(*ao)->TryGetNumberField(TEXT("total"), v)) return false;       out.act_total = static_cast<int>(v);
    return true;
}

std::string ActorIdOf108(const TSharedPtr<FJsonObject>& obj) {
    if (!obj) return {};
    FString s;
    return obj->TryGetStringField(TEXT("actor_id"), s) ? s.Std() : std::string{};
}

struct ScopedCvarInt108 {
    std::string name;
    int saved = 0;
    bool had = false;
    ScopedCvarInt108(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) {
            saved = cv->GetInt();
            had = true;
            cv->Set(val);
        }
    }
    ~ScopedCvarInt108() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(saved);
            }
        }
    }
};

} // namespace

// ============================================================================
// Issue #108: Hiding a light actor via MCP/SetActorHiddenInGame must exclude its
// light components from direct, clustered, and shadow rendering as well as
// active_render_lights, while retaining them in world inventory and preserving
// separately hidden component visibility when the owning actor returns.
// ============================================================================
OOO_TEST(Issue108_HiddenLightActorExcludesRenderAndPreservesInventory) {
    // 1. Cross-OS contract: owner & component visibility predicate across all light types + caps
    {
        McpServerConfig cfg;
        cfg.headless = true;
        cfg.width = 64;
        cfg.height = 64;

        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp108(srv));
        int req_id = 10;

        auto pt_id = ActorIdOf108(CallMcp108(srv, ++req_id, "actor_spawn", R"({"kind":"point_light"})"));
        auto sp_id = ActorIdOf108(CallMcp108(srv, ++req_id, "actor_spawn", R"({"kind":"spot_light"})"));
        auto rc_id = ActorIdOf108(CallMcp108(srv, ++req_id, "light_spawn_rect", "{}"));
        CHECK(!pt_id.empty() && !sp_id.empty() && !rc_id.empty());

        LightSnap108 snap{};
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.point, 1); CHECK_EQ(snap.act_point, 1);
        CHECK_EQ(snap.spot, 1);  CHECK_EQ(snap.act_spot, 1);
        CHECK_EQ(snap.rect, 1);  CHECK_EQ(snap.act_rect, 1);

        // Hide point light actor -> world inventory retains it, active render count drops to 0
        auto hide_pt = CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + pt_id + "\",\"hidden\":true}");
        CHECK(hide_pt != nullptr);
        auto get_pt = CallMcp108(srv, ++req_id, "actor_get", "{\"actor_id\":\"" + pt_id + "\"}");
        bool is_hidden = false;
        CHECK(get_pt != nullptr && get_pt->TryGetBoolField(TEXT("hidden"), is_hidden) && is_hidden);

        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.point, 1);
        CHECK_EQ(snap.act_point, 0);

        // Show point light actor -> active render count returns to 1
        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + pt_id + "\",\"hidden\":false}") != nullptr);
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.point, 1);
        CHECK_EQ(snap.act_point, 1);

        // Hide & show spot and rect actors
        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + sp_id + "\",\"hidden\":true}") != nullptr);
        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + rc_id + "\",\"hidden\":true}") != nullptr);
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.spot, 1); CHECK_EQ(snap.act_spot, 0);
        CHECK_EQ(snap.rect, 1); CHECK_EQ(snap.act_rect, 0);

        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + sp_id + "\",\"hidden\":false}") != nullptr);
        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + rc_id + "\",\"hidden\":false}") != nullptr);
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.act_spot, 1);
        CHECK_EQ(snap.act_rect, 1);

        // Multi-component actor: one visible component + one separately hidden component.
        // Hiding the owner hides both; showing the owner restores ONLY the visible component!
        UWorld* w = srv.World();
        CHECK(w != nullptr);
        AActor* multi_actor = w->SpawnActor<AActor>();
        auto* comp_vis = NewObject<UPointLightComponent>(multi_actor, TEXT("CompVis"));
        comp_vis->RegisterComponent();
        multi_actor->RootComponent = comp_vis;
        auto* comp_hid = NewObject<UPointLightComponent>(multi_actor, TEXT("CompHidden"));
        comp_hid->SetVisibility(false);
        comp_hid->RegisterComponent();

        CHECK(Renderer::IsSceneComponentEffectivelyVisible(comp_vis));
        CHECK(!Renderer::IsSceneComponentEffectivelyVisible(comp_hid));
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.point, 3);
        CHECK_EQ(snap.act_point, 2);

        const std::string multi_id = multi_actor->ObjectId.ToString();
        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + multi_id + "\",\"hidden\":true}") != nullptr);
        CHECK(!Renderer::IsSceneComponentEffectivelyVisible(comp_vis));
        CHECK(!Renderer::IsSceneComponentEffectivelyVisible(comp_hid));
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.point, 3);
        CHECK_EQ(snap.act_point, 1);

        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + multi_id + "\",\"hidden\":false}") != nullptr);
        CHECK(Renderer::IsSceneComponentEffectivelyVisible(comp_vis));
        CHECK(!Renderer::IsSceneComponentEffectivelyVisible(comp_hid)); // Separately hidden stays hidden!
        CHECK(!comp_hid->IsVisible());
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.point, 3);
        CHECK_EQ(snap.act_point, 2);

        // Hidden light actors must NOT consume active cap slots (5 rect lights, 1 hidden -> 4 active!)
        for (int i = 0; i < 4; ++i) {
            CHECK(!ActorIdOf108(CallMcp108(srv, ++req_id, "light_spawn_rect", "{}")).empty());
        }
        CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
            "{\"actor_id\":\"" + rc_id + "\",\"hidden\":true}") != nullptr);
        CHECK(IntrospectLights108(srv, req_id, snap));
        CHECK_EQ(snap.rect, 5);
        CHECK_EQ(snap.act_rect, static_cast<int>(Renderer::kMaxRenderRectLights));

        srv.Shutdown();
    }

#if defined(__APPLE__)
    // 2. Exact bare-metal Metal 3 visual repro from Issue #108 at 1920x1080
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    ScopedCvarInt108 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt108 cv_taa("r.VioTAA", 0);
    ScopedCvarInt108 cv_rt("r.RayTracing", 0);
    ScopedCvarInt108 cv_bl("r.Bloom", 0);
    ScopedCvarInt108 cv_gi("r.VioGI", 0);
    ScopedCvarInt108 cv_sh("r.Shadow.Enable", 0);
    ScopedCvarInt108 cv_cl("r.ClusteredLights", 1);

    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 1920;
    cfg.height = 1080;
    cfg.rhi_backend = RHIBackendPreference::Metal3;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp108(srv));
    int req_id = 100;

    CHECK(CallMcp108(srv, ++req_id, "camera_set_view",
        R"({"location":[-280,0,285],"look_at":[0,0,285],"fov":40,"exposure":0,"bloom":0,"vignette":0})") != nullptr);

    const std::string sphere_id = ActorIdOf108(CallMcp108(srv, ++req_id, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","location":[0,0,285],"size_cm":94,"roughness":0.76,"color":[0.65,0.65,0.65,1]})"));
    CHECK(!sphere_id.empty());

    struct MeanRgb { double r = 0.0, g = 0.0, b = 0.0; };
    auto measureCenter300 = [&]() -> MeanRgb {
        CHECK(CallMcp108(srv, ++req_id, "world_tick", R"({"dt":0.016})") != nullptr);
        CHECK(CallMcp108(srv, ++req_id, "render_hardware_benchmark",
            R"({"frames":3,"warmup_frames":2})") != nullptr);
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(srv.GetRenderer() && srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
        CHECK_EQ(w, 1920);
        CHECK_EQ(h, 1080);
        const int x0 = (w - 300) / 2;
        const int y0 = (h - 300) / 2;
        double sr = 0.0, sg = 0.0, sb = 0.0;
        for (int y = y0; y < y0 + 300; ++y) {
            for (int x = x0; x < x0 + 300; ++x) {
                const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                sr += rgba[i + 0];
                sg += rgba[i + 1];
                sb += rgba[i + 2];
            }
        }
        const double inv = 1.0 / (300.0 * 300.0);
        return {sr * inv, sg * inv, sb * inv};
    };

    // State 1: Gray sphere, no local light
    const MeanRgb ref_unlit = measureCenter300();

    // State 2: Spawn red point light -> visible lit red shift
    const std::string light_id = ActorIdOf108(CallMcp108(srv, ++req_id, "actor_spawn",
        R"({"kind":"point_light","location":[-100,0,285],"radius":510,"intensity":2800,"color":[1,0.01,0.01,1]})"));
    CHECK(!light_id.empty());
    const MeanRgb lit_vis = measureCenter300();
    CHECK(lit_vis.r > ref_unlit.r + 20.0);

    // State 3: Hide point light actor via MCP -> must restore unlit control identically
    CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
        "{\"actor_id\":\"" + light_id + "\",\"hidden\":true}") != nullptr);
    auto lg = CallMcp108(srv, ++req_id, "actor_get", "{\"actor_id\":\"" + light_id + "\"}");
    bool lg_hidden = false;
    CHECK(lg != nullptr && lg->TryGetBoolField(TEXT("hidden"), lg_hidden) && lg_hidden);
    LightSnap108 ls{};
    CHECK(IntrospectLights108(srv, req_id, ls));
    CHECK_EQ(ls.point, 1);
    CHECK_EQ(ls.act_point, 0);

    const MeanRgb light_hidden = measureCenter300();
    CHECK(std::fabs(light_hidden.r - ref_unlit.r) <= 0.5);
    CHECK(std::fabs(light_hidden.g - ref_unlit.g) <= 0.5);
    CHECK(std::fabs(light_hidden.b - ref_unlit.b) <= 0.5);

    // Also verify forced clustered-light mode (r.ClusteredLights = 2) still excludes hidden light actor!
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(2);
    const MeanRgb light_hidden_clustered = measureCenter300();
    CHECK(std::fabs(light_hidden_clustered.r - ref_unlit.r) <= 0.5);
    CHECK(std::fabs(light_hidden_clustered.g - ref_unlit.g) <= 0.5);
    CHECK(std::fabs(light_hidden_clustered.b - ref_unlit.b) <= 0.5);
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))->Set(1);

    // State 4: Show point light actor -> must restore lit state identically
    CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
        "{\"actor_id\":\"" + light_id + "\",\"hidden\":false}") != nullptr);
    CHECK(IntrospectLights108(srv, req_id, ls));
    CHECK_EQ(ls.point, 1);
    CHECK_EQ(ls.act_point, 1);
    const MeanRgb light_shown = measureCenter300();
    CHECK(std::fabs(light_shown.r - lit_vis.r) <= 0.5);
    CHECK(std::fabs(light_shown.g - lit_vis.g) <= 0.5);
    CHECK(std::fabs(light_shown.b - lit_vis.b) <= 0.5);

    // State 5: Control — hide mesh actor -> background visible
    CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
        "{\"actor_id\":\"" + sphere_id + "\",\"hidden\":true}") != nullptr);
    const MeanRgb mesh_hidden = measureCenter300();
    CHECK(mesh_hidden.r < lit_vis.r - 20.0);

    // State 6: Control — show mesh actor, destroy point light -> unlit reference restored
    CHECK(CallMcp108(srv, ++req_id, "actor_set_property",
        "{\"actor_id\":\"" + sphere_id + "\",\"hidden\":false}") != nullptr);
    CHECK(CallMcp108(srv, ++req_id, "actor_destroy",
        "{\"actor_id\":\"" + light_id + "\"}") != nullptr);
    const MeanRgb destroyed_unlit = measureCenter300();
    CHECK(std::fabs(destroyed_unlit.r - ref_unlit.r) <= 0.5);
    CHECK(std::fabs(destroyed_unlit.g - ref_unlit.g) <= 0.5);
    CHECK(std::fabs(destroyed_unlit.b - ref_unlit.b) <= 0.5);

    std::printf("  [Issue108 Metal3 300x300 RGB] unlit=(%.2f,%.2f,%.2f) lit=(%.2f,%.2f,%.2f) hidden=(%.2f,%.2f,%.2f) shown=(%.2f,%.2f,%.2f) destroyed=(%.2f,%.2f,%.2f)\n",
                ref_unlit.r, ref_unlit.g, ref_unlit.b,
                lit_vis.r, lit_vis.g, lit_vis.b,
                light_hidden.r, light_hidden.g, light_hidden.b,
                light_shown.r, light_shown.g, light_shown.b,
                destroyed_unlit.r, destroyed_unlit.g, destroyed_unlit.b);

    srv.Shutdown();
#endif
}
