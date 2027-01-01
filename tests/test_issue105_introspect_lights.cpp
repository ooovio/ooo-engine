#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Serialization/JsonSerializer.h"

#include <string>
#include <vector>

using namespace ooo;

namespace {

bool InitMcpSession(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue105_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcpToolObj(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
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

struct LightCountsSnap {
    int actors = -1;
    int scene_components = -1;
    int dir = -1, point = -1, spot = -1, rect = -1, sky = -1, total = -1;
    int act_dir = -1, act_point = -1, act_spot = -1, act_rect = -1, act_sky = -1, act_total = -1;
};

bool IntrospectSnap(McpServer& srv, int& req_id, LightCountsSnap& out) {
    auto obj = CallMcpToolObj(srv, ++req_id, "introspect_runtime", "{}");
    if (!obj) return false;
    bool ok = false;
    if (!obj->TryGetBoolField(TEXT("ok"), ok) || !ok) return false;

    double v = 0.0;
    if (!obj->TryGetNumberField(TEXT("actors"), v)) return false;
    out.actors = static_cast<int>(v);
    if (!obj->TryGetNumberField(TEXT("scene_components"), v)) return false;
    out.scene_components = static_cast<int>(v);

    const TSharedPtr<FJsonObject>* lights_obj = nullptr;
    if (!obj->TryGetObjectField(TEXT("lights"), lights_obj) || !lights_obj || !(*lights_obj)) return false;
    if (!(*lights_obj)->TryGetNumberField(TEXT("directional"), v)) return false; out.dir = static_cast<int>(v);
    if (!(*lights_obj)->TryGetNumberField(TEXT("point"), v)) return false;       out.point = static_cast<int>(v);
    if (!(*lights_obj)->TryGetNumberField(TEXT("spot"), v)) return false;        out.spot = static_cast<int>(v);
    if (!(*lights_obj)->TryGetNumberField(TEXT("rect"), v)) return false;        out.rect = static_cast<int>(v);
    if (!(*lights_obj)->TryGetNumberField(TEXT("sky"), v)) return false;         out.sky = static_cast<int>(v);
    if (!(*lights_obj)->TryGetNumberField(TEXT("total"), v)) return false;       out.total = static_cast<int>(v);

    const TSharedPtr<FJsonObject>* active_obj = nullptr;
    if (!obj->TryGetObjectField(TEXT("active_render_lights"), active_obj) || !active_obj || !(*active_obj)) return false;
    if (!(*active_obj)->TryGetNumberField(TEXT("directional"), v)) return false; out.act_dir = static_cast<int>(v);
    if (!(*active_obj)->TryGetNumberField(TEXT("point"), v)) return false;       out.act_point = static_cast<int>(v);
    if (!(*active_obj)->TryGetNumberField(TEXT("spot"), v)) return false;        out.act_spot = static_cast<int>(v);
    if (!(*active_obj)->TryGetNumberField(TEXT("rect"), v)) return false;        out.act_rect = static_cast<int>(v);
    if (!(*active_obj)->TryGetNumberField(TEXT("sky"), v)) return false;         out.act_sky = static_cast<int>(v);
    if (!(*active_obj)->TryGetNumberField(TEXT("total"), v)) return false;       out.act_total = static_cast<int>(v);

    return true;
}

std::string ExtractActorId(const TSharedPtr<FJsonObject>& obj) {
    if (!obj) return {};
    FString id_str;
    if (!obj->TryGetStringField(TEXT("actor_id"), id_str)) return {};
    return id_str.Std();
}

} // namespace

// ============================================================================
// Issue #105: introspect_runtime classifies spot/point/rect/directional/sky
// lights accurately (most specific first, each counted once) and reports
// visibility/render-limit-filtered active_render_lights separately from world inventory.
// ============================================================================
OOO_TEST(Issue105_IntrospectRuntimeLightCountsAndActiveRenderLimits) {
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 64;
    cfg.height = 64;

    McpServer srv;
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcpSession(srv));

    int req_id = 10;
    LightCountsSnap snap{};

    // 1. Initial fresh default world: 4 actors, 4 scene components, 1 directional + 1 sky on default sun actor
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 4);
    CHECK_EQ(snap.scene_components, 4);
    CHECK_EQ(snap.dir, 1);
    CHECK_EQ(snap.point, 0);
    CHECK_EQ(snap.spot, 0);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 2);
    CHECK_EQ(snap.act_dir, 1);
    CHECK_EQ(snap.act_point, 0);
    CHECK_EQ(snap.act_spot, 0);
    CHECK_EQ(snap.act_rect, 0);
    CHECK_EQ(snap.act_sky, 1);
    CHECK_EQ(snap.act_total, 2);

    // 2. Exact Issue #105 creation sequence: point -> spot -> rect -> directional
    auto pt_res = CallMcpToolObj(srv, ++req_id, "actor_spawn", R"({"kind":"point_light"})");
    const std::string pt_id = ExtractActorId(pt_res);
    CHECK(!pt_id.empty());
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 5);
    CHECK_EQ(snap.scene_components, 5);
    CHECK_EQ(snap.dir, 1);
    CHECK_EQ(snap.point, 1);
    CHECK_EQ(snap.spot, 0);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 3);
    CHECK_EQ(snap.act_point, 1);
    CHECK_EQ(snap.act_total, 3);

    auto sp_res = CallMcpToolObj(srv, ++req_id, "actor_spawn", R"({"kind":"spot_light"})");
    const std::string sp_id = ExtractActorId(sp_res);
    CHECK(!sp_id.empty());
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 6);
    CHECK_EQ(snap.scene_components, 6);
    CHECK_EQ(snap.dir, 1);
    CHECK_EQ(snap.point, 1); // Spot light must NOT increment point count
    CHECK_EQ(snap.spot, 1);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 4);
    CHECK_EQ(snap.act_point, 1);
    CHECK_EQ(snap.act_spot, 1);
    CHECK_EQ(snap.act_total, 4);

    auto rc_res = CallMcpToolObj(srv, ++req_id, "light_spawn_rect", "{}");
    const std::string rc_id = ExtractActorId(rc_res);
    CHECK(!rc_id.empty());
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 7);
    CHECK_EQ(snap.scene_components, 7);
    CHECK_EQ(snap.dir, 1);
    CHECK_EQ(snap.point, 1);
    CHECK_EQ(snap.spot, 1);
    CHECK_EQ(snap.rect, 1);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 5);
    CHECK_EQ(snap.act_rect, 1);
    CHECK_EQ(snap.act_total, 5);

    auto dl_res = CallMcpToolObj(srv, ++req_id, "actor_spawn", R"({"kind":"directional_light"})");
    const std::string dl_id = ExtractActorId(dl_res);
    CHECK(!dl_id.empty());
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 8);
    CHECK_EQ(snap.scene_components, 8);
    CHECK_EQ(snap.dir, 2);       // World inventory reflects both directional lights
    CHECK_EQ(snap.point, 1);
    CHECK_EQ(snap.spot, 1);
    CHECK_EQ(snap.rect, 1);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 6);
    CHECK_EQ(snap.act_dir, 1);   // Renderer supports 1 active directional sun light
    CHECK_EQ(snap.act_point, 1);
    CHECK_EQ(snap.act_spot, 1);
    CHECK_EQ(snap.act_rect, 1);
    CHECK_EQ(snap.act_sky, 1);
    CHECK_EQ(snap.act_total, 5);

    // 3. Exact Issue #105 removal sequence by UUIDv7 actor_id + world_tick after each removal
    auto destroyAndTick = [&](const std::string& aid) {
        auto dr = CallMcpToolObj(srv, ++req_id, "actor_destroy", "{\"actor_id\":\"" + aid + "\"}");
        CHECK(dr != nullptr);
        bool ok = false;
        CHECK(dr->TryGetBoolField(TEXT("ok"), ok) && ok);
        auto tr = CallMcpToolObj(srv, ++req_id, "world_tick", R"({"dt":0.016})");
        CHECK(tr != nullptr);
    };

    // Destroy rect light -> rect drops to 0, other lights unchanged
    destroyAndTick(rc_id);
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 7);
    CHECK_EQ(snap.scene_components, 7);
    CHECK_EQ(snap.dir, 2);
    CHECK_EQ(snap.point, 1);
    CHECK_EQ(snap.spot, 1);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 5);
    CHECK_EQ(snap.act_rect, 0);
    CHECK_EQ(snap.act_total, 4);

    // Destroy spot light -> spot drops to 0, point remains 1
    destroyAndTick(sp_id);
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 6);
    CHECK_EQ(snap.scene_components, 6);
    CHECK_EQ(snap.dir, 2);
    CHECK_EQ(snap.point, 1);
    CHECK_EQ(snap.spot, 0);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 4);
    CHECK_EQ(snap.act_spot, 0);
    CHECK_EQ(snap.act_point, 1);
    CHECK_EQ(snap.act_total, 3);

    // Destroy point light -> point drops to 0
    destroyAndTick(pt_id);
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 5);
    CHECK_EQ(snap.scene_components, 5);
    CHECK_EQ(snap.dir, 2);
    CHECK_EQ(snap.point, 0);
    CHECK_EQ(snap.spot, 0);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 3);
    CHECK_EQ(snap.act_point, 0);
    CHECK_EQ(snap.act_total, 2);

    // Destroy second directional light -> returns to initial state
    destroyAndTick(dl_id);
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.actors, 4);
    CHECK_EQ(snap.scene_components, 4);
    CHECK_EQ(snap.dir, 1);
    CHECK_EQ(snap.point, 0);
    CHECK_EQ(snap.spot, 0);
    CHECK_EQ(snap.rect, 0);
    CHECK_EQ(snap.sky, 1);
    CHECK_EQ(snap.total, 2);
    CHECK_EQ(snap.act_dir, 1);
    CHECK_EQ(snap.act_sky, 1);
    CHECK_EQ(snap.act_total, 2);

    // 4. Verify render-limit caps (5 rect lights -> active_render_lights.rect == 4) and visibility filtering
    std::vector<std::string> rect_ids;
    for (int i = 0; i < 5; ++i) {
        auto r = CallMcpToolObj(srv, ++req_id, "light_spawn_rect", "{}");
        const std::string rid = ExtractActorId(r);
        CHECK(!rid.empty());
        rect_ids.push_back(rid);
    }
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.rect, 5);
    CHECK_EQ(snap.act_rect, static_cast<int>(Renderer::kMaxRenderRectLights));

    // Add a hidden point light, a hidden spot light, and an extra sky light directly in world
    UWorld* w = srv.World();
    CHECK(w != nullptr);

    AActor* hidden_pt_actor = w->SpawnActor<AActor>();
    auto* hidden_pt = NewObject<UPointLightComponent>(hidden_pt_actor, TEXT("HiddenPoint"));
    hidden_pt->SetVisibility(false);
    hidden_pt->RegisterComponent();
    hidden_pt_actor->RootComponent = hidden_pt;

    AActor* hidden_sp_actor = w->SpawnActor<AActor>();
    auto* hidden_sp = NewObject<USpotLightComponent>(hidden_sp_actor, TEXT("HiddenSpot"));
    hidden_sp->SetVisibility(false);
    hidden_sp->RegisterComponent();
    hidden_sp_actor->RootComponent = hidden_sp;

    AActor* extra_sky_actor = w->SpawnActor<AActor>();
    auto* extra_sky = NewObject<USkyLightComponent>(extra_sky_actor, TEXT("ExtraSky"));
    extra_sky->RegisterComponent();
    extra_sky_actor->RootComponent = extra_sky;

    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.point, 1);
    CHECK_EQ(snap.spot, 1);
    CHECK_EQ(snap.sky, 2);
    CHECK_EQ(snap.rect, 5);
    CHECK_EQ(snap.act_point, 0); // Hidden point light excluded from active render
    CHECK_EQ(snap.act_spot, 0);  // Hidden spot light excluded from active render
    CHECK_EQ(snap.act_sky, 1);   // Active sky lights capped at 1
    CHECK_EQ(snap.act_rect, 4);  // Active rect lights capped at 4

    // 5. Destroy the default sun actor (which owns BOTH UDirectionalLightComponent and USkyLightComponent)
    //    and confirm both directional and sky world counts decrement by 1.
    Uuid7 default_sun_actor_id;
    for (AActor* a : w->Actors) {
        if (!a) continue;
        if (a->FindComponentByClass<UDirectionalLightComponent>() && a->FindComponentByClass<USkyLightComponent>()) {
            default_sun_actor_id = a->ObjectId;
            break;
        }
    }
    CHECK(default_sun_actor_id.IsValid());
    destroyAndTick(default_sun_actor_id.ToString());
    CHECK(IntrospectSnap(srv, req_id, snap));
    CHECK_EQ(snap.dir, 0);
    CHECK_EQ(snap.sky, 1); // Only extra_sky remains
    CHECK_EQ(snap.act_dir, 0);
    CHECK_EQ(snap.act_sky, 1);

    srv.Shutdown();
}
