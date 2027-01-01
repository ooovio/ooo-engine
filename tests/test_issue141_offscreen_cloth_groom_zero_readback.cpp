#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_sim_ext.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdint>
#include <string>

using namespace ooo;

namespace {

struct ScopedCvarInt141 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt141(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    void Set(int val) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt141() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

bool InitMcp141(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue141","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp141(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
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

uint64_t GetDownloadedBytes141(McpServer& srv, int id) {
    auto soa = CallMcp141(srv, id, "render_inspect_gpu_scene_soa", R"({"sync_first":false})");
    CHECK(soa.IsValid());
    double bytes = -1.0;
    CHECK(soa && soa->TryGetNumberField(TEXT("gpu_sim_bytes_downloaded"), bytes) && bytes >= 0.0);
    return static_cast<uint64_t>(std::llround(bytes));
}

} // namespace

OOO_TEST(Issue141_OffscreenClothAndGroomZeroReadbackAndFullVisibilityPaths_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt141 cv_gpu("r.Physics.GpuClothHair", 1);
    ScopedCvarInt141 cv_sh("r.Shadow.Enable", 0);
    ScopedCvarInt141 cv_rt("r.RayTracing", 0);
    ScopedCvarInt141 cv_taa("r.VioTAA", 0);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 256;
    cfg.height = 144;
#if defined(__APPLE__)
    cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp141(srv));

    // Spawn 1 pinned cloth (18x14 = 252 particles) + 1 simulated groom (256 strands x 8 pts = 2048 pts) at +Y = 400
    AActor* cloth_a = srv.World()->SpawnActor<AActor>(FVector(-120.0, 400.0, 140.0), FRotator::ZeroRotator);
    auto* cloth = NewObject<UVioClothComponent>(cloth_a, TEXT("Cloth141"));
    cloth_a->SetRootComponent(cloth);
    cloth_a->SetActorLocation(FVector(-120.0, 400.0, 140.0));
    cloth->InitClothGrid(18, 14, 10.0, /*bPinTopRow=*/true);
    cloth->SetWind(FVector(90.0, 25.0, 0.0));
    cloth->bCastShadow = true;
    cloth->RegisterComponent();

    auto* groom_asset = NewObject<UVioGroomAsset>(srv.World(), TEXT("GroomAsset141"));
    groom_asset->GenerateProceduralGroom(256, 8, 55.0f, 18.0f);
    AActor* groom_a = srv.World()->SpawnActor<AActor>(FVector(120.0, 400.0, 140.0), FRotator::ZeroRotator);
    auto* groom = NewObject<UVioGroomComponent>(groom_a, TEXT("Groom141"));
    groom_a->SetRootComponent(groom);
    groom_a->SetActorLocation(FVector(120.0, 400.0, 140.0));
    groom->bSimulateInWorldTick = true;
    groom->bCastShadow = true;
    groom->SetGroomAsset(groom_asset);
    groom->RegisterComponent();

    // 1. Advance 4 world ticks without rendering and without any CPU pose queries
    for (int t = 0; t < 4; ++t) {
        srv.World()->Tick(1.0f / 60.0f);
    }
    CHECK(cloth->bGpuStatePendingSync);
    CHECK(groom->bGpuStatePendingSync);
    const uint64_t bytes_after_ticks = GetDownloadedBytes141(srv, 10);

    // 2. Hidden render (camera at origin looking 180 deg away toward -Y, shadows=0, RT=0): MUST add ZERO bytes!
    CHECK(CallMcp141(srv, 11, "camera_set_view",
                     R"({"location":[0,0,150],"look_at":[0,-1000,150],"fov":55})").IsValid());
    CHECK(CallMcp141(srv, 12, "render_hardware_benchmark",
                     R"({"frames":3,"warmup_frames":0})").IsValid());
    const uint64_t bytes_after_hidden = GetDownloadedBytes141(srv, 13);
    CHECK_EQ(bytes_after_hidden, bytes_after_ticks);
    CHECK(cloth->bGpuStatePendingSync);
    CHECK(groom->bGpuStatePendingSync);

    // 3. Shadow-only caster (camera still pointing 180 deg away, shadows ENABLED!): MUST sync once for shadow map!
    cv_sh.Set(1);
    CHECK(CallMcp141(srv, 14, "render_hardware_benchmark",
                     R"({"frames":1,"warmup_frames":0})").IsValid());
    const uint64_t bytes_after_shadow = GetDownloadedBytes141(srv, 15);
    const uint64_t expected_payload = 32ull * (256ull * 8ull + 18ull * 14ull);
    CHECK(bytes_after_shadow >= bytes_after_hidden + expected_payload);
    CHECK(!cloth->bGpuStatePendingSync);
    CHECK(!groom->bGpuStatePendingSync);
    // Repeat still capture at same revision -> zero additional readback!
    CHECK(CallMcp141(srv, 16, "render_hardware_benchmark",
                     R"({"frames":2,"warmup_frames":0})").IsValid());
    CHECK_EQ(GetDownloadedBytes141(srv, 17), bytes_after_shadow);

    // 4. Multi-camera visibility: disable shadows, tick twice, render hidden Camera A (0 bytes), then visible Camera B (>0 bytes)
    cv_sh.Set(0);
    srv.World()->Tick(1.0f / 60.0f);
    srv.World()->Tick(1.0f / 60.0f);
    const uint64_t bytes_cam_base = GetDownloadedBytes141(srv, 18);
    CHECK(CallMcp141(srv, 19, "camera_set_view",
                     R"({"location":[0,0,150],"look_at":[0,-1000,150],"fov":55})").IsValid());
    CHECK(CallMcp141(srv, 20, "render_hardware_benchmark",
                     R"({"frames":1,"warmup_frames":0})").IsValid());
    CHECK_EQ(GetDownloadedBytes141(srv, 21), bytes_cam_base);

    // Camera B aims directly at cloth & groom (+Y = 400)
    CHECK(CallMcp141(srv, 22, "camera_set_view",
                     R"({"location":[0,-200,150],"look_at":[0,400,130],"fov":60})").IsValid());
    CHECK(CallMcp141(srv, 23, "render_hardware_benchmark",
                     R"({"frames":1,"warmup_frames":0})").IsValid());
    const uint64_t bytes_cam_b = GetDownloadedBytes141(srv, 24);
    CHECK(bytes_cam_b >= bytes_cam_base + expected_payload);

    // 5. Explicit CPU reader offscreen: advance 2 ticks offscreen -> direct CPU read syncs immediately!
    CHECK(CallMcp141(srv, 25, "camera_set_view",
                     R"({"location":[0,0,150],"look_at":[0,-1000,150],"fov":55})").IsValid());
    srv.World()->Tick(1.0f / 60.0f);
    srv.World()->Tick(1.0f / 60.0f);
    const uint64_t bytes_pre_cpu = GetDownloadedBytes141(srv, 26);
    CHECK(cloth->bGpuStatePendingSync && groom->bGpuStatePendingSync);
    const auto& cpos = cloth->Sim.Positions();
    const auto& gstr = groom->GetSimulatedStrands();
    CHECK(!cpos.empty() && !gstr.empty());
    CHECK(!cloth->bGpuStatePendingSync && !groom->bGpuStatePendingSync);
    CHECK(GetDownloadedBytes141(srv, 27) >= bytes_pre_cpu + expected_payload);

    // 6. Moving-into-view from outside stale initial bound: unpinned cloth starts high above camera frustum (Z=900)
    // Camera sits at (0, -400, 100) looking level toward (0, 400, 100) with fov=45 -> frustum top at Y=400 is ~Z=330!
    AActor* drop_a = srv.World()->SpawnActor<AActor>(FVector(0.0, 400.0, 900.0), FRotator::ZeroRotator);
    auto* drop_cloth = NewObject<UVioClothComponent>(drop_a, TEXT("DropCloth141"));
    drop_a->SetRootComponent(drop_cloth);
    drop_a->SetActorLocation(FVector(0.0, 400.0, 900.0));
    drop_cloth->InitClothGrid(8, 8, 12.0, /*bPinTopRow=*/false);
    drop_cloth->bCastShadow = false;
    drop_cloth->RegisterComponent();

    // Hide the original cloth & groom so only drop_cloth is tested
    cloth->SetVisibility(false);
    groom->SetVisibility(false);
    CHECK(CallMcp141(srv, 28, "camera_set_view",
                     R"({"location":[0,-400,100],"look_at":[0,400,100],"fov":45})").IsValid());

    // After 1 tick, drop_cloth is still high above frustum (~Z=899) -> ZERO readback!
    srv.World()->Tick(1.0f / 60.0f);
    const uint64_t bytes_drop0 = GetDownloadedBytes141(srv, 29);
    CHECK(CallMcp141(srv, 30, "render_hardware_benchmark",
                     R"({"frames":1,"warmup_frames":0})").IsValid());
    CHECK_EQ(GetDownloadedBytes141(srv, 31), bytes_drop0);
    CHECK(drop_cloth->bGpuStatePendingSync);

    // Advance 70 ticks (~1.17s of gravity: 0.5*980*1.17^2 ≈ 670 cm drop -> Z ≈ 230, well inside camera frustum!)
    for (int t = 0; t < 70; ++t) {
        srv.World()->Tick(1.0f / 60.0f);
    }
    CHECK(drop_cloth->bGpuStatePendingSync);
    CHECK(CallMcp141(srv, 32, "render_hardware_benchmark",
                     R"({"frames":1,"warmup_frames":0})").IsValid());
    const uint64_t bytes_drop_reentry = GetDownloadedBytes141(srv, 33);
    CHECK(bytes_drop_reentry >= bytes_drop0 + 32ull * 64ull);
    CHECK(!drop_cloth->bGpuStatePendingSync);
    CHECK(drop_cloth->Bounds.Origin.Z < 600.0);

    srv.Shutdown();
}
