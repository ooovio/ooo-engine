#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_sim_ext.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt136 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt136(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt136() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

bool InitMcp136(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue136","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp136(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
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

struct ClothGroomRig136 {
    UVioClothComponent* cloth = nullptr;
    UVioGroomComponent* groom = nullptr;
};

ClothGroomRig136 SpawnClothAndGroomRig136(UWorld* world, bool simulate_groom_in_world = true) {
    ClothGroomRig136 rig{};

    // Pinned-top-row cloth grid at (-80, 0, 140)
    AActor* cloth_a = world->SpawnActor<AActor>(FVector(-80.0, 0.0, 140.0), FRotator::ZeroRotator);
    auto* cloth = NewObject<UVioClothComponent>(cloth_a, TEXT("Cloth136"));
    cloth_a->SetRootComponent(cloth);
    cloth_a->SetActorLocation(FVector(-80.0, 0.0, 140.0));
    cloth->InitClothGrid(6, 6, 12.0, /*bPinTopRow=*/true);
    cloth->SetWind(FVector(120.0, 40.0, 0.0));
    cloth->RegisterComponent();
    rig.cloth = cloth;

    // Uniform multi-point groom at (+80, 0, 140)
    auto* groom_asset = NewObject<UVioGroomAsset>(world, TEXT("GroomAsset136"));
    groom_asset->GenerateProceduralGroom(24, 6, 60.0f, 20.0f);
    AActor* groom_a = world->SpawnActor<AActor>(FVector(80.0, 0.0, 140.0), FRotator::ZeroRotator);
    auto* groom = NewObject<UVioGroomComponent>(groom_a, TEXT("Groom136"));
    groom_a->SetRootComponent(groom);
    groom_a->SetActorLocation(FVector(80.0, 0.0, 140.0));
    groom->bSimulateInWorldTick = simulate_groom_in_world;
    groom->SetGroomAsset(groom_asset);
    groom->RegisterComponent();
    rig.groom = groom;
    return rig;
}

struct SimSnapshot136 {
    double world_time = 0.0;
    double cloth_sim_time = 0.0;
    float  groom_sim_time = 0.0f;
    FVector cloth_anchor = FVector::ZeroVector;
    FVector cloth_free_edge = FVector::ZeroVector;
    FVector3f groom_root{0.0f, 0.0f, 0.0f};
    FVector3f groom_tip{0.0f, 0.0f, 0.0f};
    FBoxSphereBounds cloth_bounds;
    FBoxSphereBounds groom_bounds;
};

SimSnapshot136 CaptureSnapshot136(UWorld* world, const ClothGroomRig136& rig) {
    SimSnapshot136 s{};
    s.world_time = world->TimeSeconds;
    s.cloth_sim_time = rig.cloth->Sim.SimTime();
    s.groom_sim_time = rig.groom->SimTimeRef();
    const auto& cpos = rig.cloth->Sim.Positions();
    if (!cpos.empty()) {
        s.cloth_anchor = cpos.front();
        s.cloth_free_edge = cpos.back();
    }
    const auto& strands = rig.groom->GetSimulatedStrands();
    if (!strands.empty() && !strands[0].points.empty()) {
        s.groom_root = strands[0].points.front();
        s.groom_tip = strands[0].points.back();
    }
    rig.cloth->UpdateBounds();
    rig.groom->UpdateBounds();
    s.cloth_bounds = rig.cloth->Bounds;
    s.groom_bounds = rig.groom->Bounds;
    return s;
}

bool SnapshotsMatch136(const SimSnapshot136& a, const SimSnapshot136& b, double pos_tol = 1e-3) {
    if (std::fabs(a.world_time - b.world_time) > 1e-5) return false;
    if (std::fabs(a.cloth_sim_time - b.cloth_sim_time) > 1e-5) return false;
    if (std::fabs(a.groom_sim_time - b.groom_sim_time) > 1e-4f) return false;
    if ((a.cloth_anchor - b.cloth_anchor).Size() > pos_tol) return false;
    if ((a.cloth_free_edge - b.cloth_free_edge).Size() > pos_tol) return false;
    const FVector dr(a.groom_root.X - b.groom_root.X, a.groom_root.Y - b.groom_root.Y, a.groom_root.Z - b.groom_root.Z);
    const FVector dt(a.groom_tip.X - b.groom_tip.X, a.groom_tip.Y - b.groom_tip.Y, a.groom_tip.Z - b.groom_tip.Z);
    if (dr.Size() > pos_tol || dt.Size() > pos_tol) return false;
    if ((a.cloth_bounds.Origin - b.cloth_bounds.Origin).Size() > pos_tol) return false;
    if ((a.groom_bounds.Origin - b.groom_bounds.Origin).Size() > pos_tol) return false;
    if (std::fabs(a.cloth_bounds.SphereRadius - b.cloth_bounds.SphereRadius) > pos_tol) return false;
    if (std::fabs(a.groom_bounds.SphereRadius - b.groom_bounds.SphereRadius) > pos_tol) return false;
    return true;
}

} // namespace

OOO_TEST(Issue136_RenderOnlyFramesZeroAdvancement_AndBenchmark_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    for (int gpu_mode = 1; gpu_mode >= 0; --gpu_mode) {
        ScopedCvarInt136 cv_gpu("r.Physics.GpuClothHair", gpu_mode);
        ScopedCvarInt136 cv_rt("r.RayTracing", 0);
        ScopedCvarInt136 cv_taa("r.VioTAA", 0);

        McpServer srv;
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 180;
#if defined(__APPLE__)
        cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp136(srv));
        CHECK(CallMcp136(srv, 2, "camera_set_view",
                         R"({"location":[0,-360,150],"look_at":[0,0,120],"fov":55})").IsValid());

        ClothGroomRig136 rig = SpawnClothAndGroomRig136(srv.World(), /*simulate_groom_in_world=*/true);

        // Advance 4 fixed world ticks so cloth and groom are actively in motion
        for (int t = 0; t < 4; ++t) {
            srv.World()->Tick(1.0f / 60.0f);
        }
        const SimSnapshot136 snap_before = CaptureSnapshot136(srv.World(), rig);
        CHECK_NEAR(snap_before.cloth_sim_time, 4.0 / 60.0, 1e-4);
        CHECK_NEAR(snap_before.groom_sim_time, 4.0f / 60.0f, 1e-4f);

        // 1. Run render_hardware_benchmark with 0 warmup + 1 capture (world clock held fixed!)
        CHECK(CallMcp136(srv, 3, "render_hardware_benchmark",
                         R"({"frames":1,"warmup_frames":0})").IsValid());
        const SimSnapshot136 snap_after_bench1 = CaptureSnapshot136(srv.World(), rig);
        CHECK(SnapshotsMatch136(snap_before, snap_after_bench1, 1e-4));

        // 2. Repeat with 10 render-only frames + warmup while holding world clock fixed!
        CHECK(CallMcp136(srv, 4, "render_hardware_benchmark",
                         R"({"frames":6,"warmup_frames":4})").IsValid());
        const SimSnapshot136 snap_after_bench10 = CaptureSnapshot136(srv.World(), rig);
        CHECK(SnapshotsMatch136(snap_before, snap_after_bench10, 1e-4));

        // 3. Turn camera completely away from groom & cloth and render 5 more frames (still held clock!)
        CHECK(CallMcp136(srv, 5, "camera_set_view",
                         R"({"location":[0,-360,150],"look_at":[0,-1000,150],"fov":55})").IsValid());
        CHECK(CallMcp136(srv, 6, "render_hardware_benchmark",
                         R"({"frames":5,"warmup_frames":0})").IsValid());
        const SimSnapshot136 snap_after_away = CaptureSnapshot136(srv.World(), rig);
        CHECK(SnapshotsMatch136(snap_before, snap_after_away, 1e-4));

        srv.Shutdown();
    }
}

OOO_TEST(Issue136_FixedTicks_0_1_4_RendersAndOffscreenParity_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt136 cv_gpu("r.Physics.GpuClothHair", 1);
    ScopedCvarInt136 cv_rt("r.RayTracing", 0);
    ScopedCvarInt136 cv_taa("r.VioTAA", 0);

    auto runWorldSchedule = [&](int renders_per_tick, bool offscreen_first_half, bool manual_tick_groom) -> SimSnapshot136 {
        McpServer srv;
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = 256;
        cfg.height = 144;
#if defined(__APPLE__)
        cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp136(srv));
        CHECK(CallMcp136(srv, 2, "camera_set_view",
                         R"({"location":[0,-360,150],"look_at":[0,0,120],"fov":55})").IsValid());

        ClothGroomRig136 rig = SpawnClothAndGroomRig136(srv.World(), /*simulate_groom_in_world=*/!manual_tick_groom);
        const FVector initial_cloth_anchor = rig.cloth->Sim.Positions().front();
        const FVector initial_cloth_edge = rig.cloth->Sim.Positions().back();
        const FVector3f initial_groom_root = rig.groom->GetSimulatedStrands()[0].points.front();
        const FVector3f initial_groom_tip = rig.groom->GetSimulatedStrands()[0].points.back();

        FrameMetrics fm{};
        constexpr int kTicks = 12;
        constexpr float kDt = 1.0f / 60.0f;
        for (int t = 0; t < kTicks; ++t) {
            if (offscreen_first_half && t == 0) {
                CHECK(CallMcp136(srv, 10 + t, "camera_set_view",
                                 R"({"location":[0,-360,150],"look_at":[0,-1000,150],"fov":55})").IsValid());
            } else if (offscreen_first_half && t == kTicks / 2) {
                CHECK(CallMcp136(srv, 10 + t, "camera_set_view",
                                 R"({"location":[0,-360,150],"look_at":[0,0,120],"fov":55})").IsValid());
            }
            srv.World()->Tick(kDt);
            if (manual_tick_groom) {
                rig.groom->TickGroom(kDt, rig.groom->WindVelocity);
            }
            for (int r = 0; r < renders_per_tick; ++r) {
                CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
            }
        }

        const SimSnapshot136 out = CaptureSnapshot136(srv.World(), rig);
        // Verify pinned cloth anchor and groom root remained pinned, while free cloth edge and groom tip actually moved!
        CHECK((out.cloth_anchor - initial_cloth_anchor).Size() < 1e-3);
        CHECK((out.cloth_free_edge - initial_cloth_edge).Size() > 1.0);
        const FVector root_d(out.groom_root.X - initial_groom_root.X,
                             out.groom_root.Y - initial_groom_root.Y,
                             out.groom_root.Z - initial_groom_root.Z);
        const FVector tip_d(out.groom_tip.X - initial_groom_tip.X,
                            out.groom_tip.Y - initial_groom_tip.Y,
                            out.groom_tip.Z - initial_groom_tip.Z);
        CHECK(root_d.Size() < 1e-3);
        CHECK(tip_d.Size() > 0.5);
        CHECK_NEAR(out.cloth_sim_time, static_cast<double>(kTicks) / 60.0, 1e-4);
        CHECK_NEAR(out.groom_sim_time, static_cast<float>(kTicks) / 60.0f, 1e-4f);

        srv.Shutdown();
        return out;
    };

    // Identical fixed ticks with 0, 1, and 4 renders/tick + offscreen interval MUST match!
    const SimSnapshot136 s0 = runWorldSchedule(0, false, false);
    const SimSnapshot136 s1 = runWorldSchedule(1, false, false);
    const SimSnapshot136 s4 = runWorldSchedule(4, false, false);
    const SimSnapshot136 s_off = runWorldSchedule(1, true, false);
    CHECK(SnapshotsMatch136(s0, s1, 1e-3));
    CHECK(SnapshotsMatch136(s0, s4, 1e-3));
    CHECK(SnapshotsMatch136(s0, s_off, 1e-3));

    // Manual TickGroom control: 0 renders/tick vs 4 renders/tick MUST match identically (no +(visible renders)/60 drift!)
    const SimSnapshot136 m0 = runWorldSchedule(0, false, true);
    const SimSnapshot136 m4 = runWorldSchedule(4, false, true);
    CHECK(SnapshotsMatch136(m0, m4, 1e-4));
}

OOO_TEST(Issue136_ResidentBatchedAsyncDiagnostics_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt136 cv_gpu("r.Physics.GpuClothHair", 1);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 256;
    cfg.height = 144;
#if defined(__APPLE__)
    cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp136(srv));

    // Spawn 2 independent cloths + 2 independent grooms
    ClothGroomRig136 rig1 = SpawnClothAndGroomRig136(srv.World(), true);
    ClothGroomRig136 rig2 = SpawnClothAndGroomRig136(srv.World(), true);
    (void)rig1;

    // Tick 10 times with ZERO CPU readback and ZERO renders:
    // MUST batch all 4 objects into 10 dispatches (1 per tick), upload ONCE (resident!), and perform ZERO CPU readbacks!
    for (int t = 0; t < 10; ++t) {
        srv.World()->Tick(1.0f / 60.0f);
    }
    const auto d_async = srv.GetRenderer()->GetGpuClothHairDiagnostics();
    CHECK_EQ(d_async.batched_dispatches, 10u);
    CHECK_EQ(d_async.cloth_steps, 20u);
    CHECK_EQ(d_async.groom_steps, 20u);
    CHECK_EQ(d_async.resident_cloth_count, 2u);
    CHECK_EQ(d_async.resident_groom_count, 2u);
    CHECK(d_async.resident_gpu_bytes > 0u);
    CHECK(d_async.total_bytes_uploaded > 0u);
    CHECK_EQ(d_async.total_bytes_downloaded, 0u);
    CHECK(d_async.total_cpu_wait_ms == 0.0);

    // Tick 10 more times: resident GPU buffers MUST NOT re-upload!
    const uint64_t uploaded_after_first10 = d_async.total_bytes_uploaded;
    for (int t = 0; t < 10; ++t) {
        srv.World()->Tick(1.0f / 60.0f);
    }
    const auto d_after20 = srv.GetRenderer()->GetGpuClothHairDiagnostics();
    CHECK_EQ(d_after20.batched_dispatches, 20u);
    CHECK_EQ(d_after20.total_bytes_uploaded, uploaded_after_first10);
    CHECK_EQ(d_after20.total_bytes_downloaded, 0u);

    // Now request CPU pose via stock API -> triggers on-demand readback measuring downloaded bytes separately!
    const auto& pos = rig2.cloth->Sim.Positions();
    const auto& strands = rig2.groom->GetSimulatedStrands();
    CHECK(!pos.empty() && !strands.empty());
    const auto d_after_read = srv.GetRenderer()->GetGpuClothHairDiagnostics();
    CHECK(d_after_read.total_bytes_downloaded > 0u);
    CHECK(d_after_read.total_solver_gpu_ms >= 0.0);

    // Verify MCP diagnostics tool exposes separate async simulation telemetry fields
    auto soa = CallMcp136(srv, 50, "render_inspect_gpu_scene_soa", R"({"sync_first":false})");
    CHECK(soa.IsValid());
    if (soa.IsValid()) {
        CHECK_EQ(static_cast<uint64_t>(soa->GetNumberField(TEXT("gpu_sim_batched_dispatches"))), 20u);
        CHECK_EQ(static_cast<uint64_t>(soa->GetNumberField(TEXT("gpu_cloth_steps"))), 40u);
        CHECK_EQ(static_cast<uint64_t>(soa->GetNumberField(TEXT("gpu_groom_steps"))), 40u);
        CHECK(soa->GetStringField(TEXT("gpu_sim_offscreen_policy")).Std() == "deterministic_world_tick");
    }

    srv.Shutdown();
}
