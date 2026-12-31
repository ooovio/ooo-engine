#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/mcp_server.h"
#include "ooovio/telemetry.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/vio_dynamic_mesh.h"
#include "ooovio/vio_gpu_scene.h"
#include "ooovio/vio_groom.h"
#include "ooovio/vio_mass_ecs.h"
#include "ooovio/vio_net_advanced.h"
#include "ooovio/vio_pcg.h"
#include "ooovio/vio_script_arm64_jit.h"
#include "ooovio/vio_script_x64_jit.h"
#include "ooovio/vio_sim_ext.h"
#include "ooovio/vio_world_checkpoint.h"

#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

static const std::string kWave8ArtifactDirB = ooovio_test::ArtifactDir();

TSharedPtr<FJsonObject> CallMcpW8(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                      ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                      "\",\"arguments\":" + args_json + "}}";
    std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    auto r1 = TJsonReaderFactory<>::Create(FString(resp));
    if (!FJsonSerializer::Deserialize(r1, root) || !root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    auto r2 = TJsonReaderFactory<>::Create(txt);
    if (!FJsonSerializer::Deserialize(r2, payload) || !payload.IsValid()) return nullptr;
    return payload;
}

} // namespace

// ============================================================================
// 9. Wave 8 Track 5a: Persistent GPU-Resident Scene SoA (100,000 Dynamic Instances)
// ============================================================================
OOOVIO_TEST(Wave8_Track5_PersistentGpuSceneSoA100k) {
    FVioGpuSceneBuffer scene;
    CHECK(scene.SceneId().IsValid());
    scene.Reserve(100000u);

    std::vector<Uuid7> ids;
    ids.reserve(100000u);
    for (uint32_t i = 0; i < 100000u; ++i) {
        Uuid7 id = Uuid7::New();
        ids.push_back(id);
        FVector pos((i % 500u) * 20.0 - 5000.0, (i / 500u) * 20.0 - 2000.0, 50.0);
        uint32_t slot = scene.UpsertInstance(id, FTransform(pos), pos, 25.0f, i & 7u, i & 3u, i + 1u);
        CHECK_EQ(slot, i);
    }
    CHECK_EQ(scene.GetStats().active_instances, 100000u);
    CHECK_EQ(scene.GetStats().gpu_bytes, 100000ULL * sizeof(FVioGpuSceneInstance));

    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    uint32_t initial_dirty = scene.CollectDirtyRanges(ranges);
    CHECK_EQ(initial_dirty, 100000u);
    CHECK_EQ(scene.DirtyCount(), 0u);

    // Mutate ONLY 500 scattered instances — sparse dirty-bit upload must touch ONLY 500!
    for (uint32_t k = 0; k < 500u; ++k) {
        uint32_t idx = k * 197u;
        FVector next_pos(static_cast<double>(k) * 15.0, 350.0, 120.0);
        CHECK(scene.UpdateTransform(ids[idx], FTransform(next_pos)));
    }
    ranges.clear();
    uint32_t sparse_dirty = scene.CollectDirtyRanges(ranges);
    CHECK_EQ(sparse_dirty, 500u);
    CHECK_EQ(scene.GetStats().dirty_uploaded_last_frame, 500u);

    // Verify free-list slot reuse on removal + re-insertion
    for (uint32_t k = 0; k < 100u; ++k) {
        CHECK(scene.RemoveInstance(ids[k]));
    }
    CHECK_EQ(scene.GetStats().active_instances, 99900u);
    CHECK_EQ(scene.GetStats().free_slots, 100u);
    Uuid7 fresh = Uuid7::New();
    uint32_t reused_slot = scene.UpsertInstance(fresh, FTransform(FVector(0, 0, 100)), FVector(0, 0, 100), 30.f, 1u, 1u, 999u);
    CHECK(reused_slot < 100u);

    // Verify SoA frustum culling & Mass ECS 10k sync
    float planes[6][4] = {
        { 1, 0, 0, 1000.f}, {-1, 0, 0, 1000.f},
        { 0, 1, 0, 1000.f}, { 0,-1, 0, 1000.f},
        { 0, 0, 1, 1000.f}, { 0, 0,-1, 1000.f}
    };
    std::vector<uint32_t> vis;
    uint32_t vis_cnt = scene.FrustumCullCpu(planes, vis);
    CHECK(vis_cnt > 100u && vis_cnt < 100000u);

    FVioMassEntityManager mass;
    std::vector<Uuid7> mass_ids;
    mass.SpawnEntities(10000u, 1u, &mass_ids);
    for (size_t i = 0; i < mass_ids.size(); ++i) {
        mass.SetEntityTransform(mass_ids[i], FVector((i % 100u) * 40.0, (i / 100u) * 40.0, 20.0));
    }
    FVioGpuSceneBuffer mass_scene;
    uint32_t synced = mass_scene.SyncFromMassManager(mass, 2u, 1u);
    CHECK_EQ(synced, 10000u);
    CHECK(mass_scene.GetStats().last_sync_ms < 50.0);
}

// ============================================================================
// 10. Wave 8 Track 5b: Live Renderer GPU Cloth & Groom Stepping + 1280x720 PNG
// ============================================================================
OOOVIO_TEST(Wave8_Track5_LiveRendererGpuClothAndGroom) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave8_Track5_LiveRendererGpuClothAndGroom");
    UWorld* world = NewObject<UWorld>();

    // Floor & backdrop
    AActor* floor_a = world->SpawnActor<AActor>(FVector(0.0, 0.0, -10.0), FRotator::ZeroRotator);
    auto* floor_mc = floor_a->CreateDefaultSubobject<UVioDynamicMeshComponent>(TEXT("FloorMesh"));
    floor_a->SetRootComponent(floor_mc);
    floor_a->SetActorLocation(FVector(0.0, 0.0, -10.0));
    floor_mc->AppendBox(FVector(1200.0, 1200.0, 20.0), FTransform::Identity, FColor(175, 178, 186, 255));
    floor_mc->CommitToRenderMesh(true);
    floor_mc->bBoundsValid = true;
    floor_mc->Bounds = FBoxSphereBounds(FVector(0.0, 0.0, -10.0), FVector(1200.0, 1200.0, 30.0), 1700.0);
    floor_mc->RegisterComponent();

    // Hanging XPBD GPU Cloth Banner (left side in camera view)
    AActor* cloth_a = world->SpawnActor<AActor>(FVector(-110.0, 0.0, 170.0), FRotator::ZeroRotator);
    auto* cloth_comp = cloth_a->CreateDefaultSubobject<UVioClothComponent>(TEXT("BannerCloth"));
    cloth_a->SetRootComponent(cloth_comp);
    cloth_a->SetActorLocation(FVector(-110.0, 0.0, 170.0));
    cloth_comp->InitClothGrid(14, 14, 11.0, true);
    cloth_comp->SetWind(FVector(55.0, 210.0, 20.0));
    cloth_comp->Sim.AddSphereCollider(FVector(-40.0, 28.0, 105.0), 34.0);
    auto* cloth_mat = NewObject<UMaterial>();
    cloth_mat->VectorParameters.Add(FName("BaseColor"), FLinearColor(0.84f, 0.16f, 0.18f, 1.0f));
    cloth_mat->ScalarParameters.Add(FName("Roughness"), 0.72f);
    cloth_comp->SetMaterial(0, cloth_mat);
    cloth_comp->bBoundsValid = true;
    cloth_comp->Bounds = FBoxSphereBounds(FVector(-40.0, 20.0, 115.0), FVector(220.0), 300.0);
    cloth_comp->RegisterComponent();

    // Sculpted head + flowing GPU Groom Hair (right side in camera view)
    AActor* head_a = world->SpawnActor<AActor>(FVector(105.0, 0.0, 115.0), FRotator::ZeroRotator);
    auto* head_mc = head_a->CreateDefaultSubobject<UVioDynamicMeshComponent>(TEXT("HeadSphere"));
    head_a->SetRootComponent(head_mc);
    head_a->SetActorLocation(FVector(105.0, 0.0, 115.0));
    head_mc->AppendCylinder(30.f, 64.f, 24, FTransform(FVector(0.0, 0.0, -8.0)), FColor(225, 188, 162, 255));
    head_mc->CommitToRenderMesh(true);
    head_mc->bBoundsValid = true;
    head_mc->Bounds = FBoxSphereBounds(FVector(105.0, 0.0, 107.0), FVector(60.0), 90.0);
    head_mc->RegisterComponent();

    auto* groom_asset = NewObject<UVioGroomAsset>();
    groom_asset->GenerateProceduralGroom(120, 8, 72.f, 34.f);
    for (auto& st : groom_asset->Strands) {
        st.root_radius = 1.0f;
        st.tip_radius = 0.28f;
        st.root_color = FLinearColor(0.16f, 0.09f, 0.05f, 1.0f);
        st.tip_color = FLinearColor(0.58f, 0.36f, 0.16f, 1.0f);
    }
    auto* groom_comp = head_a->CreateDefaultSubobject<UVioGroomComponent>(TEXT("HeroGroom"));
    groom_comp->SetupAttachment(head_mc);
    groom_comp->SetGroomAsset(groom_asset);
    groom_comp->bBoundsValid = true;
    groom_comp->Bounds = FBoxSphereBounds(FVector(105.0, 0.0, 115.0), FVector(160.0), 220.0);
    groom_comp->RegisterComponent();

    // Key sun + warm accent light
    AActor* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-42.0, 35.0, 0.0));
    auto* dl = sun_a->CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
    sun_a->SetRootComponent(dl);
    sun_a->SetActorRotation(FRotator(-42.0, 35.0, 0.0));
    dl->Intensity = 3.2f;
    dl->RegisterComponent();

    AActor* pl_a = world->SpawnActor<AActor>(FVector(0.0, 180.0, 190.0), FRotator::ZeroRotator);
    auto* pl = pl_a->CreateDefaultSubobject<UPointLightComponent>(TEXT("KeyPt"));
    pl_a->SetRootComponent(pl);
    pl_a->SetActorLocation(FVector(0.0, 180.0, 190.0));
    pl->Intensity = 8000.f;
    pl->AttenuationRadius = 650.f;
    pl->LightColor = FLinearColor(1.0f, 0.92f, 0.80f, 1.0f);
    pl->RegisterComponent();

    // Camera framed on both the waving cloth banner and the flowing groom head
    ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(0.0, 410.0, 145.0), FRotator(-11.0, -90.0, 0.0));
    cam->SetActorLocation(FVector(0.0, 410.0, 145.0));
    cam->SetActorRotation(FRotator(-11.0, -90.0, 0.0));
    cam->GetCameraComponent()->FieldOfView = 55.f;
    APlayerController* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    Renderer renderer;
    CHECK(renderer.Initialize(1280, 720, true, nullptr, ooovio_test::PlatformTestBackendPref()));
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Physics.GpuClothHair"))) {
        cv->Set(1);
    }

    const FVector cloth_tip_before = cloth_comp->Sim.Positions().back();
    FrameMetrics fm{};
    for (int f = 0; f < 18; ++f) {
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    }
    const FVector cloth_tip_after = cloth_comp->Sim.Positions().back();

    CHECK(renderer.GetGpuClothStepCount() >= 15u);
    CHECK(renderer.GetGpuGroomStepCount() >= 15u);
    CHECK(renderer.GetGpuSceneBuffer().GetStats().active_instances >= 3u);
    CHECK((cloth_tip_after - cloth_tip_before).Size() > 5.0);

    const std::string png_out = std::string(kWave8ArtifactDirB) + "/wave8_track5_live_gpu_cloth_and_groom.png";
    CHECK(renderer.SaveScreenshotPNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);
    renderer.Shutdown();
}

// ============================================================================
// 11. Wave 8 Track 6: ARM64 NEON JIT Expansion for PCG & Hot-Reload Script Cache
// ============================================================================
OOOVIO_TEST(Wave8_Track6_Arm64NeonJitPcgAndHotReload) {
#if defined(__x86_64__) || defined(_M_X64)
    using HostJit8 = FVioX64JitCompiler;
    using HostJitCache8 = FVioX64JitHotCache;
#else
    using HostJit8 = FVioArm64JitCompiler;
    using HostJitCache8 = FVioArm64JitHotCache;
#endif
    CHECK(HostJit8::IsSupportedOnHost());

    // 1. Direct PCG SIMD JIT kernel correctness
    auto noise_blk = HostJit8::CompilePcgKernel(EVioPcgJitKernelOp::PcgHashNoiseBatch);
    auto filt_blk  = HostJit8::CompilePcgKernel(EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch);
    CHECK(noise_blk != nullptr && noise_blk->is_pcg_kernel);
    CHECK(filt_blk  != nullptr && filt_blk->is_pcg_kernel);

    constexpr size_t kN = 4096u;
    std::vector<FVioSimdVec4> pts(kN), out_pts(kN);
    std::vector<float> dens_a(kN, 1.0f), dens_b(kN, 1.0f);
    std::vector<uint8_t> keep(kN, 0u);
    for (size_t i = 0; i < kN; ++i) {
        pts[i] = {static_cast<float>(i % 64) * 50.f, static_cast<float>(i / 64) * 50.f, 12.5f, 0.f};
    }
    FVioPcgJitParams p{};
    p.scale = 0.008f; p.octaves = 3u; p.seed = 4242u;
    p.min_density = 0.35f; p.max_density = 0.90f;
    p.offset_xyz[0] = 10.f; p.offset_xyz[1] = 20.f; p.offset_xyz[2] = 5.f;
    p.scale_xyz[0] = 2.f; p.scale_xyz[1] = 2.f; p.scale_xyz[2] = 1.f;

    CHECK(HostJit8::ExecutePcgHashNoiseBatch(*noise_blk, pts.data(), dens_a.data(), kN, &p));
    CHECK(HostJit8::ExecutePcgHashNoiseBatch(*noise_blk, pts.data(), dens_b.data(), kN, &p));
    for (size_t i = 0; i < kN; ++i) {
        CHECK(dens_a[i] >= 0.0f && dens_a[i] <= 1.0f);
        CHECK_NEAR(dens_a[i], dens_b[i], 1e-6f);
    }

    size_t kept = 0;
    CHECK(HostJit8::ExecutePcgTransformFilterBatch(*filt_blk, pts.data(), dens_a.data(),
                                                   out_pts.data(), keep.data(), kN, &p, &kept));
    CHECK(kept > 0u && kept < kN);
    CHECK_NEAR(out_pts[0].x, pts[0].x * 2.f + 10.f, 1e-4f);
    CHECK_NEAR(out_pts[0].y, pts[0].y * 2.f + 20.f, 1e-4f);

    // 2. Benchmark JIT vs Scalar on 32,768 points
    double jit_ms = 0.0, scalar_ms = 0.0, compile_ms = 0.0;
    CHECK(UVioPCGGraph::BenchmarkJitVsScalar(32768u, jit_ms, scalar_ms, compile_ms));
    CHECK(compile_ms < 5.0);
    CHECK(jit_ms < scalar_ms);

    // 3. Hot-reloadable Script JIT Cache (< 5ms compile + hot swap tracking)
    FVioRegProgram prog1;
    prog1.num_regs = 4u; prog1.num_locals = 1u;
    FVioRegInstr a{}; a.op = EVioRegOp::LoadInt; a.dst = 1; a.imm_i64 = 7; prog1.instrs.push_back(a);
    FVioRegInstr b{}; b.op = EVioRegOp::Add; b.dst = 2; b.src_a = 0; b.src_b = 1; prog1.instrs.push_back(b);
    FVioRegInstr c{}; c.op = EVioRegOp::Return; c.src_a = 2; prog1.instrs.push_back(c);

    HostJitCache8 hot_cache;
    Uuid7 sid = Uuid7::New();
    double c_ms = 0.0;
    bool swapped = false;
    auto b1 = hot_cache.CompileOrGet(sid, 0x1111ULL, prog1, &c_ms, &swapped);
    CHECK(b1 != nullptr && c_ms < 5.0 && !swapped);
    auto b1_hit = hot_cache.CompileOrGet(sid, 0x1111ULL, prog1, &c_ms, &swapped);
    CHECK(b1_hit == b1 && hot_cache.CacheHitCount() == 1u);

    prog1.instrs[0].imm_i64 = 42;
    auto b2 = hot_cache.CompileOrGet(sid, 0x2222ULL, prog1, &c_ms, &swapped);
    CHECK(b2 != nullptr && swapped && hot_cache.HotSwapCount() == 1u && c_ms < 5.0);
    int64_t regs[4] = {100, 0, 0, 0};
    int64_t out_v = 0, st = 0;
    CHECK(HostJit8::ExecuteInt64(*b2, regs, 4, 1000, out_v, st));
    CHECK_EQ(out_v, 142);
}

// ============================================================================
// 12. Wave 8 Track 7: Deterministic Rollback Netcode & .vioreplay Verification
// ============================================================================
OOOVIO_TEST(Wave8_Track7_DeterministicRollbackNetcodeConvergence) {
    UWorld* w_oracle = NewObject<UWorld>(nullptr, TEXT("W8Oracle"));
    UWorld* w_client = NewObject<UWorld>(nullptr, TEXT("W8Client"));

    Uuid7 p1 = Uuid7::New(), p2 = Uuid7::New();
    auto addP = [](UWorld* w, const Uuid7& id, const FVector& pos) {
        AActor* a = w->SpawnActor<AActor>(pos, FRotator::ZeroRotator);
        a->ObjectId = id;
        return a;
    };
    AActor* o1 = addP(w_oracle, p1, FVector(0, 0, 0));
    AActor* o2 = addP(w_oracle, p2, FVector(300, 0, 0));
    AActor* c1 = addP(w_client, p1, FVector(0, 0, 0));
    AActor* c2 = addP(w_client, p2, FVector(300, 0, 0));

    FVioDeterministicRollbackManager oracle, client;
    oracle.Initialize(w_oracle, 7777ULL, 1.0f / 60.0f, 64u);
    oracle.RegisterPlayer(p1, o1); oracle.RegisterPlayer(p2, o2);

    client.Initialize(w_client, 7777ULL, 1.0f / 60.0f, 64u);
    client.RegisterPlayer(p1, c1); client.RegisterPlayer(p2, c2);

    constexpr int kFrames = 90;
    constexpr int kDelay = 10;
    std::vector<FVioPlayerFrameInput> p2_inputs(kFrames);
    for (int f = 0; f < kFrames; ++f) {
        FVioPlayerFrameInput in1{};
        in1.frame = static_cast<uint32_t>(f); in1.player_id = p1;
        in1.move_axis = FVector((f % 24 < 12) ? 1.0 : -0.75, 0.3, 0.0);
        in1.jump = (f == 18 || f == 55);

        FVioPlayerFrameInput in2{};
        in2.frame = static_cast<uint32_t>(f); in2.player_id = p2;
        in2.move_axis = FVector((f % 18 < 9) ? -1.0 : 0.85, (f % 10 < 5) ? 0.6 : -0.6, 0.0);
        in2.jump = (f == 14 || f == 44 || f == 72);
        p2_inputs[static_cast<size_t>(f)] = in2;

        CHECK(oracle.StepLocalFrame({in1, in2}));
        CHECK(client.StepLocalFrame({in1}));
        if (f >= kDelay) {
            CHECK(client.SubmitRemoteInputAndRollbackIfNeeded(p2_inputs[static_cast<size_t>(f - kDelay)]));
        }
    }
    for (int f = kFrames - kDelay; f < kFrames; ++f) {
        CHECK(client.SubmitRemoteInputAndRollbackIfNeeded(p2_inputs[static_cast<size_t>(f)]));
    }

    const auto so = oracle.GetStats();
    const auto sc = client.GetStats();
    CHECK(sc.rollback_count > 0u);
    CHECK(sc.max_rollback_depth >= 8u);
    CHECK(!so.final_state_hash.empty());
    CHECK_EQ(so.final_state_hash, sc.final_state_hash);
    CHECK_NEAR(o1->GetActorLocation().X, c1->GetActorLocation().X, 1e-4);
    CHECK_NEAR(o2->GetActorLocation().X, c2->GetActorLocation().X, 1e-4);

    // Export, save, load, and verify deterministic .vioreplay round-trip
    const std::string rep_path = ooovio_test::TempFilePath("ooovio_w8_rollback_test.vioreplay");
    std::error_code ec;
    fs::remove(rep_path, ec);
    auto rec = oracle.ExportReplay("determinism_check");
    CHECK(rec.SaveToFile(rep_path));
    FVioDeterministicReplayRecord loaded;
    CHECK(FVioDeterministicReplayRecord::LoadFromFile(rep_path, loaded));
    CHECK_EQ(loaded.rng_seed, rec.rng_seed);
    CHECK_EQ(loaded.frame_state_hashes.size(), rec.frame_state_hashes.size());
    uint32_t diverge = 0u;
    CHECK(client.VerifyDeterminismAgainstReplay(loaded, &diverge));
    fs::remove(rep_path, ec);
}

// ============================================================================
// 13. Wave 8 Track 8a: MCP Scene Intelligence & Composition Analysis
// ============================================================================
OOOVIO_TEST(Wave8_Track8_McpSceneIntelligenceAndComposition) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave8_Track8_McpSceneIntelligenceAndComposition");
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true; cfg.width = 640; cfg.height = 360;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    auto sp = CallMcpW8(srv, 1, "actor_spawn",
        R"({"kind":"static_mesh","shape":"box","size_cm":120,"location":[240,0,60],"color":[0.9,0.35,0.2,1.0]})");
    CHECK(sp.IsValid());

    auto comp = CallMcpW8(srv, 2, "scene_analyze_composition_and_lighting", R"({"render_first":true})");
    CHECK(comp.IsValid());
    bool ok = false;
    double luma = 0.0, contrast = 0.0, vis_actors = 0.0;
    CHECK(comp->TryGetBoolField(TEXT("ok"), ok) && ok);
    CHECK(comp->TryGetNumberField(TEXT("mean_luminance"), luma) && luma > 0.01);
    CHECK(comp->TryGetNumberField(TEXT("michelson_contrast"), contrast) && contrast > 0.05);
    CHECK(comp->TryGetNumberField(TEXT("visible_actors_framed"), vis_actors) && vis_actors >= 1.0);
    const TSharedPtr<FJsonObject>* hist = nullptr;
    CHECK(comp->TryGetObjectField(TEXT("exposure_histogram"), hist) && hist && hist->IsValid());
    double u = 0.0, m = 0.0, o = 0.0;
    CHECK((*hist)->TryGetNumberField(TEXT("underexposed_pct"), u));
    CHECK((*hist)->TryGetNumberField(TEXT("midtone_pct"), m));
    CHECK((*hist)->TryGetNumberField(TEXT("highlight_clipped_pct"), o));
    CHECK_NEAR(u + m + o, 100.0, 0.1);
    srv.Shutdown();
}

// ============================================================================
// 14. Wave 8 Track 8b: MCP Autonomous Playtest QA Swarm + Auto .vioreplay Export
// ============================================================================
OOOVIO_TEST(Wave8_Track8_McpAutonomousQaPlaytestSwarm) {
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true; cfg.width = 320; cfg.height = 180;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // 1. Clean 8-world parallel rollout
    auto clean = CallMcpW8(srv, 1, "qa_run_autonomous_playtest_swarm",
        R"({"world_count":8,"steps_per_world":20,"seed":2026,"max_fall_z_cm":-500})");
    CHECK(clean.IsValid());
    double passed = 0.0, failed = 0.0;
    CHECK(clean->TryGetNumberField(TEXT("passed"), passed) && passed == 8.0);
    CHECK(clean->TryGetNumberField(TEXT("failed"), failed) && failed == 0.0);

    // 2. Fault-injected swarm must catch invariant violation and auto-export .vioreplay
    const std::string rep_path = ooovio_test::TempFilePath("ooovio_w8_qa_swarm_fail.vioreplay");
    std::error_code ec;
    fs::remove(rep_path, ec);
    auto fault = CallMcpW8(srv, 2, "qa_run_autonomous_playtest_swarm",
        std::string(R"({"world_count":6,"steps_per_world":16,"seed":99,"max_fall_z_cm":-200,"inject_synthetic_fault":true,"export_failing_replay_path":")") + rep_path + R"("})");
    CHECK(fault.IsValid());
    double fcnt = 0.0;
    bool exp = false;
    CHECK(fault->TryGetNumberField(TEXT("failed"), fcnt) && fcnt >= 1.0);
    CHECK(fault->TryGetBoolField(TEXT("replay_exported"), exp) && exp);
    CHECK(fs::exists(rep_path));

    FVioDeterministicReplayRecord loaded;
    CHECK(FVioDeterministicReplayRecord::LoadFromFile(rep_path, loaded));
    CHECK(loaded.failure_reason == "actor_fell_below_max_fall_z_cm");
    fs::remove(rep_path, ec);
    srv.Shutdown();
}

// ============================================================================
// 15. Wave 8 Track 8c: All 6 New Wave 8 MCP Tools & Exact 120 Tool Count
// ============================================================================
OOOVIO_TEST(Wave8_Track8_McpAllSixWave8ToolsAnd120Count) {
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true; cfg.width = 480; cfg.height = 270;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Exact 120 tools check
    TSharedPtr<FJsonObject> tl;
    {
        auto r = TJsonReaderFactory<>::Create(FString(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})")));
        CHECK(FJsonSerializer::Deserialize(r, tl) && tl.IsValid());
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* tools = nullptr;
    CHECK(tl->TryGetObjectField(TEXT("result"), res_obj) && (*res_obj)->TryGetArrayField(TEXT("tools"), tools));
    CHECK_EQ(tools->Num(), 120);

    // 1. render_inspect_gpu_scene_soa
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        auto soa = CallMcpW8(srv, 2, "render_inspect_gpu_scene_soa", R"({"sync_first":true})");
        CHECK(soa.IsValid());
        double active_inst = 0.0;
        CHECK(soa->TryGetNumberField(TEXT("active_instances"), active_inst) && active_inst >= 1.0);
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    // 2. jit_benchmark_pcg_and_script
    auto jit = CallMcpW8(srv, 3, "jit_benchmark_pcg_and_script", R"({"point_count":8192,"script_iters":50000})");
    CHECK(jit.IsValid());
    bool jit_ok = false, match = false;
    double pcg_sp = 0.0, cmp_ms = 0.0;
    CHECK(jit->TryGetBoolField(TEXT("ok"), jit_ok) && jit_ok);
    CHECK(jit->TryGetBoolField(TEXT("script_results_match"), match) && match);
    CHECK(jit->TryGetNumberField(TEXT("pcg_speedup"), pcg_sp) && pcg_sp > 1.0);
    CHECK(jit->TryGetNumberField(TEXT("compile_time_ms"), cmp_ms) && cmp_ms < 5.0);

    // 3. net_run_rollback_determinism_test
    auto rb = CallMcpW8(srv, 4, "net_run_rollback_determinism_test", R"({"total_frames":60,"rollback_delay_frames":8,"seed":42})");
    CHECK(rb.IsValid());
    bool conv = false;
    double rbc = 0.0;
    CHECK(rb->TryGetBoolField(TEXT("converged"), conv) && conv);
    CHECK(rb->TryGetNumberField(TEXT("rollback_count"), rbc) && rbc >= 1.0);

    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        // 4. render_configure_uber_visbuf
        auto vb = CallMcpW8(srv, 5, "render_configure_uber_visbuf", R"({"enabled":true,"tile_classification":true,"sw_depth_resolve":true})");
        CHECK(vb.IsValid());
        bool sup = false, en = false, tc = false;
        CHECK(vb->TryGetBoolField(TEXT("supported"), sup) && sup);
        CHECK(vb->TryGetBoolField(TEXT("enabled"), en) && en);
        CHECK(vb->TryGetBoolField(TEXT("tile_classification"), tc) && tc);

        // 5. scene_analyze_composition_and_lighting
        auto ca = CallMcpW8(srv, 6, "scene_analyze_composition_and_lighting", R"({"render_first":true})");
        CHECK(ca.IsValid());
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }
    // 6. qa_run_autonomous_playtest_swarm
    auto qa = CallMcpW8(srv, 7, "qa_run_autonomous_playtest_swarm", R"({"world_count":4,"steps_per_world":10})");
    CHECK(qa.IsValid());
    srv.Shutdown();
}

// ============================================================================
// 16. Wave 8 Track 8d: Wave 8 Hero Showcase & G-Buffer Contact Sheet (1280x720)
// ============================================================================
OOOVIO_TEST(Wave8_Track8_VisualShowcaseContactSheet) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave8_Track8_VisualShowcaseContactSheet");
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true; cfg.width = 1280; cfg.height = 720;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Populate a rich architectural hero scene with varied materials and accent lights
    auto sp1 = CallMcpW8(srv, 1, "actor_spawn",
        R"({"kind":"static_mesh","shape":"sphere","size_cm":95,"location":[230,-95,65],"color":[0.92,0.72,0.28,1.0],"metallic":0.9,"roughness":0.16})");
    auto sp2 = CallMcpW8(srv, 2, "actor_spawn",
        R"({"kind":"static_mesh","shape":"box","size_cm":110,"location":[250,95,55],"color":[0.22,0.58,0.88,1.0],"metallic":0.1,"roughness":0.32})");
    CHECK(sp1.IsValid() && sp2.IsValid());
    FString id1, id2;
    CHECK(sp1->TryGetStringField(TEXT("actor_id"), id1) && sp2->TryGetStringField(TEXT("actor_id"), id2));
    CHECK(CallMcpW8(srv, 3, "actor_spawn",
        R"({"kind":"point_light","location":[180,-120,160],"color":[1.0,0.65,0.25],"intensity":12000,"radius":600})").IsValid());
    CHECK(CallMcpW8(srv, 4, "actor_spawn",
        R"({"kind":"point_light","location":[180,140,160],"color":[0.25,0.78,1.0],"intensity":12000,"radius":600})").IsValid());
    CHECK(CallMcpW8(srv, 5, "camera_set_view",
        R"({"location":[-140,0,140],"look_at":[240,0,55],"fov":56})").IsValid());
    CHECK(CallMcpW8(srv, 6, "gi_inspect_radiance_cache",
        R"({"voxel_size_cm":25,"cell_size_cm":60,"upload_to_gpu":true})").IsValid());
    // Render frame 1, then move actors slightly for crisp per-object motion vectors in quadrant 4
    CHECK(CallMcpW8(srv, 7, "render_frame_and_capture",
        std::string(R"({"output_path":")") + Telemetry::EscapeJson(ooovio_test::TempFilePath("ooovio_w8_prev.png")) + R"("})").IsValid());
    CHECK(CallMcpW8(srv, 8, "actor_set_transform",
        std::string(R"({"actor_id":")") + id1.Std() + R"(","location":[230,-75,72]})").IsValid());
    CHECK(CallMcpW8(srv, 9, "actor_set_transform",
        std::string(R"({"actor_id":")") + id2.Std() + R"(","location":[250,112,55]})").IsValid());

    const std::string png_out = std::string(kWave8ArtifactDirB) + "/wave8_track8_wave8_showcase_contact_sheet.png";
    auto cap = CallMcpW8(srv, 10, "render_capture_gbuffer_views",
        std::string(R"({"output_path":")") + png_out + R"(","render_first":true})");
    CHECK(cap.IsValid());
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 25000u);
    srv.Shutdown();
}
