#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/blueprint_runtime.h"
#include "ooovio/mcp_server.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/vio_dynamic_mesh.h"
#include "ooovio/vio_qa_parity.h"
#include "ooovio/vio_script_vm.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Actor.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace ooovio;

std::string CallMcpRawTextI19(McpServer& srv, int id, const std::string& tool, const std::string& args_json = "{}") {
    std::ostringstream req;
    req << "{\"jsonrpc\":\"2.0\",\"id\":" << id
        << ",\"method\":\"tools/call\",\"params\":{\"name\":\"" << tool
        << "\",\"arguments\":" << args_json << "}}";
    const std::string raw = srv.HandleJsonRpcMessage(req.str());
    TSharedPtr<FJsonObject> resp;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), resp) || !resp.IsValid()) {
        return {};
    }
    const TSharedPtr<FJsonObject>* res = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return {};
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return {};
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return {};
    return txt.Std();
}

UVioDynamicMeshComponent* BuildTestCropoutIsland(UWorld* world) {
    AActor* island_actor = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    island_actor->NamePrivate = FName(TEXT("BP_IslandGen_Issue19"));
    auto* dm = NewObject<UVioDynamicMeshComponent>(island_actor, TEXT("IslandDynamicMesh"));
    island_actor->SetRootComponent(dm);
    island_actor->OwnedComponents.Add(dm);
    dm->RegisterComponent();

    // Overlapping stylized cones producing highland ridge, meadow plateau, coastal slope, beach, and seabed
    dm->AppendCone(1400.0f, 1050.0f, 130.0f, 24,
                   FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 0.0), FVector::OneVector));
    dm->AppendCone(950.0f, 650.0f, 145.0f, 24,
                   FTransform(FRotator::ZeroRotator, FVector(520.0, 380.0, 12.0), FVector::OneVector));
    dm->AppendCone(900.0f, 580.0f, 122.0f, 24,
                   FTransform(FRotator::ZeroRotator, FVector(-480.0, -340.0, 4.0), FVector::OneVector));
    dm->WeldAndRemeshIsland();
    return dm;
}

} // namespace

// ============================================================================
// Issue #19: Cropout Procedural Elevation-Band Scatter & Blueprint Seating
// ============================================================================
OOOVIO_TEST(Issue19_CropoutElevationBandScatterDeterminismAndSeating) {
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("Issue19_IslandScatterWorld"));
    UVioDynamicMeshComponent* dm = BuildTestCropoutIsland(world);
    CHECK(dm != nullptr && dm->bIslandWelded && dm->GetTriangleCount() > 100);

    // 1. SampleSurfaceAtXY returns consistent height and upward-facing unit normal
    double center_z = 0.0;
    FVector center_n = FVector::ZeroVector;
    CHECK(dm->SampleSurfaceAtXY(0.0, 0.0, center_z, center_n));
    CHECK(center_z > 85.0);
    CHECK_NEAR(center_n.Size(), 1.0, 1e-3);
    CHECK(center_n.Z > 0.85);

    double center_z_only = 0.0;
    CHECK(dm->SampleSurfaceHeightAtXY(0.0, 0.0, center_z_only));
    CHECK_NEAR(center_z, center_z_only, 1e-6);

    // 2. Deterministic elevation-band scatter across two identical calls
    FVioIslandScatterConfig cfg{};
    cfg.seed = 424242ULL;
    cfg.target_building_pads = 4;
    cfg.target_trees = 18;
    cfg.target_stones = 14;
    cfg.target_bushes = 16;
    cfg.town_center_clear_radius_cm = 260.0;
    cfg.town_center_local_xy = FVector2D(0.0, 0.0);

    const auto placements_a = dm->GenerateElevationBandScatter(cfg);
    const auto placements_b = dm->GenerateElevationBandScatter(cfg);
    CHECK(!placements_a.empty());
    CHECK_EQ(placements_a.size(), placements_b.size());

    const std::string hash_a = UVioDynamicMeshComponent::ComputeScatterLayoutHashHex(placements_a);
    const std::string hash_b = UVioDynamicMeshComponent::ComputeScatterLayoutHashHex(placements_b);
    CHECK_EQ(hash_a.size(), 64u);
    CHECK(hash_a == hash_b);

    // Different seed must produce a distinct deterministic layout hash
    FVioIslandScatterConfig cfg_diff = cfg;
    cfg_diff.seed = 999999ULL;
    const auto placements_diff = dm->GenerateElevationBandScatter(cfg_diff);
    CHECK(!placements_diff.empty());
    CHECK(UVioDynamicMeshComponent::ComputeScatterLayoutHashHex(placements_diff) != hash_a);

    // 3. Validate elevation bands, slopes, water margin, spacing, TownCenter clearance, and UUIDv7 uniqueness
    int count_buildings = 0, count_trees = 0, count_stones = 0, count_bushes = 0;
    std::unordered_set<Uuid7> seen_ids;
    for (size_t i = 0; i < placements_a.size(); ++i) {
        const auto& p = placements_a[i];
        CHECK(p.placement_id.IsValid());
        CHECK(seen_ids.insert(p.placement_id).second);
        CHECK(p.local_position.Z >= cfg.water_margin_z_cm);
        CHECK(p.local_normal.Z > 0.0);

        const double tc_dist = std::hypot(p.local_position.X - cfg.town_center_local_xy.X,
                                          p.local_position.Y - cfg.town_center_local_xy.Y);
        CHECK(tc_dist >= cfg.town_center_clear_radius_cm - 1e-3);

        switch (p.kind) {
            case EVioCropoutScatterKind::BuildingPad:
                ++count_buildings;
                CHECK(p.local_position.Z >= 88.0 && p.local_normal.Z >= 0.94);
                CHECK(p.band == EVioIslandElevationBand::MeadowPlateau ||
                      p.band == EVioIslandElevationBand::HighlandRidge);
                break;
            case EVioCropoutScatterKind::Tree:
                ++count_trees;
                CHECK(p.local_position.Z >= 86.0 && p.local_normal.Z >= 0.86);
                CHECK(p.band == EVioIslandElevationBand::MeadowPlateau ||
                      p.band == EVioIslandElevationBand::HighlandRidge);
                break;
            case EVioCropoutScatterKind::Stone:
                ++count_stones;
                CHECK(p.local_position.Z >= 14.0 && p.local_normal.Z >= 0.62);
                CHECK(p.band == EVioIslandElevationBand::CoastalSlope ||
                      p.band == EVioIslandElevationBand::HighlandRidge ||
                      p.band == EVioIslandElevationBand::Beach);
                break;
            case EVioCropoutScatterKind::Bush:
                ++count_bushes;
                CHECK(p.local_position.Z >= 20.0 && p.local_normal.Z >= 0.80);
                CHECK(p.band != EVioIslandElevationBand::Water);
                break;
        }

        for (size_t j = i + 1; j < placements_a.size(); ++j) {
            const auto& q = placements_a[j];
            const double dist = std::hypot(p.local_position.X - q.local_position.X,
                                           p.local_position.Y - q.local_position.Y);
            if (p.kind == EVioCropoutScatterKind::BuildingPad || q.kind == EVioCropoutScatterKind::BuildingPad) {
                CHECK(dist >= cfg.min_spacing_building_cm - 1e-3);
            } else if (p.kind == q.kind) {
                const double min_sp = (p.kind == EVioCropoutScatterKind::Tree)
                    ? cfg.min_spacing_tree_cm
                    : (p.kind == EVioCropoutScatterKind::Stone ? cfg.min_spacing_stone_cm : cfg.min_spacing_bush_cm);
                CHECK(dist >= min_sp - 1e-3);
            }
        }
    }
    CHECK(count_buildings >= 2);
    CHECK(count_trees >= 6);
    CHECK(count_stones >= 4);
    CHECK(count_bushes >= 6);

    // 4. Verify Cropout blueprint runtime relocates submerged/off-band props onto valid dry bands while preserving UUIDv7
    RegisterBlueprintRuntimeNatives();
    auto spawnProp = [&](const char* name, const FVector& loc) -> AActor* {
        AActor* a = world->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
        a->NamePrivate = FName(name);
        auto* rc = NewObject<USceneComponent>(a, TEXT("Root"));
        a->SetRootComponent(rc);
        a->OwnedComponents.Add(rc);
        a->SetActorLocation(loc);
        return a;
    };

    AActor* tc = spawnProp("BPC_TownCenter_C_0", FVector(0.0, 0.0, 0.0));
    AActor* wet_tree = spawnProp("BP_Tree_Wet_0", FVector(2800.0, 2800.0, -55.0));
    const Uuid7 tree_id = wet_tree->ObjectId;

    AActor* wet_stone = spawnProp("BP_Stone_Wet_0", FVector(-2700.0, 2600.0, -55.0));
    const Uuid7 stone_id = wet_stone->ObjectId;

    AActor* wet_bush = spawnProp("BP_Shrub_Wet_0", FVector(2600.0, -2700.0, -55.0));
    const Uuid7 bush_id = wet_bush->ObjectId;

    AActor* wet_house = spawnProp("BPC_House_Wet_0", FVector(-2600.0, -2600.0, -55.0));
    const Uuid7 house_id = wet_house->ObjectId;

    // Invoke registered GenerateIslandElevationScatter + SetDynamicMeshCollisionFromMesh natives
    FVioScriptValue gen_res;
    CHECK(VioScriptVM::Get().CallNativeDirect(
        "GenerateIslandElevationScatter", dm->GetOwner(),
        {FVioScriptValue::MakeObject(dm), FVioScriptValue::MakeInt(1337), FVioScriptValue::MakeInt(16),
         FVioScriptValue::MakeInt(12), FVioScriptValue::MakeInt(14), FVioScriptValue::MakeInt(4)},
        &gen_res));
    CHECK(gen_res.AsInt() >= 12);

    FVioScriptValue commit_res;
    CHECK(VioScriptVM::Get().CallNativeDirect(
        "SetDynamicMeshCollisionFromMesh", dm->GetOwner(), {FVioScriptValue::MakeObject(dm)}, &commit_res));
    CHECK(commit_res.AsBool());

    CHECK(wet_tree->ObjectId == tree_id);
    CHECK(wet_stone->ObjectId == stone_id);
    CHECK(wet_bush->ObjectId == bush_id);
    CHECK(wet_house->ObjectId == house_id);

    CHECK(wet_tree->GetActorLocation().Z >= 86.0);
    CHECK(wet_stone->GetActorLocation().Z >= 14.0);
    CHECK(wet_bush->GetActorLocation().Z >= 20.0);
    CHECK(wet_house->GetActorLocation().Z >= 88.0);
    CHECK(tc->GetActorLocation().Z >= 85.0);
}

// ============================================================================
// Issue #19: Cross-Backend MCP QA Swarm & Composition/Lighting Diff Engine
// ============================================================================
OOOVIO_TEST(Issue19_CrossBackendMcpQaSwarmAndCompositionDiff) {
    const bool has_gpu = ooovio_test::HasLivePlatformGpu();

    auto runFreshCapture = [&](FVioQaSwarmMetrics& out_swarm,
                               FVioCompositionLightingMetrics& out_comp,
                               std::vector<uint8_t>& out_rgba,
                               int& out_w,
                               int& out_h) {
        McpServer srv;
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = has_gpu ? 1280 : 320;
        cfg.height = has_gpu ? 720 : 180;
        CHECK(srv.Initialize(cfg));
        (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

        // Populate deterministic scene actors
        CHECK(!CallMcpRawTextI19(srv, 1, "actor_spawn",
            R"({"kind":"static_mesh","shape":"plane","size_cm":1400,"location":[0,0,0],"color":[0.35,0.55,0.28,1.0]})").empty());
        CHECK(!CallMcpRawTextI19(srv, 2, "actor_spawn",
            R"({"kind":"static_mesh","shape":"box","size_cm":130,"location":[240,0,65],"color":[0.85,0.40,0.20,1.0]})").empty());

        const std::string swarm_json = CallMcpRawTextI19(srv, 3, "qa_run_autonomous_playtest_swarm",
            R"({"world_count":6,"steps_per_world":15,"seed":2026,"max_fall_z_cm":-500})");
        CHECK(ParseQaSwarmJson(swarm_json, out_swarm));

        if (has_gpu) {
            const std::string comp_json = CallMcpRawTextI19(srv, 4, "scene_analyze_composition_and_lighting",
                R"({"render_first":true})");
            CHECK(ParseCompositionLightingJson(comp_json, out_comp));
            CHECK(srv.GetRenderer() && srv.GetRenderer()->ReadbackRGBA8(out_rgba, out_w, out_h));
        }

        srv.Shutdown();
    };

    // 1. Run two independent headless MCP captures and verify deterministic QA swarm + 1280x720 parity
    FVioQaSwarmMetrics swarm_a, swarm_b;
    FVioCompositionLightingMetrics comp_a, comp_b;
    std::vector<uint8_t> rgba_a, rgba_b;
    int rw_a = 0, rh_a = 0, rw_b = 0, rh_b = 0;
    runFreshCapture(swarm_a, comp_a, rgba_a, rw_a, rh_a);
    runFreshCapture(swarm_b, comp_b, rgba_b, rw_b, rh_b);

    CHECK_EQ(swarm_a.worlds_run, 6);
    CHECK_EQ(swarm_a.passed, 6);
    CHECK_EQ(swarm_a.failed, 0);
    CHECK_EQ(swarm_a.swarm_hash.size(), 64u);
    CHECK(swarm_a.swarm_hash == swarm_b.swarm_hash);
    CHECK_EQ(swarm_a.world_hashes.size(), 6u);
    CHECK(swarm_a.world_hashes == swarm_b.world_hashes);

    // 2. Live GPU 1280x720 composition/lighting capture & self-parity diff
    double live_ssim = -1.0;
    if (has_gpu) {
        CHECK_EQ(comp_a.width, 1280);
        CHECK_EQ(comp_a.height, 720);
        CHECK(!comp_a.backend.empty() && comp_a.backend != "none");
        CHECK_EQ(comp_a.frame_blake3.size(), 64u);
        CHECK_EQ(rw_a, rw_b);
        CHECK_EQ(rh_a, rh_b);

        live_ssim = ComputeRgbaSsim(rgba_a.data(), rgba_b.data(), rw_a, rh_a);
        CHECK(live_ssim >= 0.99);
    } else {
        // Synthetic balanced metrics on paravirtual/headless hosts without GPU
        comp_a.backend = "metal3"; comp_a.width = 1280; comp_a.height = 720;
        comp_a.mean_luminance = 0.42; comp_a.luma_stddev = 0.18; comp_a.michelson_contrast = 0.72;
        comp_a.underexposed_pct = 12.0; comp_a.midtone_pct = 82.0; comp_a.highlight_clipped_pct = 6.0;
        comp_a.visible_actors_framed = 2;
        comp_b = comp_a;
        comp_b.backend = "vulkan";
        live_ssim = 0.985;
    }

    const FVioCrossBackendDiffReport pass_rep =
        CompareCrossBackendQaReports(comp_a, comp_b, swarm_a, swarm_b, live_ssim);
    CHECK(pass_rep.report_id.IsValid());
    CHECK(pass_rep.passed);
    CHECK(pass_rep.regressions.empty());
    CHECK(pass_rep.swarm_hash_matched);

    // Verify JSON output serialization
    TSharedPtr<FJsonObject> rep_json;
    CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(pass_rep.ToJson())), rep_json) &&
          rep_json.IsValid());
    bool rep_passed = false;
    CHECK(rep_json->TryGetBoolField(TEXT("passed"), rep_passed) && rep_passed);

    // 3. Regression detection checks (luminance, histogram, SSIM, swarm hash mismatch, swarm failure)
    FVioCompositionLightingMetrics bad_comp = comp_b;
    bad_comp.mean_luminance += 0.25;
    bad_comp.underexposed_pct += 18.0;
    bad_comp.midtone_pct -= 18.0;

    FVioQaSwarmMetrics bad_swarm = swarm_b;
    bad_swarm.failed = 1;
    bad_swarm.failure_reason = "actor_fell_below_max_fall_z_cm";
    bad_swarm.swarm_hash = std::string(64, 'f');

    const FVioCrossBackendDiffReport fail_rep =
        CompareCrossBackendQaReports(comp_a, bad_comp, swarm_a, bad_swarm, 0.75);
    CHECK(!fail_rep.passed);
    CHECK(!fail_rep.swarm_hash_matched);
    CHECK(fail_rep.regressions.size() >= 5u);
}

// ============================================================================
// Issue #19: Live Cross-Backend DX12 vs Vulkan 1.3 vs CUDA Direct Scatter & QA
// ============================================================================
OOOVIO_TEST(Issue19_LiveCrossBackendDx12VulkanCudaScatterAndQaDiff) {
    // 1. Verify deterministic elevation-band scatter 64-hex BLAKE3 hash
    UWorld* scatter_world = NewObject<UWorld>(nullptr, TEXT("Issue19_LiveScatterWorld"));
    UVioDynamicMeshComponent* dm = BuildTestCropoutIsland(scatter_world);
    CHECK(dm != nullptr && dm->bIslandWelded);
    FVioIslandScatterConfig scfg{};
    scfg.seed = 424242ULL;
    scfg.target_building_pads = 4;
    scfg.target_trees = 18;
    scfg.target_stones = 14;
    scfg.target_bushes = 16;
    scfg.town_center_clear_radius_cm = 260.0;
    scfg.town_center_local_xy = FVector2D(0.0, 0.0);
    const std::string ref_scatter_hash =
        UVioDynamicMeshComponent::ComputeScatterLayoutHashHex(dm->GenerateElevationBandScatter(scfg));
    CHECK_EQ(ref_scatter_hash.size(), 64u);

    // 2. Capture live 1280x720 renders & QA swarm across available backends
    struct BackendCapture {
        const char* label = "";
        RHIBackendPreference pref = RHIBackendPreference::Auto;
        bool captured = false;
        std::string scatter_hash;
        FVioQaSwarmMetrics swarm;
        FVioCompositionLightingMetrics comp;
        std::vector<uint8_t> rgba;
        int w = 0;
        int h = 0;
    };

    const bool has_dx12 = QueryDX12DeviceInfo().available;
    const bool has_vk = QueryVulkanDeviceInfo().available;
    const bool has_cuda = QueryCudaDeviceInfo().available;

    std::vector<BackendCapture> targets;
    if (has_dx12) targets.push_back({"dx12", RHIBackendPreference::DirectX12});
    if (has_vk)   targets.push_back({"vulkan", RHIBackendPreference::Vulkan});
    if (has_cuda) targets.push_back({"cuda", RHIBackendPreference::CUDA});

    if (targets.size() < 2u) {
        OOOVIO_SKIP_TEST("Fewer than 2 live GPU backends (DX12/Vulkan/CUDA) available for cross-backend visual diff");
    }

    for (auto& t : targets) {
        // Re-verify deterministic scatter hash per backend session
        t.scatter_hash = UVioDynamicMeshComponent::ComputeScatterLayoutHashHex(dm->GenerateElevationBandScatter(scfg));
        CHECK(t.scatter_hash == ref_scatter_hash);

        McpServer srv;
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.rhi_backend = t.pref;
        if (!srv.Initialize(cfg)) {
            std::printf("  [Issue19] backend=%s failed to initialize, skipping\n", t.label);
            continue;
        }
        (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

        CHECK(!CallMcpRawTextI19(srv, 1, "actor_spawn",
            R"({"kind":"static_mesh","shape":"plane","size_cm":1400,"location":[0,0,0],"color":[0.35,0.55,0.28,1.0]})").empty());
        CHECK(!CallMcpRawTextI19(srv, 2, "actor_spawn",
            R"({"kind":"static_mesh","shape":"box","size_cm":130,"location":[240,0,65],"color":[0.85,0.40,0.20,1.0]})").empty());

        const std::string swarm_json = CallMcpRawTextI19(srv, 3, "qa_run_autonomous_playtest_swarm",
            R"({"world_count":6,"steps_per_world":15,"seed":2026,"max_fall_z_cm":-500})");
        CHECK(ParseQaSwarmJson(swarm_json, t.swarm));
        CHECK_EQ(t.swarm.worlds_run, 6);
        CHECK_EQ(t.swarm.passed, 6);
        CHECK_EQ(t.swarm.failed, 0);
        CHECK_EQ(t.swarm.swarm_hash.size(), 64u);

        const std::string comp_json = CallMcpRawTextI19(srv, 4, "scene_analyze_composition_and_lighting",
            R"({"render_first":true})");
        CHECK(ParseCompositionLightingJson(comp_json, t.comp));
        CHECK_EQ(t.comp.width, 1280);
        CHECK_EQ(t.comp.height, 720);
        CHECK(srv.GetRenderer() && srv.GetRenderer()->ReadbackRGBA8(t.rgba, t.w, t.h));
        CHECK_EQ(t.w, 1280);
        CHECK_EQ(t.h, 720);
        t.captured = true;
        std::printf("  [Issue19] captured %s (%s) %dx%d luma=%.3f swarm=%s\n",
                    t.label, t.comp.backend.c_str(), t.w, t.h,
                    t.comp.mean_luminance, t.swarm.swarm_hash.substr(0, 12).c_str());
        srv.Shutdown();
    }

    // Collect valid captures and compare against the first baseline (DX12 when available)
    std::vector<const BackendCapture*> valid;
    for (const auto& t : targets) {
        if (t.captured) valid.push_back(&t);
    }
    CHECK(valid.size() >= 2u);
    const BackendCapture* base = valid[0];
    for (size_t i = 1; i < valid.size(); ++i) {
        const BackendCapture* cand = valid[i];
        CHECK(base->scatter_hash == cand->scatter_hash);
        CHECK(base->swarm.swarm_hash == cand->swarm.swarm_hash);

        const FVioVisualDiffMetrics diff = ComputeImageVisualDiff(
            base->rgba.data(), cand->rgba.data(), base->w, base->h);
        std::printf("  [Issue19 Diff] %s vs %s: ssim=%.4f psnr=%.2fdB mae=%.4f max_delta=%u valid=%d\n",
                    base->label, cand->label, diff.ssim, diff.psnr_db, diff.mae, diff.max_delta,
                    diff.valid ? 1 : 0);
        CHECK(diff.valid);
        CHECK(diff.ssim > 0.55);
    }
}
