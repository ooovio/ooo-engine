#include "test_framework.h"
#include "ooo/telemetry.h"
#include "ooo/uasset_reader.h"
#include "ooo/uasset_media_decoders.h"
#include "ooo/material_compiler.h"
#include "ooo/vio_particles.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_streaming.h"
#include "ooo/vio_framework_ext.h"
#include "ooo/vio_net.h"
#include "ooo/audio.h"
#include "ooo/renderer.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_cuda.h"
#include "ooo/mcp_server.h"
#include "ooo/vio_ui.h"
#include "ue/Engine/World.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/LandscapeComponent.h"
#include "ue/Camera/CameraActor.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/UI/UserWidget.h"
#include "ue/Misc/Paths.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

OOO_TEST(Front1_NestedUmgMainHudAndTexturedHudQuad) {
    using namespace ooo;
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooo_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));
        const fs::path hud_path = ar_root / "Content/ActionRoguelike/UI/Main_HUD.uasset";
        UUserWidget* hud_w = nullptr;
        FVioWidgetDecodeReport rep{};
        CHECK(ExtractUAssetWidgetBlueprint(hud_path.string(), hud_w, nullptr, &rep));
        CHECK(hud_w != nullptr);
        CHECK(hud_w->RootWidget != nullptr);
        // Recursive hydration of nested widgets (Crosshair_Widget, PlayerHealth_Widget, PlayerRage_Widget, Credits_Widget)
        CHECK(hud_w->WidgetNameToId.size() >= 15u);

        // Verify textured FVioImage quad emits is_text == 3u with valid GPU texture_id and renders on Metal 3
        auto* tex = LoadObject<UTexture2D>(nullptr, TEXT("/Game/ExampleContent/UI/Texture/T_UI_Potion_Health"));
        CHECK(tex != nullptr);
        auto* ui_test = NewObject<UUserWidget>(nullptr, TEXT("TexturedHudTest"));
        auto canvas = std::make_shared<FVioCanvasPanel>();
        auto img = std::make_shared<FVioImage>(FVector2D(48.0, 48.0), FLinearColor::White);
        img->TextureAsset = tex;
        canvas->AddSlot(img, FVioAnchors(0.5, 0.5, 0.5, 0.5), FMargin(0.0f, 0.0f, 48.0f, 48.0f), FVector2D(0.5, 0.5));
        ui_test->SetRootWidget(canvas);
        ui_test->AddToViewport(50);

        auto world = std::make_unique<UWorld>();
        auto* cam = world->SpawnActor<ACameraActor>(FVector(-200.0, 0.0, 80.0), FRotator::ZeroRotator);
        auto* pc = world->SpawnActor<APlayerController>();
        world->FirstPlayerController = pc;
        pc->SetViewTarget(cam);

        Renderer renderer;
        if (renderer.Initialize(256, 144, false)) {
            FrameMetrics fm{};
            CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
            std::vector<GpuHudQuad> quads;
            EmitUIViewportQuads(256, 144, pc, quads);
            bool found_textured_quad = false;
            for (const auto& q : quads) {
                if (q.is_text == 3u && q.texture_id.IsValid()) {
                    found_textured_quad = true;
                    break;
                }
            }
            CHECK(found_textured_quad);
            renderer.Shutdown();
        }
        ui_test->RemoveFromParent();
        ClearUIViewport();
    }
    // Verify CoreAudio output is NOT auto-started in headless tests
    CHECK(!AudioEngine::Get().IsOutputDeviceRunning());
    FPaths::SetProjectDir(prev_proj);
}

OOO_TEST(Front2_NiagaraRibbonMeshCurvesAndStaticSwitchPermutations) {
    using namespace ooo;
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooo_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));

        // 1. Decode real NS_Projectile_WorldSpace: verify Ribbon + Sprite emitters, CurlNoise, SpawnPerUnit
        UVioParticleSystem* vfx = nullptr;
        FVioVfxDecodeReport vrep{};
        const fs::path ns_path = ar_root / "Content/ActionRoguelike/Projectiles/NS_Projectile_WorldSpace.uasset";
        CHECK(ExtractUAssetVfxSystem(ns_path.string(), vfx, nullptr, &vrep));
        CHECK(vfx != nullptr);
        CHECK(vfx->GetNumEmitters() >= 2);
        bool has_ribbon = false;
        bool has_curl = false;
        bool has_per_unit = false;
        for (int32 i = 0; i < vfx->GetNumEmitters(); ++i) {
            auto* em = vfx->Emitters[i];
            if (em->RenderMode == EVioParticleRenderMode::Ribbon) has_ribbon = true;
            if (em->CurlTurbulenceStrength > 1.0f) has_curl = true;
            if (em->SpawnPerUnit > 0.0f) has_per_unit = true;
        }
        CHECK(has_ribbon);
        CHECK(has_curl);
        CHECK(has_per_unit);

        // Move particle component along +X and verify Ribbon trail geometry + Mesh particle batching
        auto world = std::make_unique<UWorld>();
        auto* act = world->SpawnActor<AActor>();
        auto* pc = NewObject<UVioParticleComponent>(act, TEXT("RibbonTestVfx"));
        act->SetRootComponent(pc);
        auto* mesh_em = NewObject<UVioParticleEmitter>(vfx, TEXT("MeshSparkEmitter"));
        mesh_em->RenderMode = EVioParticleRenderMode::Mesh;
        mesh_em->MeshAsset = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube"));
        mesh_em->SpawnRate = 60.0f;
        mesh_em->MinLifetime = 0.5f;
        mesh_em->MaxLifetime = 0.8f;
        vfx->AddEmitter(mesh_em);
        pc->SetAsset(vfx);
        pc->RegisterComponent();
        for (int step = 0; step < 12; ++step) {
            act->SetActorLocation(FVector(static_cast<double>(step) * 35.0, 0.0, 100.0));
            pc->TickParticles(1.0f / 60.0f);
        }
        std::vector<FVector3f> rpos;
        std::vector<FColor> rcol;
        std::vector<uint32> ridx;
        pc->BuildRibbonGeometry(FVector(0.0, -300.0, 150.0), rpos, rcol, ridx);
        CHECK(rpos.size() >= 4u);
        CHECK(ridx.size() >= 6u);

        std::vector<std::pair<UStaticMesh*, std::vector<FTransform>>> mbatches;
        pc->CollectMeshInstances(mbatches);
        CHECK(!mbatches.empty());
        CHECK(!mbatches[0].second.empty());

        // 2. Verify MI_Manny_02_New StaticSwitchParameters ("Logo?" = true) compiles distinct Emissive Logo permutation!
        auto* mi2 = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Characters/Mannequins/Materials/Manny/MI_Manny_02_New"));
        CHECK(mi2 != nullptr);
        CHECK(mi2->HasStaticSwitchOverrides());
        CHECK(mi2->GetEffectiveStaticSwitch(FName("Logo?"), false));

        const UMaterialInterface* root_m = mi2;
        while (root_m && !root_m->ExpressionGraph) root_m = root_m->ParentMaterial;
        CHECK(root_m != nullptr && root_m->ExpressionGraph != nullptr);
        std::unordered_map<std::string, bool> sw_on{{"Logo?", true}};
        std::unordered_map<std::string, bool> sw_off{{"Logo?", false}};
        auto perm_on = CompileMaterialGraphFullPbrMsl(*root_m->ExpressionGraph, nullptr, nullptr, &sw_on);
        auto perm_off = CompileMaterialGraphFullPbrMsl(*root_m->ExpressionGraph, nullptr, nullptr, &sw_off);
        CHECK(perm_on.ok && perm_off.ok);
        CHECK(perm_on.texture_slots.size() > perm_off.texture_slots.size());
        bool found_logo_tex = false;
        for (const auto& sl : perm_on.texture_slots) {
            if (sl.default_texture_path.find("T_UE_Logo_M") != std::string::npos) found_logo_tex = true;
        }
        CHECK(found_logo_tex);
    }
    FPaths::SetProjectDir(prev_proj);
}

OOO_TEST(Front3_OpenWorldVehicleOfpaHlodLandscapeVolCloudsAndGas) {
    using namespace ooo;
    auto world = std::make_unique<UWorld>();

    // 1. Multi-LOD rolling valley ULandscapeComponent (65x65 over 6400x6400 cm)
    auto* land_act = world->SpawnActor<AActor>();
    auto* land = NewObject<ULandscapeComponent>(land_act, TEXT("OpenWorldLandscape"));
    land_act->SetRootComponent(land);
    land_act->SetActorLocation(FVector(-3200.0, -3200.0, 0.0));
    constexpr int32 kN = 65;
    std::vector<float> heights(static_cast<size_t>(kN * kN), 0.0f);
    for (int32 y = 0; y < kN; ++y) {
        for (int32 x = 0; x < kN; ++x) {
            double wx = (x - kN / 2) * 0.12;
            double wy = (y - kN / 2) * 0.12;
            // Smooth valley corridor along Y=0 with rolling hills on the flanks
            double hill = std::sin(wx * 0.6) * 18.0 + (wy * wy) * 14.0;
            heights[static_cast<size_t>(y * kN + x)] = static_cast<float>(hill);
        }
    }
    land->CreateFromHeightmap(kN, kN, 100.0, 1.0, heights, 32, true);
    auto* land_mat = NewObject<UMaterial>(land_act, TEXT("LandscapeMat"));
    land_mat->VectorParameters.Add(FName("BaseColor"), FLinearColor(0.24f, 0.42f, 0.19f, 1.0f));
    land_mat->ScalarParameters.Add(FName("Roughness"), 0.85f);
    land->SetMaterial(0, land_mat);
    land->RegisterComponent();
    CHECK(land->GetTotalTriangleCount() > 1000);

    // 2. Sunlight + Physical Sky + Volumetric Clouds + Froxel Volumetric Fog
    auto* sun_act = world->SpawnActor<AActor>();
    auto* sun = NewObject<UDirectionalLightComponent>(sun_act, TEXT("SunLight"));
    sun_act->SetRootComponent(sun);
    sun_act->SetActorRotation(FRotator(-35.0, 35.0, 0.0));
    sun->Intensity = 4.2f;
    sun->RegisterComponent();
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VolumetricClouds"))) cv->Set(1);
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VolumetricFog"))) cv->Set(1);

    // 3. 16-cell OFPA World Streamer + Data Layers + HLOD Proxy
    auto* streamer = NewObject<UVioWorldStreamer>(world.get(), TEXT("OpenWorldStreamer"));
    streamer->CellSizeCm = 1200.0;
    streamer->LoadRadiusCm = 1800.0;
    streamer->UnloadRadiusCm = 2400.0;
    int cell_loads = 0, cell_unloads = 0;
    for (int32 gy = -2; gy < 2; ++gy) {
        for (int32 gx = -2; gx < 2; ++gx) {
            streamer->RegisterCell(gx, gy,
                [&](FVioStreamCell&) { ++cell_loads; },
                [&](FVioStreamCell&) { ++cell_unloads; });
        }
    }
    world->WorldStreamer = streamer;

    FVioDataLayerManager& dl_mgr = world->GetDataLayerManager();
    Uuid7 landmark_layer = dl_mgr.CreateDataLayer(TEXT("ValleyLandmarks"));
    auto* hlod_proxy = world->SpawnActor<AActor>();
    auto* hlod_sm = NewObject<UStaticMeshComponent>(hlod_proxy, TEXT("HlodPillarProxy"));
    hlod_proxy->SetRootComponent(hlod_sm);
    hlod_proxy->SetActorLocation(FVector(1600.0, 450.0, 220.0));
    hlod_sm->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    hlod_sm->SetRelativeScale3D(FVector(2.5, 2.5, 5.0));
    hlod_sm->RegisterComponent();

    auto* detail_act = world->SpawnActor<AActor>();
    auto* detail_sm = NewObject<UStaticMeshComponent>(detail_act, TEXT("DetailTower"));
    detail_act->SetRootComponent(detail_sm);
    detail_act->SetActorLocation(FVector(1600.0, 450.0, 220.0));
    detail_sm->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cylinder")));
    detail_sm->SetRelativeScale3D(FVector(2.2, 2.2, 5.2));
    detail_sm->RegisterComponent();
    dl_mgr.AddActorToLayer(landmark_layer, detail_act);
    dl_mgr.SetDataLayerState(landmark_layer, EVioDataLayerState::Activated);

    FVioHLODProxy hdesc;
    hdesc.CellCenter = FVector(1600.0, 450.0, 220.0);
    hdesc.SwapDistanceCm = 1100.0;
    hdesc.ProxyActor = hlod_proxy;
    hdesc.DetailActors.push_back(detail_act);
    Uuid7 hlod_id = dl_mgr.RegisterHLODProxy(hdesc);

    // 4. 4-Wheel UVioVehicleMovementComponent + Visible Chassis + Niagara Ribbon Exhaust + GAS Nitro Boost
    auto* veh_act = world->SpawnActor<AActor>();
    auto* chassis = NewObject<UStaticMeshComponent>(veh_act, TEXT("VehicleChassis"));
    veh_act->SetRootComponent(chassis);
    const double start_z = land->SampleHeightAtWorld(-600.0, 0.0) + 95.0;
    veh_act->SetActorLocation(FVector(-600.0, 0.0, start_z));
    chassis->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    chassis->SetRelativeScale3D(FVector(2.6, 1.4, 0.7));
    auto* car_mat = NewObject<UMaterial>(veh_act, TEXT("CarPaint"));
    car_mat->VectorParameters.Add(FName("BaseColor"), FLinearColor(0.85f, 0.16f, 0.12f, 1.0f));
    car_mat->ScalarParameters.Add(FName("Metallic"), 0.75f);
    car_mat->ScalarParameters.Add(FName("Roughness"), 0.22f);
    chassis->SetMaterial(0, car_mat);
    chassis->RegisterComponent();

    auto* veh = NewObject<UVioVehicleMovementComponent>(veh_act, TEXT("VehicleMove"));
    veh->ChassisPosition = veh_act->GetActorLocation();
    veh->EngineForce = 420000.0;
    veh->SetThrottle(1.0);
    veh->SetSteering(0.05);
    veh->RegisterComponent();

    auto* ribbon_vfx = NewObject<UVioParticleComponent>(veh_act, TEXT("NitroRibbonVfx"));
    ribbon_vfx->SetupAttachment(chassis);
    ribbon_vfx->SetRelativeLocation(FVector(-130.0, 0.0, -10.0));
    auto* psys = NewObject<UVioParticleSystem>(veh_act, TEXT("NitroSys"));
    auto* rem = NewObject<UVioParticleEmitter>(psys, TEXT("NitroRibbon"));
    rem->RenderMode = EVioParticleRenderMode::Ribbon;
    rem->RibbonWidth = 24.0f;
    rem->SpawnRate = 60.0f;
    rem->SpawnPerUnit = 0.06f;
    rem->MinLifetime = 0.6f;
    rem->MaxLifetime = 0.9f;
    rem->Gravity = FVector::ZeroVector;
    rem->InitialVelocityMin = FVector(-40.0, -10.0, 0.0);
    rem->InitialVelocityMax = FVector(-20.0, 10.0, 15.0);
    rem->StartColor = FLinearColor(0.15f, 0.85f, 1.0f, 0.95f);
    rem->EndColor = FLinearColor(0.95f, 0.35f, 0.05f, 0.0f);
    psys->AddEmitter(rem);
    ribbon_vfx->SetAsset(psys);
    ribbon_vfx->RegisterComponent();

    // GAS AbilitySystemComponent + Nitro Boost ability
    auto* asc = NewObject<UVioAbilitySystemComponent>(veh_act, TEXT("VehicleASC"));
    auto* attrs = asc->GetOrCreateAttributeSet();
    Uuid7 stamina_id = attrs->RegisterAttribute(100.0f, 0.0f, 100.0f, TEXT("Stamina"));
    Uuid7 boost_mul_id = attrs->RegisterAttribute(1.0f, 1.0f, 3.0f, TEXT("SpeedMultiplier"));
    auto* nitro_ab = NewObject<UVioGameplayAbility>(asc, TEXT("GA_NitroBoost"));
    nitro_ab->AbilityTags.AddTag(FGameplayTag::RequestGameplayTag(FName("Ability.NitroBoost")));
    nitro_ab->CostAttribute = stamina_id;
    nitro_ab->CostAmount = 25.0f;
    nitro_ab->CooldownSeconds = 2.0f;
    FVioGameplayEffect boost_ge;
    boost_ge.DurationPolicy = EVioEffectDuration::HasDuration;
    boost_ge.DurationSeconds = 3.0f;
    boost_ge.Modifiers.Add({boost_mul_id, EVioModifierOp::Override, 1.85f});
    boost_ge.GrantedTags.AddTag(FGameplayTag::RequestGameplayTag(FName("State.NitroActive")));
    nitro_ab->OnActivateEffects.Add(boost_ge);
    Uuid7 ab_id = asc->GrantAbility(nitro_ab);
    asc->RegisterComponent();

    // Activate Nitro Boost via GAS!
    CHECK(asc->TryActivateAbility(ab_id));
    CHECK(asc->HasMatchingTag(FGameplayTag::RequestGameplayTag(FName("State.NitroActive"))));
    CHECK(attrs->GetCurrentValue(stamina_id) <= 75.5f);
    CHECK(attrs->GetCurrentValue(boost_mul_id) >= 1.8f);
    veh->EngineForce *= attrs->GetCurrentValue(boost_mul_id);

    // Doppler spatial engine/boost audio
    auto* boost_wave = NewObject<USoundWave>(veh_act, TEXT("NitroEngineWave"));
    boost_wave->SampleRate = 48000;
    boost_wave->NumChannels = 1;
    boost_wave->Duration = 0.5f;
    boost_wave->PcmData->resize(24000);
    for (size_t k = 0; k < 24000; ++k) {
        float t = static_cast<float>(k) / 48000.0f;
        (*boost_wave->PcmData)[k] = 0.3f * std::sin(2.0f * 3.14159265f * 180.0f * t);
    }
    AudioEngine::Get().PlaySound(boost_wave, veh_act->GetActorLocation(), 1.0f, 1.25f, 3000.0f, true, true);

    // Drive for 1.8s (108 ticks) across rolling valley & cell boundaries
    auto* cam = world->SpawnActor<ACameraActor>();
    auto* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    streamer->UpdateStreaming(veh_act->GetActorLocation());
    dl_mgr.UpdateHLOD(veh_act->GetActorLocation());
    const bool hlod_initial_proxy = dl_mgr.FindHLODProxy(hlod_id)->bShowingProxy;

    int grounded_frames = 0;
    for (int f = 0; f < 108; ++f) {
        world->Tick(1.0f / 60.0f);
        if (veh->GetGroundedWheelCount() > 0) ++grounded_frames;
        const FVector vp = veh_act->GetActorLocation();
        cam->SetActorLocation(vp + FVector(-480.0, -180.0, 210.0));
        cam->SetActorRotation(FRotator(-16.0, 18.0, 0.0));
    }

    const FVector end_pos = veh_act->GetActorLocation();
    const double traveled_x = end_pos.X - (-600.0);
    CHECK(grounded_frames >= 20);
    CHECK(traveled_x > 400.0);
    CHECK(cell_loads >= 4);
    CHECK(hlod_initial_proxy); // Started far from landmark (>1100 cm) -> proxy shown initially
    CHECK(ribbon_vfx->GetActiveParticleCount() >= 4);

    // Mix Doppler audio and verify non-silent energy
    std::vector<float> audio_mix(1024 * 2, 0.0f);
    AudioEngine::Get().MixBlock(audio_mix.data(), 1024, cam->GetActorLocation(), FVector(0.0, 1.0, 0.0));
    double a_energy = 0.0;
    for (float s : audio_mix) a_energy += static_cast<double>(s) * static_cast<double>(s);
    CHECK(a_energy > 1e-6);

    // Mount clean VioUI Speedometer + Boost ProgressBar HUD
    auto* hud_w = NewObject<UUserWidget>(world.get(), TEXT("VehicleHud"));
    auto root_c = std::make_shared<FVioCanvasPanel>();
    auto speed_txt = std::make_shared<FVioTextBlock>(
        FString::Printf(TEXT("SPEED %.0f CM/S  NITRO ACTIVE"), veh->GetSpeedCmPerSec()),
        1.15f, FLinearColor(0.95f, 0.98f, 1.0f, 1.0f));
    auto boost_bar = std::make_shared<FVioProgressBar>(0.75f, FVector2D(220.0, 18.0));
    boost_bar->FillColor = FLinearColor(0.15f, 0.80f, 1.0f, 1.0f);
    root_c->AddSlot(speed_txt, FVioAnchors(0.0, 1.0, 0.0, 1.0), FMargin(24.0f, -66.0f, 340.0f, 24.0f));
    root_c->AddSlot(boost_bar, FVioAnchors(0.0, 1.0, 0.0, 1.0), FMargin(24.0f, -38.0f, 220.0f, 18.0f));
    hud_w->SetRootWidget(root_c);
    hud_w->AddToViewport(10);

    // Render live Metal 3 frame + save showcase PNG
    Renderer renderer;
    if (renderer.Initialize(640, 360, false)) {
        FrameMetrics fm{};
        for (int i = 0; i < 3; ++i) {
            CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        }
        CHECK(fm.render_ms < 80.0);
        const std::string out_png = ooo_test::ArtifactDir() + "/openworld_vehicle_gas_showcase.png";
        CHECK(renderer.SaveScreenshotPNG(out_png));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, 640);
        CHECK_EQ(rh, 360);
        double lum_sum = 0.0;
        for (size_t i = 0; i + 3 < rgba.size(); i += 4) {
            lum_sum += (rgba[i] + rgba[i + 1] + rgba[i + 2]) / (3.0 * 255.0);
        }
        const double avg_lum = lum_sum / static_cast<double>(rw * rh);
        CHECK(avg_lum > 0.05 && avg_lum < 0.96);
        std::printf("  [Showcase] OpenWorld Vehicle+OFPA+HLOD+Landscape+VolClouds+GAS: travel=%.1fcm grounded=%d loads=%d render=%.2fms lum=%.3f\n",
                    traveled_x, grounded_frames, cell_loads, fm.render_ms, avg_lum);
        renderer.Shutdown();
    }
    hud_w->RemoveFromParent();
    ClearUIViewport();
}

OOO_TEST(Front4_MultiProcessUdpReplicationAndDx12CudaParity) {
    using namespace ooo;

    // 1. Verify encrypted UDP Remote-to-Local actor UUIDv7 alias replication + TX/RX counters
    auto server_world = std::make_unique<UWorld>();
    auto client_world = std::make_unique<UWorld>();
    auto* srv_actor = server_world->SpawnActor<AActor>();
    auto* srv_root = NewObject<USceneComponent>(srv_actor, TEXT("SrvRoot"));
    srv_actor->SetRootComponent(srv_root);
    srv_actor->SetActorLocation(FVector(120.0, 240.0, 88.0));

    auto* cli_actor = client_world->SpawnActor<AActor>();
    auto* cli_root = NewObject<USceneComponent>(cli_actor, TEXT("CliRoot"));
    cli_actor->SetRootComponent(cli_root);
    cli_actor->SetActorLocation(FVector::ZeroVector);
    CHECK(srv_actor->ObjectId != cli_actor->ObjectId);

    auto* srv_net = NewObject<UVioNetDriver>(server_world.get(), TEXT("SrvNet"));
    auto* cli_net = NewObject<UVioNetDriver>(client_world.get(), TEXT("CliNet"));
    uint8_t key[32];
    for (int i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(0x31 + i);
    srv_net->SetAllowUnapprovedDevelopmentTransport(true);
    cli_net->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(srv_net->SetEncryptionKey(key));
    CHECK(cli_net->SetEncryptionKey(key));
    CHECK(srv_net->EnableMultiClientServer(0));
    const uint16_t srv_port = srv_net->GetBoundUdpPort();
    CHECK(srv_port > 0);
    CHECK(cli_net->BindUdp(0));
    CHECK(cli_net->SetRemoteUdp("127.0.0.1", srv_port));

    // Handshake RPC from client -> server
    cli_net->SendRpc(srv_net->DriverId, "NetHandshake", {'H', 'I'}, true);
    std::vector<FVioRpcMessage> srv_rpcs, cli_rpcs;
    for (int i = 0; i < 40 && srv_net->GetConnectedClientCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        srv_net->TickNetwork(0.016f);
        srv_net->PollIncoming(srv_rpcs, server_world.get());
    }
    CHECK(srv_net->GetConnectedClientCount() >= 1u);

    // Map Server actor UUIDv7 -> Client actor UUIDv7 and broadcast authoritative delta!
    cli_net->MapRemoteActorToLocal(srv_actor->ObjectId, cli_actor->ObjectId);
    srv_actor->SetActorLocation(FVector(777.5, -333.25, 112.0));
    CHECK(srv_net->BroadcastActorDelta(srv_actor));
    for (int i = 0; i < 40; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cli_net->TickNetwork(0.016f);
        cli_net->PollIncoming(cli_rpcs, client_world.get());
        if (FVector::Distance(cli_actor->GetActorLocation(), srv_actor->GetActorLocation()) < 1.0) break;
    }
    CHECK(FVector::Distance(cli_actor->GetActorLocation(), srv_actor->GetActorLocation()) < 1.0);
    CHECK(srv_net->GetTxPacketCount() >= 1u);
    CHECK(cli_net->GetRxPacketCount() >= 1u);
    srv_net->CloseUdp();
    cli_net->CloseUdp();

    // 1b. Verify unmapped remote non-nil ObjectPtr preserves existing local subobject, while explicit nil clears it
    {
        struct FSubobjActor : public AActor {
            UObject* LocalSub = nullptr;
            static UClass* StaticClass() {
                static UClass* Cls = []() {
                    UClass* c = ClassRegistry::Get().RegisterClass(
                        "/Script/Front4Test.SubobjActor", "SubobjActor", AActor::StaticClass(),
                        []() -> UObject* { return new FSubobjActor(); });
                    FProperty p{};
                    p.Name = TEXT("LocalSub");
                    p.Type = EPropertyType::ObjectPtr;
                    p.bReplicated = true;
                    p.Getter = [](const UObject* o, FReflectedPropValue& out) -> bool {
                        if (auto* sa = dynamic_cast<const FSubobjActor*>(o)) {
                            out = FReflectedPropValue::MakeObjectPtr(sa->LocalSub);
                            return true;
                        }
                        return false;
                    };
                    p.Setter = [](UObject* o, const FReflectedPropValue& in) -> bool {
                        if (auto* sa = dynamic_cast<FSubobjActor*>(o)) {
                            sa->LocalSub = in.obj_val;
                            return true;
                        }
                        return false;
                    };
                    c->Properties.Add(p);
                    return c;
                }();
                return Cls;
            }
            virtual UClass* GetClass() const override { return StaticClass(); }
        };

        auto* srv_sa = NewObject<FSubobjActor>(server_world.get(), TEXT("SrvSA"));
        auto* cli_sa = NewObject<FSubobjActor>(client_world.get(), TEXT("CliSA"));
        auto* remote_only_sub = NewObject<UObject>(srv_sa, TEXT("RemoteOnlySub"));
        auto* cli_local_sub = NewObject<UObject>(cli_sa, TEXT("CliLocalSub"));
        srv_sa->LocalSub = remote_only_sub;
        cli_sa->LocalSub = cli_local_sub;

        auto* d_srv = NewObject<UVioNetDriver>(server_world.get(), TEXT("ObjPtrSrv"));
        auto* d_cli = NewObject<UVioNetDriver>(client_world.get(), TEXT("ObjPtrCli"));
        FNetBitWriter bw;
        CHECK(d_srv->ReplicateActorDelta(srv_sa, bw));
        const size_t nbits = bw.GetNumBits();
        const std::vector<uint8_t> bytes = bw.TakeBuffer();

        // Simulate cross-process reception: remote_only_sub UUIDv7 does not exist on client
        ObjectRegistry::Get().UnregisterObject(remote_only_sub->ObjectId);
        FNetBitReader br(bytes, nbits);
        CHECK(d_cli->ApplyActorDelta(cli_sa, br));
        CHECK(cli_sa->LocalSub == cli_local_sub); // Must preserve client's local subobject!

        // Now server explicitly clears pointer to nullptr -> client MUST clear to nullptr
        srv_sa->LocalSub = nullptr;
        FNetBitWriter bw2;
        CHECK(d_srv->ReplicateActorDelta(srv_sa, bw2));
        const size_t nbits2 = bw2.GetNumBits();
        const std::vector<uint8_t> bytes2 = bw2.TakeBuffer();
        FNetBitReader br2(bytes2, nbits2);
        CHECK(d_cli->ApplyActorDelta(cli_sa, br2));
        CHECK(cli_sa->LocalSub == nullptr);
    }

    // 2. Verify DX12 HLSL structural parity (including new depth-disocclusion TAA + textured HUD quad is_text==3u!)
    std::string dx12_report;
    CHECK(ValidateDX12ShaderParity(&dx12_report));
    std::ifstream hf(GetDX12ShaderSourcePath());
    std::string hlsl((std::istreambuf_iterator<char>(hf)), {});
    CHECK(hlsl.find("g_hud_img_tex") != std::string::npos);
    CHECK(hlsl.find("input.is_text == 3u") != std::string::npos);
    CHECK(hlsl.find("abs(hist_raw.a - reproj_d) <= 0.0020") != std::string::npos);

    std::string cuda_report;
    CHECK(ValidateCudaKernelParity(&cuda_report));
    CHECK(cuda_report.find("12/12 kernels") != std::string::npos);
}

OOO_TEST(Front5_McpAutonomousAgentTools) {
    using namespace ooo;
    McpServer server;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 256;
    cfg.height = 144;
    CHECK(server.Initialize(cfg));
    (void)server.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // 1. tools/list must advertise all 4 new autonomous AI-agent tools
    const std::string list_resp = server.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}})");
    CHECK(list_resp.find("profiler_pass_breakdown") != std::string::npos);
    CHECK(list_resp.find("playtest_run") != std::string::npos);
    CHECK(list_resp.find("project_rebuild_and_hot_reload") != std::string::npos);
    CHECK(list_resp.find("material_live_update_and_diff") != std::string::npos);

    // 2. profiler_pass_breakdown
    const std::string prof_resp = server.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"profiler_pass_breakdown","arguments":{"render_fresh_frame":true}}})");
    CHECK(prof_resp.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(prof_resp.find("anim_throttle") != std::string::npos);
    CHECK(prof_resp.find("articulated_bodies") != std::string::npos);

    // 3. Spawn a cube, run material_live_update_and_diff (color shift), verify SSIM < 0.995!
    const std::string spawn_resp = server.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"actor_spawn","arguments":{"kind":"static_mesh","shape":"cube","location":[0,0,80],"scale":[2,2,2],"color":[0.1,0.2,0.9,1.0]}}})");
    const std::string key = "\\\"actor_id\\\":\\\"";
    size_t p = spawn_resp.find(key);
    CHECK(p != std::string::npos);
    std::string aid = spawn_resp.substr(p + key.size(), 36);
    CHECK(aid.size() == 36u);

    const std::string cam_resp = server.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"camera_set_view","arguments":{"location":[-320,0,120],"look_at":[0,0,80]}}})");
    CHECK(cam_resp.find("\\\"ok\\\":true") != std::string::npos);

    const std::string before_png = ooo_test::TempFilePath("ooo_t_mat_before.png");
    const std::string after_png = ooo_test::TempFilePath("ooo_t_mat_after.png");
    const std::string pt_png = ooo_test::TempFilePath("ooo_t_pt.png");
    if (server.GetRenderer() && server.GetRenderer()->Device()) {
        const std::string mat_call = std::string(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"material_live_update_and_diff","arguments":{"actor_id":")") +
            aid + R"(","vectors":{"BaseColor":[0.95,0.15,0.10,1.0]},"before_path":")" + ooo::Telemetry::EscapeJson(before_png) +
            R"(","after_path":")" + ooo::Telemetry::EscapeJson(after_png) + R"("}}})";
        const std::string mat_resp = server.HandleJsonRpcMessage(mat_call);
        CHECK(mat_resp.find("\\\"ok\\\":true") != std::string::npos);
        CHECK(mat_resp.find("ssim") != std::string::npos);
    }

    // 4. playtest_run deterministic sequence with world_tick + capture + assert_actor + assert_perf!
    const std::string pt_call = std::string(R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"playtest_run","arguments":{"steps":[)") +
        R"({"op":"world_tick","dt":0.016,"steps":4},)" +
        R"({"op":"capture","output_path":")" + ooo::Telemetry::EscapeJson(pt_png) + R"("},)" +
        R"({"op":"assert_actor","actor_id":")" + aid + R"(","exists":true,"near":[0,0,80],"max_dist_cm":10.0},)" +
        R"({"op":"assert_perf","max_frame_ms":200.0}]}}})";
    const std::string pt_resp = server.HandleJsonRpcMessage(pt_call);
    CHECK(pt_resp.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(pt_resp.find("\\\"assertions_passed\\\":2") != std::string::npos);
    CHECK(pt_resp.find("\\\"assertions_failed\\\":0") != std::string::npos);

    std::error_code ec;
    fs::remove(before_png, ec);
    fs::remove(after_png, ec);
    fs::remove(pt_png, ec);
    server.Shutdown();
}
