#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uasset_physics.h"
#include "ooovio/uasset_media_decoders.h"
#include "ooovio/material_compiler.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/audio.h"
#include "ooovio/vio_audio_ext.h"
#include "ooovio/renderer.h"
#include "ue/Engine/World.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/GameplayStatics.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Camera/CameraActor.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/PhysicsEngine/RadialForceComponent.h"
#include "ue/Blueprint/UserWidget.h"
#include "ue/Misc/Paths.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(Visual_MannyMraChannelMasksAndLinearNormalSampling) {
    using namespace ooovio;
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooovio_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));
        ParsedUAsset mm;
        const fs::path mp = ar_root / "Content/Characters/Mannequins/Materials/M_Mannequin.uasset";
        CHECK(LoadUAssetFile(mp.string(), mm, true, nullptr));
        CHECK(mm.has_material && mm.material.has_expression_graph);

        FCompiledMaterialShader comp = CompileMaterialGraph(mm.material.graph, EShaderTargetLang::MetalMSL);
        CHECK(comp.ok);
        // Base Texture (albedo_tex) stays sRGB -> linear
        CHECK(comp.source.find("VioSrgbToLinear4(albedo_tex.sample") != std::string::npos);
        // MRA (mat_tex_1) and BNormal (mat_tex_2) are non-color linear textures: MUST NOT be gamma-decoded!
        CHECK(comp.source.find("VioSrgbToLinear4(mat_tex_1.sample") == std::string::npos);
        CHECK(comp.source.find("VioSrgbToLinear4(mat_tex_2.sample") == std::string::npos);
        CHECK(comp.source.find("mat_tex_1.sample(mat_sampler") != std::string::npos);
        CHECK(comp.source.find("mat_tex_2.sample(mat_sampler") != std::string::npos);

        // NamedReroute channel preservation: Metallic uses R (.x), Roughness uses G (.y), AO uses B (.z)!
        CHECK(comp.source.find(".y") != std::string::npos);
        CHECK(comp.source.find(".z") != std::string::npos);
        // AmbientOcclusion must sample the B channel (.z) of MRA rather than R (.x)
        const size_t ao_pos = comp.source.find("out_mat.ambient_occlusion = saturate(");
        CHECK(ao_pos != std::string::npos);
        const std::string ao_line = comp.source.substr(ao_pos, 64);
        CHECK(ao_line.find(".x") == std::string::npos);

        // Verify unaligned TArray<FSkeletalMaterial> slot order on SKM_Manny (slot 0=M_torso=MI_Manny_02_New, slot 1=M_HeadLegs=MI_Manny_01_New)
        auto* sk_manny = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ControlRig/Characters/Mannequins/Meshes/SKM_Manny"));
        CHECK(sk_manny != nullptr);
        if (sk_manny) {
            CHECK_EQ(sk_manny->Materials.Num(), 2);
            CHECK(sk_manny->Materials[0] != nullptr);
            CHECK(sk_manny->Materials[1] != nullptr);
            CHECK_EQ(sk_manny->Materials[0]->GetName(), FString("MI_Manny_02_New"));
            CHECK_EQ(sk_manny->Materials[1]->GetName(), FString("MI_Manny_01_New"));
        }
        auto* sk_simple = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ControlRig/Characters/Mannequins/Meshes/SKM_Manny_Simple"));
        CHECK(sk_simple != nullptr);
        if (sk_simple) {
            CHECK_EQ(sk_simple->Materials.Num(), 2);
            CHECK(sk_simple->Materials[0] != nullptr);
            CHECK(sk_simple->Materials[1] != nullptr);
            CHECK_EQ(sk_simple->Materials[0]->GetName(), FString("MI_Manny_01_New"));
            CHECK_EQ(sk_simple->Materials[1]->GetName(), FString("MI_Manny_02_New"));
        }
    }
    FPaths::SetProjectDir(prev_proj);
}

OOOVIO_TEST(Visual_TaaDepthDisocclusionShaderAndNoGhosting) {
    using namespace ooovio;
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Visual_TaaDepthDisocclusionShaderAndNoGhosting");
    auto world = std::make_unique<UWorld>();
    auto* cam = world->SpawnActor<ACameraActor>(FVector(-400.0, 0.0, 100.0), FRotator(0.0, 0.0, 0.0));
    auto* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    // Bright red foreground cube directly in front of camera over a dark blue background plane
    auto* bg = world->SpawnActor<AActor>();
    auto* bg_mesh = NewObject<UStaticMeshComponent>(bg, TEXT("BgPlane"));
    bg->SetRootComponent(bg_mesh);
    bg->SetActorLocation(FVector(300.0, 0.0, 100.0));
    bg_mesh->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    bg_mesh->SetRelativeScale3D(FVector(0.2, 20.0, 20.0));
    auto* bg_mat = NewObject<UMaterial>(bg, TEXT("BgMat"));
    bg_mat->VectorParameters.Add(FName("BaseColor"), FLinearColor(0.05f, 0.08f, 0.45f, 1.0f));
    bg_mesh->SetMaterial(0, bg_mat);
    bg_mesh->RegisterComponent();

    auto* fg = world->SpawnActor<AActor>();
    auto* fg_mesh = NewObject<UStaticMeshComponent>(fg, TEXT("FgCube"));
    fg->SetRootComponent(fg_mesh);
    fg->SetActorLocation(FVector(-120.0, 0.0, 100.0));
    fg_mesh->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    fg_mesh->SetRelativeScale3D(FVector(1.5, 1.5, 1.5));
    auto* fg_mat = NewObject<UMaterial>(fg, TEXT("FgMat"));
    fg_mat->VectorParameters.Add(FName("BaseColor"), FLinearColor(0.95f, 0.05f, 0.05f, 1.0f));
    fg_mesh->SetMaterial(0, fg_mat);
    fg_mesh->RegisterComponent();

    Renderer renderer;
    CHECK(renderer.Initialize(256, 144, false));

    // Render 3 frames with foreground red cube visible to prime TAA history
    FrameMetrics fm{};
    for (int i = 0; i < 3; ++i) CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
    std::vector<uint8_t> rgba_with_fg;
    int rw = 0, rh = 0;
    CHECK(renderer.ReadbackRGBA8(rgba_with_fg, rw, rh));
    CHECK_EQ(rw, 256);
    CHECK_EQ(rh, 144);
    const size_t center_idx = (static_cast<size_t>(rh / 2) * static_cast<size_t>(rw) + static_cast<size_t>(rw / 2)) * 4u;
    const int fg_r = rgba_with_fg[center_idx + 0];
    const int fg_b = rgba_with_fg[center_idx + 2];
    CHECK(fg_r > fg_b + 30); // Red foreground cube clearly present at center

    // Hide foreground cube abruptly (simulating bot -> corpse swap): depth disocclusion must reject red TAA ghost on the VERY NEXT frame!
    fg->SetActorHiddenInGame(true);
    CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
    std::vector<uint8_t> rgba_after_hide;
    CHECK(renderer.ReadbackRGBA8(rgba_after_hide, rw, rh));
    const int bg_r = rgba_after_hide[center_idx + 0];
    const int bg_b = rgba_after_hide[center_idx + 2];
    CHECK(bg_b > bg_r); // Clean blue background immediately with zero red ghost!

    renderer.Shutdown();
}

OOOVIO_TEST(Physics_RealMinionPhysicsAsset17BodiesAndRagdollImpulse) {
    using namespace ooovio;
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooovio_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));
        FVioPhysicsAssetData pa;
        const fs::path pa_path = ar_root / "Content/ParagonMinions/Characters/Minions/Down_Minions/Meshes/Minion_Lane_Ranged_Physics.uasset";
        CHECK(ExtractUAssetPhysicsAsset(pa_path.string(), pa));
        CHECK(pa.bodies.size() >= 15u);
        CHECK(pa.constraints.size() >= 12u);

        int real_bone_names = 0;
        for (const auto& b : pa.bodies) {
            if (b.bone_name.find("SkeletalBodySetup_") == std::string::npos && !b.bone_name.empty()) {
                real_bone_names++;
            }
        }
        int named_joints = 0;
        for (const auto& c : pa.constraints) {
            if (!c.bone1.empty() && !c.bone2.empty()) named_joints++;
        }
        std::printf("  [PhysicsAsset] Minion_Lane_Ranged_Physics: bodies=%zu (named=%d) constraints=%zu (named=%d)\n",
                    pa.bodies.size(), real_bone_names, pa.constraints.size(), named_joints);
        CHECK(real_bone_names >= 15);
        CHECK(named_joints >= 12);

        // Spawn a live USkeletalMeshComponent ragdoll on an arena floor and apply directional AddImpulseAtLocation!
        auto world = std::make_unique<UWorld>();
        auto* floor_act = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* floor_mc = NewObject<UStaticMeshComponent>(floor_act, TEXT("Floor"));
        floor_act->SetRootComponent(floor_mc);
        floor_act->SetActorLocation(FVector(0.0, 0.0, -50.0));
        floor_mc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
        floor_mc->SetRelativeScale3D(FVector(50.0, 50.0, 1.0));
        floor_mc->RegisterComponent();

        auto* corpse = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* skc = NewObject<USkeletalMeshComponent>(corpse, TEXT("RagdollMesh"));
        corpse->SetRootComponent(skc);
        corpse->SetActorLocation(FVector(0.0, 0.0, 0.0));
        auto* sk = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ParagonMinions/Characters/Minions/Down_Minions/Meshes/Minion_Lane_Ranged_Dawn"));
        CHECK(sk != nullptr);
        CHECK(sk->PhysicsAsset != nullptr);
        skc->SetSkeletalMesh(sk);
        skc->RegisterComponent();
        skc->SetAllBodiesSimulatePhysics(true);
        skc->AddImpulseAtLocation(FVector(100000.0, 0.0, 15000.0), FVector(0.0, 0.0, 90.0), FName("pelvis"));

        // Step physics & animation for 0.8s and verify ragdoll displaces along +X and settles above floor (Z >= -5)
        for (int i = 0; i < 48; ++i) {
            world->Tick(1.0f / 60.0f);
        }
        int32 pelvis_idx = sk->RefSkeleton.FindBoneIndex(FName("pelvis"));
        if (pelvis_idx == INDEX_NONE) pelvis_idx = 0;
        CHECK(skc->ComponentSpaceTransforms.IsValidIndex(pelvis_idx));
        const FVector pelvis_world = (skc->ComponentSpaceTransforms[pelvis_idx] * skc->GetComponentTransform()).Translation;
        std::printf("  [Ragdoll] pelvis world after +X impulse = (%.1f, %.1f, %.1f)\n",
                    pelvis_world.X, pelvis_world.Y, pelvis_world.Z);
        CHECK(pelvis_world.X > 15.0);
        CHECK(pelvis_world.Z >= -5.0 && pelvis_world.Z < 140.0);
        CHECK(std::isfinite(pelvis_world.X) && std::isfinite(pelvis_world.Y) && std::isfinite(pelvis_world.Z));
    }
    FPaths::SetProjectDir(prev_proj);
}

OOOVIO_TEST(Gameplay_HudAudioAndExplosiveBarrelIntegration) {
    using namespace ooovio;
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooovio_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));

        // 1. Verify MetaSoundSource plays live spatialized audio through UGameplayStatics::PlaySoundAtLocation!
        auto* sound = LoadObject<USoundBase>(nullptr, TEXT("/Game/SanderAudio/Sources/Player/Combat/MSS_Combat_Abilities_Primary_Impact"));
        CHECK(sound != nullptr);
        AudioEngine::Get().SetListenerTransform(FVector::ZeroVector, FVector(0.0, 1.0, 0.0));
        UGameplayStatics::PlaySoundAtLocation(nullptr, sound, FVector(120.0, 40.0, 0.0), 1.0f, 1.0f);
        CHECK(AudioEngine::Get().ActiveVoiceCount() >= 1u);
        std::vector<float> mixed(1024 * 2, 0.0f);
        AudioEngine::Get().MixBlock(mixed.data(), 1024, FVector::ZeroVector, FVector(0.0, 1.0, 0.0));
        double energy = 0.0;
        for (float s : mixed) energy += static_cast<double>(s) * static_cast<double>(s);
        CHECK(energy > 1e-6);

        // 2. Verify Main_HUD WidgetBlueprint hydrates a live non-null RootWidget when constructed via LoadBlueprintClass!
        UClass* hud_cls = LoadBlueprintClass("/Game/ActionRoguelike/UI/Main_HUD.Main_HUD_C");
        if (hud_cls) {
            auto* w = Cast<UUserWidget>(hud_cls->CreateInstance());
            CHECK(w != nullptr);
            CHECK(w->RootWidget != nullptr);
        }
    }

    // 3. Verify URadialForceComponent::FireImpulse imparts radial velocity to dynamic rigid body!
    auto world = std::make_unique<UWorld>();
    auto* barrel = world->SpawnActor<AActor>(FVector(0.0, 0.0, 50.0), FRotator::ZeroRotator);
    auto* rf = NewObject<URadialForceComponent>(barrel, TEXT("RadialForce"));
    barrel->SetRootComponent(rf);
    rf->Radius = 600.0f;
    rf->ImpulseStrength = 1200.0f;
    rf->bImpulseVelChange = true;
    rf->RegisterComponent();

    auto* crate = world->SpawnActor<AActor>(FVector(200.0, 0.0, 50.0), FRotator::ZeroRotator);
    auto* crate_mc = NewObject<UStaticMeshComponent>(crate, TEXT("CrateMesh"));
    crate->SetRootComponent(crate_mc);
    crate_mc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    crate_mc->SetSimulatePhysics(true);
    crate_mc->RegisterComponent();
    VioRigidBody rb{};
    rb.type = VioBodyType::Dynamic;
    rb.position = FVector(200.0, 0.0, 50.0);
    rb.mass = 10.0;
    rb.inv_mass = 0.1;
    crate_mc->CollisionBodyId = world->PhysicsSim.AddBody(rb);

    rf->FireImpulse();
    auto* body_after = world->PhysicsSim.FindBody(crate_mc->CollisionBodyId);
    CHECK(body_after != nullptr);
    CHECK(body_after->linear_velocity.X > 100.0);

    FPaths::SetProjectDir(prev_proj);
}

OOOVIO_TEST(Memory_StreamingDownsample4KTextureAndAnimRateThrottle) {
    using namespace ooovio;
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooovio_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));
        const fs::path tex_path = ar_root / "Content/ParagonMinions/Characters/Minions/Down_Minions/Textures/Ranged/T_Minion_Dawn_Ranged_D.uasset";
        ParsedUAsset streamed;
        CHECK(LoadUAssetFile(tex_path.string(), streamed, true, nullptr, 1024));
        CHECK(streamed.has_texture);
        CHECK_EQ(streamed.texture.width, 1024);
        CHECK_EQ(streamed.texture.height, 1024);
        // 1024x1024x4 = 4 MB (16x smaller than 4096x4096 = 67 MB!)
        CHECK_EQ(streamed.texture.rgba8_pixels.size(), static_cast<size_t>(1024 * 1024 * 4));
        double avg_r = 0.0, avg_a = 0.0;
        const size_t n = 1024u * 1024u;
        for (size_t i = 0; i < n; ++i) {
            avg_r += streamed.texture.rgba8_pixels[i * 4 + 0];
            avg_a += streamed.texture.rgba8_pixels[i * 4 + 3];
        }
        avg_r /= static_cast<double>(n);
        avg_a /= static_cast<double>(n);
        CHECK(avg_r > 100.0 && avg_r < 180.0);
        CHECK(avg_a > 220.0 && avg_a < 255.0);
    }

    // Verify screen-space skeletal animation update-rate throttling accumulates dt cleanly
    const Uuid7 id_far = Uuid7::New();
    SetSkinnedAnimUpdateRateDivisor(id_far, 4u);
    CHECK_EQ(GetSkinnedAnimUpdateRateDivisor(id_far), 4u);
    int ticked = 0;
    float total_dt = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float eff_dt = 0.0f;
        if (ShouldTickSkinnedAnimThisFrame(id_far, 0.016f, eff_dt)) {
            ticked++;
            total_dt += eff_dt;
        }
    }
    CHECK_EQ(ticked, 2);
    CHECK(std::fabs(total_dt - 0.128f) < 1e-4f);

    const Uuid7 id_culled = Uuid7::New();
    SetSkinnedAnimUpdateRateDivisor(id_culled, 0u);
    float dummy_dt = 0.0f;
    CHECK(!ShouldTickSkinnedAnimThisFrame(id_culled, 0.016f, dummy_dt));

    FPaths::SetProjectDir(prev_proj);
}
