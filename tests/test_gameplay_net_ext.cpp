#include "test_framework.h"
#include "GameFramework/GameplayFrameworkExt.h"
#include "Components/DecalComponent.h"
#include "Components/LandscapeComponent.h"
#include "ooovio/vio_net_advanced.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// 1. Gameplay Framework Extensions, Gameplay Tags, VioGAS & UVioControlRig
// ============================================================================

OOOVIO_TEST(gameplay_tags_ability_system_and_control_rig) {
    // --- UGameInstance, AGameStateBase, APlayerState (UUIDv7 lookup) ---
    UWorld* world = NewObject<UWorld>();
    UGameInstance* gi = NewObject<UGameInstance>(world);
    world->GameInstancePrivate = gi;
    CHECK(world->GetGameInstance() == gi);

    AGameStateBase* gs = world->SpawnActor<AGameStateBase>();
    APlayerState* ps1 = world->SpawnActor<APlayerState>();
    APlayerState* ps2 = world->SpawnActor<APlayerState>();
    ps1->SetScore(250.0f);
    ps1->SetPingMs(18.5f);
    ps2->AddScore(100.0f);
    ps2->SetPingMs(42.0f);
    gs->AddPlayerState(ps1);
    gs->AddPlayerState(ps2);

    CHECK(ps1->GetPlayerId().IsValid());
    CHECK(ps1->GetPlayerId() != ps2->GetPlayerId());
    CHECK(gs->FindPlayerStateById(ps1->GetPlayerId()) == ps1);
    CHECK(gs->FindPlayerStateById(ps2->GetPlayerId()) == ps2);
    CHECK_NEAR(ps1->GetScore(), 250.0f, 1e-4);
    CHECK_NEAR(ps1->GetPingMs(), 18.5f, 1e-4);

    gs->Tick(0.25f);
    CHECK_NEAR(gs->GetServerWorldTimeSeconds(), 0.25, 1e-6);
    gs->RemovePlayerState(ps2);
    CHECK(gs->FindPlayerStateById(ps2->GetPlayerId()) == nullptr);

    // --- UBoxComponent (12-triangle BVH) & USphereComponent ---
    AActor* floor_actor = world->SpawnActor<AActor>();
    UBoxComponent* floor_box = NewObject<UBoxComponent>(floor_actor);
    floor_actor->SetRootComponent(floor_box);
    floor_box->InitBoxExtent(FVector(500.0, 500.0, 20.0));
    floor_box->SetWorldLocation(FVector(0.0, 0.0, -20.0)); // top surface at Z = 0
    floor_box->RegisterComponent();

    FHitResult box_hit;
    CHECK(world->LineTraceSingleByChannel(box_hit, FVector(10.0, 20.0, 200.0), FVector(10.0, 20.0, -200.0), ECC_WorldStatic));
    CHECK(box_hit.bBlockingHit);
    CHECK(box_hit.GetComponent() == floor_box);
    CHECK_NEAR(box_hit.ImpactPoint.Z, 0.0, 0.05);
    CHECK(box_hit.ImpactNormal.Z > 0.99);

    AActor* sphere_actor = world->SpawnActor<AActor>();
    USphereComponent* sphere_comp = NewObject<USphereComponent>(sphere_actor);
    sphere_actor->SetRootComponent(sphere_comp);
    sphere_comp->InitSphereRadius(50.0f);
    sphere_comp->SetWorldLocation(FVector(300.0, 0.0, 100.0));
    sphere_comp->RegisterComponent();

    FHitResult sph_hit;
    CHECK(world->LineTraceSingleByChannel(sph_hit, FVector(300.0, 0.0, 300.0), FVector(300.0, 0.0, 0.0), ECC_WorldStatic));
    CHECK(sph_hit.GetComponent() == sphere_comp);
    CHECK_NEAR(sph_hit.ImpactPoint.Z, 150.0, 2.0);

    // --- UAudioComponent & UWidgetComponent ---
    USoundWave* wave = NewObject<USoundWave>(world);
    wave->GenerateSineWave(440.0f, 0.2f);
    UAudioComponent* audio_comp = NewObject<UAudioComponent>(sphere_actor);
    audio_comp->SetupAttachment(sphere_comp);
    audio_comp->SetSound(wave);
    audio_comp->Play();
    CHECK(audio_comp->IsPlaying());
    CHECK(audio_comp->GetVoiceId().IsValid());
    audio_comp->SetRelativeLocation(FVector(25.0, 0.0, 0.0));
    audio_comp->Stop();
    CHECK(!audio_comp->IsPlaying());

    UWidgetComponent* widget_comp = NewObject<UWidgetComponent>(sphere_actor);
    UUserWidget* user_widget = NewObject<UUserWidget>(world);
    widget_comp->SetWidget(user_widget);
    widget_comp->SetDrawSize(FVector2D(400.0, 200.0));
    widget_comp->SetWorldSpace(true);
    widget_comp->SetWorldLocation(FVector(100.0, 50.0, 120.0));
    CHECK(widget_comp->GetWidget() == user_widget);
    CHECK(widget_comp->IsWorldSpace());
    CHECK(widget_comp->bBoundsValid);
    CHECK_NEAR(widget_comp->Bounds.BoxExtent.Y, 200.0, 1e-3);
    CHECK_NEAR(widget_comp->Bounds.BoxExtent.Z, 100.0, 1e-3);

    // --- Hierarchical Gameplay Tags (UUIDv7-interned) ---
    const FGameplayTag tag_melee = FGameplayTag::RequestTag(TEXT("Ability.Combat.Melee"));
    const FGameplayTag tag_combat = FGameplayTag::RequestTag(TEXT("Ability.Combat"));
    const FGameplayTag tag_ability = FGameplayTag::RequestTag(TEXT("Ability"));
    const FGameplayTag tag_magic = FGameplayTag::RequestTag(TEXT("Ability.Magic"));
    const FGameplayTag tag_stunned = FGameplayTag::RequestTag(TEXT("State.Debuff.Stunned"));
    const FGameplayTag tag_debuff = FGameplayTag::RequestTag(TEXT("State.Debuff"));

    CHECK(tag_melee.IsValid());
    CHECK(tag_melee == FGameplayTag::RequestTag(TEXT("ability.combat.melee")));
    CHECK(tag_melee.MatchesTag(tag_combat));
    CHECK(tag_melee.MatchesTag(tag_ability));
    CHECK(tag_melee.MatchesTag(tag_melee));
    CHECK(!tag_combat.MatchesTag(tag_melee));
    CHECK(!tag_magic.MatchesTag(tag_combat));
    CHECK(tag_melee.GetParentTag() == tag_combat);
    CHECK(FGameplayTag::FindTagById(tag_melee.GetTagId()) == tag_melee);

    FGameplayTagContainer container;
    container.AddTag(tag_melee);
    container.AddTag(tag_stunned);
    CHECK_EQ(container.Num(), 2);
    CHECK(container.HasTag(tag_combat));
    CHECK(container.HasTag(tag_ability));
    CHECK(container.HasTag(tag_debuff));
    CHECK(!container.HasTag(tag_magic));
    CHECK(!container.HasTagExact(tag_combat));
    CHECK(container.HasTagExact(tag_melee));

    FGameplayTagContainer req_all;
    req_all.AddTag(tag_combat);
    req_all.AddTag(tag_debuff);
    CHECK(container.HasAll(req_all));

    FGameplayTagContainer req_any;
    req_any.AddTag(tag_magic);
    req_any.AddTag(tag_debuff);
    CHECK(container.HasAny(req_any));

    CHECK(container.RemoveTag(tag_stunned));
    CHECK(!container.HasTag(tag_debuff));
    CHECK(!container.HasAll(req_all));

    // --- VioGAS (Attributes, Instant/Duration/Infinite/Periodic Effects, Abilities) ---
    AActor* hero = world->SpawnActor<AActor>();
    UVioAbilitySystemComponent* asc = NewObject<UVioAbilitySystemComponent>(hero);
    UVioAttributeSet* attrs = asc->GetOrCreateAttributeSet();
    const ooovio::Uuid7 attr_health = attrs->RegisterAttribute(100.0f, 0.0f, 200.0f, TEXT("Health"));
    const ooovio::Uuid7 attr_mana = attrs->RegisterAttribute(60.0f, 0.0f, 100.0f, TEXT("Mana"));
    const ooovio::Uuid7 attr_power = attrs->RegisterAttribute(20.0f, 0.0f, 500.0f, TEXT("AttackPower"));

    // Instant damage effect
    FVioGameplayEffect dmg_eff;
    dmg_eff.DurationPolicy = EVioEffectDuration::Instant;
    dmg_eff.Modifiers.Add({attr_health, EVioModifierOp::Additive, -25.0f});
    CHECK(asc->ApplyEffect(dmg_eff).IsValid());
    CHECK_NEAR(attrs->GetBaseValue(attr_health), 75.0f, 1e-4);
    CHECK_NEAR(attrs->GetCurrentValue(attr_health), 75.0f, 1e-4);

    // Duration buff (+10 additive, x1.5 multiplicative on power) granting State.Empowered
    const FGameplayTag tag_empowered = FGameplayTag::RequestTag(TEXT("State.Empowered"));
    FVioGameplayEffect buff_eff;
    buff_eff.DurationPolicy = EVioEffectDuration::HasDuration;
    buff_eff.DurationSeconds = 2.0f;
    buff_eff.Modifiers.Add({attr_power, EVioModifierOp::Additive, 10.0f});
    buff_eff.Modifiers.Add({attr_power, EVioModifierOp::Multiplicative, 1.5f});
    buff_eff.GrantedTags.AddTag(tag_empowered);
    const ooovio::Uuid7 buff_handle = asc->ApplyEffect(buff_eff);
    CHECK(buff_handle.IsValid());
    CHECK(asc->HasMatchingTag(tag_empowered));
    CHECK_NEAR(attrs->GetCurrentValue(attr_power), (20.0f + 10.0f) * 1.5f, 1e-4);

    // Periodic HoT (+5 health every 0.5s for 2.0s)
    FVioGameplayEffect hot_eff;
    hot_eff.DurationPolicy = EVioEffectDuration::HasDuration;
    hot_eff.DurationSeconds = 2.0f;
    hot_eff.PeriodSeconds = 0.5f;
    hot_eff.Modifiers.Add({attr_health, EVioModifierOp::Additive, 5.0f});
    CHECK(asc->ApplyEffect(hot_eff).IsValid());

    // Ability requiring State.Empowered, blocked by State.Debuff, cost 25 Mana, cooldown 1.5s
    UVioGameplayAbility* slash = NewObject<UVioGameplayAbility>(asc);
    slash->AbilityTags.AddTag(tag_melee);
    slash->ActivationRequiredTags.AddTag(tag_empowered);
    slash->ActivationBlockedTags.AddTag(tag_debuff);
    slash->CostAttribute = attr_mana;
    slash->CostAmount = 25.0f;
    slash->CooldownSeconds = 1.5f;
    int callback_hits = 0;
    slash->OnActivatedCallback = [&](UVioAbilitySystemComponent*, UVioGameplayAbility*) {
        ++callback_hits;
    };

    const ooovio::Uuid7 slash_id = asc->GrantAbility(slash);
    CHECK(slash_id.IsValid());

    // Blocked when Stunned tag present
    asc->AddLooseTag(tag_stunned);
    CHECK(!asc->TryActivateAbility(slash_id));
    asc->RemoveLooseTag(tag_stunned);

    // Succeeds now: deducts 25 Mana (60 -> 35), triggers 1.5s cooldown
    CHECK(asc->TryActivateAbility(slash_id));
    CHECK_EQ(slash->ActivationCount, 1);
    CHECK_EQ(callback_hits, 1);
    CHECK_NEAR(attrs->GetCurrentValue(attr_mana), 35.0f, 1e-4);
    CHECK(asc->GetAbilityCooldownRemaining(slash_id) > 1.4f);

    // Cannot activate while on cooldown
    CHECK(!asc->TryActivateAbility(slash_id));

    // Tick 1.6s -> cooldown expires, HoT ticked 3 times (+15 health: 75 -> 90), buff still active
    asc->Tick(1.6f);
    CHECK_NEAR(asc->GetAbilityCooldownRemaining(slash_id), 0.0f, 1e-5);
    CHECK_NEAR(attrs->GetCurrentValue(attr_health), 90.0f, 1e-4);
    CHECK(asc->HasMatchingTag(tag_empowered));

    // Activate a second time (Mana: 35 -> 10)
    CHECK(asc->TryActivateAbility(slash_id));
    CHECK_NEAR(attrs->GetCurrentValue(attr_mana), 10.0f, 1e-4);

    // Tick 2.0s -> cooldown clears, buff & HoT expire (final HoT tick +5 -> 95), power reverts to 20
    asc->Tick(2.0f);
    CHECK(!asc->HasMatchingTag(tag_empowered));
    CHECK_NEAR(attrs->GetCurrentValue(attr_power), 20.0f, 1e-4);
    CHECK_NEAR(attrs->GetCurrentValue(attr_health), 95.0f, 1e-4);
    // Insufficient mana (10 < 25) AND missing required tag -> fails
    CHECK(!asc->TryActivateAbility(slash_id));

    // --- UVioControlRig (Aim Constraint + 2-Bone Foot Grounding IK + Bone Spring) ---
    FReferenceSkeleton ref_skel;
    // Bones: 0=Root, 1=Head, 2=HeadTip, 3=Thigh, 4=Shin, 5=Foot, 6=PonyTail
    ref_skel.RefBoneInfo.Add({FName(TEXT("Root")), INDEX_NONE});
    ref_skel.RefBoneInfo.Add({FName(TEXT("Head")), 0});
    ref_skel.RefBoneInfo.Add({FName(TEXT("HeadTip")), 1});
    ref_skel.RefBoneInfo.Add({FName(TEXT("Thigh")), 0});
    ref_skel.RefBoneInfo.Add({FName(TEXT("Shin")), 3});
    ref_skel.RefBoneInfo.Add({FName(TEXT("Foot")), 4});
    ref_skel.RefBoneInfo.Add({FName(TEXT("PonyTail")), 1});

    TArray<FTransform> cs_pose;
    cs_pose.Add(FTransform(FQuat::Identity, FVector(0.0, 0.0, 100.0)));  // 0: Root
    cs_pose.Add(FTransform(FQuat::Identity, FVector(0.0, 0.0, 160.0)));  // 1: Head
    cs_pose.Add(FTransform(FQuat::Identity, FVector(15.0, 0.0, 160.0))); // 2: HeadTip (+X)
    cs_pose.Add(FTransform(FQuat::Identity, FVector(0.0, 10.0, 80.0)));  // 3: Thigh
    cs_pose.Add(FTransform(FQuat::Identity, FVector(0.0, 10.0, 40.0)));  // 4: Shin (L1 = 40)
    cs_pose.Add(FTransform(FQuat::Identity, FVector(0.0, 10.0, 0.0)));   // 5: Foot (L2 = 40)
    cs_pose.Add(FTransform(FQuat::Identity, FVector(-20.0, 0.0, 160.0)));// 6: PonyTail

    UVioControlRig* rig = NewObject<UVioControlRig>(hero);
    // Elevate character slightly so Foot starts at world Z = -15 (penetrating Z=0 floor) -> IK lifts foot to Z = 0!
    rig->ComponentToWorld = FTransform(FQuat::Identity, FVector(0.0, 0.0, -15.0));

    FVioAimConstraint aim;
    aim.BoneIndex = 1;
    aim.AimAxis = FVector::ForwardVector;
    aim.TargetLocation = FVector(0.0, 200.0, 160.0); // aim toward +Y
    aim.bTargetInWorldSpace = false;
    aim.Weight = 1.0f;
    rig->AimConstraints.Add(aim);

    FVioFootGroundConstraint fg;
    fg.ThighBoneIndex = 3;
    fg.ShinBoneIndex = 4;
    fg.FootBoneIndex = 5;
    fg.PoleVector = FVector::ForwardVector; // knee bends toward +X
    fg.TraceUpCm = 80.0;
    fg.TraceDownCm = 80.0;
    fg.Weight = 1.0f;
    rig->FootGroundConstraints.Add(fg);

    FVioBoneSpring spring;
    spring.BoneIndex = 6;
    spring.Stiffness = 180.0f;
    spring.Damping = 18.0f;
    spring.Mass = 1.0f;
    spring.Gravity = FVector(0.0, 0.0, -200.0);
    spring.MaxDisplacementCm = 30.0;
    rig->BoneSprings.Add(spring);

    rig->Evaluate(ref_skel, cs_pose, world, 1.0f / 60.0f);

    // Verify Aim Constraint pointed Head +X axis directly toward +Y target and rotated HeadTip child
    const FVector aimed_axis = cs_pose[1].GetRotation().RotateVector(FVector::ForwardVector);
    CHECK(FVector::DotProduct(aimed_axis, FVector::RightVector) > 0.999);
    CHECK_NEAR(cs_pose[2].GetLocation().Y, 15.0, 0.05);

    // Verify 2-bone analytical IK grounded Foot onto world Z = 0 (component-space Z = +15)
    CHECK(rig->FootGroundConstraints[0].bLastTraceHit);
    const FVector foot_world_after = rig->ComponentToWorld.TransformPosition(cs_pose[5].GetLocation());
    CHECK_NEAR(foot_world_after.Z, 0.0, 0.05);
    // Verify exact bone lengths preserved (L1 = 40, L2 = 40) and knee bent forward (+X)
    const double solved_l1 = FVector::Distance(cs_pose[3].GetLocation(), cs_pose[4].GetLocation());
    const double solved_l2 = FVector::Distance(cs_pose[4].GetLocation(), cs_pose[5].GetLocation());
    CHECK_NEAR(solved_l1, 40.0, 1e-3);
    CHECK_NEAR(solved_l2, 40.0, 1e-3);
    CHECK(cs_pose[4].GetLocation().X > 10.0);

    // Verify Spring-Damper secondary dynamics responds smoothly over multiple frames
    for (int f = 0; f < 20; ++f) {
        cs_pose[6].Translation = FVector(-20.0, 0.0, 160.0);
        rig->Evaluate(ref_skel, cs_pose, world, 1.0f / 60.0f);
    }
    // Under downward gravity (-200) and stiffness (180), equilibrium sags below 160 by ~1.11 cm
    CHECK(cs_pose[6].GetLocation().Z < 159.5);
    CHECK(cs_pose[6].GetLocation().Z > 155.0);

    delete world;
}

// ============================================================================
// 2. Landscape Heightmap, Quadtree/Chunk LOD, BVH Raycast & Decal Component
// ============================================================================

OOOVIO_TEST(landscape_heightmap_lod_bvh_and_decal_component) {
    UWorld* world = NewObject<UWorld>();
    AActor* terrain_actor = world->SpawnActor<AActor>();
    ULandscapeComponent* land = NewObject<ULandscapeComponent>(terrain_actor);
    terrain_actor->SetRootComponent(land);

    const int32 size_x = 65;
    const int32 size_y = 65;
    const double spacing_cm = 100.0; // 6400 cm x 6400 cm terrain
    const double height_scale_cm = 100.0;
    std::vector<float> heights(static_cast<size_t>(size_x * size_y), 0.0f);

    auto analytic_h = [](int32 x, int32 y) -> float {
        return 0.12f * static_cast<float>(x) + 0.08f * static_cast<float>(y)
             + 1.5f * std::sin(static_cast<float>(x) * 0.25f) * std::cos(static_cast<float>(y) * 0.25f);
    };
    for (int32 y = 0; y < size_y; ++y) {
        for (int32 x = 0; x < size_x; ++x) {
            heights[static_cast<size_t>(y * size_x + x)] = analytic_h(x, y);
        }
    }

    // Offset terrain in world space to verify transform handling
    land->SetWorldLocation(FVector(500.0, -300.0, 50.0));
    land->CreateFromHeightmap(size_x, size_y, spacing_cm, height_scale_cm, heights, 16, true);
    land->RegisterComponent();

    // 64x64 cells with ChunkSize=16 -> 4x4 = 16 chunks, full LOD = 64*64*2 = 8192 triangles
    CHECK_EQ(land->GetChunkCount(), 16);
    CHECK_EQ(land->GetNumSections(), 16);
    CHECK_EQ(land->GetTotalTriangleCount(), 64 * 64 * 2);

    // Exact bilinear height sampling at grid point (10, 20) and fractional point (10.25, 20.75)
    const double world_x_exact = 500.0 + 10.0 * spacing_cm;
    const double world_y_exact = -300.0 + 20.0 * spacing_cm;
    const double expected_z_exact = 50.0 + static_cast<double>(analytic_h(10, 20)) * height_scale_cm;
    CHECK_NEAR(land->SampleHeightAtWorld(world_x_exact, world_y_exact), expected_z_exact, 1e-4);

    const double world_x_mid = 500.0 + 10.25 * spacing_cm;
    const double world_y_mid = -300.0 + 20.75 * spacing_cm;
    const double h00 = static_cast<double>(analytic_h(10, 20)) * height_scale_cm;
    const double h10 = static_cast<double>(analytic_h(11, 20)) * height_scale_cm;
    const double h01 = static_cast<double>(analytic_h(10, 21)) * height_scale_cm;
    const double h11 = static_cast<double>(analytic_h(11, 21)) * height_scale_cm;
    const double expected_z_mid = 50.0 + ((h00 * 0.75 + h10 * 0.25) * 0.25 + (h01 * 0.75 + h11 * 0.25) * 0.75);
    CHECK_NEAR(land->SampleHeightAtWorld(world_x_mid, world_y_mid), expected_z_mid, 1e-4);

    // BVH Raycast straight down hits exact terrain surface
    FHitResult terrain_hit;
    CHECK(world->LineTraceSingleByChannel(
        terrain_hit,
        FVector(world_x_exact, world_y_exact, 5000.0),
        FVector(world_x_exact, world_y_exact, -5000.0),
        ECC_WorldStatic));
    CHECK(terrain_hit.GetComponent() == land);
    CHECK_NEAR(terrain_hit.ImpactPoint.Z, expected_z_exact, 0.25);

    // Camera LOD switching: near chunk (0,0) = stride 1, mid = stride 2, far = stride 4
    land->RebuildLodForCamera(FVector(500.0, -300.0, 200.0), 2000.0);
    CHECK_EQ(land->GetChunkStride(0), 1);  // chunk (0,0) right under camera
    CHECK_EQ(land->GetChunkStride(15), 4); // far corner chunk (3,3) > 4000cm away
    const int32 lod_tris = land->GetTotalTriangleCount();
    CHECK(lod_tris < 64 * 64 * 2);
    CHECK(lod_tris > 0);

    // Moving camera far away switches all chunks to stride 4
    land->RebuildLodForCamera(FVector(50000.0, 50000.0, 1000.0), 2000.0);
    CHECK_EQ(land->GetChunkStride(0), 4);
    CHECK_EQ(land->GetTotalTriangleCount(), 16 * (4 * 4 * 2));

    // --- UDecalComponent ---
    AActor* decal_actor = world->SpawnActor<AActor>();
    UDecalComponent* decal = NewObject<UDecalComponent>(decal_actor);
    decal_actor->SetRootComponent(decal);
    UMaterial* decal_mat = NewObject<UMaterial>(world);
    decal->SetDecalMaterial(decal_mat);
    decal->SetDecalSize(FVector(100.0, 200.0, 150.0));
    decal->ColorTint = FLinearColor(0.8f, 0.2f, 0.1f, 1.0f);
    decal->Roughness = 0.45f;
    decal->SetSortOrder(3);
    decal->SetFadeScreenSize(0.02f);
    decal->SetWorldLocationAndRotation(FVector(1000.0, 2000.0, 300.0), FRotator(0.0, 90.0, 0.0));

    CHECK(decal->GetDecalMaterial() == decal_mat);
    CHECK_EQ(decal->SortOrder, 3);
    const FBox bounds = decal->GetDecalWorldBounds();
    CHECK(bounds.IsValid != 0);
    // Rotated 90 deg yaw swaps X (100) and Y (200) extents!
    CHECK_NEAR(bounds.GetExtent().X, 200.0, 0.05);
    CHECK_NEAR(bounds.GetExtent().Y, 100.0, 0.05);
    CHECK_NEAR(bounds.GetExtent().Z, 150.0, 0.05);

    // Round-trip world-to-decal transform
    const FTransform w2d = decal->GetWorldToDecalTransform();
    const FVector back = w2d.TransformPosition(decal->GetComponentTransform().TransformPosition(FVector(25.0, -40.0, 10.0)));
    CHECK_NEAR(back.X, 25.0, 1e-4);
    CHECK_NEAR(back.Y, -40.0, 1e-4);
    CHECK_NEAR(back.Z, 10.0, 1e-4);

    // Decal projection UV check
    FVector2D uv;
    double depth = 0.0;
    CHECK(decal->ProjectWorldPointToDecalUV(FVector(1000.0, 2000.0, 300.0), uv, depth));
    CHECK_NEAR(uv.X, 0.5, 1e-5);
    CHECK_NEAR(uv.Y, 0.5, 1e-5);
    CHECK_NEAR(depth, 0.0, 1e-5);
    CHECK(!decal->ProjectWorldPointToDecalUV(FVector(5000.0, 2000.0, 300.0), uv, depth));

    delete world;
}

// ============================================================================
// 3. VioNet Advanced: Prediction/Reconciliation, Replication Graph & Crypto
// ============================================================================

OOOVIO_TEST(vionet_prediction_reconciliation_repgraph_and_crypto) {
    // --- Client-Side Prediction & Server Reconciliation ---
    FVioPredictionController client;
    client.ResetState(FVector(0.0, 0.0, 0.0), FVector::ZeroVector, true);

    FVector srv_pos = FVector::ZeroVector;
    FVector srv_vel = FVector::ZeroVector;
    bool srv_grounded = true;

    std::vector<FVioMoveCommand> cmds;
    for (uint32_t seq = 1; seq <= 10; ++seq) {
        FVioMoveCommand cmd;
        cmd.seq = seq;
        cmd.dt = 1.0f / 60.0f;
        cmd.move_input = FVector(1.0, 0.25, 0.0);
        cmd.jump = (seq == 3);
        cmds.push_back(cmd);
        client.PushAndPredict(cmd);
    }
    CHECK_EQ(client.GetUnackedMoveCount(), 10u);
    CHECK(client.GetPosition().X > 10.0);
    CHECK(client.GetPosition().Z > 0.0); // jumped on seq 3

    // Server simulates moves 1..5 identically -> zero reconciliation error
    for (size_t i = 0; i < 5; ++i) {
        FVioKinematicIntegrator::SimulateMove(srv_pos, srv_vel, srv_grounded, cmds[i]);
    }
    FVioAuthState auth5{5u, srv_pos, srv_vel, srv_grounded};
    client.ReconcileWithServer(auth5);
    CHECK_EQ(client.GetUnackedMoveCount(), 5u);
    CHECK_NEAR(client.GetReconciliationErrorCm(), 0.0, 1e-6);

    // Server simulates moves 6..7 and applies an authoritative knockback (+50cm Y) at seq 7
    for (size_t i = 5; i < 7; ++i) {
        FVioKinematicIntegrator::SimulateMove(srv_pos, srv_vel, srv_grounded, cmds[i]);
    }
    srv_pos.Y += 50.0;
    FVioAuthState auth7{7u, srv_pos, srv_vel, srv_grounded};
    client.ReconcileWithServer(auth7);

    // Client must snap to server seq 7 + replay unacked moves 8..10 identically to server!
    CHECK_EQ(client.GetUnackedMoveCount(), 3u);
    CHECK_NEAR(client.GetReconciliationErrorCm(), 50.0, 1e-4);

    FVector expected_pos = srv_pos;
    FVector expected_vel = srv_vel;
    bool expected_grounded = srv_grounded;
    for (size_t i = 7; i < 10; ++i) {
        FVioKinematicIntegrator::SimulateMove(expected_pos, expected_vel, expected_grounded, cmds[i]);
    }
    CHECK_NEAR(client.GetPosition().X, expected_pos.X, 1e-5);
    CHECK_NEAR(client.GetPosition().Y, expected_pos.Y, 1e-5);
    CHECK_NEAR(client.GetPosition().Z, expected_pos.Z, 1e-5);

    // --- Spatial Replication Graph ---
    FVioReplicationGraph graph(1000.0);
    const ooovio::Uuid7 id_near_hi = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_near_lo = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_far = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_global = ooovio::Uuid7::New();

    graph.RegisterActor({id_near_hi, FVector(200.0, 100.0, 0.0), 5.0f, 3000.0f, 0});
    graph.RegisterActor({id_near_lo, FVector(400.0, 100.0, 0.0), 1.0f, 3000.0f, 0});
    graph.RegisterActor({id_far, FVector(12000.0, 12000.0, 0.0), 10.0f, 2000.0f, 0});
    graph.RegisterActor({id_global, FVector(50000.0, 0.0, 0.0), 2.0f, 0.0f, 0});
    CHECK_EQ(graph.GetActorCount(), 4u);

    std::vector<ooovio::Uuid7> gathered;
    graph.GatherRelevantActorsForClient(FVector::ZeroVector, 10, 2, gathered);
    CHECK_EQ(gathered.size(), 2u);
    CHECK(gathered[0] == id_near_hi);
    CHECK(gathered[1] == id_global);
    // Out-of-range actor must NOT be included
    CHECK(std::find(gathered.begin(), gathered.end(), id_far) == gathered.end());

    // Next frame: id_near_lo has aged (age=11) while id_near_hi was just replicated (age=1) -> id_near_lo promoted!
    graph.GatherRelevantActorsForClient(FVector::ZeroVector, 11, 2, gathered);
    CHECK_EQ(gathered.size(), 2u);
    CHECK(gathered[0] == id_near_lo);

    // Move far actor into client's radius -> now becomes relevant!
    CHECK(graph.UpdateActorPosition(id_far, FVector(150.0, 0.0, 0.0)));
    graph.GatherRelevantActorsForClient(FVector::ZeroVector, 12, 4, gathered);
    CHECK(std::find(gathered.begin(), gathered.end(), id_far) != gathered.end());
    CHECK(graph.RemoveActor(id_far));
    CHECK_EQ(graph.GetActorCount(), 3u);

    // --- Authenticated Datagram Cipher (VioNetCrypto) ---
    uint8_t key[VioNetCrypto::kKeyBytes];
    for (size_t i = 0; i < sizeof(key); ++i) {
        key[i] = static_cast<uint8_t>((i * 37u + 0xA5u) & 0xFFu);
    }

    VioNetCrypto sender(key);
    VioNetCrypto receiver(key);

    const std::string msg1 = "ooovio-authenticated-datagram-payload-0123456789-abcdefghijklmnopqrstuvwxyz";
    const std::vector<uint8_t> pt1(msg1.begin(), msg1.end());
    std::vector<uint8_t> pkt1, pkt2, pkt3, out_pt;
    uint64_t rx_nonce = 0;

    CHECK(sender.EncryptPacket(pt1, pkt1));
    CHECK(sender.EncryptPacket(pt1, pkt2)); // identical plaintext -> distinct ciphertext due to monotonic nonce
    CHECK(sender.EncryptPacket(pt1, pkt3));
    CHECK_EQ(pkt1.size(), pt1.size() + VioNetCrypto::kOverheadBytes);
    CHECK(pkt1 != pkt2);
    CHECK(std::memcmp(pkt1.data() + VioNetCrypto::kHeaderBytes, pt1.data(), pt1.size()) != 0);

    // Out-of-order delivery (pkt3 then pkt1 then pkt2) must succeed within anti-replay window
    CHECK(receiver.DecryptAndVerifyPacket(pkt3, out_pt, &rx_nonce));
    CHECK_EQ(rx_nonce, 3u);
    CHECK(out_pt == pt1);

    CHECK(receiver.DecryptAndVerifyPacket(pkt1, out_pt, &rx_nonce));
    CHECK_EQ(rx_nonce, 1u);
    CHECK(out_pt == pt1);

    // Duplicate replay of pkt1 must be REJECTED
    CHECK(!receiver.DecryptAndVerifyPacket(pkt1, out_pt));

    // Tampered ciphertext byte on pkt2 must be REJECTED and must NOT poison pkt2's nonce in replay window
    std::vector<uint8_t> tampered = pkt2;
    tampered[VioNetCrypto::kHeaderBytes + 5] ^= 0x01u;
    CHECK(!receiver.DecryptAndVerifyPacket(tampered, out_pt));

    // Authentic pkt2 still decrypts cleanly after forged attempt!
    CHECK(receiver.DecryptAndVerifyPacket(pkt2, out_pt, &rx_nonce));
    CHECK_EQ(rx_nonce, 2u);
    CHECK(out_pt == pt1);

    // Tampered MAC tag rejected
    std::vector<uint8_t> pkt4;
    CHECK(sender.EncryptPacket(pt1, pkt4));
    pkt4.back() ^= 0x80u;
    CHECK(!receiver.DecryptAndVerifyPacket(pkt4, out_pt));

    // Wrong key rejected
    uint8_t bad_key[VioNetCrypto::kKeyBytes];
    std::memcpy(bad_key, key, sizeof(key));
    bad_key[0] ^= 0xFFu;
    VioNetCrypto wrong_rx(bad_key);
    std::vector<uint8_t> pkt5;
    CHECK(sender.EncryptPacket(pt1, pkt5));
    CHECK(!wrong_rx.DecryptAndVerifyPacket(pkt5, out_pt));

    // Anti-replay stale nonce rejection (> 64 packets behind highest accepted)
    std::vector<uint8_t> old_pkt;
    CHECK(sender.EncryptPacket(pt1, old_pkt)); // nonce 6
    std::vector<uint8_t> recent_pkt;
    for (int i = 0; i < 70; ++i) {
        CHECK(sender.EncryptPacket(pt1, recent_pkt));
    }
    CHECK(receiver.DecryptAndVerifyPacket(recent_pkt, out_pt, &rx_nonce));
    CHECK(rx_nonce >= 76u);
    CHECK(!receiver.DecryptAndVerifyPacket(old_pkt, out_pt)); // stale nonce 6 rejected!
}
