#include "test_framework.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/uasset_media_decoders.h"
#include "ooovio/uasset_physics.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_joints.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/Misc/Paths.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(Tier2_LiveBlueprintVMRuntimeExecution) {
    ooovio::RegisterBlueprintRuntimeNatives();
    auto* world = NewObject<UWorld>(nullptr, FName(TEXT("Tier2BpWorld")));
    auto* actor = world->SpawnActor<AActor>();
    auto* root = NewObject<USceneComponent>(actor, FName(TEXT("Root")));
    actor->SetRootComponent(root);
    actor->SetActorLocation(FVector(10.0, 20.0, 30.0));

    // Build a VioScriptProgram for ReceiveBeginPlay (sets actor location to (100, 200, 300))
    // and ReceiveTick (adds local rotation yaw +5 deg per tick)
    auto bp_asset = std::make_shared<ooovio::FVioBlueprintAsset>();
    bp_asset->blueprint_id = ooovio::Uuid7::New();
    {
        ooovio::VioScriptProgram bp_prog;
        ooovio::VioScriptInstruction push_vec;
        push_vec.op = ooovio::EExprToken::EX_VectorConst;
        push_vec.vector_val = FVector(100.0, 200.0, 300.0);
        ooovio::VioScriptInstruction call_set;
        call_set.op = ooovio::EExprToken::EX_CallNative;
        call_set.str_val = "K2_SetActorLocation";
        call_set.arg_count = 1;
        ooovio::VioScriptInstruction end_op;
        end_op.op = ooovio::EExprToken::EX_EndOfScript;
        bp_prog.instructions = {push_vec, call_set, end_op};
        CHECK(bp_prog.CompileToBytecode());
        bp_asset->functions["ReceiveBeginPlay"] = std::move(bp_prog);
    }
    {
        ooovio::VioScriptProgram tick_prog;
        ooovio::VioScriptInstruction push_rot;
        push_rot.op = ooovio::EExprToken::EX_VectorConst;
        push_rot.vector_val = FVector(0.0, 5.0, 0.0);
        ooovio::VioScriptInstruction call_rot;
        call_rot.op = ooovio::EExprToken::EX_CallNative;
        call_rot.str_val = "K2_AddActorLocalRotation";
        call_rot.arg_count = 1;
        ooovio::VioScriptInstruction end_op;
        end_op.op = ooovio::EExprToken::EX_EndOfScript;
        tick_prog.instructions = {push_rot, call_rot, end_op};
        CHECK(tick_prog.CompileToBytecode());
        bp_asset->functions["ReceiveTick"] = std::move(tick_prog);
    }

    auto* comp = NewObject<ooovio::UVioBlueprintRuntimeComponent>(actor, FName(TEXT("TestBpRt")));
    comp->BlueprintAsset = bp_asset;
    comp->RegisterComponent();

    CHECK(comp->ExecuteBeginPlay());
    CHECK_NEAR(actor->GetActorLocation().X, 100.0, 1e-3);
    CHECK_NEAR(actor->GetActorLocation().Y, 200.0, 1e-3);
    CHECK_NEAR(actor->GetActorLocation().Z, 300.0, 1e-3);

    CHECK(comp->ExecuteTick(0.016f));
    CHECK(comp->ExecuteTick(0.016f));
    CHECK_EQ(comp->TickCount, 2u);
    CHECK_NEAR(actor->GetActorRotation().Yaw, 10.0, 1e-3);
}

OOOVIO_TEST(Tier2_AudioImaAdpcmAndOggDecode) {
    // Build a valid 4-bit IMA-ADPCM WAV (format tag 0x0011) on disk and decode it
    const std::string wav_path = ooovio_test::TempFilePath("ooovio_test_ima_adpcm_" + ooovio::Uuid7::New().ToString() + ".wav");
    {
        std::vector<uint8_t> block(64, 0);
        // Header: 16-bit initial predictor = 1000, step_idx = 10, reserved = 0
        int16_t pred = 1000;
        std::memcpy(block.data(), &pred, 2);
        block[2] = 10;
        block[3] = 0;
        for (size_t i = 4; i < block.size(); ++i) block[i] = 0x37u;

        std::ofstream f(wav_path, std::ios::binary | std::ios::trunc);
        auto wU32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto wU16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
        const uint32_t fmt_sz = 20;
        const uint32_t data_sz = static_cast<uint32_t>(block.size());
        const uint32_t riff_sz = 4 + (8 + fmt_sz) + (8 + data_sz);
        f.write("RIFF", 4); wU32(riff_sz); f.write("WAVE", 4);
        f.write("fmt ", 4); wU32(fmt_sz);
        wU16(0x0011); // IMA-ADPCM
        wU16(1);      // mono
        wU32(22050);  // sample rate
        wU32(11100);  // byte rate
        wU16(64);     // block align
        wU16(4);      // bits per sample
        wU16(2);      // cbSize
        wU16(121);    // samples per block
        f.write("data", 4); wU32(data_sz);
        f.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(block.size()));
    }

    std::vector<float> pcm;
    int sr = 0, ch = 0;
    CHECK(ooovio::ExtractUAssetSoundWave(wav_path, pcm, sr, ch));
    CHECK_EQ(sr, 22050);
    CHECK_EQ(ch, 1);
    CHECK(pcm.size() >= 100u);

    std::error_code ec;
    fs::remove(wav_path, ec);
}

OOOVIO_TEST(Tier2_ActionRoguelikeAnimBP_VFX_UI_Audio_Physics) {
    const fs::path ar_content = ooovio_test::ActionRoguelikeRoot() + "/Content";
    if (!fs::is_directory(ar_content)) OOOVIO_SKIP_TEST("optional sample project not present");
    FPaths::SetProjectDir(FString(ooovio_test::ActionRoguelikeRoot()));

    // 1. Multi-state AnimBlueprint & BlendSpace live transition test
    const fs::path anim_bp_path = ar_content / "ActionRoguelike/Characters/GideonManny_AnimBlueprint.uasset";
    const fs::path skm_path = ar_content / "ActionRoguelike/Characters/Mannequins/Meshes/SKM_Manny.uasset";
    if (fs::is_regular_file(anim_bp_path) && fs::is_regular_file(skm_path)) {
        ooovio::ParsedAnimBPGraph graph;
        CHECK(ooovio::InspectAnimBlueprintGraph(anim_bp_path.string(), graph));
        CHECK(!graph.idle_sequence_path.empty());
        CHECK(!graph.sequence_paths.empty());

        auto* world = NewObject<UWorld>(nullptr, FName(TEXT("Tier2AnimWorld")));
        auto* ch = world->SpawnActor<ACharacter>();
        auto* skm = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ActionRoguelike/Characters/Mannequins/Meshes/SKM_Manny"));
        CHECK(skm != nullptr);
        ch->GetMesh()->SetSkeletalMesh(skm);
        CHECK(ooovio::BindAnimBlueprintToCharacter(ch, anim_bp_path.string()));

        auto* sm = ch->GetMesh()->AnimScriptInstance ? ch->GetMesh()->AnimScriptInstance->StateMachine : nullptr;
        CHECK(sm != nullptr);
        if (sm) {
            CHECK_EQ(sm->GetCurrentStateName(), FName(TEXT("Idle")));
            ch->GetCharacterMovement()->Velocity = FVector(380.0, 0.0, 0.0);
            ch->GetMesh()->TickAnimation(0.05f);
            CHECK_EQ(sm->GetCurrentStateName(), FName(TEXT("Run")));

            ch->GetCharacterMovement()->SetMovementMode(MOVE_Falling);
            ch->GetMesh()->TickAnimation(0.05f);
            CHECK_EQ(sm->GetCurrentStateName(), FName(TEXT("JumpStart")));

            ch->GetCharacterMovement()->SetMovementMode(MOVE_Walking);
            ch->GetCharacterMovement()->Velocity = FVector::ZeroVector;
            ch->GetMesh()->TickAnimation(0.05f);
            CHECK_EQ(sm->GetCurrentStateName(), FName(TEXT("JumpLand")));
        }
    }

    // 2. Binary VFX System decoder (NS_Explosion.uasset)
    const fs::path vfx_path = ar_content / "ActionRoguelike/VFX/NS_Explosion.uasset";
    if (fs::is_regular_file(vfx_path)) {
        UVioParticleSystem* vfx = nullptr;
        ooovio::FVioVfxDecodeReport rep{};
        CHECK(ooovio::ExtractUAssetVfxSystem(vfx_path.string(), vfx, nullptr, &rep));
        CHECK(vfx != nullptr);
        CHECK(vfx->GetNumEmitters() >= 1);
        auto* pcomp = NewObject<UVioParticleComponent>(nullptr, FName(TEXT("TestExplosion")));
        pcomp->SetAsset(vfx);
        pcomp->TickParticles(0.05f);
        CHECK(pcomp->GetActiveParticleCount() > 0);
    }

    // 3. Binary UI WidgetBlueprint decoder (Main_HUD.uasset)
    const fs::path hud_path = ar_content / "ActionRoguelike/UI/Main_HUD.uasset";
    if (fs::is_regular_file(hud_path)) {
        UUserWidget* ui = nullptr;
        ooovio::FVioWidgetDecodeReport rep{};
        CHECK(ooovio::ExtractUAssetWidgetBlueprint(hud_path.string(), ui, nullptr, &rep));
        CHECK(ui != nullptr);
        CHECK(ui->GetRootWidget() != nullptr);
        CHECK(rep.total_widget_count >= 1);
        ooovio::ClearUIViewport();
        ui->AddToViewport(0);
        std::vector<ooovio::GpuHudQuad> quads;
        ooovio::EmitUIViewportQuads(1280, 720, nullptr, quads);
        CHECK(!quads.empty());
        ooovio::ClearUIViewport();
    }

    // 4. Binary Audio Graph decoder (MSS_Consumables_HealthPotion.uasset)
    const fs::path audio_path = ar_content / "ActionRoguelike/Audio/Consumables/MSS_Consumables_HealthPotion.uasset";
    if (fs::is_regular_file(audio_path)) {
        USoundCue* cue = nullptr;
        ooovio::AudioDSPGraph dsp;
        ooovio::FVioAudioGraphDecodeReport rep{};
        CHECK(ooovio::ExtractUAssetAudioGraph(audio_path.string(), cue, &dsp, nullptr, &rep));
        CHECK(cue != nullptr);
        CHECK(rep.wave_ref_count >= 1);
        CHECK(rep.dsp_node_count >= 3);
        float vol = 0.0f, pitch = 0.0f;
        std::vector<const USoundWave*> waves;
        CHECK(cue->EvaluateSoundCue(42ULL, vol, pitch, waves));
        CHECK(!waves.empty());
        float mono[128]{};
        dsp.ProcessMono(mono, 128, 48000);
        float energy = 0.0f;
        for (float s : mono) energy += std::fabs(s);
        CHECK(energy > 1e-4f);
    }

    // 5. Binary BodySetup (SM_Chest_Bottom.uasset) & PhysicsAsset (PA_Mannequin.uasset) -> Ragdoll
    const fs::path chest_path = ar_content / "ActionRoguelike/Meshes/SM_Chest_Bottom.uasset";
    if (fs::is_regular_file(chest_path)) {
        ooovio::FVioBodySetupData bs;
        CHECK(ooovio::ExtractUAssetBodySetup(chest_path.string(), bs));
        CHECK(bs.TotalShapeCount() >= 1u);
    }

    const fs::path pa_path = ar_content / "ActionRoguelike/Characters/Mannequins/Rigs/PA_Mannequin.uasset";
    if (fs::is_regular_file(pa_path)) {
        ooovio::FVioPhysicsAssetData pa;
        CHECK(ooovio::ExtractUAssetPhysicsAsset(pa_path.string(), pa));
        CHECK(pa.bodies.size() >= 10u);
        CHECK(pa.constraints.size() >= 10u);

        auto* skm = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ActionRoguelike/Characters/Mannequins/Meshes/SKM_Manny"));
        FReferenceSkeleton ref_skel = skm ? skm->GetRefSkeleton() : FReferenceSkeleton{};
        ooovio::VioArticulatedWorld aworld;
        auto ragdoll = ooovio::SpawnRagdollFromPhysicsAsset(aworld, pa, ref_skel,
                                                            FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 200.0), FVector::OneVector));
        CHECK(aworld.BodyCount() == pa.bodies.size());
        CHECK(!ragdoll.joint_ids.empty());
        aworld.Step(1.0 / 60.0, nullptr, 2, 4);
        CHECK(aworld.BodyCount() == pa.bodies.size());
    }
}
