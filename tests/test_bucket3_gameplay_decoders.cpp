#include "test_framework.h"
#include "ooovio/audio.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/uasset_data_decoders.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_script_vm.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Curves/CurveLinearColor.h"
#include "ue/Curves/CurveVector.h"
#include "ue/Engine/CurveTable.h"
#include "ue/Engine/World.h"
#include "ue/GameplayEffect.h"
#include "ue/LevelSequence.h"
#include "ue/LevelSequencePlayer.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(Bucket3_BlueprintVMContainersLatentsDispatchersInterfacesAndK2) {
    auto& vm = ooovio::VioScriptVM::Get();
    UWorld* world = NewObject<UWorld>(nullptr, FName(TEXT("BPWorld")));
    ooovio::RegisterStandardK2Natives(vm, world);
    CHECK(vm.RegisteredNativeCount() >= 60u);

    // 1. Containers (Array / Map / Struct) via K2 natives
    ooovio::FVioScriptValue arr, len_v, elem_v;
    CHECK(vm.CallNativeDirect("K2_ArrayMake", world, {ooovio::FVioScriptValue::MakeInt(10), ooovio::FVioScriptValue::MakeInt(20)}, &arr));
    CHECK(arr.IsArray());
    CHECK(vm.CallNativeDirect("K2_ArrayAdd", world, {arr, ooovio::FVioScriptValue::MakeInt(30)}));
    CHECK(vm.CallNativeDirect("K2_ArrayLength", world, {arr}, &len_v));
    CHECK_EQ(len_v.AsInt(), 3);
    CHECK(vm.CallNativeDirect("K2_ArrayGet", world, {arr, ooovio::FVioScriptValue::MakeInt(2)}, &elem_v));
    CHECK_EQ(elem_v.AsInt(), 30);

    ooovio::FVioScriptValue mp, found;
    CHECK(vm.CallNativeDirect("K2_MapMake", world, {}, &mp));
    CHECK(vm.CallNativeDirect("K2_MapAdd", world, {mp, ooovio::FVioScriptValue::MakeString("Power"), ooovio::FVioScriptValue::MakeDouble(99.5)}));
    CHECK(vm.CallNativeDirect("K2_MapFind", world, {mp, ooovio::FVioScriptValue::MakeString("Power")}, &found));
    CHECK(std::fabs(found.AsDouble() - 99.5) < 1e-5);

    ooovio::FVioScriptValue st, st_val;
    CHECK(vm.CallNativeDirect("K2_StructMake", world, {ooovio::FVioScriptValue::MakeString("FItemInfo")}, &st));
    CHECK(vm.CallNativeDirect("K2_StructSet", world, {st, ooovio::FVioScriptValue::MakeString("Cost"), ooovio::FVioScriptValue::MakeInt(250)}));
    CHECK(vm.CallNativeDirect("K2_StructGet", world, {st, ooovio::FVioScriptValue::MakeString("Cost")}, &st_val));
    CHECK_EQ(st_val.AsInt(), 250);

    // 2. Math & Vector K2 natives
    ooovio::FVioScriptValue clamped, vdist;
    CHECK(vm.CallNativeDirect("K2_Clamp", world, {ooovio::FVioScriptValue::MakeDouble(15.0), ooovio::FVioScriptValue::MakeDouble(0.0), ooovio::FVioScriptValue::MakeDouble(10.0)}, &clamped));
    CHECK(std::fabs(clamped.AsDouble() - 10.0) < 1e-5);
    CHECK(vm.CallNativeDirect("K2_VectorDistance", world, {ooovio::FVioScriptValue::MakeVector(FVector(0,0,0)), ooovio::FVioScriptValue::MakeVector(FVector(3,4,0))}, &vdist));
    CHECK(std::fabs(vdist.AsDouble() - 5.0) < 1e-5);

    // 3. Latent Delay, Timeline, Event Dispatcher & Blueprint Interface
    AActor* act = world->SpawnActor<AActor>(FVector(0.0, 0.0, 0.0), FRotator::ZeroRotator);
    auto* rt = NewObject<ooovio::UVioBlueprintRuntimeComponent>(act);
    rt->RegisterComponent();

    bool delay_fired = false;
    rt->ScheduleDelay(0.25f, "", [&]() { delay_fired = true; });
    rt->TickLatentAndTimelines(0.15f);
    CHECK(!delay_fired);
    rt->TickLatentAndTimelines(0.15f);
    CHECK(delay_fired);

    float last_tl_val = -1.0f;
    bool tl_finished = false;
    ooovio::FVioTimelineInstance tl;
    tl.name = "DoorOpen";
    tl.length = 1.0f;
    tl.keys = {{0.0f, 0.0f}, {1.0f, 90.0f}};
    tl.on_update = [&](float v) { last_tl_val = v; };
    tl.on_finished = [&]() { tl_finished = true; };
    ooovio::Uuid7 tl_id = rt->AddTimeline(std::move(tl));
    rt->FindTimeline(tl_id)->PlayFromStart();
    rt->TickLatentAndTimelines(0.5f);
    CHECK(std::fabs(last_tl_val - 45.0f) < 1.0f);
    CHECK(!tl_finished);
    rt->TickLatentAndTimelines(0.6f);
    CHECK(tl_finished);
    CHECK(std::fabs(last_tl_val - 90.0f) < 1e-3f);

    double disp_sum = 0.0;
    auto& disp = rt->GetOrCreateDispatcher("OnHealthChanged");
    ooovio::Uuid7 bid = disp.Bind([&](const std::vector<ooovio::FVioScriptValue>& a) {
        if (!a.empty()) disp_sum += a[0].AsDouble();
    });
    disp.Broadcast({ooovio::FVioScriptValue::MakeDouble(42.0)});
    CHECK(std::fabs(disp_sum - 42.0) < 1e-5);
    CHECK(disp.Unbind(bid));

    auto& ireg = ooovio::FVioBlueprintInterfaceRegistry::Get();
    ireg.RegisterImplementation(act->ObjectId, "IInteractable", "Interact",
        [](const std::vector<ooovio::FVioScriptValue>& a) {
            return ooovio::FVioScriptValue::MakeInt(a.empty() ? 1 : a[0].AsInt() * 2);
        });
    CHECK(ireg.ImplementsInterface(act->ObjectId, "IInteractable"));
    ooovio::FVioScriptValue iret;
    CHECK(ireg.CallInterfaceMessage(act->ObjectId, "IInteractable", "Interact", {ooovio::FVioScriptValue::MakeInt(21)}, &iret));
    CHECK_EQ(iret.AsInt(), 42);
    ireg.UnregisterActor(act->ObjectId);
}

OOOVIO_TEST(Bucket3_DelaunayBlendSpaceAnimGraphAndStreamingAudio) {
    // 1. Build 4-bone skeleton & 2D Bowyer-Watson Delaunay BlendSpace
    FReferenceSkeleton skel;
    auto addBone = [&](const TCHAR* nm, int32 parent, const FTransform& xf) {
        skel.RefBoneInfo.Add({FName(nm), parent});
        skel.RefBonePose.Add(xf);
    };
    addBone(TEXT("Root"), INDEX_NONE, FTransform::Identity);
    addBone(TEXT("Spine"), 0, FTransform(FRotator::ZeroRotator, FVector(0, 0, 50)));
    addBone(TEXT("Arm"), 1, FTransform(FRotator::ZeroRotator, FVector(0, 30, 0)));
    addBone(TEXT("Hand"), 2, FTransform(FRotator::ZeroRotator, FVector(0, 30, 0)));

    auto makePoseSeq = [&](const char* name, double root_x, double spine_z) {
        auto* seq = NewObject<UAnimSequence>(nullptr, FName(name));
        seq->SequenceLength = 1.0f;
        FRawAnimSequenceTrack tr0; tr0.BoneName = FName(TEXT("Root"));
        tr0.PosKeys.Add(FVector(root_x, 0, 0));
        FRawAnimSequenceTrack tr1; tr1.BoneName = FName(TEXT("Spine"));
        tr1.PosKeys.Add(FVector(0, 0, spine_z));
        seq->BoneTracks.Add(tr0);
        seq->BoneTracks.Add(tr1);
        return seq;
    };

    auto* bs = NewObject<UBlendSpace>(nullptr, FName(TEXT("BS_2DLocomotion")));
    bs->Samples.Add({makePoseSeq("S00", 0.0, 50.0), FVector2D(0.0, 0.0)});
    bs->Samples.Add({makePoseSeq("S10", 100.0, 50.0), FVector2D(1.0, 0.0)});
    bs->Samples.Add({makePoseSeq("S01", 0.0, 150.0), FVector2D(0.0, 1.0)});
    bs->Samples.Add({makePoseSeq("S11", 100.0, 150.0), FVector2D(1.0, 1.0)});
    bs->RebuildTriangulation();
    CHECK(bs->CachedTriangles.Num() >= 2);

    TArray<FTransform> pose;
    bs->EvaluatePose(FVector2D(0.5, 0.5), 0.0f, skel, pose);
    CHECK(std::fabs(pose[0].Translation.X - 50.0) < 1.0);
    CHECK(std::fabs(pose[1].Translation.Z - 100.0) < 1.0);

    // 2. Full chained FVioAnimGraphRuntime (BlendSpace -> Layered Per-Bone -> 2D AimOffset -> Two-Bone IK)
    FVioAnimGraphRuntime graph;
    graph.BaseBlendSpace = bs;
    graph.BaseBlendInput = FVector2D(0.5, 0.5);
    graph.LayeredOverlaySeq = makePoseSeq("UpperBody", 999.0, 80.0);
    graph.LayeredBranchRootBone = 1; // Spine & children
    graph.LayeredBlendDepth = 1;
    graph.LayeredAlpha = 1.0f;
    FVioAnimGraphTwoBoneIKNode ik;
    ik.RootBoneIdx = 1; ik.JointBoneIdx = 2; ik.EndBoneIdx = 3;
    ik.TargetComponentSpace = FVector(50.0, 50.0, 110.0);
    ik.Weight = 1.0f;
    graph.TwoBoneIKNodes.Add(ik);

    TArray<FTransform> out_pose;
    graph.Evaluate(0.016f, skel, out_pose);
    CHECK_EQ(out_pose.Num(), 4);
    // Root stayed near BaseBlendSpace X=50 (not overwritten by overlay's 999)
    CHECK(std::fabs(out_pose[0].Translation.X - 50.0) < 2.0);

    // 3. FVioStreamingAudioSource: 64 KB bounded ring-buffer WAV PCM16 streaming + seek + loop
    std::vector<uint8_t> wav;
    const uint32_t sample_rate = 48000;
    const uint32_t num_frames = 96000; // 2.0 seconds = 192 KB PCM (> 3x 64 KB chunk!)
    const uint32_t data_bytes = num_frames * 2u;
    auto pushU16 = [&](uint16_t v) { wav.push_back(v & 255); wav.push_back((v >> 8) & 255); };
    auto pushU32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) wav.push_back((v >> (i * 8)) & 255); };
    wav.insert(wav.end(), {'R','I','F','F'}); pushU32(36 + data_bytes);
    wav.insert(wav.end(), {'W','A','V','E','f','m','t',' '}); pushU32(16);
    pushU16(1); pushU16(1); pushU32(sample_rate); pushU32(sample_rate * 2); pushU16(2); pushU16(16);
    wav.insert(wav.end(), {'d','a','t','a'}); pushU32(data_bytes);
    for (uint32_t i = 0; i < num_frames; ++i) {
        int16_t s = static_cast<int16_t>(std::sin(2.0 * 3.14159265 * 440.0 * i / sample_rate) * 16000.0);
        pushU16(static_cast<uint16_t>(s));
    }

    ooovio::FVioStreamingAudioSource streamer;
    CHECK(streamer.OpenMemory(wav.data(), wav.size()));
    streamer.SetLooping(true);
    std::vector<float> pcm_block(4096, 0.0f);
    size_t got = streamer.ReadPCMFrames(pcm_block.data(), 4096);
    CHECK_EQ(got, 4096u);
    CHECK(streamer.SeekSeconds(1.0));
    CHECK_EQ(streamer.GetStats().current_frame, 48000u);
    // Read past end -> loops seamlessly
    for (int k = 0; k < 20; ++k) CHECK_EQ(streamer.ReadPCMFrames(pcm_block.data(), 4096), 4096u);
    auto st = streamer.GetStats();
    CHECK(st.chunks_read >= 3u);
    CHECK(st.ring_buffer_capacity_bytes == 65536u);
}

OOOVIO_TEST(Bucket3_RealActionRoguelikeBinaryDataDecodersAndCompatHeaders) {
    // 1. Verify new clean-room compat headers work end-to-end
    auto* ct = NewObject<UCurveTable>();
    FRichCurve rc; rc.AddKey(0.0f, 10.0f); rc.AddKey(10.0f, 50.0f);
    ct->AddCurve(FName(TEXT("Damage")), rc);
    FCurveTableRowHandle handle{ct, FName(TEXT("Damage"))};
    float eval_y = 0.0f;
    CHECK(handle.Eval(5.0f, &eval_y));
    CHECK(std::fabs(eval_y - 30.0f) < 1e-3f);

    auto* clc = NewObject<UCurveLinearColor>();
    clc->FloatCurves[0].AddKey(0.0f, 1.0f);
    CHECK(std::fabs(clc->GetLinearColorValue(0.0f).R - 1.0f) < 1e-4f);

    auto* cv = NewObject<UCurveVector>();
    cv->FloatCurves[2].AddKey(0.0f, 123.0f);
    CHECK(std::fabs(cv->GetVectorValue(0.0f).Z - 123.0) < 1e-4);

    auto* asc = NewObject<UAbilitySystemComponent>();
    asc->SetNumericAttributeBase(FName(TEXT("Health")), 100.0f);
    auto* ge = NewObject<UGameplayEffect>();
    ge->Modifiers.Add({FName(TEXT("Health")), EGameplayModOp::Additive, -25.0f});
    asc->ApplyGameplayEffectToSelf(ge);
    CHECK(std::fabs(asc->GetNumericAttribute(FName(TEXT("Health"))) - 75.0f) < 1e-4f);

    auto* ls = NewObject<ULevelSequence>();
    ls->SetDuration(4.0);
    auto* lsp = ULevelSequencePlayer::CreateLevelSequencePlayer(nullptr, ls);
    CHECK(lsp != nullptr && std::fabs(ls->GetDuration() - 4.0) < 1e-4);

    // 2. Verify binary .uasset data decoders against real unmodified ActionRoguelike assets (if present on machine)
    const std::string ar = ooovio_test::ActionRoguelikeRoot() + "/Content/ActionRoguelike";
    if (fs::is_directory(ar)) {
        ooovio::FVioDecodedDataTable dt;
        CHECK(ooovio::ExtractUAssetDataTable(ar + "/Monsters/DT_Monsters.uasset", dt));
        CHECK(!dt.table_name.empty());
        CHECK(!dt.rows.empty());

        ooovio::FVioDecodedCurveFloat curve;
        CHECK(ooovio::ExtractUAssetCurveFloat(ar + "/Curves/SpawnCreditsCurve.uasset", curve));
        CHECK(!curve.curve_name.empty());
        CHECK(!curve.keys.empty());
        CHECK(std::isfinite(curve.Evaluate(curve.keys.front().time)));

        ooovio::FVioDecodedDataAsset da;
        CHECK(ooovio::ExtractUAssetDataAsset(ar + "/Projectiles/DA_ProjectileConfigAI.uasset", da));
        CHECK(!da.asset_class.empty());
        CHECK(!da.referenced_assets.empty() || !da.numbers.empty());

        ooovio::FVioDecodedInputAction ia;
        CHECK(ooovio::ExtractUAssetInputAction(ar + "/Input/IA_Move.uasset", ia));
        CHECK_EQ(ia.action_name, "IA_Move");
        CHECK(ia.value_type == ooovio::EVioDecodedInputValueType::Axis2D);

        ooovio::FVioDecodedInputMappingContext imc;
        CHECK(ooovio::ExtractUAssetInputMappingContext(ar + "/Input/IMC_PlayerDefault.uasset", imc));
        CHECK_EQ(imc.context_name, "IMC_PlayerDefault");
        CHECK(!imc.mappings.empty());

        ooovio::FVioDecodedBehaviorTree bt;
        CHECK(ooovio::ExtractUAssetBehaviorTree(ar + "/AI/MinionRangedBT.uasset", bt));
        CHECK_EQ(bt.tree_name, "MinionRangedBT");
        CHECK(bt.nodes.size() >= 5u);

        ooovio::FVioDecodedBlackboard bb;
        CHECK(ooovio::ExtractUAssetBlackboard(ar + "/AI/MinionRangedBB.uasset", bb));
        CHECK_EQ(bb.blackboard_name, "MinionRangedBB");
        CHECK(!bb.keys.empty());
    }
}
