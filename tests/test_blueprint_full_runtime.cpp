#include "test_framework.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/engine_host.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/uasset_data_decoders.h"
#include "ooovio/uasset_media_decoders.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_dynamic_mesh.h"
#include "ooovio/vio_script_vm.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/Engine/World.h"
#include "ue/EnhancedInput.h"
#include "ue/GameFramework/Character.h"
#include "ue/UI/UserWidget.h"

#include <cmath>
#include <filesystem>

namespace fs = std::filesystem;

namespace {

ooovio::VioScriptProgram MakeCallProgram(const std::string& fn_name,
                                         const std::vector<ooovio::VioScriptInstruction>& arg_insts) {
    using namespace ooovio;
    VioScriptProgram prog;
    prog.program_id = Uuid7::New();
    for (const auto& a : arg_insts) prog.instructions.push_back(a);
    VioScriptInstruction call;
    call.op = EExprToken::EX_CallNative;
    call.str_val = fn_name;
    call.arg_count = static_cast<uint8_t>(arg_insts.size());
    prog.instructions.push_back(call);
    VioScriptInstruction ret;
    ret.op = EExprToken::EX_Return;
    prog.instructions.push_back(ret);
    prog.CompileToBytecode();
    return prog;
}

ooovio::VioScriptInstruction MakeStrInst(const std::string& s) {
    ooovio::VioScriptInstruction i;
    i.op = ooovio::EExprToken::EX_StringConst;
    i.str_val = s;
    return i;
}

ooovio::VioScriptInstruction MakeIntInst(int64_t v) {
    ooovio::VioScriptInstruction i;
    i.op = ooovio::EExprToken::EX_IntConst;
    i.int_val = v;
    return i;
}

ooovio::VioScriptInstruction MakeDoubleInst(double v) {
    ooovio::VioScriptInstruction i;
    i.op = ooovio::EExprToken::EX_DoubleConst;
    i.double_val = v;
    return i;
}

ooovio::VioScriptInstruction MakeBoolInst(bool v) {
    ooovio::VioScriptInstruction i;
    i.op = v ? ooovio::EExprToken::EX_BoolTrue : ooovio::EExprToken::EX_BoolFalse;
    i.bool_val = v;
    return i;
}

ooovio::VioScriptInstruction MakeVecInst(const FVector& v) {
    ooovio::VioScriptInstruction i;
    i.op = ooovio::EExprToken::EX_VectorConst;
    i.vector_val = v;
    return i;
}

} // namespace

OOOVIO_TEST(BPFull_LatentActionsAndBlueprintMacros) {
    using namespace ooovio;
    FVioLatentActionManager::Get().ClearAll();
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("BPFullLatentWorld"));
    AActor* actor = world->SpawnActor<AActor>(FVector(10.0, 20.0, 30.0), FRotator::ZeroRotator);
    CHECK(actor != nullptr);
    auto* root_sc = NewObject<USceneComponent>(actor, TEXT("Root"));
    actor->SetRootComponent(root_sc);
    root_sc->RegisterComponent();
    actor->SetActorLocation(FVector(10.0, 20.0, 30.0));

    auto bp_asset = std::make_shared<FVioBlueprintAsset>();
    bp_asset->blueprint_id = Uuid7::New();
    bp_asset->functions["OnDelayResumed"] = MakeCallProgram("SetScriptVar", {MakeStrInst("DelayHit"), MakeIntInst(1)});
    bp_asset->functions["OnRetrigResumed"] = MakeCallProgram("SetScriptVar", {MakeStrInst("RetrigHit"), MakeIntInst(77)});
    bp_asset->functions["OnAsyncLoaded"] = MakeCallProgram("SetScriptVar", {MakeStrInst("AsyncLoaded"), MakeIntInst(1)});

    int for_each_sum = 0;
    VioScriptVM::Get().RegisterNativeFunction("BPFull_AccumItem", [&](UObject*, const std::vector<FVioScriptValue>& args) {
        if (!args.empty()) for_each_sum += static_cast<int>(args[0].AsInt());
        return FVioScriptValue::MakeInt(for_each_sum);
    });
    bp_asset->functions["LoopBody"] = MakeCallProgram("BPFull_AccumItem", {MakeIntInst(10)});

    auto* rt = NewObject<UVioBlueprintRuntimeComponent>(actor, TEXT("BPRuntime"));
    rt->BlueprintAsset = bp_asset;
    rt->RegisterComponent();

    RegisterStandardK2Natives(VioScriptVM::Get(), world);

    // 1. Delay latent action via K2 native
    FVioScriptValue delay_id;
    CHECK(MakeCallProgram("Delay", {MakeDoubleInst(0.5), MakeStrInst("OnDelayResumed")}).ExecuteOnVM(actor, &delay_id));
    CHECK(!delay_id.AsString().IsEmpty());
    CHECK_EQ(FVioLatentActionManager::Get().GetActiveCount(world), size_t(1));
    TickWorldBlueprintRuntimes(world, 0.3f);
    CHECK(rt->ScriptVariables.find("DelayHit") == rt->ScriptVariables.end());
    TickWorldBlueprintRuntimes(world, 0.25f);
    CHECK(rt->ScriptVariables.find("DelayHit") != rt->ScriptVariables.end());
    CHECK_EQ(rt->ScriptVariables["DelayHit"].AsInt(), int64_t(1));

    // 2. RetriggerableDelay resets timer and fires once
    int retrig_count = 0;
    rt->ScheduleRetriggerableDelay("debounce", 0.5f, "OnRetrigResumed", [&]() { ++retrig_count; });
    TickWorldBlueprintRuntimes(world, 0.35f);
    CHECK_EQ(retrig_count, 0);
    // Retrigger before expiry -> resets back to 0.5s
    rt->ScheduleRetriggerableDelay("debounce", 0.5f, "OnRetrigResumed", [&]() { ++retrig_count; });
    CHECK_EQ(FVioLatentActionManager::Get().GetActiveCount(world), size_t(1));
    TickWorldBlueprintRuntimes(world, 0.35f);
    CHECK_EQ(retrig_count, 0);
    TickWorldBlueprintRuntimes(world, 0.20f);
    CHECK_EQ(retrig_count, 1);
    CHECK_EQ(rt->ScriptVariables["RetrigHit"].AsInt(), int64_t(77));

    // 3. AsyncLoadClassAsset & LoadAssetBlocking
    UObject* loaded_cls = nullptr;
    rt->ScheduleAsyncLoadAsset("AActor", true, "OnAsyncLoaded", [&](UObject* obj) { loaded_cls = obj; });
    TickWorldBlueprintRuntimes(world, 0.016f);
    CHECK(loaded_cls != nullptr);
    CHECK_EQ(rt->ScriptVariables["AsyncLoaded"].AsInt(), int64_t(1));

    FVioScriptValue blocking_res;
    CHECK(MakeCallProgram("LoadAssetBlocking", {MakeStrInst("AActor")}).ExecuteOnVM(actor, &blocking_res));
    CHECK(blocking_res.IsObject() && blocking_res.AsObject() != nullptr);

    // 4. Blueprint macros: DoOnce / ResetDoOnce / FlipFlop / Gate / IsValid / EqualEqual_ObjectObject / ForEachLoop
    FVioScriptValue r;
    CHECK(MakeCallProgram("DoOnce", {MakeStrInst("m1")}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool());
    CHECK(MakeCallProgram("DoOnce", {MakeStrInst("m1")}).ExecuteOnVM(actor, &r));
    CHECK(!r.AsBool());
    CHECK(MakeCallProgram("ResetDoOnce", {MakeStrInst("m1")}).ExecuteOnVM(actor, &r));
    CHECK(MakeCallProgram("DoOnce", {MakeStrInst("m1")}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool());

    CHECK(MakeCallProgram("FlipFlop", {MakeStrInst("ff1")}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool());
    CHECK(MakeCallProgram("FlipFlop", {MakeStrInst("ff1")}).ExecuteOnVM(actor, &r));
    CHECK(!r.AsBool());
    CHECK(MakeCallProgram("FlipFlop", {MakeStrInst("ff1")}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool());

    CHECK(MakeCallProgram("Gate", {MakeStrInst("g1"), MakeStrInst("Enter"), MakeBoolInst(true)}).ExecuteOnVM(actor, &r));
    CHECK(!r.AsBool()); // started closed
    CHECK(MakeCallProgram("Gate", {MakeStrInst("g1"), MakeStrInst("Open")}).ExecuteOnVM(actor, &r));
    CHECK(MakeCallProgram("Gate", {MakeStrInst("g1"), MakeStrInst("Enter")}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool());
    CHECK(MakeCallProgram("Gate", {MakeStrInst("g1"), MakeStrInst("Toggle")}).ExecuteOnVM(actor, &r));
    CHECK(MakeCallProgram("Gate", {MakeStrInst("g1"), MakeStrInst("Enter")}).ExecuteOnVM(actor, &r));
    CHECK(!r.AsBool());

    CHECK(MakeCallProgram("IsValid", {}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool());
    CHECK(MakeCallProgram("EqualEqual_ObjectObject", {}).ExecuteOnVM(actor, &r));
    CHECK(r.AsBool()); // nullptr == nullptr

    // Unprefixed gameplay aliases (SetActorLocation / GetActorTransform / AddActorWorldOffset / RandomPointInBoundingBox)
    CHECK(MakeCallProgram("AddActorWorldOffset", {MakeVecInst(FVector(5.0, -5.0, 2.0))}).ExecuteOnVM(actor, &r));
    CHECK(actor->GetActorLocation().Equals(FVector(15.0, 15.0, 32.0), 1e-3));
    CHECK(MakeCallProgram("GetActorTransform", {}).ExecuteOnVM(actor, &r));
    CHECK(r.IsStruct());
    CHECK(MakeCallProgram("RandomPointInBoundingBox", {MakeVecInst(FVector(100, 0, 0)), MakeVecInst(FVector(10, 10, 10))}).ExecuteOnVM(actor, &r));
    CHECK(r.IsVector());
    CHECK(std::fabs(r.AsVector().X - 100.0) <= 10.001);

    // ForEachLoop over 3-element array via VioScriptVM bytecode
    VioScriptProgram fe_prog;
    fe_prog.program_id = Uuid7::New();
    fe_prog.instructions.push_back(MakeIntInst(1));
    fe_prog.instructions.push_back(MakeIntInst(2));
    fe_prog.instructions.push_back(MakeIntInst(3));
    VioScriptInstruction mk_arr;
    mk_arr.op = EExprToken::EX_MakeArray;
    mk_arr.element_count = 3;
    fe_prog.instructions.push_back(mk_arr);
    fe_prog.instructions.push_back(MakeStrInst("LoopBody"));
    VioScriptInstruction call_fe;
    call_fe.op = EExprToken::EX_CallNative;
    call_fe.str_val = "ForEachLoop";
    call_fe.arg_count = 2;
    fe_prog.instructions.push_back(call_fe);
    VioScriptInstruction ret_fe;
    ret_fe.op = EExprToken::EX_Return;
    fe_prog.instructions.push_back(ret_fe);
    CHECK(fe_prog.CompileToBytecode());
    FVioScriptValue fe_count;
    CHECK(fe_prog.ExecuteOnVM(actor, &fe_count));
    CHECK_EQ(fe_count.AsInt(), int64_t(3));
    CHECK_EQ(for_each_sum, 30);

    FVioLatentActionManager::Get().ClearWorld(world);
}

OOOVIO_TEST(BPFull_UmgButtonBlueprintDispatchAndClickWidget) {
    using namespace ooovio;
    ClearUIViewport();

    int clicked_from_bp = 0;
    int pressed_from_bp = 0;
    VioScriptVM::Get().RegisterNativeFunction("BPFull_OnPlayClicked", [&](UObject*, const std::vector<FVioScriptValue>&) {
        ++clicked_from_bp;
        return FVioScriptValue::MakeInt(clicked_from_bp);
    });
    VioScriptVM::Get().RegisterNativeFunction("BPFull_OnPlayPressed", [&](UObject*, const std::vector<FVioScriptValue>&) {
        ++pressed_from_bp;
        return FVioScriptValue::MakeInt(pressed_from_bp);
    });

    auto* uw = NewObject<UUserWidget>(nullptr, TEXT("WBP_MainMenu"));
    auto bp = std::make_shared<FVioBlueprintAsset>();
    bp->blueprint_id = Uuid7::New();
    bp->functions["BndEvt__WBP_MainMenu_Btn_Play_OnClicked"] = MakeCallProgram("BPFull_OnPlayClicked", {});
    bp->functions["BndEvt__WBP_MainMenu_Btn_Play_OnPressed"] = MakeCallProgram("BPFull_OnPlayPressed", {});
    uw->BlueprintAsset = bp;

    auto canvas = std::make_shared<FVioCanvasPanel>();
    auto btn = std::make_shared<FVioButton>();
    btn->SetContent(std::make_shared<FVioTextBlock>(TEXT("PLAY"), 1.2f));
    canvas->AddSlot(btn, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(100.0f, 120.0f, 200.0f, 60.0f));
    uw->RegisterNamedWidget("Btn_Play", btn);
    uw->SetRootWidget(canvas);
    uw->AddToViewport(5);

    const size_t bound = BindUserWidgetEventsToBlueprint(uw);
    CHECK_EQ(bound, size_t(2));

    // 1. Click by widget_name
    std::string clicked_name;
    CHECK(ClickUIViewportWidget("Btn_Play", -1.0f, -1.0f, 1280, 720, &clicked_name));
    CHECK_EQ(clicked_name, std::string("Btn_Play"));
    CHECK_EQ(pressed_from_bp, 1);
    CHECK_EQ(clicked_from_bp, 1);

    // 2. Click by screen coordinate (center of [100..300, 120..180] = (200, 150))
    clicked_name.clear();
    CHECK(ClickUIViewportWidget("", 200.0f, 150.0f, 1280, 720, &clicked_name));
    CHECK_EQ(clicked_name, std::string("Btn_Play"));
    CHECK_EQ(pressed_from_bp, 2);
    CHECK_EQ(clicked_from_bp, 2);

    ClearUIViewport();
}

OOOVIO_TEST(BPFull_BehaviorTreeBlueprintTaskAndService) {
    using namespace ooovio;
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("BPFullBTWorld"));
    auto* aic = world->SpawnActor<AAIController>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* pawn = world->SpawnActor<APawn>(FVector::ZeroVector, FRotator::ZeroRotator);
    aic->Possess(pawn);

    int exec_calls = 0;
    int tick_calls = 0;
    int service_calls = 0;
    VioScriptVM::Get().RegisterNativeFunction("BPFull_BT_OnExec", [&](UObject*, const std::vector<FVioScriptValue>&) {
        ++exec_calls;
        return FVioScriptValue::MakeBool(true);
    });
    VioScriptVM::Get().RegisterNativeFunction("BPFull_BT_OnTick", [&](UObject*, const std::vector<FVioScriptValue>&) {
        ++tick_calls;
        if (tick_calls >= 2) {
            MakeCallProgram("FinishExecute", {MakeBoolInst(true)}).ExecuteOnVM(nullptr);
        }
        return FVioScriptValue::MakeInt(tick_calls);
    });
    VioScriptVM::Get().RegisterNativeFunction("BPFull_BT_OnService", [&](UObject*, const std::vector<FVioScriptValue>&) {
        ++service_calls;
        return FVioScriptValue::MakeInt(service_calls);
    });

    auto task_bp = std::make_shared<FVioBlueprintAsset>();
    task_bp->functions["ReceiveExecuteAI"] = MakeCallProgram("BPFull_BT_OnExec", {});
    task_bp->functions["ReceiveTickAI"] = MakeCallProgram("BPFull_BT_OnTick", {});

    auto svc_bp = std::make_shared<FVioBlueprintAsset>();
    svc_bp->functions["ReceiveTickAI"] = MakeCallProgram("BPFull_BT_OnService", {});

    auto bp_task = std::make_shared<UBTTask_BlueprintBase>(TEXT("BTT_Harvest"));
    bp_task->BlueprintAsset = task_bp;
    auto bp_svc = std::make_shared<UBTService_BlueprintBase>(TEXT("BTS_ScanResources"), bp_task, 0.25f);
    bp_svc->BlueprintAsset = svc_bp;

    auto* bt = NewObject<UBehaviorTree>(aic, TEXT("BT_Villager"));
    bt->SetRootNode(bp_svc);
    CHECK(aic->RunBehaviorTree(bt));

    // Tick 1: service ticks once, task calls ReceiveExecuteAI -> InProgress
    aic->Tick(0.1f);
    CHECK_EQ(exec_calls, 1);
    CHECK_EQ(tick_calls, 0);
    CHECK_EQ(service_calls, 1);
    CHECK(aic->LastTreeResult == EBTNodeResult::InProgress);

    // Tick 2: task calls ReceiveTickAI (tick 1) -> still InProgress
    aic->Tick(0.1f);
    CHECK_EQ(tick_calls, 1);
    CHECK_EQ(service_calls, 1);
    CHECK(aic->LastTreeResult == EBTNodeResult::InProgress);

    // Tick 3: service interval elapsed (0.3s >= 0.25s) + task calls FinishExecute(true) -> Succeeded
    aic->Tick(0.1f);
    CHECK_EQ(tick_calls, 2);
    CHECK_EQ(service_calls, 2);
    CHECK(aic->LastTreeResult == EBTNodeResult::Succeeded);
}

OOOVIO_TEST(BPFull_DynamicMeshComponentAndK2Natives) {
    using namespace ooovio;
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("BPFullDynMeshWorld"));
    AActor* island = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* dm = NewObject<UVioDynamicMeshComponent>(island, TEXT("IslandMesh"));
    island->SetRootComponent(dm);
    dm->RegisterComponent();

    RegisterStandardK2Natives(VioScriptVM::Get(), world);

    FVioScriptValue res;
    CHECK(MakeCallProgram("AppendBox", {MakeVecInst(FVector(100.0, 100.0, 20.0)), MakeVecInst(FVector::ZeroVector)}).ExecuteOnVM(island, &res));
    CHECK_EQ(res.AsInt(), int64_t(12));

    CHECK(MakeCallProgram("AppendCylinder", {MakeDoubleInst(30.0), MakeDoubleInst(80.0), MakeIntInst(12), MakeVecInst(FVector(0.0, 0.0, 60.0))}).ExecuteOnVM(island, &res));
    CHECK(res.AsInt() >= 48);

    CHECK(MakeCallProgram("AppendDisc", {MakeDoubleInst(150.0), MakeIntInst(16), MakeVecInst(FVector(0.0, 0.0, -20.0))}).ExecuteOnVM(island, &res));
    CHECK_EQ(res.AsInt(), int64_t(16));

    const int32 verts_before_split = dm->GetVertexCount();
    CHECK(verts_before_split > 40);
    CHECK(MakeCallProgram("ApplyPerlinNoiseToMesh2D", {MakeDoubleInst(0.015), MakeDoubleInst(12.0), MakeDoubleInst(1.5)}).ExecuteOnVM(island, &res));
    CHECK(res.AsBool());

    CHECK(MakeCallProgram("ComputeSplitNormals", {}).ExecuteOnVM(island, &res));
    CHECK(res.AsBool());
    CHECK_EQ(dm->GetVertexCount(), dm->GetTriangleCount() * 3);

    CHECK(MakeCallProgram("CommitDynamicMesh", {MakeBoolInst(true)}).ExecuteOnVM(island, &res));
    CHECK(res.AsBool());
    CHECK_EQ(dm->GetNumSections(), 1);
    CHECK(dm->GeometryRevision >= 1u);

    // BVH collision trace hits the committed dynamic mesh island
    FHitResult hit;
    bool did_hit = world->LineTraceSingleByChannel(hit, FVector(0.0, 0.0, 300.0), FVector(0.0, 0.0, -300.0), ECC_WorldStatic);
    CHECK(did_hit);
    CHECK(hit.bBlockingHit);
}

OOOVIO_TEST(BPFull_CropoutRealAssetsVerification) {
    using namespace ooovio;
    const std::string root = ooovio_test::CropoutRoot();
    std::error_code ec;
    if (!fs::exists(root + "/CropoutSampleProject.uproject", ec)) {
        return; // Guarded when optional external Cropout fixture is absent
    }

    // 1. Verify DataTables (DT_Buidables & DT_Jobs)
    FVioDecodedDataTable dt_build, dt_jobs;
    CHECK(ExtractUAssetDataTable(root + "/Content/Blueprint/Interactable/Extras/DT_Buidables.uasset", dt_build));
    CHECK(dt_build.rows.size() > 0u);
    CHECK(ExtractUAssetDataTable(root + "/Content/Blueprint/Villagers/DT_Jobs.uasset", dt_jobs));
    CHECK(dt_jobs.rows.size() > 0u);

    // 2. Verify EnhancedInput IMC_BaseInput
    std::string imc_path = root + "/Content/Blueprint/Core/Player/Input/IMC_BaseInput.uasset";
    if (fs::exists(imc_path, ec)) {
        ParsedUAsset imc_asset;
        CHECK(LoadUAssetFile(imc_path, imc_asset, false));
        CHECK(imc_asset.exports.size() > 0u);
    }

    // 3. Verify Village.umap & MainMenu.umap load cleanly via authentic Blueprint-only execution (no hardcoded bootstrap)
    ProjectBootstrapResult boot;
    CHECK(BootstrapProjectWorld(
        root + "/CropoutSampleProject.uproject",
        root + "/Content/Village.umap",
        {}, 1280, 720, boot));
    CHECK(boot.ok);
    CHECK(boot.world != nullptr);
    CHECK(boot.world->Actors.Num() >= 14);
    TickWorldBlueprintRuntimes(boot.world, 0.016f);

    ProjectBootstrapResult mm_boot;
    CHECK(BootstrapProjectWorld(
        root + "/CropoutSampleProject.uproject",
        root + "/Content/MainMenu.umap",
        {}, 1280, 720, mm_boot));
    CHECK(mm_boot.ok);
    CHECK(mm_boot.world != nullptr);
    CHECK(GetUIViewportWidgetsSummary().size() >= 2u);
}

OOOVIO_TEST(BPFull_ExecuteUbergraphEntryPointAndRenderTarget2D) {
    using namespace ooovio;
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("UbergraphTestWorld"));
    AActor* actor = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);

    // Build an ExecuteUbergraph program with two distinct source_byte_offset entry points:
    //   offset 10 -> returns 111
    //   offset 40 -> returns 222
    VioScriptProgram uber;
    uber.program_id = Uuid7::New();
    VioScriptInstruction i0 = MakeIntInst(111); i0.source_byte_offset = 10u;
    VioScriptInstruction r0; r0.op = EExprToken::EX_Return; r0.source_byte_offset = 14u;
    VioScriptInstruction i1 = MakeIntInst(222); i1.source_byte_offset = 40u;
    VioScriptInstruction r1; r1.op = EExprToken::EX_Return; r1.source_byte_offset = 44u;
    uber.instructions = {i0, r0, i1, r1};
    CHECK(uber.CompileToBytecode());

    auto bp = std::make_shared<FVioBlueprintAsset>();
    bp->functions["ExecuteUbergraph_TestBP"] = std::move(uber);
    bp->functions["CallEntry40"] = MakeCallProgram("ExecuteUbergraph_TestBP", {MakeIntInst(40)});

    auto* rt = NewObject<UVioBlueprintRuntimeComponent>(actor, TEXT("UberRT"));
    rt->BlueprintAsset = bp;
    rt->RegisterComponent();

    FVioScriptValue rv;
    CHECK(rt->CallUbergraphEntryPoint(10u, "ExecuteUbergraph_TestBP", &rv));
    CHECK_EQ(rv.AsInt(), int64_t(111));

    // Calling via EX_CallNative "ExecuteUbergraph_TestBP"(40) routes through VioScriptVM's UbergraphHandler!
    CHECK(rt->CallFunction("CallEntry40", &rv));
    CHECK_EQ(rv.AsInt(), int64_t(222));

    // Test FVioRenderTarget2D K2 natives (Create -> Clear -> DrawCircle -> Sample)
    RegisterStandardK2Natives(VioScriptVM::Get(), world);
    FVioScriptValue rt_id_val;
    CHECK(MakeCallProgram("CreateRenderTarget2D", {MakeIntInst(32), MakeIntInst(32)}).ExecuteOnVM(actor, &rt_id_val));
    const std::string rt_str = rt_id_val.AsString().Std();
    CHECK(!rt_str.empty());

    CHECK(MakeCallProgram("ClearRenderTarget2D", {MakeStrInst(rt_str), MakeDoubleInst(0.0), MakeDoubleInst(0.0), MakeDoubleInst(0.0), MakeDoubleInst(1.0)}).ExecuteOnVM(actor));
    CHECK(MakeCallProgram("DrawCircleToRenderTarget2D", {MakeStrInst(rt_str), MakeDoubleInst(0.5), MakeDoubleInst(0.5), MakeDoubleInst(0.35), MakeDoubleInst(1.0)}).ExecuteOnVM(actor));

    FVioScriptValue center_px, corner_px;
    CHECK(MakeCallProgram("SampleRenderTargetPixel", {MakeStrInst(rt_str), MakeDoubleInst(0.5), MakeDoubleInst(0.5)}).ExecuteOnVM(actor, &center_px));
    CHECK(MakeCallProgram("SampleRenderTargetPixel", {MakeStrInst(rt_str), MakeDoubleInst(0.02), MakeDoubleInst(0.02)}).ExecuteOnVM(actor, &corner_px));
    CHECK(center_px.AsVector().X > 0.8);
    CHECK(corner_px.AsVector().X < 0.05);
}
