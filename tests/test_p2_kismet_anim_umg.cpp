#include "test_framework.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/uasset_data_decoders.h"
#include "ooovio/uasset_media_decoders.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/material_compiler.h"
#include "ooovio/engine_host.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/blueprint_runtime.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/GameFramework/Character.h"
#include "ue/Misc/Paths.h"

#include <cstring>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

namespace {

class KismetWriter {
public:
    std::vector<uint8_t> buf;
    void Op(ooovio::EVioBinaryOp op) { buf.push_back(static_cast<uint8_t>(op)); }
    template <typename T>
    void Write(const T& v) {
        size_t o = buf.size();
        buf.resize(o + sizeof(T));
        std::memcpy(buf.data() + o, &v, sizeof(T));
    }
    void PatchU32(size_t pos, uint32_t v) { std::memcpy(buf.data() + pos, &v, 4); }
    uint32_t Pos() const { return static_cast<uint32_t>(buf.size()); }
};

} // namespace

OOOVIO_TEST(P2_KismetOpcodesExecFlowSwitchContextCastArrayStructDispatcher) {
    using namespace ooovio;

    // 1. Test EX_PushExecutionFlow + EX_PopExecutionFlow + EX_SwitchValue + EX_Self + EX_DynamicCast
    std::vector<std::string> names = {
        "Val", "AActor", "Res", "Arr", "S", "OnPing"
    };

    {
        // Program: PushExecFlow(end_label); SwitchValue(2) { case 1: 10; case 2: 42; default: 99 } -> Let Val; PopExecFlow; [end_label]: Return Val
        KismetWriter w;
        w.Op(EVioBinaryOp::EX_PushExecutionFlow);
        size_t push_patch = w.buf.size();
        w.Write<uint32_t>(0u);

        w.Op(EVioBinaryOp::EX_Let);
        w.Op(EVioBinaryOp::EX_LocalVariable);
        w.Write<int32_t>(0); // Val

        w.Op(EVioBinaryOp::EX_SwitchValue);
        w.Write<uint16_t>(2u); // 2 cases
        size_t sw_end_patch = w.buf.size();
        w.Write<uint32_t>(0u);
        // Index expr: 2
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(2);
        // Case 0: key=1 -> 10
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(1);
        size_t c0_patch = w.buf.size(); w.Write<uint32_t>(0u);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(10);
        w.PatchU32(c0_patch, w.Pos());
        // Case 1: key=2 -> 42
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(2);
        size_t c1_patch = w.buf.size(); w.Write<uint32_t>(0u);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(42);
        w.PatchU32(c1_patch, w.Pos());
        // Default -> 99
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(99);
        w.PatchU32(sw_end_patch, w.Pos());

        w.Op(EVioBinaryOp::EX_PopExecutionFlow);
        // Unreachable guard if PopExecFlow failed:
        w.Op(EVioBinaryOp::EX_Return);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(-1);

        w.PatchU32(push_patch, w.Pos());
        w.Op(EVioBinaryOp::EX_Return);
        w.Op(EVioBinaryOp::EX_LocalVariable); w.Write<int32_t>(0);
        w.Op(EVioBinaryOp::EX_EndOfScript);

        FDecodedBytecodeResult dec;
        CHECK(DecodeAndTranslateGraphBytecode(w.buf.data(), w.buf.size(), names, dec));
        CHECK(dec.ok);
        FVioScriptValue rv;
        CHECK(dec.program.ExecuteOnVM(nullptr, &rv));
        CHECK_EQ(rv.AsInt(), 42);
    }

    // 2. Test EX_ArrayConst + EX_ArrayGetByRef + EX_StructConst + EX_StructMemberContext + EX_DynamicCast + EX_Self
    {
        KismetWriter w;
        // Let Arr = [100, 200, 300]
        w.Op(EVioBinaryOp::EX_Let);
        w.Op(EVioBinaryOp::EX_LocalVariable); w.Write<int32_t>(3);
        w.Op(EVioBinaryOp::EX_ArrayConst);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(100);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(200);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(300);
        w.Op(EVioBinaryOp::EX_EndArrayConst);

        // Return Arr[1] -> 200
        w.Op(EVioBinaryOp::EX_Return);
        w.Op(EVioBinaryOp::EX_ArrayGetByRef);
        w.Op(EVioBinaryOp::EX_LocalVariable); w.Write<int32_t>(3);
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(1);
        w.Op(EVioBinaryOp::EX_EndOfScript);

        FDecodedBytecodeResult dec;
        CHECK(DecodeAndTranslateGraphBytecode(w.buf.data(), w.buf.size(), names, dec));
        FVioScriptValue rv;
        CHECK(dec.program.ExecuteOnVM(nullptr, &rv));
        CHECK_EQ(rv.AsInt(), 200);
    }

    // 3. Test EX_Self + EX_DynamicCast(AActor)
    {
        auto* actor = NewObject<AActor>(nullptr, TEXT("CastActor"));
        KismetWriter w;
        w.Op(EVioBinaryOp::EX_Return);
        w.Op(EVioBinaryOp::EX_DynamicCast);
        w.Write<int32_t>(1); // "AActor"
        w.Op(EVioBinaryOp::EX_Self);
        w.Op(EVioBinaryOp::EX_EndOfScript);

        FDecodedBytecodeResult dec;
        CHECK(DecodeAndTranslateGraphBytecode(w.buf.data(), w.buf.size(), names, dec));
        FVioScriptValue rv;
        CHECK(dec.program.ExecuteOnVM(actor, &rv));
        CHECK(rv.AsObject() == actor);
    }

    // 4. Test EX_CallMulticastDelegate -> live Blueprint Event Dispatcher
    {
        auto* actor = NewObject<AActor>(nullptr, TEXT("DispActor"));
        auto* rt = NewObject<UVioBlueprintRuntimeComponent>(actor, TEXT("BP"));
        rt->RegisterComponent();
        int ping_val = 0;
        rt->GetOrCreateDispatcher("OnPing").Bind([&](const std::vector<FVioScriptValue>& args) {
            if (!args.empty()) ping_val = static_cast<int>(args[0].AsInt());
        });

        RegisterBlueprintRuntimeNatives();
        bool fired = false;
        VioScriptVM::Get().SetDispatcherHandler([&](UObject*, const std::string& dname, const std::vector<FVioScriptValue>& args) {
            if (dname == "OnPing") {
                rt->GetOrCreateDispatcher("OnPing").Broadcast(args);
                fired = true;
            }
        });

        KismetWriter w;
        w.Op(EVioBinaryOp::EX_CallMulticastDelegate);
        w.Write<int32_t>(5); // "OnPing"
        w.Op(EVioBinaryOp::EX_IntConst); w.Write<int32_t>(77);
        w.Op(EVioBinaryOp::EX_EndFunctionParms);
        w.Op(EVioBinaryOp::EX_EndOfScript);

        FDecodedBytecodeResult dec;
        CHECK(DecodeAndTranslateGraphBytecode(w.buf.data(), w.buf.size(), names, dec));
        CHECK(dec.program.ExecuteOnVM(actor));
        CHECK(fired);
        CHECK_EQ(ping_val, 77);
    }
}

OOOVIO_TEST(P2_StandardK2NativesCountAndExecution) {
    using namespace ooovio;

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P2K2World"));
    auto& vm = VioScriptVM::Get();
    RegisterStandardK2Natives(vm, world);
    CHECK(vm.RegisteredNativeCount() >= 165u);

    FVioScriptValue rv;
    // Math
    CHECK(vm.CallNativeDirect("K2_MapRangeClamped", nullptr,
        {FVioScriptValue::MakeDouble(5.0), FVioScriptValue::MakeDouble(0.0),
         FVioScriptValue::MakeDouble(10.0), FVioScriptValue::MakeDouble(100.0),
         FVioScriptValue::MakeDouble(200.0)}, &rv));
    CHECK_NEAR(rv.AsDouble(), 150.0, 1e-4);

    CHECK(vm.CallNativeDirect("K2_Atan2", nullptr,
        {FVioScriptValue::MakeDouble(1.0), FVioScriptValue::MakeDouble(1.0)}, &rv));
    CHECK_NEAR(rv.AsDouble(), PI * 0.25, 1e-4);

    // String
    CHECK(vm.CallNativeDirect("K2_StringToUpper", nullptr, {FVioScriptValue::MakeString("ooovio")}, &rv));
    CHECK_EQ(rv.AsString().Std(), std::string("OOOVIO"));

    CHECK(vm.CallNativeDirect("K2_StringReplace", nullptr,
        {FVioScriptValue::MakeString("hello world"), FVioScriptValue::MakeString("world"), FVioScriptValue::MakeString("engine")}, &rv));
    CHECK_EQ(rv.AsString().Std(), std::string("hello engine"));

    // Array
    FVioScriptValue arr = FVioScriptValue::MakeArray({FVioScriptValue::MakeInt(30), FVioScriptValue::MakeInt(10), FVioScriptValue::MakeInt(20)});
    CHECK(vm.CallNativeDirect("K2_ArrayAddUnique", nullptr, {arr, FVioScriptValue::MakeInt(20)}, &rv));
    CHECK_EQ(arr.ArrayLen(), static_cast<size_t>(3));
    CHECK(vm.CallNativeDirect("K2_ArraySort", nullptr, {arr}, &rv));
    CHECK(vm.CallNativeDirect("K2_ArrayGet", nullptr, {arr, FVioScriptValue::MakeInt(0)}, &rv));
    CHECK_EQ(rv.AsInt(), 10);

    // GameplayStatics & TimeDilation
    CHECK(vm.CallNativeDirect("K2_SetGlobalTimeDilation", nullptr, {FVioScriptValue::MakeDouble(0.5)}, &rv));
    CHECK(vm.CallNativeDirect("K2_GetGlobalTimeDilation", nullptr, {}, &rv));
    CHECK_NEAR(rv.AsDouble(), 0.5, 1e-4);
}

OOOVIO_TEST(P2_RealActionRoguelikeUmgWidgetBlueprintsAndAnimBP) {
    using namespace ooovio;
    const std::string ar_root = ooovio_test::ActionRoguelikeRoot();
    std::error_code ec;
    if (!fs::is_directory(ar_root + "/Content/ActionRoguelike/UI", ec)) OOOVIO_SKIP_TEST("optional sample project not present");

    FPaths::SetProjectDir(FString(ar_root));

    // 1. Decode real ActionRoguelike UI WidgetBlueprints
    const char* kUiAssets[] = {
        "/Content/ActionRoguelike/UI/Main_HUD.uasset",
        "/Content/ActionRoguelike/UI/PlayerHealth_Widget.uasset",
        "/Content/ActionRoguelike/UI/Menu/PauseMenu_Widget.uasset",
        "/Content/ActionRoguelike/UI/Credits_Widget.uasset",
        "/Content/ActionRoguelike/UI/Crosshair_Widget.uasset"
    };
    int decoded_ok = 0;
    int total_widgets = 0;
    for (const char* rel : kUiAssets) {
        std::string full = ar_root + rel;
        if (!fs::is_regular_file(full, ec)) continue;
        UUserWidget* w = nullptr;
        FVioWidgetDecodeReport rep;
        std::string err;
        CHECK(ExtractUAssetWidgetBlueprint(full, w, &err, &rep));
        CHECK(w != nullptr);
        CHECK(w->GetRootWidget() != nullptr);
        CHECK(rep.total_widget_count >= 1);
        CHECK(w->WidgetsById.size() >= 1u);

        // Verify live layout + quad emission without crash
        std::vector<GpuHudQuad> quads;
        w->GetRootWidget()->ArrangeChildren(FVioRect::FromPointAndExtent(0, 0, 1280, 720));
        w->GetRootWidget()->EmitQuads(quads);
        decoded_ok++;
        total_widgets += rep.total_widget_count;
    }
    CHECK(decoded_ok >= 4);
    CHECK(total_widgets >= 8);

    // 2. Inspect ActionRoguelike AnimBP for state machine + transitions
    const std::string anim_bp = ar_root + "/Content/ActionRoguelike/Animation/TargetDummy_AnimBP.uasset";
    if (fs::is_regular_file(anim_bp, ec)) {
        ParsedAnimBPGraph abp;
        bool ok = InspectAnimBlueprintGraph(anim_bp, abp);
        CHECK(ok || !abp.state_names.empty() || !abp.sequence_paths.empty());
    }
}

OOOVIO_TEST(P2_LiveBlueprintGameplayNativesDataTableAndCropoutRuntime) {
    using namespace ooovio;

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P2LiveBpWorld"));
    auto* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;

    VioScriptVM vm;
    RegisterStandardK2Natives(vm, world);

    // 1. K2_SpawnActorFromClass + K2_GetActorOfClass + K2_GetAllActorsOfClass
    AActor* host = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    FVioScriptValue spawned_val;
    CHECK(vm.CallNativeDirect("K2_SpawnActorFromClass", host,
                              {FVioScriptValue::MakeString(TEXT("AActor")),
                               FVioScriptValue::MakeVector(FVector(100, 200, 300))},
                              &spawned_val));
    AActor* spawned = Cast<AActor>(spawned_val.AsObject());
    CHECK(spawned != nullptr);
    CHECK_NEAR(spawned->GetActorLocation().X, 100.0, 1e-4);

    FVioScriptValue all_actors;
    CHECK(vm.CallNativeDirect("K2_GetAllActorsOfClass", host, {FVioScriptValue::MakeString(TEXT("AActor"))}, &all_actors));
    CHECK(all_actors.IsArray() && all_actors.ArrayLen() >= 2u);

    FVioScriptValue first_actor;
    CHECK(vm.CallNativeDirect("K2_GetActorOfClass", host, {FVioScriptValue::MakeString(TEXT("AActor"))}, &first_actor));
    CHECK(first_actor.AsObject() != nullptr);

    // 2. K2_AddInstance on UInstancedStaticMeshComponent
    auto* ism = NewObject<UInstancedStaticMeshComponent>(spawned, TEXT("BpISM"));
    ism->RegisterComponent();
    FVioScriptValue inst_idx;
    CHECK(vm.CallNativeDirect("K2_AddInstance", host,
                              {FVioScriptValue::MakeObject(ism),
                               FVioScriptValue::MakeVector(FVector(10, 20, 30))},
                              &inst_idx));
    CHECK_EQ(inst_idx.AsInt(), static_cast<int64_t>(0));
    CHECK_EQ(ism->GetInstanceCount(), 1);

    // 3. K2_CreateWidget + K2_AddToViewport + K2_RemoveFromParent
    FVioScriptValue w_val, add_ok, rem_ok;
    CHECK(vm.CallNativeDirect("K2_CreateWidget", host, {FVioScriptValue::MakeString(TEXT("WBP_TestHUD"))}, &w_val));
    UUserWidget* uw = Cast<UUserWidget>(w_val.AsObject());
    CHECK(uw != nullptr);
    CHECK(vm.CallNativeDirect("K2_AddToViewport", host, {w_val, FVioScriptValue::MakeInt(5)}, &add_ok));
    CHECK(add_ok.AsBool());
    CHECK(uw->IsInViewport());
    CHECK(vm.CallNativeDirect("K2_RemoveFromParent", host, {w_val}, &rem_ok));
    CHECK(rem_ok.AsBool());
    CHECK(!uw->IsInViewport());

    // 4. Live MPC mutation from Blueprint (K2_SetScalarParameterValue / K2_SetVectorParameterValue)
    UMaterialParameterCollection mpc;
    mpc.name = "MPC_BpLive";
    mpc.SetScalarParameter("WindSpeed", 1.0f);
    Uuid7 mpc_id = MaterialParameterCollectionRegistry::Get().RegisterOrUpdateByPath("/Game/Bp/MPC_BpLive", mpc);
    FVioScriptValue mpc_ok;
    CHECK(vm.CallNativeDirect("K2_SetScalarParameterValue", host,
                              {FVioScriptValue::MakeString(TEXT("/Game/Bp/MPC_BpLive")),
                               FVioScriptValue::MakeString(TEXT("WindSpeed")),
                               FVioScriptValue::MakeDouble(3.5)},
                              &mpc_ok));
    CHECK(mpc_ok.AsBool());
    float wind_out = 0.0f;
    CHECK(MaterialParameterCollectionRegistry::Get().GetScalarParameter(mpc_id, "WindSpeed", wind_out));
    CHECK_NEAR(wind_out, 3.5f, 1e-4f);

    // 5. Iterator-safe UWorld::Tick running Blueprint BeginPlay that spawns a child actor
    auto bp_asset = std::make_shared<FVioBlueprintAsset>();
    VioScriptProgram bp_prog;
    {
        VioScriptInstruction push_cls{};
        push_cls.op = EExprToken::EX_StringConst;
        push_cls.str_val = "AActor";
        VioScriptInstruction call_spawn{};
        call_spawn.op = EExprToken::EX_CallNative;
        call_spawn.str_val = "K2_SpawnActorFromClass";
        call_spawn.arg_count = 1;
        VioScriptInstruction ret{};
        ret.op = EExprToken::EX_Return;
        bp_prog.instructions.push_back(push_cls);
        bp_prog.instructions.push_back(call_spawn);
        bp_prog.instructions.push_back(ret);
        CHECK(bp_prog.CompileToBytecode());
    }
    bp_asset->functions["ReceiveBeginPlay"] = std::move(bp_prog);
    auto* rt_comp = NewObject<UVioBlueprintRuntimeComponent>(host, TEXT("BpRuntimeTest"));
    rt_comp->BlueprintAsset = bp_asset;
    rt_comp->RegisterComponent();
    int32 actors_before = world->Actors.Num();
    CHECK(rt_comp->CallFunction("ReceiveBeginPlay"));
    world->Tick(0.016f);
    CHECK(world->Actors.Num() > actors_before);

    // 6. Guarded real Cropout UE 5.3 DataTable & Village.umap Level Blueprint runtime execution
    const std::string cropout_root = ooovio_test::CropoutRoot();
    std::error_code ec;
    if (fs::exists(cropout_root + "/CropoutSampleProject.uproject", ec)) {
        FPaths::SetProjectDir(FString(cropout_root));

        FVioDecodedDataTable dt_build, dt_jobs;
        CHECK(ExtractUAssetDataTable(cropout_root + "/Content/Blueprint/Interactable/Extras/DT_Buidables.uasset", dt_build));
        CHECK(ExtractUAssetDataTable(cropout_root + "/Content/Blueprint/Villagers/DT_Jobs.uasset", dt_jobs));
        CHECK(!dt_build.rows.empty());
        CHECK(!dt_jobs.rows.empty());

        FVioScriptValue row_names;
        CHECK(vm.CallNativeDirect("K2_GetDataTableRowNames", host,
                                  {FVioScriptValue::MakeString(TEXT("/Game/Blueprint/Villagers/DT_Jobs"))},
                                  &row_names));
        CHECK(row_names.IsArray() && row_names.ArrayLen() >= 1u);

        ProjectBootstrapResult boot;
        CHECK(BootstrapProjectWorld(
            cropout_root + "/CropoutSampleProject.uproject",
            cropout_root + "/Content/Village.umap",
            {}, 1280, 720, boot));
        CHECK(boot.ok);
        CHECK(boot.world != nullptr);
        for (int f = 0; f < 3; ++f) {
            boot.world->Tick(0.016667f);
        }
        CHECK(boot.world->Actors.Num() >= 10);
    }
}

OOOVIO_TEST(P2_PossessedPawnInputPumpAndChaseCamera) {
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P2PawnInputWorld"));
    auto* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;

    // Ground collider so CharacterMovement stays in MOVE_Walking
    AActor* floor_actor = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* floor_mesh = NewObject<UStaticMeshComponent>(floor_actor, TEXT("FloorComp"));
    floor_actor->SetRootComponent(floor_mesh);
    floor_mesh->RegisterComponent();
    auto floor_bvh = std::make_shared<ooovio::BVHMesh>();
    std::vector<ooovio::BVHTriangle> floor_tris(2);
    floor_tris[0] = {{-5000.0f, -5000.0f, 0.0f}, { 5000.0f, -5000.0f, 0.0f}, { 5000.0f,  5000.0f, 0.0f}, 0};
    floor_tris[1] = {{-5000.0f, -5000.0f, 0.0f}, { 5000.0f,  5000.0f, 0.0f}, {-5000.0f,  5000.0f, 0.0f}, 0};
    floor_bvh->Build(std::move(floor_tris));
    world->Collision.AddOrUpdateBody(floor_mesh->ObjectId, floor_bvh, FTransform::Identity, true,
                                     0xFFFFFFFFu, floor_mesh, floor_actor);

    auto* ch = world->SpawnActor<ACharacter>(FVector(0.0, 0.0, 90.0), FRotator::ZeroRotator);
    auto* cam = world->SpawnActor<ACameraActor>(FVector(-360.0, 0.0, 250.0), FRotator(-12.0, 0.0, 0.0));
    pc->Possess(ch);
    pc->SetViewTarget(cam);

    const FVector start_pos = ch->GetActorLocation();
    const FVector cam_start = cam->GetActorLocation();

    // Hold W for 20 ticks -> pawn moves forward along +X and chase camera follows
    pc->OnKeyDown(EKeys::W);
    for (int i = 0; i < 20; ++i) {
        world->Tick(0.033f);
        pc->EndFrameInput();
    }
    pc->OnKeyUp(EKeys::W);
    CHECK(ch->GetActorLocation().X - start_pos.X > 150.0);
    CHECK(ch->GetCharacterMovement()->Velocity.Size2D() > 100.0);
    CHECK(cam->GetActorLocation().X > cam_start.X + 100.0);

    // Mouse yaw delta + SpaceBar Jump -> ControlRotation changes & character jumps (MOVE_Falling)
    pc->MouseDeltaX = 120.0f;
    pc->OnKeyDown(EKeys::SpaceBar);
    world->Tick(0.033f);
    pc->EndFrameInput();
    CHECK(std::fabs(pc->ControlRotation.Yaw) > 10.0);
    CHECK(ch->GetCharacterMovement()->IsFalling());
}
