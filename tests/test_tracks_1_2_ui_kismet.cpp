#include "test_framework.h"
#include "ooovio/vio_ui.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/uasset_bytecode.h"
#include "ue/CoreMinimal.h"
#include "ue/Blueprint/UserWidget.h"
#include "ue/Blueprint/UserWidgetPool.h"
#include "ue/Blueprint/WidgetLayoutLibrary.h"
#include "ue/Components/CanvasPanel.h"
#include "ue/Components/Overlay.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Engine/GameplayStatics.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/UI/UserWidget.h"

#include <cmath>
#include <memory>

namespace {

class UTestFloatingBarWidget : public UUserWidget {
    OOOVIO_DECLARE_CLASS(UTestFloatingBarWidget, UUserWidget, Test)
public:
    UOverlay* ParentOverlay = nullptr;
    AActor* AttachedActor = nullptr;
    int TickCount = 0;

    virtual void NativeTick(const FGeometry& MyGeometry, float InDeltaTime) override {
        (void)MyGeometry;
        (void)InDeltaTime;
        ++TickCount;
        if (AttachedActor && ParentOverlay) {
            FVector2D screen;
            if (UGameplayStatics::ProjectWorldToScreen(GetOwningPlayer(),
                                                       AttachedActor->GetActorLocation() + FVector(0.0, 0.0, 120.0),
                                                       screen)) {
                ParentOverlay->SetRenderTranslation(screen);
            }
        }
    }
};

} // namespace

OOOVIO_TEST(Track1_NestedUserWidgetTickRenderTransformProjectionAndAnim) {
    using namespace ooovio;
    ClearUIViewport();

    auto world = std::make_unique<UWorld>();
    auto* pc = world->SpawnActor<APlayerController>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* target = world->SpawnActor<AActor>(FVector(500.0, 80.0, 0.0), FRotator::ZeroRotator);
    auto* target_root = NewObject<USceneComponent>(target, TEXT("TargetRoot"));
    target->SetRootComponent(target_root);
    target->SetActorLocation(FVector(500.0, 80.0, 0.0));

    // Build a simple perspective projection looking down +X from origin (identity-like VP for deterministic screen check)
    // Use fallback camera projection via PlayerController at origin looking +X!
    auto* hud = CreateWidget<UUserWidget>(pc);
    auto* canvas = NewObject<UCanvasPanel>(hud, TEXT("MainCanvasPanel"));
    hud->SetRootWidget(canvas->VioCanvas);
    hud->AddToViewport(0);

    // Attach nested child UUserWidget (floating world bar) onto MainCanvasPanel
    auto* child = CreateWidget<UTestFloatingBarWidget>(pc);
    auto* ov = NewObject<UOverlay>(child, TEXT("ParentOverlay"));
    auto bar = std::make_shared<FVioProgressBar>(0.75f, FVector2D(100.0, 14.0));
    ov->VioOverlay->AddSlot(bar);
    child->SetRootWidget(ov->VioOverlay);
    child->RegisterNamedWidget("HealthBar", bar);
    child->ParentOverlay = ov;
    child->AttachedActor = target;

    canvas->AddChild(child);
    CHECK(child->TickCount == 0);

    // TickUIWidgets must tick the nested child UUserWidget's 2-arg NativeTick and update ParentOverlay RenderTranslation!
    TickUIWidgets(0.016f);
    CHECK(child->TickCount == 1);
    CHECK(ov->VioOverlay->RenderTranslation.X > 640.0); // target is at +Y=80 (right of center)
    CHECK(ov->VioOverlay->RenderTranslation.Y < 360.0); // target+120Z is above horizon

    // Emit quads and verify the arranged quad shifted by RenderTranslation!
    std::vector<GpuHudQuad> quads;
    EmitUIViewportQuads(1280, 720, pc, quads);
    CHECK(!quads.empty());
    bool found_shifted = false;
    for (const auto& q : quads) {
        if (q.x > 640.0f && q.y < 360.0f) {
            found_shifted = true;
            break;
        }
    }
    CHECK(found_shifted);

    // Verify UMG WidgetAnimation fades RenderOpacity & shifts RenderTranslation
    auto anim = std::make_shared<FVioWidgetAnimation>();
    anim->Name = "FadeUp";
    anim->Duration = 0.5f;
    FVioWidgetAnimTrack op_track;
    op_track.TargetWidgetId = bar->WidgetId;
    op_track.Property = EVioWidgetAnimProp::Opacity;
    op_track.Keys = {{0.0f, 1.0f, true}, {0.5f, 0.25f, true}};
    anim->Tracks.push_back(op_track);

    Uuid7 pid = child->PlayAnimation(anim, 0.0f, 1, 1.0f);
    CHECK(pid.IsValid());
    TickUIWidgets(0.25f);
    CHECK(bar->RenderOpacity < 0.7f && bar->RenderOpacity > 0.5f);
    TickUIWidgets(0.30f);
    CHECK(std::fabs(bar->RenderOpacity - 0.25f) < 0.02f);

    // Verify Blueprint VM property delegate binding updates ProgressBar percent automatically
    auto bp = std::make_shared<FVioBlueprintAsset>();
    VioScriptProgram prog;
    VioScriptInstruction cval;
    cval.op = EExprToken::EX_FloatConst;
    cval.float_val = 0.42f;
    VioScriptInstruction ret;
    ret.op = EExprToken::EX_Return;
    prog.instructions.push_back(cval);
    prog.instructions.push_back(ret);
    CHECK(prog.CompileToBytecode());
    bp->functions["GetPercent_HealthBar"] = std::move(prog);
    child->BlueprintAsset = bp;
    child->bBlueprintDelegatesRegistered = false;
    child->RegisterBlueprintDelegateBindings();
    CHECK(!child->BlueprintDelegateBindings.empty());
    child->EvaluateBindings();
    CHECK(std::fabs(bar->Percent - 0.42f) < 1e-3f);

    // Verify FUserWidgetPool recycles instance without reallocating
    FUserWidgetPool pool;
    pool.SetDefaultPlayerController(pc);
    UUserWidget* w1 = pool.GetOrCreateInstance<UUserWidget>(UUserWidget::StaticClass());
    CHECK(w1 != nullptr);
    Uuid7 w1_id = w1->ObjectId;
    pool.Release(w1);
    UUserWidget* w2 = pool.GetOrCreateInstance<UUserWidget>(UUserWidget::StaticClass());
    CHECK(w2 != nullptr && w2->ObjectId == w1_id);

    // Verify RemoveFromParent detaches nested child and stops ticking
    child->RemoveFromParent();
    int prev_ticks = child->TickCount;
    TickUIWidgets(0.016f);
    CHECK(child->TickCount == prev_ticks);

    ClearUIViewport();
}

OOOVIO_TEST(Track2_KismetContainerSetMapStructOpcodesLatentMoveAndBpOverride) {
    using namespace ooovio;

    // 1. Test new VioScriptVM container opcodes (ArrayAdd/Find/Length/Remove, MapAdd/Find/Remove, SetAdd/Contains, StructSetField, MetaCast)
    FVioScriptBytecodeBuilder b;
    // Build array [10, 20], add 30 -> length 3 -> find 20 == 1 -> remove idx 0 -> length 2
    b.EmitIntConst(10).EmitIntConst(20).EmitMakeArray(2).EmitStoreLocal(0);
    b.EmitLoadLocal(0).EmitIntConst(30).EmitArrayAdd();
    b.EmitLoadLocal(0).EmitArrayLength().EmitStoreLocal(1); // 3
    b.EmitLoadLocal(0).EmitIntConst(20).EmitArrayFind().EmitStoreLocal(2); // 1
    b.EmitLoadLocal(0).EmitIntConst(0).EmitArrayRemove();
    b.EmitLoadLocal(0).EmitArrayLength().EmitStoreLocal(3); // 2

    // Build map {"hp": 100}, add "mp": 50, find "mp" == 50, remove "hp"
    b.EmitStringConst("hp").EmitIntConst(100).EmitMakeMap(1).EmitStoreLocal(4);
    b.EmitLoadLocal(4).EmitStringConst("mp").EmitIntConst(50).EmitMapAdd();
    b.EmitLoadLocal(4).EmitStringConst("mp").EmitMapFind().EmitStoreLocal(5); // 50
    b.EmitLoadLocal(4).EmitStringConst("hp").EmitMapRemove();

    // Build set {"fire"}, add "ice", check contains "ice" == true
    b.EmitStringConst("fire").EmitMakeSet(1).EmitStoreLocal(6);
    b.EmitLoadLocal(6).EmitStringConst("ice").EmitSetAdd();
    b.EmitLoadLocal(6).EmitStringConst("ice").EmitSetContains().EmitStoreLocal(7); // true

    // Struct set/get field
    b.EmitStringConst("x").EmitIntConst(7).EmitMakeStruct("FTestPoint", 1).EmitStoreLocal(8);
    b.EmitLoadLocal(8).EmitIntConst(42).EmitStructSetField("y");
    b.EmitLoadLocal(8).EmitStructGetField("y").EmitStoreLocal(9); // 42

    // Compute checksum = local1(3) + local2(1) + local3(2) + local5(50) + (local7 ? 1 : 0) + local9(42) = 99
    b.EmitLoadLocal(1).EmitLoadLocal(2).EmitAdd()
     .EmitLoadLocal(3).EmitAdd()
     .EmitLoadLocal(5).EmitAdd()
     .EmitLoadLocal(7).EmitAdd()
     .EmitLoadLocal(9).EmitAdd()
     .EmitReturn();

    UFunction fn;
    fn.Name = FName("TestContainers");
    fn.Script = b.Build();
    FVioScriptValue ret;
    CHECK(VioScriptVM::Get().ExecuteFunction(nullptr, &fn, &ret));
    CHECK(ret.AsInt() == 99);

    // 2. Test Latent MoveComponentTo + PlayMontageAndWait + Multi-track Timeline + InvokeBlueprintEvent
    auto world = std::make_unique<UWorld>();
    auto* act = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* sc = NewObject<USceneComponent>(act, TEXT("MoverRoot"));
    act->SetRootComponent(sc);
    sc->RegisterComponent();

    bool move_done = false;
    FVioLatentActionManager::Get().ScheduleMoveComponentTo(
        world.get(), act, sc, FVector(100.0, 200.0, 50.0), FRotator(0.0, 90.0, 0.0),
        0.5f, true, true, true, {},
        [&](const FVioScriptValue&) { move_done = true; });

    for (int i = 0; i < 6; ++i) {
        FVioLatentActionManager::Get().TickWorld(world.get(), 0.1f);
    }
    CHECK(move_done);
    CHECK((sc->GetRelativeLocation() - FVector(100.0, 200.0, 50.0)).Size() < 1e-2);
    CHECK(std::fabs(sc->GetRelativeRotation().Yaw - 90.0) < 1.0);

    // Multi-track Vector & Color Timeline
    FVioTimelineInstance tl;
    tl.length = 1.0f;
    tl.vector_keys = {{0.0f, FVector(0, 0, 0)}, {1.0f, FVector(10, 20, 30)}};
    tl.color_keys = {{0.0f, FLinearColor(0, 0, 0, 1)}, {1.0f, FLinearColor(1, 0.5f, 0.25f, 1)}};
    FVector last_v;
    FLinearColor last_c;
    tl.on_update_vector = [&](const FVector& v) { last_v = v; };
    tl.on_update_color = [&](const FLinearColor& c) { last_c = c; };
    tl.PlayFromStart();
    tl.Tick(0.5f);
    CHECK((last_v - FVector(5, 10, 15)).Size() < 1e-3);
    CHECK(std::fabs(last_c.R - 0.5f) < 1e-3f && std::fabs(last_c.G - 0.25f) < 1e-3f);

    // C++ <-> Blueprint InvokeBlueprintEvent override thunk
    auto* bp_rt = NewObject<UVioBlueprintRuntimeComponent>(act, TEXT("BpRuntime"));
    act->OwnedComponents.Add(bp_rt);
    bp_rt->BlueprintAsset = std::make_shared<FVioBlueprintAsset>();
    VioScriptProgram ev_prog;
    VioScriptInstruction i1; i1.op = EExprToken::EX_IntConst; i1.int_val = 777;
    VioScriptInstruction i2; i2.op = EExprToken::EX_Return;
    ev_prog.instructions.push_back(i1);
    ev_prog.instructions.push_back(i2);
    CHECK(ev_prog.CompileToBytecode());
    bp_rt->BlueprintAsset->functions["OnCustomInteract"] = std::move(ev_prog);

    FVioScriptValue ev_ret;
    CHECK(InvokeBlueprintEvent(act, "OnCustomInteract", {}, &ev_ret));
    CHECK(ev_ret.AsInt() == 777);

    FVioLatentActionManager::Get().ClearWorld(world.get());
}
