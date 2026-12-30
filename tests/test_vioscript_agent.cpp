#include "test_framework.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/agent_api.h"
#include "ue/Engine/VioScript.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cstddef>
#include <string>

namespace {

class AVioScriptTestActor : public AActor {
    OOOVIO_DECLARE_CLASS(AVioScriptTestActor, AActor, Test)
public:
    bool bActive = false;
    int32 Score = 0;
    int64 TotalTicks = 0;
    float Speed = 0.f;
    double Energy = 0.0;
    FString Label;
    FVector TargetPos = FVector::ZeroVector;
    int32 NativeCalls = 0;

    static void RegisterReflectionOnce(AVioScriptTestActor* Sample) {
        static bool bRegistered = false;
        if (bRegistered) return;
        bRegistered = true;

        UClass* Cls = StaticClass();
        auto OffsetOf = [Sample](const void* Member) -> size_t {
            return static_cast<size_t>(
                reinterpret_cast<const uint8*>(Member) - reinterpret_cast<const uint8*>(Sample));
        };

        Cls->AddProperty(FName(TEXT("bActive")), EPropertyType::Bool, OffsetOf(&Sample->bActive), sizeof(bool), "bool");
        Cls->AddProperty(FName(TEXT("Score")), EPropertyType::Int32, OffsetOf(&Sample->Score), sizeof(int32), "int32");
        Cls->AddProperty(FName(TEXT("TotalTicks")), EPropertyType::Int64, OffsetOf(&Sample->TotalTicks), sizeof(int64), "int64");
        Cls->AddProperty(FName(TEXT("Speed")), EPropertyType::Float, OffsetOf(&Sample->Speed), sizeof(float), "float");
        Cls->AddProperty(FName(TEXT("Energy")), EPropertyType::Double, OffsetOf(&Sample->Energy), sizeof(double), "double");
        Cls->AddProperty(FName(TEXT("Label")), EPropertyType::FString, OffsetOf(&Sample->Label), sizeof(FString), "FString");
        Cls->AddProperty(FName(TEXT("TargetPos")), EPropertyType::FVector, OffsetOf(&Sample->TargetPos), sizeof(FVector), "FVector");

        Cls->AddFunction(FName(TEXT("ApplyBonus")), [](UObject* Ctx, void* RawParams) {
            auto* Self = Cast<AVioScriptTestActor>(Ctx);
            auto* Params = static_cast<ooovio::FVioScriptNativeParams*>(RawParams);
            if (!Self || !Params) return;
            Self->NativeCalls++;
            int64_t Base = Params->Args.size() > 0 ? Params->Args[0].AsInt() : 0;
            int64_t Mult = Params->Args.size() > 1 ? Params->Args[1].AsInt() : 1;
            Params->ReturnValue = ooovio::FVioScriptValue::MakeInt(Base * Mult + 5);
        });
    }
};

} // namespace

OOOVIO_TEST(vioscript_vm_loops_branches_and_uobject_properties) {
    using namespace ooovio;

    UWorld* World = NewObject<UWorld>();
    auto* Actor = World->SpawnActor<AVioScriptTestActor>();
    auto* Root = NewObject<USceneComponent>(Actor);
    Actor->SetRootComponent(Root);
    Root->RegisterComponent();

    AVioScriptTestActor::RegisterReflectionOnce(Actor);

    // Build a UVioScriptAsset inheriting from AVioScriptTestActor
    auto* BP = NewObject<UVioScriptAsset>();
    BP->ParentClass = AVioScriptTestActor::StaticClass();
    UVioScriptClass* BpClass = BP->Compile("BP_TestActor_C");
    CHECK(BpClass != nullptr);
    CHECK(BpClass->ClassId.IsValid());
    CHECK(BpClass->IsChildOf(AVioScriptTestActor::StaticClass()));
    Actor->ObjectClass = BpClass;

    // 1. Loop summing 1..10 (== 55) using local slots: slot 0 = sum, slot 1 = i
    {
        FVioScriptBytecodeBuilder B;
        B.EmitIntConst(0).EmitStoreLocal(0);  // sum = 0
        B.EmitIntConst(1).EmitStoreLocal(1);  // i = 1

        uint32_t LoopStart = B.CurrentOffset();
        // Condition: !(i > 10)  (i.e. i <= 10)
        B.EmitLoadLocal(1).EmitIntConst(10).EmitGreater().EmitNot();
        uint32_t JumpOut = B.EmitJumpIfNot();

        // sum = sum + i
        B.EmitLoadLocal(0).EmitLoadLocal(1).EmitAdd().EmitStoreLocal(0);
        // i = i + 1
        B.EmitLoadLocal(1).EmitIntConst(1).EmitAdd().EmitStoreLocal(1);
        B.EmitJump(LoopStart);

        B.PatchJump(JumpOut);
        B.EmitLoadLocal(0).EmitReturn().EmitEnd();

        UFunction* SumFn = BP->AddFunctionBytecode(FName(TEXT("Sum1To10")), B.Build());
        CHECK(SumFn != nullptr);
        CHECK(SumFn->FunctionId.IsValid());

        FVioScriptValue Result;
        CHECK(VioScriptVM::Get().ExecuteFunction(Actor, SumFn, &Result));
        CHECK(Result.IsInt());
        CHECK_EQ(Result.AsInt(), 55);
    }

    // 2. Conditional branch + script call + native function call
    {
        // Helper script function: DoubleValue(arg0) -> arg0 * 2
        FVioScriptBytecodeBuilder Helper;
        Helper.EmitLoadLocal(0).EmitIntConst(2).EmitMul().EmitReturn().EmitEnd();
        BP->AddFunctionBytecode(FName(TEXT("DoubleValue")), Helper.Build());

        // BranchAndCall(arg0): if (arg0 == 10) return ApplyBonus(DoubleValue(arg0), 3) else return -1
        FVioScriptBytecodeBuilder B;
        B.EmitLoadLocal(0).EmitIntConst(10).EmitEqual();
        uint32_t ElseJump = B.EmitJumpIfNot();

        B.EmitLoadLocal(0)
            .EmitCallScript(TEXT("DoubleValue"), 1)
            .EmitIntConst(3)
            .EmitCallNative(TEXT("ApplyBonus"), 2)
            .EmitReturn();

        B.PatchJump(ElseJump);
        B.EmitIntConst(-1).EmitReturn().EmitEnd();

        BP->AddFunctionBytecode(FName(TEXT("BranchAndCall")), B.Build());

        FVioScriptValue TrueBranchRes;
        CHECK(BpClass->ExecuteEvent(Actor, FName(TEXT("BranchAndCall")), &TrueBranchRes, {FVioScriptValue::MakeInt(10)}));
        // DoubleValue(10) = 20; ApplyBonus(20, 3) = 20 * 3 + 5 = 65
        CHECK_EQ(TrueBranchRes.AsInt(), 65);
        CHECK_EQ(Actor->NativeCalls, 1);

        FVioScriptValue FalseBranchRes;
        CHECK(BpClass->ExecuteEvent(Actor, FName(TEXT("BranchAndCall")), &FalseBranchRes, {FVioScriptValue::MakeInt(7)}));
        CHECK_EQ(FalseBranchRes.AsInt(), -1);
        CHECK_EQ(Actor->NativeCalls, 1);
    }

    // 3. Direct FProperty read/write across Bool, Int32, Int64, Float, Double, FString, FVector + EX_SetActorLocation
    {
        Actor->bActive = false;
        Actor->Score = 10;
        Actor->TotalTicks = 100;
        Actor->Speed = 2.5f;
        Actor->Energy = 12.25;
        Actor->Label = TEXT("Init");
        Actor->TargetPos = FVector(10.0, 20.0, 30.0);

        FVioScriptBytecodeBuilder B;
        // bActive = !bActive (true)
        B.EmitLoadProp(TEXT("bActive")).EmitNot().EmitStoreProp(TEXT("bActive"));
        // Score = Score + 32 (42)
        B.EmitLoadProp(TEXT("Score")).EmitIntConst(32).EmitAdd().EmitStoreProp(TEXT("Score"));
        // TotalTicks = TotalTicks * 3 (300)
        B.EmitLoadProp(TEXT("TotalTicks")).EmitIntConst(3).EmitMul().EmitStoreProp(TEXT("TotalTicks"));
        // Speed = Speed * 2.0 (5.0f)
        B.EmitLoadProp(TEXT("Speed")).EmitFloatConst(2.0f).EmitMul().EmitStoreProp(TEXT("Speed"));
        // Energy = Energy + 7.75 (20.0)
        B.EmitLoadProp(TEXT("Energy")).EmitDoubleConst(7.75).EmitAdd().EmitStoreProp(TEXT("Energy"));
        // Label = Label + "_Updated"
        B.EmitLoadProp(TEXT("Label")).EmitStringConst(TEXT("_Updated")).EmitAdd().EmitStoreProp(TEXT("Label"));
        // TargetPos = TargetPos + (5, 10, 15) = (15, 30, 45)
        B.EmitLoadProp(TEXT("TargetPos")).EmitVectorConst(FVector(5.0, 10.0, 15.0)).EmitAdd().EmitStoreProp(TEXT("TargetPos"));
        // Move actor to TargetPos via EX_SetActorLocation
        B.EmitLoadProp(TEXT("TargetPos")).EmitSetActorLocation();
        // Return updated Score
        B.EmitLoadProp(TEXT("Score")).EmitReturn().EmitEnd();

        BP->AddFunctionBytecode(FName(TEXT("MutateProperties")), B.Build());

        FVioScriptValue OutScore;
        CHECK(VioScriptVM::Get().ExecuteFunctionByName(Actor, FName(TEXT("MutateProperties")), &OutScore));
        CHECK_EQ(OutScore.AsInt(), 42);
        CHECK_EQ(Actor->bActive, true);
        CHECK_EQ(Actor->Score, 42);
        CHECK_EQ(Actor->TotalTicks, 300);
        CHECK_NEAR(Actor->Speed, 5.0f, 1e-5);
        CHECK_NEAR(Actor->Energy, 20.0, 1e-6);
        CHECK_EQ(Actor->Label.Std(), std::string("Init_Updated"));
        CHECK_NEAR(Actor->TargetPos.X, 15.0, 1e-6);
        CHECK_NEAR(Actor->TargetPos.Y, 30.0, 1e-6);
        CHECK_NEAR(Actor->TargetPos.Z, 45.0, 1e-6);

        FVector ActorLoc = Actor->GetActorLocation();
        CHECK_NEAR(ActorLoc.X, 15.0, 1e-6);
        CHECK_NEAR(ActorLoc.Y, 30.0, 1e-6);
        CHECK_NEAR(ActorLoc.Z, 45.0, 1e-6);
    }
}

OOOVIO_TEST(agent_api_snapshot_diff_and_scene_control) {
    using namespace ooovio;

    UWorld* World = NewObject<UWorld>();
    AgentSceneController Controller;
    CHECK(Controller.GetControllerId().IsValid());

    // Spawn two initial actors strictly returning UUIDv7s
    Uuid7 SphereId = Controller.SpawnStaticMeshActor(
        World, "/Engine/BasicShapes/Sphere.Sphere", FTransform(FVector(0.0, 0.0, 0.0)));
    Uuid7 DestroyTargetId = Controller.SpawnStaticMeshActor(
        World, "/Engine/BasicShapes/Cube.Cube", FTransform(FVector(500.0, 0.0, 0.0)));

    CHECK(SphereId.IsValid());
    CHECK(DestroyTargetId.IsValid());
    CHECK(SphereId != DestroyTargetId);

    // Capture initial snapshot and verify JSON formatting
    AgentWorldSnapshot SnapBefore = CaptureWorldSnapshot(World);
    CHECK(SnapBefore.snapshot_id.IsValid());
    CHECK(SnapBefore.world_id == World->GetObjectId());
    CHECK_EQ(SnapBefore.actors.size(), 2u);
    CHECK(SnapBefore.actors.find(SphereId) != SnapBefore.actors.end());
    CHECK(SnapBefore.actors.find(DestroyTargetId) != SnapBefore.actors.end());

    std::string SnapJson = FormatWorldSnapshotJson(SnapBefore);
    TSharedPtr<FJsonObject> ParsedSnap;
    CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(SnapJson)), ParsedSnap));
    CHECK(ParsedSnap.IsValid());
    CHECK_EQ(ParsedSnap->GetStringField(TEXT("snapshot_id")).Std(), SnapBefore.snapshot_id.ToString());
    CHECK_EQ(ParsedSnap->GetStringField(TEXT("world_id")).Std(), World->GetObjectId().ToString());
    CHECK_EQ(ParsedSnap->GetIntegerField(TEXT("actor_count")), 2);

    // Mutate scene strictly by UUIDv7: move sphere, spawn new cube, destroy old cube
    CHECK(Controller.MoveActorById(World, SphereId, FVector(0.0, 0.0, 200.0), FRotator(0.0, 45.0, 0.0)));
    Uuid7 NewlySpawnedId = Controller.SpawnStaticMeshActor(
        World, "/Engine/BasicShapes/Cube.Cube", FTransform(FVector(-300.0, 100.0, 0.0)));
    CHECK(NewlySpawnedId.IsValid());
    CHECK(Controller.DestroyActorById(World, DestroyTargetId));
    // Re-destroying or moving a destroyed actor by ID must fail cleanly
    CHECK(!Controller.DestroyActorById(World, DestroyTargetId));
    CHECK(!Controller.MoveActorById(World, DestroyTargetId, FVector::ZeroVector, FRotator::ZeroRotator));

    // Raycast against moved sphere at (0, 0, 200) (radius 50)
    std::string HitJson = Controller.RaycastJson(World, FVector(-200.0, 0.0, 200.0), FVector(200.0, 0.0, 200.0));
    TSharedPtr<FJsonObject> ParsedHit;
    CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(HitJson)), ParsedHit));
    CHECK(ParsedHit.IsValid());
    CHECK(ParsedHit->GetBoolField(TEXT("hit")));
    CHECK_EQ(ParsedHit->GetStringField(TEXT("actor_id")).Std(), SphereId.ToString());

    Uuid7 ParsedCompId;
    CHECK(Uuid7::FromString(ParsedHit->GetStringField(TEXT("component_id")).Std(), ParsedCompId));
    CHECK(ParsedCompId.IsValid());

    const auto& ImpactArr = ParsedHit->GetArrayField(TEXT("impact_point"));
    CHECK_EQ(ImpactArr.Num(), 3);
    CHECK_NEAR(ImpactArr[0]->AsNumber(), -50.0, 2.0);
    CHECK_NEAR(ImpactArr[1]->AsNumber(), 0.0, 2.0);
    CHECK_NEAR(ImpactArr[2]->AsNumber(), 200.0, 2.0);

    // Raycast through destroyed cube's old position (500, 0, 0) must miss
    std::string MissJson = Controller.RaycastJson(World, FVector(500.0, -200.0, 0.0), FVector(500.0, 200.0, 0.0));
    TSharedPtr<FJsonObject> ParsedMiss;
    CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(MissJson)), ParsedMiss));
    CHECK(ParsedMiss.IsValid());
    CHECK(!ParsedMiss->GetBoolField(TEXT("hit")));

    // Capture second snapshot and verify diff reports exact spawned / moved / destroyed UUIDv7s
    AgentWorldSnapshot SnapAfter = CaptureWorldSnapshot(World);
    CHECK_EQ(SnapAfter.actors.size(), 2u);

    AgentWorldDiff Diff = DiffWorldSnapshots(SnapBefore, SnapAfter);
    CHECK_EQ(Diff.spawned.size(), 1u);
    CHECK(Diff.spawned[0] == NewlySpawnedId);
    CHECK_EQ(Diff.moved.size(), 1u);
    CHECK(Diff.moved[0] == SphereId);
    CHECK_EQ(Diff.destroyed.size(), 1u);
    CHECK(Diff.destroyed[0] == DestroyTargetId);

    // Verify diff JSON parses cleanly and carries exact UUIDv7s
    std::string DiffJson = Diff.to_json();
    TSharedPtr<FJsonObject> ParsedDiff;
    CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(DiffJson)), ParsedDiff));
    CHECK(ParsedDiff.IsValid());
    CHECK_EQ(ParsedDiff->GetArrayField(TEXT("spawned")).Num(), 1);
    CHECK_EQ(ParsedDiff->GetArrayField(TEXT("spawned"))[0]->AsString().Std(), NewlySpawnedId.ToString());
    CHECK_EQ(ParsedDiff->GetArrayField(TEXT("moved")).Num(), 1);
    CHECK_EQ(ParsedDiff->GetArrayField(TEXT("moved"))[0]->AsString().Std(), SphereId.ToString());
    CHECK_EQ(ParsedDiff->GetArrayField(TEXT("destroyed")).Num(), 1);
    CHECK_EQ(ParsedDiff->GetArrayField(TEXT("destroyed"))[0]->AsString().Std(), DestroyTargetId.ToString());
}
