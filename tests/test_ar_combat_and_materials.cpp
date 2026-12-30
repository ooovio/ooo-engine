#include "test_framework.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uht.h"
#include "ue/Components/SphereComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Curves/CurveFloat.h"
#include "ue/GameFramework/Character.h"
#include "ue/SkeletalMeshComponentBudgeted.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/BrainComponent.h"
#include "ooovio/vio_anim_ext.h"
#include "ue/Engine/AssetManager.h"
#include "ue/Engine/DataTable.h"
#include "ue/Engine/World.h"
#include "ue/EnvironmentQuery/EnvQueryManager.h"
#include "ue/GameFramework/ProjectileMovementComponent.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"
#include "ue/NiagaraComponent.h"

#include <cmath>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace {

struct FTestAttr { float Base = 0.0f; };
class UTestAttrHolder : public UObject {
    OOOVIO_DECLARE_CLASS(UTestAttrHolder, UObject, Test)
public:
    FTestAttr Health{100.0f};
    FTestAttr Rage{25.0f};
};

struct FTestMonsterRow : public FTableRowBase {
    FPrimaryAssetId MonsterId;
    float Weight = 1.0f;
    float SpawnCost = 5.0f;
    float KillReward = 20.0f;

    static void _ooovio_apply_struct_props(
        FTestMonsterRow& Dst,
        const std::unordered_map<std::string, ooovio::FReflectedPropValue>& Props) {
        if (auto it = Props.find("MonsterId"); it != Props.end()) ooovio::AssignReflectedField(Dst.MonsterId, it->second);
        if (auto it = Props.find("Weight"); it != Props.end()) ooovio::AssignReflectedField(Dst.Weight, it->second);
        if (auto it = Props.find("SpawnCost"); it != Props.end()) ooovio::AssignReflectedField(Dst.SpawnCost, it->second);
        if (auto it = Props.find("KillReward"); it != Props.end()) ooovio::AssignReflectedField(Dst.KillReward, it->second);
    }
};

} // namespace

OOOVIO_TEST(ARCombat_ProjectileTickFlyOverlapAndVfx) {
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("ARCombatProjWorld"));

    // Spawn a solid target wall at X=200
    AActor* target = world->SpawnActor<AActor>(FVector(200.0, 0.0, 50.0), FRotator::ZeroRotator);
    auto* wall_box = NewObject<UBoxComponent>(target, TEXT("WallBox"));
    wall_box->SetBoxExtent(FVector(25.0, 200.0, 200.0));
    wall_box->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
    target->SetRootComponent(wall_box);
    wall_box->SetWorldLocation(FVector(200.0, 0.0, 50.0));
    wall_box->RegisterComponent();

    // Spawn a projectile with SphereComp + UProjectileMovementComponent + UNiagaraComponent
    AActor* proj = world->SpawnActor<AActor>(FVector(0.0, 0.0, 50.0), FRotator::ZeroRotator);
    auto* sphere = NewObject<USphereComponent>(proj, TEXT("SphereComp"));
    sphere->SetSphereRadius(16.0f);
    proj->SetRootComponent(sphere);
    sphere->SetWorldLocation(FVector(0.0, 0.0, 50.0));
    sphere->RegisterComponent();

    int overlap_hits = 0;
    sphere->OnComponentBeginOverlap.AddLambda([&](UPrimitiveComponent*, AActor* other, UPrimitiveComponent*, int32, bool, const FHitResult&) {
        if (other == target) ++overlap_hits;
    });

    auto* move = NewObject<UProjectileMovementComponent>(proj, TEXT("MoveComp"));
    move->InitialSpeed = 1200.0f;
    move->ProjectileGravityScale = 0.0f;
    move->bInitialVelocityInLocalSpace = true;
    move->TraceChannel = ECC_WorldStatic;
    move->RegisterComponent();

    auto* vfx = NewObject<UNiagaraComponent>(proj, TEXT("EffectComp"));
    vfx->SetupAttachment(sphere);
    vfx->RegisterComponent();

    // Tick world: projectile must auto-initialize velocity, fly forward, spawn default glow particles, and hit target!
    for (int i = 0; i < 15; ++i) {
        world->Tick(0.02f);
    }
    CHECK(proj->GetActorLocation().X > 100.0);
    CHECK(overlap_hits >= 1);
    CHECK(vfx->GetActiveParticleCount() > 0);
}

OOOVIO_TEST(ARCombat_TypedDataTableUhtStructAndEqsRing) {
    // 1. Verify UHT emits _ooovio_apply_struct_props for USTRUCT()
    fs::path tmp_hdr = fs::temp_directory_path() / "ooovio_test_ustruct_row.h";
    fs::path tmp_gen = fs::temp_directory_path() / "ooovio_test_ustruct_row.generated.h";
    {
        std::ofstream ofs(tmp_hdr);
        ofs << "#pragma once\n#include \"Engine/DataTable.h\"\n"
            << "USTRUCT()\nstruct FMyRow : public FTableRowBase {\n"
            << "    GENERATED_BODY()\n"
            << "    UPROPERTY()\n    FPrimaryAssetId MonsterId;\n"
            << "    UPROPERTY()\n    float Weight = 1.0f;\n"
            << "#if WITH_EDITORONLY_DATA\n"
            << "    UPROPERTY()\n    FString EditorDisplayName;\n"
            << "#endif\n"
            << "};\n";
    }
    auto ur = ooovio::RunUhtOnHeader(tmp_hdr.string(), tmp_gen.string(), "TestMod");
    CHECK(ur.ok && ur.generated);
    CHECK_EQ(ur.structs.size(), size_t(1));
    CHECK_EQ(ur.structs[0].properties.size(), size_t(2));
    {
        std::ifstream ifs(tmp_gen);
        std::string gen_txt((std::istreambuf_iterator<char>(ifs)), {});
        CHECK(gen_txt.find("_ooovio_apply_struct_props") != std::string::npos);
        CHECK(gen_txt.find("AssignReflectedField(_Dst.MonsterId") != std::string::npos);
        CHECK(gen_txt.find("EditorDisplayName") == std::string::npos);
    }
    std::error_code ec;
    fs::remove(tmp_hdr, ec);
    fs::remove(tmp_gen, ec);

    // 2. Verify UDataTable::GetAllRows<T> and FindRow<T>
    auto* dt = NewObject<UDataTable>(nullptr, TEXT("DT_TestMonsters"));
    CHECK(dt->CreateTableFromJSONString(TEXT(
        "[{\"Name\":\"Minion\",\"MonsterId\":\"Monsters:Monster_MinionRanged\",\"Weight\":2.5,\"SpawnCost\":10.0,\"KillReward\":35.0}]"
    )));
    TArray<FTestMonsterRow*> rows;
    dt->GetAllRows(TEXT("test"), rows);
    CHECK_EQ(rows.Num(), 1);
    CHECK(rows[0] != nullptr);
    CHECK(std::fabs(rows[0]->Weight - 2.5f) < 1e-4f);
    CHECK(std::fabs(rows[0]->SpawnCost - 10.0f) < 1e-4f);
    CHECK_EQ(rows[0]->MonsterId.PrimaryAssetName.ToString().Std(), std::string("Monster_MinionRanged"));

    FTestMonsterRow* found = dt->FindRow<FTestMonsterRow>(FName(TEXT("Minion")), TEXT("test"));
    CHECK(found == rows[0]);

    // 3. Verify FEnvQueryRequest produces valid ring locations even for empty default UEnvQuery
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("ARCombatEqsWorld"));
    auto* eq = NewObject<UEnvQuery>(world, TEXT("EQ_SpawnBot"));
    auto* owner = world->SpawnActor<AActor>(FVector(100.0, 200.0, 50.0), FRotator::ZeroRotator);
    TArray<FVector> out_locs;
    FEnvQueryRequest req(eq, owner);
    req.Execute(EEnvQueryRunMode::AllMatching, FQueryFinishedSignature::CreateLambda([&](TSharedPtr<FEnvQueryResult> res) {
        if (res && res->IsSuccessful()) res->GetAllAsLocations(out_locs);
    }));
    CHECK(out_locs.Num() >= 8);

    // 4. Verify TFieldIterator<FStructProperty> + ContainerPtrToValuePtr on UCLASS reflected struct members
    UClass* holder_cls = UTestAttrHolder::StaticClass();
    ooovio::RegisterReflectedProperty(holder_cls, "Health", &UTestAttrHolder::Health, true);
    ooovio::RegisterReflectedProperty(holder_cls, "Rage", &UTestAttrHolder::Rage, false);
    auto* holder = NewObject<UTestAttrHolder>(world, TEXT("TestAttrHolder"));
    int struct_props_found = 0;
    FTestAttr* ptr_health = nullptr;
    FTestAttr* ptr_rage = nullptr;
    for (TFieldIterator<FStructProperty> it(holder->GetClass()); it; ++it) {
        FTestAttr* p = it->ContainerPtrToValuePtr<FTestAttr>(holder);
        if (it->GetName() == TEXT("Health")) ptr_health = p;
        else if (it->GetName() == TEXT("Rage")) ptr_rage = p;
        struct_props_found++;
    }
    CHECK_EQ(struct_props_found, 2);
    CHECK(ptr_health == &holder->Health);
    CHECK(ptr_rage == &holder->Rage);
    CHECK_NEAR(ptr_health->Base, 100.0f, 1e-4f);
    CHECK_NEAR(ptr_rage->Base, 25.0f, 1e-4f);

    // 5. Verify USkeletalMeshComponent::GetSocketLocation("Muzzle_01") resolves above ankle origin
    auto* skc = NewObject<USkeletalMeshComponent>(owner);
    owner->SetRootComponent(skc);
    skc->SetWorldLocation(FVector(0.0, 0.0, 10.0));
    skc->RegisterComponent();
    FVector muzzle_loc = skc->GetSocketLocation(FName("Muzzle_01"));
    CHECK(muzzle_loc.Z > 90.0);
}

OOOVIO_TEST(ARCombat_RealActionRoguelikeMannyAndDataTableAssets) {
    const std::string ar_root = ooovio_test::ActionRoguelikeRoot();
    std::error_code ec;
    if (!fs::is_directory(ar_root + "/Content", ec)) OOOVIO_SKIP_TEST("optional sample project not present");

    FPaths::SetProjectDir(FString(ar_root.c_str()));

    // Verify Manny MI_Manny_01_New loads with MRA override (mode 1) and roughness texture
    auto* manny_mat = LoadObject<UMaterialInterface>(
        nullptr, TEXT("/Game/Characters/Mannequins/Materials/Manny/MI_Manny_01_New.MI_Manny_01_New"));
    CHECK(manny_mat != nullptr);
    CHECK(manny_mat->GetEffectiveRoughnessTexture() != nullptr);
    CHECK_EQ(manny_mat->GetEffectivePackedMRA(), 1);

    // Verify DT_Monsters loads into UDataTable with decoded nested FPrimaryAssetId (MonsterId) & SpawnCost
    auto* dt_monsters = LoadObject<UDataTable>(
        nullptr, TEXT("/Game/ActionRoguelike/Monsters/DT_Monsters.DT_Monsters"));
    CHECK(dt_monsters != nullptr);
    CHECK(dt_monsters->GetRowCount() > 0);
    auto row_it = dt_monsters->RowPropMap.find("MinionRanged");
    CHECK(row_it != dt_monsters->RowPropMap.end());
    if (row_it != dt_monsters->RowPropMap.end()) {
        auto mid_it = row_it->second.find("MonsterId");
        CHECK(mid_it != row_it->second.end());
        CHECK(mid_it->second.str_val == "Monsters:Monster_MinionRanged");
        auto cost_it = row_it->second.find("SpawnCost");
        CHECK(cost_it != row_it->second.end());
        CHECK(cost_it->second.double_val > 0.0);
    }

    // Verify NS_Gideon_Primary_Projectile loads as UNiagaraSystem (Cast<UNiagaraSystem> succeeds!)
    auto* ns_proj = LoadObject<UNiagaraSystem>(
        nullptr, TEXT("/Game/tharlevfx_tutorials/CharacterFX/ParagonSourceAssets/Niagara/NS_Gideon_Primary_Projectile.NS_Gideon_Primary_Projectile"));
    CHECK(ns_proj != nullptr);
    CHECK(!ns_proj->Emitters.IsEmpty());
}

namespace {

struct FTestDirectorStruct {
    float StartingCredits = 0.0f;
    float TickInterval = 1.0f;
    FRuntimeFloatCurve CreditsGainCurve;
    TObjectPtr<UDataTable> MonsterTable;

    static void _ooovio_apply_struct_props(FTestDirectorStruct& Dst,
                                           const std::unordered_map<std::string, ooovio::FReflectedPropValue>& Props) {
        if (auto it = Props.find("StartingCredits"); it != Props.end()) ooovio::AssignReflectedField(Dst.StartingCredits, it->second);
        if (auto it = Props.find("TickInterval"); it != Props.end()) ooovio::AssignReflectedField(Dst.TickInterval, it->second);
        if (auto it = Props.find("CreditsGainCurve"); it != Props.end()) ooovio::AssignReflectedField(Dst.CreditsGainCurve, it->second);
        if (auto it = Props.find("MonsterTable"); it != Props.end()) ooovio::AssignReflectedField(Dst.MonsterTable, it->second);
    }
};

class ATestDirectorHostActor : public AActor {
    OOOVIO_DECLARE_CLASS(ATestDirectorHostActor, AActor, TestARCombat)
public:
    TArray<FTestDirectorStruct> Directors;
};

class ATestAutoBotController : public AAIController {
    OOOVIO_DECLARE_CLASS(ATestAutoBotController, AAIController, TestARCombat)
public:
    bool bCustomBeginPlayRan = false;
    void BeginPlay() override {
        AAIController::BeginPlay();
        bCustomBeginPlayRan = true;
    }
};

class ATestBudgetBotCharacter : public ACharacter {
    OOOVIO_DECLARE_CLASS(ATestBudgetBotCharacter, ACharacter, TestARCombat)
public:
    ATestBudgetBotCharacter()
        : ACharacter(FObjectInitializer::Get().SetDefaultSubobjectClass<USkeletalMeshComponentBudgeted>(ACharacter::MeshComponentName)) {
        AutoPossessAI = EAutoPossessAI::PlacedInWorldOrSpawned;
        AIControllerClass = ATestAutoBotController::StaticClass();
    }
};

} // namespace

OOOVIO_TEST(ARCombat_TArrayStructReflectionAndMontageAndBotAutoPossess) {
    // 1. Verify TArray<USTRUCT> + nested FRuntimeFloatCurve reflection
    UClass* host_cls = ATestDirectorHostActor::StaticClass();
    ooovio::RegisterReflectedProperty(host_cls, "Directors", &ATestDirectorHostActor::Directors);

    auto* host = NewObject<ATestDirectorHostActor>(nullptr, TEXT("DirectorHost"));
    ooovio::FReflectedPropValue k0;
    k0.kind = ooovio::EReflectedValueKind::Map;
    k0.map_val["Time"] = ooovio::FReflectedPropValue::MakeFloat(0.0f);
    k0.map_val["Value"] = ooovio::FReflectedPropValue::MakeFloat(4.0f);
    ooovio::FReflectedPropValue k1;
    k1.kind = ooovio::EReflectedValueKind::Map;
    k1.map_val["Time"] = ooovio::FReflectedPropValue::MakeFloat(10.0f);
    k1.map_val["Value"] = ooovio::FReflectedPropValue::MakeFloat(14.0f);
    ooovio::FReflectedPropValue keys_arr;
    keys_arr.kind = ooovio::EReflectedValueKind::Array;
    keys_arr.array_val = {k0, k1};
    ooovio::FReflectedPropValue editor_curve;
    editor_curve.kind = ooovio::EReflectedValueKind::Map;
    editor_curve.map_val["Keys"] = keys_arr;
    ooovio::FReflectedPropValue runtime_curve;
    runtime_curve.kind = ooovio::EReflectedValueKind::Map;
    runtime_curve.map_val["EditorCurveData"] = editor_curve;

    ooovio::FReflectedPropValue dir_elem;
    dir_elem.kind = ooovio::EReflectedValueKind::Map;
    dir_elem.map_val["StartingCredits"] = ooovio::FReflectedPropValue::MakeFloat(15.0f);
    dir_elem.map_val["TickInterval"] = ooovio::FReflectedPropValue::MakeFloat(0.5f);
    dir_elem.map_val["CreditsGainCurve"] = runtime_curve;

    ooovio::FReflectedPropValue dirs_arr;
    dirs_arr.kind = ooovio::EReflectedValueKind::Array;
    dirs_arr.array_val.push_back(dir_elem);

    std::unordered_map<std::string, ooovio::FReflectedPropValue> props;
    props["Directors"] = dirs_arr;
    CHECK(ooovio::ApplyReflectedProperties(host, props) >= 1);
    CHECK_EQ(host->Directors.Num(), 1);
    CHECK_NEAR(host->Directors[0].StartingCredits, 15.0f, 1e-4f);
    CHECK_NEAR(host->Directors[0].TickInterval, 0.5f, 1e-4f);
    CHECK_NEAR(host->Directors[0].CreditsGainCurve.GetRichCurveConst()->Eval(5.0f, 1.0f), 9.0f, 1e-3f);

    // 2. Verify FObjectInitializer::SetDefaultSubobjectClass + AutoPossessAI + BrainComponent
    auto* world = NewObject<UWorld>(nullptr, TEXT("ARCombatTestWorld"));
    auto* bot = world->SpawnActor<ATestBudgetBotCharacter>(FVector(100.0, 200.0, 92.0), FRotator::ZeroRotator);
    CHECK(bot != nullptr);
    CHECK(Cast<USkeletalMeshComponentBudgeted>(bot->GetMesh()) != nullptr);
    auto* aic = Cast<ATestAutoBotController>(bot->GetController());
    CHECK(aic != nullptr);
    CHECK(aic->bCustomBeginPlayRan);
    CHECK(aic->GetPawn() == bot);
    CHECK(aic->GetBlackboardComponent() != nullptr);
    CHECK(aic->GetBrainComponent() != nullptr);

    // 3. Verify ACharacter::PlayAnimMontage ticks notifies + ACL procedural arm-raise elevating hand_r
    auto* skel_mesh = NewObject<USkeletalMesh>(bot, TEXT("TestMannySkel"));
    auto addBone = [&](const char* name, int32 parent, const FVector& pos) {
        skel_mesh->RefSkeleton.RefBoneInfo.Add(FMeshBoneInfo{FName(name), parent});
        skel_mesh->RefSkeleton.RefBonePose.Add(FTransform(FQuat::Identity, pos));
    };
    addBone("root", INDEX_NONE, FVector::ZeroVector);
    addBone("spine_02", 0, FVector(0.0, 0.0, 100.0));
    addBone("upperarm_r", 1, FVector(0.0, 20.0, 30.0));
    addBone("lowerarm_r", 2, FVector(0.0, 25.0, 0.0));
    addBone("hand_r", 3, FVector(0.0, 22.0, 0.0));
    bot->GetMesh()->SetSkinnedAssetAndUpdate(skel_mesh);
    bot->GetMesh()->RefreshBoneTransforms();
    const double base_hand_z = bot->GetMesh()->GetSocketLocation(FName("Muzzle_01")).Z;

    auto* montage = NewObject<UAnimMontage>(bot, TEXT("PrimaryAttackMontage"));
    auto* seq = NewObject<UAnimSequence>(montage, TEXT("PrimaryAttackSeq"));
    seq->SequenceLength = 0.60f;
    seq->bLooping = false;
    montage->Sequence = seq;
    montage->AddSection(0.0f, 0.60f);

    bool notify_fired = false;
    montage->Notifies.Add(FAnimNotifyEvent(0.20f, [&](USkeletalMeshComponent*, const ooovio::Uuid7&) {
        notify_fired = true;
    }));

    float play_len = bot->PlayAnimMontage(montage, 1.0f);
    CHECK_NEAR(play_len, 0.60f, 1e-3f);
    CHECK(bot->GetMesh()->IsPlayingMontage(montage));

    // Tick to midpoint (t = 0.30s): notify must fire and hand_r/Muzzle_01 must elevate
    bot->GetMesh()->TickAnimation(0.30f);
    CHECK(notify_fired);
    const double mid_hand_z = bot->GetMesh()->GetSocketLocation(FName("Muzzle_01")).Z;
    CHECK(mid_hand_z > base_hand_z + 5.0);

    // Tick past end (t = 0.70s): montage completes cleanly
    bot->GetMesh()->TickAnimation(0.40f);
    CHECK(!bot->GetMesh()->IsPlayingMontage(montage));
}
