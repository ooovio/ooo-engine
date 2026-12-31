#include "test_framework.h"
#include "ooovio/builder.h"
#include "ooovio/engine_host.h"
#include "ooovio/engine_paths.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/uasset_media_decoders.h"
#include "ooovio/uasset_physics.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_framework_ext.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_net.h"
#include "ooovio/vio_particles.h"
#include "ooovio/vio_ui.h"
#include "ooovio/zen_package.h"
#include "ue/AI/NavigationSystem.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/SkyAtmosphereComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"
#include "ue/ProceduralMeshComponent.h"
#include "ue/UI/UserWidget.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef RegisterClass
#undef CreateDirectory
#undef GetObject
#undef PlaySound
static inline void* TestDlOpen7(const char* path) { return reinterpret_cast<void*>(LoadLibraryA(path)); }
static inline void TestDlClose7(void* dl) { if (dl) FreeLibrary(reinterpret_cast<HMODULE>(dl)); }
#else
#include <dlfcn.h>
static inline void* TestDlOpen7(const char* path) { return dlopen(path, RTLD_NOW | RTLD_GLOBAL); }
static inline void TestDlClose7(void* dl) { if (dl) dlclose(dl); }
#endif
#include <filesystem>
#include <fstream>
#include <thread>

namespace fs = std::filesystem;

namespace {

USkeletalMesh* MakeTestArticulatedSkelMesh(UObject* outer) {
    auto* skm = NewObject<USkeletalMesh>(outer, TEXT("TestArticulatedSKM"));
    FReferenceSkeleton& ref = skm->RefSkeleton;
    auto addBone = [&](const char* name, int32 parent, const FVector& rel_loc) {
        FMeshBoneInfo bi;
        bi.Name = FName(name);
        bi.ParentIndex = parent;
        ref.RefBoneInfo.Add(bi);
        ref.RefBonePose.Add(FTransform(FQuat::Identity, rel_loc, FVector::OneVector));
    };
    addBone("pelvis", INDEX_NONE, FVector(0.0, 0.0, 90.0));
    addBone("spine_01", 0, FVector(0.0, 0.0, 22.0));
    addBone("spine_02", 1, FVector(0.0, 0.0, 24.0));
    addBone("head", 2, FVector(0.0, 0.0, 22.0));
    addBone("upperarm_r", 2, FVector(0.0, 20.0, 14.0));
    addBone("lowerarm_r", 4, FVector(0.0, 26.0, 0.0));
    addBone("thigh_l", 0, FVector(0.0, -14.0, -10.0));
    addBone("calf_l", 6, FVector(0.0, 0.0, -40.0));

    auto pa = std::make_shared<ooovio::FVioPhysicsAssetData>();
    pa->asset_name = "TestPA";
    for (int32 i = 0; i < ref.GetNum(); ++i) {
        ooovio::FVioBodySetupData bd;
        bd.bone_name = ref.RefBoneInfo[i].Name.ToString().Std();
        ooovio::FVioBodySphylElem cap;
        cap.radius = 10.0;
        cap.length = 18.0;
        bd.capsules.push_back(cap);
        pa->bodies.push_back(std::move(bd));
        if (ref.RefBoneInfo[i].ParentIndex != INDEX_NONE) {
            ooovio::FVioPhysicsConstraintData c;
            c.joint_name = "J_" + ref.RefBoneInfo[i].Name.ToString().Std();
            c.bone1 = ref.RefBoneInfo[ref.RefBoneInfo[i].ParentIndex].Name.ToString().Std();
            c.bone2 = ref.RefBoneInfo[i].Name.ToString().Std();
            pa->constraints.push_back(std::move(c));
        }
    }
    skm->PhysicsAsset = std::move(pa);
    return skm;
}

UStaticMesh* MakeBoxStaticMesh(UObject* outer, double hx, double hy, double hz) {
    auto* sm = NewObject<UStaticMesh>(outer, TEXT("ParityBoxSM"));
    auto* rd = sm->GetRenderData();
    rd->LODResources.SetNum(1);
    auto& lod = rd->LODResources[0];
    auto addQuad = [&](FVector3f a, FVector3f b, FVector3f c, FVector3f d, FVector3f n) {
        uint32 base = static_cast<uint32>(lod.Positions.Num());
        lod.Positions.Add(a); lod.Positions.Add(b); lod.Positions.Add(c); lod.Positions.Add(d);
        lod.Normals.Add(n); lod.Normals.Add(n); lod.Normals.Add(n); lod.Normals.Add(n);
        lod.UVs.Add(FVector2f(0.f, 0.f)); lod.UVs.Add(FVector2f(1.f, 0.f));
        lod.UVs.Add(FVector2f(1.f, 1.f)); lod.UVs.Add(FVector2f(0.f, 1.f));
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 1); lod.Indices.Add(base + 2);
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 2); lod.Indices.Add(base + 3);
    };
    const float x = static_cast<float>(hx), y = static_cast<float>(hy), z = static_cast<float>(hz);
    addQuad({-x, -y,  z}, { x, -y,  z}, { x,  y,  z}, {-x,  y,  z}, { 0,  0,  1});
    addQuad({-x,  y, -z}, { x,  y, -z}, { x, -y, -z}, {-x, -y, -z}, { 0,  0, -1});
    addQuad({ x, -y, -z}, { x,  y, -z}, { x,  y,  z}, { x, -y,  z}, { 1,  0,  0});
    addQuad({-x,  y, -z}, {-x, -y, -z}, {-x, -y,  z}, {-x,  y,  z}, {-1,  0,  0});
    addQuad({-x,  y, -z}, { x,  y, -z}, { x,  y,  z}, {-x,  y,  z}, { 0,  1,  0});
    addQuad({ x, -y, -z}, {-x, -y, -z}, {-x, -y,  z}, { x, -y,  z}, { 0, -1,  0});
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    rd->Bounds = FBox(FVector(-hx, -hy, -hz), FVector(hx, hy, hz));
    return sm;
}

AActor* SpawnBoxFloorOrWall(UWorld* w, const FVector& center, double hx, double hy, double hz,
                            const FLinearColor& tint = FLinearColor(0.55f, 0.58f, 0.62f, 1.0f)) {
    auto* a = w->SpawnActor<AActor>(center, FRotator::ZeroRotator);
    auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("BoxComp"));
    smc->SetStaticMesh(MakeBoxStaticMesh(a, hx, hy, hz));
    auto* mat = NewObject<UMaterial>(a, TEXT("BoxMat"));
    mat->VectorParameters.Add(FName("BaseColor"), tint);
    mat->ScalarParameters.Add(FName("Roughness"), 0.65f);
    smc->SetMaterial(0, mat);
    a->SetRootComponent(smc);
    smc->SetWorldLocation(center);
    smc->RegisterComponent();
    smc->SyncCollisionBody();
    return a;
}

struct FParityZenDataAsset : public UObject {
    int32 PowerLevel = 0;
    float DamageScale = 0.0f;
    bool bEnabled = false;
    FString DisplayTag;
    FVector AnchorPos = FVector::ZeroVector;

    static UClass* StaticClass() {
        static UClass* Cls = []() {
            UClass* c = ooovio::ClassRegistry::Get().RegisterClass(
                "/Script/ParityTest.ZenDataAsset", "ZenDataAsset", UObject::StaticClass(),
                []() -> UObject* { return new FParityZenDataAsset(); });
            auto addProp = [&](const char* nm, EPropertyType pt,
                               std::function<bool(const UObject*, ooovio::FReflectedPropValue&)> g,
                               std::function<bool(UObject*, const ooovio::FReflectedPropValue&)> s) {
                FProperty p{};
                p.Name = FName(nm);
                p.Type = pt;
                p.Getter = std::move(g);
                p.Setter = std::move(s);
                c->Properties.Add(p);
            };
            addProp("PowerLevel", EPropertyType::Int32,
                [](const UObject* o, ooovio::FReflectedPropValue& out) {
                    if (auto* z = dynamic_cast<const FParityZenDataAsset*>(o)) { out = ooovio::FReflectedPropValue::MakeInt(z->PowerLevel); return true; }
                    return false;
                },
                [](UObject* o, const ooovio::FReflectedPropValue& in) {
                    if (auto* z = dynamic_cast<FParityZenDataAsset*>(o)) { z->PowerLevel = static_cast<int32>(in.int_val); return true; }
                    return false;
                });
            addProp("DamageScale", EPropertyType::Float,
                [](const UObject* o, ooovio::FReflectedPropValue& out) {
                    if (auto* z = dynamic_cast<const FParityZenDataAsset*>(o)) { out = ooovio::FReflectedPropValue::MakeFloat(z->DamageScale); return true; }
                    return false;
                },
                [](UObject* o, const ooovio::FReflectedPropValue& in) {
                    if (auto* z = dynamic_cast<FParityZenDataAsset*>(o)) { z->DamageScale = static_cast<float>(in.double_val); return true; }
                    return false;
                });
            addProp("bEnabled", EPropertyType::Bool,
                [](const UObject* o, ooovio::FReflectedPropValue& out) {
                    if (auto* z = dynamic_cast<const FParityZenDataAsset*>(o)) { out = ooovio::FReflectedPropValue::MakeBool(z->bEnabled); return true; }
                    return false;
                },
                [](UObject* o, const ooovio::FReflectedPropValue& in) {
                    if (auto* z = dynamic_cast<FParityZenDataAsset*>(o)) { z->bEnabled = in.bool_val; return true; }
                    return false;
                });
            addProp("DisplayTag", EPropertyType::FString,
                [](const UObject* o, ooovio::FReflectedPropValue& out) {
                    if (auto* z = dynamic_cast<const FParityZenDataAsset*>(o)) { out = ooovio::FReflectedPropValue::MakeString(z->DisplayTag.Std()); return true; }
                    return false;
                },
                [](UObject* o, const ooovio::FReflectedPropValue& in) {
                    if (auto* z = dynamic_cast<FParityZenDataAsset*>(o)) { z->DisplayTag = FString(in.str_val.c_str()); return true; }
                    return false;
                });
            addProp("AnchorPos", EPropertyType::FVector,
                [](const UObject* o, ooovio::FReflectedPropValue& out) {
                    if (auto* z = dynamic_cast<const FParityZenDataAsset*>(o)) { out = ooovio::FReflectedPropValue::MakeVector(z->AnchorPos); return true; }
                    return false;
                },
                [](UObject* o, const ooovio::FReflectedPropValue& in) {
                    if (auto* z = dynamic_cast<FParityZenDataAsset*>(o)) { z->AnchorPos = in.vec_val; return true; }
                    return false;
                });
            return c;
        }();
        return Cls;
    }
    virtual UClass* GetClass() const override { return StaticClass(); }
};

struct FDynamicRepActor : public AActor {
    int32 RepScore = 0;
    UObject* RepTarget = nullptr;

    static UClass* StaticClass() {
        static UClass* Cls = []() {
            UClass* c = ooovio::ClassRegistry::Get().RegisterClass(
                "/Script/ParityTest.DynamicRepActor", "DynamicRepActor", AActor::StaticClass(),
                []() -> UObject* { return new FDynamicRepActor(); });
            FProperty p1{};
            p1.Name = TEXT("RepScore");
            p1.Type = EPropertyType::Int32;
            p1.bReplicated = true;
            p1.Getter = [](const UObject* o, ooovio::FReflectedPropValue& out) {
                if (auto* a = dynamic_cast<const FDynamicRepActor*>(o)) { out = ooovio::FReflectedPropValue::MakeInt(a->RepScore); return true; }
                return false;
            };
            p1.Setter = [](UObject* o, const ooovio::FReflectedPropValue& in) {
                if (auto* a = dynamic_cast<FDynamicRepActor*>(o)) { a->RepScore = static_cast<int32>(in.int_val); return true; }
                return false;
            };
            c->Properties.Add(p1);

            FProperty p2{};
            p2.Name = TEXT("RepTarget");
            p2.Type = EPropertyType::ObjectPtr;
            p2.bReplicated = true;
            p2.Getter = [](const UObject* o, ooovio::FReflectedPropValue& out) {
                if (auto* a = dynamic_cast<const FDynamicRepActor*>(o)) { out = ooovio::FReflectedPropValue::MakeObjectPtr(a->RepTarget); return true; }
                return false;
            };
            p2.Setter = [](UObject* o, const ooovio::FReflectedPropValue& in) {
                if (auto* a = dynamic_cast<FDynamicRepActor*>(o)) { a->RepTarget = in.obj_val; return true; }
                return false;
            };
            c->Properties.Add(p2);
            return c;
        }();
        return Cls;
    }
    virtual UClass* GetClass() const override { return StaticClass(); }
};

} // namespace

OOOVIO_TEST(Parity1_SkeletalRagdollPartialBodySubtreeBlendAndBodyInstance) {
    using namespace ooovio;
    auto world = std::make_unique<UWorld>();
    SpawnBoxFloorOrWall(world.get(), FVector(0.0, 0.0, -25.0), 1000.0, 1000.0, 25.0);

    auto* ch = world->SpawnActor<AActor>(FVector(0.0, 0.0, 10.0), FRotator::ZeroRotator);
    auto* skc = NewObject<USkeletalMeshComponent>(ch, TEXT("RagdollSKC"));
    skc->SetSkeletalMesh(MakeTestArticulatedSkelMesh(ch));
    ch->SetRootComponent(skc);
    skc->SetWorldLocation(FVector(0.0, 0.0, 10.0));
    skc->RegisterComponent();

    // 1. SnapshotPose populates bone names and local transforms
    skc->TickAnimation(0.016f);
    FPoseSnapshot snap;
    skc->SnapshotPose(snap);
    CHECK(snap.bIsValid);
    CHECK_EQ(snap.BoneNames.Num(), 8);
    CHECK_EQ(snap.LocalTransforms.Num(), 8);

    // 2. Partial-body physics below spine_01 keeps pelvis kinematic while upper body simulates & blends
    skc->SetAllBodiesBelowSimulatePhysics(FName("spine_01"), true, true);
    skc->SetAllBodiesBelowPhysicsBlendWeight(FName("spine_01"), 0.85f, false, true);
    CHECK(skc->IsAnySimulatingPhysics());
    CHECK(!skc->GetBodyInstance(FName("pelvis"))->IsInstanceSimulatingPhysics());
    CHECK(skc->GetBodyInstance(FName("spine_01"))->IsInstanceSimulatingPhysics());
    CHECK(skc->GetBodyInstance(FName("head"))->IsInstanceSimulatingPhysics());

    const FVector pelvis_before = skc->GetBodyInstance(FName("pelvis"))->GetUnrealWorldTransform().Translation;
    const FVector head_before = skc->GetBodyInstance(FName("head"))->GetUnrealWorldTransform().Translation;
    skc->GetBodyInstance(FName("head"))->AddImpulse(FVector(250.0, 0.0, 40.0), true);

    for (int i = 0; i < 15; ++i) {
        world->GetArticulatedPhysics().Step(1.0 / 60.0, &world->Collision, 2, 6);
        skc->TickAnimation(1.0f / 60.0f);
    }
    const FVector pelvis_after = skc->GetBodyInstance(FName("pelvis"))->GetUnrealWorldTransform().Translation;
    const FVector head_after = skc->GetBodyInstance(FName("head"))->GetUnrealWorldTransform().Translation;
    CHECK(FVector::Distance(pelvis_before, pelvis_after) < 1.0); // lower body remained kinematic!
    CHECK(FVector::Distance(head_before, head_after) > 5.0);     // upper body physically reacted!

    // 3. Full-body ragdoll activation + clean teardown leaves zero orphan articulated bodies
    skc->SetAllBodiesSimulatePhysics(true);
    skc->SetPhysicsBlendWeight(1.0f);
    CHECK(skc->GetBodyInstance(FName("pelvis"))->IsInstanceSimulatingPhysics());
    skc->AddImpulse(FVector(300.0, 0.0, 80.0), FName("pelvis"), true);
    for (int i = 0; i < 10; ++i) {
        world->GetArticulatedPhysics().Step(1.0 / 60.0, &world->Collision, 2, 6);
        skc->TickAnimation(1.0f / 60.0f);
    }
    CHECK(world->GetArticulatedPhysics().BodyCount() >= 8u);

    skc->SetAllBodiesSimulatePhysics(false);
    CHECK(!skc->IsAnySimulatingPhysics());
    CHECK_EQ(world->GetArticulatedPhysics().BodyCount(), static_cast<size_t>(0));
}

OOOVIO_TEST(Parity2_LiveUmgAutoMountBindWidgetAndReactiveAttributes) {
    using namespace ooovio;
    ClearUIViewport();

    auto world = std::make_unique<UWorld>();
    auto* pc = world->SpawnActor<APlayerController>();
    auto* ps = world->SpawnActor<APlayerState>();
    ps->Score = 250.0f;
    pc->PlayerState = ps;
    world->FirstPlayerController = pc;

    auto* pawn = world->SpawnActor<APawn>();
    auto* asc = NewObject<UVioAbilitySystemComponent>(pawn, TEXT("TestASC"));
    asc->RegisterComponent();
    asc->SetNamedAttribute(FName("Health"), 75.0f);
    asc->SetNamedAttribute(FName("HealthMax"), 100.0f);
    asc->SetNamedAttribute(FName("Rage"), 40.0f);
    asc->SetNamedAttribute(FName("RageMax"), 100.0f);
    pc->Possess(pawn);

    // 1. Auto-binding reactive UMG widgets to GAS Health/Rage + PlayerState Credits
    auto* uw = NewObject<UUserWidget>(pc, TEXT("ReactiveHud"));
    uw->OwningPlayer = pc;
    auto root = std::make_shared<FVioCanvasPanel>();
    auto hp_bar = std::make_shared<FVioProgressBar>(1.0f, FVector2D(200.0, 20.0));
    auto rage_bar = std::make_shared<FVioProgressBar>(0.0f, FVector2D(180.0, 14.0));
    auto cred_txt = std::make_shared<FVioTextBlock>(TEXT("0"), 1.0f, FLinearColor::White);
    root->AddSlot(hp_bar, FVioAnchors(0.0, 1.0, 0.0, 1.0), FMargin(20.f, -50.f, 200.f, 20.f));
    root->AddSlot(rage_bar, FVioAnchors(0.0, 1.0, 0.0, 1.0), FMargin(20.f, -26.f, 180.f, 14.f));
    root->AddSlot(cred_txt, FVioAnchors(1.0, 0.0, 1.0, 0.0), FMargin(-120.f, 20.f, 100.f, 24.f));
    uw->SetRootWidget(root);
    uw->RegisterNamedWidget("HealthProgressBar", hp_bar);
    uw->RegisterNamedWidget("RageProgressBar", rage_bar);
    uw->RegisterNamedWidget("CreditsText", cred_txt);
    uw->AddToViewport(5);

    CHECK_NEAR(hp_bar->Percent, 0.75f, 1e-3f);
    CHECK_NEAR(rage_bar->Percent, 0.40f, 1e-3f);
    CHECK_EQ(cred_txt->Text.Std(), std::string("250"));

    // Mutate live gameplay attributes & tick world -> HUD updates automatically!
    asc->SetNamedAttribute(FName("Health"), 30.0f);
    asc->SetNamedAttribute(FName("Rage"), 85.0f);
    ps->Score = 600.0f;
    world->Tick(0.016f);

    CHECK_NEAR(hp_bar->Percent, 0.30f, 1e-3f);
    CHECK_NEAR(rage_bar->Percent, 0.85f, 1e-3f);
    CHECK_EQ(cred_txt->Text.Std(), std::string("600"));

    auto summary = GetUIViewportWidgetsSummary();
    CHECK_EQ(summary.size(), static_cast<size_t>(1));
    CHECK(summary[0].progress_bars.size() >= 2u);

    // 2. Verify ActionRoguelike WidgetBlueprintGeneratedClass parent resolution (Main_HUD)
    const std::string ar_root = ooovio_test::ActionRoguelikeRoot();
    std::error_code ec;
    if (fs::is_regular_file(ar_root + "/Content/ActionRoguelike/UI/Main_HUD.uasset", ec)) {
        FPaths::SetProjectDir(FString(ar_root));
        ParsedBlueprintInfo bp;
        CHECK(InspectBlueprintAsset("/Game/ActionRoguelike/UI/Main_HUD", bp));
        CHECK(!bp.native_parent_script_path.empty());
    }

    uw->RemoveFromParent();
    ClearUIViewport();
}

OOOVIO_TEST(Parity3_DynamicMultiplayerActorSpawnDestroyAndSubobjectNetGuid) {
    using namespace ooovio;

    auto srv_world = std::make_unique<UWorld>();
    auto cli_world = std::make_unique<UWorld>();

    auto* srv_net = NewObject<UVioNetDriver>(srv_world.get(), TEXT("DynSrvNet"));
    auto* cli_net = NewObject<UVioNetDriver>(cli_world.get(), TEXT("DynCliNet"));
    uint8_t key[32];
    for (int i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(0x55 + i);
    srv_net->SetEncryptionKey(key);
    cli_net->SetEncryptionKey(key);
    CHECK(srv_net->EnableMultiClientServer(0));
    const uint16_t port = srv_net->GetBoundUdpPort();
    CHECK(cli_net->BindUdp(0));
    CHECK(cli_net->SetRemoteUdp("127.0.0.1", port));

    // Handshake
    cli_net->SendRpc(srv_net->DriverId, "HelloCoop", {'1'}, true);
    std::vector<FVioRpcMessage> srv_rpcs, cli_rpcs;
    for (int i = 0; i < 40 && srv_net->GetConnectedClientCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        srv_net->TickNetwork(0.016f);
        srv_net->PollIncoming(srv_rpcs, srv_world.get());
    }
    CHECK(srv_net->GetConnectedClientCount() >= 1u);

    // 1. Dynamically spawn a replicated actor with a named component on Server (ZERO manual client mapping!)
    auto* srv_dyn = srv_world->SpawnActor<FDynamicRepActor>(FVector(340.0, -180.0, 95.0), FRotator(0.0, 45.0, 0.0));
    auto* srv_root = NewObject<USceneComponent>(srv_dyn, TEXT("DynComp"));
    srv_dyn->SetRootComponent(srv_root);
    srv_root->RegisterComponent();
    srv_dyn->SetActorLocation(FVector(340.0, -180.0, 95.0));
    srv_dyn->bReplicates = true;
    srv_dyn->RepScore = 420;
    srv_dyn->RepTarget = srv_root; // Self subobject pointer -> must auto-map to client's DynComp!

    CHECK(srv_net->SyncWorldReplicatedActors(srv_world.get()) >= 1u);
    for (int i = 0; i < 40 && cli_net->GetDynamicSpawnedActorCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cli_net->TickNetwork(0.016f);
        cli_net->PollIncoming(cli_rpcs, cli_world.get());
    }
    CHECK_EQ(cli_net->GetDynamicSpawnedActorCount(), static_cast<size_t>(1));

    const Uuid7 cli_local_id = cli_net->ResolveLocalActorId(srv_dyn->ObjectId);
    auto* cli_dyn = Cast<FDynamicRepActor>(ObjectRegistry::Get().FindObjectById(cli_local_id));
    CHECK(cli_dyn != nullptr);
    CHECK(FVector::Distance(cli_dyn->GetActorLocation(), FVector(340.0, -180.0, 95.0)) < 1.0);
    CHECK_EQ(cli_dyn->RepScore, 420);

    // 2. Mutate & delta-sync automatically via SyncWorldReplicatedActors
    srv_dyn->SetActorLocation(FVector(610.0, 220.0, 125.0));
    srv_dyn->RepScore = 999;
    CHECK(srv_net->SyncWorldReplicatedActors(srv_world.get()) >= 1u);
    for (int i = 0; i < 40; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cli_net->TickNetwork(0.016f);
        cli_net->PollIncoming(cli_rpcs, cli_world.get());
        if (cli_dyn->RepScore == 999) break;
    }
    CHECK_EQ(cli_dyn->RepScore, 999);
    CHECK(FVector::Distance(cli_dyn->GetActorLocation(), FVector(610.0, 220.0, 125.0)) < 1.0);

    // 3. Destroy on Server -> automatic kPacketTypeActorDestroy tears down client proxy!
    srv_dyn->Destroy();
    CHECK(srv_net->SyncWorldReplicatedActors(srv_world.get()) >= 1u);
    for (int i = 0; i < 40 && cli_net->GetDynamicDestroyedActorCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cli_net->TickNetwork(0.016f);
        cli_net->PollIncoming(cli_rpcs, cli_world.get());
    }
    CHECK_EQ(cli_net->GetDynamicDestroyedActorCount(), static_cast<size_t>(1));
    CHECK(cli_dyn->IsGarbage() || cli_dyn->bActorBeingDestroyed);

    srv_net->CloseUdp();
    cli_net->CloseUdp();
}

OOOVIO_TEST(Parity4_GpuNativeNiagaraComputeSoftParticlesAndCustomMaterial) {
    using namespace ooovio;

    auto world = std::make_unique<UWorld>();
    SpawnBoxFloorOrWall(world.get(), FVector(0.0, 0.0, -20.0), 800.0, 800.0, 20.0);

    // Create a 16,384-particle GPU Niagara system with custom textured material & soft-particle depth fade
    auto* psys = NewObject<UVioParticleSystem>(world.get(), TEXT("GpuNiagara16k"));
    auto* em = NewObject<UVioParticleEmitter>(psys, TEXT("GpuEmitter16k"));
    em->MaxParticles = 16384;
    em->BurstCount = 16384;
    em->SpawnRate = 0.0f;
    em->MinLifetime = 2.0f;
    em->MaxLifetime = 3.0f;
    em->InitialVelocityMin = FVector(-180.0, -180.0, 100.0);
    em->InitialVelocityMax = FVector(180.0, 180.0, 320.0);
    em->CurlTurbulenceStrength = 90.0f;
    em->bSoftParticles = true;
    em->SoftParticleFadeDistance = 55.0f;
    auto* vfx_mat = NewObject<UMaterial>(psys, TEXT("CustomVfxMat"));
    vfx_mat->VectorParameters.Add(FName("BaseColor"), FLinearColor(0.25f, 0.85f, 1.0f, 0.9f));
    auto* vfx_tex = NewObject<UTexture2D>(vfx_mat, TEXT("VfxGlowTex"));
    vfx_tex->SizeX = 16; vfx_tex->SizeY = 16;
    vfx_tex->RGBA8Pixels.resize(16 * 16 * 4, 255u);
    vfx_mat->BaseColorTexture = vfx_tex;
    em->Material = vfx_mat;
    psys->AddEmitter(em);

    auto* vfx_act = world->SpawnActor<AActor>(FVector(0.0, 0.0, 80.0), FRotator::ZeroRotator);
    auto* vpc = NewObject<UVioParticleComponent>(vfx_act, TEXT("GpuVfxComp"));
    vpc->SetAsset(psys);
    vfx_act->SetRootComponent(vpc);
    vpc->SetWorldLocation(FVector(0.0, 0.0, 80.0));
    vpc->RegisterComponent();

    auto* cam = world->SpawnActor<ACameraActor>(FVector(-420.0, 0.0, 160.0), FRotator(-14.0, 0.0, 0.0));
    auto* pc = world->SpawnActor<APlayerController>();
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    Renderer renderer;
    if (renderer.Initialize(256, 144, false)) {
        CHECK(vpc->TickParticlesGPU(renderer.Device(), 0.016f));
        CHECK_EQ(vpc->GetActiveParticleCount(), 16384);
        CHECK(vpc->LastGpuSimulatedCount >= 16384u);

        // Verify particles actually moved under GPU compute gravity + curl noise
        const float y0 = vpc->GetEmitterPool(0)->PosZ[0];
        CHECK(vpc->TickParticlesGPU(renderer.Device(), 0.05f));
        const float y1 = vpc->GetEmitterPool(0)->PosZ[0];
        CHECK(std::fabs(y1 - y0) > 1.0f);

        // Render live Metal 3 frame with soft-particle depth fade + bound emitter texture
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(fm.triangles >= 16384u * 2u);
        renderer.Shutdown();
    }

    // Verify real ActionRoguelike Niagara asset decodes material binding when present
    const std::string ns_path = ooovio_test::ActionRoguelikeRoot() + "/Content/ActionRoguelike/Effects/NS_Projectile_WorldSpace.uasset";
    std::error_code ec;
    if (fs::is_regular_file(ns_path, ec)) {
        FPaths::SetProjectDir(FString(ooovio_test::ActionRoguelikeRoot()));
        UVioParticleSystem* ar_sys = nullptr;
        FVioVfxDecodeReport rep;
        CHECK(ExtractUAssetVfxSystem(ns_path, ar_sys, nullptr, &rep));
        CHECK(ar_sys != nullptr && ar_sys->GetNumEmitters() >= 1);
    }
}

OOOVIO_TEST(Parity5_MultiLevelLayeredPolygonNavMeshDynamicObstaclesAndNavLinkProxy) {
    using namespace ooovio;

    auto world = std::make_unique<UWorld>();
    // Lower ground floor at Z = 0
    SpawnBoxFloorOrWall(world.get(), FVector(0.0, 0.0, -25.0), 800.0, 800.0, 25.0);
    // Upper bridge deck at Z = 300 (thickness 20 -> bottom at 280, giving 280cm clearance > 160cm AgentHeight!)
    SpawnBoxFloorOrWall(world.get(), FVector(0.0, 0.0, 290.0), 500.0, 140.0, 10.0);

    auto* nav = UNavigationSystemV1::GetCurrent(world.get());
    CHECK(nav != nullptr);
    FNavMeshConfig cfg;
    cfg.BoundsMin = FVector(-700.0, -700.0, -100.0);
    cfg.BoundsMax = FVector( 700.0,  700.0,  500.0);
    cfg.CellSize = 60.0;
    cfg.AgentRadius = 25.0;
    cfg.AgentHeight = 160.0;
    nav->BuildNavMesh(world.get(), cfg);

    // 1. Bridge center (0,0) has BOTH layers (Z=0 underpass AND Z=300 bridge deck!)
    CHECK(nav->GetLayerCountAt(FVector(0.0, 0.0, 0.0)) >= 2);
    CHECK(nav->GetPolygonCount() >= 2);

    // 2. Path cleanly UNDERNEATH the bridge at Z = 0
    TArray<FVector> under_path;
    CHECK(nav->FindPathToLocationSynchronously(world.get(), FVector(-400.0, 0.0, 0.0), FVector(400.0, 0.0, 0.0), under_path));
    CHECK(under_path.Num() >= 2);
    for (const FVector& pt : under_path) {
        CHECK(std::fabs(pt.Z) < 40.0);
    }

    // 3. Path cleanly ACROSS the upper bridge at Z = 300
    TArray<FVector> over_path;
    CHECK(nav->FindPathToLocationSynchronously(world.get(), FVector(-400.0, 0.0, 300.0), FVector(400.0, 0.0, 300.0), over_path));
    CHECK(over_path.Num() >= 2);
    for (const FVector& pt : over_path) {
        CHECK(std::fabs(pt.Z - 300.0) < 40.0);
    }

    // 4. Add a dynamic obstacle blocking the center of the underpass -> path reroutes around Y!
    Uuid7 door_id = nav->AddDynamicObstacle(FBox(FVector(-60.0, -120.0, -20.0), FVector(60.0, 120.0, 200.0)), true);
    CHECK(door_id.IsValid());
    TArray<FVector> rerouted;
    CHECK(nav->FindPathToLocationSynchronously(world.get(), FVector(-400.0, 0.0, 0.0), FVector(400.0, 0.0, 0.0), rerouted));
    bool went_around = false;
    for (const FVector& pt : rerouted) {
        if (std::fabs(pt.Y) > 100.0) went_around = true;
    }
    CHECK(went_around);

    // Removing the dynamic obstacle restores direct straight-line underpass path
    CHECK(nav->RemoveDynamicObstacle(door_id));
    TArray<FVector> direct_again;
    CHECK(nav->FindPathToLocationSynchronously(world.get(), FVector(-400.0, 0.0, 0.0), FVector(400.0, 0.0, 0.0), direct_again));
    CHECK_EQ(direct_again.Num(), 2);

    // 5. ANavLinkProxy bridges lower floor (Z=0) up to bridge deck (Z=300)
    auto* link_proxy = world->SpawnActor<ANavLinkProxy>(FVector(-400.0, 240.0, 0.0), FRotator::ZeroRotator);
    link_proxy->PointLinkStart = FVector(0.0, 0.0, 0.0);
    link_proxy->PointLinkEnd = FVector(0.0, -240.0, 300.0);
    link_proxy->TraversalCost = 50.0;
    link_proxy->BeginPlay();
    CHECK(link_proxy->RegisteredLinkId.IsValid());

    TArray<FVector> climb_path;
    CHECK(nav->FindPathToLocationSynchronously(world.get(), FVector(-400.0, 240.0, 0.0), FVector(380.0, 0.0, 300.0), climb_path));
    CHECK(climb_path.Num() >= 2);
    if (climb_path.Num() >= 2) {
        CHECK(std::fabs(climb_path[0].Z) < 40.0);
        CHECK(std::fabs(climb_path[climb_path.Num() - 1].Z - 300.0) < 40.0);
    }

    link_proxy->EndPlay(EEndPlayReason::Destroyed);
}

OOOVIO_TEST(Parity6_ZenPackageUnversionedIoStoreRoundTripAndVulkanRhiParity) {
    using namespace ooovio;

    // 1. Encode/Decode FUnversionedHeader properties + zero-mask skipping
    auto* src = NewObject<FParityZenDataAsset>(nullptr, TEXT("HeroConfig"));
    src->PowerLevel = 9001;
    src->DamageScale = 2.75f;
    src->bEnabled = true;
    src->DisplayTag = TEXT("VioArena.Hero");
    src->AnchorPos = FVector(12.5, -44.0, 180.25);

    std::vector<uint8_t> unv_bytes;
    CHECK(EncodeUnversionedProperties(src, unv_bytes));
    CHECK(!unv_bytes.empty());

    // 2. Pack into a Zen cooked package, store inside a VioLZ-compressed IoStore (.utoc/.ucas), mount & hydrate!
    FZenPackageWriteInput z_in;
    z_in.package_name = "/Game/Cooked/DA_HeroConfig";
    FZenExportWriteDesc ed;
    ed.object_name = "DA_HeroConfig";
    ed.class_script_path = "/Script/ParityTest.ZenDataAsset";
    ed.unversioned_payload = unv_bytes;
    z_in.exports.push_back(std::move(ed));

    std::vector<uint8_t> zen_pkg_bytes;
    CHECK(WriteZenPackage(z_in, zen_pkg_bytes));

    const fs::path tmp_dir = fs::temp_directory_path() / ("ooovio_zen_" + Uuid7::New().ToString());
    fs::create_directories(tmp_dir);
    const fs::path utoc_path = tmp_dir / "CookedZen.utoc";
    CHECK(PakVFS::WriteIoStoreArchive(utoc_path.string(),
                                      {{"Content/Cooked/DA_HeroConfig.uasset", zen_pkg_bytes}},
                                      2u, 65536u));

    PakVFS::Get().UnmountAll();
    CHECK(PakVFS::Get().MountIoStore(utoc_path.string(), ""));
    ParsedUAsset parsed;
    std::vector<FZenDecodedExport> exports;
    CHECK(PakVFS::Get().LoadZenPackageFromIoStore("Content/Cooked/DA_HeroConfig.uasset", parsed, &exports));
    CHECK_EQ(parsed.package_name, std::string("/Game/Cooked/DA_HeroConfig"));
    CHECK_EQ(exports.size(), static_cast<size_t>(1));

    UObject* hydrated_raw = HydrateZenExportObject(exports[0]);
    auto* hydrated = Cast<FParityZenDataAsset>(hydrated_raw);
    CHECK(hydrated != nullptr);
    CHECK_EQ(hydrated->PowerLevel, 9001);
    CHECK_NEAR(hydrated->DamageScale, 2.75f, 1e-4f);
    CHECK(hydrated->bEnabled);
    CHECK_EQ(hydrated->DisplayTag.Std(), std::string("VioArena.Hero"));
    CHECK_NEAR(hydrated->AnchorPos.X, 12.5, 1e-4);
    CHECK_NEAR(hydrated->AnchorPos.Z, 180.25, 1e-4);
    PakVFS::Get().UnmountAll();
    fs::remove_all(tmp_dir);

    // 3. Vulkan 1.3 GLSL 4.60 shader structural parity & CPU-reference device parity
    std::string vk_report;
    CHECK(ValidateVulkanShaderParity(&vk_report));
    auto vk_dev = CreateVulkanRHIDevice();
    CHECK(vk_dev != nullptr);
    CHECK(vk_dev->BackendType() == RHIBackendType::Vulkan);
    CHECK(vk_dev->Initialize(128, 72, true, nullptr));

    GpuParticleSimParams ps{};
    ps.gravity_dt[2] = -980.0f;
    ps.gravity_dt[3] = 0.05f;
    ps.count = 4;
    std::vector<GpuParticleState> pts(4);
    for (auto& p : pts) {
        p.pos_age[2] = 100.0f;
        p.vel_life[3] = 2.0f;
        p.size_flags[0] = 12.0f; p.size_flags[1] = 12.0f; p.size_flags[2] = 4.0f;
    }
    CHECK(vk_dev->SimulateGpuParticles(ps, pts));
    CHECK(pts[0].pos_age[2] < 100.0f); // fell under gravity
    vk_dev->Shutdown();
}

OOOVIO_TEST(Parity7_VioArena4thProjectGameFeatureGasCookedZenShowcase) {
    using namespace ooovio;
    ClearUIViewport();

    // 1. Build a real 4th UE5-architecture C++ GameFeature Arena module out-of-tree via ooovio_uht + ooovio_build!
    const fs::path src_dir = fs::temp_directory_path() / ("ooovio_vioarena_src_" + Uuid7::New().ToString());
    const fs::path out_dir = fs::temp_directory_path() / ("ooovio_vioarena_out_" + Uuid7::New().ToString());
    fs::create_directories(src_dir / "Source" / "VioArena");
    const fs::path uproj = src_dir / "VioArena.uproject";
    {
        std::ofstream f(uproj);
        f << "{\n"
          << "  \"FileVersion\": 3,\n"
          << "  \"EngineAssociation\": \"5.9\",\n"
          << "  \"Modules\": [{\"Name\":\"VioArena\",\"Type\":\"Runtime\",\"LoadingPhase\":\"Default\"}]\n"
          << "}\n";
    }
    {
        std::ofstream f(src_dir / "Source" / "VioArena" / "VioArenaHero.h");
        f << "#pragma once\n"
          << "#include \"CoreMinimal.h\"\n"
          << "#include \"GameFramework/Actor.h\"\n"
          << "#include \"VioArenaHero.generated.h\"\n"
          << "UCLASS()\n"
          << "class VIOARENA_API AVioArenaHero : public AActor {\n"
          << "    GENERATED_BODY()\n"
          << "public:\n"
          << "    UPROPERTY(Replicated)\n"
          << "    float ArenaShield = 100.0f;\n"
          << "};\n";
    }
    {
        std::ofstream f(src_dir / "Source" / "VioArena" / "VioArena.cpp");
        f << "#include \"Modules/ModuleManager.h\"\n"
          << "#include \"VioArenaHero.h\"\n"
          << "void AVioArenaHero::GetLifetimeReplicatedProps(TArray<FLifetimeProperty>& OutLifetimeProps) const {\n"
          << "    Super::GetLifetimeReplicatedProps(OutLifetimeProps);\n"
          << "}\n"
          << "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, VioArena, \"VioArena\");\n";
    }

    BuildOptions bo;
    bo.uproject_path = uproj.string();
    bo.engine_root = ooovio::ResolveEngineRootPath().string();
    bo.output_dir = out_dir.string();
    BuildResult br = BuildProject(bo);
    CHECK(br.ok);
    CHECK(fs::is_regular_file(br.output_dylib));
    void* dl = TestDlOpen7(br.output_dylib.c_str());
    CHECK(dl != nullptr);
    UClass* hero_cls = ClassRegistry::Get().FindClassByName("AVioArenaHero");
    if (!hero_cls) hero_cls = ClassRegistry::Get().FindClassByName("VioArenaHero");
    CHECK(hero_cls != nullptr);

    // 2. Construct live VioArena world: multi-level bridge + underpass, GameFeature plugin, GAS, GPU Niagara VFX, reactive HUD
    auto world = std::make_unique<UWorld>();
    auto* sun_act = world->SpawnActor<AActor>();
    auto* sun = NewObject<UDirectionalLightComponent>(sun_act, TEXT("ArenaSun"));
    sun->SetWorldRotation(FRotator(-42.0, -35.0, 0.0));
    sun->Intensity = 4.0f;
    sun->LightColor = FLinearColor(1.0f, 0.95f, 0.86f, 1.0f);
    sun->RegisterComponent();
    sun_act->SetRootComponent(sun);

    auto* sky = NewObject<USkyLightComponent>(sun_act, TEXT("ArenaSky"));
    sky->Intensity = 1.6f;
    sky->RegisterComponent();
    auto* atmo = NewObject<USkyAtmosphereComponent>(sun_act, TEXT("ArenaAtmo"));
    atmo->RegisterComponent();

    // Arena floor + upper overpass bridge + glowing pillars
    SpawnBoxFloorOrWall(world.get(), FVector(0.0, 0.0, -25.0), 1200.0, 1200.0, 25.0, FLinearColor(0.24f, 0.27f, 0.32f, 1.0f));
    SpawnBoxFloorOrWall(world.get(), FVector(0.0, 0.0, 275.0), 460.0, 160.0, 15.0, FLinearColor(0.32f, 0.48f, 0.68f, 1.0f));
    SpawnBoxFloorOrWall(world.get(), FVector(-440.0, -140.0, 130.0), 30.0, 30.0, 135.0, FLinearColor(0.75f, 0.38f, 0.18f, 1.0f));
    SpawnBoxFloorOrWall(world.get(), FVector( 440.0, -140.0, 130.0), 30.0, 30.0, 135.0, FLinearColor(0.75f, 0.38f, 0.18f, 1.0f));

    // Activate modular GameFeature plugin
    auto* gf_sub = world->GetSubsystem<UVioGameFeatureSubsystem>();
    CHECK(gf_sub != nullptr);
    FVioGameFeatureSpec gf;
    gf.DisplayName = TEXT("GF_VioArenaOverdrive");
    bool gf_activated = false;
    gf.OnActivate = [&](UWorld*) { gf_activated = true; };
    const Uuid7 gfid = gf_sub->RegisterFeature(gf);
    CHECK(gf_sub->LoadFeature(gfid));
    CHECK(gf_sub->ActivateFeature(gfid, world.get()));
    CHECK(gf_activated);

    // Spawn compiled AVioArenaHero from the out-of-tree .dylib + GAS + layered NavMesh
    AActor* hero = world->SpawnActorByClass(hero_cls);
    CHECK(hero != nullptr);
    hero->SetActorLocation(FVector(0.0, 0.0, 290.0));
    auto* asc = NewObject<UVioAbilitySystemComponent>(hero, TEXT("ArenaGAS"));
    asc->RegisterComponent();
    asc->SetNamedAttribute(FName("Health"), 88.0f);
    asc->SetNamedAttribute(FName("HealthMax"), 100.0f);
    asc->SetNamedAttribute(FName("Rage"), 65.0f);
    asc->SetNamedAttribute(FName("RageMax"), 100.0f);

    auto* nav = UNavigationSystemV1::GetCurrent(world.get());
    FNavMeshConfig ncfg;
    ncfg.BoundsMin = FVector(-700.0, -700.0, -60.0);
    ncfg.BoundsMax = FVector( 700.0,  700.0,  460.0);
    ncfg.CellSize = 70.0;
    nav->BuildNavMesh(world.get(), ncfg);
    CHECK(nav->GetLayerCountAt(FVector(0.0, 0.0, 0.0)) >= 2);

    // GPU-computed 4,096-particle energy fountain on the bridge
    auto* vfx_sys = NewObject<UVioParticleSystem>(world.get(), TEXT("ArenaFountain"));
    auto* vfx_em = NewObject<UVioParticleEmitter>(vfx_sys, TEXT("EnergySparks"));
    vfx_em->MaxParticles = 4096;
    vfx_em->BurstCount = 2048;
    vfx_em->SpawnRate = 400.0f;
    vfx_em->StartSize = 22.0f;
    vfx_em->EndSize = 4.0f;
    vfx_em->StartColor = FLinearColor(0.20f, 0.90f, 1.0f, 0.95f);
    vfx_em->EndColor = FLinearColor(0.85f, 0.25f, 1.0f, 0.0f);
    vfx_em->InitialVelocityMin = FVector(-140.0, -140.0, 120.0);
    vfx_em->InitialVelocityMax = FVector(140.0, 140.0, 340.0);
    vfx_em->Gravity = FVector(0.0, 0.0, -320.0);
    vfx_em->CurlTurbulenceStrength = 75.0f;
    vfx_em->SoftParticleFadeDistance = 50.0f;
    vfx_sys->AddEmitter(vfx_em);
    auto* vfx_a = world->SpawnActor<AActor>(FVector(0.0, 0.0, 315.0), FRotator::ZeroRotator);
    auto* vfx_c = NewObject<UVioParticleComponent>(vfx_a, TEXT("ArenaVfxComp"));
    vfx_c->SetAsset(vfx_sys);
    vfx_a->SetRootComponent(vfx_c);
    vfx_c->SetWorldLocation(FVector(0.0, 0.0, 315.0));
    vfx_c->RegisterComponent();

    // Camera + reactive HUD
    auto* pc = world->SpawnActor<APlayerController>();
    auto* cam = world->SpawnActor<ACameraActor>(FVector(-820.0, -560.0, 440.0), FRotator(-22.0, 34.0, 0.0));
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    auto* hud_w = NewObject<UUserWidget>(pc, TEXT("VioArenaHud"));
    hud_w->OwningPlayer = pc;
    auto hroot = std::make_shared<FVioCanvasPanel>();
    auto title = std::make_shared<FVioTextBlock>(TEXT("VIOARENA  OVERDRIVE  2-LAYER NAV  GPU VFX"), 1.05f, FLinearColor(0.95f, 0.98f, 1.0f, 1.0f));
    auto hp_bar = std::make_shared<FVioProgressBar>(0.88f, FVector2D(240.0, 18.0));
    hp_bar->FillColor = FLinearColor(0.18f, 0.88f, 0.45f, 1.0f);
    auto rage_bar = std::make_shared<FVioProgressBar>(0.65f, FVector2D(200.0, 12.0));
    rage_bar->FillColor = FLinearColor(0.20f, 0.78f, 1.0f, 1.0f);
    hroot->AddSlot(title, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.f, 18.f, 460.f, 24.f));
    hroot->AddSlot(hp_bar, FVioAnchors(0.0, 1.0, 0.0, 1.0), FMargin(20.f, -54.f, 240.f, 18.f));
    hroot->AddSlot(rage_bar, FVioAnchors(0.0, 1.0, 0.0, 1.0), FMargin(20.f, -30.f, 200.f, 12.f));
    hud_w->SetRootWidget(hroot);
    hud_w->RegisterNamedWidget("HealthBar", hp_bar);
    hud_w->RegisterNamedWidget("RageBar", rage_bar);
    hud_w->AddToViewport(10);

    Renderer renderer;
    if (renderer.Initialize(640, 360, false)) {
        for (int s = 0; s < 10; ++s) {
            CHECK(vfx_c->TickParticlesGPU(renderer.Device(), 0.033f));
        }
        FrameMetrics fm{};
        for (int i = 0; i < 3; ++i) {
            CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        }
        const std::string out_png = ooovio_test::ArtifactDir() + "/vio_arena_4th_project_showcase.png";
        CHECK(renderer.SaveScreenshotPNG(out_png));
        std::printf("  [VioArena 4th Project] dylib=%s nav_layers=%d nav_polys=%d gpu_particles=%d render=%.2fms\n",
                    br.output_dylib.c_str(), nav->GetLayerCountAt(FVector(0.0, 0.0, 0.0)),
                    nav->GetPolygonCount(), vfx_c->GetActiveParticleCount(), fm.render_ms);
        renderer.Shutdown();
    }

    hud_w->RemoveFromParent();
    ClearUIViewport();
    world.reset();
    (void)dl;
    std::error_code ec;
    fs::remove_all(src_dir, ec);
    fs::remove_all(out_dir, ec);
}
