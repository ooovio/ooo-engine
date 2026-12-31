#include "test_framework.h"
#include "ooovio/vio_pcg.h"
#include "ooovio/vio_framework_ext.h"
#include "ue/ProceduralMeshComponent.h"

#include <cstring>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace {

class UTestCustomSaveGame : public UVioSaveGame {
    OOOVIO_DECLARE_CLASS(UTestCustomSaveGame, UVioSaveGame, VioTest)
public:
    int32 PlayerLevel = 0;
    float HealthPct = 0.f;
    bool bHardcoreMode = false;
    FString HeroTitle;
    FVector CheckpointPos = FVector::ZeroVector;

    static void RegisterReflectedProps() {
        static bool bRegistered = false;
        if (bRegistered) return;
        bRegistered = true;
        UClass* cls = StaticClass();
        UTestCustomSaveGame sample;
        auto memberOffset = [&sample](const void* member) -> size_t {
            return static_cast<size_t>(reinterpret_cast<const uint8_t*>(member) -
                                       reinterpret_cast<const uint8_t*>(&sample));
        };
        cls->AddProperty(FName(TEXT("PlayerLevel")), EPropertyType::Int32, memberOffset(&sample.PlayerLevel), sizeof(int32), "int32");
        cls->AddProperty(FName(TEXT("HealthPct")), EPropertyType::Float, memberOffset(&sample.HealthPct), sizeof(float), "float");
        cls->AddProperty(FName(TEXT("bHardcoreMode")), EPropertyType::Bool, memberOffset(&sample.bHardcoreMode), sizeof(bool), "bool");
        cls->AddProperty(FName(TEXT("HeroTitle")), EPropertyType::FString, memberOffset(&sample.HeroTitle), sizeof(FString), "FString");
        cls->AddProperty(FName(TEXT("CheckpointPos")), EPropertyType::FVector, memberOffset(&sample.CheckpointPos), sizeof(FVector), "FVector");
    }
};

AActor* SpawnFlatTerrain(UWorld* World, double HalfExtent, double Z) {
    AActor* GroundActor = World->SpawnActor<AActor>();
    auto* Root = NewObject<USceneComponent>(GroundActor);
    GroundActor->SetRootComponent(Root);
    Root->RegisterComponent();

    auto* Mesh = NewObject<UProceduralMeshComponent>(GroundActor);
    Mesh->SetupAttachment(Root);
    Mesh->RegisterComponent();

    TArray<FVector> Verts = {
        FVector(-HalfExtent, -HalfExtent, Z),
        FVector( HalfExtent, -HalfExtent, Z),
        FVector( HalfExtent,  HalfExtent, Z),
        FVector(-HalfExtent,  HalfExtent, Z)
    };
    TArray<int32> Tris = {0, 1, 2, 0, 2, 3};
    TArray<FVector> Normals = {
        FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector
    };
    Mesh->CreateMeshSection(0, Verts, Tris, Normals, {}, {}, {}, true);
    return GroundActor;
}

AActor* SpawnBoxActorWithCollision(UWorld* World, const FVector& Location) {
    AActor* Actor = World->SpawnActor<AActor>();
    auto* Root = NewObject<USceneComponent>(Actor);
    Actor->SetRootComponent(Root);
    Root->RegisterComponent();
    Actor->SetActorLocation(Location);

    auto* Mesh = NewObject<UProceduralMeshComponent>(Actor);
    Mesh->SetupAttachment(Root);
    Mesh->RegisterComponent();
    TArray<FVector> Verts = {
        FVector(-50.0, -50.0, 0.0),
        FVector( 50.0, -50.0, 0.0),
        FVector( 50.0,  50.0, 0.0),
        FVector(-50.0,  50.0, 0.0)
    };
    TArray<int32> Tris = {0, 1, 2, 0, 2, 3};
    TArray<FVector> Normals = {
        FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector
    };
    Mesh->CreateMeshSection(0, Verts, Tris, Normals, {}, {}, {}, true);
    return Actor;
}

} // namespace

// ============================================================================
// 1. PCG Full Pipeline -> ISM Spawning, Determinism & Cycle Detection
// ============================================================================

OOOVIO_TEST(pcg_full_pipeline_and_ism_spawning) {
    UWorld* World = NewObject<UWorld>();
    CHECK(World != nullptr);
    SpawnFlatTerrain(World, 2000.0, 0.0);

    auto* MeshAsset = NewObject<UStaticMesh>();
    auto* MatAsset = NewObject<UMaterialInterface>();

    auto* Graph = NewObject<UVioPCGGraph>();
    CHECK(Graph != nullptr);

    // 1. SurfaceSampler over [-1000, 1000]^2 with 100cm spacing
    FVioPCGNode surfaceNode;
    surfaceNode.Type = EVioPCGNodeType::SurfaceSampler;
    surfaceNode.BoundsMin = FVector(-1000.0, -1000.0, -100.0);
    surfaceNode.BoundsMax = FVector( 1000.0,  1000.0,  200.0);
    surfaceNode.GridSpacingCm = 100.0;
    surfaceNode.MaxSlopeDegrees = 40.f;
    surfaceNode.JitterRatio = 0.2f;
    surfaceNode.Seed = 4242u;
    const ooovio::Uuid7 surfaceId = Graph->AddNode(surfaceNode);

    // 2. SplineSampler road corridor down Y=0 from X=-1000 to X=1000 (used as Difference Pin 1)
    FVioPCGNode splineNode;
    splineNode.Type = EVioPCGNodeType::SplineSampler;
    splineNode.ControlPoints = {
        FVector(-1000.0, 0.0, 0.0),
        FVector(    0.0, 0.0, 0.0),
        FVector( 1000.0, 0.0, 0.0)
    };
    splineNode.SampleSpacingCm = 100.0;
    splineNode.bClosedLoop = false;
    splineNode.bAlignToTangent = true;
    const ooovio::Uuid7 splineId = Graph->AddNode(splineNode);

    // Widen spline bounds so it excludes a 160cm-wide road corridor
    FVioPCGNode splineBoundsNode;
    splineBoundsNode.Type = EVioPCGNodeType::BoundsModifier;
    splineBoundsNode.BoundsMin = FVector(-80.0, -80.0, -200.0);
    splineBoundsNode.BoundsMax = FVector( 80.0,  80.0,  200.0);
    splineBoundsNode.BoundsScale = FVector::OneVector;
    const ooovio::Uuid7 splineBoundsId = Graph->AddNode(splineBoundsNode);

    // 3. DensityNoise (deterministic 3D Perlin fBm)
    FVioPCGNode noiseNode;
    noiseNode.Type = EVioPCGNodeType::DensityNoise;
    noiseNode.NoiseScale = 0.004;
    noiseNode.Octaves = 3;
    noiseNode.Seed = 777u;
    const ooovio::Uuid7 noiseId = Graph->AddNode(noiseNode);

    // 4. DensityFilter
    FVioPCGNode filterNode;
    filterNode.Type = EVioPCGNodeType::DensityFilter;
    filterNode.MinDensity = 0.35f;
    filterNode.MaxDensity = 1.0f;
    const ooovio::Uuid7 filterId = Graph->AddNode(filterNode);

    // 5. BoundsModifier scaling existing bounds
    FVioPCGNode boundsModNode;
    boundsModNode.Type = EVioPCGNodeType::BoundsModifier;
    boundsModNode.BoundsScale = FVector(1.5, 1.5, 1.5);
    const ooovio::Uuid7 boundsModId = Graph->AddNode(boundsModNode);

    // 6. Difference (box + sphere + spline corridor pin 1)
    FVioPCGNode diffNode;
    diffNode.Type = EVioPCGNodeType::Difference;
    diffNode.ExclusionBoxes.push_back(FBox(FVector(400.0, 400.0, -100.0), FVector(900.0, 900.0, 100.0)));
    diffNode.ExclusionSpheres.push_back({FVector(-600.0, -600.0, 0.0), 300.0});
    const ooovio::Uuid7 diffId = Graph->AddNode(diffNode);

    // 7. TransformPoints (deterministic jitter + yaw + uniform scale)
    FVioPCGNode xformNode;
    xformNode.Type = EVioPCGNodeType::TransformPoints;
    xformNode.OffsetMin = FVector(0.0, 0.0, 5.0);
    xformNode.OffsetMax = FVector(0.0, 0.0, 5.0);
    xformNode.RotationMin = FRotator(0.0, -180.0, 0.0);
    xformNode.RotationMax = FRotator(0.0,  180.0, 0.0);
    xformNode.ScaleMin = FVector(0.8, 0.8, 0.8);
    xformNode.ScaleMax = FVector(1.4, 1.4, 1.4);
    xformNode.bUniformScale = true;
    xformNode.Seed = 999u;
    const ooovio::Uuid7 xformId = Graph->AddNode(xformNode);

    // 8. SelfPruning (O(N) 3D spatial hash keeping higher density points)
    FVioPCGNode pruneNode;
    pruneNode.Type = EVioPCGNodeType::SelfPruning;
    pruneNode.MinDistanceCm = 150.0;
    const ooovio::Uuid7 pruneId = Graph->AddNode(pruneNode);

    // 9. StaticMeshSpawner
    FVioPCGNode spawnerNode;
    spawnerNode.Type = EVioPCGNodeType::StaticMeshSpawner;
    spawnerNode.Mesh = MeshAsset;
    spawnerNode.OverrideMaterial = MatAsset;
    const ooovio::Uuid7 spawnerId = Graph->AddNode(spawnerNode);

    CHECK(Graph->Connect(surfaceId, noiseId, 0));
    CHECK(Graph->Connect(noiseId, filterId, 0));
    CHECK(Graph->Connect(filterId, boundsModId, 0));
    CHECK(Graph->Connect(boundsModId, diffId, 0));
    CHECK(Graph->Connect(splineId, splineBoundsId, 0));
    CHECK(Graph->Connect(splineBoundsId, diffId, 1));
    CHECK(Graph->Connect(diffId, xformId, 0));
    CHECK(Graph->Connect(xformId, pruneId, 0));
    CHECK(Graph->Connect(pruneId, spawnerId, 0));

    // Attach to UVioPCGComponent and generate
    AActor* PcgOwner = World->SpawnActor<AActor>();
    auto* PcgComp = NewObject<UVioPCGComponent>(PcgOwner);
    PcgComp->Graph = Graph;
    PcgComp->RegisterComponent();

    CHECK(PcgComp->Generate(World));
    CHECK(PcgComp->GetLastPointCount() > 10u);
    CHECK_EQ(PcgComp->GetSpawnedISMCount(), 1);

    UInstancedStaticMeshComponent* SpawnedISM = PcgComp->GetSpawnedISMs()[0];
    CHECK(SpawnedISM != nullptr);
    CHECK_EQ(static_cast<size_t>(SpawnedISM->GetInstanceCount()), PcgComp->GetLastPointCount());
    CHECK(SpawnedISM->GetStaticMesh() == MeshAsset);
    CHECK(SpawnedISM->GetMaterial(0) == MatAsset);

    // Validate every surviving point's invariants
    const auto& pts = PcgComp->LastPoints;
    for (size_t i = 0; i < pts.size(); ++i) {
        const FVector& p = pts[i].Transform.Translation;
        CHECK_NEAR(p.Z, 5.0, 1e-2);
        CHECK(pts[i].Density >= 0.35f && pts[i].Density <= 1.0f);
        // Excluded box [400..900, 400..900]
        CHECK(!(p.X >= 400.0 && p.X <= 900.0 && p.Y >= 400.0 && p.Y <= 900.0));
        // Excluded sphere at (-600, -600, 0), r=300
        CHECK(FVector::Distance(FVector(p.X, p.Y, 0.0), FVector(-600.0, -600.0, 0.0)) > 300.0 - 1e-3);
        // Excluded spline corridor |Y| <= 80
        CHECK(std::fabs(p.Y) > 79.0);
        // Uniform scale in [0.8, 1.4]
        CHECK_NEAR(pts[i].Transform.Scale3D.X, pts[i].Transform.Scale3D.Y, 1e-6);
        CHECK_NEAR(pts[i].Transform.Scale3D.X, pts[i].Transform.Scale3D.Z, 1e-6);
        CHECK(pts[i].Transform.Scale3D.X >= 0.8 - 1e-6 && pts[i].Transform.Scale3D.X <= 1.4 + 1e-6);
        // SelfPruning pairwise min distance >= 150 cm
        for (size_t j = i + 1; j < pts.size(); ++j) {
            CHECK(FVector::Distance(p, pts[j].Transform.Translation) >= 150.0 - 1e-3);
        }
    }

    // Determinism check: execute graph a second time and verify identical points
    std::vector<FVioPCGPoint> secondRun;
    CHECK(Graph->Execute(World, secondRun, nullptr));
    CHECK_EQ(secondRun.size(), pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        CHECK(secondRun[i].Transform.Translation.Equals(pts[i].Transform.Translation, 1e-6));
        CHECK_NEAR(secondRun[i].Density, pts[i].Density, 1e-6);
        CHECK_EQ(secondRun[i].Seed, pts[i].Seed);
    }

    // Cleanup unregisters and clears spawned ISMs
    PcgComp->Cleanup();
    CHECK_EQ(PcgComp->GetSpawnedISMCount(), 0);
    CHECK_EQ(PcgComp->GetLastPointCount(), 0u);
    CHECK_EQ(SpawnedISM->GetInstanceCount(), 0);

    // Cycle detection test
    auto* CyclicGraph = NewObject<UVioPCGGraph>();
    FVioPCGNode aNode; aNode.Type = EVioPCGNodeType::DensityFilter;
    FVioPCGNode bNode; bNode.Type = EVioPCGNodeType::DensityFilter;
    const ooovio::Uuid7 aId = CyclicGraph->AddNode(aNode);
    const ooovio::Uuid7 bId = CyclicGraph->AddNode(bNode);
    CHECK(CyclicGraph->Connect(aId, bId, 0));
    CHECK(CyclicGraph->Connect(bId, aId, 0));
    std::vector<FVioPCGPoint> cyclicOut;
    CHECK(!CyclicGraph->Execute(World, cyclicOut, nullptr));
}

// ============================================================================
// 2. Streaming Data Layers & HLOD Runtime
// ============================================================================

OOOVIO_TEST(data_layers_and_hlod_runtime) {
    UWorld* World = NewObject<UWorld>();
    FVioDataLayerManager Mgr;

    const ooovio::Uuid7 LayerId = Mgr.CreateDataLayer(FString(TEXT("CombatArena")));
    CHECK(LayerId.IsValid());
    CHECK(Mgr.HasDataLayer(LayerId));
    CHECK_EQ(Mgr.GetDataLayerState(LayerId), EVioDataLayerState::Unloaded);

    AActor* ArenaActor = SpawnBoxActorWithCollision(World, FVector(0.0, 0.0, 0.0));
    auto* ArenaPrim = Cast<UPrimitiveComponent>(ArenaActor->OwnedComponents[1]);
    CHECK(ArenaPrim != nullptr);
    CHECK(ArenaPrim->IsCollisionEnabled());

    // Adding actor to an Unloaded layer hides it and disables collision
    CHECK(Mgr.AddActorToLayer(LayerId, ArenaActor));
    CHECK_EQ(Mgr.GetLayerActorCount(LayerId), 1u);
    CHECK(ArenaActor->bHidden);
    CHECK(!ArenaPrim->IsCollisionEnabled());

    // Transition to Loaded keeps actor hidden / collision off
    CHECK(Mgr.SetDataLayerState(LayerId, EVioDataLayerState::Loaded));
    CHECK_EQ(Mgr.GetDataLayerState(LayerId), EVioDataLayerState::Loaded);
    CHECK(ArenaActor->bHidden);
    CHECK(!ArenaPrim->IsCollisionEnabled());

    // Transition to Activated unhides actor and restores collision cleanly
    CHECK(Mgr.SetDataLayerState(LayerId, EVioDataLayerState::Activated));
    CHECK_EQ(Mgr.GetDataLayerState(LayerId), EVioDataLayerState::Activated);
    CHECK(!ArenaActor->bHidden);
    CHECK(ArenaPrim->IsCollisionEnabled());

    // HLOD Proxy swapping
    AActor* ProxyActor = SpawnBoxActorWithCollision(World, FVector(10000.0, 0.0, 0.0));
    AActor* DetailA = SpawnBoxActorWithCollision(World, FVector(9900.0, 0.0, 0.0));
    AActor* DetailB = SpawnBoxActorWithCollision(World, FVector(10100.0, 0.0, 0.0));

    FVioHLODProxy Hlod;
    Hlod.CellCenter = FVector(10000.0, 0.0, 0.0);
    Hlod.SwapDistanceCm = 5000.0;
    Hlod.ProxyActor = ProxyActor;
    Hlod.DetailActors = {DetailA, DetailB};
    const ooovio::Uuid7 ProxyId = Mgr.RegisterHLODProxy(Hlod);
    CHECK(ProxyId.IsValid());

    // Viewer far away (10000 cm > 5000 cm): Proxy visible, Details hidden
    Mgr.UpdateHLOD(FVector(0.0, 0.0, 0.0));
    CHECK(Mgr.FindHLODProxy(ProxyId)->bShowingProxy);
    CHECK(!ProxyActor->bHidden);
    CHECK(DetailA->bHidden);
    CHECK(DetailB->bHidden);

    // Viewer close (2000 cm <= 5000 cm): Proxy hidden, Details visible
    Mgr.UpdateHLOD(FVector(8000.0, 0.0, 0.0));
    CHECK(!Mgr.FindHLODProxy(ProxyId)->bShowingProxy);
    CHECK(ProxyActor->bHidden);
    CHECK(!DetailA->bHidden);
    CHECK(!DetailB->bHidden);
}

// ============================================================================
// 3. Asset Manager & Async Streaming
// ============================================================================

OOOVIO_TEST(asset_manager_async_bundle_and_refcount) {
    auto* Mgr = NewObject<UVioAssetManager>();
    CHECK(Mgr != nullptr);

    std::atomic<int32> loadCountA{0};
    std::atomic<int32> loadCountB{0};
    std::atomic<int32> loadCountC{0};

    FVioPrimaryAssetId IdA{ooovio::Uuid7::New(), FName(TEXT("StaticMesh")), FName(TEXT("RockMesh"))};
    FVioPrimaryAssetId IdB{ooovio::Uuid7::New(), FName(TEXT("StaticMesh")), FName(TEXT("TreeMesh"))};
    FVioPrimaryAssetId IdC{ooovio::Uuid7::New(), FName(TEXT("Material")),   FName(TEXT("BarkMat"))};

    const ooovio::Uuid7 AssetA = Mgr->RegisterAsset(IdA, [&]() -> UObject* {
        loadCountA.fetch_add(1, std::memory_order_relaxed);
        return NewObject<UStaticMesh>();
    });
    const ooovio::Uuid7 AssetB = Mgr->RegisterAsset(IdB, [&]() -> UObject* {
        loadCountB.fetch_add(1, std::memory_order_relaxed);
        return NewObject<UStaticMesh>();
    });
    const ooovio::Uuid7 AssetC = Mgr->RegisterAsset(IdC, [&]() -> UObject* {
        loadCountC.fetch_add(1, std::memory_order_relaxed);
        return NewObject<UMaterialInterface>();
    });

    // Synchronous load of AssetA
    UObject* SyncObjA = Mgr->LoadAssetSync(AssetA);
    CHECK(SyncObjA != nullptr);
    CHECK_EQ(loadCountA.load(), 1);
    CHECK_EQ(Mgr->GetAssetRefCount(AssetA), 1);

    // Async bundle load of {AssetA, AssetB, AssetC}
    std::mutex doneMtx;
    std::condition_variable doneCv;
    bool callbackFired = false;
    ooovio::Uuid7 callbackHandleId;

    auto handle = Mgr->LoadBundleAsync({AssetA, AssetB, AssetC}, [&](std::shared_ptr<FVioStreamableHandle> h) {
        std::lock_guard<std::mutex> lk(doneMtx);
        callbackFired = (h != nullptr && h->bLoaded.load(std::memory_order_acquire));
        if (h) callbackHandleId = h->HandleId;
        doneCv.notify_one();
    });

    CHECK(handle != nullptr);
    CHECK(handle->HandleId.IsValid());

    {
        std::unique_lock<std::mutex> lk(doneMtx);
        CHECK(doneCv.wait_for(lk, std::chrono::seconds(5), [&]() { return callbackFired; }));
    }

    CHECK(handle->bLoaded.load(std::memory_order_acquire));
    CHECK_EQ(callbackHandleId, handle->HandleId);
    CHECK_EQ(handle->RefCount, 1);

    // AssetA was already loaded synchronously so loader ran once; B & C ran once in async bundle
    CHECK_EQ(loadCountA.load(), 1);
    CHECK_EQ(loadCountB.load(), 1);
    CHECK_EQ(loadCountC.load(), 1);
    CHECK(Mgr->IsAssetLoaded(AssetA));
    CHECK(Mgr->IsAssetLoaded(AssetB));
    CHECK(Mgr->IsAssetLoaded(AssetC));
    CHECK_EQ(Mgr->GetAssetRefCount(AssetA), 2);
    CHECK_EQ(Mgr->GetAssetRefCount(AssetB), 1);
    CHECK_EQ(Mgr->GetAssetRefCount(AssetC), 1);

    // Release bundle handle: B & C drop to refcount 0 and unload; A stays loaded with refcount 1
    Mgr->ReleaseHandle(handle);
    CHECK_EQ(handle->RefCount, 0);
    CHECK_EQ(Mgr->GetAssetRefCount(AssetA), 1);
    CHECK(Mgr->IsAssetLoaded(AssetA));
    CHECK_EQ(Mgr->GetAssetRefCount(AssetB), 0);
    CHECK(!Mgr->IsAssetLoaded(AssetB));
    CHECK_EQ(Mgr->GetAssetRefCount(AssetC), 0);
    CHECK(!Mgr->IsAssetLoaded(AssetC));

    delete Mgr;
}

// ============================================================================
// 4. Modular Game Feature Plugins
// ============================================================================

OOOVIO_TEST(game_feature_plugin_lifecycle) {
    UWorld* World = NewObject<UWorld>();
    auto* Subsys = World->GetSubsystem<UVioGameFeatureSubsystem>();
    CHECK(Subsys != nullptr);

    int32 activateCalls = 0;
    int32 deactivateCalls = 0;
    UWorld* capturedWorld = nullptr;

    FVioGameFeatureSpec Spec;
    Spec.DisplayName = FString(TEXT("SeasonalEventPack"));
    Spec.OnActivate = [&](UWorld* W) {
        ++activateCalls;
        capturedWorld = W;
    };
    Spec.OnDeactivate = [&](UWorld* W) {
        ++deactivateCalls;
        capturedWorld = W;
    };

    const ooovio::Uuid7 FeatureId = Subsys->RegisterFeature(Spec);
    CHECK(FeatureId.IsValid());
    CHECK(Subsys->HasFeature(FeatureId));
    CHECK_EQ(Subsys->GetFeatureState(FeatureId), EVioGameFeatureState::Registered);
    CHECK_EQ(Subsys->GetActiveFeatureCount(), 0u);

    CHECK(Subsys->LoadFeature(FeatureId));
    CHECK_EQ(Subsys->GetFeatureState(FeatureId), EVioGameFeatureState::Loaded);
    CHECK_EQ(activateCalls, 0);

    CHECK(Subsys->ActivateFeature(FeatureId, World));
    CHECK_EQ(Subsys->GetFeatureState(FeatureId), EVioGameFeatureState::Active);
    CHECK_EQ(Subsys->GetActiveFeatureCount(), 1u);
    CHECK_EQ(activateCalls, 1);
    CHECK(capturedWorld == World);

    // Activating an already active feature is idempotent
    CHECK(Subsys->ActivateFeature(FeatureId, World));
    CHECK_EQ(activateCalls, 1);

    CHECK(Subsys->DeactivateFeature(FeatureId, World));
    CHECK_EQ(Subsys->GetFeatureState(FeatureId), EVioGameFeatureState::Loaded);
    CHECK_EQ(Subsys->GetActiveFeatureCount(), 0u);
    CHECK_EQ(deactivateCalls, 1);
}

// ============================================================================
// 5. Localization Culture Switching & Formatting
// ============================================================================

OOOVIO_TEST(localization_culture_fallback_and_formatting) {
    auto* Loc = NewObject<UVioLocalizationManager>();
    CHECK(Loc != nullptr);
    CHECK(Loc->GetActiveCulture().Equals(FString(TEXT("en")), ESearchCase::IgnoreCase));

    const ooovio::Uuid7 TableId = Loc->RegisterStringTable(FString(TEXT("en")));
    CHECK(TableId.IsValid());

    const ooovio::Uuid7 KeyGreeting = ooovio::Uuid7::New();
    const ooovio::Uuid7 KeyOnlyEn = ooovio::Uuid7::New();
    const ooovio::Uuid7 KeyMissing = ooovio::Uuid7::New();

    CHECK(Loc->AddEntry(TableId, FString(TEXT("en")), KeyGreeting, FString(TEXT("Hello, {0}! Score: {1}"))));
    CHECK(Loc->AddEntry(TableId, FString(TEXT("fr")), KeyGreeting, FString(TEXT("Bonjour, {0}! Score: {1}"))));
    CHECK(Loc->AddEntry(TableId, FString(TEXT("ja")), KeyGreeting, FString(TEXT("Konnichiwa, {0}! Score: {1}"))));
    CHECK(Loc->AddEntry(TableId, FString(TEXT("en")), KeyOnlyEn,   FString(TEXT("English Only Fallback"))));

    FVioText GreetText{TableId, KeyGreeting, FString(TEXT("Source Greet"))};
    FVioText OnlyEnText{TableId, KeyOnlyEn, FString(TEXT("Source OnlyEn"))};
    FVioText MissingText{TableId, KeyMissing, FString(TEXT("Raw Source Fallback"))};

    // Active "en"
    CHECK(Loc->Resolve(GreetText).Equals(FString(TEXT("Hello, {0}! Score: {1}")), ESearchCase::CaseSensitive));

    // Switch to "fr"
    Loc->SetActiveCulture(FString(TEXT("fr")));
    CHECK(Loc->Resolve(GreetText).Equals(FString(TEXT("Bonjour, {0}! Score: {1}")), ESearchCase::CaseSensitive));
    // Missing in "fr" falls back to "en"
    CHECK(Loc->Resolve(OnlyEnText).Equals(FString(TEXT("English Only Fallback")), ESearchCase::CaseSensitive));
    // Missing everywhere falls back to SourceFallback
    CHECK(Loc->Resolve(MissingText).Equals(FString(TEXT("Raw Source Fallback")), ESearchCase::CaseSensitive));

    // Regional culture "fr-CA" falls back to base "fr"
    Loc->SetActiveCulture(FString(TEXT("fr-CA")));
    CHECK(Loc->Resolve(GreetText).Equals(FString(TEXT("Bonjour, {0}! Score: {1}")), ESearchCase::CaseSensitive));

    // Formatting with positional args, repeated arg, escaped braces, and non-recursive arg content
    const FString Pattern = Loc->Resolve(GreetText);
    const FString Formatted = UVioLocalizationManager::Format(Pattern, {FString(TEXT("Ada")), FString(TEXT("9001"))});
    CHECK(Formatted.Equals(FString(TEXT("Bonjour, Ada! Score: 9001")), ESearchCase::CaseSensitive));

    const FString NonRecursive = UVioLocalizationManager::Format(
        FString(TEXT("{{literal}} {0} + {1} + {0}")),
        {FString(TEXT("{1}")), FString(TEXT("TWO"))});
    CHECK(NonRecursive.Equals(FString(TEXT("{literal} {1} + TWO + {1}")), ESearchCase::CaseSensitive));
}

// ============================================================================
// 6. Compressed Integrity-Verified SaveGame & BLAKE3 Tamper Rejection
// ============================================================================

OOOVIO_TEST(savegame_compressed_roundtrip_and_blake3_tamper_rejection) {
    UTestCustomSaveGame::RegisterReflectedProps();

    const std::string TempDir = ooovio_test::TempFilePath("ooovio_save_test_" + ooovio::Uuid7::New().ToString());
    const std::string SlotA = "slot_hero_01";
    const std::string SlotB = "slot_hero_02";

    auto* Save = NewObject<UTestCustomSaveGame>();
    Save->SaveSlotName = FString(SlotA);
    Save->UserIndex = 3;
    Save->StringData.Add(FName(TEXT("Guild")), FString(TEXT("Starlight")));
    Save->StringData.Add(FName(TEXT("Zone")), FString(TEXT("Citadel")));
    Save->NumberData.Add(FName(TEXT("Gold")), 12345.5);
    Save->NumberData.Add(FName(TEXT("PlayTimeSec")), 9876.25);
    Save->PlayerLevel = 42;
    Save->HealthPct = 0.875f;
    Save->bHardcoreMode = true;
    Save->HeroTitle = FString(TEXT("Grand Architect"));
    Save->CheckpointPos = FVector(120.5, -340.25, 88.0);

    // Compressible 4 KiB custom blob
    Save->CustomBlob.resize(4096u);
    for (size_t i = 0; i < Save->CustomBlob.size(); ++i) {
        Save->CustomBlob[i] = static_cast<uint8_t>((i / 32u) & 0xFFu);
    }

    CHECK(UVioSaveGameSystem::SaveGameToSlot(Save, TempDir, SlotA));
    CHECK(UVioSaveGameSystem::SaveGameToSlot(Save, TempDir, SlotB));
    CHECK(UVioSaveGameSystem::DoesSaveGameExist(TempDir, SlotA));

    const auto Slots = UVioSaveGameSystem::ListSaveSlots(TempDir);
    CHECK_EQ(Slots.size(), 2u);
    CHECK_EQ(Slots[0], SlotA);
    CHECK_EQ(Slots[1], SlotB);

    // Verify file on disk was genuinely compressed (< 4096 bytes!)
    const std::string PathA = UVioSaveGameSystem::GetSlotFilePath(TempDir, SlotA);
    const auto FileSizeA = std::filesystem::file_size(PathA);
    CHECK(FileSizeA > 64u && FileSizeA < 1024u);

    // Round-trip load and verify all fields + reflected properties
    UVioSaveGame* LoadedBase = UVioSaveGameSystem::LoadGameFromSlot(TempDir, SlotA);
    CHECK(LoadedBase != nullptr);
    auto* Loaded = Cast<UTestCustomSaveGame>(LoadedBase);
    CHECK(Loaded != nullptr);
    if (Loaded) {
        CHECK(Loaded->SaveSlotName.Equals(FString(SlotA), ESearchCase::CaseSensitive));
        CHECK_EQ(Loaded->UserIndex, 3);
        CHECK(Loaded->StringData.FindRef(FName(TEXT("Guild"))).Equals(FString(TEXT("Starlight")), ESearchCase::CaseSensitive));
        CHECK(Loaded->StringData.FindRef(FName(TEXT("Zone"))).Equals(FString(TEXT("Citadel")), ESearchCase::CaseSensitive));
        CHECK_NEAR(Loaded->NumberData.FindRef(FName(TEXT("Gold"))), 12345.5, 1e-9);
        CHECK_NEAR(Loaded->NumberData.FindRef(FName(TEXT("PlayTimeSec"))), 9876.25, 1e-9);
        CHECK_EQ(Loaded->CustomBlob.size(), Save->CustomBlob.size());
        CHECK(Loaded->CustomBlob == Save->CustomBlob);
        CHECK_EQ(Loaded->PlayerLevel, 42);
        CHECK_NEAR(Loaded->HealthPct, 0.875f, 1e-6);
        CHECK(Loaded->bHardcoreMode);
        CHECK(Loaded->HeroTitle.Equals(FString(TEXT("Grand Architect")), ESearchCase::CaseSensitive));
        CHECK(Loaded->CheckpointPos.Equals(FVector(120.5, -340.25, 88.0), 1e-6));
    }

    // Tamper with 1 byte in the compressed payload -> BLAKE3 MUST reject!
    {
        std::fstream f(PathA, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(f.good());
        f.seekg(static_cast<std::streamoff>(FileSizeA - 1));
        char b = 0;
        f.read(&b, 1);
        b ^= static_cast<char>(0x01);
        f.seekp(static_cast<std::streamoff>(FileSizeA - 1));
        f.write(&b, 1);
    }
    CHECK(UVioSaveGameSystem::LoadGameFromSlot(TempDir, SlotA) == nullptr);

    // Tamper with 1 byte in the header of SlotB -> BLAKE3 / magic MUST reject!
    {
        const std::string PathB = UVioSaveGameSystem::GetSlotFilePath(TempDir, SlotB);
        std::fstream f(PathB, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(f.good());
        f.seekg(16);
        char b = 0;
        f.read(&b, 1);
        b ^= static_cast<char>(0xFF);
        f.seekp(16);
        f.write(&b, 1);
    }
    CHECK(UVioSaveGameSystem::LoadGameFromSlot(TempDir, SlotB) == nullptr);

    // Delete slots and remove temp directory
    CHECK(UVioSaveGameSystem::DeleteGameInSlot(TempDir, SlotA));
    CHECK(!UVioSaveGameSystem::DoesSaveGameExist(TempDir, SlotA));
    CHECK(UVioSaveGameSystem::DeleteGameInSlot(TempDir, SlotB));
    std::error_code ec;
    std::filesystem::remove_all(TempDir, ec);
}

OOOVIO_TEST(SaveGameAtomicWritePreservesLastKnownGoodAndBoundsLoad) {
    UTestCustomSaveGame::RegisterReflectedProps();
    const std::string TempDir = ooovio_test::TempFilePath("ooovio_savegame_atomic_test");
    std::error_code ec;
    std::filesystem::remove_all(TempDir, ec);

    const std::string Slot = "atomic_slot";
    auto* SaveV1 = NewObject<UTestCustomSaveGame>();
    SaveV1->SaveSlotName = FString(Slot);
    SaveV1->UserIndex = 1;
    SaveV1->PlayerLevel = 10;
    SaveV1->HeroTitle = FString(TEXT("VersionOne"));
    SaveV1->StringData.Add(FName(TEXT("Tag")), FString(TEXT("v1")));
    SaveV1->NumberData.Add(FName(TEXT("Score")), 100.0);
    CHECK(UVioSaveGameSystem::SaveGameToSlot(SaveV1, TempDir, Slot));

    const std::string FinalPath = UVioSaveGameSystem::GetSlotFilePath(TempDir, Slot);
    std::vector<uint8_t> V1Bytes;
    {
        std::ifstream f(FinalPath, std::ios::binary | std::ios::ate);
        CHECK(f.good());
        const auto sz = f.tellg();
        V1Bytes.resize(static_cast<size_t>(sz));
        f.seekg(0, std::ios::beg);
        CHECK(static_cast<bool>(f.read(reinterpret_cast<char*>(V1Bytes.data()), sz)));
    }

    auto* SaveV2 = NewObject<UTestCustomSaveGame>();
    SaveV2->SaveSlotName = FString(Slot);
    SaveV2->UserIndex = 2;
    SaveV2->PlayerLevel = 99;
    SaveV2->HeroTitle = FString(TEXT("VersionTwo"));
    SaveV2->StringData.Add(FName(TEXT("Tag")), FString(TEXT("v2")));
    SaveV2->NumberData.Add(FName(TEXT("Score")), 9999.0);

    // 1. Inject failures at every commit stage and verify SaveV1 survives with zero leftover .tmp.* files
    const EVioSaveFailureStage Stages[] = {
        EVioSaveFailureStage::Write,
        EVioSaveFailureStage::FlushSync,
        EVioSaveFailureStage::Close,
        EVioSaveFailureStage::Validate,
        EVioSaveFailureStage::Replace
    };
    for (EVioSaveFailureStage Stage : Stages) {
        UVioSaveGameSystem::SetFailureInjectionStageForTesting(Stage);
        CHECK(!UVioSaveGameSystem::SaveGameToSlot(SaveV2, TempDir, Slot));
        UVioSaveGameSystem::SetFailureInjectionStageForTesting(EVioSaveFailureStage::None);

        // No temporary files left behind
        for (const auto& entry : std::filesystem::directory_iterator(TempDir, ec)) {
            const std::string fname = entry.path().filename().string();
            CHECK(fname.find(".tmp.") == std::string::npos);
        }

        UVioSaveGame* Loaded = UVioSaveGameSystem::LoadGameFromSlot(TempDir, Slot);
        CHECK(Loaded != nullptr);
        if (Loaded) {
            CHECK_EQ(Loaded->UserIndex, 1);
            CHECK(Loaded->StringData.FindRef(FName(TEXT("Tag"))).Equals(FString(TEXT("v1")), ESearchCase::CaseSensitive));
            auto* Custom = Cast<UTestCustomSaveGame>(Loaded);
            CHECK(Custom != nullptr);
            if (Custom) {
                CHECK_EQ(Custom->PlayerLevel, 10);
                CHECK(Custom->HeroTitle.Equals(FString(TEXT("VersionOne")), ESearchCase::CaseSensitive));
            }
            delete Loaded;
        }
    }

    // 2. Orphan interrupted temp file is ignored by ListSaveSlots and does not affect LoadGameFromSlot
    {
        std::ofstream orphan(FinalPath + ".tmp.interrupted", std::ios::binary | std::ios::trunc);
        orphan << "partial garbage";
    }
    const auto Slots = UVioSaveGameSystem::ListSaveSlots(TempDir);
    CHECK_EQ(Slots.size(), 1u);
    CHECK_EQ(Slots[0], Slot);

    // 3. Successful atomic replacement with backup keeps prior V1 bytes in "<slot>.sav.bak"
    FVioSaveOptions Opts;
    Opts.bSyncToDisk = true;
    Opts.bKeepBackup = true;
    CHECK(UVioSaveGameSystem::SaveGameToSlot(SaveV2, TempDir, Slot, Opts));
    {
        UVioSaveGame* Loaded = UVioSaveGameSystem::LoadGameFromSlot(TempDir, Slot);
        CHECK(Loaded != nullptr);
        if (Loaded) {
            CHECK_EQ(Loaded->UserIndex, 2);
            CHECK(Loaded->StringData.FindRef(FName(TEXT("Tag"))).Equals(FString(TEXT("v2")), ESearchCase::CaseSensitive));
            delete Loaded;
        }
        std::ifstream bak(FinalPath + ".bak", std::ios::binary | std::ios::ate);
        CHECK(bak.good());
        const auto bakSz = bak.tellg();
        std::vector<uint8_t> bakBytes(static_cast<size_t>(bakSz));
        bak.seekg(0, std::ios::beg);
        CHECK(static_cast<bool>(bak.read(reinterpret_cast<char*>(bakBytes.data()), bakSz)));
        CHECK(bakBytes == V1Bytes);
    }

    // 4. Malicious / corrupt headers with overflowing compSize or oversized rawSize are rejected safely
    auto WriteCorrupt = [&](const std::string& slotName, uint64_t rawSize, uint64_t compSize, uint8_t codec) {
        const std::string p = UVioSaveGameSystem::GetSlotFilePath(TempDir, slotName);
        std::vector<uint8_t> hdr(64u, 0u);
        const char magic[8] = {'V','I','O','S','A','V','E','1'};
        std::memcpy(hdr.data(), magic, 8u);
        const uint32_t ver = 1u;
        std::memcpy(hdr.data() + 8u, &ver, 4u);
        hdr[12] = codec;
        std::memcpy(hdr.data() + 16u, &rawSize, 8u);
        std::memcpy(hdr.data() + 24u, &compSize, 8u);
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    };
    WriteCorrupt("bad_overflow", 16ull, UINT64_MAX, 0u);
    CHECK(UVioSaveGameSystem::LoadGameFromSlot(TempDir, "bad_overflow") == nullptr);
    WriteCorrupt("bad_raw_cap", UVioSaveGameSystem::kMaxSaveRawBytes + 1ull, 0ull, 1u);
    CHECK(UVioSaveGameSystem::LoadGameFromSlot(TempDir, "bad_raw_cap") == nullptr);
    {
        const std::string truncPath = UVioSaveGameSystem::GetSlotFilePath(TempDir, "bad_trunc");
        std::ofstream f(truncPath, std::ios::binary | std::ios::trunc);
        f << "VIOSAVE";
    }
    CHECK(UVioSaveGameSystem::LoadGameFromSlot(TempDir, "bad_trunc") == nullptr);

    std::filesystem::remove_all(TempDir, ec);
}

// ============================================================================
// 7. Camera Shakes, Trauma Decay & Camera Fade Ramp
// ============================================================================

OOOVIO_TEST(camera_shake_oscillation_decay_trauma_and_fade) {
    auto* Stack = NewObject<UVioCameraModifierStack>();
    CHECK(Stack != nullptr);

    auto* Shake = NewObject<UCameraShakeBase>();
    Shake->LocOsc[0] = {10.f, 5.f, 0.f};
    Shake->LocOsc[2] = {6.f, 10.f, 0.5f};
    Shake->RotOsc[0] = {3.f, 5.f, 0.f};
    Shake->FovOsc    = {4.f, 5.f, 0.f};
    Shake->PerlinStrength = 0.5f;
    Shake->Duration = 0.5f;
    Shake->BlendInTime = 0.1f;
    Shake->BlendOutTime = 0.2f;
    Shake->Scale = 1.f;

    const ooovio::Uuid7 ShakeId = Stack->StartCameraShake(Shake, 1.f);
    CHECK(ShakeId.IsValid());
    CHECK_EQ(Stack->GetActiveShakeCount(), 1u);

    // At t = 0.05 (halfway through BlendInTime, quarter-period of 5Hz sin = 1.0)
    Stack->Tick(0.05f);
    const FVioCameraModifierResult MidIn = Stack->Evaluate();
    CHECK(std::fabs(MidIn.LocationOffset.X) > 3.0);
    CHECK(std::fabs(MidIn.RotationOffset.Pitch) > 1.0);
    CHECK(std::fabs(MidIn.FovOffset) > 1.0f);

    // At t = 0.25 (full envelope = 1.0, quarter-period of 5Hz sin = 1.0)
    Stack->Tick(0.20f);
    const FVioCameraModifierResult Peak = Stack->Evaluate();
    CHECK(std::fabs(Peak.LocationOffset.X) > std::fabs(MidIn.LocationOffset.X));
    CHECK(std::fabs(Peak.FovOffset) > 3.5f);

    // At t = 0.45 (75% through BlendOutTime -> envelope = 0.25)
    Stack->Tick(0.20f);
    const FVioCameraModifierResult Tail = Stack->Evaluate();
    CHECK(std::fabs(Tail.LocationOffset.X) < std::fabs(Peak.LocationOffset.X));

    // Past Duration (t = 0.55) -> expired cleanly
    Stack->Tick(0.10f);
    CHECK_EQ(Stack->GetActiveShakeCount(), 0u);
    const FVioCameraModifierResult AfterEnd = Stack->Evaluate();
    CHECK_NEAR(AfterEnd.LocationOffset.Size(), 0.0, 1e-6);
    CHECK_NEAR(AfterEnd.FovOffset, 0.f, 1e-6);

    // Manual StopCameraShake by UUIDv7
    const ooovio::Uuid7 ShakeId2 = Stack->StartCameraShake(Shake, 1.f);
    CHECK_EQ(Stack->GetActiveShakeCount(), 1u);
    CHECK(Stack->StopCameraShake(ShakeId2, true));
    CHECK_EQ(Stack->GetActiveShakeCount(), 0u);

    // Trauma accumulation & decay
    Stack->TraumaDecayPerSec = 2.f;
    Stack->AddTrauma(0.8f);
    CHECK_NEAR(Stack->GetTrauma(), 0.8f, 1e-5);
    Stack->Tick(0.1f);
    CHECK_NEAR(Stack->GetTrauma(), 0.6f, 1e-5);
    const FVioCameraModifierResult TraumaEval = Stack->Evaluate();
    CHECK(TraumaEval.LocationOffset.Size() > 0.0 ||
          std::fabs(TraumaEval.RotationOffset.Pitch) + std::fabs(TraumaEval.RotationOffset.Yaw) + std::fabs(TraumaEval.RotationOffset.Roll) > 0.0);
    Stack->Tick(0.5f);
    CHECK_NEAR(Stack->GetTrauma(), 0.f, 1e-5);

    // Camera fade ramp with hold
    Stack->StartCameraFade(0.f, 1.f, 0.4f, FLinearColor(0.1f, 0.2f, 0.3f, 1.f), true);
    Stack->Tick(0.2f);
    const FVioCameraModifierResult FadeMid = Stack->Evaluate();
    CHECK_NEAR(FadeMid.FadeAlpha, 0.5f, 1e-4);
    CHECK_NEAR(FadeMid.FadeColor.R, 0.1f, 1e-5);

    Stack->Tick(0.3f);
    const FVioCameraModifierResult FadeHeld = Stack->Evaluate();
    CHECK_NEAR(FadeHeld.FadeAlpha, 1.f, 1e-4);

    // Camera fade without hold resets to 0 when finished
    Stack->StartCameraFade(0.f, 1.f, 0.2f, FLinearColor::Black, false);
    Stack->Tick(0.1f);
    CHECK_NEAR(Stack->Evaluate().FadeAlpha, 0.5f, 1e-4);
    Stack->Tick(0.15f);
    CHECK_NEAR(Stack->Evaluate().FadeAlpha, 0.f, 1e-4);
}
