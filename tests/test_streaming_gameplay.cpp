#include "test_framework.h"
#include "ooovio/vio_streaming.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/SpringArmComponent.h"
#include "ue/ProceduralMeshComponent.h"

#include <algorithm>
#include <atomic>
#include <unordered_map>
#include <vector>

OOOVIO_TEST(viostream_spatial_grid_hysteresis_and_parallel_load) {
    auto* Streamer = NewObject<UVioWorldStreamer>();
    CHECK(Streamer != nullptr);
    CHECK(Streamer->ObjectId.IsValid());
    CHECK_NEAR(Streamer->CellSizeCm, 10000.0, 1e-6);
    CHECK_NEAR(Streamer->LoadRadiusCm, 25000.0, 1e-6);
    CHECK_NEAR(Streamer->UnloadRadiusCm, 32000.0, 1e-6);

    std::atomic<int32> load_invocations{0};
    std::atomic<int32> unload_invocations{0};

    // Register a 5x5 spatial grid centered at origin: gx in [-2, 2], gy in [-2, 2]
    std::vector<ooovio::Uuid7> cell_ids;
    ooovio::Uuid7 id_center;
    ooovio::Uuid7 id_neg2_0;
    ooovio::Uuid7 id_pos2_pos2;

    for (int32_t gx = -2; gx <= 2; ++gx) {
        for (int32_t gy = -2; gy <= 2; ++gy) {
            ooovio::Uuid7 cid = Streamer->RegisterCell(
                gx,
                gy,
                [&](FVioStreamCell& cell) {
                    load_invocations.fetch_add(1, std::memory_order_relaxed);
                    cell.actor_ids.push_back(ooovio::Uuid7::New());
                },
                [&](FVioStreamCell& cell) {
                    unload_invocations.fetch_add(1, std::memory_order_relaxed);
                    cell.actor_ids.clear();
                });
            CHECK(cid.IsValid());
            cell_ids.push_back(cid);
            if (gx == 0 && gy == 0) id_center = cid;
            if (gx == -2 && gy == 0) id_neg2_0 = cid;
            if (gx == 2 && gy == 2) id_pos2_pos2 = cid;
        }
    }
    CHECK_EQ(cell_ids.size(), 25u);
    CHECK_EQ(Streamer->LoadedCellCount(), 0u);

    // Step 1: Viewer at origin (0, 0, 0).
    // All cells except the 4 corners (+-2, +-2) at dist ~28284 cm are within 25000 cm => 21 cells loaded via VioJobs.
    FVioStreamingResult res1 = Streamer->UpdateStreaming(FVector(0.0, 0.0, 0.0));
    CHECK_EQ(res1.newly_loaded.size(), 21u);
    CHECK_EQ(res1.newly_unloaded.size(), 0u);
    CHECK_EQ(res1.total_loaded, 21u);
    CHECK_EQ(Streamer->LoadedCellCount(), 21u);
    CHECK_EQ(load_invocations.load(), 21);
    CHECK_EQ(unload_invocations.load(), 0);

    const FVioStreamCell* center_cell = Streamer->FindCellById(id_center);
    const FVioStreamCell* neg2_0_cell = Streamer->FindCellById(id_neg2_0);
    const FVioStreamCell* corner_cell = Streamer->FindCellById(id_pos2_pos2);
    CHECK(center_cell != nullptr && center_cell->state == EVioCellState::Loaded);
    CHECK_EQ(center_cell->actor_ids.size(), 1u);
    CHECK(neg2_0_cell != nullptr && neg2_0_cell->state == EVioCellState::Loaded);
    CHECK(corner_cell != nullptr && corner_cell->state == EVioCellState::Unloaded);

    // Step 2: Move viewer to (7000, 0, 0).
    // Cell (-2, 0) center (-20000, 0) is now 27000 cm away: outside LoadRadiusCm (25000)
    // but inside UnloadRadiusCm (32000) hysteresis band => MUST stay Loaded!
    // Corners (2, 2) and (2, -2) are now ~23854 cm away => newly loaded!
    FVioStreamingResult res2 = Streamer->UpdateStreaming(FVector(7000.0, 0.0, 0.0));
    CHECK_EQ(res2.newly_loaded.size(), 2u);
    CHECK_EQ(res2.newly_unloaded.size(), 0u);
    CHECK_EQ(res2.total_loaded, 23u);
    CHECK_EQ(Streamer->LoadedCellCount(), 23u);
    CHECK(Streamer->FindCellById(id_neg2_0)->state == EVioCellState::Loaded);
    CHECK(Streamer->FindCellById(id_pos2_pos2)->state == EVioCellState::Loaded);
    CHECK_EQ(unload_invocations.load(), 0);

    // Step 3: Move viewer far right to (25000, 0, 0).
    // Cell (-2, 0) is now 45000 cm away (> 32000 UnloadRadiusCm) => MUST unload cleanly!
    FVioStreamingResult res3 = Streamer->UpdateStreaming(FVector(25000.0, 0.0, 0.0));
    CHECK(res3.newly_unloaded.size() > 0u);
    CHECK(std::find(res3.newly_unloaded.begin(), res3.newly_unloaded.end(), id_neg2_0) != res3.newly_unloaded.end());
    CHECK(Streamer->FindCellById(id_neg2_0)->state == EVioCellState::Unloaded);
    CHECK_EQ(Streamer->FindCellById(id_neg2_0)->actor_ids.size(), 0u);
    CHECK(Streamer->FindCellById(id_center)->state == EVioCellState::Loaded);
    CHECK_EQ(res3.total_loaded, Streamer->LoadedCellCount());
    CHECK_EQ(static_cast<size_t>(unload_invocations.load()), res3.newly_unloaded.size());

    // Verify JSON dump contains expected metadata and cell IDs
    const std::string json = Streamer->DumpStreamingJson();
    CHECK(json.find(Streamer->ObjectId.ToString()) != std::string::npos);
    CHECK(json.find(id_center.ToString()) != std::string::npos);
    CHECK(json.find("\"total_cells\":25") != std::string::npos);
}

OOOVIO_TEST(spring_arm_collision_pullback_and_spotlight) {
    UWorld* W = NewObject<UWorld>();
    CHECK(W != nullptr);

    // Create a solid blocking wall at X = -100 cm spanning Y in [-500, 500], Z in [-200, 500]
    AActor* WallActor = W->SpawnActor<AActor>();
    auto* WallRoot = NewObject<USceneComponent>(WallActor);
    WallActor->SetRootComponent(WallRoot);
    WallRoot->RegisterComponent();

    auto* WallMesh = NewObject<UProceduralMeshComponent>(WallActor);
    WallMesh->SetupAttachment(WallRoot);
    WallMesh->RegisterComponent();
    TArray<FVector> verts = {
        FVector(-100.0, -500.0, -200.0),
        FVector(-100.0,  500.0, -200.0),
        FVector(-100.0,  500.0,  500.0),
        FVector(-100.0, -500.0,  500.0)
    };
    TArray<int32> tris = {0, 1, 2, 0, 2, 3};
    TArray<FVector> norms = {
        FVector::ForwardVector,
        FVector::ForwardVector,
        FVector::ForwardVector,
        FVector::ForwardVector
    };
    WallMesh->CreateMeshSection(0, verts, tris, norms, {}, {}, {}, true);

    // Create camera rig actor at (0, 0, 100) facing +X, so spring arm extends toward -X through the wall
    AActor* RigActor = W->SpawnActor<AActor>();
    auto* RigRoot = NewObject<USceneComponent>(RigActor);
    RigActor->SetRootComponent(RigRoot);
    RigRoot->RegisterComponent();
    RigActor->SetActorLocation(FVector(0.0, 0.0, 100.0));

    auto* SpringArm = NewObject<USpringArmComponent>(RigActor);
    SpringArm->SetupAttachment(RigRoot);
    SpringArm->RegisterComponent();
    CHECK_NEAR(SpringArm->TargetArmLength, 300.f, 1e-4);
    CHECK_NEAR(SpringArm->ProbeSize, 12.f, 1e-4);
    CHECK(SpringArm->bDoCollisionTest);

    auto* Camera = NewObject<UCameraComponent>(RigActor);
    Camera->SetupAttachment(SpringArm);
    Camera->RegisterComponent();

    // Without collision test, camera extends full 300 cm behind rig to X = -300
    SpringArm->bDoCollisionTest = false;
    SpringArm->UpdateDesiredArmLocation(W, 1.f / 60.f);
    CHECK_NEAR(Camera->GetComponentLocation().X, -300.0, 1e-3);
    CHECK_NEAR(SpringArm->GetSocketTransform().GetLocation().X, -300.0, 1e-3);

    // With collision test enabled, camera pulls cleanly in front of the wall at X = -100 (arm length < 120 cm)
    SpringArm->bDoCollisionTest = true;
    SpringArm->UpdateDesiredArmLocation(W, 1.f / 60.f);
    const FVector CamWorldLoc = Camera->GetComponentLocation();
    const FVector SocketWorldLoc = SpringArm->GetSocketTransform().GetLocation();
    const double ArmLengthAfterPullback = FVector::Distance(SpringArm->GetComponentLocation(), CamWorldLoc);
    CHECK(ArmLengthAfterPullback < 120.0);
    CHECK(ArmLengthAfterPullback > 50.0);
    CHECK(CamWorldLoc.X > -100.0);
    CHECK_NEAR(SocketWorldLoc.X, CamWorldLoc.X, 1e-3);
    CHECK_NEAR(SocketWorldLoc.Y, CamWorldLoc.Y, 1e-3);
    CHECK_NEAR(SocketWorldLoc.Z, CamWorldLoc.Z, 1e-3);

    // Verify exponential camera lag smoothly tracks rig movement
    SpringArm->bDoCollisionTest = false;
    SpringArm->bEnableCameraLag = true;
    SpringArm->CameraLagSpeed = 10.f;
    SpringArm->UpdateDesiredArmLocation(W, 1.f / 60.f);
    RigActor->SetActorLocation(FVector(100.0, 0.0, 100.0));
    SpringArm->UpdateDesiredArmLocation(W, 0.05f);
    const double LaggedCamX = Camera->GetComponentLocation().X;
    CHECK(LaggedCamX > -300.0 && LaggedCamX < -200.0);

    // Verify USpotLightComponent hierarchy and cone angle setters
    auto* SpotLight = NewObject<USpotLightComponent>(RigActor);
    SpotLight->SetupAttachment(RigRoot);
    SpotLight->RegisterComponent();
    CHECK(SpotLight->IsA<USpotLightComponent>());
    CHECK(SpotLight->IsA<UPointLightComponent>());
    CHECK_NEAR(SpotLight->InnerConeAngle, 22.f, 1e-4);
    CHECK_NEAR(SpotLight->OuterConeAngle, 44.f, 1e-4);

    SpotLight->SetInnerConeAngle(18.f);
    SpotLight->SetOuterConeAngle(55.f);
    CHECK_NEAR(SpotLight->InnerConeAngle, 18.f, 1e-4);
    CHECK_NEAR(SpotLight->OuterConeAngle, 55.f, 1e-4);

    // Inner > Outer expands Outer; Outer < Inner shrinks Inner; negative clamps to 0
    SpotLight->SetInnerConeAngle(65.f);
    CHECK_NEAR(SpotLight->InnerConeAngle, 65.f, 1e-4);
    CHECK_NEAR(SpotLight->OuterConeAngle, 65.f, 1e-4);

    SpotLight->SetOuterConeAngle(30.f);
    CHECK_NEAR(SpotLight->InnerConeAngle, 30.f, 1e-4);
    CHECK_NEAR(SpotLight->OuterConeAngle, 30.f, 1e-4);

    SpotLight->SetInnerConeAngle(-10.f);
    CHECK_NEAR(SpotLight->InnerConeAngle, 0.f, 1e-4);
}
