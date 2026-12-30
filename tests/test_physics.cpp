#include "test_framework.h"
#include "ooovio/bvh.h"
#include "ue/Engine/World.h"
#include "ue/ProceduralMeshComponent.h"
#include "ue/Components/PoseableMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Materials/MaterialInstanceDynamic.h"
#include "ue/Engine/SkeletalMesh.h"

#include <memory>
#include <vector>

static std::shared_ptr<ooovio::BVHMesh> MakeGroundQuad(float size, float z) {
    auto mesh = std::make_shared<ooovio::BVHMesh>();
    std::vector<ooovio::BVHTriangle> tris(2);
    tris[0] = {{-size, -size, z}, { size, -size, z}, { size,  size, z}, 0};
    tris[1] = {{-size, -size, z}, { size,  size, z}, {-size,  size, z}, 0};
    mesh->Build(std::move(tris));
    return mesh;
}

OOOVIO_TEST(bvh_raycast_and_overlap) {
    ooovio::CollisionWorld cw;
    auto ground = MakeGroundQuad(500.f, 0.f);
    auto wall = MakeGroundQuad(100.f, 0.f);

    int comp_ground = 1, comp_wall = 2;
    auto id_ground = cw.AddOrUpdateBody(ooovio::Uuid7::Nil(), ground, FTransform::Identity, true, 0x1u | 0x2u, &comp_ground, nullptr);
    // Rotate wall 90 deg pitch so it stands vertically at X=200
    FTransform wall_xf(FRotator(90.0, 0.0, 0.0), FVector(200.0, 0.0, 100.0), FVector::OneVector);
    auto id_wall = cw.AddOrUpdateBody(ooovio::Uuid7::Nil(), wall, wall_xf, true, 0x1u, &comp_wall, nullptr);
    CHECK(id_ground.IsValid());
    CHECK(id_wall.IsValid());

    std::unordered_set<const void*> empty_set;
    ooovio::BVHRayHit hit;

    // Downward ray hits ground at Z=0
    CHECK(cw.LineTraceSingle(FVector(10.0, 20.0, 50.0), FVector(10.0, 20.0, -50.0), 0x1u, empty_set, empty_set, hit));
    CHECK(hit.hit);
    CHECK_NEAR(hit.distance, 50.0, 1e-4);
    CHECK_NEAR(hit.impact_point.Z, 0.0, 1e-4);
    CHECK_NEAR(hit.impact_normal.Z, 1.0, 1e-4);
    CHECK(hit.body_id == id_ground);

    // Horizontal ray hits rotated wall on channel 0x1, misses on channel 0x2
    CHECK(cw.LineTraceSingle(FVector(0.0, 0.0, 100.0), FVector(300.0, 0.0, 100.0), 0x1u, empty_set, empty_set, hit));
    CHECK_NEAR(hit.impact_point.X, 200.0, 1e-3);
    CHECK(hit.body_id == id_wall);
    CHECK(!cw.LineTraceTest(FVector(0.0, 0.0, 100.0), FVector(300.0, 0.0, 100.0), 0x2u, empty_set, empty_set));

    // Ignored component skips wall
    std::unordered_set<const void*> ignore_wall = {&comp_wall};
    CHECK(!cw.LineTraceTest(FVector(0.0, 0.0, 100.0), FVector(300.0, 0.0, 100.0), 0x1u, ignore_wall, empty_set));

    // Capsule overlap standing near ground vs hovering above ground
    ooovio::CollisionShapeDesc cap{ooovio::CollisionShapeKind::Capsule, FVector(22.4, 0.0, 83.9)};
    std::vector<ooovio::BVHOverlap> overlaps;
    CHECK(cw.OverlapMulti(FVector(0.0, 0.0, 80.0), FQuat::Identity, cap, 0x1u, empty_set, empty_set, overlaps));
    CHECK_EQ(overlaps.size(), 1u);
    CHECK(overlaps[0].body_id == id_ground);
    CHECK(!cw.OverlapBlockingTest(FVector(0.0, 0.0, 100.0), FQuat::Identity, cap, 0x1u, empty_set, empty_set));

    // Sphere overlap against vertical wall
    ooovio::CollisionShapeDesc sph{ooovio::CollisionShapeKind::Sphere, FVector(15.0, 0.0, 0.0)};
    CHECK(cw.OverlapBlockingTest(FVector(190.0, 0.0, 100.0), FQuat::Identity, sph, 0x1u, empty_set, empty_set));
    CHECK(!cw.OverlapBlockingTest(FVector(170.0, 0.0, 100.0), FQuat::Identity, sph, 0x1u, empty_set, empty_set));

    // Regression: vertical downward ray right on shared triangle seam at large coordinates (~25,000 cm)
    auto far_floor = std::make_shared<ooovio::BVHMesh>();
    {
        float cx = -10561.598f, cy = 24482.336f, cz = 513.649f;
        std::vector<ooovio::BVHTriangle> ftris(2);
        ftris[0] = {{cx - 200.f, cy - 200.f, cz}, {cx + 200.f, cy - 200.f, cz}, {cx, cy, cz}, 0};
        ftris[1] = {{cx, cy, cz}, {cx + 200.f, cy - 200.f, cz}, {cx + 200.f, cy + 200.f, cz}, 0};
        far_floor->Build(std::move(ftris));
    }
    int comp_far = 3;
    cw.AddOrUpdateBody(ooovio::Uuid7::Nil(), far_floor, FTransform::Identity, true, 0x1u, &comp_far, nullptr);
    CHECK(cw.LineTraceSingle(FVector(-10561.598, 24482.336, 529.649),
                             FVector(-10561.598, 24482.336, 503.649), 0x1u, empty_set, empty_set, hit));
    CHECK_NEAR(hit.impact_point.Z, 513.649, 0.02);

    // Regression: non-uniformly scaled body must not inflate capsule overlap radius along unscaled axes
    int comp_thin = 4;
    FTransform thin_xf(FRotator(0.0, 0.0, 0.0), FVector(0.0, 2000.0, 100.0), FVector(0.1, 1.0, 1.0));
    cw.AddOrUpdateBody(ooovio::Uuid7::Nil(), wall, thin_xf, true, 0x1u, &comp_thin, nullptr);
    // Wall spans Y in [1900, 2100]; capsule at Y=2200 (100 cm away > 22.4 cm radius) MUST NOT overlap!
    CHECK(!cw.OverlapBlockingTest(FVector(0.0, 2200.0, 100.0), FQuat::Identity, cap, 0x1u, empty_set, empty_set));
}

OOOVIO_TEST(uworld_procmesh_and_poseable_bones) {
    UWorld* W = NewObject<UWorld>();
    AActor* Scene = W->SpawnActor<AActor>();
    USceneComponent* Origin = NewObject<USceneComponent>(Scene);
    Scene->SetRootComponent(Origin);
    Origin->RegisterComponent();

    UProceduralMeshComponent* Floor = NewObject<UProceduralMeshComponent>(Scene);
    Floor->SetupAttachment(Origin);
    Floor->RegisterComponent();

    TArray<FVector> verts = {
        FVector(-1000.0, -1000.0, 0.0),
        FVector( 1000.0, -1000.0, 0.0),
        FVector( 1000.0,  1000.0, 0.0),
        FVector(-1000.0,  1000.0, 0.0)
    };
    TArray<int32> tris = {0, 1, 2, 0, 2, 3};
    TArray<FVector> norms = {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector};
    TArray<FVector2D> uvs = {FVector2D(0,0), FVector2D(1,0), FVector2D(1,1), FVector2D(0,1)};
    TArray<FColor> cols = {FColor::White, FColor::White, FColor::White, FColor::White};
    Floor->CreateMeshSection(0, verts, tris, norms, uvs, cols, {}, true);

    FHitResult hit;
    CHECK(W->LineTraceSingleByChannel(hit, FVector(0.0, 0.0, 100.0), FVector(0.0, 0.0, -50.0), ECC_Visibility));
    CHECK(hit.bBlockingHit);
    CHECK_NEAR(hit.Distance, 100.0, 1e-3);
    CHECK(hit.GetComponent() == Floor);

    // PoseableMeshComponent GetRelativeTransform + RefreshBoneTransforms round-trip
    USkeletalMesh* sk = NewObject<USkeletalMesh>();
    sk->RefSkeleton.RefBoneInfo.Add({FName(TEXT("root")), INDEX_NONE});
    sk->RefSkeleton.RefBonePose.Add(FTransform::Identity);
    sk->RefSkeleton.RefBoneInfo.Add({FName(TEXT("pelvis")), 0});
    sk->RefSkeleton.RefBonePose.Add(FTransform(FVector(0.0, 0.0, 50.0)));
    sk->RefSkeleton.RefBoneInfo.Add({FName(TEXT("head")), 1});
    sk->RefSkeleton.RefBonePose.Add(FTransform(FVector(20.0, 0.0, 30.0)));

    UPoseableMeshComponent* pm = NewObject<UPoseableMeshComponent>(Scene);
    pm->SetupAttachment(Origin);
    pm->SetSkeletalMesh(sk);
    pm->RegisterComponent();

    FTransform target_pelvis(FRotator(0.0, 45.0, 0.0), FVector(10.0, 20.0, 55.0));
    FTransform target_head(FRotator(10.0, 60.0, 0.0), FVector(35.0, 25.0, 90.0));
    pm->BoneSpaceTransforms[1] = target_pelvis.GetRelativeTransform(pm->BoneSpaceTransforms[0]);
    pm->BoneSpaceTransforms[2] = target_head.GetRelativeTransform(target_pelvis);
    pm->RefreshBoneTransforms();

    const auto& cs = pm->GetComponentSpaceTransforms();
    CHECK_NEAR((cs[1].GetLocation() - target_pelvis.GetLocation()).Size(), 0.0, 1e-6);
    CHECK_NEAR((cs[2].GetLocation() - target_head.GetLocation()).Size(), 0.0, 1e-6);

    // UStaticMeshComponent world Bounds + CreateDynamicMaterialInstance + K2_GetVectorParameterValue
    auto* sm = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere"));
    CHECK(sm != nullptr);
    auto* smc = NewObject<UStaticMeshComponent>(Scene);
    smc->SetupAttachment(Origin);
    smc->SetStaticMesh(sm);
    smc->SetWorldLocation(FVector(100.0, 200.0, 300.0));
    smc->RegisterComponent();
    CHECK_NEAR((smc->Bounds.Origin - FVector(100.0, 200.0, 300.0)).Size(), 0.0, 1e-3);
    CHECK(smc->Bounds.SphereRadius > 10.0);

    auto* mid = smc->CreateDynamicMaterialInstance(0);
    CHECK(mid != nullptr);
    mid->SetVectorParameterValue(TEXT("Courses"), FLinearColor(0.25f, 0.5f, 0.75f, 1.f));
    FLinearColor readBack = mid->K2_GetVectorParameterValue(TEXT("Courses"));
    CHECK_NEAR(readBack.R, 0.25f, 1e-6);
    CHECK_NEAR(readBack.G, 0.5f, 1e-6);
    CHECK_NEAR(readBack.B, 0.75f, 1e-6);

    std::string scene_json = W->DumpSceneJson();
    CHECK(scene_json.find("\"actor_count\":1") != std::string::npos);
}

OOOVIO_TEST(bvh_lazy_skip_nocollision_and_parallel_build) {
    ooovio::CollisionWorld cw;
    int build_calls = 0;
    FBox local(FVector(-100.0, -100.0, -5.0), FVector(100.0, 100.0, 5.0));
    int comp_tag = 77;
    auto body_id = cw.AddOrUpdateLazyBody(
        ooovio::Uuid7::Nil(), local,
        [&]() -> std::shared_ptr<ooovio::BVHMesh> {
            build_calls++;
            return MakeGroundQuad(100.f, 0.f);
        },
        FTransform(FVector(500.0, 0.0, 0.0)),
        false /* disabled initially like NoCollision foliage */, 0x1u, &comp_tag, nullptr);

    std::unordered_set<const void*> empty_set;
    ooovio::BVHRayHit hit;
    // Disabled body MUST NOT invoke lazy builder
    CHECK(!cw.LineTraceSingle(FVector(500.0, 0.0, 50.0), FVector(500.0, 0.0, -50.0), 0x1u, empty_set, empty_set, hit));
    CHECK_EQ(build_calls, 0);

    // Enable body, but fire ray outside its world AABB -> STILL must NOT invoke lazy builder!
    cw.UpdateBodyState(body_id, true, 0x1u);
    CHECK(!cw.LineTraceSingle(FVector(0.0, 0.0, 50.0), FVector(0.0, 0.0, -50.0), 0x1u, empty_set, empty_set, hit));
    CHECK_EQ(build_calls, 0);

    // Fire ray inside world AABB -> builds lazily ONCE and hits accurately!
    CHECK(cw.LineTraceSingle(FVector(500.0, 0.0, 50.0), FVector(500.0, 0.0, -50.0), 0x1u, empty_set, empty_set, hit));
    CHECK_EQ(build_calls, 1);
    CHECK_NEAR(hit.impact_point.Z, 0.0, 1e-4);

    // Second query reuses cached BVH (no second build!)
    CHECK(cw.LineTraceSingle(FVector(510.0, 10.0, 50.0), FVector(510.0, 10.0, -50.0), 0x1u, empty_set, empty_set, hit));
    CHECK_EQ(build_calls, 1);

    // Parallel BVHMesh::Build on 20,000 triangles (>= 16,384 parallel threshold)
    std::vector<ooovio::BVHTriangle> big_tris;
    big_tris.reserve(20000);
    for (int gx = 0; gx < 100; ++gx) {
        for (int gy = 0; gy < 100; ++gy) {
            float x0 = static_cast<float>(gx * 10);
            float y0 = static_cast<float>(gy * 10);
            float z = 12.5f;
            big_tris.push_back({{x0, y0, z}, {x0 + 10.f, y0, z}, {x0 + 10.f, y0 + 10.f, z}, 0u});
            big_tris.push_back({{x0, y0, z}, {x0 + 10.f, y0 + 10.f, z}, {x0, y0 + 10.f, z}, 0u});
        }
    }
    auto big_bvh = std::make_shared<ooovio::BVHMesh>();
    big_bvh->Build(std::move(big_tris));
    CHECK(!big_bvh->IsEmpty());
    double t = 0.0;
    FVector n;
    uint32_t sec = 0, tri = 0;
    CHECK(big_bvh->RaycastLocal(FVector(505.0, 505.0, 100.0), FVector(0.0, 0.0, -1.0), 200.0, t, n, sec, tri));
    CHECK_NEAR(t, 87.5, 1e-3);
    CHECK_NEAR(n.Z, 1.0, 1e-4);
}
