#include "test_framework.h"
#include "ooovio/vio_sim_ext.h"
#include "ue/Components/SplineComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace {

static UStaticMesh* MakeBeamStaticMesh(UObject* Outer, bool bMultiSection = false) {
    UStaticMesh* mesh = NewObject<UStaticMesh>(Outer);
    auto& lod = mesh->RenderData->LODResources[mesh->RenderData->LODResources.AddZeroed()];

    // 4-ring box beam spanning X in [0, 100], Y in [-10, 10], Z in [-5, 5]
    constexpr int32 kRings = 5;
    constexpr double kRingYs[4] = {-10.0, 10.0, 10.0, -10.0};
    constexpr double kRingZs[4] = {-5.0, -5.0, 5.0, 5.0};
    constexpr double kNormYs[4] = {-0.70710678, 0.70710678, 0.70710678, -0.70710678};
    constexpr double kNormZs[4] = {-0.70710678, -0.70710678, 0.70710678, 0.70710678};

    FBox bounds;
    for (int32 r = 0; r < kRings; ++r) {
        const float x = static_cast<float>(r) * 25.0f;
        const float u = static_cast<float>(r) / static_cast<float>(kRings - 1);
        for (int32 c = 0; c < 4; ++c) {
            const float y = static_cast<float>(kRingYs[c]);
            const float z = static_cast<float>(kRingZs[c]);
            lod.Positions.Add(FVector3f(x, y, z));
            lod.Normals.Add(FVector3f(0.0f, static_cast<float>(kNormYs[c]), static_cast<float>(kNormZs[c])));
            lod.Tangents.Add(FVector3f(1.0f, 0.0f, 0.0f));
            lod.UVs.Add(FVector2f(u, static_cast<float>(c) * 0.25f));
            lod.VertexBuffers.ColorVertexBuffer.Colors.Add(FColor::White);
            bounds += FVector(x, y, z);
        }
    }
    mesh->RenderData->Bounds = bounds;

    for (int32 r = 0; r < kRings - 1; ++r) {
        const uint32 base0 = static_cast<uint32>(r * 4);
        const uint32 base1 = static_cast<uint32>((r + 1) * 4);
        for (uint32 c = 0; c < 4; ++c) {
            const uint32 cn = (c + 1) % 4;
            lod.Indices.Add(base0 + c);
            lod.Indices.Add(base1 + c);
            lod.Indices.Add(base1 + cn);

            lod.Indices.Add(base0 + c);
            lod.Indices.Add(base1 + cn);
            lod.Indices.Add(base0 + cn);
        }
    }

    if (bMultiSection) {
        const uint32 half = static_cast<uint32>(lod.Indices.Num() / 2);
        FMeshSectionRange s0;
        s0.MaterialIndex = 0;
        s0.FirstIndex = 0;
        s0.IndexCount = half;
        FMeshSectionRange s1;
        s1.MaterialIndex = 1;
        s1.FirstIndex = half;
        s1.IndexCount = static_cast<uint32>(lod.Indices.Num()) - half;
        lod.Sections.Add(s0);
        lod.Sections.Add(s1);
    } else {
        FMeshSectionRange s0;
        s0.MaterialIndex = 0;
        s0.FirstIndex = 0;
        s0.IndexCount = static_cast<uint32>(lod.Indices.Num());
        lod.Sections.Add(s0);
    }

    return mesh;
}

static std::shared_ptr<ooovio::BVHMesh> MakeStaticFloorBvh(float HalfSize, float Z) {
    auto mesh = std::make_shared<ooovio::BVHMesh>();
    std::vector<ooovio::BVHTriangle> tris(2);
    tris[0] = {{-HalfSize, -HalfSize, Z}, { HalfSize, -HalfSize, Z}, { HalfSize,  HalfSize, Z}, 0};
    tris[1] = {{-HalfSize, -HalfSize, Z}, { HalfSize,  HalfSize, Z}, {-HalfSize,  HalfSize, Z}, 0};
    mesh->Build(std::move(tris));
    return mesh;
}

} // namespace

OOOVIO_TEST(physical_material_properties_and_combiners) {
    UPhysicalMaterial* ice = NewObject<UPhysicalMaterial>();
    UPhysicalMaterial* rubber = NewObject<UPhysicalMaterial>();

    CHECK(ice->MaterialId.IsValid());
    CHECK(rubber->MaterialId.IsValid());
    CHECK(ice->MaterialId != rubber->MaterialId);
    CHECK(ice->IsA<UPhysicalMaterial>());

    // Defaults
    CHECK_NEAR(ice->Friction, 0.7f, 1e-5);
    CHECK_NEAR(ice->StaticFriction, 0.8f, 1e-5);
    CHECK_NEAR(ice->Restitution, 0.3f, 1e-5);
    CHECK_NEAR(ice->DensityKgM3, 1000.0f, 1e-4);
    CHECK(ice->SurfaceType == EVioSurfaceType::Default);

    ice->Friction = 0.04f;
    ice->StaticFriction = 0.08f;
    ice->Restitution = 0.1f;
    ice->DensityKgM3 = 917.0f;
    ice->SurfaceType = EVioSurfaceType::Ice;

    rubber->Friction = 1.0f;
    rubber->Restitution = 0.85f;
    rubber->SurfaceType = EVioSurfaceType::Concrete;

    // Geometric mean friction: sqrt(0.04 * 1.0) = 0.2
    CHECK_NEAR(UPhysicalMaterial::CombineFriction(ice, rubber), 0.2f, 1e-5);
    CHECK_NEAR(UPhysicalMaterial::CombineFriction(nullptr, nullptr), 0.7f, 1e-5);
    CHECK_NEAR(UPhysicalMaterial::CombineFriction(ice, nullptr), 0.04f, 1e-5);

    // Max restitution: max(0.1, 0.85) = 0.85
    CHECK_NEAR(UPhysicalMaterial::CombineRestitution(ice, rubber), 0.85f, 1e-5);
    CHECK_NEAR(UPhysicalMaterial::CombineRestitution(nullptr, nullptr), 0.3f, 1e-5);
    CHECK_NEAR(UPhysicalMaterial::CombineRestitution(nullptr, rubber), 0.85f, 1e-5);

    delete ice;
    delete rubber;
}

OOOVIO_TEST(vio_cloth_component_simulation_and_mesh_sync) {
    UWorld* world = NewObject<UWorld>();
    AActor* actor = world->SpawnActor<AActor>();
    UVioClothComponent* cloth = NewObject<UVioClothComponent>(actor);
    actor->SetRootComponent(cloth);
    cloth->SetWorldLocation(FVector(0.0, 0.0, 150.0));

    CHECK(cloth->ClothComponentId.IsValid());
    cloth->InitClothGrid(6, 5, 20.0, true);

    CHECK_EQ(cloth->GetNumSections(), 1);
    const FProcMeshSection* sec = cloth->GetProcMeshSection(0);
    CHECK(sec != nullptr);
    CHECK_EQ(sec->ProcVertexBuffer.Num(), 30);
    CHECK_EQ(sec->ProcIndexBuffer.Num(), (6 - 1) * (5 - 1) * 6);

    // Verify UV bounds & initial unit normals
    CHECK_NEAR(sec->ProcVertexBuffer[0].UV0.X, 0.0, 1e-6);
    CHECK_NEAR(sec->ProcVertexBuffer[0].UV0.Y, 0.0, 1e-6);
    CHECK_NEAR(sec->ProcVertexBuffer[29].UV0.X, 1.0, 1e-6);
    CHECK_NEAR(sec->ProcVertexBuffer[29].UV0.Y, 1.0, 1e-6);
    CHECK_NEAR(sec->ProcVertexBuffer[0].Normal.Size(), 1.0, 1e-4);

    // Add sphere collider beneath the hanging cloth center & apply wind
    const ooovio::Uuid7 sphereId = cloth->AddSphereCollider(FVector(50.0, 40.0, 100.0), 30.0);
    CHECK(sphereId.IsValid());
    cloth->SetWind(FVector(0.0, 0.0, 40.0));

    // Also add a static world floor at Z = 0
    world->Collision.AddOrUpdateBody(ooovio::Uuid7::Nil(),
                                     MakeStaticFloorBvh(500.0f, 0.0f),
                                     FTransform::Identity,
                                     true,
                                     0xFFFFFFFFu,
                                     nullptr,
                                     nullptr);

    const uint64 revBefore = cloth->GeometryRevision;
    const FVector pinnedTopStart = sec->ProcVertexBuffer[0].Position;
    const FVector freeBottomStart = sec->ProcVertexBuffer[29].Position;

    for (int step = 0; step < 30; ++step) {
        cloth->TickCloth(1.0f / 60.0f, world);
    }

    CHECK(cloth->GeometryRevision > revBefore);

    // Top row remained pinned in local space
    CHECK_NEAR((sec->ProcVertexBuffer[0].Position - pinnedTopStart).Size(), 0.0, 1e-4);
    // Free bottom vertex dropped under gravity
    CHECK(sec->ProcVertexBuffer[29].Position.Z < freeBottomStart.Z - 5.0);

    // Normals remain finite and unit-length after deformation
    for (int32 i = 0; i < sec->ProcVertexBuffer.Num(); ++i) {
        CHECK(!sec->ProcVertexBuffer[i].Position.ContainsNaN());
        CHECK(!sec->ProcVertexBuffer[i].Normal.ContainsNaN());
        CHECK_NEAR(sec->ProcVertexBuffer[i].Normal.Size(), 1.0, 1e-3);
    }

    // Unpin corner 0 and verify it now moves when ticked
    cloth->SetPin(0, false);
    for (int step = 0; step < 15; ++step) {
        cloth->TickCloth(1.0f / 60.0f, world);
    }
    CHECK(sec->ProcVertexBuffer[0].Position.Z < pinnedTopStart.Z - 1.0);

    delete world;
}

OOOVIO_TEST(vio_destructible_component_fracture_damage_and_debris) {
    UWorld* world = NewObject<UWorld>();
    AActor* actor = world->SpawnActor<AActor>();
    UVioDestructibleComponent* destr = NewObject<UVioDestructibleComponent>(actor);
    actor->SetRootComponent(destr);
    destr->SetWorldLocation(FVector(0.0, 0.0, 120.0));
    destr->DamageThreshold = 50.0f;
    destr->DebrisLifetimeSeconds = 0.5f;

    CHECK(destr->DestructibleId.IsValid());

    destr->BuildFracturedBox(FVector(40.0, 40.0, 40.0), 8, 2025u, nullptr);

    const int32 totalChunks = destr->GetTotalChunkCount();
    CHECK(totalChunks >= 6);
    CHECK_EQ(destr->GetNumSections(), totalChunks);
    CHECK_EQ(destr->GetDetachedChunkCount(), 0);

    // Verify chunk UUIDv7s, adjacency graph, and UUIDv7 lookup
    int32 chunksWithNeighbors = 0;
    for (const auto& c : destr->Chunks) {
        CHECK(c.ChunkId.IsValid());
        CHECK(destr->FindChunkById(c.ChunkId) == &c);
        if (!c.NeighborChunkIndices.empty()) {
            ++chunksWithNeighbors;
        }
    }
    CHECK(chunksWithNeighbors == totalChunks);

    // Point damage below threshold accumulates without detaching and propagates to neighbors
    const FVector targetWorldPos = destr->GetComponentTransform().TransformPosition(destr->Chunks[0].LocalChunk.centroid);
    destr->ApplyPointDamage(targetWorldPos, 30.0f, 500.0f, world);
    CHECK_EQ(destr->GetDetachedChunkCount(), 0);
    CHECK(destr->Chunks[0].AccumulatedDamage >= 29.9f);
    bool neighborDamaged = false;
    for (size_t nb : destr->Chunks[0].NeighborChunkIndices) {
        if (destr->Chunks[nb].AccumulatedDamage > 0.0f) {
            neighborDamaged = true;
            break;
        }
    }
    CHECK(neighborDamaged);

    // Second hit crosses threshold -> detaches chunk 0 into VioArticulatedWorld
    destr->ApplyPointDamage(targetWorldPos, 30.0f, 2500.0f, world);
    CHECK(destr->GetDetachedChunkCount() >= 1);
    CHECK(destr->Chunks[0].bDetached);
    CHECK(destr->Chunks[0].RigidBodyId.IsValid());
    CHECK(world->GetArticulatedPhysics().FindBody(destr->Chunks[0].RigidBodyId) != nullptr);

    // Radial explosion detaches remaining chunks
    destr->ApplyRadialDamage(FVector(0.0, 0.0, 120.0), 200.0f, 150.0f, 3000.0f, world);
    CHECK(destr->GetDetachedChunkCount() >= 4);

    // Step world + tick destructible: debris transforms should update and GeometryRevision advance
    const FVector sec0VertBefore = destr->GetProcMeshSection(0)->ProcVertexBuffer[0].Position;
    const uint64 revBefore = destr->GeometryRevision;
    for (int i = 0; i < 10; ++i) {
        world->Tick(1.0f / 60.0f);
        destr->TickDestructible(1.0f / 60.0f, world);
    }
    CHECK(destr->GeometryRevision > revBefore);
    const FVector sec0VertAfter = destr->GetProcMeshSection(0)->ProcVertexBuffer[0].Position;
    CHECK((sec0VertAfter - sec0VertBefore).Size() > 0.5);

    // Advance past DebrisLifetimeSeconds (0.5s) -> debris hides & rigid body is cleaned up
    for (int i = 0; i < 30; ++i) {
        world->Tick(1.0f / 60.0f);
        destr->TickDestructible(1.0f / 60.0f, world);
    }
    CHECK(destr->Chunks[0].bExpired);
    CHECK(!destr->GetProcMeshSection(0)->bSectionVisible);
    CHECK(destr->Chunks[0].RigidBodyId.IsNil());

    delete world;
}

OOOVIO_TEST(vio_water_body_gerstner_and_shallow_water_ripples) {
    UWorld* world = NewObject<UWorld>();
    AActor* waterActor = world->SpawnActor<AActor>();
    UVioWaterBodyComponent* water = NewObject<UVioWaterBodyComponent>(waterActor);
    waterActor->SetRootComponent(water);
    water->SetWorldLocation(FVector(0.0, 0.0, 50.0));

    CHECK(water->WaterBodyId.IsValid());
    water->InitWaterSurface(16, 16, 50.0f);

    CHECK_EQ(water->Waves.Num(), 4);
    for (int32 i = 0; i < water->Waves.Num(); ++i) {
        CHECK(water->Waves[i].WaveId.IsValid());
    }
    CHECK_EQ(water->GetNumSections(), 1);
    const FProcMeshSection* sec = water->GetProcMeshSection(0);
    CHECK(sec != nullptr);
    CHECK_EQ(sec->ProcVertexBuffer.Num(), 16 * 16);

    // Sample Gerstner wave height & normal at two different times
    double h0 = 0.0;
    FVector n0;
    water->SampleWaterHeightAndNormal(FVector(25.0, 25.0, 0.0), h0, n0);
    CHECK(std::isfinite(h0));
    CHECK_NEAR(n0.Size(), 1.0, 1e-4);
    CHECK(n0.Z > 0.5);

    const uint64 revBefore = water->GeometryRevision;
    water->TickWater(0.25f);
    CHECK(water->GeometryRevision > revBefore);

    double h1 = 0.0;
    FVector n1;
    water->SampleWaterHeightAndNormal(FVector(25.0, 25.0, 0.0), h1, n1);
    CHECK(std::fabs(h1 - h0) > 1e-3);

    // Zero Gerstner amplitudes to isolate shallow-water ripple PDE behavior
    for (int32 i = 0; i < water->Waves.Num(); ++i) {
        water->Waves[i].AmplitudeCm = 0.0f;
    }

    double flatH = 0.0;
    FVector flatN;
    water->SampleWaterHeightAndNormal(FVector(0.0, 0.0, 0.0), flatH, flatN);
    CHECK_NEAR(flatH, 50.0, 1e-4);
    CHECK_NEAR(flatN.Z, 1.0, 1e-4);

    // Inject splash impulse at center and verify peak height & outward propagation
    water->AddSplashImpulse(FVector(0.0, 0.0, 50.0), 80.0f, 30.0f);

    double splashH = 0.0;
    FVector splashN;
    water->SampleWaterHeightAndNormal(FVector(0.0, 0.0, 0.0), splashH, splashN);
    CHECK(splashH > 65.0); // base 50 + strong Gaussian center

    // Step PDE and check ripple spreads outward to ring r = 100cm stably without NaN
    double ringBefore = 0.0;
    FVector ringN;
    water->SampleWaterHeightAndNormal(FVector(100.0, 0.0, 0.0), ringBefore, ringN);

    double maxRingDeviation = 0.0;
    for (int step = 0; step < 40; ++step) {
        water->TickWater(1.0f / 60.0f);
        double rh = 0.0;
        FVector rn;
        water->SampleWaterHeightAndNormal(FVector(100.0, 0.0, 0.0), rh, rn);
        CHECK(std::isfinite(rh));
        CHECK_NEAR(rn.Size(), 1.0, 1e-3);
        maxRingDeviation = std::max(maxRingDeviation, std::fabs(rh - 50.0));
    }
    CHECK(maxRingDeviation > std::fabs(ringBefore - 50.0) + 0.5);

    delete world;
}

OOOVIO_TEST(vio_buoyancy_component_actor_and_rigid_body_floating) {
    UWorld* world = NewObject<UWorld>();

    // Calm flat water surface at Z = 0
    AActor* waterActor = world->SpawnActor<AActor>();
    UVioWaterBodyComponent* water = NewObject<UVioWaterBodyComponent>(waterActor);
    waterActor->SetRootComponent(water);
    water->InitWaterSurface(12, 12, 100.0f);
    for (int32 i = 0; i < water->Waves.Num(); ++i) {
        water->Waves[i].AmplitudeCm = 0.0f;
    }

    // 1. Direct owning AActor buoyancy with 4 hull pontoons
    AActor* boat = world->SpawnActor<AActor>();
    USceneComponent* boatRoot = NewObject<USceneComponent>(boat);
    boat->SetRootComponent(boatRoot);
    boat->SetActorLocation(FVector(0.0, 0.0, -80.0)); // start submerged below water

    UVioBuoyancyComponent* buoy = NewObject<UVioBuoyancyComponent>(boat);
    buoy->OwnerPrivate = boat;
    buoy->Mass = 400.0f;
    buoy->LinearDrag = 2.5f;
    buoy->AngularDrag = 2.0f;

    const ooovio::Uuid7 p0 = buoy->AddPontoon(FVector( 60.0,  40.0, 0.0), 40.0f, 1.0f);
    const ooovio::Uuid7 p1 = buoy->AddPontoon(FVector( 60.0, -40.0, 0.0), 40.0f, 1.0f);
    const ooovio::Uuid7 p2 = buoy->AddPontoon(FVector(-60.0,  40.0, 0.0), 40.0f, 1.0f);
    const ooovio::Uuid7 p3 = buoy->AddPontoon(FVector(-60.0, -40.0, 0.0), 40.0f, 1.0f);
    CHECK(buoy->BuoyancyId.IsValid());
    CHECK(buoy->FindPontoonById(p0) != nullptr);
    CHECK(buoy->FindPontoonById(p1) != nullptr);
    CHECK(buoy->FindPontoonById(p2) != nullptr);
    CHECK(buoy->FindPontoonById(p3) != nullptr);

    for (int step = 0; step < 300; ++step) {
        buoy->TickBuoyancy(1.0f / 60.0f, water, world);
    }
    // Boat should rise from -80cm and settle near Z = 0 waterline
    const double finalBoatZ = boat->GetActorLocation().Z;
    CHECK(finalBoatZ > -25.0 && finalBoatZ < 45.0);
    CHECK(std::fabs(buoy->Velocity.Z) < 30.0);

    // 2. Linked VioArticulatedWorld rigid body buoyancy
    ooovio::FVioArticulatedBody crateBody;
    crateBody.type = ooovio::VioBodyType::Dynamic;
    crateBody.shape = ooovio::FVioColliderShape::MakeBox(FVector(35.0, 35.0, 35.0));
    crateBody.position = FVector(150.0, 0.0, -90.0);
    crateBody.mass = 100.0;
    const ooovio::Uuid7 bodyId = world->GetArticulatedPhysics().AddBody(crateBody);

    AActor* crateActor = world->SpawnActor<AActor>();
    USceneComponent* crateRoot = NewObject<USceneComponent>(crateActor);
    crateActor->SetRootComponent(crateRoot);

    UVioBuoyancyComponent* crateBuoy = NewObject<UVioBuoyancyComponent>(crateActor);
    crateBuoy->OwnerPrivate = crateActor;
    crateBuoy->LinkedRigidBodyId = bodyId;
    crateBuoy->AddPontoon(FVector::ZeroVector, 40.0f, 1.0f);

    for (int step = 0; step < 240; ++step) {
        crateBuoy->TickBuoyancy(1.0f / 60.0f, water, world);
        world->Tick(1.0f / 60.0f);
    }

    const auto* syncedBody = world->GetArticulatedPhysics().FindBody(bodyId);
    CHECK(syncedBody != nullptr);
    CHECK(syncedBody->position.Z > -30.0 && syncedBody->position.Z < 50.0);
    CHECK_NEAR(crateActor->GetActorLocation().Z, syncedBody->position.Z, 5.0);

    delete world;
}

OOOVIO_TEST(spline_component_catmull_rom_arc_length_and_queries) {
    UWorld* world = NewObject<UWorld>();
    AActor* actor = world->SpawnActor<AActor>();
    USplineComponent* spline = NewObject<USplineComponent>(actor);
    actor->SetRootComponent(spline);
    spline->SetWorldLocation(FVector(100.0, 50.0, 0.0));

    CHECK(spline->SplineId.IsValid());

    // 1. Straight 3-point open spline of length 200cm along local +X
    TArray<FVector> straightPts;
    straightPts.Add(FVector(0.0, 0.0, 0.0));
    straightPts.Add(FVector(100.0, 0.0, 0.0));
    straightPts.Add(FVector(200.0, 0.0, 0.0));
    spline->SetSplinePoints(straightPts, false);

    CHECK_EQ(spline->GetNumberOfSplinePoints(), 3);
    CHECK_NEAR(spline->GetSplineLength(), 200.0f, 0.1);

    const FVector midLocal = spline->GetLocationAtDistanceAlongSpline(100.0f, false);
    CHECK_NEAR(midLocal.X, 100.0, 0.1);
    CHECK_NEAR(midLocal.Y, 0.0, 1e-4);

    const FVector midWorld = spline->GetLocationAtDistanceAlongSpline(100.0f, true);
    CHECK_NEAR(midWorld.X, 200.0, 0.1);
    CHECK_NEAR(midWorld.Y, 50.0, 1e-4);

    const FVector tanWorld = spline->GetTangentAtDistanceAlongSpline(100.0f, true).GetSafeNormal();
    CHECK_NEAR(tanWorld.X, 1.0, 1e-3);
    CHECK_NEAR(tanWorld.Y, 0.0, 1e-3);

    const FTransform xfMid = spline->GetTransformAtDistanceAlongSpline(100.0f, true);
    CHECK_NEAR(xfMid.GetLocation().X, 200.0, 0.1);
    CHECK_NEAR(xfMid.GetRotation().RotateVector(FVector::ForwardVector).X, 1.0, 1e-3);

    // Closest input key lookup from an offset world point above X = 150 local (250 world)
    const float closestKey = spline->FindInputKeyClosestToWorldLocation(FVector(250.0, 80.0, 20.0));
    CHECK_NEAR(closestKey, 1.5f, 1e-2);

    // 2. Closed loop spline (square of 4 points -> smooth closed curve)
    spline->ClearSplinePoints(false);
    const ooovio::Uuid7 pt0 = spline->AddSplinePoint(FVector(  0.0,   0.0, 0.0), false);
    const ooovio::Uuid7 pt1 = spline->AddSplinePoint(FVector(100.0,   0.0, 0.0), false);
    const ooovio::Uuid7 pt2 = spline->AddSplinePoint(FVector(100.0, 100.0, 0.0), false);
    const ooovio::Uuid7 pt3 = spline->AddSplinePoint(FVector(  0.0, 100.0, 0.0), false);
    CHECK(pt0.IsValid() && pt1.IsValid() && pt2.IsValid() && pt3.IsValid());
    CHECK(spline->FindPointById(pt2) != nullptr);

    const float openLen = spline->GetSplineLength();
    spline->SetClosedLoop(true);
    const float loopLen = spline->GetSplineLength();
    CHECK(loopLen > openLen + 50.0f);

    // Closed loop start == end
    const FVector loopStart = spline->GetLocationAtDistanceAlongSpline(0.0f, false);
    const FVector loopEnd = spline->GetLocationAtDistanceAlongSpline(loopLen, false);
    CHECK_NEAR((loopEnd - loopStart).Size(), 0.0, 0.2);

    // Uniform arc-length sampling check
    const FVector q1 = spline->GetLocationAtDistanceAlongSpline(loopLen * 0.25f, false);
    const FVector q2 = spline->GetLocationAtDistanceAlongSpline(loopLen * 0.50f, false);
    const FVector q3 = spline->GetLocationAtDistanceAlongSpline(loopLen * 0.75f, false);
    CHECK_NEAR(FVector::Distance(loopStart, q1), FVector::Distance(q1, q2), 1.0);
    CHECK_NEAR(FVector::Distance(q2, q3), FVector::Distance(q3, loopEnd), 1.0);

    delete world;
}

OOOVIO_TEST(spline_mesh_component_hermite_deformation_roll_scale_and_sections) {
    UWorld* world = NewObject<UWorld>();
    AActor* actor = world->SpawnActor<AActor>();
    USplineMeshComponent* splineMesh = NewObject<USplineMeshComponent>(actor);
    actor->SetRootComponent(splineMesh);

    CHECK(splineMesh->SplineMeshId.IsValid());

    UStaticMesh* beam = MakeBeamStaticMesh(actor, false);
    splineMesh->SetStaticMesh(beam);

    // 1. Curved 90-degree Hermite bend with 90-deg roll and tapered scale
    splineMesh->SetStartAndEnd(FVector(0.0, 0.0, 0.0),
                               FVector(150.0, 0.0, 0.0),
                               FVector(100.0, 100.0, 0.0),
                               FVector(0.0, 150.0, 0.0));
    splineMesh->StartScale = FVector2D(1.0, 1.0);
    splineMesh->EndScale = FVector2D(2.0, 0.5);
    splineMesh->StartRoll = 0.0f;
    splineMesh->EndRoll = static_cast<float>(PI * 0.5);
    splineMesh->RebuildSplineMesh(true);

    CHECK_EQ(splineMesh->GetNumSections(), 1);
    const FProcMeshSection* sec = splineMesh->GetProcMeshSection(0);
    CHECK(sec != nullptr);
    CHECK_EQ(sec->ProcVertexBuffer.Num(), 20);
    CHECK_EQ(sec->ProcIndexBuffer.Num(), 4 * 4 * 6);
    CHECK(sec->bEnableCollision);

    // Ring 0 (t = 0) should be centered around StartPos (0,0,0) with unscaled Y in [-10,10], Z in [-5,5]
    FVector ring0Center = FVector::ZeroVector;
    for (int32 c = 0; c < 4; ++c) {
        ring0Center += sec->ProcVertexBuffer[c].Position;
    }
    ring0Center /= 4.0;
    CHECK_NEAR((ring0Center - FVector(0.0, 0.0, 0.0)).Size(), 0.0, 1e-4);

    // Ring 4 (t = 1) should be centered around EndPos (100,100,0)
    FVector ring4Center = FVector::ZeroVector;
    for (int32 c = 16; c < 20; ++c) {
        ring4Center += sec->ProcVertexBuffer[c].Position;
    }
    ring4Center /= 4.0;
    CHECK_NEAR((ring4Center - FVector(100.0, 100.0, 0.0)).Size(), 0.0, 1e-4);

    // Check scale + 90-deg roll at t = 1:
    // End tangent is +Y, SplineUpDir is +Z -> yAxis = Cross(+Z, +Y) = (-1,0,0), zAxis = Cross(+Y, (-1,0,0)) = (0,0,1)
    // After 90-deg roll: yRot = zAxis = (0,0,1), zRot = -yAxis = (1,0,0)
    // So scaled local Y ([-20, 20]) maps onto world Z ([-20, 20]), and scaled local Z ([-2.5, 2.5]) maps onto world X (100 +/- 2.5)!
    double minEndZ = 1e9, maxEndZ = -1e9;
    double minEndX = 1e9, maxEndX = -1e9;
    for (int32 c = 16; c < 20; ++c) {
        const FVector& p = sec->ProcVertexBuffer[c].Position;
        minEndZ = std::min(minEndZ, p.Z);
        maxEndZ = std::max(maxEndZ, p.Z);
        minEndX = std::min(minEndX, p.X);
        maxEndX = std::max(maxEndX, p.X);
    }
    CHECK_NEAR(maxEndZ - minEndZ, 40.0, 0.1);
    CHECK_NEAR(maxEndX - minEndX, 5.0, 0.1);

    // Verify all deformed normals are finite and unit length
    for (int32 i = 0; i < sec->ProcVertexBuffer.Num(); ++i) {
        CHECK(!sec->ProcVertexBuffer[i].Position.ContainsNaN());
        CHECK(!sec->ProcVertexBuffer[i].Normal.ContainsNaN());
        CHECK_NEAR(sec->ProcVertexBuffer[i].Normal.Size(), 1.0, 1e-3);
    }

    // 2. Multi-section static mesh produces 2 sections
    UStaticMesh* multiBeam = MakeBeamStaticMesh(actor, true);
    splineMesh->SetStaticMesh(multiBeam);
    splineMesh->RebuildSplineMesh(false);
    CHECK_EQ(splineMesh->GetNumSections(), 2);
    CHECK(splineMesh->GetProcMeshSection(0)->ProcIndexBuffer.Num() > 0);
    CHECK(splineMesh->GetProcMeshSection(1)->ProcIndexBuffer.Num() > 0);

    delete world;
}
