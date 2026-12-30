#include "test_framework.h"
#include "ooovio/vio_physics_advanced.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_cloth_fracture.h"
#include "ooovio/bvh.h"
#include "ue/Engine/World.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/ProceduralMeshComponent.h"

#include <cmath>
#include <memory>
#include <vector>

using namespace ooovio;

static std::shared_ptr<BVHMesh> MakeFlatFloorBvh(float half_size, float z) {
    auto mesh = std::make_shared<BVHMesh>();
    std::vector<BVHTriangle> tris(2);
    tris[0] = {{-half_size, -half_size, z}, { half_size, -half_size, z}, { half_size,  half_size, z}, 0};
    tris[1] = {{-half_size, -half_size, z}, { half_size,  half_size, z}, {-half_size,  half_size, z}, 0};
    mesh->Build(std::move(tris));
    return mesh;
}

OOOVIO_TEST(viophysics_gjk_epa_and_swept_ccd) {
    // 1. Convex Hull factories & Quickhull filtering interior points
    FVioConvexHull box_hull = MakeBoxHull(FVector(10.0, 20.0, 30.0));
    CHECK(box_hull.hull_id.IsValid());
    CHECK_EQ(box_hull.vertices.size(), 8u);
    CHECK_NEAR(box_hull.volume, 8.0 * 10.0 * 20.0 * 30.0, 1e-3);
    CHECK(box_hull.inertia_diag.X > 0.0 && box_hull.inertia_diag.Y > 0.0 && box_hull.inertia_diag.Z > 0.0);

    FVioConvexHull tetra = MakeTetraHull(30.0);
    CHECK(tetra.hull_id.IsValid());
    CHECK_EQ(tetra.vertices.size(), 4u);
    CHECK(tetra.volume > 1000.0);
    CHECK_NEAR(tetra.center.Size(), 0.0, 1e-6);

    // Build hull from box corners plus interior points: Quickhull must strip interior points
    std::vector<FVector> noisy_pts = box_hull.vertices;
    noisy_pts.push_back(FVector(0.0, 0.0, 0.0));
    noisy_pts.push_back(FVector(2.0, -3.0, 5.0));
    noisy_pts.push_back(FVector(-4.0, 6.0, -8.0));
    FVioConvexHull rebuilt = MakeConvexHullFromPoints(noisy_pts);
    CHECK_EQ(rebuilt.vertices.size(), 8u);
    CHECK_NEAR(rebuilt.volume, box_hull.volume, 1e-2);
    CHECK_NEAR(rebuilt.center.Size(), 0.0, 1e-6);

    // 2. GJK separated distance tests
    FVioColliderShape sph_a = FVioColliderShape::MakeSphere(10.0);
    FVioColliderShape sph_b = FVioColliderShape::MakeSphere(15.0);
    FVioContactManifold m;

    bool hit = VioGjkEpaTest(sph_a, FTransform(FVector(0.0, 0.0, 0.0)),
                             sph_b, FTransform(FVector(40.0, 0.0, 0.0)), m);
    CHECK(!hit);
    CHECK(!m.hit);
    CHECK_NEAR(m.distance, 15.0, 1e-3);
    CHECK_NEAR(m.normal.X, 1.0, 1e-3); // A -> B
    CHECK_NEAR(m.point_a.X, 10.0, 1e-3);
    CHECK_NEAR(m.point_b.X, 25.0, 1e-3);

    // 3. GJK + EPA overlapping spheres
    hit = VioGjkEpaTest(sph_a, FTransform(FVector(0.0, 0.0, 0.0)),
                        sph_b, FTransform(FVector(20.0, 0.0, 0.0)), m);
    CHECK(hit);
    CHECK(m.hit);
    CHECK_NEAR(m.penetration, 5.0, 1e-2);
    CHECK_NEAR(m.normal.X, 1.0, 1e-2);
    CHECK_NEAR(m.distance, 0.0, 1e-6);

    // 4. Rotated Box vs Box (45-deg yaw OBB) separated & overlapping
    FVioColliderShape box_a = FVioColliderShape::MakeBox(FVector(10.0, 10.0, 10.0));
    FVioColliderShape box_b = FVioColliderShape::MakeBox(FVector(10.0, 10.0, 10.0));
    FTransform xf_a(FRotator(0.0, 45.0, 0.0), FVector(0.0, 0.0, 0.0));
    // Half-diagonal of rotated 10x10 box along X is 10*sqrt(2) ~= 14.1421
    FTransform xf_b_sep(FQuat::Identity, FVector(30.0, 0.0, 0.0));
    hit = VioGjkEpaTest(box_a, xf_a, box_b, xf_b_sep, m);
    CHECK(!hit);
    CHECK_NEAR(m.distance, 30.0 - (10.0 * std::sqrt(2.0) + 10.0), 1e-3);
    CHECK_NEAR(m.normal.X, 1.0, 1e-3);

    FTransform xf_b_hit(FQuat::Identity, FVector(20.0, 0.0, 0.0));
    hit = VioGjkEpaTest(box_a, xf_a, box_b, xf_b_hit, m);
    CHECK(hit);
    CHECK_NEAR(m.penetration, (10.0 * std::sqrt(2.0) + 10.0) - 20.0, 1e-2);
    CHECK_NEAR(m.normal.X, 1.0, 1e-2);

    // 5. Capsule vs ConvexHull overlap
    FVioColliderShape cap = FVioColliderShape::MakeCapsule(5.0, 20.0);
    FVioColliderShape hull_shape = FVioColliderShape::MakeConvexHull(MakeBoxHull(FVector(10.0, 10.0, 10.0)));
    hit = VioGjkEpaTest(cap, FTransform(FVector(0.0, 0.0, 25.0)),
                        hull_shape, FTransform(FVector(0.0, 0.0, 0.0)), m);
    CHECK(hit);
    // Capsule bottom is at 25 - 20 = 5, box top is at +10 -> penetration = 5, normal A->B is -Z
    CHECK_NEAR(m.penetration, 5.0, 1e-2);
    CHECK_NEAR(m.normal.Z, -1.0, 1e-2);

    // 6. Swept CCD (Conservative Advancement TOI) against thin wall (anti-tunneling)
    FVioColliderShape bullet = FVioColliderShape::MakeSphere(2.0);
    FVioColliderShape thin_wall = FVioColliderShape::MakeBox(FVector(1.0, 100.0, 100.0));
    double toi = 1.0;
    FVector hit_pt, hit_n;
    // Bullet starts at X=-50, wall spans X in [49, 51], bullet moves +200 along X (way past wall!)
    // Contact happens when bullet center reaches 49 - 2 = 47 => travel = 97 => toi = 97 / 200 = 0.485
    bool swept = VioSweepCastToi(bullet, FTransform(FVector(-50.0, 0.0, 0.0)), FVector(200.0, 0.0, 0.0),
                                 thin_wall, FTransform(FVector(50.0, 0.0, 0.0)),
                                 toi, hit_pt, hit_n);
    CHECK(swept);
    CHECK_NEAR(toi, 97.0 / 200.0, 1e-3);
    CHECK_NEAR(hit_pt.X, 49.0, 1e-2);
    CHECK_NEAR(hit_n.X, -1.0, 1e-2);

    // Sweeping away from wall must miss
    bool miss = VioSweepCastToi(bullet, FTransform(FVector(-50.0, 0.0, 0.0)), FVector(-200.0, 0.0, 0.0),
                                thin_wall, FTransform(FVector(50.0, 0.0, 0.0)),
                                toi, hit_pt, hit_n);
    CHECK(!miss);

    // Already overlapping returns toi == 0
    bool overlap_toi = VioSweepCastToi(bullet, FTransform(FVector(50.0, 0.0, 0.0)), FVector(10.0, 0.0, 0.0),
                                       thin_wall, FTransform(FVector(50.0, 0.0, 0.0)),
                                       toi, hit_pt, hit_n);
    CHECK(overlap_toi);
    CHECK_NEAR(toi, 0.0, 1e-6);
}

OOOVIO_TEST(viophysics_joints_and_ragdoll_articulation) {
    // 1. BallSocket pendulum under gravity
    {
        VioArticulatedWorld world;
        FVioArticulatedBody anchor;
        anchor.type = VioBodyType::Static;
        anchor.shape = FVioColliderShape::MakeSphere(5.0);
        anchor.position = FVector(0.0, 0.0, 200.0);
        Uuid7 id_anchor = world.AddBody(anchor);

        FVioArticulatedBody bob;
        bob.type = VioBodyType::Dynamic;
        bob.shape = FVioColliderShape::MakeSphere(10.0);
        bob.position = FVector(100.0, 0.0, 200.0);
        bob.mass = 5.0;
        Uuid7 id_bob = world.AddBody(bob);

        FVioJointDesc j;
        j.type = EVioJointType::BallSocket;
        j.body_a = id_anchor;
        j.body_b = id_bob;
        j.local_anchor_a = FVector::ZeroVector;
        j.local_anchor_b = FVector(-100.0, 0.0, 0.0);
        j.stiffness = 1.0;
        Uuid7 jid = world.AddJoint(j);
        CHECK(jid.IsValid());

        for (int i = 0; i < 60; ++i) {
            world.Step(1.0 / 60.0, nullptr, 4, 8);
        }

        const auto* b_after = world.FindBody(id_bob);
        CHECK(b_after != nullptr);
        CHECK(b_after->position.Z < 190.0); // Swung downward under gravity
        double dist_from_pivot = (b_after->position - anchor.position).Size();
        CHECK_NEAR(dist_from_pivot, 100.0, 2.0); // Pivot radius preserved
    }

    // 2. Hinge motor + angular limits
    {
        VioArticulatedWorld world;
        world.Gravity = FVector::ZeroVector;

        FVioArticulatedBody base;
        base.type = VioBodyType::Static;
        base.shape = FVioColliderShape::MakeBox(FVector(10.0, 10.0, 10.0));
        Uuid7 id_base = world.AddBody(base);

        FVioArticulatedBody rotor;
        rotor.type = VioBodyType::Dynamic;
        rotor.shape = FVioColliderShape::MakeBox(FVector(40.0, 5.0, 5.0));
        rotor.position = FVector(40.0, 0.0, 0.0);
        rotor.mass = 2.0;
        rotor.angular_damping = 0.0;
        Uuid7 id_rotor = world.AddBody(rotor);

        FVioJointDesc hinge;
        hinge.type = EVioJointType::Hinge;
        hinge.body_a = id_base;
        hinge.body_b = id_rotor;
        hinge.local_anchor_a = FVector::ZeroVector;
        hinge.local_anchor_b = FVector(-40.0, 0.0, 0.0);
        hinge.local_axis_a = FVector::UpVector;
        hinge.local_axis_b = FVector::UpVector;
        hinge.enable_limits = true;
        hinge.limit_min = -0.5;
        hinge.limit_max = 0.75; // ~43 deg max
        hinge.enable_motor = true;
        hinge.motor_target_vel = 4.0; // rad/s
        hinge.motor_max_torque = 1.0e8;
        hinge.stiffness = 1.0;
        hinge.damping = 0.0;
        world.AddJoint(hinge);

        for (int i = 0; i < 60; ++i) {
            world.Step(1.0 / 60.0, nullptr, 4, 8);
        }

        const auto* r_after = world.FindBody(id_rotor);
        CHECK(r_after != nullptr);
        FVector fwd = r_after->rotation.RotateVector(FVector::ForwardVector);
        double angle = std::atan2(fwd.Y, fwd.X);
        // Motor drove it up to limit_max (0.75 rad) and limit clamped it there
        CHECK(angle > 0.55);
        CHECK(angle < 0.85);
        // Hinge axis stayed aligned with Z
        FVector up = r_after->rotation.RotateVector(FVector::UpVector);
        CHECK_NEAR(up.Z, 1.0, 1e-2);
    }

    // 3. Prismatic joint with slide limits + Fixed joint + Distance joint
    {
        VioArticulatedWorld world;
        world.Gravity = FVector::ZeroVector;

        FVioArticulatedBody rail;
        rail.type = VioBodyType::Static;
        rail.shape = FVioColliderShape::MakeBox(FVector(5.0, 5.0, 5.0));
        Uuid7 id_rail = world.AddBody(rail);

        FVioArticulatedBody slider;
        slider.type = VioBodyType::Dynamic;
        slider.shape = FVioColliderShape::MakeBox(FVector(5.0, 5.0, 5.0));
        slider.position = FVector(0.0, 0.0, 0.0);
        slider.mass = 2.0;
        Uuid7 id_slider = world.AddBody(slider);

        FVioJointDesc pris;
        pris.type = EVioJointType::Prismatic;
        pris.body_a = id_rail;
        pris.body_b = id_slider;
        pris.local_axis_a = FVector::ForwardVector;
        pris.local_axis_b = FVector::ForwardVector;
        pris.enable_limits = true;
        pris.limit_min = 0.0;
        pris.limit_max = 50.0;
        pris.stiffness = 1.0;
        world.AddJoint(pris);

        // Push strongly along +X and +Y: +Y must be blocked, +X must clamp at 50
        world.ApplyImpulse(id_slider, FVector(500.0, 300.0, 200.0));
        for (int i = 0; i < 40; ++i) {
            world.Step(1.0 / 60.0, nullptr, 4, 8);
        }
        const auto* s_after = world.FindBody(id_slider);
        CHECK(s_after != nullptr);
        CHECK(s_after->position.X > 45.0 && s_after->position.X <= 51.0);
        CHECK_NEAR(s_after->position.Y, 0.0, 1.0);
        CHECK_NEAR(s_after->position.Z, 0.0, 1.0);
    }

    // 4. Swept CCD anti-tunneling inside VioArticulatedWorld
    {
        VioArticulatedWorld world;
        world.Gravity = FVector::ZeroVector;

        FVioArticulatedBody wall;
        wall.type = VioBodyType::Static;
        wall.shape = FVioColliderShape::MakeBox(FVector(2.0, 200.0, 200.0));
        wall.position = FVector(100.0, 0.0, 0.0);
        world.AddBody(wall);

        FVioArticulatedBody proj;
        proj.type = VioBodyType::Dynamic;
        proj.shape = FVioColliderShape::MakeSphere(5.0);
        proj.position = FVector(0.0, 0.0, 0.0);
        proj.linear_velocity = FVector(20000.0, 0.0, 0.0); // 333 cm per frame -> way past thin 4 cm wall!
        proj.restitution = 0.5;
        proj.enable_ccd = true;
        Uuid7 id_proj = world.AddBody(proj);

        world.Step(1.0 / 60.0, nullptr, 1, 4);
        const auto* p_after = world.FindBody(id_proj);
        CHECK(p_after != nullptr);
        CHECK(p_after->position.X < 100.0); // Did NOT tunnel through thin wall!
        CHECK(p_after->linear_velocity.X < 0.0); // Bounced back!
    }

    // 5. Ragdoll created from FReferenceSkeleton dropping onto static BVH floor
    {
        CollisionWorld cw;
        auto floor_bvh = MakeFlatFloorBvh(2000.f, 0.f);
        int floor_tag = 1;
        cw.AddOrUpdateBody(Uuid7::Nil(), floor_bvh, FTransform::Identity, true, 0xFFFFFFFFu, &floor_tag, nullptr);

        FReferenceSkeleton skel;
        skel.RefBoneInfo.Add({FName(TEXT("pelvis")), INDEX_NONE});
        skel.RefBonePose.Add(FTransform(FVector(0.0, 0.0, 0.0)));
        skel.RefBoneInfo.Add({FName(TEXT("spine")), 0});
        skel.RefBonePose.Add(FTransform(FVector(0.0, 0.0, 35.0)));
        skel.RefBoneInfo.Add({FName(TEXT("head")), 1});
        skel.RefBonePose.Add(FTransform(FVector(0.0, 0.0, 30.0)));
        skel.RefBoneInfo.Add({FName(TEXT("thigh_l")), 0});
        skel.RefBonePose.Add(FTransform(FVector(0.0, -15.0, -35.0)));
        skel.RefBoneInfo.Add({FName(TEXT("shin_l")), 3});
        skel.RefBonePose.Add(FTransform(FVector(0.0, 0.0, -40.0)));
        skel.RefBoneInfo.Add({FName(TEXT("thigh_r")), 0});
        skel.RefBonePose.Add(FTransform(FVector(0.0, 15.0, -35.0)));

        VioArticulatedWorld world;
        FVioRagdollHandle ragdoll = CreateRagdollFromSkeleton(world, skel, FTransform(FVector(0.0, 0.0, 180.0)));
        CHECK(ragdoll.ragdoll_id.IsValid());
        CHECK_EQ(ragdoll.bone_to_body.size(), 6u);
        CHECK_EQ(ragdoll.joint_ids.size(), 5u);
        CHECK_EQ(world.BodyCount(), 6u);
        CHECK_EQ(world.JointCount(), 5u);

        for (int i = 0; i < 90; ++i) {
            world.Step(1.0 / 60.0, &cw, 4, 8);
        }

        const auto* pelvis = world.FindBody(ragdoll.bone_to_body[0]);
        const auto* spine = world.FindBody(ragdoll.bone_to_body[1]);
        CHECK(pelvis != nullptr && spine != nullptr);
        CHECK(!pelvis->position.ContainsNaN());
        CHECK(!spine->position.ContainsNaN());
        // Fell from Z=180 onto floor at Z=0 and came to rest above floor
        CHECK(pelvis->position.Z < 140.0);
        CHECK(pelvis->position.Z > -5.0);
        // Spine stays attached near pelvis (~35 cm bone offset)
        double spine_dist = (spine->position - pelvis->position).Size();
        CHECK_NEAR(spine_dist, 35.0, 8.0);
    }
}

OOOVIO_TEST(viophysics_xpbd_cloth_voronoi_fracture_and_vehicle) {
    // 1. XPBD Cloth Simulation with gravity, wind, pinned top row, and sphere collider
    {
        FVioClothSim cloth;
        CHECK(cloth.cloth_id.IsValid());
        cloth.CreateGrid(7, 7, 15.0, FVector(0.0, 0.0, 150.0), true);
        CHECK_EQ(cloth.ParticleCount(), 49u);
        CHECK(cloth.IsPinned(0));
        CHECK(cloth.IsPinned(6));
        CHECK(!cloth.IsPinned(48));

        FVector sphere_center(45.0, 20.0, 110.0);
        double sphere_radius = 25.0;
        Uuid7 col_id = cloth.AddSphereCollider(sphere_center, sphere_radius);
        CHECK(col_id.IsValid());
        cloth.SetWind(FVector(0.0, 800.0, 0.0));

        for (int i = 0; i < 60; ++i) {
            cloth.Step(1.0 / 60.0, nullptr, 4);
        }

        const auto& pos = cloth.Positions();
        // Top row remained pinned at Z = 150
        for (int ix = 0; ix < 7; ++ix) {
            CHECK_NEAR(pos[static_cast<size_t>(ix)].Z, 150.0, 1e-6);
        }
        // Bottom row sagged under gravity and billowed in +Y wind
        double bottom_avg_z = 0.0;
        double bottom_avg_y = 0.0;
        for (int ix = 0; ix < 7; ++ix) {
            const auto& p = pos[static_cast<size_t>(6 * 7 + ix)];
            CHECK(!p.ContainsNaN());
            bottom_avg_z += p.Z;
            bottom_avg_y += p.Y;
        }
        bottom_avg_z /= 7.0;
        bottom_avg_y /= 7.0;
        CHECK(bottom_avg_z < 110.0);
        CHECK(bottom_avg_y > 20.0); // Wind perpendicular to hanging cloth billows it in +Y

        // Zero particles penetrating sphere collider
        for (size_t i = 0; i < pos.size(); ++i) {
            CHECK(!pos[i].ContainsNaN());
            if (!cloth.IsPinned(i)) {
                double d = (pos[i] - sphere_center).Size();
                CHECK(d >= sphere_radius - 1e-2);
            }
        }
    }

    // 2. Exact 3D Voronoi Half-Space Clipping Fracture (Box + Convex Mesh)
    {
        FVector box_half(50.0, 40.0, 30.0);
        double exact_box_vol = 8.0 * box_half.X * box_half.Y * box_half.Z; // 480,000 cm^3
        auto chunks = VioFractureBox(box_half, 8, 42u);
        CHECK_EQ(chunks.size(), 8u);

        double total_vol = 0.0;
        for (const auto& c : chunks) {
            CHECK(c.chunk_id.IsValid());
            CHECK(c.vertices.size() >= 4u);
            CHECK(c.indices.size() >= 12u);
            CHECK(c.volume > 0.0);
            CHECK(c.hull.hull_id.IsValid());
            CHECK_NEAR(c.hull.volume, c.volume, c.volume * 1e-2);
            // Every vertex must lie inside the original box
            for (const auto& v : c.vertices) {
                CHECK(std::fabs(v.X) <= box_half.X + 1e-3);
                CHECK(std::fabs(v.Y) <= box_half.Y + 1e-3);
                CHECK(std::fabs(v.Z) <= box_half.Z + 1e-3);
            }
            total_vol += c.volume;
        }
        // Voronoi partition MUST conserve exact volume!
        CHECK_NEAR(total_vol, exact_box_vol, exact_box_vol * 1e-3);

        // Fracture an octahedron mesh via VioFractureMesh
        double r = 40.0;
        std::vector<FVector> oct_verts = {
            { r, 0, 0}, {-r, 0, 0}, {0,  r, 0}, {0, -r, 0}, {0, 0,  r}, {0, 0, -r}
        };
        std::vector<uint32_t> oct_idx = {
            0, 2, 4,  2, 1, 4,  1, 3, 4,  3, 0, 4,
            2, 0, 5,  1, 2, 5,  3, 1, 5,  0, 3, 5
        };
        double exact_oct_vol = (4.0 / 3.0) * r * r * r; // 85,333.33 cm^3
        auto mesh_chunks = VioFractureMesh(oct_verts, oct_idx, 6, 99u);
        CHECK(mesh_chunks.size() >= 5u);
        double mesh_vol_sum = 0.0;
        for (const auto& mc : mesh_chunks) {
            CHECK(mc.chunk_id.IsValid());
            CHECK(mc.volume > 0.0);
            mesh_vol_sum += mc.volume;
        }
        CHECK_NEAR(mesh_vol_sum, exact_oct_vol, exact_oct_vol * 1e-2);
    }

    // 3. UVioVehicleMovementComponent (Raycast Suspension + Pacejka Tires)
    {
        UWorld* world = NewObject<UWorld>();
        AActor* ground_actor = world->SpawnActor<AActor>();
        USceneComponent* ground_root = NewObject<USceneComponent>(ground_actor);
        ground_actor->SetRootComponent(ground_root);
        ground_root->RegisterComponent();

        UProceduralMeshComponent* road = NewObject<UProceduralMeshComponent>(ground_actor);
        road->SetupAttachment(ground_root);
        road->RegisterComponent();
        TArray<FVector> rverts = {
            FVector(-10000.0, -10000.0, 0.0),
            FVector( 10000.0, -10000.0, 0.0),
            FVector( 10000.0,  10000.0, 0.0),
            FVector(-10000.0,  10000.0, 0.0)
        };
        TArray<int32> rtris = {0, 1, 2, 0, 2, 3};
        TArray<FVector> rnorms = {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector};
        TArray<FVector2D> ruvs = {FVector2D(0, 0), FVector2D(1, 0), FVector2D(1, 1), FVector2D(0, 1)};
        TArray<FColor> rcols = {FColor::White, FColor::White, FColor::White, FColor::White};
        road->CreateMeshSection(0, rverts, rtris, rnorms, ruvs, rcols, {}, true);

        AActor* car = world->SpawnActor<AActor>();
        USceneComponent* car_root = NewObject<USceneComponent>(car);
        car->SetRootComponent(car_root);
        car_root->RegisterComponent();
        car->SetActorLocation(FVector(0.0, 0.0, 62.0));

        UVioVehicleMovementComponent* veh = NewObject<UVioVehicleMovementComponent>(car);
        veh->OwnerPrivate = car;
        veh->RegisterComponent();
        CHECK(veh->VehicleId.IsValid());
        CHECK_EQ(veh->Wheels.size(), 4u);
        CHECK_NEAR(veh->SuspensionRestLength, 40.0, 1e-6);
        CHECK_NEAR(veh->SuspensionStiffness, 18000.0, 1e-6);
        CHECK_NEAR(veh->SuspensionDamping, 1400.0, 1e-6);
        CHECK_NEAR(veh->WheelRadius, 35.0, 1e-6);
        CHECK_NEAR(veh->MaxSteerDeg, 35.0, 1e-6);
        CHECK_NEAR(veh->EngineForce, 250000.0, 1e-6);

        // Settle suspension on flat road
        for (int i = 0; i < 60; ++i) {
            veh->TickVehicle(world, 1.0f / 60.0f);
        }
        CHECK_EQ(veh->GetGroundedWheelCount(), 4);
        double settled_z = car->GetActorLocation().Z;
        // Equilibrium height is WheelRadius (35) + (RestLength 40 - Compression ~16.3) ~= 58.7 cm
        CHECK(settled_z > 50.0 && settled_z < 68.0);

        // Accelerate straight forward with full throttle
        veh->SetThrottle(1.0);
        veh->SetSteering(0.0);
        veh->SetBrake(0.0);
        for (int i = 0; i < 60; ++i) {
            veh->TickVehicle(world, 1.0f / 60.0f);
        }
        double speed_after_accel = veh->GetSpeedCmPerSec();
        CHECK(speed_after_accel > 100.0);
        CHECK(car->GetActorLocation().X > 50.0);

        // Steer right while driving -> positive yaw and +Y curve
        double y_before_turn = car->GetActorLocation().Y;
        veh->SetSteering(0.6);
        for (int i = 0; i < 60; ++i) {
            veh->TickVehicle(world, 1.0f / 60.0f);
        }
        CHECK(car->GetActorRotation().Yaw > 5.0);
        CHECK(car->GetActorLocation().Y > y_before_turn + 10.0);

        // Brake to decelerate
        double speed_before_brake = veh->GetSpeedCmPerSec();
        veh->SetThrottle(0.0);
        veh->SetSteering(0.0);
        veh->SetBrake(1.0);
        for (int i = 0; i < 60; ++i) {
            veh->TickVehicle(world, 1.0f / 60.0f);
        }
        CHECK(veh->GetSpeedCmPerSec() < speed_before_brake * 0.6);
    }
}
