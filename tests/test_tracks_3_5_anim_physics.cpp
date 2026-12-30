#include "test_framework.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_control_rig.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_cloth_fracture.h"
#include "ooovio/vio_sim_ext.h"
#include "ooovio/audio.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/CharacterMovementComponent.h"

#include <cmath>
#include <memory>

namespace {

UStaticMesh* MakeFloorBoxMesh(float hx, float hy, float hz) {
    auto* sm = NewObject<UStaticMesh>(nullptr, TEXT("TestFloorBox"));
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
    addQuad({-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz}, { 0,  0,  1});
    addQuad({-hx,  hy, -hz}, { hx,  hy, -hz}, { hx, -hy, -hz}, {-hx, -hy, -hz}, { 0,  0, -1});
    addQuad({ hx, -hy, -hz}, { hx,  hy, -hz}, { hx,  hy,  hz}, { hx, -hy,  hz}, { 1,  0,  0});
    addQuad({-hx,  hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy,  hz}, {-hx,  hy,  hz}, {-1,  0,  0});
    addQuad({-hx,  hy, -hz}, { hx,  hy, -hz}, { hx,  hy,  hz}, {-hx,  hy,  hz}, { 0,  1,  0});
    addQuad({ hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy,  hz}, { hx, -hy,  hz}, { 0, -1,  0});
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    rd->Bounds = FBox(FVector(-hx, -hy, -hz), FVector(hx, hy, hz));
    return sm;
}

USkeletalMesh* MakeTestBipedMesh() {
    auto* sk = NewObject<USkeletalMesh>(nullptr, TEXT("TestBiped"));
    auto addBone = [&](const char* name, int32 parent, const FVector& pos) {
        FMeshBoneInfo bi;
        bi.Name = FName(name);
        bi.ParentIndex = parent;
        sk->RefSkeleton.RefBoneInfo.Add(bi);
        sk->RefSkeleton.RefBonePose.Add(FTransform(FQuat::Identity, pos, FVector::OneVector));
    };
    addBone("root", INDEX_NONE, FVector(0, 0, 0));         // 0
    addBone("pelvis", 0, FVector(0, 0, 90));               // 1
    addBone("spine_01", 1, FVector(0, 0, 20));             // 2
    addBone("arm_r", 2, FVector(0, 25, 20));               // 3
    addBone("thigh_l", 1, FVector(0, -12, -5));            // 4
    addBone("calf_l", 4, FVector(0, 0, -42));              // 5
    addBone("foot_l", 5, FVector(0, 0, -43));              // 6
    addBone("thigh_r", 1, FVector(0, 12, -5));             // 7
    addBone("calf_r", 7, FVector(0, 0, -42));              // 8
    addBone("foot_r", 8, FVector(0, 0, -43));              // 9
    return sk;
}

UAnimSequence* MakeConstantBoneAnim(const char* name, FName bone_name, const FTransform& pose0, const FTransform& pose1, float len = 1.0f) {
    auto* seq = NewObject<UAnimSequence>(nullptr, FName(name));
    seq->SequenceLength = len;
    FRawAnimSequenceTrack tr;
    tr.BoneName = bone_name;
    tr.PosKeys.Add(pose0.Translation);
    tr.PosKeys.Add(pose1.Translation);
    tr.RotKeys.Add(pose0.Rotation);
    tr.RotKeys.Add(pose1.Rotation);
    tr.ScaleKeys.Add(FVector::OneVector);
    tr.ScaleKeys.Add(FVector::OneVector);
    seq->BoneTracks.Add(tr);
    return seq;
}

} // namespace

OOOVIO_TEST(Track3_MontageSlotsRootMotionDelaunayBlendSpaceFootIKAndRigVM) {
    using namespace ooovio;

    auto world = std::make_unique<UWorld>();
    // Floor at Z=0 + wall ahead at X=180
    auto* floor_act = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* floor_mc = NewObject<UStaticMeshComponent>(floor_act, TEXT("Floor"));
    floor_act->SetRootComponent(floor_mc);
    floor_act->SetActorLocation(FVector(0, 0, -50));
    floor_mc->SetStaticMesh(MakeFloorBoxMesh(2500.0f, 2500.0f, 50.0f));
    floor_mc->RegisterComponent();
    floor_mc->SyncCollisionBody();

    auto* ch = world->SpawnActor<ACharacter>(FVector(0, 0, 90), FRotator::ZeroRotator);
    USkeletalMesh* sk = MakeTestBipedMesh();
    ch->GetMesh()->SetSkeletalMesh(sk);
    ch->GetMesh()->RegisterComponent();

    auto* anim = NewObject<UAnimInstance>(ch->GetMesh(), TEXT("TestAnimInst"));
    anim->OwningComponent = ch->GetMesh();
    anim->bEnableRootMotion = true;
    ch->GetMesh()->AnimScriptInstance = anim;

    // 1. Multi-slot Montage: UpperBody layered blend on spine_01 + Root Motion forward lunge on DefaultSlot
    auto* rm_seq = MakeConstantBoneAnim("RootLunge", FName("root"),
                                        FTransform(FQuat::Identity, FVector(0, 0, 0), FVector::OneVector),
                                        FTransform(FQuat::Identity, FVector(200, 0, 0), FVector::OneVector), 1.0f);
    auto* rm_mont = NewObject<UAnimMontage>(anim, TEXT("LungeMontage"));
    rm_mont->Sequence = rm_seq;
    rm_mont->BlendInTime = 0.0f;
    rm_mont->BlendOutTime = 0.0f;
    Uuid7 sec_a = rm_mont->AddSection(0.0f, 0.5f, false);
    Uuid7 sec_b = rm_mont->AddSection(0.5f, 1.0f, false);
    rm_mont->SetNextSection(sec_a, sec_b);

    auto* upper_seq = MakeConstantBoneAnim("UpperSlash", FName("arm_r"),
                                           FTransform(FRotator(0, 45, 0).Quaternion(), FVector(0, 25, 20), FVector::OneVector),
                                           FTransform(FRotator(0, 90, 0).Quaternion(), FVector(0, 25, 20), FVector::OneVector), 1.0f);
    auto* upper_mont = NewObject<UAnimMontage>(anim, TEXT("SlashMontage"));
    upper_mont->Sequence = upper_seq;
    upper_mont->BlendInTime = 0.0f;

    Uuid7 s1 = anim->Montage_PlayInSlot(rm_mont, FName("DefaultSlot"), 1.0f, NAME_None, 0, sec_a);
    Uuid7 s2 = anim->Montage_PlayInSlot(upper_mont, FName("UpperBody"), 1.0f, FName("spine_01"), 0);
    CHECK(s1.IsValid() && s2.IsValid());
    CHECK(anim->IsSlotActive(FName("DefaultSlot")));
    CHECK(anim->IsSlotActive(FName("UpperBody")));

    const double start_x = ch->GetActorLocation().X;
    for (int i = 0; i < 15; ++i) {
        ch->GetMesh()->TickAnimation(1.0f / 30.0f);
        ch->GetCharacterMovement()->TickMovement(1.0f / 30.0f);
    }
    // Root motion must have moved character significantly along +X!
    CHECK(ch->GetActorLocation().X > start_x + 40.0);
    // UpperBody slot must have rotated arm_r while leaving thigh_l unrotated!
    CHECK(std::fabs(ch->GetMesh()->BoneSpaceTransforms[3].Rotation.Rotator().Yaw) > 20.0);
    CHECK(std::fabs(ch->GetMesh()->BoneSpaceTransforms[4].Rotation.Rotator().Yaw) < 1.0);

    // Section jumping
    CHECK(anim->Montage_JumpToSection(sec_b, FName("DefaultSlot")));

    // 2. 2D Delaunay BlendSpace2D + AimOffset
    FVioBlendSpace2D bs;
    bs.AddSample(FVector2D(0, 0), MakeConstantBoneAnim("S00", FName("spine_01"), FTransform(FQuat::Identity, FVector(0, 0, 20), FVector::OneVector), FTransform(FQuat::Identity, FVector(0, 0, 20), FVector::OneVector)));
    bs.AddSample(FVector2D(100, 0), MakeConstantBoneAnim("S10", FName("spine_01"), FTransform(FQuat::Identity, FVector(10, 0, 20), FVector::OneVector), FTransform(FQuat::Identity, FVector(10, 0, 20), FVector::OneVector)));
    bs.AddSample(FVector2D(0, 100), MakeConstantBoneAnim("S01", FName("spine_01"), FTransform(FQuat::Identity, FVector(0, 10, 20), FVector::OneVector), FTransform(FQuat::Identity, FVector(0, 10, 20), FVector::OneVector)));
    bs.AddSample(FVector2D(100, 100), MakeConstantBoneAnim("S11", FName("spine_01"), FTransform(FQuat::Identity, FVector(10, 10, 20), FVector::OneVector), FTransform(FQuat::Identity, FVector(10, 10, 20), FVector::OneVector)));
    bs.BuildTriangulation();
    CHECK(bs.Triangles.size() == 2u);

    TArray<FTransform> bs_pose;
    CHECK(bs.EvaluateTriangulated(FVector2D(50, 50), 0.0f, sk->RefSkeleton, bs_pose));
    CHECK(std::fabs(bs_pose[2].Translation.X - 5.0) < 0.5);
    CHECK(std::fabs(bs_pose[2].Translation.Y - 5.0) < 0.5);

    // 3. Foot-Ground IK on floor at Z=0 (character elevated at Z=12 -> feet should plant down to Z=-12 CS)
    TArray<FTransform> cs;
    const int32 n_bones = sk->RefSkeleton.GetNum();
    cs.SetNum(n_bones);
    for (int32 i = 0; i < n_bones; ++i) {
        const int32 p = sk->RefSkeleton.GetParentIndex(i);
        const FTransform& loc = sk->RefSkeleton.RefBonePose[i];
        cs[i] = (p >= 0 && p < i) ? (loc * cs[p]) : loc;
    }
    CHECK(EvaluateFootGroundIK(world.get(), FTransform(FQuat::Identity, FVector(0, 0, 12), FVector::OneVector),
                               sk->RefSkeleton, cs, 1, 4, 5, 6, 7, 8, 9));
    CHECK(cs[1].Translation.Z < 85.0); // pelvis lowered!

    // 4. RigVM TransformLerp + SlopePelvisAlign nodes
    auto* rig = NewObject<UVioControlRig>(anim, TEXT("TestRig"));
    Uuid7 n_lerp = rig->AddTransformLerpNode(2, 1, 3, 0.5f, 1.0f);
    Uuid7 n_slope = rig->AddSlopePelvisAlignNode(1, 150.0, 25.0, 1.0f);
    CHECK(n_lerp.IsValid() && n_slope.IsValid());
    rig->Evaluate(sk->RefSkeleton, cs, world.get(), 1.0f / 60.0f);
    CHECK(std::fabs(cs[2].Translation.Y - 12.5) < 1.0);
}

OOOVIO_TEST(Track5_ManifoldTowerActiveRagdollFractureAudioPacejkaAndCapsuleCloth) {
    using namespace ooovio;

    // 1. Warm-started 4-point Contact Manifold Cache + Stacked Box Tower
    auto world = std::make_unique<UWorld>();
    auto* floor_act = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* floor_root = NewObject<USceneComponent>(floor_act, TEXT("FloorRoot"));
    floor_act->SetRootComponent(floor_root);
    floor_root->RegisterComponent();
    auto* road = NewObject<UProceduralMeshComponent>(floor_act, TEXT("Road"));
    road->SetupAttachment(floor_root);
    road->RegisterComponent();
    TArray<FVector> rverts = {
        FVector(-5000.0, -5000.0, 0.0), FVector(5000.0, -5000.0, 0.0),
        FVector( 5000.0,  5000.0, 0.0), FVector(-5000.0, 5000.0, 0.0)
    };
    TArray<int32> rtris = {0, 1, 2, 0, 2, 3};
    TArray<FVector> rnorms = {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector};
    TArray<FVector2D> ruvs = {FVector2D(0, 0), FVector2D(1, 0), FVector2D(1, 1), FVector2D(0, 1)};
    TArray<FColor> rcols = {FColor::White, FColor::White, FColor::White, FColor::White};
    road->CreateMeshSection(0, rverts, rtris, rnorms, ruvs, rcols, {}, true);
    CHECK(world->Collision.BodyCount() >= 1u);

    VioArticulatedWorld& pw = world->GetArticulatedPhysics();
    std::vector<Uuid7> stack_ids;
    for (int i = 0; i < 6; ++i) {
        FVioArticulatedBody box;
        box.type = VioBodyType::Dynamic;
        box.shape = FVioColliderShape::MakeBox(FVector(20, 20, 20));
        box.position = FVector(100.0, 50.0, 20.0 + i * 40.1);
        box.mass = 5.0;
        box.restitution = 0.0;
        box.friction = 0.8;
        box.linear_damping = 0.08;
        box.angular_damping = 0.12;
        stack_ids.push_back(pw.AddBody(box));
    }
    for (int step = 0; step < 60; ++step) {
        pw.Step(1.0 / 60.0, &world->Collision, 4, 8);
    }
    const auto* bot_box = pw.FindBody(stack_ids.front());
    const auto* top_box = pw.FindBody(stack_ids.back());
    std::printf("  [Track5 Tower] coll_bodies=%zu manifolds=%zu bot_z=%.2f top=(%.2f, %.2f, %.2f)\n",
                world->Collision.BodyCount(), pw.ActiveManifoldCount(),
                bot_box ? bot_box->position.Z : -999.0,
                top_box ? top_box->position.X : -999.0,
                top_box ? top_box->position.Y : -999.0,
                top_box ? top_box->position.Z : -999.0);
    CHECK(pw.ActiveManifoldCount() >= 1u);
    CHECK(top_box != nullptr);
    CHECK(top_box->position.Z > 180.0 && top_box->position.Z < 245.0);

    // 2. CollisionDisableTable + Active Ragdoll Angular PD Joint Motor
    FVioArticulatedBody a, b;
    a.type = VioBodyType::Static;
    a.shape = FVioColliderShape::MakeSphere(15.0);
    a.position = FVector(300, 0, 100);
    b.type = VioBodyType::Dynamic;
    b.shape = FVioColliderShape::MakeSphere(15.0);
    b.position = FVector(300, 0, 140);
    b.mass = 2.0;
    b.rotation = FRotator(0, 0, 45).Quaternion();
    Uuid7 id_a = pw.AddBody(a);
    Uuid7 id_b = pw.AddBody(b);
    pw.DisableCollisionPair(id_a, id_b);
    CHECK(pw.IsCollisionDisabled(id_a, id_b));

    FVioJointDesc motor_jd;
    motor_jd.type = EVioJointType::ConeTwist;
    motor_jd.body_a = id_a;
    motor_jd.body_b = id_b;
    motor_jd.local_anchor_a = FVector(0, 0, 20);
    motor_jd.local_anchor_b = FVector(0, 0, -20);
    motor_jd.enable_motor = true;
    motor_jd.target_rel_rot = FQuat::Identity;
    motor_jd.motor_stiffness = 5000.0;
    motor_jd.motor_damping = 20.0;
    pw.AddJoint(motor_jd);
    for (int step = 0; step < 45; ++step) {
        pw.Step(1.0 / 60.0, &world->Collision, 4, 8);
    }
    const auto* b_after = pw.FindBody(id_b);
    CHECK(b_after != nullptr);
    CHECK(std::fabs(b_after->rotation.Rotator().Roll) < 20.0); // PD motor pulled roll back toward 0!

    // 3. Destructible fracture spawns debris + spatial audio voice
    auto* d_act = world->SpawnActor<AActor>(FVector(-200, 0, 60), FRotator::ZeroRotator);
    auto* dest = NewObject<UVioDestructibleComponent>(d_act, TEXT("Crate"));
    d_act->SetRootComponent(dest);
    d_act->SetActorLocation(FVector(-200, 0, 60));
    dest->BuildFracturedBox(FVector(30, 30, 30), 6, 42u);
    dest->ApplyRadialDamage(FVector(-200, 0, 60), 100.0f, 120.0f, 5000.0f, world.get());
    CHECK(dest->GetDetachedChunkCount() >= 1);
    CHECK(AudioEngine::Get().ActiveVoiceCount() >= 1u);

    // 4. Vehicle Ackermann steering + Anti-roll + Skeletal wheel bone sync
    auto* car = world->SpawnActor<AActor>(FVector(0, 400, 62), FRotator::ZeroRotator);
    auto* car_root = NewObject<USceneComponent>(car, TEXT("CarRoot"));
    car->SetRootComponent(car_root);
    car_root->RegisterComponent();
    car->SetActorLocation(FVector(0, 400, 62));
    auto* veh = NewObject<UVioVehicleMovementComponent>(car, TEXT("VehMove"));
    veh->OwnerPrivate = car;
    veh->RegisterComponent();
    car->OwnedComponents.Add(veh);
    veh->SetThrottle(0.8);
    veh->SetSteering(0.6);
    for (int i = 0; i < 45; ++i) veh->TickVehicle(world.get(), 1.0f / 60.0f);
    CHECK(veh->GetGroundedWheelCount() >= 2);
    // Ackermann: turning right -> right front wheel (inner, idx 1) steers steeper than left front (outer, idx 0)!
    CHECK(std::fabs(veh->Wheels[1].steer_angle_rad) > std::fabs(veh->Wheels[0].steer_angle_rad));

    auto* car_sk = NewObject<USkeletalMesh>(car, TEXT("CarSkel"));
    for (const char* bname : {"root", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"}) {
        FMeshBoneInfo bi;
        bi.Name = FName(bname);
        bi.ParentIndex = (std::string(bname) == "root") ? INDEX_NONE : 0;
        car_sk->RefSkeleton.RefBoneInfo.Add(bi);
        car_sk->RefSkeleton.RefBonePose.Add(FTransform::Identity);
    }
    auto* car_mesh = NewObject<USkeletalMeshComponent>(car, TEXT("CarMesh"));
    car_mesh->SetSkeletalMesh(car_sk);
    size_t synced = veh->SyncWheelBonesToSkeleton(car_mesh, {FName("wheel_fl"), FName("wheel_fr"), FName("wheel_rl"), FName("wheel_rr")});
    CHECK(synced == 4u);

    // 5. Capsule-colliding cloth with turbulent wind
    FVioClothSim cloth;
    cloth.CreateGrid(6, 6, 15.0, FVector(0, 0, 120), true);
    cloth.TurbulenceStrength = 120.0;
    cloth.SetWind(FVector(150.0, 0.0, 0.0));
    Uuid7 cap_id = cloth.AddCapsuleCollider(FVector(37.5, 37.5, 40.0), FVector(37.5, 37.5, 110.0), 22.0);
    CHECK(cap_id.IsValid());
    for (int i = 0; i < 40; ++i) cloth.Step(1.0 / 60.0, nullptr, 3);
    for (const FVector& p : cloth.Positions()) {
        // Every non-pinned cloth particle must remain outside capsule radius (within 1 cm tolerance)
        if (p.Z >= 40.0 && p.Z <= 110.0) {
            const double dxy = std::hypot(p.X - 37.5, p.Y - 37.5);
            CHECK(dxy >= 21.0);
        }
    }
}
