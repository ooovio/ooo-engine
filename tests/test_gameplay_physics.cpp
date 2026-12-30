#include "test_framework.h"
#include "ooovio/job_system.h"
#include "ooovio/vio_physics.h"
#include "ue/EnhancedInput.h"
#include "ue/GameFramework/Character.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/ProceduralMeshComponent.h"

#include <atomic>
#include <cmath>
#include <vector>

OOOVIO_TEST(job_system_parallel_for) {
    constexpr size_t N = 20000;
    std::vector<int> data(N, 0);
    ooovio::JobSystem::Get().ParallelFor(N, 512, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) data[i] = static_cast<int>(i * 3 + 1);
    });
    for (size_t i = 0; i < N; ++i) {
        CHECK_EQ(data[i], static_cast<int>(i * 3 + 1));
    }
}

OOOVIO_TEST(enhanced_input_and_character_movement) {
    UWorld* W = NewObject<UWorld>();
    auto* PC = W->SpawnActor<APlayerController>();
    W->FirstPlayerController = PC;

    // Ground floor at Z=0
    AActor* Ground = W->SpawnActor<AActor>();
    auto* Root = NewObject<USceneComponent>(Ground);
    Ground->SetRootComponent(Root);
    Root->RegisterComponent();
    auto* Floor = NewObject<UProceduralMeshComponent>(Ground);
    Floor->SetupAttachment(Root);
    Floor->RegisterComponent();
    TArray<FVector> verts = {{-5000,-5000,0}, {5000,-5000,0}, {5000,5000,0}, {-5000,5000,0}};
    TArray<int32> tris = {0,1,2, 0,2,3};
    TArray<FVector> norms = {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector};
    Floor->CreateMeshSection(0, verts, tris, norms, {}, {}, {}, true);

    // Enhanced Input action + mapping context + Negate modifier
    auto* MoveAction = NewObject<UInputAction>();
    MoveAction->ValueType = EInputActionValueType::Axis1D;
    auto* JumpAction = NewObject<UInputAction>();
    JumpAction->ValueType = EInputActionValueType::Boolean;

    auto* IMC = NewObject<UInputMappingContext>();
    IMC->MapKey(MoveAction, EKeys::W);
    auto& backMap = IMC->MapKey(MoveAction, EKeys::S);
    backMap.Modifiers.Add({EInputModifierType::Negate, FVector::OneVector, 0.0, 1.0});
    auto& jumpMap = IMC->MapKey(JumpAction, EKeys::SpaceBar);
    jumpMap.Triggers.Add({EInputTriggerType::Pressed, 0.f, EKeys::Invalid});

    auto* InputSub = W->GetSubsystem<UEnhancedInputLocalPlayerSubsystem>();
    InputSub->AddMappingContext(IMC, 0);

    auto* Char = W->SpawnActor<ACharacter>();
    Char->SetActorLocation(FVector(0.0, 0.0, 88.0));

    auto* EIC = NewObject<UEnhancedInputComponent>(Char);
    double moveAxis = 0.0;
    int32 jumpCount = 0;
    EIC->BindAction(MoveAction, ETriggerEvent::Triggered, [&](const FInputActionValue& v) {
        moveAxis = v.Get<double>();
        Char->AddMovementInput(FVector::ForwardVector, static_cast<float>(moveAxis));
    });
    EIC->BindAction(JumpAction, ETriggerEvent::Triggered, [&](const FInputActionValue&) {
        jumpCount++;
        Char->Jump();
    });

    // Walk forward for 0.5s
    PC->OnKeyDown(EKeys::W);
    for (int i = 0; i < 30; ++i) {
        InputSub->ProcessPlayerInput(PC, EIC, 1.f / 60.f);
        W->Tick(1.f / 60.f);
        PC->EndFrameInput();
    }
    CHECK(Char->GetActorLocation().X > 100.0);
    CHECK_NEAR(Char->GetActorLocation().Z, 88.0, 1.0);

    // Trigger jump -> rises into MOVE_Falling -> lands back at Z=88
    PC->OnKeyUp(EKeys::W);
    PC->OnKeyDown(EKeys::SpaceBar);
    InputSub->ProcessPlayerInput(PC, EIC, 1.f / 60.f);
    W->Tick(1.f / 60.f);
    PC->EndFrameInput();
    PC->OnKeyUp(EKeys::SpaceBar);
    CHECK_EQ(jumpCount, 1);
    CHECK(Char->GetCharacterMovement()->IsFalling());

    double peakZ = Char->GetActorLocation().Z;
    for (int i = 0; i < 90; ++i) {
        W->Tick(1.f / 60.f);
        peakZ = FMath::Max(peakZ, Char->GetActorLocation().Z);
    }
    CHECK(peakZ > 150.0);
    CHECK(Char->GetCharacterMovement()->IsMovingOnGround());
    CHECK_NEAR(Char->GetActorLocation().Z, 88.0, 1.5);

    // Verify Gamepad analog axis + RadialDeadZone + ChordedAction trigger
    auto* StickAction = NewObject<UInputAction>();
    StickAction->ValueType = EInputActionValueType::Axis1D;
    auto* ChordAction = NewObject<UInputAction>();
    ChordAction->ValueType = EInputActionValueType::Boolean;
    auto* GpIMC = NewObject<UInputMappingContext>();
    auto& sm = GpIMC->MapKey(StickAction, EKeys::Gamepad_LeftX);
    sm.Modifiers.Add({EInputModifierType::RadialDeadZone, FVector::OneVector, 0.25, 1.0});
    auto& cm = GpIMC->MapKey(ChordAction, EKeys::Gamepad_FaceButton_Bottom);
    cm.Triggers.Add({EInputTriggerType::ChordedAction, 0.f, EKeys::Gamepad_LeftShoulder});
    InputSub->AddMappingContext(GpIMC, 5);

    double stickVal = 0.0;
    int32 chordFired = 0;
    EIC->BindAction(StickAction, ETriggerEvent::Triggered, [&](const FInputActionValue& v) { stickVal = v.Get<double>(); });
    EIC->BindAction(ChordAction, ETriggerEvent::Triggered, [&](const FInputActionValue&) { chordFired++; });

    // Below radial deadzone -> ignored; above deadzone -> remapped
    PC->SetAxisValue(EKeys::Gamepad_LeftX, 0.10f);
    InputSub->ProcessPlayerInput(PC, EIC, 1.f / 60.f);
    CHECK_NEAR(stickVal, 0.0, 1e-4);
    PC->SetAxisValue(EKeys::Gamepad_LeftX, 0.625f);
    InputSub->ProcessPlayerInput(PC, EIC, 1.f / 60.f);
    CHECK_NEAR(stickVal, 0.5, 1e-3);
    PC->SetAxisValue(EKeys::Gamepad_LeftX, 0.0f);

    // ChordedAction requires LeftShoulder held
    PC->OnKeyDown(EKeys::Gamepad_FaceButton_Bottom);
    InputSub->ProcessPlayerInput(PC, EIC, 1.f / 60.f);
    CHECK_EQ(chordFired, 0);
    PC->OnKeyDown(EKeys::Gamepad_LeftShoulder);
    InputSub->ProcessPlayerInput(PC, EIC, 1.f / 60.f);
    CHECK_EQ(chordFired, 1);

    // Moving platform carrying: move floor horizontally and confirm standing character rides along
    double prevX = Char->GetActorLocation().X;
    Floor->SetWorldLocation(FVector(50.0, 0.0, 0.0));
    W->Tick(1.f / 60.f);
    CHECK_NEAR(Char->GetActorLocation().X - prevX, 50.0, 1.0);
}

OOOVIO_TEST(animation_state_machine_and_ik_solvers) {
    USkeletalMesh* sk = NewObject<USkeletalMesh>();
    sk->RefSkeleton.RefBoneInfo.Add({FName(TEXT("root")), INDEX_NONE});
    sk->RefSkeleton.RefBonePose.Add(FTransform::Identity);
    sk->RefSkeleton.RefBoneInfo.Add({FName(TEXT("spine")), 0});
    sk->RefSkeleton.RefBonePose.Add(FTransform(FVector(0.0, 0.0, 50.0)));

    auto* idle = NewObject<UAnimSequence>();
    idle->SequenceLength = 1.f;
    FRawAnimSequenceTrack t1;
    t1.BoneName = FName(TEXT("spine"));
    t1.PosKeys = {FVector(0.0, 0.0, 50.0), FVector(0.0, 0.0, 60.0)};
    idle->BoneTracks.Add(t1);

    auto* run = NewObject<UAnimSequence>();
    run->SequenceLength = 1.f;
    FRawAnimSequenceTrack t2;
    t2.BoneName = FName(TEXT("spine"));
    t2.PosKeys = {FVector(0.0, 0.0, 80.0), FVector(0.0, 0.0, 100.0)};
    run->BoneTracks.Add(t2);

    auto* sm = NewObject<UAnimStateMachine>();
    auto sIdle = sm->AddState(FName(TEXT("Idle")), idle);
    auto sRun = sm->AddState(FName(TEXT("Run")), run);
    bool bRunning = false;
    sm->AddTransition(sIdle, sRun, 0.2f, [&]() { return bRunning; });

    TArray<FTransform> pose;
    sm->Update(0.5f);
    sm->Evaluate(sk->GetRefSkeleton(), pose);
    CHECK_NEAR(pose[1].Translation.Z, 55.0, 1e-4);

    bRunning = true;
    sm->Update(0.1f); // transition begins, blend alpha = 0
    sm->Update(0.1f); // blend alpha = 0.5
    sm->Evaluate(sk->GetRefSkeleton(), pose);
    CHECK(pose[1].Translation.Z > 62.0 && pose[1].Translation.Z < 85.0);

    // Two-Bone IK exact reach & bone length preservation
    FVector jOut, eOut;
    FVector rootP(0, 0, 0), jointP(0, 0, 50), endP(0, 0, 100);
    FVector target(60, 0, 40), pole(0, 0, 100);
    ooovio::SolveTwoBoneIK(rootP, jointP, endP, target, pole, jOut, eOut);
    CHECK_NEAR((eOut - target).Size(), 0.0, 1e-3);
    CHECK_NEAR((jOut - rootP).Size(), 50.0, 1e-3);
    CHECK_NEAR((eOut - jOut).Size(), 50.0, 1e-3);

    // FABRIK 4-joint chain reaches target while preserving segment lengths
    std::vector<FVector> chain = {{0,0,0}, {0,0,30}, {0,0,60}, {0,0,90}};
    FVector fTarget(45, 20, 40);
    ooovio::SolveFABRIK(chain, fTarget, 24, 1e-3);
    CHECK_NEAR((chain.back() - fTarget).Size(), 0.0, 0.05);
    CHECK_NEAR((chain[0] - FVector(0,0,0)).Size(), 0.0, 1e-6);
    CHECK_NEAR((chain[1] - chain[0]).Size(), 30.0, 1e-3);
    CHECK_NEAR((chain[2] - chain[1]).Size(), 30.0, 1e-3);
    CHECK_NEAR((chain[3] - chain[2]).Size(), 30.0, 1e-3);
}

OOOVIO_TEST(viophysics_rigid_body_and_sweeps) {
    UWorld* W = NewObject<UWorld>();
    AActor* Ground = W->SpawnActor<AActor>();
    auto* Root = NewObject<USceneComponent>(Ground);
    Ground->SetRootComponent(Root);
    Root->RegisterComponent();
    auto* Floor = NewObject<UProceduralMeshComponent>(Ground);
    Floor->SetupAttachment(Root);
    Floor->RegisterComponent();
    TArray<FVector> verts = {{-2000,-2000,0}, {2000,-2000,0}, {2000,2000,0}, {-2000,2000,0}};
    TArray<int32> tris = {0,1,2, 0,2,3};
    Floor->CreateMeshSection(0, verts, tris, {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector}, {}, {}, {}, true);

    // Sphere sweep hits floor cleanly at Z ~= radius
    FHitResult sh;
    CHECK(W->SweepSingleByChannel(sh, FVector(0, 0, 200), FVector(0, 0, -50), FQuat::Identity,
                                  ECC_WorldStatic, FCollisionShape::MakeSphere(20.f)));
    CHECK(sh.bBlockingHit);
    CHECK(sh.Location.Z >= 18.0 && sh.Location.Z <= 22.0);

    // Dynamic rigid-body sphere drops under gravity, bounces off floor, and settles
    ooovio::VioRigidBody desc;
    desc.type = ooovio::VioBodyType::Dynamic;
    desc.shape = {ooovio::CollisionShapeKind::Sphere, FVector(20.0, 20.0, 20.0)};
    desc.position = FVector(0.0, 0.0, 200.0);
    desc.mass = 2.0;
    desc.restitution = 0.5;
    auto ballId = W->PhysicsSim.AddBody(desc);

    for (int i = 0; i < 180; ++i) {
        W->Tick(1.f / 60.f);
    }
    const auto* ball = W->PhysicsSim.FindBody(ballId);
    CHECK(ball != nullptr);
    CHECK(ball->position.Z >= 19.5 && ball->position.Z <= 25.0);

    // Distance constraint holds two bodies at rest_length=100
    ooovio::VioRigidBody anchor;
    anchor.type = ooovio::VioBodyType::Static;
    anchor.shape = {ooovio::CollisionShapeKind::Sphere, FVector(10.0, 10.0, 10.0)};
    anchor.position = FVector(500.0, 0.0, 500.0);
    auto aId = W->PhysicsSim.AddBody(anchor);

    ooovio::VioRigidBody bob = desc;
    bob.position = FVector(650.0, 0.0, 500.0);
    auto bId = W->PhysicsSim.AddBody(bob);
    W->PhysicsSim.AddDistanceConstraint(aId, bId, 100.0, 0.9);
    for (int i = 0; i < 60; ++i) W->Tick(1.f / 60.f);
    double d = (W->PhysicsSim.FindBody(bId)->position - W->PhysicsSim.FindBody(aId)->position).Size();
    CHECK(std::fabs(d - 100.0) < 15.0);
}
