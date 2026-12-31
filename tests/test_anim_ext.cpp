#include "test_framework.h"
#include "ooovio/vio_anim_ext.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

// Builds a clean humanoid-like test skeleton:
// 0: Root (Z=0)
// 1: Pelvis (parent 0, Z=90 * scale)
// 2: Spine (parent 1, Z=+25 * scale)
// 3: Chest (parent 2, Z=+25 * scale)
// 4: Head (parent 3, Z=+25 * scale)
// 5: LeftThigh (parent 1, Y=-10*scale, Z=0)
// 6: LeftShin (parent 5, Z=-45*scale)
// 7: LeftFoot (parent 6, Z=-45*scale)
// 8: RightThigh (parent 1, Y=+10*scale, Z=0)
// 9: RightShin (parent 8, Z=-45*scale)
// 10: RightFoot (parent 9, Z=-45*scale)
FReferenceSkeleton MakeHumanoidSkeleton(double Scale = 1.0) {
    FReferenceSkeleton skel;
    auto addBone = [&](const char* name, int32 parent, const FVector& pos, const FQuat& rot = FQuat::Identity) {
        FMeshBoneInfo info;
        info.Name = FName(name);
        info.ParentIndex = parent;
        skel.RefBoneInfo.Add(info);
        skel.RefBonePose.Add(FTransform(rot, pos, FVector::OneVector));
    };

    addBone("Root",       INDEX_NONE, FVector(0.0, 0.0, 0.0));
    addBone("Pelvis",     0,          FVector(0.0, 0.0, 90.0 * Scale));
    addBone("Spine",      1,          FVector(0.0, 0.0, 25.0 * Scale));
    addBone("Chest",      2,          FVector(0.0, 0.0, 25.0 * Scale));
    addBone("Head",       3,          FVector(0.0, 0.0, 25.0 * Scale));
    addBone("LeftThigh",  1,          FVector(0.0, -10.0 * Scale, 0.0));
    addBone("LeftShin",   5,          FVector(0.0, 0.0, -45.0 * Scale));
    addBone("LeftFoot",   6,          FVector(0.0, 0.0, -45.0 * Scale));
    addBone("RightThigh", 1,          FVector(0.0, 10.0 * Scale, 0.0));
    addBone("RightShin",  8,          FVector(0.0, 0.0, -45.0 * Scale));
    addBone("RightFoot",  9,          FVector(0.0, 0.0, -45.0 * Scale));
    return skel;
}

TArray<FTransform> ComputeTestCSPose(const FReferenceSkeleton& RefSkel, const TArray<FTransform>& LocalPose) {
    TArray<FTransform> cs;
    cs.SetNum(RefSkel.GetNum());
    for (int32 i = 0; i < RefSkel.GetNum(); ++i) {
        int32 p = RefSkel.GetParentIndex(i);
        cs[i] = (p >= 0 && p < i) ? (LocalPose[i] * cs[p]) : LocalPose[i];
    }
    return cs;
}

UAnimSequence* MakeLinearRootWalkClip(float Length,
                                      const FVector& RootEndDelta,
                                      double RootEndYawDeg,
                                      bool bLooping,
                                      const FReferenceSkeleton& RefSkel,
                                      double FootStrideX = 30.0) {
    UAnimSequence* seq = NewObject<UAnimSequence>();
    seq->SequenceLength = Length;
    seq->RateScale = 1.0f;
    seq->bLooping = bLooping;

    // Track 0: Root motion
    FRawAnimSequenceTrack rootTrack;
    rootTrack.BoneName = RefSkel.GetBoneName(0);
    constexpr int32 kKeys = 11;
    for (int32 k = 0; k < kKeys; ++k) {
        double u = static_cast<double>(k) / static_cast<double>(kKeys - 1);
        rootTrack.PosKeys.Add(RootEndDelta * u);
        rootTrack.RotKeys.Add(FQuat(FVector::UpVector, FMath::DegreesToRadians(RootEndYawDeg * u)));
        rootTrack.ScaleKeys.Add(FVector::OneVector);
    }
    seq->BoneTracks.Add(std::move(rootTrack));

    // LeftFoot (bone 7) & RightFoot (bone 10) alternating stride
    if (RefSkel.GetNum() >= 11) {
        FRawAnimSequenceTrack lfTrack;
        lfTrack.BoneName = RefSkel.GetBoneName(7);
        FRawAnimSequenceTrack rfTrack;
        rfTrack.BoneName = RefSkel.GetBoneName(10);
        const FVector lfRef = RefSkel.GetRefBonePose()[7].Translation;
        const FVector rfRef = RefSkel.GetRefBonePose()[10].Translation;
        for (int32 k = 0; k < kKeys; ++k) {
            double phase = 2.0 * PI * static_cast<double>(k) / static_cast<double>(kKeys - 1);
            lfTrack.PosKeys.Add(lfRef + FVector(std::sin(phase) * FootStrideX, 0.0, std::max(0.0, std::cos(phase)) * 8.0));
            rfTrack.PosKeys.Add(rfRef + FVector(-std::sin(phase) * FootStrideX, 0.0, std::max(0.0, -std::cos(phase)) * 8.0));
        }
        seq->BoneTracks.Add(std::move(lfTrack));
        seq->BoneTracks.Add(std::move(rfTrack));
    }
    return seq;
}

} // namespace

// ============================================================================
// Test 1: Anim Notifies & Notify States (Wrap-Around Safe Dispatch)
// ============================================================================

OOOVIO_TEST(anim_ext_notifies_wrap_around) {
    USkeletalMeshComponent* owner = NewObject<USkeletalMeshComponent>();

    std::vector<ooovio::Uuid7> firedIds;
    FAnimNotifyEvent evStart(0.05f, [&](USkeletalMeshComponent* comp, const ooovio::Uuid7& id) {
        CHECK_EQ(comp, owner);
        firedIds.push_back(id);
    });
    FAnimNotifyEvent evEnd(0.95f, [&](USkeletalMeshComponent* comp, const ooovio::Uuid7& id) {
        CHECK_EQ(comp, owner);
        firedIds.push_back(id);
    });
    FAnimNotifyEvent evMid(0.50f, [&](USkeletalMeshComponent*, const ooovio::Uuid7& id) {
        firedIds.push_back(id);
    });

    TArray<FAnimNotifyEvent> notifies;
    notifies.Add(evStart);
    notifies.Add(evEnd);
    notifies.Add(evMid);

    int32 beginCount = 0;
    int32 endCount = 0;
    float totalTickDt = 0.0f;
    // Wrapping notify state: starts at 0.85, duration 0.30 -> wraps past 1.0 to 0.15
    FAnimNotifyStateEvent wrapState(
        0.85f, 0.30f,
        [&](USkeletalMeshComponent* comp, const ooovio::Uuid7& id, float dur) {
            CHECK_EQ(comp, owner);
            CHECK(id.IsValid());
            CHECK_NEAR(dur, 0.30f, 1e-5);
            ++beginCount;
        },
        [&](USkeletalMeshComponent*, const ooovio::Uuid7&, float dt) {
            totalTickDt += dt;
        },
        [&](USkeletalMeshComponent*, const ooovio::Uuid7&) {
            ++endCount;
        });

    TArray<FAnimNotifyStateEvent> states;
    states.Add(wrapState);

    // Step 1: 0.40 -> 0.60 fires evMid only
    DispatchAnimNotifies(notifies, states, 0.40f, 0.60f, 1.0f, true, owner);
    CHECK_EQ(firedIds.size(), 1u);
    CHECK(firedIds[0] == evMid.NotifyId);
    CHECK_EQ(beginCount, 0);

    // Step 2: 0.80 -> 0.90 enters wrapping notify state (0.05s ticked), no one-shots yet
    DispatchAnimNotifies(notifies, states, 0.80f, 0.90f, 1.0f, true, owner);
    CHECK_EQ(firedIds.size(), 1u);
    CHECK_EQ(beginCount, 1);
    CHECK_EQ(endCount, 0);
    CHECK(states[0].bActive);
    CHECK_NEAR(totalTickDt, 0.05f, 1e-4);

    // Step 3: wrap-around 0.90 -> 0.10 (pre-wrapped CurTime < PrevTime)
    // Must fire evEnd (0.95) AND evStart (0.05), keep wrapState active and tick 0.20s across boundary
    DispatchAnimNotifies(notifies, states, 0.90f, 0.10f, 1.0f, true, owner);
    CHECK_EQ(firedIds.size(), 3u);
    CHECK(firedIds[1] == evEnd.NotifyId);
    CHECK(firedIds[2] == evStart.NotifyId);
    CHECK_EQ(beginCount, 1);
    CHECK_EQ(endCount, 0);
    CHECK(states[0].bActive);
    CHECK_NEAR(totalTickDt, 0.25f, 1e-4);

    // Step 4: 0.10 -> 0.25 exits wrapping notify state at 0.15 (+0.05s tick -> 0.30s total)
    DispatchAnimNotifies(notifies, states, 0.10f, 0.25f, 1.0f, true, owner);
    CHECK_EQ(endCount, 1);
    CHECK(!states[0].bActive);
    CHECK_NEAR(totalTickDt, 0.30f, 1e-4);

    delete owner;
}

// ============================================================================
// Test 2: UAnimMontage Sections, Branching, Loop, Smooth Hermite Blend In/Out
// ============================================================================

OOOVIO_TEST(anim_ext_montage_sections_and_blends) {
    FReferenceSkeleton skel = MakeHumanoidSkeleton(1.0);

    UAnimSequence* seq = NewObject<UAnimSequence>();
    seq->SequenceLength = 2.0f;
    seq->bLooping = false;
    FRawAnimSequenceTrack spineTrack;
    spineTrack.BoneName = skel.GetBoneName(2);
    spineTrack.PosKeys.Add(FVector(0.0, 0.0, 25.0));
    spineTrack.PosKeys.Add(FVector(0.0, 0.0, 25.0));
    spineTrack.RotKeys.Add(FQuat(FVector::RightVector, FMath::DegreesToRadians(60.0)));
    spineTrack.RotKeys.Add(FQuat(FVector::RightVector, FMath::DegreesToRadians(60.0)));
    seq->BoneTracks.Add(spineTrack);

    UAnimMontage* montage = NewObject<UAnimMontage>();
    CHECK(montage->MontageId.IsValid());
    CHECK(montage->SlotId.IsValid());
    montage->Sequence = seq;
    montage->BlendInTime = 0.2f;
    montage->BlendOutTime = 0.2f;

    ooovio::Uuid7 secIntro = montage->AddSection(0.0f, 0.5f, false);
    ooovio::Uuid7 secLoop = montage->AddSection(0.5f, 1.0f, true);
    ooovio::Uuid7 secOutro = montage->AddSection(1.0f, 2.0f, false);
    montage->SetNextSection(secIntro, secLoop);

    int32 outroNotifyCount = 0;
    montage->Notifies.Add(FAnimNotifyEvent(1.25f, [&](USkeletalMeshComponent*, const ooovio::Uuid7&) {
        ++outroNotifyCount;
    }));

    FMontagePlayState st = PlayMontage(montage, 1.0f, secIntro);
    CHECK(st.bPlaying);
    CHECK(st.CurrentSectionId == secIntro);
    CHECK_NEAR(st.BlendAlpha, 0.0f, 1e-5);

    // Mid blend-in at t = 0.1s (Hermite smoothstep(0.5) == 0.5)
    AdvanceMontage(st, 0.1f, nullptr);
    CHECK_NEAR(st.BlendAlpha, 0.5f, 1e-4);

    // At t = 0.2s blend-in complete (alpha == 1.0)
    AdvanceMontage(st, 0.1f, nullptr);
    CHECK_NEAR(st.BlendAlpha, 1.0f, 1e-4);

    // Evaluate pose at full alpha -> spine rotated ~60 deg around RightVector
    TArray<FTransform> outPose;
    EvaluateMontage(st, skel, skel.GetRefBonePose(), outPose);
    CHECK_EQ(outPose.Num(), skel.GetNum());
    FVector rotatedUp = outPose[2].Rotation.RotateVector(FVector::UpVector);
    FVector expectedUp = FQuat(FVector::RightVector, FMath::DegreesToRadians(60.0)).RotateVector(FVector::UpVector);
    CHECK(rotatedUp.Equals(expectedUp, 1e-3));

    // Advance past secIntro (0.5s) -> auto-chains into secLoop
    AdvanceMontage(st, 0.4f, nullptr);
    CHECK(st.bPlaying);
    CHECK(st.CurrentSectionId == secLoop);
    CHECK_NEAR(st.Position, 0.6f, 1e-4);

    // Advance 0.6s inside secLoop -> wraps around [0.5, 1.0) and stays in secLoop
    AdvanceMontage(st, 0.6f, nullptr);
    CHECK(st.bPlaying);
    CHECK(st.CurrentSectionId == secLoop);
    CHECK_NEAR(st.Position, 0.7f, 1e-4);
    CHECK_NEAR(st.BlendAlpha, 1.0f, 1e-4); // Looping section does not blend out prematurely

    // Jump to outro section by UUIDv7
    CHECK(JumpToSection(st, secOutro));
    CHECK(st.CurrentSectionId == secOutro);
    CHECK_NEAR(st.Position, 1.0f, 1e-5);

    // Advance 0.9s to Position = 1.9s -> halfway through BlendOutTime (0.2s) -> alpha == 0.5, notify fired
    AdvanceMontage(st, 0.9f, nullptr);
    CHECK(st.bPlaying);
    CHECK_EQ(outroNotifyCount, 1);
    CHECK_NEAR(st.Position, 1.9f, 1e-4);
    CHECK_NEAR(st.BlendAlpha, 0.5f, 1e-3);

    // Half-blended pose should be ~30 deg
    EvaluateMontage(st, skel, skel.GetRefBonePose(), outPose);
    FVector halfUp = outPose[2].Rotation.RotateVector(FVector::UpVector);
    FVector expectedHalfUp = FQuat(FVector::RightVector, FMath::DegreesToRadians(30.0)).RotateVector(FVector::UpVector);
    CHECK(halfUp.Equals(expectedHalfUp, 1e-3));

    // Finish montage
    AdvanceMontage(st, 0.2f, nullptr);
    CHECK(!st.bPlaying);
    CHECK_NEAR(st.BlendAlpha, 0.0f, 1e-5);

    delete montage;
    delete seq;
}

// ============================================================================
// Test 3: Per-Bone Layered Blend (Branch Isolation & Depth Grading)
// ============================================================================

OOOVIO_TEST(anim_ext_blend_poses_per_bone) {
    FReferenceSkeleton skel = MakeHumanoidSkeleton(1.0);
    TArray<FTransform> basePose = skel.GetRefBonePose();
    TArray<FTransform> overlayPose = skel.GetRefBonePose();

    // Rotate every bone in overlay by +90 deg around Z
    const FQuat rot90(FVector::UpVector, FMath::DegreesToRadians(90.0));
    for (int32 i = 0; i < overlayPose.Num(); ++i) {
        overlayPose[i].Rotation = rot90;
    }

    // Branch from Spine (bone 2) with BlendDepth = 2:
    //   Spine (dist 0): 1/3 -> 30 deg
    //   Chest (dist 1): 2/3 -> 60 deg
    //   Head  (dist 2): 3/3 -> 90 deg
    //   Pelvis (1), LeftThigh (5), RightThigh (8): outside branch -> 0 deg (exact BasePose)
    TArray<FTransform> outPose;
    BlendPosesPerBone(skel, basePose, overlayPose, 2, 2, 1.0f, outPose);

    auto yawDeg = [](const FQuat& q) {
        FVector fwd = q.RotateVector(FVector::ForwardVector);
        return FMath::RadiansToDegrees(std::atan2(fwd.Y, fwd.X));
    };

    CHECK_NEAR(yawDeg(outPose[0].Rotation), 0.0, 1e-3);
    CHECK_NEAR(yawDeg(outPose[1].Rotation), 0.0, 1e-3);
    CHECK_NEAR(yawDeg(outPose[5].Rotation), 0.0, 1e-3);
    CHECK_NEAR(yawDeg(outPose[8].Rotation), 0.0, 1e-3);

    CHECK_NEAR(yawDeg(outPose[2].Rotation), 30.0, 1e-2);
    CHECK_NEAR(yawDeg(outPose[3].Rotation), 60.0, 1e-2);
    CHECK_NEAR(yawDeg(outPose[4].Rotation), 90.0, 1e-2);

    // With BlendDepth = 0 and Alpha = 0.5 -> uniform 45 deg across branch, 0 deg outside
    BlendPosesPerBone(skel, basePose, overlayPose, 2, 0, 0.5f, outPose);
    CHECK_NEAR(yawDeg(outPose[1].Rotation), 0.0, 1e-3);
    CHECK_NEAR(yawDeg(outPose[2].Rotation), 45.0, 1e-2);
    CHECK_NEAR(yawDeg(outPose[3].Rotation), 45.0, 1e-2);
    CHECK_NEAR(yawDeg(outPose[4].Rotation), 45.0, 1e-2);
}

// ============================================================================
// Test 4: Local-Space & Mesh-Space Additive Pose Math
// ============================================================================

OOOVIO_TEST(anim_ext_additive_local_and_mesh_space) {
    FReferenceSkeleton skel = MakeHumanoidSkeleton(1.0);
    TArray<FTransform> refPose = skel.GetRefBonePose();
    TArray<FTransform> basePose = refPose;
    TArray<FTransform> addPose = refPose;

    // BasePose: Pelvis (bone 1) is yawed +90 deg around Z (facing +Y instead of +X)
    const FQuat yaw90(FVector::UpVector, FMath::DegreesToRadians(90.0));
    basePose[1].Rotation = yaw90;

    // AdditivePose: Spine (bone 2) pitches +45 deg around RightVector (+Y) relative to RefPose, plus +10 Z
    const FQuat pitchY45(FVector::RightVector, FMath::DegreesToRadians(45.0));
    addPose[2].Rotation = pitchY45;
    addPose[2].Translation.Z += 10.0;

    // 4a. Local-space additive: Spine rotates in Pelvis's rotated frame -> CS = yaw90 * pitchY45
    TArray<FTransform> outLocal;
    ApplyAdditivePose(basePose, addPose, refPose, 1.0f, false, skel, outLocal);
    TArray<FTransform> csLocal = ComputeTestCSPose(skel, outLocal);

    CHECK_NEAR(outLocal[2].Translation.Z, refPose[2].Translation.Z + 10.0, 1e-4);
    FQuat expectedLocalCS = (yaw90 * pitchY45).GetNormalized();
    CHECK(csLocal[2].Rotation.RotateVector(FVector::UpVector).Equals(
          expectedLocalCS.RotateVector(FVector::UpVector), 1e-3));

    // 4b. Mesh/Component-space additive: Spine rotates around MESH +Y -> CS = pitchY45 * yaw90
    TArray<FTransform> outMesh;
    ApplyAdditivePose(basePose, addPose, refPose, 1.0f, true, skel, outMesh);
    TArray<FTransform> csMesh = ComputeTestCSPose(skel, outMesh);

    FQuat expectedMeshCS = (pitchY45 * yaw90).GetNormalized();
    CHECK(csMesh[2].Rotation.RotateVector(FVector::UpVector).Equals(
          expectedMeshCS.RotateVector(FVector::UpVector), 1e-3));
    // Verify the two modes produce distinct orientations when parent is twisted 90 deg!
    CHECK(!csLocal[2].Rotation.RotateVector(FVector::UpVector).Equals(
           csMesh[2].Rotation.RotateVector(FVector::UpVector), 1e-2));

    // 4c. Identity check: Base == Ref, Alpha == 1 -> Out == AdditivePose in both modes
    TArray<FTransform> outExact;
    ApplyAdditivePose(refPose, addPose, refPose, 1.0f, true, skel, outExact);
    CHECK(outExact[2].Rotation.RotateVector(FVector::UpVector).Equals(
          addPose[2].Rotation.RotateVector(FVector::UpVector), 1e-4));
    CHECK_NEAR(outExact[2].Translation.Z, addPose[2].Translation.Z, 1e-4);
}

// ============================================================================
// Test 5: Pose Inertialization (Quintic Smooth Decay Without Old Clip)
// ============================================================================

OOOVIO_TEST(anim_ext_inertializer_smooth_decay) {
    TArray<FTransform> prevA;
    TArray<FTransform> prevB;
    TArray<FTransform> target;

    prevA.Add(FTransform(FQuat(FVector::UpVector, FMath::DegreesToRadians(80.0)), FVector(90.0, 0.0, 0.0)));
    prevB.Add(FTransform(FQuat(FVector::UpVector, FMath::DegreesToRadians(90.0)), FVector(100.0, 0.0, 0.0)));
    target.Add(FTransform(FQuat::Identity, FVector(0.0, 0.0, 0.0)));

    FVioInertializer inert;
    inert.CaptureCut(prevA, prevB, 0.1f, target, 0.4f);
    CHECK(inert.IsActive());

    // At t = 0, output must exactly match outgoing PrevPoseB (C0 continuity)
    TArray<FTransform> out;
    inert.Evaluate(0.0f, target, out);
    CHECK(out[0].Translation.Equals(prevB[0].Translation, 1e-4));
    CHECK(out[0].Rotation.RotateVector(FVector::ForwardVector).Equals(
          prevB[0].Rotation.RotateVector(FVector::ForwardVector), 1e-4));

    // Advance in small steps; verify smooth decay and positive initial velocity continuation
    inert.Evaluate(0.01f, target, out);
    // Because outgoing velocity was +100 cm/s along X, at t=0.01s X should briefly continue > 100 before curving smoothly back
    CHECK(out[0].Translation.X > 100.0);

    // Mid-blend: decays monotonically toward target
    double prevX = out[0].Translation.X;
    for (int32 i = 0; i < 15; ++i) {
        inert.Evaluate(0.02f, target, out);
        if (i >= 3) {
            CHECK(out[0].Translation.X < prevX + 1e-3);
        }
        prevX = out[0].Translation.X;
    }

    // Complete blend (t >= 0.4s): exact match to current target pose (even if target moved!)
    target[0].Translation = FVector(15.0, -5.0, 3.0);
    inert.Evaluate(0.2f, target, out);
    CHECK(!inert.IsActive());
    CHECK(out[0].Translation.Equals(target[0].Translation, 1e-5));
    CHECK(out[0].Rotation.RotateVector(FVector::ForwardVector).Equals(
          target[0].Rotation.RotateVector(FVector::ForwardVector), 1e-5));
}

// ============================================================================
// Test 6: Root Motion Wrap Extraction & Stripping
// ============================================================================

OOOVIO_TEST(anim_ext_root_motion_wrap_and_strip) {
    FReferenceSkeleton skel = MakeHumanoidSkeleton(1.0);
    // 1.0s looping walk moving +100 cm along +X per cycle
    UAnimSequence* walkSeq = MakeLinearRootWalkClip(1.0f, FVector(100.0, 0.0, 0.0), 0.0, true, skel);

    // Normal intra-cycle delta: 0.2 -> 0.5 => +30 cm X
    FTransform deltaMid = ExtractRootMotion(*walkSeq, 0.2f, 0.5f, true, 0);
    CHECK_NEAR(deltaMid.Translation.X, 30.0, 1e-3);
    CHECK_NEAR(deltaMid.Translation.Y, 0.0, 1e-3);

    // Loop wrap (pre-wrapped CurTime < PrevTime): 0.8 -> 0.2 => (+20) + (+20) = +40 cm X
    FTransform deltaWrapPre = ExtractRootMotion(*walkSeq, 0.8f, 0.2f, true, 0);
    CHECK_NEAR(deltaWrapPre.Translation.X, 40.0, 1e-3);

    // Loop wrap (unwrapped CurTime > SeqLength): 0.8 -> 1.2 => +40 cm X
    FTransform deltaWrapUn = ExtractRootMotion(*walkSeq, 0.8f, 1.2f, true, 0);
    CHECK_NEAR(deltaWrapUn.Translation.X, 40.0, 1e-3);

    // Multi-loop wrap: 0.5 -> 2.7 => 2.2 cycles = +220 cm X
    FTransform deltaMulti = ExtractRootMotion(*walkSeq, 0.5f, 2.7f, true, 0);
    CHECK_NEAR(deltaMulti.Translation.X, 220.0, 1e-2);

    // StripRootMotionFromPose resets root bone to ref pose while leaving child bones untouched
    TArray<FTransform> pose;
    walkSeq->EvaluatePose(0.5f, skel, pose);
    CHECK_NEAR(pose[0].Translation.X, 50.0, 1e-3);
    FVector lfBefore = pose[7].Translation;
    StripRootMotionFromPose(pose, skel, 0);
    CHECK(pose[0].Translation.Equals(skel.GetRefBonePose()[0].Translation, 1e-5));
    CHECK(pose[7].Translation.Equals(lfBefore, 1e-5));

    delete walkSeq;
}

// ============================================================================
// Test 7: Motion Matching Database & Clip Selection
// ============================================================================

OOOVIO_TEST(anim_ext_motion_matching) {
    FReferenceSkeleton skel = MakeHumanoidSkeleton(1.0);

    // Clip A: Idle (0 cm/s)
    UAnimSequence* idleSeq = MakeLinearRootWalkClip(1.0f, FVector(0.0, 0.0, 0.0), 0.0, true, skel, 0.0);
    // Clip B: Forward Walk (+150 cm/s along +X)
    UAnimSequence* walkSeq = MakeLinearRootWalkClip(1.0f, FVector(150.0, 0.0, 0.0), 0.0, true, skel, 25.0);
    // Clip C: Fast Sprint (+450 cm/s along +X)
    UAnimSequence* runSeq = MakeLinearRootWalkClip(1.0f, FVector(450.0, 0.0, 0.0), 0.0, true, skel, 55.0);
    // Clip D: Strafe Right (+150 cm/s along +Y)
    UAnimSequence* strafeSeq = MakeLinearRootWalkClip(1.0f, FVector(0.0, 150.0, 0.0), 0.0, true, skel, 10.0);

    ooovio::Uuid7 idleId = ooovio::Uuid7::New();
    ooovio::Uuid7 walkId = ooovio::Uuid7::New();
    ooovio::Uuid7 runId = ooovio::Uuid7::New();
    ooovio::Uuid7 strafeId = ooovio::Uuid7::New();

    UVioMotionMatcher* matcher = NewObject<UVioMotionMatcher>();
    matcher->AddClip(idleId, idleSeq, skel, 7, 10, 0, 20.0f);
    matcher->AddClip(walkId, walkSeq, skel, 7, 10, 0, 20.0f);
    matcher->AddClip(runId, runSeq, skel, 7, 10, 0, 20.0f);
    matcher->AddClip(strafeId, strafeSeq, skel, 7, 10, 0, 20.0f);
    matcher->BuildDatabase();

    CHECK(matcher->IsBuilt());
    CHECK(matcher->GetFrameCount() > 40);

    // Query for Sprint (+450 cm/s forward trajectory)
    FVioMotionFeature sprintQuery;
    sprintQuery.LeftFootPos = FVector(0.0, -10.0, 0.0);
    sprintQuery.RightFootPos = FVector(0.0, 10.0, 0.0);
    sprintQuery.HipVel = FVector(450.0, 0.0, 0.0);
    sprintQuery.TrajectoryPos[0] = FVector2D(90.0, 0.0);
    sprintQuery.TrajectoryPos[1] = FVector2D(180.0, 0.0);
    sprintQuery.TrajectoryPos[2] = FVector2D(270.0, 0.0);

    FVioMotionMatchResult resSprint = matcher->SearchBestPose(sprintQuery, ooovio::Uuid7::Nil(), 0.0f);
    CHECK(resSprint.Valid);
    CHECK(resSprint.ClipId == runId);

    // Query for Strafe Right (+150 cm/s along +Y)
    FVioMotionFeature strafeQuery;
    strafeQuery.LeftFootPos = FVector(0.0, -10.0, 0.0);
    strafeQuery.RightFootPos = FVector(0.0, 10.0, 0.0);
    strafeQuery.HipVel = FVector(0.0, 150.0, 0.0);
    strafeQuery.TrajectoryPos[0] = FVector2D(0.0, 30.0);
    strafeQuery.TrajectoryPos[1] = FVector2D(0.0, 60.0);
    strafeQuery.TrajectoryPos[2] = FVector2D(0.0, 90.0);

    FVioMotionMatchResult resStrafe = matcher->SearchBestPose(strafeQuery, ooovio::Uuid7::Nil(), 0.0f);
    CHECK(resStrafe.Valid);
    CHECK(resStrafe.ClipId == strafeId);

    // Continuation bias lowers cost when staying on the current clip near current time
    FVioMotionMatchResult resNoBias = matcher->SearchBestPose(resSprint.Valid ? sprintQuery : strafeQuery,
                                                              ooovio::Uuid7::Nil(), 0.0f, 1.0f);
    FVioMotionMatchResult resWithBias = matcher->SearchBestPose(sprintQuery, runId, resSprint.Time, 0.75f);
    CHECK(resWithBias.ClipId == runId);
    CHECK(resWithBias.Cost < resNoBias.Cost);

    delete matcher;
    delete idleSeq;
    delete walkSeq;
    delete runSeq;
    delete strafeSeq;
}

// ============================================================================
// Test 8: IK Retargeter (Cross-Height Hip Ratio + Chain Remap + Two-Bone IK)
// ============================================================================

OOOVIO_TEST(anim_ext_ik_retargeter) {
    // Source character: 1.0x height (pelvis at Z=90, legs 45+45=90)
    FReferenceSkeleton srcSkel = MakeHumanoidSkeleton(1.0);
    // Destination character: 1.5x taller giant (pelvis at Z=135, legs 67.5+67.5=135)
    FReferenceSkeleton dstSkel = MakeHumanoidSkeleton(1.5);

    UVioIKRetargeter* retargeter = NewObject<UVioIKRetargeter>();
    retargeter->SetRootBones(1, 1); // Pelvis -> Pelvis

    ooovio::Uuid7 spineChain = retargeter->AddRetargetChain({2, 3, 4}, {2, 3, 4}, false);
    ooovio::Uuid7 leftLegChain = retargeter->AddRetargetChain({5, 6, 7}, {5, 6, 7}, true, FVector(1.0, 0.0, 0.0));
    CHECK(spineChain.IsValid());
    CHECK(leftLegChain.IsValid());
    CHECK(retargeter->FindChain(leftLegChain) != nullptr);

    // Pose source: drop pelvis -10 cm, bend spine +25 deg, bend left knee so foot lifts forward & up
    TArray<FTransform> srcPose = srcSkel.GetRefBonePose();
    srcPose[1].Translation.Z -= 10.0; // Pelvis Z: 90 -> 80
    srcPose[2].Rotation = FQuat(FVector::RightVector, FMath::DegreesToRadians(25.0));
    srcPose[5].Rotation = FQuat(FVector::RightVector, FMath::DegreesToRadians(-35.0)); // Thigh forward
    srcPose[6].Rotation = FQuat(FVector::RightVector, FMath::DegreesToRadians(70.0));  // Knee bent

    TArray<FTransform> dstPose;
    retargeter->RetargetPose(srcSkel, srcPose, dstSkel, dstPose);
    CHECK_EQ(dstPose.Num(), dstSkel.GetNum());

    TArray<FTransform> srcCS = ComputeTestCSPose(srcSkel, srcPose);
    TArray<FTransform> dstCS = ComputeTestCSPose(dstSkel, dstPose);

    // 1. Hip height ratio normalized: -10 * 1.5 = -15 -> Pelvis Z = 135 - 15 = 120
    CHECK_NEAR(dstCS[1].Translation.Z, 120.0, 1e-3);

    // 2. Spine rotation remapped accurately
    CHECK(dstCS[2].Rotation.RotateVector(FVector::UpVector).Equals(
          srcCS[2].Rotation.RotateVector(FVector::UpVector), 1e-3));

    // 3. Two-Bone IK preserves scaled limb end-effector reach (1.5x limb length ratio)
    FVector srcLegVec = srcCS[7].Translation - srcCS[5].Translation;
    FVector dstLegVec = dstCS[7].Translation - dstCS[5].Translation;
    CHECK(dstLegVec.Equals(srcLegVec * 1.5, 1e-2));

    // Verify knee bent in positive +X pole direction
    CHECK(dstCS[6].Translation.X > dstCS[5].Translation.X);

    delete retargeter;
}

// ============================================================================
// Test 9: Physical Animation Component (Ragdoll Drop, PD Drive & Blending)
// ============================================================================

OOOVIO_TEST(anim_ext_physical_animation_ragdoll_and_blend) {
    USkeletalMesh* skelMesh = NewObject<USkeletalMesh>();
    skelMesh->RefSkeleton = MakeHumanoidSkeleton(1.0);

    USkeletalMeshComponent* meshComp = NewObject<USkeletalMeshComponent>();
    meshComp->SetSkeletalMesh(skelMesh);
    meshComp->SetWorldLocation(FVector(0.0, 0.0, 200.0));
    meshComp->RefreshBoneTransforms();

    ooovio::VioArticulatedWorld physWorld;
    physWorld.Gravity = FVector(0.0, 0.0, -980.0);

    UVioPhysicalAnimationComponent* physAnim = NewObject<UVioPhysicalAnimationComponent>();
    physAnim->InitializeRagdoll(meshComp, physWorld, 5.0f);
    CHECK(physAnim->IsInitialized());
    CHECK_EQ(physWorld.BodyCount(), static_cast<size_t>(skelMesh->RefSkeleton.GetNum()));
    CHECK(physAnim->GetJointIds().Num() == skelMesh->RefSkeleton.GetNum() - 1);
    CHECK(physAnim->GetBodyIdForBone(1).IsValid());

    const double initialPelvisWorldZ = meshComp->GetBoneTransform(1).Translation.Z;
    CHECK_NEAR(initialPelvisWorldZ, 290.0, 1e-3);

    // 9a. Full ragdoll (Weight = 1.0): bodies drop freely under gravity and write back into mesh
    physAnim->SetPhysicsBlendWeight(1.0f);
    for (int32 step = 0; step < 30; ++step) {
        physAnim->TickPhysicalAnimation(1.0f / 60.0f, physWorld);
    }
    const double ragdollPelvisWorldZ = meshComp->GetBoneTransform(1).Translation.Z;
    CHECK(ragdollPelvisWorldZ < initialPelvisWorldZ - 40.0);

    // Verify mesh bone matches physics body transform at full ragdoll weight
    const ooovio::FVioArticulatedBody* pelvisBody = physWorld.FindBody(physAnim->GetBodyIdForBone(1));
    CHECK(pelvisBody != nullptr);
    CHECK_NEAR(ragdollPelvisWorldZ, pelvisBody->position.Z, 1e-2);

    // 9b. Partial ragdoll + PD drive test: reset pose, keep Root+Pelvis kinematic, simulate Spine & above
    meshComp->BoneSpaceTransforms = skelMesh->RefSkeleton.GetRefBonePose();
    meshComp->RefreshBoneTransforms();
    physAnim->InitializeRagdoll(meshComp, physWorld, 5.0f);
    physAnim->SetSimulatedBelowBone(0, false); // Kinematic everything first
    physAnim->SetSimulatedBelowBone(2, true);  // Simulate Spine (2), Chest (3), Head (4) only
    CHECK(!physAnim->IsBoneSimulated(1));
    CHECK(physAnim->IsBoneSimulated(2));
    CHECK(physAnim->IsBoneSimulated(4));

    // Zero blend weight keeps mesh strictly at animated pose even under external impulse
    physAnim->SetPhysicsBlendWeight(0.0f);
    const FVector animHeadPos = meshComp->GetBoneTransform(4).Translation;
    physWorld.ApplyImpulse(physAnim->GetBodyIdForBone(4), FVector(400.0, 0.0, 0.0));
    for (int32 step = 0; step < 10; ++step) {
        meshComp->BoneSpaceTransforms = skelMesh->RefSkeleton.GetRefBonePose();
        physAnim->TickPhysicalAnimation(1.0f / 60.0f, physWorld);
    }
    CHECK(meshComp->GetBoneTransform(4).Translation.Equals(animHeadPos, 1e-3));

    // Partial blend weight (0.5): hit reaction deflects simulated upper body while non-simulated pelvis stays pinned
    meshComp->BoneSpaceTransforms = skelMesh->RefSkeleton.GetRefBonePose();
    meshComp->RefreshBoneTransforms();
    physAnim->InitializeRagdoll(meshComp, physWorld, 5.0f);
    physAnim->SetSimulatedBelowBone(0, false);
    physAnim->SetSimulatedBelowBone(2, true);
    physAnim->SetPhysicsBlendWeight(0.5f);
    physWorld.ApplyImpulse(physAnim->GetBodyIdForBone(4), FVector(600.0, 0.0, 0.0));
    for (int32 step = 0; step < 10; ++step) {
        meshComp->BoneSpaceTransforms = skelMesh->RefSkeleton.GetRefBonePose();
        physAnim->TickPhysicalAnimation(1.0f / 60.0f, physWorld);
    }
    const double blendedPelvisZ = meshComp->GetBoneTransform(1).Translation.Z;
    const FVector blendedHeadPos = meshComp->GetBoneTransform(4).Translation;
    CHECK_NEAR(blendedPelvisZ, initialPelvisWorldZ, 1e-3); // Non-simulated pelvis remains pinned
    CHECK(blendedHeadPos.X > animHeadPos.X + 0.5);         // Simulated head visibly reacts to impulse
    const ooovio::FVioArticulatedBody* headBody = physWorld.FindBody(physAnim->GetBodyIdForBone(4));
    CHECK(headBody != nullptr);
    CHECK(blendedHeadPos.X < headBody->position.X + 1e-2); // 0.5 blend sits between animated & physics body

    delete physAnim;
    delete meshComp;
    delete skelMesh;
}
