#include "test_framework.h"
#include "ooovio/acl_decoder.h"
#include "ooovio/material_compiler.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uuid7.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/ProjectileMovementComponent.h"
#include "ue/Components/SphereComponent.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/BehaviorTree/BehaviorTreeTypes.h"
#include "ue/Misc/Paths.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(ACL_BitExactMultiSegmentDropWConstantDefaultRoundTrip) {
    using namespace ooovio;

    // Build a 12-bone, 45-sample animation mixing default, constant, and multi-segment animated tracks
    auto* src = NewObject<UAnimSequence>(nullptr, TEXT("TestAclSrc"));
    src->SequenceLength = 1.5f;
    const int32 num_samples = 45;
    std::vector<std::string> bone_names;

    for (int b = 0; b < 12; ++b) {
        FRawAnimSequenceTrack tr;
        std::string bn = "bone_" + std::to_string(b);
        bone_names.push_back(bn);
        tr.BoneName = FName(bn.c_str());

        for (int s = 0; s < num_samples; ++s) {
            const double u = static_cast<double>(s) / static_cast<double>(num_samples - 1);
            if (b < 3) {
                // Default tracks (identity rot, zero pos, unit scale)
                tr.RotKeys.Add(FQuat::Identity);
                tr.PosKeys.Add(FVector::ZeroVector);
                tr.ScaleKeys.Add(FVector(1.0, 1.0, 1.0));
            } else if (b < 6) {
                // Constant non-default tracks
                tr.RotKeys.Add(FRotator(15.0 * b, -20.0 * b, 10.0).Quaternion().GetNormalized());
                tr.PosKeys.Add(FVector(10.0 * b, -5.0 * b, 25.0));
                tr.ScaleKeys.Add(FVector(1.0, 1.0, 1.0));
            } else {
                // Animated tracks across multiple segments with non-trivial swing + translation + scale
                const double ang_p = std::sin(u * 6.2831853 + b) * 42.0;
                const double ang_y = std::cos(u * 3.1415926 + b * 0.5) * 35.0;
                const double ang_r = std::sin(u * 4.0 + b) * 18.0;
                tr.RotKeys.Add(FRotator(ang_p, ang_y, ang_r).Quaternion().GetNormalized());
                tr.PosKeys.Add(FVector(std::sin(u * 6.2831853) * 18.0 + b * 2.0,
                                       std::cos(u * 6.2831853) * 12.0,
                                       90.0 + std::sin(u * 3.1415926) * 8.0));
                const double sc = (b == 11) ? (1.0 + 0.15 * std::sin(u * 6.2831853)) : 1.0;
                tr.ScaleKeys.Add(FVector(sc, sc, sc));
            }
        }
        src->BoneTracks.Add(std::move(tr));
    }

    auto verifyFormat = [&](EAclRotationFormat fmt, uint8_t br_idx, double min_quat_dot, double max_pos_err) {
        std::vector<uint8_t> blob;
        CHECK(EncodeAclCompressedTracks(*src, fmt, br_idx, 16u, blob));
        CHECK(blob.size() > 64u);

        auto* dst = NewObject<UAnimSequence>(nullptr, TEXT("TestAclDst"));
        FAclDecodeStats stats{};
        std::string err;
        CHECK(DecodeAclCompressedTracks(blob.data(), blob.size(), bone_names, dst, &stats, &err));
        CHECK_EQ(stats.num_tracks, 12u);
        CHECK_EQ(stats.num_samples, static_cast<uint32_t>(num_samples));
        CHECK_EQ(stats.num_segments, 3u);
        CHECK(stats.default_subtracks >= 9u);
        CHECK(stats.constant_subtracks >= 6u);
        CHECK(stats.animated_subtracks >= 12u);
        CHECK(stats.has_scale);
        CHECK_EQ(dst->BoneTracks.Num(), 12);

        for (int b = 0; b < 12; ++b) {
            CHECK(dst->BoneTracks[b].BoneName == FName(bone_names[static_cast<size_t>(b)].c_str()));
            CHECK_EQ(dst->BoneTracks[b].RotKeys.Num(), num_samples);
            CHECK_EQ(dst->BoneTracks[b].PosKeys.Num(), num_samples);
            for (int s = 0; s < num_samples; ++s) {
                const FQuat& qa = src->BoneTracks[b].RotKeys[s];
                const FQuat& qb = dst->BoneTracks[b].RotKeys[s];
                const double qdot = std::fabs(qa.X * qb.X + qa.Y * qb.Y + qa.Z * qb.Z + qa.W * qb.W);
                CHECK(qdot >= min_quat_dot);
                const double perr = (src->BoneTracks[b].PosKeys[s] - dst->BoneTracks[b].PosKeys[s]).Size();
                CHECK(perr <= max_pos_err);
                const double serr = (src->BoneTracks[b].ScaleKeys[s] - dst->BoneTracks[b].ScaleKeys[s]).Size();
                CHECK(serr <= 0.01);
            }
        }

        // Also test ScanAndDecodeEmbeddedAcl inside a padded synthetic UE5 export buffer
        std::vector<uint8_t> padded(36u, 0xCCu);
        padded.insert(padded.end(), blob.begin(), blob.end());
        padded.insert(padded.end(), 24u, 0xDDu);
        auto* scanned = NewObject<UAnimSequence>(nullptr, TEXT("TestAclScanned"));
        FAclDecodeStats sstats{};
        CHECK(ScanAndDecodeEmbeddedAcl(padded.data(), padded.size(), bone_names, scanned, &sstats));
        CHECK_EQ(scanned->BoneTracks.Num(), 12);
        CHECK_EQ(sstats.num_segments, 3u);
    };

    // Drop-W variable 8-bit, 12-bit, 16-bit and Full 4-component 16-bit
    verifyFormat(EAclRotationFormat::QuatDropWVariable, 6u,  0.995, 0.25); // 8-bit
    verifyFormat(EAclRotationFormat::QuatDropWVariable, 10u, 0.9995, 0.03); // 12-bit
    verifyFormat(EAclRotationFormat::QuatDropWVariable, 14u, 0.9999, 0.01); // 16-bit
    verifyFormat(EAclRotationFormat::QuatFullVariable,  14u, 0.9999, 0.01); // 16-bit full quat
}

OOOVIO_TEST(ACL_RealActionRoguelikeAndCropoutAnimSequenceExtraction) {
    using namespace ooovio;
    const FString prev_proj = FPaths::ProjectDir();

    const fs::path ar_root = ooovio_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));

        const fs::path atk_path = ar_root / "Content/ControlRig/Characters/Mannequins/Animations/Gideon/Primary_Attack_A_Medium.uasset";
        UAnimSequence* atk = nullptr;
        CHECK(ExtractUAssetAnimSequence(atk_path.string(), atk));
        CHECK(atk != nullptr);
        std::printf("  [AR Anim] Primary_Attack_A_Medium: len=%.3fs tracks=%d\n",
                    atk->SequenceLength, atk->BoneTracks.Num());
        CHECK(atk->BoneTracks.Num() >= 15);

        // Verify multi-keyframe animation exists and inspect pelvis + upperarm_r values against SKM_Manny ref pose
        int multi_key_tracks = 0;
        for (const auto& tr : atk->BoneTracks) {
            if (tr.RotKeys.Num() >= 10 || tr.PosKeys.Num() >= 10) multi_key_tracks++;
            if (tr.BoneName == FName("pelvis") || tr.BoneName == FName("upperarm_r") || tr.BoneName == FName("hand_r")) {
                FVector p0 = tr.PosKeys.IsEmpty() ? FVector::ZeroVector : tr.PosKeys[0];
                FVector pm = tr.PosKeys.IsEmpty() ? FVector::ZeroVector : tr.PosKeys[tr.PosKeys.Num() / 2];
                FRotator r0 = tr.RotKeys.IsEmpty() ? FRotator::ZeroRotator : tr.RotKeys[0].Rotator();
                FRotator rm = tr.RotKeys.IsEmpty() ? FRotator::ZeroRotator : tr.RotKeys[tr.RotKeys.Num() / 2].Rotator();
                std::printf("    bone=%s keys=%d pos0=(%.1f,%.1f,%.1f) posMid=(%.1f,%.1f,%.1f) rot0=(%.1f,%.1f,%.1f) rotMid=(%.1f,%.1f,%.1f)\n",
                            *tr.BoneName.ToString(), tr.RotKeys.Num(),
                            p0.X, p0.Y, p0.Z, pm.X, pm.Y, pm.Z,
                            r0.Pitch, r0.Yaw, r0.Roll, rm.Pitch, rm.Yaw, rm.Roll);
            }
        }
        CHECK(multi_key_tracks >= 10);

        // Also check Paragon Minion Fire_A.uasset
        const fs::path fire_path = ar_root / "Content/ParagonMinions/Characters/Minions/Down_Minions/Animations/Ranged/Fire_A.uasset";
        UAnimSequence* fire = nullptr;
        CHECK(ExtractUAssetAnimSequence(fire_path.string(), fire));
        CHECK(fire != nullptr);
        std::printf("  [AR Anim] Minion Fire_A: len=%.3fs tracks=%d\n",
                    fire->SequenceLength, fire->BoneTracks.Num());
        CHECK(fire->BoneTracks.Num() >= 10);

        // Check SKM_Manny ref pose pelvis for coordinate-space comparison
        if (auto* manny = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ControlRig/Characters/Mannequins/Meshes/SKM_Manny"))) {
            int32 pbi = manny->RefSkeleton.FindBoneIndex(FName("pelvis"));
            if (pbi != INDEX_NONE) {
                const FTransform& rp = manny->RefSkeleton.RefBonePose[pbi];
                std::printf("    SKM_Manny ref pelvis: pos=(%.1f,%.1f,%.1f) rot=(%.1f,%.1f,%.1f)\n",
                            rp.Translation.X, rp.Translation.Y, rp.Translation.Z,
                            rp.Rotation.Rotator().Pitch, rp.Rotation.Rotator().Yaw, rp.Rotation.Rotator().Roll);
            }
            TArray<FTransform> pose;
            atk->EvaluatePose(atk->SequenceLength * 0.5f, manny->RefSkeleton, pose);
            CHECK_EQ(pose.Num(), manny->RefSkeleton.GetNum());
            for (const auto& xf : pose) {
                CHECK(std::isfinite(xf.Translation.X) && std::isfinite(xf.Rotation.W));
            }
        }
    }

    const fs::path cropout_root = ooovio_test::CropoutRoot();
    if (fs::is_directory(cropout_root / "Content")) {
        FPaths::SetProjectDir(FString(cropout_root.string()));
        const fs::path bld_path = cropout_root / "Content/Characters/Animations/A_Building.uasset";
        UAnimSequence* bld = nullptr;
        CHECK(ExtractUAssetAnimSequence(bld_path.string(), bld));
        CHECK(bld != nullptr);
        std::printf("  [Cropout Anim] A_Building: len=%.3fs tracks=%d\n",
                    bld->SequenceLength, bld->BoneTracks.Num());
    }

    FPaths::SetProjectDir(prev_proj);
}

OOOVIO_TEST(ARGameplay_BehaviorTreeCapsuleCollisionDamageAndKillCorpse) {
    using namespace ooovio;

    auto world = std::make_unique<UWorld>();

    // 1. Spawn a target ACharacter and verify UCapsuleComponent registers in UWorld::Collision
    auto* target = world->SpawnActor<ACharacter>(FVector(300.0, 0.0, 92.0), FRotator::ZeroRotator);
    CHECK(target != nullptr);
    CHECK(target->GetCapsuleComponent() != nullptr);
    CHECK(target->GetCapsuleComponent()->CollisionBodyId.IsValid());

    // 2. Verify lazy GetAnimInstance() never returns null (safe for hit-react + corpse AddPoseSnapshot)
    UAnimInstance* anim_inst = target->GetMesh()->GetAnimInstance();
    CHECK(anim_inst != nullptr);
    CHECK(!anim_inst->IsSlotActive(FName("DefaultSlot")));
    FPoseSnapshot& snap = anim_inst->AddPoseSnapshot(FName("RagdollPose"));
    target->GetMesh()->SnapshotPose(snap);
    CHECK(snap.bIsValid);

    // 3. Fire a projectile with UProjectileMovementComponent directly into the character capsule
    auto* proj = world->SpawnActor<AActor>(FVector(0.0, 0.0, 92.0), FRotator::ZeroRotator);
    auto* sphere = NewObject<USphereComponent>(proj, TEXT("SphereComp"));
    sphere->InitSphereRadius(20.0f);
    proj->SetRootComponent(sphere);
    sphere->SetWorldLocation(FVector(0.0, 0.0, 92.0));
    sphere->RegisterComponent();

    auto* move = NewObject<UProjectileMovementComponent>(proj, TEXT("MoveComp"));
    move->OwnerPrivate = proj;
    move->InitialSpeed = 3000.0f;
    move->ProjectileGravityScale = 0.0f;
    move->SetUpdatedComponent(sphere);
    proj->OwnedComponents.Add(move);
    move->RegisterComponent();
    move->InitializeComponent();

    bool overlap_hit_target = false;
    int overlap_hits = 0;
    AActor* overlapped_actor = nullptr;
    sphere->OnComponentBeginOverlap.AddLambda(
        [&](UPrimitiveComponent*, AActor* OtherActor, UPrimitiveComponent*, int32, bool, const FHitResult&) {
            if (OtherActor == target) {
                overlap_hit_target = true;
                overlap_hits++;
                overlapped_actor = OtherActor;
            }
        });

    for (int i = 0; i < 15 && !overlap_hit_target; ++i) {
        world->Tick(1.0f / 60.0f);
    }
    CHECK(overlap_hit_target);
    CHECK(overlapped_actor == target);

    // 3b. Simulate ReleaseToPool dormancy: pooled/hidden projectile must NOT tick movement or re-overlap
    proj->SetActorHiddenInGame(true);
    proj->SetActorEnableCollision(false);
    move->ProjectileGravityScale = 1.0f;
    const FVector pooled_loc = proj->GetActorLocation();
    const int hits_before_pool = overlap_hits;
    for (int i = 0; i < 10; ++i) {
        world->Tick(1.0f / 60.0f);
    }
    CHECK_EQ(overlap_hits, hits_before_pool);
    CHECK((proj->GetActorLocation() - pooled_loc).Size() < 1e-3);

    // 3c. Simulate Destroy() dormancy (when actor pooling is disabled): destroyed projectile must NOT tick or re-overlap
    proj->SetActorHiddenInGame(false);
    proj->SetActorEnableCollision(true);
    proj->Destroy();
    CHECK(proj->IsActorBeingDestroyed());
    for (int i = 0; i < 10; ++i) {
        world->Tick(1.0f / 60.0f);
    }
    CHECK_EQ(overlap_hits, hits_before_pool);
    CHECK((proj->GetActorLocation() - pooled_loc).Size() < 1e-3);

    // 4. Verify disabling capsule collision (as in ARogueAICharacter::HandleKilled) removes blocking hits on target
    target->GetCapsuleComponent()->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    FCollisionQueryParams post_kill_params;
    post_kill_params.AddIgnoredActor(proj);
    FHitResult post_kill_hit;
    CHECK(!world->LineTraceSingleByChannel(post_kill_hit, FVector(0.0, 0.0, 92.0), FVector(500.0, 0.0, 92.0), ECC_Visibility, post_kill_params));

    // 5. Verify real ActionRoguelike MinionRangedBT.uasset loads as a live executable UBehaviorTree
    //    and MinionRangedBP.uasset extracts Minion_Lane_Ranged_Dawn from SkeletalMeshComponentBudgeted
    const FString prev_proj = FPaths::ProjectDir();
    const fs::path ar_root = ooovio_test::ActionRoguelikeRoot();
    if (fs::is_directory(ar_root / "Content")) {
        FPaths::SetProjectDir(FString(ar_root.string()));
        auto* bt = LoadObject<UBehaviorTree>(nullptr, TEXT("/Game/ActionRoguelike/AI/MinionRangedBT.MinionRangedBT"));
        CHECK(bt != nullptr);
        CHECK(bt->GetRootNode() != nullptr);

        ParsedBlueprintInfo minion_bp;
        CHECK(InspectBlueprintAsset("/Game/ActionRoguelike/AI/MinionRangedBP", minion_bp));
        bool found_minion_mesh = false;
        for (const auto& [k, tpl] : minion_bp.component_templates) {
            if (tpl.skeletal_mesh_path.find("Minion_Lane_Ranged_Dawn") != std::string::npos) {
                found_minion_mesh = true;
                break;
            }
        }
        CHECK(found_minion_mesh);

        // Verify M_SimpleLaneMinion compiles with UE default Power exponent (2.0f) and HueShift feeding BaseColor
        ParsedUAsset mat_parsed;
        const fs::path mat_path = ar_root / "Content/ParagonMinions/Characters/Minions/Down_Minions/Materials/M_SimpleLaneMinion.uasset";
        CHECK(LoadUAssetFile(mat_path.string(), mat_parsed, true, nullptr));
        CHECK(mat_parsed.has_material && mat_parsed.material.has_expression_graph);
        FCompiledMaterialShader compiled = CompileMaterialGraph(mat_parsed.material.graph, EShaderTargetLang::MetalMSL);
        CHECK(compiled.ok);
        CHECK(compiled.source.find("), 0.0f)") == std::string::npos);
        const size_t samp_pos = compiled.source.find("albedo_tex.sample(mat_sampler");
        const size_t call_pos = compiled.source.find("CustomNode_0(v0.xyz, float3(v1, v1, v1)");
        CHECK(samp_pos != std::string::npos);
        CHECK(call_pos != std::string::npos);
        CHECK(samp_pos < call_pos);
    }
    FPaths::SetProjectDir(prev_proj);
}
