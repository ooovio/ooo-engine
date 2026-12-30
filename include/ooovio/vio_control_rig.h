#pragma once

#include "CoreMinimal.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "ooovio/uuid7.h"

#include <unordered_map>
#include <vector>

// ============================================================================
// Procedural Rig Solver & Control Rig VM (UUIDv7-keyed DAG Execution)
// ============================================================================

struct FVioAimConstraint {
    ooovio::Uuid7 ConstraintId;
    int32 BoneIndex = INDEX_NONE;
    FVector AimAxis = FVector::ForwardVector;
    FVector UpAxis = FVector::UpVector;
    FVector TargetLocation = FVector::ZeroVector;
    bool bTargetInWorldSpace = false;
    float Weight = 1.0f;
    bool bMaintainChildOffsets = true;

    FVioAimConstraint() : ConstraintId(ooovio::Uuid7::New()) {}
};

struct FVioFootGroundConstraint {
    ooovio::Uuid7 ConstraintId;
    int32 ThighBoneIndex = INDEX_NONE;
    int32 ShinBoneIndex = INDEX_NONE;
    int32 FootBoneIndex = INDEX_NONE;
    FVector PoleVector = FVector::ForwardVector;
    double TraceUpCm = 60.0;
    double TraceDownCm = 120.0;
    double FootHeightOffsetCm = 0.0;
    float Weight = 1.0f;
    ECollisionChannel TraceChannel = ECC_WorldStatic;

    // Last evaluation diagnostics
    bool bLastTraceHit = false;
    FVector LastGroundPointWorld = FVector::ZeroVector;
    FVector LastGroundNormalWorld = FVector::UpVector;

    FVioFootGroundConstraint() : ConstraintId(ooovio::Uuid7::New()) {}
};

struct FVioBoneSpring {
    ooovio::Uuid7 SpringId;
    int32 BoneIndex = INDEX_NONE;
    float Stiffness = 120.0f;
    float Damping = 14.0f;
    float Mass = 1.0f;
    FVector Gravity = FVector(0.0, 0.0, -980.0);
    double MaxDisplacementCm = 50.0;

    bool bInitialized = false;
    FVector CurrentPosition = FVector::ZeroVector;
    FVector Velocity = FVector::ZeroVector;

    FVioBoneSpring() : SpringId(ooovio::Uuid7::New()) {}
};

enum class EVioRigNodeType : uint8 {
    ModifyTransform = 0,
    TwoBoneIK = 1,
    AimConstraint = 2,
    FABRIK = 3,
    SpringInterpolate = 4,
    SlopePelvisAlign = 5,
    TransformLerp = 6,
    OrientationWarp = 7,
    StrideWarp = 8,
    FullBodyIK = 9
};

namespace ooovio {

// ============================================================================
// Motion-Warping Locomotion Nodes & Full-Body IK Solver
// ============================================================================

struct FVioOrientationWarpingNode {
    Uuid7 node_id = Uuid7::New();
    int32 pelvis_bone = INDEX_NONE;
    std::vector<int32> spine_bones;
    float locomotion_angle_deg = 0.0f;
    float max_warp_deg = 60.0f;
    float alpha = 1.0f;
    float last_applied_warp_deg = 0.0f;

    void Evaluate(const FReferenceSkeleton& ref_skel, TArray<FTransform>& in_out_local_pose);
};

struct FVioStrideWarpingNode {
    Uuid7 node_id = Uuid7::New();
    int32 pelvis_bone = INDEX_NONE;
    int32 left_thigh = INDEX_NONE;
    int32 left_calf = INDEX_NONE;
    int32 left_foot = INDEX_NONE;
    int32 right_thigh = INDEX_NONE;
    int32 right_calf = INDEX_NONE;
    int32 right_foot = INDEX_NONE;
    float actual_speed_cm_s = 0.0f;
    float anim_speed_cm_s = 300.0f;
    FVector stride_dir_cs = FVector(1.0, 0.0, 0.0);
    float min_scale = 0.35f;
    float max_scale = 1.65f;
    float alpha = 1.0f;
    float last_stride_scale = 1.0f;

    void Evaluate(const FReferenceSkeleton& ref_skel, TArray<FTransform>& in_out_cs_pose);
};

struct FVioPredictiveFootLockSolver {
    Uuid7 solver_id = Uuid7::New();
    bool left_locked = false;
    bool right_locked = false;
    FVector left_lock_world = FVector::ZeroVector;
    FVector right_lock_world = FVector::ZeroVector;
    FVector left_normal_world = FVector::UpVector;
    FVector right_normal_world = FVector::UpVector;
    float left_lock_alpha = 0.0f;
    float right_lock_alpha = 0.0f;
    double max_slide_error_cm = 0.0;

    // Velocity tracking across frames
    bool has_prev_frame = false;
    FVector prev_left_foot_world = FVector::ZeroVector;
    FVector prev_right_foot_world = FVector::ZeroVector;

    void Reset();

    bool Evaluate(UWorld* world,
                  const FTransform& comp_to_world,
                  const FReferenceSkeleton& ref_skel,
                  TArray<FTransform>& in_out_cs_pose,
                  int32 pelvis_bone,
                  int32 l_thigh, int32 l_calf, int32 l_foot,
                  int32 r_thigh, int32 r_calf, int32 r_foot,
                  float dt,
                  double plant_height_thresh_cm = 8.0,
                  double release_speed_cm_s = 120.0);
};

struct FVioFbikEffector {
    Uuid7 effector_id = Uuid7::New();
    int32 bone_index = INDEX_NONE;
    FVector target_cs = FVector::ZeroVector;
    FQuat target_rot_cs = FQuat::Identity;
    float pos_weight = 1.0f;
    float rot_weight = 0.0f;
    bool use_rotation = false;
};

struct FVioFbikResult {
    int iterations = 0;
    double max_position_error_cm = 0.0;
    FVector pelvis_shift_cs = FVector::ZeroVector;
};

class FVioFullBodyIKSolver {
public:
    Uuid7 solver_id = Uuid7::New();

    FVioFbikResult Solve(const FReferenceSkeleton& ref_skel,
                         TArray<FTransform>& in_out_cs_pose,
                         const std::vector<FVioFbikEffector>& effectors,
                         int32 pelvis_bone = 0,
                         int max_iterations = 16,
                         double damping = 0.15,
                         double tolerance_cm = 0.25) const;
};

} // namespace ooovio

using ooovio::FVioOrientationWarpingNode;
using ooovio::FVioStrideWarpingNode;
using ooovio::FVioPredictiveFootLockSolver;
using ooovio::FVioFbikEffector;
using ooovio::FVioFbikResult;
using ooovio::FVioFullBodyIKSolver;

enum class EVioRigTransformMode : uint8 {
    Override = 0,
    AdditiveLocal = 1,
    AdditiveGlobal = 2
};

struct FVioRigNode {
    ooovio::Uuid7 NodeId;
    EVioRigNodeType Type = EVioRigNodeType::ModifyTransform;
    TArray<ooovio::Uuid7> DependencyNodeIds;
    bool bEnabled = true;
    float Weight = 1.0f;

    // ModifyTransform & AimConstraint & SpringInterpolate bone target
    int32 BoneIndex = INDEX_NONE;
    FTransform Transform = FTransform::Identity;
    EVioRigTransformMode TransformMode = EVioRigTransformMode::AdditiveGlobal;
    bool bPropagateToChildren = true;

    // TwoBoneIK parameters
    int32 RootBoneIndex = INDEX_NONE;
    int32 MidBoneIndex = INDEX_NONE;
    int32 EffectorBoneIndex = INDEX_NONE;
    FVector EffectorTarget = FVector::ZeroVector;
    FVector PoleVector = FVector::ForwardVector;
    bool bTargetInWorldSpace = false;

    // AimConstraint parameters
    FVector AimAxis = FVector::ForwardVector;
    FVector UpAxis = FVector::UpVector;
    FVector TargetLocation = FVector::ZeroVector;
    bool bMaintainChildOffsets = true;

    // FABRIK chain parameters (root -> tip)
    TArray<int32> ChainBoneIndices;
    int32 MaxIterations = 10;
    double PrecisionCm = 0.05;

    // SpringInterpolate parameters & runtime state
    float Stiffness = 120.0f;
    float Damping = 14.0f;
    float Mass = 1.0f;
    FVector Gravity = FVector(0.0, 0.0, -980.0);
    double MaxDisplacementCm = 50.0;
    bool bSpringInitialized = false;
    FVector SpringCurrentPosition = FVector::ZeroVector;
    FVector SpringVelocity = FVector::ZeroVector;

    // SlopePelvisAlign & TransformLerp parameters
    double SlopeTraceDistanceCm = 120.0;
    double SlopeMaxTiltDeg = 25.0;
    int32 SourceBoneIndexA = INDEX_NONE;
    int32 SourceBoneIndexB = INDEX_NONE;
    float LerpAlpha = 0.5f;

    // Motion-Warping & Full-Body IK node parameters
    ooovio::FVioOrientationWarpingNode OrientationWarp;
    ooovio::FVioStrideWarpingNode StrideWarp;
    ooovio::FVioFullBodyIKSolver FullBodyIK;
    std::vector<ooovio::FVioFbikEffector> FbikEffectors;
    int32 FbikPelvisBone = 0;
    int32 FbikMaxIterations = 16;
    double FbikDamping = 0.15;
    double FbikToleranceCm = 0.25;
    ooovio::FVioFbikResult LastFbikResult;

    FVioRigNode() : NodeId(ooovio::Uuid7::New()) {}
};

class UVioControlRig : public UObject {
    OOOVIO_DECLARE_CLASS(UVioControlRig, UObject, Engine)
public:
    ooovio::Uuid7 RigId;
    FTransform ComponentToWorld = FTransform::Identity;
    TArray<FVioAimConstraint> AimConstraints;
    TArray<FVioFootGroundConstraint> FootGroundConstraints;
    TArray<FVioBoneSpring> BoneSprings;
    TArray<FVioRigNode> Nodes;

    // Optional integrated Motion-Warping & Full-Body IK stages
    bool bEnableOrientationWarp = false;
    ooovio::FVioOrientationWarpingNode OrientationWarp;

    bool bEnableStrideWarp = false;
    ooovio::FVioStrideWarpingNode StrideWarp;

    bool bEnableFootLock = false;
    ooovio::FVioPredictiveFootLockSolver FootLock;
    int32 FootLockPelvisBone = INDEX_NONE;
    int32 FootLockLeftThigh = INDEX_NONE;
    int32 FootLockLeftCalf = INDEX_NONE;
    int32 FootLockLeftFoot = INDEX_NONE;
    int32 FootLockRightThigh = INDEX_NONE;
    int32 FootLockRightCalf = INDEX_NONE;
    int32 FootLockRightFoot = INDEX_NONE;
    double FootLockPlantHeightCm = 8.0;
    double FootLockReleaseSpeedCmS = 120.0;

    bool bEnableFullBodyIK = false;
    ooovio::FVioFullBodyIKSolver FullBodyIK;
    std::vector<ooovio::FVioFbikEffector> FullBodyIKEffectors;
    int32 FullBodyIKPelvisBone = 0;
    int32 FullBodyIKMaxIterations = 16;
    double FullBodyIKDamping = 0.15;
    double FullBodyIKToleranceCm = 0.25;
    ooovio::FVioFbikResult LastFullBodyIKResult;

    UVioControlRig() : RigId(ooovio::Uuid7::New()) {}

    // DAG Node Construction & Lookup (UUIDv7-keyed)
    ooovio::Uuid7 AddNode(const FVioRigNode& Node);
    ooovio::Uuid7 AddModifyTransformNode(int32 BoneIndex,
                                         const FTransform& Transform,
                                         EVioRigTransformMode Mode = EVioRigTransformMode::AdditiveGlobal,
                                         float Weight = 1.0f,
                                         bool bPropagateToChildren = true);
    ooovio::Uuid7 AddTwoBoneIKNode(int32 RootBoneIndex,
                                   int32 MidBoneIndex,
                                   int32 EffectorBoneIndex,
                                   const FVector& EffectorTarget,
                                   const FVector& PoleVector = FVector::ForwardVector,
                                   float Weight = 1.0f,
                                   bool bTargetInWorldSpace = false);
    ooovio::Uuid7 AddAimConstraintNode(int32 BoneIndex,
                                       const FVector& AimAxis,
                                       const FVector& TargetLocation,
                                       float Weight = 1.0f,
                                       bool bTargetInWorldSpace = false,
                                       bool bMaintainChildOffsets = true);
    ooovio::Uuid7 AddFabrikNode(const TArray<int32>& ChainBoneIndices,
                                const FVector& EffectorTarget,
                                int32 MaxIterations = 10,
                                double PrecisionCm = 0.05,
                                float Weight = 1.0f,
                                bool bTargetInWorldSpace = false);
    ooovio::Uuid7 AddSpringInterpolateNode(int32 BoneIndex,
                                           float Stiffness = 120.0f,
                                           float Damping = 14.0f,
                                           float Mass = 1.0f,
                                           const FVector& Gravity = FVector(0.0, 0.0, -980.0),
                                           double MaxDisplacementCm = 50.0,
                                           float Weight = 1.0f);
    ooovio::Uuid7 AddSlopePelvisAlignNode(int32 PelvisBoneIndex,
                                          double TraceDistanceCm = 120.0,
                                          double MaxTiltDeg = 25.0,
                                          float Weight = 1.0f);
    ooovio::Uuid7 AddTransformLerpNode(int32 TargetBoneIndex,
                                       int32 SourceBoneIndexA,
                                       int32 SourceBoneIndexB,
                                       float LerpAlpha = 0.5f,
                                       float Weight = 1.0f);
    ooovio::Uuid7 AddOrientationWarpNode(const ooovio::FVioOrientationWarpingNode& Node,
                                         float Weight = 1.0f);
    ooovio::Uuid7 AddStrideWarpNode(const ooovio::FVioStrideWarpingNode& Node,
                                    float Weight = 1.0f);
    ooovio::Uuid7 AddFullBodyIKNode(const std::vector<ooovio::FVioFbikEffector>& Effectors,
                                    int32 PelvisBone = 0,
                                    int32 MaxIterations = 16,
                                    double Damping = 0.15,
                                    double ToleranceCm = 0.25,
                                    float Weight = 1.0f);

    bool AddDependency(const ooovio::Uuid7& NodeId, const ooovio::Uuid7& DependsOnNodeId);
    FVioRigNode* FindNode(const ooovio::Uuid7& NodeId);
    const FVioRigNode* FindNode(const ooovio::Uuid7& NodeId) const;
    bool RemoveNode(const ooovio::Uuid7& NodeId);

    // Topologically sorts DAG nodes into deterministic execution order.
    // Returns false if a dependency cycle was detected (remaining nodes appended in declaration order).
    bool BuildExecutionOrder(std::vector<ooovio::Uuid7>& OutOrder) const;

    void ResetSpringStates();

    // Evaluates all constraint arrays and VM DAG nodes onto component-space bone poses.
    void Evaluate(const FReferenceSkeleton& RefSkeleton,
                  TArray<FTransform>& io_component_space,
                  UWorld* world = nullptr,
                  float dt = 0.0f);

    // Convenience overload when evaluating directly onto a TArray<FTransform> pose buffer.
    void EvaluatePose(TArray<FTransform>& io_component_space,
                      float dt = 0.0f,
                      const FReferenceSkeleton* RefSkeleton = nullptr,
                      UWorld* world = nullptr);
};

using FVioControlRig = UVioControlRig;
namespace ooovio {
using FVioControlRig = ::UVioControlRig;
} // namespace ooovio
