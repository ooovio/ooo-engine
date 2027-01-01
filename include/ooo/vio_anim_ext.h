#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimSequence.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/World.h"
#include "ooo/uuid7.h"
#include "ooo/vio_control_rig.h"
#include "ooo/vio_joints.h"

#include <array>
#include <functional>
#include <unordered_map>
#include <vector>

// ============================================================================
// 1. Animation Notifies & Notify States (UUIDv7-keyed, wrap-around safe)
// ============================================================================

#ifndef OOO_FANIMNOTIFYEVENT_DEFINED
#define OOO_FANIMNOTIFYEVENT_DEFINED 1
struct FAnimNotifyEvent {
    ooo::Uuid7 NotifyId;
    FName NotifyName = NAME_None;
    float TriggerTime = 0.0f;
    std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&)> Notify;

    FAnimNotifyEvent() : NotifyId(ooo::Uuid7::New()) {}
    FAnimNotifyEvent(float InTriggerTime,
                     std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&)> InCallback,
                     const ooo::Uuid7& InId = ooo::Uuid7::New())
        : NotifyId(InId.IsValid() ? InId : ooo::Uuid7::New())
        , TriggerTime(InTriggerTime)
        , Notify(std::move(InCallback)) {}
};
#endif

struct FAnimNotifyStateEvent {
    ooo::Uuid7 NotifyId;
    float TriggerTime = 0.0f;
    float Duration = 0.0f;
    bool bActive = false;

    std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&, float)> NotifyBegin;
    std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&, float)> NotifyTick;
    std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&)> NotifyEnd;

    FAnimNotifyStateEvent() : NotifyId(ooo::Uuid7::New()) {}
    FAnimNotifyStateEvent(float InTriggerTime,
                          float InDuration,
                          std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&, float)> InBegin,
                          std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&, float)> InTick,
                          std::function<void(USkeletalMeshComponent*, const ooo::Uuid7&)> InEnd,
                          const ooo::Uuid7& InId = ooo::Uuid7::New())
        : NotifyId(InId.IsValid() ? InId : ooo::Uuid7::New())
        , TriggerTime(InTriggerTime)
        , Duration(InDuration)
        , bActive(false)
        , NotifyBegin(std::move(InBegin))
        , NotifyTick(std::move(InTick))
        , NotifyEnd(std::move(InEnd)) {}
};

void DispatchAnimNotifies(const TArray<FAnimNotifyEvent>& Notifies,
                          TArray<FAnimNotifyStateEvent>& NotifyStates,
                          float PrevTime,
                          float CurTime,
                          float SeqLength,
                          bool bLooping,
                          USkeletalMeshComponent* Owner);

// Synthesizes a damped percussive/footstep/impact 48 kHz mono PCM burst and plays it via AudioEngine::PlayPCM3D
ooo::Uuid7 TriggerSpatialSoundNotify(const FVector& Location,
                                        float FreqHz = 220.0f,
                                        float DurationSec = 0.08f,
                                        float Volume = 0.6f,
                                        float AttenuationRadius = 2000.0f);

// ============================================================================
// 2. Animation Montage (Sections, Branching, Smooth Hermite Blend In/Out)
// ============================================================================

struct FMontageSection {
    ooo::Uuid7 SectionId;
    float StartTime = 0.0f;
    float EndTime = 0.0f;
    ooo::Uuid7 NextSectionId = ooo::Uuid7::Nil();
    bool bLoopSection = false;

    FMontageSection() : SectionId(ooo::Uuid7::New()) {}
    FMontageSection(float InStartTime,
                    float InEndTime,
                    bool bInLoopSection = false,
                    const ooo::Uuid7& InNextSectionId = ooo::Uuid7::Nil(),
                    const ooo::Uuid7& InSectionId = ooo::Uuid7::New())
        : SectionId(InSectionId.IsValid() ? InSectionId : ooo::Uuid7::New())
        , StartTime(InStartTime)
        , EndTime(InEndTime)
        , NextSectionId(InNextSectionId)
        , bLoopSection(bInLoopSection) {}
};

class UAnimMontage : public UObject {
    OOO_DECLARE_CLASS(UAnimMontage, UObject, Engine)
public:
    ooo::Uuid7 MontageId;
    ooo::Uuid7 SlotId;
    UAnimSequence* Sequence = nullptr;
    float BlendInTime = 0.2f;
    float BlendOutTime = 0.2f;
    TArray<FMontageSection> Sections;
    TArray<FAnimNotifyEvent> Notifies;
    TArray<FAnimNotifyStateEvent> NotifyStates;

    UAnimMontage()
        : MontageId(ooo::Uuid7::New())
        , SlotId(ooo::Uuid7::New()) {}

    ooo::Uuid7 AddSection(float StartTime,
                             float EndTime,
                             bool bLoopSection = false,
                             const ooo::Uuid7& NextSectionId = ooo::Uuid7::Nil());
    const FMontageSection* FindSection(const ooo::Uuid7& SectionId) const;
    FMontageSection* FindSection(const ooo::Uuid7& SectionId);
    void SetNextSection(const ooo::Uuid7& FromSectionId, const ooo::Uuid7& NextSectionId);
    float GetPlayLength() const;

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        if (Sequence) Collector.AddReferencedObject(Sequence);
    }
};

struct FMontagePlayState {
    UAnimMontage* Montage = nullptr;
    ooo::Uuid7 CurrentSectionId = ooo::Uuid7::Nil();
    float Position = 0.0f;
    float PlayRate = 1.0f;
    float ElapsedTime = 0.0f;
    float BlendAlpha = 0.0f;
    bool bPlaying = false;
    bool bBlendingOut = false;
    float BlendOutElapsed = 0.0f;
    TArray<FAnimNotifyStateEvent> RuntimeNotifyStates;

    bool JumpToSection(const ooo::Uuid7& SectionId, USkeletalMeshComponent* Owner = nullptr);
};

FMontagePlayState PlayMontage(UAnimMontage* Montage,
                              float PlayRate = 1.0f,
                              const ooo::Uuid7& StartSectionId = ooo::Uuid7::Nil());

bool JumpToSection(FMontagePlayState& State,
                   const ooo::Uuid7& SectionId,
                   USkeletalMeshComponent* Owner = nullptr);

void StopMontage(FMontagePlayState& State,
                 bool bImmediate = false,
                 USkeletalMeshComponent* Owner = nullptr);

void AdvanceMontage(FMontagePlayState& State,
                    float Dt,
                    USkeletalMeshComponent* Owner = nullptr);

void EvaluateMontage(const FMontagePlayState& State,
                     const FReferenceSkeleton& RefSkeleton,
                     const TArray<FTransform>& BasePose,
                     TArray<FTransform>& OutPose,
                     TMap<FName, float>* OutMorphs = nullptr);

// ============================================================================
// 3. Per-Bone Layered Blend (Depth-Graded Skeletal Branch Masking)
// ============================================================================

void BlendPosesPerBone(const FReferenceSkeleton& RefSkel,
                       const TArray<FTransform>& BasePose,
                       const TArray<FTransform>& OverlayPose,
                       int32 BranchRootBoneIdx,
                       int32 BlendDepth,
                       float Alpha,
                       TArray<FTransform>& OutPose);

// ============================================================================
// 4. Additive Pose Application (Local-Space & Component/Mesh-Space)
// ============================================================================

void ApplyAdditivePose(const TArray<FTransform>& BasePose,
                       const TArray<FTransform>& AdditivePose,
                       const TArray<FTransform>& RefPose,
                       float Alpha,
                       bool bMeshSpace,
                       const FReferenceSkeleton& RefSkel,
                       TArray<FTransform>& OutPose);

// ============================================================================
// 5. Pose Inertialization (Quintic C2 Decay Without Re-Evaluating Old Clip)
// ============================================================================

class FVioInertializer {
public:
    void CaptureCut(const TArray<FTransform>& PrevPoseA,
                    const TArray<FTransform>& PrevPoseB,
                    float PrevDt,
                    const TArray<FTransform>& NewTargetPose,
                    float BlendDuration);

    void Evaluate(float Dt,
                  const TArray<FTransform>& CurrentTargetPose,
                  TArray<FTransform>& OutPose);

    void Reset();
    bool IsActive() const { return bActive_; }
    float GetElapsedTime() const { return ElapsedTime_; }
    float GetBlendDuration() const { return BlendDuration_; }

private:
    struct FBoneInertialState {
        FVector PosOffset = FVector::ZeroVector;
        FVector PosVelocity = FVector::ZeroVector;
        FVector RotOffsetVec = FVector::ZeroVector; // Axis * angle (rad)
        FVector AngVelocity = FVector::ZeroVector;  // rad/s
        FVector ScaleOffset = FVector::ZeroVector;
        FVector ScaleVelocity = FVector::ZeroVector;
    };

    TArray<FBoneInertialState> BoneStates_;
    float ElapsedTime_ = 0.0f;
    float BlendDuration_ = 0.0f;
    bool bActive_ = false;
};

// ============================================================================
// 6. Root Motion Extraction & Pose Stripping
// ============================================================================

FTransform ExtractRootMotion(const UAnimSequence& Seq,
                             float PrevTime,
                             float CurTime,
                             bool bLooping,
                             int32 RootBoneIdx = 0);

void StripRootMotionFromPose(TArray<FTransform>& LocalPose,
                             const FReferenceSkeleton& RefSkel,
                             int32 RootBoneIdx = 0);

// ============================================================================
// 7. Motion Matching Database & Pose Search
// ============================================================================

struct FVioMotionFeature {
    FVector LeftFootPos = FVector::ZeroVector;
    FVector LeftFootVel = FVector::ZeroVector;
    FVector RightFootPos = FVector::ZeroVector;
    FVector RightFootVel = FVector::ZeroVector;
    FVector HipVel = FVector::ZeroVector;
    FVector2D TrajectoryPos[3] = {
        FVector2D::ZeroVector,
        FVector2D::ZeroVector,
        FVector2D::ZeroVector
    }; // Future +0.2s, +0.4s, +0.6s XY in root-local space
    FVector2D TrajectoryFacing[3] = {
        FVector2D(1.0, 0.0),
        FVector2D(1.0, 0.0),
        FVector2D(1.0, 0.0)
    }; // Unit XY facing directions at +0.2s, +0.4s, +0.6s

    static constexpr int32 kNumChannels = 27;
    void ToArray(float Out[kNumChannels]) const;
};

struct FVioMotionMatchResult {
    ooo::Uuid7 ClipId = ooo::Uuid7::Nil();
    float Time = 0.0f;
    float Cost = 0.0f;
    bool Valid = false;
};

class UVioMotionMatcher : public UObject {
    OOO_DECLARE_CLASS(UVioMotionMatcher, UObject, Engine)
public:
    ooo::Uuid7 DatabaseId;
    std::array<float, FVioMotionFeature::kNumChannels> ChannelWeights;

    UVioMotionMatcher() : DatabaseId(ooo::Uuid7::New()) {
        ChannelWeights.fill(1.0f);
    }

    void AddClip(const ooo::Uuid7& ClipId,
                 const UAnimSequence* Seq,
                 const FReferenceSkeleton& RefSkel,
                 int32 LeftFootBone,
                 int32 RightFootBone,
                 int32 RootBone = 0,
                 float SampleRateHz = 30.0f);

    void BuildDatabase();

    FVioMotionMatchResult SearchBestPose(const FVioMotionFeature& Query,
                                         const ooo::Uuid7& CurrentClipId,
                                         float CurrentTime,
                                         float ContinuationBias = 0.85f) const;

    void Clear();
    int32 GetFrameCount() const { return static_cast<int32>(Frames_.size()); }
    bool IsBuilt() const { return bBuilt_; }
    const std::array<float, FVioMotionFeature::kNumChannels>& GetChannelMeans() const { return Mean_; }
    const std::array<float, FVioMotionFeature::kNumChannels>& GetChannelStdDevs() const { return StdDev_; }

private:
    struct FIndexedFrame {
        ooo::Uuid7 ClipId;
        float Time = 0.0f;
        std::array<float, FVioMotionFeature::kNumChannels> Raw{};
        std::array<float, FVioMotionFeature::kNumChannels> Norm{};
    };

    std::vector<FIndexedFrame> Frames_;
    std::array<float, FVioMotionFeature::kNumChannels> Mean_{};
    std::array<float, FVioMotionFeature::kNumChannels> StdDev_{};
    std::array<float, FVioMotionFeature::kNumChannels> InvStdDev_{};
    bool bBuilt_ = false;
};

// ============================================================================
// 8. IK Retargeter (Cross-Proportion Skeleton Pose Transfer + Two-Bone IK)
// ============================================================================

struct FVioRetargetChain {
    ooo::Uuid7 ChainId;
    TArray<int32> SrcBones;
    TArray<int32> DstBones;
    bool bUseTwoBoneIK = false;
    FVector PoleVector = FVector(1.0, 0.0, 0.0);

    FVioRetargetChain() : ChainId(ooo::Uuid7::New()) {}
};

class UVioIKRetargeter : public UObject {
    OOO_DECLARE_CLASS(UVioIKRetargeter, UObject, Engine)
public:
    ooo::Uuid7 RetargeterId;

    UVioIKRetargeter() : RetargeterId(ooo::Uuid7::New()) {}

    ooo::Uuid7 AddRetargetChain(const FVioRetargetChain& Chain);
    ooo::Uuid7 AddRetargetChain(const TArray<int32>& SrcBones,
                                   const TArray<int32>& DstBones,
                                   bool bUseTwoBoneIK = false,
                                   const FVector& PoleVector = FVector(1.0, 0.0, 0.0));
    const FVioRetargetChain* FindChain(const ooo::Uuid7& ChainId) const;
    void ClearChains() { Chains_.Empty(); }
    int32 GetChainCount() const { return Chains_.Num(); }

    void SetRootBones(int32 SrcRoot, int32 DstRoot);
    int32 GetSrcRootBone() const { return SrcRootBone_; }
    int32 GetDstRootBone() const { return DstRootBone_; }

    void RetargetPose(const FReferenceSkeleton& SrcRef,
                      const TArray<FTransform>& SrcLocalPose,
                      const FReferenceSkeleton& DstRef,
                      TArray<FTransform>& OutDstLocalPose) const;

private:
    TArray<FVioRetargetChain> Chains_;
    int32 SrcRootBone_ = 0;
    int32 DstRootBone_ = 0;
};

// ============================================================================
// 9. Physical Animation Component (Articulated Ragdoll + PD Kinematic Drive)
// ============================================================================

class UVioPhysicalAnimationComponent : public UActorComponent {
    OOO_DECLARE_CLASS(UVioPhysicalAnimationComponent, UActorComponent, Engine)
public:
    ooo::Uuid7 ComponentId;
    USkeletalMeshComponent* TargetMesh = nullptr;

    float LinearDriveStiffness = 250.0f;
    float LinearDriveDamping = 25.0f;
    float AngularDriveStiffness = 200.0f;
    float AngularDriveDamping = 20.0f;

    UVioPhysicalAnimationComponent() : ComponentId(ooo::Uuid7::New()) {}

    void InitializeRagdoll(USkeletalMeshComponent* Mesh,
                           ooo::VioArticulatedWorld& PhysWorld,
                           float DefaultBoneMass = 5.0f);

    void SetPhysicsBlendWeight(float Weight);
    float GetPhysicsBlendWeight() const { return PhysicsBlendWeight_; }

    void SetSimulatedBelowBone(int32 RootBoneIdx, bool bSimulate);
    bool IsBoneSimulated(int32 BoneIdx) const;

    void TickPhysicalAnimation(float Dt,
                               ooo::VioArticulatedWorld& PhysWorld,
                               bool bStepWorld = true,
                               const ooo::CollisionWorld* StaticWorld = nullptr);

    ooo::Uuid7 GetBodyIdForBone(int32 BoneIdx) const;
    const TArray<ooo::Uuid7>& GetJointIds() const { return JointIds_; }
    bool IsInitialized() const { return bInitialized_; }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UActorComponent::AddReferencedObjects(Collector);
        if (TargetMesh) Collector.AddReferencedObject(TargetMesh);
    }

private:
    float PhysicsBlendWeight_ = 0.0f;
    std::unordered_map<int32, ooo::Uuid7> BoneToBodyId_;
    TArray<ooo::Uuid7> JointIds_;
    TArray<uint8> BoneSimulated_;
    TArray<FTransform> PrevTargetWorldPose_;
    bool bInitialized_ = false;
};

// ============================================================================
// 10. FVioAnimGraphRuntime (StateMachine / BlendSpace -> Layered Per-Bone -> 2D AimOffset -> IK)
// ============================================================================
struct FVioAnimGraphTwoBoneIKNode {
    ooo::Uuid7 NodeId = ooo::Uuid7::New();
    int32 RootBoneIdx = INDEX_NONE;
    int32 JointBoneIdx = INDEX_NONE;
    int32 EndBoneIdx = INDEX_NONE;
    FVector TargetComponentSpace = FVector::ZeroVector;
    FVector PoleVectorComponentSpace = FVector(0.0, 100.0, 0.0);
    float Weight = 1.0f;
};

struct FVioAnimGraphFabrikNode {
    ooo::Uuid7 NodeId = ooo::Uuid7::New();
    TArray<int32> BoneChain;
    FVector TargetComponentSpace = FVector::ZeroVector;
    float Weight = 1.0f;
    int32 MaxIterations = 12;
};

// Physically simulated spring-damper / XPBD secondary-motion jiggle-bone chain (ponytails, ears, pouches, capes)
struct FVioAnimGraphSpringBoneNode {
    ooo::Uuid7 NodeId = ooo::Uuid7::New();
    TArray<int32> BoneChain;                        // Ordered parent->child bone indices; BoneChain[0] is animated anchor
    float Stiffness = 180.0f;                       // Spring stiffness toward animated pose (1/s^2)
    float Damping = 10.0f;                          // Velocity damping (1/s)
    FVector Gravity = FVector(0.0, 0.0, -980.0);    // Component-space gravity (cm/s^2)
    FVector ExternalWind = FVector::ZeroVector;     // Component-space wind acceleration (cm/s^2)
    float MaxConeAngleDeg = 55.0f;                  // Maximum angular deflection from animated bone direction
    float Weight = 1.0f;                            // Blend weight [0, 1]
    bool bEnableSphereCollider = false;
    FVector SphereCenterComponentSpace = FVector::ZeroVector;
    float SphereRadiusCm = 0.0f;

    // Persistent simulation state (zero per-frame heap churn once initialized)
    bool bInitialized = false;
    std::vector<FVector> SimPositions;
    std::vector<FVector> SimVelocities;
    std::vector<double> RestLengths;
};

class FVioAnimGraphRuntime {
public:
    ooo::Uuid7 GraphId = ooo::Uuid7::New();

    // Stage 1: Base locomotion pose source (StateMachine takes precedence, else 2D BlendSpace)
    UAnimStateMachine* BaseStateMachine = nullptr;
    UBlendSpace* BaseBlendSpace = nullptr;
    FVector2D BaseBlendInput = FVector2D::ZeroVector;
    float BaseNormalizedTime = 0.0f;

    // Stage 2: Optional upper-body / branch layered blend
    UAnimSequence* LayeredOverlaySeq = nullptr;
    float LayeredOverlayTime = 0.0f;
    int32 LayeredBranchRootBone = INDEX_NONE;
    int32 LayeredBlendDepth = 2;
    float LayeredAlpha = 0.0f;

    // Stage 3: Optional 2D AimOffset additive pose
    UBlendSpace* AimOffsetBlendSpace = nullptr;
    FVector2D AimOffsetInput = FVector2D::ZeroVector; // (yaw, pitch)
    float AimOffsetAlpha = 0.0f;
    bool bAimOffsetMeshSpace = true;

    // Stage 3.5: Optional Orientation Warping (local space)
    bool bEnableOrientationWarp = false;
    ooo::FVioOrientationWarpingNode OrientationWarp;

    // Stage 4: Optional Two-Bone & FABRIK IK effectors
    TArray<FVioAnimGraphTwoBoneIKNode> TwoBoneIKNodes;
    TArray<FVioAnimGraphFabrikNode> FabrikNodes;

    // Stage 4.6: Physically simulated Spring-Bone / Jiggle secondary motion chains (component space)
    TArray<FVioAnimGraphSpringBoneNode> SpringBoneNodes;

    // Stage 4.5: Optional Stride Warping, Predictive Terrain Foot-Lock & Full-Body IK (component space)
    bool bEnableStrideWarp = false;
    ooo::FVioStrideWarpingNode StrideWarp;

    bool bEnableFootLock = false;
    ooo::FVioPredictiveFootLockSolver FootLock;
    UWorld* FootLockWorld = nullptr;
    FTransform FootLockComponentToWorld = FTransform::Identity;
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
    ooo::FVioFullBodyIKSolver FullBodyIK;
    std::vector<ooo::FVioFbikEffector> FullBodyIKEffectors;
    int32 FullBodyIKPelvisBone = 0;
    int32 FullBodyIKMaxIterations = 16;
    double FullBodyIKDamping = 0.15;
    double FullBodyIKToleranceCm = 0.25;
    ooo::FVioFbikResult LastFullBodyIKResult;

    // Evaluates the full chained AnimGraph into component-local bone transforms
    void Evaluate(float DeltaSeconds,
                  const FReferenceSkeleton& RefSkel,
                  TArray<FTransform>& OutLocalPose,
                  TMap<FName, float>* OutMorphWeights = nullptr);
};

// ============================================================================
// 11. 2D Delaunay BlendSpace2D, AimOffset & Terrain Foot-Ground IK
// ============================================================================
struct FVioBlendSample2D {
    ooo::Uuid7 SampleId = ooo::Uuid7::New();
    FVector2D Coord = FVector2D::ZeroVector;
    UAnimSequence* Sequence = nullptr;
};

struct FVioBlendTri2D {
    int32 I0 = 0, I1 = 0, I2 = 0;
};

class FVioBlendSpace2D {
public:
    ooo::Uuid7 BlendSpaceId = ooo::Uuid7::New();
    std::vector<FVioBlendSample2D> Samples;
    std::vector<FVioBlendTri2D> Triangles;

    ooo::Uuid7 AddSample(const FVector2D& Coord, UAnimSequence* Seq);
    void BuildTriangulation();
    bool EvaluateTriangulated(const FVector2D& Param,
                              float NormalizedTime,
                              const FReferenceSkeleton& RefSkel,
                              TArray<FTransform>& OutLocalPose,
                              TMap<FName, float>* OutMorphWeights = nullptr) const;
};

class FVioAimOffset {
public:
    ooo::Uuid7 AimOffsetId = ooo::Uuid7::New();
    FVioBlendSpace2D Grid;
    UAnimSequence* BaseReferencePose = nullptr;

    ooo::Uuid7 AddSample(float YawDeg, float PitchDeg, UAnimSequence* PoseSeq);
    void Build() { Grid.BuildTriangulation(); }
    void EvaluateAdditive(float YawDeg,
                          float PitchDeg,
                          const FReferenceSkeleton& RefSkel,
                          TArray<FTransform>& InOutLocalPose,
                          float Alpha = 1.0f) const;
};

// Raycasts left & right foot bones down onto UWorld collision, lowers pelvis to lowest foot,
// and applies Two-Bone IK to keep both feet planted cleanly on slopes/steps.
bool EvaluateFootGroundIK(class UWorld* World,
                          const FTransform& ComponentToWorld,
                          const FReferenceSkeleton& RefSkel,
                          TArray<FTransform>& InOutComponentSpace,
                          int32 PelvisBone,
                          int32 LeftThigh, int32 LeftCalf, int32 LeftFoot,
                          int32 RightThigh, int32 RightCalf, int32 RightFoot,
                          double TraceUpCm = 50.0,
                          double TraceDownCm = 60.0);

// Screen-space skeletal animation update-rate throttling (1=full rate, 2=half, 4=quarter, 0=culled)
namespace ooo {
struct FAnimThrottleHistogram {
    uint32_t full_1x = 0;
    uint32_t half_2x = 0;
    uint32_t quarter_4x = 0;
    uint32_t culled_0x = 0;
};
void SetSkinnedAnimUpdateRateDivisor(const Uuid7& comp_id, uint8_t divisor);
uint8_t GetSkinnedAnimUpdateRateDivisor(const Uuid7& comp_id);
bool ShouldTickSkinnedAnimThisFrame(const Uuid7& comp_id, float delta_seconds, float& out_accum_dt);
FAnimThrottleHistogram GetSkinnedAnimThrottleHistogram();

// Live AnimGraph parameter sidecar, AimOffset & Terrain Foot-IK telemetry (UUIDv7-keyed, zero UE ABI impact)
struct FVioAnimGraphParams {
    float ground_speed = 0.0f;
    float aim_yaw_deg = 0.0f;
    float aim_pitch_deg = 0.0f;
    bool should_move = false;
    bool is_falling = false;
};

struct FVioFootIKTelemetry {
    float left_foot_offset_z = 0.0f;
    float right_foot_offset_z = 0.0f;
    float pelvis_offset_z = 0.0f;
    bool left_hit = false;
    bool right_hit = false;
    bool applied = false;
};

FVioAnimGraphParams GetAnimGraphParameters(const Uuid7& comp_id);
void SetComponentAimOffset(const Uuid7& comp_id, float aim_yaw_deg, float aim_pitch_deg);
void SetComponentFootIKEnabled(const Uuid7& comp_id, bool enabled);
FVioFootIKTelemetry GetLastFootIKTelemetry(const Uuid7& comp_id);

// Native .uasset UAnimBlueprint execution sidecar & telemetry (UUIDv7-keyed, zero UE ABI impact)
struct FVioNativeAnimBPTelemetry {
    bool bound = false;
    std::string anim_bp_path;
    std::string active_state;
    std::string prev_state;
    float blend_alpha = 1.0f;
    float state_time = 0.0f;
    uint32_t transition_count = 0;
    uint32_t state_count = 0;
    uint32_t slot_count = 0;
    bool kismet_evaluated = false;
    std::vector<std::string> slot_names;
};

bool BindNativeAnimBlueprintToComponent(USkeletalMeshComponent* comp, const std::string& anim_bp_path);
FVioNativeAnimBPTelemetry GetNativeAnimBPTelemetry(const Uuid7& comp_id);
} // namespace ooo
