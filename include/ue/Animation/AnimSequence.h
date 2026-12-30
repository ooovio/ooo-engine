#pragma once

#include "CoreMinimal.h"
#include "Engine/SkeletalMesh.h"

struct FRawAnimSequenceTrack {
    FName BoneName;
    TArray<FVector> PosKeys;
    TArray<FQuat> RotKeys;
    TArray<FVector> ScaleKeys;
};

struct FFloatCurveTrack {
    FName CurveName;
    TArray<float> Times;
    TArray<float> Values;

    float Evaluate(float Time) const;
};

class UAnimSequence : public UObject {
    OOOVIO_DECLARE_CLASS(UAnimSequence, UObject, Engine)
public:
    float SequenceLength = 1.f;
    float RateScale = 1.f;
    bool bLooping = true;
    TArray<FRawAnimSequenceTrack> BoneTracks;
    TArray<FFloatCurveTrack> MorphCurves;

    float GetPlayLength() const { return SequenceLength; }
    void EvaluatePose(float Time, const FReferenceSkeleton& RefSkeleton,
                      TArray<FTransform>& OutLocalPose,
                      TMap<FName, float>* OutMorphWeights = nullptr) const;
};

struct FBlendSample {
    UAnimSequence* Animation = nullptr;
    FVector2D SampleValue = FVector2D::ZeroVector;
};

struct FVioDelaunayTriangle {
    int32 I0 = 0;
    int32 I1 = 0;
    int32 I2 = 0;
};

class UBlendSpace : public UObject {
    OOOVIO_DECLARE_CLASS(UBlendSpace, UObject, Engine)
public:
    TArray<FBlendSample> Samples;
    mutable TArray<FVioDelaunayTriangle> CachedTriangles;
    mutable int32 CachedSampleCount = -1;

    // Builds 2D Bowyer-Watson Delaunay triangulation across valid sample points
    void RebuildTriangulation() const;

    // Computes barycentric (inside triangle) or closest-edge / fallback blend weights
    bool FindBlendWeights(FVector2D BlendInput, std::vector<std::pair<int32, double>>& OutWeights) const;

    void EvaluatePose(FVector2D BlendInput, float NormalizedTime, const FReferenceSkeleton& RefSkeleton,
                      TArray<FTransform>& OutLocalPose) const;
};

namespace ooovio {

// Analytical 2-bone IK solver (root -> joint -> effector -> target) in component space
void SolveTwoBoneIK(const FVector& RootPos, const FVector& JointPos, const FVector& EndPos,
                    const FVector& TargetPos, const FVector& JointTargetPos,
                    FVector& OutJointPos, FVector& OutEndPos);

// FABRIK (Forward And Backward Reaching Inverse Kinematics) for N-bone chains
void SolveFABRIK(std::vector<FVector>& JointPositions, const FVector& TargetPos,
                 int MaxIterations = 16, double Tolerance = 0.01);

} // namespace ooovio
