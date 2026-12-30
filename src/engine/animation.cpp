#include "Animation/AnimSequence.h"
#include "Animation/AnimInstance.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "GameFramework/Character.h"
#include "GameFramework/GameplayFrameworkExt.h"
#include "ooovio/uasset_physics.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_script_vm.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>

static FTransform BlendTransform(const FTransform& A, const FTransform& B, double Alpha) {
    Alpha = FMath::Clamp(Alpha, 0.0, 1.0);
    FTransform Out;
    Out.Translation = FMath::Lerp(A.Translation, B.Translation, Alpha);
    Out.Scale3D = FMath::Lerp(A.Scale3D, B.Scale3D, Alpha);
    Out.Rotation = FQuat::Slerp(A.Rotation, B.Rotation, Alpha);
    return Out;
}

float FFloatCurveTrack::Evaluate(float Time) const {
    if (Times.IsEmpty() || Values.IsEmpty()) return 0.f;
    if (Times.Num() == 1 || Time <= Times[0]) return Values[0];
    if (Time >= Times.Last()) return Values.Last();
    for (int32 i = 0; i + 1 < Times.Num(); ++i) {
        if (Time >= Times[i] && Time <= Times[i + 1]) {
            float span = Times[i + 1] - Times[i];
            float a = span > 1e-6f ? (Time - Times[i]) / span : 0.f;
            return Values[i] + (Values[i + 1] - Values[i]) * a;
        }
    }
    return Values.Last();
}

void UAnimSequence::EvaluatePose(float Time, const FReferenceSkeleton& RefSkeleton,
                                 TArray<FTransform>& OutLocalPose,
                                 TMap<FName, float>* OutMorphWeights) const {
    OutLocalPose = RefSkeleton.GetRefBonePose();
    float len = SequenceLength > 1e-5f ? SequenceLength : 1.f;
    float t = Time * RateScale;
    if (bLooping) {
        t = std::fmod(t, len);
        if (t < 0.f) t += len;
    } else {
        t = FMath::Clamp(t, 0.f, len);
    }
    double norm = static_cast<double>(t / len);

    for (const auto& track : BoneTracks) {
        int32 bi = RefSkeleton.FindBoneIndex(track.BoneName);
        if (bi == INDEX_NONE || !OutLocalPose.IsValidIndex(bi)) continue;

        FTransform xf = OutLocalPose[bi];
        if (!track.PosKeys.IsEmpty()) {
            double fk = norm * static_cast<double>(track.PosKeys.Num() - 1);
            int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, track.PosKeys.Num() - 1);
            int32 i1 = FMath::Clamp(i0 + 1, 0, track.PosKeys.Num() - 1);
            xf.Translation = FMath::Lerp(track.PosKeys[i0], track.PosKeys[i1], fk - i0);
        }
        if (!track.RotKeys.IsEmpty()) {
            double fk = norm * static_cast<double>(track.RotKeys.Num() - 1);
            int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, track.RotKeys.Num() - 1);
            int32 i1 = FMath::Clamp(i0 + 1, 0, track.RotKeys.Num() - 1);
            xf.Rotation = FQuat::Slerp(track.RotKeys[i0], track.RotKeys[i1], fk - i0);
        }
        if (!track.ScaleKeys.IsEmpty()) {
            double fk = norm * static_cast<double>(track.ScaleKeys.Num() - 1);
            int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, track.ScaleKeys.Num() - 1);
            int32 i1 = FMath::Clamp(i0 + 1, 0, track.ScaleKeys.Num() - 1);
            xf.Scale3D = FMath::Lerp(track.ScaleKeys[i0], track.ScaleKeys[i1], fk - i0);
        }
        OutLocalPose[bi] = xf;
    }

    if (OutMorphWeights) {
        for (const auto& c : MorphCurves) {
            OutMorphWeights->Add(c.CurveName, c.Evaluate(t));
        }
    }
}

namespace {

static bool PointInCircumcircle(const FVector2D& p, const FVector2D& a, const FVector2D& b, const FVector2D& c) {
    const double ax = a.X - p.X, ay = a.Y - p.Y;
    const double bx = b.X - p.X, by = b.Y - p.Y;
    const double cx = c.X - p.X, cy = c.Y - p.Y;
    const double orient = (b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X);
    if (std::fabs(orient) < 1e-12) return false;
    const double det =
        (ax * ax + ay * ay) * (bx * cy - by * cx) -
        (bx * bx + by * by) * (ax * cy - ay * cx) +
        (cx * cx + cy * cy) * (ax * by - ay * bx);
    return (orient > 0.0) ? (det > 1e-9) : (det < -1e-9);
}

static bool ComputeBarycentric2D(const FVector2D& p, const FVector2D& a, const FVector2D& b, const FVector2D& c,
                                 double& w0, double& w1, double& w2) {
    const double v0x = b.X - a.X, v0y = b.Y - a.Y;
    const double v1x = c.X - a.X, v1y = c.Y - a.Y;
    const double v2x = p.X - a.X, v2y = p.Y - a.Y;
    const double denom = v0x * v1y - v1x * v0y;
    if (std::fabs(denom) < 1e-10) return false;
    const double inv = 1.0 / denom;
    w1 = (v2x * v1y - v1x * v2y) * inv;
    w2 = (v0x * v2y - v2x * v0y) * inv;
    w0 = 1.0 - w1 - w2;
    return (w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5);
}

} // namespace

void UBlendSpace::RebuildTriangulation() const {
    CachedTriangles.Empty();
    CachedSampleCount = Samples.Num();
    if (Samples.Num() < 3) return;

    // Gather points + construct super-triangle enclosing all sample coordinates
    std::vector<FVector2D> pts;
    pts.reserve(static_cast<size_t>(Samples.Num()) + 3u);
    double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
    for (int32 i = 0; i < Samples.Num(); ++i) {
        const FVector2D& p = Samples[i].SampleValue;
        pts.push_back(p);
        minX = std::min(minX, p.X); minY = std::min(minY, p.Y);
        maxX = std::max(maxX, p.X); maxY = std::max(maxY, p.Y);
    }
    const double dx = std::max(maxX - minX, 1.0);
    const double dy = std::max(maxY - minY, 1.0);
    const double dmax = std::max(dx, dy);
    const double midX = 0.5 * (minX + maxX);
    const double midY = 0.5 * (minY + maxY);

    const int32 s0 = static_cast<int32>(pts.size());
    pts.push_back(FVector2D(midX - 20.0 * dmax, midY - dmax));
    const int32 s1 = static_cast<int32>(pts.size());
    pts.push_back(FVector2D(midX, midY + 20.0 * dmax));
    const int32 s2 = static_cast<int32>(pts.size());
    pts.push_back(FVector2D(midX + 20.0 * dmax, midY - dmax));

    std::vector<FVioDelaunayTriangle> tris;
    tris.push_back({s0, s1, s2});

    // Bowyer-Watson incremental point insertion
    for (int32 pi = 0; pi < Samples.Num(); ++pi) {
        const FVector2D& p = pts[static_cast<size_t>(pi)];
        std::vector<FVioDelaunayTriangle> bad;
        std::vector<FVioDelaunayTriangle> good;
        for (const auto& t : tris) {
            if (PointInCircumcircle(p, pts[static_cast<size_t>(t.I0)], pts[static_cast<size_t>(t.I1)], pts[static_cast<size_t>(t.I2)])) {
                bad.push_back(t);
            } else {
                good.push_back(t);
            }
        }
        // Extract boundary polygon edges (edges not shared by two bad triangles)
        struct Edge { int32 a, b; };
        auto sameEdge = [](const Edge& e1, const Edge& e2) {
            return (e1.a == e2.a && e1.b == e2.b) || (e1.a == e2.b && e1.b == e2.a);
        };
        std::vector<Edge> allEdges;
        for (const auto& bt : bad) {
            allEdges.push_back({bt.I0, bt.I1});
            allEdges.push_back({bt.I1, bt.I2});
            allEdges.push_back({bt.I2, bt.I0});
        }
        for (size_t i = 0; i < allEdges.size(); ++i) {
            bool shared = false;
            for (size_t j = 0; j < allEdges.size(); ++j) {
                if (i != j && sameEdge(allEdges[i], allEdges[j])) { shared = true; break; }
            }
            if (!shared) {
                good.push_back({allEdges[i].a, allEdges[i].b, pi});
            }
        }
        tris.swap(good);
    }

    // Discard any triangle touching super-triangle vertices or degenerate area
    for (const auto& t : tris) {
        if (t.I0 >= s0 || t.I1 >= s0 || t.I2 >= s0) continue;
        const FVector2D& a = pts[static_cast<size_t>(t.I0)];
        const FVector2D& b = pts[static_cast<size_t>(t.I1)];
        const FVector2D& c = pts[static_cast<size_t>(t.I2)];
        double area2 = std::fabs((b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X));
        if (area2 > 1e-8) CachedTriangles.Add(t);
    }
}

bool UBlendSpace::FindBlendWeights(FVector2D BlendInput, std::vector<std::pair<int32, double>>& OutWeights) const {
    OutWeights.clear();
    if (Samples.IsEmpty()) return false;

    // 1. Exact sample hit check
    for (int32 i = 0; i < Samples.Num(); ++i) {
        if ((BlendInput - Samples[i].SampleValue).Size() < 1e-5) {
            OutWeights.push_back({i, 1.0});
            return true;
        }
    }

    // 2. 2D Delaunay triangulation barycentric lookup
    if (Samples.Num() >= 3) {
        if (CachedSampleCount != Samples.Num()) RebuildTriangulation();
        for (const auto& t : CachedTriangles) {
            double w0 = 0.0, w1 = 0.0, w2 = 0.0;
            if (ComputeBarycentric2D(BlendInput,
                                     Samples[t.I0].SampleValue,
                                     Samples[t.I1].SampleValue,
                                     Samples[t.I2].SampleValue,
                                     w0, w1, w2)) {
                w0 = std::max(0.0, w0); w1 = std::max(0.0, w1); w2 = std::max(0.0, w2);
                double s = w0 + w1 + w2;
                if (s > 1e-9) {
                    if (w0 > 1e-6) OutWeights.push_back({t.I0, w0 / s});
                    if (w1 > 1e-6) OutWeights.push_back({t.I1, w1 / s});
                    if (w2 > 1e-6) OutWeights.push_back({t.I2, w2 / s});
                    return true;
                }
            }
        }
        // Outside convex hull: project onto closest Delaunay triangle edge
        if (!CachedTriangles.IsEmpty()) {
            double bestDistSq = 1e30;
            int32 bestA = 0, bestB = 0;
            double bestT = 0.0;
            for (const auto& tri : CachedTriangles) {
                const int32 edges[3][2] = {{tri.I0, tri.I1}, {tri.I1, tri.I2}, {tri.I2, tri.I0}};
                for (int e = 0; e < 3; ++e) {
                    const FVector2D& pa = Samples[edges[e][0]].SampleValue;
                    const FVector2D& pb = Samples[edges[e][1]].SampleValue;
                    FVector2D ab = pb - pa;
                    double lenSq = ab.SizeSquared();
                    double dotAB = (BlendInput.X - pa.X) * ab.X + (BlendInput.Y - pa.Y) * ab.Y;
                    double proj = (lenSq > 1e-10) ? FMath::Clamp(dotAB / lenSq, 0.0, 1.0) : 0.0;
                    FVector2D closest = pa + ab * proj;
                    double dsq = (BlendInput - closest).SizeSquared();
                    if (dsq < bestDistSq) {
                        bestDistSq = dsq;
                        bestA = edges[e][0];
                        bestB = edges[e][1];
                        bestT = proj;
                    }
                }
            }
            if (1.0 - bestT > 1e-6) OutWeights.push_back({bestA, 1.0 - bestT});
            if (bestT > 1e-6) OutWeights.push_back({bestB, bestT});
            return !OutWeights.empty();
        }
    }

    // 3. 1D / collinear / 2-sample fallback: inverse-distance weighting
    double wsum = 0.0;
    for (int32 i = 0; i < Samples.Num(); ++i) {
        double d = (BlendInput - Samples[i].SampleValue).Size();
        double w = 1.0 / std::max(d * d, 1e-9);
        OutWeights.push_back({i, w});
        wsum += w;
    }
    if (wsum > 0.0) {
        for (auto& kv : OutWeights) kv.second /= wsum;
    }
    return !OutWeights.empty();
}

void UBlendSpace::EvaluatePose(FVector2D BlendInput, float NormalizedTime, const FReferenceSkeleton& RefSkeleton,
                               TArray<FTransform>& OutLocalPose) const {
    OutLocalPose = RefSkeleton.GetRefBonePose();
    if (Samples.IsEmpty()) return;

    std::vector<std::pair<int32, double>> weights;
    if (!FindBlendWeights(BlendInput, weights)) return;

    bool first = true;
    double accum = 0.0;
    for (const auto& [idx, w] : weights) {
        if (w <= 1e-6 || !Samples.IsValidIndex(idx) || !Samples[idx].Animation) continue;
        TArray<FTransform> pose;
        Samples[idx].Animation->EvaluatePose(NormalizedTime * Samples[idx].Animation->GetPlayLength(), RefSkeleton, pose);
        if (first) {
            OutLocalPose = pose;
            accum = w;
            first = false;
        } else {
            double alpha = w / (accum + w);
            for (int32 b = 0; b < OutLocalPose.Num() && b < pose.Num(); ++b) {
                OutLocalPose[b] = BlendTransform(OutLocalPose[b], pose[b], alpha);
            }
            accum += w;
        }
    }
}

namespace ooovio {

void SolveTwoBoneIK(const FVector& RootPos, const FVector& JointPos, const FVector& EndPos,
                    const FVector& TargetPos, const FVector& JointTargetPos,
                    FVector& OutJointPos, FVector& OutEndPos) {
    double L1 = (JointPos - RootPos).Size();
    double L2 = (EndPos - JointPos).Size();
    if (L1 <= 1e-6 || L2 <= 1e-6) {
        OutJointPos = JointPos;
        OutEndPos = EndPos;
        return;
    }

    FVector toTarget = TargetPos - RootPos;
    double dist = toTarget.Size();
    FVector dir = (dist > 1e-6) ? (toTarget / dist) : FVector::ForwardVector;

    double maxReach = L1 + L2 - 1e-4;
    double minReach = std::fabs(L1 - L2) + 1e-4;
    double clampedDist = FMath::Clamp(dist, minReach, maxReach);

    // Law of cosines for angle at Root
    double cosAngle = FMath::Clamp((L1 * L1 + clampedDist * clampedDist - L2 * L2) / (2.0 * L1 * clampedDist), -1.0, 1.0);
    double sinAngle = std::sqrt(std::max(0.0, 1.0 - cosAngle * cosAngle));

    // Pole vector perpendicular to dir in the plane of JointTargetPos
    FVector pole = JointTargetPos - RootPos;
    FVector bendDir = FVector::VectorPlaneProject(pole, dir).GetSafeNormal(1e-6, FVector::UpVector);

    OutJointPos = RootPos + dir * (L1 * cosAngle) + bendDir * (L1 * sinAngle);
    OutEndPos = RootPos + dir * clampedDist;
}

void SolveFABRIK(std::vector<FVector>& JointPositions, const FVector& TargetPos,
                 int MaxIterations, double Tolerance) {
    const size_t n = JointPositions.size();
    if (n < 2) return;

    std::vector<double> lengths(n - 1);
    double totalLen = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        lengths[i] = (JointPositions[i + 1] - JointPositions[i]).Size();
        totalLen += lengths[i];
    }

    FVector root = JointPositions[0];
    double distToTarget = (TargetPos - root).Size();
    if (distToTarget >= totalLen) {
        FVector dir = (TargetPos - root).GetSafeNormal(1e-6, FVector::ForwardVector);
        for (size_t i = 0; i + 1 < n; ++i) {
            JointPositions[i + 1] = JointPositions[i] + dir * lengths[i];
        }
        return;
    }

    for (int iter = 0; iter < MaxIterations; ++iter) {
        if ((JointPositions[n - 1] - TargetPos).Size() <= Tolerance) break;

        // Backward pass: end effector -> root
        JointPositions[n - 1] = TargetPos;
        for (size_t i = n - 1; i-- > 0;) {
            FVector d = (JointPositions[i] - JointPositions[i + 1]).GetSafeNormal(1e-6, FVector::ForwardVector);
            JointPositions[i] = JointPositions[i + 1] + d * lengths[i];
        }

        // Forward pass: pin root -> end effector
        JointPositions[0] = root;
        for (size_t i = 0; i + 1 < n; ++i) {
            FVector d = (JointPositions[i + 1] - JointPositions[i]).GetSafeNormal(1e-6, FVector::ForwardVector);
            JointPositions[i + 1] = JointPositions[i] + d * lengths[i];
        }
    }
}

} // namespace ooovio

// ============================================================================
// UAnimStateMachine & UAnimInstance & USkeletalMeshComponent
// ============================================================================
ooovio::Uuid7 UAnimStateMachine::AddState(FName Name, UAnimSequence* Seq, float PlayRate, bool bLoop) {
    FAnimStateNode n;
    n.StateId = ooovio::Uuid7::New();
    n.StateName = Name;
    n.Sequence = Seq;
    n.PlayRate = PlayRate;
    n.bLoop = bLoop;
    States.Add(std::move(n));
    if (!CurrentStateId.IsValid()) CurrentStateId = States.Last().StateId;
    return States.Last().StateId;
}

void UAnimStateMachine::AddTransition(const ooovio::Uuid7& FromId, const ooovio::Uuid7& ToId,
                                      float CrossfadeDuration, std::function<bool()> CanEnter) {
    Transitions.Add({FromId, ToId, std::max(0.f, CrossfadeDuration), std::move(CanEnter)});
}

void UAnimStateMachine::SetInitialState(const ooovio::Uuid7& StateId) {
    CurrentStateId = StateId;
    PreviousStateId = ooovio::Uuid7::Nil();
    CurrentStateTime = 0.f;
    BlendAlpha = 1.f;
}

void UAnimStateMachine::Update(float DeltaSeconds) {
    CurrentStateTime += DeltaSeconds;
    if (PreviousStateId.IsValid() && BlendAlpha < 1.f) {
        PreviousStateTime += DeltaSeconds;
        BlendAlpha = (BlendDuration > 1e-5f) ? FMath::Clamp(BlendAlpha + DeltaSeconds / BlendDuration, 0.f, 1.f) : 1.f;
        if (BlendAlpha >= 1.f) PreviousStateId = ooovio::Uuid7::Nil();
    }

    for (const auto& tr : Transitions) {
        if (tr.FromStateId == CurrentStateId && tr.CanEnter && tr.CanEnter()) {
            PreviousStateId = CurrentStateId;
            PreviousStateTime = CurrentStateTime;
            CurrentStateId = tr.ToStateId;
            CurrentStateTime = 0.f;
            BlendDuration = tr.CrossfadeDuration;
            BlendAlpha = (BlendDuration > 1e-5f) ? 0.f : 1.f;
            break;
        }
    }
}

void UAnimStateMachine::Evaluate(const FReferenceSkeleton& RefSkeleton, TArray<FTransform>& OutLocalPose,
                                 TMap<FName, float>* OutMorphWeights) const {
    auto findNode = [&](const ooovio::Uuid7& id) -> const FAnimStateNode* {
        for (const auto& s : States) if (s.StateId == id) return &s;
        return nullptr;
    };

    const FAnimStateNode* cur = findNode(CurrentStateId);
    if (!cur || !cur->Sequence) {
        OutLocalPose = RefSkeleton.GetRefBonePose();
        return;
    }
    cur->Sequence->EvaluatePose(CurrentStateTime * cur->PlayRate, RefSkeleton, OutLocalPose, OutMorphWeights);

    if (PreviousStateId.IsValid() && BlendAlpha < 1.f) {
        if (const FAnimStateNode* prev = findNode(PreviousStateId); prev && prev->Sequence) {
            TArray<FTransform> prevPose;
            prev->Sequence->EvaluatePose(PreviousStateTime * prev->PlayRate, RefSkeleton, prevPose);
            for (int32 i = 0; i < OutLocalPose.Num() && i < prevPose.Num(); ++i) {
                OutLocalPose[i] = BlendTransform(prevPose[i], OutLocalPose[i], static_cast<double>(BlendAlpha));
            }
        }
    }
}

void UAnimInstance::NativeUpdateAnimation(float DeltaSeconds) {
    LastRootMotionDelta = FTransform::Identity;
    if (StateMachine) StateMachine->Update(DeltaSeconds);
    // Advance multi-slot montages (supports section branching, loops, notifies, and root motion)
    for (auto it = ActiveSlotMontages.begin(); it != ActiveSlotMontages.end(); ) {
        auto& slot = *it;
        if (!slot.bPlaying || !slot.Montage || !slot.Montage->Sequence) {
            it = ActiveSlotMontages.erase(it);
            continue;
        }
        FMontagePlayState st;
        st.Montage = slot.Montage;
        st.CurrentSectionId = slot.CurrentSectionId;
        st.Position = slot.Position;
        st.PlayRate = slot.PlayRate;
        st.ElapsedTime = slot.ElapsedTime;
        st.BlendAlpha = slot.BlendAlpha;
        st.bPlaying = slot.bPlaying;
        st.bBlendingOut = slot.bBlendingOut;
        st.BlendOutElapsed = slot.BlendOutElapsed;

        const float prev_pos = st.Position;
        AdvanceMontage(st, DeltaSeconds, OwningComponent);

        if (bEnableRootMotion && st.Position >= prev_pos && st.Montage->Sequence) {
            const FTransform rm = ExtractRootMotion(*st.Montage->Sequence, prev_pos, st.Position, false, 0);
            LastRootMotionDelta.Translation += rm.Translation;
            LastRootMotionDelta.Rotation = (LastRootMotionDelta.Rotation * rm.Rotation).GetNormalized();
        }
        slot.CurrentSectionId = st.CurrentSectionId;
        slot.Position = st.Position;
        slot.ElapsedTime = st.ElapsedTime;
        slot.BlendAlpha = st.BlendAlpha;
        slot.bPlaying = st.bPlaying;
        slot.bBlendingOut = st.bBlendingOut;
        slot.BlendOutElapsed = st.BlendOutElapsed;
        if (!slot.bPlaying) {
            it = ActiveSlotMontages.erase(it);
        } else {
            ++it;
        }
    }

    if (ActiveMontageAsset && ActiveMontageAsset->Sequence) {
        const float prev_pos = MontagePosition;
        const float len = ActiveMontageAsset->GetPlayLength();
        MontagePosition += DeltaSeconds * MontagePlayRate;
        DispatchAnimNotifies(ActiveMontageAsset->Notifies, ActiveMontageAsset->NotifyStates,
                             prev_pos, std::min(MontagePosition, len), len, false, OwningComponent);
        if (bEnableRootMotion) {
            LastRootMotionDelta = ExtractRootMotion(*ActiveMontageAsset->Sequence, prev_pos,
                                                    std::min(MontagePosition, len), false, 0);
        }
        if (MontagePosition >= len) {
            ActiveMontageAsset = nullptr;
            MontagePosition = 0.f;
        }
    } else if (ActiveMontage) {
        const float prev_pos = MontagePosition;
        const float len = ActiveMontage->GetPlayLength();
        MontagePosition += DeltaSeconds * MontagePlayRate;
        if (bEnableRootMotion) {
            LastRootMotionDelta = ExtractRootMotion(*ActiveMontage, prev_pos,
                                                    std::min(MontagePosition, len), false, 0);
        }
        if (MontagePosition >= len) {
            ActiveMontage = nullptr;
            MontagePosition = 0.f;
        }
    }
}

void UAnimInstance::EvaluatePose(const FReferenceSkeleton& RefSkeleton, TArray<FTransform>& OutLocalPose,
                                 TMap<FName, float>* OutMorphWeights) {
    if (ActiveMontageAsset && ActiveMontageAsset->Sequence) {
        TArray<FTransform> base_pose;
        if (StateMachine) StateMachine->Evaluate(RefSkeleton, base_pose, OutMorphWeights);
        else base_pose = RefSkeleton.GetRefBonePose();

        TArray<FTransform> mont_pose;
        ActiveMontageAsset->Sequence->EvaluatePose(MontagePosition, RefSkeleton, mont_pose, OutMorphWeights);
        float len = ActiveMontageAsset->GetPlayLength();
        float alpha = 1.0f;
        if (ActiveMontageAsset->BlendInTime > 1e-5f && MontagePosition < ActiveMontageAsset->BlendInTime) {
            alpha = FMath::Clamp(MontagePosition / ActiveMontageAsset->BlendInTime, 0.0f, 1.0f);
        } else if (ActiveMontageAsset->BlendOutTime > 1e-5f && (len - MontagePosition) < ActiveMontageAsset->BlendOutTime) {
            alpha = FMath::Clamp((len - MontagePosition) / ActiveMontageAsset->BlendOutTime, 0.0f, 1.0f);
        }
        OutLocalPose = base_pose;
        for (int32 i = 0; i < OutLocalPose.Num() && i < mont_pose.Num(); ++i) {
            OutLocalPose[i] = BlendTransform(base_pose[i], mont_pose[i], static_cast<double>(alpha));
        }
    } else if (ActiveMontage) {
        ActiveMontage->EvaluatePose(MontagePosition, RefSkeleton, OutLocalPose, OutMorphWeights);
    } else if (StateMachine) {
        StateMachine->Evaluate(RefSkeleton, OutLocalPose, OutMorphWeights);
    } else {
        OutLocalPose = RefSkeleton.GetRefBonePose();
    }

    // Apply multi-slot montages (full-body or per-bone layered upper-body branch mask)
    for (const auto& slot : ActiveSlotMontages) {
        if (!slot.bPlaying || !slot.Montage || !slot.Montage->Sequence || slot.BlendAlpha <= 1e-4f) continue;
        TArray<FTransform> slot_pose;
        slot.Montage->Sequence->EvaluatePose(slot.Position, RefSkeleton, slot_pose, OutMorphWeights);
        const int32 branch_root = slot.BranchRootBone.IsNone()
            ? INDEX_NONE
            : RefSkeleton.FindBoneIndex(slot.BranchRootBone);
        if (branch_root != INDEX_NONE) {
            TArray<FTransform> blended;
            BlendPosesPerBone(RefSkeleton, OutLocalPose, slot_pose, branch_root,
                              slot.BlendDepth, slot.BlendAlpha, blended);
            OutLocalPose = std::move(blended);
        } else {
            for (int32 i = 0; i < OutLocalPose.Num() && i < slot_pose.Num(); ++i) {
                OutLocalPose[i] = BlendTransform(OutLocalPose[i], slot_pose[i], static_cast<double>(slot.BlendAlpha));
            }
        }
    }

    if (bEnableRootMotion) {
        StripRootMotionFromPose(OutLocalPose, RefSkeleton, 0);
    }
}

ooovio::Uuid7 UAnimInstance::Montage_PlayInSlot(UAnimMontage* Montage,
                                                FName SlotName,
                                                float InPlayRate,
                                                FName BranchRootBone,
                                                int32 BlendDepth,
                                                const ooovio::Uuid7& StartSectionId) {
    if (!Montage || !Montage->Sequence) return ooovio::Uuid7::Nil();
    // Replace any existing montage in the same slot
    ActiveSlotMontages.erase(
        std::remove_if(ActiveSlotMontages.begin(), ActiveSlotMontages.end(),
                       [&](const FAnimSlotMontageEntry& e) { return e.SlotName == SlotName; }),
        ActiveSlotMontages.end());

    FMontagePlayState st = PlayMontage(Montage, InPlayRate, StartSectionId);
    FAnimSlotMontageEntry entry;
    entry.SlotName = SlotName.IsNone() ? FName(TEXT("DefaultSlot")) : SlotName;
    entry.BranchRootBone = BranchRootBone;
    entry.BlendDepth = BlendDepth;
    entry.Montage = Montage;
    entry.CurrentSectionId = st.CurrentSectionId;
    entry.Position = st.Position;
    entry.PlayRate = st.PlayRate;
    entry.ElapsedTime = st.ElapsedTime;
    entry.BlendAlpha = (Montage->BlendInTime <= 1e-5f) ? 1.0f : 0.0f;
    entry.bPlaying = st.bPlaying;
    entry.bBlendingOut = st.bBlendingOut;
    entry.BlendOutElapsed = st.BlendOutElapsed;
    const ooovio::Uuid7 eid = entry.EntryId;
    ActiveSlotMontages.push_back(std::move(entry));
    return eid;
}

bool UAnimInstance::Montage_JumpToSection(const ooovio::Uuid7& SectionId, FName SlotName) {
    for (auto& slot : ActiveSlotMontages) {
        if (!slot.bPlaying || !slot.Montage) continue;
        if (!SlotName.IsNone() && slot.SlotName != SlotName) continue;
        if (const FMontageSection* sec = slot.Montage->FindSection(SectionId)) {
            slot.CurrentSectionId = sec->SectionId;
            slot.Position = sec->StartTime;
            slot.bBlendingOut = false;
            slot.BlendOutElapsed = 0.0f;
            return true;
        }
    }
    return false;
}

bool UAnimInstance::Montage_SetNextSection(const ooovio::Uuid7& FromSectionId,
                                           const ooovio::Uuid7& NextSectionId,
                                           FName SlotName) {
    for (auto& slot : ActiveSlotMontages) {
        if (!slot.bPlaying || !slot.Montage) continue;
        if (!SlotName.IsNone() && slot.SlotName != SlotName) continue;
        if (slot.Montage->FindSection(FromSectionId)) {
            slot.Montage->SetNextSection(FromSectionId, NextSectionId);
            return true;
        }
    }
    return false;
}

void UAnimInstance::Montage_StopSlot(FName SlotName, bool bImmediate) {
    for (auto it = ActiveSlotMontages.begin(); it != ActiveSlotMontages.end(); ) {
        if (SlotName.IsNone() || it->SlotName == SlotName) {
            if (bImmediate || !it->Montage || it->Montage->BlendOutTime <= 1e-5f) {
                it = ActiveSlotMontages.erase(it);
                continue;
            }
            it->bBlendingOut = true;
            it->BlendOutElapsed = 0.0f;
        }
        ++it;
    }
}

float UAnimInstance::Montage_Play(UAnimSequence* MontageSeq, float InPlayRate) {
    if (!MontageSeq) return 0.f;
    ActiveMontageAsset = nullptr;
    ActiveMontage = MontageSeq;
    MontagePosition = 0.f;
    MontagePlayRate = InPlayRate;
    return MontageSeq->GetPlayLength();
}

float UAnimInstance::Montage_PlayAsset(UAnimMontage* Montage, float InPlayRate) {
    if (!Montage || !Montage->Sequence) return 0.f;
    ActiveMontage = nullptr;
    ActiveMontageAsset = Montage;
    MontagePosition = 0.f;
    MontagePlayRate = InPlayRate;
    return Montage->GetPlayLength();
}

void UAnimInstance::Montage_Stop() {
    ActiveMontage = nullptr;
    ActiveMontageAsset = nullptr;
    MontagePosition = 0.f;
}

bool UAnimInstance::Montage_IsPlaying(const UAnimSequence* MontageSeq) const {
    if (ActiveMontageAsset) {
        return MontageSeq == nullptr || ActiveMontageAsset->Sequence == MontageSeq;
    }
    if (!ActiveMontage) return false;
    return MontageSeq == nullptr || ActiveMontage == MontageSeq;
}

void USkeletalMeshComponent::SetAnimInstanceClass(UClass* NewClass) {
    if (!NewClass) { AnimScriptInstance = nullptr; return; }
    AnimScriptInstance = Cast<UAnimInstance>(NewObject<UAnimInstance>(this, NewClass));
    if (AnimScriptInstance) {
        AnimScriptInstance->OwningComponent = this;
        AnimScriptInstance->NativeInitializeAnimation();
    }
}

UAnimInstance* USkeletalMeshComponent::GetAnimInstance() const {
    if (!AnimScriptInstance) {
        auto* self = const_cast<USkeletalMeshComponent*>(this);
        self->AnimScriptInstance = NewObject<UAnimInstance>(self, FName(TEXT("DefaultAnimInstance")));
        if (self->AnimScriptInstance) {
            self->AnimScriptInstance->OwningComponent = self;
            self->AnimScriptInstance->NativeInitializeAnimation();
        }
    }
    return AnimScriptInstance;
}

void USkeletalMeshComponent::PlayAnimation(UAnimSequence* NewAnimToPlay, bool bLooping) {
    SingleNodeAnim = NewAnimToPlay;
    SingleNodeTime = 0.f;
    bSingleNodeLooping = bLooping;
    bPlaying = (NewAnimToPlay != nullptr);
}

void USkeletalMeshComponent::Stop() { bPlaying = false; }

float USkeletalMeshComponent::PlayMontageAsset(UAnimMontage* Montage, float InPlayRate, FName StartSectionName) {
    (void)StartSectionName;
    if (!Montage) return 0.f;
    const float play_rate = (InPlayRate > 1e-4f) ? InPlayRate : 1.f;
    ActiveMontage = Montage;
    ActiveMontageTime = 0.f;
    ActiveMontageRate = play_rate;
    bActiveMontagePlaying = true;
    if (AnimScriptInstance && Montage->Sequence) {
        AnimScriptInstance->Montage_PlayAsset(Montage, play_rate);
    }
    const float raw_len = Montage->GetPlayLength();
    const float eff_len = (raw_len > 1e-4f) ? raw_len : 0.65f;
    return eff_len / play_rate;
}

void USkeletalMeshComponent::StopMontageAsset(UAnimMontage* Montage) {
    if (Montage && ActiveMontage != Montage) return;
    bActiveMontagePlaying = false;
    ActiveMontage = nullptr;
    ActiveMontageTime = 0.f;
    if (AnimScriptInstance) {
        AnimScriptInstance->Montage_Stop();
    }
}

bool USkeletalMeshComponent::IsPlayingMontage(const UAnimMontage* Montage) const {
    if (bActiveMontagePlaying && ActiveMontage) {
        return Montage == nullptr || ActiveMontage == Montage;
    }
    if (AnimScriptInstance && AnimScriptInstance->ActiveMontageAsset) {
        return Montage == nullptr || AnimScriptInstance->ActiveMontageAsset == Montage;
    }
    return false;
}

void USkeletalMeshComponent::SetMorphTarget(FName MorphTargetName, float Value) {
    if (!SkinnedAsset) return;
    const auto& targets = SkinnedAsset->GetMorphTargets();
    for (int32 i = 0; i < targets.Num(); ++i) {
        if (targets[i] && targets[i]->GetFName() == MorphTargetName) {
            if (MorphTargetWeights.Num() < targets.Num()) MorphTargetWeights.SetNumZeroed(targets.Num());
            MorphTargetWeights[i] = Value;
            ActiveMorphTargets.Add(targets[i].Get(), i);
            bRenderDynamicDataDirty = true;
            return;
        }
    }
}

float USkeletalMeshComponent::GetMorphTarget(FName MorphTargetName) const {
    if (!SkinnedAsset) return 0.f;
    const auto& targets = SkinnedAsset->GetMorphTargets();
    for (int32 i = 0; i < targets.Num(); ++i) {
        if (targets[i] && targets[i]->GetFName() == MorphTargetName) {
            return MorphTargetWeights.IsValidIndex(i) ? MorphTargetWeights[i] : 0.f;
        }
    }
    return 0.f;
}

namespace {
struct FNativeAnimBPInstance {
    bool bound = false;
    ooovio::ParsedAnimBPGraph graph;
    std::unordered_map<std::string, UAnimSequence*> state_sequences;
    std::unordered_map<std::string, UBlendSpace*> state_blendspaces;
    std::shared_ptr<ooovio::FVioBlueprintAsset> kismet_asset;
    std::unordered_map<std::string, ooovio::FVioScriptValue> anim_vars;
    std::string active_state;
    std::string prev_state;
    float state_time = 0.0f;
    float prev_state_time = 0.0f;
    float blend_alpha = 1.0f;
    float blend_duration = 0.15f;
    uint32_t transition_count = 0;
    bool kismet_evaluated = false;
};

struct FComponentLiveAnimSidecar {
    ooovio::FVioAnimGraphParams params{};
    ooovio::FVioFootIKTelemetry foot_ik{};
    FNativeAnimBPInstance native_bp{};
    bool has_manual_aim = false;
    float manual_aim_yaw = 0.0f;
    float manual_aim_pitch = 0.0f;
    bool has_foot_ik_override = false;
    bool foot_ik_enabled = true;
};
std::mutex& LiveAnimSidecarMutex() { static std::mutex M; return M; }
std::unordered_map<ooovio::Uuid7, FComponentLiveAnimSidecar>& LiveAnimSidecarMap() {
    static std::unordered_map<ooovio::Uuid7, FComponentLiveAnimSidecar> S;
    return S;
}

static std::string ToLowerAsciiAnim(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool EvaluateNativeTransitionRule(const ooovio::ParsedAnimTransitionRule& tr,
                                         const std::unordered_map<std::string, ooovio::FVioScriptValue>& vars,
                                         float state_time) {
    auto lookupBool = [&](const std::string& name, bool& found, bool& val) {
        auto it = vars.find(name);
        if (it != vars.end()) {
            found = true;
            if (it->second.IsBool()) val = it->second.AsBool();
            else if (it->second.IsInt() || it->second.IsDouble()) val = (it->second.AsDouble() > static_cast<double>(tr.speed_threshold));
            else val = false;
            return;
        }
        std::string low = ToLowerAsciiAnim(name);
        for (const auto& [k, v] : vars) {
            if (ToLowerAsciiAnim(k) == low) {
                found = true;
                if (v.IsBool()) val = v.AsBool();
                else if (v.IsInt() || v.IsDouble()) val = (v.AsDouble() > static_cast<double>(tr.speed_threshold));
                else val = false;
                return;
            }
        }
    };

    if (!tr.condition_var.empty()) {
        bool found = false, cond = false;
        lookupBool(tr.condition_var, found, cond);
        if (found) return tr.invert ? !cond : cond;
    }

    // Semantic fallback when compiled transition graph lacks an explicit K2 variable ref
    const std::string lf = ToLowerAsciiAnim(tr.from_state);
    const std::string lt = ToLowerAsciiAnim(tr.to_state);
    double spd = 0.0;
    if (auto it = vars.find("GroundSpeed"); it != vars.end()) spd = it->second.AsDouble();
    bool falling = false;
    if (auto it = vars.find("bIsFalling"); it != vars.end()) falling = it->second.AsBool();
    const bool moving = spd > static_cast<double>(tr.speed_threshold);

    const bool from_air = (lf.find("jump") != std::string::npos || lf.find("fall") != std::string::npos ||
                           lf.find("air") != std::string::npos || lf.find("apex") != std::string::npos) &&
                          (lf.find("land") == std::string::npos);
    if (lt.find("jump") != std::string::npos && lt.find("land") == std::string::npos && lt.find("apex") == std::string::npos) {
        return !from_air && falling;
    }
    if (lt.find("apex") != std::string::npos || lt.find("fall") != std::string::npos || lt.find("loop") != std::string::npos) {
        return from_air && falling && state_time > 0.15f;
    }
    if (lt.find("land") != std::string::npos) {
        return from_air && !falling;
    }
    if (lf.find("idle") != std::string::npos && (lt.find("run") != std::string::npos || lt.find("walk") != std::string::npos || lt.find("move") != std::string::npos || lt.find("loco") != std::string::npos)) {
        return !falling && moving;
    }
    if ((lf.find("run") != std::string::npos || lf.find("walk") != std::string::npos || lf.find("move") != std::string::npos || lf.find("loco") != std::string::npos) && lt.find("idle") != std::string::npos) {
        return !falling && !moving;
    }
    if (lf.find("land") != std::string::npos && lt.find("idle") != std::string::npos) {
        return !falling && !moving && state_time > 0.15f;
    }
    if (lf.find("land") != std::string::npos && (lt.find("run") != std::string::npos || lt.find("walk") != std::string::npos)) {
        return !falling && moving && state_time > 0.15f;
    }
    return false;
}

static void EvaluateNativeStatePose(const FNativeAnimBPInstance& bp,
                                    const std::string& state_name,
                                    float eval_time,
                                    float speed,
                                    float direction_deg,
                                    const FReferenceSkeleton& ref_skel,
                                    TArray<FTransform>& out_pose,
                                    TMap<FName, float>* out_morphs) {
    if (auto bs_it = bp.state_blendspaces.find(state_name); bs_it != bp.state_blendspaces.end() && bs_it->second && !bs_it->second->Samples.IsEmpty()) {
        const float norm_t = std::fmod(std::max(0.0f, eval_time), 1.0f);
        bs_it->second->EvaluatePose(FVector2D(static_cast<double>(speed), static_cast<double>(direction_deg)), norm_t, ref_skel, out_pose);
        return;
    }
    if (auto seq_it = bp.state_sequences.find(state_name); seq_it != bp.state_sequences.end() && seq_it->second) {
        seq_it->second->EvaluatePose(eval_time, ref_skel, out_pose, out_morphs);
        return;
    }
    out_pose = ref_skel.GetRefBonePose();
}

int32 FindFirstValidBone(const FReferenceSkeleton& ref_skel, const char* const* candidates, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        int32 idx = ref_skel.FindBoneIndex(FName(candidates[i]));
        if (idx != INDEX_NONE) return idx;
    }
    return INDEX_NONE;
}
} // namespace

// Helper used by TickAnimation to drive live AnimGraph params, upper-body montage layering, AimOffset & Foot-IK
static double NormalizeAngleDegAnim(double deg) {
    double a = std::fmod(deg + 180.0, 360.0);
    if (a < 0.0) a += 360.0;
    return a - 180.0;
}

namespace ooovio {
FVioAnimGraphParams GetAnimGraphParameters(const Uuid7& comp_id) {
    std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
    auto it = LiveAnimSidecarMap().find(comp_id);
    return it != LiveAnimSidecarMap().end() ? it->second.params : FVioAnimGraphParams{};
}

void SetComponentAimOffset(const Uuid7& comp_id, float aim_yaw_deg, float aim_pitch_deg) {
    if (!comp_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
    auto& st = LiveAnimSidecarMap()[comp_id];
    st.has_manual_aim = true;
    st.manual_aim_yaw = std::clamp(aim_yaw_deg, -90.0f, 90.0f);
    st.manual_aim_pitch = std::clamp(aim_pitch_deg, -60.0f, 60.0f);
    st.params.aim_yaw_deg = st.manual_aim_yaw;
    st.params.aim_pitch_deg = st.manual_aim_pitch;
}

void SetComponentFootIKEnabled(const Uuid7& comp_id, bool enabled) {
    if (!comp_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
    auto& st = LiveAnimSidecarMap()[comp_id];
    st.has_foot_ik_override = true;
    st.foot_ik_enabled = enabled;
}

FVioFootIKTelemetry GetLastFootIKTelemetry(const Uuid7& comp_id) {
    std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
    auto it = LiveAnimSidecarMap().find(comp_id);
    return it != LiveAnimSidecarMap().end() ? it->second.foot_ik : FVioFootIKTelemetry{};
}

bool BindNativeAnimBlueprintToComponent(USkeletalMeshComponent* comp, const std::string& anim_bp_path) {
    if (!comp || !comp->ObjectId.IsValid() || anim_bp_path.empty()) return false;
    ParsedAnimBPGraph graph;
    if (!InspectAnimBlueprintGraph(anim_bp_path, graph)) return false;

    FNativeAnimBPInstance inst;
    inst.bound = true;
    inst.graph = std::move(graph);

    auto loadSeq = [](const std::string& p) -> UAnimSequence* {
        if (p.empty()) return nullptr;
        auto* s = LoadObject<UAnimSequence>(nullptr, p.c_str());
        return (s && !s->BoneTracks.IsEmpty()) ? s : nullptr;
    };
    UAnimSequence* fallback_idle = loadSeq(inst.graph.idle_sequence_path);
    if (!fallback_idle) {
        for (const auto& sp : inst.graph.sequence_paths) {
            fallback_idle = loadSeq(sp);
            if (fallback_idle) break;
        }
    }
    if (inst.graph.states.empty()) {
        ParsedAnimBPState s_idle;
        s_idle.name = "Idle";
        s_idle.sequence_path = inst.graph.idle_sequence_path;
        inst.graph.states.push_back(s_idle);
        if (!inst.graph.run_sequence_path.empty() || !inst.graph.run_blendspace_path.empty()) {
            ParsedAnimBPState s_run;
            s_run.name = "Run";
            s_run.sequence_path = inst.graph.run_sequence_path;
            s_run.blendspace_path = inst.graph.run_blendspace_path;
            inst.graph.states.push_back(s_run);
        }
        if (inst.graph.entry_state_name.empty()) inst.graph.entry_state_name = "Idle";
    }
    for (const auto& st : inst.graph.states) {
        if (!st.blendspace_path.empty()) {
            if (auto* bs = LoadObject<UBlendSpace>(nullptr, st.blendspace_path.c_str())) {
                inst.state_blendspaces[st.name] = bs;
            }
        }
        UAnimSequence* seq = loadSeq(st.sequence_path);
        if (!seq && fallback_idle) seq = fallback_idle;
        if (seq) inst.state_sequences[st.name] = seq;
    }

    inst.active_state = !inst.graph.entry_state_name.empty()
        ? inst.graph.entry_state_name
        : inst.graph.states[0].name;
    inst.blend_alpha = 1.0f;

    // Decode any Kismet BlueprintUpdateAnimation / EvaluateGraphExposedInputs_* bytecode on the AnimBP
    if (!inst.graph.kismet_update_functions.empty()) {
        std::string disk_p = ResolveContentPackagePathToDisk(anim_bp_path, ".uasset");
        if (!disk_p.empty()) {
            inst.kismet_asset = LoadBlueprintAssetRuntime(disk_p);
        }
    }

    {
        std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
        LiveAnimSidecarMap()[comp->ObjectId].native_bp = std::move(inst);
    }
    comp->bPlaying = true;
    return true;
}

FVioNativeAnimBPTelemetry GetNativeAnimBPTelemetry(const Uuid7& comp_id) {
    FVioNativeAnimBPTelemetry out;
    std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
    auto it = LiveAnimSidecarMap().find(comp_id);
    if (it == LiveAnimSidecarMap().end() || !it->second.native_bp.bound) return out;
    const auto& bp = it->second.native_bp;
    out.bound = true;
    out.anim_bp_path = bp.graph.asset_path;
    out.active_state = bp.active_state;
    out.prev_state = bp.prev_state;
    out.blend_alpha = bp.blend_alpha;
    out.state_time = bp.state_time;
    out.transition_count = bp.transition_count;
    out.state_count = static_cast<uint32_t>(bp.graph.states.size());
    out.slot_count = static_cast<uint32_t>(bp.graph.slot_names.size());
    out.kismet_evaluated = bp.kismet_evaluated;
    out.slot_names = bp.graph.slot_names;
    return out;
}
} // namespace ooovio

namespace {

struct FPendingRagdollImpulse {
    FVector Impulse = FVector::ZeroVector;
    FVector Location = FVector::ZeroVector;
    FName BoneName = NAME_None;
    bool bVelChange = false;
    bool bHasLocation = false;
};

struct FActiveSkeletalRagdoll {
    UWorld* World = nullptr;
    ooovio::FVioRagdollHandle Handle;
    std::vector<FPendingRagdollImpulse> PendingImpulses;
    std::vector<FTransform> InitialPoseCS;
    std::unordered_map<int32, double> SavedInvMass;
    bool bSpawned = false;
    bool bAppliedInitialKick = false;
    double GroundZ = 0.0;
};

std::unordered_map<ooovio::Uuid7, FActiveSkeletalRagdoll>& GetRagdollRegistry() {
    static std::unordered_map<ooovio::Uuid7, FActiveSkeletalRagdoll> S;
    return S;
}

void ApplyImpulseToRagdollBody(ooovio::VioArticulatedWorld& pw,
                               const ooovio::FVioRagdollHandle& handle,
                               const FReferenceSkeleton& ref_skel,
                               const FPendingRagdollImpulse& imp) {
    if (handle.bone_to_body.empty()) return;
    ooovio::Uuid7 target_body;
    if (!imp.BoneName.IsNone()) {
        int32 bi = ref_skel.FindBoneIndex(imp.BoneName);
        if (bi != INDEX_NONE) {
            if (auto it = handle.bone_to_body.find(bi); it != handle.bone_to_body.end()) {
                target_body = it->second;
            }
        }
    }
    if (!target_body.IsValid() && imp.bHasLocation) {
        double best_d2 = 1e30;
        for (const auto& [bidx, bid] : handle.bone_to_body) {
            (void)bidx;
            if (auto* b = pw.FindBody(bid)) {
                const double d2 = (b->position - imp.Location).SizeSquared();
                if (d2 < best_d2) { best_d2 = d2; target_body = bid; }
            }
        }
    }
    if (!target_body.IsValid()) {
        // Prefer pelvis/torso root body (lowest bone index)
        int32 min_bi = INT32_MAX;
        for (const auto& [bidx, bid] : handle.bone_to_body) {
            if (bidx < min_bi) { min_bi = bidx; target_body = bid; }
        }
    }
    if (!target_body.IsValid()) return;

    // Clamp impulse so UE's 100,000+ game-force impulses translate into a crisp, realistic blast velocity (<= 380 cm/s)
    FVector dir = imp.Impulse.GetSafeNormal();
    if (dir.IsNearlyZero()) return;
    const double raw_mag = imp.Impulse.Size();
    const double eff_dv = imp.bVelChange
        ? std::min(raw_mag, 380.0)
        : std::clamp(raw_mag / 300.0, 90.0, 380.0);

    // Distribute 65% velocity kick to targeted body and 35% across the ragdoll so the whole body launches cleanly
    for (const auto& [bidx, bid] : handle.bone_to_body) {
        (void)bidx;
        if (auto* b = pw.FindBody(bid)) {
            const double scale = (bid == target_body) ? 1.0 : 0.45;
            b->linear_velocity += FVector(dir.X * eff_dv * scale, dir.Y * eff_dv * scale,
                                          std::max(dir.Z * eff_dv * scale, 45.0 * scale));
            if (bid == target_body) {
                FVector spin_axis = FVector::CrossProduct(FVector::UpVector, dir).GetSafeNormal();
                if (spin_axis.IsNearlyZero()) spin_axis = FVector(1.0, 0.0, 0.0);
                b->angular_velocity += spin_axis * (eff_dv * 0.015);
            }
        }
    }
}

void DestroyRagdollEntry(FActiveSkeletalRagdoll& entry) {
    if (entry.World && entry.bSpawned) {
        // Verify world is still registered/alive in ObjectRegistry before touching ArticulatedPhysics
        bool world_alive = false;
        std::vector<UObject*> all_objs;
        ooovio::ObjectRegistry::Get().GetAllObjects(all_objs);
        for (UObject* o : all_objs) {
            if (o == entry.World && !o->IsGarbage()) { world_alive = true; break; }
        }
        if (world_alive) {
            auto& pw = entry.World->GetArticulatedPhysics();
            for (const auto& jid : entry.Handle.joint_ids) pw.RemoveJoint(jid);
            for (const auto& [bi, bid] : entry.Handle.bone_to_body) {
                (void)bi;
                pw.RemoveBody(bid);
            }
        }
    }
    entry.Handle.bone_to_body.clear();
    entry.Handle.joint_ids.clear();
    entry.SavedInvMass.clear();
    entry.InitialPoseCS.clear();
    entry.bSpawned = false;
    entry.bAppliedInitialKick = false;
}

std::vector<int32> CollectDescendantBones(const FReferenceSkeleton& ref_skel,
                                          int32 root_bone,
                                          bool include_self) {
    std::vector<int32> out;
    const int32 n = ref_skel.GetNum();
    if (root_bone < 0 || root_bone >= n) return out;
    std::vector<uint8_t> in_sub(static_cast<size_t>(n), 0u);
    in_sub[static_cast<size_t>(root_bone)] = 1u;
    if (include_self) out.push_back(root_bone);
    for (int32 i = root_bone + 1; i < n; ++i) {
        int32 p = ref_skel.GetParentIndex(i);
        if (p >= 0 && p < n && in_sub[static_cast<size_t>(p)]) {
            in_sub[static_cast<size_t>(i)] = 1u;
            out.push_back(i);
        }
    }
    return out;
}

} // namespace

void USkeletalMeshComponent::FBodyInstance::SetInstanceSimulatePhysics(bool bSimulate) {
    bSimulatePhysics = bSimulate;
    if (!OwnerComp || BoneIndex == INDEX_NONE) return;
    if (bSimulate) {
        OwnerComp->DisabledPhysicsBoneIndices.erase(BoneIndex);
        OwnerComp->SimulatedBoneIndices.insert(BoneIndex);
        OwnerComp->bSimulatePhysics = true;
    } else {
        OwnerComp->SimulatedBoneIndices.erase(BoneIndex);
        if (OwnerComp->SimulatedBoneIndices.empty()) {
            OwnerComp->SetAllBodiesSimulatePhysics(false);
        }
    }
}

void USkeletalMeshComponent::FBodyInstance::AddImpulse(FVector Impulse, bool bVelChange) {
    if (OwnerComp) OwnerComp->AddImpulse(Impulse, BoneName, bVelChange);
}

FTransform USkeletalMeshComponent::FBodyInstance::GetUnrealWorldTransform() const {
    if (!OwnerComp) return FTransform::Identity;
    if (BoneIndex >= 0 && OwnerComp->ComponentSpaceTransforms.IsValidIndex(BoneIndex)) {
        return OwnerComp->ComponentSpaceTransforms[BoneIndex] * OwnerComp->GetComponentTransform();
    }
    return OwnerComp->GetComponentTransform();
}

USkeletalMeshComponent::~USkeletalMeshComponent() {
    auto& reg = GetRagdollRegistry();
    if (auto it = reg.find(ObjectId); it != reg.end()) {
        DestroyRagdollEntry(it->second);
        reg.erase(it);
    }
}

void USkeletalMeshComponent::SnapshotPose(FPoseSnapshot& Snapshot) {
    Snapshot.LocalTransforms.Empty();
    Snapshot.BoneNames.Empty();
    if (!SkinnedAsset) {
        Snapshot.bIsValid = true;
        return;
    }
    const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
    const int32 NumBones = RefSkel.GetNum();
    Snapshot.SkeletalMeshName = SkinnedAsset->GetFName();
    Snapshot.BoneNames.Reserve(NumBones);
    for (int32 i = 0; i < NumBones; ++i) {
        Snapshot.BoneNames.Add(RefSkel.RefBoneInfo[i].Name);
    }
    if (BoneSpaceTransforms.Num() == NumBones) {
        Snapshot.LocalTransforms = BoneSpaceTransforms;
    } else {
        Snapshot.LocalTransforms = RefSkel.GetRefBonePose();
    }
    Snapshot.bIsValid = true;
}

USkeletalMeshComponent::FBodyInstance* USkeletalMeshComponent::GetBodyInstance(FName BoneName, bool bGetWelded, int32 Index) const {
    (void)bGetWelded;
    int32 bi = Index;
    if (bi == INDEX_NONE && SkinnedAsset && !BoneName.IsNone()) {
        bi = SkinnedAsset->GetRefSkeleton().FindBoneIndex(BoneName);
    }
    if (bi == INDEX_NONE) bi = 0;
    auto& inst = BodyInstances[bi];
    inst.OwnerComp = const_cast<USkeletalMeshComponent*>(this);
    inst.BoneIndex = bi;
    if (SkinnedAsset && bi >= 0 && bi < SkinnedAsset->GetRefSkeleton().GetNum()) {
        inst.BoneName = SkinnedAsset->GetRefSkeleton().RefBoneInfo[bi].Name;
    } else {
        inst.BoneName = BoneName;
    }
    inst.bPhysicsDisabled = (DisabledPhysicsBoneIndices.count(bi) > 0);
    inst.bSimulatePhysics = !inst.bPhysicsDisabled &&
        (bSimulatePhysics && (SimulatedBoneIndices.empty() || SimulatedBoneIndices.count(bi) > 0));
    inst.PhysicsBlendWeight = PhysicsBlendWeight;
    return &inst;
}

void USkeletalMeshComponent::SetAllBodiesSimulatePhysics(bool bNewSimulate) {
    if (!bNewSimulate) {
        bSimulatePhysics = false;
        SimulatedBoneIndices.clear();
        for (auto& [bi, inst] : BodyInstances) inst.bSimulatePhysics = false;
        auto& reg = GetRagdollRegistry();
        if (auto it = reg.find(ObjectId); it != reg.end()) {
            DestroyRagdollEntry(it->second);
            reg.erase(it);
        }
        return;
    }

    bSimulatePhysics = true;
    SimulatedBoneIndices.clear(); // Empty set with bSimulatePhysics=true means full-body simulation
    for (auto& [bi, inst] : BodyInstances) {
        inst.bSimulatePhysics = (DisabledPhysicsBoneIndices.count(bi) == 0);
    }
    auto& entry = GetRagdollRegistry()[ObjectId];
    entry.InitialPoseCS.clear();
    if (SkinnedAsset) {
        const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
        const int32 NumBones = RefSkel.GetNum();
        if (!bRefreshTransformDirty && ComponentSpaceTransforms.Num() == NumBones) {
            entry.InitialPoseCS.assign(ComponentSpaceTransforms.begin(), ComponentSpaceTransforms.end());
        } else if (AnimScriptInstance && !AnimScriptInstance->PoseSnapshots.IsEmpty()) {
            // Hydrate initial ragdoll pose from first valid AnimInstance PoseSnapshot (e.g., ARogueMonsterCorpse)
            for (const auto& kv : AnimScriptInstance->PoseSnapshots) {
                const FPoseSnapshot& snap = kv.Value;
                if (snap.bIsValid && snap.LocalTransforms.Num() == NumBones) {
                    entry.InitialPoseCS.resize(static_cast<size_t>(NumBones), FTransform::Identity);
                    for (int32 i = 0; i < NumBones; ++i) {
                        const int32 p = RefSkel.GetParentIndex(i);
                        entry.InitialPoseCS[static_cast<size_t>(i)] = (p >= 0 && p < i)
                            ? (snap.LocalTransforms[i] * entry.InitialPoseCS[static_cast<size_t>(p)])
                            : snap.LocalTransforms[i];
                    }
                    break;
                }
            }
        }
    }
}

void USkeletalMeshComponent::SetAllBodiesBelowSimulatePhysics(const FName& InBoneName, bool bNewSimulate, bool bIncludeSelf) {
    if (!SkinnedAsset) {
        bSimulatePhysics = bNewSimulate;
        return;
    }
    const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
    const int32 root_bi = RefSkel.FindBoneIndex(InBoneName);
    if (root_bi == INDEX_NONE) {
        SetAllBodiesSimulatePhysics(bNewSimulate);
        return;
    }
    std::vector<int32> sub = CollectDescendantBones(RefSkel, root_bi, bIncludeSelf);
    if (bNewSimulate) {
        for (int32 bi : sub) {
            if (DisabledPhysicsBoneIndices.count(bi) == 0) {
                SimulatedBoneIndices.insert(bi);
            }
        }
        bSimulatePhysics = !SimulatedBoneIndices.empty();
    } else {
        for (int32 bi : sub) SimulatedBoneIndices.erase(bi);
        if (SimulatedBoneIndices.empty()) {
            SetAllBodiesSimulatePhysics(false);
        }
    }
}

void USkeletalMeshComponent::SetAllBodiesBelowPhysicsDisabled(const FName& InBoneName, bool bDisabled, bool bIncludeSelf) {
    if (!SkinnedAsset) return;
    const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
    const int32 root_bi = RefSkel.FindBoneIndex(InBoneName);
    if (root_bi == INDEX_NONE) return;
    std::vector<int32> sub = CollectDescendantBones(RefSkel, root_bi, bIncludeSelf);
    for (int32 bi : sub) {
        if (bDisabled) {
            DisabledPhysicsBoneIndices.insert(bi);
            SimulatedBoneIndices.erase(bi);
        } else {
            DisabledPhysicsBoneIndices.erase(bi);
        }
    }
}

void USkeletalMeshComponent::SetAllBodiesBelowPhysicsBlendWeight(const FName& InBoneName, float InPhysicsBlendWeight,
                                                                 bool bSkipCustomPhysicsType, bool bIncludeSelf) {
    (void)bSkipCustomPhysicsType;
    PhysicsBlendWeight = std::clamp(InPhysicsBlendWeight, 0.0f, 1.0f);
    if (!SkinnedAsset) return;
    const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
    const int32 root_bi = RefSkel.FindBoneIndex(InBoneName);
    if (root_bi == INDEX_NONE) return;
    for (int32 bi : CollectDescendantBones(RefSkel, root_bi, bIncludeSelf)) {
        if (auto it = BodyInstances.find(bi); it != BodyInstances.end()) {
            it->second.PhysicsBlendWeight = PhysicsBlendWeight;
        }
    }
}

void USkeletalMeshComponent::SetPhysicsBlendWeight(float InWeight) {
    PhysicsBlendWeight = std::clamp(InWeight, 0.0f, 1.0f);
    for (auto& [bi, inst] : BodyInstances) {
        inst.PhysicsBlendWeight = PhysicsBlendWeight;
    }
}

void USkeletalMeshComponent::AddImpulse(FVector Impulse, FName BoneName, bool bVelChange) {
    FPendingRagdollImpulse imp{Impulse, GetComponentLocation(), BoneName, bVelChange, false};
    auto& entry = GetRagdollRegistry()[ObjectId];
    if (entry.bSpawned && entry.World && SkinnedAsset) {
        ApplyImpulseToRagdollBody(entry.World->GetArticulatedPhysics(), entry.Handle,
                                  SkinnedAsset->GetRefSkeleton(), imp);
        entry.bAppliedInitialKick = true;
    } else {
        entry.PendingImpulses.push_back(imp);
    }
}

void USkeletalMeshComponent::AddImpulseAtLocation(FVector Impulse, FVector Location, FName BoneName) {
    FPendingRagdollImpulse imp{Impulse, Location, BoneName, false, true};
    auto& entry = GetRagdollRegistry()[ObjectId];
    if (entry.bSpawned && entry.World && SkinnedAsset) {
        ApplyImpulseToRagdollBody(entry.World->GetArticulatedPhysics(), entry.Handle,
                                  SkinnedAsset->GetRefSkeleton(), imp);
        entry.bAppliedInitialKick = true;
    } else {
        entry.PendingImpulses.push_back(imp);
    }
}

void USkeletalMeshComponent::TickAnimation(float DeltaSeconds) {
    if (!SkinnedAsset) return;
    const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
    const int32 NumBones = RefSkel.GetNum();
    TMap<FName, float> morphs;
    bool updated = false;
    if (bSimulatePhysics) {
        const bool is_partial_body = !SimulatedBoneIndices.empty();
        // When partial-body physics is active (or blend weight < 1), first evaluate kinematic animation pose!
        std::vector<FTransform> anim_cs;
        if (is_partial_body || PhysicsBlendWeight < 0.999f) {
            if (BoneSpaceTransforms.Num() != NumBones) BoneSpaceTransforms = RefSkel.GetRefBonePose();
            if (AnimScriptInstance) {
                AnimScriptInstance->NativeUpdateAnimation(DeltaSeconds);
                AnimScriptInstance->EvaluatePose(RefSkel, BoneSpaceTransforms, &morphs);
            } else if (SingleNodeAnim && bPlaying) {
                SingleNodeTime += DeltaSeconds;
                SingleNodeAnim->EvaluatePose(SingleNodeTime, RefSkel, BoneSpaceTransforms, &morphs);
            }
            anim_cs.resize(static_cast<size_t>(NumBones), FTransform::Identity);
            for (int32 i = 0; i < NumBones; ++i) {
                const int32 p = RefSkel.GetParentIndex(i);
                anim_cs[static_cast<size_t>(i)] = (p >= 0 && p < i)
                    ? (BoneSpaceTransforms[i] * anim_cs[static_cast<size_t>(p)])
                    : BoneSpaceTransforms[i];
            }
        }

        UWorld* world = GetWorld();
        auto& entry = GetRagdollRegistry()[ObjectId];
        if (world && NumBones > 0) {
            auto& pw = world->GetArticulatedPhysics();
            if (!entry.bSpawned) {
                entry.World = world;
                const FTransform comp_to_world = GetComponentTransform();
                // Probe arena floor below component to ensure ragdoll never sinks beneath ground plane
                entry.GroundZ = comp_to_world.Translation.Z;
                FHitResult floor_hit;
                FCollisionQueryParams fp;
                if (GetOwner()) fp.AddIgnoredActor(GetOwner());
                if (world->LineTraceSingleByChannel(floor_hit,
                        comp_to_world.Translation + FVector(0.0, 0.0, 120.0),
                        comp_to_world.Translation - FVector(0.0, 0.0, 400.0),
                        ECC_Visibility, fp)) {
                    entry.GroundZ = floor_hit.ImpactPoint.Z;
                }

                // Prefer parsed UE5 UPhysicsAsset on the USkeletalMesh; synthesize multi-body ragdoll if absent
                auto* skm = Cast<USkeletalMesh>(SkinnedAsset);
                if (skm && skm->PhysicsAsset && !skm->PhysicsAsset->bodies.empty()) {
                    entry.Handle = ooovio::SpawnRagdollFromPhysicsAsset(pw, *skm->PhysicsAsset, RefSkel, comp_to_world);
                } else {
                    ooovio::FVioPhysicsAssetData synth;
                    synth.asset_name = "SynthRagdoll";
                    const int32 step = std::max(1, NumBones / 10);
                    for (int32 b = 0; b < NumBones; b += step) {
                        ooovio::FVioBodySetupData bd;
                        bd.bone_name = RefSkel.RefBoneInfo[b].Name.ToString().Std();
                        ooovio::FVioBodySphylElem cap;
                        cap.radius = 12.0;
                        cap.length = 22.0;
                        bd.capsules.push_back(cap);
                        synth.bodies.push_back(std::move(bd));
                    }
                    entry.Handle = ooovio::SpawnRagdollFromPhysicsAsset(pw, synth, RefSkel, comp_to_world);
                }
                entry.bSpawned = !entry.Handle.bone_to_body.empty();

                if (entry.bSpawned) {
                    // Save original inverse masses and apply uniform root-bone translation delta if InitialPoseCS differs
                    const auto& ref_pose0 = RefSkel.GetRefBonePose();
                    std::vector<FTransform> ref_cs0(static_cast<size_t>(NumBones), FTransform::Identity);
                    for (int32 i = 0; i < NumBones; ++i) {
                        const int32 p = RefSkel.GetParentIndex(i);
                        ref_cs0[static_cast<size_t>(i)] = (p >= 0 && p < i)
                            ? (ref_pose0[i] * ref_cs0[static_cast<size_t>(p)])
                            : ref_pose0[i];
                    }
                    const auto& init_pose = (!entry.InitialPoseCS.empty() && static_cast<int32>(entry.InitialPoseCS.size()) == NumBones)
                        ? entry.InitialPoseCS
                        : anim_cs;
                    FVector uniform_delta_ws = FVector::ZeroVector;
                    if (!init_pose.empty()) {
                        int32 min_bi = INT32_MAX;
                        for (const auto& [bidx, bid] : entry.Handle.bone_to_body) {
                            (void)bid;
                            if (bidx >= 0 && bidx < static_cast<int32>(init_pose.size()) && bidx < min_bi) {
                                min_bi = bidx;
                            }
                        }
                        if (min_bi != INT32_MAX) {
                            const FVector d_cs = init_pose[static_cast<size_t>(min_bi)].Translation -
                                                 ref_cs0[static_cast<size_t>(min_bi)].Translation;
                            if (d_cs.Size() > 1e-2 && d_cs.Size() < 200.0) {
                                uniform_delta_ws = comp_to_world.GetRotation().RotateVector(d_cs);
                            }
                        }
                    }
                    for (const auto& [bidx, bid] : entry.Handle.bone_to_body) {
                        if (auto* b = pw.FindBody(bid)) {
                            entry.SavedInvMass[bidx] = b->inv_mass;
                            b->position += uniform_delta_ws;
                        }
                    }

                    // Apply any impulses queued before ragdoll activation, or a natural backward topple kick (full-body only)
                    if (!entry.PendingImpulses.empty()) {
                        for (const auto& pi : entry.PendingImpulses) {
                            ApplyImpulseToRagdollBody(pw, entry.Handle, RefSkel, pi);
                        }
                        entry.PendingImpulses.clear();
                        entry.bAppliedInitialKick = true;
                    } else if (!is_partial_body && !entry.bAppliedInitialKick) {
                        FPendingRagdollImpulse fallback_kick;
                        fallback_kick.Impulse = comp_to_world.GetRotation().RotateVector(FVector(0.0, -140.0, 35.0));
                        fallback_kick.bVelChange = true;
                        ApplyImpulseToRagdollBody(pw, entry.Handle, RefSkel, fallback_kick);
                        entry.bAppliedInitialKick = true;
                    }
                    // Step one substep immediately if DeltaSeconds > 0 so initial response is responsive
                    if (DeltaSeconds > 1e-4f) {
                        pw.Step(std::min(static_cast<double>(DeltaSeconds), 1.0 / 30.0), &world->Collision, 2, 6);
                    }
                }
            }

            if (entry.bSpawned && !entry.Handle.bone_to_body.empty()) {
                const FTransform comp_to_world = GetComponentTransform();
                const FTransform inv_comp_to_world = comp_to_world.Inverse();

                // Pin kinematic / disabled bodies to animated pose and keep simulated bodies dynamic
                for (const auto& [bidx, bid] : entry.Handle.bone_to_body) {
                    auto* b = pw.FindBody(bid);
                    if (!b) continue;
                    const bool bone_disabled = (DisabledPhysicsBoneIndices.count(bidx) > 0);
                    const bool bone_sim = !bone_disabled && (!is_partial_body || SimulatedBoneIndices.count(bidx) > 0);
                    if (!bone_sim) {
                        b->inv_mass = 0.0;
                        b->linear_velocity = FVector::ZeroVector;
                        b->angular_velocity = FVector::ZeroVector;
                        if (bidx >= 0 && bidx < static_cast<int32>(anim_cs.size())) {
                            FTransform ws = anim_cs[static_cast<size_t>(bidx)] * comp_to_world;
                            b->position = ws.Translation;
                            b->rotation = ws.Rotation.GetNormalized();
                        }
                    } else {
                        auto mit = entry.SavedInvMass.find(bidx);
                        if (mit != entry.SavedInvMass.end() && mit->second > 0.0) {
                            b->inv_mass = mit->second;
                        }
                        const double min_z = entry.GroundZ + std::max(8.0, b->shape.radius * 0.75);
                        if (b->position.Z < min_z) {
                            b->position.Z = min_z;
                            if (b->linear_velocity.Z < 0.0) b->linear_velocity.Z = -b->linear_velocity.Z * 0.1;
                            b->linear_velocity.X *= 0.82;
                            b->linear_velocity.Y *= 0.82;
                            b->angular_velocity *= 0.80;
                        }
                        const double spd = b->linear_velocity.Size();
                        if (spd > 800.0) b->linear_velocity *= (800.0 / spd);
                        const double aspd = b->angular_velocity.Size();
                        if (aspd > 14.0) b->angular_velocity *= (14.0 / aspd);
                    }
                }

                // Write simulated bodies into ComponentSpaceTransforms while preserving kinematic/child bone offsets
                const auto& ref_pose = RefSkel.GetRefBonePose();
                if (BoneSpaceTransforms.Num() != NumBones) BoneSpaceTransforms = ref_pose;
                ComponentSpaceTransforms.SetNum(NumBones);
                std::vector<uint8_t> has_sim(static_cast<size_t>(NumBones), 0u);

                int32 root_sim_bone = -1;
                FTransform root_sim_cs = FTransform::Identity;
                const double blend_w = static_cast<double>(std::clamp(PhysicsBlendWeight, 0.0f, 1.0f));
                for (const auto& [bidx, bid] : entry.Handle.bone_to_body) {
                    if (bidx < 0 || bidx >= NumBones) continue;
                    const bool bone_disabled = (DisabledPhysicsBoneIndices.count(bidx) > 0);
                    const bool bone_sim = !bone_disabled && (!is_partial_body || SimulatedBoneIndices.count(bidx) > 0);
                    if (!bone_sim) continue;
                    if (auto* b = pw.FindBody(bid)) {
                        FTransform b_ws(b->rotation.GetNormalized(), b->position, FVector::OneVector);
                        FTransform b_cs = b_ws * inv_comp_to_world;
                        if (blend_w < 0.999 && bidx < static_cast<int32>(anim_cs.size())) {
                            b_cs.Translation = FMath::Lerp(anim_cs[static_cast<size_t>(bidx)].Translation, b_cs.Translation, blend_w);
                            b_cs.Rotation = FQuat::Slerp(anim_cs[static_cast<size_t>(bidx)].Rotation, b_cs.Rotation, blend_w).GetNormalized();
                        }
                        ComponentSpaceTransforms[bidx] = b_cs;
                        has_sim[static_cast<size_t>(bidx)] = 1u;
                        if (root_sim_bone < 0 || bidx < root_sim_bone) {
                            root_sim_bone = bidx;
                            root_sim_cs = b_cs;
                        }
                    }
                }

                std::vector<FTransform> ref_cs(static_cast<size_t>(NumBones), FTransform::Identity);
                for (int32 i = 0; i < NumBones; ++i) {
                    const int32 p = RefSkel.GetParentIndex(i);
                    ref_cs[static_cast<size_t>(i)] = (p >= 0 && p < i)
                        ? (ref_pose[i] * ref_cs[static_cast<size_t>(p)])
                        : ref_pose[i];
                }
                const FTransform root_delta = (root_sim_bone >= 0)
                    ? (ref_cs[static_cast<size_t>(root_sim_bone)].Inverse() * root_sim_cs)
                    : FTransform::Identity;

                for (int32 i = 0; i < NumBones; ++i) {
                    if (!has_sim[static_cast<size_t>(i)]) {
                        if (is_partial_body && i < static_cast<int32>(anim_cs.size()) &&
                            SimulatedBoneIndices.count(i) == 0) {
                            ComponentSpaceTransforms[i] = anim_cs[static_cast<size_t>(i)];
                        } else {
                            const int32 p = RefSkel.GetParentIndex(i);
                            if (p >= 0 && p < i) {
                                ComponentSpaceTransforms[i] = ref_pose[i] * ComponentSpaceTransforms[p];
                            } else {
                                ComponentSpaceTransforms[i] = ref_cs[static_cast<size_t>(i)] * root_delta;
                            }
                        }
                    }
                    const int32 p = RefSkel.GetParentIndex(i);
                    BoneSpaceTransforms[i] = (p >= 0 && p < i)
                        ? (ComponentSpaceTransforms[i] * ComponentSpaceTransforms[p].Inverse())
                        : ComponentSpaceTransforms[i];
                }

                bRefreshTransformDirty = false;
                bRenderDynamicDataDirty = true;
                UpdateBounds();
                return;
            }
        }
        return;
    } else {
        auto& reg = GetRagdollRegistry();
        if (auto it = reg.find(ObjectId); it != reg.end()) {
            DestroyRagdollEntry(it->second);
            reg.erase(it);
        }
    }
    // Auto-drive live AnimGraph parameters from owning ACharacter (velocity, falling, aim delta)
    ooovio::FVioAnimGraphParams live_params{};
    float live_dir_deg = 0.0f;
    bool foot_ik_allowed = false;
    if (auto* ch = Cast<ACharacter>(GetOwner())) {
        foot_ik_allowed = true;
        if (auto* cm = ch->GetCharacterMovement()) {
            live_params.ground_speed = static_cast<float>(cm->Velocity.Size2D());
            live_params.should_move = (live_params.ground_speed > 3.0f);
            live_params.is_falling = cm->IsFalling();
            if (live_params.ground_speed > 1.0f) {
                FVector fwd = ch->GetActorForwardVector();
                FVector rgt = ch->GetActorRightVector();
                FVector vn = FVector(cm->Velocity.X, cm->Velocity.Y, 0.0).GetSafeNormal();
                live_dir_deg = static_cast<float>(std::atan2(FVector::DotProduct(vn, rgt), FVector::DotProduct(vn, fwd)) * (180.0 / PI));
            }
        }
        const FRotator act_rot = ch->GetActorRotation();
        FRotator ctrl_rot = act_rot;
        if (ch->Controller) ctrl_rot = ch->Controller->ControlRotation;
        live_params.aim_yaw_deg = static_cast<float>(std::clamp(NormalizeAngleDegAnim(ctrl_rot.Yaw - act_rot.Yaw), -90.0, 90.0));
        live_params.aim_pitch_deg = static_cast<float>(std::clamp(NormalizeAngleDegAnim(ctrl_rot.Pitch), -60.0, 60.0));
    }
    bool has_native_bp = false;
    std::vector<ooovio::ParsedLayeredBoneFilter> native_bone_filters;
    {
        std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
        auto& st = LiveAnimSidecarMap()[ObjectId];
        if (st.has_manual_aim) {
            live_params.aim_yaw_deg = st.manual_aim_yaw;
            live_params.aim_pitch_deg = st.manual_aim_pitch;
        }
        if (st.has_foot_ik_override) foot_ik_allowed = st.foot_ik_enabled;
        st.params = live_params;
        if (st.native_bp.bound) {
            has_native_bp = true;
            auto& bp = st.native_bp;
            native_bone_filters = bp.graph.layered_bone_filters;
            // Sync live locomotion variables + any dynamic properties set on this component or owner
            bp.anim_vars["GroundSpeed"] = ooovio::FVioScriptValue::MakeDouble(live_params.ground_speed);
            bp.anim_vars["Speed"] = ooovio::FVioScriptValue::MakeDouble(live_params.ground_speed);
            bp.anim_vars["bShouldMove"] = ooovio::FVioScriptValue::MakeBool(live_params.should_move);
            bp.anim_vars["ShouldMove"] = ooovio::FVioScriptValue::MakeBool(live_params.should_move);
            bp.anim_vars["bIsMoving"] = ooovio::FVioScriptValue::MakeBool(live_params.should_move);
            bp.anim_vars["IsMoving"] = ooovio::FVioScriptValue::MakeBool(live_params.should_move);
            bp.anim_vars["bIsFalling"] = ooovio::FVioScriptValue::MakeBool(live_params.is_falling);
            bp.anim_vars["IsFalling"] = ooovio::FVioScriptValue::MakeBool(live_params.is_falling);
            bp.anim_vars["bIsInAir"] = ooovio::FVioScriptValue::MakeBool(live_params.is_falling);
            bp.anim_vars["IsInAir"] = ooovio::FVioScriptValue::MakeBool(live_params.is_falling);
            bp.anim_vars["Direction"] = ooovio::FVioScriptValue::MakeDouble(live_dir_deg);
            bp.anim_vars["AimYaw"] = ooovio::FVioScriptValue::MakeDouble(live_params.aim_yaw_deg);
            bp.anim_vars["AimPitch"] = ooovio::FVioScriptValue::MakeDouble(live_params.aim_pitch_deg);
            for (const auto& [k, v] : ooovio::VioScriptVM::Get().GetAllDynamicProperties(ObjectId)) {
                bp.anim_vars[k] = v;
            }
            if (GetOwner()) {
                for (const auto& [k, v] : ooovio::VioScriptVM::Get().GetAllDynamicProperties(GetOwner()->ObjectId)) {
                    bp.anim_vars[k] = v;
                }
            }
            // Execute decoded Kismet AnimBP update / exposed-input functions if present
            if (bp.kismet_asset && !bp.graph.kismet_update_functions.empty()) {
                for (const auto& fn_name : bp.graph.kismet_update_functions) {
                    auto fit = bp.kismet_asset->functions.find(fn_name);
                    if (fit != bp.kismet_asset->functions.end() && !fit->second.bytecode.IsEmpty()) {
                        std::vector<ooovio::FVioScriptValue> fn_args;
                        if (fn_name == "BlueprintUpdateAnimation") {
                            fn_args.push_back(ooovio::FVioScriptValue::MakeDouble(DeltaSeconds));
                        }
                        ooovio::VioScriptVM::Get().SetTolerantUnknownCalls(true);
                        fit->second.ExecuteOnVM(this, nullptr, fn_args);
                        bp.kismet_evaluated = true;
                    }
                }
            }

            // Advance native AnimBP state machine & evaluate transitions
            bp.state_time += DeltaSeconds;
            if (!bp.prev_state.empty() && bp.blend_alpha < 1.0f) {
                bp.prev_state_time += DeltaSeconds;
                bp.blend_alpha = (bp.blend_duration > 1e-5f)
                    ? FMath::Clamp(bp.blend_alpha + DeltaSeconds / bp.blend_duration, 0.0f, 1.0f)
                    : 1.0f;
                if (bp.blend_alpha >= 1.0f) bp.prev_state.clear();
            }
            bool transitioned = false;
            for (const auto& tr : bp.graph.transitions) {
                if (tr.from_state == bp.active_state && !tr.to_state.empty() && tr.to_state != bp.active_state) {
                    if (EvaluateNativeTransitionRule(tr, bp.anim_vars, bp.state_time)) {
                        bp.prev_state = bp.active_state;
                        bp.prev_state_time = bp.state_time;
                        bp.active_state = tr.to_state;
                        bp.state_time = 0.0f;
                        bp.blend_duration = std::max(0.0f, tr.crossfade_duration);
                        bp.blend_alpha = (bp.blend_duration > 1e-5f) ? 0.0f : 1.0f;
                        bp.transition_count++;
                        transitioned = true;
                        break;
                    }
                }
            }
            // If parsed graph had states but no explicit outgoing transition matched, evaluate semantic locomotion state switches
            if (!transitioned && bp.graph.states.size() >= 2u) {
                const std::string cur_low = ToLowerAsciiAnim(bp.active_state);
                for (const auto& candidate : bp.graph.states) {
                    if (candidate.name == bp.active_state) continue;
                    ooovio::ParsedAnimTransitionRule synth;
                    synth.from_state = bp.active_state;
                    synth.to_state = candidate.name;
                    synth.crossfade_duration = 0.15f;
                    if (EvaluateNativeTransitionRule(synth, bp.anim_vars, bp.state_time)) {
                        bp.prev_state = bp.active_state;
                        bp.prev_state_time = bp.state_time;
                        bp.active_state = candidate.name;
                        bp.state_time = 0.0f;
                        bp.blend_duration = 0.15f;
                        bp.blend_alpha = 0.0f;
                        bp.transition_count++;
                        break;
                    }
                }
                (void)cur_low;
            }
        }
    }

    if (AnimScriptInstance) {
        AnimScriptInstance->NativeUpdateAnimation(DeltaSeconds);
        AnimScriptInstance->EvaluatePose(RefSkel, BoneSpaceTransforms, &morphs);
        updated = true;
    } else if (has_native_bp) {
        FNativeAnimBPInstance bp_copy;
        {
            std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
            bp_copy = LiveAnimSidecarMap()[ObjectId].native_bp;
        }
        EvaluateNativeStatePose(bp_copy, bp_copy.active_state, bp_copy.state_time,
                                live_params.ground_speed, live_dir_deg, RefSkel, BoneSpaceTransforms, &morphs);
        if (!bp_copy.prev_state.empty() && bp_copy.blend_alpha < 1.0f) {
            TArray<FTransform> prev_pose;
            EvaluateNativeStatePose(bp_copy, bp_copy.prev_state, bp_copy.prev_state_time,
                                    live_params.ground_speed, live_dir_deg, RefSkel, prev_pose, nullptr);
            for (int32 bi = 0; bi < BoneSpaceTransforms.Num() && bi < prev_pose.Num(); ++bi) {
                BoneSpaceTransforms[bi] = BlendTransform(prev_pose[bi], BoneSpaceTransforms[bi], static_cast<double>(bp_copy.blend_alpha));
            }
        }
        updated = true;
    } else if (SingleNodeAnim && bPlaying) {
        SingleNodeTime += DeltaSeconds;
        SingleNodeAnim->EvaluatePose(SingleNodeTime, RefSkel, BoneSpaceTransforms, &morphs);
        updated = true;
    }
    if (bActiveMontagePlaying && ActiveMontage) {
        const float prev_t = ActiveMontageTime;
        const float raw_len = ActiveMontage->GetPlayLength();
        const float len = (raw_len > 1e-4f) ? raw_len : 0.65f;
        ActiveMontageTime += DeltaSeconds * ActiveMontageRate;
        const float clamped_t = std::min(ActiveMontageTime, len);
        DispatchAnimNotifies(ActiveMontage->Notifies, ActiveMontage->NotifyStates,
                             prev_t, clamped_t, len, false, this);

        // Smooth Hermite montage BlendIn / BlendOut alpha
        float montage_alpha = 1.0f;
        if (ActiveMontage->BlendInTime > 1e-4f && clamped_t < ActiveMontage->BlendInTime) {
            const float u = std::clamp(clamped_t / ActiveMontage->BlendInTime, 0.0f, 1.0f);
            montage_alpha = u * u * (3.0f - 2.0f * u);
        }
        if (ActiveMontage->BlendOutTime > 1e-4f && (len - clamped_t) < ActiveMontage->BlendOutTime) {
            const float u = std::clamp((len - clamped_t) / ActiveMontage->BlendOutTime, 0.0f, 1.0f);
            montage_alpha = std::min(montage_alpha, u * u * (3.0f - 2.0f * u));
        }
        montage_alpha = std::clamp(montage_alpha, 0.0f, 1.0f);

        const bool has_raw_tracks = (ActiveMontage->Sequence != nullptr && !ActiveMontage->Sequence->BoneTracks.IsEmpty());
        if (has_raw_tracks) {
            if (updated && BoneSpaceTransforms.Num() == RefSkel.GetNum()) {
                // Layered upper-body blend over active locomotion (honors parsed AnimGraphNode_LayeredBoneBlend filters)
                TArray<FTransform> montage_pose;
                ActiveMontage->Sequence->EvaluatePose(clamped_t, RefSkel, montage_pose, &morphs);
                int32 upper_root = INDEX_NONE;
                int32 blend_depth = 2;
                for (const auto& lbf : native_bone_filters) {
                    int32 bidx = RefSkel.FindBoneIndex(FName(lbf.branch_bone_name.c_str()));
                    if (bidx != INDEX_NONE) {
                        upper_root = bidx;
                        blend_depth = std::max<int32>(0, lbf.blend_depth);
                        break;
                    }
                }
                if (upper_root == INDEX_NONE) {
                    static const char* kUpperRootCandidates[] = {"spine_01", "spine_02", "Spine", "Spine1"};
                    upper_root = FindFirstValidBone(RefSkel, kUpperRootCandidates, 4u);
                }
                if (upper_root != INDEX_NONE) {
                    TArray<FTransform> blended;
                    BlendPosesPerBone(RefSkel, BoneSpaceTransforms, montage_pose, upper_root, blend_depth, montage_alpha, blended);
                    BoneSpaceTransforms = std::move(blended);
                } else {
                    for (int32 bi = 0; bi < BoneSpaceTransforms.Num() && bi < montage_pose.Num(); ++bi) {
                        BoneSpaceTransforms[bi] = BlendTransform(BoneSpaceTransforms[bi], montage_pose[bi], static_cast<double>(montage_alpha));
                    }
                }
            } else {
                ActiveMontage->Sequence->EvaluatePose(clamped_t, RefSkel, BoneSpaceTransforms, &morphs);
            }
        } else {
            // UE5 ACL-compressed montage fallback: smooth upper-body & right casting-arm raise layered onto base pose
            if (BoneSpaceTransforms.Num() != RefSkel.GetNum()) {
                BoneSpaceTransforms = RefSkel.GetRefBonePose();
            } else if (!updated) {
                BoneSpaceTransforms = RefSkel.GetRefBonePose();
            }
            const float u = FMath::Clamp(clamped_t / len, 0.0f, 1.0f);
            const double alpha = std::sin(static_cast<double>(u) * 3.14159265358979323846);
            auto applyDelta = [&](const char* bone_name, double pitch_deg, double yaw_deg, double roll_deg,
                                  const FVector& trans_delta) {
                int32 bi = RefSkel.FindBoneIndex(FName(bone_name));
                if (bi == INDEX_NONE || !BoneSpaceTransforms.IsValidIndex(bi)) return;
                FQuat dq = FRotator(pitch_deg * alpha, yaw_deg * alpha, roll_deg * alpha).Quaternion();
                BoneSpaceTransforms[bi].Rotation = (BoneSpaceTransforms[bi].Rotation * dq).GetNormalized();
                BoneSpaceTransforms[bi].Translation += trans_delta * alpha;
            };
            applyDelta("spine_02", 0.0, 12.0, 0.0, FVector::ZeroVector);
            applyDelta("upperarm_r", -52.0, 26.0, -18.0, FVector(0.0, 0.0, 4.0));
            applyDelta("lowerarm_r", -22.0, 16.0, 0.0, FVector(0.0, 0.0, 4.0));
            applyDelta("hand_r", -10.0, 0.0, 0.0, FVector(8.0, 0.0, 14.0));
        }
        updated = true;

        if (ActiveMontageTime >= len) {
            bActiveMontagePlaying = false;
            ActiveMontage = nullptr;
            ActiveMontageTime = 0.f;
            if (!AnimScriptInstance && !(SingleNodeAnim && bPlaying)) {
                BoneSpaceTransforms = RefSkel.GetRefBonePose();
            }
        }
    }

    // Live AimOffset additive rotation distributed across spine_01 (25%), spine_02 (35%), spine_03/neck/head (40%)
    if ((std::fabs(live_params.aim_yaw_deg) > 0.25f || std::fabs(live_params.aim_pitch_deg) > 0.25f) &&
        RefSkel.GetNum() > 0) {
        if (BoneSpaceTransforms.Num() != RefSkel.GetNum()) BoneSpaceTransforms = RefSkel.GetRefBonePose();
        auto applyAimBone = [&](const char* const* cands, size_t cnt, double weight) {
            const int32 bi = FindFirstValidBone(RefSkel, cands, cnt);
            if (bi == INDEX_NONE || !BoneSpaceTransforms.IsValidIndex(bi)) return;
            const FQuat dq = FRotator(static_cast<double>(live_params.aim_pitch_deg) * weight,
                                      static_cast<double>(live_params.aim_yaw_deg) * weight, 0.0).Quaternion();
            BoneSpaceTransforms[bi].Rotation = (BoneSpaceTransforms[bi].Rotation * dq).GetNormalized();
            updated = true;
        };
        static const char* kSp1[] = {"spine_01", "Spine"};
        static const char* kSp2[] = {"spine_02", "Spine1"};
        static const char* kSp3[] = {"spine_03", "neck_01", "head", "Head"};
        applyAimBone(kSp1, 2u, 0.25);
        applyAimBone(kSp2, 2u, 0.35);
        applyAimBone(kSp3, 4u, 0.40);
    }

    if (updated || (foot_ik_allowed && !live_params.is_falling && GetWorld() != nullptr)) {
        if (BoneSpaceTransforms.Num() != RefSkel.GetNum()) BoneSpaceTransforms = RefSkel.GetRefBonePose();
        for (const auto& [mn, mw] : morphs) SetMorphTarget(mn, mw);
        RefreshBoneTransforms();

        // Live 2-bone Terrain Foot-IK ground locking for grounded characters
        if (foot_ik_allowed && !live_params.is_falling && GetWorld() != nullptr &&
            ComponentSpaceTransforms.Num() == RefSkel.GetNum()) {
            static const char* kPelvis[] = {"pelvis", "Hips", "Pelvis", "root"};
            static const char* kLThigh[] = {"thigh_l", "LeftUpLeg", "thigh_L"};
            static const char* kLCalf[]  = {"calf_l", "LeftLeg", "calf_L"};
            static const char* kLFoot[]  = {"foot_l", "LeftFoot", "foot_L"};
            static const char* kRThigh[] = {"thigh_r", "RightUpLeg", "thigh_R"};
            static const char* kRCalf[]  = {"calf_r", "RightLeg", "calf_R"};
            static const char* kRFoot[]  = {"foot_r", "RightFoot", "foot_R"};

            const int32 pelvis = FindFirstValidBone(RefSkel, kPelvis, 4u);
            const int32 l_thigh = FindFirstValidBone(RefSkel, kLThigh, 3u);
            const int32 l_calf  = FindFirstValidBone(RefSkel, kLCalf, 3u);
            const int32 l_foot  = FindFirstValidBone(RefSkel, kLFoot, 3u);
            const int32 r_thigh = FindFirstValidBone(RefSkel, kRThigh, 3u);
            const int32 r_calf  = FindFirstValidBone(RefSkel, kRCalf, 3u);
            const int32 r_foot  = FindFirstValidBone(RefSkel, kRFoot, 3u);

            if (pelvis != INDEX_NONE && l_thigh != INDEX_NONE && l_calf != INDEX_NONE && l_foot != INDEX_NONE &&
                r_thigh != INDEX_NONE && r_calf != INDEX_NONE && r_foot != INDEX_NONE) {
                const double pre_pelvis_z = ComponentSpaceTransforms[pelvis].Translation.Z;
                const double pre_lfoot_z  = ComponentSpaceTransforms[l_foot].Translation.Z;
                const double pre_rfoot_z  = ComponentSpaceTransforms[r_foot].Translation.Z;

                const bool ik_applied = EvaluateFootGroundIK(
                    GetWorld(), GetComponentTransform(), RefSkel, ComponentSpaceTransforms,
                    pelvis, l_thigh, l_calf, l_foot, r_thigh, r_calf, r_foot, 55.0, 75.0);

                ooovio::FVioFootIKTelemetry telem{};
                telem.applied = ik_applied;
                if (ik_applied) {
                    telem.pelvis_offset_z = static_cast<float>(ComponentSpaceTransforms[pelvis].Translation.Z - pre_pelvis_z);
                    telem.left_foot_offset_z = static_cast<float>(ComponentSpaceTransforms[l_foot].Translation.Z - pre_lfoot_z);
                    telem.right_foot_offset_z = static_cast<float>(ComponentSpaceTransforms[r_foot].Translation.Z - pre_rfoot_z);
                    telem.left_hit = (std::fabs(telem.left_foot_offset_z) > 1e-3f || std::fabs(telem.pelvis_offset_z) > 1e-3f);
                    telem.right_hit = (std::fabs(telem.right_foot_offset_z) > 1e-3f || std::fabs(telem.pelvis_offset_z) > 1e-3f);
                    // Sync BoneSpaceTransforms from IK-adjusted ComponentSpaceTransforms
                    for (int32 i = 0; i < RefSkel.GetNum(); ++i) {
                        const int32 p = RefSkel.GetParentIndex(i);
                        BoneSpaceTransforms[i] = (p >= 0 && p < i)
                            ? (ComponentSpaceTransforms[i] * ComponentSpaceTransforms[p].Inverse())
                            : ComponentSpaceTransforms[i];
                    }
                }
                std::lock_guard<std::mutex> lk(LiveAnimSidecarMutex());
                LiveAnimSidecarMap()[ObjectId].foot_ik = telem;
            }
        }

        if (AnimScriptInstance && AnimScriptInstance->ControlRig) {
            AnimScriptInstance->ControlRig->ComponentToWorld = GetComponentTransform();
            AnimScriptInstance->ControlRig->Evaluate(RefSkel,
                                                     ComponentSpaceTransforms, GetWorld(), DeltaSeconds);
        }
        if (AnimScriptInstance && AnimScriptInstance->bEnableRootMotion && GetOwner() &&
            Cast<ACharacter>(GetOwner()) == nullptr) {
            const FTransform rm = AnimScriptInstance->ConsumeRootMotion();
            const FVector rm_delta = GetComponentQuat().RotateVector(rm.Translation);
            if (!rm_delta.IsNearlyZero(1e-4)) {
                GetOwner()->SetActorLocation(GetOwner()->GetActorLocation() + rm_delta);
            }
        }
        bRenderDynamicDataDirty = true;
    }
}

FTransform USkeletalMeshComponent::GetSocketTransform(FName InSocketName) const {
    const FTransform CompXf = GetComponentTransform();
    if (InSocketName.IsNone()) return CompXf;

    std::string lower = InSocketName.ToString().Std();
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    const bool is_right_hand = (lower.find("muzzle") != std::string::npos ||
                                lower.find("weapon") != std::string::npos ||
                                lower.find("hand_r") != std::string::npos ||
                                lower.find("righthand") != std::string::npos);
    const bool is_left_hand = (lower.find("hand_l") != std::string::npos ||
                               lower.find("lefthand") != std::string::npos);

    if (SkinnedAsset) {
        const FReferenceSkeleton& RefSkel = SkinnedAsset->GetRefSkeleton();
        int32 BoneIdx = RefSkel.FindBoneIndex(InSocketName);
        if (BoneIdx == INDEX_NONE && is_right_hand) {
            static const char* kRightCandidates[] = {"hand_r", "weapon_r", "Hand_R", "index_01_r", "lowerarm_r"};
            for (const char* cand : kRightCandidates) {
                BoneIdx = RefSkel.FindBoneIndex(FName(cand));
                if (BoneIdx != INDEX_NONE) break;
            }
        } else if (BoneIdx == INDEX_NONE && is_left_hand) {
            static const char* kLeftCandidates[] = {"hand_l", "weapon_l", "Hand_L", "index_01_l", "lowerarm_l"};
            for (const char* cand : kLeftCandidates) {
                BoneIdx = RefSkel.FindBoneIndex(FName(cand));
                if (BoneIdx != INDEX_NONE) break;
            }
        }
        if (BoneIdx != INDEX_NONE) {
            if (ComponentSpaceTransforms.IsValidIndex(BoneIdx)) {
                return ComponentSpaceTransforms[BoneIdx] * CompXf;
            }
            // Compute component-space transform from current local pose or reference pose
            const auto& RefPose = RefSkel.GetRefBonePose();
            FTransform Chain = FTransform::Identity;
            int32 Cur = BoneIdx;
            int32 Guard = 0;
            while (Cur >= 0 && Guard++ < 128) {
                FTransform Local = BoneSpaceTransforms.IsValidIndex(Cur)
                    ? BoneSpaceTransforms[Cur]
                    : (RefPose.IsValidIndex(Cur) ? RefPose[Cur] : FTransform::Identity);
                Chain = Chain * Local;
                int32 Parent = RefSkel.GetParentIndex(Cur);
                if (Parent == Cur) break;
                Cur = Parent;
            }
            return Chain * CompXf;
        }
    }

    if (is_right_hand) {
        return FTransform(FQuat::Identity, FVector(38.0, 22.0, 128.0)) * CompXf;
    }
    if (is_left_hand || lower.find("hand") != std::string::npos) {
        return FTransform(FQuat::Identity, FVector(38.0, -22.0, 128.0)) * CompXf;
    }
    return CompXf;
}

namespace ooovio {
namespace {
struct FSkinnedAnimThrottleState {
    uint8_t divisor = 1u;
    uint32_t tick_counter = 0u;
    float accum_dt = 0.0f;
};
std::mutex& AnimThrottleMutex() { static std::mutex M; return M; }
std::unordered_map<Uuid7, FSkinnedAnimThrottleState>& AnimThrottleMap() {
    static std::unordered_map<Uuid7, FSkinnedAnimThrottleState> S;
    return S;
}
} // namespace

void SetSkinnedAnimUpdateRateDivisor(const Uuid7& comp_id, uint8_t divisor) {
    if (!comp_id.IsValid()) return;
    std::lock_guard<std::mutex> lk(AnimThrottleMutex());
    AnimThrottleMap()[comp_id].divisor = divisor;
}

uint8_t GetSkinnedAnimUpdateRateDivisor(const Uuid7& comp_id) {
    if (!comp_id.IsValid()) return 1u;
    std::lock_guard<std::mutex> lk(AnimThrottleMutex());
    auto it = AnimThrottleMap().find(comp_id);
    return (it != AnimThrottleMap().end()) ? it->second.divisor : 1u;
}

bool ShouldTickSkinnedAnimThisFrame(const Uuid7& comp_id, float delta_seconds, float& out_accum_dt) {
    if (!comp_id.IsValid()) {
        out_accum_dt = delta_seconds;
        return true;
    }
    std::lock_guard<std::mutex> lk(AnimThrottleMutex());
    auto& st = AnimThrottleMap()[comp_id];
    if (st.divisor == 0u) {
        // Culled off-screen: accumulate time (capped) without evaluating bones
        st.accum_dt = std::min(st.accum_dt + delta_seconds, 0.25f);
        return false;
    }
    st.accum_dt += delta_seconds;
    st.tick_counter++;
    if (st.divisor <= 1u || (st.tick_counter % st.divisor) == 0u) {
        out_accum_dt = st.accum_dt;
        st.accum_dt = 0.0f;
        return true;
    }
    return false;
}

FAnimThrottleHistogram GetSkinnedAnimThrottleHistogram() {
    FAnimThrottleHistogram h{};
    std::lock_guard<std::mutex> lk(AnimThrottleMutex());
    for (const auto& [id, st] : AnimThrottleMap()) {
        (void)id;
        if (st.divisor == 0u) h.culled_0x++;
        else if (st.divisor <= 1u) h.full_1x++;
        else if (st.divisor == 2u) h.half_2x++;
        else h.quarter_4x++;
    }
    return h;
}
} // namespace ooovio
