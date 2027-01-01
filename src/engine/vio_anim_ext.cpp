#include "ooo/vio_anim_ext.h"
#include "ooo/audio.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr float kAnimEps = 1e-6f;
constexpr double kMathEps = 1e-8;

float SmoothStepHermite(float u) {
    float t = FMath::Clamp(u, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float WrapTimePositive(float t, float len) {
    if (len <= kAnimEps) return 0.0f;
    float r = std::fmod(t, len);
    if (r < 0.0f) r += len;
    return r;
}

FTransform BlendTransformLocal(const FTransform& A, const FTransform& B, double Alpha) {
    double a = FMath::Clamp(Alpha, 0.0, 1.0);
    FTransform out;
    out.Translation = FMath::Lerp(A.Translation, B.Translation, a);
    out.Scale3D = FMath::Lerp(A.Scale3D, B.Scale3D, a);
    out.Rotation = FQuat::Slerp(A.Rotation, B.Rotation, a);
    return out;
}

FVector QuatToRotVec(const FQuat& InQ) {
    FQuat q = InQ.GetNormalized();
    if (q.W < 0.0) {
        q = FQuat(-q.X, -q.Y, -q.Z, -q.W);
    }
    FVector v(q.X, q.Y, q.Z);
    double vLen = v.Size();
    if (vLen <= 1e-10) {
        return FVector::ZeroVector;
    }
    double angle = 2.0 * std::atan2(vLen, FMath::Clamp(q.W, -1.0, 1.0));
    return v * (angle / vLen);
}

FQuat RotVecToQuat(const FVector& RotVec) {
    double angle = RotVec.Size();
    if (angle <= 1e-10) {
        return FQuat::Identity;
    }
    FVector axis = RotVec / angle;
    return FQuat(axis, angle).GetNormalized();
}

void ComputeComponentSpacePose(const FReferenceSkeleton& RefSkel,
                               const TArray<FTransform>& LocalPose,
                               TArray<FTransform>& OutCS) {
    const int32 numBones = RefSkel.GetNum();
    OutCS.SetNum(numBones);
    const auto& refPose = RefSkel.GetRefBonePose();
    for (int32 i = 0; i < numBones; ++i) {
        FTransform localXf = LocalPose.IsValidIndex(i)
            ? LocalPose[i]
            : (refPose.IsValidIndex(i) ? refPose[i] : FTransform::Identity);
        int32 parent = RefSkel.GetParentIndex(i);
        if (parent >= 0 && parent < i) {
            OutCS[i] = localXf * OutCS[parent];
        } else {
            OutCS[i] = localXf;
        }
    }
}

FTransform SampleAnimTrackAtTime(const FRawAnimSequenceTrack& Track, float Time, float SeqLength) {
    FTransform xf = FTransform::Identity;
    float len = SeqLength > 1e-5f ? SeqLength : 1.0f;
    double norm = FMath::Clamp(static_cast<double>(Time / len), 0.0, 1.0);

    if (!Track.PosKeys.IsEmpty()) {
        double fk = norm * static_cast<double>(Track.PosKeys.Num() - 1);
        int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, Track.PosKeys.Num() - 1);
        int32 i1 = FMath::Clamp(i0 + 1, 0, Track.PosKeys.Num() - 1);
        xf.Translation = FMath::Lerp(Track.PosKeys[i0], Track.PosKeys[i1], fk - i0);
    }
    if (!Track.RotKeys.IsEmpty()) {
        double fk = norm * static_cast<double>(Track.RotKeys.Num() - 1);
        int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, Track.RotKeys.Num() - 1);
        int32 i1 = FMath::Clamp(i0 + 1, 0, Track.RotKeys.Num() - 1);
        xf.Rotation = FQuat::Slerp(Track.RotKeys[i0], Track.RotKeys[i1], fk - i0);
    }
    if (!Track.ScaleKeys.IsEmpty()) {
        double fk = norm * static_cast<double>(Track.ScaleKeys.Num() - 1);
        int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, Track.ScaleKeys.Num() - 1);
        int32 i1 = FMath::Clamp(i0 + 1, 0, Track.ScaleKeys.Num() - 1);
        xf.Scale3D = FMath::Lerp(Track.ScaleKeys[i0], Track.ScaleKeys[i1], fk - i0);
    }
    return xf;
}

bool TimeInSegment(float t, float segStart, float segEnd, bool bIncludeStart) {
    if (bIncludeStart) {
        return t >= segStart - kAnimEps && t <= segEnd + kAnimEps;
    }
    return t > segStart + kAnimEps && t <= segEnd + kAnimEps;
}

static bool IsSpatialAudioNotifyName(const FName& Name) {
    if (Name == NAME_None) return false;
    std::string s = Name.ToString().Std();
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s.find("footstep") != std::string::npos ||
           s.find("step") != std::string::npos ||
           s.find("walk") != std::string::npos ||
           s.find("run") != std::string::npos ||
           s.find("attack") != std::string::npos ||
           s.find("impact") != std::string::npos ||
           s.find("sound") != std::string::npos ||
           s.find("audio") != std::string::npos ||
           s.find("sfx") != std::string::npos;
}

void DispatchNotifiesOnSegment(const TArray<FAnimNotifyEvent>& Notifies,
                               TArray<FAnimNotifyStateEvent>& NotifyStates,
                               float segStart,
                               float segEnd,
                               bool bIncludeStart,
                               float seqLength,
                               bool bLooping,
                               USkeletalMeshComponent* Owner) {
    if (segEnd < segStart) return;

    for (const auto& ev : Notifies) {
        const bool is_audio = IsSpatialAudioNotifyName(ev.NotifyName);
        if (!ev.Notify && !is_audio) continue;
        if (TimeInSegment(ev.TriggerTime, segStart, segEnd, bIncludeStart)) {
            if (ev.Notify) {
                ev.Notify(Owner, ev.NotifyId);
            }
            if (is_audio) {
                const FVector loc = Owner ? Owner->GetComponentLocation() : FVector::ZeroVector;
                TriggerSpatialSoundNotify(loc);
            }
        }
    }

    for (auto& st : NotifyStates) {
        if (st.Duration <= kAnimEps) continue;
        const float start = st.TriggerTime;
        const float rawEnd = start + st.Duration;
        const bool bStateWraps = bLooping && (rawEnd > seqLength + kAnimEps);

        if (!bStateWraps) {
            const float end = std::min(rawEnd, seqLength);
            const bool enteredStart = TimeInSegment(start, segStart, segEnd, bIncludeStart);
            const bool startedInside = (segStart >= start - kAnimEps) && (segStart < end - kAnimEps);

            if (!st.bActive && (enteredStart || startedInside)) {
                st.bActive = true;
                if (st.NotifyBegin) {
                    st.NotifyBegin(Owner, st.NotifyId, st.Duration);
                }
            }

            if (st.bActive) {
                const float ovStart = std::max(segStart, start);
                const float ovEnd = std::min(segEnd, end);
                const float ovDt = std::max(0.0f, ovEnd - ovStart);
                if (ovDt > kAnimEps && st.NotifyTick) {
                    st.NotifyTick(Owner, st.NotifyId, ovDt);
                }
                if (segEnd >= end - kAnimEps) {
                    st.bActive = false;
                    if (st.NotifyEnd) {
                        st.NotifyEnd(Owner, st.NotifyId);
                    }
                }
            }
        } else {
            // Wrapping notify state: active on [start, seqLength] U [0, wrappedEnd]
            const float wrappedEnd = WrapTimePositive(rawEnd, seqLength);
            const bool enteredStart = TimeInSegment(start, segStart, segEnd, bIncludeStart);
            const bool startedInUpper = (segStart >= start - kAnimEps) && (segStart <= seqLength + kAnimEps);
            const bool startedInLower = (segStart >= 0.0f) && (segStart < wrappedEnd - kAnimEps);

            if (!st.bActive && (enteredStart || startedInUpper || startedInLower)) {
                st.bActive = true;
                if (st.NotifyBegin) {
                    st.NotifyBegin(Owner, st.NotifyId, st.Duration);
                }
            }

            if (st.bActive) {
                const float ovUpper = std::max(0.0f, std::min(segEnd, seqLength) - std::max(segStart, start));
                const float ovLower = std::max(0.0f, std::min(segEnd, wrappedEnd) - std::max(segStart, 0.0f));
                const float ovDt = ovUpper + ovLower;
                if (ovDt > kAnimEps && st.NotifyTick) {
                    st.NotifyTick(Owner, st.NotifyId, ovDt);
                }
                const bool crossedWrappedEnd =
                    (segStart <= wrappedEnd + kAnimEps) && (segEnd >= wrappedEnd - kAnimEps) &&
                    !enteredStart && !startedInUpper;
                if (crossedWrappedEnd) {
                    st.bActive = false;
                    if (st.NotifyEnd) {
                        st.NotifyEnd(Owner, st.NotifyId);
                    }
                }
            }
        }
    }
}

void UpdateMontageBlendAlpha(FMontagePlayState& State) {
    if (!State.bPlaying || !State.Montage) {
        State.BlendAlpha = 0.0f;
        return;
    }

    const float blendIn = std::max(0.0f, State.Montage->BlendInTime);
    const float blendOut = std::max(0.0f, State.Montage->BlendOutTime);

    float alphaIn = 1.0f;
    if (blendIn > kAnimEps) {
        alphaIn = SmoothStepHermite(State.ElapsedTime / blendIn);
    }

    float alphaOut = 1.0f;
    if (State.bBlendingOut) {
        if (blendOut > kAnimEps) {
            alphaOut = SmoothStepHermite(1.0f - (State.BlendOutElapsed / blendOut));
        } else {
            alphaOut = 0.0f;
        }
    } else if (blendOut > kAnimEps) {
        const FMontageSection* sec = State.Montage->FindSection(State.CurrentSectionId);
        bool bHasContinuation = false;
        float endTime = State.Montage->GetPlayLength();
        if (sec) {
            endTime = sec->EndTime;
            bHasContinuation = sec->bLoopSection ||
                               (sec->NextSectionId.IsValid() && State.Montage->FindSection(sec->NextSectionId) != nullptr);
        }
        if (!bHasContinuation) {
            const float rate = std::max(kAnimEps, std::fabs(State.PlayRate));
            const float remainingSec = std::max(0.0f, endTime - State.Position) / rate;
            if (remainingSec < blendOut) {
                alphaOut = SmoothStepHermite(remainingSec / blendOut);
            }
        }
    }

    State.BlendAlpha = FMath::Clamp(alphaIn * alphaOut, 0.0f, 1.0f);
}

void EndAllActiveNotifyStates(TArray<FAnimNotifyStateEvent>& States, USkeletalMeshComponent* Owner) {
    for (auto& st : States) {
        if (st.bActive) {
            st.bActive = false;
            if (st.NotifyEnd) {
                st.NotifyEnd(Owner, st.NotifyId);
            }
        }
    }
}

FVector MakePerpVector(const FVector& N) {
    FVector u = N.GetSafeNormal(kMathEps, FVector::UpVector);
    FVector ref = (std::fabs(u.X) < 0.8) ? FVector::ForwardVector : FVector::RightVector;
    return FVector::CrossProduct(u, ref).GetSafeNormal(kMathEps, FVector::RightVector);
}

} // namespace

// ============================================================================
// 1. DispatchAnimNotifies & 3D Spatial Sound Notifies
// ============================================================================

ooo::Uuid7 TriggerSpatialSoundNotify(const FVector& Location,
                                        float FreqHz,
                                        float DurationSec,
                                        float Volume,
                                        float AttenuationRadius) {
    constexpr int32_t kSampleRate = ooo::AudioEngine::kSampleRate;
    const float clamped_dur = std::clamp(DurationSec, 0.01f, 2.0f);
    const float clamped_freq = std::clamp(FreqHz, 40.0f, 8000.0f);
    const size_t nsamples = static_cast<size_t>(std::max(1.0f, clamped_dur * static_cast<float>(kSampleRate)));
    std::vector<float> pcm(nsamples, 0.0f);
    constexpr double kTwoPi = 6.28318530717958647692;
    for (size_t i = 0; i < nsamples; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kSampleRate);
        const double env = std::exp(-t / std::max(0.015, static_cast<double>(clamped_dur) * 0.35));
        const double tone = std::sin(kTwoPi * static_cast<double>(clamped_freq) * t)
                          + 0.35 * std::sin(kTwoPi * static_cast<double>(clamped_freq) * 0.5 * t);
        pcm[i] = static_cast<float>(tone * env * 0.65);
    }
    return ooo::AudioEngine::Get().PlayPCM3D(
        pcm, kSampleRate, 1, Location, std::clamp(Volume, 0.0f, 2.0f), 1.0f, AttenuationRadius, false);
}

void DispatchAnimNotifies(const TArray<FAnimNotifyEvent>& Notifies,
                          TArray<FAnimNotifyStateEvent>& NotifyStates,
                          float PrevTime,
                          float CurTime,
                          float SeqLength,
                          bool bLooping,
                          USkeletalMeshComponent* Owner) {
    if (SeqLength <= kAnimEps) return;

    if (!bLooping) {
        const float start = FMath::Clamp(PrevTime, 0.0f, SeqLength);
        const float end = FMath::Clamp(CurTime, 0.0f, SeqLength);
        if (end <= start + kAnimEps) return;
        const bool bIncludeStart = (start <= kAnimEps);
        DispatchNotifiesOnSegment(Notifies, NotifyStates, start, end, bIncludeStart, SeqLength, false, Owner);
        return;
    }

    // Looping playback: handle both unwrapped (CurTime > SeqLength) and pre-wrapped (CurTime < PrevTime)
    float p = WrapTimePositive(PrevTime, SeqLength);
    float dt = 0.0f;
    if (CurTime >= PrevTime) {
        dt = CurTime - PrevTime;
    } else {
        // Caller wrapped CurTime into [0, SeqLength) after crossing SeqLength
        float c = WrapTimePositive(CurTime, SeqLength);
        dt = (SeqLength - p) + c;
    }
    if (dt <= kAnimEps) return;

    float cursor = p;
    float remaining = dt;
    int32 safetyIters = 0;
    while (remaining > kAnimEps && safetyIters < 64) {
        ++safetyIters;
        const float segEnd = std::min(cursor + remaining, SeqLength);
        const float segSpan = segEnd - cursor;
        if (segSpan <= kAnimEps) {
            cursor = 0.0f;
            continue;
        }
        const bool bIncludeStart = (cursor <= kAnimEps);
        DispatchNotifiesOnSegment(Notifies, NotifyStates, cursor, segEnd, bIncludeStart, SeqLength, true, Owner);
        remaining -= segSpan;
        if (segEnd >= SeqLength - kAnimEps) {
            cursor = 0.0f;
        } else {
            cursor = segEnd;
        }
    }
}

// ============================================================================
// 2. UAnimMontage & FMontagePlayState
// ============================================================================

ooo::Uuid7 UAnimMontage::AddSection(float StartTime,
                                       float EndTime,
                                       bool bLoopSection,
                                       const ooo::Uuid7& NextSectionId) {
    FMontageSection sec(StartTime, std::max(StartTime, EndTime), bLoopSection, NextSectionId);
    Sections.Add(sec);
    return sec.SectionId;
}

const FMontageSection* UAnimMontage::FindSection(const ooo::Uuid7& SectionId) const {
    if (!SectionId.IsValid()) return nullptr;
    for (const auto& sec : Sections) {
        if (sec.SectionId == SectionId) return &sec;
    }
    return nullptr;
}

FMontageSection* UAnimMontage::FindSection(const ooo::Uuid7& SectionId) {
    if (!SectionId.IsValid()) return nullptr;
    for (auto& sec : Sections) {
        if (sec.SectionId == SectionId) return &sec;
    }
    return nullptr;
}

void UAnimMontage::SetNextSection(const ooo::Uuid7& FromSectionId, const ooo::Uuid7& NextSectionId) {
    if (FMontageSection* sec = FindSection(FromSectionId)) {
        sec->NextSectionId = NextSectionId;
    }
}

float UAnimMontage::GetPlayLength() const {
    if (Sequence && Sequence->GetPlayLength() > kAnimEps) {
        return Sequence->GetPlayLength();
    }
    float maxEnd = 0.0f;
    for (const auto& sec : Sections) {
        maxEnd = std::max(maxEnd, sec.EndTime);
    }
    return maxEnd > kAnimEps ? maxEnd : 1.0f;
}

bool FMontagePlayState::JumpToSection(const ooo::Uuid7& SectionId, USkeletalMeshComponent* Owner) {
    return ::JumpToSection(*this, SectionId, Owner);
}

FMontagePlayState PlayMontage(UAnimMontage* Montage,
                              float PlayRate,
                              const ooo::Uuid7& StartSectionId) {
    FMontagePlayState state;
    if (!Montage || !Montage->Sequence) return state;

    state.Montage = Montage;
    state.PlayRate = (PlayRate > kAnimEps) ? PlayRate : 1.0f;
    state.ElapsedTime = 0.0f;
    state.bPlaying = true;
    state.bBlendingOut = false;
    state.BlendOutElapsed = 0.0f;
    state.RuntimeNotifyStates = Montage->NotifyStates;
    for (auto& st : state.RuntimeNotifyStates) {
        st.bActive = false;
    }

    const FMontageSection* startSec = nullptr;
    if (StartSectionId.IsValid()) {
        startSec = Montage->FindSection(StartSectionId);
    } else if (!Montage->Sections.IsEmpty()) {
        startSec = &Montage->Sections[0];
    }

    if (startSec) {
        state.CurrentSectionId = startSec->SectionId;
        state.Position = startSec->StartTime;
    } else {
        state.CurrentSectionId = ooo::Uuid7::Nil();
        state.Position = 0.0f;
    }

    UpdateMontageBlendAlpha(state);
    return state;
}

bool JumpToSection(FMontagePlayState& State,
                   const ooo::Uuid7& SectionId,
                   USkeletalMeshComponent* Owner) {
    if (!State.Montage || !SectionId.IsValid()) return false;
    const FMontageSection* targetSec = State.Montage->FindSection(SectionId);
    if (!targetSec) return false;

    EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
    State.CurrentSectionId = targetSec->SectionId;
    State.Position = targetSec->StartTime;
    State.bPlaying = true;
    State.bBlendingOut = false;
    State.BlendOutElapsed = 0.0f;
    UpdateMontageBlendAlpha(State);
    return true;
}

void StopMontage(FMontagePlayState& State, bool bImmediate, USkeletalMeshComponent* Owner) {
    if (!State.bPlaying) return;
    if (bImmediate || !State.Montage || State.Montage->BlendOutTime <= kAnimEps) {
        EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
        State.bPlaying = false;
        State.bBlendingOut = false;
        State.BlendAlpha = 0.0f;
    } else {
        State.bBlendingOut = true;
        State.BlendOutElapsed = 0.0f;
        UpdateMontageBlendAlpha(State);
    }
}

void AdvanceMontage(FMontagePlayState& State, float Dt, USkeletalMeshComponent* Owner) {
    if (!State.bPlaying || !State.Montage || !State.Montage->Sequence || Dt <= 0.0f) {
        return;
    }

    const float seqLen = State.Montage->GetPlayLength();
    const float prevPos = State.Position;
    const float deltaPos = Dt * State.PlayRate;
    State.ElapsedTime += Dt;

    if (State.bBlendingOut) {
        State.BlendOutElapsed += Dt;
        if (State.BlendOutElapsed >= State.Montage->BlendOutTime - kAnimEps) {
            EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
            State.bPlaying = false;
            State.bBlendingOut = false;
            State.BlendAlpha = 0.0f;
            return;
        }
    }

    const FMontageSection* sec = State.Montage->FindSection(State.CurrentSectionId);
    if (sec) {
        const float secStart = sec->StartTime;
        const float secEnd = std::max(secStart, sec->EndTime);
        const float secLen = std::max(kAnimEps, secEnd - secStart);
        const float nextPos = prevPos + deltaPos;

        if (nextPos < secEnd - kAnimEps) {
            DispatchAnimNotifies(State.Montage->Notifies, State.RuntimeNotifyStates,
                                 prevPos, nextPos, seqLen, false, Owner);
            State.Position = nextPos;
        } else {
            DispatchAnimNotifies(State.Montage->Notifies, State.RuntimeNotifyStates,
                                 prevPos, secEnd, seqLen, false, Owner);
            float overshoot = std::max(0.0f, nextPos - secEnd);

            if (sec->bLoopSection && secLen > kAnimEps) {
                EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
                float rem = overshoot;
                int32 loops = 0;
                while (rem > kAnimEps && loops < 32) {
                    ++loops;
                    const float step = std::min(rem, secLen);
                    DispatchAnimNotifies(State.Montage->Notifies, State.RuntimeNotifyStates,
                                         secStart, secStart + step, seqLen, false, Owner);
                    rem -= step;
                    if (rem > kAnimEps) {
                        EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
                    }
                }
                State.Position = secStart + std::fmod(overshoot, secLen);
            } else if (const FMontageSection* nextSec = State.Montage->FindSection(sec->NextSectionId)) {
                EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
                State.CurrentSectionId = nextSec->SectionId;
                const float targetPos = std::min(nextSec->StartTime + overshoot, nextSec->EndTime);
                if (targetPos > nextSec->StartTime + kAnimEps) {
                    DispatchAnimNotifies(State.Montage->Notifies, State.RuntimeNotifyStates,
                                         nextSec->StartTime, targetPos, seqLen, false, Owner);
                }
                State.Position = targetPos;
            } else {
                EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
                State.Position = secEnd;
                State.bPlaying = false;
            }
        }
    } else {
        const float nextPos = prevPos + deltaPos;
        const float clampedEnd = std::min(nextPos, seqLen);
        DispatchAnimNotifies(State.Montage->Notifies, State.RuntimeNotifyStates,
                             prevPos, clampedEnd, seqLen, false, Owner);
        if (nextPos >= seqLen - kAnimEps) {
            EndAllActiveNotifyStates(State.RuntimeNotifyStates, Owner);
            State.Position = seqLen;
            State.bPlaying = false;
        } else {
            State.Position = nextPos;
        }
    }

    UpdateMontageBlendAlpha(State);
}

void EvaluateMontage(const FMontagePlayState& State,
                     const FReferenceSkeleton& RefSkeleton,
                     const TArray<FTransform>& BasePose,
                     TArray<FTransform>& OutPose,
                     TMap<FName, float>* OutMorphs) {
    const int32 numBones = RefSkeleton.GetNum();
    const auto& refPose = RefSkeleton.GetRefBonePose();
    OutPose.SetNum(numBones);
    for (int32 i = 0; i < numBones; ++i) {
        OutPose[i] = BasePose.IsValidIndex(i)
            ? BasePose[i]
            : (refPose.IsValidIndex(i) ? refPose[i] : FTransform::Identity);
    }

    if (!State.bPlaying || !State.Montage || !State.Montage->Sequence || State.BlendAlpha <= kAnimEps) {
        return;
    }

    // Clamp evaluation time inside sequence bounds to avoid unwanted loop wrap at exact end
    const float seqLen = State.Montage->GetPlayLength();
    float evalTime = FMath::Clamp(State.Position, 0.0f, seqLen);
    if (State.Montage->Sequence->bLooping && evalTime >= seqLen - kAnimEps) {
        evalTime = std::max(0.0f, seqLen - 1e-4f);
    }

    TArray<FTransform> montagePose;
    TMap<FName, float> montageMorphs;
    State.Montage->Sequence->EvaluatePose(evalTime, RefSkeleton, montagePose, OutMorphs ? &montageMorphs : nullptr);

    const double alpha = static_cast<double>(FMath::Clamp(State.BlendAlpha, 0.0f, 1.0f));
    for (int32 i = 0; i < numBones; ++i) {
        const FTransform& mXf = montagePose.IsValidIndex(i)
            ? montagePose[i]
            : (refPose.IsValidIndex(i) ? refPose[i] : FTransform::Identity);
        OutPose[i] = BlendTransformLocal(OutPose[i], mXf, alpha);
    }

    if (OutMorphs) {
        for (const auto& [name, val] : montageMorphs) {
            float existing = OutMorphs->FindRef(name);
            OutMorphs->Add(name, existing + (val - existing) * State.BlendAlpha);
        }
    }
}

// ============================================================================
// 3. Per-Bone Layered Blend
// ============================================================================

void BlendPosesPerBone(const FReferenceSkeleton& RefSkel,
                       const TArray<FTransform>& BasePose,
                       const TArray<FTransform>& OverlayPose,
                       int32 BranchRootBoneIdx,
                       int32 BlendDepth,
                       float Alpha,
                       TArray<FTransform>& OutPose) {
    const int32 numBones = RefSkel.GetNum();
    const auto& refPose = RefSkel.GetRefBonePose();
    OutPose.SetNum(numBones);

    const float clampedAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
    const int32 clampedDepth = std::max(0, BlendDepth);
    const bool bValidBranch = (BranchRootBoneIdx >= 0 && BranchRootBoneIdx < numBones);

    // Distance in hierarchy from BranchRootBoneIdx (-1 if outside branch)
    std::vector<int32> branchDist(static_cast<size_t>(std::max(0, numBones)), -1);
    if (bValidBranch) {
        for (int32 i = 0; i < numBones; ++i) {
            int32 cur = i;
            int32 steps = 0;
            while (cur != INDEX_NONE && steps <= numBones) {
                if (cur == BranchRootBoneIdx) {
                    branchDist[static_cast<size_t>(i)] = steps;
                    break;
                }
                cur = RefSkel.GetParentIndex(cur);
                ++steps;
            }
        }
    }

    for (int32 i = 0; i < numBones; ++i) {
        const FTransform& fallback = refPose.IsValidIndex(i) ? refPose[i] : FTransform::Identity;
        const FTransform& baseXf = BasePose.IsValidIndex(i) ? BasePose[i] : fallback;
        const FTransform& overXf = OverlayPose.IsValidIndex(i) ? OverlayPose[i] : fallback;

        const int32 dist = branchDist[static_cast<size_t>(i)];
        if (dist < 0 || clampedAlpha <= 0.0f) {
            OutPose[i] = baseXf;
            continue;
        }

        const float depthFraction = (clampedDepth == 0)
            ? 1.0f
            : FMath::Clamp(static_cast<float>(dist + 1) / static_cast<float>(clampedDepth + 1), 0.0f, 1.0f);
        const double weight = static_cast<double>(clampedAlpha * depthFraction);
        OutPose[i] = BlendTransformLocal(baseXf, overXf, weight);
    }
}

// ============================================================================
// 4. Additive Pose Application (Local-Space & Mesh/Component-Space)
// ============================================================================

void ApplyAdditivePose(const TArray<FTransform>& BasePose,
                       const TArray<FTransform>& AdditivePose,
                       const TArray<FTransform>& RefPose,
                       float Alpha,
                       bool bMeshSpace,
                       const FReferenceSkeleton& RefSkel,
                       TArray<FTransform>& OutPose) {
    const int32 numBones = std::max(RefSkel.GetNum(),
                                    std::max(BasePose.Num(), std::max(AdditivePose.Num(), RefPose.Num())));
    OutPose.SetNum(numBones);
    const double a = static_cast<double>(FMath::Clamp(Alpha, 0.0f, 1.0f));
    const auto& skelRef = RefSkel.GetRefBonePose();

    auto getBone = [&](const TArray<FTransform>& Pose, int32 i) -> FTransform {
        if (Pose.IsValidIndex(i)) return Pose[i];
        if (skelRef.IsValidIndex(i)) return skelRef[i];
        return FTransform::Identity;
    };

    if (!bMeshSpace) {
        for (int32 i = 0; i < numBones; ++i) {
            const FTransform baseXf = getBone(BasePose, i);
            const FTransform addXf = getBone(AdditivePose, i);
            const FTransform refXf = getBone(RefPose, i);

            const FVector deltaT = addXf.Translation - refXf.Translation;
            const FVector deltaS = addXf.Scale3D - refXf.Scale3D;
            const FQuat deltaR = (refXf.Rotation.Inverse() * addXf.Rotation).GetNormalized();
            const FQuat scaledR = FQuat::Slerp(FQuat::Identity, deltaR, a);

            FTransform outXf;
            outXf.Translation = baseXf.Translation + deltaT * a;
            outXf.Scale3D = baseXf.Scale3D + deltaS * a;
            outXf.Rotation = (baseXf.Rotation * scaledR).GetNormalized();
            OutPose[i] = outXf;
        }
        return;
    }

    // Component / Mesh-Space additive:
    // Apply rotation deltas in component space so parent twists do not skew additive orientation.
    const int32 skelBones = RefSkel.GetNum();
    TArray<FTransform> baseCS, addCS, refCS;
    ComputeComponentSpacePose(RefSkel, BasePose, baseCS);
    ComputeComponentSpacePose(RefSkel, AdditivePose, addCS);
    ComputeComponentSpacePose(RefSkel, RefPose, refCS);

    TArray<FQuat> outCSRot;
    outCSRot.SetNum(skelBones);

    for (int32 i = 0; i < numBones; ++i) {
        const FTransform baseXf = getBone(BasePose, i);
        const FTransform addXf = getBone(AdditivePose, i);
        const FTransform refXf = getBone(RefPose, i);

        FTransform outXf;
        outXf.Translation = baseXf.Translation + (addXf.Translation - refXf.Translation) * a;
        outXf.Scale3D = baseXf.Scale3D + (addXf.Scale3D - refXf.Scale3D) * a;

        if (i < skelBones) {
            const FQuat deltaRotCS = (addCS[i].Rotation * refCS[i].Rotation.Inverse()).GetNormalized();
            const FQuat scaledDeltaCS = FQuat::Slerp(FQuat::Identity, deltaRotCS, a);
            outCSRot[i] = (scaledDeltaCS * baseCS[i].Rotation).GetNormalized();

            const int32 parent = RefSkel.GetParentIndex(i);
            if (parent >= 0 && parent < i) {
                outXf.Rotation = (outCSRot[parent].Inverse() * outCSRot[i]).GetNormalized();
            } else {
                outXf.Rotation = outCSRot[i];
            }
        } else {
            const FQuat deltaR = (refXf.Rotation.Inverse() * addXf.Rotation).GetNormalized();
            outXf.Rotation = (baseXf.Rotation * FQuat::Slerp(FQuat::Identity, deltaR, a)).GetNormalized();
        }
        OutPose[i] = outXf;
    }
}

// ============================================================================
// 5. FVioInertializer (Quintic C2 Decay)
// ============================================================================

void FVioInertializer::CaptureCut(const TArray<FTransform>& PrevPoseA,
                                  const TArray<FTransform>& PrevPoseB,
                                  float PrevDt,
                                  const TArray<FTransform>& NewTargetPose,
                                  float BlendDuration) {
    const int32 numBones = std::max(PrevPoseB.Num(), NewTargetPose.Num());
    BoneStates_.SetNum(numBones);
    ElapsedTime_ = 0.0f;
    BlendDuration_ = std::max(0.0f, BlendDuration);
    bActive_ = (BlendDuration_ > kAnimEps && numBones > 0);

    const double invDt = (PrevDt > kAnimEps) ? (1.0 / static_cast<double>(PrevDt)) : 0.0;

    for (int32 i = 0; i < numBones; ++i) {
        const FTransform poseB = PrevPoseB.IsValidIndex(i) ? PrevPoseB[i] : FTransform::Identity;
        const FTransform poseA = PrevPoseA.IsValidIndex(i) ? PrevPoseA[i] : poseB;
        const FTransform target = NewTargetPose.IsValidIndex(i) ? NewTargetPose[i] : FTransform::Identity;

        FBoneInertialState st;
        st.PosOffset = poseB.Translation - target.Translation;
        st.PosVelocity = (poseB.Translation - poseA.Translation) * invDt;

        st.ScaleOffset = poseB.Scale3D - target.Scale3D;
        st.ScaleVelocity = (poseB.Scale3D - poseA.Scale3D) * invDt;

        const FQuat rotDelta = (poseB.Rotation * target.Rotation.Inverse()).GetNormalized();
        st.RotOffsetVec = QuatToRotVec(rotDelta);

        const FQuat rotStep = (poseB.Rotation * poseA.Rotation.Inverse()).GetNormalized();
        st.AngVelocity = QuatToRotVec(rotStep) * invDt;

        BoneStates_[i] = st;
    }
}

void FVioInertializer::Evaluate(float Dt,
                                const TArray<FTransform>& CurrentTargetPose,
                                TArray<FTransform>& OutPose) {
    if (Dt > 0.0f) {
        ElapsedTime_ += Dt;
    }

    if (!bActive_ || BlendDuration_ <= kAnimEps || ElapsedTime_ >= BlendDuration_) {
        bActive_ = false;
        OutPose = CurrentTargetPose;
        return;
    }

    // Quintic Hermite basis satisfying:
    //   h0(0)=1, h0'(0)=0, h0''(0)=0, h0(1)=0, h0'(1)=0, h0''(1)=0
    //   h1(0)=0, h1'(0)=1, h1''(0)=0, h1(1)=0, h1'(1)=0, h1''(1)=0
    const double T = static_cast<double>(BlendDuration_);
    const double u = FMath::Clamp(static_cast<double>(ElapsedTime_) / T, 0.0, 1.0);
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double u4 = u3 * u;
    const double u5 = u4 * u;

    const double h0 = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5;
    const double h1 = u - 6.0 * u3 + 8.0 * u4 - 3.0 * u5;

    const int32 numBones = CurrentTargetPose.Num();
    OutPose.SetNum(numBones);

    for (int32 i = 0; i < numBones; ++i) {
        const FTransform& target = CurrentTargetPose[i];
        if (!BoneStates_.IsValidIndex(i)) {
            OutPose[i] = target;
            continue;
        }
        const FBoneInertialState& st = BoneStates_[i];

        const FVector posOff = st.PosOffset * h0 + (st.PosVelocity * T) * h1;
        const FVector scaleOff = st.ScaleOffset * h0 + (st.ScaleVelocity * T) * h1;
        const FVector rotOff = st.RotOffsetVec * h0 + (st.AngVelocity * T) * h1;

        FTransform outXf;
        outXf.Translation = target.Translation + posOff;
        outXf.Scale3D = target.Scale3D + scaleOff;
        outXf.Rotation = (RotVecToQuat(rotOff) * target.Rotation).GetNormalized();
        OutPose[i] = outXf;
    }
}

void FVioInertializer::Reset() {
    BoneStates_.Empty();
    ElapsedTime_ = 0.0f;
    BlendDuration_ = 0.0f;
    bActive_ = false;
}

// ============================================================================
// 6. Root Motion Extraction & Pose Stripping
// ============================================================================

FTransform ExtractRootMotion(const UAnimSequence& Seq,
                             float PrevTime,
                             float CurTime,
                             bool bLooping,
                             int32 RootBoneIdx) {
    if (!Seq.BoneTracks.IsValidIndex(RootBoneIdx)) {
        return FTransform::Identity;
    }

    const FRawAnimSequenceTrack& rootTrack = Seq.BoneTracks[RootBoneIdx];
    const float len = (Seq.SequenceLength > 1e-5f) ? Seq.SequenceLength : 1.0f;
    const float rate = Seq.RateScale;

    const float scaledPrev = PrevTime * rate;
    const float scaledCur = CurTime * rate;

    if (!bLooping) {
        const float t0 = FMath::Clamp(scaledPrev, 0.0f, len);
        const float t1 = FMath::Clamp(scaledCur, 0.0f, len);
        const FTransform xf0 = SampleAnimTrackAtTime(rootTrack, t0, len);
        const FTransform xf1 = SampleAnimTrackAtTime(rootTrack, t1, len);
        return xf1.GetRelativeTransform(xf0);
    }

    // Looping root motion: support both unwrapped CurTime > len and pre-wrapped CurTime < PrevTime
    float p = WrapTimePositive(scaledPrev, len);
    float dt = 0.0f;
    if (scaledCur >= scaledPrev) {
        dt = scaledCur - scaledPrev;
    } else {
        float c = WrapTimePositive(scaledCur, len);
        dt = (len - p) + c;
    }
    if (dt <= kAnimEps) {
        return FTransform::Identity;
    }

    FTransform totalDelta = FTransform::Identity;
    float cursor = p;
    float remaining = dt;
    int32 safetyIters = 0;

    while (remaining > kAnimEps && safetyIters < 64) {
        ++safetyIters;
        const float segEnd = std::min(cursor + remaining, len);
        const float segSpan = segEnd - cursor;
        if (segSpan <= kAnimEps) {
            cursor = 0.0f;
            continue;
        }
        const FTransform xf0 = SampleAnimTrackAtTime(rootTrack, cursor, len);
        const FTransform xf1 = SampleAnimTrackAtTime(rootTrack, segEnd, len);
        const FTransform segDelta = xf1.GetRelativeTransform(xf0);

        // Compose in local-first order: segDelta applied after totalDelta
        totalDelta = segDelta * totalDelta;

        remaining -= segSpan;
        cursor = (segEnd >= len - kAnimEps) ? 0.0f : segEnd;
    }

    return totalDelta;
}

void StripRootMotionFromPose(TArray<FTransform>& LocalPose,
                             const FReferenceSkeleton& RefSkel,
                             int32 RootBoneIdx) {
    if (!LocalPose.IsValidIndex(RootBoneIdx)) return;
    const auto& refPose = RefSkel.GetRefBonePose();
    LocalPose[RootBoneIdx] = refPose.IsValidIndex(RootBoneIdx) ? refPose[RootBoneIdx] : FTransform::Identity;
}

// ============================================================================
// 7. UVioMotionMatcher
// ============================================================================

void FVioMotionFeature::ToArray(float Out[kNumChannels]) const {
    int32 idx = 0;
    auto pushVec3 = [&](const FVector& v) {
        Out[idx++] = static_cast<float>(v.X);
        Out[idx++] = static_cast<float>(v.Y);
        Out[idx++] = static_cast<float>(v.Z);
    };
    pushVec3(LeftFootPos);
    pushVec3(LeftFootVel);
    pushVec3(RightFootPos);
    pushVec3(RightFootVel);
    pushVec3(HipVel);
    for (int32 i = 0; i < 3; ++i) {
        Out[idx++] = static_cast<float>(TrajectoryPos[i].X);
        Out[idx++] = static_cast<float>(TrajectoryPos[i].Y);
    }
    for (int32 i = 0; i < 3; ++i) {
        Out[idx++] = static_cast<float>(TrajectoryFacing[i].X);
        Out[idx++] = static_cast<float>(TrajectoryFacing[i].Y);
    }
}

void UVioMotionMatcher::AddClip(const ooo::Uuid7& ClipId,
                                const UAnimSequence* Seq,
                                const FReferenceSkeleton& RefSkel,
                                int32 LeftFootBone,
                                int32 RightFootBone,
                                int32 RootBone,
                                float SampleRateHz) {
    if (!ClipId.IsValid() || !Seq || RefSkel.GetNum() <= 0) return;

    const float rateHz = std::max(1.0f, SampleRateHz);
    const float dt = 1.0f / rateHz;
    const float len = std::max(kAnimEps, Seq->GetPlayLength());
    const int32 numFrames = std::max(1, static_cast<int32>(std::floor(len * rateHz)) + 1);

    auto evalCSAt = [&](float t, TArray<FTransform>& OutCS) {
        TArray<FTransform> localPose;
        Seq->EvaluatePose(t, RefSkel, localPose);
        ComputeComponentSpacePose(RefSkel, localPose, OutCS);
    };

    static constexpr float kHorizons[3] = {0.2f, 0.4f, 0.6f};
    const float velStep = std::min(dt, 0.05f);

    for (int32 f = 0; f < numFrames; ++f) {
        const float t = std::min(static_cast<float>(f) * dt, len);
        float tPrev = t - velStep;
        float tNext = t + velStep;
        if (!Seq->bLooping) {
            tPrev = FMath::Clamp(tPrev, 0.0f, len);
            tNext = FMath::Clamp(tNext, 0.0f, len);
        }
        const float span = std::max(kAnimEps, tNext - tPrev);

        TArray<FTransform> csCur, csPrev, csNext;
        evalCSAt(t, csCur);
        evalCSAt(tPrev, csPrev);
        evalCSAt(tNext, csNext);

        const FTransform rootCur = csCur.IsValidIndex(RootBone) ? csCur[RootBone] : FTransform::Identity;

        FVioMotionFeature feat;
        if (csCur.IsValidIndex(LeftFootBone)) {
            feat.LeftFootPos = rootCur.InverseTransformPosition(csCur[LeftFootBone].Translation);
            const FVector velWorld = (csNext[LeftFootBone].Translation - csPrev[LeftFootBone].Translation) / static_cast<double>(span);
            feat.LeftFootVel = rootCur.InverseTransformVector(velWorld);
        }
        if (csCur.IsValidIndex(RightFootBone)) {
            feat.RightFootPos = rootCur.InverseTransformPosition(csCur[RightFootBone].Translation);
            const FVector velWorld = (csNext[RightFootBone].Translation - csPrev[RightFootBone].Translation) / static_cast<double>(span);
            feat.RightFootVel = rootCur.InverseTransformVector(velWorld);
        }

        // Hip / root linear velocity in root-local frame (handles looping clips cleanly)
        const FTransform hipDelta = ExtractRootMotion(*Seq, t, t + velStep, Seq->bLooping, RootBone);
        feat.HipVel = hipDelta.Translation / static_cast<double>(velStep);

        // Future trajectory at +0.2s, +0.4s, +0.6s in root-local XY
        for (int32 h = 0; h < 3; ++h) {
            const FTransform futDelta = ExtractRootMotion(*Seq, t, t + kHorizons[h], Seq->bLooping, RootBone);
            feat.TrajectoryPos[h] = FVector2D(futDelta.Translation.X, futDelta.Translation.Y);
            const FVector fwd = futDelta.Rotation.RotateVector(FVector::ForwardVector);
            const double len2D = std::sqrt(fwd.X * fwd.X + fwd.Y * fwd.Y);
            if (len2D > 1e-6) {
                feat.TrajectoryFacing[h] = FVector2D(fwd.X / len2D, fwd.Y / len2D);
            } else {
                feat.TrajectoryFacing[h] = FVector2D(1.0, 0.0);
            }
        }

        FIndexedFrame indexed;
        indexed.ClipId = ClipId;
        indexed.Time = t;
        feat.ToArray(indexed.Raw.data());
        indexed.Norm = indexed.Raw;
        Frames_.push_back(std::move(indexed));
    }

    bBuilt_ = false;
}

void UVioMotionMatcher::BuildDatabase() {
    Mean_.fill(0.0f);
    StdDev_.fill(1.0f);
    InvStdDev_.fill(1.0f);

    if (Frames_.empty()) {
        bBuilt_ = true;
        return;
    }

    const double invN = 1.0 / static_cast<double>(Frames_.size());
    std::array<double, FVioMotionFeature::kNumChannels> sum{};
    std::array<double, FVioMotionFeature::kNumChannels> sumSq{};

    for (const auto& f : Frames_) {
        for (int32 c = 0; c < FVioMotionFeature::kNumChannels; ++c) {
            const double v = static_cast<double>(f.Raw[static_cast<size_t>(c)]);
            sum[static_cast<size_t>(c)] += v;
            sumSq[static_cast<size_t>(c)] += v * v;
        }
    }

    for (int32 c = 0; c < FVioMotionFeature::kNumChannels; ++c) {
        const size_t cu = static_cast<size_t>(c);
        const double mean = sum[cu] * invN;
        const double var = std::max(0.0, sumSq[cu] * invN - mean * mean);
        const double sd = std::sqrt(var);
        Mean_[cu] = static_cast<float>(mean);
        StdDev_[cu] = static_cast<float>(sd);
        InvStdDev_[cu] = (sd > 1e-4) ? static_cast<float>(1.0 / sd) : 1.0f;
    }

    for (auto& f : Frames_) {
        for (int32 c = 0; c < FVioMotionFeature::kNumChannels; ++c) {
            const size_t cu = static_cast<size_t>(c);
            f.Norm[cu] = (f.Raw[cu] - Mean_[cu]) * InvStdDev_[cu];
        }
    }

    bBuilt_ = true;
}

FVioMotionMatchResult UVioMotionMatcher::SearchBestPose(const FVioMotionFeature& Query,
                                                        const ooo::Uuid7& CurrentClipId,
                                                        float CurrentTime,
                                                        float ContinuationBias) const {
    FVioMotionMatchResult best;
    if (Frames_.empty()) return best;

    std::array<float, FVioMotionFeature::kNumChannels> qRaw{};
    std::array<float, FVioMotionFeature::kNumChannels> qNorm{};
    Query.ToArray(qRaw.data());

    for (int32 c = 0; c < FVioMotionFeature::kNumChannels; ++c) {
        const size_t cu = static_cast<size_t>(c);
        qNorm[cu] = bBuilt_ ? ((qRaw[cu] - Mean_[cu]) * InvStdDev_[cu]) : qRaw[cu];
    }

    const float bias = FMath::Clamp(ContinuationBias, 0.0f, 1.0f);
    float bestCost = std::numeric_limits<float>::max();

    for (const auto& f : Frames_) {
        float costSq = 0.0f;
        for (int32 c = 0; c < FVioMotionFeature::kNumChannels; ++c) {
            const size_t cu = static_cast<size_t>(c);
            const float diff = (bBuilt_ ? f.Norm[cu] : f.Raw[cu]) - qNorm[cu];
            costSq += ChannelWeights[cu] * diff * diff;
        }
        float cost = std::sqrt(std::max(0.0f, costSq));

        if (CurrentClipId.IsValid() && f.ClipId == CurrentClipId && std::fabs(f.Time - CurrentTime) <= 0.1f) {
            cost *= bias;
        }

        if (cost < bestCost) {
            bestCost = cost;
            best.ClipId = f.ClipId;
            best.Time = f.Time;
            best.Cost = cost;
            best.Valid = true;
        }
    }

    return best;
}

void UVioMotionMatcher::Clear() {
    Frames_.clear();
    Mean_.fill(0.0f);
    StdDev_.fill(1.0f);
    InvStdDev_.fill(1.0f);
    bBuilt_ = false;
}

// ============================================================================
// 8. UVioIKRetargeter
// ============================================================================

ooo::Uuid7 UVioIKRetargeter::AddRetargetChain(const FVioRetargetChain& Chain) {
    FVioRetargetChain copy = Chain;
    if (!copy.ChainId.IsValid()) {
        copy.ChainId = ooo::Uuid7::New();
    }
    Chains_.Add(std::move(copy));
    return Chains_.Last().ChainId;
}

ooo::Uuid7 UVioIKRetargeter::AddRetargetChain(const TArray<int32>& SrcBones,
                                                 const TArray<int32>& DstBones,
                                                 bool bUseTwoBoneIK,
                                                 const FVector& PoleVector) {
    FVioRetargetChain chain;
    chain.SrcBones = SrcBones;
    chain.DstBones = DstBones;
    chain.bUseTwoBoneIK = bUseTwoBoneIK;
    chain.PoleVector = PoleVector;
    return AddRetargetChain(chain);
}

const FVioRetargetChain* UVioIKRetargeter::FindChain(const ooo::Uuid7& ChainId) const {
    if (!ChainId.IsValid()) return nullptr;
    for (const auto& c : Chains_) {
        if (c.ChainId == ChainId) return &c;
    }
    return nullptr;
}

void UVioIKRetargeter::SetRootBones(int32 SrcRoot, int32 DstRoot) {
    SrcRootBone_ = SrcRoot;
    DstRootBone_ = DstRoot;
}

void UVioIKRetargeter::RetargetPose(const FReferenceSkeleton& SrcRef,
                                    const TArray<FTransform>& SrcLocalPose,
                                    const FReferenceSkeleton& DstRef,
                                    TArray<FTransform>& OutDstLocalPose) const {
    const int32 dstNum = DstRef.GetNum();
    OutDstLocalPose = DstRef.GetRefBonePose();
    if (dstNum <= 0 || SrcRef.GetNum() <= 0) return;

    TArray<FTransform> srcRefCS, srcPoseCS, dstRefCS, dstPoseCS;
    ComputeComponentSpacePose(SrcRef, SrcRef.GetRefBonePose(), srcRefCS);
    ComputeComponentSpacePose(SrcRef, SrcLocalPose, srcPoseCS);
    ComputeComponentSpacePose(DstRef, DstRef.GetRefBonePose(), dstRefCS);
    dstPoseCS = dstRefCS;

    // 1. Hip / Root height ratio normalization
    double heightRatio = 1.0;
    const bool bValidRoots = srcRefCS.IsValidIndex(SrcRootBone_) && dstRefCS.IsValidIndex(DstRootBone_);
    if (bValidRoots) {
        double srcH = std::fabs(srcRefCS[SrcRootBone_].Translation.Z);
        double dstH = std::fabs(dstRefCS[DstRootBone_].Translation.Z);
        if (srcH <= 1e-4 || dstH <= 1e-4) {
            double srcMaxZ = 0.0, dstMaxZ = 0.0;
            for (const auto& xf : srcRefCS) srcMaxZ = std::max(srcMaxZ, std::fabs(xf.Translation.Z));
            for (const auto& xf : dstRefCS) dstMaxZ = std::max(dstMaxZ, std::fabs(xf.Translation.Z));
            srcH = srcMaxZ;
            dstH = dstMaxZ;
        }
        if (srcH > 1e-4 && dstH > 1e-4) {
            heightRatio = dstH / srcH;
        }

        const FVector srcRootDelta = srcPoseCS[SrcRootBone_].Translation - srcRefCS[SrcRootBone_].Translation;
        const FQuat srcRootDeltaRot = (srcPoseCS[SrcRootBone_].Rotation * srcRefCS[SrcRootBone_].Rotation.Inverse()).GetNormalized();

        FTransform dstRootCS = dstRefCS[DstRootBone_];
        dstRootCS.Translation = dstRefCS[DstRootBone_].Translation + srcRootDelta * heightRatio;
        dstRootCS.Rotation = (srcRootDeltaRot * dstRefCS[DstRootBone_].Rotation).GetNormalized();

        const int32 dstRootParent = DstRef.GetParentIndex(DstRootBone_);
        if (dstRootParent >= 0 && dstPoseCS.IsValidIndex(dstRootParent)) {
            OutDstLocalPose[DstRootBone_] = dstRootCS.GetRelativeTransform(dstPoseCS[dstRootParent]);
        } else {
            OutDstLocalPose[DstRootBone_] = dstRootCS;
        }
        ComputeComponentSpacePose(DstRef, OutDstLocalPose, dstPoseCS);
    }

    // 2. Remap chain rotations (FK) + optional Two-Bone IK end-effector preservation
    for (const auto& chain : Chains_) {
        if (chain.SrcBones.IsEmpty() || chain.DstBones.IsEmpty()) continue;

        // FK pass: transfer component-space rotation deltas along the chain
        for (int32 k = 0; k < chain.DstBones.Num(); ++k) {
            int32 sk = 0;
            if (chain.SrcBones.Num() == chain.DstBones.Num()) {
                sk = k;
            } else if (chain.DstBones.Num() > 1) {
                const double t = static_cast<double>(k) / static_cast<double>(chain.DstBones.Num() - 1);
                sk = FMath::Clamp(FMath::RoundToInt(t * static_cast<double>(chain.SrcBones.Num() - 1)),
                                  0, chain.SrcBones.Num() - 1);
            }

            const int32 sb = chain.SrcBones[sk];
            const int32 db = chain.DstBones[k];
            if (!srcRefCS.IsValidIndex(sb) || !srcPoseCS.IsValidIndex(sb) || !dstRefCS.IsValidIndex(db)) continue;

            const FQuat srcDeltaCS = (srcPoseCS[sb].Rotation * srcRefCS[sb].Rotation.Inverse()).GetNormalized();
            const FQuat targetDstCSRot = (srcDeltaCS * dstRefCS[db].Rotation).GetNormalized();

            const int32 parent = DstRef.GetParentIndex(db);
            if (parent >= 0 && dstPoseCS.IsValidIndex(parent)) {
                OutDstLocalPose[db].Rotation = (dstPoseCS[parent].Rotation.Inverse() * targetDstCSRot).GetNormalized();
            } else {
                OutDstLocalPose[db].Rotation = targetDstCSRot;
            }
            ComputeComponentSpacePose(DstRef, OutDstLocalPose, dstPoseCS);
        }

        // Optional Two-Bone IK pass to preserve scaled end-effector reach
        if (chain.bUseTwoBoneIK && chain.SrcBones.Num() >= 3 && chain.DstBones.Num() >= 3) {
            const int32 sRoot = chain.SrcBones[0];
            const int32 sMid = chain.SrcBones[chain.SrcBones.Num() / 2];
            const int32 sEnd = chain.SrcBones.Last();

            const int32 dRoot = chain.DstBones[0];
            const int32 dMid = chain.DstBones[chain.DstBones.Num() / 2];
            const int32 dEnd = chain.DstBones.Last();

            if (!srcRefCS.IsValidIndex(sRoot) || !srcRefCS.IsValidIndex(sMid) || !srcRefCS.IsValidIndex(sEnd) ||
                !dstRefCS.IsValidIndex(dRoot) || !dstRefCS.IsValidIndex(dMid) || !dstRefCS.IsValidIndex(dEnd)) {
                continue;
            }

            const double srcLimbLen = (srcRefCS[sMid].Translation - srcRefCS[sRoot].Translation).Size() +
                                      (srcRefCS[sEnd].Translation - srcRefCS[sMid].Translation).Size();
            const double dstLimbLen = (dstRefCS[dMid].Translation - dstRefCS[dRoot].Translation).Size() +
                                      (dstRefCS[dEnd].Translation - dstRefCS[dMid].Translation).Size();
            const double limbScale = (srcLimbLen > 1e-4 && dstLimbLen > 1e-4) ? (dstLimbLen / srcLimbLen) : heightRatio;

            const FVector srcOffset = srcPoseCS[sEnd].Translation - srcPoseCS[sRoot].Translation;
            const FVector rootPos = dstPoseCS[dRoot].Translation;
            const FVector midPos = dstPoseCS[dMid].Translation;
            const FVector endPos = dstPoseCS[dEnd].Translation;
            const FVector targetPos = rootPos + srcOffset * limbScale;
            const FVector jointTargetPos = rootPos + chain.PoleVector;

            // Preserve desired end-effector CS rotation from FK pass
            const FQuat desiredEndCSRot = dstPoseCS[dEnd].Rotation;

            FVector outJointPos, outEndPos;
            ooo::SolveTwoBoneIK(rootPos, midPos, endPos, targetPos, jointTargetPos, outJointPos, outEndPos);

            // Rotate upper limb bone (dRoot -> dMid)
            const FVector curUpper = (dstPoseCS[dMid].Translation - dstPoseCS[dRoot].Translation).GetSafeNormal();
            const FVector newUpper = (outJointPos - dstPoseCS[dRoot].Translation).GetSafeNormal();
            if (!curUpper.IsZero() && !newUpper.IsZero()) {
                const FQuat upperDelta = FQuat::FindBetweenNormals(curUpper, newUpper);
                const FQuat newRootCSRot = (upperDelta * dstPoseCS[dRoot].Rotation).GetNormalized();
                const int32 pRoot = DstRef.GetParentIndex(dRoot);
                OutDstLocalPose[dRoot].Rotation = (pRoot >= 0 && dstPoseCS.IsValidIndex(pRoot))
                    ? (dstPoseCS[pRoot].Rotation.Inverse() * newRootCSRot).GetNormalized()
                    : newRootCSRot;
                ComputeComponentSpacePose(DstRef, OutDstLocalPose, dstPoseCS);
            }

            // Rotate lower limb bone (dMid -> dEnd)
            const FVector curLower = (dstPoseCS[dEnd].Translation - dstPoseCS[dMid].Translation).GetSafeNormal();
            const FVector newLower = (outEndPos - dstPoseCS[dMid].Translation).GetSafeNormal();
            if (!curLower.IsZero() && !newLower.IsZero()) {
                const FQuat lowerDelta = FQuat::FindBetweenNormals(curLower, newLower);
                const FQuat newMidCSRot = (lowerDelta * dstPoseCS[dMid].Rotation).GetNormalized();
                const int32 pMid = DstRef.GetParentIndex(dMid);
                OutDstLocalPose[dMid].Rotation = (pMid >= 0 && dstPoseCS.IsValidIndex(pMid))
                    ? (dstPoseCS[pMid].Rotation.Inverse() * newMidCSRot).GetNormalized()
                    : newMidCSRot;
                ComputeComponentSpacePose(DstRef, OutDstLocalPose, dstPoseCS);
            }

            // Restore end-effector orientation in component space
            const int32 pEnd = DstRef.GetParentIndex(dEnd);
            OutDstLocalPose[dEnd].Rotation = (pEnd >= 0 && dstPoseCS.IsValidIndex(pEnd))
                ? (dstPoseCS[pEnd].Rotation.Inverse() * desiredEndCSRot).GetNormalized()
                : desiredEndCSRot;
            ComputeComponentSpacePose(DstRef, OutDstLocalPose, dstPoseCS);
        }
    }
}

// ============================================================================
// 9. UVioPhysicalAnimationComponent
// ============================================================================

void UVioPhysicalAnimationComponent::InitializeRagdoll(USkeletalMeshComponent* Mesh,
                                                       ooo::VioArticulatedWorld& PhysWorld,
                                                       float DefaultBoneMass) {
    // Clean up any prior physics state
    for (const auto& jid : JointIds_) {
        PhysWorld.RemoveJoint(jid);
    }
    JointIds_.Empty();
    for (const auto& [boneIdx, bodyId] : BoneToBodyId_) {
        (void)boneIdx;
        PhysWorld.RemoveBody(bodyId);
    }
    BoneToBodyId_.clear();
    BoneSimulated_.Empty();
    PrevTargetWorldPose_.Empty();
    bInitialized_ = false;
    TargetMesh = Mesh;

    if (!Mesh || !Mesh->GetSkinnedAsset()) return;

    const FReferenceSkeleton& refSkel = Mesh->GetSkinnedAsset()->GetRefSkeleton();
    const int32 numBones = refSkel.GetNum();
    if (numBones <= 0) return;

    Mesh->RefreshBoneTransforms();
    const FTransform compToWorld = Mesh->GetComponentTransform();

    std::vector<FTransform> wsTransforms(static_cast<size_t>(numBones));
    std::vector<std::vector<int32>> children(static_cast<size_t>(numBones));
    for (int32 i = 0; i < numBones; ++i) {
        wsTransforms[static_cast<size_t>(i)] = Mesh->GetBoneTransform(i, compToWorld);
        const int32 p = refSkel.GetParentIndex(i);
        if (p >= 0 && p < numBones) {
            children[static_cast<size_t>(p)].push_back(i);
        }
    }

    const double boneMass = std::max(0.1, static_cast<double>(DefaultBoneMass));

    // Create one dynamic articulated body per bone
    for (int32 i = 0; i < numBones; ++i) {
        double boneLen = 20.0;
        const auto& chList = children[static_cast<size_t>(i)];
        if (!chList.empty()) {
            double avgLen = 0.0;
            for (int32 ch : chList) {
                avgLen += (wsTransforms[static_cast<size_t>(ch)].Translation - wsTransforms[static_cast<size_t>(i)].Translation).Size();
            }
            avgLen /= static_cast<double>(chList.size());
            if (avgLen > 2.0) boneLen = avgLen;
        } else {
            const int32 p = refSkel.GetParentIndex(i);
            if (p >= 0 && p < numBones) {
                const double pLen = (wsTransforms[static_cast<size_t>(i)].Translation - wsTransforms[static_cast<size_t>(p)].Translation).Size();
                if (pLen > 2.0) boneLen = pLen * 0.6;
            }
        }

        const double radius = FMath::Clamp(boneLen * 0.22, 3.5, 14.0);
        const double halfH = std::max(radius, boneLen * 0.45);

        ooo::FVioArticulatedBody body;
        body.type = ooo::VioBodyType::Dynamic;
        body.shape = ooo::FVioColliderShape::MakeCapsule(radius, halfH);
        body.position = wsTransforms[static_cast<size_t>(i)].Translation;
        body.rotation = wsTransforms[static_cast<size_t>(i)].Rotation.GetNormalized();
        body.mass = boneMass;
        body.restitution = 0.1;
        body.friction = 0.6;
        body.linear_damping = 0.05;
        body.angular_damping = 0.15;

        const ooo::Uuid7 bodyId = PhysWorld.AddBody(body);
        BoneToBodyId_[i] = bodyId;
    }

    // Connect parent-child bones with Hinge (single-chain mid-limb joints) or ConeTwist joints
    for (int32 i = 0; i < numBones; ++i) {
        const int32 p = refSkel.GetParentIndex(i);
        if (p < 0 || p >= numBones) continue;

        auto itP = BoneToBodyId_.find(p);
        auto itC = BoneToBodyId_.find(i);
        if (itP == BoneToBodyId_.end() || itC == BoneToBodyId_.end()) continue;

        const FTransform& pWS = wsTransforms[static_cast<size_t>(p)];
        const FTransform& cWS = wsTransforms[static_cast<size_t>(i)];
        const FVector offsetW = cWS.Translation - pWS.Translation;
        const FVector boneAxisW = offsetW.GetSafeNormal(kMathEps, FVector::UpVector);

        const bool bUseHinge = (p > 0) &&
                               (children[static_cast<size_t>(p)].size() == 1) &&
                               (children[static_cast<size_t>(i)].size() == 1);

        ooo::FVioJointDesc jd;
        jd.body_a = itP->second;
        jd.body_b = itC->second;
        jd.local_anchor_a = pWS.Rotation.UnrotateVector(offsetW);
        jd.local_anchor_b = FVector::ZeroVector;
        jd.enable_limits = true;
        jd.stiffness = 0.95;
        jd.damping = 0.2;

        if (bUseHinge) {
            const FVector hingeAxisW = MakePerpVector(boneAxisW);
            jd.type = ooo::EVioJointType::Hinge;
            jd.local_axis_a = pWS.Rotation.UnrotateVector(hingeAxisW).GetSafeNormal(kMathEps, FVector::RightVector);
            jd.local_axis_b = cWS.Rotation.UnrotateVector(hingeAxisW).GetSafeNormal(kMathEps, FVector::RightVector);
            jd.limit_min = -1.6;
            jd.limit_max = 1.6;
        } else {
            jd.type = ooo::EVioJointType::ConeTwist;
            jd.local_axis_a = pWS.Rotation.UnrotateVector(boneAxisW).GetSafeNormal(kMathEps, FVector::UpVector);
            jd.local_axis_b = cWS.Rotation.UnrotateVector(boneAxisW).GetSafeNormal(kMathEps, FVector::UpVector);
            jd.swing_limit_rad = 0.7853981633974483; // 45 deg
            jd.twist_limit_rad = 0.5235987755982988; // 30 deg
        }

        JointIds_.Add(PhysWorld.AddJoint(jd));
    }

    BoneSimulated_.Init(1, numBones);
    PrevTargetWorldPose_.SetNum(numBones);
    for (int32 i = 0; i < numBones; ++i) {
        PrevTargetWorldPose_[i] = wsTransforms[static_cast<size_t>(i)];
    }
    bInitialized_ = true;
}

void UVioPhysicalAnimationComponent::SetPhysicsBlendWeight(float Weight) {
    PhysicsBlendWeight_ = FMath::Clamp(Weight, 0.0f, 1.0f);
}

void UVioPhysicalAnimationComponent::SetSimulatedBelowBone(int32 RootBoneIdx, bool bSimulate) {
    if (!TargetMesh || !TargetMesh->GetSkinnedAsset()) return;
    const FReferenceSkeleton& refSkel = TargetMesh->GetSkinnedAsset()->GetRefSkeleton();
    const int32 numBones = refSkel.GetNum();
    if (BoneSimulated_.Num() != numBones) {
        BoneSimulated_.Init(1, numBones);
    }
    if (RootBoneIdx < 0 || RootBoneIdx >= numBones) return;

    for (int32 i = 0; i < numBones; ++i) {
        int32 cur = i;
        int32 guard = 0;
        while (cur != INDEX_NONE && guard <= numBones) {
            if (cur == RootBoneIdx) {
                BoneSimulated_[i] = bSimulate ? 1 : 0;
                break;
            }
            cur = refSkel.GetParentIndex(cur);
            ++guard;
        }
    }
}

bool UVioPhysicalAnimationComponent::IsBoneSimulated(int32 BoneIdx) const {
    return BoneSimulated_.IsValidIndex(BoneIdx) ? (BoneSimulated_[BoneIdx] != 0) : false;
}

ooo::Uuid7 UVioPhysicalAnimationComponent::GetBodyIdForBone(int32 BoneIdx) const {
    auto it = BoneToBodyId_.find(BoneIdx);
    return (it != BoneToBodyId_.end()) ? it->second : ooo::Uuid7::Nil();
}

void UVioPhysicalAnimationComponent::TickPhysicalAnimation(float Dt,
                                                           ooo::VioArticulatedWorld& PhysWorld,
                                                           bool bStepWorld,
                                                           const ooo::CollisionWorld* StaticWorld) {
    if (!bInitialized_ || !TargetMesh || !TargetMesh->GetSkinnedAsset() || Dt <= kAnimEps) {
        return;
    }

    const FReferenceSkeleton& refSkel = TargetMesh->GetSkinnedAsset()->GetRefSkeleton();
    const int32 numBones = refSkel.GetNum();
    if (numBones <= 0) return;

    TargetMesh->RefreshBoneTransforms();
    const FTransform compToWorld = TargetMesh->GetComponentTransform();
    const TArray<FTransform> animLocalPose = TargetMesh->BoneSpaceTransforms;

    TArray<FTransform> animWS;
    animWS.SetNum(numBones);
    for (int32 i = 0; i < numBones; ++i) {
        animWS[i] = TargetMesh->GetBoneTransform(i, compToWorld);
    }
    if (PrevTargetWorldPose_.Num() != numBones) {
        PrevTargetWorldPose_ = animWS;
    }

    const double invDt = 1.0 / static_cast<double>(Dt);
    const double driveScale = static_cast<double>(1.0f - PhysicsBlendWeight_);

    // 1. Apply kinematic sync or PD kinematic drive springs to physics bodies
    for (int32 i = 0; i < numBones; ++i) {
        auto it = BoneToBodyId_.find(i);
        if (it == BoneToBodyId_.end()) continue;
        ooo::FVioArticulatedBody* body = PhysWorld.FindBody(it->second);
        if (!body) continue;

        const FVector targetLinVel = (animWS[i].Translation - PrevTargetWorldPose_[i].Translation) * invDt;
        const FQuat qStep = (animWS[i].Rotation * PrevTargetWorldPose_[i].Rotation.Inverse()).GetNormalized();
        const FVector targetAngVel = QuatToRotVec(qStep) * invDt;

        const bool bSim = BoneSimulated_.IsValidIndex(i) && (BoneSimulated_[i] != 0);
        if (!bSim) {
            body->type = ooo::VioBodyType::Kinematic;
            body->position = animWS[i].Translation;
            body->rotation = animWS[i].Rotation.GetNormalized();
            body->linear_velocity = targetLinVel;
            body->angular_velocity = targetAngVel;
            continue;
        }

        body->type = ooo::VioBodyType::Dynamic;
        if (driveScale > 1e-5) {
            const FVector posErr = animWS[i].Translation - body->position;
            const FVector velErr = targetLinVel - body->linear_velocity;
            const FVector driveForce = (posErr * static_cast<double>(LinearDriveStiffness) +
                                        velErr * static_cast<double>(LinearDriveDamping)) *
                                       (body->mass * driveScale);
            PhysWorld.ApplyForce(body->body_id, driveForce);

            const FQuat rotErrQ = (animWS[i].Rotation * body->rotation.Inverse()).GetNormalized();
            const FVector rotErr = QuatToRotVec(rotErrQ);
            const FVector angVelErr = targetAngVel - body->angular_velocity;
            const double invISum = body->local_inv_inertia.X + body->local_inv_inertia.Y + body->local_inv_inertia.Z;
            const double approxI = (invISum > 1e-12) ? (3.0 / invISum) : (body->mass * 50.0);
            const FVector driveTorque = (rotErr * static_cast<double>(AngularDriveStiffness) +
                                         angVelErr * static_cast<double>(AngularDriveDamping)) *
                                        (approxI * driveScale);
            PhysWorld.ApplyTorque(body->body_id, driveTorque);
        }
    }

    if (bStepWorld) {
        PhysWorld.Step(static_cast<double>(Dt), StaticWorld, 4, 8);
    }

    // 2. Blend dynamic ragdoll transforms back into USkeletalMeshComponent::BoneSpaceTransforms
    TArray<FTransform> pureAnimCS;
    pureAnimCS.SetNum(numBones);
    TArray<FTransform> blendedCS;
    blendedCS.SetNum(numBones);

    for (int32 i = 0; i < numBones; ++i) {
        const int32 p = refSkel.GetParentIndex(i);
        const FTransform localAnim = animLocalPose.IsValidIndex(i) ? animLocalPose[i] : FTransform::Identity;
        pureAnimCS[i] = (p >= 0 && p < i) ? (localAnim * pureAnimCS[p]) : localAnim;

        const bool bSim = BoneSimulated_.IsValidIndex(i) && (BoneSimulated_[i] != 0);
        const double w = bSim ? static_cast<double>(PhysicsBlendWeight_) : 0.0;

        auto it = BoneToBodyId_.find(i);
        const ooo::FVioArticulatedBody* body = (it != BoneToBodyId_.end()) ? PhysWorld.FindBody(it->second) : nullptr;

        if (bSim && w > 1e-6 && body) {
            FTransform physCS = body->GetTransform().GetRelativeTransform(compToWorld);
            physCS.Scale3D = pureAnimCS[i].Scale3D;
            blendedCS[i] = BlendTransformLocal(pureAnimCS[i], physCS, w);
        } else {
            blendedCS[i] = (p >= 0 && p < i) ? (localAnim * blendedCS[p]) : localAnim;
        }

        if (p >= 0 && p < i) {
            TargetMesh->BoneSpaceTransforms[i] = blendedCS[i].GetRelativeTransform(blendedCS[p]);
        } else {
            TargetMesh->BoneSpaceTransforms[i] = blendedCS[i];
        }
    }

    TargetMesh->RefreshBoneTransforms();
    PrevTargetWorldPose_ = animWS;
}

// ============================================================================
// 10. FVioAnimGraphRuntime
// ============================================================================
void FVioAnimGraphRuntime::Evaluate(float DeltaSeconds,
                                    const FReferenceSkeleton& RefSkel,
                                    TArray<FTransform>& OutLocalPose,
                                    TMap<FName, float>* OutMorphWeights) {
    OutLocalPose = RefSkel.GetRefBonePose();
    const int32 numBones = RefSkel.GetNum();
    if (numBones <= 0) return;

    // Stage 1: Base Locomotion (StateMachine or 2D Delaunay BlendSpace)
    if (BaseStateMachine) {
        if (DeltaSeconds > 0.0f) BaseStateMachine->Update(DeltaSeconds);
        BaseStateMachine->Evaluate(RefSkel, OutLocalPose, OutMorphWeights);
    } else if (BaseBlendSpace) {
        BaseNormalizedTime = std::fmod(BaseNormalizedTime + std::max(0.0f, DeltaSeconds), 1.0f);
        BaseBlendSpace->EvaluatePose(BaseBlendInput, BaseNormalizedTime, RefSkel, OutLocalPose);
    }

    // Stage 2: Per-Bone Layered Blend (e.g., upper body combat/weapon pose over legs)
    if (LayeredOverlaySeq && LayeredBranchRootBone != INDEX_NONE && LayeredAlpha > 1e-4f) {
        LayeredOverlayTime += std::max(0.0f, DeltaSeconds);
        TArray<FTransform> overlayPose;
        LayeredOverlaySeq->EvaluatePose(LayeredOverlayTime, RefSkel, overlayPose);
        TArray<FTransform> blended;
        BlendPosesPerBone(RefSkel, OutLocalPose, overlayPose, LayeredBranchRootBone, LayeredBlendDepth, LayeredAlpha, blended);
        OutLocalPose = std::move(blended);
    }

    // Stage 3: 2D AimOffset Additive Pose
    if (AimOffsetBlendSpace && AimOffsetAlpha > 1e-4f) {
        TArray<FTransform> aimPose;
        AimOffsetBlendSpace->EvaluatePose(AimOffsetInput, 0.0f, RefSkel, aimPose);
        TArray<FTransform> withAim;
        ApplyAdditivePose(OutLocalPose, aimPose, RefSkel.GetRefBonePose(), AimOffsetAlpha, bAimOffsetMeshSpace, RefSkel, withAim);
        OutLocalPose = std::move(withAim);
    }

    // Stage 3.5: Optional Orientation Warping (local space)
    if (bEnableOrientationWarp) {
        OrientationWarp.Evaluate(RefSkel, OutLocalPose);
    }

    // Stage 4: Component-Space Stride Warping, Foot-Lock, Two-Bone IK, FABRIK, Full-Body IK & Spring-Bone Secondary Motion
    const bool bNeedCSPass = !TwoBoneIKNodes.IsEmpty() || !FabrikNodes.IsEmpty() ||
                             !SpringBoneNodes.IsEmpty() ||
                             bEnableStrideWarp || bEnableFootLock ||
                             (bEnableFullBodyIK && !FullBodyIKEffectors.empty());
    if (bNeedCSPass) {
        TArray<FTransform> csPose;
        ComputeComponentSpacePose(RefSkel, OutLocalPose, csPose);

        if (bEnableStrideWarp) {
            StrideWarp.Evaluate(RefSkel, csPose);
        }

        if (bEnableFootLock) {
            FootLock.Evaluate(FootLockWorld, FootLockComponentToWorld, RefSkel, csPose,
                              FootLockPelvisBone,
                              FootLockLeftThigh, FootLockLeftCalf, FootLockLeftFoot,
                              FootLockRightThigh, FootLockRightCalf, FootLockRightFoot,
                              DeltaSeconds, FootLockPlantHeightCm, FootLockReleaseSpeedCmS);
        }

        for (const auto& ik : TwoBoneIKNodes) {
            if (ik.Weight <= 1e-4f) continue;
            if (!csPose.IsValidIndex(ik.RootBoneIdx) || !csPose.IsValidIndex(ik.JointBoneIdx) || !csPose.IsValidIndex(ik.EndBoneIdx)) continue;
            FVector rootP = csPose[ik.RootBoneIdx].Translation;
            FVector jointP = csPose[ik.JointBoneIdx].Translation;
            FVector endP = csPose[ik.EndBoneIdx].Translation;
            FVector newJoint = jointP, newEnd = endP;
            ooo::SolveTwoBoneIK(rootP, jointP, endP, ik.TargetComponentSpace, ik.PoleVectorComponentSpace, newJoint, newEnd);
            double w = FMath::Clamp(static_cast<double>(ik.Weight), 0.0, 1.0);
            csPose[ik.JointBoneIdx].Translation = FMath::Lerp(jointP, newJoint, w);
            csPose[ik.EndBoneIdx].Translation = FMath::Lerp(endP, newEnd, w);
        }

        for (const auto& fk : FabrikNodes) {
            if (fk.Weight <= 1e-4f || fk.BoneChain.Num() < 2) continue;
            std::vector<FVector> pts;
            bool valid = true;
            for (int32 bi : fk.BoneChain) {
                if (!csPose.IsValidIndex(bi)) { valid = false; break; }
                pts.push_back(csPose[bi].Translation);
            }
            if (!valid) continue;
            std::vector<FVector> orig = pts;
            ooo::SolveFABRIK(pts, fk.TargetComponentSpace, fk.MaxIterations, 0.01);
            double w = FMath::Clamp(static_cast<double>(fk.Weight), 0.0, 1.0);
            for (int32 k = 0; k < fk.BoneChain.Num(); ++k) {
                csPose[fk.BoneChain[k]].Translation = FMath::Lerp(orig[static_cast<size_t>(k)], pts[static_cast<size_t>(k)], w);
            }
        }

        if (bEnableFullBodyIK && !FullBodyIKEffectors.empty()) {
            LastFullBodyIKResult = FullBodyIK.Solve(RefSkel, csPose, FullBodyIKEffectors,
                                                    FullBodyIKPelvisBone, FullBodyIKMaxIterations,
                                                    FullBodyIKDamping, FullBodyIKToleranceCm);
        }

        // Stage 4.6: Physically Simulated Spring-Bone / Jiggle Secondary Motion Chains
        if (!SpringBoneNodes.IsEmpty()) {
            const double dt = std::clamp(static_cast<double>(DeltaSeconds), 0.0, 0.05);
            const int substeps = 3;
            const double h = (dt > 1e-6) ? (dt / static_cast<double>(substeps)) : 0.0;
            for (auto& sb : SpringBoneNodes) {
                const int32 chainLen = sb.BoneChain.Num();
                if (sb.Weight <= 1e-4f || chainLen < 2) continue;
                bool valid = true;
                for (int32 bi : sb.BoneChain) {
                    if (!csPose.IsValidIndex(bi)) { valid = false; break; }
                }
                if (!valid) continue;

                const size_t n = static_cast<size_t>(chainLen);
                if (!sb.bInitialized || sb.SimPositions.size() != n) {
                    sb.SimPositions.resize(n);
                    sb.SimVelocities.assign(n, FVector::ZeroVector);
                    sb.RestLengths.assign(n, 0.0);
                    for (size_t k = 0; k < n; ++k) {
                        sb.SimPositions[k] = csPose[sb.BoneChain[static_cast<int32>(k)]].Translation;
                        if (k > 0) {
                            sb.RestLengths[k] = std::max(1e-3, (sb.SimPositions[k] - sb.SimPositions[k - 1]).Size());
                        }
                    }
                    sb.bInitialized = true;
                }

                // Store animated target positions before updating
                std::vector<FVector> animPos(n);
                for (size_t k = 0; k < n; ++k) {
                    animPos[k] = csPose[sb.BoneChain[static_cast<int32>(k)]].Translation;
                }
                sb.SimPositions[0] = animPos[0];
                sb.SimVelocities[0] = FVector::ZeroVector;

                if (h > 1e-6) {
                    const double stiffness = std::max(0.0, static_cast<double>(sb.Stiffness));
                    const double damp = std::exp(-std::max(0.0, static_cast<double>(sb.Damping)) * h);
                    const double maxRad = static_cast<double>(std::clamp(sb.MaxConeAngleDeg, 1.0f, 175.0f)) * (3.14159265358979323846 / 180.0);
                    const double cosMax = std::cos(maxRad);
                    const FVector extAccel = sb.Gravity + sb.ExternalWind;

                    for (int sub = 0; sub < substeps; ++sub) {
                        sb.SimPositions[0] = animPos[0];
                        for (size_t k = 1; k < n; ++k) {
                            const FVector prevP = sb.SimPositions[k];
                            // Spring restoring force toward animated bone position + gravity + wind
                            const FVector springAccel = (animPos[k] - prevP) * stiffness;
                            sb.SimVelocities[k] = (sb.SimVelocities[k] + (springAccel + extAccel) * h) * damp;
                            FVector p = prevP + sb.SimVelocities[k] * h;

                            // Angular cone limit relative to animated bone direction
                            const FVector parentSim = sb.SimPositions[k - 1];
                            const FVector animDir = (animPos[k] - animPos[k - 1]).GetSafeNormal(1e-8, FVector::DownVector);
                            FVector seg = p - parentSim;
                            double segLen = seg.Size();
                            FVector dir = (segLen > 1e-6) ? (seg / segLen) : animDir;
                            const double cosAng = FVector::DotProduct(dir, animDir);
                            if (cosAng < cosMax) {
                                FVector perp = dir - animDir * cosAng;
                                const double perpLen = perp.Size();
                                if (perpLen > 1e-6) {
                                    dir = (animDir * cosMax + (perp / perpLen) * std::sin(maxRad)).GetSafeNormal();
                                } else {
                                    dir = animDir;
                                }
                            }
                            // Exact XPBD bone-length inextensibility constraint
                            p = parentSim + dir * sb.RestLengths[k];

                            // Optional sphere collider push-out (head/torso/limb avoidance)
                            if (sb.bEnableSphereCollider && sb.SphereRadiusCm > 0.0f) {
                                const FVector toP = p - sb.SphereCenterComponentSpace;
                                const double dist = toP.Size();
                                const double r = static_cast<double>(sb.SphereRadiusCm);
                                if (dist < r) {
                                    const FVector pushDir = (dist > 1e-5) ? (toP / dist) : FVector::UpVector;
                                    p = sb.SphereCenterComponentSpace + pushDir * r;
                                    // Re-project bone length after sphere collision
                                    const FVector d2 = (p - parentSim).GetSafeNormal(1e-8, animDir);
                                    p = parentSim + d2 * sb.RestLengths[k];
                                }
                            }

                            // Velocity update consistent with constrained position (FTL / XPBD velocity derivation)
                            sb.SimVelocities[k] = (p - prevP) * (1.0 / h);
                            sb.SimPositions[k] = p;
                        }
                    }
                }

                // Write blended secondary-motion positions and consistent bone swing rotations back to csPose
                const double w = FMath::Clamp(static_cast<double>(sb.Weight), 0.0, 1.0);
                for (size_t k = 1; k < n; ++k) {
                    const int32 bi = sb.BoneChain[static_cast<int32>(k)];
                    const int32 pi = sb.BoneChain[static_cast<int32>(k - 1)];
                    const FVector blendedPos = FMath::Lerp(animPos[k], sb.SimPositions[k], w);
                    csPose[bi].Translation = blendedPos;
                    const FVector animDir = (animPos[k] - animPos[k - 1]).GetSafeNormal(1e-8, FVector::ForwardVector);
                    const FVector simDir = (blendedPos - csPose[pi].Translation).GetSafeNormal(1e-8, animDir);
                    const double dotDir = FMath::Clamp(FVector::DotProduct(animDir, simDir), -1.0, 1.0);
                    if (dotDir < 0.99999) {
                        const FVector axis = FVector::CrossProduct(animDir, simDir);
                        const double axisLen = axis.Size();
                        if (axisLen > 1e-6) {
                            const FQuat swing(axis / axisLen, std::acos(dotDir));
                            csPose[pi].Rotation = (swing * csPose[pi].Rotation).GetNormalized();
                        }
                    }
                }
            }
        }

        // Convert modified component-space transforms back to bone-local transforms
        for (int32 i = 0; i < numBones; ++i) {
            int32 p = RefSkel.GetParentIndex(i);
            if (p >= 0 && p < i && csPose.IsValidIndex(p)) {
                OutLocalPose[i] = csPose[i].GetRelativeTransform(csPose[p]);
            } else {
                OutLocalPose[i] = csPose[i];
            }
        }
    }
}

// ============================================================================
// 11. 2D Delaunay BlendSpace2D, AimOffset & Terrain Foot-Ground IK
// ============================================================================
namespace {

bool PointInCircumcircle2D(const FVector2D& p, const FVector2D& a, const FVector2D& b, const FVector2D& c) {
    const double ax = a.X - p.X, ay = a.Y - p.Y;
    const double bx = b.X - p.X, by = b.Y - p.Y;
    const double cx = c.X - p.X, cy = c.Y - p.Y;
    const double det = (ax * ax + ay * ay) * (bx * cy - cx * by)
                     - (bx * bx + by * by) * (ax * cy - cx * ay)
                     + (cx * cx + cy * cy) * (ax * by - bx * ay);
    const double orient = (b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X);
    return (orient > 0.0) ? (det > 1e-10) : (det < -1e-10);
}

bool ComputeBarycentric2D(const FVector2D& p, const FVector2D& a, const FVector2D& b, const FVector2D& c,
                          double& w0, double& w1, double& w2) {
    const double v0x = b.X - a.X, v0y = b.Y - a.Y;
    const double v1x = c.X - a.X, v1y = c.Y - a.Y;
    const double v2x = p.X - a.X, v2y = p.Y - a.Y;
    const double den = v0x * v1y - v1x * v0y;
    if (std::fabs(den) < 1e-10) return false;
    w1 = (v2x * v1y - v1x * v2y) / den;
    w2 = (v0x * v2y - v2x * v0y) / den;
    w0 = 1.0 - w1 - w2;
    return true;
}

} // namespace

ooo::Uuid7 FVioBlendSpace2D::AddSample(const FVector2D& Coord, UAnimSequence* Seq) {
    FVioBlendSample2D s;
    s.SampleId = ooo::Uuid7::New();
    s.Coord = Coord;
    s.Sequence = Seq;
    const ooo::Uuid7 id = s.SampleId;
    Samples.push_back(s);
    return id;
}

void FVioBlendSpace2D::BuildTriangulation() {
    Triangles.clear();
    const int32 n = static_cast<int32>(Samples.size());
    if (n < 3) return;

    // Bowyer-Watson 2D Delaunay triangulation with super-triangle
    double min_x = Samples[0].Coord.X, max_x = min_x;
    double min_y = Samples[0].Coord.Y, max_y = min_y;
    for (const auto& s : Samples) {
        min_x = std::min(min_x, s.Coord.X);
        max_x = std::max(max_x, s.Coord.X);
        min_y = std::min(min_y, s.Coord.Y);
        max_y = std::max(max_y, s.Coord.Y);
    }
    const double dx = std::max(1.0, max_x - min_x);
    const double dy = std::max(1.0, max_y - min_y);
    const double dmax = std::max(dx, dy) * 10.0;
    const double mid_x = (min_x + max_x) * 0.5;
    const double mid_y = (min_y + max_y) * 0.5;

    std::vector<FVector2D> pts;
    pts.reserve(static_cast<size_t>(n + 3));
    for (const auto& s : Samples) pts.push_back(s.Coord);
    pts.emplace_back(mid_x - 2.0 * dmax, mid_y - dmax);
    pts.emplace_back(mid_x, mid_y + 2.0 * dmax);
    pts.emplace_back(mid_x + 2.0 * dmax, mid_y - dmax);

    std::vector<FVioBlendTri2D> tris;
    tris.push_back({n, n + 1, n + 2});

    for (int32 pi = 0; pi < n; ++pi) {
        std::vector<FVioBlendTri2D> bad;
        std::vector<FVioBlendTri2D> keep;
        for (const auto& t : tris) {
            if (PointInCircumcircle2D(pts[static_cast<size_t>(pi)],
                                      pts[static_cast<size_t>(t.I0)],
                                      pts[static_cast<size_t>(t.I1)],
                                      pts[static_cast<size_t>(t.I2)])) {
                bad.push_back(t);
            } else {
                keep.push_back(t);
            }
        }
        auto edgeKey = [](int32 u, int32 v) -> std::pair<int32, int32> {
            return (u < v) ? std::make_pair(u, v) : std::make_pair(v, u);
        };
        std::vector<std::pair<int32, int32>> edges;
        for (const auto& t : bad) {
            edges.push_back({t.I0, t.I1});
            edges.push_back({t.I1, t.I2});
            edges.push_back({t.I2, t.I0});
        }
        std::vector<std::pair<int32, int32>> boundary;
        for (size_t i = 0; i < edges.size(); ++i) {
            bool shared = false;
            auto k1 = edgeKey(edges[i].first, edges[i].second);
            for (size_t j = 0; j < edges.size(); ++j) {
                if (i == j) continue;
                if (edgeKey(edges[j].first, edges[j].second) == k1) { shared = true; break; }
            }
            if (!shared) boundary.push_back(edges[i]);
        }
        tris = std::move(keep);
        for (const auto& e : boundary) {
            tris.push_back({e.first, e.second, pi});
        }
    }

    for (const auto& t : tris) {
        if (t.I0 < n && t.I1 < n && t.I2 < n) {
            Triangles.push_back(t);
        }
    }
}

bool FVioBlendSpace2D::EvaluateTriangulated(const FVector2D& Param,
                                            float NormalizedTime,
                                            const FReferenceSkeleton& RefSkel,
                                            TArray<FTransform>& OutLocalPose,
                                            TMap<FName, float>* OutMorphWeights) const {
    if (Samples.empty()) return false;
    const float nt = std::clamp(NormalizedTime, 0.0f, 1.0f);
    if (Samples.size() == 1u || Triangles.empty()) {
        // Nearest-sample fallback
        size_t best = 0;
        double best_d2 = 1e30;
        for (size_t i = 0; i < Samples.size(); ++i) {
            const double dx = Samples[i].Coord.X - Param.X;
            const double dy = Samples[i].Coord.Y - Param.Y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; best = i; }
        }
        if (!Samples[best].Sequence) return false;
        Samples[best].Sequence->EvaluatePose(nt * Samples[best].Sequence->GetPlayLength(), RefSkel, OutLocalPose, OutMorphWeights);
        return true;
    }

    int32 chosen = -1;
    double bw0 = 0.0, bw1 = 0.0, bw2 = 0.0;
    double best_clamp_err = 1e30;

    for (size_t ti = 0; ti < Triangles.size(); ++ti) {
        const auto& tri = Triangles[ti];
        double w0 = 0.0, w1 = 0.0, w2 = 0.0;
        if (!ComputeBarycentric2D(Param,
                                  Samples[static_cast<size_t>(tri.I0)].Coord,
                                  Samples[static_cast<size_t>(tri.I1)].Coord,
                                  Samples[static_cast<size_t>(tri.I2)].Coord,
                                  w0, w1, w2)) {
            continue;
        }
        if (w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5) {
            chosen = static_cast<int32>(ti);
            bw0 = std::max(0.0, w0);
            bw1 = std::max(0.0, w1);
            bw2 = std::max(0.0, w2);
            const double s = bw0 + bw1 + bw2;
            if (s > 1e-9) { bw0 /= s; bw1 /= s; bw2 /= s; }
            break;
        }
        // Track closest triangle for clamping outside convex hull
        double cw0 = std::clamp(w0, 0.0, 1.0);
        double cw1 = std::clamp(w1, 0.0, 1.0);
        double cw2 = std::clamp(w2, 0.0, 1.0);
        const double cs = cw0 + cw1 + cw2;
        if (cs > 1e-9) { cw0 /= cs; cw1 /= cs; cw2 /= cs; }
        const FVector2D cp = Samples[static_cast<size_t>(tri.I0)].Coord * cw0
                           + Samples[static_cast<size_t>(tri.I1)].Coord * cw1
                           + Samples[static_cast<size_t>(tri.I2)].Coord * cw2;
        const double err = (cp.X - Param.X) * (cp.X - Param.X) + (cp.Y - Param.Y) * (cp.Y - Param.Y);
        if (err < best_clamp_err) {
            best_clamp_err = err;
            chosen = static_cast<int32>(ti);
            bw0 = cw0; bw1 = cw1; bw2 = cw2;
        }
    }

    if (chosen < 0) return false;
    const auto& tri = Triangles[static_cast<size_t>(chosen)];
    const UAnimSequence* s0 = Samples[static_cast<size_t>(tri.I0)].Sequence;
    const UAnimSequence* s1 = Samples[static_cast<size_t>(tri.I1)].Sequence;
    const UAnimSequence* s2 = Samples[static_cast<size_t>(tri.I2)].Sequence;
    if (!s0 || !s1 || !s2) return false;

    TArray<FTransform> p0, p1, p2;
    s0->EvaluatePose(nt * s0->GetPlayLength(), RefSkel, p0, OutMorphWeights);
    s1->EvaluatePose(nt * s1->GetPlayLength(), RefSkel, p1, nullptr);
    s2->EvaluatePose(nt * s2->GetPlayLength(), RefSkel, p2, nullptr);

    auto blendXf = [](const FTransform& x, const FTransform& y, double t) -> FTransform {
        return FTransform(FQuat::Slerp(x.Rotation, y.Rotation, t).GetNormalized(),
                          FMath::Lerp(x.Translation, y.Translation, t),
                          FMath::Lerp(x.Scale3D, y.Scale3D, t));
    };
    const int32 nb = RefSkel.GetNum();
    OutLocalPose.SetNum(nb);
    for (int32 i = 0; i < nb; ++i) {
        const FTransform& a = p0.IsValidIndex(i) ? p0[i] : FTransform::Identity;
        const FTransform& b = p1.IsValidIndex(i) ? p1[i] : a;
        const FTransform& c = p2.IsValidIndex(i) ? p2[i] : a;
        const double w01 = bw0 + bw1;
        FTransform ab = (w01 > 1e-6) ? blendXf(a, b, bw1 / w01) : a;
        OutLocalPose[i] = blendXf(ab, c, bw2);
    }
    return true;
}

ooo::Uuid7 FVioAimOffset::AddSample(float YawDeg, float PitchDeg, UAnimSequence* PoseSeq) {
    return Grid.AddSample(FVector2D(static_cast<double>(YawDeg), static_cast<double>(PitchDeg)), PoseSeq);
}

void FVioAimOffset::EvaluateAdditive(float YawDeg,
                                     float PitchDeg,
                                     const FReferenceSkeleton& RefSkel,
                                     TArray<FTransform>& InOutLocalPose,
                                     float Alpha) const {
    if (Alpha <= 1e-4f || Grid.Samples.empty()) return;
    TArray<FTransform> aim_pose;
    if (!Grid.EvaluateTriangulated(FVector2D(YawDeg, PitchDeg), 0.0f, RefSkel, aim_pose)) return;
    TArray<FTransform> ref_pose;
    if (BaseReferencePose) {
        BaseReferencePose->EvaluatePose(0.0f, RefSkel, ref_pose);
    } else {
        ref_pose = RefSkel.GetRefBonePose();
    }
    TArray<FTransform> out_pose;
    ApplyAdditivePose(InOutLocalPose, aim_pose, ref_pose, Alpha, true, RefSkel, out_pose);
    InOutLocalPose = std::move(out_pose);
}

bool EvaluateFootGroundIK(UWorld* World,
                          const FTransform& ComponentToWorld,
                          const FReferenceSkeleton& RefSkel,
                          TArray<FTransform>& InOutComponentSpace,
                          int32 PelvisBone,
                          int32 LeftThigh, int32 LeftCalf, int32 LeftFoot,
                          int32 RightThigh, int32 RightCalf, int32 RightFoot,
                          double TraceUpCm,
                          double TraceDownCm) {
    (void)RefSkel;
    if (!World) return false;
    if (!InOutComponentSpace.IsValidIndex(LeftFoot) || !InOutComponentSpace.IsValidIndex(RightFoot)) return false;

    auto traceFoot = [&](int32 foot_idx, double& out_delta_z, FVector& out_target_cs) -> bool {
        const FVector foot_cs = InOutComponentSpace[foot_idx].Translation;
        const FVector foot_ws = ComponentToWorld.TransformPosition(foot_cs);
        FHitResult hit;
        FCollisionQueryParams qp;
        if (World->LineTraceSingleByChannel(hit,
                foot_ws + FVector(0.0, 0.0, TraceUpCm),
                foot_ws - FVector(0.0, 0.0, TraceDownCm),
                ECC_Visibility, qp)) {
            const FVector hit_cs = ComponentToWorld.InverseTransformPosition(hit.ImpactPoint);
            out_delta_z = hit_cs.Z - foot_cs.Z;
            out_target_cs = FVector(foot_cs.X, foot_cs.Y, hit_cs.Z);
            return true;
        }
        return false;
    };

    double dz_l = 0.0, dz_r = 0.0;
    FVector target_l = InOutComponentSpace[LeftFoot].Translation;
    FVector target_r = InOutComponentSpace[RightFoot].Translation;
    const bool hit_l = traceFoot(LeftFoot, dz_l, target_l);
    const bool hit_r = traceFoot(RightFoot, dz_r, target_r);
    if (!hit_l && !hit_r) return false;

    // Lower pelvis to match the lowest grounded foot so legs never hyper-extend
    double pelvis_shift = 0.0;
    if (hit_l && hit_r) pelvis_shift = std::min(0.0, std::min(dz_l, dz_r));
    else if (hit_l) pelvis_shift = std::min(0.0, dz_l);
    else if (hit_r) pelvis_shift = std::min(0.0, dz_r);

    if (InOutComponentSpace.IsValidIndex(PelvisBone) && std::fabs(pelvis_shift) > 1e-3) {
        InOutComponentSpace[PelvisBone].Translation.Z += pelvis_shift;
    }

    auto solveLeg = [&](int32 thigh, int32 calf, int32 foot, const FVector& target_cs) {
        if (!InOutComponentSpace.IsValidIndex(thigh) ||
            !InOutComponentSpace.IsValidIndex(calf) ||
            !InOutComponentSpace.IsValidIndex(foot)) return;
        const FVector p_thigh = InOutComponentSpace[thigh].Translation + FVector(0.0, 0.0, pelvis_shift);
        const FVector p_calf  = InOutComponentSpace[calf].Translation + FVector(0.0, 0.0, pelvis_shift);
        const FVector p_foot  = InOutComponentSpace[foot].Translation + FVector(0.0, 0.0, pelvis_shift);
        const FVector pole = p_calf + FVector(40.0, 0.0, 0.0);
        FVector new_calf = p_calf, new_foot = p_foot;
        ooo::SolveTwoBoneIK(p_thigh, p_calf, p_foot, target_cs, pole, new_calf, new_foot);
        InOutComponentSpace[thigh].Translation = p_thigh;
        InOutComponentSpace[calf].Translation = new_calf;
        InOutComponentSpace[foot].Translation = new_foot;
    };

    if (hit_l) solveLeg(LeftThigh, LeftCalf, LeftFoot, target_l);
    if (hit_r) solveLeg(RightThigh, RightCalf, RightFoot, target_r);
    return true;
}

// ============================================================================
// 12. Motion-Warping Locomotion: Orientation Warping, Stride Warping & Foot-Lock
// ============================================================================

namespace {

bool IsSameOrDescendantBone(const FReferenceSkeleton& ref_skel, int32 bone_idx, int32 ancestor_idx) {
    if (bone_idx == ancestor_idx) return true;
    int32 cur = ref_skel.GetParentIndex(bone_idx);
    int32 guard = 0;
    const int32 max_depth = ref_skel.GetNum() + 1;
    while (cur != INDEX_NONE && guard++ < max_depth) {
        if (cur == ancestor_idx) return true;
        cur = ref_skel.GetParentIndex(cur);
    }
    return false;
}

int32 ComputeBoneDepth(const FReferenceSkeleton& ref_skel, int32 bone_idx) {
    int32 depth = 0;
    int32 cur = ref_skel.GetParentIndex(bone_idx);
    int32 guard = 0;
    const int32 max_depth = ref_skel.GetNum() + 1;
    while (cur != INDEX_NONE && guard++ < max_depth) {
        ++depth;
        cur = ref_skel.GetParentIndex(cur);
    }
    return depth;
}

FVector ComputeSafeKneePole(const FVector& p_thigh,
                            const FVector& p_calf,
                            const FVector& p_foot,
                            const FVector& target_foot,
                            const FVector& fallback_fwd) {
    const FVector to_target = (target_foot - p_thigh).GetSafeNormal(1e-6, FVector::DownVector);
    const FVector mid = (p_thigh + p_foot) * 0.5;
    FVector perp = FVector::VectorPlaneProject(p_calf - mid, to_target);
    if (perp.SizeSquared() <= 1e-4) {
        perp = FVector::VectorPlaneProject(fallback_fwd, to_target);
    }
    if (perp.SizeSquared() <= 1e-4) {
        perp = FVector::VectorPlaneProject(FVector::ForwardVector, to_target);
    }
    if (perp.SizeSquared() <= 1e-4) {
        perp = FVector::VectorPlaneProject(FVector::RightVector, to_target);
    }
    return p_thigh + perp.GetSafeNormal(1e-6, FVector::ForwardVector) * 50.0;
}

void ApplyLegTwoBoneIKWithRotations(const FReferenceSkeleton& ref_skel,
                                    TArray<FTransform>& cs_pose,
                                    int32 thigh,
                                    int32 calf,
                                    int32 foot,
                                    const FVector& target_foot_cs,
                                    const FVector& fallback_fwd) {
    if (!cs_pose.IsValidIndex(thigh) || !cs_pose.IsValidIndex(calf) || !cs_pose.IsValidIndex(foot)) {
        return;
    }

    const FVector p_thigh = cs_pose[thigh].Translation;
    const FVector p_calf = cs_pose[calf].Translation;
    const FVector p_foot = cs_pose[foot].Translation;

    const FVector old_upper = (p_calf - p_thigh).GetSafeNormal();
    const FVector old_lower = (p_foot - p_calf).GetSafeNormal();
    if (old_upper.IsZero() || old_lower.IsZero()) return;

    const FVector pole_pos = ComputeSafeKneePole(p_thigh, p_calf, p_foot, target_foot_cs, fallback_fwd);
    FVector new_calf = p_calf;
    FVector new_foot = p_foot;
    ooo::SolveTwoBoneIK(p_thigh, p_calf, p_foot, target_foot_cs, pole_pos, new_calf, new_foot);

    const FVector new_upper = (new_calf - p_thigh).GetSafeNormal();
    const FVector new_lower = (new_foot - new_calf).GetSafeNormal();
    if (!new_upper.IsZero()) {
        const FQuat q_upper = FQuat::FindBetweenNormals(old_upper, new_upper);
        cs_pose[thigh].Rotation = (q_upper * cs_pose[thigh].Rotation).GetNormalized();
    }
    if (!new_lower.IsZero()) {
        const FQuat q_lower = FQuat::FindBetweenNormals(old_lower, new_lower);
        cs_pose[calf].Rotation = (q_lower * cs_pose[calf].Rotation).GetNormalized();
    }

    const FVector foot_delta = new_foot - p_foot;
    cs_pose[calf].Translation = new_calf;
    cs_pose[foot].Translation = new_foot;

    // Keep child bones of the foot (toes/ball) attached
    const int32 num_bones = cs_pose.Num();
    for (int32 i = 0; i < num_bones; ++i) {
        if (i == foot) continue;
        if (IsSameOrDescendantBone(ref_skel, i, foot)) {
            cs_pose[i].Translation += foot_delta;
        }
    }
}

void ShiftPelvisSubtreeZ(const FReferenceSkeleton& ref_skel,
                         TArray<FTransform>& cs_pose,
                         int32 pelvis_bone,
                         int32 l_thigh,
                         int32 r_thigh,
                         double dz) {
    if (std::fabs(dz) <= 1e-6) return;
    const int32 num_bones = cs_pose.Num();
    std::vector<uint8> shifted(static_cast<size_t>(num_bones), 0u);

    if (cs_pose.IsValidIndex(pelvis_bone)) {
        for (int32 i = 0; i < num_bones; ++i) {
            if (IsSameOrDescendantBone(ref_skel, i, pelvis_bone)) {
                cs_pose[i].Translation.Z += dz;
                shifted[static_cast<size_t>(i)] = 1u;
            }
        }
    }
    auto ensureSubtreeShifted = [&](int32 root_b) {
        if (!cs_pose.IsValidIndex(root_b)) return;
        for (int32 i = 0; i < num_bones; ++i) {
            if (!shifted[static_cast<size_t>(i)] && IsSameOrDescendantBone(ref_skel, i, root_b)) {
                cs_pose[i].Translation.Z += dz;
                shifted[static_cast<size_t>(i)] = 1u;
            }
        }
    };
    ensureSubtreeShifted(l_thigh);
    ensureSubtreeShifted(r_thigh);
}

double ComputeAnalyticalPelvisDropForLeg(const FVector& p_thigh,
                                         const FVector& p_calf,
                                         const FVector& p_foot,
                                         const FVector& target_foot_cs) {
    const double l1 = (p_calf - p_thigh).Size();
    const double l2 = (p_foot - p_calf).Size();
    const double max_reach = (l1 + l2) * 0.998;
    if (max_reach <= 1e-4) return 0.0;

    const FVector delta = target_foot_cs - p_thigh;
    if (delta.Size() <= max_reach) return 0.0;

    const double horiz_sq = delta.X * delta.X + delta.Y * delta.Y;
    const double vz = p_thigh.Z - target_foot_cs.Z; // positive when thigh is above foot
    if (horiz_sq < max_reach * max_reach) {
        const double max_vz = std::sqrt(max_reach * max_reach - horiz_sq);
        if (vz > max_vz) {
            return max_vz - vz; // negative drop
        }
        return 0.0;
    }

    // Horizontal stretch exceeds total limb length: drop pelvis gracefully to reduce stretch
    if (vz > 0.0) {
        return -std::min(vz, (l1 + l2) * 0.35);
    }
    return 0.0;
}

} // namespace

namespace ooo {

void FVioOrientationWarpingNode::Evaluate(const FReferenceSkeleton& ref_skel,
                                          TArray<FTransform>& in_out_local_pose) {
    const float clamped_alpha = FMath::Clamp(alpha, 0.0f, 1.0f);
    const float clamped_max = std::max(0.0f, max_warp_deg);
    const float warp_deg = FMath::Clamp(locomotion_angle_deg, -clamped_max, clamped_max) * clamped_alpha;
    last_applied_warp_deg = warp_deg;

    if (std::fabs(warp_deg) <= 1e-5f) return;
    if (!in_out_local_pose.IsValidIndex(pelvis_bone)) return;

    const double warp_rad = static_cast<double>(warp_deg) * (PI / 180.0);
    const FQuat q_pelvis_cs(FVector::UpVector, warp_rad);

    TArray<FTransform> cs_pose;
    ComputeComponentSpacePose(ref_skel, in_out_local_pose, cs_pose);
    if (!cs_pose.IsValidIndex(pelvis_bone)) return;

    // Rotate pelvis around component-space Z by +warp_rad so legs align with locomotion velocity
    const int32 pelvis_parent = ref_skel.GetParentIndex(pelvis_bone);
    const FQuat pelvis_parent_rot = (pelvis_parent >= 0 && cs_pose.IsValidIndex(pelvis_parent))
        ? cs_pose[pelvis_parent].Rotation
        : FQuat::Identity;
    const FQuat desired_pelvis_cs = (q_pelvis_cs * cs_pose[pelvis_bone].Rotation).GetNormalized();
    in_out_local_pose[pelvis_bone].Rotation = (pelvis_parent_rot.Inverse() * desired_pelvis_cs).GetNormalized();

    // Collect unique valid spine bones ordered parent-before-child
    std::vector<int32> valid_spines;
    valid_spines.reserve(spine_bones.size());
    for (int32 sb : spine_bones) {
        if (sb == pelvis_bone || !in_out_local_pose.IsValidIndex(sb)) continue;
        if (std::find(valid_spines.begin(), valid_spines.end(), sb) == valid_spines.end()) {
            valid_spines.push_back(sb);
        }
    }
    if (valid_spines.empty()) return;

    std::sort(valid_spines.begin(), valid_spines.end(), [&](int32 a, int32 b) {
        const int32 da = ComputeBoneDepth(ref_skel, a);
        const int32 db = ComputeBoneDepth(ref_skel, b);
        return (da != db) ? (da < db) : (a < b);
    });

    // Distribute exact counter-rotation (-warp_rad / N) evenly across spine chain in component space
    const double counter_rad = -warp_rad / static_cast<double>(valid_spines.size());
    const FQuat q_counter_cs(FVector::UpVector, counter_rad);

    for (int32 sb : valid_spines) {
        ComputeComponentSpacePose(ref_skel, in_out_local_pose, cs_pose);
        if (!cs_pose.IsValidIndex(sb)) continue;
        const int32 parent = ref_skel.GetParentIndex(sb);
        const FQuat parent_rot = (parent >= 0 && cs_pose.IsValidIndex(parent))
            ? cs_pose[parent].Rotation
            : FQuat::Identity;
        const FQuat desired_cs = (q_counter_cs * cs_pose[sb].Rotation).GetNormalized();
        in_out_local_pose[sb].Rotation = (parent_rot.Inverse() * desired_cs).GetNormalized();
    }
}

void FVioStrideWarpingNode::Evaluate(const FReferenceSkeleton& ref_skel,
                                     TArray<FTransform>& in_out_cs_pose) {
    const float clamped_alpha = FMath::Clamp(alpha, 0.0f, 1.0f);
    const float safe_anim = std::max(anim_speed_cm_s, 1.0f);
    const float lo = std::min(min_scale, max_scale);
    const float hi = std::max(min_scale, max_scale);
    const float target_scale = FMath::Clamp(actual_speed_cm_s / safe_anim, lo, hi);
    const float scale = 1.0f + (target_scale - 1.0f) * clamped_alpha;
    last_stride_scale = scale;

    if (clamped_alpha <= 1e-5f || std::fabs(scale - 1.0f) <= 1e-5f) return;
    if (!in_out_cs_pose.IsValidIndex(pelvis_bone)) return;

    const FVector dir = stride_dir_cs.GetSafeNormal(1e-6, FVector::ForwardVector);
    const FVector pelvis_pos = in_out_cs_pose[pelvis_bone].Translation;
    const double delta_scale = static_cast<double>(scale) - 1.0;

    const bool has_left = in_out_cs_pose.IsValidIndex(left_thigh) &&
                          in_out_cs_pose.IsValidIndex(left_calf) &&
                          in_out_cs_pose.IsValidIndex(left_foot);
    const bool has_right = in_out_cs_pose.IsValidIndex(right_thigh) &&
                           in_out_cs_pose.IsValidIndex(right_calf) &&
                           in_out_cs_pose.IsValidIndex(right_foot);
    if (!has_left && !has_right) return;

    FVector target_left = has_left ? in_out_cs_pose[left_foot].Translation : FVector::ZeroVector;
    FVector target_right = has_right ? in_out_cs_pose[right_foot].Translation : FVector::ZeroVector;
    double pelvis_dz = 0.0;

    if (has_left) {
        const FVector p_foot = in_out_cs_pose[left_foot].Translation;
        const double proj = FVector::DotProduct(p_foot - pelvis_pos, dir);
        target_left = p_foot + dir * (proj * delta_scale);
        const double req_dz = ComputeAnalyticalPelvisDropForLeg(
            in_out_cs_pose[left_thigh].Translation,
            in_out_cs_pose[left_calf].Translation,
            p_foot,
            target_left);
        pelvis_dz = std::min(pelvis_dz, req_dz);
    }

    if (has_right) {
        const FVector p_foot = in_out_cs_pose[right_foot].Translation;
        const double proj = FVector::DotProduct(p_foot - pelvis_pos, dir);
        target_right = p_foot + dir * (proj * delta_scale);
        const double req_dz = ComputeAnalyticalPelvisDropForLeg(
            in_out_cs_pose[right_thigh].Translation,
            in_out_cs_pose[right_calf].Translation,
            p_foot,
            target_right);
        pelvis_dz = std::min(pelvis_dz, req_dz);
    }

    ShiftPelvisSubtreeZ(ref_skel, in_out_cs_pose, pelvis_bone, left_thigh, right_thigh, pelvis_dz);

    if (has_left) {
        ApplyLegTwoBoneIKWithRotations(ref_skel, in_out_cs_pose, left_thigh, left_calf, left_foot, target_left, dir);
    }
    if (has_right) {
        ApplyLegTwoBoneIKWithRotations(ref_skel, in_out_cs_pose, right_thigh, right_calf, right_foot, target_right, dir);
    }
}

void FVioPredictiveFootLockSolver::Reset() {
    left_locked = false;
    right_locked = false;
    left_lock_world = FVector::ZeroVector;
    right_lock_world = FVector::ZeroVector;
    left_normal_world = FVector::UpVector;
    right_normal_world = FVector::UpVector;
    left_lock_alpha = 0.0f;
    right_lock_alpha = 0.0f;
    max_slide_error_cm = 0.0;
    has_prev_frame = false;
    prev_left_foot_world = FVector::ZeroVector;
    prev_right_foot_world = FVector::ZeroVector;
}

bool FVioPredictiveFootLockSolver::Evaluate(UWorld* world,
                                            const FTransform& comp_to_world,
                                            const FReferenceSkeleton& ref_skel,
                                            TArray<FTransform>& in_out_cs_pose,
                                            int32 pelvis_bone,
                                            int32 l_thigh, int32 l_calf, int32 l_foot,
                                            int32 r_thigh, int32 r_calf, int32 r_foot,
                                            float dt,
                                            double plant_height_thresh_cm,
                                            double release_speed_cm_s) {
    const bool has_left = in_out_cs_pose.IsValidIndex(l_thigh) &&
                          in_out_cs_pose.IsValidIndex(l_calf) &&
                          in_out_cs_pose.IsValidIndex(l_foot);
    const bool has_right = in_out_cs_pose.IsValidIndex(r_thigh) &&
                           in_out_cs_pose.IsValidIndex(r_calf) &&
                           in_out_cs_pose.IsValidIndex(r_foot);
    if (!has_left && !has_right) return false;

    const std::unordered_set<const void*> kEmptyIgnore;
    constexpr uint32_t kGroundMask = (1u << ECC_WorldStatic) | (1u << ECC_Visibility);

    auto traceGround = [&](const FVector& foot_ws, FVector& out_point, FVector& out_normal) -> bool {
        if (!world) {
            out_point = FVector(foot_ws.X, foot_ws.Y, 0.0);
            out_normal = FVector::UpVector;
            return true;
        }
        BVHRayHit hit;
        const FVector start = foot_ws + FVector(0.0, 0.0, 80.0);
        const FVector end = foot_ws - FVector(0.0, 0.0, 120.0);
        if (world->Collision.LineTraceSingle(start, end, kGroundMask, kEmptyIgnore, kEmptyIgnore, hit)) {
            out_point = hit.impact_point;
            out_normal = hit.impact_normal.GetSafeNormal(1e-6, FVector::UpVector);
            if (out_normal.Z < 0.0) out_normal = -out_normal;
            return true;
        }
        return false;
    };

    struct FootEval {
        bool valid = false;
        bool active = false;
        bool hit_ground = false;
        FVector anim_ws = FVector::ZeroVector;
        FVector target_cs = FVector::ZeroVector;
        FVector normal_ws = FVector::UpVector;
        float align_alpha = 0.0f;
        double req_pelvis_dz = 0.0;
    };

    auto updateFoot = [&](bool valid, int32 thigh, int32 calf, int32 foot,
                          bool& locked, FVector& lock_ws, FVector& normal_ws,
                          float& lock_alpha, FVector& prev_anim_ws) -> FootEval {
        FootEval ev;
        if (!valid) return ev;
        ev.valid = true;

        const FVector anim_cs = in_out_cs_pose[foot].Translation;
        ev.anim_ws = comp_to_world.TransformPosition(anim_cs);

        double foot_speed = 0.0;
        if (has_prev_frame && dt > 1e-5f) {
            foot_speed = (ev.anim_ws - prev_anim_ws).Size() / static_cast<double>(dt);
        }

        FVector ground_pt = FVector::ZeroVector;
        FVector ground_n = FVector::UpVector;
        ev.hit_ground = traceGround(ev.anim_ws, ground_pt, ground_n);

        const double height_above = ev.hit_ground ? (ev.anim_ws.Z - ground_pt.Z) : 1e9;
        const double l1 = (in_out_cs_pose[calf].Translation - in_out_cs_pose[thigh].Translation).Size();
        const double l2 = (in_out_cs_pose[foot].Translation - in_out_cs_pose[calf].Translation).Size();
        const double limb_len = l1 + l2;

        if (!locked) {
            if (ev.hit_ground && height_above <= plant_height_thresh_cm && foot_speed < release_speed_cm_s) {
                locked = true;
                lock_ws = FVector(ev.anim_ws.X, ev.anim_ws.Y, ground_pt.Z);
                normal_ws = ground_n;
                lock_alpha = 1.0f;
            } else {
                const float decay = (dt > 0.0f) ? (10.0f * dt) : 0.25f;
                lock_alpha = std::max(0.0f, lock_alpha - decay);
            }
        } else {
            const FVector lock_cs_check = comp_to_world.InverseTransformPosition(lock_ws);
            const double stretch = (lock_cs_check - in_out_cs_pose[thigh].Translation).Size();
            const bool over_stretched = (limb_len > 1e-3) && (stretch > limb_len * 1.35);
            const bool lifted = !ev.hit_ground || (height_above > plant_height_thresh_cm * 1.25);
            const bool moving_fast = (foot_speed >= release_speed_cm_s);
            if (lifted || moving_fast || over_stretched) {
                locked = false;
                const float decay = (dt > 0.0f) ? (10.0f * dt) : 0.25f;
                lock_alpha = std::max(0.0f, lock_alpha - decay);
            } else {
                lock_alpha = 1.0f;
            }
        }

        if (lock_alpha > 1e-4f) {
            const FVector target_ws = FMath::Lerp(ev.anim_ws, lock_ws, static_cast<double>(lock_alpha));
            ev.target_cs = comp_to_world.InverseTransformPosition(target_ws);
            ev.normal_ws = normal_ws;
            ev.align_alpha = lock_alpha;
            ev.active = true;
        } else if (ev.hit_ground && ev.anim_ws.Z < ground_pt.Z) {
            const FVector clamped_ws(ev.anim_ws.X, ev.anim_ws.Y, ground_pt.Z);
            ev.target_cs = comp_to_world.InverseTransformPosition(clamped_ws);
            ev.normal_ws = ground_n;
            ev.align_alpha = 1.0f;
            ev.active = true;
        } else {
            ev.target_cs = anim_cs;
            ev.normal_ws = FVector::UpVector;
            ev.align_alpha = 0.0f;
            ev.active = false;
        }

        if (ev.active) {
            const double dz_foot = std::min(0.0, ev.target_cs.Z - anim_cs.Z);
            const double dz_reach = ComputeAnalyticalPelvisDropForLeg(
                in_out_cs_pose[thigh].Translation,
                in_out_cs_pose[calf].Translation,
                anim_cs,
                ev.target_cs);
            ev.req_pelvis_dz = std::min(dz_foot, dz_reach);
        }

        prev_anim_ws = ev.anim_ws;
        return ev;
    };

    const FootEval left_ev = updateFoot(has_left, l_thigh, l_calf, l_foot,
                                        left_locked, left_lock_world, left_normal_world,
                                        left_lock_alpha, prev_left_foot_world);
    const FootEval right_ev = updateFoot(has_right, r_thigh, r_calf, r_foot,
                                         right_locked, right_lock_world, right_normal_world,
                                         right_lock_alpha, prev_right_foot_world);
    has_prev_frame = true;

    if (!left_ev.active && !right_ev.active) return false;

    const double pelvis_dz = std::min(0.0, std::min(left_ev.req_pelvis_dz, right_ev.req_pelvis_dz));
    ShiftPelvisSubtreeZ(ref_skel, in_out_cs_pose, pelvis_bone, l_thigh, r_thigh, pelvis_dz);

    auto applyFootIKAndSlope = [&](const FootEval& ev, int32 thigh, int32 calf, int32 foot,
                                   bool is_locked, const FVector& lock_ws) {
        if (!ev.active) return;
        ApplyLegTwoBoneIKWithRotations(ref_skel, in_out_cs_pose, thigh, calf, foot, ev.target_cs, FVector::ForwardVector);

        if (ev.align_alpha > 1e-4f) {
            const FVector normal_cs = comp_to_world.GetRotation()
                .UnrotateVector(ev.normal_ws)
                .GetSafeNormal(1e-6, FVector::UpVector);
            const FQuat slope_delta = FQuat::FindBetweenNormals(FVector::UpVector, normal_cs);
            const FQuat blended = FQuat::Slerp(FQuat::Identity, slope_delta, static_cast<double>(ev.align_alpha)).GetNormalized();
            in_out_cs_pose[foot].Rotation = (blended * in_out_cs_pose[foot].Rotation).GetNormalized();
        }

        if (is_locked) {
            const FVector solved_ws = comp_to_world.TransformPosition(in_out_cs_pose[foot].Translation);
            const double slide_err = (solved_ws - lock_ws).Size();
            max_slide_error_cm = std::max(max_slide_error_cm, slide_err);
        }
    };

    applyFootIKAndSlope(left_ev, l_thigh, l_calf, l_foot, left_locked, left_lock_world);
    applyFootIKAndSlope(right_ev, r_thigh, r_calf, r_foot, right_locked, right_lock_world);

    return true;
}

} // namespace ooo
