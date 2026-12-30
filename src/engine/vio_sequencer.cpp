#include "ooovio/vio_sequencer.h"

#include <algorithm>
#include <cmath>

namespace {

inline double EvalCubicHermiteScalar(double p0, double m0, double p1, double m1, double u) {
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 =  2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 =        u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 =        u3 -       u2;
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
}

inline FVector EvalCubicHermiteVector(const FVector& p0, const FVector& m0,
                                      const FVector& p1, const FVector& m1, double u) {
    return FVector(
        EvalCubicHermiteScalar(p0.X, m0.X, p1.X, m1.X, u),
        EvalCubicHermiteScalar(p0.Y, m0.Y, p1.Y, m1.Y, u),
        EvalCubicHermiteScalar(p0.Z, m0.Z, p1.Z, m1.Z, u)
    );
}

inline FVector ComputeAutoVectorTangent(const std::vector<FVioTransformKey>& keys,
                                        size_t idx, bool use_scale) {
    // Endpoints use zero tangent for C1 ease-in / ease-out; interior keys use Catmull-Rom slope.
    if (idx == 0 || idx + 1 >= keys.size()) {
        return FVector::ZeroVector;
    }
    const double dt = keys[idx + 1].time - keys[idx - 1].time;
    if (dt <= 1e-12) {
        return FVector::ZeroVector;
    }
    const FVector& prev_v = use_scale ? keys[idx - 1].scale : keys[idx - 1].location;
    const FVector& next_v = use_scale ? keys[idx + 1].scale : keys[idx + 1].location;
    return (next_v - prev_v) / dt;
}

} // namespace

// ============================================================================
// UVioLevelSequence
// ============================================================================

void UVioLevelSequence::AddTransformKey(const ooovio::Uuid7& target_id, const FVioTransformKey& key) {
    FVioTransformTrack& track = TransformTracks[target_id];
    track.TargetId = target_id;
    track.Keys.push_back(key);
    std::stable_sort(track.Keys.begin(), track.Keys.end(),
                     [](const FVioTransformKey& a, const FVioTransformKey& b) {
                         return a.time < b.time;
                     });
    if (key.time > DurationSeconds) {
        DurationSeconds = key.time;
    }
}

void UVioLevelSequence::AddFovKey(const ooovio::Uuid7& target_id, const FVioFloatKey& key) {
    FVioFloatTrack& track = FovTracks[target_id];
    track.TargetId = target_id;
    track.Keys.push_back(key);
    std::stable_sort(track.Keys.begin(), track.Keys.end(),
                     [](const FVioFloatKey& a, const FVioFloatKey& b) {
                         return a.time < b.time;
                     });
    if (key.time > DurationSeconds) {
        DurationSeconds = key.time;
    }
}

void UVioLevelSequence::AddEventKey(const FVioEventKey& key) {
    EventKeys.push_back(key);
    std::stable_sort(EventKeys.begin(), EventKeys.end(),
                     [](const FVioEventKey& a, const FVioEventKey& b) {
                         return a.time < b.time;
                     });
    if (key.time > DurationSeconds) {
        DurationSeconds = key.time;
    }
}

void UVioLevelSequence::AddEventKey(double time, const std::string& event_name) {
    AddEventKey(FVioEventKey{time, event_name});
}

float UVioLevelSequence::EvaluateFloatKeys(const std::vector<FVioFloatKey>& keys, double t) {
    if (keys.empty()) return 0.0f;
    if (keys.size() == 1 || t <= keys.front().time) return keys.front().value;
    if (t >= keys.back().time) return keys.back().value;

    // Locate segment [i, i+1] containing t
    size_t idx = 0;
    for (size_t i = 0; i + 1 < keys.size(); ++i) {
        if (t >= keys[i].time && t <= keys[i + 1].time) {
            idx = i;
            break;
        }
    }

    const FVioFloatKey& k0 = keys[idx];
    const FVioFloatKey& k1 = keys[idx + 1];
    const double dt = k1.time - k0.time;
    if (dt <= 1e-12 || k0.interp == EVioInterpMode::Constant) {
        return k0.value;
    }

    const double u = FMath::Clamp((t - k0.time) / dt, 0.0, 1.0);
    if (k0.interp == EVioInterpMode::Linear) {
        return static_cast<float>(k0.value + (k1.value - k0.value) * u);
    }

    // Cubic Hermite with time-scaled tangents
    const double m0 = static_cast<double>(k0.leave_tangent) * dt;
    const double m1 = static_cast<double>(k1.arrive_tangent) * dt;
    return static_cast<float>(EvalCubicHermiteScalar(k0.value, m0, k1.value, m1, u));
}

FTransform UVioLevelSequence::EvaluateTransformKeys(const std::vector<FVioTransformKey>& keys, double t) {
    if (keys.empty()) return FTransform::Identity;
    if (keys.size() == 1 || t <= keys.front().time) {
        const auto& k = keys.front();
        return FTransform(k.rotation.Quaternion(), k.location, k.scale);
    }
    if (t >= keys.back().time) {
        const auto& k = keys.back();
        return FTransform(k.rotation.Quaternion(), k.location, k.scale);
    }

    size_t idx = 0;
    for (size_t i = 0; i + 1 < keys.size(); ++i) {
        if (t >= keys[i].time && t <= keys[i + 1].time) {
            idx = i;
            break;
        }
    }

    const FVioTransformKey& k0 = keys[idx];
    const FVioTransformKey& k1 = keys[idx + 1];
    const double dt = k1.time - k0.time;
    if (dt <= 1e-12 || k0.interp == EVioInterpMode::Constant) {
        return FTransform(k0.rotation.Quaternion(), k0.location, k0.scale);
    }

    const double u = FMath::Clamp((t - k0.time) / dt, 0.0, 1.0);
    const FQuat q0 = k0.rotation.Quaternion().GetNormalized();
    const FQuat q1 = k1.rotation.Quaternion().GetNormalized();

    if (k0.interp == EVioInterpMode::Linear) {
        const FVector loc = FMath::Lerp(k0.location, k1.location, u);
        const FVector scl = FMath::Lerp(k0.scale, k1.scale, u);
        const FQuat rot = FQuat::Slerp(q0, q1, u);
        return FTransform(rot, loc, scl);
    }

    // Cubic Hermite for location and scale + smoothstepped SLERP for rotation
    const FVector loc_m0 = ComputeAutoVectorTangent(keys, idx, false) * dt;
    const FVector loc_m1 = ComputeAutoVectorTangent(keys, idx + 1, false) * dt;
    const FVector scl_m0 = ComputeAutoVectorTangent(keys, idx, true) * dt;
    const FVector scl_m1 = ComputeAutoVectorTangent(keys, idx + 1, true) * dt;

    const FVector loc = EvalCubicHermiteVector(k0.location, loc_m0, k1.location, loc_m1, u);
    const FVector scl = EvalCubicHermiteVector(k0.scale, scl_m0, k1.scale, scl_m1, u);
    const double smooth_u = u * u * (3.0 - 2.0 * u);
    const FQuat rot = FQuat::Slerp(q0, q1, smooth_u);
    return FTransform(rot, loc, scl);
}

// ============================================================================
// UVioSequencePlayer
// ============================================================================

void UVioSequencePlayer::SetSequence(UVioLevelSequence* InSequence) {
    Sequence_ = InSequence;
    PlaybackPosition_ = 0.0;
    bHasTickedFromStart_ = false;
}

void UVioSequencePlayer::SetWorld(UWorld* InWorld) {
    World_ = InWorld;
}

void UVioSequencePlayer::Play() {
    bPlaying_ = true;
}

void UVioSequencePlayer::Pause() {
    bPlaying_ = false;
}

void UVioSequencePlayer::Stop() {
    bPlaying_ = false;
    PlaybackPosition_ = 0.0;
    bHasTickedFromStart_ = false;
    if (Sequence_) {
        EvaluateAndApply(0.0);
    }
}

void UVioSequencePlayer::SetPlaybackPosition(double t) {
    if (!Sequence_) {
        PlaybackPosition_ = std::max(0.0, t);
        return;
    }
    const double dur = Sequence_->DurationSeconds;
    if (dur <= 0.0) {
        PlaybackPosition_ = 0.0;
    } else if (bLooping_) {
        const double wrapped = t - std::floor(t / dur) * dur;
        PlaybackPosition_ = wrapped;
    } else {
        PlaybackPosition_ = FMath::Clamp(t, 0.0, dur);
    }
    bHasTickedFromStart_ = (PlaybackPosition_ > 0.0);
    EvaluateAndApply(PlaybackPosition_);
}

void UVioSequencePlayer::SetLooping(bool bInLooping) {
    bLooping_ = bInLooping;
}

void UVioSequencePlayer::Tick(float dt) {
    if (!bPlaying_ || !Sequence_ || dt <= 0.0f) return;

    const double dur = Sequence_->DurationSeconds;
    if (dur <= 0.0) {
        if (!bHasTickedFromStart_) {
            FireEventsInRange(0.0, 0.0, true);
            bHasTickedFromStart_ = true;
        }
        EvaluateAndApply(0.0);
        if (!bLooping_) bPlaying_ = false;
        return;
    }

    const double prev_t = PlaybackPosition_;
    const double next_t = prev_t + static_cast<double>(dt);
    const bool first_tick = !bHasTickedFromStart_;
    bHasTickedFromStart_ = true;

    if (!bLooping_ || next_t <= dur) {
        const double clamped_t = std::min(next_t, dur);
        FireEventsInRange(prev_t, clamped_t, first_tick && prev_t == 0.0);
        PlaybackPosition_ = clamped_t;
        EvaluateAndApply(PlaybackPosition_);
        if (!bLooping_ && next_t >= dur) {
            bPlaying_ = false;
        }
        return;
    }

    // Looping wrap-around (supports arbitrary dt including multi-loop steps)
    FireEventsInRange(prev_t, dur, first_tick && prev_t == 0.0);
    double remaining = next_t - dur;
    while (remaining > dur) {
        FireEventsInRange(0.0, dur, true);
        remaining -= dur;
    }
    PlaybackPosition_ = remaining;
    FireEventsInRange(0.0, PlaybackPosition_, true);
    EvaluateAndApply(PlaybackPosition_);
}

void UVioSequencePlayer::EvaluateAndApply(double t) {
    if (!Sequence_) return;

    // Apply transform tracks via strict UUIDv7 ObjectRegistry lookup
    for (const auto& kv : Sequence_->TransformTracks) {
        const ooovio::Uuid7& target_id = kv.first;
        const FVioTransformTrack& track = kv.second;
        if (track.Keys.empty()) continue;

        UObject* obj = ooovio::ObjectRegistry::Get().FindObjectById(target_id);
        if (!obj || obj->IsGarbage()) continue;

        const FTransform xf = UVioLevelSequence::EvaluateTransformKeys(track.Keys, t);
        if (auto* actor = Cast<AActor>(obj)) {
            actor->SetActorLocationAndRotation(xf.GetLocation(), xf.GetRotation());
            actor->SetActorScale3D(xf.GetScale3D());
        } else if (auto* comp = Cast<USceneComponent>(obj)) {
            comp->SetWorldTransform(xf);
        }
    }

    // Apply camera FOV tracks via strict UUIDv7 ObjectRegistry lookup
    for (const auto& kv : Sequence_->FovTracks) {
        const ooovio::Uuid7& target_id = kv.first;
        const FVioFloatTrack& track = kv.second;
        if (track.Keys.empty()) continue;

        UObject* obj = ooovio::ObjectRegistry::Get().FindObjectById(target_id);
        if (!obj || obj->IsGarbage()) continue;

        const float fov = UVioLevelSequence::EvaluateFloatKeys(track.Keys, t);
        if (auto* cam_actor = Cast<ACameraActor>(obj)) {
            if (UCameraComponent* cc = cam_actor->GetCameraComponent()) {
                cc->SetFieldOfView(fov);
            }
        } else if (auto* cam_comp = Cast<UCameraComponent>(obj)) {
            cam_comp->SetFieldOfView(fov);
        }
    }
}

void UVioSequencePlayer::FireEventsInRange(double range_start, double range_end, bool inclusive_start) {
    if (!Sequence_ || !OnEvent) return;
    for (const FVioEventKey& ev : Sequence_->EventKeys) {
        const bool after_start = inclusive_start ? (ev.time >= range_start) : (ev.time > range_start);
        if (after_start && ev.time <= range_end) {
            OnEvent(ev.event_name, ev.time);
        }
    }
}
