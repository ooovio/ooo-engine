#pragma once

#include "Engine/World.h"
#include "Camera/CameraActor.h"
#include "ooovio/uuid7.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

enum class EVioInterpMode : uint8 {
    Constant = 0,
    Linear = 1,
    CubicHermite = 2
};

struct FVioFloatKey {
    double time = 0.0;
    float value = 0.0f;
    float arrive_tangent = 0.0f;
    float leave_tangent = 0.0f;
    EVioInterpMode interp = EVioInterpMode::CubicHermite;
};

struct FVioTransformKey {
    double time = 0.0;
    FVector location = FVector::ZeroVector;
    FRotator rotation = FRotator::ZeroRotator;
    FVector scale = FVector::OneVector;
    EVioInterpMode interp = EVioInterpMode::CubicHermite;
};

struct FVioEventKey {
    double time = 0.0;
    std::string event_name;
};

struct FVioTransformTrack {
    ooovio::Uuid7 TrackId;
    ooovio::Uuid7 TargetId;
    std::vector<FVioTransformKey> Keys;

    FVioTransformTrack() : TrackId(ooovio::Uuid7::New()) {}
};

struct FVioFloatTrack {
    ooovio::Uuid7 TrackId;
    ooovio::Uuid7 TargetId;
    std::vector<FVioFloatKey> Keys;

    FVioFloatTrack() : TrackId(ooovio::Uuid7::New()) {}
};

class UVioLevelSequence : public UObject {
    OOOVIO_DECLARE_CLASS(UVioLevelSequence, UObject, VioSequencer)
public:
    ooovio::Uuid7 SequenceId;
    double DurationSeconds = 0.0;

    std::unordered_map<ooovio::Uuid7, FVioTransformTrack> TransformTracks;
    std::unordered_map<ooovio::Uuid7, FVioFloatTrack> FovTracks;
    std::vector<FVioEventKey> EventKeys;

    UVioLevelSequence() : SequenceId(ooovio::Uuid7::New()) {}

    void AddTransformKey(const ooovio::Uuid7& target_id, const FVioTransformKey& key);
    void AddFovKey(const ooovio::Uuid7& target_id, const FVioFloatKey& key);
    void AddEventKey(const FVioEventKey& key);
    void AddEventKey(double time, const std::string& event_name);

    static float EvaluateFloatKeys(const std::vector<FVioFloatKey>& keys, double t);
    static FTransform EvaluateTransformKeys(const std::vector<FVioTransformKey>& keys, double t);
};

class UVioSequencePlayer : public UObject {
    OOOVIO_DECLARE_CLASS(UVioSequencePlayer, UObject, VioSequencer)
public:
    ooovio::Uuid7 PlayerId;
    std::function<void(const std::string&, double)> OnEvent;

    UVioSequencePlayer() : PlayerId(ooovio::Uuid7::New()) {}

    void SetSequence(UVioLevelSequence* InSequence);
    void SetWorld(UWorld* InWorld);

    void Play();
    void Pause();
    void Stop();
    void SetPlaybackPosition(double t);
    void SetLooping(bool bInLooping);
    void Tick(float dt);

    double GetPlaybackPosition() const { return PlaybackPosition_; }
    bool IsPlaying() const { return bPlaying_; }
    bool IsLooping() const { return bLooping_; }
    UVioLevelSequence* GetSequence() const { return Sequence_; }
    UWorld* GetWorld() const { return World_; }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        if (Sequence_) Collector.AddReferencedObject(Sequence_);
        if (World_) Collector.AddReferencedObject(World_);
    }

private:
    void EvaluateAndApply(double t);
    void FireEventsInRange(double range_start, double range_end, bool inclusive_start);

    UVioLevelSequence* Sequence_ = nullptr;
    UWorld* World_ = nullptr;
    double PlaybackPosition_ = 0.0;
    bool bPlaying_ = false;
    bool bLooping_ = false;
    bool bHasTickedFromStart_ = false;
};
