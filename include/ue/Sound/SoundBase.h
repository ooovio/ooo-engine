#pragma once

#include "Engine/World.h"
#include "ooovio/audio.h"

#include <memory>
#include <vector>

class USoundBase : public UObject {
    OOOVIO_DECLARE_CLASS(USoundBase, UObject, Engine)
public:
    float Duration = 0.0f;
    float VolumeMultiplier = 1.0f;
    float PitchMultiplier = 1.0f;
    bool bLooping = false;

    virtual float GetDuration() const { return Duration; }
};

class USoundWave : public USoundBase {
    OOOVIO_DECLARE_CLASS(USoundWave, USoundBase, Engine)
public:
    ooovio::Uuid7 SoundWaveId;
    int32 SampleRate = ooovio::AudioEngine::kSampleRate;
    int32 NumChannels = 1;
    std::shared_ptr<std::vector<float>> PcmData;

    USoundWave() : SoundWaveId(ooovio::Uuid7::New()), PcmData(std::make_shared<std::vector<float>>()) {}

    bool LoadFromWavBytes(const uint8* Data, size_t ByteCount);
    bool LoadFromWavBytes(const TArray<uint8>& Bytes) {
        return LoadFromWavBytes(Bytes.GetData(), static_cast<size_t>(Bytes.Num()));
    }

    void GenerateSineWave(float FrequencyHz, float DurationSeconds,
                          int32 InSampleRate = ooovio::AudioEngine::kSampleRate,
                          float Amplitude = 0.5f);

    int32 GetNumFrames() const {
        if (!PcmData || NumChannels <= 0) return 0;
        return static_cast<int32>(PcmData->size() / static_cast<size_t>(NumChannels));
    }

    const std::vector<float>& GetSamples() const {
        static const std::vector<float> kEmpty;
        return PcmData ? *PcmData : kEmpty;
    }
};

class UAudioComponent : public USceneComponent {
    OOOVIO_DECLARE_CLASS(UAudioComponent, USceneComponent, Engine)
public:
    USoundBase* Sound = nullptr;
    ooovio::Uuid7 VoiceId;

    float VolumeMultiplier = 1.0f;
    float PitchMultiplier = 1.0f;
    float InnerRadius = 100.0f;
    float AttenuationRadius = 2000.0f;
    bool bLooping = false;
    bool bAllowSpatialization = true;
    bool bAutoManageAttachment = false;
    bool bCanPlayMultipleInstances = false;

    UAudioComponent() = default;
    virtual ~UAudioComponent() override;

    void SetSound(USoundBase* NewSound);
    USoundBase* GetSound() const { return Sound; }
    void Play(float StartTime = 0.0f);
    void Stop();
    bool IsPlaying() const;
    void SetPaused(bool bPause) { (void)bPause; }
    void SetTriggerParameter(FName InName) { (void)InName; }

    void SetVolumeMultiplier(float NewVolumeMultiplier);
    void SetPitchMultiplier(float NewPitchMultiplier);
    void SetAttenuationRadius(float NewAttenuationRadius);
    void SetInnerRadius(float NewInnerRadius);
    void SetLooping(bool bNewLooping);

    ooovio::Uuid7 GetVoiceId() const { return VoiceId; }

    virtual void OnTransformChanged() override;

private:
    void SyncVoiceState();
};
