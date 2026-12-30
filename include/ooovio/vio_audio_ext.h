#pragma once

#include "Engine/World.h"
#include "Sound/SoundBase.h"
#include "ooovio/audio.h"
#include "ooovio/uuid7.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// 1. FVioFDNReverb — 4-line Hadamard Orthogonal Feedback Delay Network Reverb
// ============================================================================
class FVioFDNReverb {
public:
    static constexpr int kNumLines = 4;

    float RoomSize = 0.5f;      // [0.1, 2.0] scales base prime delay lengths
    float DecayRT60 = 1.5f;     // [0.05, 20.0] seconds for -60 dB decay
    float DampingHz = 6000.0f;  // [200, 22000] one-pole low-pass in feedback loop
    float WetMix = 0.35f;       // [0.0, 1.0] wet/dry blend

    FVioFDNReverb();

    void ProcessStereo(float* ioInterleaved, int FrameCount, int SampleRate = 48000);
    void Reset();

    const std::array<size_t, kNumLines>& GetDelayLengths() const { return DelayLengths_; }

private:
    void ConfigureForRateAndSize(int SampleRate);

    std::array<std::vector<float>, kNumLines> DelayLines_;
    std::array<size_t, kNumLines> DelayLengths_{};
    std::array<size_t, kNumLines> WriteHeads_{};
    std::array<float, kNumLines> DampStates_{};
    int CachedSampleRate_ = 0;
    float CachedRoomSize_ = -1.0f;
};

// ============================================================================
// 2. FVioParametricEQ — 3-Band Stereo Biquad EQ (LowShelf, Peaking, HighShelf)
// ============================================================================
struct FVioEQBand {
    float FrequencyHz = 1000.0f;
    float GainDb = 0.0f;
    float Q = 0.70710678f;
    bool bEnabled = true;
};

class FVioParametricEQ {
public:
    FVioEQBand LowShelf{120.0f, 0.0f, 0.70710678f, true};
    FVioEQBand MidPeak{1000.0f, 0.0f, 1.0f, true};
    FVioEQBand HighShelf{8000.0f, 0.0f, 0.70710678f, true};

    void SetLowShelf(float FrequencyHz, float GainDb, float Q = 0.70710678f);
    void SetMidPeak(float FrequencyHz, float GainDb, float Q = 1.0f);
    void SetHighShelf(float FrequencyHz, float GainDb, float Q = 0.70710678f);

    void ProcessStereo(float* ioInterleaved, int FrameCount, int SampleRate = 48000);
    void Reset();

private:
    enum class BandType : uint8_t { LowShelf = 0, Peaking = 1, HighShelf = 2 };

    struct BiquadState {
        double b0 = 1.0, b1 = 0.0, b2 = 0.0;
        double a1 = 0.0, a2 = 0.0;
        double z1L = 0.0, z2L = 0.0;
        double z1R = 0.0, z2R = 0.0;
        float cachedFreq = -1.0f;
        float cachedGain = 0.0f;
        float cachedQ = -1.0f;
        int cachedRate = 0;
        bool valid = false;
    };

    static void UpdateBandCoeffs(BandType Type, const FVioEQBand& Band, int SampleRate, BiquadState& State);
    static void ProcessBandStereo(const FVioEQBand& Band, BiquadState& State,
                                  float* ioInterleaved, int FrameCount);

    BiquadState LowState_;
    BiquadState MidState_;
    BiquadState HighState_;
};

// ============================================================================
// 3. FVioDynamicsCompressor — Stereo RMS/Peak Soft-Knee Dynamics Compressor
// ============================================================================
class FVioDynamicsCompressor {
public:
    float ThresholdDb = -12.0f;
    float Ratio = 4.0f;
    float AttackMs = 10.0f;
    float ReleaseMs = 100.0f;
    float MakeupGainDb = 0.0f;
    float KneeWidthDb = 6.0f;
    bool bUseRmsDetector = true;

    void ProcessStereo(float* ioInterleaved, int FrameCount, int SampleRate = 48000);
    void Reset();

    float GetLastGainReductionDb() const { return LastGainReductionDb_; }

private:
    double EnvelopeGrDb_ = 0.0;
    float LastGainReductionDb_ = 0.0f;
};

// ============================================================================
// 4. AAudioVolume — Spatial Reverb Zone Actor (UUIDv7-identified)
// ============================================================================
class AAudioVolume : public AActor {
    OOOVIO_DECLARE_CLASS(AAudioVolume, AActor, AudioExt)
public:
    ooovio::Uuid7 VolumeId;
    FVector BoundsExtent = FVector(500.0, 500.0, 500.0);
    float Priority = 0.0f;
    float ReverbWetSend = 0.5f;
    float RoomSize = 0.6f;
    float DecayRT60 = 2.0f;
    float DampingHz = 5000.0f;
    float FadeRadiusCm = 200.0f;
    bool bEnabled = true;

    AAudioVolume();

    float ComputeBlendWeight(const FVector& ListenerPos) const;
};

// ============================================================================
// 5. UVioAudioSubmix & FVioAudioSubmixGraph — UUIDv7-Keyed Submix Mixer Graph
// ============================================================================
class UVioAudioSubmix : public UObject {
    OOOVIO_DECLARE_CLASS(UVioAudioSubmix, UObject, AudioExt)
public:
    ooovio::Uuid7 SubmixId;
    ooovio::Uuid7 ParentSubmixId;
    std::string DisplayLabel; // Display metadata only; never used for lookup

    float Gain = 1.0f;
    bool bMuted = false;
    bool bEnableEQ = true;
    bool bEnableCompressor = true;
    float ReverbSend = 0.0f;

    FVioParametricEQ EQ;
    FVioDynamicsCompressor Compressor;

    UVioAudioSubmix();

    void ResetDsp();
};

class FVioAudioSubmixGraph {
public:
    explicit FVioAudioSubmixGraph(int SampleRate = 48000);
    ~FVioAudioSubmixGraph();

    FVioAudioSubmixGraph(const FVioAudioSubmixGraph&) = delete;
    FVioAudioSubmixGraph& operator=(const FVioAudioSubmixGraph&) = delete;

    // Built-in preset submix UUIDv7 identifiers
    ooovio::Uuid7 GetMasterId() const { return MasterId_; }
    ooovio::Uuid7 GetSfxId() const { return SfxId_; }
    ooovio::Uuid7 GetMusicId() const { return MusicId_; }
    ooovio::Uuid7 GetAmbientId() const { return AmbientId_; }
    ooovio::Uuid7 GetVoiceId() const { return VoiceId_; }

    ooovio::Uuid7 CreateSubmix(const ooovio::Uuid7& ParentId, const std::string& DisplayLabel = "");
    UVioAudioSubmix* FindSubmix(const ooovio::Uuid7& SubmixId);
    const UVioAudioSubmix* FindSubmix(const ooovio::Uuid7& SubmixId) const;
    bool SetParentSubmix(const ooovio::Uuid7& SubmixId, const ooovio::Uuid7& NewParentId);
    bool RemoveSubmix(const ooovio::Uuid7& SubmixId);
    size_t GetSubmixCount() const { return Submixes_.size(); }

    void SetSampleRate(int SampleRate);
    int GetSampleRate() const { return SampleRate_; }

    FVioFDNReverb& GetReverb() { return Reverb_; }
    const FVioFDNReverb& GetReverb() const { return Reverb_; }

    float GetLastBlendedReverbWet() const { return LastBlendedReverbWet_; }
    float GetLastBlendedRoomSize() const { return LastBlendedRoomSize_; }
    float GetLastBlendedDecayRT60() const { return LastBlendedDecayRT60_; }

    void ResetAllDsp();

    void ProcessGraph(const std::unordered_map<ooovio::Uuid7, std::vector<float>>& BusInputsStereo,
                      int FrameCount,
                      const FVector& ListenerPos,
                      const std::vector<const AAudioVolume*>& Volumes,
                      std::vector<float>& OutMasterStereo);

private:
    bool WouldCreateCycle(const ooovio::Uuid7& ChildId, const ooovio::Uuid7& ProposedParentId) const;
    void BuildTopologicalOrder(std::vector<ooovio::Uuid7>& OutOrder) const;

    int SampleRate_ = 48000;
    ooovio::Uuid7 MasterId_;
    ooovio::Uuid7 SfxId_;
    ooovio::Uuid7 MusicId_;
    ooovio::Uuid7 AmbientId_;
    ooovio::Uuid7 VoiceId_;

    std::unordered_map<ooovio::Uuid7, UVioAudioSubmix*> Submixes_;
    FVioFDNReverb Reverb_;
    float LastBlendedReverbWet_ = 0.0f;
    float LastBlendedRoomSize_ = 0.5f;
    float LastBlendedDecayRT60_ = 1.5f;
};

// ============================================================================
// 6. FVioAudioSpatialProcessor — BVH Occlusion, Low-Pass, & Doppler Shift
// ============================================================================
class FVioAudioSpatialProcessor {
public:
    static constexpr float kOpenCutoffHz = 20000.0f;
    static constexpr float kOccludedCutoffHz = 800.0f;

    static void EvaluateOcclusion(UWorld* World,
                                  const FVector& ListenerPos,
                                  const FVector& SourcePos,
                                  float PrevOcclusion,
                                  float Dt,
                                  float& OutOcclusion01,
                                  float& OutLowPassCutoffHz,
                                  float& OutGainScale,
                                  ECollisionChannel Channel = ECC_Visibility,
                                  float SmoothingRate = 8.0f);

    static void ApplyOnePoleLowPass(float* ioSamples,
                                    int Count,
                                    float CutoffHz,
                                    float& State,
                                    int SampleRate = 48000);

    static float ComputeDopplerPitch(const FVector& ListenerPos,
                                     const FVector& ListenerVel,
                                     const FVector& SourcePos,
                                     const FVector& SourceVel,
                                     float SpeedOfSoundCmS = 34300.0f,
                                     float DopplerScale = 1.0f);
};

// ============================================================================
// 7. FVioPolySynth — Polyphonic FM + Subtractive Synthesizer (UUIDv7 Voices)
// ============================================================================
enum class EVioSynthWaveform : uint8_t {
    Sine = 0,
    Saw = 1,
    Square = 2,
    Triangle = 3,
    WhiteNoise = 4,
    PinkNoise = 5
};

struct FVioSynthPatch {
    EVioSynthWaveform Waveform = EVioSynthWaveform::Sine;
    float AttackS = 0.01f;
    float DecayS = 0.1f;
    float Sustain = 0.7f;
    float ReleaseS = 0.2f;
    float FmRatio = 1.0f;
    float FmIndex = 0.0f;
    float LfoRateHz = 0.0f;
    float LfoDepth = 0.0f;
    float FilterCutoffHz = 12000.0f;
    float Pan = 0.0f;
    float Gain = 0.5f;
};

class FVioPolySynth {
public:
    ooovio::Uuid7 NoteOn(float FreqHz, float Velocity, const FVioSynthPatch& Patch);
    bool NoteOff(const ooovio::Uuid7& VoiceId);
    void AllNotesOff();
    void Reset();

    void RenderStereo(float* OutInterleaved, int FrameCount, int SampleRate = 48000);
    size_t ActiveVoiceCount() const { return Voices_.size(); }
    bool IsVoiceActive(const ooovio::Uuid7& VoiceId) const { return Voices_.find(VoiceId) != Voices_.end(); }

private:
    enum class EnvStage : uint8_t { Attack = 0, Decay = 1, Sustain = 2, Release = 3, Done = 4 };

    struct SynthVoice {
        ooovio::Uuid7 VoiceId;
        FVioSynthPatch Patch;
        float FreqHz = 440.0f;
        float Velocity = 1.0f;
        double CarrierPhase = 0.0;
        double ModPhase = 0.0;
        double LfoPhase = 0.0;
        EnvStage Stage = EnvStage::Attack;
        double EnvValue = 0.0;
        double ReleaseStartValue = 0.0;
        double StageElapsedS = 0.0;
        float FilterState = 0.0f;
        uint64_t NoiseState = 0x9E3779B97F4A7C15ULL;
        float PinkB0 = 0.0f, PinkB1 = 0.0f, PinkB2 = 0.0f;
        float PinkB3 = 0.0f, PinkB4 = 0.0f, PinkB5 = 0.0f, PinkB6 = 0.0f;
    };

    static float NextWhiteNoise(uint64_t& State);
    static float NextPinkNoise(SynthVoice& Voice);

    std::unordered_map<ooovio::Uuid7, SynthVoice> Voices_;
    uint64_t VoiceSeedCounter_ = 1;
};

// ============================================================================
// 8. USoundCue & FVioSoundConcurrencyManager — Graph Cues & Voice Concurrency
// ============================================================================
enum class EVioSoundCueNodeType : uint8_t {
    WavePlayer = 0,
    Random = 1,
    Mixer = 2,
    Modulator = 3,
    Looping = 4
};

struct FVioSoundCueNode {
    ooovio::Uuid7 NodeId;
    EVioSoundCueNodeType Type = EVioSoundCueNodeType::WavePlayer;
    const USoundWave* Wave = nullptr;
    std::vector<ooovio::Uuid7> ChildNodeIds;
    std::vector<float> RandomWeights;
    float VolumeMin = 1.0f;
    float VolumeMax = 1.0f;
    float PitchMin = 1.0f;
    float PitchMax = 1.0f;
    int32_t LoopCount = 0;
    bool bLoopIndefinitely = true;
};

class USoundCue : public USoundBase {
    OOOVIO_DECLARE_CLASS(USoundCue, USoundBase, AudioExt)
public:
    ooovio::Uuid7 CueId;
    ooovio::Uuid7 RootNodeId;
    std::unordered_map<ooovio::Uuid7, FVioSoundCueNode> Nodes;

    USoundCue();

    ooovio::Uuid7 AddWavePlayerNode(const USoundWave* Wave, float Volume = 1.0f, float Pitch = 1.0f);
    ooovio::Uuid7 AddRandomNode(const std::vector<ooovio::Uuid7>& Children,
                                const std::vector<float>& Weights = {});
    ooovio::Uuid7 AddMixerNode(const std::vector<ooovio::Uuid7>& Children);
    ooovio::Uuid7 AddModulatorNode(const ooovio::Uuid7& ChildId,
                                   float VolumeMin, float VolumeMax,
                                   float PitchMin, float PitchMax);
    ooovio::Uuid7 AddLoopingNode(const ooovio::Uuid7& ChildId,
                                 bool bLoopIndefinitely = true,
                                 int32_t LoopCount = 0);

    void SetRootNode(const ooovio::Uuid7& NodeId) { RootNodeId = NodeId; }
    ooovio::Uuid7 GetRootNode() const { return RootNodeId; }
    const FVioSoundCueNode* FindNode(const ooovio::Uuid7& NodeId) const;

    bool EvaluateSoundCue(uint64_t RngSeed,
                          float& OutVolume,
                          float& OutPitch,
                          std::vector<const USoundWave*>& OutWaves,
                          bool* OutIsLooping = nullptr) const;
};

enum class EVioConcurrencyPolicy : uint8_t {
    StopOldest = 0,
    StopQuietest = 1,
    PreventNew = 2
};

struct FVioConcurrencyGroupConfig {
    ooovio::Uuid7 GroupId;
    uint32_t MaxActiveVoices = 8;
    EVioConcurrencyPolicy Policy = EVioConcurrencyPolicy::StopOldest;
};

class FVioSoundConcurrencyManager {
public:
    ooovio::Uuid7 CreateGroup(uint32_t MaxActiveVoices, EVioConcurrencyPolicy Policy);
    bool ConfigureGroup(const ooovio::Uuid7& GroupId, uint32_t MaxActiveVoices, EVioConcurrencyPolicy Policy);
    bool RemoveGroup(const ooovio::Uuid7& GroupId);

    bool RequestVoiceSlot(const ooovio::Uuid7& GroupId,
                          const ooovio::Uuid7& VoiceId,
                          float PriorityVolume,
                          double NowTime,
                          ooovio::Uuid7* OutEvictedVoiceId = nullptr);

    bool ReleaseVoiceSlot(const ooovio::Uuid7& GroupId, const ooovio::Uuid7& VoiceId);
    void ReleaseVoiceFromAllGroups(const ooovio::Uuid7& VoiceId);
    bool UpdateVoicePriority(const ooovio::Uuid7& GroupId, const ooovio::Uuid7& VoiceId, float NewPriorityVolume);

    size_t GetActiveVoiceCount(const ooovio::Uuid7& GroupId) const;
    bool IsVoiceActive(const ooovio::Uuid7& GroupId, const ooovio::Uuid7& VoiceId) const;

private:
    struct ActiveVoiceEntry {
        ooovio::Uuid7 VoiceId;
        float PriorityVolume = 1.0f;
        double StartTime = 0.0;
    };

    struct ConcurrencyGroup {
        FVioConcurrencyGroupConfig Config;
        std::unordered_map<ooovio::Uuid7, ActiveVoiceEntry> ActiveVoices;
    };

    std::unordered_map<ooovio::Uuid7, ConcurrencyGroup> Groups_;
};

// ============================================================================
// 9. FVioMetaSoundGraph — Lock-Free Fixed-Capacity Zero-Alloc Audio DSP Graph
// ============================================================================
enum class EVioMetaSoundNodeType : uint8_t {
    None          = 0,
    Oscillator    = 1, // p0=freq_hz, p1=amp, p2=waveform(0=sin,1=saw,2=sq,3=tri)
    WavePlayer    = 2, // non-owning pcm_ptr/pcm_len, p0=pitch, p1=gain, p2=loop(0/1)
    RandomPitch   = 3, // p0=min_pitch, p1=max_pitch, p2=seed
    AdsrEnvelope  = 4, // p0=attack_s, p1=decay_s, p2=sustain, p3=release_s, gate via Trigger/Release
    BiquadFilter  = 5, // p0=cutoff_hz, p1=q, p2=mode(0=LP,1=HP,2=BP)
    DelayLine     = 6, // p0=delay_ms, p1=feedback, p2=wet_mix
    GainMixer     = 7, // p0=gain
    SpatialPanner = 8  // p0=pan(-1..+1), p1=gain
};

class FVioMetaSoundGraph {
public:
    static constexpr size_t kMaxNodes        = 32;
    static constexpr size_t kMaxEdges        = 64;
    static constexpr size_t kMaxBlockFrames  = 512;
    static constexpr size_t kMaxDelaySamples = 16384;

    FVioMetaSoundGraph();

    ooovio::Uuid7 GetGraphId() const { return GraphId_; }

    // Graph authoring (call on game thread before/between audio callbacks)
    ooovio::Uuid7 AddNode(EVioMetaSoundNodeType Type,
                          float P0 = 0.0f, float P1 = 0.0f, float P2 = 0.0f, float P3 = 0.0f);
    bool SetWaveBuffer(const ooovio::Uuid7& NodeId, const float* PcmData, size_t FrameCount);
    bool Connect(const ooovio::Uuid7& SourceNodeId, const ooovio::Uuid7& DestNodeId, float Weight = 1.0f);
    bool SetOutputNode(const ooovio::Uuid7& NodeId);

    // Lock-free atomic parameter updates (safe from game thread while audio thread runs ProcessBlock)
    bool SetParamAtomic(const ooovio::Uuid7& NodeId, int ParamIndex, float Value);
    float GetParamAtomic(const ooovio::Uuid7& NodeId, int ParamIndex) const;
    void TriggerNoteAtomic(const ooovio::Uuid7& AdsrNodeId);
    void ReleaseNoteAtomic(const ooovio::Uuid7& AdsrNodeId);

    // Real-time audio thread render (ZERO heap allocations, fixed-capacity stack/member arrays only!)
    void ProcessBlock(float* OutStereoInterleaved, int FrameCount, int SampleRate = 48000);
    void ResetState();

    size_t NodeCount() const { return NodeCount_; }
    size_t EdgeCount() const { return EdgeCount_; }

private:
    struct NodeSlot {
        ooovio::Uuid7 NodeId;
        EVioMetaSoundNodeType Type = EVioMetaSoundNodeType::None;
        std::atomic<float> Param[4]{};
        std::atomic<uint32_t> GateState{1u}; // 1=active/triggered, 0=released
        const float* WavePtr = nullptr;
        size_t WaveLen = 0;

        // DSP state (audio-thread owned)
        double Phase = 0.0;
        double PlayCursor = 0.0;
        double EnvVal = 0.0;
        double EnvTime = 0.0;
        uint8_t EnvStage = 0; // 0=A, 1=D, 2=S, 3=R, 4=Done
        double BqZ1 = 0.0, BqZ2 = 0.0;
        size_t DelayWrite = 0;
        int DelaySlotIndex = -1;
        float LatchedRandomPitch = 1.0f;
        bool bPitchLatched = false;
        std::array<float, kMaxBlockFrames> MonoOut{};
        std::array<float, kMaxBlockFrames * 2> StereoOut{};
        bool HasStereo = false;
    };

    struct EdgeSlot {
        int SrcIndex = -1;
        int DstIndex = -1;
        float Weight = 1.0f;
    };

    int FindNodeIndex(const ooovio::Uuid7& NodeId) const;

    ooovio::Uuid7 GraphId_;
    std::array<NodeSlot, kMaxNodes> Nodes_{};
    std::array<EdgeSlot, kMaxEdges> Edges_{};
    std::array<std::array<float, kMaxDelaySamples>, 4> DelayPools_{};
    size_t NodeCount_ = 0;
    size_t EdgeCount_ = 0;
    int NextDelayPool_ = 0;
    int OutputNodeIndex_ = -1;
};

// ============================================================================
// 10. 6-Ray BVH Room Acoustics Estimator -> Dynamic FDN Reverb
// ============================================================================
struct FVioRoomAcoustics {
    float RoomSize = 0.5f;
    float DecayRT60 = 1.2f;
    float DampingHz = 6000.0f;
    float WetMix = 0.25f;
    float AvgHitDistanceCm = 0.0f;
    int HitCount = 0;
};

FVioRoomAcoustics EstimateRoomAcoustics(UWorld* World,
                                        const FVector& ListenerPos,
                                        float MaxRayDistCm = 3000.0f);

void ApplyRoomAcousticsToReverb(const FVioRoomAcoustics& Acoustics, FVioFDNReverb& OutReverb);
