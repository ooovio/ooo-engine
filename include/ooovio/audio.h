#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_audio_acoustics.h"
#include "ue/CoreMinimal.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

class USoundWave;
class FVioMetaSoundGraph;

namespace ooovio {

enum class EVioAudioBackend : uint8_t {
    Null         = 0,
    CoreAudio    = 1,
    WASAPI       = 2,
    PipeWireALSA = 3
};

struct FVioAudioBackendInfo {
    EVioAudioBackend backend = EVioAudioBackend::Null;
    std::string name;
    int sample_rate = 48000;
    int channels = 2;
    bool available = false;
};

// ============================================================================
// AudioDSPGraph — Modular sample-accurate DSP graph (UUIDv7-keyed nodes)
// ============================================================================
enum class AudioDSPNodeType : uint8_t {
    Oscillator = 0,
    Biquad     = 1,
    Gain       = 2,
    Delay      = 3,
    Mixer      = 4
};

enum class AudioOscillatorWaveform : uint8_t {
    Sine     = 0,
    Square   = 1,
    Saw      = 2,
    Triangle = 3
};

enum class AudioBiquadMode : uint8_t {
    LowPass  = 0,
    HighPass = 1,
    BandPass = 2
};

struct AudioDSPConnection {
    Uuid7 source_id;
    float weight = 1.0f;
};

struct AudioDSPNode {
    Uuid7 node_id;
    AudioDSPNodeType type = AudioDSPNodeType::Gain;

    // Oscillator parameters & state
    AudioOscillatorWaveform waveform = AudioOscillatorWaveform::Sine;
    float frequency_hz = 440.0f;
    float amplitude = 0.5f;
    double phase = 0.0;

    // Biquad filter parameters & Direct Form II Transposed state
    AudioBiquadMode biquad_mode = AudioBiquadMode::LowPass;
    float cutoff_hz = 1000.0f;
    float q_factor = 0.70710678f;
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;
    int cached_sample_rate = 0;
    bool coeffs_dirty = true;

    // Gain parameters
    float gain = 1.0f;

    // Delay parameters & ring buffer
    float delay_ms = 50.0f;
    float feedback = 0.25f;
    float wet_mix = 0.5f;
    std::vector<float> delay_buffer;
    size_t delay_write_pos = 0;

    // Graph inputs
    std::vector<AudioDSPConnection> inputs;

    // Scratch block output buffer (avoid per-block allocations)
    std::vector<float> scratch_output;
    uint64_t eval_generation = 0;
};

class AudioDSPGraph {
public:
    static constexpr int kDefaultSampleRate = 48000;

    AudioDSPGraph() : graph_id_(Uuid7::New()) {}

    Uuid7 GetGraphId() const { return graph_id_; }

    Uuid7 AddOscillator(AudioOscillatorWaveform waveform, float frequency_hz, float amplitude = 0.5f);
    Uuid7 AddBiquad(AudioBiquadMode mode, float cutoff_hz, float q_factor = 0.70710678f);
    Uuid7 AddGain(float gain);
    Uuid7 AddDelay(float delay_ms, float feedback = 0.25f, float wet_mix = 0.5f);
    Uuid7 AddMixer();

    bool Connect(const Uuid7& source_id, const Uuid7& dest_id, float weight = 1.0f);
    void SetOutputNode(const Uuid7& node_id) { output_node_id_ = node_id; }
    Uuid7 GetOutputNode() const { return output_node_id_; }

    AudioDSPNode* FindNode(const Uuid7& node_id);
    const AudioDSPNode* FindNode(const Uuid7& node_id) const;

    void ResetState();
    void ProcessMono(float* out_samples, int frame_count, int sample_rate = kDefaultSampleRate);
    void ProcessStereo(float* out_interleaved, int frame_count, int sample_rate = kDefaultSampleRate);

private:
    void UpdateBiquadCoefficients(AudioDSPNode& node, int sample_rate);
    const std::vector<float>& EvaluateNode(const Uuid7& node_id, int frame_count, int sample_rate,
                                           std::vector<Uuid7>& visiting);

    Uuid7 graph_id_;
    Uuid7 output_node_id_;
    std::unordered_map<Uuid7, AudioDSPNode> nodes_;
    uint64_t generation_ = 0;
};

// ============================================================================
// AudioEngine — 48kHz stereo float 3D spatial DSP mixer + optional CoreAudio
// ============================================================================
struct AudioVoice {
    Uuid7 voice_id;
    std::string sound_name;
    std::shared_ptr<std::vector<float>> pcm_samples;
    int32_t source_sample_rate = 48000;
    int32_t source_channels = 1;
    double play_cursor = 0.0; // in source frames

    FVector location = FVector::ZeroVector;
    float volume = 1.0f;
    float pitch = 1.0f;
    float inner_radius = 100.0f;
    float attenuation_radius = 2000.0f;
    bool looping = false;
    bool spatialized = true;
    bool active = true;
};

struct AudioPlayedEvent {
    Uuid7 voice_id;
    std::string sound_name;
    FVector location = FVector::ZeroVector;
    float volume = 1.0f;
    double timestamp_sec = 0.0;
    bool spatialized = true;
};

struct AudioCaptureMetrics {
    int sample_rate = 48000;
    int channels = 2;
    int frame_count = 0;
    float rms_l = 0.0f;
    float rms_r = 0.0f;
    float peak_l = 0.0f;
    float peak_r = 0.0f;
    float dominant_freq_hz = 0.0f;
    int active_voices = 0;
    std::vector<AudioPlayedEvent> recent_events;
};

class AudioEngine {
public:
    static constexpr int kSampleRate = 48000;
    static constexpr int kOutputChannels = 2;

    static AudioEngine& Get();

    Uuid7 PlaySound(const USoundWave* sound,
                    const FVector& location = FVector::ZeroVector,
                    float volume = 1.0f,
                    float pitch = 1.0f,
                    float attenuation_radius = 2000.0f,
                    bool looping = false,
                    bool spatialized = true,
                    float inner_radius = 100.0f,
                    float start_time_seconds = 0.0f);

    Uuid7 PlayPCM2D(const std::vector<float>& pcm_samples,
                    int32_t sample_rate = 48000,
                    int32_t channels = 1,
                    float volume = 1.0f,
                    float pitch = 1.0f,
                    bool looping = false);

    Uuid7 PlayPCM3D(const std::vector<float>& pcm_samples,
                    int32_t sample_rate,
                    int32_t channels,
                    const FVector& location,
                    float volume = 1.0f,
                    float pitch = 1.0f,
                    float attenuation_radius = 2000.0f,
                    bool looping = false);

    void UpdateVoice(const Uuid7& voice_id,
                     const FVector& location,
                     float volume,
                     float pitch,
                     float attenuation_radius,
                     bool looping,
                     bool spatialized = true,
                     float inner_radius = 100.0f);

    void StopVoice(const Uuid7& voice_id);
    void StopAll();
    bool IsVoicePlaying(const Uuid7& voice_id) const;
    size_t ActiveVoiceCount() const;

    void SetMasterVolume(float volume);
    float GetMasterVolume() const;

    void SetListenerTransform(const FVector& listener_pos, const FVector& listener_right);
    void GetListenerTransform(FVector& out_pos, FVector& out_right) const;

    // Deterministic headless-safe 48kHz stereo float 3D spatial mixer
    void MixBlock(float* outStereoInterleaved, int frameCount, FVector listenerPos, FVector listenerRight);

    // Agent-verifiable audio capture: renders/reads stereo PCM, computes RMS/peak/dominant Hz, writes 16-bit WAV
    bool CaptureAndAnalyze(int duration_ms, const std::string& wav_out_path, AudioCaptureMetrics& out_metrics);
    static bool WriteWavFile16Bit(const std::string& path, const float* interleaved,
                                  int frame_count, int sample_rate, int channels);
    std::vector<AudioPlayedEvent> GetRecentPlayedEvents() const;

    // Optional real-time platform audio output (CoreAudio / WASAPI / PipeWire-ALSA / Null)
    static std::vector<FVioAudioBackendInfo> QueryAvailableBackends();
    bool SelectBackend(EVioAudioBackend backend);
    EVioAudioBackend GetActiveBackend() const;

    // Lock-free procedural MetaSound DSP graph attachment (mixed directly inside MixBlock)
    Uuid7 AttachMetaSoundGraph(std::shared_ptr<FVioMetaSoundGraph> graph);
    bool DetachMetaSoundGraph(const Uuid7& graph_id);
    size_t AttachedMetaSoundCount() const;

    // Wave 5 Track 4: Binaural HRTF Spatialization & Lock-Free Partitioned FFT Convolution Reverb
    void SetHrtfEnabled(bool enabled);
    bool IsHrtfEnabled() const;
    bool SetAcousticRir(const std::vector<float>& rir_l, const std::vector<float>& rir_r, float wet_mix = 0.35f);
    void ClearAcousticRir();
    void ApplyAcousticTraceResult(const Uuid7& voice_id, const FVioAcousticTraceResult& res, float wet_mix = 0.35f);

    bool StartOutputDevice();
    void StopOutputDevice();
    bool IsOutputDeviceRunning() const;

private:
    AudioEngine();
    ~AudioEngine();
    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    mutable std::mutex mutex_;
    std::unordered_map<Uuid7, AudioVoice> voices_;
    std::unordered_map<Uuid7, std::shared_ptr<FVioMetaSoundGraph>> metasound_graphs_;
    float master_volume_ = 1.0f;
    FVector listener_pos_ = FVector::ZeroVector;
    FVector listener_right_ = FVector::RightVector;
    EVioAudioBackend active_backend_ = EVioAudioBackend::Null;

    // Platform real-time output handle (AudioQueueRef on macOS)
    void* platform_audio_queue_ = nullptr;
    bool output_running_ = false;

    // 4-second rolling 48kHz stereo capture ring + recent played event log
    static constexpr size_t kCaptureRingFrames = 48000u * 4u;
    std::vector<float> capture_ring_;
    size_t capture_write_frame_ = 0;
    size_t capture_total_frames_written_ = 0;
    std::vector<AudioPlayedEvent> played_events_;

    // Wave 5 Track 4: Binaural HRTF + Partitioned FFT Convolution Reverb
    bool hrtf_enabled_ = false;
    FVioHrtfSpatializer hrtf_spatializer_;
    FVioConvolutionReverb conv_reverb_;
};

// ============================================================================
// FVioStreamingAudioSource — 64 KB Chunked Ring-Buffered Audio Streamer
//   Supports WAV PCM (16/24/32f), IMA-ADPCM 4-bit blocks, and OggS page framing
//   with O(64 KB) bounded peak RAM regardless of file size!
// ============================================================================
enum class EStreamingAudioCodec : uint8_t {
    Unknown  = 0,
    WavPcm16 = 1,
    WavPcm24 = 2,
    WavFloat = 3,
    WavImaAdpcm = 4,
    OggContainer = 5
};

struct FVioStreamingAudioStats {
    Uuid7 stream_id;
    EStreamingAudioCodec codec = EStreamingAudioCodec::Unknown;
    int32_t sample_rate = 48000;
    int32_t channels = 1;
    uint64_t total_frames = 0;
    uint64_t current_frame = 0;
    size_t ring_buffer_capacity_bytes = 65536;
    size_t peak_ram_bytes = 0;
    uint64_t chunks_read = 0;
};

class FVioStreamingAudioSource {
public:
    static constexpr size_t kChunkBytes = 65536;

    FVioStreamingAudioSource();
    ~FVioStreamingAudioSource();

    bool OpenFile(const std::string& file_path);
    bool OpenMemory(const uint8_t* data, size_t size);
    void Close();

    bool IsOpen() const { return is_open_; }
    void SetLooping(bool loop) { looping_ = loop; }
    bool IsLooping() const { return looping_; }
    bool SeekSeconds(double seconds);

    // Reads up to `frame_count` interleaved float PCM frames into `out_interleaved`.
    // Returns number of frames actually produced.
    size_t ReadPCMFrames(float* out_interleaved, size_t frame_count);

    FVioStreamingAudioStats GetStats() const;

private:
    bool ParseHeader();
    size_t ReadSourceBytes(uint64_t offset, uint8_t* dst, size_t count);
    bool RefillChunk();

    Uuid7 stream_id_;
    std::string file_path_;
    std::vector<uint8_t> mem_source_;
    bool from_file_ = false;
    bool is_open_ = false;
    bool looping_ = false;

    EStreamingAudioCodec codec_ = EStreamingAudioCodec::Unknown;
    int32_t sample_rate_ = 48000;
    int32_t channels_ = 1;
    uint16_t bits_per_sample_ = 16;
    uint16_t block_align_ = 2;
    uint64_t data_start_offset_ = 0;
    uint64_t data_size_bytes_ = 0;
    uint64_t file_size_bytes_ = 0;
    uint64_t read_cursor_bytes_ = 0;
    uint64_t total_frames_ = 0;
    uint64_t current_frame_ = 0;

    std::vector<uint8_t> chunk_ring_; // Fixed <= 64 KB staging chunk
    std::vector<float> decoded_fifo_; // Small decoded float FIFO (cleared/reused per chunk)
    size_t fifo_read_pos_ = 0;
    size_t peak_ram_bytes_ = 0;
    uint64_t chunks_read_ = 0;
};

} // namespace ooovio
