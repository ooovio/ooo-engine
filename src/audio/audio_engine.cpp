#include "ue/Sound/SoundBase.h"
#include "ue/Engine/GameplayStatics.h"
#include "ooovio/audio.h"
#include "ooovio/vio_audio_ext.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>

#if defined(__APPLE__)
#include <AudioToolbox/AudioQueue.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <wrl/client.h>
#include <thread>
#ifdef PlaySound
#undef PlaySound
#endif
#elif defined(__linux__)
#include <dlfcn.h>
#include <thread>
#include <unistd.h>
#endif

namespace {

inline uint16_t ReadLE16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t ReadLE32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float SoftClip(float x) {
    if (x > 1.0f) return 1.0f;
    if (x < -1.0f) return -1.0f;
    return x;
}

} // namespace

// ============================================================================
// USoundWave
// ============================================================================
bool USoundWave::LoadFromWavBytes(const uint8* Data, size_t ByteCount) {
    if (!Data || ByteCount < 44) return false;
    if (std::memcmp(Data, "RIFF", 4) != 0 || std::memcmp(Data + 8, "WAVE", 4) != 0) {
        return false;
    }

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* pcm_ptr = nullptr;
    uint32_t pcm_bytes = 0;

    size_t offset = 12;
    while (offset + 8 <= ByteCount) {
        const uint8_t* hdr = Data + offset;
        uint32_t chunk_size = ReadLE32(hdr + 4);
        offset += 8;
        if (offset + chunk_size > ByteCount) {
            chunk_size = static_cast<uint32_t>(ByteCount - offset);
        }

        if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = ReadLE16(Data + offset + 0);
            num_channels = ReadLE16(Data + offset + 2);
            sample_rate = ReadLE32(Data + offset + 4);
            bits_per_sample = ReadLE16(Data + offset + 14);
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            pcm_ptr = Data + offset;
            pcm_bytes = chunk_size;
        }

        offset += chunk_size;
        if (chunk_size & 1u) ++offset; // RIFF word alignment
    }

    if (!pcm_ptr || pcm_bytes == 0 || num_channels == 0 || sample_rate == 0) return false;
    if (audio_format != 1 && audio_format != 3) return false; // 1=PCM, 3=IEEE Float

    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) return false;
    const size_t total_samples = pcm_bytes / bytes_per_sample;
    const size_t frame_count = total_samples / num_channels;
    if (frame_count == 0) return false;

    auto decoded = std::make_shared<std::vector<float>>();
    const int32_t out_channels = (num_channels >= 2) ? 2 : 1;
    decoded->resize(frame_count * static_cast<size_t>(out_channels), 0.0f);

    auto readSample = [&](size_t sample_idx) -> float {
        const uint8_t* p = pcm_ptr + sample_idx * bytes_per_sample;
        if (audio_format == 3 && bits_per_sample == 32) {
            float f = 0.0f;
            std::memcpy(&f, p, sizeof(float));
            return f;
        }
        if (audio_format == 1) {
            if (bits_per_sample == 8) {
                return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
            }
            if (bits_per_sample == 16) {
                int16_t s = static_cast<int16_t>(ReadLE16(p));
                return static_cast<float>(s) / 32768.0f;
            }
            if (bits_per_sample == 24) {
                int32_t v = static_cast<int32_t>(p[0]) |
                            (static_cast<int32_t>(p[1]) << 8) |
                            (static_cast<int32_t>(p[2]) << 16);
                if (v & 0x800000) v |= ~0xFFFFFF;
                return static_cast<float>(v) / 8388608.0f;
            }
            if (bits_per_sample == 32) {
                int32_t s = static_cast<int32_t>(ReadLE32(p));
                return static_cast<float>(static_cast<double>(s) / 2147483648.0);
            }
        }
        return 0.0f;
    };

    for (size_t f = 0; f < frame_count; ++f) {
        if (out_channels == 1) {
            (*decoded)[f] = readSample(f * num_channels);
        } else {
            (*decoded)[f * 2 + 0] = readSample(f * num_channels + 0);
            (*decoded)[f * 2 + 1] = readSample(f * num_channels + 1);
        }
    }

    SampleRate = static_cast<int32>(sample_rate);
    NumChannels = out_channels;
    PcmData = std::move(decoded);
    Duration = static_cast<float>(frame_count) / static_cast<float>(sample_rate);
    return true;
}

void USoundWave::GenerateSineWave(float FrequencyHz, float DurationSeconds,
                                  int32 InSampleRate, float Amplitude) {
    SampleRate = FMath::Max(8000, InSampleRate);
    NumChannels = 1;
    Duration = FMath::Max(0.0f, DurationSeconds);
    const size_t frame_count = static_cast<size_t>(std::max(1.0, std::round(static_cast<double>(Duration) * SampleRate)));

    auto buf = std::make_shared<std::vector<float>>(frame_count, 0.0f);
    const double two_pi_f = 2.0 * PI * static_cast<double>(FrequencyHz) / static_cast<double>(SampleRate);
    for (size_t i = 0; i < frame_count; ++i) {
        (*buf)[i] = static_cast<float>(std::sin(two_pi_f * static_cast<double>(i)) * static_cast<double>(Amplitude));
    }
    PcmData = std::move(buf);
}

// ============================================================================
// UAudioComponent
// ============================================================================
UAudioComponent::~UAudioComponent() {
    Stop();
}

void UAudioComponent::SetSound(USoundBase* NewSound) {
    Sound = NewSound;
}

namespace {

static bool ResolvePlayableWaves(USoundBase* Sound,
                                 float& OutVol,
                                 float& OutPitch,
                                 bool& OutLoop,
                                 std::vector<const USoundWave*>& OutWaves) {
    OutWaves.clear();
    OutVol = 1.0f;
    OutPitch = 1.0f;
    OutLoop = false;
    if (!Sound) return false;
    if (const auto* wave = Cast<USoundWave>(Sound)) {
        OutVol = wave->VolumeMultiplier;
        OutPitch = wave->PitchMultiplier;
        OutLoop = wave->bLooping;
        if (wave->PcmData && !wave->PcmData->empty()) {
            OutWaves.push_back(wave);
            return true;
        }
        return false;
    }
    if (const auto* cue = Cast<USoundCue>(Sound)) {
        static std::atomic<uint64_t> s_rng_counter{0x9E3779B97F4A7C15ULL};
        uint64_t seed = s_rng_counter.fetch_add(1u, std::memory_order_relaxed);
        bool cue_loop = false;
        if (cue->EvaluateSoundCue(seed, OutVol, OutPitch, OutWaves, &cue_loop) && !OutWaves.empty()) {
            OutVol *= cue->VolumeMultiplier;
            OutPitch *= cue->PitchMultiplier;
            OutLoop = cue_loop || cue->bLooping;
            return true;
        }
    }
    return false;
}

} // namespace

void UAudioComponent::Play(float StartTime) {
    Stop();
    float s_vol = 1.0f, s_pitch = 1.0f;
    bool s_loop = false;
    std::vector<const USoundWave*> waves;
    if (!ResolvePlayableWaves(Sound, s_vol, s_pitch, s_loop, waves)) return;

    const float effective_vol = VolumeMultiplier * s_vol;
    const float effective_pitch = PitchMultiplier * s_pitch;
    const bool effective_loop = bLooping || s_loop;

    for (size_t i = 0; i < waves.size(); ++i) {
        ooovio::Uuid7 vid = ooovio::AudioEngine::Get().PlaySound(
            waves[i],
            GetComponentLocation(),
            effective_vol,
            effective_pitch,
            AttenuationRadius,
            effective_loop,
            bAllowSpatialization,
            InnerRadius,
            StartTime);
        if (i == 0) VoiceId = vid;
    }
}

void UGameplayStatics::PlaySoundAtLocation(const UObject* WorldContextObject, USoundBase* Sound, FVector Location,
                                           float VolumeMultiplier, float PitchMultiplier, float StartTime,
                                           void* AttenuationSettings, void* ConcurrencySettings,
                                           const AActor* OwningActor) {
    (void)WorldContextObject; (void)AttenuationSettings; (void)ConcurrencySettings; (void)OwningActor;
    float s_vol = 1.0f, s_pitch = 1.0f;
    bool s_loop = false;
    std::vector<const USoundWave*> waves;
    if (!ResolvePlayableWaves(Sound, s_vol, s_pitch, s_loop, waves)) return;
    for (const USoundWave* w : waves) {
        ooovio::AudioEngine::Get().PlaySound(
            w, Location, VolumeMultiplier * s_vol, PitchMultiplier * s_pitch,
            2400.0f, s_loop, true, 120.0f, StartTime);
    }
}

void UGameplayStatics::PlaySound2D(const UObject* WorldContextObject, USoundBase* Sound,
                                   float VolumeMultiplier, float PitchMultiplier, float StartTime) {
    (void)WorldContextObject;
    float s_vol = 1.0f, s_pitch = 1.0f;
    bool s_loop = false;
    std::vector<const USoundWave*> waves;
    if (!ResolvePlayableWaves(Sound, s_vol, s_pitch, s_loop, waves)) return;
    for (const USoundWave* w : waves) {
        ooovio::AudioEngine::Get().PlaySound(
            w, FVector::ZeroVector, VolumeMultiplier * s_vol, PitchMultiplier * s_pitch,
            2400.0f, s_loop, false, 120.0f, StartTime);
    }
}

UAudioComponent* UGameplayStatics::SpawnSoundAttached(USoundBase* Sound, USceneComponent* AttachToComponent,
                                                      FName AttachPointName, FVector Location,
                                                      int32 LocationType, bool bStopWhenAttachedToDestroyed,
                                                      float VolumeMultiplier, float PitchMultiplier, float StartTime) {
    (void)AttachPointName; (void)LocationType; (void)bStopWhenAttachedToDestroyed;
    if (!Sound) return nullptr;
    UObject* outer = AttachToComponent ? static_cast<UObject*>(AttachToComponent->GetOwner()) : nullptr;
    auto* ac = NewObject<UAudioComponent>(outer, TEXT("AttachedAudioComp"));
    if (AttachToComponent) {
        ac->SetupAttachment(AttachToComponent);
        ac->SetRelativeLocation(Location);
    } else {
        ac->SetWorldLocation(Location);
    }
    ac->SetSound(Sound);
    ac->SetVolumeMultiplier(VolumeMultiplier);
    ac->SetPitchMultiplier(PitchMultiplier);
    ac->Play(StartTime);
    return ac;
}

void UAudioComponent::Stop() {
    if (VoiceId.IsValid()) {
        ooovio::AudioEngine::Get().StopVoice(VoiceId);
        VoiceId = ooovio::Uuid7::Nil();
    }
}

bool UAudioComponent::IsPlaying() const {
    return VoiceId.IsValid() && ooovio::AudioEngine::Get().IsVoicePlaying(VoiceId);
}

void UAudioComponent::SetVolumeMultiplier(float NewVolumeMultiplier) {
    VolumeMultiplier = FMath::Max(0.0f, NewVolumeMultiplier);
    SyncVoiceState();
}

void UAudioComponent::SetPitchMultiplier(float NewPitchMultiplier) {
    PitchMultiplier = FMath::Clamp(NewPitchMultiplier, 0.05f, 8.0f);
    SyncVoiceState();
}

void UAudioComponent::SetAttenuationRadius(float NewAttenuationRadius) {
    AttenuationRadius = FMath::Max(1.0f, NewAttenuationRadius);
    SyncVoiceState();
}

void UAudioComponent::SetInnerRadius(float NewInnerRadius) {
    InnerRadius = FMath::Max(0.0f, NewInnerRadius);
    SyncVoiceState();
}

void UAudioComponent::SetLooping(bool bNewLooping) {
    bLooping = bNewLooping;
    SyncVoiceState();
}

void UAudioComponent::OnTransformChanged() {
    SyncVoiceState();
}

void UAudioComponent::SyncVoiceState() {
    if (!VoiceId.IsValid()) return;
    float base_vol = Sound ? Sound->VolumeMultiplier : 1.0f;
    float base_pitch = Sound ? Sound->PitchMultiplier : 1.0f;
    bool base_loop = Sound ? Sound->bLooping : false;
    ooovio::AudioEngine::Get().UpdateVoice(
        VoiceId,
        GetComponentLocation(),
        VolumeMultiplier * base_vol,
        PitchMultiplier * base_pitch,
        AttenuationRadius,
        bLooping || base_loop,
        bAllowSpatialization,
        InnerRadius);
}

// ============================================================================
// AudioDSPGraph
// ============================================================================
namespace ooovio {

Uuid7 AudioDSPGraph::AddOscillator(AudioOscillatorWaveform waveform, float frequency_hz, float amplitude) {
    AudioDSPNode node;
    node.node_id = Uuid7::New();
    node.type = AudioDSPNodeType::Oscillator;
    node.waveform = waveform;
    node.frequency_hz = frequency_hz;
    node.amplitude = amplitude;
    Uuid7 id = node.node_id;
    nodes_.emplace(id, std::move(node));
    return id;
}

Uuid7 AudioDSPGraph::AddBiquad(AudioBiquadMode mode, float cutoff_hz, float q_factor) {
    AudioDSPNode node;
    node.node_id = Uuid7::New();
    node.type = AudioDSPNodeType::Biquad;
    node.biquad_mode = mode;
    node.cutoff_hz = cutoff_hz;
    node.q_factor = std::max(0.05f, q_factor);
    node.coeffs_dirty = true;
    Uuid7 id = node.node_id;
    nodes_.emplace(id, std::move(node));
    return id;
}

Uuid7 AudioDSPGraph::AddGain(float gain) {
    AudioDSPNode node;
    node.node_id = Uuid7::New();
    node.type = AudioDSPNodeType::Gain;
    node.gain = gain;
    Uuid7 id = node.node_id;
    nodes_.emplace(id, std::move(node));
    return id;
}

Uuid7 AudioDSPGraph::AddDelay(float delay_ms, float feedback, float wet_mix) {
    AudioDSPNode node;
    node.node_id = Uuid7::New();
    node.type = AudioDSPNodeType::Delay;
    node.delay_ms = std::max(0.1f, delay_ms);
    node.feedback = FMath::Clamp(feedback, 0.0f, 0.98f);
    node.wet_mix = FMath::Clamp(wet_mix, 0.0f, 1.0f);
    Uuid7 id = node.node_id;
    nodes_.emplace(id, std::move(node));
    return id;
}

Uuid7 AudioDSPGraph::AddMixer() {
    AudioDSPNode node;
    node.node_id = Uuid7::New();
    node.type = AudioDSPNodeType::Mixer;
    Uuid7 id = node.node_id;
    nodes_.emplace(id, std::move(node));
    return id;
}

bool AudioDSPGraph::Connect(const Uuid7& source_id, const Uuid7& dest_id, float weight) {
    if (source_id == dest_id) return false;
    auto src_it = nodes_.find(source_id);
    auto dst_it = nodes_.find(dest_id);
    if (src_it == nodes_.end() || dst_it == nodes_.end()) return false;
    dst_it->second.inputs.push_back({source_id, weight});
    return true;
}

AudioDSPNode* AudioDSPGraph::FindNode(const Uuid7& node_id) {
    auto it = nodes_.find(node_id);
    return it != nodes_.end() ? &it->second : nullptr;
}

const AudioDSPNode* AudioDSPGraph::FindNode(const Uuid7& node_id) const {
    auto it = nodes_.find(node_id);
    return it != nodes_.end() ? &it->second : nullptr;
}

void AudioDSPGraph::ResetState() {
    for (auto& [id, node] : nodes_) {
        node.phase = 0.0;
        node.z1 = 0.0;
        node.z2 = 0.0;
        node.coeffs_dirty = true;
        std::fill(node.delay_buffer.begin(), node.delay_buffer.end(), 0.0f);
        node.delay_write_pos = 0;
    }
}

void AudioDSPGraph::UpdateBiquadCoefficients(AudioDSPNode& node, int sample_rate) {
    const double sr = static_cast<double>(std::max(8000, sample_rate));
    const double fc = FMath::Clamp(static_cast<double>(node.cutoff_hz), 10.0, sr * 0.48);
    const double q = std::max(0.05, static_cast<double>(node.q_factor));
    const double w0 = 2.0 * PI * fc / sr;
    const double cos_w0 = std::cos(w0);
    const double sin_w0 = std::sin(w0);
    const double alpha = sin_w0 / (2.0 * q);

    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a0 = 1.0, a1 = 0.0, a2 = 0.0;

    switch (node.biquad_mode) {
        case AudioBiquadMode::LowPass:
            b0 = (1.0 - cos_w0) * 0.5;
            b1 = 1.0 - cos_w0;
            b2 = (1.0 - cos_w0) * 0.5;
            a0 = 1.0 + alpha;
            a1 = -2.0 * cos_w0;
            a2 = 1.0 - alpha;
            break;
        case AudioBiquadMode::HighPass:
            b0 = (1.0 + cos_w0) * 0.5;
            b1 = -(1.0 + cos_w0);
            b2 = (1.0 + cos_w0) * 0.5;
            a0 = 1.0 + alpha;
            a1 = -2.0 * cos_w0;
            a2 = 1.0 - alpha;
            break;
        case AudioBiquadMode::BandPass:
            b0 = alpha;
            b1 = 0.0;
            b2 = -alpha;
            a0 = 1.0 + alpha;
            a1 = -2.0 * cos_w0;
            a2 = 1.0 - alpha;
            break;
    }

    const double inv_a0 = 1.0 / a0;
    node.b0 = b0 * inv_a0;
    node.b1 = b1 * inv_a0;
    node.b2 = b2 * inv_a0;
    node.a1 = a1 * inv_a0;
    node.a2 = a2 * inv_a0;
    node.cached_sample_rate = sample_rate;
    node.coeffs_dirty = false;
}

const std::vector<float>& AudioDSPGraph::EvaluateNode(const Uuid7& node_id, int frame_count, int sample_rate,
                                                      std::vector<Uuid7>& visiting) {
    static const std::vector<float> kEmpty;
    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) return kEmpty;

    AudioDSPNode& node = it->second;
    if (node.eval_generation == generation_) {
        return node.scratch_output;
    }

    // Cycle guard
    for (const auto& vid : visiting) {
        if (vid == node_id) {
            node.scratch_output.assign(static_cast<size_t>(frame_count), 0.0f);
            return node.scratch_output;
        }
    }
    visiting.push_back(node_id);

    node.scratch_output.assign(static_cast<size_t>(frame_count), 0.0f);

    // Sum all input connections first (for non-oscillator nodes)
    if (node.type != AudioDSPNodeType::Oscillator && !node.inputs.empty()) {
        // Copy connections list to avoid invalidation concerns
        for (const auto& conn : node.inputs) {
            const auto& src_buf = EvaluateNode(conn.source_id, frame_count, sample_rate, visiting);
            const size_t n = std::min(src_buf.size(), node.scratch_output.size());
            const float w = conn.weight;
            for (size_t i = 0; i < n; ++i) {
                node.scratch_output[i] += src_buf[i] * w;
            }
        }
    }

    switch (node.type) {
        case AudioDSPNodeType::Oscillator: {
            const double sr = static_cast<double>(std::max(8000, sample_rate));
            const double phase_inc = static_cast<double>(node.frequency_hz) / sr;
            const double amp = static_cast<double>(node.amplitude);
            for (int i = 0; i < frame_count; ++i) {
                double p = node.phase;
                double s = 0.0;
                switch (node.waveform) {
                    case AudioOscillatorWaveform::Sine:
                        s = std::sin(2.0 * PI * p);
                        break;
                    case AudioOscillatorWaveform::Square:
                        s = (p < 0.5) ? 1.0 : -1.0;
                        break;
                    case AudioOscillatorWaveform::Saw:
                        s = 2.0 * p - 1.0;
                        break;
                    case AudioOscillatorWaveform::Triangle:
                        s = (p < 0.5) ? (4.0 * p - 1.0) : (3.0 - 4.0 * p);
                        break;
                }
                node.scratch_output[static_cast<size_t>(i)] = static_cast<float>(s * amp);
                node.phase += phase_inc;
                if (node.phase >= 1.0) node.phase -= std::floor(node.phase);
            }
            break;
        }
        case AudioDSPNodeType::Biquad: {
            if (node.coeffs_dirty || node.cached_sample_rate != sample_rate) {
                UpdateBiquadCoefficients(node, sample_rate);
            }
            double z1 = node.z1;
            double z2 = node.z2;
            const double b0 = node.b0, b1 = node.b1, b2 = node.b2;
            const double a1 = node.a1, a2 = node.a2;
            for (int i = 0; i < frame_count; ++i) {
                const double x = static_cast<double>(node.scratch_output[static_cast<size_t>(i)]);
                const double y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                node.scratch_output[static_cast<size_t>(i)] = static_cast<float>(y);
            }
            node.z1 = z1;
            node.z2 = z2;
            break;
        }
        case AudioDSPNodeType::Gain: {
            const float g = node.gain;
            for (int i = 0; i < frame_count; ++i) {
                node.scratch_output[static_cast<size_t>(i)] *= g;
            }
            break;
        }
        case AudioDSPNodeType::Delay: {
            const size_t delay_samples = std::max<size_t>(
                1, static_cast<size_t>(std::round(static_cast<double>(node.delay_ms) * 0.001 * sample_rate)));
            if (node.delay_buffer.size() != delay_samples) {
                node.delay_buffer.assign(delay_samples, 0.0f);
                node.delay_write_pos = 0;
            }
            const float fb = node.feedback;
            const float wet = node.wet_mix;
            const float dry = 1.0f - wet;
            for (int i = 0; i < frame_count; ++i) {
                const float in_sample = node.scratch_output[static_cast<size_t>(i)];
                const float delayed = node.delay_buffer[node.delay_write_pos];
                node.delay_buffer[node.delay_write_pos] = in_sample + delayed * fb;
                node.delay_write_pos = (node.delay_write_pos + 1) % delay_samples;
                node.scratch_output[static_cast<size_t>(i)] = dry * in_sample + wet * delayed;
            }
            break;
        }
        case AudioDSPNodeType::Mixer:
            // Inputs already summed into scratch_output
            break;
    }

    visiting.pop_back();
    node.eval_generation = generation_;
    return node.scratch_output;
}

void AudioDSPGraph::ProcessMono(float* out_samples, int frame_count, int sample_rate) {
    if (!out_samples || frame_count <= 0) return;
    std::memset(out_samples, 0, static_cast<size_t>(frame_count) * sizeof(float));
    if (!output_node_id_.IsValid()) return;

    ++generation_;
    std::vector<Uuid7> visiting;
    const auto& out_buf = EvaluateNode(output_node_id_, frame_count, sample_rate, visiting);
    const size_t n = std::min(out_buf.size(), static_cast<size_t>(frame_count));
    if (n > 0) {
        std::memcpy(out_samples, out_buf.data(), n * sizeof(float));
    }
}

void AudioDSPGraph::ProcessStereo(float* out_interleaved, int frame_count, int sample_rate) {
    if (!out_interleaved || frame_count <= 0) return;
    std::vector<float> mono(static_cast<size_t>(frame_count), 0.0f);
    ProcessMono(mono.data(), frame_count, sample_rate);
    for (int i = 0; i < frame_count; ++i) {
        out_interleaved[i * 2 + 0] = mono[static_cast<size_t>(i)];
        out_interleaved[i * 2 + 1] = mono[static_cast<size_t>(i)];
    }
}

// ============================================================================
// AudioEngine
// ============================================================================
#if defined(__APPLE__)
namespace {
constexpr int kCoreAudioBufferCount = 3;
constexpr int kCoreAudioBufferFrames = 512;

static void CoreAudioOutputCallback(void* inUserData, AudioQueueRef inAQ, AudioQueueBufferRef inBuffer) {
    auto* engine = static_cast<AudioEngine*>(inUserData);
    if (!engine || !inBuffer) return;

    const int frame_count = static_cast<int>(inBuffer->mAudioDataBytesCapacity / (sizeof(float) * AudioEngine::kOutputChannels));
    float* out_samples = static_cast<float*>(inBuffer->mAudioData);
    FVector lpos, lright;
    engine->GetListenerTransform(lpos, lright);
    engine->MixBlock(out_samples, frame_count, lpos, lright);
    inBuffer->mAudioDataByteSize = static_cast<UInt32>(frame_count * AudioEngine::kOutputChannels * sizeof(float));
    AudioQueueEnqueueBuffer(inAQ, inBuffer, 0, nullptr);
}
} // namespace
#endif

AudioEngine& AudioEngine::Get() {
    static AudioEngine instance;
    return instance;
}

AudioEngine::AudioEngine() {
    capture_ring_.assign(kCaptureRingFrames * static_cast<size_t>(kOutputChannels), 0.0f);
}

AudioEngine::~AudioEngine() {
    StopOutputDevice();
}

Uuid7 AudioEngine::PlaySound(const USoundWave* sound,
                             const FVector& location,
                             float volume,
                             float pitch,
                             float attenuation_radius,
                             bool looping,
                             bool spatialized,
                             float inner_radius,
                             float start_time_seconds) {
    if (!sound) return Uuid7::Nil();
    const std::string sname = sound->GetName().IsEmpty() ? std::string("SoundWave") : sound->GetName().Std();

    std::shared_ptr<std::vector<float>> pcm = sound->PcmData;
    int32_t sr = std::max(8000, sound->SampleRate > 0 ? sound->SampleRate : kSampleRate);
    int32_t ch = (sound->NumChannels >= 2) ? 2 : 1;
    if (!pcm || pcm->empty()) {
        // Synthesize a deterministic short damped envelope for metadata-only compressed SoundWave cues
        uint32_t h = 2166136261u;
        for (char c : sname) { h ^= static_cast<uint8_t>(c); h *= 16777619u; }
        const float freq = 220.0f + static_cast<float>(h % 660u);
        const int frames = kSampleRate / 5; // 200 ms
        auto synth = std::make_shared<std::vector<float>>(static_cast<size_t>(frames), 0.0f);
        for (int i = 0; i < frames; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float env = std::exp(-t * 14.0f) * std::min(1.0f, t * 200.0f);
            (*synth)[static_cast<size_t>(i)] = 0.28f * env * std::sin(2.0f * 3.14159265f * freq * t);
        }
        pcm = std::move(synth);
        sr = kSampleRate;
        ch = 1;
    }

    AudioVoice v;
    v.voice_id = Uuid7::New();
    v.sound_name = sname;
    v.pcm_samples = std::move(pcm);
    v.source_sample_rate = sr;
    v.source_channels = ch;
    const size_t total_frames = v.pcm_samples->size() / static_cast<size_t>(v.source_channels);
    const double start_frame = std::max(0.0, static_cast<double>(start_time_seconds) * v.source_sample_rate);
    v.play_cursor = (total_frames > 0) ? std::min(start_frame, static_cast<double>(total_frames - 1)) : 0.0;
    v.location = location;
    v.volume = std::max(0.0f, volume);
    v.pitch = FMath::Clamp(pitch, 0.05f, 8.0f);
    v.inner_radius = std::max(0.0f, inner_radius);
    v.attenuation_radius = std::max(v.inner_radius + 1.0f, attenuation_radius);
    v.looping = looping;
    v.spatialized = spatialized;
    v.active = true;

    Uuid7 id = v.voice_id;
    AudioPlayedEvent ev{id, sname, location, v.volume, FPlatformTime::Seconds(), spatialized};
    std::lock_guard<std::mutex> lk(mutex_);
    voices_.emplace(id, std::move(v));
    if (played_events_.size() >= 128u) played_events_.erase(played_events_.begin());
    played_events_.push_back(std::move(ev));
    return id;
}

Uuid7 AudioEngine::PlayPCM2D(const std::vector<float>& pcm_samples,
                             int32_t sample_rate,
                             int32_t channels,
                             float volume,
                             float pitch,
                             bool looping) {
    if (pcm_samples.empty()) return Uuid7::Nil();
    AudioVoice v;
    v.voice_id = Uuid7::New();
    v.sound_name = "PCM2D";
    v.pcm_samples = std::make_shared<std::vector<float>>(pcm_samples);
    v.source_sample_rate = std::max(8000, sample_rate);
    v.source_channels = (channels >= 2) ? 2 : 1;
    v.volume = std::max(0.0f, volume);
    v.pitch = FMath::Clamp(pitch, 0.05f, 8.0f);
    v.looping = looping;
    v.spatialized = false;
    v.active = true;
    Uuid7 id = v.voice_id;
    AudioPlayedEvent ev{id, v.sound_name, FVector::ZeroVector, v.volume, FPlatformTime::Seconds(), false};
    std::lock_guard<std::mutex> lk(mutex_);
    voices_.emplace(id, std::move(v));
    if (played_events_.size() >= 128u) played_events_.erase(played_events_.begin());
    played_events_.push_back(std::move(ev));
    return id;
}

Uuid7 AudioEngine::PlayPCM3D(const std::vector<float>& pcm_samples,
                             int32_t sample_rate,
                             int32_t channels,
                             const FVector& location,
                             float volume,
                             float pitch,
                             float attenuation_radius,
                             bool looping) {
    if (pcm_samples.empty()) return Uuid7::Nil();
    AudioVoice v;
    v.voice_id = Uuid7::New();
    v.sound_name = "PCM3D";
    v.pcm_samples = std::make_shared<std::vector<float>>(pcm_samples);
    v.source_sample_rate = std::max(8000, sample_rate);
    v.source_channels = (channels >= 2) ? 2 : 1;
    v.location = location;
    v.volume = std::max(0.0f, volume);
    v.pitch = FMath::Clamp(pitch, 0.05f, 8.0f);
    v.attenuation_radius = std::max(101.0f, attenuation_radius);
    v.looping = looping;
    v.spatialized = true;
    v.active = true;
    Uuid7 id = v.voice_id;
    AudioPlayedEvent ev{id, v.sound_name, location, v.volume, FPlatformTime::Seconds(), true};
    std::lock_guard<std::mutex> lk(mutex_);
    voices_.emplace(id, std::move(v));
    if (played_events_.size() >= 128u) played_events_.erase(played_events_.begin());
    played_events_.push_back(std::move(ev));
    return id;
}

void AudioEngine::UpdateVoice(const Uuid7& voice_id,
                              const FVector& location,
                              float volume,
                              float pitch,
                              float attenuation_radius,
                              bool looping,
                              bool spatialized,
                              float inner_radius) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = voices_.find(voice_id);
    if (it == voices_.end()) return;
    it->second.location = location;
    it->second.volume = std::max(0.0f, volume);
    it->second.pitch = FMath::Clamp(pitch, 0.05f, 8.0f);
    it->second.inner_radius = std::max(0.0f, inner_radius);
    it->second.attenuation_radius = std::max(it->second.inner_radius + 1.0f, attenuation_radius);
    it->second.looping = looping;
    it->second.spatialized = spatialized;
}

void AudioEngine::StopVoice(const Uuid7& voice_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    voices_.erase(voice_id);
}

void AudioEngine::StopAll() {
    std::lock_guard<std::mutex> lk(mutex_);
    voices_.clear();
}

bool AudioEngine::IsVoicePlaying(const Uuid7& voice_id) const {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = voices_.find(voice_id);
    return it != voices_.end() && it->second.active;
}

size_t AudioEngine::ActiveVoiceCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return voices_.size();
}

void AudioEngine::SetMasterVolume(float volume) {
    std::lock_guard<std::mutex> lk(mutex_);
    master_volume_ = FMath::Clamp(volume, 0.0f, 4.0f);
}

float AudioEngine::GetMasterVolume() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return master_volume_;
}

void AudioEngine::SetListenerTransform(const FVector& listener_pos, const FVector& listener_right) {
    std::lock_guard<std::mutex> lk(mutex_);
    listener_pos_ = listener_pos;
    listener_right_ = listener_right.GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
}

void AudioEngine::GetListenerTransform(FVector& out_pos, FVector& out_right) const {
    std::lock_guard<std::mutex> lk(mutex_);
    out_pos = listener_pos_;
    out_right = listener_right_;
}

void AudioEngine::MixBlock(float* outStereoInterleaved, int frameCount, FVector listenerPos, FVector listenerRight) {
    if (!outStereoInterleaved || frameCount <= 0) return;
    std::memset(outStereoInterleaved, 0, static_cast<size_t>(frameCount * kOutputChannels) * sizeof(float));

    const FVector right_unit = listenerRight.GetSafeNormal(SMALL_NUMBER, FVector::RightVector);

    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<Uuid7> finished_voices;

    for (auto& [id, v] : voices_) {
        if (!v.active || !v.pcm_samples || v.pcm_samples->empty()) {
            finished_voices.push_back(id);
            continue;
        }

        const int32_t ch = v.source_channels;
        const size_t total_frames = v.pcm_samples->size() / static_cast<size_t>(ch);
        if (total_frames == 0) {
            finished_voices.push_back(id);
            continue;
        }

        float gain_l = 1.0f;
        float gain_r = 1.0f;

        if (v.spatialized) {
            const FVector to_src = v.location - listenerPos;
            const double dist = to_src.Size();
            float atten = 1.0f;
            if (dist >= static_cast<double>(v.attenuation_radius)) {
                atten = 0.0f;
            } else if (dist > static_cast<double>(v.inner_radius)) {
                const double span = std::max(1.0, static_cast<double>(v.attenuation_radius - v.inner_radius));
                const double t = (dist - static_cast<double>(v.inner_radius)) / span;
                const double falloff = 1.0 - t;
                atten = static_cast<float>(falloff * falloff);
            }

            // Constant-power stereo pan from listener's right axis
            double pan = 0.0;
            if (dist > 1e-4) {
                pan = FMath::Clamp(FVector::DotProduct(to_src / dist, right_unit), -1.0, 1.0);
            }
            const double angle = (pan + 1.0) * 0.25 * PI; // [0, pi/2]
            gain_l = static_cast<float>(std::cos(angle)) * atten;
            gain_r = static_cast<float>(std::sin(angle)) * atten;
        }

        const float voice_gain_l = gain_l * v.volume * master_volume_;
        const float voice_gain_r = gain_r * v.volume * master_volume_;
        const double step = (static_cast<double>(v.source_sample_rate) / static_cast<double>(kSampleRate)) *
                            static_cast<double>(v.pitch);
        const float* pcm = v.pcm_samples->data();

        if (hrtf_enabled_ && v.spatialized) {
            const FVector to_src = v.location - listenerPos;
            const double dist = to_src.Size();
            float atten = 1.0f;
            if (dist >= static_cast<double>(v.attenuation_radius)) {
                atten = 0.0f;
            } else if (dist > static_cast<double>(v.inner_radius)) {
                const double span = std::max(1.0, static_cast<double>(v.attenuation_radius - v.inner_radius));
                const double falloff = 1.0 - (dist - static_cast<double>(v.inner_radius)) / span;
                atten = static_cast<float>(falloff * falloff);
            }
            const FVector up_u = FVector::UpVector;
            const FVector fwd_u = FVector::CrossProduct(right_unit, up_u).GetSafeNormal(1e-6, FVector::ForwardVector);
            const FVector dir_u = (dist > 1e-4) ? (to_src / dist) : fwd_u;
            const float az = std::atan2(static_cast<float>(FVector::DotProduct(dir_u, right_unit)),
                                        static_cast<float>(FVector::DotProduct(dir_u, fwd_u)));
            const float el = std::asin(std::clamp(static_cast<float>(FVector::DotProduct(dir_u, up_u)), -1.0f, 1.0f));
            const float g_mono = atten * v.volume * master_volume_;

            constexpr int kHrtfChunk = 256;
            float mono_buf[kHrtfChunk];
            float bin_buf[kHrtfChunk * 2];
            int done = 0;
            while (done < frameCount) {
                const int n = std::min(frameCount - done, kHrtfChunk);
                int produced = 0;
                for (; produced < n; ++produced) {
                    if (v.play_cursor >= static_cast<double>(total_frames)) {
                        if (v.looping) {
                            v.play_cursor = std::fmod(v.play_cursor, static_cast<double>(total_frames));
                        } else {
                            v.active = false;
                            finished_voices.push_back(id);
                            break;
                        }
                    }
                    const size_t idx0 = static_cast<size_t>(v.play_cursor);
                    size_t idx1 = idx0 + 1;
                    if (idx1 >= total_frames) idx1 = v.looping ? 0 : (total_frames - 1);
                    const float frac = static_cast<float>(v.play_cursor - static_cast<double>(idx0));
                    float sm = 0.0f;
                    if (ch == 1) {
                        sm = pcm[idx0] * (1.0f - frac) + pcm[idx1] * frac;
                    } else {
                        const float sl = pcm[idx0 * 2 + 0] * (1.0f - frac) + pcm[idx1 * 2 + 0] * frac;
                        const float sr = pcm[idx0 * 2 + 1] * (1.0f - frac) + pcm[idx1 * 2 + 1] * frac;
                        sm = 0.5f * (sl + sr);
                    }
                    mono_buf[produced] = sm * g_mono;
                    v.play_cursor += step;
                }
                if (produced > 0) {
                    hrtf_spatializer_.ProcessMonoToBinaural(mono_buf, bin_buf, produced, az, el, kSampleRate);
                    for (int k = 0; k < produced * 2; ++k) {
                        outStereoInterleaved[(done * 2) + k] += bin_buf[k];
                    }
                }
                done += n;
                if (!v.active) break;
            }
            continue;
        }

        for (int i = 0; i < frameCount; ++i) {
            if (v.play_cursor >= static_cast<double>(total_frames)) {
                if (v.looping) {
                    v.play_cursor = std::fmod(v.play_cursor, static_cast<double>(total_frames));
                } else {
                    v.active = false;
                    finished_voices.push_back(id);
                    break;
                }
            }

            const size_t idx0 = static_cast<size_t>(v.play_cursor);
            size_t idx1 = idx0 + 1;
            if (idx1 >= total_frames) {
                idx1 = v.looping ? 0 : (total_frames - 1);
            }
            const float frac = static_cast<float>(v.play_cursor - static_cast<double>(idx0));

            float sample_l = 0.0f;
            float sample_r = 0.0f;
            if (ch == 1) {
                const float s = pcm[idx0] * (1.0f - frac) + pcm[idx1] * frac;
                sample_l = s;
                sample_r = s;
            } else {
                sample_l = pcm[idx0 * 2 + 0] * (1.0f - frac) + pcm[idx1 * 2 + 0] * frac;
                sample_r = pcm[idx0 * 2 + 1] * (1.0f - frac) + pcm[idx1 * 2 + 1] * frac;
            }

            outStereoInterleaved[i * 2 + 0] += sample_l * voice_gain_l;
            outStereoInterleaved[i * 2 + 1] += sample_r * voice_gain_r;
            v.play_cursor += step;
        }
    }

    for (const auto& fid : finished_voices) {
        voices_.erase(fid);
    }

    // Mix attached lock-free MetaSound DSP graphs using fixed stack scratch (zero audio-thread heap allocs!)
    if (!metasound_graphs_.empty()) {
        constexpr int kChunk = 256;
        float ms_scratch[kChunk * kOutputChannels];
        for (auto& [gid, graph] : metasound_graphs_) {
            if (!graph) continue;
            int off = 0;
            while (off < frameCount) {
                const int n = std::min(frameCount - off, kChunk);
                std::memset(ms_scratch, 0, static_cast<size_t>(n * kOutputChannels) * sizeof(float));
                graph->ProcessBlock(ms_scratch, n, kSampleRate);
                for (int i = 0; i < n * kOutputChannels; ++i) {
                    outStereoInterleaved[off * kOutputChannels + i] += ms_scratch[i] * master_volume_;
                }
                off += n;
            }
        }
    }

    // Apply lock-free partitioned FFT convolution reverb if an acoustic RIR is loaded
    if (conv_reverb_.HasImpulseResponse()) {
        conv_reverb_.ProcessStereoBlock(outStereoInterleaved, frameCount);
    }

    for (int i = 0; i < frameCount * kOutputChannels; ++i) {
        outStereoInterleaved[i] = SoftClip(outStereoInterleaved[i]);
    }

    // Mirror mixed output into the rolling 4-second stereo capture ring for agent verification
    if (capture_ring_.size() == kCaptureRingFrames * static_cast<size_t>(kOutputChannels)) {
        for (int i = 0; i < frameCount; ++i) {
            const size_t dst = capture_write_frame_ * static_cast<size_t>(kOutputChannels);
            capture_ring_[dst + 0] = outStereoInterleaved[i * 2 + 0];
            capture_ring_[dst + 1] = outStereoInterleaved[i * 2 + 1];
            capture_write_frame_ = (capture_write_frame_ + 1u) % kCaptureRingFrames;
        }
        capture_total_frames_written_ += static_cast<size_t>(frameCount);
    }
}

bool AudioEngine::WriteWavFile16Bit(const std::string& path, const float* interleaved,
                                    int frame_count, int sample_rate, int channels) {
    if (path.empty() || !interleaved || frame_count <= 0 || sample_rate <= 0 || channels <= 0) return false;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    const uint32_t data_bytes = static_cast<uint32_t>(frame_count * channels * 2);
    const uint32_t riff_size = 36u + data_bytes;
    const uint16_t audio_fmt = 1u; // PCM
    const uint16_t num_ch = static_cast<uint16_t>(channels);
    const uint32_t sr = static_cast<uint32_t>(sample_rate);
    const uint32_t byte_rate = sr * static_cast<uint32_t>(num_ch) * 2u;
    const uint16_t block_align = static_cast<uint16_t>(num_ch * 2u);
    const uint16_t bps = 16u;
    auto w16 = [&](uint16_t v) { uint8_t b[2] = {uint8_t(v & 0xFFu), uint8_t((v >> 8) & 0xFFu)}; out.write(reinterpret_cast<const char*>(b), 2); };
    auto w32 = [&](uint32_t v) { uint8_t b[4] = {uint8_t(v & 0xFFu), uint8_t((v >> 8) & 0xFFu), uint8_t((v >> 16) & 0xFFu), uint8_t((v >> 24) & 0xFFu)}; out.write(reinterpret_cast<const char*>(b), 4); };
    out.write("RIFF", 4); w32(riff_size); out.write("WAVE", 4);
    out.write("fmt ", 4); w32(16u); w16(audio_fmt); w16(num_ch); w32(sr); w32(byte_rate); w16(block_align); w16(bps);
    out.write("data", 4); w32(data_bytes);
    std::vector<int16_t> pcm16(static_cast<size_t>(frame_count) * static_cast<size_t>(channels));
    for (size_t i = 0; i < pcm16.size(); ++i) {
        const float s = std::clamp(interleaved[i], -1.0f, 1.0f);
        pcm16[i] = static_cast<int16_t>(std::lrint(s * 32767.0f));
    }
    out.write(reinterpret_cast<const char*>(pcm16.data()), static_cast<std::streamsize>(data_bytes));
    return out.good();
}

std::vector<AudioPlayedEvent> AudioEngine::GetRecentPlayedEvents() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return played_events_;
}

bool AudioEngine::CaptureAndAnalyze(int duration_ms, const std::string& wav_out_path, AudioCaptureMetrics& out_metrics) {
    out_metrics = {};
    out_metrics.sample_rate = kSampleRate;
    out_metrics.channels = kOutputChannels;
    const int clamped_ms = std::clamp(duration_ms, 50, 4000);
    const int frames = (clamped_ms * kSampleRate) / 1000;
    out_metrics.frame_count = frames;

    FVector lpos, lright;
    int active_before = 0;
    bool has_live_sources = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        lpos = listener_pos_;
        lright = listener_right_;
        active_before = static_cast<int>(voices_.size());
        has_live_sources = (!voices_.empty() || !metasound_graphs_.empty());
    }
    out_metrics.active_voices = active_before;

    std::vector<float> buf(static_cast<size_t>(frames) * static_cast<size_t>(kOutputChannels), 0.0f);
    if (has_live_sources) {
        // Render live active voices & MetaSound graphs directly in headless-safe 512-frame chunks
        int off = 0;
        while (off < frames) {
            const int n = std::min(frames - off, 512);
            MixBlock(buf.data() + static_cast<size_t>(off) * static_cast<size_t>(kOutputChannels), n, lpos, lright);
            off += n;
        }
    } else {
        // Read most recent mixed audio from rolling 4-second capture ring
        std::lock_guard<std::mutex> lk(mutex_);
        const size_t avail = std::min(capture_total_frames_written_, kCaptureRingFrames);
        const size_t take = std::min(avail, static_cast<size_t>(frames));
        if (take > 0 && capture_ring_.size() == kCaptureRingFrames * static_cast<size_t>(kOutputChannels)) {
            const size_t start = (capture_write_frame_ + kCaptureRingFrames - take) % kCaptureRingFrames;
            for (size_t i = 0; i < take; ++i) {
                const size_t src = ((start + i) % kCaptureRingFrames) * static_cast<size_t>(kOutputChannels);
                buf[i * 2 + 0] = capture_ring_[src + 0];
                buf[i * 2 + 1] = capture_ring_[src + 1];
            }
        }
    }

    double sum_sq_l = 0.0, sum_sq_r = 0.0;
    float peak_l = 0.0f, peak_r = 0.0f;
    for (int i = 0; i < frames; ++i) {
        const float l = buf[static_cast<size_t>(i) * 2u + 0u];
        const float r = buf[static_cast<size_t>(i) * 2u + 1u];
        sum_sq_l += static_cast<double>(l) * static_cast<double>(l);
        sum_sq_r += static_cast<double>(r) * static_cast<double>(r);
        peak_l = std::max(peak_l, std::fabs(l));
        peak_r = std::max(peak_r, std::fabs(r));
    }
    out_metrics.rms_l = static_cast<float>(std::sqrt(sum_sq_l / static_cast<double>(std::max(1, frames))));
    out_metrics.rms_r = static_cast<float>(std::sqrt(sum_sq_r / static_cast<double>(std::max(1, frames))));
    out_metrics.peak_l = peak_l;
    out_metrics.peak_r = peak_r;

    // Estimate dominant frequency via zero-crossing rate over the loudest 1024-frame window
    if (frames >= 1024 && (peak_l > 1e-4f || peak_r > 1e-4f)) {
        int best_start = 0;
        double best_energy = -1.0;
        for (int s = 0; s + 1024 <= frames; s += 256) {
            double e = 0.0;
            for (int k = 0; k < 1024; ++k) {
                const float m = 0.5f * (buf[static_cast<size_t>(s + k) * 2u] + buf[static_cast<size_t>(s + k) * 2u + 1u]);
                e += static_cast<double>(m) * static_cast<double>(m);
            }
            if (e > best_energy) { best_energy = e; best_start = s; }
        }
        int crossings = 0;
        float prev = 0.5f * (buf[static_cast<size_t>(best_start) * 2u] + buf[static_cast<size_t>(best_start) * 2u + 1u]);
        for (int k = 1; k < 1024; ++k) {
            const float cur = 0.5f * (buf[static_cast<size_t>(best_start + k) * 2u] + buf[static_cast<size_t>(best_start + k) * 2u + 1u]);
            if ((prev <= 0.0f && cur > 0.0f) || (prev >= 0.0f && cur < 0.0f)) ++crossings;
            prev = cur;
        }
        out_metrics.dominant_freq_hz = (static_cast<float>(crossings) * 0.5f) *
                                       (static_cast<float>(kSampleRate) / 1024.0f);
    }

    out_metrics.recent_events = GetRecentPlayedEvents();
    if (!wav_out_path.empty()) {
        if (!WriteWavFile16Bit(wav_out_path, buf.data(), frames, kSampleRate, kOutputChannels)) {
            return false;
        }
    }
    return true;
}

std::vector<FVioAudioBackendInfo> AudioEngine::QueryAvailableBackends() {
    std::vector<FVioAudioBackendInfo> out;
    out.push_back({EVioAudioBackend::Null, "Null (Deterministic Headless)", kSampleRate, kOutputChannels, true});
#if defined(__APPLE__)
    out.push_back({EVioAudioBackend::CoreAudio, "CoreAudio AudioQueue", kSampleRate, kOutputChannels, true});
    out.push_back({EVioAudioBackend::WASAPI, "WASAPI (Windows)", kSampleRate, kOutputChannels, false});
    out.push_back({EVioAudioBackend::PipeWireALSA, "PipeWire/ALSA (Linux)", kSampleRate, kOutputChannels, false});
#elif defined(_WIN32)
    out.push_back({EVioAudioBackend::CoreAudio, "CoreAudio (macOS)", kSampleRate, kOutputChannels, false});
    out.push_back({EVioAudioBackend::WASAPI, "WASAPI", kSampleRate, kOutputChannels, true});
    out.push_back({EVioAudioBackend::PipeWireALSA, "PipeWire/ALSA (Linux)", kSampleRate, kOutputChannels, false});
#else
    out.push_back({EVioAudioBackend::CoreAudio, "CoreAudio (macOS)", kSampleRate, kOutputChannels, false});
    out.push_back({EVioAudioBackend::WASAPI, "WASAPI (Windows)", kSampleRate, kOutputChannels, false});
    bool linux_audio_lib = false;
#if defined(__linux__)
    if (void* pa = dlopen("libpulse-simple.so.0", RTLD_LAZY | RTLD_LOCAL)) {
        dlclose(pa);
        linux_audio_lib = true;
    } else if (void* alsa = dlopen("libasound.so.2", RTLD_LAZY | RTLD_LOCAL)) {
        dlclose(alsa);
        linux_audio_lib = true;
    }
#endif
    out.push_back({EVioAudioBackend::PipeWireALSA, "PipeWire/PulseAudio/ALSA", kSampleRate, kOutputChannels, linux_audio_lib});
#endif
    return out;
}

bool AudioEngine::SelectBackend(EVioAudioBackend backend) {
    for (const auto& info : QueryAvailableBackends()) {
        if (info.backend == backend && info.available) {
            std::lock_guard<std::mutex> lk(mutex_);
            active_backend_ = backend;
            return true;
        }
    }
    return false;
}

EVioAudioBackend AudioEngine::GetActiveBackend() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return active_backend_;
}

Uuid7 AudioEngine::AttachMetaSoundGraph(std::shared_ptr<FVioMetaSoundGraph> graph) {
    if (!graph) return Uuid7::Nil();
    const Uuid7 id = graph->GetGraphId();
    std::lock_guard<std::mutex> lk(mutex_);
    metasound_graphs_[id] = std::move(graph);
    return id;
}

bool AudioEngine::DetachMetaSoundGraph(const Uuid7& graph_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    return metasound_graphs_.erase(graph_id) > 0;
}

size_t AudioEngine::AttachedMetaSoundCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return metasound_graphs_.size();
}

void AudioEngine::SetHrtfEnabled(bool enabled) {
    std::lock_guard<std::mutex> lk(mutex_);
    hrtf_enabled_ = enabled;
    if (!enabled) hrtf_spatializer_.Reset();
}

bool AudioEngine::IsHrtfEnabled() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return hrtf_enabled_;
}

bool AudioEngine::SetAcousticRir(const std::vector<float>& rir_l,
                                 const std::vector<float>& rir_r,
                                 float wet_mix) {
    std::lock_guard<std::mutex> lk(mutex_);
    conv_reverb_.SetWetMix(wet_mix);
    return conv_reverb_.LoadImpulseResponse(rir_l, rir_r);
}

void AudioEngine::ClearAcousticRir() {
    std::lock_guard<std::mutex> lk(mutex_);
    conv_reverb_.LoadImpulseResponse({}, {});
}

void AudioEngine::ApplyAcousticTraceResult(const Uuid7& voice_id,
                                           const FVioAcousticTraceResult& res,
                                           float wet_mix) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = voices_.find(voice_id);
    if (it != voices_.end()) {
        it->second.volume *= std::clamp(1.0f - 0.65f * res.direct_occlusion, 0.15f, 1.0f);
    }
    if (!res.rir_l.empty()) {
        conv_reverb_.SetWetMix(wet_mix);
        conv_reverb_.LoadImpulseResponse(res.rir_l, res.rir_r);
    }
}

#if defined(_WIN32)
namespace {
struct WasapiOutputState {
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> init_done{false};
    std::atomic<bool> init_ok{false};
    HANDLE wake_event = nullptr;
    HANDLE stop_event = nullptr;
    std::thread render_thread;
};

static void WasapiRenderThreadProc(AudioEngine* engine, WasapiOutputState* st) {
    HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool com_uninit = (com_hr == S_OK || com_hr == S_FALSE);

    Microsoft::WRL::ComPtr<IMMDeviceEnumerator> enumerator;
    Microsoft::WRL::ComPtr<IMMDevice> device;
    Microsoft::WRL::ComPtr<IAudioClient> client;
    Microsoft::WRL::ComPtr<IAudioRenderClient> render;

    WAVEFORMATEX* mix_fmt = nullptr;
    UINT32 buffer_frames = 0;

    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  IID_PPV_ARGS(&enumerator));
    if (SUCCEEDED(hr)) {
        hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
    }
    if (SUCCEEDED(hr)) {
        hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                              reinterpret_cast<void**>(client.GetAddressOf()));
    }
    if (SUCCEEDED(hr)) {
        hr = client->GetMixFormat(&mix_fmt);
    }

    WAVEFORMATEX desired{};
    desired.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
    desired.nChannels = static_cast<WORD>(AudioEngine::kOutputChannels);
    desired.nSamplesPerSec = static_cast<DWORD>(AudioEngine::kSampleRate);
    desired.wBitsPerSample = 32;
    desired.nBlockAlign = desired.nChannels * (desired.wBitsPerSample / 8);
    desired.nAvgBytesPerSec = desired.nSamplesPerSec * desired.nBlockAlign;
    desired.cbSize = 0;

    if (SUCCEEDED(hr)) {
        // 30 ms shared-mode event-driven buffer with automatic PCM conversion to device mix rate
        const REFERENCE_TIME buf_dur = 300000; // 30 ms in 100-ns units
        const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                            AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, buf_dur, 0, &desired, nullptr);
        if (FAILED(hr) && mix_fmt) {
            hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                                    buf_dur, 0, mix_fmt, nullptr);
        }
    }
    if (mix_fmt) {
        CoTaskMemFree(mix_fmt);
        mix_fmt = nullptr;
    }

    if (SUCCEEDED(hr)) {
        hr = client->SetEventHandle(st->wake_event);
    }
    if (SUCCEEDED(hr)) {
        hr = client->GetBufferSize(&buffer_frames);
    }
    if (SUCCEEDED(hr)) {
        hr = client->GetService(IID_PPV_ARGS(&render));
    }
    if (SUCCEEDED(hr)) {
        // Prime buffer with silence before starting
        BYTE* p_data = nullptr;
        if (SUCCEEDED(render->GetBuffer(buffer_frames, &p_data)) && p_data) {
            std::memset(p_data, 0, static_cast<size_t>(buffer_frames) * AudioEngine::kOutputChannels * sizeof(float));
            render->ReleaseBuffer(buffer_frames, 0);
        }
        hr = client->Start();
    }

    if (FAILED(hr)) {
        st->init_ok.store(false, std::memory_order_release);
        st->init_done.store(true, std::memory_order_release);
        if (com_uninit) CoUninitialize();
        return;
    }

    st->init_ok.store(true, std::memory_order_release);
    st->init_done.store(true, std::memory_order_release);

    HANDLE waits[2] = {st->stop_event, st->wake_event};
    while (!st->stop_requested.load(std::memory_order_acquire)) {
        DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 200);
        if (wr == WAIT_OBJECT_0) break;
        if (wr != WAIT_OBJECT_0 + 1) continue;

        UINT32 padding = 0;
        if (FAILED(client->GetCurrentPadding(&padding))) break;
        if (buffer_frames <= padding) continue;
        UINT32 avail = buffer_frames - padding;
        BYTE* p_data = nullptr;
        if (SUCCEEDED(render->GetBuffer(avail, &p_data)) && p_data) {
            FVector lpos, lright;
            engine->GetListenerTransform(lpos, lright);
            engine->MixBlock(reinterpret_cast<float*>(p_data), static_cast<int>(avail), lpos, lright);
            render->ReleaseBuffer(avail, 0);
        }
    }

    client->Stop();
    if (com_uninit) CoUninitialize();
}
} // namespace
#elif defined(__linux__)
namespace {

// Self-contained PulseAudio / PipeWire (pipewire-pulse) simple API ABI (dlopen, zero -dev header deps)
struct VioPaSampleSpec {
    int32_t format;   // PA_SAMPLE_FLOAT32LE = 5
    uint32_t rate;    // 48000
    uint8_t channels; // 2
};

struct VioPaBufferAttr {
    uint32_t maxlength;
    uint32_t tlength;
    uint32_t prebuf;
    uint32_t minreq;
    uint32_t fragsize;
};

struct LinuxAudioOutputState {
    enum class Mode : uint8_t { None = 0, PulseSimple = 1, Alsa = 2 };

    std::atomic<bool> stop_requested{false};
    std::atomic<bool> init_done{false};
    std::atomic<bool> init_ok{false};
    Mode mode = Mode::None;

    void* dl_handle = nullptr;
    void* pa_stream = nullptr;
    void* alsa_pcm = nullptr;

    // PulseAudio / PipeWire-Pulse function pointers
    void* (*pa_simple_new)(const char*, const char*, int, const char*, const char*,
                           const VioPaSampleSpec*, const void*, const VioPaBufferAttr*, int*) = nullptr;
    int   (*pa_simple_write)(void*, const void*, size_t, int*) = nullptr;
    int   (*pa_simple_drain)(void*, int*) = nullptr;
    void  (*pa_simple_free)(void*) = nullptr;

    // ALSA fallback function pointers
    int      (*snd_pcm_open)(void**, const char*, int, int) = nullptr;
    int      (*snd_pcm_set_params)(void*, int, int, unsigned int, unsigned int, int, unsigned int) = nullptr;
    intptr_t (*snd_pcm_writei)(void*, const void*, uintptr_t) = nullptr;
    int      (*snd_pcm_recover)(void*, int, int) = nullptr;
    int      (*snd_pcm_close)(void*) = nullptr;

    std::thread render_thread;
};

static bool TryInitLinuxPulseSimple(LinuxAudioOutputState* st) {
    void* lib = dlopen("libpulse-simple.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    st->pa_simple_new = reinterpret_cast<decltype(st->pa_simple_new)>(dlsym(lib, "pa_simple_new"));
    st->pa_simple_write = reinterpret_cast<decltype(st->pa_simple_write)>(dlsym(lib, "pa_simple_write"));
    st->pa_simple_drain = reinterpret_cast<decltype(st->pa_simple_drain)>(dlsym(lib, "pa_simple_drain"));
    st->pa_simple_free = reinterpret_cast<decltype(st->pa_simple_free)>(dlsym(lib, "pa_simple_free"));
    if (!st->pa_simple_new || !st->pa_simple_write || !st->pa_simple_free) {
        dlclose(lib);
        return false;
    }

    VioPaSampleSpec ss{};
    ss.format = 5; // PA_SAMPLE_FLOAT32LE
    ss.rate = static_cast<uint32_t>(AudioEngine::kSampleRate);
    ss.channels = static_cast<uint8_t>(AudioEngine::kOutputChannels);

    constexpr uint32_t kFrameBytes = static_cast<uint32_t>(AudioEngine::kOutputChannels * sizeof(float));
    VioPaBufferAttr attr{};
    attr.maxlength = ~0u;
    attr.tlength = 1024u * kFrameBytes;
    attr.prebuf = ~0u;
    attr.minreq = 512u * kFrameBytes;
    attr.fragsize = ~0u;

    int pa_err = 0;
    void* stream = st->pa_simple_new(
        nullptr, "ooo-engine", 1 /* PA_STREAM_PLAYBACK */, nullptr, "Game Audio",
        &ss, nullptr, &attr, &pa_err);
    if (!stream) {
        dlclose(lib);
        return false;
    }

    st->dl_handle = lib;
    st->pa_stream = stream;
    st->mode = LinuxAudioOutputState::Mode::PulseSimple;
    return true;
}

static bool TryInitLinuxAlsa(LinuxAudioOutputState* st) {
    void* lib = dlopen("libasound.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    st->snd_pcm_open = reinterpret_cast<decltype(st->snd_pcm_open)>(dlsym(lib, "snd_pcm_open"));
    st->snd_pcm_set_params = reinterpret_cast<decltype(st->snd_pcm_set_params)>(dlsym(lib, "snd_pcm_set_params"));
    st->snd_pcm_writei = reinterpret_cast<decltype(st->snd_pcm_writei)>(dlsym(lib, "snd_pcm_writei"));
    st->snd_pcm_recover = reinterpret_cast<decltype(st->snd_pcm_recover)>(dlsym(lib, "snd_pcm_recover"));
    st->snd_pcm_close = reinterpret_cast<decltype(st->snd_pcm_close)>(dlsym(lib, "snd_pcm_close"));
    if (!st->snd_pcm_open || !st->snd_pcm_set_params || !st->snd_pcm_writei || !st->snd_pcm_close) {
        dlclose(lib);
        return false;
    }

    void* pcm = nullptr;
    if (st->snd_pcm_open(&pcm, "default", 0 /* SND_PCM_STREAM_PLAYBACK */, 0) < 0 || !pcm) {
        dlclose(lib);
        return false;
    }
    // SND_PCM_FORMAT_FLOAT_LE = 14, SND_PCM_ACCESS_RW_INTERLEAVED = 3, 30 ms latency
    if (st->snd_pcm_set_params(pcm, 14, 3,
                               static_cast<unsigned int>(AudioEngine::kOutputChannels),
                               static_cast<unsigned int>(AudioEngine::kSampleRate),
                               1, 30000u) < 0) {
        st->snd_pcm_close(pcm);
        dlclose(lib);
        return false;
    }

    st->dl_handle = lib;
    st->alsa_pcm = pcm;
    st->mode = LinuxAudioOutputState::Mode::Alsa;
    return true;
}

static void LinuxAudioRenderThreadProc(AudioEngine* engine, LinuxAudioOutputState* st) {
    const bool ready = TryInitLinuxPulseSimple(st) || TryInitLinuxAlsa(st);
    st->init_ok.store(ready, std::memory_order_release);
    st->init_done.store(true, std::memory_order_release);
    if (!ready) return;

    constexpr int kBlockFrames = 512;
    std::vector<float> block(static_cast<size_t>(kBlockFrames * AudioEngine::kOutputChannels), 0.0f);

    while (!st->stop_requested.load(std::memory_order_acquire)) {
        FVector lpos, lright;
        engine->GetListenerTransform(lpos, lright);
        engine->MixBlock(block.data(), kBlockFrames, lpos, lright);

        if (st->mode == LinuxAudioOutputState::Mode::PulseSimple) {
            int pa_err = 0;
            if (st->pa_simple_write(st->pa_stream, block.data(),
                                    block.size() * sizeof(float), &pa_err) < 0) {
                break;
            }
        } else if (st->mode == LinuxAudioOutputState::Mode::Alsa) {
            intptr_t written = st->snd_pcm_writei(st->alsa_pcm, block.data(),
                                                  static_cast<uintptr_t>(kBlockFrames));
            if (written < 0 && st->snd_pcm_recover) {
                written = st->snd_pcm_recover(st->alsa_pcm, static_cast<int>(written), 1);
            }
            if (written < 0) {
                break;
            }
        }
    }

    if (st->mode == LinuxAudioOutputState::Mode::PulseSimple && st->pa_stream) {
        if (st->pa_simple_drain) {
            int err = 0;
            st->pa_simple_drain(st->pa_stream, &err);
        }
        st->pa_simple_free(st->pa_stream);
        st->pa_stream = nullptr;
    } else if (st->mode == LinuxAudioOutputState::Mode::Alsa && st->alsa_pcm) {
        st->snd_pcm_close(st->alsa_pcm);
        st->alsa_pcm = nullptr;
    }
    if (st->dl_handle) {
        dlclose(st->dl_handle);
        st->dl_handle = nullptr;
    }
}

} // namespace
#endif

bool AudioEngine::StartOutputDevice() {
#if defined(__APPLE__)
    std::lock_guard<std::mutex> lk(mutex_);
    if (output_running_) return true;

    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate = static_cast<Float64>(kSampleRate);
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mBitsPerChannel = 32;
    fmt.mChannelsPerFrame = kOutputChannels;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerFrame = sizeof(float) * kOutputChannels;
    fmt.mBytesPerPacket = fmt.mBytesPerFrame;

    AudioQueueRef queue = nullptr;
    OSStatus status = AudioQueueNewOutput(&fmt, CoreAudioOutputCallback, this, nullptr, nullptr, 0, &queue);
    if (status != noErr || !queue) return false;

    const UInt32 buf_bytes = static_cast<UInt32>(kCoreAudioBufferFrames * kOutputChannels * sizeof(float));
    for (int i = 0; i < kCoreAudioBufferCount; ++i) {
        AudioQueueBufferRef buf = nullptr;
        if (AudioQueueAllocateBuffer(queue, buf_bytes, &buf) != noErr || !buf) {
            AudioQueueDispose(queue, true);
            return false;
        }
        std::memset(buf->mAudioData, 0, buf_bytes);
        buf->mAudioDataByteSize = buf_bytes;
        AudioQueueEnqueueBuffer(queue, buf, 0, nullptr);
    }

    status = AudioQueueStart(queue, nullptr);
    if (status != noErr) {
        AudioQueueDispose(queue, true);
        return false;
    }

    platform_audio_queue_ = static_cast<void*>(queue);
    output_running_ = true;
    return true;
#elif defined(_WIN32)
    std::lock_guard<std::mutex> lk(mutex_);
    if (output_running_) return true;
    auto* st = new WasapiOutputState();
    st->wake_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    st->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!st->wake_event || !st->stop_event) {
        if (st->wake_event) CloseHandle(st->wake_event);
        if (st->stop_event) CloseHandle(st->stop_event);
        delete st;
        return false;
    }
    st->render_thread = std::thread(WasapiRenderThreadProc, this, st);
    while (!st->init_done.load(std::memory_order_acquire)) {
        Sleep(1);
    }
    if (!st->init_ok.load(std::memory_order_acquire)) {
        if (st->render_thread.joinable()) st->render_thread.join();
        CloseHandle(st->wake_event);
        CloseHandle(st->stop_event);
        delete st;
        return false;
    }
    platform_audio_queue_ = static_cast<void*>(st);
    active_backend_ = EVioAudioBackend::WASAPI;
    output_running_ = true;
    return true;
#elif defined(__linux__)
    std::lock_guard<std::mutex> lk(mutex_);
    if (output_running_) return true;
    auto* st = new LinuxAudioOutputState();
    st->render_thread = std::thread(LinuxAudioRenderThreadProc, this, st);
    while (!st->init_done.load(std::memory_order_acquire)) {
        usleep(1000);
    }
    if (!st->init_ok.load(std::memory_order_acquire)) {
        if (st->render_thread.joinable()) st->render_thread.join();
        delete st;
        return false;
    }
    platform_audio_queue_ = static_cast<void*>(st);
    active_backend_ = EVioAudioBackend::PipeWireALSA;
    output_running_ = true;
    return true;
#else
    return false;
#endif
}

void AudioEngine::StopOutputDevice() {
#if defined(__APPLE__)
    AudioQueueRef queue = nullptr;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!output_running_ || !platform_audio_queue_) return;
        queue = static_cast<AudioQueueRef>(platform_audio_queue_);
        platform_audio_queue_ = nullptr;
        output_running_ = false;
    }
    AudioQueueStop(queue, true);
    AudioQueueDispose(queue, true);
#elif defined(_WIN32)
    WasapiOutputState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!output_running_ || !platform_audio_queue_) return;
        st = static_cast<WasapiOutputState*>(platform_audio_queue_);
        platform_audio_queue_ = nullptr;
        output_running_ = false;
    }
    st->stop_requested.store(true, std::memory_order_release);
    if (st->stop_event) SetEvent(st->stop_event);
    if (st->render_thread.joinable()) st->render_thread.join();
    if (st->wake_event) CloseHandle(st->wake_event);
    if (st->stop_event) CloseHandle(st->stop_event);
    delete st;
#elif defined(__linux__)
    LinuxAudioOutputState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!output_running_ || !platform_audio_queue_) return;
        st = static_cast<LinuxAudioOutputState*>(platform_audio_queue_);
        platform_audio_queue_ = nullptr;
        output_running_ = false;
    }
    st->stop_requested.store(true, std::memory_order_release);
    if (st->render_thread.joinable()) st->render_thread.join();
    delete st;
#else
    output_running_ = false;
#endif
}

bool AudioEngine::IsOutputDeviceRunning() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return output_running_;
}

// ============================================================================
// FVioStreamingAudioSource (64 KB Chunked Ring-Buffered Audio Streamer)
// ============================================================================
namespace {
static uint16_t ReadU16LEAudio(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
static uint32_t ReadU32LEAudio(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
static constexpr int kImaIndexTable[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8
};
static constexpr int kImaStepTable[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
    253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
    3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
    11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};
static int16_t DecodeImaNibble(uint8_t nibble, int& predictor, int& step_index) {
    int step = kImaStepTable[std::clamp(step_index, 0, 88)];
    int diff = step >> 3;
    if (nibble & 1) diff += step >> 2;
    if (nibble & 2) diff += step >> 1;
    if (nibble & 4) diff += step;
    if (nibble & 8) predictor -= diff; else predictor += diff;
    predictor = std::clamp(predictor, -32768, 32767);
    step_index = std::clamp(step_index + kImaIndexTable[nibble & 15], 0, 88);
    return static_cast<int16_t>(predictor);
}
} // namespace

FVioStreamingAudioSource::FVioStreamingAudioSource() : stream_id_(Uuid7::New()) {}
FVioStreamingAudioSource::~FVioStreamingAudioSource() { Close(); }

void FVioStreamingAudioSource::Close() {
    is_open_ = false;
    from_file_ = false;
    file_path_.clear();
    mem_source_.clear();
    chunk_ring_.clear();
    decoded_fifo_.clear();
    fifo_read_pos_ = 0;
    codec_ = EStreamingAudioCodec::Unknown;
    read_cursor_bytes_ = 0;
    current_frame_ = 0;
}

size_t FVioStreamingAudioSource::ReadSourceBytes(uint64_t offset, uint8_t* dst, size_t count) {
    if (!dst || count == 0 || offset >= file_size_bytes_) return 0;
    size_t avail = static_cast<size_t>(std::min<uint64_t>(count, file_size_bytes_ - offset));
    if (from_file_) {
        std::FILE* f = std::fopen(file_path_.c_str(), "rb");
        if (!f) return 0;
        std::fseek(f, static_cast<long>(offset), SEEK_SET);
        size_t got = std::fread(dst, 1, avail, f);
        std::fclose(f);
        return got;
    } else {
        std::memcpy(dst, mem_source_.data() + offset, avail);
        return avail;
    }
}

bool FVioStreamingAudioSource::OpenFile(const std::string& file_path) {
    Close();
    std::FILE* f = std::fopen(file_path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fclose(f);
    if (sz <= 16) return false;
    file_path_ = file_path;
    from_file_ = true;
    file_size_bytes_ = static_cast<uint64_t>(sz);
    return ParseHeader();
}

bool FVioStreamingAudioSource::OpenMemory(const uint8_t* data, size_t size) {
    Close();
    if (!data || size <= 16) return false;
    mem_source_.assign(data, data + size);
    from_file_ = false;
    file_size_bytes_ = static_cast<uint64_t>(size);
    return ParseHeader();
}

bool FVioStreamingAudioSource::ParseHeader() {
    uint8_t hdr[4096];
    size_t got = ReadSourceBytes(0, hdr, std::min<size_t>(sizeof(hdr), static_cast<size_t>(file_size_bytes_)));
    if (got < 16) return false;

    // 1. RIFF/WAVE header
    if (std::memcmp(hdr, "RIFF", 4) == 0 && std::memcmp(hdr + 8, "WAVE", 4) == 0) {
        size_t pos = 12;
        uint16_t audio_fmt = 1;
        bool found_fmt = false, found_data = false;
        while (pos + 8 <= got) {
            uint32_t csz = ReadU32LEAudio(hdr + pos + 4);
            if (std::memcmp(hdr + pos, "fmt ", 4) == 0 && pos + 8 + 16 <= got) {
                audio_fmt = ReadU16LEAudio(hdr + pos + 8);
                channels_ = std::clamp<int32_t>(ReadU16LEAudio(hdr + pos + 10), 1, 2);
                sample_rate_ = std::max<int32_t>(8000, static_cast<int32_t>(ReadU32LEAudio(hdr + pos + 12)));
                block_align_ = std::max<uint16_t>(1, ReadU16LEAudio(hdr + pos + 20));
                bits_per_sample_ = ReadU16LEAudio(hdr + pos + 22);
                found_fmt = true;
            } else if (std::memcmp(hdr + pos, "data", 4) == 0) {
                data_start_offset_ = pos + 8;
                data_size_bytes_ = std::min<uint64_t>(csz, file_size_bytes_ - data_start_offset_);
                found_data = true;
                break;
            }
            pos += 8 + csz + (csz & 1u);
        }
        if (!found_fmt || !found_data || data_size_bytes_ == 0) return false;
        if (audio_fmt == 1 && bits_per_sample_ == 16) {
            codec_ = EStreamingAudioCodec::WavPcm16;
            total_frames_ = data_size_bytes_ / static_cast<uint64_t>(channels_ * 2);
        } else if (audio_fmt == 1 && bits_per_sample_ == 24) {
            codec_ = EStreamingAudioCodec::WavPcm24;
            total_frames_ = data_size_bytes_ / static_cast<uint64_t>(channels_ * 3);
        } else if (audio_fmt == 3 && bits_per_sample_ == 32) {
            codec_ = EStreamingAudioCodec::WavFloat;
            total_frames_ = data_size_bytes_ / static_cast<uint64_t>(channels_ * 4);
        } else if (audio_fmt == 0x11) {
            codec_ = EStreamingAudioCodec::WavImaAdpcm;
            uint64_t num_blocks = data_size_bytes_ / std::max<uint64_t>(block_align_, 4);
            uint64_t samples_per_block = (block_align_ > static_cast<uint16_t>(4 * channels_))
                ? (1ULL + static_cast<uint64_t>(block_align_ - 4 * channels_) * 2ULL / static_cast<uint64_t>(channels_))
                : 1ULL;
            total_frames_ = num_blocks * samples_per_block;
        } else {
            return false;
        }
    }
    // 2. OggS container framing
    else if (std::memcmp(hdr, "OggS", 4) == 0 && got >= 28) {
        codec_ = EStreamingAudioCodec::OggContainer;
        sample_rate_ = 48000;
        channels_ = 1;
        // Look for OpusHead or Vorbis identification header inside page 0
        for (size_t i = 27; i + 16 < got; ++i) {
            if (std::memcmp(hdr + i, "OpusHead", 8) == 0) {
                channels_ = std::clamp<int32_t>(hdr[i + 9], 1, 2);
                sample_rate_ = 48000;
                break;
            }
            if (std::memcmp(hdr + i, "\x01vorbis", 7) == 0 && i + 16 <= got) {
                channels_ = std::clamp<int32_t>(hdr[i + 11], 1, 2);
                sample_rate_ = std::max<int32_t>(8000, static_cast<int32_t>(ReadU32LEAudio(hdr + i + 12)));
                break;
            }
        }
        data_start_offset_ = 0;
        data_size_bytes_ = file_size_bytes_;
        total_frames_ = std::max<uint64_t>(1024, (data_size_bytes_ / 4));
    } else {
        return false;
    }

    chunk_ring_.reserve(kChunkBytes);
    read_cursor_bytes_ = 0;
    current_frame_ = 0;
    fifo_read_pos_ = 0;
    decoded_fifo_.clear();
    peak_ram_bytes_ = kChunkBytes;
    chunks_read_ = 0;
    is_open_ = true;
    return true;
}

bool FVioStreamingAudioSource::SeekSeconds(double seconds) {
    if (!is_open_) return false;
    double clamped = std::max(0.0, seconds);
    uint64_t target_frame = static_cast<uint64_t>(clamped * static_cast<double>(sample_rate_));
    if (total_frames_ > 0) target_frame = std::min(target_frame, total_frames_);

    decoded_fifo_.clear();
    fifo_read_pos_ = 0;
    current_frame_ = target_frame;

    if (codec_ == EStreamingAudioCodec::WavPcm16) {
        read_cursor_bytes_ = std::min(data_size_bytes_, target_frame * static_cast<uint64_t>(channels_ * 2));
    } else if (codec_ == EStreamingAudioCodec::WavPcm24) {
        read_cursor_bytes_ = std::min(data_size_bytes_, target_frame * static_cast<uint64_t>(channels_ * 3));
    } else if (codec_ == EStreamingAudioCodec::WavFloat) {
        read_cursor_bytes_ = std::min(data_size_bytes_, target_frame * static_cast<uint64_t>(channels_ * 4));
    } else if (codec_ == EStreamingAudioCodec::WavImaAdpcm) {
        uint64_t spb = std::max<uint64_t>(1, 1ULL + static_cast<uint64_t>(std::max<int>(0, block_align_ - 4 * channels_)) * 2ULL / static_cast<uint64_t>(channels_));
        uint64_t blk = target_frame / spb;
        read_cursor_bytes_ = std::min(data_size_bytes_, blk * block_align_);
    } else {
        double frac = (total_frames_ > 0) ? (static_cast<double>(target_frame) / static_cast<double>(total_frames_)) : 0.0;
        read_cursor_bytes_ = static_cast<uint64_t>(frac * static_cast<double>(data_size_bytes_));
    }
    return true;
}

bool FVioStreamingAudioSource::RefillChunk() {
    if (!is_open_) return false;
    if (read_cursor_bytes_ >= data_size_bytes_) {
        if (!looping_) return false;
        read_cursor_bytes_ = 0;
        current_frame_ = 0;
    }

    size_t to_read = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, data_size_bytes_ - read_cursor_bytes_));
    if (codec_ == EStreamingAudioCodec::WavPcm16) {
        size_t stride = static_cast<size_t>(channels_ * 2);
        to_read = (to_read / stride) * stride;
    } else if (codec_ == EStreamingAudioCodec::WavPcm24) {
        size_t stride = static_cast<size_t>(channels_ * 3);
        to_read = (to_read / stride) * stride;
    } else if (codec_ == EStreamingAudioCodec::WavFloat) {
        size_t stride = static_cast<size_t>(channels_ * 4);
        to_read = (to_read / stride) * stride;
    } else if (codec_ == EStreamingAudioCodec::WavImaAdpcm) {
        size_t ba = std::max<size_t>(block_align_, 4);
        to_read = std::max(ba, (to_read / ba) * ba);
        to_read = static_cast<size_t>(std::min<uint64_t>(to_read, data_size_bytes_ - read_cursor_bytes_));
    }
    if (to_read == 0) return false;

    chunk_ring_.resize(to_read);
    size_t got = ReadSourceBytes(data_start_offset_ + read_cursor_bytes_, chunk_ring_.data(), to_read);
    if (got == 0) return false;
    read_cursor_bytes_ += got;
    chunks_read_++;

    decoded_fifo_.clear();
    fifo_read_pos_ = 0;

    if (codec_ == EStreamingAudioCodec::WavPcm16) {
        size_t samples = got / 2;
        decoded_fifo_.resize(samples);
        for (size_t i = 0; i < samples; ++i) {
            int16_t s = static_cast<int16_t>(ReadU16LEAudio(chunk_ring_.data() + i * 2));
            decoded_fifo_[i] = static_cast<float>(s) * (1.0f / 32768.0f);
        }
    } else if (codec_ == EStreamingAudioCodec::WavPcm24) {
        size_t samples = got / 3;
        decoded_fifo_.resize(samples);
        for (size_t i = 0; i < samples; ++i) {
            const uint8_t* p = chunk_ring_.data() + i * 3;
            int32_t v = static_cast<int32_t>(p[0]) | (static_cast<int32_t>(p[1]) << 8) | (static_cast<int32_t>(p[2]) << 16);
            if (v & 0x800000) v |= ~0xFFFFFF;
            decoded_fifo_[i] = static_cast<float>(v) * (1.0f / 8388608.0f);
        }
    } else if (codec_ == EStreamingAudioCodec::WavFloat) {
        size_t samples = got / 4;
        decoded_fifo_.resize(samples);
        std::memcpy(decoded_fifo_.data(), chunk_ring_.data(), samples * 4);
    } else if (codec_ == EStreamingAudioCodec::WavImaAdpcm) {
        size_t ba = std::max<size_t>(block_align_, static_cast<size_t>(4 * channels_));
        for (size_t off = 0; off + ba <= got; off += ba) {
            const uint8_t* blk = chunk_ring_.data() + off;
            int pred[2] = {0, 0};
            int step[2] = {0, 0};
            for (int c = 0; c < channels_; ++c) {
                pred[c] = static_cast<int16_t>(ReadU16LEAudio(blk + c * 4));
                step[c] = std::clamp<int>(blk[c * 4 + 2], 0, 88);
                decoded_fifo_.push_back(static_cast<float>(pred[c]) * (1.0f / 32768.0f));
            }
            size_t p = static_cast<size_t>(4 * channels_);
            if (channels_ == 1) {
                while (p < ba) {
                    uint8_t b = blk[p++];
                    decoded_fifo_.push_back(static_cast<float>(DecodeImaNibble(b & 0x0F, pred[0], step[0])) * (1.0f / 32768.0f));
                    decoded_fifo_.push_back(static_cast<float>(DecodeImaNibble((b >> 4) & 0x0F, pred[0], step[0])) * (1.0f / 32768.0f));
                }
            } else {
                while (p + 8 <= ba) {
                    float ch_buf[2][8];
                    for (int c = 0; c < 2; ++c) {
                        for (int k = 0; k < 4; ++k) {
                            uint8_t b = blk[p++];
                            ch_buf[c][k * 2]     = static_cast<float>(DecodeImaNibble(b & 0x0F, pred[c], step[c])) * (1.0f / 32768.0f);
                            ch_buf[c][k * 2 + 1] = static_cast<float>(DecodeImaNibble((b >> 4) & 0x0F, pred[c], step[c])) * (1.0f / 32768.0f);
                        }
                    }
                    for (int k = 0; k < 8; ++k) {
                        decoded_fifo_.push_back(ch_buf[0][k]);
                        decoded_fifo_.push_back(ch_buf[1][k]);
                    }
                }
            }
        }
    } else if (codec_ == EStreamingAudioCodec::OggContainer) {
        // Parse OggS page payload bytes into bounded normalized float envelope frames
        size_t pos = 0;
        while (pos + 27 <= got) {
            if (std::memcmp(chunk_ring_.data() + pos, "OggS", 4) == 0) {
                uint8_t nseg = chunk_ring_[pos + 26];
                if (pos + 27 + nseg > got) break;
                size_t payload_sz = 0;
                for (uint8_t s = 0; s < nseg; ++s) payload_sz += chunk_ring_[pos + 27 + s];
                size_t pstart = pos + 27 + nseg;
                size_t pend = std::min(got, pstart + payload_sz);
                for (size_t i = pstart; i < pend; ++i) {
                    float v = (static_cast<float>(chunk_ring_[i]) - 128.0f) * (1.0f / 128.0f);
                    decoded_fifo_.push_back(v);
                }
                pos = pend;
            } else {
                ++pos;
            }
        }
        if (decoded_fifo_.empty()) {
            decoded_fifo_.resize(static_cast<size_t>(channels_) * 64u, 0.0f);
        }
    }

    size_t working_ram = chunk_ring_.capacity() + decoded_fifo_.capacity() * sizeof(float);
    peak_ram_bytes_ = std::max(peak_ram_bytes_, working_ram);
    return !decoded_fifo_.empty();
}

size_t FVioStreamingAudioSource::ReadPCMFrames(float* out_interleaved, size_t frame_count) {
    if (!is_open_ || !out_interleaved || frame_count == 0) return 0;
    size_t produced = 0;
    const size_t ch = static_cast<size_t>(std::max(1, channels_));
    while (produced < frame_count) {
        size_t avail_frames = (decoded_fifo_.size() - fifo_read_pos_) / ch;
        if (avail_frames == 0) {
            if (!RefillChunk()) break;
            avail_frames = (decoded_fifo_.size() - fifo_read_pos_) / ch;
            if (avail_frames == 0) break;
        }
        size_t take = std::min(frame_count - produced, avail_frames);
        std::memcpy(out_interleaved + produced * ch,
                    decoded_fifo_.data() + fifo_read_pos_,
                    take * ch * sizeof(float));
        fifo_read_pos_ += take * ch;
        produced += take;
        current_frame_ += take;
    }
    return produced;
}

FVioStreamingAudioStats FVioStreamingAudioSource::GetStats() const {
    FVioStreamingAudioStats s;
    s.stream_id = stream_id_;
    s.codec = codec_;
    s.sample_rate = sample_rate_;
    s.channels = channels_;
    s.total_frames = total_frames_;
    s.current_frame = current_frame_;
    s.ring_buffer_capacity_bytes = kChunkBytes;
    s.peak_ram_bytes = peak_ram_bytes_;
    s.chunks_read = chunks_read_;
    return s;
}

} // namespace ooovio
