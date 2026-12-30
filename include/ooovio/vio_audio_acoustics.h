#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/bvh.h"
#include "ue/CoreMinimal.h"

#include <array>
#include <cstdint>
#include <vector>

namespace ooovio {

struct FVioEarlyReflectionTap {
    float delay_ms = 0.0f;
    float gain = 0.0f;
    FVector incoming_dir = FVector::ForwardVector;
    int bounce_count = 1;
};

struct FVioAcousticTraceResult {
    Uuid7 trace_id;
    float direct_occlusion = 0.0f;       // 0 = clear line-of-sight, 1 = fully occluded
    float obstruction_lpf_hz = 20000.0f; // low-pass cutoff due to occlusion
    float estimated_rt60_s = 0.45f;      // Sabine/Eyring reverberation time (seconds)
    float mean_free_path_m = 4.0f;       // average distance between acoustic bounces (meters)
    float ray_hit_ratio = 0.0f;          // fraction of rays hitting enclosure geometry
    std::vector<FVioEarlyReflectionTap> early_reflections;
    std::vector<float> rir_l;            // synthesized 48kHz left Room Impulse Response
    std::vector<float> rir_r;            // synthesized 48kHz right Room Impulse Response

    FVioAcousticTraceResult() : trace_id(Uuid7::New()) {}
};

// Multi-bounce BVH-accelerated acoustic ray-tracer
class FVioAcousticTracer {
public:
    static FVioAcousticTraceResult TraceSourceToListener(
        const CollisionWorld& bvh,
        const FVector& source_pos,
        const FVector& listener_pos,
        const FVector& listener_fwd,
        const FVector& listener_right,
        int ray_count = 64,
        int max_bounces = 4,
        float wall_absorption = 0.25f,
        int sample_rate = 48000);
};

// Analytic Woodworth-Schlosberg ITD + Brown-Duda ILD head-shadowing + elevation pinna-notch HRTF spatializer
class FVioHrtfSpatializer {
public:
    static constexpr int kDelayRingSize = 128;

    FVioHrtfSpatializer();
    void Reset();

    // azimuth_rad: 0 = front, +pi/2 = right, -pi/2 = left, +/-pi = behind
    // elevation_rad: 0 = horizon, +pi/2 = above, -pi/2 = below
    void ProcessMonoToBinaural(const float* in_mono,
                               float* out_stereo_interleaved,
                               int frame_count,
                               float azimuth_rad,
                               float elevation_rad,
                               int sample_rate = 48000);

    // Pure analytical Woodworth-Schlosberg ITD in seconds (+ = right ear leads)
    static float ComputeWoodworthItdSeconds(float azimuth_rad, float head_radius_m = 0.0875f);

private:
    float ReadFractionalDelay(const std::array<float, kDelayRingSize>& ring, float delay_samples) const;

    std::array<float, kDelayRingSize> delay_l_{};
    std::array<float, kDelayRingSize> delay_r_{};
    int write_pos_ = 0;

    // Brown-Duda ILD head-shadowing 1-pole shelf filter states
    float ild_lp_l_ = 0.0f;
    float ild_lp_r_ = 0.0f;

    // Pinna elevation notch biquad states (Direct Form II Transposed)
    double pinna_z1_l_ = 0.0, pinna_z2_l_ = 0.0;
    double pinna_z1_r_ = 0.0, pinna_z2_r_ = 0.0;
};

// Lock-free Uniform Partitioned Overlap-Save Radix-2 FFT Stereo Convolution Reverb
// Zero heap allocations during ProcessStereoBlock!
class FVioConvolutionReverb {
public:
    static constexpr int kBlockSize = 512;
    static constexpr int kFftSize = 1024; // 2 * kBlockSize
    static constexpr int kMaxPartitions = 96; // Up to 1.024s @ 48kHz

    FVioConvolutionReverb();
    void Reset();

    // Pre-partitions stereo Room Impulse Response off the audio thread
    bool LoadImpulseResponse(const std::vector<float>& rir_l, const std::vector<float>& rir_r);
    bool HasImpulseResponse() const { return num_partitions_ > 0; }
    int PartitionCount() const { return num_partitions_; }
    float WetMix() const { return wet_mix_; }
    void SetWetMix(float wet) { wet_mix_ = FMath::Clamp(wet, 0.0f, 1.0f); }

    // Zero-allocation real-time stereo block processing (in-place wet/dry blend)
    void ProcessStereoBlock(float* io_stereo_interleaved, int frame_count);

    static void Radix2Fft(float* re, float* im, int n, bool inverse);

private:
    void ProcessPartitionBlock();

    int num_partitions_ = 0;
    float wet_mix_ = 0.35f;
    int input_fill_ = 0;
    int fdl_head_ = 0;

    // Pre-allocated time-domain overlap-save buffers
    std::array<float, kFftSize> time_in_l_{};
    std::array<float, kFftSize> time_in_r_{};
    std::array<float, kBlockSize> out_fifo_l_{};
    std::array<float, kBlockSize> out_fifo_r_{};
    std::array<float, kFftSize> scratch_re_{};
    std::array<float, kFftSize> scratch_im_{};

    // Frequency Delay Line (FDL) & precomputed IR partition spectra [kMaxPartitions * kFftSize]
    std::vector<float> ir_spec_re_l_, ir_spec_im_l_;
    std::vector<float> ir_spec_re_r_, ir_spec_im_r_;
    std::vector<float> fdl_re_l_, fdl_im_l_;
    std::vector<float> fdl_re_r_, fdl_im_r_;
    std::array<float, kFftSize> accum_re_l_{}, accum_im_l_{};
    std::array<float, kFftSize> accum_re_r_{}, accum_im_r_{};
};

} // namespace ooovio
