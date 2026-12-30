#include "ooovio/vio_audio_acoustics.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace ooovio {

namespace {
constexpr double kSoundSpeedCmPerSec = 34300.0;
constexpr float kTwoPiAc = 6.28318530717958647692f;
constexpr float kPiAc = 3.14159265358979323846f;

uint32_t AcHash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
} // namespace

// ============================================================================
// FVioAcousticTracer — Multi-Bounce BVH Acoustic Ray-Tracing + Stereo RIR
// ============================================================================
FVioAcousticTraceResult FVioAcousticTracer::TraceSourceToListener(
    const CollisionWorld& bvh,
    const FVector& source_pos,
    const FVector& listener_pos,
    const FVector& listener_fwd,
    const FVector& listener_right,
    int ray_count,
    int max_bounces,
    float wall_absorption,
    int sample_rate) {
    FVioAcousticTraceResult res;
    ray_count = std::clamp(ray_count, 8, 256);
    max_bounces = std::clamp(max_bounces, 1, 8);
    wall_absorption = std::clamp(wall_absorption, 0.05f, 0.95f);
    sample_rate = std::clamp(sample_rate, 16000, 96000);

    const std::unordered_set<const void*> empty_ignore;
    const FVector fwd_u = listener_fwd.GetSafeNormal(1e-6, FVector::ForwardVector);
    const FVector right_u = listener_right.GetSafeNormal(1e-6, FVector::RightVector);

    // 1. Direct occlusion & obstruction trace
    const FVector to_lis = listener_pos - source_pos;
    const double direct_dist = to_lis.Size();
    if (direct_dist > 2.0) {
        BVHRayHit direct_hit{};
        if (bvh.LineTraceSingle(source_pos, listener_pos, 0xFFFFFFFFu, empty_ignore, empty_ignore, direct_hit) &&
            direct_hit.hit && direct_hit.distance < direct_dist - 4.0) {
            // Probe slightly offset rays to distinguish partial obstruction vs full occlusion
            int blocked = 1;
            const FVector perp1 = FVector::CrossProduct(to_lis / direct_dist, FVector::UpVector).GetSafeNormal(1e-6, FVector::RightVector);
            const FVector perp2 = FVector::CrossProduct(to_lis / direct_dist, perp1).GetSafeNormal(1e-6, FVector::UpVector);
            const FVector offsets[4] = {perp1 * 35.0, -perp1 * 35.0, perp2 * 35.0, -perp2 * 35.0};
            for (const FVector& off : offsets) {
                BVHRayHit oh{};
                if (bvh.LineTraceSingle(source_pos + off, listener_pos + off, 0xFFFFFFFFu, empty_ignore, empty_ignore, oh) &&
                    oh.hit && oh.distance < direct_dist - 4.0) {
                    blocked++;
                }
            }
            res.direct_occlusion = static_cast<float>(blocked) / 5.0f;
            res.obstruction_lpf_hz = 20000.0f * std::pow(0.04f, res.direct_occlusion);
        } else {
            res.direct_occlusion = 0.0f;
            res.obstruction_lpf_hz = 20000.0f;
        }
    }

    // 2. Multi-bounce Fibonacci-sphere acoustic rays from source
    const double golden_angle = PI * (3.0 - std::sqrt(5.0));
    double sum_free_path_cm = 0.0;
    int total_hits = 0;
    int first_bounce_hits = 0;
    const float reflectivity = std::sqrt(std::max(0.01f, 1.0f - wall_absorption));

    std::vector<FVioEarlyReflectionTap> candidates;
    candidates.reserve(static_cast<size_t>(ray_count * 2));

    for (int r = 0; r < ray_count; ++r) {
        const double y = 1.0 - (static_cast<double>(r) + 0.5) * (2.0 / static_cast<double>(ray_count));
        const double rad = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double theta = golden_angle * static_cast<double>(r);
        FVector dir(std::cos(theta) * rad, std::sin(theta) * rad, y);
        FVector origin = source_pos;
        double path_len_cm = 0.0;
        float energy = 1.0f;

        for (int b = 0; b < max_bounces; ++b) {
            BVHRayHit hit{};
            const double max_ray_cm = 12000.0;
            if (!bvh.LineTraceSingle(origin, origin + dir * max_ray_cm, 0xFFFFFFFFu, empty_ignore, empty_ignore, hit) ||
                !hit.hit) {
                break;
            }
            if (b == 0) first_bounce_hits++;
            total_hits++;
            sum_free_path_cm += hit.distance;
            path_len_cm += hit.distance;
            energy *= reflectivity;

            const FVector hit_pos = hit.impact_point + hit.impact_normal * 2.0;

            // Check visibility from bounce point to listener (early reflection path)
            const FVector bounce_to_lis = listener_pos - hit_pos;
            const double b2l_dist = bounce_to_lis.Size();
            if (b2l_dist > 1.0 && b < 3) {
                BVHRayHit vis_hit{};
                bool visible = !bvh.LineTraceSingle(hit_pos, listener_pos, 0xFFFFFFFFu, empty_ignore, empty_ignore, vis_hit) ||
                               !vis_hit.hit || vis_hit.distance >= b2l_dist - 4.0;
                if (visible) {
                    const double total_cm = path_len_cm + b2l_dist;
                    const float delay_ms = static_cast<float>((total_cm / kSoundSpeedCmPerSec) * 1000.0);
                    const float dist_atten = static_cast<float>(100.0 / std::max(100.0, total_cm));
                    FVioEarlyReflectionTap tap{};
                    tap.delay_ms = delay_ms;
                    tap.gain = std::clamp(energy * dist_atten * 0.85f, 0.005f, 0.65f);
                    tap.incoming_dir = (-bounce_to_lis / b2l_dist);
                    tap.bounce_count = b + 1;
                    candidates.push_back(tap);
                }
            }

            // Specular reflection for next bounce
            const FVector n = hit.impact_normal.GetSafeNormal(1e-6, FVector::UpVector);
            dir = (dir - n * (2.0 * FVector::DotProduct(dir, n))).GetSafeNormal(1e-6, n);
            origin = hit_pos;
        }
    }

    res.ray_hit_ratio = static_cast<float>(first_bounce_hits) / static_cast<float>(ray_count);
    res.mean_free_path_m = (total_hits > 0)
        ? static_cast<float>((sum_free_path_cm / static_cast<double>(total_hits)) * 0.01)
        : 12.0f;

    // Eyring reverberation time estimate: RT60 = 0.161 * mfp / (-ln(1 - alpha) * 4) -> scaled by enclosure ratio
    const float alpha_eff = std::clamp(wall_absorption + (1.0f - res.ray_hit_ratio) * 0.72f, 0.08f, 0.96f);
    const float denom = std::max(0.05f, -std::log(1.0f - alpha_eff));
    res.estimated_rt60_s = std::clamp((0.04f * res.mean_free_path_m / denom) * (0.25f + 0.95f * res.ray_hit_ratio),
                                      0.08f, 1.0f);

    // Keep up to 8 earliest distinct reflection taps
    std::sort(candidates.begin(), candidates.end(),
              [](const FVioEarlyReflectionTap& a, const FVioEarlyReflectionTap& b) {
                  return a.delay_ms < b.delay_ms;
              });
    for (const auto& tap : candidates) {
        if (res.early_reflections.size() >= 8u) break;
        bool too_close = false;
        for (const auto& ex : res.early_reflections) {
            if (std::fabs(ex.delay_ms - tap.delay_ms) < 2.2f) { too_close = true; break; }
        }
        if (!too_close) res.early_reflections.push_back(tap);
    }

    // 3. Synthesize 48kHz stereo Room Impulse Response (early taps + decorrelated exponential late reverb tail)
    const int ir_len = std::clamp(static_cast<int>(res.estimated_rt60_s * static_cast<float>(sample_rate)),
                                  512, FVioConvolutionReverb::kBlockSize * FVioConvolutionReverb::kMaxPartitions);
    res.rir_l.assign(static_cast<size_t>(ir_len), 0.0f);
    res.rir_r.assign(static_cast<size_t>(ir_len), 0.0f);

    // Direct impulse attenuated by occlusion
    const float direct_g = 1.0f - 0.75f * res.direct_occlusion;
    res.rir_l[0] = direct_g * 0.35f;
    res.rir_r[0] = direct_g * 0.35f;

    // Early reflection impulses panned by incoming 3D direction
    for (const auto& tap : res.early_reflections) {
        const int idx = static_cast<int>((tap.delay_ms * 0.001f) * static_cast<float>(sample_rate));
        if (idx > 0 && idx < ir_len) {
            const float pan = std::clamp(static_cast<float>(FVector::DotProduct(tap.incoming_dir, right_u)), -1.0f, 1.0f);
            const float front = static_cast<float>(FVector::DotProduct(tap.incoming_dir, fwd_u));
            const float hf_scale = 0.85f + 0.15f * std::clamp(front, -1.0f, 1.0f);
            const float ang = (pan + 1.0f) * 0.25f * kPiAc;
            res.rir_l[static_cast<size_t>(idx)] += tap.gain * std::cos(ang) * hf_scale;
            res.rir_r[static_cast<size_t>(idx)] += tap.gain * std::sin(ang) * hf_scale;
        }
    }

    // Decorrelated exponentially decaying diffuse late tail (starts ~15ms)
    const int tail_start = std::min(ir_len - 1, static_cast<int>(0.015f * static_cast<float>(sample_rate)));
    const float decay_k = 6.907755f / std::max(0.08f, res.estimated_rt60_s); // -60dB at RT60
    const float tail_gain = 0.14f * std::clamp(res.ray_hit_ratio + 0.15f, 0.15f, 1.0f);
    for (int i = tail_start; i < ir_len; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sample_rate);
        const float env = std::exp(-decay_k * t) * tail_gain;
        const float nl = (static_cast<float>(AcHash(static_cast<uint32_t>(i) * 2u + 11u) & 0xFFFFu) / 32768.0f) - 1.0f;
        const float nr = (static_cast<float>(AcHash(static_cast<uint32_t>(i) * 2u + 97u) & 0xFFFFu) / 32768.0f) - 1.0f;
        res.rir_l[static_cast<size_t>(i)] += nl * env;
        res.rir_r[static_cast<size_t>(i)] += nr * env;
    }

    return res;
}

// ============================================================================
// FVioHrtfSpatializer — Woodworth-Schlosberg ITD + Brown-Duda ILD + Pinna Notch
// ============================================================================
FVioHrtfSpatializer::FVioHrtfSpatializer() {
    Reset();
}

void FVioHrtfSpatializer::Reset() {
    delay_l_.fill(0.0f);
    delay_r_.fill(0.0f);
    write_pos_ = 0;
    ild_lp_l_ = 0.0f;
    ild_lp_r_ = 0.0f;
    pinna_z1_l_ = pinna_z2_l_ = 0.0;
    pinna_z1_r_ = pinna_z2_r_ = 0.0;
}

float FVioHrtfSpatializer::ComputeWoodworthItdSeconds(float azimuth_rad, float head_radius_m) {
    // Wrap azimuth into [-pi, pi], fold rear hemisphere symmetrically around +/-pi/2
    float az = std::fmod(azimuth_rad + kPiAc, kTwoPiAc);
    if (az < 0.0f) az += kTwoPiAc;
    az -= kPiAc;
    const float sign = (az >= 0.0f) ? 1.0f : -1.0f;
    float abs_az = std::fabs(az);
    if (abs_az > kPiAc * 0.5f) abs_az = kPiAc - abs_az;
    const float c = 343.0f;
    return sign * (head_radius_m / c) * (std::sin(abs_az) + abs_az);
}

float FVioHrtfSpatializer::ReadFractionalDelay(const std::array<float, kDelayRingSize>& ring,
                                               float delay_samples) const {
    const float clamped = std::clamp(delay_samples, 0.0f, static_cast<float>(kDelayRingSize - 4));
    const int d0 = static_cast<int>(std::floor(clamped));
    const float frac = clamped - static_cast<float>(d0);
    auto at = [&](int lag) -> float {
        int idx = (write_pos_ - lag) & (kDelayRingSize - 1);
        return ring[static_cast<size_t>(idx)];
    };
    const float ym1 = at(std::max(0, d0 - 1));
    const float y0  = at(d0);
    const float y1  = at(d0 + 1);
    const float y2  = at(d0 + 2);
    // 4-point cubic Hermite interpolation
    const float c0 = y0;
    const float c1 = 0.5f * (y1 - ym1);
    const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
    const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
    return ((c3 * frac + c2) * frac + c1) * frac + c0;
}

void FVioHrtfSpatializer::ProcessMonoToBinaural(const float* in_mono,
                                                float* out_stereo_interleaved,
                                                int frame_count,
                                                float azimuth_rad,
                                                float elevation_rad,
                                                int sample_rate) {
    if (!in_mono || !out_stereo_interleaved || frame_count <= 0) return;
    const float sr = static_cast<float>(std::max(16000, sample_rate));

    // Woodworth-Schlosberg ITD (+ means source is to the right -> left ear delayed more)
    const float itd_s = ComputeWoodworthItdSeconds(azimuth_rad);
    const float itd_samples = std::fabs(itd_s) * sr;
    const float base_delay = 4.0f;
    const float delay_l_samp = base_delay + ((itd_s > 0.0f) ? itd_samples : 0.0f);
    const float delay_r_samp = base_delay + ((itd_s < 0.0f) ? itd_samples : 0.0f);

    // Brown-Duda spherical head shadowing ILD: ipsilateral ear bright & strong, contralateral shadowed
    const float sin_az = std::sin(azimuth_rad); // +1 = right, -1 = left
    const float cos_az = std::cos(azimuth_rad); // +1 = front, -1 = back
    const float shadow_l = std::clamp(0.5f * (1.0f - sin_az), 0.12f, 1.0f);
    const float shadow_r = std::clamp(0.5f * (1.0f + sin_az), 0.12f, 1.0f);
    const float gain_l = 0.45f + 0.55f * shadow_l;
    const float gain_r = 0.45f + 0.55f * shadow_r;

    // 1-pole head-shadow low-pass coefficient per ear (rear + contralateral loses highs)
    const float cutoff_l = 1200.0f + 16800.0f * shadow_l * (0.78f + 0.22f * std::max(0.0f, cos_az));
    const float cutoff_r = 1200.0f + 16800.0f * shadow_r * (0.78f + 0.22f * std::max(0.0f, cos_az));
    const float alpha_l = std::clamp(1.0f - std::exp(-kTwoPiAc * cutoff_l / sr), 0.01f, 0.99f);
    const float alpha_r = std::clamp(1.0f - std::exp(-kTwoPiAc * cutoff_r / sr), 0.01f, 0.99f);

    // Pinna elevation notch filter (6.2 kHz at horizon -> 9.8 kHz overhead)
    const float elev_norm = std::clamp((elevation_rad / (kPiAc * 0.5f)) * 0.5f + 0.5f, 0.0f, 1.0f);
    const double notch_hz = std::clamp(6200.0 + 3600.0 * static_cast<double>(elev_norm), 1000.0, 0.42 * static_cast<double>(sr));
    const double w0 = 2.0 * PI * notch_hz / static_cast<double>(sr);
    const double cos_w0 = std::cos(w0);
    const double alpha_q = std::sin(w0) / (2.0 * 2.4); // Q = 2.4 pinna notch
    const double a0 = 1.0 + alpha_q;
    const double b0 = 1.0 / a0;
    const double b1 = (-2.0 * cos_w0) / a0;
    const double b2 = 1.0 / a0;
    const double a1 = (-2.0 * cos_w0) / a0;
    const double a2 = (1.0 - alpha_q) / a0;

    for (int i = 0; i < frame_count; ++i) {
        const float x = in_mono[i];
        delay_l_[static_cast<size_t>(write_pos_)] = x;
        delay_r_[static_cast<size_t>(write_pos_)] = x;

        const float dl = ReadFractionalDelay(delay_l_, delay_l_samp);
        const float dr = ReadFractionalDelay(delay_r_, delay_r_samp);

        // Head-shadow low-pass blend
        ild_lp_l_ += alpha_l * (dl - ild_lp_l_);
        ild_lp_r_ += alpha_r * (dr - ild_lp_r_);
        const float sl = (dl * shadow_l + ild_lp_l_ * (1.0f - shadow_l)) * gain_l;
        const float sr_v = (dr * shadow_r + ild_lp_r_ * (1.0f - shadow_r)) * gain_r;

        // Pinna elevation notch (Direct Form II Transposed)
        const double yl = b0 * sl + pinna_z1_l_;
        pinna_z1_l_ = b1 * sl - a1 * yl + pinna_z2_l_;
        pinna_z2_l_ = b2 * sl - a2 * yl;

        const double yr = b0 * sr_v + pinna_z1_r_;
        pinna_z1_r_ = b1 * sr_v - a1 * yr + pinna_z2_r_;
        pinna_z2_r_ = b2 * sr_v - a2 * yr;

        out_stereo_interleaved[i * 2 + 0] = static_cast<float>(0.65 * yl + 0.35 * sl);
        out_stereo_interleaved[i * 2 + 1] = static_cast<float>(0.65 * yr + 0.35 * sr_v);

        write_pos_ = (write_pos_ + 1) & (kDelayRingSize - 1);
    }
}

// ============================================================================
// FVioConvolutionReverb — Partitioned Overlap-Save Radix-2 FFT Convolution
// ============================================================================
FVioConvolutionReverb::FVioConvolutionReverb() {
    const size_t cap = static_cast<size_t>(kMaxPartitions * kFftSize);
    ir_spec_re_l_.assign(cap, 0.0f);
    ir_spec_im_l_.assign(cap, 0.0f);
    ir_spec_re_r_.assign(cap, 0.0f);
    ir_spec_im_r_.assign(cap, 0.0f);
    fdl_re_l_.assign(cap, 0.0f);
    fdl_im_l_.assign(cap, 0.0f);
    fdl_re_r_.assign(cap, 0.0f);
    fdl_im_r_.assign(cap, 0.0f);
    Reset();
}

void FVioConvolutionReverb::Reset() {
    input_fill_ = 0;
    fdl_head_ = 0;
    time_in_l_.fill(0.0f);
    time_in_r_.fill(0.0f);
    out_fifo_l_.fill(0.0f);
    out_fifo_r_.fill(0.0f);
    std::fill(fdl_re_l_.begin(), fdl_re_l_.end(), 0.0f);
    std::fill(fdl_im_l_.begin(), fdl_im_l_.end(), 0.0f);
    std::fill(fdl_re_r_.begin(), fdl_re_r_.end(), 0.0f);
    std::fill(fdl_im_r_.begin(), fdl_im_r_.end(), 0.0f);
}

void FVioConvolutionReverb::Radix2Fft(float* re, float* im, int n, bool inverse) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const float sign = inverse ? 1.0f : -1.0f;
    for (int len = 2; len <= n; len <<= 1) {
        const float ang = sign * kTwoPiAc / static_cast<float>(len);
        const float wlen_re = std::cos(ang);
        const float wlen_im = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < len / 2; ++j) {
                const int u = i + j;
                const int v = i + j + len / 2;
                const float vr = re[v] * w_re - im[v] * w_im;
                const float vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const float next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

bool FVioConvolutionReverb::LoadImpulseResponse(const std::vector<float>& rir_l,
                                                const std::vector<float>& rir_r) {
    if (rir_l.empty()) {
        num_partitions_ = 0;
        Reset();
        return false;
    }
    const int len = static_cast<int>(rir_l.size());
    num_partitions_ = std::clamp((len + kBlockSize - 1) / kBlockSize, 1, kMaxPartitions);

    for (int p = 0; p < num_partitions_; ++p) {
        const size_t base = static_cast<size_t>(p * kFftSize);
        std::fill(scratch_re_.begin(), scratch_re_.end(), 0.0f);
        std::fill(scratch_im_.begin(), scratch_im_.end(), 0.0f);
        for (int k = 0; k < kBlockSize; ++k) {
            const int src_i = p * kBlockSize + k;
            if (src_i < len) scratch_re_[static_cast<size_t>(k)] = rir_l[static_cast<size_t>(src_i)];
        }
        Radix2Fft(scratch_re_.data(), scratch_im_.data(), kFftSize, false);
        std::memcpy(&ir_spec_re_l_[base], scratch_re_.data(), sizeof(float) * kFftSize);
        std::memcpy(&ir_spec_im_l_[base], scratch_im_.data(), sizeof(float) * kFftSize);

        std::fill(scratch_re_.begin(), scratch_re_.end(), 0.0f);
        std::fill(scratch_im_.begin(), scratch_im_.end(), 0.0f);
        const auto& rsrc = rir_r.empty() ? rir_l : rir_r;
        const int rlen = static_cast<int>(rsrc.size());
        for (int k = 0; k < kBlockSize; ++k) {
            const int src_i = p * kBlockSize + k;
            if (src_i < rlen) scratch_re_[static_cast<size_t>(k)] = rsrc[static_cast<size_t>(src_i)];
        }
        Radix2Fft(scratch_re_.data(), scratch_im_.data(), kFftSize, false);
        std::memcpy(&ir_spec_re_r_[base], scratch_re_.data(), sizeof(float) * kFftSize);
        std::memcpy(&ir_spec_im_r_[base], scratch_im_.data(), sizeof(float) * kFftSize);
    }

    Reset();
    return true;
}

void FVioConvolutionReverb::ProcessPartitionBlock() {
    const size_t head_off = static_cast<size_t>(fdl_head_ * kFftSize);

    // Forward FFT of left overlap-save frame [prev_512 | curr_512]
    std::memcpy(scratch_re_.data(), time_in_l_.data(), sizeof(float) * kFftSize);
    scratch_im_.fill(0.0f);
    Radix2Fft(scratch_re_.data(), scratch_im_.data(), kFftSize, false);
    std::memcpy(&fdl_re_l_[head_off], scratch_re_.data(), sizeof(float) * kFftSize);
    std::memcpy(&fdl_im_l_[head_off], scratch_im_.data(), sizeof(float) * kFftSize);

    // Forward FFT of right overlap-save frame
    std::memcpy(scratch_re_.data(), time_in_r_.data(), sizeof(float) * kFftSize);
    scratch_im_.fill(0.0f);
    Radix2Fft(scratch_re_.data(), scratch_im_.data(), kFftSize, false);
    std::memcpy(&fdl_re_r_[head_off], scratch_re_.data(), sizeof(float) * kFftSize);
    std::memcpy(&fdl_im_r_[head_off], scratch_im_.data(), sizeof(float) * kFftSize);

    // Uniform partitioned frequency-domain complex multiply-accumulate
    accum_re_l_.fill(0.0f); accum_im_l_.fill(0.0f);
    accum_re_r_.fill(0.0f); accum_im_r_.fill(0.0f);

    for (int p = 0; p < num_partitions_; ++p) {
        int slot = fdl_head_ - p;
        if (slot < 0) slot += num_partitions_;
        const size_t s_off = static_cast<size_t>(slot * kFftSize);
        const size_t h_off = static_cast<size_t>(p * kFftSize);
        for (int k = 0; k < kFftSize; ++k) {
            const float xr_l = fdl_re_l_[s_off + static_cast<size_t>(k)];
            const float xi_l = fdl_im_l_[s_off + static_cast<size_t>(k)];
            const float hr_l = ir_spec_re_l_[h_off + static_cast<size_t>(k)];
            const float hi_l = ir_spec_im_l_[h_off + static_cast<size_t>(k)];
            accum_re_l_[static_cast<size_t>(k)] += xr_l * hr_l - xi_l * hi_l;
            accum_im_l_[static_cast<size_t>(k)] += xr_l * hi_l + xi_l * hr_l;

            const float xr_r = fdl_re_r_[s_off + static_cast<size_t>(k)];
            const float xi_r = fdl_im_r_[s_off + static_cast<size_t>(k)];
            const float hr_r = ir_spec_re_r_[h_off + static_cast<size_t>(k)];
            const float hi_r = ir_spec_im_r_[h_off + static_cast<size_t>(k)];
            accum_re_r_[static_cast<size_t>(k)] += xr_r * hr_r - xi_r * hi_r;
            accum_im_r_[static_cast<size_t>(k)] += xr_r * hi_r + xi_r * hr_r;
        }
    }

    // Inverse FFT and keep second half (overlap-save valid linear convolution samples!)
    Radix2Fft(accum_re_l_.data(), accum_im_l_.data(), kFftSize, true);
    Radix2Fft(accum_re_r_.data(), accum_im_r_.data(), kFftSize, true);
    std::memcpy(out_fifo_l_.data(), accum_re_l_.data() + kBlockSize, sizeof(float) * kBlockSize);
    std::memcpy(out_fifo_r_.data(), accum_re_r_.data() + kBlockSize, sizeof(float) * kBlockSize);

    // Shift second half of time_in to first half for next overlap-save block
    std::memcpy(time_in_l_.data(), time_in_l_.data() + kBlockSize, sizeof(float) * kBlockSize);
    std::memcpy(time_in_r_.data(), time_in_r_.data() + kBlockSize, sizeof(float) * kBlockSize);

    fdl_head_ = (fdl_head_ + 1) % num_partitions_;
}

void FVioConvolutionReverb::ProcessStereoBlock(float* io_stereo_interleaved, int frame_count) {
    if (!io_stereo_interleaved || frame_count <= 0 || num_partitions_ <= 0 || wet_mix_ <= 1e-4f) return;
    const float dry = 1.0f - wet_mix_;
    const float wet = wet_mix_;
    for (int i = 0; i < frame_count; ++i) {
        const float in_l = io_stereo_interleaved[i * 2 + 0];
        const float in_r = io_stereo_interleaved[i * 2 + 1];
        time_in_l_[static_cast<size_t>(kBlockSize + input_fill_)] = in_l;
        time_in_r_[static_cast<size_t>(kBlockSize + input_fill_)] = in_r;

        const float wet_l = out_fifo_l_[static_cast<size_t>(input_fill_)];
        const float wet_r = out_fifo_r_[static_cast<size_t>(input_fill_)];
        io_stereo_interleaved[i * 2 + 0] = in_l * dry + wet_l * wet;
        io_stereo_interleaved[i * 2 + 1] = in_r * dry + wet_r * wet;

        input_fill_++;
        if (input_fill_ >= kBlockSize) {
            ProcessPartitionBlock();
            input_fill_ = 0;
        }
    }
}

} // namespace ooovio
