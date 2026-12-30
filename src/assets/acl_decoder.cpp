#include "ooovio/acl_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ooovio {
namespace {

struct AclRawBufferHeader {
    uint32_t size = 0;
    uint32_t hash = 0;
};

struct AclCompressedTracksHeader {
    uint32_t tag = 0;
    uint16_t version = 0;
    uint8_t algorithm_type = 0;
    uint8_t track_type = 0;
    uint32_t num_tracks = 0;
    uint32_t num_samples = 0;
    float sample_rate = 30.0f;
    uint32_t misc_packed = 0;
    uint32_t reserved = 0;
};

struct AclTransformTracksHeader {
    uint32_t num_segments = 0;
    uint32_t num_animated_subtracks = 0;
    uint32_t segment_headers_offset = 0;
    uint32_t default_tracks_bitset_offset = 0;
    uint32_t constant_tracks_bitset_offset = 0;
    uint32_t constant_track_data_offset = 0;
    uint32_t clip_range_data_offset = 0;
    uint32_t flags = 0; // bit 0 = clip range reduction, bit 1 = segment range reduction
};

struct AclSegmentHeader {
    uint32_t num_samples = 0;
    uint32_t animated_pose_bit_size = 0;
    uint32_t format_per_track_data_offset = 0;
    uint32_t range_data_offset = 0;
    uint32_t track_data_offset = 0;
    uint32_t pad = 0;
};

static_assert(sizeof(AclRawBufferHeader) == 8, "AclRawBufferHeader must be 8 bytes");
static_assert(sizeof(AclCompressedTracksHeader) == 28, "AclCompressedTracksHeader must be 28 bytes");
static_assert(sizeof(AclTransformTracksHeader) == 32, "AclTransformTracksHeader must be 32 bytes");
static_assert(sizeof(AclSegmentHeader) == 24, "AclSegmentHeader must be 24 bytes");

inline uint32_t BitsetNumWords(uint32_t num_bits) {
    return (num_bits + 31u) / 32u;
}

inline bool BitsetTest(const uint32_t* words, uint32_t num_words, uint32_t bit_idx) {
    const uint32_t word_idx = bit_idx >> 5u;
    if (word_idx >= num_words) return false;
    const uint32_t shift = 31u - (bit_idx & 31u);
    return ((words[word_idx] >> shift) & 1u) != 0u;
}

inline void BitsetSet(std::vector<uint32_t>& words, uint32_t bit_idx) {
    const uint32_t word_idx = bit_idx >> 5u;
    if (word_idx >= words.size()) return;
    const uint32_t shift = 31u - (bit_idx & 31u);
    words[word_idx] |= (1u << shift);
}

// MSB-first unaligned bit-stream reader matching ACL big-endian bit packing
class AclBitReader {
public:
    AclBitReader(const uint8_t* base, size_t byte_len)
        : base_(base), total_bits_(byte_len * 8u) {}

    bool ReadBits(uint32_t num_bits, uint32_t& out_val) {
        out_val = 0u;
        if (num_bits == 0u) return true;
        if (num_bits > 32u || bit_pos_ + num_bits > total_bits_) return false;
        uint32_t val = 0u;
        uint32_t rem = num_bits;
        while (rem > 0u) {
            const size_t byte_idx = bit_pos_ >> 3u;
            const uint32_t bit_in_byte = static_cast<uint32_t>(bit_pos_ & 7u);
            const uint32_t avail = 8u - bit_in_byte;
            const uint32_t take = std::min(rem, avail);
            const uint8_t shift = static_cast<uint8_t>(avail - take);
            const uint8_t mask = static_cast<uint8_t>((1u << take) - 1u);
            const uint32_t bits = static_cast<uint32_t>((base_[byte_idx] >> shift) & mask);
            val = (val << take) | bits;
            bit_pos_ += take;
            rem -= take;
        }
        out_val = val;
        return true;
    }

    size_t BitPos() const { return bit_pos_; }
    void SeekBit(size_t pos) { bit_pos_ = pos; }

private:
    const uint8_t* base_ = nullptr;
    size_t total_bits_ = 0;
    size_t bit_pos_ = 0;
};

class AclBitWriter {
public:
    void WriteBits(uint32_t val, uint32_t num_bits) {
        if (num_bits == 0u || num_bits > 32u) return;
        uint32_t rem = num_bits;
        while (rem > 0u) {
            const size_t byte_idx = bit_pos_ >> 3u;
            if (byte_idx >= bytes_.size()) bytes_.push_back(0u);
            const uint32_t bit_in_byte = static_cast<uint32_t>(bit_pos_ & 7u);
            const uint32_t avail = 8u - bit_in_byte;
            const uint32_t take = std::min(rem, avail);
            const uint32_t src_shift = rem - take;
            const uint32_t mask = (take == 32u) ? 0xFFFFFFFFu : ((1u << take) - 1u);
            const uint8_t bits = static_cast<uint8_t>((val >> src_shift) & mask);
            const uint8_t dst_shift = static_cast<uint8_t>(avail - take);
            bytes_[byte_idx] |= static_cast<uint8_t>(bits << dst_shift);
            bit_pos_ += take;
            rem -= take;
        }
    }

    size_t BitCount() const { return bit_pos_; }
    const std::vector<uint8_t>& Bytes() const { return bytes_; }

private:
    std::vector<uint8_t> bytes_;
    size_t bit_pos_ = 0;
};

inline uint32_t FloatToBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    return u;
}

inline float BitsToFloat(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return std::isfinite(f) ? f : 0.0f;
}

inline uint32_t SimpleFnv1a(const uint8_t* data, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

inline FQuat ReconstructDropW(float x, float y, float z) {
    const double sq = static_cast<double>(x) * x + static_cast<double>(y) * y + static_cast<double>(z) * z;
    const double w = std::sqrt(std::max(0.0, 1.0 - sq));
    FQuat q(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z), w);
    return q.GetNormalized();
}

inline FQuat CanonicalizePositiveW(const FQuat& in_q) {
    FQuat q = in_q.GetNormalized();
    if (q.W < 0.0) {
        q.X = -q.X; q.Y = -q.Y; q.Z = -q.Z; q.W = -q.W;
    }
    return q;
}

inline uint32_t QuantizeNorm(float norm, uint32_t num_bits) {
    if (num_bits == 0u) return 0u;
    const float clamped = std::clamp(norm, 0.0f, 1.0f);
    const double max_v = static_cast<double>((1ULL << num_bits) - 1ULL);
    return static_cast<uint32_t>(std::llround(static_cast<double>(clamped) * max_v));
}

inline float DequantizeNorm(uint32_t raw, uint32_t num_bits) {
    if (num_bits == 0u) return 0.0f;
    const double max_v = static_cast<double>((1ULL << num_bits) - 1ULL);
    return static_cast<float>(static_cast<double>(raw) / max_v);
}

enum class ESubTrackState : uint8_t { Default = 0, Constant = 1, Animated = 2 };

struct SubTrackClipRange {
    float min_v[4]{};
    float extent[4]{};
    uint32_t num_comps = 3;
};

} // namespace

bool DecodeAclCompressedTracks(const uint8_t* data,
                               size_t size,
                               const std::vector<std::string>& track_bone_names,
                               UAnimSequence* out_anim,
                               FAclDecodeStats* out_stats,
                               std::string* out_error) {
    if (!data || !out_anim || size < sizeof(AclRawBufferHeader) + sizeof(AclCompressedTracksHeader) + sizeof(AclTransformTracksHeader)) {
        if (out_error) *out_error = "ACL buffer too small";
        return false;
    }

    AclRawBufferHeader rbh{};
    AclCompressedTracksHeader cth{};
    AclTransformTracksHeader tth{};
    std::memcpy(&rbh, data, sizeof(rbh));
    std::memcpy(&cth, data + sizeof(rbh), sizeof(cth));
    const size_t tth_base = sizeof(rbh) + sizeof(cth);
    std::memcpy(&tth, data + tth_base, sizeof(tth));

    if (cth.tag != kAclCompressedTracksTagV20 && cth.tag != kAclCompressedTracksTagV21) {
        if (out_error) *out_error = "Invalid ACL compressed_tracks tag";
        return false;
    }
    if (rbh.size < tth_base + sizeof(tth) || rbh.size > size) {
        if (out_error) *out_error = "ACL buffer size out of bounds";
        return false;
    }
    if (cth.num_tracks == 0u || cth.num_tracks > 4096u || cth.num_samples == 0u || cth.num_samples > 200000u) {
        if (out_error) *out_error = "ACL track/sample counts out of range";
        return false;
    }
    if (tth.num_segments == 0u || tth.num_segments > 8192u) {
        if (out_error) *out_error = "ACL segment count out of range";
        return false;
    }

    const bool has_scale = (cth.misc_packed & 0x1u) != 0u;
    const auto rot_fmt = static_cast<EAclRotationFormat>((cth.misc_packed >> 1u) & 0x7u);
    const auto trans_fmt = static_cast<EAclVectorFormat>((cth.misc_packed >> 4u) & 0x3u);
    const auto scale_fmt = static_cast<EAclVectorFormat>((cth.misc_packed >> 6u) & 0x3u);
    const bool has_clip_range = (tth.flags & 0x1u) != 0u;
    const bool has_seg_range = (tth.flags & 0x2u) != 0u;

    const uint32_t subtracks_per_bone = has_scale ? 3u : 2u;
    const uint32_t total_subtracks = cth.num_tracks * subtracks_per_bone;
    const uint32_t bitset_words = BitsetNumWords(total_subtracks);
    const size_t bitset_bytes = static_cast<size_t>(bitset_words) * 4u;

    auto ptrAt = [&](uint32_t rel_off, size_t need) -> const uint8_t* {
        const size_t abs_off = tth_base + static_cast<size_t>(rel_off);
        if (abs_off + need > rbh.size) return nullptr;
        return data + abs_off;
    };

    const uint8_t* def_bs_ptr = ptrAt(tth.default_tracks_bitset_offset, bitset_bytes);
    const uint8_t* cst_bs_ptr = ptrAt(tth.constant_tracks_bitset_offset, bitset_bytes);
    const uint8_t* seg_hdrs_ptr = ptrAt(tth.segment_headers_offset, static_cast<size_t>(tth.num_segments) * sizeof(AclSegmentHeader));
    if (!def_bs_ptr || !cst_bs_ptr || !seg_hdrs_ptr) {
        if (out_error) *out_error = "ACL bitset or segment header offset out of bounds";
        return false;
    }

    std::vector<uint32_t> def_bs(bitset_words, 0u);
    std::vector<uint32_t> cst_bs(bitset_words, 0u);
    std::memcpy(def_bs.data(), def_bs_ptr, bitset_bytes);
    std::memcpy(cst_bs.data(), cst_bs_ptr, bitset_bytes);

    std::vector<AclSegmentHeader> seg_hdrs(tth.num_segments);
    std::memcpy(seg_hdrs.data(), seg_hdrs_ptr, static_cast<size_t>(tth.num_segments) * sizeof(AclSegmentHeader));

    // Classify every sub-track (rot/trans/scale) and read constant data + clip ranges
    std::vector<ESubTrackState> states(total_subtracks, ESubTrackState::Default);
    std::vector<int32_t> anim_index_map(total_subtracks, -1);

    const uint32_t rot_comps = (rot_fmt == EAclRotationFormat::QuatDropWFull || rot_fmt == EAclRotationFormat::QuatDropWVariable) ? 3u : 4u;
    size_t const_cursor = tth_base + static_cast<size_t>(tth.constant_track_data_offset);
    size_t clip_range_cursor = tth_base + static_cast<size_t>(tth.clip_range_data_offset);

    std::vector<FQuat> const_rots(cth.num_tracks, FQuat::Identity);
    std::vector<FVector> const_trans(cth.num_tracks, FVector::ZeroVector);
    std::vector<FVector> const_scales(cth.num_tracks, FVector(1.0, 1.0, 1.0));
    std::vector<SubTrackClipRange> clip_ranges;

    uint32_t cnt_def = 0, cnt_cst = 0, cnt_anim = 0;

    for (uint32_t t = 0; t < cth.num_tracks; ++t) {
        for (uint32_t st = 0; st < subtracks_per_bone; ++st) {
            const uint32_t idx = t * subtracks_per_bone + st;
            const bool is_def = BitsetTest(def_bs.data(), bitset_words, idx);
            const bool is_cst = BitsetTest(cst_bs.data(), bitset_words, idx);
            if (is_def) {
                states[idx] = ESubTrackState::Default;
                cnt_def++;
            } else if (is_cst) {
                states[idx] = ESubTrackState::Constant;
                cnt_cst++;
                const uint32_t ncomp = (st == 0u) ? rot_comps : 3u;
                if (const_cursor + ncomp * 4u > rbh.size) {
                    if (out_error) *out_error = "ACL constant track data truncated";
                    return false;
                }
                float vals[4] = {0.f, 0.f, 0.f, 1.f};
                std::memcpy(vals, data + const_cursor, ncomp * 4u);
                const_cursor += ncomp * 4u;
                if (st == 0u) {
                    const_rots[t] = (rot_comps == 3u)
                        ? ReconstructDropW(vals[0], vals[1], vals[2])
                        : FQuat(vals[0], vals[1], vals[2], vals[3]).GetNormalized();
                } else if (st == 1u) {
                    const_trans[t] = FVector(vals[0], vals[1], vals[2]);
                } else {
                    const_scales[t] = FVector(vals[0], vals[1], vals[2]);
                }
            } else {
                states[idx] = ESubTrackState::Animated;
                anim_index_map[idx] = static_cast<int32_t>(cnt_anim++);
                SubTrackClipRange cr{};
                cr.num_comps = (st == 0u) ? rot_comps : 3u;
                if (has_clip_range) {
                    if (clip_range_cursor + cr.num_comps * 8u > rbh.size) {
                        if (out_error) *out_error = "ACL clip range data truncated";
                        return false;
                    }
                    for (uint32_t c = 0; c < cr.num_comps; ++c) {
                        std::memcpy(&cr.min_v[c], data + clip_range_cursor, 4u);
                        clip_range_cursor += 4u;
                    }
                    for (uint32_t c = 0; c < cr.num_comps; ++c) {
                        std::memcpy(&cr.extent[c], data + clip_range_cursor, 4u);
                        clip_range_cursor += 4u;
                    }
                }
                clip_ranges.push_back(cr);
            }
        }
    }

    // Prepare output tracks
    out_anim->BoneTracks.Empty();
    out_anim->BoneTracks.Reserve(static_cast<int32>(cth.num_tracks));
    for (uint32_t t = 0; t < cth.num_tracks; ++t) {
        FRawAnimSequenceTrack tr;
        std::string bname = (t < track_bone_names.size() && !track_bone_names[t].empty())
            ? track_bone_names[t]
            : ("Bone_" + std::to_string(t));
        tr.BoneName = FName(bname.c_str());
        tr.RotKeys.SetNum(static_cast<int32>(cth.num_samples));
        tr.PosKeys.SetNum(static_cast<int32>(cth.num_samples));
        tr.ScaleKeys.SetNum(static_cast<int32>(cth.num_samples));
        for (uint32_t s = 0; s < cth.num_samples; ++s) {
            tr.RotKeys[static_cast<int32>(s)] = const_rots[t];
            tr.PosKeys[static_cast<int32>(s)] = const_trans[t];
            tr.ScaleKeys[static_cast<int32>(s)] = const_scales[t];
        }
        out_anim->BoneTracks.Add(std::move(tr));
    }

    // Decode animated segments
    uint32_t sample_base = 0u;
    for (uint32_t seg_idx = 0; seg_idx < tth.num_segments && sample_base < cth.num_samples; ++seg_idx) {
        const AclSegmentHeader& sh = seg_hdrs[seg_idx];
        const uint32_t seg_samples = std::min(sh.num_samples, cth.num_samples - sample_base);
        if (cnt_anim == 0u) {
            sample_base += seg_samples;
            continue;
        }

        const uint8_t* fmt_ptr = ptrAt(sh.format_per_track_data_offset, cnt_anim);
        if (!fmt_ptr) {
            if (out_error) *out_error = "ACL segment format table out of bounds";
            return false;
        }

        std::vector<SubTrackClipRange> seg_ranges = clip_ranges;
        if (has_seg_range) {
            size_t total_seg_range_bytes = 0u;
            for (const auto& cr : clip_ranges) total_seg_range_bytes += static_cast<size_t>(cr.num_comps) * 2u;
            const uint8_t* sr_ptr = ptrAt(sh.range_data_offset, total_seg_range_bytes);
            if (!sr_ptr) {
                if (out_error) *out_error = "ACL segment range data out of bounds";
                return false;
            }
            size_t sroff = 0u;
            for (uint32_t ai = 0; ai < cnt_anim; ++ai) {
                const uint32_t nc = clip_ranges[ai].num_comps;
                for (uint32_t c = 0; c < nc; ++c) {
                    const float seg_min_norm = static_cast<float>(sr_ptr[sroff++]) / 255.0f;
                    const float seg_ext_norm = static_cast<float>(sr_ptr[sroff++]) / 255.0f;
                    seg_ranges[ai].min_v[c] = clip_ranges[ai].min_v[c] + seg_min_norm * clip_ranges[ai].extent[c];
                    seg_ranges[ai].extent[c] = seg_ext_norm * clip_ranges[ai].extent[c];
                }
            }
        }

        const size_t pose_bytes = (static_cast<size_t>(sh.animated_pose_bit_size) * seg_samples + 7u) / 8u;
        const uint8_t* track_data_ptr = ptrAt(sh.track_data_offset, pose_bytes);
        if (!track_data_ptr) {
            if (out_error) *out_error = "ACL segment track bitstream out of bounds";
            return false;
        }

        AclBitReader br(track_data_ptr, rbh.size - (tth_base + static_cast<size_t>(sh.track_data_offset)));

        for (uint32_t local_s = 0; local_s < seg_samples; ++local_s) {
            const int32 dst_s = static_cast<int32>(sample_base + local_s);
            for (uint32_t t = 0; t < cth.num_tracks; ++t) {
                for (uint32_t st = 0; st < subtracks_per_bone; ++st) {
                    const uint32_t idx = t * subtracks_per_bone + st;
                    if (states[idx] != ESubTrackState::Animated) continue;
                    const uint32_t ai = static_cast<uint32_t>(anim_index_map[idx]);
                    const uint8_t br_idx = fmt_ptr[ai];
                    const uint32_t nbits = (br_idx < 19u) ? static_cast<uint32_t>(kAclBitRateNumBits[br_idx]) : 32u;
                    const SubTrackClipRange& sr = seg_ranges[ai];

                    float comps[4] = {0.f, 0.f, 0.f, 1.f};
                    for (uint32_t c = 0; c < sr.num_comps; ++c) {
                        uint32_t raw = 0u;
                        if (!br.ReadBits(nbits, raw)) {
                            if (out_error) *out_error = "ACL bitstream underrun";
                            return false;
                        }
                        if (nbits == 32u) {
                            comps[c] = BitsToFloat(raw);
                        } else if (nbits == 0u) {
                            comps[c] = sr.min_v[c];
                        } else {
                            comps[c] = sr.min_v[c] + DequantizeNorm(raw, nbits) * sr.extent[c];
                        }
                    }

                    FRawAnimSequenceTrack& dst = out_anim->BoneTracks[static_cast<int32>(t)];
                    if (st == 0u) {
                        dst.RotKeys[dst_s] = (sr.num_comps == 3u)
                            ? ReconstructDropW(comps[0], comps[1], comps[2])
                            : FQuat(comps[0], comps[1], comps[2], comps[3]).GetNormalized();
                    } else if (st == 1u) {
                        dst.PosKeys[dst_s] = FVector(comps[0], comps[1], comps[2]);
                    } else {
                        dst.ScaleKeys[dst_s] = FVector(comps[0], comps[1], comps[2]);
                    }
                }
            }
        }
        sample_base += seg_samples;
    }

    const float rate = (cth.sample_rate > 1e-3f) ? cth.sample_rate : 30.0f;
    const float dur = (cth.num_samples > 1u) ? (static_cast<float>(cth.num_samples - 1u) / rate) : (1.0f / rate);
    out_anim->SequenceLength = std::max(dur, 1.0f / 60.0f);

    if (out_stats) {
        out_stats->num_tracks = cth.num_tracks;
        out_stats->num_samples = cth.num_samples;
        out_stats->num_segments = tth.num_segments;
        out_stats->sample_rate = rate;
        out_stats->duration_s = out_anim->SequenceLength;
        out_stats->default_subtracks = cnt_def;
        out_stats->constant_subtracks = cnt_cst;
        out_stats->animated_subtracks = cnt_anim;
        out_stats->rotation_format = static_cast<uint8_t>(rot_fmt);
        out_stats->translation_format = static_cast<uint8_t>(trans_fmt);
        out_stats->scale_format = static_cast<uint8_t>(scale_fmt);
        out_stats->has_scale = has_scale;
    }
    return true;
}

bool ScanAndDecodeEmbeddedAcl(const uint8_t* data,
                              size_t size,
                              const std::vector<std::string>& track_bone_names,
                              UAnimSequence* out_anim,
                              FAclDecodeStats* out_stats) {
    if (!data || !out_anim || size < sizeof(AclRawBufferHeader) + sizeof(AclCompressedTracksHeader) + sizeof(AclTransformTracksHeader)) {
        return false;
    }
    for (size_t off = sizeof(AclRawBufferHeader); off + sizeof(AclCompressedTracksHeader) <= size; off += 4u) {
        uint32_t tag = 0u;
        std::memcpy(&tag, data + off, 4u);
        if (tag != kAclCompressedTracksTagV20 && tag != kAclCompressedTracksTagV21) continue;
        const size_t base = off - sizeof(AclRawBufferHeader);
        uint32_t buf_sz = 0u;
        std::memcpy(&buf_sz, data + base, 4u);
        if (buf_sz < sizeof(AclRawBufferHeader) + sizeof(AclCompressedTracksHeader) + sizeof(AclTransformTracksHeader)) continue;
        if (base + buf_sz > size) continue;
        if (DecodeAclCompressedTracks(data + base, buf_sz, track_bone_names, out_anim, out_stats, nullptr)) {
            return true;
        }
    }
    return false;
}

bool EncodeAclCompressedTracks(const UAnimSequence& anim,
                               EAclRotationFormat rot_fmt,
                               uint8_t bit_rate_index,
                               uint32_t samples_per_segment,
                               std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    if (anim.BoneTracks.IsEmpty()) return false;

    const uint32_t num_tracks = static_cast<uint32_t>(anim.BoneTracks.Num());
    uint32_t num_samples = 1u;
    bool has_scale = false;
    for (const auto& tr : anim.BoneTracks) {
        num_samples = std::max<uint32_t>(num_samples, static_cast<uint32_t>(tr.RotKeys.Num()));
        num_samples = std::max<uint32_t>(num_samples, static_cast<uint32_t>(tr.PosKeys.Num()));
        num_samples = std::max<uint32_t>(num_samples, static_cast<uint32_t>(tr.ScaleKeys.Num()));
        for (const FVector& sc : tr.ScaleKeys) {
            if ((sc - FVector(1.0, 1.0, 1.0)).SizeSquared() > 1e-6) has_scale = true;
        }
    }

    const uint32_t seg_size = std::max<uint32_t>(1u, samples_per_segment);
    const uint32_t num_segments = (num_samples + seg_size - 1u) / seg_size;
    const uint32_t subtracks_per_bone = has_scale ? 3u : 2u;
    const uint32_t total_subtracks = num_tracks * subtracks_per_bone;
    const uint32_t bitset_words = BitsetNumWords(total_subtracks);
    const uint32_t rot_comps = (rot_fmt == EAclRotationFormat::QuatDropWFull || rot_fmt == EAclRotationFormat::QuatDropWVariable) ? 3u : 4u;
    const uint8_t eff_br = std::min<uint8_t>(bit_rate_index, 18u);
    const uint32_t eff_bits = kAclBitRateNumBits[eff_br];

    auto sampleRot = [&](uint32_t t, uint32_t s) -> FQuat {
        const auto& rk = anim.BoneTracks[static_cast<int32>(t)].RotKeys;
        if (rk.IsEmpty()) return FQuat::Identity;
        const FQuat q = rk[static_cast<int32>(std::min<uint32_t>(s, static_cast<uint32_t>(rk.Num() - 1)))];
        return CanonicalizePositiveW(q);
    };
    auto samplePos = [&](uint32_t t, uint32_t s) -> FVector {
        const auto& pk = anim.BoneTracks[static_cast<int32>(t)].PosKeys;
        if (pk.IsEmpty()) return FVector::ZeroVector;
        return pk[static_cast<int32>(std::min<uint32_t>(s, static_cast<uint32_t>(pk.Num() - 1)))];
    };
    auto sampleScale = [&](uint32_t t, uint32_t s) -> FVector {
        const auto& sk = anim.BoneTracks[static_cast<int32>(t)].ScaleKeys;
        if (sk.IsEmpty()) return FVector(1.0, 1.0, 1.0);
        return sk[static_cast<int32>(std::min<uint32_t>(s, static_cast<uint32_t>(sk.Num() - 1)))];
    };

    std::vector<uint32_t> def_bs(bitset_words, 0u);
    std::vector<uint32_t> cst_bs(bitset_words, 0u);
    std::vector<ESubTrackState> states(total_subtracks, ESubTrackState::Default);
    std::vector<float> const_data;
    std::vector<SubTrackClipRange> clip_ranges;
    struct AnimRef { uint32_t t; uint32_t st; uint32_t ncomp; };
    std::vector<AnimRef> anim_refs;

    for (uint32_t t = 0; t < num_tracks; ++t) {
        for (uint32_t st = 0; st < subtracks_per_bone; ++st) {
            const uint32_t idx = t * subtracks_per_bone + st;
            const uint32_t ncomp = (st == 0u) ? rot_comps : 3u;
            float mn[4] = {1e30f, 1e30f, 1e30f, 1e30f};
            float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            float first[4] = {0.f, 0.f, 0.f, 1.f};
            bool all_default = true;
            for (uint32_t s = 0; s < num_samples; ++s) {
                float v[4] = {0.f, 0.f, 0.f, 1.f};
                if (st == 0u) {
                    FQuat q = sampleRot(t, s);
                    v[0] = static_cast<float>(q.X); v[1] = static_cast<float>(q.Y);
                    v[2] = static_cast<float>(q.Z); v[3] = static_cast<float>(q.W);
                    if (std::fabs(v[0]) > 1e-5f || std::fabs(v[1]) > 1e-5f || std::fabs(v[2]) > 1e-5f) all_default = false;
                } else if (st == 1u) {
                    FVector p = samplePos(t, s);
                    v[0] = static_cast<float>(p.X); v[1] = static_cast<float>(p.Y); v[2] = static_cast<float>(p.Z);
                    if (p.SizeSquared() > 1e-8) all_default = false;
                } else {
                    FVector sc = sampleScale(t, s);
                    v[0] = static_cast<float>(sc.X); v[1] = static_cast<float>(sc.Y); v[2] = static_cast<float>(sc.Z);
                    if ((sc - FVector(1.0, 1.0, 1.0)).SizeSquared() > 1e-8) all_default = false;
                }
                if (s == 0u) std::memcpy(first, v, sizeof(first));
                for (uint32_t c = 0; c < ncomp; ++c) {
                    mn[c] = std::min(mn[c], v[c]);
                    mx[c] = std::max(mx[c], v[c]);
                }
            }
            bool is_const = true;
            for (uint32_t c = 0; c < ncomp; ++c) {
                if (mx[c] - mn[c] > 1e-5f) is_const = false;
            }
            if (all_default) {
                BitsetSet(def_bs, idx);
                states[idx] = ESubTrackState::Default;
            } else if (is_const) {
                BitsetSet(cst_bs, idx);
                states[idx] = ESubTrackState::Constant;
                for (uint32_t c = 0; c < ncomp; ++c) const_data.push_back(first[c]);
            } else {
                states[idx] = ESubTrackState::Animated;
                SubTrackClipRange cr{};
                cr.num_comps = ncomp;
                for (uint32_t c = 0; c < ncomp; ++c) {
                    cr.min_v[c] = mn[c];
                    cr.extent[c] = std::max(mx[c] - mn[c], 1e-6f);
                }
                clip_ranges.push_back(cr);
                anim_refs.push_back({t, st, ncomp});
            }
        }
    }

    // Build payload relative to transform_tracks_header
    std::vector<uint8_t> payload(sizeof(AclTransformTracksHeader), 0u);
    auto align4 = [&]() { while (payload.size() & 3u) payload.push_back(0u); };
    auto appendRaw = [&](const void* src, size_t n) -> uint32_t {
        align4();
        const uint32_t off = static_cast<uint32_t>(payload.size());
        const auto* p = static_cast<const uint8_t*>(src);
        payload.insert(payload.end(), p, p + n);
        return off;
    };

    const uint32_t seg_hdrs_off = static_cast<uint32_t>(payload.size());
    payload.resize(payload.size() + static_cast<size_t>(num_segments) * sizeof(AclSegmentHeader), 0u);

    const uint32_t def_bs_off = appendRaw(def_bs.data(), def_bs.size() * 4u);
    const uint32_t cst_bs_off = appendRaw(cst_bs.data(), cst_bs.size() * 4u);
    const uint32_t cst_data_off = const_data.empty()
        ? static_cast<uint32_t>(payload.size())
        : appendRaw(const_data.data(), const_data.size() * 4u);

    align4();
    const uint32_t clip_range_off = static_cast<uint32_t>(payload.size());
    for (const auto& cr : clip_ranges) {
        const auto* pmn = reinterpret_cast<const uint8_t*>(cr.min_v);
        const auto* pex = reinterpret_cast<const uint8_t*>(cr.extent);
        payload.insert(payload.end(), pmn, pmn + cr.num_comps * 4u);
        payload.insert(payload.end(), pex, pex + cr.num_comps * 4u);
    }

    std::vector<AclSegmentHeader> seg_hdrs(num_segments);
    for (uint32_t seg_idx = 0; seg_idx < num_segments; ++seg_idx) {
        const uint32_t s0 = seg_idx * seg_size;
        const uint32_t scnt = std::min(seg_size, num_samples - s0);
        AclSegmentHeader& sh = seg_hdrs[seg_idx];
        sh.num_samples = scnt;

        if (anim_refs.empty()) continue;

        std::vector<uint8_t> fmts(anim_refs.size(), eff_br);
        sh.format_per_track_data_offset = appendRaw(fmts.data(), fmts.size());

        // Compute segment ranges (quantized to uint8_t relative to clip range)
        std::vector<uint8_t> seg_range_bytes;
        std::vector<SubTrackClipRange> eff_seg_ranges(anim_refs.size());
        for (size_t ai = 0; ai < anim_refs.size(); ++ai) {
            const auto& ar = anim_refs[ai];
            const auto& cr = clip_ranges[ai];
            float smn[4] = {1e30f, 1e30f, 1e30f, 1e30f};
            float smx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            for (uint32_t ls = 0; ls < scnt; ++ls) {
                float v[4] = {0.f, 0.f, 0.f, 1.f};
                if (ar.st == 0u) {
                    FQuat q = sampleRot(ar.t, s0 + ls);
                    v[0] = static_cast<float>(q.X); v[1] = static_cast<float>(q.Y);
                    v[2] = static_cast<float>(q.Z); v[3] = static_cast<float>(q.W);
                } else if (ar.st == 1u) {
                    FVector p = samplePos(ar.t, s0 + ls);
                    v[0] = static_cast<float>(p.X); v[1] = static_cast<float>(p.Y); v[2] = static_cast<float>(p.Z);
                } else {
                    FVector sc = sampleScale(ar.t, s0 + ls);
                    v[0] = static_cast<float>(sc.X); v[1] = static_cast<float>(sc.Y); v[2] = static_cast<float>(sc.Z);
                }
                for (uint32_t c = 0; c < ar.ncomp; ++c) {
                    smn[c] = std::min(smn[c], v[c]);
                    smx[c] = std::max(smx[c], v[c]);
                }
            }
            eff_seg_ranges[ai].num_comps = ar.ncomp;
            for (uint32_t c = 0; c < ar.ncomp; ++c) {
                float mn_norm = std::clamp((smn[c] - cr.min_v[c]) / cr.extent[c], 0.0f, 1.0f);
                uint8_t mn_u8 = static_cast<uint8_t>(std::floor(mn_norm * 255.0f));
                float q_min = cr.min_v[c] + (static_cast<float>(mn_u8) / 255.0f) * cr.extent[c];
                float ext_norm = std::clamp((smx[c] - q_min) / cr.extent[c], 0.0f, 1.0f);
                uint8_t ext_u8 = static_cast<uint8_t>(std::min<int>(255, static_cast<int>(std::ceil(ext_norm * 255.0f))));
                if (ext_u8 == 0u && smx[c] > q_min) ext_u8 = 1u;
                seg_range_bytes.push_back(mn_u8);
                seg_range_bytes.push_back(ext_u8);
                eff_seg_ranges[ai].min_v[c] = q_min;
                eff_seg_ranges[ai].extent[c] = (static_cast<float>(ext_u8) / 255.0f) * cr.extent[c];
            }
        }
        sh.range_data_offset = appendRaw(seg_range_bytes.data(), seg_range_bytes.size());

        AclBitWriter bw;
        uint32_t pose_bits = 0u;
        for (const auto& ar : anim_refs) pose_bits += ar.ncomp * eff_bits;
        sh.animated_pose_bit_size = pose_bits;

        for (uint32_t ls = 0; ls < scnt; ++ls) {
            for (size_t ai = 0; ai < anim_refs.size(); ++ai) {
                const auto& ar = anim_refs[ai];
                const auto& sr = eff_seg_ranges[ai];
                float v[4] = {0.f, 0.f, 0.f, 1.f};
                if (ar.st == 0u) {
                    FQuat q = sampleRot(ar.t, s0 + ls);
                    v[0] = static_cast<float>(q.X); v[1] = static_cast<float>(q.Y);
                    v[2] = static_cast<float>(q.Z); v[3] = static_cast<float>(q.W);
                } else if (ar.st == 1u) {
                    FVector p = samplePos(ar.t, s0 + ls);
                    v[0] = static_cast<float>(p.X); v[1] = static_cast<float>(p.Y); v[2] = static_cast<float>(p.Z);
                } else {
                    FVector sc = sampleScale(ar.t, s0 + ls);
                    v[0] = static_cast<float>(sc.X); v[1] = static_cast<float>(sc.Y); v[2] = static_cast<float>(sc.Z);
                }
                for (uint32_t c = 0; c < ar.ncomp; ++c) {
                    if (eff_bits == 32u) {
                        bw.WriteBits(FloatToBits(v[c]), 32u);
                    } else if (eff_bits == 0u) {
                        // 0 bits written
                    } else {
                        float norm = (sr.extent[c] > 1e-8f) ? ((v[c] - sr.min_v[c]) / sr.extent[c]) : 0.0f;
                        bw.WriteBits(QuantizeNorm(norm, eff_bits), eff_bits);
                    }
                }
            }
        }
        sh.track_data_offset = appendRaw(bw.Bytes().data(), bw.Bytes().size());
    }

    std::memcpy(payload.data() + seg_hdrs_off, seg_hdrs.data(), seg_hdrs.size() * sizeof(AclSegmentHeader));

    AclTransformTracksHeader tth{};
    tth.num_segments = num_segments;
    tth.num_animated_subtracks = static_cast<uint32_t>(anim_refs.size());
    tth.segment_headers_offset = seg_hdrs_off;
    tth.default_tracks_bitset_offset = def_bs_off;
    tth.constant_tracks_bitset_offset = cst_bs_off;
    tth.constant_track_data_offset = cst_data_off;
    tth.clip_range_data_offset = clip_range_off;
    tth.flags = 0x3u; // clip + segment range reduction enabled
    std::memcpy(payload.data(), &tth, sizeof(tth));

    const float rate = (anim.SequenceLength > 1e-4f && num_samples > 1u)
        ? (static_cast<float>(num_samples - 1u) / anim.SequenceLength)
        : 30.0f;

    AclCompressedTracksHeader cth{};
    cth.tag = kAclCompressedTracksTagV20;
    cth.version = 0x0200u;
    cth.algorithm_type = 0u;
    cth.track_type = 12u;
    cth.num_tracks = num_tracks;
    cth.num_samples = num_samples;
    cth.sample_rate = rate;
    cth.misc_packed = (has_scale ? 1u : 0u)
                    | ((static_cast<uint32_t>(rot_fmt) & 0x7u) << 1u)
                    | ((static_cast<uint32_t>(EAclVectorFormat::Vector3Variable) & 0x3u) << 4u)
                    | ((static_cast<uint32_t>(EAclVectorFormat::Vector3Variable) & 0x3u) << 6u);

    const uint32_t total_size = static_cast<uint32_t>(sizeof(AclRawBufferHeader) + sizeof(AclCompressedTracksHeader) + payload.size());
    out_blob.resize(total_size, 0u);
    std::memcpy(out_blob.data() + sizeof(AclRawBufferHeader), &cth, sizeof(cth));
    std::memcpy(out_blob.data() + sizeof(AclRawBufferHeader) + sizeof(cth), payload.data(), payload.size());

    AclRawBufferHeader rbh{};
    rbh.size = total_size;
    rbh.hash = SimpleFnv1a(out_blob.data() + sizeof(rbh), total_size - sizeof(rbh));
    std::memcpy(out_blob.data(), &rbh, sizeof(rbh));
    return true;
}

} // namespace ooovio
