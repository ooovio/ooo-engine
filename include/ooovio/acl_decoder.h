#pragma once

#include "ue/Animation/AnimSequence.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

// Open ACL (AnimCompressionLibrary) v2.0 / v2.1 compressed_tracks magic tags
inline constexpr uint32_t kAclCompressedTracksTagV20 = 0xac10ac10u;
inline constexpr uint32_t kAclCompressedTracksTagV21 = 0xac10ac11u;

// Standard ACL variable bit-rate table (19 entries: index 0 = 0 bits, 1..14 = 3..16 bits, 15 = 19, 16 = 23, 17..18 = 32)
inline constexpr uint8_t kAclBitRateNumBits[19] = {
    0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 23, 32, 32
};

enum class EAclRotationFormat : uint8_t {
    QuatFull          = 0,
    QuatDropWFull     = 1,
    QuatDropWVariable = 2,
    QuatFullVariable  = 3,
};

enum class EAclVectorFormat : uint8_t {
    Vector3Full     = 0,
    Vector3Variable = 1,
};

struct FAclDecodeStats {
    uint32_t num_tracks = 0;
    uint32_t num_samples = 0;
    uint32_t num_segments = 0;
    float sample_rate = 30.0f;
    float duration_s = 0.0f;
    uint32_t default_subtracks = 0;
    uint32_t constant_subtracks = 0;
    uint32_t animated_subtracks = 0;
    uint8_t rotation_format = 0;
    uint8_t translation_format = 0;
    uint8_t scale_format = 0;
    bool has_scale = false;
};

// Decode an ACL v2.0 / v2.1 compressed_tracks buffer into UAnimSequence::BoneTracks.
bool DecodeAclCompressedTracks(const uint8_t* data,
                               size_t size,
                               const std::vector<std::string>& track_bone_names,
                               UAnimSequence* out_anim,
                               FAclDecodeStats* out_stats = nullptr,
                               std::string* out_error = nullptr);

// Scan a binary export / package trailer for an embedded ACL compressed_tracks blob and decode it.
bool ScanAndDecodeEmbeddedAcl(const uint8_t* data,
                              size_t size,
                              const std::vector<std::string>& track_bone_names,
                              UAnimSequence* out_anim,
                              FAclDecodeStats* out_stats = nullptr);

// Encode a UAnimSequence into a standard ACL v2.0 compressed_tracks binary blob (multi-segment,
// default/constant/variable bit-rate, clip + segment range reduction, drop-W or full quaternion).
bool EncodeAclCompressedTracks(const UAnimSequence& anim,
                               EAclRotationFormat rot_fmt,
                               uint8_t bit_rate_index,
                               uint32_t samples_per_segment,
                               std::vector<uint8_t>& out_blob);

} // namespace ooovio
