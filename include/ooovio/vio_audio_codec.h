#pragma once

#include "ooovio/uuid7.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

// ============================================================================
// Ogg Container Demuxer & CRC-32 (RFC 3533)
// ============================================================================

struct OggPage {
    uint8_t version = 0;
    uint8_t header_type = 0; // 0x01 continued, 0x02 BOS, 0x04 EOS
    int64_t granule_position = -1;
    uint32_t bitstream_serial = 0;
    uint32_t page_sequence = 0;
    uint32_t checksum = 0;
    std::vector<uint8_t> segment_table;
    std::vector<uint8_t> body;
};

struct OggPacket {
    std::vector<uint8_t> data;
    int64_t granule_position = -1;
    uint32_t bitstream_serial = 0;
    bool bos = false;
    bool eos = false;
};

// Exact Ogg CRC-32 (polynomial 0x04C11DB7, MSB-first, zero initial value, no final XOR).
uint32_t ComputeOggCrc32(const uint8_t* data, size_t size);

// Demuxes an Ogg logical bitstream starting at `data` into reassembled packets,
// rejecting any page whose CRC-32 does not match its header checksum.
// Stops cleanly upon reaching the logical stream's EOS page (allowing embedded Ogg streams).
bool DemuxOggPackets(const uint8_t* data,
                     size_t size,
                     std::vector<OggPacket>& out_packets,
                     std::string* out_error = nullptr,
                     size_t* out_bytes_consumed = nullptr);

// ============================================================================
// Clean-Room Vorbis I Decoder & Test Encoder (Xiph Vorbis I Specification)
// ============================================================================

// Decodes a complete Ogg Vorbis I stream into interleaved float32 PCM (`[-1, 1]`).
bool DecodeOggVorbis(const uint8_t* data,
                     size_t size,
                     std::vector<float>& out_pcm,
                     int& out_sample_rate,
                     int& out_channels,
                     std::string* out_error = nullptr);

// Clean-room Vorbis I encoder (MDCT -> Floor1 -> Residue1 VQ -> Setup/Comment/ID headers -> CRC-32 Ogg).
bool EncodeTestOggVorbis(const std::vector<float>& mono_or_stereo_pcm,
                         int sample_rate,
                         int channels,
                         std::vector<uint8_t>& out_ogg);

// ============================================================================
// Clean-Room Ogg Opus Decoder & Test Encoder (RFC 7845 + RFC 6716)
// ============================================================================

// Decodes an Ogg Opus stream into 48 kHz interleaved float32 PCM with exact pre-skip
// trimming and Q7.8 output-gain scaling.
bool DecodeOggOpus(const uint8_t* data,
                   size_t size,
                   std::vector<float>& out_pcm,
                   int& out_sample_rate,
                   int& out_channels,
                   std::string* out_error = nullptr);

// Clean-room Ogg Opus encoder producing RFC 7845 + RFC 6716 compliant CELT MDCT range-coded streams.
bool EncodeTestOggOpus(const std::vector<float>& pcm_48k,
                       int channels,
                       std::vector<uint8_t>& out_ogg);

// ============================================================================
// Unified Auto-Detecting Entry Points (Vorbis / Opus + Embedded Stream Scanner)
// ============================================================================

// Auto-detects Ogg Vorbis vs Ogg Opus and decodes to interleaved float32 PCM.
// `out_codec` receives "vorbis" or "opus" when non-null.
bool DecodeOggAudio(const uint8_t* data,
                    size_t size,
                    std::vector<float>& out_pcm,
                    int& out_sample_rate,
                    int& out_channels,
                    std::string* out_codec = nullptr,
                    std::string* out_error = nullptr);

// Scans a binary buffer (e.g. packed asset bulk data) for an embedded "OggS" BOS stream
// and decodes the first valid Vorbis or Opus audio stream found.
bool FindAndDecodeEmbeddedOggAudio(const uint8_t* data,
                                   size_t size,
                                   std::vector<float>& out_pcm,
                                   int& out_sample_rate,
                                   int& out_channels,
                                   std::string* out_codec = nullptr,
                                   std::string* out_error = nullptr);

} // namespace ooovio
