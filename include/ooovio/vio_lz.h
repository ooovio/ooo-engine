#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

// Clean-room VioLZ decompressor (standard VioLZ bitstream, decoder type 0x06)
// Returns decompressed byte count on success, or -1 on error.
int64_t VioLzDecompress(const uint8_t* src, size_t src_len,
                         uint8_t* dst, size_t dst_len);

struct CompressedBufferInfo {
    uint32_t crc32 = 0;
    uint8_t method = 0;
    uint8_t level = 0;
    uint8_t compressor = 0;
    uint32_t block_size = 0;
    uint32_t block_count = 0;
    uint64_t raw_size = 0;
    uint64_t compressed_size = 0;
    uint8_t raw_hash[32]{}; // BLAKE3-256 of uncompressed payload
};

// Decompress a ooovio FCompressedBuffer (magic 0xB7756362 big-endian).
// Verifies BLAKE3-256 RawHash when verify_hash is true.
bool DecompressCompressedBuffer(const uint8_t* data, size_t size,
                                  std::vector<uint8_t>& out_raw,
                                  CompressedBufferInfo* out_info = nullptr,
                                  bool verify_hash = true,
                                  std::string* out_error = nullptr);

} // namespace ooovio
