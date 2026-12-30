#pragma once

#include "ooovio/uuid7.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

struct DdcStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t puts = 0;
    uint64_t bytes_read = 0;
    uint64_t bytes_written = 0;
    uint64_t evictions = 0;
};

// Persistent BLAKE3 content-addressed Derived Data Cache (DDC) on disk.
// Format: magic[4] = "VDDC", uint32 version = 1, uint64 payload_size, uint8 blake3[32], payload bytes.
// Atomic temp-file + rename writes guarantee crash safety across concurrent processes.
class DerivedDataCache {
public:
    static DerivedDataCache& Get();

    void SetCacheDir(const std::string& dir_path);
    std::string GetCacheDir() const;

    void SetEnabled(bool enabled);
    bool IsEnabled() const;

    // Deterministic 64-hex BLAKE3 key from domain string + binary payload + optional salt values.
    static std::string ComputeKey(const char* domain,
                                  const void* data,
                                  size_t len,
                                  uint64_t salt0 = 0,
                                  uint64_t salt1 = 0);

    bool Put(const std::string& key_hex, const void* payload, size_t payload_bytes);
    bool Get(const std::string& key_hex, std::vector<uint8_t>& out_payload);
    bool Contains(const std::string& key_hex) const;

    // Evict oldest-modified entries until total cache disk footprint <= max_bytes.
    uint64_t EnforceMaxSizeBytes(uint64_t max_bytes);

    DdcStats GetStats() const;
    void ResetStats();

private:
    DerivedDataCache();
    std::string EntryPathUnlocked(const std::string& key_hex) const;
};

} // namespace ooovio
