#include "ooovio/ddc.h"
#include "ue/Hash/Blake3.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <vector>

namespace fs = std::filesystem;

namespace ooovio {
namespace {

static constexpr uint8_t kDdcMagic[4] = {'V', 'D', 'D', 'C'};
static constexpr uint32_t kDdcVersion = 1u;

#pragma pack(push, 1)
struct DdcFileHeader {
    uint8_t magic[4];
    uint32_t version;
    uint64_t payload_size;
    uint8_t blake3[32];
};
#pragma pack(pop)
static_assert(sizeof(DdcFileHeader) == 48, "DdcFileHeader must be 48 bytes");

struct DdcState {
    mutable std::mutex mutex;
    std::string cache_dir;
    bool enabled = true;
    DdcStats stats{};
};

DdcState& State() {
    static DdcState S;
    return S;
}

static bool IsValidHexKey(const std::string& k) {
    if (k.size() < 8 || k.size() > 128) return false;
    for (char c : k) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
            return false;
        }
    }
    return true;
}

} // namespace

DerivedDataCache::DerivedDataCache() {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    if (st.cache_dir.empty()) {
        const char* env_dir = std::getenv("OOOVIO_DDC_DIR");
        if (env_dir && *env_dir) {
            st.cache_dir = env_dir;
        } else {
            std::error_code ec;
            fs::path base = fs::temp_directory_path(ec);
            st.cache_dir = (ec ? fs::path("/tmp") : base / "ooovio_ddc").string();
        }
    }
}

DerivedDataCache& DerivedDataCache::Get() {
    static DerivedDataCache Instance;
    return Instance;
}

void DerivedDataCache::SetCacheDir(const std::string& dir_path) {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    st.cache_dir = dir_path;
}

std::string DerivedDataCache::GetCacheDir() const {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    return st.cache_dir;
}

void DerivedDataCache::SetEnabled(bool enabled) {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    st.enabled = enabled;
}

bool DerivedDataCache::IsEnabled() const {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    return st.enabled;
}

std::string DerivedDataCache::ComputeKey(const char* domain,
                                         const void* data,
                                         size_t len,
                                         uint64_t salt0,
                                         uint64_t salt1) {
    OoovioBlake3Hasher h;
    ooovio_blake3_init(&h);
    if (domain && *domain) {
        ooovio_blake3_update(&h, domain, std::strlen(domain));
    }
    uint8_t sep = 0x1Fu;
    ooovio_blake3_update(&h, &sep, 1);
    ooovio_blake3_update(&h, &salt0, sizeof(salt0));
    ooovio_blake3_update(&h, &salt1, sizeof(salt1));
    if (data && len > 0) {
        ooovio_blake3_update(&h, data, len);
    }
    uint8_t digest[32];
    ooovio_blake3_finalize(&h, digest, 32);
    return FBlake3Hash(digest).ToHexStd();
}

std::string DerivedDataCache::EntryPathUnlocked(const std::string& key_hex) const {
    auto& st = State();
    fs::path p = fs::path(st.cache_dir) / key_hex.substr(0, 2) / (key_hex + ".vddc");
    return p.string();
}

bool DerivedDataCache::Put(const std::string& key_hex, const void* payload, size_t payload_bytes) {
    if (!IsValidHexKey(key_hex)) return false;
    if (payload_bytes > 0 && !payload) return false;

    std::string final_path;
    {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        if (!st.enabled || st.cache_dir.empty()) return false;
        final_path = EntryPathUnlocked(key_hex);
    }

    std::error_code ec;
    fs::path fp(final_path);
    fs::create_directories(fp.parent_path(), ec);
    if (ec) return false;

    DdcFileHeader hdr{};
    std::memcpy(hdr.magic, kDdcMagic, 4);
    hdr.version = kDdcVersion;
    hdr.payload_size = static_cast<uint64_t>(payload_bytes);
    if (payload_bytes > 0) {
        ooovio_blake3_hash(payload, payload_bytes, hdr.blake3);
    } else {
        ooovio_blake3_hash("", 0, hdr.blake3);
    }

    fs::path tmp_path = final_path + ".tmp." + Uuid7::New().ToString();
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (payload_bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(payload), static_cast<std::streamsize>(payload_bytes));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            fs::remove(tmp_path, ec);
            return false;
        }
    }

    fs::rename(tmp_path, fp, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return false;
    }

    {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.stats.puts++;
        st.stats.bytes_written += sizeof(hdr) + payload_bytes;
    }
    return true;
}

bool DerivedDataCache::Get(const std::string& key_hex, std::vector<uint8_t>& out_payload) {
    out_payload.clear();
    if (!IsValidHexKey(key_hex)) return false;

    std::string final_path;
    {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        if (!st.enabled || st.cache_dir.empty()) return false;
        final_path = EntryPathUnlocked(key_hex);
    }

    std::ifstream ifs(final_path, std::ios::binary);
    if (!ifs) {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.stats.misses++;
        return false;
    }

    DdcFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, kDdcMagic, 4) != 0 || hdr.version != kDdcVersion ||
        hdr.payload_size > (512ULL * 1024ULL * 1024ULL)) {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.stats.misses++;
        return false;
    }

    out_payload.resize(static_cast<size_t>(hdr.payload_size));
    if (hdr.payload_size > 0) {
        ifs.read(reinterpret_cast<char*>(out_payload.data()), static_cast<std::streamsize>(hdr.payload_size));
        if (!ifs) {
            out_payload.clear();
            auto& st = State();
            std::lock_guard<std::mutex> lk(st.mutex);
            st.stats.misses++;
            return false;
        }
    }

    uint8_t digest[32];
    if (!out_payload.empty()) ooovio_blake3_hash(out_payload.data(), out_payload.size(), digest);
    else ooovio_blake3_hash("", 0, digest);
    if (std::memcmp(digest, hdr.blake3, 32) != 0) {
        out_payload.clear();
        std::error_code ec;
        fs::remove(final_path, ec);
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.stats.misses++;
        return false;
    }

    // Touch mtime for LRU ordering (best-effort)
    std::error_code ec;
    fs::last_write_time(final_path, fs::file_time_type::clock::now(), ec);

    {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.stats.hits++;
        st.stats.bytes_read += sizeof(hdr) + out_payload.size();
    }
    return true;
}

bool DerivedDataCache::Contains(const std::string& key_hex) const {
    if (!IsValidHexKey(key_hex)) return false;
    std::string final_path;
    {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        if (!st.enabled || st.cache_dir.empty()) return false;
        final_path = EntryPathUnlocked(key_hex);
    }
    std::error_code ec;
    return fs::is_regular_file(final_path, ec);
}

uint64_t DerivedDataCache::EnforceMaxSizeBytes(uint64_t max_bytes) {
    std::string dir;
    {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        dir = st.cache_dir;
    }
    if (dir.empty()) return 0;

    struct EntryInfo {
        fs::path path;
        uint64_t size = 0;
        fs::file_time_type mtime{};
    };
    std::vector<EntryInfo> entries;
    uint64_t total_bytes = 0;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return 0;
    for (const auto& de : fs::recursive_directory_iterator(dir, ec)) {
        if (!de.is_regular_file(ec)) continue;
        if (de.path().extension() != ".vddc") continue;
        uint64_t fsz = de.file_size(ec);
        auto mt = de.last_write_time(ec);
        entries.push_back({de.path(), fsz, mt});
        total_bytes += fsz;
    }
    if (total_bytes <= max_bytes) return 0;

    // Sort oldest first for LRU eviction
    std::sort(entries.begin(), entries.end(), [](const EntryInfo& a, const EntryInfo& b) {
        return a.mtime < b.mtime;
    });

    uint64_t evicted = 0;
    for (const auto& e : entries) {
        if (total_bytes <= max_bytes) break;
        if (fs::remove(e.path, ec)) {
            total_bytes = (total_bytes > e.size) ? (total_bytes - e.size) : 0;
            evicted++;
        }
    }
    if (evicted > 0) {
        auto& st = State();
        std::lock_guard<std::mutex> lk(st.mutex);
        st.stats.evictions += evicted;
    }
    return evicted;
}

DdcStats DerivedDataCache::GetStats() const {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    return st.stats;
}

void DerivedDataCache::ResetStats() {
    auto& st = State();
    std::lock_guard<std::mutex> lk(st.mutex);
    st.stats = DdcStats{};
}

} // namespace ooovio
