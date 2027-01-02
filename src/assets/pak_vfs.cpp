#include "ooo/pak_vfs.h"
#include "ooo/asset_importer.h"
#include "ooo/zen_package.h"
#include "ooo/vio_lz.h"
#include "ooo/vio_net_replay.h"
#include "ue/Engine/Engine.h"
#include "ue/Hash/Blake3.h"

#include <zlib.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace ooo {

namespace {

constexpr uint32_t kPakMagic = 0x5A6F12E1u; // Pak footer magic
constexpr uint32_t kPakVersionOooV11 = 11u;
static const char kIoStoreMagic[16] = {'-','=','=','-','-','=','=','-','-','=','=','-','-','=','=','-'};
constexpr uint32_t kIoStoreTocVersion = 3u;
constexpr uint32_t kIoStoreTocHeaderSize = 144u;
constexpr uint32_t kIoStoreCompressionNameLen = 32u;

std::string NormalizeVfsPath(const std::string& p) {
    std::string r;
    r.reserve(p.size());
    for (char c : p) {
        if (c == '\\') c = '/';
        if (c == '/' && !r.empty() && r.back() == '/') continue;
        r.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    while (!r.empty() && r.front() == '/') r.erase(r.begin());
    while (r.rfind("../", 0) == 0) r.erase(0, 3);
    while (!r.empty() && r.back() == '/') r.pop_back();
    return r;
}

std::string HexFrom12(const uint8_t b[12]) {
    static const char* kHex = "0123456789abcdef";
    std::string out(24, '0');
    for (int i = 0; i < 12; ++i) {
        out[i * 2 + 0] = kHex[(b[i] >> 4) & 0xF];
        out[i * 2 + 1] = kHex[b[i] & 0xF];
    }
    return out;
}

uint64_t ReadU40BE(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 32) |
           (static_cast<uint64_t>(p[1]) << 24) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 8)  |
           static_cast<uint64_t>(p[4]);
}

void WriteU40BE(uint8_t* p, uint64_t v) {
    p[0] = static_cast<uint8_t>((v >> 32) & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 24) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 8)  & 0xFF);
    p[4] = static_cast<uint8_t>(v & 0xFF);
}

uint64_t ReadU40LE(const uint8_t* p) {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32);
}

void WriteU40LE(uint8_t* p, uint64_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
    p[4] = static_cast<uint8_t>((v >> 32) & 0xFF);
}

uint32_t ReadU24LE(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16);
}

void WriteU24LE(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
}

struct IoStoreCompressedBlock {
    uint64_t offset = 0;
    uint32_t compressed_size = 0;
    uint32_t uncompressed_size = 0;
    uint8_t  compression_method_index = 0; // 0=None, 1..N into compression_methods
};

struct IoStoreChunkSpan {
    uint64_t logical_offset = 0;
    uint64_t logical_length = 0;
};

struct MountedSource {
    Uuid7 source_id;
    std::string container_path;
    bool is_iostore = false;
    uint32_t iostore_block_size = 65536;
    std::vector<std::string> iostore_methods; // 1-based index maps to iostore_methods[idx - 1]
    std::vector<IoStoreCompressedBlock> iostore_blocks;
    std::vector<IoStoreChunkSpan> iostore_chunks;
};

struct MountedRecord {
    Uuid7 source_id;
    PakEntryInfo info;
};

struct PakVfsState {
    std::mutex mutex;
    std::unordered_map<Uuid7, MountedSource> sources;
    std::unordered_map<std::string, MountedRecord> files;
    std::unordered_map<std::string, MountedRecord> chunks_by_hex;
};

PakVfsState& State() {
    static PakVfsState S;
    return S;
}

template <typename T>
bool ReadPod(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

template <typename T>
void WritePod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

bool ReadFString(const uint8_t* data, size_t size, size_t& pos, std::string& out) {
    if (pos + 4 > size) return false;
    int32_t len = 0;
    std::memcpy(&len, data + pos, 4);
    pos += 4;
    if (len == 0) { out.clear(); return true; }
    if (len > 0) {
        size_t n = static_cast<size_t>(len);
        if (pos + n > size) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), (n > 0 && data[pos + n - 1] == 0) ? (n - 1) : n);
        pos += n;
        return true;
    }
    size_t u16_count = static_cast<size_t>(-len);
    if (pos + u16_count * 2 > size) return false;
    out.clear();
    out.reserve(u16_count);
    for (size_t i = 0; i < u16_count; ++i) {
        uint16_t ch = 0;
        std::memcpy(&ch, data + pos + i * 2, 2);
        if (ch == 0) break;
        out.push_back(ch < 128 ? static_cast<char>(ch) : '?');
    }
    pos += u16_count * 2;
    return true;
}

void WriteFString(std::vector<uint8_t>& buf, const std::string& s) {
    int32_t len = s.empty() ? 0 : static_cast<int32_t>(s.size() + 1);
    size_t off = buf.size();
    buf.resize(off + 4 + static_cast<size_t>(len));
    std::memcpy(buf.data() + off, &len, 4);
    if (len > 0) {
        std::memcpy(buf.data() + off + 4, s.data(), s.size());
        buf[off + 4 + s.size()] = 0;
    }
}

bool ReadIoStoreChunkBytes(const MountedSource& src, uint32_t entry_idx, std::vector<uint8_t>& out_bytes) {
    if (!src.is_iostore || entry_idx >= src.iostore_chunks.size()) return false;
    const auto& span = src.iostore_chunks[entry_idx];
    if (span.logical_length == 0) {
        out_bytes.clear();
        return true;
    }
    const uint64_t block_sz = std::max<uint64_t>(src.iostore_block_size, 1u);
    const uint64_t first_block = span.logical_offset / block_sz;
    const uint64_t last_block = (span.logical_offset + span.logical_length - 1u) / block_sz;
    if (last_block >= src.iostore_blocks.size()) return false;

    std::ifstream ucas(src.container_path, std::ios::binary);
    if (!ucas) return false;

    out_bytes.clear();
    out_bytes.reserve(static_cast<size_t>(span.logical_length));

    uint64_t remaining = span.logical_length;
    uint64_t offset_in_first = span.logical_offset % block_sz;

    for (uint64_t bi = first_block; bi <= last_block; ++bi) {
        const auto& blk = src.iostore_blocks[static_cast<size_t>(bi)];
        ucas.seekg(static_cast<std::streamoff>(blk.offset), std::ios::beg);
        std::vector<uint8_t> comp(blk.compressed_size);
        if (blk.compressed_size > 0 &&
            !ucas.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(blk.compressed_size))) {
            return false;
        }
        std::vector<uint8_t> raw;
        if (blk.compression_method_index == 0u) {
            raw = std::move(comp);
        } else {
            std::string mname;
            if (blk.compression_method_index >= 1u &&
                static_cast<size_t>(blk.compression_method_index - 1u) < src.iostore_methods.size()) {
                mname = src.iostore_methods[blk.compression_method_index - 1u];
                for (char& c : mname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            raw.resize(blk.uncompressed_size);
            if (mname == "zlib") {
                uLongf dlen = static_cast<uLongf>(raw.size());
                if (uncompress(raw.data(), &dlen, comp.data(), static_cast<uLong>(comp.size())) != Z_OK ||
                    dlen != raw.size()) {
                    return false;
                }
            } else if (mname == "violz" || mname == "lz4") {
                int64_t dec = VioLzDecompress(comp.data(), comp.size(), raw.data(), raw.size());
                if (dec != static_cast<int64_t>(raw.size())) return false;
            } else {
                // Unknown codec
                return false;
            }
        }
        const size_t start = (bi == first_block) ? static_cast<size_t>(offset_in_first) : 0u;
        if (start > raw.size()) return false;
        const size_t avail = raw.size() - start;
        const size_t take = static_cast<size_t>(std::min<uint64_t>(remaining, avail));
        out_bytes.insert(out_bytes.end(), raw.begin() + static_cast<std::ptrdiff_t>(start),
                         raw.begin() + static_cast<std::ptrdiff_t>(start + take));
        remaining -= take;
    }
    return remaining == 0u;
}

} // namespace

std::string IoStoreChunkId::ToHex() const {
    return HexFrom12(bytes);
}

bool IoStoreChunkId::operator==(const IoStoreChunkId& o) const {
    return std::memcmp(bytes, o.bytes, 12) == 0;
}

PakVFS& PakVFS::Get() {
    static PakVFS V;
    return V;
}

bool PakVFS::WritePakArchive(const std::string& pak_path,
                             const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files,
                             bool compress_zlib,
                             std::string* out_err) {
    std::ofstream f(pak_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (out_err) *out_err = "Failed to open pak for writing: " + pak_path;
        return false;
    }

    struct IndexRec {
        std::string name;
        uint64_t offset;
        uint64_t comp_size;
        uint64_t raw_size;
        uint32_t method;
    };
    std::vector<IndexRec> index;
    index.reserve(files.size());

    for (const auto& [name, raw] : files) {
        uint64_t off = static_cast<uint64_t>(f.tellp());
        uint32_t method = 0;
        std::vector<uint8_t> payload = raw;
        if (compress_zlib && !raw.empty()) {
            uLongf destLen = compressBound(static_cast<uLong>(raw.size()));
            std::vector<uint8_t> comp(destLen);
            if (compress2(comp.data(), &destLen, raw.data(), static_cast<uLong>(raw.size()), Z_BEST_SPEED) == Z_OK &&
                destLen < raw.size()) {
                comp.resize(destLen);
                payload = std::move(comp);
                method = 1;
            }
        }
        if (!payload.empty()) {
            f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        index.push_back({name, off, static_cast<uint64_t>(payload.size()), static_cast<uint64_t>(raw.size()), method});
    }

    uint64_t index_offset = static_cast<uint64_t>(f.tellp());
    uint32_t count = static_cast<uint32_t>(index.size());
    WritePod(f, count);
    for (const auto& rec : index) {
        uint32_t nlen = static_cast<uint32_t>(rec.name.size());
        WritePod(f, nlen);
        f.write(rec.name.data(), static_cast<std::streamsize>(nlen));
        WritePod(f, rec.offset);
        WritePod(f, rec.comp_size);
        WritePod(f, rec.raw_size);
        WritePod(f, rec.method);
    }
    uint64_t index_end = static_cast<uint64_t>(f.tellp());
    uint64_t index_size = index_end - index_offset;

    WritePod(f, kPakMagic);
    WritePod(f, kPakVersionOooV11);
    WritePod(f, index_offset);
    WritePod(f, index_size);
    return static_cast<bool>(f);
}

struct IoStoreUnifiedSource {
    size_t input_index = 0;
    std::string raw_vpath;
    std::string norm_vpath;
    const uint8_t* mem_data = nullptr;
    uint64_t mem_size = 0;
    std::string disk_path;
    bool from_disk = false;
};

static bool WriteIoStoreArchiveInternal(const std::string& utoc_path,
                                        std::vector<IoStoreUnifiedSource> sources,
                                        uint32_t compression_method,
                                        uint32_t compression_block_size,
                                        std::vector<IoStoreChunkId>* out_chunk_ids,
                                        std::string* out_err,
                                        std::string* out_utoc_blake3 = nullptr,
                                        std::string* out_ucas_blake3 = nullptr) {
    namespace fs = std::filesystem;
    if (compression_block_size < 1024u) compression_block_size = 65536u;
    std::string ucas_path = utoc_path;
    if (ucas_path.size() >= 5 && ucas_path.substr(ucas_path.size() - 5) == ".utoc") {
        ucas_path.replace(ucas_path.size() - 5, 5, ".ucas");
    } else {
        ucas_path += ".ucas";
    }

    auto cleanupPartial = [&]() {
        std::error_code rm_ec;
        fs::remove(utoc_path, rm_ec);
        fs::remove(ucas_path, rm_ec);
    };

    // Normalize virtual paths, sort deterministically, and reject empty paths or virtual-path collisions
    for (auto& src : sources) {
        src.norm_vpath = NormalizeVfsPath(src.raw_vpath);
        if (src.norm_vpath.empty()) {
            if (out_err) *out_err = "IoStore entry has empty virtual path";
            return false;
        }
    }
    std::sort(sources.begin(), sources.end(),
              [](const IoStoreUnifiedSource& a, const IoStoreUnifiedSource& b) {
                  return a.norm_vpath < b.norm_vpath;
              });
    for (size_t i = 1; i < sources.size(); ++i) {
        if (sources[i].norm_vpath == sources[i - 1].norm_vpath) {
            if (out_err) {
                *out_err = "IoStore virtual path collision: '" + sources[i].norm_vpath + "'";
            }
            return false;
        }
    }

    std::ofstream ucas(ucas_path, std::ios::binary | std::ios::trunc);
    if (!ucas) {
        if (out_err) *out_err = "Failed to open IoStore .ucas for writing: " + ucas_path;
        return false;
    }

    constexpr uint64_t kMaxU40 = 0xFFFFFFFFFFULL;
    std::vector<IoStoreChunkId> chunk_ids;
    std::vector<IoStoreChunkSpan> chunk_spans;
    std::vector<IoStoreCompressedBlock> blocks;
    std::unordered_map<std::string, std::string> seen_chunk_ids;
    chunk_ids.reserve(sources.size());
    chunk_spans.reserve(sources.size());

    // Method table: index 1 = "Zlib", index 2 = "VioLZ"
    const std::vector<std::string> method_names = {"Zlib", "VioLZ"};
    uint64_t logical_cursor = 0;
    uint64_t ucas_written = 0;

    OooBlake3Hasher ucas_hasher{};
    const bool hash_ucas = (out_ucas_blake3 != nullptr);
    if (hash_ucas) ooo_blake3_init(&ucas_hasher);

    struct PendingBlock {
        size_t raw_off = 0;
        size_t chunk_len = 0; // 0 = explicit empty-file entry
        uint8_t used_method = 0;
        std::vector<uint8_t> comp;
    };
    constexpr size_t kMaxBatchBlocks = 256u; // ~16 MB peak uncompressed batch window
    const size_t hw_threads = std::min<size_t>(
        std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency())), 16u);
    std::vector<uint8_t> raw_batch;
    raw_batch.reserve(kMaxBatchBlocks * static_cast<size_t>(compression_block_size));
    std::vector<PendingBlock> pending_blocks;
    pending_blocks.reserve(kMaxBatchBlocks);

    auto flushPendingBlocks = [&]() -> bool {
        if (pending_blocks.empty()) return true;
        const size_t nb = pending_blocks.size();
        if (compression_method == 1u || compression_method == 2u) {
            auto compressRange = [&](size_t start_idx, size_t end_idx) {
                for (size_t i = start_idx; i < end_idx; ++i) {
                    auto& pb = pending_blocks[i];
                    if (pb.chunk_len == 0u) continue;
                    const uint8_t* src_ptr = raw_batch.data() + pb.raw_off;
                    if (compression_method == 1u) {
                        uLongf dlen = compressBound(static_cast<uLong>(pb.chunk_len));
                        pb.comp.resize(dlen);
                        if (compress2(pb.comp.data(), &dlen, src_ptr, static_cast<uLong>(pb.chunk_len), Z_BEST_SPEED) == Z_OK &&
                            dlen < pb.chunk_len) {
                            pb.used_method = 1u;
                            pb.comp.resize(dlen);
                        } else {
                            pb.comp.clear();
                        }
                    } else if (compression_method == 2u) {
                        pb.comp.clear();
                        if (VioLZCompress(src_ptr, pb.chunk_len, pb.comp) && pb.comp.size() < pb.chunk_len) {
                            pb.used_method = 2u;
                        } else {
                            pb.comp.clear();
                        }
                    }
                }
            };
            const size_t n_workers = std::min(hw_threads, nb);
            if (n_workers <= 1u || nb < 4u) {
                compressRange(0u, nb);
            } else {
                std::atomic<size_t> next_b{0u};
                std::vector<std::thread> threads;
                threads.reserve(n_workers);
                for (size_t t = 0; t < n_workers; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            const size_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                            if (bi >= nb) break;
                            compressRange(bi, bi + 1u);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }

        // Write sequentially in deterministic block order
        for (size_t i = 0; i < nb; ++i) {
            const auto& pb = pending_blocks[i];
            if (ucas_written > kMaxU40) {
                if (out_err) *out_err = "IoStore .ucas offset exceeds 40-bit limit";
                return false;
            }
            IoStoreCompressedBlock blk{};
            blk.offset = ucas_written;
            blk.uncompressed_size = static_cast<uint32_t>(pb.chunk_len);
            blk.compression_method_index = pb.used_method;
            if (pb.chunk_len == 0u) {
                blk.compressed_size = 0u;
            } else if (pb.used_method != 0u) {
                blk.compressed_size = static_cast<uint32_t>(pb.comp.size());
                ucas.write(reinterpret_cast<const char*>(pb.comp.data()), static_cast<std::streamsize>(pb.comp.size()));
                if (hash_ucas) ooo_blake3_update(&ucas_hasher, pb.comp.data(), pb.comp.size());
                ucas_written += pb.comp.size();
            } else {
                const uint8_t* src_ptr = raw_batch.data() + pb.raw_off;
                blk.compressed_size = static_cast<uint32_t>(pb.chunk_len);
                ucas.write(reinterpret_cast<const char*>(src_ptr), static_cast<std::streamsize>(pb.chunk_len));
                if (hash_ucas) ooo_blake3_update(&ucas_hasher, src_ptr, pb.chunk_len);
                ucas_written += pb.chunk_len;
            }
            if (!ucas) {
                if (out_err) *out_err = "Failed writing IoStore .ucas block";
                return false;
            }
            blocks.push_back(blk);
        }
        pending_blocks.clear();
        raw_batch.clear();
        return true;
    };

    auto queueBlock = [&](const uint8_t* src_ptr, size_t chunk_len) -> bool {
        PendingBlock pb{};
        pb.raw_off = raw_batch.size();
        pb.chunk_len = chunk_len;
        if (chunk_len > 0u) {
            raw_batch.insert(raw_batch.end(), src_ptr, src_ptr + chunk_len);
        }
        pending_blocks.push_back(std::move(pb));
        logical_cursor += compression_block_size;
        if (pending_blocks.size() >= kMaxBatchBlocks) {
            return flushPendingBlocks();
        }
        return true;
    };

    for (size_t fi = 0; fi < sources.size(); ++fi) {
        const auto& src = sources[fi];
        // Align each chunk to block boundary in logical space for O(1) random access
        if (logical_cursor % compression_block_size != 0) {
            logical_cursor = ((logical_cursor / compression_block_size) + 1u) * compression_block_size;
        }
        IoStoreChunkId cid{};
        uint64_t h1 = 14695981039346656037ULL;
        uint64_t h2 = 0x9E3779B97F4A7C15ULL;
        for (unsigned char c : src.raw_vpath) {
            h1 = (h1 ^ c) * 1099511628211ULL;
            h2 = ((h2 ^ (c + 0x9E3779B9u)) * 0xBF58476D1CE4E5B9ULL) ^ (h1 >> 17);
        }
        std::memcpy(cid.bytes, &h1, 8);
        std::memcpy(cid.bytes + 8, &h2, 3);
        cid.bytes[11] = 1u; // Bulk/ExportData chunk type

        const std::string cid_hex = cid.ToHex();
        auto cit = seen_chunk_ids.find(cid_hex);
        if (cit != seen_chunk_ids.end()) {
            ucas.close();
            cleanupPartial();
            if (out_err) {
                *out_err = "IoStore ChunkId collision between '" + cit->second + "' and '" + src.raw_vpath + "'";
            }
            return false;
        }
        seen_chunk_ids.emplace(cid_hex, src.raw_vpath);

        uint64_t entry_len = 0;
        std::ifstream disk_stream;
        if (src.from_disk) {
            std::error_code sz_ec;
            if (!fs::is_regular_file(src.disk_path, sz_ec)) {
                ucas.close();
                cleanupPartial();
                if (out_err) *out_err = "Missing or non-regular IoStore input file: " + src.disk_path;
                return false;
            }
            entry_len = fs::file_size(src.disk_path, sz_ec);
            if (sz_ec) {
                ucas.close();
                cleanupPartial();
                if (out_err) *out_err = "Failed to query size of '" + src.disk_path + "': " + sz_ec.message();
                return false;
            }
            disk_stream.open(src.disk_path, std::ios::binary);
            if (!disk_stream) {
                ucas.close();
                cleanupPartial();
                if (out_err) *out_err = "Failed to open IoStore input file for reading: " + src.disk_path;
                return false;
            }
        } else {
            entry_len = src.mem_size;
        }

        if (logical_cursor > kMaxU40 || entry_len > kMaxU40 || logical_cursor + entry_len > kMaxU40) {
            ucas.close();
            cleanupPartial();
            if (out_err) *out_err = "IoStore logical offset/length exceeds 40-bit limit for '" + src.raw_vpath + "'";
            return false;
        }

        chunk_ids.push_back(cid);
        chunk_spans.push_back({logical_cursor, entry_len});

        if (entry_len == 0u) {
            // Explicit empty-file policy: preserve 0-byte regular files as valid 0-length entries
            if (!queueBlock(nullptr, 0u)) {
                ucas.close();
                cleanupPartial();
                return false;
            }
        } else if (src.from_disk) {
            uint64_t remaining = entry_len;
            while (remaining > 0u) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(compression_block_size, remaining));
                const size_t off = raw_batch.size();
                raw_batch.resize(off + want);
                disk_stream.read(reinterpret_cast<char*>(raw_batch.data() + off), static_cast<std::streamsize>(want));
                const std::streamsize got = disk_stream.gcount();
                if (got != static_cast<std::streamsize>(want) || disk_stream.bad()) {
                    ucas.close();
                    cleanupPartial();
                    if (out_err) {
                        *out_err = "Short read or I/O error while streaming '" + src.disk_path +
                                   "' (expected " + std::to_string(want) + " bytes, read " + std::to_string(got) + ")";
                    }
                    return false;
                }
                PendingBlock pb{};
                pb.raw_off = off;
                pb.chunk_len = want;
                pending_blocks.push_back(std::move(pb));
                logical_cursor += compression_block_size;
                remaining -= static_cast<uint64_t>(want);
                if (pending_blocks.size() >= kMaxBatchBlocks) {
                    if (!flushPendingBlocks()) {
                        ucas.close();
                        cleanupPartial();
                        return false;
                    }
                }
            }
            char extra = 0;
            if (disk_stream.read(&extra, 1) && disk_stream.gcount() > 0) {
                ucas.close();
                cleanupPartial();
                if (out_err) {
                    *out_err = "Input file grew during IoStore streaming: " + src.disk_path;
                }
                return false;
            }
        } else {
            uint64_t pos = 0;
            while (pos < entry_len) {
                const size_t chunk_len = static_cast<size_t>(std::min<uint64_t>(compression_block_size, entry_len - pos));
                if (!queueBlock(src.mem_data + pos, chunk_len)) {
                    ucas.close();
                    cleanupPartial();
                    return false;
                }
                pos += chunk_len;
            }
        }
    }
    if (!flushPendingBlocks()) {
        ucas.close();
        cleanupPartial();
        return false;
    }
    ucas.flush();
    if (!ucas) {
        ucas.close();
        cleanupPartial();
        if (out_err) *out_err = "Failed flushing IoStore .ucas: " + ucas_path;
        return false;
    }
    if (hash_ucas) {
        uint8_t digest[32]{};
        ooo_blake3_finalize(&ucas_hasher, digest, 32);
        *out_ucas_blake3 = FBlake3Hash(digest).ToHexStd();
    }

    // Build FIoDirectoryIndexResource:
    //   MountPoint (FString), DirectoryEntries (TArray<FIoDirectoryIndexEntry>),
    //   FileEntries (TArray<FIoFileIndexEntry>), StringTable (TArray<FString>)
    struct DirEntry {
        uint32_t name = 0xFFFFFFFFu;
        uint32_t first_child = 0xFFFFFFFFu;
        uint32_t next_sibling = 0xFFFFFFFFu;
        uint32_t first_file = 0xFFFFFFFFu;
    };
    struct FileEntry {
        uint32_t name = 0xFFFFFFFFu;
        uint32_t next_file = 0xFFFFFFFFu;
        uint32_t user_data = 0; // TOC entry index
    };
    std::vector<DirEntry> dirs(1); // root directory at index 0
    std::vector<FileEntry> file_entries;
    std::vector<std::string> str_table;
    std::unordered_map<std::string, uint32_t> str_to_idx;
    auto internStr = [&](const std::string& s) -> uint32_t {
        auto it = str_to_idx.find(s);
        if (it != str_to_idx.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(str_table.size());
        str_table.push_back(s);
        str_to_idx[s] = idx;
        return idx;
    };

    for (size_t fi = 0; fi < sources.size(); ++fi) {
        const std::string& norm = sources[fi].norm_vpath;
        std::vector<std::string> parts;
        size_t s = 0;
        while (s < norm.size()) {
            size_t slash = norm.find('/', s);
            if (slash == std::string::npos) {
                parts.push_back(norm.substr(s));
                break;
            }
            if (slash > s) parts.push_back(norm.substr(s, slash - s));
            s = slash + 1;
        }
        if (parts.empty()) continue;

        uint32_t cur_dir = 0;
        for (size_t pi = 0; pi + 1 < parts.size(); ++pi) {
            uint32_t nidx = internStr(parts[pi]);
            uint32_t child = dirs[cur_dir].first_child;
            uint32_t found = 0xFFFFFFFFu;
            while (child != 0xFFFFFFFFu) {
                if (dirs[child].name == nidx) { found = child; break; }
                child = dirs[child].next_sibling;
            }
            if (found == 0xFFFFFFFFu) {
                uint32_t new_dir = static_cast<uint32_t>(dirs.size());
                DirEntry de{};
                de.name = nidx;
                de.next_sibling = dirs[cur_dir].first_child;
                dirs.push_back(de);
                dirs[cur_dir].first_child = new_dir;
                found = new_dir;
            }
            cur_dir = found;
        }
        FileEntry fe{};
        fe.name = internStr(parts.back());
        fe.next_file = dirs[cur_dir].first_file;
        fe.user_data = static_cast<uint32_t>(fi);
        uint32_t fidx = static_cast<uint32_t>(file_entries.size());
        file_entries.push_back(fe);
        dirs[cur_dir].first_file = fidx;
    }

    std::vector<uint8_t> dir_index_blob;
    auto appendPod = [&](const auto& v) {
        size_t off = dir_index_blob.size();
        dir_index_blob.resize(off + sizeof(v));
        std::memcpy(dir_index_blob.data() + off, &v, sizeof(v));
    };
    WriteFString(dir_index_blob, "../../../");
    uint32_t ndirs = static_cast<uint32_t>(dirs.size());
    appendPod(ndirs);
    for (const auto& d : dirs) {
        appendPod(d.name); appendPod(d.first_child); appendPod(d.next_sibling); appendPod(d.first_file);
    }
    uint32_t nfiles = static_cast<uint32_t>(file_entries.size());
    appendPod(nfiles);
    for (const auto& fe : file_entries) {
        appendPod(fe.name); appendPod(fe.next_file); appendPod(fe.user_data);
    }
    uint32_t nstrs = static_cast<uint32_t>(str_table.size());
    appendPod(nstrs);
    for (const auto& s : str_table) WriteFString(dir_index_blob, s);

    // Write .utoc as a single contiguous buffer (fast single write + incremental BLAKE3)
    std::vector<uint8_t> utoc_buf;
    utoc_buf.reserve(kIoStoreTocHeaderSize + chunk_ids.size() * 22u + blocks.size() * 12u +
                     method_names.size() * kIoStoreCompressionNameLen + dir_index_blob.size());
    auto appendUtoc = [&](const void* ptr, size_t n) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        utoc_buf.insert(utoc_buf.end(), b, b + n);
    };

    // Standard 144-byte FIoStoreTocHeader layout
    uint8_t hdr[kIoStoreTocHeaderSize]{};
    std::memcpy(hdr + 0, kIoStoreMagic, 16);
    hdr[16] = static_cast<uint8_t>(kIoStoreTocVersion); // Version (uint8 + 3 pad)
    auto putU32 = [&](size_t off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
    auto putU64 = [&](size_t off, uint64_t v) { std::memcpy(hdr + off, &v, 8); };
    putU32(20, kIoStoreTocHeaderSize);                                 // TocHeaderSize
    putU32(24, static_cast<uint32_t>(chunk_ids.size()));               // TocEntryCount
    putU32(28, static_cast<uint32_t>(blocks.size()));                  // TocCompressedBlockEntryCount
    putU32(32, 12u);                                                   // TocCompressedBlockEntrySize
    putU32(36, static_cast<uint32_t>(method_names.size()));            // CompressionMethodNameCount
    putU32(40, kIoStoreCompressionNameLen);                            // CompressionMethodNameLength
    putU32(44, compression_block_size);                                // CompressionBlockSize
    putU32(48, static_cast<uint32_t>(dir_index_blob.size()));          // DirectoryIndexSize
    putU32(52, 1u);                                                    // PartitionCount
    putU64(56, 0x0001020304050607ULL);                                 // ContainerId
    // EncryptionKeyGuid (16B at 64..79) = zeros (unencrypted)
    hdr[80] = (1u << 2);                                               // ContainerFlags: Indexed
    putU64(88, 0ULL);                                                  // PartitionSize
    appendUtoc(hdr, sizeof(hdr));

    // 1. ChunkIds (12B each)
    for (const auto& cid : chunk_ids) appendUtoc(cid.bytes, 12);
    // 2. FIoOffsetAndLength (10B big-endian each: 5B offset + 5B length)
    for (const auto& sp : chunk_spans) {
        uint8_t rec[10]{};
        WriteU40BE(rec + 0, sp.logical_offset);
        WriteU40BE(rec + 5, sp.logical_length);
        appendUtoc(rec, 10);
    }
    // 3. FIoStoreTocCompressedBlockEntry (12B each: 5B offset + 3B comp + 3B uncomp + 1B method)
    for (const auto& b : blocks) {
        uint8_t rec[12]{};
        WriteU40LE(rec + 0, b.offset);
        WriteU24LE(rec + 5, b.compressed_size);
        WriteU24LE(rec + 8, b.uncompressed_size);
        rec[11] = b.compression_method_index;
        appendUtoc(rec, 12);
    }
    // 4. CompressionMethodNames (fixed 32B strings)
    for (const auto& mn : method_names) {
        char name_buf[kIoStoreCompressionNameLen]{};
        std::strncpy(name_buf, mn.c_str(), kIoStoreCompressionNameLen - 1);
        appendUtoc(name_buf, kIoStoreCompressionNameLen);
    }
    // 5. DirectoryIndexResource
    if (!dir_index_blob.empty()) {
        appendUtoc(dir_index_blob.data(), dir_index_blob.size());
    }

    std::ofstream utoc(utoc_path, std::ios::binary | std::ios::trunc);
    if (!utoc) {
        ucas.close();
        cleanupPartial();
        if (out_err) *out_err = "Failed to open IoStore .utoc for writing: " + utoc_path;
        return false;
    }
    utoc.write(reinterpret_cast<const char*>(utoc_buf.data()), static_cast<std::streamsize>(utoc_buf.size()));
    utoc.flush();
    if (!utoc || !ucas) {
        utoc.close();
        ucas.close();
        cleanupPartial();
        if (out_err) *out_err = "Failed writing IoStore .utoc/.ucas archive: " + utoc_path;
        return false;
    }
    if (out_utoc_blake3) {
        uint8_t digest[32]{};
        ooo_blake3_hash(utoc_buf.data(), utoc_buf.size(), digest);
        *out_utoc_blake3 = FBlake3Hash(digest).ToHexStd();
    }

    if (out_chunk_ids) {
        out_chunk_ids->assign(sources.size(), IoStoreChunkId{});
        for (size_t i = 0; i < sources.size(); ++i) {
            (*out_chunk_ids)[sources[i].input_index] = chunk_ids[i];
        }
    }
    return true;
}

bool PakVFS::WriteIoStoreArchive(const std::string& utoc_path,
                                 const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files,
                                 uint32_t compression_method,
                                 uint32_t compression_block_size,
                                 std::vector<IoStoreChunkId>* out_chunk_ids,
                                 std::string* out_err) {
    std::vector<IoStoreUnifiedSource> sources;
    sources.reserve(files.size());
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& [vpath, raw] = files[i];
        IoStoreUnifiedSource s{};
        s.input_index = i;
        s.raw_vpath = vpath;
        s.mem_data = raw.empty() ? nullptr : raw.data();
        s.mem_size = static_cast<uint64_t>(raw.size());
        s.from_disk = false;
        sources.push_back(std::move(s));
    }
    return WriteIoStoreArchiveInternal(utoc_path, std::move(sources), compression_method,
                                       compression_block_size, out_chunk_ids, out_err);
}

bool PakVFS::WriteIoStoreArchiveFromFiles(const std::string& utoc_path,
                                          const std::vector<IoStoreFileInput>& files,
                                          uint32_t compression_method,
                                          uint32_t compression_block_size,
                                          std::vector<IoStoreChunkId>* out_chunk_ids,
                                          std::string* out_err,
                                          std::string* out_utoc_blake3,
                                          std::string* out_ucas_blake3) {
    std::vector<IoStoreUnifiedSource> sources;
    sources.reserve(files.size());
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& f = files[i];
        IoStoreUnifiedSource s{};
        s.input_index = i;
        s.raw_vpath = f.virtual_path;
        if (f.disk_path.empty()) {
            s.mem_data = f.memory_bytes.empty() ? nullptr : f.memory_bytes.data();
            s.mem_size = static_cast<uint64_t>(f.memory_bytes.size());
            s.from_disk = false;
        } else {
            s.disk_path = f.disk_path;
            s.from_disk = true;
        }
        sources.push_back(std::move(s));
    }
    return WriteIoStoreArchiveInternal(utoc_path, std::move(sources), compression_method,
                                       compression_block_size, out_chunk_ids, out_err,
                                       out_utoc_blake3, out_ucas_blake3);
}

bool PakVFS::MountPak(const std::string& pak_path, const std::string& mount_prefix, std::string* out_err) {
    std::ifstream f(pak_path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (out_err) *out_err = "Cannot open pak file: " + pak_path;
        return false;
    }
    std::streamoff file_sz = f.tellg();
    constexpr std::streamoff kFooterSize = 4 + 4 + 8 + 8;
    if (file_sz < kFooterSize) {
        if (out_err) *out_err = "Pak file too small";
        return false;
    }
    f.seekg(file_sz - kFooterSize, std::ios::beg);
    uint32_t magic = 0, version = 0;
    uint64_t index_offset = 0, index_size = 0;
    if (!ReadPod(f, magic) || !ReadPod(f, version) || !ReadPod(f, index_offset) || !ReadPod(f, index_size) ||
        magic != kPakMagic || index_offset + index_size > static_cast<uint64_t>(file_sz - kFooterSize)) {
        if (out_err) *out_err = "Invalid Pak v11 footer/magic";
        return false;
    }

    f.seekg(static_cast<std::streamoff>(index_offset), std::ios::beg);
    uint32_t count = 0;
    if (!ReadPod(f, count) || count > 2000000u) {
        if (out_err) *out_err = "Invalid Pak index entry count";
        return false;
    }

    Uuid7 src_id = Uuid7::New();
    std::vector<MountedRecord> recs;
    recs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0;
        if (!ReadPod(f, nlen) || nlen > 4096u) return false;
        std::string name(nlen, '\0');
        if (!f.read(name.data(), static_cast<std::streamsize>(nlen))) return false;
        PakEntryInfo info;
        info.entry_id = Uuid7::New();
        info.virtual_path = mount_prefix.empty() ? name : (mount_prefix + "/" + name);
        if (!ReadPod(f, info.offset) || !ReadPod(f, info.compressed_size) ||
            !ReadPod(f, info.uncompressed_size) || !ReadPod(f, info.compression_method)) return false;
        recs.push_back({src_id, std::move(info)});
    }

    auto& S = State();
    std::lock_guard<std::mutex> lk(S.mutex);
    S.sources[src_id] = MountedSource{src_id, pak_path, false, 65536u, {}, {}, {}};
    for (auto& r : recs) {
        std::string key = NormalizeVfsPath(r.info.virtual_path);
        S.files[key] = std::move(r);
    }
    return true;
}

bool PakVFS::MountIoStore(const std::string& utoc_path, const std::string& mount_prefix, std::string* out_err) {
    std::ifstream f(utoc_path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (out_err) *out_err = "Cannot open IoStore .utoc: " + utoc_path;
        return false;
    }
    const std::streamoff file_sz = f.tellg();
    f.seekg(0, std::ios::beg);
    if (file_sz < 28) {
        if (out_err) *out_err = "IoStore .utoc too small";
        return false;
    }

    std::vector<uint8_t> toc(static_cast<size_t>(file_sz));
    if (!f.read(reinterpret_cast<char*>(toc.data()), file_sz)) {
        if (out_err) *out_err = "Failed to read IoStore .utoc";
        return false;
    }
    if (std::memcmp(toc.data(), kIoStoreMagic, 16) != 0) {
        if (out_err) *out_err = "Invalid IoStore .utoc magic";
        return false;
    }

    std::string ucas_path = utoc_path;
    if (ucas_path.size() >= 5 && ucas_path.substr(ucas_path.size() - 5) == ".utoc") {
        ucas_path.replace(ucas_path.size() - 5, 5, ".ucas");
    } else {
        ucas_path += ".ucas";
    }
    {
        std::ifstream ucas(ucas_path, std::ios::binary);
        if (!ucas) {
            if (out_err) *out_err = "Missing companion IoStore .ucas: " + ucas_path;
            return false;
        }
    }

    auto getU32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        if (off + 4 <= toc.size()) std::memcpy(&v, toc.data() + off, 4);
        return v;
    };

    const uint32_t header_size = getU32(20);
    const uint32_t entry_count = getU32(24);
    const uint32_t block_count = getU32(28);
    const uint32_t block_entry_size = getU32(32);
    const uint32_t method_count = getU32(36);
    const uint32_t method_name_len = getU32(40);
    const uint32_t block_size = getU32(44);
    const uint32_t dir_index_size = getU32(48);

    Uuid7 src_id = Uuid7::New();
    MountedSource src{};
    src.source_id = src_id;
    src.container_path = ucas_path;
    src.is_iostore = true;
    src.iostore_block_size = (block_size > 0) ? block_size : 65536u;

    // If it's a minimal/empty TOC (e.g. unit test validating magic + header), mount cleanly
    if (entry_count == 0 || toc.size() < std::max<size_t>(header_size, 144u)) {
        auto& S = State();
        std::lock_guard<std::mutex> lk(S.mutex);
        S.sources[src_id] = std::move(src);
        return true;
    }

    size_t pos = header_size;
    // 1. ChunkIds (12B each)
    if (pos + static_cast<size_t>(entry_count) * 12u > toc.size()) {
        if (out_err) *out_err = "Truncated IoStore ChunkIds table";
        return false;
    }
    std::vector<IoStoreChunkId> chunk_ids(entry_count);
    for (uint32_t i = 0; i < entry_count; ++i) {
        std::memcpy(chunk_ids[i].bytes, toc.data() + pos, 12);
        pos += 12;
    }

    // 2. FIoOffsetAndLength (10B big-endian each)
    if (pos + static_cast<size_t>(entry_count) * 10u > toc.size()) {
        if (out_err) *out_err = "Truncated IoStore OffsetAndLength table";
        return false;
    }
    src.iostore_chunks.resize(entry_count);
    for (uint32_t i = 0; i < entry_count; ++i) {
        src.iostore_chunks[i].logical_offset = ReadU40BE(toc.data() + pos);
        src.iostore_chunks[i].logical_length = ReadU40BE(toc.data() + pos + 5);
        pos += 10;
    }

    // 3. Optional Perfect Hash map (TocVersion >= 6 / PerfectHash) — detect standard v3..v5 layout
    const uint32_t bstride = (block_entry_size >= 12u) ? block_entry_size : 12u;
    if (pos + static_cast<size_t>(block_count) * bstride > toc.size()) {
        if (out_err) *out_err = "Truncated IoStore CompressedBlocks table";
        return false;
    }
    src.iostore_blocks.resize(block_count);
    for (uint32_t i = 0; i < block_count; ++i) {
        const uint8_t* p = toc.data() + pos;
        src.iostore_blocks[i].offset = ReadU40LE(p + 0);
        src.iostore_blocks[i].compressed_size = ReadU24LE(p + 5);
        src.iostore_blocks[i].uncompressed_size = ReadU24LE(p + 8);
        src.iostore_blocks[i].compression_method_index = p[11];
        pos += bstride;
    }

    // 4. CompressionMethodNames
    const size_t mn_len = (method_name_len > 0 && method_name_len <= 128u) ? method_name_len : kIoStoreCompressionNameLen;
    if (pos + static_cast<size_t>(method_count) * mn_len <= toc.size()) {
        src.iostore_methods.reserve(method_count);
        for (uint32_t i = 0; i < method_count; ++i) {
            const char* p = reinterpret_cast<const char*>(toc.data() + pos);
            size_t sl = strnlen(p, mn_len);
            src.iostore_methods.emplace_back(p, sl);
            pos += mn_len;
        }
    }

    // Register every chunk by ChunkId first (even if DirectoryIndex is absent or encrypted)
    std::vector<MountedRecord> chunk_recs;
    chunk_recs.reserve(entry_count);
    for (uint32_t i = 0; i < entry_count; ++i) {
        PakEntryInfo info{};
        info.entry_id = Uuid7::New();
        info.is_iostore = true;
        info.chunk_id = chunk_ids[i];
        info.iostore_toc_entry_index = i;
        info.uncompressed_size = src.iostore_chunks[i].logical_length;
        chunk_recs.push_back({src_id, info});
    }

    // 5. Parse FIoDirectoryIndexResource if present
    std::vector<MountedRecord> file_recs;
    if (dir_index_size > 0 && pos + dir_index_size <= toc.size()) {
        const uint8_t* dptr = toc.data() + pos;
        const size_t dlen = dir_index_size;
        size_t dp = 0;
        std::string mount_pt;
        if (ReadFString(dptr, dlen, dp, mount_pt)) {
            struct DirE { uint32_t name, first_child, next_sibling, first_file; };
            struct FileE { uint32_t name, next_file, user_data; };
            auto readArrU32 = [&](uint32_t& cnt) -> bool {
                if (dp + 4 > dlen) return false;
                std::memcpy(&cnt, dptr + dp, 4);
                dp += 4;
                return true;
            };
            uint32_t ndirs = 0, nfiles = 0, nstrs = 0;
            if (readArrU32(ndirs) && ndirs <= 500000u && dp + static_cast<size_t>(ndirs) * 16u <= dlen) {
                std::vector<DirE> dirs(ndirs);
                std::memcpy(dirs.data(), dptr + dp, static_cast<size_t>(ndirs) * 16u);
                dp += static_cast<size_t>(ndirs) * 16u;
                if (readArrU32(nfiles) && nfiles <= 2000000u && dp + static_cast<size_t>(nfiles) * 12u <= dlen) {
                    std::vector<FileE> files_arr(nfiles);
                    std::memcpy(files_arr.data(), dptr + dp, static_cast<size_t>(nfiles) * 12u);
                    dp += static_cast<size_t>(nfiles) * 12u;
                    if (readArrU32(nstrs) && nstrs <= 2000000u) {
                        std::vector<std::string> strs;
                        strs.reserve(nstrs);
                        bool str_ok = true;
                        for (uint32_t si = 0; si < nstrs; ++si) {
                            std::string s;
                            if (!ReadFString(dptr, dlen, dp, s)) { str_ok = false; break; }
                            strs.push_back(std::move(s));
                        }
                        if (str_ok && !dirs.empty()) {
                            auto walk = [&](auto&& self, uint32_t dir_idx, const std::string& prefix, int depth) -> void {
                                if (dir_idx >= dirs.size() || depth > 64) return;
                                const auto& d = dirs[dir_idx];
                                std::string cur = prefix;
                                if (d.name < strs.size() && !strs[d.name].empty()) {
                                    cur = cur.empty() ? strs[d.name] : (cur + "/" + strs[d.name]);
                                }
                                uint32_t fi = d.first_file;
                                int guard = 0;
                                while (fi < files_arr.size() && guard++ < 500000) {
                                    const auto& fe = files_arr[fi];
                                    if (fe.name < strs.size() && fe.user_data < entry_count) {
                                        std::string full = cur.empty() ? strs[fe.name] : (cur + "/" + strs[fe.name]);
                                        if (!mount_prefix.empty()) full = mount_prefix + "/" + full;
                                        PakEntryInfo info = chunk_recs[fe.user_data].info;
                                        info.virtual_path = full;
                                        file_recs.push_back({src_id, std::move(info)});
                                    }
                                    fi = fe.next_file;
                                }
                                uint32_t ci = d.first_child;
                                guard = 0;
                                while (ci < dirs.size() && guard++ < 500000) {
                                    self(self, ci, cur, depth + 1);
                                    ci = dirs[ci].next_sibling;
                                }
                            };
                            walk(walk, 0, "", 0);
                        }
                    }
                }
            }
        }
    }

    auto& S = State();
    std::lock_guard<std::mutex> lk(S.mutex);
    S.sources[src_id] = std::move(src);
    for (auto& cr : chunk_recs) {
        S.chunks_by_hex[cr.info.chunk_id.ToHex()] = cr;
    }
    for (auto& fr : file_recs) {
        S.files[NormalizeVfsPath(fr.info.virtual_path)] = std::move(fr);
    }
    return true;
}

void PakVFS::UnmountAll() {
    auto& S = State();
    std::lock_guard<std::mutex> lk(S.mutex);
    S.files.clear();
    S.chunks_by_hex.clear();
    S.sources.clear();
}

bool PakVFS::FileExists(const std::string& virtual_path) const {
    auto& S = State();
    std::lock_guard<std::mutex> lk(S.mutex);
    return S.files.find(NormalizeVfsPath(virtual_path)) != S.files.end();
}

bool PakVFS::ReadFile(const std::string& virtual_path, std::vector<uint8_t>& out_bytes) const {
    MountedRecord rec;
    MountedSource src;
    {
        auto& S = State();
        std::lock_guard<std::mutex> lk(S.mutex);
        auto it = S.files.find(NormalizeVfsPath(virtual_path));
        if (it == S.files.end()) return false;
        rec = it->second;
        auto sit = S.sources.find(rec.source_id);
        if (sit == S.sources.end()) return false;
        src = sit->second;
    }

    if (rec.info.is_iostore) {
        return ReadIoStoreChunkBytes(src, rec.info.iostore_toc_entry_index, out_bytes);
    }

    std::ifstream f(src.container_path, std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(rec.info.offset), std::ios::beg);
    std::vector<uint8_t> comp(static_cast<size_t>(rec.info.compressed_size));
    if (!comp.empty() && !f.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(comp.size()))) {
        return false;
    }

    if (rec.info.compression_method == 0) {
        out_bytes = std::move(comp);
        return true;
    }
    if (rec.info.compression_method == 1) {
        out_bytes.resize(static_cast<size_t>(rec.info.uncompressed_size));
        uLongf destLen = static_cast<uLongf>(out_bytes.size());
        return uncompress(out_bytes.data(), &destLen, comp.data(), static_cast<uLong>(comp.size())) == Z_OK &&
               destLen == out_bytes.size();
    }
    if (rec.info.compression_method == 2) {
        out_bytes.resize(static_cast<size_t>(rec.info.uncompressed_size));
        int64_t dec = VioLzDecompress(comp.data(), comp.size(), out_bytes.data(), out_bytes.size());
        return dec == static_cast<int64_t>(out_bytes.size());
    }
    return false;
}

bool PakVFS::ReadChunkById(const uint8_t chunk_id[12], std::vector<uint8_t>& out_bytes) const {
    if (!chunk_id) return false;
    MountedRecord rec;
    MountedSource src;
    {
        auto& S = State();
        std::lock_guard<std::mutex> lk(S.mutex);
        auto it = S.chunks_by_hex.find(HexFrom12(chunk_id));
        if (it == S.chunks_by_hex.end()) return false;
        rec = it->second;
        auto sit = S.sources.find(rec.source_id);
        if (sit == S.sources.end()) return false;
        src = sit->second;
    }
    return ReadIoStoreChunkBytes(src, rec.info.iostore_toc_entry_index, out_bytes);
}

size_t PakVFS::MountedFileCount() const {
    auto& S = State();
    std::lock_guard<std::mutex> lk(S.mutex);
    return S.files.size();
}

size_t PakVFS::MountedIoStoreChunkCount() const {
    auto& S = State();
    std::lock_guard<std::mutex> lk(S.mutex);
    return S.chunks_by_hex.size();
}

bool PakVFS::LoadZenPackageFromIoStore(const std::string& virtual_path,
                                       ParsedUAsset& out_asset,
                                       std::vector<FZenDecodedExport>* out_exports,
                                       std::string* out_err) const {
    std::vector<uint8_t> raw;
    if (!ReadFile(virtual_path, raw)) {
        if (out_err) *out_err = "Zen package not found in mounted IoStore/PakVFS: " + virtual_path;
        return false;
    }
    return ParseZenPackage(raw.data(), raw.size(), out_asset, out_exports, out_err);
}

size_t PakVFS::MountDirectory(const std::string& dir_path, const std::string& mount_prefix) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) return 0u;

    std::vector<fs::path> archives;
    for (const auto& entry : fs::recursive_directory_iterator(dir_path, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".pak" || ext == ".utoc") archives.push_back(entry.path());
    }
    std::sort(archives.begin(), archives.end());
    size_t mounted = 0u;
    for (const auto& p : archives) {
        std::string ext = p.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".utoc") {
            if (MountIoStore(p.string(), mount_prefix, nullptr)) ++mounted;
        } else if (ext == ".pak") {
            if (MountPak(p.string(), mount_prefix, nullptr)) ++mounted;
        }
    }
    return mounted;
}

bool PakVFS::CookDirectoryToIoStore(const std::string& src_dir,
                                    const std::string& out_utoc_path,
                                    uint32_t compression_method,
                                    size_t* out_file_count,
                                    std::string* out_err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(src_dir, ec) || !fs::is_directory(src_dir, ec)) {
        if (out_err) *out_err = "Source directory does not exist: " + src_dir;
        return false;
    }
    std::vector<IoStoreFileInput> files;
    fs::recursive_directory_iterator it(src_dir, ec);
    fs::recursive_directory_iterator end;
    if (ec) {
        if (out_err) *out_err = "Failed to enumerate directory '" + src_dir + "': " + ec.message();
        return false;
    }
    for (; it != end; it.increment(ec)) {
        if (ec) {
            if (out_err) *out_err = "Directory traversal error in '" + src_dir + "': " + ec.message();
            return false;
        }
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec)) {
            if (f_ec) {
                if (out_err) *out_err = "Failed to stat '" + it->path().string() + "': " + f_ec.message();
                return false;
            }
            continue;
        }
        fs::path rp = fs::relative(it->path(), src_dir, f_ec);
        if (f_ec) {
            if (out_err) *out_err = "Failed to compute relative path for '" + it->path().string() + "': " + f_ec.message();
            return false;
        }
        files.push_back({"/Game/" + rp.generic_string(), it->path().string(), {}});
    }
    std::sort(files.begin(), files.end(),
              [](const IoStoreFileInput& a, const IoStoreFileInput& b) {
                  return a.virtual_path < b.virtual_path;
              });

    // Issue #103 / #146: Prebuild MLT4 meshlet hierarchies in memory (zero temp-file churn)
    {
        std::vector<std::pair<std::string, std::string>> cook_inputs;
        cook_inputs.reserve(files.size());
        for (const auto& f : files) cook_inputs.emplace_back(f.virtual_path, f.disk_path);
        uint32_t min_tris = 4096u;
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.AutoThresholdTris"))) {
            min_tris = static_cast<uint32_t>(std::max(1024, cv->GetInt()));
        }
        std::vector<FCookedMeshletSidecar> sidecars;
        CookDerivedMeshletsForContentFiles(cook_inputs, "", sidecars, min_tris);
        for (auto& sc : sidecars) {
            files.push_back(IoStoreFileInput{std::move(sc.virtual_path), "", std::move(sc.blob)});
        }
        if (!sidecars.empty()) {
            std::sort(files.begin(), files.end(),
                      [](const IoStoreFileInput& a, const IoStoreFileInput& b) {
                          return a.virtual_path < b.virtual_path;
                      });
        }
    }

    if (out_file_count) *out_file_count = files.size();
    return WriteIoStoreArchiveFromFiles(out_utoc_path, files, compression_method, 65536u, nullptr, out_err);
}

} // namespace ooo
