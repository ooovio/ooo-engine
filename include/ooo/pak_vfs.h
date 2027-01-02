#pragma once

#include "ooo/uuid7.h"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooo {

// Clean-room v1018 .pak (v11 magic 0x5A6F12E1) & IoStore (.utoc/.ucas) Virtual File System

struct IoStoreChunkId {
    uint8_t bytes[12]{};

    std::string ToHex() const;
    bool operator==(const IoStoreChunkId& o) const;
};

struct IoStoreFileInput {
    std::string virtual_path;
    std::string disk_path;
    std::vector<uint8_t> memory_bytes; // If disk_path is empty, read directly from memory_bytes (zero temp-file churn)
};

struct PakEntryInfo {
    Uuid7 entry_id;
    std::string virtual_path;
    uint64_t offset = 0;
    uint64_t compressed_size = 0;
    uint64_t uncompressed_size = 0;
    uint32_t compression_method = 0; // 0=None, 1=Zlib, 2=VioLZ
    bool is_iostore = false;
    IoStoreChunkId chunk_id{};
    uint32_t iostore_toc_entry_index = 0;
};

struct ParsedUAsset;
struct FZenDecodedExport;

class PakVFS {
public:
    static PakVFS& Get();

    bool MountPak(const std::string& pak_path, const std::string& mount_prefix = "", std::string* out_err = nullptr);
    bool MountIoStore(const std::string& utoc_path, const std::string& mount_prefix = "", std::string* out_err = nullptr);
    size_t MountDirectory(const std::string& dir_path, const std::string& mount_prefix = "");
    void UnmountAll();

    bool FileExists(const std::string& virtual_path) const;
    bool ReadFile(const std::string& virtual_path, std::vector<uint8_t>& out_bytes) const;
    bool ReadChunkById(const uint8_t chunk_id[12], std::vector<uint8_t>& out_bytes) const;
    bool LoadZenPackageFromIoStore(const std::string& virtual_path,
                                   ParsedUAsset& out_asset,
                                   std::vector<FZenDecodedExport>* out_exports = nullptr,
                                   std::string* out_err = nullptr) const;
    size_t MountedFileCount() const;
    size_t MountedIoStoreChunkCount() const;

    // Author a clean ooo-compatible .pak archive (v11 magic 0x5A6F12E1, zlib compressed) for tools & tests
    static bool WritePakArchive(const std::string& pak_path,
                                const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files,
                                bool compress_zlib = true,
                                std::string* out_err = nullptr);

    // Author a full UE 5.x-compatible IoStore archive pair (.utoc + companion .ucas) with
    // FIoStoreTocHeader, ChunkIds, 10B big-endian FIoOffsetAndLength, 12B compressed block table,
    // FIoDirectoryIndexResource, and multi-block compression (method: 0=None, 1=Zlib, 2=VioLZ).
    static bool WriteIoStoreArchive(const std::string& utoc_path,
                                    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files,
                                    uint32_t compression_method = 1,
                                    uint32_t compression_block_size = 65536,
                                    std::vector<IoStoreChunkId>* out_chunk_ids = nullptr,
                                    std::string* out_err = nullptr);

    // Stream sorted regular files directly from disk into a UE 5.x-compatible IoStore archive pair
    // (.utoc + .ucas) in compression_block_size chunks without allocating full files in memory.
    // Includes 0-byte files as valid 0-length entries and fails on virtual-path collisions or I/O errors.
    static bool WriteIoStoreArchiveFromFiles(const std::string& utoc_path,
                                             const std::vector<IoStoreFileInput>& files,
                                             uint32_t compression_method = 1,
                                             uint32_t compression_block_size = 65536,
                                             std::vector<IoStoreChunkId>* out_chunk_ids = nullptr,
                                             std::string* out_err = nullptr,
                                             std::string* out_utoc_blake3 = nullptr,
                                             std::string* out_ucas_blake3 = nullptr);

    // Cook all files in src_dir into a compressed IoStore (.utoc + .ucas) archive
    static bool CookDirectoryToIoStore(const std::string& src_dir,
                                       const std::string& out_utoc_path,
                                       uint32_t compression_method = 2,
                                       size_t* out_file_count = nullptr,
                                       std::string* out_err = nullptr);
};

} // namespace ooo
