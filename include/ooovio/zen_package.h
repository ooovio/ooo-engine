#pragma once

#include "ooovio/uasset_reader.h"
#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

// Clean-room UE 5.x Zen Package & FUnversionedHeader binary codec for cooked IoStore (.utoc/.ucas) packages

struct FZenPackageSummary {
    uint32_t b_has_versioning_info = 0;
    uint32_t header_size = 0;
    uint32_t name_index = 0;
    uint32_t name_number = 0;
    uint32_t package_flags = 0;
    uint32_t cooked_header_size = 0;
    int32_t imported_public_export_hashes_offset = 0;
    int32_t import_map_offset = 0;
    int32_t export_map_offset = 0;
    int32_t export_bundle_entries_offset = 0;
    int32_t dependency_bundle_headers_offset = 0;
    int32_t dependency_bundle_entries_offset = 0;
    int32_t imported_package_names_offset = 0;
};

struct FZenExportMapEntry {
    uint64_t cooked_serial_offset = 0;
    uint64_t cooked_serial_size = 0;
    uint32_t object_name_idx = 0;
    uint32_t object_name_num = 0;
    int32_t outer_index = 0;
    int32_t class_index = 0;
    int32_t super_index = 0;
    int32_t template_index = 0;
    uint64_t public_export_hash = 0;
    uint32_t object_flags = 0;
    uint8_t filter_flags = 0;
};

struct FZenExportWriteDesc {
    std::string object_name;
    std::string class_script_path;
    uint32_t object_flags = RF_Public;
    std::vector<uint8_t> unversioned_payload;
};

struct FZenPackageWriteInput {
    std::string package_name;
    uint32_t package_flags = 0x00000008u; // PKG_FilterEditorOnly
    std::vector<std::string> extra_names;
    std::vector<FZenExportWriteDesc> exports;
};

struct FZenDecodedExport {
    Uuid7 export_id;
    std::string object_name;
    std::string class_script_path;
    uint32_t object_flags = 0;
    uint64_t public_export_hash = 0;
    std::vector<uint8_t> unversioned_payload;
};

// Unversioned property header (UE 5.x FUnversionedHeader 16-bit fragment + zero-mask bitset)
bool EncodeUnversionedProperties(const UObject* obj, std::vector<uint8_t>& out_bytes);
bool DecodeUnversionedProperties(UObject* obj, const uint8_t* data, size_t size, size_t* out_consumed = nullptr);

// Zen cooked package writer & parser
bool WriteZenPackage(const FZenPackageWriteInput& input,
                     std::vector<uint8_t>& out_bytes,
                     std::string* out_err = nullptr);

bool ParseZenPackage(const uint8_t* data,
                     size_t size,
                     ParsedUAsset& out_asset,
                     std::vector<FZenDecodedExport>* out_exports = nullptr,
                     std::string* out_err = nullptr);

// Hydrate a decoded Zen export into a live reflected UObject using its class schema + unversioned payload
UObject* HydrateZenExportObject(const FZenDecodedExport& exp, UObject* outer = nullptr);

// Unversioned property schema registry built from live reflected UClass hierarchy
struct FVioUnversionedSchemaEntry {
    Uuid7 schema_id;
    Uuid7 class_id;
    std::string class_script_path;
    std::vector<const FProperty*> ordered_properties;
};

class FVioUnversionedSchemaRegistry {
public:
    static FVioUnversionedSchemaRegistry& Get();

    size_t BuildFromClassRegistry();
    const FVioUnversionedSchemaEntry* FindSchemaByClassId(const Uuid7& class_id) const;
    const FVioUnversionedSchemaEntry* FindSchemaByClassPath(const std::string& script_path) const;
    size_t SchemaCount() const { return by_class_id_.size(); }

    bool EncodeWithSchema(const UObject* obj, std::vector<uint8_t>& out_bytes) const;
    bool DecodeWithSchema(UObject* obj, const uint8_t* data, size_t size, size_t* out_consumed = nullptr) const;

private:
    std::unordered_map<Uuid7, FVioUnversionedSchemaEntry> by_class_id_;
    std::unordered_map<std::string, Uuid7> class_id_by_path_;
};

} // namespace ooovio
