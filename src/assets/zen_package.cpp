#include "ooovio/zen_package.h"
#include "Hash/Blake3.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace ooovio {

namespace {

constexpr uint32_t kZenMagic = 0x5A454E35u; // "ZEN5" header tag for clean-room cooked packages

void AppendU8(std::vector<uint8_t>& buf, uint8_t v) { buf.push_back(v); }

void AppendU16(std::vector<uint8_t>& buf, uint16_t v) {
    size_t o = buf.size();
    buf.resize(o + 2);
    std::memcpy(buf.data() + o, &v, 2);
}

void AppendU32(std::vector<uint8_t>& buf, uint32_t v) {
    size_t o = buf.size();
    buf.resize(o + 4);
    std::memcpy(buf.data() + o, &v, 4);
}

void AppendU64(std::vector<uint8_t>& buf, uint64_t v) {
    size_t o = buf.size();
    buf.resize(o + 8);
    std::memcpy(buf.data() + o, &v, 8);
}

void AppendF32(std::vector<uint8_t>& buf, float v) {
    size_t o = buf.size();
    buf.resize(o + 4);
    std::memcpy(buf.data() + o, &v, 4);
}

void AppendF64(std::vector<uint8_t>& buf, double v) {
    size_t o = buf.size();
    buf.resize(o + 8);
    std::memcpy(buf.data() + o, &v, 8);
}

void AppendStr(std::vector<uint8_t>& buf, const std::string& s) {
    AppendU32(buf, static_cast<uint32_t>(s.size()));
    if (!s.empty()) {
        size_t o = buf.size();
        buf.resize(o + s.size());
        std::memcpy(buf.data() + o, s.data(), s.size());
    }
}

struct ZenReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool err = false;

    bool CanRead(size_t n) const { return !err && pos + n <= size; }
    template <typename T>
    T Read() {
        T v{};
        if (!CanRead(sizeof(T))) { err = true; return v; }
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string ReadStr() {
        uint32_t len = Read<uint32_t>();
        if (err || len > (1u << 22) || !CanRead(len)) { err = true; return {}; }
        std::string s(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return s;
    }
};

std::vector<const FProperty*> CollectSchemaProperties(const UClass* cls) {
    std::vector<const UClass*> chain;
    for (const UClass* c = cls; c != nullptr; c = c->SuperClass) chain.push_back(c);
    std::reverse(chain.begin(), chain.end());
    std::vector<const FProperty*> out;
    for (const UClass* c : chain) {
        for (int32 i = 0; i < c->Properties.Num(); ++i) {
            out.push_back(&c->Properties[i]);
        }
    }
    return out;
}

bool IsZeroValue(const FReflectedPropValue& v) {
    switch (v.kind) {
        case EReflectedValueKind::None: return true;
        case EReflectedValueKind::Bool: return !v.bool_val;
        case EReflectedValueKind::Int: return v.int_val == 0;
        case EReflectedValueKind::Float:
        case EReflectedValueKind::Double: return std::fabs(v.double_val) == 0.0;
        case EReflectedValueKind::Name:
        case EReflectedValueKind::String:
        case EReflectedValueKind::GameplayTag:
        case EReflectedValueKind::ObjectPath:
        case EReflectedValueKind::ClassPath:
            return v.str_val.empty();
        case EReflectedValueKind::Vector:
            return v.vec_val.X == 0.0 && v.vec_val.Y == 0.0 && v.vec_val.Z == 0.0;
        case EReflectedValueKind::Rotator:
            return v.rot_val.Pitch == 0.0 && v.rot_val.Yaw == 0.0 && v.rot_val.Roll == 0.0;
        case EReflectedValueKind::Color:
            return v.color_val.R == 0.f && v.color_val.G == 0.f && v.color_val.B == 0.f && v.color_val.A == 0.f;
        case EReflectedValueKind::ObjectPtr:
            return v.obj_val == nullptr;
        case EReflectedValueKind::ClassPtr:
            return v.class_val == nullptr;
        default:
            return true;
    }
}

uint64_t HashName64(const std::string& s) {
    FBlake3Hash digest = FBlake3::HashBuffer(s.data(), s.size());
    uint64_t h = 0;
    std::memcpy(&h, digest.GetBytes(), sizeof(h));
    return h;
}

} // namespace

// ============================================================================
// FUnversionedHeader (16-bit fragment bitfield + zero-mask bitset)
// Fragment bits: [0..6] SkipNum (7b), [7] bHasAnyZeroes (1b), [8..14] ValueNum (7b), [15] bIsLast (1b)
// ============================================================================
bool EncodeUnversionedProperties(const UObject* obj, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    if (!obj || !obj->GetClass()) return false;

    const auto props = CollectSchemaProperties(obj->GetClass());
    std::vector<std::pair<size_t, FReflectedPropValue>> serialized;
    serialized.reserve(props.size());

    for (size_t idx = 0; idx < props.size(); ++idx) {
        const FProperty* p = props[idx];
        if (!p) continue;
        FReflectedPropValue rv;
        bool ok = false;
        if (p->Getter && p->Setter) {
            ok = p->Getter(obj, rv);
        } else if (p->Offset > 0 || p->Type != EPropertyType::Unknown) {
            const void* ptr = p->ContainerPtrToValuePtr(obj);
            switch (p->Type) {
                case EPropertyType::Bool: rv = FReflectedPropValue::MakeBool(*static_cast<const bool*>(ptr)); ok = true; break;
                case EPropertyType::Int32: rv = FReflectedPropValue::MakeInt(*static_cast<const int32*>(ptr)); ok = true; break;
                case EPropertyType::Int64: rv = FReflectedPropValue::MakeInt(*static_cast<const int64*>(ptr)); ok = true; break;
                case EPropertyType::Float: rv = FReflectedPropValue::MakeFloat(*static_cast<const float*>(ptr)); ok = true; break;
                case EPropertyType::Double: rv = FReflectedPropValue::MakeDouble(*static_cast<const double*>(ptr)); ok = true; break;
                case EPropertyType::FString: rv = FReflectedPropValue::MakeString(static_cast<const FString*>(ptr)->Std()); ok = true; break;
                case EPropertyType::FName: rv = FReflectedPropValue::MakeName(static_cast<const FName*>(ptr)->ToString().Std()); ok = true; break;
                case EPropertyType::FVector: rv = FReflectedPropValue::MakeVector(*static_cast<const FVector*>(ptr)); ok = true; break;
                case EPropertyType::FRotator: rv = FReflectedPropValue::MakeRotator(*static_cast<const FRotator*>(ptr)); ok = true; break;
                default: break;
            }
        }
        if (ok && rv.kind != EReflectedValueKind::None) {
            serialized.emplace_back(idx, std::move(rv));
        }
    }

    // Build contiguous FUnversionedHeader fragments
    struct Frag {
        uint8_t skip_num = 0;
        bool has_zeroes = false;
        uint8_t value_num = 0;
        bool is_last = false;
    };
    std::vector<Frag> frags;
    std::vector<uint8_t> zero_mask_bits;
    std::vector<FReflectedPropValue> non_zero_vals;

    size_t cursor = 0;
    size_t si = 0;
    while (si < serialized.size()) {
        size_t skip = serialized[si].first - cursor;
        while (skip > 127u) {
            frags.push_back(Frag{127u, false, 0u, false});
            skip -= 127u;
        }
        size_t run_start = si;
        size_t run_len = 0;
        bool any_zero = false;
        while (si < serialized.size() && run_len < 127u) {
            if (si > run_start && serialized[si].first != serialized[si - 1].first + 1u) break;
            if (IsZeroValue(serialized[si].second)) any_zero = true;
            ++run_len;
            ++si;
        }
        frags.push_back(Frag{static_cast<uint8_t>(skip), any_zero, static_cast<uint8_t>(run_len), false});
        for (size_t k = 0; k < run_len; ++k) {
            const auto& val = serialized[run_start + k].second;
            const bool is_z = IsZeroValue(val);
            if (any_zero) zero_mask_bits.push_back(is_z ? 1u : 0u);
            if (!is_z) non_zero_vals.push_back(val);
        }
        cursor = serialized[run_start + run_len - 1].first + 1u;
    }
    if (frags.empty()) {
        frags.push_back(Frag{0u, false, 0u, true});
    } else {
        frags.back().is_last = true;
    }

    // 1. Write 16-bit FUnversionedHeader fragments
    for (const auto& f : frags) {
        uint16_t packed = static_cast<uint16_t>(f.skip_num & 0x7Fu) |
                          static_cast<uint16_t>((f.has_zeroes ? 1u : 0u) << 7u) |
                          static_cast<uint16_t>((f.value_num & 0x7Fu) << 8u) |
                          static_cast<uint16_t>((f.is_last ? 1u : 0u) << 15u);
        AppendU16(out_bytes, packed);
    }

    // 2. Write packed zero-mask bitset (byte-aligned)
    const size_t mask_bytes = (zero_mask_bits.size() + 7u) / 8u;
    for (size_t bi = 0; bi < mask_bytes; ++bi) {
        uint8_t b = 0;
        for (size_t bit = 0; bit < 8u && bi * 8u + bit < zero_mask_bits.size(); ++bit) {
            if (zero_mask_bits[bi * 8u + bit]) b |= static_cast<uint8_t>(1u << bit);
        }
        AppendU8(out_bytes, b);
    }

    // 3. Write non-zero property payloads in schema order
    for (const auto& val : non_zero_vals) {
        AppendU8(out_bytes, static_cast<uint8_t>(val.kind));
        switch (val.kind) {
            case EReflectedValueKind::Bool: AppendU8(out_bytes, val.bool_val ? 1u : 0u); break;
            case EReflectedValueKind::Int: AppendU64(out_bytes, static_cast<uint64_t>(val.int_val)); break;
            case EReflectedValueKind::Float: AppendF32(out_bytes, static_cast<float>(val.double_val)); break;
            case EReflectedValueKind::Double: AppendF64(out_bytes, val.double_val); break;
            case EReflectedValueKind::Name:
            case EReflectedValueKind::String:
            case EReflectedValueKind::GameplayTag:
            case EReflectedValueKind::ObjectPath:
            case EReflectedValueKind::ClassPath:
                AppendStr(out_bytes, val.str_val);
                break;
            case EReflectedValueKind::Vector:
                AppendF64(out_bytes, val.vec_val.X);
                AppendF64(out_bytes, val.vec_val.Y);
                AppendF64(out_bytes, val.vec_val.Z);
                break;
            case EReflectedValueKind::Rotator:
                AppendF64(out_bytes, val.rot_val.Pitch);
                AppendF64(out_bytes, val.rot_val.Yaw);
                AppendF64(out_bytes, val.rot_val.Roll);
                break;
            case EReflectedValueKind::Color:
                AppendF32(out_bytes, val.color_val.R);
                AppendF32(out_bytes, val.color_val.G);
                AppendF32(out_bytes, val.color_val.B);
                AppendF32(out_bytes, val.color_val.A);
                break;
            default:
                break;
        }
    }
    return true;
}

bool DecodeUnversionedProperties(UObject* obj, const uint8_t* data, size_t size, size_t* out_consumed) {
    if (!obj || !obj->GetClass() || !data || size < 2u) return false;
    ZenReader r{data, size, 0, false};

    struct Frag {
        uint8_t skip_num;
        bool has_zeroes;
        uint8_t value_num;
        bool is_last;
    };
    std::vector<Frag> frags;
    size_t zero_mask_bit_count = 0;
    for (int guard = 0; guard < 4096; ++guard) {
        uint16_t packed = r.Read<uint16_t>();
        if (r.err) return false;
        Frag f{
            static_cast<uint8_t>(packed & 0x7Fu),
            ((packed >> 7u) & 1u) != 0u,
            static_cast<uint8_t>((packed >> 8u) & 0x7Fu),
            ((packed >> 15u) & 1u) != 0u
        };
        if (f.has_zeroes) zero_mask_bit_count += f.value_num;
        frags.push_back(f);
        if (f.is_last) break;
    }

    const size_t mask_bytes = (zero_mask_bit_count + 7u) / 8u;
    if (!r.CanRead(mask_bytes)) return false;
    std::vector<uint8_t> mask_raw(mask_bytes);
    if (mask_bytes > 0) {
        std::memcpy(mask_raw.data(), r.data + r.pos, mask_bytes);
        r.pos += mask_bytes;
    }

    auto readZeroBit = [&](size_t bit_idx) -> bool {
        const size_t bi = bit_idx >> 3u;
        const size_t b = bit_idx & 7u;
        return bi < mask_raw.size() && ((mask_raw[bi] >> b) & 1u) != 0u;
    };

    const auto props = CollectSchemaProperties(obj->GetClass());
    size_t prop_cursor = 0;
    size_t zmask_cursor = 0;

    auto applyProp = [&](const FProperty* p, const FReflectedPropValue& val) {
        if (!p) return;
        if (p->Setter) {
            p->Setter(obj, val);
            return;
        }
        void* ptr = p->ContainerPtrToValuePtr(obj);
        switch (p->Type) {
            case EPropertyType::Bool: *static_cast<bool*>(ptr) = val.bool_val; break;
            case EPropertyType::Int32: *static_cast<int32*>(ptr) = static_cast<int32>(val.int_val); break;
            case EPropertyType::Int64: *static_cast<int64*>(ptr) = val.int_val; break;
            case EPropertyType::Float: *static_cast<float*>(ptr) = static_cast<float>(val.double_val); break;
            case EPropertyType::Double: *static_cast<double*>(ptr) = val.double_val; break;
            case EPropertyType::FString: *static_cast<FString*>(ptr) = FString(val.str_val.c_str()); break;
            case EPropertyType::FName: *static_cast<FName*>(ptr) = FName(val.str_val.c_str()); break;
            case EPropertyType::FVector: *static_cast<FVector*>(ptr) = val.vec_val; break;
            case EPropertyType::FRotator: *static_cast<FRotator*>(ptr) = val.rot_val; break;
            default: break;
        }
    };

    for (const auto& f : frags) {
        prop_cursor += f.skip_num;
        for (uint8_t k = 0; k < f.value_num; ++k) {
            const bool is_zero = f.has_zeroes ? readZeroBit(zmask_cursor++) : false;
            const FProperty* p = (prop_cursor < props.size()) ? props[prop_cursor] : nullptr;
            if (is_zero) {
                FReflectedPropValue zv;
                if (p) {
                    switch (p->Type) {
                        case EPropertyType::Bool: zv = FReflectedPropValue::MakeBool(false); break;
                        case EPropertyType::Int32:
                        case EPropertyType::Int64: zv = FReflectedPropValue::MakeInt(0); break;
                        case EPropertyType::Float: zv = FReflectedPropValue::MakeFloat(0.0f); break;
                        case EPropertyType::Double: zv = FReflectedPropValue::MakeDouble(0.0); break;
                        case EPropertyType::FString: zv = FReflectedPropValue::MakeString(""); break;
                        case EPropertyType::FName: zv = FReflectedPropValue::MakeName(""); break;
                        case EPropertyType::FVector: zv = FReflectedPropValue::MakeVector(FVector::ZeroVector); break;
                        case EPropertyType::FRotator: zv = FReflectedPropValue::MakeRotator(FRotator::ZeroRotator); break;
                        default: break;
                    }
                    if (zv.kind != EReflectedValueKind::None) applyProp(p, zv);
                }
            } else {
                const auto kind = static_cast<EReflectedValueKind>(r.Read<uint8_t>());
                if (r.err) return false;
                FReflectedPropValue val;
                val.kind = kind;
                switch (kind) {
                    case EReflectedValueKind::Bool: val = FReflectedPropValue::MakeBool(r.Read<uint8_t>() != 0); break;
                    case EReflectedValueKind::Int: val = FReflectedPropValue::MakeInt(static_cast<int64_t>(r.Read<uint64_t>())); break;
                    case EReflectedValueKind::Float: val = FReflectedPropValue::MakeFloat(r.Read<float>()); break;
                    case EReflectedValueKind::Double: val = FReflectedPropValue::MakeDouble(r.Read<double>()); break;
                    case EReflectedValueKind::Name: val = FReflectedPropValue::MakeName(r.ReadStr()); break;
                    case EReflectedValueKind::String: val = FReflectedPropValue::MakeString(r.ReadStr()); break;
                    case EReflectedValueKind::GameplayTag: val = FReflectedPropValue::MakeGameplayTag(r.ReadStr()); break;
                    case EReflectedValueKind::ObjectPath: val = FReflectedPropValue::MakeObjectPath(r.ReadStr()); break;
                    case EReflectedValueKind::ClassPath: val = FReflectedPropValue::MakeClassPath(r.ReadStr()); break;
                    case EReflectedValueKind::Vector: {
                        double x = r.Read<double>(), y = r.Read<double>(), z = r.Read<double>();
                        val = FReflectedPropValue::MakeVector(FVector(x, y, z));
                        break;
                    }
                    case EReflectedValueKind::Rotator: {
                        double pi = r.Read<double>(), ya = r.Read<double>(), ro = r.Read<double>();
                        val = FReflectedPropValue::MakeRotator(FRotator(pi, ya, ro));
                        break;
                    }
                    case EReflectedValueKind::Color: {
                        float cr = r.Read<float>(), cg = r.Read<float>(), cb = r.Read<float>(), ca = r.Read<float>();
                        val = FReflectedPropValue::MakeColor(FLinearColor(cr, cg, cb, ca));
                        break;
                    }
                    default:
                        return false;
                }
                if (r.err) return false;
                applyProp(p, val);
            }
            ++prop_cursor;
        }
    }
    if (out_consumed) *out_consumed = r.pos;
    return true;
}

// ============================================================================
// Zen Cooked Package Writer & Parser
// ============================================================================
bool WriteZenPackage(const FZenPackageWriteInput& input,
                     std::vector<uint8_t>& out_bytes,
                     std::string* out_err) {
    out_bytes.clear();
    if (input.package_name.empty()) {
        if (out_err) *out_err = "Zen package_name is required";
        return false;
    }

    // Build deduplicated NameBatch (index 0 = package_name)
    std::vector<std::string> names;
    std::unordered_map<std::string, uint32_t> name_to_idx;
    auto internName = [&](const std::string& s) -> uint32_t {
        auto it = name_to_idx.find(s);
        if (it != name_to_idx.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(names.size());
        names.push_back(s);
        name_to_idx[s] = idx;
        return idx;
    };

    const uint32_t pkg_name_idx = internName(input.package_name);
    for (const auto& en : input.extra_names) internName(en);

    // Import table holds unique class script paths referenced by exports
    std::vector<uint32_t> import_name_indices;
    std::unordered_map<std::string, int32_t> cls_to_import;
    auto internClassImport = [&](const std::string& cls_path) -> int32_t {
        auto it = cls_to_import.find(cls_path);
        if (it != cls_to_import.end()) return it->second;
        uint32_t ni = internName(cls_path);
        int32_t imp_idx = -static_cast<int32_t>(import_name_indices.size()) - 1;
        import_name_indices.push_back(ni);
        cls_to_import[cls_path] = imp_idx;
        return imp_idx;
    };

    std::vector<FZenExportMapEntry> export_entries;
    export_entries.reserve(input.exports.size());
    for (const auto& e : input.exports) {
        FZenExportMapEntry me{};
        me.object_name_idx = internName(e.object_name);
        me.class_index = internClassImport(e.class_script_path);
        me.object_flags = e.object_flags;
        me.public_export_hash = HashName64(input.package_name + "." + e.object_name);
        me.cooked_serial_size = e.unversioned_payload.size();
        export_entries.push_back(me);
    }

    // Serialize header: Magic(4) + FZenPackageSummary(52) + NameBatch + ImportMap + ExportMap
    AppendU32(out_bytes, kZenMagic);
    const size_t summary_off = out_bytes.size();
    FZenPackageSummary sum{};
    sum.name_index = pkg_name_idx;
    sum.package_flags = input.package_flags;
    out_bytes.resize(summary_off + sizeof(FZenPackageSummary), 0);

    // NameBatch
    AppendU32(out_bytes, static_cast<uint32_t>(names.size()));
    for (const auto& s : names) AppendStr(out_bytes, s);

    // ImportMap
    sum.import_map_offset = static_cast<int32_t>(out_bytes.size());
    AppendU32(out_bytes, static_cast<uint32_t>(import_name_indices.size()));
    for (uint32_t ni : import_name_indices) AppendU32(out_bytes, ni);

    // ExportMap placeholder
    sum.export_map_offset = static_cast<int32_t>(out_bytes.size());
    AppendU32(out_bytes, static_cast<uint32_t>(export_entries.size()));
    const size_t export_table_off = out_bytes.size();
    out_bytes.resize(export_table_off + export_entries.size() * sizeof(FZenExportMapEntry), 0);

    sum.export_bundle_entries_offset = static_cast<int32_t>(out_bytes.size());
    sum.header_size = static_cast<uint32_t>(out_bytes.size());
    sum.cooked_header_size = sum.header_size;

    // Append export unversioned serial payloads & patch CookedSerialOffset
    for (size_t i = 0; i < input.exports.size(); ++i) {
        export_entries[i].cooked_serial_offset = static_cast<uint64_t>(out_bytes.size());
        export_entries[i].cooked_serial_size = static_cast<uint64_t>(input.exports[i].unversioned_payload.size());
        if (!input.exports[i].unversioned_payload.empty()) {
            size_t o = out_bytes.size();
            out_bytes.resize(o + input.exports[i].unversioned_payload.size());
            std::memcpy(out_bytes.data() + o, input.exports[i].unversioned_payload.data(),
                        input.exports[i].unversioned_payload.size());
        }
    }

    // Patch final summary & export map table
    std::memcpy(out_bytes.data() + summary_off, &sum, sizeof(FZenPackageSummary));
    if (!export_entries.empty()) {
        std::memcpy(out_bytes.data() + export_table_off, export_entries.data(),
                    export_entries.size() * sizeof(FZenExportMapEntry));
    }
    return true;
}

bool ParseZenPackage(const uint8_t* data,
                     size_t size,
                     ParsedUAsset& out_asset,
                     std::vector<FZenDecodedExport>* out_exports,
                     std::string* out_err) {
    out_asset = ParsedUAsset{};
    out_asset.asset_id = Uuid7::New();
    if (out_exports) out_exports->clear();

    if (!data || size < 4u + sizeof(FZenPackageSummary)) {
        if (out_err) *out_err = "Zen package buffer too small";
        return false;
    }

    ZenReader r{data, size, 0, false};
    const uint32_t magic = r.Read<uint32_t>();
    if (magic != kZenMagic) {
        if (out_err) *out_err = "Invalid Zen package magic";
        return false;
    }

    FZenPackageSummary sum = r.Read<FZenPackageSummary>();
    if (r.err || sum.header_size > size) {
        if (out_err) *out_err = "Corrupt Zen package summary";
        return false;
    }

    // NameBatch
    const uint32_t name_count = r.Read<uint32_t>();
    if (r.err || name_count > 1000000u) return false;
    out_asset.names.reserve(name_count);
    for (uint32_t i = 0; i < name_count; ++i) {
        out_asset.names.push_back(r.ReadStr());
        if (r.err) return false;
    }
    if (sum.name_index < out_asset.names.size()) {
        out_asset.package_name = out_asset.names[sum.name_index];
    }
    out_asset.package_format_version = 1018;

    // ImportMap
    if (sum.import_map_offset < 0 || static_cast<size_t>(sum.import_map_offset) >= size) return false;
    r.pos = static_cast<size_t>(sum.import_map_offset);
    const uint32_t imp_count = r.Read<uint32_t>();
    if (r.err || imp_count > 100000u) return false;
    out_asset.imports.reserve(imp_count);
    for (uint32_t i = 0; i < imp_count; ++i) {
        uint32_t ni = r.Read<uint32_t>();
        if (r.err || ni >= out_asset.names.size()) return false;
        UAssetImport imp{};
        imp.class_name = "Class";
        imp.object_name = out_asset.names[ni];
        imp.package_name = out_asset.names[ni];
        out_asset.imports.push_back(std::move(imp));
    }

    // ExportMap
    if (sum.export_map_offset < 0 || static_cast<size_t>(sum.export_map_offset) >= size) return false;
    r.pos = static_cast<size_t>(sum.export_map_offset);
    const uint32_t exp_count = r.Read<uint32_t>();
    if (r.err || exp_count > 100000u) return false;
    out_asset.exports.reserve(exp_count);
    if (out_exports) out_exports->reserve(exp_count);

    for (uint32_t i = 0; i < exp_count; ++i) {
        FZenExportMapEntry me = r.Read<FZenExportMapEntry>();
        if (r.err || me.object_name_idx >= out_asset.names.size()) return false;
        if (me.cooked_serial_offset + me.cooked_serial_size > size) return false;

        std::string cls_path = "/Script/CoreUObject.Object";
        if (me.class_index < 0) {
            size_t ii = static_cast<size_t>(-me.class_index - 1);
            if (ii < out_asset.imports.size()) cls_path = out_asset.imports[ii].object_name;
        }

        UAssetExport ue{};
        ue.object_name = out_asset.names[me.object_name_idx];
        ue.class_name = cls_path;
        ue.class_index = me.class_index;
        ue.outer_index = me.outer_index;
        ue.super_index = me.super_index;
        ue.serial_offset = static_cast<int64_t>(me.cooked_serial_offset);
        ue.serial_size = static_cast<int64_t>(me.cooked_serial_size);
        ue.object_flags = me.object_flags;
        out_asset.exports.push_back(ue);

        if (i == 0) {
            out_asset.primary_name = ue.object_name;
            out_asset.primary_class = cls_path;
        }

        if (out_exports) {
            FZenDecodedExport de{};
            de.export_id = Uuid7::New();
            de.object_name = ue.object_name;
            de.class_script_path = cls_path;
            de.object_flags = me.object_flags;
            de.public_export_hash = me.public_export_hash;
            if (me.cooked_serial_size > 0) {
                de.unversioned_payload.assign(
                    data + static_cast<size_t>(me.cooked_serial_offset),
                    data + static_cast<size_t>(me.cooked_serial_offset + me.cooked_serial_size));
            }
            out_exports->push_back(std::move(de));
        }
    }

    return true;
}

UObject* HydrateZenExportObject(const FZenDecodedExport& exp, UObject* outer) {
    UClass* cls = ClassRegistry::Get().FindClassByPath(exp.class_script_path);
    if (!cls) cls = ResolveAssetClass(exp.class_script_path);
    if (!cls) cls = UObject::StaticClass();

    UObject* obj = cls->CreateInstance();
    if (!obj) return nullptr;
    obj->ObjectClass = cls;
    obj->OuterPrivate = outer;
    obj->NamePrivate = FName(exp.object_name.c_str());
    obj->ObjectFlags |= exp.object_flags;
    obj->PostInitProperties();

    if (!exp.unversioned_payload.empty()) {
        DecodeUnversionedProperties(obj, exp.unversioned_payload.data(), exp.unversioned_payload.size());
    }
    obj->PostLoad();
    return obj;
}

FVioUnversionedSchemaRegistry& FVioUnversionedSchemaRegistry::Get() {
    static FVioUnversionedSchemaRegistry inst;
    return inst;
}

size_t FVioUnversionedSchemaRegistry::BuildFromClassRegistry() {
    by_class_id_.clear();
    class_id_by_path_.clear();
    std::vector<UClass*> classes;
    ClassRegistry::Get().GetAllClasses(classes);
    for (UClass* cls : classes) {
        if (!cls || !cls->ClassId.IsValid()) continue;
        FVioUnversionedSchemaEntry entry;
        entry.schema_id = Uuid7::New();
        entry.class_id = cls->ClassId;
        entry.class_script_path = cls->ScriptPath.Std();
        entry.ordered_properties = CollectSchemaProperties(cls);
        if (!entry.class_script_path.empty()) {
            class_id_by_path_[entry.class_script_path] = cls->ClassId;
        }
        by_class_id_.emplace(cls->ClassId, std::move(entry));
    }
    return by_class_id_.size();
}

const FVioUnversionedSchemaEntry* FVioUnversionedSchemaRegistry::FindSchemaByClassId(const Uuid7& class_id) const {
    auto it = by_class_id_.find(class_id);
    return (it != by_class_id_.end()) ? &it->second : nullptr;
}

const FVioUnversionedSchemaEntry* FVioUnversionedSchemaRegistry::FindSchemaByClassPath(const std::string& script_path) const {
    auto pit = class_id_by_path_.find(script_path);
    if (pit == class_id_by_path_.end()) return nullptr;
    return FindSchemaByClassId(pit->second);
}

bool FVioUnversionedSchemaRegistry::EncodeWithSchema(const UObject* obj, std::vector<uint8_t>& out_bytes) const {
    if (!obj || !obj->GetClass()) return false;
    return EncodeUnversionedProperties(obj, out_bytes);
}

bool FVioUnversionedSchemaRegistry::DecodeWithSchema(UObject* obj, const uint8_t* data, size_t size, size_t* out_consumed) const {
    if (!obj || !obj->GetClass()) return false;
    return DecodeUnversionedProperties(obj, data, size, out_consumed);
}

} // namespace ooovio
