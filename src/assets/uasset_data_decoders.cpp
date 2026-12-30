#include "ooovio/uasset_data_decoders.h"
#include "ooovio/uasset_reader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_set>

namespace ooovio {

namespace {

static std::string LowerStr(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool ReadAllBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static int32_t RdI32(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

static float RdF32(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, 4);
    return v;
}

static double RdF64(const uint8_t* p) {
    double v = 0.0;
    std::memcpy(&v, p, 8);
    return v;
}

static int32_t FindNameIdx(const std::vector<std::string>& names, const char* target) {
    std::string lt = LowerStr(target);
    for (size_t i = 0; i < names.size(); ++i) {
        if (LowerStr(names[i]) == lt) return static_cast<int32_t>(i);
    }
    return -1;
}

static std::string ResolveImportPath(int32_t pkg_idx, const ParsedUAsset& pkg) {
    if (pkg_idx < 0) {
        size_t ii = static_cast<size_t>(-pkg_idx - 1);
        if (ii < pkg.imports.size()) {
            const auto& imp = pkg.imports[ii];
            if (!imp.package_name.empty()) return imp.package_name + "." + imp.object_name;
            if (imp.outer_index < 0) {
                std::string parent = ResolveImportPath(imp.outer_index, pkg);
                if (!parent.empty()) return parent + "." + imp.object_name;
            }
            return imp.object_name;
        }
    } else if (pkg_idx > 0) {
        size_t ei = static_cast<size_t>(pkg_idx - 1);
        if (ei < pkg.exports.size()) return pkg.exports[ei].object_name;
    }
    return {};
}

static std::string ReadFNameAt(const std::vector<uint8_t>& raw, size_t off, const std::vector<std::string>& names) {
    if (off + 8 > raw.size()) return {};
    int32_t idx = RdI32(&raw[off]);
    int32_t num = RdI32(&raw[off + 4]);
    if (idx < 0 || static_cast<size_t>(idx) >= names.size() || num < 0 || num > 100000) return {};
    if (num == 0) return names[static_cast<size_t>(idx)];
    return names[static_cast<size_t>(idx)] + "_" + std::to_string(num - 1);
}

static std::string ReadFStringAt(const std::vector<uint8_t>& raw, size_t off, size_t end) {
    if (off + 4 > end) return {};
    int32_t len = RdI32(&raw[off]);
    if (len == 0) return {};
    if (len > 0 && len < 4096 && off + 4 + static_cast<size_t>(len) <= end) {
        size_t slen = static_cast<size_t>(len);
        if (slen > 0 && raw[off + 4 + slen - 1] == 0) slen--;
        return std::string(reinterpret_cast<const char*>(&raw[off + 4]), slen);
    }
    if (len < 0 && -len < 4096 && off + 4 + static_cast<size_t>(-len) * 2u <= end) {
        size_t wlen = static_cast<size_t>(-len);
        std::string out;
        out.reserve(wlen);
        for (size_t i = 0; i + 1 < wlen; ++i) {
            uint16_t ch = static_cast<uint16_t>(raw[off + 4 + i * 2]) | (static_cast<uint16_t>(raw[off + 4 + i * 2 + 1]) << 8);
            if (ch < 128) out.push_back(static_cast<char>(ch));
        }
        return out;
    }
    return {};
}

// Scans a binary slice [begin, end) for standard tagged FProperty patterns (supporting both
// legacy UE5.0-5.3 and UE5.4+ compact property tags) and collects scalar/string/bool/object fields.
static void ScanTaggedPropertiesInRange(const std::vector<uint8_t>& raw,
                                        size_t begin, size_t end,
                                        const ParsedUAsset& pkg,
                                        std::unordered_map<std::string, double>& out_nums,
                                        std::unordered_map<std::string, std::string>& out_strs,
                                        std::unordered_map<std::string, bool>& out_bools,
                                        std::vector<std::string>& out_refs) {
    if (begin >= end || end > raw.size()) return;
    const auto& names = pkg.names;
    const int32_t float_i  = FindNameIdx(names, "FloatProperty");
    const int32_t double_i = FindNameIdx(names, "DoubleProperty");
    const int32_t int_i    = FindNameIdx(names, "IntProperty");
    const int32_t int64_i  = FindNameIdx(names, "Int64Property");
    const int32_t uint32_i = FindNameIdx(names, "UInt32Property");
    const int32_t bool_i   = FindNameIdx(names, "BoolProperty");
    const int32_t str_i    = FindNameIdx(names, "StrProperty");
    const int32_t name_i   = FindNameIdx(names, "NameProperty");
    const int32_t obj_i    = FindNameIdx(names, "ObjectProperty");
    const int32_t soft_i   = FindNameIdx(names, "SoftObjectProperty");
    const int32_t enum_i   = FindNameIdx(names, "EnumProperty");
    const int32_t byte_i   = FindNameIdx(names, "ByteProperty");

    auto isKnownType = [&](int32_t ti) {
        return ti >= 0 && (ti == float_i || ti == double_i || ti == int_i || ti == int64_i ||
                           ti == uint32_i || ti == bool_i || ti == str_i || ti == name_i ||
                           ti == obj_i || ti == soft_i || ti == enum_i || ti == byte_i);
    };

    for (size_t p = begin; p + 20 <= end; ++p) {
        int32_t pname_i = RdI32(&raw[p]);
        int32_t pname_n = RdI32(&raw[p + 4]);
        int32_t tname_i = RdI32(&raw[p + 8]);
        int32_t tname_n = RdI32(&raw[p + 12]);
        if (pname_n != 0 || tname_n != 0) continue;
        if (pname_i < 0 || static_cast<size_t>(pname_i) >= names.size()) continue;
        if (!isKnownType(tname_i)) continue;
        const std::string& pname = names[static_cast<size_t>(pname_i)];
        if (pname.empty() || pname == "None") continue;

        // Legacy FPropertyTag: name(8) + type(8) + size(4) + arrayIdx(4) + [boolVal(1)] + hasGuid(1)
        // UE5.4+ FPropertyTag: name(8) + type(8) + numParams(4) + size(4) + flags(1)
        const bool is_v54 = (pkg.package_format_version >= 1012);
        const int32_t sz_legacy = RdI32(&raw[p + 16]);
        const int32_t sz_v54 = (p + 24 <= end) ? RdI32(&raw[p + 20]) : -1;

        size_t val_off = 0;
        int32_t sz = 0;
        if (is_v54 && sz_v54 >= 0 && sz_v54 < 65536 && RdI32(&raw[p + 16]) == 0 && p + 25 + static_cast<size_t>(sz_v54) <= end) {
            sz = sz_v54;
            val_off = p + 25;
        } else if (sz_legacy >= 0 && sz_legacy < 65536 && p + 25 + static_cast<size_t>(sz_legacy) <= end) {
            sz = sz_legacy;
            val_off = p + 25;
        } else {
            continue;
        }

        if (tname_i == float_i && sz == 4 && val_off + 4 <= end) {
            float v = RdF32(&raw[val_off]);
            if (std::isfinite(v) && std::fabs(v) < 1e9f) out_nums[pname] = static_cast<double>(v);
        } else if (tname_i == double_i && sz == 8 && val_off + 8 <= end) {
            double v = RdF64(&raw[val_off]);
            if (std::isfinite(v) && std::fabs(v) < 1e12) out_nums[pname] = v;
        } else if ((tname_i == int_i || tname_i == uint32_i) && sz == 4 && val_off + 4 <= end) {
            out_nums[pname] = static_cast<double>(RdI32(&raw[val_off]));
        } else if (tname_i == int64_i && sz == 8 && val_off + 8 <= end) {
            int64_t iv = 0;
            std::memcpy(&iv, &raw[val_off], 8);
            out_nums[pname] = static_cast<double>(iv);
        } else if (tname_i == bool_i && sz == 0) {
            uint8_t flags_byte = raw[p + 24];
            bool bval = is_v54 ? ((flags_byte & 0x10u) != 0u) : (raw[p + 24] != 0u);
            out_bools[pname] = bval;
        } else if (tname_i == str_i && sz >= 4 && val_off + static_cast<size_t>(sz) <= end) {
            std::string s = ReadFStringAt(raw, val_off, val_off + static_cast<size_t>(sz));
            if (!s.empty()) out_strs[pname] = s;
        } else if (tname_i == name_i && sz == 8 && val_off + 8 <= end) {
            std::string s = ReadFNameAt(raw, val_off, names);
            if (!s.empty()) out_strs[pname] = s;
        } else if (tname_i == obj_i && sz == 4 && val_off + 4 <= end) {
            std::string rp = ResolveImportPath(RdI32(&raw[val_off]), pkg);
            if (!rp.empty()) {
                out_strs[pname] = rp;
                out_refs.push_back(rp);
            }
        } else if (tname_i == enum_i || tname_i == byte_i) {
            // Enum value often stored as 8B FName at end of property header + value
            if (sz == 8 && val_off + 8 <= end) {
                std::string ev = ReadFNameAt(raw, val_off, names);
                if (!ev.empty()) out_strs[pname] = ev;
            }
        }
    }
}

static const UAssetExport* FindPrimaryExportByClass(const ParsedUAsset& pkg, const std::vector<const char*>& class_names) {
    for (const auto& exp : pkg.exports) {
        std::string lc = LowerStr(exp.class_name);
        for (const char* target : class_names) {
            if (lc == LowerStr(target)) return &exp;
        }
    }
    return nullptr;
}

static bool IsStandardInputKeyName(const std::string& n) {
    static const std::unordered_set<std::string> kKeys = {
        "W", "A", "S", "D", "E", "Q", "R", "F", "C", "V", "X", "Z", "T", "G", "B", "I", "M", "P", "Tab",
        "SpaceBar", "LeftShift", "RightShift", "LeftControl", "RightControl", "LeftAlt", "RightAlt",
        "Escape", "Enter", "BackSpace", "Up", "Down", "Left", "Right",
        "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Zero",
        "LeftMouseButton", "RightMouseButton", "MiddleMouseButton", "Mouse2D", "MouseX", "MouseY",
        "MouseWheelAxis", "MouseScrollUp", "MouseScrollDown",
        "Gamepad_Left2D", "Gamepad_Right2D", "Gamepad_FaceButton_Bottom", "Gamepad_FaceButton_Right",
        "Gamepad_FaceButton_Left", "Gamepad_FaceButton_Top", "Gamepad_LeftShoulder", "Gamepad_RightShoulder",
        "Gamepad_LeftTrigger", "Gamepad_RightTrigger", "Gamepad_LeftTriggerAxis", "Gamepad_RightTriggerAxis",
        "Gamepad_DPad_Up", "Gamepad_DPad_Down", "Gamepad_DPad_Left", "Gamepad_DPad_Right"
    };
    return kKeys.count(n) > 0;
}

} // namespace

// ============================================================================
// FVioDecodedCurveFloat::Evaluate
// ============================================================================
float FVioDecodedCurveFloat::Evaluate(float time) const {
    if (keys.empty()) return 0.0f;
    if (keys.size() == 1u || time <= keys.front().time) return keys.front().value;
    if (time >= keys.back().time) return keys.back().value;

    for (size_t i = 0; i + 1 < keys.size(); ++i) {
        const auto& k0 = keys[i];
        const auto& k1 = keys[i + 1];
        if (time >= k0.time && time <= k1.time) {
            float dt = k1.time - k0.time;
            if (dt <= 1e-6f) return k0.value;
            float u = (time - k0.time) / dt;
            bool has_tangents = (std::fabs(k0.leave_tangent) > 1e-5f || std::fabs(k1.arrive_tangent) > 1e-5f);
            if (!has_tangents) {
                return k0.value + (k1.value - k0.value) * u;
            }
            float u2 = u * u, u3 = u2 * u;
            float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
            float h10 = u3 - 2.0f * u2 + u;
            float h01 = -2.0f * u3 + 3.0f * u2;
            float h11 = u3 - u2;
            return h00 * k0.value + h10 * dt * k0.leave_tangent + h01 * k1.value + h11 * dt * k1.arrive_tangent;
        }
    }
    return keys.back().value;
}

// ============================================================================
// 1. ExtractUAssetDataTable
// ============================================================================
bool ExtractUAssetDataTable(const std::string& file_path, FVioDecodedDataTable& out) {
    out = FVioDecodedDataTable{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"DataTable", "CompositeDataTable"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.table_name = exp->object_name;

    for (const auto& imp : pkg.imports) {
        if (imp.class_name == "ScriptStruct" || imp.class_name == "UserDefinedStruct") {
            out.row_struct_name = imp.object_name;
            break;
        }
    }

    std::vector<uint8_t> raw;
    if (!ReadAllBytes(file_path, raw)) return false;
    if (exp->serial_offset < 0 || exp->serial_size <= 0 ||
        static_cast<size_t>(exp->serial_offset + exp->serial_size) > raw.size()) return false;

    const size_t s0 = static_cast<size_t>(exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(exp->serial_size);
    const int32_t none_idx = FindNameIdx(pkg.names, "None");

    // A UDataTable serializes: [Header FProperties...] -> "None" (8B FName) -> int32 NumRows ->
    //   for each row: FName RowKey (8B) -> [Row FProperties...] -> "None" (8B FName)
    size_t row_map_start = s0;
    if (none_idx >= 0) {
        for (size_t p = s0; p + 12 <= s1; ++p) {
            if (RdI32(&raw[p]) == none_idx && RdI32(&raw[p + 4]) == 0) {
                int32_t cand_rows = RdI32(&raw[p + 8]);
                if (cand_rows >= 1 && cand_rows <= 4096) {
                    // Verify next 8 bytes look like a valid non-None FName (row key)
                    if (p + 20 <= s1) {
                        int32_t rk_i = RdI32(&raw[p + 12]);
                        int32_t rk_n = RdI32(&raw[p + 16]);
                        if (rk_i >= 0 && static_cast<size_t>(rk_i) < pkg.names.size() && rk_i != none_idx && rk_n >= 0 && rk_n < 10000) {
                            row_map_start = p + 8;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (row_map_start + 12 <= s1) {
        int32_t num_rows = RdI32(&raw[row_map_start]);
        if (num_rows >= 1 && num_rows <= 4096) {
            size_t cur = row_map_start + 4;
            for (int32_t r = 0; r < num_rows && cur + 8 <= s1; ++r) {
                std::string rname = ReadFNameAt(raw, cur, pkg.names);
                if (rname.empty() || rname == "None") break;
                cur += 8;
                // Find the terminating "None" FName for this row's property list
                size_t row_end = s1;
                if (none_idx >= 0) {
                    for (size_t q = cur; q + 8 <= s1; ++q) {
                        if (RdI32(&raw[q]) == none_idx && RdI32(&raw[q + 4]) == 0) {
                            // Verify it's either end of export or followed by another valid FName
                            if (r + 1 == num_rows || q + 16 <= s1) {
                                row_end = q;
                                break;
                            }
                        }
                    }
                }
                FVioDataTableRow row;
                row.row_id = Uuid7::New();
                row.row_name = rname;
                ScanTaggedPropertiesInRange(raw, cur, row_end, pkg, row.numbers, row.strings, row.bools, row.object_refs);
                out.rows.push_back(std::move(row));
                cur = (row_end + 8 <= s1) ? (row_end + 8) : s1;
            }
        }
    }

    // Fallback: if row map layout differed (e.g. nested struct None), capture top-level table properties
    if (out.rows.empty()) {
        FVioDataTableRow fallback;
        fallback.row_id = Uuid7::New();
        fallback.row_name = "Row_0";
        ScanTaggedPropertiesInRange(raw, s0, s1, pkg, fallback.numbers, fallback.strings, fallback.bools, fallback.object_refs);
        if (!fallback.numbers.empty() || !fallback.strings.empty() || !fallback.object_refs.empty()) {
            out.rows.push_back(std::move(fallback));
        }
    }
    return true;
}

// ============================================================================
// 2. ExtractUAssetCurveFloat
// ============================================================================
bool ExtractUAssetCurveFloat(const std::string& file_path, FVioDecodedCurveFloat& out) {
    out = FVioDecodedCurveFloat{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"CurveFloat", "CurveBase"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.curve_name = exp->object_name;

    std::vector<uint8_t> raw;
    if (!ReadAllBytes(file_path, raw)) return false;
    if (exp->serial_offset < 0 || exp->serial_size <= 0 ||
        static_cast<size_t>(exp->serial_offset + exp->serial_size) > raw.size()) return false;

    const size_t s0 = static_cast<size_t>(exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(exp->serial_size);

    // Strategy A: Scan for packed FRichCurveKey array (struct size = 28 bytes:
    //   InterpMode(1), TangentMode(1), TangentWeightMode(1), Time(4), Value(4),
    //   ArriveTangent(4), ArriveTangentWeight(4), LeaveTangent(4), LeaveTangentWeight(4) = 27B or 28B)
    // In UE binary assets, FRichCurve::Keys is serialized as TArray<FRichCurveKey> where each element is 27 bytes
    // preceded by int32 KeyCount after the "Keys" ArrayProperty header!
    const int32_t keys_idx = FindNameIdx(pkg.names, "Keys");
    if (keys_idx >= 0) {
        for (size_t p = s0; p + 24 <= s1; ++p) {
            if (RdI32(&raw[p]) != keys_idx || RdI32(&raw[p + 4]) != 0) continue;
            // Search forward up to 128 bytes for the TArray<FRichCurveKey> count + packed 27B keys
            size_t search_end = std::min(s1, p + 128u);
            for (size_t q = p + 16; q + 4 + 27 <= search_end; ++q) {
                int32_t cnt = RdI32(&raw[q]);
                if (cnt < 1 || cnt > 1024) continue;
                size_t kstart = q + 4;
                if (kstart + static_cast<size_t>(cnt) * 27u > s1) continue;
                std::vector<FVioRichCurveKey> cand;
                bool ok = true;
                float prev_t = -1e20f;
                for (int32_t k = 0; k < cnt; ++k) {
                    const uint8_t* kp = &raw[kstart + static_cast<size_t>(k) * 27u];
                    uint8_t interp = kp[0], tmode = kp[1], twmode = kp[2];
                    float t = RdF32(kp + 3);
                    float v = RdF32(kp + 7);
                    float at = RdF32(kp + 11);
                    float aw = RdF32(kp + 15);
                    float lt = RdF32(kp + 19);
                    float lw = RdF32(kp + 23);
                    if (interp > 4 || tmode > 4 || twmode > 4 ||
                        !std::isfinite(t) || !std::isfinite(v) || !std::isfinite(at) || !std::isfinite(lt) ||
                        !std::isfinite(aw) || !std::isfinite(lw) ||
                        std::fabs(t) > 1e7f || std::fabs(v) > 1e7f || t < prev_t - 1e-4f) {
                        ok = false;
                        break;
                    }
                    prev_t = t;
                    cand.push_back({t, v, at, lt});
                }
                if (ok && !cand.empty()) {
                    out.keys = std::move(cand);
                    return true;
                }
            }
        }
    }

    // Strategy B: Fallback tagged Time/Value float property pairs
    const int32_t time_idx = FindNameIdx(pkg.names, "Time");
    const int32_t val_idx = FindNameIdx(pkg.names, "Value");
    const int32_t float_idx = FindNameIdx(pkg.names, "FloatProperty");
    if (time_idx >= 0 && val_idx >= 0 && float_idx >= 0) {
        std::vector<float> times, vals;
        for (size_t p = s0; p + 29 <= s1; ++p) {
            int32_t ni = RdI32(&raw[p]);
            int32_t nn = RdI32(&raw[p + 4]);
            int32_t ti = RdI32(&raw[p + 8]);
            int32_t tn = RdI32(&raw[p + 12]);
            if (nn != 0 || tn != 0 || ti != float_idx) continue;
            if (ni != time_idx && ni != val_idx) continue;
            float f = RdF32(&raw[p + 25]);
            if (std::isfinite(f) && std::fabs(f) < 1e7f) {
                if (ni == time_idx) times.push_back(f);
                else vals.push_back(f);
            }
        }
        size_t n = std::min(times.size(), vals.size());
        for (size_t i = 0; i < n; ++i) {
            out.keys.push_back({times[i], vals[i], 0.0f, 0.0f});
        }
        std::sort(out.keys.begin(), out.keys.end(), [](const auto& a, const auto& b) { return a.time < b.time; });
    }
    return true;
}

// ============================================================================
// 3. ExtractUAssetDataAsset
// ============================================================================
bool ExtractUAssetDataAsset(const std::string& file_path, FVioDecodedDataAsset& out) {
    out = FVioDecodedDataAsset{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = nullptr;
    for (const auto& e : pkg.exports) {
        if (e.class_name == "MetaData" || e.class_name == "PackageMetaData") continue;
        if (e.outer_index == 0) { exp = &e; break; }
    }
    if (!exp && !pkg.exports.empty()) exp = &pkg.exports.front();
    if (!exp) return false;

    out.asset_id = pkg.asset_id;
    out.asset_name = exp->object_name;
    out.asset_class = exp->class_name;

    std::vector<uint8_t> raw;
    if (!ReadAllBytes(file_path, raw)) return false;
    if (exp->serial_offset < 0 || exp->serial_size <= 0 ||
        static_cast<size_t>(exp->serial_offset + exp->serial_size) > raw.size()) return false;

    const size_t s0 = static_cast<size_t>(exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(exp->serial_size);
    ScanTaggedPropertiesInRange(raw, s0, s1, pkg, out.numbers, out.strings, out.bools, out.referenced_assets);

    // Also include external /Game/ asset package imports referenced by this DataAsset
    std::unordered_set<std::string> seen(out.referenced_assets.begin(), out.referenced_assets.end());
    for (const auto& imp : pkg.imports) {
        if (imp.class_name == "Package" && imp.object_name.rfind("/Game/", 0) == 0) {
            if (seen.insert(imp.object_name).second) out.referenced_assets.push_back(imp.object_name);
        }
    }
    return true;
}

// ============================================================================
// 4. ExtractUAssetInputAction & ExtractUAssetInputMappingContext
// ============================================================================
bool ExtractUAssetInputAction(const std::string& file_path, FVioDecodedInputAction& out) {
    out = FVioDecodedInputAction{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"InputAction"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.action_name = exp->object_name;

    // Infer ValueType from name table / enum values & triggers/modifiers from sub-exports
    for (const auto& n : pkg.names) {
        if (n.find("Axis3D") != std::string::npos) out.value_type = EVioDecodedInputValueType::Axis3D;
        else if (n.find("Axis2D") != std::string::npos && out.value_type < EVioDecodedInputValueType::Axis2D)
            out.value_type = EVioDecodedInputValueType::Axis2D;
        else if (n.find("Axis1D") != std::string::npos && out.value_type < EVioDecodedInputValueType::Axis1D)
            out.value_type = EVioDecodedInputValueType::Axis1D;
    }
    for (const auto& e : pkg.exports) {
        if (e.class_name.rfind("InputTrigger", 0) == 0) out.triggers.push_back(e.class_name);
        else if (e.class_name.rfind("InputModifier", 0) == 0) out.modifiers.push_back(e.class_name);
    }

    std::vector<uint8_t> raw;
    if (ReadAllBytes(file_path, raw) && exp->serial_offset >= 0 && exp->serial_size > 0 &&
        static_cast<size_t>(exp->serial_offset + exp->serial_size) <= raw.size()) {
        std::unordered_map<std::string, double> nums;
        std::unordered_map<std::string, std::string> strs;
        std::unordered_map<std::string, bool> bools;
        std::vector<std::string> refs;
        ScanTaggedPropertiesInRange(raw, static_cast<size_t>(exp->serial_offset),
                                    static_cast<size_t>(exp->serial_offset + exp->serial_size),
                                    pkg, nums, strs, bools, refs);
        if (bools.count("bConsumeInput")) out.consume_input = bools["bConsumeInput"];
        if (bools.count("bTriggerWhenPaused")) out.trigger_when_paused = bools["bTriggerWhenPaused"];
    }
    return true;
}

bool ExtractUAssetInputMappingContext(const std::string& file_path, FVioDecodedInputMappingContext& out) {
    out = FVioDecodedInputMappingContext{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"InputMappingContext"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.context_name = exp->object_name;

    std::vector<uint8_t> raw;
    if (!ReadAllBytes(file_path, raw)) return false;
    if (exp->serial_offset < 0 || exp->serial_size <= 0 ||
        static_cast<size_t>(exp->serial_offset + exp->serial_size) > raw.size()) return false;

    const size_t s0 = static_cast<size_t>(exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(exp->serial_size);

    // Collect InputAction imports (negative package indices)
    std::unordered_map<int32_t, std::string> action_imports;
    for (size_t i = 0; i < pkg.imports.size(); ++i) {
        if (pkg.imports[i].class_name == "InputAction") {
            int32_t idx = -static_cast<int32_t>(i + 1);
            action_imports[idx] = ResolveImportPath(idx, pkg);
        }
    }

    // Scan export bytes for (Action ObjectProperty import index) paired with nearby Key FName!
    std::string current_action;
    std::unordered_set<std::string> seen_pairs;
    for (size_t p = s0; p + 8 <= s1; p += 1) {
        int32_t v = RdI32(&raw[p]);
        auto ait = action_imports.find(v);
        if (ait != action_imports.end()) {
            current_action = ait->second;
            continue;
        }
        int32_t nnum = RdI32(&raw[p + 4]);
        if (nnum == 0 && v >= 0 && static_cast<size_t>(v) < pkg.names.size()) {
            const std::string& nm = pkg.names[static_cast<size_t>(v)];
            if (IsStandardInputKeyName(nm)) {
                std::string act = current_action.empty() && !action_imports.empty()
                    ? action_imports.begin()->second
                    : current_action;
                std::string pair_key = act + "|" + nm;
                if (!act.empty() && seen_pairs.insert(pair_key).second) {
                    FVioDecodedActionMapping m;
                    m.mapping_id = Uuid7::New();
                    m.action_path = act;
                    m.key_name = nm;
                    out.mappings.push_back(std::move(m));
                }
            }
        }
    }

    // Attach sub-export modifiers/triggers metadata to first matching mapping if present
    for (const auto& e : pkg.exports) {
        if (e.class_name.rfind("InputModifier", 0) == 0 && !out.mappings.empty()) {
            out.mappings.front().modifiers.push_back(e.class_name);
        } else if (e.class_name.rfind("InputTrigger", 0) == 0 && !out.mappings.empty()) {
            out.mappings.front().triggers.push_back(e.class_name);
        }
    }
    return true;
}

// ============================================================================
// 5. ExtractUAssetBehaviorTree & ExtractUAssetBlackboard
// ============================================================================
bool ExtractUAssetBehaviorTree(const std::string& file_path, FVioDecodedBehaviorTree& out) {
    out = FVioDecodedBehaviorTree{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"BehaviorTree"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.tree_name = exp->object_name;

    for (size_t i = 0; i < pkg.imports.size(); ++i) {
        if (pkg.imports[i].class_name == "BlackboardData") {
            out.blackboard_asset_path = ResolveImportPath(-static_cast<int32_t>(i + 1), pkg);
            break;
        }
    }

    for (size_t i = 0; i < pkg.exports.size(); ++i) {
        const auto& e = pkg.exports[i];
        std::string lc = LowerStr(e.class_name);
        EVioBTNodeKind kind = EVioBTNodeKind::Task;
        bool is_bt_node = false;
        if (lc.find("btcomposite") != std::string::npos || lc.find("selector") != std::string::npos ||
            lc.find("sequence") != std::string::npos || lc.find("simpleparallel") != std::string::npos) {
            kind = EVioBTNodeKind::Composite;
            is_bt_node = true;
        } else if (lc.find("bttask") != std::string::npos) {
            kind = EVioBTNodeKind::Task;
            is_bt_node = true;
        } else if (lc.find("btdecorator") != std::string::npos) {
            kind = EVioBTNodeKind::Decorator;
            is_bt_node = true;
        } else if (lc.find("btservice") != std::string::npos) {
            kind = EVioBTNodeKind::Service;
            is_bt_node = true;
        } else if (lc == "behaviortree") {
            kind = EVioBTNodeKind::Root;
            is_bt_node = true;
        }
        if (is_bt_node) {
            FVioDecodedBTNode node;
            node.node_id = Uuid7::New();
            node.export_index = static_cast<int32_t>(i + 1);
            node.outer_export_index = e.outer_index;
            node.kind = kind;
            node.node_class = e.class_name;
            node.node_name = e.object_name;
            out.nodes.push_back(std::move(node));
        }
    }
    return true;
}

bool ExtractUAssetBlackboard(const std::string& file_path, FVioDecodedBlackboard& out) {
    out = FVioDecodedBlackboard{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"BlackboardData"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.blackboard_name = exp->object_name;

    // Collect BlackboardKeyType_* sub-exports by 1-based export index
    std::unordered_map<int32_t, std::string> key_types_by_export;
    std::vector<std::string> ordered_key_types;
    for (size_t i = 0; i < pkg.exports.size(); ++i) {
        const std::string& cn = pkg.exports[i].class_name;
        if (cn.rfind("BlackboardKeyType_", 0) == 0) {
            std::string short_type = cn.substr(18);
            key_types_by_export[static_cast<int32_t>(i + 1)] = short_type;
            ordered_key_types.push_back(short_type);
        }
    }

    std::vector<uint8_t> raw;
    if (ReadAllBytes(file_path, raw) && exp->serial_offset >= 0 && exp->serial_size > 0 &&
        static_cast<size_t>(exp->serial_offset + exp->serial_size) <= raw.size()) {
        const size_t s0 = static_cast<size_t>(exp->serial_offset);
        const size_t s1 = s0 + static_cast<size_t>(exp->serial_size);
        const int32_t entry_idx = FindNameIdx(pkg.names, "EntryName");
        const int32_t name_prop_idx = FindNameIdx(pkg.names, "NameProperty");
        const bool is_v54 = (pkg.package_format_version >= 1012);

        if (entry_idx >= 0 && name_prop_idx >= 0) {
            size_t kt_cursor = 0;
            for (size_t p = s0; p + 33 <= s1; ++p) {
                if (RdI32(&raw[p]) == entry_idx && RdI32(&raw[p + 4]) == 0 &&
                    RdI32(&raw[p + 8]) == name_prop_idx && RdI32(&raw[p + 12]) == 0) {
                    size_t voff = p + 25;
                    if (!is_v54 && RdI32(&raw[p + 16]) != 8) continue;
                    if (is_v54 && RdI32(&raw[p + 20]) != 8 && RdI32(&raw[p + 16]) != 8) continue;
                    std::string ename = ReadFNameAt(raw, voff, pkg.names);
                    if (!ename.empty() && ename != "None") {
                        FVioDecodedBlackboardKey k;
                        k.key_id = Uuid7::New();
                        k.entry_name = ename;
                        k.key_type = (kt_cursor < ordered_key_types.size()) ? ordered_key_types[kt_cursor++] : "Object";
                        out.keys.push_back(std::move(k));
                    }
                }
            }
        }
    }

    // Fallback if keys only exist as BlackboardKeyType_* exports without standard EntryName spacing
    if (out.keys.empty() && !ordered_key_types.empty()) {
        for (size_t i = 0; i < ordered_key_types.size(); ++i) {
            FVioDecodedBlackboardKey k;
            k.key_id = Uuid7::New();
            k.entry_name = "Key_" + std::to_string(i);
            k.key_type = ordered_key_types[i];
            out.keys.push_back(std::move(k));
        }
    }
    return true;
}

// ============================================================================
// 6. ExtractUAssetLevelSequence
// ============================================================================
bool ExtractUAssetLevelSequence(const std::string& file_path, FVioDecodedLevelSequence& out) {
    out = FVioDecodedLevelSequence{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = FindPrimaryExportByClass(pkg, {"LevelSequence", "MovieSceneSequence"});
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.sequence_name = exp->object_name;

    for (const auto& e : pkg.exports) {
        if (e.class_name.find("Track") != std::string::npos) {
            out.track_classes.push_back(e.class_name);
        }
        if (e.class_name.find("Binding") != std::string::npos || e.class_name == "MovieScene") {
            out.bound_object_names.push_back(e.object_name);
        }
    }

    out.runtime_sequence = NewObject<UVioLevelSequence>(nullptr, FName(out.sequence_name.c_str()));
    if (out.runtime_sequence) {
        out.runtime_sequence->SequenceId = out.asset_id;
        out.runtime_sequence->DurationSeconds = static_cast<double>(out.duration_seconds);
    }
    return true;
}

// ============================================================================
// 7. ExtractUAssetGameplayEffect
// ============================================================================
bool ExtractUAssetGameplayEffect(const std::string& file_path, FVioDecodedGameplayEffect& out) {
    out = FVioDecodedGameplayEffect{};
    out.file_path = file_path;
    ParsedUAsset pkg;
    if (!LoadUAssetFile(file_path, pkg, false)) return false;

    const UAssetExport* exp = nullptr;
    for (const auto& e : pkg.exports) {
        std::string lc = LowerStr(e.class_name);
        if (lc.find("gameplayeffect") != std::string::npos || lc.find("ge_") != std::string::npos) {
            exp = &e;
            break;
        }
    }
    if (!exp) return false;
    out.asset_id = pkg.asset_id;
    out.effect_name = exp->object_name;

    for (const auto& n : pkg.names) {
        if (n.find("HasDuration") != std::string::npos) out.duration_policy = EVioGameplayEffectDurationPolicy::HasDuration;
        else if (n.find("Infinite") != std::string::npos) out.duration_policy = EVioGameplayEffectDurationPolicy::Infinite;
        else if (n.find('.') != std::string::npos && n.rfind("/Game/", 0) != 0 && n.rfind("/Script/", 0) != 0) {
            out.granted_tags.push_back(n);
        }
    }

    std::vector<uint8_t> raw;
    if (ReadAllBytes(file_path, raw) && exp->serial_offset >= 0 && exp->serial_size > 0 &&
        static_cast<size_t>(exp->serial_offset + exp->serial_size) <= raw.size()) {
        std::unordered_map<std::string, double> nums;
        std::unordered_map<std::string, std::string> strs;
        std::unordered_map<std::string, bool> bools;
        std::vector<std::string> refs;
        ScanTaggedPropertiesInRange(raw, static_cast<size_t>(exp->serial_offset),
                                    static_cast<size_t>(exp->serial_offset + exp->serial_size),
                                    pkg, nums, strs, bools, refs);
        if (nums.count("Period")) out.period_seconds = static_cast<float>(nums["Period"]);
        if (nums.count("DurationMagnitude")) out.duration_seconds = static_cast<float>(nums["DurationMagnitude"]);
        if (nums.count("Magnitude")) {
            out.modifiers.push_back({"Health", "Add", static_cast<float>(nums["Magnitude"])});
        }
    }
    return true;
}

} // namespace ooovio
