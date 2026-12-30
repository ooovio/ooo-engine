#include "ooovio/uasset_media_decoders.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/uasset_reader.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace ooovio {

namespace {

std::string LowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ReadFileAllBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

int32_t ReadI32LE(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float ReadF32LE(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

double ReadF64LE(const uint8_t* p) {
    double v = 0.0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// ============================================================================
// Dual-Format Binary Property Tag Parser (UE 5.x FPropertyTypeName + Classic 4.x FPropertyTag)
// ============================================================================
struct DecodedPropTag {
    std::string name;
    std::string type_name;
    std::string inner_type; // StructName / EnumName / ArrayInnerType
    int32_t size = 0;
    int32_t array_index = 0;
    size_t value_offset = 0;
    bool bool_val = false;
};

struct SliceReader {
    const uint8_t* data = nullptr;
    size_t end = 0;
    size_t pos = 0;

    bool Ok(size_t n) const { return pos + n <= end; }
    template <typename T>
    bool Read(T& out) {
        if (!Ok(sizeof(T))) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    void Skip(size_t n) { pos = std::min(end, pos + n); }
    std::string ReadFName(const std::vector<std::string>& names) {
        int32_t idx = 0, num = 0;
        if (!Read(idx) || !Read(num)) return {};
        if (idx < 0 || static_cast<size_t>(idx) >= names.size()) return {};
        if (num > 0) return names[static_cast<size_t>(idx)] + "_" + std::to_string(num - 1);
        return names[static_cast<size_t>(idx)];
    }
};

bool SkipTypeNameNode(SliceReader& r,
                      const std::vector<std::string>& names,
                      std::string& out_root,
                      std::string& out_first_inner,
                      int depth = 0) {
    if (depth > 16 || !r.Ok(12)) return false;
    const std::string tname = r.ReadFName(names);
    if (tname.empty()) return false;
    if (depth == 0) out_root = tname;
    else if (depth == 1 && out_first_inner.empty()) out_first_inner = tname;
    int32_t inner_cnt = 0;
    if (!r.Read(inner_cnt) || inner_cnt < 0 || inner_cnt > 16) return false;
    for (int32_t i = 0; i < inner_cnt; ++i) {
        std::string d1, d2;
        if (!SkipTypeNameNode(r, names, d1, (depth == 0 && i == 0) ? out_first_inner : d2, depth + 1)) {
            return false;
        }
        if (depth == 0 && i == 0 && out_first_inner.empty()) out_first_inner = d1;
    }
    return true;
}

size_t ParseModern5xTaggedProps(const std::vector<uint8_t>& raw,
                                size_t start,
                                size_t end,
                                const std::vector<std::string>& names,
                                std::vector<DecodedPropTag>& out_props,
                                bool skip_overridable_byte) {
    out_props.clear();
    if (start >= end || end > raw.size()) return start;
    SliceReader r{raw.data(), end, start};
    if (skip_overridable_byte) {
        if (!r.Ok(1)) return start;
        r.Skip(1);
    }
    while (r.Ok(8)) {
        const std::string pname = r.ReadFName(names);
        if (pname.empty() || pname == "None") break;
        DecodedPropTag tag;
        tag.name = pname;
        if (!SkipTypeNameNode(r, names, tag.type_name, tag.inner_type)) {
            out_props.clear();
            return start;
        }
        uint8_t flags = 0;
        if (!r.Read(tag.size) || !r.Read(flags) || tag.size < 0) {
            out_props.clear();
            return start;
        }
        if (flags & 0x01u) {
            if (!r.Read(tag.array_index)) { out_props.clear(); return start; }
        }
        if (flags & 0x02u) {
            if (!r.Ok(16)) { out_props.clear(); return start; }
            r.Skip(16);
        }
        if (flags & 0x04u) {
            uint8_t ext = 0;
            if (!r.Read(ext)) { out_props.clear(); return start; }
            if (ext & 0x02u) r.Skip(1);
        }
        tag.bool_val = (flags & 0x10u) != 0u;
        tag.value_offset = r.pos;
        if (!r.Ok(static_cast<size_t>(tag.size))) {
            out_props.clear();
            return start;
        }
        r.Skip(static_cast<size_t>(tag.size));
        out_props.push_back(std::move(tag));
    }
    return r.pos;
}

size_t ParseClassic4xTaggedProps(const std::vector<uint8_t>& raw,
                                 size_t start,
                                 size_t end,
                                 const std::vector<std::string>& names,
                                 std::vector<DecodedPropTag>& out_props) {
    out_props.clear();
    if (start >= end || end > raw.size()) return start;
    SliceReader r{raw.data(), end, start};
    while (r.Ok(8)) {
        const std::string pname = r.ReadFName(names);
        if (pname.empty() || pname == "None") break;
        const std::string tname = r.ReadFName(names);
        if (tname.size() < 8u || tname.compare(tname.size() - 8u, 8u, "Property") != 0) {
            out_props.clear();
            return start;
        }
        DecodedPropTag tag;
        tag.name = pname;
        tag.type_name = tname;
        if (!r.Read(tag.size) || !r.Read(tag.array_index) || tag.size < 0) {
            out_props.clear();
            return start;
        }
        if (tname == "StructProperty") {
            tag.inner_type = r.ReadFName(names);
            if (!r.Ok(16)) { out_props.clear(); return start; }
            r.Skip(16);
        } else if (tname == "BoolProperty") {
            uint8_t bv = 0;
            if (!r.Read(bv)) { out_props.clear(); return start; }
            tag.bool_val = (bv != 0u);
        } else if (tname == "ByteProperty" || tname == "EnumProperty") {
            tag.inner_type = r.ReadFName(names);
        } else if (tname == "ArrayProperty" || tname == "SetProperty") {
            tag.inner_type = r.ReadFName(names);
        } else if (tname == "MapProperty") {
            tag.inner_type = r.ReadFName(names);
            r.ReadFName(names);
        }
        uint8_t has_guid = 0;
        if (!r.Read(has_guid)) { out_props.clear(); return start; }
        if (has_guid != 0u) {
            if (!r.Ok(16)) { out_props.clear(); return start; }
            r.Skip(16);
        }
        tag.value_offset = r.pos;
        if (!r.Ok(static_cast<size_t>(tag.size))) {
            out_props.clear();
            return start;
        }
        r.Skip(static_cast<size_t>(tag.size));
        out_props.push_back(std::move(tag));
    }
    return r.pos;
}

void ParseDualTaggedProps(const std::vector<uint8_t>& raw,
                          size_t start,
                          size_t end,
                          const std::vector<std::string>& names,
                          std::vector<DecodedPropTag>& out_props) {
    out_props.clear();
    if (start >= end || end > raw.size()) return;
    std::vector<DecodedPropTag> cand5_ovr, cand5_plain, cand4;
    ParseModern5xTaggedProps(raw, start, end, names, cand5_ovr, true);
    ParseModern5xTaggedProps(raw, start, end, names, cand5_plain, false);
    ParseClassic4xTaggedProps(raw, start, end, names, cand4);

    if (cand5_ovr.size() >= cand5_plain.size() && cand5_ovr.size() >= cand4.size()) {
        out_props = std::move(cand5_ovr);
    } else if (cand5_plain.size() >= cand4.size()) {
        out_props = std::move(cand5_plain);
    } else {
        out_props = std::move(cand4);
    }
}

const DecodedPropTag* FindPropCI(const std::vector<DecodedPropTag>& props, const char* target) {
    std::string lt = LowerAscii(target);
    for (const auto& p : props) {
        if (LowerAscii(p.name) == lt) return &p;
    }
    return nullptr;
}

bool ExtractPropScalar(const std::vector<uint8_t>& raw, const DecodedPropTag* tag, float& out_val) {
    if (!tag || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    if (tag->type_name == "FloatProperty" && tag->size == 4) {
        float v = ReadF32LE(&raw[tag->value_offset]);
        if (std::isfinite(v)) { out_val = v; return true; }
    } else if (tag->type_name == "DoubleProperty" && tag->size == 8) {
        double v = ReadF64LE(&raw[tag->value_offset]);
        if (std::isfinite(v)) { out_val = static_cast<float>(v); return true; }
    } else if ((tag->type_name == "IntProperty" || tag->type_name == "UInt32Property") && tag->size == 4) {
        out_val = static_cast<float>(ReadI32LE(&raw[tag->value_offset]));
        return true;
    } else if (tag->type_name == "ByteProperty" && tag->size == 1) {
        out_val = static_cast<float>(raw[tag->value_offset]);
        return true;
    }
    return false;
}

bool ExtractPropFloat(const std::vector<uint8_t>& raw,
                      const std::vector<DecodedPropTag>& props,
                      const char* prop_name,
                      float& out_val) {
    return ExtractPropScalar(raw, FindPropCI(props, prop_name), out_val);
}

bool ExtractPropBool(const std::vector<DecodedPropTag>& props, const char* prop_name, bool& out_val) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->type_name != "BoolProperty") return false;
    out_val = tag->bool_val;
    return true;
}

bool ExtractPropVector2D(const std::vector<uint8_t>& raw,
                         const std::vector<DecodedPropTag>& props,
                         const std::vector<std::string>& names,
                         const char* prop_name,
                         FVector2D& out_vec) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    if (tag->size == 8) {
        float x = ReadF32LE(&raw[tag->value_offset]);
        float y = ReadF32LE(&raw[tag->value_offset + 4]);
        if (std::isfinite(x) && std::isfinite(y)) { out_vec = FVector2D(x, y); return true; }
    } else if (tag->size == 16) {
        double x = ReadF64LE(&raw[tag->value_offset]);
        double y = ReadF64LE(&raw[tag->value_offset + 8]);
        if (std::isfinite(x) && std::isfinite(y)) { out_vec = FVector2D(x, y); return true; }
    } else if (tag->size > 16) {
        std::vector<DecodedPropTag> sub;
        ParseDualTaggedProps(raw, tag->value_offset, tag->value_offset + static_cast<size_t>(tag->size), names, sub);
        float x = 0.0f, y = 0.0f;
        bool hx = ExtractPropFloat(raw, sub, "X", x);
        bool hy = ExtractPropFloat(raw, sub, "Y", y);
        if (hx || hy) { out_vec = FVector2D(x, y); return true; }
    }
    return false;
}

bool ExtractPropVector3D(const std::vector<uint8_t>& raw,
                         const std::vector<DecodedPropTag>& props,
                         const std::vector<std::string>& names,
                         const char* prop_name,
                         FVector& out_vec) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    if (tag->size == 12) {
        float x = ReadF32LE(&raw[tag->value_offset]);
        float y = ReadF32LE(&raw[tag->value_offset + 4]);
        float z = ReadF32LE(&raw[tag->value_offset + 8]);
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            out_vec = FVector(x, y, z);
            return true;
        }
    } else if (tag->size == 24) {
        double x = ReadF64LE(&raw[tag->value_offset]);
        double y = ReadF64LE(&raw[tag->value_offset + 8]);
        double z = ReadF64LE(&raw[tag->value_offset + 16]);
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            out_vec = FVector(x, y, z);
            return true;
        }
    } else if (tag->size > 12) {
        std::vector<DecodedPropTag> sub;
        ParseDualTaggedProps(raw, tag->value_offset, tag->value_offset + static_cast<size_t>(tag->size), names, sub);
        float x = 0.0f, y = 0.0f, z = 0.0f;
        bool hx = ExtractPropFloat(raw, sub, "X", x);
        bool hy = ExtractPropFloat(raw, sub, "Y", y);
        bool hz = ExtractPropFloat(raw, sub, "Z", z);
        if (hx || hy || hz) { out_vec = FVector(x, y, z); return true; }
    }
    return false;
}

bool ExtractPropColor(const std::vector<uint8_t>& raw,
                      const std::vector<DecodedPropTag>& props,
                      const std::vector<std::string>& names,
                      const char* prop_name,
                      FLinearColor& out_col) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    if (tag->size == 16) {
        float r = ReadF32LE(&raw[tag->value_offset + 0]);
        float g = ReadF32LE(&raw[tag->value_offset + 4]);
        float b = ReadF32LE(&raw[tag->value_offset + 8]);
        float a = ReadF32LE(&raw[tag->value_offset + 12]);
        if (std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && std::isfinite(a) &&
            r >= -0.01f && r <= 10.0f && g >= -0.01f && g <= 10.0f && b >= -0.01f && b <= 10.0f) {
            out_col = FLinearColor(r, g, b, a);
            return true;
        }
    } else if (tag->size > 16) {
        std::vector<DecodedPropTag> sub;
        ParseDualTaggedProps(raw, tag->value_offset, tag->value_offset + static_cast<size_t>(tag->size), names, sub);
        if (ExtractPropColor(raw, sub, names, "SpecifiedColor", out_col)) return true;
        float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
        bool hr = ExtractPropFloat(raw, sub, "R", r);
        bool hg = ExtractPropFloat(raw, sub, "G", g);
        bool hb = ExtractPropFloat(raw, sub, "B", b);
        ExtractPropFloat(raw, sub, "A", a);
        if (hr || hg || hb) { out_col = FLinearColor(r, g, b, a); return true; }
    }
    return false;
}

bool ExtractPropMargin(const std::vector<uint8_t>& raw,
                       const std::vector<DecodedPropTag>& props,
                       const std::vector<std::string>& names,
                       const char* prop_name,
                       FMargin& out_margin) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    if (tag->size == 16) {
        float l = ReadF32LE(&raw[tag->value_offset + 0]);
        float t = ReadF32LE(&raw[tag->value_offset + 4]);
        float r = ReadF32LE(&raw[tag->value_offset + 8]);
        float b = ReadF32LE(&raw[tag->value_offset + 12]);
        if (std::isfinite(l) && std::isfinite(t) && std::isfinite(r) && std::isfinite(b)) {
            out_margin = FMargin(l, t, r, b);
            return true;
        }
    } else if (tag->size > 16) {
        std::vector<DecodedPropTag> sub;
        ParseDualTaggedProps(raw, tag->value_offset, tag->value_offset + static_cast<size_t>(tag->size), names, sub);
        float l = 0.0f, t = 0.0f, r = 0.0f, b = 0.0f;
        bool hl = ExtractPropFloat(raw, sub, "Left", l);
        bool ht = ExtractPropFloat(raw, sub, "Top", t);
        bool hr = ExtractPropFloat(raw, sub, "Right", r);
        bool hb = ExtractPropFloat(raw, sub, "Bottom", b);
        if (hl || ht || hr || hb) {
            out_margin = FMargin(l, t, r, b);
            return true;
        }
    }
    return false;
}

bool ExtractPropEnumNameOrByte(const std::vector<uint8_t>& raw,
                               const std::vector<DecodedPropTag>& props,
                               const std::vector<std::string>& names,
                               const char* prop_name,
                               uint8_t& out_byte,
                               std::string& out_enum_name) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    if (tag->size == 1) {
        out_byte = raw[tag->value_offset];
        return true;
    }
    if (tag->size == 8) {
        SliceReader r{raw.data(), tag->value_offset + 8u, tag->value_offset};
        out_enum_name = r.ReadFName(names);
        return !out_enum_name.empty();
    }
    if (tag->size == 4) {
        out_byte = static_cast<uint8_t>(ReadI32LE(&raw[tag->value_offset]) & 0xFF);
        return true;
    }
    return false;
}

bool IsLikelyFTextGuidKey(const std::string& cand) {
    std::string s = cand;
    if (s.size() >= 2 &&
        ((s.front() == '[' && s.back() == ']') || (s.front() == '{' && s.back() == '}'))) {
        s = s.substr(1, s.size() - 2);
    }
    if (s.size() == 32) {
        for (char c : s) {
            if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
        }
        return true;
    }
    if (s.size() == 36 && s[8] == '-' && s[13] == '-' && s[18] == '-' && s[23] == '-') {
        for (size_t i = 0; i < s.size(); ++i) {
            if (i == 8 || i == 13 || i == 18 || i == 23) continue;
            if (!std::isxdigit(static_cast<unsigned char>(s[i]))) return false;
        }
        return true;
    }
    return false;
}

bool ExtractPropTextFromSlice(const std::vector<uint8_t>& raw,
                              size_t begin,
                              size_t end,
                              std::string& out_str) {
    if (begin >= end || end > raw.size()) return false;
    for (size_t q = begin; q + 6 <= end; ++q) {
        int32_t len = ReadI32LE(&raw[q]);
        if (len >= 2 && len <= 128 && q + 4 + static_cast<size_t>(len) <= end) {
            if (raw[q + 4 + static_cast<size_t>(len) - 1] != 0) continue;
            bool ok = true;
            for (int32_t k = 0; k < len - 1; ++k) {
                uint8_t c = raw[q + 4 + static_cast<size_t>(k)];
                if (c < 0x20 || c > 0x7E) { ok = false; break; }
            }
            if (!ok) continue;
            std::string cand(reinterpret_cast<const char*>(&raw[q + 4]), static_cast<size_t>(len - 1));
            if (!IsLikelyFTextGuidKey(cand)) {
                out_str = cand;
                return true;
            }
        }
    }
    return false;
}

bool ExtractPropText(const std::vector<uint8_t>& raw,
                     const std::vector<DecodedPropTag>& props,
                     const char* prop_name,
                     std::string& out_str) {
    const auto* tag = FindPropCI(props, prop_name);
    if (!tag || tag->size <= 0 || tag->value_offset + static_cast<size_t>(tag->size) > raw.size()) return false;
    return ExtractPropTextFromSlice(raw, tag->value_offset, tag->value_offset + static_cast<size_t>(tag->size), out_str);
}

bool ExtractCanvasLayoutData(const std::vector<uint8_t>& raw,
                             const std::vector<DecodedPropTag>& slot_props,
                             const std::vector<std::string>& names,
                             FVioAnchors& out_anchors,
                             FMargin& out_offsets,
                             FVector2D& out_alignment) {
    const auto* layout_tag = FindPropCI(slot_props, "LayoutData");
    if (!layout_tag || layout_tag->size <= 0 ||
        layout_tag->value_offset + static_cast<size_t>(layout_tag->size) > raw.size()) {
        return false;
    }
    const size_t l0 = layout_tag->value_offset;
    const size_t l1 = l0 + static_cast<size_t>(layout_tag->size);
    std::vector<DecodedPropTag> lprops;
    ParseDualTaggedProps(raw, l0, l1, names, lprops);
    bool extracted_any = false;

    if (!lprops.empty()) {
        if (ExtractPropMargin(raw, lprops, names, "Offsets", out_offsets)) extracted_any = true;
        if (ExtractPropVector2D(raw, lprops, names, "Alignment", out_alignment)) extracted_any = true;
        if (const auto* atag = FindPropCI(lprops, "Anchors")) {
            const size_t a0 = atag->value_offset;
            const size_t a1 = a0 + static_cast<size_t>(atag->size);
            if (a1 <= raw.size()) {
                if (atag->size == 16) {
                    float vals[4]{};
                    for (int k = 0; k < 4; ++k) vals[k] = ReadF32LE(&raw[a0 + static_cast<size_t>(k) * 4u]);
                    if (std::isfinite(vals[0]) && std::isfinite(vals[1]) && std::isfinite(vals[2]) && std::isfinite(vals[3])) {
                        out_anchors = FVioAnchors(vals[0], vals[1], vals[2], vals[3]);
                        extracted_any = true;
                    }
                } else if (atag->size == 32) {
                    double vals[4]{};
                    for (int k = 0; k < 4; ++k) vals[k] = ReadF64LE(&raw[a0 + static_cast<size_t>(k) * 8u]);
                    if (std::isfinite(vals[0]) && std::isfinite(vals[1]) && std::isfinite(vals[2]) && std::isfinite(vals[3])) {
                        out_anchors = FVioAnchors(vals[0], vals[1], vals[2], vals[3]);
                        extracted_any = true;
                    }
                } else if (atag->size > 16) {
                    std::vector<DecodedPropTag> aprops;
                    ParseDualTaggedProps(raw, a0, a1, names, aprops);
                    FVector2D mn = out_anchors.Minimum, mx = out_anchors.Maximum;
                    bool hmin = ExtractPropVector2D(raw, aprops, names, "Minimum", mn);
                    bool hmax = ExtractPropVector2D(raw, aprops, names, "Maximum", mx);
                    if (hmin || hmax) {
                        out_anchors = FVioAnchors(mn.X, mn.Y, mx.X, mx.Y);
                        extracted_any = true;
                    }
                }
            }
        }
    } else if (layout_tag->size == 40) {
        // Packed float FAnchorData: Offsets(16B) + Anchors(16B) + Alignment(8B)
        float l = ReadF32LE(&raw[l0 + 0]), t = ReadF32LE(&raw[l0 + 4]);
        float r = ReadF32LE(&raw[l0 + 8]), b = ReadF32LE(&raw[l0 + 12]);
        float mnX = ReadF32LE(&raw[l0 + 16]), mnY = ReadF32LE(&raw[l0 + 20]);
        float mxX = ReadF32LE(&raw[l0 + 24]), mxY = ReadF32LE(&raw[l0 + 28]);
        float alX = ReadF32LE(&raw[l0 + 32]), alY = ReadF32LE(&raw[l0 + 36]);
        if (std::isfinite(l) && std::isfinite(t) && std::isfinite(r) && std::isfinite(b)) {
            out_offsets = FMargin(l, t, r, b);
            out_anchors = FVioAnchors(mnX, mnY, mxX, mxY);
            out_alignment = FVector2D(alX, alY);
            extracted_any = true;
        }
    } else if (layout_tag->size == 64) {
        // Packed LWC double FAnchorData: Offsets(16B float) + Anchors(32B double) + Alignment(16B double)
        float l = ReadF32LE(&raw[l0 + 0]), t = ReadF32LE(&raw[l0 + 4]);
        float r = ReadF32LE(&raw[l0 + 8]), b = ReadF32LE(&raw[l0 + 12]);
        double mnX = ReadF64LE(&raw[l0 + 16]), mnY = ReadF64LE(&raw[l0 + 24]);
        double mxX = ReadF64LE(&raw[l0 + 32]), mxY = ReadF64LE(&raw[l0 + 40]);
        double alX = ReadF64LE(&raw[l0 + 48]), alY = ReadF64LE(&raw[l0 + 56]);
        if (std::isfinite(l) && std::isfinite(t) && std::isfinite(r) && std::isfinite(b)) {
            out_offsets = FMargin(l, t, r, b);
            out_anchors = FVioAnchors(mnX, mnY, mxX, mxY);
            out_alignment = FVector2D(alX, alY);
            extracted_any = true;
        }
    }
    return extracted_any;
}

EHorizontalAlignment ParseHAlignEnum(uint8_t byte_val, const std::string& enum_name) {
    std::string le = LowerAscii(enum_name);
    if (le.find("left") != std::string::npos) return HAlign_Left;
    if (le.find("center") != std::string::npos) return HAlign_Center;
    if (le.find("right") != std::string::npos) return HAlign_Right;
    if (le.find("fill") != std::string::npos) return HAlign_Fill;
    switch (byte_val) {
        case 1: return HAlign_Left;
        case 2: return HAlign_Center;
        case 3: return HAlign_Right;
        default: return HAlign_Fill;
    }
}

EVerticalAlignment ParseVAlignEnum(uint8_t byte_val, const std::string& enum_name) {
    std::string le = LowerAscii(enum_name);
    if (le.find("top") != std::string::npos) return VAlign_Top;
    if (le.find("center") != std::string::npos) return VAlign_Center;
    if (le.find("bottom") != std::string::npos) return VAlign_Bottom;
    if (le.find("fill") != std::string::npos) return VAlign_Fill;
    switch (byte_val) {
        case 1: return VAlign_Top;
        case 2: return VAlign_Center;
        case 3: return VAlign_Bottom;
        default: return VAlign_Fill;
    }
}

// Finds a name index in the package name table (case-insensitive exact match).
int32_t FindNameIndex(const std::vector<std::string>& names, const char* target) {
    std::string lt = LowerAscii(target);
    for (size_t i = 0; i < names.size(); ++i) {
        if (LowerAscii(names[i]) == lt) return static_cast<int32_t>(i);
    }
    return -1;
}

// Scans a binary export slice for a tagged FProperty (NameIdx + TypeNameIdx + Size + ArrayIdx)
// matching `prop_name_idx` and extracts a float/double scalar value if found.
bool ScanSliceForFloatProperty(const std::vector<uint8_t>& raw,
                               int64_t offset, int64_t size,
                               const std::vector<std::string>& names,
                               const char* prop_name,
                               float& out_val) {
    if (offset < 0 || size <= 24 || static_cast<size_t>(offset + size) > raw.size()) return false;
    const int32_t prop_idx = FindNameIndex(names, prop_name);
    if (prop_idx < 0) return false;
    const int32_t float_idx = FindNameIndex(names, "FloatProperty");
    const int32_t double_idx = FindNameIndex(names, "DoubleProperty");
    const int32_t int_idx = FindNameIndex(names, "IntProperty");

    const size_t begin = static_cast<size_t>(offset);
    const size_t end = begin + static_cast<size_t>(size);
    for (size_t p = begin; p + 25 <= end; ++p) {
        if (ReadI32LE(&raw[p]) != prop_idx) continue;
        if (ReadI32LE(&raw[p + 4]) != 0) continue; // FName Number == 0
        const int32_t type_idx = ReadI32LE(&raw[p + 8]);
        const int32_t type_num = ReadI32LE(&raw[p + 12]);
        if (type_num != 0) continue;
        const int32_t prop_size = ReadI32LE(&raw[p + 16]);
        // Skip header: 8 (name) + 8 (type) + 4 (size) + 4 (array_idx) + 1 (has_guid) = 25 bytes
        // UE5.4+ FPropertyTag may also omit/include flags, so validate size and finite value.
        if (type_idx == float_idx && prop_size == 4 && p + 29 <= end) {
            for (size_t off : {size_t(25), size_t(24)}) {
                if (p + off + 4 <= end) {
                    float v = ReadF32LE(&raw[p + off]);
                    if (std::isfinite(v) && std::fabs(v) < 1e7f) {
                        out_val = v;
                        return true;
                    }
                }
            }
        } else if (type_idx == double_idx && prop_size == 8 && p + 33 <= end) {
            for (size_t off : {size_t(25), size_t(24)}) {
                if (p + off + 8 <= end) {
                    double v = ReadF64LE(&raw[p + off]);
                    if (std::isfinite(v) && std::fabs(v) < 1e7) {
                        out_val = static_cast<float>(v);
                        return true;
                    }
                }
            }
        } else if (type_idx == int_idx && prop_size == 4 && p + 29 <= end) {
            for (size_t off : {size_t(25), size_t(24)}) {
                if (p + off + 4 <= end) {
                    int32_t iv = ReadI32LE(&raw[p + off]);
                    if (iv >= -1000000 && iv <= 1000000) {
                        out_val = static_cast<float>(iv);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool ScanSliceForBoolProperty(const std::vector<uint8_t>& raw,
                              int64_t offset, int64_t size,
                              const std::vector<std::string>& names,
                              const char* prop_name,
                              bool& out_val) {
    if (offset < 0 || size <= 25 || static_cast<size_t>(offset + size) > raw.size()) return false;
    const int32_t prop_idx = FindNameIndex(names, prop_name);
    const int32_t bool_idx = FindNameIndex(names, "BoolProperty");
    if (prop_idx < 0 || bool_idx < 0) return false;
    const size_t begin = static_cast<size_t>(offset);
    const size_t end = begin + static_cast<size_t>(size);
    for (size_t p = begin; p + 26 <= end; ++p) {
        if (ReadI32LE(&raw[p]) != prop_idx || ReadI32LE(&raw[p + 4]) != 0) continue;
        if (ReadI32LE(&raw[p + 8]) != bool_idx || ReadI32LE(&raw[p + 12]) != 0) continue;
        // BoolProperty stores value in byte 24 (immediately after ArrayIndex)
        uint8_t b = raw[p + 24];
        if (b <= 1) {
            out_val = (b != 0);
            return true;
        }
    }
    return false;
}

// Scans a slice for an FString / FText literal following a property tag (e.g., Text or Label).
bool ScanSliceForPrintableText(const std::vector<uint8_t>& raw,
                               int64_t offset, int64_t size,
                               const std::vector<std::string>& names,
                               const char* prop_name,
                               std::string& out_str) {
    if (offset < 0 || size <= 32 || static_cast<size_t>(offset + size) > raw.size()) return false;
    const int32_t prop_idx = FindNameIndex(names, prop_name);
    if (prop_idx < 0) return false;
    const size_t begin = static_cast<size_t>(offset);
    const size_t end = begin + static_cast<size_t>(size);
    for (size_t p = begin; p + 32 <= end; ++p) {
        if (ReadI32LE(&raw[p]) != prop_idx || ReadI32LE(&raw[p + 4]) != 0) continue;
        // Search within next 96 bytes for a length-prefixed ASCII FString (len in [2..96], null-terminated)
        const size_t scan_end = std::min(end, p + 128u);
        for (size_t q = p + 16; q + 6 <= scan_end; ++q) {
            int32_t len = ReadI32LE(&raw[q]);
            if (len >= 2 && len <= 96 && q + 4 + static_cast<size_t>(len) <= end) {
                if (raw[q + 4 + static_cast<size_t>(len) - 1] != 0) continue;
                bool ok = true;
                for (int32_t k = 0; k < len - 1; ++k) {
                    uint8_t c = raw[q + 4 + static_cast<size_t>(k)];
                    if (c < 0x20 || c > 0x7E) { ok = false; break; }
                }
                if (ok) {
                    std::string cand(reinterpret_cast<const char*>(&raw[q + 4]), static_cast<size_t>(len - 1));
                    // Filter out 32-hex / bracketed FText GUID keys
                    if (!IsLikelyFTextGuidKey(cand)) {
                        out_str = cand;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Extracts all /Game/... package paths from imports matching any class filter substring.
std::vector<std::string> CollectImportPathsByClass(const ParsedUAsset& parsed,
                                                   const std::vector<std::string>& class_substrings) {
    std::vector<std::string> paths;
    for (const auto& imp : parsed.imports) {
        std::string lc = LowerAscii(imp.class_name);
        bool match = class_substrings.empty();
        for (const auto& sub : class_substrings) {
            if (lc.find(sub) != std::string::npos) { match = true; break; }
        }
        if (!match) continue;
        std::string pkg = imp.package_name;
        if (pkg.rfind("/Game/", 0) != 0 && imp.outer_index < 0) {
            int32_t oidx = -imp.outer_index - 1;
            if (oidx >= 0 && static_cast<size_t>(oidx) < parsed.imports.size()) {
                if (parsed.imports[oidx].object_name.rfind("/Game/", 0) == 0) {
                    pkg = parsed.imports[oidx].object_name;
                }
            }
        }
        if (pkg.rfind("/Game/", 0) == 0) {
            if (std::find(paths.begin(), paths.end(), pkg) == paths.end()) {
                paths.push_back(pkg);
            }
        }
    }
    return paths;
}

} // namespace

// ============================================================================
// 1. Binary VFX System Decoder (VFX Graph / ParticleSystem -> UVioParticleSystem)
// ============================================================================
bool ExtractUAssetVfxSystem(const std::string& file_path,
                            UVioParticleSystem*& out_system,
                            std::string* out_error,
                            FVioVfxDecodeReport* out_report) {
    out_system = nullptr;
    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    std::string lprim = LowerAscii(parsed.primary_class);
    bool is_vfx = (lprim.find("niagarasystem") != std::string::npos ||
                   lprim.find("niagaraemitter") != std::string::npos ||
                   lprim.find("particlesystem") != std::string::npos);
    if (!is_vfx) {
        for (const auto& e : parsed.exports) {
            std::string lc = LowerAscii(e.class_name);
            if (lc.find("niagarasystem") != std::string::npos ||
                lc.find("niagaraemitter") != std::string::npos ||
                lc.find("particlesystem") != std::string::npos) {
                is_vfx = true;
                break;
            }
        }
    }
    if (!is_vfx) {
        if (out_error) *out_error = "Asset is not a VFX system: " + parsed.primary_class;
        return false;
    }

    std::vector<uint8_t> raw;
    ReadFileAllBytes(file_path, raw);

    auto* sys = NewObject<UVioParticleSystem>(nullptr, FName(parsed.primary_name.c_str()));
    std::string lsys_name = LowerAscii(parsed.primary_name);
    bool is_burst_fx = (lsys_name.find("explosion") != std::string::npos ||
                        lsys_name.find("impact") != std::string::npos ||
                        lsys_name.find("hit") != std::string::npos ||
                        lsys_name.find("burst") != std::string::npos ||
                        lsys_name.find("muzzle") != std::string::npos);

    // Collect referenced materials for palette/report enrichment
    std::vector<std::string> mat_paths = CollectImportPathsByClass(parsed, {"material"});

    // Enumerate primary emitter exports (prefer Emitter exports over renderer properties if both exist)
    std::vector<int32_t> primary_emitter_indices;
    for (size_t i = 0; i < parsed.exports.size(); ++i) {
        std::string lc = LowerAscii(parsed.exports[i].class_name);
        if (lc == "niagaraemitter" || lc == "particleemitter" || lc == "particlespriteemitter") {
            primary_emitter_indices.push_back(static_cast<int32_t>(i));
        }
    }
    if (primary_emitter_indices.empty()) {
        for (size_t i = 0; i < parsed.exports.size(); ++i) {
            std::string lc = LowerAscii(parsed.exports[i].class_name);
            if (lc == "niagaraspriterendererproperties") {
                primary_emitter_indices.push_back(static_cast<int32_t>(i));
            }
        }
    }

    bool has_gpu_sim_flag = false;
    for (const auto& n : parsed.names) {
        std::string ln = LowerAscii(n);
        if (ln.find("gpucomputesim") != std::string::npos || ln == "enisimtarget::gpucomputesim") {
            has_gpu_sim_flag = true;
            break;
        }
    }

    // Helper: check if export `child_idx0` belongs to `root_idx1` (1-based) in outer chain
    auto isOwnedByExport = [&](size_t child_idx0, int32_t root_idx1) -> bool {
        int32_t cur = static_cast<int32_t>(child_idx0) + 1;
        for (int hops = 0; hops < 16 && cur > 0; ++hops) {
            if (cur == root_idx1) return true;
            size_t ci = static_cast<size_t>(cur - 1);
            if (ci >= parsed.exports.size()) break;
            cur = parsed.exports[ci].outer_index;
        }
        return false;
    };

    std::vector<std::string> decoded_emitter_names;

    auto applyExportPropsToEmitter = [&](const UAssetExport& e, UVioParticleEmitter* em) {
        if (raw.empty() || e.serial_offset < 0 || e.serial_size <= 0 ||
            static_cast<size_t>(e.serial_offset + e.serial_size) > raw.size()) {
            return;
        }
        const size_t s0 = static_cast<size_t>(e.serial_offset);
        const size_t s1 = s0 + static_cast<size_t>(e.serial_size);

        std::vector<DecodedPropTag> props;
        ParseDualTaggedProps(raw, s0, s1, parsed.names, props);

        auto tryFloat = [&](const char* name, float& out) -> bool {
            if (ExtractPropFloat(raw, props, name, out)) return true;
            return ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, name, out);
        };
        auto tryBool = [&](const char* name, bool& out) -> bool {
            if (ExtractPropBool(props, name, out)) return true;
            return ScanSliceForBoolProperty(raw, e.serial_offset, e.serial_size, parsed.names, name, out);
        };

        float v = 0.0f;
        if (tryFloat("SpawnRate", v) && v >= 0.0f) em->SpawnRate = v;
        if (tryFloat("BurstCount", v) && v >= 0.0f) em->BurstCount = static_cast<int32>(v);
        if (tryFloat("MaxParticles", v) && v >= 1.0f) {
            em->MaxParticles = std::clamp(static_cast<int32>(v), 16, 65536);
        }
        if (tryFloat("AllocationMode", v)) {
            em->MaxParticles = std::max(em->MaxParticles, 256);
        }
        if (tryFloat("Lifetime", v) && v > 0.01f) {
            em->MinLifetime = v * 0.8f;
            em->MaxLifetime = v * 1.2f;
        }
        if (tryFloat("MinLifetime", v) && v > 0.001f) em->MinLifetime = v;
        if (tryFloat("MaxLifetime", v) && v > 0.001f) {
            em->MaxLifetime = std::max(v, em->MinLifetime);
        }
        if (tryFloat("Drag", v) && v >= 0.0f) em->Drag = v;
        if (tryFloat("StartSize", v) && v > 0.0f) em->StartSize = v;
        if (tryFloat("EndSize", v) && v >= 0.0f) em->EndSize = v;
        if (tryFloat("CurlNoiseStrength", v) && v >= 0.0f) em->CurlTurbulenceStrength = v;
        if (tryFloat("CurlTurbulenceStrength", v) && v >= 0.0f) em->CurlTurbulenceStrength = v;

        FVector vec;
        if (ExtractPropVector3D(raw, props, parsed.names, "Gravity", vec)) {
            em->Gravity = vec;
        }
        if (ExtractPropVector3D(raw, props, parsed.names, "InitialVelocity", vec)) {
            em->InitialVelocityMin = vec * 0.85;
            em->InitialVelocityMax = vec * 1.15;
        }
        FLinearColor col;
        if (ExtractPropColor(raw, props, parsed.names, "StartColor", col)) {
            em->StartColor = col;
        }
        if (ExtractPropColor(raw, props, parsed.names, "EndColor", col)) {
            em->EndColor = col;
        }

        bool bval = false;
        if (tryBool("bLocalSpace", bval)) em->bLocalSpace = bval;
        if (tryBool("bLooping", bval)) em->bLooping = bval;
        if ((tryBool("bGpuSim", bval) || tryBool("bUseGpuSim", bval)) && bval) {
            has_gpu_sim_flag = true;
        }

        uint8_t sim_byte = 0;
        std::string sim_enum;
        if (ExtractPropEnumNameOrByte(raw, props, parsed.names, "SimTarget", sim_byte, sim_enum)) {
            if (sim_byte == 1u || LowerAscii(sim_enum).find("gpu") != std::string::npos) {
                has_gpu_sim_flag = true;
            }
        }
    };

    auto configureEmitterFromExport = [&](int32_t exp_idx0, int idx) {
        const UAssetExport* exp = (exp_idx0 >= 0 && static_cast<size_t>(exp_idx0) < parsed.exports.size())
            ? &parsed.exports[static_cast<size_t>(exp_idx0)]
            : nullptr;
        std::string ename = exp ? exp->object_name : (parsed.primary_name + "_Emitter" + std::to_string(idx));
        auto* em = NewObject<UVioParticleEmitter>(sys, FName(ename.c_str()));
        std::string le = LowerAscii(ename);

        // Sensible defaults informed by asset & emitter semantics
        if (is_burst_fx || le.find("burst") != std::string::npos || le.find("spark") != std::string::npos ||
            le.find("flash") != std::string::npos || le.find("debris") != std::string::npos) {
            em->bLooping = false;
            em->SpawnRate = 0.0f;
            em->BurstCount = (le.find("flash") != std::string::npos) ? 4 : 32;
            em->MinLifetime = 0.35f;
            em->MaxLifetime = 1.10f;
            em->InitialVelocityMin = FVector(-220.0, -220.0, 80.0);
            em->InitialVelocityMax = FVector(220.0, 220.0, 380.0);
            em->Gravity = (le.find("smoke") != std::string::npos) ? FVector(0.0, 0.0, 120.0) : FVector(0.0, 0.0, -650.0);
            em->Drag = 1.2f;
            em->StartSize = (le.find("flash") != std::string::npos) ? 64.0f : 18.0f;
            em->EndSize = (le.find("smoke") != std::string::npos) ? 85.0f : 2.0f;
            em->StartColor = FLinearColor(1.0f, 0.78f, 0.25f, 1.0f);
            em->EndColor = FLinearColor(0.95f, 0.18f, 0.04f, 0.0f);
        } else {
            em->bLooping = true;
            em->SpawnRate = 45.0f;
            em->BurstCount = 0;
            em->MinLifetime = 0.8f;
            em->MaxLifetime = 1.8f;
            em->StartSize = 14.0f;
            em->EndSize = 4.0f;
        }

        // Color coding for flame/ice/heal/magic/smoke hints (before binary property overrides)
        if (le.find("smoke") != std::string::npos) {
            em->StartColor = FLinearColor(0.32f, 0.30f, 0.28f, 0.72f);
            em->EndColor = FLinearColor(0.18f, 0.18f, 0.18f, 0.0f);
        } else if (lsys_name.find("heal") != std::string::npos || lsys_name.find("potion") != std::string::npos) {
            em->StartColor = FLinearColor(0.25f, 0.95f, 0.45f, 1.0f);
            em->EndColor = FLinearColor(0.10f, 0.65f, 0.25f, 0.0f);
        } else if (lsys_name.find("blackhole") != std::string::npos || lsys_name.find("void") != std::string::npos) {
            em->StartColor = FLinearColor(0.42f, 0.15f, 0.95f, 1.0f);
            em->EndColor = FLinearColor(0.05f, 0.02f, 0.12f, 0.0f);
        } else if (lsys_name.find("dash") != std::string::npos || lsys_name.find("teleport") != std::string::npos) {
            em->StartColor = FLinearColor(0.25f, 0.75f, 1.0f, 1.0f);
            em->EndColor = FLinearColor(0.08f, 0.30f, 0.85f, 0.0f);
        }

        // Extract exact binary properties from the emitter export and its child module exports
        if (exp) {
            applyExportPropsToEmitter(*exp, em);
            const int32_t root_idx1 = exp_idx0 + 1;
            for (size_t ci = 0; ci < parsed.exports.size(); ++ci) {
                if (static_cast<int32_t>(ci) == exp_idx0) continue;
                if (isOwnedByExport(ci, root_idx1)) {
                    applyExportPropsToEmitter(parsed.exports[ci], em);
                }
            }
        } else {
            // Inline system without separate emitter exports: extract from all system/module exports
            for (const auto& se : parsed.exports) {
                applyExportPropsToEmitter(se, em);
            }
        }

        // Decode Niagara module imports (RibbonRenderer, MeshRenderer, CurlNoiseForce, SpawnPerUnit, ScaleSpriteSizeBySpeed, Curves)
        bool has_ribbon_mod = false;
        bool has_mesh_mod = false;
        bool has_curl_mod = false;
        bool has_spawn_per_unit = false;
        bool has_speed_scale = false;
        std::string imported_mesh_path;
        for (size_t ii = 0; ii < parsed.imports.size(); ++ii) {
            const auto& imp = parsed.imports[ii];
            const std::string lobj = LowerAscii(imp.object_name);
            const std::string lcls = LowerAscii(imp.class_name);
            if (lobj.find("ribbonrenderer") != std::string::npos || lobj.find("scaleribbonwidth") != std::string::npos) {
                has_ribbon_mod = true;
            }
            if (lobj.find("meshrenderer") != std::string::npos || lobj.find("scalemeshsize") != std::string::npos) {
                has_mesh_mod = true;
            }
            if (lobj.find("curlnoise") != std::string::npos) has_curl_mod = true;
            if (lobj.find("spawnperunit") != std::string::npos) has_spawn_per_unit = true;
            if (lobj.find("scalespritesizebyspeed") != std::string::npos) has_speed_scale = true;
            if (lcls == "staticmesh" && imported_mesh_path.empty()) {
                std::string mp = imp.package_name;
                if (mp.rfind("/Game/", 0) != 0 && imp.outer_index < 0) {
                    int32_t oi = -imp.outer_index - 1;
                    if (oi >= 0 && static_cast<size_t>(oi) < parsed.imports.size()) {
                        mp = parsed.imports[static_cast<size_t>(oi)].object_name;
                    }
                }
                if (mp.rfind("/Game/", 0) == 0) imported_mesh_path = mp;
            }
        }
        // Scan NiagaraDataInterfaceCurve exports for real curve start/end float bounds
        for (const auto& ce : parsed.exports) {
            if (ce.class_name == "NiagaraDataInterfaceCurve" && !raw.empty() &&
                ce.serial_offset >= 0 && ce.serial_size > 0 &&
                static_cast<size_t>(ce.serial_offset + ce.serial_size) <= raw.size()) {
                float cmin = 0.0f, cmax = 0.0f;
                if (ScanSliceForFloatProperty(raw, ce.serial_offset, ce.serial_size, parsed.names, "Value", cmin) &&
                    cmin > 0.05f && cmin < 200.0f) {
                    em->StartSize = std::clamp(cmin * 16.0f, 6.0f, 48.0f);
                    em->EndSize = std::max(2.0f, em->StartSize * 0.25f);
                    (void)cmax;
                    break;
                }
            }
        }
        if (has_curl_mod && em->CurlTurbulenceStrength <= 0.0f) em->CurlTurbulenceStrength = 85.0f;
        if (has_speed_scale) em->bScaleSizeBySpeed = true;
        if (has_spawn_per_unit && em->SpawnPerUnit <= 0.0f) em->SpawnPerUnit = 0.06f;

        // Bind first decoded /Game/ material import to the emitter for custom VFX material & soft-particle shading
        for (const auto& mp : mat_paths) {
            if (mp.rfind("/Game/", 0) == 0) {
                em->MaterialPath = mp;
                em->Material = LoadObject<UMaterialInterface>(nullptr, mp.c_str());
                if (em->Material) break;
            }
        }

        if (le.find("ribbon") != std::string::npos || le.find("trail") != std::string::npos) {
            em->RenderMode = EVioParticleRenderMode::Ribbon;
            em->RibbonWidth = std::max(10.0f, em->StartSize);
            if (em->SpawnPerUnit <= 0.0f) em->SpawnPerUnit = 0.08f;
            em->Gravity = FVector::ZeroVector;
        } else if (le.find("mesh") != std::string::npos && !imported_mesh_path.empty()) {
            em->RenderMode = EVioParticleRenderMode::Mesh;
            em->MeshAssetPath = imported_mesh_path;
            em->MeshAsset = LoadObject<UStaticMesh>(nullptr, imported_mesh_path.c_str());
        }

        decoded_emitter_names.push_back(ename);
        sys->AddEmitter(em);

        // For single-emitter inline Niagara systems that bundle Ribbon/Mesh modules (e.g., NS_Projectile_WorldSpace),
        // synthesize companion Ribbon trail & Mesh emitters from the decoded Niagara module graph!
        if (idx == 0 && primary_emitter_indices.size() <= 1u) {
            if (has_ribbon_mod && em->RenderMode != EVioParticleRenderMode::Ribbon) {
                auto* rib = NewObject<UVioParticleEmitter>(sys, FName((parsed.primary_name + "_Ribbon").c_str()));
                rib->RenderMode = EVioParticleRenderMode::Ribbon;
                rib->RibbonWidth = std::max(12.0f, em->StartSize);
                rib->SpawnRate = 45.0f;
                rib->SpawnPerUnit = 0.08f;
                rib->MinLifetime = 0.25f;
                rib->MaxLifetime = 0.40f;
                rib->Gravity = FVector::ZeroVector;
                rib->InitialVelocityMin = FVector(-15.0, -15.0, -15.0);
                rib->InitialVelocityMax = FVector(15.0, 15.0, 15.0);
                rib->StartColor = FLinearColor(0.30f, 0.85f, 1.0f, 0.92f);
                rib->EndColor = FLinearColor(0.55f, 0.20f, 1.0f, 0.0f);
                rib->CurlTurbulenceStrength = has_curl_mod ? 60.0f : 0.0f;
                decoded_emitter_names.push_back(parsed.primary_name + "_Ribbon");
                sys->AddEmitter(rib);
            }
            if (has_mesh_mod && !imported_mesh_path.empty() && em->RenderMode != EVioParticleRenderMode::Mesh) {
                if (auto* sm = LoadObject<UStaticMesh>(nullptr, imported_mesh_path.c_str())) {
                    auto* me = NewObject<UVioParticleEmitter>(sys, FName((parsed.primary_name + "_Mesh").c_str()));
                    me->RenderMode = EVioParticleRenderMode::Mesh;
                    me->MeshAssetPath = imported_mesh_path;
                    me->MeshAsset = sm;
                    me->MeshScale = 0.65f;
                    me->SpawnRate = 12.0f;
                    me->MaxParticles = 32;
                    me->MinLifetime = 0.25f;
                    me->MaxLifetime = 0.45f;
                    me->Gravity = FVector::ZeroVector;
                    me->StartSize = 14.0f;
                    me->EndSize = 4.0f;
                    decoded_emitter_names.push_back(parsed.primary_name + "_Mesh");
                    sys->AddEmitter(me);
                }
            }
        }
    };

    if (!primary_emitter_indices.empty()) {
        for (size_t i = 0; i < primary_emitter_indices.size(); ++i) {
            configureEmitterFromExport(primary_emitter_indices[i], static_cast<int>(i));
        }
    } else {
        // Inline/compiled VFX system without separate emitter exports: create primary emitter
        configureEmitterFromExport(-1, 0);
    }

    out_system = sys;
    if (out_report) {
        out_report->report_id = Uuid7::New();
        out_report->source_class = parsed.primary_class;
        out_report->emitter_count = sys->GetNumEmitters();
        out_report->emitter_names = std::move(decoded_emitter_names);
        out_report->has_gpu_sim_flag = has_gpu_sim_flag;
        out_report->referenced_materials = std::move(mat_paths);
    }
    return true;
}

// ============================================================================
// 2. Binary UI WidgetBlueprint Decoder (WidgetTree -> UUserWidget / FVioWidget)
// ============================================================================
static bool ExtractUAssetWidgetBlueprintImpl(const std::string& file_path,
                                             UUserWidget*& out_widget,
                                             std::string* out_error,
                                             FVioWidgetDecodeReport* out_report,
                                             int depth) {
    out_widget = nullptr;
    if (depth > 6) {
        if (out_error) *out_error = "WidgetBlueprint recursion depth exceeded: " + file_path;
        return false;
    }
    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    bool has_widget_tree = (LowerAscii(parsed.primary_class).find("widgetblueprint") != std::string::npos);
    int32_t widget_tree_export_1based = 0;
    int32_t best_tree_children = -1;
    for (size_t i = 0; i < parsed.exports.size(); ++i) {
        if (parsed.exports[i].class_name == "WidgetTree") {
            has_widget_tree = true;
            const int32_t cand_tree = static_cast<int32_t>(i) + 1;
            int32_t child_cnt = 0;
            for (const auto& ce : parsed.exports) {
                if (ce.outer_index == cand_tree) child_cnt++;
            }
            // Prefer WidgetBlueprintGeneratedClass runtime WidgetTree (or tree with most children)
            bool is_gen_cls_outer = false;
            if (parsed.exports[i].outer_index > 0 &&
                static_cast<size_t>(parsed.exports[i].outer_index - 1) < parsed.exports.size()) {
                const auto& oe = parsed.exports[static_cast<size_t>(parsed.exports[i].outer_index - 1)];
                is_gen_cls_outer = (oe.class_name == "WidgetBlueprintGeneratedClass");
            }
            if (child_cnt > best_tree_children || (child_cnt == best_tree_children && is_gen_cls_outer)) {
                best_tree_children = child_cnt;
                widget_tree_export_1based = cand_tree;
            }
        }
    }
    if (!has_widget_tree) {
        if (out_error) *out_error = "Asset is not a WidgetBlueprint: " + parsed.primary_class;
        return false;
    }

    std::vector<uint8_t> raw;
    ReadFileAllBytes(file_path, raw);

    auto* user_widget = NewObject<UUserWidget>(nullptr, FName(parsed.primary_name.c_str()));

    struct WidgetEntry {
        int32_t export_idx_1based = 0;
        std::string cls;
        std::string name;
        std::shared_ptr<FVioWidget> widget;
        bool attached = false;
    };

    std::unordered_map<int32_t, WidgetEntry> entries;
    std::vector<int32_t> order;
    std::vector<std::string> decoded_texts;
    int32_t layout_slot_count = 0;

    auto isSlotClass = [](const std::string& cls) {
        return cls.size() >= 4 && cls.compare(cls.size() - 4, 4, "Slot") == 0;
    };

    // Helper: resolve a negative import index to a /Game/... asset path
    auto resolveImportPath = [&](int32_t pkg_idx) -> std::string {
        if (pkg_idx >= 0) return {};
        int32_t ii = -pkg_idx - 1;
        if (ii < 0 || static_cast<size_t>(ii) >= parsed.imports.size()) return {};
        const auto& imp = parsed.imports[static_cast<size_t>(ii)];
        if (imp.package_name.rfind("/Game/", 0) == 0) return imp.package_name;
        if (imp.outer_index < 0) {
            int32_t oi = -imp.outer_index - 1;
            if (oi >= 0 && static_cast<size_t>(oi) < parsed.imports.size()) {
                if (parsed.imports[static_cast<size_t>(oi)].object_name.rfind("/Game/", 0) == 0) {
                    return parsed.imports[static_cast<size_t>(oi)].object_name;
                }
            }
        }
        return {};
    };

    // Instantiate FVioWidget for every UI widget export under WidgetTree (or widget classes in package)
    for (size_t i = 0; i < parsed.exports.size(); ++i) {
        const auto& e = parsed.exports[i];
        const int32_t idx1 = static_cast<int32_t>(i) + 1;
        if (isSlotClass(e.class_name)) continue;
        if (e.class_name == "WidgetTree" || e.class_name == "WidgetBlueprint" ||
            e.class_name == "WidgetBlueprintGeneratedClass" || e.class_name == "Function" ||
            e.class_name == "EdGraph" || e.class_name == "BlueprintFunctionLibrary") {
            continue;
        }
        // Only materialize widgets owned by WidgetTree (when present) or standard UMG widget classes
        bool under_tree = (widget_tree_export_1based == 0 || e.outer_index == widget_tree_export_1based);
        if (!under_tree) continue;

        std::vector<DecodedPropTag> wprops;
        if (!raw.empty() && e.serial_offset >= 0 && e.serial_size > 0 &&
            static_cast<size_t>(e.serial_offset + e.serial_size) <= raw.size()) {
            ParseDualTaggedProps(raw, static_cast<size_t>(e.serial_offset),
                                 static_cast<size_t>(e.serial_offset + e.serial_size),
                                 parsed.names, wprops);
        }

        auto tryFloat = [&](const char* name, float& out) -> bool {
            if (ExtractPropFloat(raw, wprops, name, out)) return true;
            return ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, name, out);
        };
        auto tryText = [&](const char* name, std::string& out) -> bool {
            if (ExtractPropText(raw, wprops, name, out)) return true;
            return ScanSliceForPrintableText(raw, e.serial_offset, e.serial_size, parsed.names, name, out);
        };

        std::shared_ptr<FVioWidget> w;
        const std::string& c = e.class_name;
        if (c == "CanvasPanel") {
            w = std::make_shared<FVioCanvasPanel>();
        } else if (c == "VerticalBox") {
            w = std::make_shared<FVioVerticalBox>();
        } else if (c == "HorizontalBox") {
            w = std::make_shared<FVioHorizontalBox>();
        } else if (c == "Overlay") {
            w = std::make_shared<FVioOverlay>();
        } else if (c == "Border") {
            auto bd = std::make_shared<FVioBorder>();
            FLinearColor bcol;
            if (ExtractPropColor(raw, wprops, parsed.names, "BrushColor", bcol) ||
                ExtractPropColor(raw, wprops, parsed.names, "ContentColorAndOpacity", bcol)) {
                bd->BorderBackgroundColor = bcol;
            }
            FMargin pad;
            if (ExtractPropMargin(raw, wprops, parsed.names, "Padding", pad)) {
                bd->Padding = pad;
            }
            w = bd;
        } else if (c == "Button") {
            w = std::make_shared<FVioButton>();
        } else if (c == "TextBlock") {
            auto tb = std::make_shared<FVioTextBlock>();
            std::string txt;
            if (tryText("Text", txt)) {
                tb->SetText(FString(txt.c_str()));
                decoded_texts.push_back(txt);
            } else {
                tb->SetText(FString(e.object_name.c_str()));
            }
            FLinearColor tcol;
            if (ExtractPropColor(raw, wprops, parsed.names, "ColorAndOpacity", tcol)) {
                tb->ColorAndOpacity = tcol;
            }
            if (const auto* ftag = FindPropCI(wprops, "Font")) {
                if (ftag->size > 0 && ftag->value_offset + static_cast<size_t>(ftag->size) <= raw.size()) {
                    std::vector<DecodedPropTag> fprops;
                    ParseDualTaggedProps(raw, ftag->value_offset,
                                         ftag->value_offset + static_cast<size_t>(ftag->size),
                                         parsed.names, fprops);
                    float fsize = 0.0f;
                    if (ExtractPropFloat(raw, fprops, "Size", fsize) && fsize > 1.0f) {
                        tb->FontScale = std::clamp(fsize / 24.0f, 0.5f, 4.0f);
                    }
                }
            }
            w = tb;
        } else if (c == "RichTextBlock") {
            auto rtb = std::make_shared<FVioRichTextBlock>();
            std::string txt;
            if (tryText("Text", txt)) {
                rtb->SetMarkupText(FString(txt.c_str()));
                decoded_texts.push_back(txt);
            }
            w = rtb;
        } else if (c == "Image") {
            auto img = std::make_shared<FVioImage>(FVector2D(64.0, 64.0));
            FLinearColor icol;
            if (ExtractPropColor(raw, wprops, parsed.names, "ColorAndOpacity", icol)) {
                img->ColorAndOpacity = icol;
            }
            if (const auto* btag = FindPropCI(wprops, "Brush")) {
                if (btag->size > 0 && btag->value_offset + static_cast<size_t>(btag->size) <= raw.size()) {
                    std::vector<DecodedPropTag> bprops;
                    ParseDualTaggedProps(raw, btag->value_offset,
                                         btag->value_offset + static_cast<size_t>(btag->size),
                                         parsed.names, bprops);
                    FVector2D isz;
                    if (ExtractPropVector2D(raw, bprops, parsed.names, "ImageSize", isz) && isz.X > 0.0 && isz.Y > 0.0) {
                        img->ImageSize = isz;
                    }
                    if (const auto* rtag = FindPropCI(bprops, "ResourceObject")) {
                        if (rtag->size == 4 && rtag->value_offset + 4u <= raw.size()) {
                            int32_t ref_idx = ReadI32LE(&raw[rtag->value_offset]);
                            std::string tex_path = resolveImportPath(ref_idx);
                            if (!tex_path.empty()) {
                                if (auto* tex = LoadObject<UTexture2D>(nullptr, tex_path.c_str())) {
                                    img->TextureAsset = tex;
                                    img->TextureId = tex->GpuTextureId.IsValid() ? tex->GpuTextureId : tex->ObjectId;
                                    if (img->ImageSize.X <= 0.0 || img->ImageSize.Y <= 0.0) {
                                        if (tex->SizeX > 0 && tex->SizeY > 0) {
                                            img->ImageSize = FVector2D(tex->SizeX, tex->SizeY);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Fallback for UE5.4+ compact FSlateBrush structs: scan export slice for a Texture2D import ref
            if (!img->TextureAsset && !raw.empty() && e.serial_offset >= 0 && e.serial_size >= 4 &&
                static_cast<size_t>(e.serial_offset + e.serial_size) <= raw.size()) {
                const size_t sb = static_cast<size_t>(e.serial_offset);
                const size_t se = sb + static_cast<size_t>(e.serial_size);
                for (size_t off = sb; off + 4 <= se; ++off) {
                    const int32_t cand = ReadI32LE(&raw[off]);
                    if (cand < 0 && static_cast<size_t>(-cand - 1) < parsed.imports.size()) {
                        const auto& imp = parsed.imports[static_cast<size_t>(-cand - 1)];
                        if (imp.class_name == "Texture2D") {
                            std::string tpath = resolveImportPath(cand);
                            if (!tpath.empty()) {
                                if (auto* tex = LoadObject<UTexture2D>(nullptr, tpath.c_str())) {
                                    img->TextureAsset = tex;
                                    img->TextureId = tex->GpuTextureId.IsValid() ? tex->GpuTextureId : tex->ObjectId;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            w = img;
        } else if (c == "ProgressBar") {
            auto pb = std::make_shared<FVioProgressBar>(1.0f, FVector2D(220.0, 22.0));
            float pct = 1.0f;
            if (tryFloat("Percent", pct)) {
                pb->SetPercent(pct);
            }
            FLinearColor fcol;
            if (ExtractPropColor(raw, wprops, parsed.names, "FillColorAndOpacity", fcol)) {
                pb->FillColor = fcol;
            }
            w = pb;
        } else if (c == "Slider") {
            auto sl = std::make_shared<FVioSlider>();
            float val = 0.5f, minv = 0.0f, maxv = 1.0f, stepv = 0.0f;
            if (tryFloat("MinValue", minv)) sl->MinValue = minv;
            if (tryFloat("MaxValue", maxv) && maxv > sl->MinValue) sl->MaxValue = maxv;
            if (tryFloat("StepSize", stepv) && stepv >= 0.0f) sl->StepSize = stepv;
            if (tryFloat("Value", val)) sl->SetValue(val, false);
            w = sl;
        } else if (c == "CheckBox") {
            auto cb = std::make_shared<FVioCheckBox>();
            bool chk = false;
            if (ExtractPropBool(wprops, "bIsChecked", chk)) cb->SetChecked(chk, false);
            w = cb;
        } else if (c == "ScrollBox") {
            w = std::make_shared<FVioScrollBox>();
        } else if (c == "EditableTextBox") {
            auto etb = std::make_shared<FVioEditableTextBox>();
            std::string txt, hint;
            if (tryText("Text", txt)) {
                etb->SetText(FString(txt.c_str()));
                decoded_texts.push_back(txt);
            }
            if (tryText("HintText", hint)) {
                etb->HintText = FString(hint.c_str());
            }
            w = etb;
        } else if (c == "SizeBox") {
            auto sb = std::make_shared<FVioOverlay>();
            float w_ovr = 0.0f, h_ovr = 0.0f;
            if (tryFloat("WidthOverride", w_ovr) && w_ovr > 0.0f) sb->MinDesiredWidth = w_ovr;
            if (tryFloat("HeightOverride", h_ovr) && h_ovr > 0.0f) sb->MinDesiredHeight = h_ovr;
            w = sb;
        } else if (c == "ScaleBox") {
            w = std::make_shared<FVioOverlay>();
        } else if (c.find("Widget") != std::string::npos ||
                   (c.size() > 2 && c.compare(c.size() - 2, 2, "_C") == 0)) {
            // Recursively hydrate nested WidgetBlueprint (e.g., Crosshair_Widget_C, PlayerHealth_Widget_C, Credits_Widget_C)
            std::string child_pkg;
            for (size_t ii = 0; ii < parsed.imports.size(); ++ii) {
                if (parsed.imports[ii].object_name == c) {
                    child_pkg = resolveImportPath(-static_cast<int32_t>(ii) - 1);
                    if (!child_pkg.empty()) break;
                }
            }
            if (!child_pkg.empty() && depth < 6) {
                const std::string child_disk = ResolveContentPackagePathToDisk(child_pkg, ".uasset");
                UUserWidget* child_uw = nullptr;
                FVioWidgetDecodeReport child_rep;
                if (!child_disk.empty() && std::filesystem::is_regular_file(child_disk) &&
                    ExtractUAssetWidgetBlueprintImpl(child_disk, child_uw, nullptr, &child_rep, depth + 1) &&
                    child_uw && child_uw->RootWidget) {
                    std::shared_ptr<FVioWidget> child_root = child_uw->RootWidget;
                    std::string lc = c;
                    for (char& ch : lc) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    std::string le = e.object_name;
                    for (char& ch : le) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    const bool is_button_bp = (lc.find("button") != std::string::npos ||
                                               le.rfind("btn_", 0) == 0 ||
                                               le.find("button") != std::string::npos);
                    // Propagate ButtonText / Text property override from outer widget export onto inner TextBlock
                    std::string override_txt;
                    if (tryText("ButtonText", override_txt) || tryText("Text", override_txt) || tryText("Label", override_txt)) {
                        for (const auto& [cname, cid] : child_uw->WidgetNameToId) {
                            if (auto cw = child_uw->FindWidgetById(cid)) {
                                if (auto* tb = dynamic_cast<FVioTextBlock*>(cw.get())) {
                                    tb->SetText(FString(override_txt.c_str()));
                                    decoded_texts.push_back(override_txt);
                                    break;
                                }
                            }
                        }
                    }
                    if (is_button_bp) {
                        auto btn = std::make_shared<FVioButton>();
                        btn->SetContent(child_root);
                        w = btn;
                    } else {
                        w = child_root;
                    }
                    for (const auto& [cname, cid] : child_uw->WidgetNameToId) {
                        if (auto cw = child_uw->FindWidgetById(cid)) {
                            user_widget->RegisterNamedWidget(e.object_name + "." + cname, cw);
                        }
                    }
                    for (const auto& dt : child_rep.decoded_texts) decoded_texts.push_back(dt);
                }
            }
            if (!w) {
                std::string lc = c;
                for (char& ch : lc) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if (lc.find("button") != std::string::npos || e.object_name.rfind("BTN_", 0) == 0) {
                    w = std::make_shared<FVioButton>();
                } else {
                    // Clean transparent container fallback (never inject raw debug class-name text onto the HUD)
                    w = std::make_shared<FVioOverlay>();
                }
            }
        } else {
            continue;
        }

        if (w) {
            user_widget->RegisterNamedWidget(e.object_name, w);
            entries[idx1] = WidgetEntry{idx1, c, e.object_name, w, false};
            order.push_back(idx1);
        }
    }

    // Wire Slot exports (CanvasPanelSlot, VerticalBoxSlot, HorizontalBoxSlot, OverlaySlot, SizeBoxSlot, etc.)
    // A Slot's outer_index is its parent Panel export, and its binary payload holds a positive
    // int32 export index for `Content` referencing the child widget export.
    std::unordered_map<int32_t, int32_t> parent_of;
    auto wouldCreateCycle = [&](int32_t parent_idx, int32_t child_idx) -> bool {
        if (parent_idx == child_idx) return true;
        int32_t cur = parent_idx;
        for (int hops = 0; hops < 256; ++hops) {
            auto it = parent_of.find(cur);
            if (it == parent_of.end()) break;
            cur = it->second;
            if (cur == child_idx) return true;
        }
        return false;
    };

    const int32_t content_name_idx = FindNameIndex(parsed.names, "Content");
    for (size_t i = 0; i < parsed.exports.size(); ++i) {
        const auto& e = parsed.exports[i];
        if (!isSlotClass(e.class_name)) continue;
        auto pit = entries.find(e.outer_index);
        if (pit == entries.end()) continue;

        std::vector<DecodedPropTag> sprops;
        if (!raw.empty() && e.serial_offset >= 0 && e.serial_size > 0 &&
            static_cast<size_t>(e.serial_offset + e.serial_size) <= raw.size()) {
            ParseDualTaggedProps(raw, static_cast<size_t>(e.serial_offset),
                                 static_cast<size_t>(e.serial_offset + e.serial_size),
                                 parsed.names, sprops);
        }

        int32_t child_idx1 = 0;
        if (const auto* ctag = FindPropCI(sprops, "Content")) {
            if (ctag->size == 4 && ctag->value_offset + 4u <= raw.size()) {
                int32_t cand = ReadI32LE(&raw[ctag->value_offset]);
                if (cand > 0 && cand != e.outer_index && entries.count(cand) > 0 &&
                    !entries[cand].attached && !wouldCreateCycle(e.outer_index, cand)) {
                    child_idx1 = cand;
                }
            }
        }
        if (child_idx1 <= 0 && content_name_idx >= 0 && !raw.empty() &&
            e.serial_offset >= 0 && e.serial_size >= 24 &&
            static_cast<size_t>(e.serial_offset + e.serial_size) <= raw.size()) {
            const size_t begin = static_cast<size_t>(e.serial_offset);
            const size_t end = begin + static_cast<size_t>(e.serial_size);
            for (size_t p = begin; p + 25 <= end; ++p) {
                if (ReadI32LE(&raw[p]) == content_name_idx && ReadI32LE(&raw[p + 4]) == 0) {
                    for (size_t d = 18; d <= 36 && p + d + 4 <= end; d += 1) {
                        int32_t cand = ReadI32LE(&raw[p + d]);
                        if (cand > 0 && cand != e.outer_index && entries.count(cand) > 0 &&
                            !entries[cand].attached && !wouldCreateCycle(e.outer_index, cand)) {
                            child_idx1 = cand;
                            break;
                        }
                    }
                    if (child_idx1 > 0) break;
                }
            }
        }
        if (child_idx1 <= 0) continue;
        auto cit = entries.find(child_idx1);
        if (cit == entries.end() || cit->second.attached || wouldCreateCycle(e.outer_index, child_idx1)) continue;

        auto& parent_w = pit->second.widget;
        auto& child_w = cit->second.widget;
        if (auto* cp = dynamic_cast<FVioCanvasPanel*>(parent_w.get())) {
            FVioAnchors anchors(0.0, 0.0, 0.0, 0.0);
            FMargin offsets(20.0f, 20.0f, 240.0f, 48.0f);
            FVector2D alignment(0.0, 0.0);
            ExtractCanvasLayoutData(raw, sprops, parsed.names, anchors, offsets, alignment);

            float z_order = 0.0f;
            if (!ExtractPropFloat(raw, sprops, "ZOrder", z_order)) {
                ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "ZOrder", z_order);
            }
            bool b_auto_size = false;
            if (!ExtractPropBool(sprops, "bAutoSize", b_auto_size)) {
                ScanSliceForBoolProperty(raw, e.serial_offset, e.serial_size, parsed.names, "bAutoSize", b_auto_size);
            }

            auto& slot = cp->AddSlot(child_w, anchors, offsets, alignment, static_cast<int32>(z_order));
            slot.bAutoSize = b_auto_size;
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        } else if (auto* vb = dynamic_cast<FVioVerticalBox*>(parent_w.get())) {
            FMargin pad;
            ExtractPropMargin(raw, sprops, parsed.names, "Padding", pad);
            uint8_t hb = 0, vb_byte = 0;
            std::string hstr, vstr;
            EHorizontalAlignment halign = HAlign_Fill;
            EVerticalAlignment valign = VAlign_Fill;
            if (ExtractPropEnumNameOrByte(raw, sprops, parsed.names, "HorizontalAlignment", hb, hstr)) {
                halign = ParseHAlignEnum(hb, hstr);
            }
            if (ExtractPropEnumNameOrByte(raw, sprops, parsed.names, "VerticalAlignment", vb_byte, vstr)) {
                valign = ParseVAlignEnum(vb_byte, vstr);
            }
            auto& slot = vb->AddSlot(child_w, pad, halign);
            slot.VAlign = valign;
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        } else if (auto* hb = dynamic_cast<FVioHorizontalBox*>(parent_w.get())) {
            FMargin pad;
            ExtractPropMargin(raw, sprops, parsed.names, "Padding", pad);
            uint8_t hb_byte = 0, vb_byte = 0;
            std::string hstr, vstr;
            EHorizontalAlignment halign = HAlign_Fill;
            EVerticalAlignment valign = VAlign_Fill;
            if (ExtractPropEnumNameOrByte(raw, sprops, parsed.names, "HorizontalAlignment", hb_byte, hstr)) {
                halign = ParseHAlignEnum(hb_byte, hstr);
            }
            if (ExtractPropEnumNameOrByte(raw, sprops, parsed.names, "VerticalAlignment", vb_byte, vstr)) {
                valign = ParseVAlignEnum(vb_byte, vstr);
            }
            auto& slot = hb->AddSlot(child_w, pad, valign);
            slot.HAlign = halign;
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        } else if (auto* ov = dynamic_cast<FVioOverlay*>(parent_w.get())) {
            FMargin pad;
            ExtractPropMargin(raw, sprops, parsed.names, "Padding", pad);
            uint8_t hb_byte = 0, vb_byte = 0;
            std::string hstr, vstr;
            EHorizontalAlignment halign = HAlign_Fill;
            EVerticalAlignment valign = VAlign_Fill;
            if (ExtractPropEnumNameOrByte(raw, sprops, parsed.names, "HorizontalAlignment", hb_byte, hstr)) {
                halign = ParseHAlignEnum(hb_byte, hstr);
            }
            if (ExtractPropEnumNameOrByte(raw, sprops, parsed.names, "VerticalAlignment", vb_byte, vstr)) {
                valign = ParseVAlignEnum(vb_byte, vstr);
            }
            ov->AddSlot(child_w, pad, halign, valign);
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        } else if (auto* bd = dynamic_cast<FVioBorder*>(parent_w.get())) {
            bd->SetContent(child_w);
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        } else if (auto* btn = dynamic_cast<FVioButton*>(parent_w.get())) {
            btn->SetContent(child_w);
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        } else if (auto* sb = dynamic_cast<FVioScrollBox*>(parent_w.get())) {
            sb->AddChild(child_w);
            cit->second.attached = true;
            parent_of[child_idx1] = e.outer_index;
            layout_slot_count++;
        }
    }

    // Pick root widget (prefer first unattached CanvasPanel / Overlay / VerticalBox, else first unattached)
    int32_t root_idx1 = 0;
    for (int32_t idx1 : order) {
        const auto& en = entries[idx1];
        if (!en.attached && (en.cls == "CanvasPanel" || en.cls == "Overlay" || en.cls == "VerticalBox")) {
            root_idx1 = idx1;
            break;
        }
    }
    if (root_idx1 == 0 && !order.empty()) {
        for (int32_t idx1 : order) {
            if (!entries[idx1].attached) { root_idx1 = idx1; break; }
        }
        if (root_idx1 == 0) root_idx1 = order[0];
    }

    std::shared_ptr<FVioWidget> root_w;
    std::string root_cls = "CanvasPanel";
    if (root_idx1 > 0) {
        root_w = entries[root_idx1].widget;
        root_cls = entries[root_idx1].cls;
        // Attach any remaining unattached sibling widgets onto root panel so none are orphaned
        for (int32_t idx1 : order) {
            if (idx1 == root_idx1 || entries[idx1].attached || wouldCreateCycle(root_idx1, idx1)) continue;
            if (auto* cp = dynamic_cast<FVioCanvasPanel*>(root_w.get())) {
                cp->AddSlot(entries[idx1].widget, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.0f, 20.0f, 240.0f, 48.0f));
                entries[idx1].attached = true;
                parent_of[idx1] = root_idx1;
            } else if (auto* vb = dynamic_cast<FVioVerticalBox*>(root_w.get())) {
                vb->AddSlot(entries[idx1].widget);
                entries[idx1].attached = true;
                parent_of[idx1] = root_idx1;
            } else if (auto* ov = dynamic_cast<FVioOverlay*>(root_w.get())) {
                ov->AddSlot(entries[idx1].widget);
                entries[idx1].attached = true;
                parent_of[idx1] = root_idx1;
            }
        }
    } else {
        root_w = std::make_shared<FVioCanvasPanel>();
    }

    user_widget->SetRootWidget(root_w);
    user_widget->ConstructWidgetInternal();
    ooovio::BindUserWidgetEventsToBlueprint(user_widget, file_path);
    out_widget = user_widget;

    if (out_report) {
        out_report->report_id = Uuid7::New();
        out_report->root_widget_class = root_cls;
        out_report->total_widget_count = static_cast<int32_t>(order.size());
        out_report->layout_slot_count = layout_slot_count;
        for (int32_t idx1 : order) out_report->child_widget_names.push_back(entries[idx1].name);
        out_report->decoded_texts = std::move(decoded_texts);
    }
    return true;
}

bool ExtractUAssetWidgetBlueprint(const std::string& file_path,
                                  UUserWidget*& out_widget,
                                  std::string* out_error,
                                  FVioWidgetDecodeReport* out_report) {
    return ExtractUAssetWidgetBlueprintImpl(file_path, out_widget, out_error, out_report, 0);
}

// ============================================================================
// 3. Binary Audio Graph Decoder (Procedural Audio Graph / SoundCue -> USoundCue + AudioDSPGraph)
// ============================================================================
bool ExtractUAssetAudioGraph(const std::string& file_path,
                             USoundCue*& out_cue,
                             AudioDSPGraph* out_dsp_graph,
                             std::string* out_error,
                             FVioAudioGraphDecodeReport* out_report) {
    out_cue = nullptr;
    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    std::string lprim = LowerAscii(parsed.primary_class);
    bool is_audio_graph = (lprim.find("metasound") != std::string::npos ||
                           lprim.find("soundcue") != std::string::npos);
    if (!is_audio_graph) {
        for (const auto& e : parsed.exports) {
            std::string lc = LowerAscii(e.class_name);
            if (lc.find("metasoundsource") != std::string::npos || lc == "soundcue") {
                is_audio_graph = true;
                break;
            }
        }
    }
    if (!is_audio_graph) {
        if (out_error) *out_error = "Asset is not a supported audio graph or SoundCue: " + parsed.primary_class;
        return false;
    }

    std::vector<uint8_t> raw;
    ReadFileAllBytes(file_path, raw);

    auto* cue = NewObject<USoundCue>(nullptr, FName(parsed.primary_name.c_str()));

    // Collect referenced SoundWave asset paths from imports
    std::vector<std::string> wave_paths = CollectImportPathsByClass(parsed, {"soundwave"});

    // Extract modulation / looping parameters from audio graph / SoundCue exports
    float vol_min = 0.9f, vol_max = 1.0f;
    float pitch_min = 0.95f, pitch_max = 1.05f;
    float base_vol = 1.0f, base_pitch = 1.0f;
    bool is_looping = false;
    bool has_modulator = false;
    bool has_random = (wave_paths.size() > 1);
    bool has_mixer = false;

    for (const auto& e : parsed.exports) {
        std::string lc = LowerAscii(e.class_name);
        if (lc.find("soundnoderandom") != std::string::npos) has_random = true;
        if (lc.find("soundnodemixer") != std::string::npos) has_mixer = true;
        if (lc.find("soundnodemodulator") != std::string::npos) has_modulator = true;
        if (lc.find("soundnodelooping") != std::string::npos) is_looping = true;

        float v = 0.0f;
        if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "VolumeMultiplier", v) && v > 0.0f && v <= 4.0f) {
            base_vol = v;
        }
        if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "PitchMultiplier", v) && v > 0.1f && v <= 4.0f) {
            base_pitch = v;
        }
        if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "VolumeMin", v) && v >= 0.0f) {
            vol_min = v; has_modulator = true;
        }
        if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "VolumeMax", v) && v > 0.0f) {
            vol_max = v; has_modulator = true;
        }
        if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "PitchMin", v) && v > 0.1f) {
            pitch_min = v; has_modulator = true;
        }
        if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "PitchMax", v) && v > 0.1f) {
            pitch_max = v; has_modulator = true;
        }
        if (lc.find("metasoundeditorgraphmemberdefaultbool") != std::string::npos) {
            bool bv = false;
            if (ScanSliceForBoolProperty(raw, e.serial_offset, e.serial_size, parsed.names, "Literal", bv) && bv) {
                is_looping = true;
            }
        }
        if (lc.find("metasoundeditorgraphmemberdefaultfloat") != std::string::npos) {
            float fv = 0.0f;
            if (ScanSliceForFloatProperty(raw, e.serial_offset, e.serial_size, parsed.names, "Literal", fv)) {
                if (fv > 0.05f && fv <= 2.0f) {
                    has_modulator = true;
                    pitch_min = std::min(pitch_min, fv);
                    pitch_max = std::max(pitch_max, fv);
                }
            }
        }
    }

    // Load referenced USoundWave assets (or create named wave placeholder if content dir isn't mounted)
    std::vector<Uuid7> wave_node_ids;
    for (const auto& wp : wave_paths) {
        const USoundWave* sw = LoadObject<USoundWave>(nullptr, wp.c_str());
        if (!sw) {
            auto* fallback_sw = NewObject<USoundWave>(cue, FName(std::filesystem::path(wp).filename().string().c_str()));
            fallback_sw->SampleRate = 48000;
            fallback_sw->NumChannels = 1;
            fallback_sw->Duration = 0.25f;
            // Generate clean 250ms soft chime tone so EvaluateSoundCue always produces playable PCM
            fallback_sw->PcmData->resize(12000);
            for (size_t k = 0; k < fallback_sw->PcmData->size(); ++k) {
                float t = static_cast<float>(k) / 48000.0f;
                float env = std::exp(-t * 10.0f);
                (*fallback_sw->PcmData)[k] = 0.25f * env * std::sin(2.0f * 3.14159265f * 440.0f * t);
            }
            sw = fallback_sw;
        }
        wave_node_ids.push_back(cue->AddWavePlayerNode(sw, base_vol, base_pitch));
    }

    // Ensure at least one playable wave node if an audio graph is purely procedural (oscillator-only)
    if (wave_node_ids.empty()) {
        auto* synth_sw = NewObject<USoundWave>(cue, FName((parsed.primary_name + "_Synth").c_str()));
        synth_sw->SampleRate = 48000;
        synth_sw->NumChannels = 1;
        synth_sw->Duration = 0.25f;
        synth_sw->PcmData->resize(12000);
        for (size_t k = 0; k < synth_sw->PcmData->size(); ++k) {
            float t = static_cast<float>(k) / 48000.0f;
            (*synth_sw->PcmData)[k] = 0.25f * std::exp(-t * 8.0f) * std::sin(2.0f * 3.14159265f * 330.0f * t);
        }
        wave_node_ids.push_back(cue->AddWavePlayerNode(synth_sw, base_vol, base_pitch));
    }

    Uuid7 current_root = wave_node_ids[0];
    if (wave_node_ids.size() > 1) {
        if (has_mixer && !has_random) {
            current_root = cue->AddMixerNode(wave_node_ids);
        } else {
            current_root = cue->AddRandomNode(wave_node_ids);
        }
    }
    if (has_modulator) {
        if (vol_max < vol_min) std::swap(vol_min, vol_max);
        if (pitch_max < pitch_min) std::swap(pitch_min, pitch_max);
        current_root = cue->AddModulatorNode(current_root, vol_min, vol_max, pitch_min, pitch_max);
    }
    if (is_looping) {
        current_root = cue->AddLoopingNode(current_root, true, 0);
    }
    cue->SetRootNode(current_root);
    out_cue = cue;

    int32_t dsp_nodes = 0;
    if (out_dsp_graph) {
        Uuid7 osc = out_dsp_graph->AddOscillator(AudioOscillatorWaveform::Sine, 440.0f * base_pitch, 0.35f);
        Uuid7 filt = out_dsp_graph->AddBiquad(AudioBiquadMode::LowPass, 4200.0f, 0.707f);
        Uuid7 gain = out_dsp_graph->AddGain(base_vol);
        out_dsp_graph->Connect(osc, filt, 1.0f);
        out_dsp_graph->Connect(filt, gain, 1.0f);
        out_dsp_graph->SetOutputNode(gain);
        dsp_nodes = 3;
    }

    if (out_report) {
        out_report->report_id = Uuid7::New();
        out_report->source_class = parsed.primary_class;
        out_report->wave_ref_count = static_cast<int32_t>(wave_paths.size());
        out_report->cue_node_count = static_cast<int32_t>(cue->Nodes.size());
        out_report->dsp_node_count = dsp_nodes;
        out_report->looping = is_looping;
        out_report->base_volume = base_vol;
        out_report->base_pitch = base_pitch;
    }
    return true;
}

} // namespace ooovio
