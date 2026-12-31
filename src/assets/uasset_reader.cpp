#include "ooovio/uasset_reader.h"
#include "ooovio/vio_lz.h"
#include "ooovio/texture_decode.h"
#include "ooovio/telemetry.h"
#include "ue/Misc/Paths.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <zlib.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ooovio {
namespace {

class BinReader {
public:
    BinReader(const uint8_t* data, size_t size, size_t offset = 0)
        : d_(data), n_(size), p_(offset) {}

    bool Ok(size_t need = 0) const { return !err_ && p_ + need <= n_; }
    size_t Pos() const { return p_; }
    size_t Size() const { return n_; }
    void Seek(size_t pos) {
        if (pos > n_) { err_ = true; p_ = n_; }
        else p_ = pos;
    }
    void Skip(size_t bytes) { Seek(p_ + bytes); }

    template <typename T>
    T Read() {
        T v{};
        if (!Ok(sizeof(T))) { err_ = true; return v; }
        std::memcpy(&v, d_ + p_, sizeof(T));
        p_ += sizeof(T);
        return v;
    }

    bool ReadBytes(void* dst, size_t len) {
        if (!Ok(len)) { err_ = true; return false; }
        if (len > 0) std::memcpy(dst, d_ + p_, len);
        p_ += len;
        return true;
    }

    std::string ReadFString() {
        int32_t len = Read<int32_t>();
        if (err_ || len == 0) return {};
        if (len > 0) {
            size_t ulen = static_cast<size_t>(len);
            if (!Ok(ulen) || ulen > 16 * 1024 * 1024) { err_ = true; return {}; }
            std::string s(reinterpret_cast<const char*>(d_ + p_), ulen > 0 ? ulen - 1 : 0);
            p_ += ulen;
            return s;
        } else {
            size_t cnt = static_cast<size_t>(-len);
            size_t bytes = cnt * 2;
            if (!Ok(bytes) || cnt > 8 * 1024 * 1024) { err_ = true; return {}; }
            std::string s;
            s.reserve(cnt);
            for (size_t i = 0; i + 1 < cnt; ++i) {
                uint16_t ch = 0;
                std::memcpy(&ch, d_ + p_ + i * 2, 2);
                if (ch < 0x80) s.push_back(static_cast<char>(ch));
                else if (ch < 0x800) {
                    s.push_back(static_cast<char>(0xC0 | (ch >> 6)));
                    s.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
                } else {
                    s.push_back(static_cast<char>(0xE0 | (ch >> 12)));
                    s.push_back(static_cast<char>(0x80 | ((ch >> 6) & 0x3F)));
                    s.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
                }
            }
            p_ += bytes;
            return s;
        }
    }

    std::string ReadFName(const std::vector<std::string>& names) {
        int32_t idx = Read<int32_t>();
        int32_t num = Read<int32_t>();
        if (err_ || idx < 0 || static_cast<size_t>(idx) >= names.size()) return {};
        if (num > 0) return names[static_cast<size_t>(idx)] + "_" + std::to_string(num - 1);
        return names[static_cast<size_t>(idx)];
    }

    const uint8_t* Data() const { return d_; }

private:
    const uint8_t* d_;
    size_t n_;
    size_t p_;
    bool err_ = false;
};

struct PropTypeNode {
    std::string name;
    std::vector<PropTypeNode> inners;
};

struct ParsedProp {
    std::string name;
    PropTypeNode type;
    int32_t size = 0;
    uint8_t flags = 0;
    size_t value_offset = 0;
    bool bool_val = false;
};

static bool ReadPropTypeNode(BinReader& r, const std::vector<std::string>& names, PropTypeNode& out, int depth = 0) {
    if (depth > 16 || !r.Ok(12)) return false;
    out.name = r.ReadFName(names);
    int32_t cnt = r.Read<int32_t>();
    if (!r.Ok() || cnt < 0 || cnt > 16) return false;
    out.inners.resize(static_cast<size_t>(cnt));
    for (int32_t i = 0; i < cnt; ++i) {
        if (!ReadPropTypeNode(r, names, out.inners[static_cast<size_t>(i)], depth + 1)) return false;
    }
    return true;
}

static bool ParseTaggedProperties(BinReader& r, size_t end_off, const std::vector<std::string>& names,
                                  std::vector<ParsedProp>& out, bool has_overridable_header,
                                  int32_t package_format_version = 1018) {
    out.clear();
    if (package_format_version >= 1012) {
        if (has_overridable_header) {
            if (r.Pos() >= end_off) return false;
            r.Skip(1); // UE 5.4+ bOverridableSerialization byte
        }
        while (r.Pos() + 8 <= end_off) {
            std::string pname = r.ReadFName(names);
            if (!r.Ok() || pname.empty() || pname == "None") break;
            ParsedProp prop;
            prop.name = std::move(pname);
            if (!ReadPropTypeNode(r, names, prop.type)) return false;
            prop.size = r.Read<int32_t>();
            prop.flags = r.Read<uint8_t>();
            if (!r.Ok() || prop.size < 0) return false;
            if (prop.flags & 0x01) r.Skip(4);  // ArrayIndex
            if (prop.flags & 0x02) r.Skip(16); // PropertyGuid
            if (prop.flags & 0x04) {           // PropertyExtensions
                uint8_t ext = r.Read<uint8_t>();
                if (ext & 0x02) r.Skip(1);
            }
            prop.bool_val = (prop.flags & 0x10) != 0;
            prop.value_offset = r.Pos();
            if (r.Pos() + static_cast<size_t>(prop.size) > end_off) return false;
            r.Skip(static_cast<size_t>(prop.size));
            out.push_back(std::move(prop));
        }
        return true;
    }

    // Classic UE 4.x / UE 5.0-5.3 FPropertyTag layout (package_format_version < 1012)
    while (r.Pos() + 8 <= end_off) {
        std::string pname = r.ReadFName(names);
        if (!r.Ok() || pname.empty() || pname == "None") break;
        ParsedProp prop;
        prop.name = std::move(pname);
        prop.type.name = r.ReadFName(names);
        prop.size = r.Read<int32_t>();
        (void)r.Read<int32_t>(); // ArrayIndex
        if (!r.Ok() || prop.size < 0) return false;

        if (prop.type.name == "StructProperty") {
            PropTypeNode inner;
            inner.name = r.ReadFName(names);
            r.Skip(16); // StructGuid
            prop.type.inners.push_back(std::move(inner));
        } else if (prop.type.name == "BoolProperty") {
            prop.bool_val = (r.Read<uint8_t>() != 0);
        } else if (prop.type.name == "ByteProperty" || prop.type.name == "EnumProperty") {
            PropTypeNode inner;
            inner.name = r.ReadFName(names);
            prop.type.inners.push_back(std::move(inner));
        } else if (prop.type.name == "ArrayProperty" || prop.type.name == "SetProperty") {
            PropTypeNode inner;
            inner.name = r.ReadFName(names);
            prop.type.inners.push_back(std::move(inner));
        } else if (prop.type.name == "MapProperty") {
            PropTypeNode kt, vt;
            kt.name = r.ReadFName(names);
            vt.name = r.ReadFName(names);
            prop.type.inners.push_back(std::move(kt));
            prop.type.inners.push_back(std::move(vt));
        }
        uint8_t has_guid = r.Read<uint8_t>();
        if (has_guid != 0) r.Skip(16);
        if (!r.Ok()) return false;

        prop.value_offset = r.Pos();
        if (r.Pos() + static_cast<size_t>(prop.size) > end_off) return false;
        r.Skip(static_cast<size_t>(prop.size));
        out.push_back(std::move(prop));
    }
    return true;
}

static std::string ResolvePackageIndexPath(int32_t pkg_idx, const ParsedUAsset& asset) {
    if (pkg_idx >= 0) return {};
    int32_t imp_i = -pkg_idx - 1;
    if (imp_i < 0 || static_cast<size_t>(imp_i) >= asset.imports.size()) return {};
    const auto& imp = asset.imports[static_cast<size_t>(imp_i)];
    if (imp.outer_index < 0) {
        int32_t outer_i = -imp.outer_index - 1;
        if (outer_i >= 0 && static_cast<size_t>(outer_i) < asset.imports.size()) {
            const auto& pkg = asset.imports[static_cast<size_t>(outer_i)];
            if (!pkg.object_name.empty() && pkg.object_name[0] == '/') {
                return pkg.object_name + "." + imp.object_name;
            }
        }
    }
    if (!imp.package_name.empty() && imp.package_name[0] == '/') {
        return imp.package_name + "." + imp.object_name;
    }
    return imp.object_name;
}

// Find an FString-prefixed token inside a buffer starting at search_from
static bool FindFStringToken(const uint8_t* data, size_t size, size_t search_from,
                             const char* token, size_t& out_after_token) {
    size_t tlen = std::strlen(token);
    int32_t expected = static_cast<int32_t>(tlen + 1);
    for (size_t i = search_from; i + 4 + tlen + 1 <= size; ++i) {
        int32_t len = 0;
        std::memcpy(&len, data + i, 4);
        if (len == expected && std::memcmp(data + i + 4, token, tlen) == 0 && data[i + 4 + tlen] == 0) {
            out_after_token = i + 4 + tlen + 1;
            return true;
        }
    }
    return false;
}

// Helper to parse standard ooovio TAttributesSet bulk attribute array:
// After attribute name FString:
//   int32 attr_type, int32 tuple_size, int32 num_elements, int32 num_channels,
//   [for each channel: int32 tuple_or_1, int32 elem_byte_size, int32 count, raw bytes...]
static bool ReadMeshDescAttrChannel0(const uint8_t* data, size_t size, size_t after_name,
                                     size_t expected_elem_size, uint32_t& out_count,
                                     const uint8_t*& out_bytes, size_t* out_next_pos = nullptr) {
    if (after_name + 28 > size) return false;
    BinReader r(data, size, after_name);
    (void)r.Read<int32_t>(); // attr type
    (void)r.Read<int32_t>(); // tuple size
    uint32_t num_elems = r.Read<uint32_t>();
    int32_t num_channels = r.Read<int32_t>();
    if (num_channels <= 0 || num_channels > 16) return false;
    (void)r.Read<int32_t>(); // channel tuple/version
    uint32_t elem_size = r.Read<uint32_t>();
    uint32_t bulk_count = r.Read<uint32_t>();
    if (elem_size != expected_elem_size) return false;
    size_t byte_len = static_cast<size_t>(bulk_count) * elem_size;
    if (!r.Ok(byte_len)) return false;
    out_count = bulk_count;
    out_bytes = data + r.Pos();
    if (out_next_pos) *out_next_pos = r.Pos() + byte_len;
    (void)num_elems;
    return true;
}

// Parse v1018 FMeshDescription (used by BOTH StaticMesh and SkeletalMesh!)
static bool ParseFMeshDescription(const std::vector<uint8_t>& raw, ParsedMeshData& out) {
    const uint8_t* d = raw.data();
    const size_t n = raw.size();
    if (n < 32) return false;

    size_t pos_verts = 0, pos_vi = 0, pos_tris = 0, pos_pg = 0;
    if (!FindFStringToken(d, n, 0, "Vertices", pos_verts)) return false;
    if (!FindFStringToken(d, n, pos_verts, "VertexInstances", pos_vi)) return false;
    if (!FindFStringToken(d, n, pos_vi, "Triangles", pos_tris)) return false;
    FindFStringToken(d, n, pos_tris, "PolygonGroups", pos_pg);

    // 1. Vertices -> Position (FVector3f) — ooovio uses "Position " (with trailing space)
    std::vector<FVector3f> raw_positions;
    size_t attr_pos = 0;
    if (FindFStringToken(d, pos_vi, pos_verts, "Position ", attr_pos) ||
        FindFStringToken(d, pos_vi, pos_verts, "Position", attr_pos)) {
        uint32_t cnt = 0;
        const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, pos_vi, attr_pos, 12, cnt, ptr)) {
            raw_positions.resize(cnt);
            std::memcpy(raw_positions.data(), ptr, static_cast<size_t>(cnt) * 12);
        }
    }
    if (raw_positions.empty()) return false;
    out.raw_vertex_count = static_cast<uint32_t>(raw_positions.size());

    // Optional SkinWeights (for SkeletalMeshDescription: per-page 3-array TPagedArray layout)
    std::vector<ParsedSkinInfluence> raw_skin;
    size_t attr_sw = 0;
    if (FindFStringToken(d, pos_vi, pos_verts, "SkinWeights", attr_sw)) {
        // After "SkinWeights\0": int32 type(4), int32 tuple(0), uint32 num_verts, int32 num_channels(1), uint32 num_pages
        // Each page (up to 256 vertices):
        //   uint32 wcnt, wcnt * {uint16 raw_weight, uint16 bone_index}
        //   uint32 vcnt, vcnt * uint32 offsets, vcnt * uint32 counts, vcnt * uint32 capacities
        BinReader sr(d, pos_vi, attr_sw);
        (void)sr.Read<int32_t>();
        (void)sr.Read<int32_t>();
        uint32_t sw_verts = sr.Read<uint32_t>();
        int32_t sw_ch = sr.Read<int32_t>();
        if (sw_verts == raw_positions.size() && sw_ch >= 1) {
            raw_skin.resize(sw_verts);
            for (auto& s : raw_skin) {
                s.bone_indices[0] = 0;
                s.bone_weights[0] = 1.0f;
            }
            uint32_t num_pages = sr.Read<uint32_t>();
            uint32_t expected_pages = (sw_verts + 255u) / 256u;
            if (num_pages == expected_pages && num_pages > 0) {
                uint32_t vbase = 0;
                std::vector<std::pair<uint16_t, uint16_t>> tmp_inf;
                tmp_inf.reserve(16);
                for (uint32_t pg = 0; pg < num_pages; ++pg) {
                    if (!sr.Ok(4)) break;
                    uint32_t wcnt = sr.Read<uint32_t>();
                    size_t wpos = sr.Pos();
                    size_t wbytes = static_cast<size_t>(wcnt) * 4u;
                    if (!sr.Ok(wbytes + 4u)) break;
                    sr.Skip(wbytes);

                    uint32_t vcnt = sr.Read<uint32_t>();
                    if (vcnt > 256u || vbase + vcnt > sw_verts) break;
                    size_t arr_bytes = static_cast<size_t>(vcnt) * 4u;
                    if (!sr.Ok(arr_bytes * 3u)) break;
                    size_t opos = sr.Pos();
                    sr.Skip(arr_bytes);
                    size_t cpos = sr.Pos();
                    sr.Skip(arr_bytes);
                    sr.Skip(arr_bytes); // per-vertex capacity slots

                    for (uint32_t v = 0; v < vcnt; ++v) {
                        uint32_t off = 0, cnt = 0;
                        std::memcpy(&off, d + opos + static_cast<size_t>(v) * 4u, 4);
                        std::memcpy(&cnt, d + cpos + static_cast<size_t>(v) * 4u, 4);
                        if (cnt == 0 || off + cnt > wcnt) continue;
                        tmp_inf.clear();
                        for (uint32_t k = 0; k < cnt; ++k) {
                            uint16_t rw = 0, bi = 0;
                            size_t entry_off = wpos + static_cast<size_t>(off + k) * 4u;
                            std::memcpy(&rw, d + entry_off, 2);
                            std::memcpy(&bi, d + entry_off + 2u, 2);
                            if (rw > 0) tmp_inf.push_back({bi, rw});
                        }
                        if (tmp_inf.size() > 8u) {
                            std::partial_sort(tmp_inf.begin(), tmp_inf.begin() + 8, tmp_inf.end(),
                                [](const auto& a, const auto& b) { return a.second > b.second; });
                            tmp_inf.resize(8u);
                        }
                        ParsedSkinInfluence inf{};
                        float wsum = 0.0f;
                        for (size_t k = 0; k < tmp_inf.size(); ++k) {
                            inf.bone_indices[k] = tmp_inf[k].first;
                            inf.bone_weights[k] = static_cast<float>(tmp_inf[k].second) / 65535.0f;
                            wsum += inf.bone_weights[k];
                        }
                        if (wsum > 1e-6f) {
                            for (size_t k = 0; k < tmp_inf.size(); ++k) inf.bone_weights[k] /= wsum;
                            raw_skin[vbase + v] = inf;
                        }
                    }
                    vbase += vcnt;
                }
            }
        }
    }

    // 2. VertexInstances -> VertexIndex, Normal, Tangent, TextureCoordinate, Color
    std::vector<int32_t> vi_to_vert;
    std::vector<FVector3f> vi_normals, vi_tangents;
    std::vector<FVector2f> vi_uvs;
    std::vector<FVector4f> vi_colors;

    size_t a_off = 0;
    if (FindFStringToken(d, pos_tris, pos_vi, "VertexIndex", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, pos_tris, a_off, 4, cnt, ptr)) {
            vi_to_vert.resize(cnt);
            std::memcpy(vi_to_vert.data(), ptr, static_cast<size_t>(cnt) * 4);
        }
    }
    if (FindFStringToken(d, pos_tris, pos_vi, "Normal", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, pos_tris, a_off, 12, cnt, ptr)) {
            vi_normals.resize(cnt);
            std::memcpy(vi_normals.data(), ptr, static_cast<size_t>(cnt) * 12);
        }
    }
    if (FindFStringToken(d, pos_tris, pos_vi, "Tangent", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, pos_tris, a_off, 12, cnt, ptr)) {
            vi_tangents.resize(cnt);
            std::memcpy(vi_tangents.data(), ptr, static_cast<size_t>(cnt) * 12);
        }
    }
    if (FindFStringToken(d, pos_tris, pos_vi, "TextureCoordinate", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, pos_tris, a_off, 8, cnt, ptr)) {
            vi_uvs.resize(cnt);
            std::memcpy(vi_uvs.data(), ptr, static_cast<size_t>(cnt) * 8);
        }
    }
    if (FindFStringToken(d, pos_tris, pos_vi, "Color", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, pos_tris, a_off, 16, cnt, ptr)) {
            vi_colors.resize(cnt);
            std::memcpy(vi_colors.data(), ptr, static_cast<size_t>(cnt) * 16);
        }
    }

    if (vi_to_vert.empty()) return false;
    const size_t num_vi = vi_to_vert.size();

    // Weld identical (raw_vertex_id, quantized_normal, quantized_uv, rgba8_color) vertex instances!
    // Cuts redundant vertex-instance expansion by 3x-5x on organic/skeletal meshes while keeping
    // 100% identical triangles, hard edges, UV seams, vertex colors, and skin weights.
    struct WeldKey {
        uint32_t raw_vid;
        int16_t nx, ny, nz;
        int32_t uq, vq;
        uint32_t rgba;
        bool operator==(const WeldKey& o) const {
            return raw_vid == o.raw_vid && nx == o.nx && ny == o.ny && nz == o.nz &&
                   uq == o.uq && vq == o.vq && rgba == o.rgba;
        }
    };
    struct WeldKeyHash {
        size_t operator()(const WeldKey& k) const noexcept {
            uint64_t h = k.raw_vid;
            h = (h * 11400714819323198485ULL) ^ (static_cast<uint64_t>(static_cast<uint16_t>(k.nx)) << 32)
                ^ (static_cast<uint64_t>(static_cast<uint16_t>(k.ny)) << 16) ^ static_cast<uint16_t>(k.nz);
            h = (h * 11400714819323198485ULL) ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.uq)) << 32)
                ^ static_cast<uint32_t>(k.vq);
            h = (h * 11400714819323198485ULL) ^ k.rgba;
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };

    const size_t est_unique = std::min(num_vi, std::max<size_t>(raw_positions.size() * 2, 64));
    std::unordered_map<WeldKey, uint32_t, WeldKeyHash> weld_map;
    weld_map.reserve(est_unique);
    std::vector<uint32_t> vi_remap(num_vi, 0u);

    out.positions.clear(); out.positions.reserve(est_unique);
    out.normals.clear();   out.normals.reserve(est_unique);
    out.uvs.clear();       out.uvs.reserve(est_unique);
    out.colors.clear();    out.colors.reserve(est_unique);
    out.source_vertex_id.clear(); out.source_vertex_id.reserve(est_unique);
    if (!raw_skin.empty()) {
        out.skin_weights.clear();
        out.skin_weights.reserve(est_unique);
    }

    FBox bounds;
    for (size_t i = 0; i < num_vi; ++i) {
        int32_t vid = vi_to_vert[i];
        if (vid < 0 || static_cast<size_t>(vid) >= raw_positions.size()) vid = 0;
        const FVector3f pos = raw_positions[static_cast<size_t>(vid)];
        const FVector3f nrm = (i < vi_normals.size()) ? vi_normals[i] : FVector3f(0.f, 0.f, 1.f);
        const FVector2f uv  = (i < vi_uvs.size()) ? vi_uvs[i] : FVector2f(0.f, 0.f);
        FColor col = FColor::White;
        if (i < vi_colors.size()) {
            const auto& c = vi_colors[i];
            auto linearToSrgbByte = [](float v) -> uint8_t {
                float cl = std::clamp(v, 0.f, 1.f);
                return static_cast<uint8_t>(std::round(std::pow(cl, 1.0f / 2.2f) * 255.f));
            };
            col = FColor(
                linearToSrgbByte(c.X),
                linearToSrgbByte(c.Y),
                linearToSrgbByte(c.Z),
                static_cast<uint8_t>(std::clamp(std::round(c.W * 255.f), 0.f, 255.f)));
        }

        WeldKey wk{};
        wk.raw_vid = static_cast<uint32_t>(vid);
        wk.nx = static_cast<int16_t>(std::lrint(std::clamp(nrm.X, -1.f, 1.f) * 32767.f));
        wk.ny = static_cast<int16_t>(std::lrint(std::clamp(nrm.Y, -1.f, 1.f) * 32767.f));
        wk.nz = static_cast<int16_t>(std::lrint(std::clamp(nrm.Z, -1.f, 1.f) * 32767.f));
        wk.uq = static_cast<int32_t>(std::lrint(uv.X * 10000.f));
        wk.vq = static_cast<int32_t>(std::lrint(uv.Y * 10000.f));
        wk.rgba = col.DWColor();

        auto [it, inserted] = weld_map.emplace(wk, static_cast<uint32_t>(out.positions.size()));
        if (inserted) {
            out.positions.push_back(pos);
            out.normals.push_back(nrm);
            out.uvs.push_back(uv);
            out.colors.push_back(col);
            out.source_vertex_id.push_back(static_cast<uint32_t>(vid));
            if (!raw_skin.empty()) out.skin_weights.push_back(raw_skin[static_cast<size_t>(vid)]);
            bounds += FVector(pos);
        }
        vi_remap[i] = it->second;
    }
    out.bounds = bounds;

    // 3. Triangles -> VertexInstanceIndex (3 * num_tris int32s) remapped to welded vertices + PolygonGroupIndex
    size_t tri_end = (pos_pg > pos_tris) ? pos_pg : n;
    if (FindFStringToken(d, tri_end, pos_tris, "VertexInstanceIndex", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, tri_end, a_off, 4, cnt, ptr)) {
            out.indices.resize(cnt);
            std::memcpy(out.indices.data(), ptr, static_cast<size_t>(cnt) * 4);
            for (uint32_t& idx : out.indices) {
                idx = (idx < num_vi) ? vi_remap[idx] : 0u;
            }
            out.triangle_count = cnt / 3;
        }
    }
    if (FindFStringToken(d, tri_end, pos_tris, "PolygonGroupIndex", a_off)) {
        uint32_t cnt = 0; const uint8_t* ptr = nullptr;
        if (ReadMeshDescAttrChannel0(d, tri_end, a_off, 4, cnt, ptr)) {
            out.triangle_material_slot.resize(cnt);
            std::memcpy(out.triangle_material_slot.data(), ptr, static_cast<size_t>(cnt) * 4);
        }
    }

    // Bucket triangle indices by material slot into contiguous submesh ranges (zero extra memory!)
    out.sections.clear();
    if (out.triangle_count > 0 && out.indices.size() >= static_cast<size_t>(out.triangle_count) * 3) {
        if (out.triangle_material_slot.size() == out.triangle_count) {
            int32_t max_slot = 0;
            bool multi = false;
            int32_t first_slot = out.triangle_material_slot[0];
            for (uint32_t t = 0; t < out.triangle_count; ++t) {
                int32_t s = out.triangle_material_slot[t];
                if (s < 0) s = 0;
                if (s > max_slot) max_slot = s;
                if (s != first_slot) multi = true;
            }
            if (multi && max_slot < 256) {
                std::vector<uint32_t> slot_counts(static_cast<size_t>(max_slot + 1), 0u);
                for (uint32_t t = 0; t < out.triangle_count; ++t) {
                    int32_t s = std::clamp(out.triangle_material_slot[t], 0, max_slot);
                    slot_counts[static_cast<size_t>(s)]++;
                }
                std::vector<uint32_t> slot_write(static_cast<size_t>(max_slot + 1), 0u);
                uint32_t cursor = 0;
                for (int32_t s = 0; s <= max_slot; ++s) {
                    uint32_t tc = slot_counts[static_cast<size_t>(s)];
                    if (tc == 0) continue;
                    slot_write[static_cast<size_t>(s)] = cursor;
                    out.sections.push_back({static_cast<uint32_t>(s), cursor, tc * 3u});
                    cursor += tc * 3u;
                }
                std::vector<uint32_t> sorted_indices(out.indices.size());
                for (uint32_t t = 0; t < out.triangle_count; ++t) {
                    int32_t s = std::clamp(out.triangle_material_slot[t], 0, max_slot);
                    uint32_t dst = slot_write[static_cast<size_t>(s)];
                    sorted_indices[dst + 0] = out.indices[t * 3 + 0];
                    sorted_indices[dst + 1] = out.indices[t * 3 + 1];
                    sorted_indices[dst + 2] = out.indices[t * 3 + 2];
                    slot_write[static_cast<size_t>(s)] = dst + 3u;
                }
                out.indices = std::move(sorted_indices);
            } else {
                uint32_t s0 = static_cast<uint32_t>(std::max(0, first_slot));
                out.sections.push_back({s0, 0u, out.triangle_count * 3u});
            }
        } else {
            out.sections.push_back({0u, 0u, out.triangle_count * 3u});
        }
    }

    // 4. PolygonGroups -> ImportedMaterialSlotName
    if (pos_pg > 0 && FindFStringToken(d, n, pos_pg, "ImportedMaterialSlotName", a_off)) {
        // After FString: int32 type(6), int32 tuple(1), int32 num_elems, int32 num_channels(1), int32 1, int32 cnt, int32 cnt, then cnt FStrings
        BinReader pr(d, n, a_off);
        (void)pr.Read<int32_t>();
        (void)pr.Read<int32_t>();
        int32_t pg_cnt = pr.Read<int32_t>();
        (void)pr.Read<int32_t>();
        (void)pr.Read<int32_t>();
        (void)pr.Read<int32_t>();
        int32_t str_cnt = pr.Read<int32_t>();
        if (str_cnt > 0 && str_cnt <= 256 && str_cnt == pg_cnt) {
            for (int32_t i = 0; i < str_cnt; ++i) {
                out.material_slots.push_back(pr.ReadFString());
            }
        }
    }

    return !out.positions.empty() && !out.indices.empty();
}

// Parse FReferenceSkeleton (RawRefBoneInfo + RawRefBonePose)
static bool ParseReferenceSkeleton(BinReader& r, size_t end_off, const std::vector<std::string>& names,
                                   std::vector<ParsedBoneInfo>& out_bones) {
    if (r.Pos() + 4 > end_off) return false;
    int32_t bone_cnt = r.Read<int32_t>();
    if (bone_cnt <= 0 || bone_cnt > 4096) return false;
    out_bones.clear();
    out_bones.resize(static_cast<size_t>(bone_cnt));
    for (int32_t i = 0; i < bone_cnt; ++i) {
        std::string nm = r.ReadFName(names);
        int32_t parent = r.Read<int32_t>();
        std::string export_nm = r.ReadFString();
        if (!r.Ok()) return false;
        out_bones[static_cast<size_t>(i)].name = !nm.empty() ? nm : export_nm;
        out_bones[static_cast<size_t>(i)].parent_index = parent;
    }
    int32_t pose_cnt = r.Read<int32_t>();
    if (pose_cnt != bone_cnt) return false;
    // ooovio LWC FTransform: FQuat4d (32B) + FVector3d (24B) + FVector3d (24B) = 80B each
    // Or FQuat4f + FVector3f + FVector3f = 40B each; detect by checking remaining size & unit quat norm!
    size_t pos_before = r.Pos();
    bool try_double = (pos_before + static_cast<size_t>(pose_cnt) * 80 <= end_off);
    if (try_double) {
        double qx = r.Read<double>(), qy = r.Read<double>(), qz = r.Read<double>(), qw = r.Read<double>();
        double qlen = qx * qx + qy * qy + qz * qz + qw * qw;
        r.Seek(pos_before);
        if (std::isfinite(qlen) && qlen > 0.9 && qlen < 1.1) {
            for (int32_t i = 0; i < pose_cnt; ++i) {
                double rx = r.Read<double>(), ry = r.Read<double>(), rz = r.Read<double>(), rw = r.Read<double>();
                double tx = r.Read<double>(), ty = r.Read<double>(), tz = r.Read<double>();
                double sx = r.Read<double>(), sy = r.Read<double>(), sz = r.Read<double>();
                out_bones[static_cast<size_t>(i)].ref_pose = FTransform(FQuat(rx, ry, rz, rw), FVector(tx, ty, tz), FVector(sx, sy, sz));
            }
            return true;
        }
    }
    if (pos_before + static_cast<size_t>(pose_cnt) * 40 <= end_off) {
        r.Seek(pos_before);
        for (int32_t i = 0; i < pose_cnt; ++i) {
            float rx = r.Read<float>(), ry = r.Read<float>(), rz = r.Read<float>(), rw = r.Read<float>();
            float tx = r.Read<float>(), ty = r.Read<float>(), tz = r.Read<float>();
            float sx = r.Read<float>(), sy = r.Read<float>(), sz = r.Read<float>();
            out_bones[static_cast<size_t>(i)].ref_pose = FTransform(FQuat(rx, ry, rz, rw), FVector(tx, ty, tz), FVector(sx, sy, sz));
        }
        return true;
    }
    return true;
}

static bool ParseMorphTargetExport(const uint8_t* data, size_t size, const UAssetExport& exp,
                                   const std::vector<std::string>& names, int32_t pkg_ver,
                                   ParsedMorphTarget& out) {
    out.name = exp.object_name;
    size_t start = static_cast<size_t>(exp.serial_offset);
    size_t end = start + static_cast<size_t>(exp.serial_size);
    if (end > size) return false;
    BinReader r(data, size, start);
    std::vector<ParsedProp> props;
    ParseTaggedProperties(r, end, names, props, true, pkg_ver);

    // Post-props layout verified on SK_Maple.uasset:
    //   int32 bHasGuid(0), int32 strip/ver(0), int32 NumLODModels(1), int32 flags(0), int32 NumDeltas,
    //   followed by NumDeltas * 28 bytes (PositionDelta 12B, TangentZDelta 12B, uint32 SourceIdx 4B)
    // Scan within first 32 bytes after props for NumDeltas where remaining bytes fit NumDeltas * 28!
    size_t after_props = r.Pos();
    for (size_t probe = after_props; probe + 4 <= std::min(end, after_props + 40); probe += 2) {
        uint32_t cnt = 0;
        std::memcpy(&cnt, data + probe, 4);
        if (cnt > 0 && cnt < 2000000u) {
            size_t delta_bytes = static_cast<size_t>(cnt) * 28;
            if (probe + 4 + delta_bytes <= end && (end - (probe + 4 + delta_bytes)) <= 64) {
                out.deltas.resize(cnt);
                const uint8_t* p = data + probe + 4;
                for (uint32_t i = 0; i < cnt; ++i) {
                    ParsedMorphDelta md{};
                    std::memcpy(&md.position_delta, p, 12);
                    std::memcpy(&md.tangent_z_delta, p + 12, 12);
                    std::memcpy(&md.source_idx, p + 24, 4);
                    out.deltas[i] = md;
                    p += 28;
                }
                return true;
            }
        }
    }
    return false;
}

static std::string ResolvePackagePathToDisk(const std::string& raw_path, const char* ext);

static void ParseMaterialParams(const uint8_t* data, size_t size, size_t start, size_t end,
                                const ParsedUAsset& asset, ParsedMaterialData& out) {
    const int32_t pv = asset.package_format_version;
    BinReader r(data, size, start);
    std::vector<ParsedProp> props;
    if (!ParseTaggedProperties(r, end, asset.names, props, true, pv)) return;

    auto skipLegacyStructArrayHeader = [&](BinReader& ar, size_t arr_end) {
        if (pv < 1012 && ar.Pos() + 49 <= arr_end) {
            (void)ar.ReadFName(asset.names); // inner name
            (void)ar.ReadFName(asset.names); // "StructProperty"
            (void)ar.Read<int32_t>();        // total byte size
            (void)ar.Read<int32_t>();        // array idx
            (void)ar.ReadFName(asset.names); // struct type name
            ar.Skip(16);                     // struct guid
            uint8_t hg = ar.Read<uint8_t>();
            if (hg != 0) ar.Skip(16);
        }
    };

    for (const auto& prop : props) {
        if (prop.name == "Parent" && prop.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + prop.value_offset, 4);
            out.parent_asset_path = ResolvePackageIndexPath(idx, asset);
            } else if (prop.name == "BlendMode" && prop.size == 8) {
                BinReader br(data, size, prop.value_offset);
                std::string bm = br.ReadFName(asset.names);
                if (!bm.empty()) out.blend_mode = bm;
            } else if (prop.name == "BlendMode" && prop.size == 1) {
                uint8_t b = data[prop.value_offset];
                if (b == 1) out.blend_mode = "BLEND_Masked";
                else if (b == 2) out.blend_mode = "BLEND_Translucent";
                else if (b == 3) out.blend_mode = "BLEND_Additive";
            } else if (prop.name == "OpacityMaskClipValue" && prop.size == 4) {
                std::memcpy(&out.opacity_mask_clip, data + prop.value_offset, 4);
                out.has_opacity_mask_clip = true;
            } else if (prop.name == "BasePropertyOverrides" && prop.size >= 4) {
                BinReader bor(data, size, prop.value_offset);
                std::vector<ParsedProp> bprops;
                ParseTaggedProperties(bor, prop.value_offset + static_cast<size_t>(prop.size), asset.names, bprops, false, pv);
                bool ov_bm = false, ov_clip = false;
                std::string bm_val;
                float clip_val = 0.3333f;
                for (const auto& bp : bprops) {
                    if (bp.name == "bOverride_BlendMode") ov_bm = bp.bool_val;
                    else if (bp.name == "bOverride_OpacityMaskClipValue") ov_clip = bp.bool_val;
                    else if (bp.name == "BlendMode" && bp.size == 8) {
                        BinReader bmr(data, size, bp.value_offset);
                        bm_val = bmr.ReadFName(asset.names);
                    } else if (bp.name == "BlendMode" && bp.size == 1) {
                        uint8_t b = data[bp.value_offset];
                        if (b == 1) bm_val = "BLEND_Masked";
                        else if (b == 2) bm_val = "BLEND_Translucent";
                        else if (b == 3) bm_val = "BLEND_Additive";
                    } else if (bp.name == "OpacityMaskClipValue" && bp.size == 4) {
                        std::memcpy(&clip_val, data + bp.value_offset, 4);
                    }
                }
                if (!bm_val.empty() && (ov_bm || bm_val != "BLEND_Opaque")) out.blend_mode = bm_val;
                if (ov_clip) { out.opacity_mask_clip = clip_val; out.has_opacity_mask_clip = true; }
            } else if (prop.name == "ShadingModel" && prop.size == 8) {
                BinReader br(data, size, prop.value_offset);
                std::string sm = br.ReadFName(asset.names);
                if (sm == "MSM_Unlit") out.graph.shading_model = EMaterialShadingModel::Unlit;
                else if (sm == "MSM_Subsurface" || sm == "MSM_SubsurfaceProfile" || sm == "MSM_TwoSidedFoliage")
                    out.graph.shading_model = EMaterialShadingModel::Subsurface;
                else if (sm == "MSM_ClearCoat") out.graph.shading_model = EMaterialShadingModel::ClearCoat;
                else if (sm == "MSM_Hair") out.graph.shading_model = EMaterialShadingModel::HairStrand;
            } else if (prop.name == "ScalarParameterValues" && prop.size >= 4) {
            BinReader ar(data, size, prop.value_offset);
            int32_t cnt = ar.Read<int32_t>();
            size_t arr_end = prop.value_offset + static_cast<size_t>(prop.size);
            skipLegacyStructArrayHeader(ar, arr_end);
            for (int32_t i = 0; i < cnt && ar.Pos() < arr_end; ++i) {
                std::vector<ParsedProp> eprops;
                if (!ParseTaggedProperties(ar, arr_end, asset.names, eprops, false, pv)) break;
                std::string pname;
                float pval = 0.0f;
                for (const auto& ep : eprops) {
                    if (ep.name == "ParameterInfo") {
                        BinReader ir(data, size, ep.value_offset);
                        std::vector<ParsedProp> iprops;
                        ParseTaggedProperties(ir, ep.value_offset + static_cast<size_t>(ep.size), asset.names, iprops, false, pv);
                        for (const auto& ip : iprops) {
                            if (ip.name == "Name" && ip.size >= 8) {
                                BinReader nr(data, size, ip.value_offset);
                                pname = nr.ReadFName(asset.names);
                            }
                        }
                    } else if (ep.name == "ParameterValue" && ep.size == 4) {
                        std::memcpy(&pval, data + ep.value_offset, 4);
                    }
                }
                if (!pname.empty()) out.scalar_params[pname] = pval;
            }
        } else if (prop.name == "VectorParameterValues" && prop.size >= 4) {
            BinReader ar(data, size, prop.value_offset);
            int32_t cnt = ar.Read<int32_t>();
            size_t arr_end = prop.value_offset + static_cast<size_t>(prop.size);
            skipLegacyStructArrayHeader(ar, arr_end);
            for (int32_t i = 0; i < cnt && ar.Pos() < arr_end; ++i) {
                std::vector<ParsedProp> eprops;
                if (!ParseTaggedProperties(ar, arr_end, asset.names, eprops, false, pv)) break;
                std::string pname;
                FLinearColor pval = FLinearColor::White;
                for (const auto& ep : eprops) {
                    if (ep.name == "ParameterInfo") {
                        BinReader ir(data, size, ep.value_offset);
                        std::vector<ParsedProp> iprops;
                        ParseTaggedProperties(ir, ep.value_offset + static_cast<size_t>(ep.size), asset.names, iprops, false, pv);
                        for (const auto& ip : iprops) {
                            if (ip.name == "Name" && ip.size >= 8) {
                                BinReader nr(data, size, ip.value_offset);
                                pname = nr.ReadFName(asset.names);
                            }
                        }
                    } else if (ep.name == "ParameterValue" && ep.size == 16) {
                        std::memcpy(&pval, data + ep.value_offset, 16);
                    }
                }
                if (!pname.empty()) out.vector_params[pname] = pval;
            }
        } else if (prop.name == "TextureParameterValues" && prop.size >= 4) {
            BinReader ar(data, size, prop.value_offset);
            int32_t cnt = ar.Read<int32_t>();
            size_t arr_end = prop.value_offset + static_cast<size_t>(prop.size);
            skipLegacyStructArrayHeader(ar, arr_end);
            for (int32_t i = 0; i < cnt && ar.Pos() < arr_end; ++i) {
                std::vector<ParsedProp> eprops;
                if (!ParseTaggedProperties(ar, arr_end, asset.names, eprops, false, pv)) break;
                std::string pname, tpath;
                for (const auto& ep : eprops) {
                    if (ep.name == "ParameterInfo") {
                        BinReader ir(data, size, ep.value_offset);
                        std::vector<ParsedProp> iprops;
                        ParseTaggedProperties(ir, ep.value_offset + static_cast<size_t>(ep.size), asset.names, iprops, false, pv);
                        for (const auto& ip : iprops) {
                            if (ip.name == "Name" && ip.size >= 8) {
                                BinReader nr(data, size, ip.value_offset);
                                pname = nr.ReadFName(asset.names);
                            }
                        }
                    } else if (ep.name == "ParameterValue" && ep.size == 4) {
                        int32_t tidx = 0;
                        std::memcpy(&tidx, data + ep.value_offset, 4);
                        tpath = ResolvePackageIndexPath(tidx, asset);
                    }
                }
                if (!pname.empty() && !tpath.empty()) {
                    out.texture_params[pname] = tpath;
                    out.referenced_textures.push_back(tpath);
                }
            }
        }
    }

    if (!out.parent_asset_path.empty()) {
        std::string lp = out.parent_asset_path;
        for (char& ch : lp) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (out.blend_mode.empty()) {
            if (lp.find("mask") != std::string::npos) out.blend_mode = "BLEND_Masked";
            else if (lp.find("translucent") != std::string::npos) out.blend_mode = "BLEND_Translucent";
        }
        if (lp.find("interchangeassets/gltf") != std::string::npos) {
            out.scalar_params.emplace("MetallicFactor", 1.0f);
            out.scalar_params.emplace("RoughnessFactor", 1.0f);
        }
    }
    if (!out.has_opacity_mask_clip) {
        auto ac = out.scalar_params.find("OpacityMaskClipValue");
        if (ac == out.scalar_params.end()) ac = out.scalar_params.find("AlphaCutoff");
        if (ac == out.scalar_params.end()) ac = out.scalar_params.find("AlphaMaskClipValue");
        if (ac != out.scalar_params.end() && ac->second > 0.0f) {
            out.opacity_mask_clip = ac->second;
            out.has_opacity_mask_clip = true;
        }
    }

    // Extract MaterialInstanceConstant StaticSwitchParameters (UE5.0-5.9 StaticParametersRuntime / StaticParameters)
    if (out.is_instance && !asset.file_path.empty()) {
        bool has_sw_name = false;
        for (const auto& nm : asset.names) {
            if (nm == "StaticSwitchParameters" || nm == "StaticParametersRuntime") {
                has_sw_name = true;
                break;
            }
        }
        if (has_sw_name) {
            std::unordered_map<std::string, FReflectedPropValue> mi_props;
            if (ExtractUAssetObjectProperties(asset.file_path, mi_props, nullptr)) {
                auto harvestSwMap = [&](const std::unordered_map<std::string, FReflectedPropValue>& m) {
                    auto sit = m.find("StaticSwitchParameters");
                    if (sit == m.end() || sit->second.kind != EReflectedValueKind::Array) return;
                    for (const auto& elem : sit->second.array_val) {
                        if (elem.kind != EReflectedValueKind::Map) continue;
                        bool b_ovr = true;
                        if (auto oit = elem.map_val.find("bOverride"); oit != elem.map_val.end()) {
                            b_ovr = oit->second.bool_val;
                        }
                        if (!b_ovr) continue;
                        bool val = false;
                        if (auto vit = elem.map_val.find("Value"); vit != elem.map_val.end()) {
                            val = vit->second.bool_val;
                        }
                        std::string pname;
                        if (auto pit = elem.map_val.find("ParameterInfo"); pit != elem.map_val.end() &&
                            pit->second.kind == EReflectedValueKind::Map) {
                            if (auto nit = pit->second.map_val.find("Name"); nit != pit->second.map_val.end()) {
                                pname = nit->second.str_val;
                            }
                        }
                        if (!pname.empty()) {
                            out.static_switch_params[pname] = val;
                        }
                    }
                };
                if (auto it = mi_props.find("StaticParametersRuntime"); it != mi_props.end() &&
                    it->second.kind == EReflectedValueKind::Map) {
                    harvestSwMap(it->second.map_val);
                }
                if (auto it = mi_props.find("StaticParameters"); it != mi_props.end() &&
                    it->second.kind == EReflectedValueKind::Map) {
                    harvestSwMap(it->second.map_val);
                }
            }
        }
    }

    // Also harvest Texture2D imports directly for base Materials
    for (size_t i = 0; i < asset.imports.size(); ++i) {
        if (asset.imports[i].class_name == "Texture2D") {
            std::string tp = ResolvePackageIndexPath(-static_cast<int32_t>(i) - 1, asset);
            if (!tp.empty() && std::find(out.referenced_textures.begin(), out.referenced_textures.end(), tp) == out.referenced_textures.end()) {
                out.referenced_textures.push_back(tp);
            }
        }
    }

    // Parse MaterialExpression* exports into a real UMaterialGraph DAG for base Materials
    if (!out.is_instance) {
        struct ParsedPinRef {
            int32_t expr_index = 0;
            int32_t output_index = 0;
            uint8_t channel = 0; // 0=default/RGB, 1=R, 2=G, 3=B, 4=A
            bool use_constant = false;
            float constant_val = 0.0f;
        };

        auto extractExprPin = [&](const ParsedProp& pin_prop) -> ParsedPinRef {
            ParsedPinRef res{};
            if (pin_prop.size < 4) return res;
            BinReader pr(data, size, pin_prop.value_offset);
            std::vector<ParsedProp> sub;
            int32_t mask = 0, mr = 0, mg = 0, mb = 0, ma = 0, out_idx = 0;
            if (ParseTaggedProperties(pr, pin_prop.value_offset + static_cast<size_t>(pin_prop.size), asset.names, sub, false, pv) && !sub.empty()) {
                for (const auto& sp : sub) {
                    if (sp.name == "Expression" && sp.size == 4) {
                        std::memcpy(&res.expr_index, data + sp.value_offset, 4);
                    } else if (sp.name == "OutputIndex" && sp.size == 4) {
                        std::memcpy(&out_idx, data + sp.value_offset, 4);
                    } else if (sp.name == "Mask" && sp.size == 4) {
                        std::memcpy(&mask, data + sp.value_offset, 4);
                    } else if (sp.name == "MaskR" && sp.size == 4) {
                        std::memcpy(&mr, data + sp.value_offset, 4);
                    } else if (sp.name == "MaskG" && sp.size == 4) {
                        std::memcpy(&mg, data + sp.value_offset, 4);
                    } else if (sp.name == "MaskB" && sp.size == 4) {
                        std::memcpy(&mb, data + sp.value_offset, 4);
                    } else if (sp.name == "MaskA" && sp.size == 4) {
                        std::memcpy(&ma, data + sp.value_offset, 4);
                    } else if (sp.name == "UseConstant") {
                        res.use_constant = sp.bool_val;
                    } else if (sp.name == "Constant" && sp.size == 4) {
                        std::memcpy(&res.constant_val, data + sp.value_offset, 4);
                    }
                }
            }
            // Binary FExpressionInput struct layout (UE 5.x MaterialExpression pins = 36B, MaterialEditorOnlyData pins = 44/52/56B)
            if (res.expr_index == 0 && !res.use_constant && pin_prop.size >= 36 &&
                pin_prop.value_offset + static_cast<size_t>(pin_prop.size) <= size) {
                int32_t ints[9]{};
                std::memcpy(ints, data + pin_prop.value_offset, 36);
                if (ints[0] > 0 && static_cast<size_t>(ints[0]) <= asset.exports.size()) {
                    res.expr_index = ints[0];
                    out_idx = ints[1];
                    mask = ints[4];
                    mr = ints[5];
                    mg = ints[6];
                    mb = ints[7];
                    ma = ints[8];
                } else if (ints[0] == 0 && pin_prop.size >= 44) {
                    int32_t use_c = 0;
                    std::memcpy(&use_c, data + pin_prop.value_offset + 36, 4);
                    if (use_c == 1) {
                        res.use_constant = true;
                        std::memcpy(&res.constant_val, data + pin_prop.value_offset + 40, 4);
                    }
                }
            }
            if (mask != 0) {
                int active = (mr != 0 ? 1 : 0) + (mg != 0 ? 1 : 0) + (mb != 0 ? 1 : 0) + (ma != 0 ? 1 : 0);
                if (active == 1) {
                    if (mr != 0) res.channel = 1;
                    else if (mg != 0) res.channel = 2;
                    else if (mb != 0) res.channel = 3;
                    else if (ma != 0) res.channel = 4;
                }
            }
            res.output_index = out_idx;
            if (res.channel == 0 && out_idx >= 1 && out_idx <= 4) {
                res.channel = static_cast<uint8_t>(out_idx);
            }
            return res;
        };

        std::unordered_map<int32_t, Uuid7> export_to_node;
        std::unordered_map<int32_t, std::vector<Uuid7>> mf_call_outputs;
        struct MatAttrBundle {
            int32_t prev_expr = 0;
            std::unordered_map<std::string, ParsedPinRef> pins;
        };
        std::unordered_map<int32_t, MatAttrBundle> mat_attr_bundles;
        out.graph = UMaterialGraph{};
        out.graph.name = asset.primary_name.empty() ? "Material" : asset.primary_name;

        // Pass 1: allocate UUIDv7 node IDs for all MaterialExpression* exports
        // Pass 1b: build NamedRerouteDeclaration -> source input pin (preserving channel mask) & Usage -> Declaration redirect map
        std::unordered_map<int32_t, std::pair<int32_t, uint8_t>> reroute_redirect;
        for (size_t ei = 0; ei < asset.exports.size(); ++ei) {
            const auto& ex = asset.exports[ei];
            if (ex.class_name.rfind("MaterialExpression", 0) == 0) {
                export_to_node[static_cast<int32_t>(ei) + 1] = Uuid7::New();
                if (ex.class_name == "MaterialExpressionNamedRerouteDeclaration" ||
                    ex.class_name == "MaterialExpressionNamedRerouteUsage" ||
                    ex.class_name == "MaterialExpressionReroute") {
                    size_t es0 = static_cast<size_t>(ex.serial_offset);
                    size_t es1 = es0 + static_cast<size_t>(ex.serial_size);
                    if (es1 <= size) {
                        BinReader rr(data, size, es0);
                        std::vector<ParsedProp> rprops;
                        ParseTaggedProperties(rr, es1, asset.names, rprops, true, pv);
                        for (const auto& rp : rprops) {
                            if (rp.name == "Input") {
                                ParsedPinRef pin = extractExprPin(rp);
                                if (pin.expr_index > 0) {
                                    reroute_redirect[static_cast<int32_t>(ei) + 1] = {pin.expr_index, pin.channel};
                                }
                            } else if (rp.name == "Declaration" && rp.size == 4) {
                                int32_t decl_idx = 0;
                                std::memcpy(&decl_idx, data + rp.value_offset, 4);
                                if (decl_idx > 0) {
                                    reroute_redirect[static_cast<int32_t>(ei) + 1] = {decl_idx, 0u};
                                }
                            }
                        }
                    }
                }
            }
        }
        auto resolveRerouteCh = [&](int32_t idx, uint8_t& ch) -> int32_t {
            for (int hop = 0; hop < 8; ++hop) {
                auto it = reroute_redirect.find(idx);
                if (it == reroute_redirect.end() || it->second.first == idx) break;
                if (ch == 0u && it->second.second != 0u) ch = it->second.second;
                idx = it->second.first;
            }
            return idx;
        };
        auto resolveReroute = [&](int32_t idx) -> int32_t {
            uint8_t dummy = 0u;
            return resolveRerouteCh(idx, dummy);
        };

        if (!export_to_node.empty()) {
            bool has_vertex_color = false;
            bool has_custom_expr = false;
            bool has_lerp = false;
            static thread_local int s_mf_inline_depth = 0;

            // Pre-pass: gather TextureObject / TextureObjectParameter export paths so TextureSample can resolve TextureObject pin
            std::unordered_map<int32_t, std::string> tex_object_paths;
            for (size_t ei = 0; ei < asset.exports.size(); ++ei) {
                const auto& ex = asset.exports[ei];
                if (ex.class_name == "MaterialExpressionTextureObject" ||
                    ex.class_name == "MaterialExpressionTextureObjectParameter") {
                    size_t es0 = static_cast<size_t>(ex.serial_offset);
                    size_t es1 = es0 + static_cast<size_t>(ex.serial_size);
                    if (es1 <= size) {
                        BinReader tr(data, size, es0);
                        std::vector<ParsedProp> tprops;
                        ParseTaggedProperties(tr, es1, asset.names, tprops, true, pv);
                        for (const auto& tp : tprops) {
                            if (tp.name == "Texture" && tp.size == 4) {
                                int32_t tidx = 0;
                                std::memcpy(&tidx, data + tp.value_offset, 4);
                                std::string path = ResolvePackageIndexPath(tidx, asset);
                                if (!path.empty()) tex_object_paths[static_cast<int32_t>(ei) + 1] = std::move(path);
                            }
                        }
                    }
                }
            }

            // Pass 2: parse each expression node's kind, literals, parameters, and input pin links
            for (size_t ei = 0; ei < asset.exports.size(); ++ei) {
                int32_t exp_index = static_cast<int32_t>(ei) + 1;
                auto it = export_to_node.find(exp_index);
                if (it == export_to_node.end()) continue;
                const auto& ex = asset.exports[ei];
                size_t es0 = static_cast<size_t>(ex.serial_offset);
                size_t es1 = es0 + static_cast<size_t>(ex.serial_size);
                if (es1 > size) continue;

                FMaterialExprNode node;
                node.node_id = it->second;
                const std::string& cn = ex.class_name;
                if (cn == "MaterialExpressionVertexColor") has_vertex_color = true;
                else if (cn == "MaterialExpressionCustom") has_custom_expr = true;
                else if (cn == "MaterialExpressionLinearInterpolate") has_lerp = true;

                const bool is_const2 = (cn == "MaterialExpressionConstant2Vector");
                const bool is_func_input = (cn == "MaterialExpressionFunctionInput");
                const bool is_smoothstep = (cn == "MaterialExpressionSmoothStep");
                const bool is_static_switch = (cn == "MaterialExpressionStaticSwitchParameter" ||
                                               cn == "MaterialExpressionStaticSwitch");

                if (cn == "MaterialExpressionConstant") node.kind = EMaterialExprKind::Constant;
                else if (cn == "MaterialExpressionConstant2Vector" ||
                         cn == "MaterialExpressionConstant3Vector" ||
                         cn == "MaterialExpressionConstant4Vector") node.kind = EMaterialExprKind::Constant3;
                else if (cn == "MaterialExpressionScalarParameter") node.kind = EMaterialExprKind::ScalarParam;
                else if (cn == "MaterialExpressionVectorParameter") node.kind = EMaterialExprKind::VectorParam;
                else if (cn == "MaterialExpressionRuntimeVirtualTextureSample" ||
                         cn == "MaterialExpressionRuntimeVirtualTextureSampleParameter") node.kind = EMaterialExprKind::RuntimeVirtualTextureSample;
                else if (cn.find("TextureSample") != std::string::npos) node.kind = EMaterialExprKind::TextureSample;
                else if (cn == "MaterialExpressionVertexColor") node.kind = EMaterialExprKind::VertexColor;
                else if (cn == "MaterialExpressionTextureCoordinate") node.kind = EMaterialExprKind::TexCoord;
                else if (cn == "MaterialExpressionPanner") node.kind = EMaterialExprKind::Panner;
                else if (cn == "MaterialExpressionTime") node.kind = EMaterialExprKind::Time;
                else if (cn == "MaterialExpressionAdd") node.kind = EMaterialExprKind::Add;
                else if (cn == "MaterialExpressionSubtract") node.kind = EMaterialExprKind::Subtract;
                else if (cn == "MaterialExpressionMultiply") node.kind = EMaterialExprKind::Multiply;
                else if (cn == "MaterialExpressionDivide") node.kind = EMaterialExprKind::Divide;
                else if (cn == "MaterialExpressionLinearInterpolate") node.kind = EMaterialExprKind::Lerp;
                else if (cn == "MaterialExpressionPower") node.kind = EMaterialExprKind::Power;
                else if (cn == "MaterialExpressionClamp") node.kind = EMaterialExprKind::Clamp;
                else if (cn == "MaterialExpressionFresnel") node.kind = EMaterialExprKind::Fresnel;
                else if (cn == "MaterialExpressionDotProduct") node.kind = EMaterialExprKind::Dot;
                else if (cn == "MaterialExpressionNormalize") node.kind = EMaterialExprKind::Normalize;
                else if (cn == "MaterialExpressionWorldPosition") node.kind = EMaterialExprKind::WorldPosition;
                else if (cn == "MaterialExpressionComponentMask") node.kind = EMaterialExprKind::ComponentMask;
                else if (cn == "MaterialExpressionOneMinus") node.kind = EMaterialExprKind::OneMinus;
                else if (cn == "MaterialExpressionSaturate") node.kind = EMaterialExprKind::Saturate;
                else if (cn == "MaterialExpressionSine") node.kind = EMaterialExprKind::Sin;
                else if (cn == "MaterialExpressionCosine") node.kind = EMaterialExprKind::Cos;
                else if (cn == "MaterialExpressionAppendVector") node.kind = EMaterialExprKind::AppendVector;
                else if (cn == "MaterialExpressionCustom") node.kind = EMaterialExprKind::CustomCode;
                else if (cn == "MaterialExpressionCollectionParameter") node.kind = EMaterialExprKind::CollectionParameter;
                else if (cn == "MaterialExpressionAbs") node.kind = EMaterialExprKind::Abs;
                else if (cn == "MaterialExpressionFloor") node.kind = EMaterialExprKind::Floor;
                else if (cn == "MaterialExpressionFrac") node.kind = EMaterialExprKind::Frac;
                else if (cn == "MaterialExpressionCeil") node.kind = EMaterialExprKind::Ceil;
                else if (cn == "MaterialExpressionMin") node.kind = EMaterialExprKind::Min;
                else if (cn == "MaterialExpressionMax") node.kind = EMaterialExprKind::Max;
                else if (cn == "MaterialExpressionIf") node.kind = EMaterialExprKind::If;
                else if (cn == "MaterialExpressionDesaturation") node.kind = EMaterialExprKind::Desaturation;
                else if (cn == "MaterialExpressionRotator") node.kind = EMaterialExprKind::Rotator;
                else if (cn == "MaterialExpressionBumpOffset") node.kind = EMaterialExprKind::BumpOffset;
                else if (cn == "MaterialExpressionDepthFade") node.kind = EMaterialExprKind::DepthFade;
                else if (cn == "MaterialExpressionObjectPositionWS" || cn == "MaterialExpressionObjectPosition")
                    node.kind = EMaterialExprKind::ObjectPosition;
                else if (cn == "MaterialExpressionCameraPositionWS" || cn == "MaterialExpressionCameraPosition")
                    node.kind = EMaterialExprKind::CameraPosition;
                else if (cn == "MaterialExpressionVertexNormalWS") node.kind = EMaterialExprKind::VertexNormalWS;
                else if (cn == "MaterialExpressionPixelNormalWS") node.kind = EMaterialExprKind::PixelNormalWS;
                else if (is_static_switch) node.kind = EMaterialExprKind::StaticSwitchParam;
                else if (cn == "MaterialExpressionWorldAlignedTexture") node.kind = EMaterialExprKind::WorldAlignedTexture;
                else if (cn == "MaterialExpressionBlackBody") node.kind = EMaterialExprKind::BlackBody;
                else if (cn == "MaterialExpressionNoise") node.kind = EMaterialExprKind::Noise;
                else if (cn == "MaterialExpressionSphereMask") node.kind = EMaterialExprKind::SphereMask;
                else if (is_smoothstep) node.kind = EMaterialExprKind::SmoothStep;
                else if (cn == "MaterialExpressionCrossProduct") node.kind = EMaterialExprKind::Cross;
                else if (cn == "MaterialExpressionDistance") node.kind = EMaterialExprKind::Distance;
                else if (cn == "MaterialExpressionReflectionVectorWS") node.kind = EMaterialExprKind::Reflect;
                else if (cn == "MaterialExpressionTransform" ||
                         cn == "MaterialExpressionTransformPosition") node.kind = EMaterialExprKind::TransformVector;
                else if (cn == "MaterialExpressionSwitch" ||
                         cn == "MaterialExpressionFeatureLevelSwitch" ||
                         cn == "MaterialExpressionQualitySwitch" ||
                         cn == "MaterialExpressionShadingPathSwitch") node.kind = EMaterialExprKind::Switch;
                else if (cn == "MaterialExpressionLandscapeLayerBlend") node.kind = EMaterialExprKind::LandscapeLayerBlend;
                else if (cn == "MaterialExpressionPerInstanceRandom") node.kind = EMaterialExprKind::PerInstanceRandom;
                else if (cn == "MaterialExpressionVertexInterpolator") node.kind = EMaterialExprKind::VertexInterpolator;
                else if (cn == "MaterialExpressionConstantBiasScale") node.kind = EMaterialExprKind::ConstantBiasScale;
                else if (cn == "MaterialExpressionObjectBounds") node.kind = EMaterialExprKind::ObjectBounds;
                else if (cn == "MaterialExpressionRotateAboutAxis") node.kind = EMaterialExprKind::RotateAboutAxis;
                else if (cn == "MaterialExpressionActorPositionWS") node.kind = EMaterialExprKind::ObjectPosition;
                else if (cn == "MaterialExpressionPreSkinnedPosition") node.kind = EMaterialExprKind::WorldPosition;
                else if (cn == "MaterialExpressionTwoSidedSign" ||
                         cn == "MaterialExpressionPerInstanceFadeAmount") {
                    node.kind = EMaterialExprKind::Constant;
                    node.scalar_value = 1.0f;
                }
                else if (cn == "MaterialExpressionObjectRadius") {
                    node.kind = EMaterialExprKind::Constant;
                    node.scalar_value = 100.0f;
                }
                else if (cn == "MaterialExpressionStaticBool" ||
                         cn == "MaterialExpressionStaticBoolParameter") {
                    node.kind = EMaterialExprKind::Constant;
                }
                else if (cn == "MaterialExpressionMakeMaterialAttributes" ||
                         cn == "MaterialExpressionSetMaterialAttributes" ||
                         cn == "MaterialExpressionGetMaterialAttributes" ||
                         cn == "MaterialExpressionBreakMaterialAttributes" ||
                         cn == "MaterialExpressionBlendMaterialAttributes") node.kind = EMaterialExprKind::MaterialAttributesPass;
                else if (is_func_input) node.kind = EMaterialExprKind::Constant3;
                else node.kind = EMaterialExprKind::Constant;

                if (node.kind == EMaterialExprKind::Multiply || node.kind == EMaterialExprKind::Divide) {
                    node.scalar_value = 1.0f;
                    node.const_b = 1.0f;
                } else if (node.kind == EMaterialExprKind::Power) {
                    node.scalar_value = 2.0f;
                } else if (node.kind == EMaterialExprKind::Lerp) {
                    node.scalar_value = 0.5f;
                    node.const_a = 0.0f;
                    node.const_b = 1.0f;
                } else if (node.kind == EMaterialExprKind::Clamp || node.kind == EMaterialExprKind::SmoothStep) {
                    node.const_a = 0.0f;
                    node.const_b = 1.0f;
                } else if (node.kind == EMaterialExprKind::Rotator) {
                    node.const_a = 0.5f;
                    node.const_b = 0.5f;
                    node.scalar_value = 0.25f;
                } else if (node.kind == EMaterialExprKind::BumpOffset) {
                    node.const_a = 0.5f;
                    node.scalar_value = 0.05f;
                } else if (node.kind == EMaterialExprKind::DepthFade) {
                    node.const_a = 1.0f;
                    node.scalar_value = 100.0f;
                } else if (node.kind == EMaterialExprKind::SphereMask) {
                    node.const_a = 256.0f;
                    node.const_b = 0.0f;
                } else if (node.kind == EMaterialExprKind::ConstantBiasScale) {
                    node.const_a = 0.0f;
                    node.scalar_value = 1.0f;
                }

                BinReader er(data, size, es0);
                std::vector<ParsedProp> eprops;
                ParseTaggedProperties(er, es1, asset.names, eprops, true, pv);
                uint8_t mask = 0;
                bool has_mask_prop = false;
                std::string mf_path;
                std::string func_input_name;
                struct CallerFuncPin {
                    std::string name;
                    Uuid7 target_id;
                    int32_t expr_index = 0;
                    uint8_t channel = 0;
                    bool has_const = false;
                    float const_val = 0.0f;
                };
                std::vector<CallerFuncPin> mf_caller_inputs;

                for (const auto& ep : eprops) {
                    if ((is_static_switch || cn == "MaterialExpressionStaticBool" || cn == "MaterialExpressionStaticBoolParameter") &&
                        (ep.name == "DefaultValue" || ep.name == "Value") && ep.type.name == "BoolProperty") {
                        node.static_switch_default = ep.bool_val;
                        if (node.kind == EMaterialExprKind::Constant) node.scalar_value = ep.bool_val ? 1.0f : 0.0f;
                    } else if (ep.name == "Bias" && ep.size == 4 && ep.type.name != "BoolProperty") {
                        std::memcpy(&node.const_a, data + ep.value_offset, 4);
                    } else if (is_const2 && ep.name == "R" && ep.size == 4 && ep.type.name != "BoolProperty") {
                        std::memcpy(&node.vec3_value[0], data + ep.value_offset, 4);
                        node.scalar_value = node.vec3_value[0];
                    } else if (is_const2 && ep.name == "G" && ep.size == 4 && ep.type.name != "BoolProperty") {
                        std::memcpy(&node.vec3_value[1], data + ep.value_offset, 4);
                    } else if ((ep.name == "R" || ep.name == "DefaultValue" || ep.name == "ConstAlpha" ||
                                ep.name == "ConstExponent" || ep.name == "ConstB" || ep.name == "Speed" ||
                                ep.name == "HeightRatio" || ep.name == "FadeDistanceDefault" ||
                                ep.name == "Scale" || ep.name == "EqualsThreshold" || ep.name == "ConstValue") &&
                               ep.size == 4 && ep.type.name != "BoolProperty") {
                        float fv = 0.0f;
                        std::memcpy(&fv, data + ep.value_offset, 4);
                        if (ep.name == "ConstB") {
                            node.const_b = fv;
                            if (node.kind == EMaterialExprKind::Add || node.kind == EMaterialExprKind::Multiply ||
                                node.kind == EMaterialExprKind::Subtract || node.kind == EMaterialExprKind::Divide) {
                                node.scalar_value = fv;
                            }
                        } else {
                            node.scalar_value = fv;
                        }
                    } else if ((ep.name == "ConstA" || ep.name == "MinDefault" || ep.name == "ReferencePlane" ||
                                ep.name == "CenterX" || ep.name == "ConstMin" || ep.name == "OpacityDefault" ||
                                ep.name == "AttenuationRadius" || ep.name == "UTiling") && ep.size == 4) {
                        std::memcpy(&node.const_a, data + ep.value_offset, 4);
                    } else if ((ep.name == "MaxDefault" || ep.name == "CenterY" || ep.name == "ConstMax" ||
                                ep.name == "HardnessPercent" || ep.name == "VTiling") && ep.size == 4) {
                        float fv = 0.0f;
                        std::memcpy(&fv, data + ep.value_offset, 4);
                        if (ep.name == "HardnessPercent" && fv > 1.0f) fv *= 0.01f;
                        node.const_b = fv;
                    } else if (ep.name == "CoordinateIndex" && ep.size == 4) {
                        int32_t ci = 0;
                        std::memcpy(&ci, data + ep.value_offset, 4);
                        node.uv_index = ci;
                    } else if ((ep.name == "Constant" || ep.name == "DefaultValue" || ep.name == "PreviewValue") && ep.size >= 12) {
                        std::memcpy(node.vec3_value, data + ep.value_offset, 12);
                        node.scalar_value = node.vec3_value[0];
                    } else if (ep.name == "InputType" && ep.size == 8 && is_func_input) {
                        BinReader ir(data, size, ep.value_offset);
                        std::string itype = ir.ReadFName(asset.names);
                        if (itype == "FunctionInput_Scalar") node.kind = EMaterialExprKind::Constant;
                    } else if (ep.name == "InputName" && ep.size >= 8 && is_func_input) {
                        BinReader nr(data, size, ep.value_offset);
                        func_input_name = nr.ReadFName(asset.names);
                    } else if (ep.name == "Code" && ep.size >= 4) {
                        BinReader sr(data, size, ep.value_offset);
                        node.custom_code = sr.ReadFString();
                    } else if (cn == "MaterialExpressionCustom" && ep.name == "OutputType" && ep.size >= 1) {
                        if (ep.size == 1) {
                            uint8_t ot = data[ep.value_offset];
                            if (ot == 0) node.custom_output_type = 1;
                            else if (ot == 1) node.custom_output_type = 2;
                            else if (ot == 2) node.custom_output_type = 3;
                            else if (ot == 3) node.custom_output_type = 4;
                        } else if (ep.size >= 8) {
                            BinReader ordr(data, size, ep.value_offset);
                            std::string ot_name = ordr.ReadFName(asset.names);
                            if (ot_name.find("Float1") != std::string::npos) node.custom_output_type = 1;
                            else if (ot_name.find("Float2") != std::string::npos) node.custom_output_type = 2;
                            else if (ot_name.find("Float3") != std::string::npos) node.custom_output_type = 3;
                            else if (ot_name.find("Float4") != std::string::npos) node.custom_output_type = 4;
                        }
                    } else if (cn == "MaterialExpressionCustom" && ep.name == "Inputs" && ep.size >= 4) {
                        BinReader ar(data, size, ep.value_offset);
                        int32_t icnt = ar.Read<int32_t>();
                        size_t arr_end = ep.value_offset + static_cast<size_t>(ep.size);
                        for (int32_t ii = 0; ii < icnt && ii < 32 && ar.Pos() < arr_end; ++ii) {
                            std::vector<ParsedProp> iprops;
                            if (!ParseTaggedProperties(ar, arr_end, asset.names, iprops, false, pv)) break;
                            FCustomCodeInput cin;
                            for (const auto& ip : iprops) {
                                if (ip.name == "InputName" && ip.size >= 8) {
                                    BinReader nr(data, size, ip.value_offset);
                                    cin.name = nr.ReadFName(asset.names);
                                } else if (ip.name == "Input") {
                                    ParsedPinRef pin = extractExprPin(ip);
                                    uint8_t pch = pin.channel;
                                    auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                                    if (tit != export_to_node.end()) {
                                        cin.source_id = tit->second;
                                        cin.channel = pch;
                                    }
                                }
                            }
                            if (!cin.name.empty()) {
                                node.custom_inputs.push_back(std::move(cin));
                            }
                        }
                    } else if (ep.name == "ParameterName" && ep.size >= 8) {
                        BinReader nr(data, size, ep.value_offset);
                        node.param_name = nr.ReadFName(asset.names);
                        if (node.kind == EMaterialExprKind::TextureSample) {
                            node.texture_param_name = node.param_name;
                        }
                    } else if (ep.name == "SamplerType" && node.kind == EMaterialExprKind::TextureSample) {
                        if (ep.size >= 8) {
                            BinReader sr(data, size, ep.value_offset);
                            std::string st = sr.ReadFName(asset.names);
                            if (st.find("Normal") != std::string::npos ||
                                st.find("Linear") != std::string::npos ||
                                st.find("Mask") != std::string::npos ||
                                st.find("Grayscale") != std::string::npos ||
                                st.find("Alpha") != std::string::npos ||
                                st.find("Data") != std::string::npos) {
                                node.is_linear_texture = true;
                            }
                        } else if (ep.size == 1) {
                            const uint8_t sv = data[ep.value_offset];
                            // UE EMaterialSamplerType: 1=Grayscale, 2=Alpha, 3=Normal, 4=Masks, 5=DistanceFieldFont, 6=LinearColor, 7=LinearGrayscale, 12=Data
                            if (sv == 1u || sv == 2u || sv == 3u || sv == 4u || sv == 6u || sv == 7u || sv == 12u) {
                                node.is_linear_texture = true;
                            }
                        }
                    } else if (ep.name == "Texture" && ep.size == 4) {
                        int32_t tidx = 0;
                        std::memcpy(&tidx, data + ep.value_offset, 4);
                        std::string tp = ResolvePackageIndexPath(tidx, asset);
                        if (!tp.empty()) node.texture_path = std::move(tp);
                    } else if (ep.name == "TextureObject") {
                        ParsedPinRef pin = extractExprPin(ep);
                        auto toit = tex_object_paths.find(resolveReroute(pin.expr_index));
                        if (toit != tex_object_paths.end() && node.texture_path.empty()) {
                            node.texture_path = toit->second;
                        }
                    } else if (ep.name == "Collection" && ep.size == 4) {
                        int32_t cidx = 0;
                        std::memcpy(&cidx, data + ep.value_offset, 4);
                        std::string cp = ResolvePackageIndexPath(cidx, asset);
                        if (!cp.empty()) {
                            auto dot = cp.rfind('.');
                            auto sl = cp.rfind('/');
                            if (dot != std::string::npos && (sl == std::string::npos || dot > sl)) cp.resize(dot);
                            node.collection_path = cp;
                            Uuid7 cid = MaterialParameterCollectionRegistry::Get().FindByPath(cp);
                            if (cid.IsNil() && cp.rfind("/Game/", 0) == 0) {
                                std::string mpc_disk = ResolvePackagePathToDisk(cp, ".uasset");
                                if (!mpc_disk.empty()) {
                                    ParsedUAsset mpc_parsed;
                                    if (LoadUAssetFile(mpc_disk, mpc_parsed, true, nullptr) && mpc_parsed.has_mpc) {
                                        cid = MaterialParameterCollectionRegistry::Get().FindByPath(cp);
                                    }
                                }
                            }
                            if (cid.IsValid()) node.collection_id = cid;
                        }
                    } else if (ep.name == "MaterialFunction" && ep.size == 4) {
                        int32_t mfidx = 0;
                        std::memcpy(&mfidx, data + ep.value_offset, 4);
                        mf_path = ResolvePackageIndexPath(mfidx, asset);
                    } else if (ep.name == "FunctionInputs" && ep.size >= 4) {
                        BinReader ar(data, size, ep.value_offset);
                        int32_t fcnt = ar.Read<int32_t>();
                        size_t arr_end = ep.value_offset + static_cast<size_t>(ep.size);
                        for (int32_t fi = 0; fi < fcnt && fi < 32 && ar.Pos() < arr_end; ++fi) {
                            std::vector<ParsedProp> fiprops;
                            if (!ParseTaggedProperties(ar, arr_end, asset.names, fiprops, false, pv)) break;
                            CallerFuncPin cpin;
                            for (const auto& fip : fiprops) {
                                if (fip.name == "Input") {
                                    ParsedPinRef pin = extractExprPin(fip);
                                    uint8_t pch = pin.channel;
                                    const int32_t resolved_idx = resolveRerouteCh(pin.expr_index, pch);
                                    auto tit = export_to_node.find(resolved_idx);
                                    if (tit != export_to_node.end()) {
                                        cpin.target_id = tit->second;
                                        cpin.expr_index = resolved_idx;
                                        cpin.channel = pch;
                                    } else if (pin.use_constant) {
                                        cpin.has_const = true;
                                        cpin.const_val = pin.constant_val;
                                    }
                                } else if (fip.name == "ExpressionInput" && fip.size == 4) {
                                    int32_t eidx = 0;
                                    std::memcpy(&eidx, data + fip.value_offset, 4);
                                    if (eidx < 0 && static_cast<size_t>(-eidx - 1) < asset.imports.size()) {
                                        cpin.name = asset.imports[static_cast<size_t>(-eidx - 1)].object_name;
                                    }
                                }
                            }
                            mf_caller_inputs.push_back(std::move(cpin));
                        }
                    } else if (ep.name == "SpeedX" && ep.size == 4) {
                        std::memcpy(&node.vec3_value[0], data + ep.value_offset, 4);
                    } else if (ep.name == "SpeedY" && ep.size == 4) {
                        std::memcpy(&node.vec3_value[1], data + ep.value_offset, 4);
                    } else if (is_smoothstep && ep.name == "Min") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) { node.input_a = tit->second; node.input_a_channel = pch; }
                    } else if (is_smoothstep && ep.name == "Max") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) { node.input_b = tit->second; node.input_b_channel = pch; }
                    } else if (is_smoothstep && ep.name == "Value") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) { node.input_c = tit->second; node.input_c_channel = pch; }
                    } else if (ep.name == "A" || ep.name == "True" || ep.name == "Input" || ep.name == "Base" ||
                               ep.name == "Coordinates" || ep.name == "Coordinate" || ep.name == "VectorInput" ||
                               ep.name == "InOpacity" || ep.name == "Temp" ||
                               (cn != "MaterialExpressionRotateAboutAxis" && ep.name == "Position") ||
                               ep.name == "NormalizedRotationAxis" || ep.name == "MaterialAttributes" ||
                               ep.name == "TextureSize" || ep.name == "CustomWorldNormal" || ep.name == "Default" ||
                               ep.name == "Preview") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) {
                            node.input_a = tit->second;
                            node.input_a_channel = pch;
                        }
                    } else if (ep.name == "B" || ep.name == "False" || ep.name == "Exponent" || ep.name == "Time" ||
                               ep.name == "Min" || ep.name == "Fraction" || ep.name == "Height" ||
                               ep.name == "RotationAngle" ||
                               ep.name == "FadeDistance" || ep.name == "WorldPosition") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) {
                            node.input_b = tit->second;
                            node.input_b_channel = pch;
                        }
                    } else if (ep.name == "Alpha" || ep.name == "Max" || ep.name == "Speed" ||
                               ep.name == "AGreaterThanB" || ep.name == "HeightRatioInput" ||
                               ep.name == "PivotPoint" ||
                               ep.name == "Radius" || ep.name == "WorldNormal" || ep.name == "SwitchValue") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) {
                            node.input_c = tit->second;
                            node.input_c_channel = pch;
                        }
                    } else if (ep.name == "AEqualsB" || (cn == "MaterialExpressionRotateAboutAxis" && ep.name == "Position")) {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) {
                            node.input_d = tit->second;
                            node.input_d_channel = pch;
                        }
                    } else if (ep.name == "ALessThanB") {
                        ParsedPinRef pin = extractExprPin(ep);
                        uint8_t pch = pin.channel;
                        auto tit = export_to_node.find(resolveRerouteCh(pin.expr_index, pch));
                        if (tit != export_to_node.end()) {
                            node.input_e = tit->second;
                            node.input_e_channel = pch;
                        }
                    } else if (ep.name == "R" && ep.type.name == "BoolProperty") {
                        has_mask_prop = true;
                        if (ep.bool_val) mask |= 1u;
                    } else if (ep.name == "G" && ep.type.name == "BoolProperty") {
                        has_mask_prop = true;
                        if (ep.bool_val) mask |= 2u;
                    } else if (ep.name == "B" && ep.type.name == "BoolProperty") {
                        has_mask_prop = true;
                        if (ep.bool_val) mask |= 4u;
                    }
                }

                if (is_func_input) {
                    node.param_name = "__FuncInput:" + (func_input_name.empty() ? ex.object_name : func_input_name);
                }

                // Record MaterialAttributes pins for SetMaterialAttributes / MakeMaterialAttributes / BlendMaterialAttributes
                if (cn == "MaterialExpressionMakeMaterialAttributes" ||
                    cn == "MaterialExpressionSetMaterialAttributes" ||
                    cn == "MaterialExpressionBlendMaterialAttributes") {
                    MatAttrBundle bundle{};
                    std::vector<ParsedPinRef> set_inputs;
                    std::vector<std::string> set_attr_names;
                    // Standard UE EMaterialProperty GUIDs (A,B,C,D little-endian uint32s)
                    auto guidToAttrName = [](const uint8_t g[16]) -> std::string {
                        uint32_t u[4];
                        std::memcpy(u, g, 16);
                        if (u[0] == 0x69B8DAA3u && u[1] == 0x454A4F3Eu) return "BaseColor";
                        if (u[0] == 0x69B8DAA3u && u[1] == 0x454A4F3Fu) return "Metallic";
                        if (u[0] == 0xD1DD967Cu && u[1] == 0x44A2B26Eu) return "Roughness";
                        if (u[0] == 0x0FA2821Au && u[1] == 0x4B0C8B69u) return "Normal";
                        if (u[0] == 0x0AC97EC3u && u[1] == 0x4679A3B2u) return "WorldPositionOffset";
                        if (u[0] == 0xB769B54Du && u[1] == 0x4B59827Eu) return "EmissiveColor";
                        if (u[0] == 0xA91219B5u && u[1] == 0x47E2B86Cu) return "Opacity";
                        if (u[0] == 0x9E50E810u && u[1] == 0x4D7D8D6Cu) return "OpacityMask";
                        if (u[0] == 0x55586C11u && u[1] == 0x494497B3u) return "AmbientOcclusion";
                        if (u[0] == 0x9E50E810u && u[1] == 0x4D7D8D6Du) return "Specular";
                        return {};
                    };
                    for (const auto& ep : eprops) {
                        if (ep.name == "BaseColor" || ep.name == "Roughness" || ep.name == "Metallic" ||
                            ep.name == "Normal" || ep.name == "EmissiveColor" || ep.name == "Opacity" ||
                            ep.name == "OpacityMask" || ep.name == "WorldPositionOffset" ||
                            ep.name == "AmbientOcclusion" || ep.name == "Specular") {
                            ParsedPinRef pin = extractExprPin(ep);
                            if (pin.expr_index > 0 || pin.use_constant) bundle.pins[ep.name] = pin;
                        } else if (ep.name == "A" && cn == "MaterialExpressionBlendMaterialAttributes") {
                            ParsedPinRef pin = extractExprPin(ep);
                            if (pin.expr_index > 0) bundle.prev_expr = resolveReroute(pin.expr_index);
                        } else if (ep.name == "Inputs" && ep.size >= 4 && cn == "MaterialExpressionSetMaterialAttributes") {
                            BinReader ar(data, size, ep.value_offset);
                            int32_t icnt = ar.Read<int32_t>();
                            size_t arr_end = ep.value_offset + static_cast<size_t>(ep.size);
                            for (int32_t ii = 0; ii < icnt && ii < 24 && ar.Pos() < arr_end; ++ii) {
                                size_t elem_start = ar.Pos();
                                std::vector<ParsedProp> dummy;
                                if (!ParseTaggedProperties(ar, arr_end, asset.names, dummy, false, pv)) break;
                                ParsedProp synth{};
                                synth.value_offset = elem_start;
                                synth.size = static_cast<int32_t>(ar.Pos() - elem_start);
                                set_inputs.push_back(extractExprPin(synth));
                            }
                        } else if (ep.name == "AttributeSetTypes" && ep.size >= 4 && cn == "MaterialExpressionSetMaterialAttributes") {
                            BinReader ar(data, size, ep.value_offset);
                            int32_t gcnt = ar.Read<int32_t>();
                            for (int32_t gi = 0; gi < gcnt && gi < 24 && ar.Pos() + 16 <= ep.value_offset + static_cast<size_t>(ep.size); ++gi) {
                                uint8_t gb[16];
                                ar.ReadBytes(gb, 16);
                                set_attr_names.push_back(guidToAttrName(gb));
                            }
                        }
                    }
                    if (!set_inputs.empty()) {
                        if (set_inputs[0].expr_index > 0) bundle.prev_expr = resolveReroute(set_inputs[0].expr_index);
                        for (size_t si = 0; si < set_attr_names.size() && (si + 1) < set_inputs.size(); ++si) {
                            if (!set_attr_names[si].empty() && (set_inputs[si + 1].expr_index > 0 || set_inputs[si + 1].use_constant)) {
                                bundle.pins[set_attr_names[si]] = set_inputs[si + 1];
                            }
                        }
                    }
                    if (bundle.prev_expr > 0 || !bundle.pins.empty()) {
                        mat_attr_bundles[exp_index] = std::move(bundle);
                    }
                }

                // Inline MaterialExpressionMaterialFunctionCall (built-in engine functions + recursive /Game/ MaterialFunction assets)
                if (cn == "MaterialExpressionMaterialFunctionCall" && !mf_path.empty()) {
                    if (mf_path.find("ScaleUVsByCenter") != std::string::npos) {
                        node.kind = EMaterialExprKind::TexCoord;
                    } else if (mf_path.find("BreakOutFloat2Components") != std::string::npos) {
                        node.kind = EMaterialExprKind::ComponentMask;
                        node.mask_bits = 1u;
                    } else if (mf_path.find("CheapContrast") != std::string::npos) {
                        node.kind = EMaterialExprKind::Saturate;
                    } else if (mf_path.find("BlendAngleCorrectedNormals") != std::string::npos) {
                        node.kind = EMaterialExprKind::Normalize;
                    } else if (mf_path.find("HueShift") != std::string::npos) {
                        Uuid7 tex_id;
                        uint8_t tex_ch = 0;
                        Uuid7 shift_id;
                        uint8_t shift_ch = 0;
                        float shift_const = 0.0f;
                        for (const auto& cpin : mf_caller_inputs) {
                            std::string ln = cpin.name;
                            for (char& c : ln) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                            std::string ecn;
                            if (cpin.expr_index > 0 && static_cast<size_t>(cpin.expr_index) <= asset.exports.size()) {
                                ecn = asset.exports[static_cast<size_t>(cpin.expr_index - 1)].class_name;
                            }
                            const bool is_color_kind =
                                ecn.find("TextureSample") != std::string::npos ||
                                ecn.find("VectorParameter") != std::string::npos ||
                                ecn.find("Constant3") != std::string::npos ||
                                ecn.find("Constant4") != std::string::npos ||
                                ecn.find("VertexColor") != std::string::npos ||
                                ecn.find("LinearInterpolate") != std::string::npos;
                            const bool is_scalar_kind =
                                ecn.find("ScalarParameter") != std::string::npos ||
                                ecn == "MaterialExpressionConstant";
                            if (ln.find("texture") != std::string::npos || ln.find("color") != std::string::npos ||
                                (ln.empty() && is_color_kind)) {
                                if (tex_id.IsNil() && cpin.target_id.IsValid()) {
                                    tex_id = cpin.target_id;
                                    tex_ch = cpin.channel;
                                }
                            } else if (ln.find("hue") != std::string::npos || ln.find("shift") != std::string::npos ||
                                       (ln.empty() && is_scalar_kind)) {
                                if (shift_id.IsNil()) {
                                    shift_id = cpin.target_id;
                                    shift_ch = cpin.channel;
                                    if (cpin.has_const) shift_const = cpin.const_val;
                                }
                            }
                        }
                        // UE HueShift FunctionInputs canonical order: [0]=Hue Shift Percentage (S), [1]=Texture (V3)
                        if (tex_id.IsNil() && mf_caller_inputs.size() >= 2u) {
                            if (mf_caller_inputs[1].target_id.IsValid()) {
                                tex_id = mf_caller_inputs[1].target_id;
                                tex_ch = mf_caller_inputs[1].channel;
                            }
                            if (shift_id.IsNil()) {
                                shift_id = mf_caller_inputs[0].target_id;
                                shift_ch = mf_caller_inputs[0].channel;
                                if (mf_caller_inputs[0].has_const) shift_const = mf_caller_inputs[0].const_val;
                            }
                        }
                        if (tex_id.IsNil()) {
                            for (const auto& cpin : mf_caller_inputs) {
                                if (cpin.target_id.IsValid() && cpin.target_id != shift_id) {
                                    tex_id = cpin.target_id;
                                    tex_ch = cpin.channel;
                                    break;
                                }
                            }
                        }
                        if (tex_id.IsValid()) {
                            node.kind = EMaterialExprKind::CustomCode;
                            node.custom_output_type = 3;
                            node.input_a = tex_id;
                            node.input_a_channel = tex_ch;
                            if (shift_id.IsValid()) {
                                node.input_b = shift_id;
                                node.input_b_channel = shift_ch;
                            } else if (std::fabs(shift_const) > 1e-5f) {
                                FMaterialExprNode cnode;
                                cnode.kind = EMaterialExprKind::Constant;
                                cnode.scalar_value = shift_const;
                                node.input_b = out.graph.AddNode(std::move(cnode));
                            }
                            node.custom_code =
                                "float ang = B.x * 6.2831853f; float cs = cos(ang); float sn = sin(ang); "
                                "float3 ax = float3(0.57735027f); "
                                "return max(A * cs + cross(ax, A) * sn + ax * dot(ax, A) * (1.0f - cs), float3(0.0f));";
                        }
                    } else if (mf_path.find("SimpleGrassWind") != std::string::npos) {
                        node.kind = EMaterialExprKind::CustomCode;
                        node.custom_output_type = 3;
                        node.custom_code =
                            "float w = sin(Time * 2.2f + UV.x * 6.28f) * 0.04f; "
                            "return float3(w, w * 0.6f, 0.0f);";
                    } else if (mf_path.find("FuzzyShading") != std::string::npos) {
                        node.kind = EMaterialExprKind::Fresnel;
                        node.scalar_value = 3.0f;
                    } else if (mf_path.find("WorldAlignedBlend") != std::string::npos) {
                        node.kind = EMaterialExprKind::Saturate;
                        if (!mf_caller_inputs.empty() && mf_caller_inputs[0].target_id.IsValid()) {
                            node.input_a = mf_caller_inputs[0].target_id;
                            node.input_a_channel = mf_caller_inputs[0].channel;
                        }
                    } else if (mf_path.find("Blend_Overlay") != std::string::npos ||
                               mf_path.find("Blend_SoftLight") != std::string::npos) {
                        node.kind = EMaterialExprKind::Lerp;
                        node.scalar_value = 0.5f;
                        if (mf_caller_inputs.size() >= 1u && mf_caller_inputs[0].target_id.IsValid()) {
                            node.input_a = mf_caller_inputs[0].target_id;
                            node.input_a_channel = mf_caller_inputs[0].channel;
                        }
                        if (mf_caller_inputs.size() >= 2u && mf_caller_inputs[1].target_id.IsValid()) {
                            node.input_b = mf_caller_inputs[1].target_id;
                            node.input_b_channel = mf_caller_inputs[1].channel;
                        }
                    } else if (mf_path.find("LinearGradient") != std::string::npos) {
                        node.kind = EMaterialExprKind::TexCoord;
                    } else if (mf_path.find("Contrast") != std::string::npos ||
                               mf_path.find("3PointLevels") != std::string::npos) {
                        node.kind = EMaterialExprKind::Saturate;
                        if (!mf_caller_inputs.empty() && mf_caller_inputs[0].target_id.IsValid()) {
                            node.input_a = mf_caller_inputs[0].target_id;
                            node.input_a_channel = mf_caller_inputs[0].channel;
                        }
                    } else if ((mf_path.rfind("/Game/", 0) == 0 || (mf_path.size() > 2 && mf_path[0] == '/' && mf_path.rfind("/Engine/", 0) != 0 && mf_path.rfind("/Script/", 0) != 0)) && s_mf_inline_depth < 8) {
                        std::string mf_disk = ResolvePackagePathToDisk(mf_path, ".uasset");
                        if (!mf_disk.empty()) {
                            s_mf_inline_depth++;
                            ParsedUAsset mf_parsed;
                            if (LoadUAssetFile(mf_disk, mf_parsed, true, nullptr) &&
                                !mf_parsed.material.graph.nodes.empty() &&
                                (!mf_parsed.material.graph.BaseColor.IsNil() || !mf_parsed.material.graph.FunctionOutputs.empty())) {
                                Uuid7 primary_out = !mf_parsed.material.graph.FunctionOutputs.empty()
                                    ? mf_parsed.material.graph.FunctionOutputs[0].second
                                    : mf_parsed.material.graph.BaseColor;
                                // Map FunctionInput nodes in the MaterialFunction to caller's FunctionInputs pins
                                std::unordered_map<Uuid7, std::pair<Uuid7, uint8_t>> func_input_bindings;
                                size_t func_input_ordinal = 0;
                                for (const auto& fn : mf_parsed.material.graph.nodes) {
                                    if (fn.param_name.rfind("__FuncInput:", 0) == 0) {
                                        std::string in_name = fn.param_name.substr(12);
                                        const CallerFuncPin* matched = nullptr;
                                        for (const auto& cpin : mf_caller_inputs) {
                                            if (!cpin.name.empty() && cpin.name == in_name) {
                                                matched = &cpin;
                                                break;
                                            }
                                        }
                                        if (!matched && func_input_ordinal < mf_caller_inputs.size()) {
                                            matched = &mf_caller_inputs[func_input_ordinal];
                                        }
                                        func_input_ordinal++;
                                        if (matched) {
                                            if (matched->target_id.IsValid()) {
                                                func_input_bindings[fn.node_id] = {matched->target_id, matched->channel};
                                            } else if (matched->has_const) {
                                                FMaterialExprNode cnode;
                                                cnode.kind = EMaterialExprKind::Constant;
                                                cnode.scalar_value = matched->const_val;
                                                Uuid7 cid = out.graph.AddNode(std::move(cnode));
                                                func_input_bindings[fn.node_id] = {cid, 0};
                                            }
                                        }
                                    }
                                }

                                std::unordered_map<Uuid7, Uuid7> id_remap;
                                for (const auto& fn : mf_parsed.material.graph.nodes) {
                                    id_remap[fn.node_id] = (fn.node_id == primary_out)
                                        ? node.node_id : Uuid7::New();
                                }

                                auto remapInput = [&](Uuid7& in_id, uint8_t& in_ch) {
                                    if (in_id.IsNil()) return;
                                    auto fbit = func_input_bindings.find(in_id);
                                    if (fbit != func_input_bindings.end()) {
                                        in_id = fbit->second.first;
                                        if (in_ch == 0) in_ch = fbit->second.second;
                                    } else {
                                        auto rit = id_remap.find(in_id);
                                        if (rit != id_remap.end()) in_id = rit->second;
                                    }
                                };

                                for (auto fn : mf_parsed.material.graph.nodes) {
                                    if (func_input_bindings.count(fn.node_id) && fn.node_id != primary_out) {
                                        continue; // replaced by caller's wired pin
                                    }
                                    Uuid7 new_id = id_remap[fn.node_id];
                                    fn.node_id = new_id;
                                    remapInput(fn.input_a, fn.input_a_channel);
                                    remapInput(fn.input_b, fn.input_b_channel);
                                    remapInput(fn.input_c, fn.input_c_channel);
                                    remapInput(fn.input_d, fn.input_d_channel);
                                    remapInput(fn.input_e, fn.input_e_channel);
                                    if (new_id == node.node_id) {
                                        node = std::move(fn);
                                    } else {
                                        out.graph.AddNode(std::move(fn));
                                    }
                                }

                                // Record all remapped multi-output pins for downstream OutputIndex resolution
                                if (!mf_parsed.material.graph.FunctionOutputs.empty()) {
                                    std::vector<Uuid7> outs;
                                    outs.reserve(mf_parsed.material.graph.FunctionOutputs.size());
                                    for (const auto& [oname, oid] : mf_parsed.material.graph.FunctionOutputs) {
                                        auto rit = id_remap.find(oid);
                                        outs.push_back(rit != id_remap.end() ? rit->second : node.node_id);
                                    }
                                    mf_call_outputs[exp_index] = std::move(outs);
                                }

                                // Propagate parameters and referenced textures from the inlined MaterialFunction
                                for (const auto& [k, v] : mf_parsed.material.scalar_params) {
                                    out.scalar_params.emplace(k, v);
                                }
                                for (const auto& [k, v] : mf_parsed.material.vector_params) {
                                    out.vector_params.emplace(k, v);
                                }
                                for (const auto& tp : mf_parsed.material.referenced_textures) {
                                    if (std::find(out.referenced_textures.begin(), out.referenced_textures.end(), tp) ==
                                        out.referenced_textures.end()) {
                                        out.referenced_textures.push_back(tp);
                                    }
                                }
                            }
                            s_mf_inline_depth--;
                        }
                    }
                }

                if (has_mask_prop && mask != 0) node.mask_bits = mask;
                if (!node.param_name.empty()) {
                    if (node.kind == EMaterialExprKind::ScalarParam) {
                        out.scalar_params.emplace(node.param_name, node.scalar_value);
                    } else if (node.kind == EMaterialExprKind::VectorParam) {
                        out.vector_params.emplace(node.param_name,
                            FLinearColor(node.vec3_value[0], node.vec3_value[1], node.vec3_value[2], 1.f));
                    }
                }
                if (node.kind == EMaterialExprKind::TextureSample && !node.is_linear_texture) {
                    auto isLinearTexHint = [](const std::string& raw) -> bool {
                        std::string s = raw;
                        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        auto dot = s.rfind('.');
                        auto sl = s.rfind('/');
                        if (dot != std::string::npos && (sl == std::string::npos || dot > sl)) s.resize(dot);
                        auto endsW = [&](const char* suf) {
                            size_t n = std::strlen(suf);
                            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
                        };
                        return s.find("normal") != std::string::npos || s.find("rough") != std::string::npos ||
                               s.find("mask") != std::string::npos || s.find("mra") != std::string::npos ||
                               s.find("orm") != std::string::npos || endsW("_n") || endsW("_bn") ||
                               endsW("_r") || endsW("_rm") || endsW("_m");
                    };
                    if (isLinearTexHint(node.texture_param_name) || isLinearTexHint(node.texture_path)) {
                        node.is_linear_texture = true;
                    }
                }
                if (node.param_name.empty()) node.param_name = ex.object_name;
                out.graph.AddNode(std::move(node));
            }

            // Pass 3: wire root pins from Material export, MaterialEditorOnlyData export (UE 5.x),
            // MaterialAttributes chains, and MaterialExpressionFunctionOutput (multi-output MaterialFunctions)
            auto assignRootPin = [&](const std::string& pname, const ParsedPinRef& pin) {
                Uuid7 target_id;
                uint8_t eff_ch = pin.channel;
                int32_t ridx = resolveRerouteCh(pin.expr_index, eff_ch);
                auto mfo_it = mf_call_outputs.find(ridx);
                if (mfo_it != mf_call_outputs.end() && !mfo_it->second.empty() &&
                    pin.output_index >= 0 && static_cast<size_t>(pin.output_index) < mfo_it->second.size()) {
                    target_id = mfo_it->second[static_cast<size_t>(pin.output_index)];
                    if (mfo_it->second.size() > 1u) eff_ch = 0; // OutputIndex selects function output, not RGBA swizzle
                } else {
                    auto tit = export_to_node.find(ridx);
                    if (tit != export_to_node.end()) target_id = tit->second;
                }
                if (target_id.IsValid()) {
                    if (eff_ch >= 1 && eff_ch <= 4) {
                        FMaterialExprNode mask_node;
                        mask_node.kind = EMaterialExprKind::ComponentMask;
                        mask_node.input_a = target_id;
                        mask_node.mask_bits = static_cast<uint8_t>(1u << (eff_ch - 1));
                        target_id = out.graph.AddNode(std::move(mask_node));
                    }
                } else if (pin.use_constant &&
                           (pname == "Roughness" || pname == "Metallic" || pname == "Opacity" ||
                            pname == "AmbientOcclusion" || pname == "Specular" ||
                            pname == "Refraction" || pname == "ClearCoat" ||
                            pname == "ClearCoatRoughness" || pname == "Anisotropy")) {
                    FMaterialExprNode cnode;
                    cnode.kind = EMaterialExprKind::Constant;
                    cnode.scalar_value = pin.constant_val;
                    target_id = out.graph.AddNode(std::move(cnode));
                } else {
                    return;
                }
                if (pname == "BaseColor" && out.graph.BaseColor.IsNil()) out.graph.BaseColor = target_id;
                else if (pname == "Roughness" && out.graph.Roughness.IsNil()) out.graph.Roughness = target_id;
                else if (pname == "Metallic" && out.graph.Metallic.IsNil()) out.graph.Metallic = target_id;
                else if (pname == "EmissiveColor" && out.graph.Emissive.IsNil()) out.graph.Emissive = target_id;
                else if ((pname == "Opacity" || pname == "OpacityMask") && out.graph.Opacity.IsNil()) out.graph.Opacity = target_id;
                else if (pname == "Normal" && out.graph.Normal.IsNil()) out.graph.Normal = target_id;
                else if (pname == "WorldPositionOffset" && out.graph.WorldPositionOffset.IsNil()) out.graph.WorldPositionOffset = target_id;
                else if (pname == "AmbientOcclusion" && out.graph.AmbientOcclusion.IsNil()) out.graph.AmbientOcclusion = target_id;
                else if (pname == "Specular" && out.graph.Specular.IsNil()) out.graph.Specular = target_id;
                else if (pname == "Refraction" && out.graph.Refraction.IsNil()) out.graph.Refraction = target_id;
                else if (pname == "ClearCoat" && out.graph.ClearCoat.IsNil()) out.graph.ClearCoat = target_id;
                else if (pname == "ClearCoatRoughness" && out.graph.ClearCoatRoughness.IsNil()) out.graph.ClearCoatRoughness = target_id;
                else if (pname == "SubsurfaceColor" && out.graph.SubsurfaceColor.IsNil()) out.graph.SubsurfaceColor = target_id;
                else if (pname == "Anisotropy" && out.graph.Anisotropy.IsNil()) out.graph.Anisotropy = target_id;
            };

            auto wireRootPins = [&](const std::vector<ParsedProp>& root_props) {
                for (const auto& prop : root_props) {
                    if (prop.name == "MaterialAttributes") {
                        ParsedPinRef pin = extractExprPin(prop);
                        int32_t cur_expr = resolveReroute(pin.expr_index);
                        for (int hop = 0; hop < 16 && cur_expr > 0; ++hop) {
                            auto bit = mat_attr_bundles.find(cur_expr);
                            if (bit == mat_attr_bundles.end()) break;
                            for (const auto& [aname, apin] : bit->second.pins) {
                                assignRootPin(aname, apin);
                            }
                            cur_expr = bit->second.prev_expr;
                        }
                        continue;
                    }
                    const bool is_root_pin =
                        prop.name == "BaseColor" || prop.name == "Roughness" || prop.name == "Metallic" ||
                        prop.name == "EmissiveColor" || prop.name == "Opacity" || prop.name == "OpacityMask" ||
                        prop.name == "Normal" || prop.name == "WorldPositionOffset" ||
                        prop.name == "AmbientOcclusion" || prop.name == "Specular" || prop.name == "Refraction" ||
                        prop.name == "ClearCoat" || prop.name == "ClearCoatRoughness" ||
                        prop.name == "SubsurfaceColor" || prop.name == "Anisotropy";
                    if (!is_root_pin) continue;
                    assignRootPin(prop.name, extractExprPin(prop));
                }
            };

            wireRootPins(props);
            for (const auto& ex : asset.exports) {
                if (ex.class_name == "MaterialEditorOnlyData") {
                    size_t es0 = static_cast<size_t>(ex.serial_offset);
                    size_t es1 = es0 + static_cast<size_t>(ex.serial_size);
                    if (es1 <= size) {
                        BinReader edr(data, size, es0);
                        std::vector<ParsedProp> edprops;
                        if (ParseTaggedProperties(edr, es1, asset.names, edprops, true, pv)) {
                            wireRootPins(edprops);
                        }
                    }
                } else if (ex.class_name == "MaterialExpressionFunctionOutput") {
                    size_t es0 = static_cast<size_t>(ex.serial_offset);
                    size_t es1 = es0 + static_cast<size_t>(ex.serial_size);
                    if (es1 <= size) {
                        BinReader fr(data, size, es0);
                        std::vector<ParsedProp> fprops;
                        if (ParseTaggedProperties(fr, es1, asset.names, fprops, true, pv)) {
                            std::string out_name = ex.object_name;
                            Uuid7 out_target;
                            for (const auto& fp : fprops) {
                                if (fp.name == "OutputName" && fp.size >= 8) {
                                    BinReader nr(data, size, fp.value_offset);
                                    out_name = nr.ReadFName(asset.names);
                                } else if (fp.name == "A") {
                                    ParsedPinRef pin = extractExprPin(fp);
                                    auto tit = export_to_node.find(resolveReroute(pin.expr_index));
                                    if (tit != export_to_node.end()) out_target = tit->second;
                                }
                            }
                            if (out_target.IsValid()) {
                                out.graph.FunctionOutputs.emplace_back(out_name, out_target);
                                if (out.graph.BaseColor.IsNil()) out.graph.BaseColor = out_target;
                            }
                        }
                    }
                }
            }

            // World-space prototype grid material recognition (M_PrototypeGrid & instances)
            if (out.vector_params.count("SurfaceColor") && out.vector_params.count("TopSurfaceColor")) {
                FMaterialExprNode grid_node;
                grid_node.kind = EMaterialExprKind::WorldTriplanarGrid;
                out.graph.BaseColor = out.graph.AddNode(std::move(grid_node));
                if (out.graph.Roughness.IsNil()) {
                    FMaterialExprNode rough_p;
                    rough_p.kind = EMaterialExprKind::ScalarParam;
                    rough_p.param_name = "Roughness";
                    auto rit = out.scalar_params.find("Roughness");
                    rough_p.scalar_value = (rit != out.scalar_params.end()) ? rit->second : 0.7f;
                    out.graph.Roughness = out.graph.AddNode(std::move(rough_p));
                }
                for (const auto& tp : out.referenced_textures) {
                    std::string low = tp;
                    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (low.find("gridchecker") != std::string::npos) {
                        out.texture_params["__GraphBaseTexture"] = tp;
                        break;
                    }
                }
            }

            // Record primary texture sampled inside BaseColor / Normal subgraphs so asset_registry binds it
            auto findSubgraphTexture = [&](const Uuid7& root_id) -> std::string {
                if (root_id.IsNil()) return {};
                std::vector<Uuid7> stack{root_id};
                std::unordered_set<Uuid7> seen;
                while (!stack.empty()) {
                    Uuid7 cur = stack.back();
                    stack.pop_back();
                    if (cur.IsNil() || !seen.insert(cur).second) continue;
                    const FMaterialExprNode* n = out.graph.FindNode(cur);
                    if (!n) continue;
                    if (n->kind == EMaterialExprKind::TextureSample && !n->texture_path.empty()) {
                        return n->texture_path;
                    }
                    if (!n->input_e.IsNil()) stack.push_back(n->input_e);
                    if (!n->input_d.IsNil()) stack.push_back(n->input_d);
                    if (!n->input_c.IsNil()) stack.push_back(n->input_c);
                    if (!n->input_b.IsNil()) stack.push_back(n->input_b);
                    if (!n->input_a.IsNil()) stack.push_back(n->input_a);
                }
                return {};
            };
            if (!out.texture_params.count("__GraphBaseTexture")) {
                std::string btex = findSubgraphTexture(out.graph.BaseColor);
                if (!btex.empty()) out.texture_params["__GraphBaseTexture"] = btex;
            }
            if (!out.texture_params.count("__GraphNormalTexture")) {
                std::string ntex = findSubgraphTexture(out.graph.Normal);
                if (!ntex.empty()) out.texture_params["__GraphNormalTexture"] = ntex;
            }

            out.has_expression_graph = !out.graph.nodes.empty();
            if (out.vector_params.count("SurfaceColor") && out.vector_params.count("TopSurfaceColor")) {
                out.uses_vertex_color = false;
                out.is_detail_modulator = false;
            } else if (has_vertex_color && has_lerp && out.referenced_textures.size() >= 4u) {
                // Multi-layer terrain splat material: VertexColor is a blend mask, not an albedo tint
                out.uses_vertex_color = false;
                out.is_detail_modulator = false;
            } else {
                out.uses_vertex_color = has_vertex_color || out.graph.nodes.empty();
                out.is_detail_modulator = has_vertex_color && has_custom_expr;
            }
        } else {
            out.uses_vertex_color = true;
            out.is_detail_modulator = false;
        }
    }
}

static void BindMeshMaterialsToSlots(const uint8_t* data, size_t s0, size_t s1, ParsedUAsset& out) {
    auto lowerStr = [](const std::string& s) {
        std::string r = s;
        for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return r;
    };

    std::unordered_set<int32_t> mat_imp_set;
    std::vector<std::string> import_paths;
    for (size_t i = 0; i < out.imports.size(); ++i) {
        if (out.imports[i].class_name == "MaterialInterface" ||
            out.imports[i].class_name == "MaterialInstanceConstant" ||
            out.imports[i].class_name == "Material") {
            const int32_t imp_idx = -static_cast<int32_t>(i) - 1;
            mat_imp_set.insert(imp_idx);
            std::string mp = ResolvePackageIndexPath(imp_idx, out);
            if (!mp.empty()) import_paths.push_back(mp);
        }
    }

    std::unordered_map<std::string, std::string> slot_to_path;
    std::vector<std::string> ordered_paths;
    bool found_static_mat_array = false;
    bool found_skel_mat_array = false;

    // Primary for UStaticMesh: parse tagged ArrayProperty<StructProperty(StaticMaterial)> "StaticMaterials"
    if (!out.has_skeletal_mesh && !mat_imp_set.empty() && s1 > s0) {
        const int32_t pv = out.package_format_version;
        BinReader sr(data, s1, s0);
        std::vector<ParsedProp> props;
        if (ParseTaggedProperties(sr, s1, out.names, props, true, pv)) {
            for (const auto& prop : props) {
                if (prop.name == "StaticMaterials" && prop.size >= 4) {
                    BinReader ar(data, s1, prop.value_offset);
                    int32_t cnt = ar.Read<int32_t>();
                    size_t arr_end = prop.value_offset + static_cast<size_t>(prop.size);
                    if (pv < 1012 && ar.Pos() + 49 <= arr_end) {
                        (void)ar.ReadFName(out.names); // inner name
                        (void)ar.ReadFName(out.names); // "StructProperty"
                        (void)ar.Read<int32_t>();      // total byte size
                        (void)ar.Read<int32_t>();      // array idx
                        (void)ar.ReadFName(out.names); // struct type name
                        ar.Skip(16);                   // struct guid
                        uint8_t hg = ar.Read<uint8_t>();
                        if (hg != 0) ar.Skip(16);
                    }
                    if (cnt > 0 && cnt <= 256) {
                        for (int32_t k = 0; k < cnt && ar.Pos() < arr_end; ++k) {
                            std::vector<ParsedProp> eprops;
                            if (!ParseTaggedProperties(ar, arr_end, out.names, eprops, false, pv)) break;
                            std::string mp, slot_name, imp_slot_name;
                            for (const auto& ep : eprops) {
                                if (ep.name == "MaterialInterface" && ep.size == 4) {
                                    int32_t idx = 0;
                                    std::memcpy(&idx, data + ep.value_offset, 4);
                                    mp = ResolvePackageIndexPath(idx, out);
                                } else if (ep.name == "MaterialSlotName" && ep.size >= 8) {
                                    BinReader nr(data, s1, ep.value_offset);
                                    slot_name = nr.ReadFName(out.names);
                                } else if (ep.name == "ImportedMaterialSlotName" && ep.size >= 8) {
                                    BinReader nr(data, s1, ep.value_offset);
                                    imp_slot_name = nr.ReadFName(out.names);
                                }
                            }
                            if (!mp.empty()) {
                                ordered_paths.push_back(mp);
                                if (!slot_name.empty() && slot_name != "None") {
                                    slot_to_path[slot_name] = mp;
                                }
                                if (!imp_slot_name.empty() && imp_slot_name != "None") {
                                    slot_to_path[imp_slot_name] = mp;
                                }
                            }
                        }
                        if (!ordered_paths.empty()) found_static_mat_array = true;
                    }
                    break;
                }
            }
        }
    }

    // Exact byte-aligned scan for UE5 TArray<FSkeletalMaterial> (which frequently sits at unaligned offsets after UObject properties)
    if (out.has_skeletal_mesh && !mat_imp_set.empty() && s1 >= s0 + 48u) {
        struct SkelMatMatch {
            std::vector<std::string> paths;
            std::unordered_map<std::string, std::string> slots;
        };
        SkelMatMatch best;
        for (size_t off = s0; off + 4u + 44u <= s1; ++off) {
            int32_t cnt = 0;
            std::memcpy(&cnt, data + off, 4);
            if (cnt < 1 || cnt > 64) continue;
            size_t rec = off + 4u;
            bool ok = true;
            SkelMatMatch cand;
            cand.paths.reserve(static_cast<size_t>(cnt));
            for (int32_t k = 0; k < cnt; ++k) {
                if (rec + 44u > s1) { ok = false; break; }
                int32_t imp = 0, slot_nidx = 0, slot_nnum = 0, bhas_imp_slot = 0;
                std::memcpy(&imp, data + rec, 4);
                std::memcpy(&slot_nidx, data + rec + 4u, 4);
                std::memcpy(&slot_nnum, data + rec + 8u, 4);
                std::memcpy(&bhas_imp_slot, data + rec + 12u, 4);
                if (!mat_imp_set.count(imp) || slot_nnum != 0 ||
                    slot_nidx < 0 || static_cast<size_t>(slot_nidx) >= out.names.size() ||
                    (bhas_imp_slot != 0 && bhas_imp_slot != 1)) {
                    ok = false; break;
                }
                const std::string& slot_name = out.names[static_cast<size_t>(slot_nidx)];
                if (slot_name.empty() || slot_name == "None") { ok = false; break; }

                size_t uv_off = rec + 16u;
                std::string imp_slot_name;
                if (bhas_imp_slot == 1) {
                    if (rec + 52u > s1) { ok = false; break; }
                    int32_t imp_nidx = 0, imp_nnum = 0;
                    std::memcpy(&imp_nidx, data + rec + 16u, 4);
                    std::memcpy(&imp_nnum, data + rec + 20u, 4);
                    if (imp_nnum != 0 || imp_nidx < 0 || static_cast<size_t>(imp_nidx) >= out.names.size()) {
                        ok = false; break;
                    }
                    imp_slot_name = out.names[static_cast<size_t>(imp_nidx)];
                    uv_off = rec + 24u;
                }
                if (uv_off + 28u > s1) { ok = false; break; }
                int32_t uv_init = 0, uv_override = 0;
                std::memcpy(&uv_init, data + uv_off, 4);
                std::memcpy(&uv_override, data + uv_off + 4u, 4);
                if ((uv_init != 0 && uv_init != 1) || (uv_override != 0 && uv_override != 1)) {
                    ok = false; break;
                }
                std::string mp = ResolvePackageIndexPath(imp, out);
                if (mp.empty()) { ok = false; break; }
                cand.paths.push_back(mp);
                if (cand.slots.find(slot_name) == cand.slots.end()) cand.slots[slot_name] = mp;
                if (!imp_slot_name.empty() && cand.slots.find(imp_slot_name) == cand.slots.end()) {
                    cand.slots[imp_slot_name] = mp;
                }
                rec = uv_off + 28u;
            }
            if (ok) {
                if (cand.paths.size() >= mat_imp_set.size()) {
                    best = std::move(cand);
                    break;
                }
                if (cand.paths.size() > best.paths.size()) {
                    best = std::move(cand);
                }
            }
        }
        if (!best.paths.empty()) {
            ordered_paths = std::move(best.paths);
            slot_to_path = std::move(best.slots);
            found_skel_mat_array = true;
        }
    }

    if (!found_static_mat_array && !found_skel_mat_array) {
        std::unordered_set<std::string> seen_ordered;
        for (size_t off = s0; off + 12 <= s1; off += 4) {
            int32_t v = 0;
            std::memcpy(&v, data + off, 4);
            if (mat_imp_set.count(v)) {
                int32_t nidx = 0, nnum = 0;
                std::memcpy(&nidx, data + off + 4, 4);
                std::memcpy(&nnum, data + off + 8, 4);
                if (nnum == 0 && nidx >= 0 && static_cast<size_t>(nidx) < out.names.size()) {
                    const std::string& sname = out.names[static_cast<size_t>(nidx)];
                    std::string mp = ResolvePackageIndexPath(v, out);
                    if (!mp.empty()) {
                        if (slot_to_path.find(sname) == slot_to_path.end()) {
                            slot_to_path[sname] = mp;
                        }
                        if (seen_ordered.insert(sname + "|" + mp).second) {
                            ordered_paths.push_back(mp);
                        }
                    }
                }
            }
        }
    }

    auto assetBaseLower = [&](const std::string& p) {
        size_t dot = p.rfind('.');
        size_t sl = p.rfind('/');
        std::string b = (dot != std::string::npos && (sl == std::string::npos || dot > sl))
            ? p.substr(dot + 1)
            : (sl != std::string::npos ? p.substr(sl + 1) : p);
        return lowerStr(b);
    };

    out.mesh_material_paths.clear();
    if (!out.mesh.material_slots.empty()) {
        out.mesh_material_paths.resize(out.mesh.material_slots.size());
        for (size_t k = 0; k < out.mesh.material_slots.size(); ++k) {
            const std::string& slot = out.mesh.material_slots[k];
            auto it = slot_to_path.find(slot);
            if (it != slot_to_path.end()) {
                out.mesh_material_paths[k] = it->second;
                continue;
            }
            // Secondary: exact case-insensitive asset basename match (prevents "Stringlights" matching "Paris_StringLights_01_Blue_Color_Emissive")
            std::string lslot = lowerStr(slot);
            std::string matched;
            for (const auto& ip : import_paths) {
                if (assetBaseLower(ip) == lslot) {
                    matched = ip;
                    break;
                }
            }
            // Tertiary: case-insensitive substring match preferring the shortest asset basename
            if (matched.empty()) {
                size_t best_len = SIZE_MAX;
                for (const auto& ip : import_paths) {
                    std::string base = assetBaseLower(ip);
                    if (lowerStr(ip).find(lslot) != std::string::npos && base.size() < best_len) {
                        best_len = base.size();
                        matched = ip;
                    }
                }
            }
            if (!matched.empty()) {
                out.mesh_material_paths[k] = matched;
            } else if (k < ordered_paths.size()) {
                out.mesh_material_paths[k] = ordered_paths[k];
            } else if (k < import_paths.size()) {
                out.mesh_material_paths[k] = import_paths[k];
            }
        }
    } else if ((found_static_mat_array || found_skel_mat_array) && !ordered_paths.empty()) {
        out.mesh_material_paths = std::move(ordered_paths);
    } else if (!ordered_paths.empty() && ordered_paths.size() >= import_paths.size()) {
        out.mesh_material_paths = std::move(ordered_paths);
    } else if (!import_paths.empty()) {
        out.mesh_material_paths = std::move(import_paths);
    } else {
        out.mesh_material_paths = std::move(ordered_paths);
    }
}

class MappedFileView {
public:
    ~MappedFileView() { Close(); }
    bool Open(const std::string& path) {
        Close();
#ifndef _WIN32
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) { Close(); return false; }
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) { Close(); return false; }
        data_ = static_cast<const uint8_t*>(p);
        return true;
#else
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        auto sz = f.tellg();
        if (sz <= 0) return false;
        f.seekg(0, std::ios::beg);
        fallback_.resize(static_cast<size_t>(sz));
        if (!f.read(reinterpret_cast<char*>(fallback_.data()), sz)) return false;
        data_ = fallback_.data();
        size_ = fallback_.size();
        return true;
#endif
    }
    void Close() {
#ifndef _WIN32
        if (data_ && size_ > 0) ::munmap(const_cast<uint8_t*>(data_), size_);
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        data_ = nullptr;
        size_ = 0;
        fallback_.clear();
    }
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    uint8_t operator[](size_t i) const { return data_[i]; }

private:
#ifndef _WIN32
    int fd_ = -1;
#endif
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    std::vector<uint8_t> fallback_;
};

static FLinearColor KelvinToLinearRGB(float kelvin) {
    float temp = std::clamp(kelvin, 1000.0f, 40000.0f) / 100.0f;
    float r = 255.0f, g = 255.0f, b = 255.0f;
    if (temp <= 66.0f) {
        r = 255.0f;
        g = 99.4708025861f * std::log(std::max(1.0f, temp)) - 161.1195681661f;
        if (temp <= 19.0f) b = 0.0f;
        else b = 138.5177312231f * std::log(std::max(1.0f, temp - 10.0f)) - 305.0447927307f;
    } else {
        r = 329.698727446f * std::pow(temp - 60.0f, -0.1332047592f);
        g = 288.1221695283f * std::pow(temp - 60.0f, -0.0755148492f);
        b = 255.0f;
    }
    auto toLinear = [](float c) -> float {
        float s = std::clamp(c / 255.0f, 0.0f, 1.0f);
        return std::pow(s, 2.2f);
    };
    return FLinearColor(toLinear(r), toLinear(g), toLinear(b), 1.0f);
}

static bool ParsePackageHeaderAndTables(const uint8_t* data, size_t size, ParsedUAsset& out,
                                        size_t& out_end_of_exports, std::string* out_error) {
    if (size < 64) {
        if (out_error) *out_error = "File too small for .uasset: " + out.file_path;
        return false;
    }

    BinReader r(data, size);
    uint32_t tag = r.Read<uint32_t>();
    if (tag != 0x9E2A83C1u) {
        if (out_error) *out_error = "Invalid package tag in " + out.file_path;
        return false;
    }
    out.legacy_file_version = r.Read<int32_t>();
    (void)r.Read<int32_t>(); // legacy v3
    out.legacy_package_version = r.Read<int32_t>();
    if (out.legacy_file_version <= -8) {
        out.package_format_version = r.Read<int32_t>();
    } else {
        out.package_format_version = 0;
    }
    (void)r.Read<int32_t>(); // Licensee

    int32_t cv_cnt = 0;
    if (out.legacy_file_version <= -9) {
        r.Skip(20); // SavedHash (FIoHash)
        out.total_header_size = r.Read<int32_t>();
        cv_cnt = r.Read<int32_t>();
        if (!r.Ok() || cv_cnt < 0 || cv_cnt > 1024) {
            if (out_error) *out_error = "Corrupt CustomVersions in " + out.file_path;
            return false;
        }
        r.Skip(static_cast<size_t>(cv_cnt) * 20);
    } else {
        cv_cnt = r.Read<int32_t>();
        if (!r.Ok() || cv_cnt < 0 || cv_cnt > 1024) {
            if (out_error) *out_error = "Corrupt CustomVersions in " + out.file_path;
            return false;
        }
        r.Skip(static_cast<size_t>(cv_cnt) * 20);
        out.total_header_size = r.Read<int32_t>();
    }

    out.package_name = r.ReadFString();
    (void)r.Read<uint32_t>(); // PackageFlags
    int32_t name_cnt = r.Read<int32_t>();
    int32_t name_off = r.Read<int32_t>();
    int32_t soft_obj_cnt = 0;
    int32_t soft_obj_off = 0;
    if (out.package_format_version >= 1008) {
        soft_obj_cnt = r.Read<int32_t>();
        soft_obj_off = r.Read<int32_t>();
    }
    if (out.legacy_package_version >= 516) {
        (void)r.ReadFString(); // LocalizationId
    }
    if (out.legacy_package_version >= 459) {
        (void)r.Read<int32_t>(); // GatherCount
        (void)r.Read<int32_t>(); // GatherOff
    }
    int32_t exp_cnt = r.Read<int32_t>();
    int32_t exp_off = r.Read<int32_t>();
    int32_t imp_cnt = r.Read<int32_t>();
    int32_t imp_off = r.Read<int32_t>();
    int32_t dep_off = r.Read<int32_t>();

    if (!r.Ok() || name_cnt < 0 || exp_cnt < 0 || imp_cnt < 0 ||
        name_off < 0 || static_cast<size_t>(name_off) > size ||
        exp_off < 0 || imp_off < 0) {
        if (out_error) *out_error = "Corrupt package summary offsets in " + out.file_path;
        return false;
    }

    // 1. NameMap
    r.Seek(static_cast<size_t>(name_off));
    out.names.reserve(static_cast<size_t>(name_cnt));
    for (int32_t i = 0; i < name_cnt; ++i) {
        out.names.push_back(r.ReadFString());
        if (out.legacy_package_version >= 504) r.Skip(4); // 2x uint16 hashes
    }
    if (!r.Ok()) {
        if (out_error) *out_error = "Corrupt NameMap in " + out.file_path;
        return false;
    }

    // 1b. SoftObjectPaths table (UE 5.1+, VER_UE5_ADD_SOFTOBJECTPATH_LIST >= 1008)
    if (soft_obj_cnt > 0 && soft_obj_cnt <= 65536 &&
        soft_obj_off > 0 && static_cast<size_t>(soft_obj_off) < size) {
        BinReader sr(data, size, static_cast<size_t>(soft_obj_off));
        out.soft_object_paths.reserve(static_cast<size_t>(soft_obj_cnt));
        for (int32_t i = 0; i < soft_obj_cnt && sr.Ok(); ++i) {
            std::string pkg_nm = sr.ReadFName(out.names);
            std::string asset_nm = sr.ReadFName(out.names);
            (void)sr.ReadFString(); // SubPathString
            std::string full = (!pkg_nm.empty() && pkg_nm != "None")
                ? ((!asset_nm.empty() && asset_nm != "None") ? (pkg_nm + "." + asset_nm) : pkg_nm)
                : "";
            out.soft_object_paths.push_back(std::move(full));
        }
    }

    // 2. ImportMap (auto-detect stride: 40B v5>=1008, 36B v4>=522, 28B older)
    size_t imp_stride = (out.package_format_version >= 1008) ? 40u : ((out.legacy_package_version >= 522) ? 36u : 28u);
    if (imp_cnt > 0 && exp_off > imp_off && ((exp_off - imp_off) % imp_cnt) == 0) {
        size_t detected = static_cast<size_t>((exp_off - imp_off) / imp_cnt);
        if (detected == 28u || detected == 36u || detected == 40u) imp_stride = detected;
    }
    out.imports.reserve(static_cast<size_t>(imp_cnt));
    for (int32_t i = 0; i < imp_cnt; ++i) {
        size_t entry_start = static_cast<size_t>(imp_off) + static_cast<size_t>(i) * imp_stride;
        r.Seek(entry_start);
        UAssetImport imp;
        imp.class_package = r.ReadFName(out.names);
        imp.class_name = r.ReadFName(out.names);
        imp.outer_index = r.Read<int32_t>();
        imp.object_name = r.ReadFName(out.names);
        if (imp_stride >= 36u) imp.package_name = r.ReadFName(out.names);
        if (imp_stride >= 40u) imp.optional = (r.Read<int32_t>() != 0);
        out.imports.push_back(std::move(imp));
    }

    // 3. ExportMap (auto-detect stride: 112B v5>=1012, 96B v5>=1000, 104B v4>=511, etc.)
    size_t exp_stride = (out.package_format_version >= 1012) ? 112u : ((out.package_format_version >= 1000) ? 96u : 104u);
    if (exp_cnt > 0 && dep_off > exp_off && ((dep_off - exp_off) % exp_cnt) == 0) {
        size_t detected = static_cast<size_t>((dep_off - exp_off) / exp_cnt);
        if (detected >= 48u && detected <= 256u) exp_stride = detected;
    }
    out.exports.reserve(static_cast<size_t>(exp_cnt));
    out_end_of_exports = static_cast<size_t>(std::max(0, out.total_header_size));
    for (int32_t i = 0; i < exp_cnt; ++i) {
        size_t entry_start = static_cast<size_t>(exp_off) + static_cast<size_t>(i) * exp_stride;
        r.Seek(entry_start);
        UAssetExport exp;
        exp.class_index = r.Read<int32_t>();
        exp.super_index = r.Read<int32_t>();
        exp.template_index = r.Read<int32_t>();
        exp.outer_index = r.Read<int32_t>();
        exp.object_name = r.ReadFName(out.names);
        exp.object_flags = r.Read<uint32_t>();
        if (out.legacy_package_version >= 511) {
            exp.serial_size = r.Read<int64_t>();
            exp.serial_offset = r.Read<int64_t>();
        } else {
            exp.serial_size = static_cast<int64_t>(r.Read<int32_t>());
            exp.serial_offset = static_cast<int64_t>(r.Read<int32_t>());
        }
        if (exp.class_index < 0) {
            int32_t ci = -exp.class_index - 1;
            if (ci >= 0 && static_cast<size_t>(ci) < out.imports.size()) {
                exp.class_name = out.imports[static_cast<size_t>(ci)].object_name;
            }
        }
        if (exp.serial_offset >= 0 && exp.serial_size >= 0) {
            size_t eend = static_cast<size_t>(exp.serial_offset) + static_cast<size_t>(exp.serial_size);
            if (eend <= size && eend > out_end_of_exports) out_end_of_exports = eend;
        }
        out.exports.push_back(std::move(exp));
    }

    // Determine primary export class
    for (const auto& exp : out.exports) {
        if (exp.class_name == "StaticMesh" || exp.class_name == "SkeletalMesh" ||
            exp.class_name == "Skeleton" || exp.class_name == "Texture2D" ||
            exp.class_name == "Material" || exp.class_name == "MaterialInstanceConstant" ||
            exp.class_name == "MaterialFunction" || exp.class_name == "AnimSequence" ||
            exp.class_name == "BlendSpace" || exp.class_name == "BlendSpace1D" ||
            exp.class_name == "AimOffsetBlendSpace" || exp.class_name == "AimOffsetBlendSpace1D" ||
            exp.class_name == "SoundWave" || exp.class_name == "SoundCue" ||
            exp.class_name == "MetaSoundSource" || exp.class_name == "NiagaraSystem" ||
            exp.class_name == "ParticleSystem" || exp.class_name == "WidgetBlueprint" ||
            exp.class_name == "PhysicsAsset" || exp.class_name == "DataTable" ||
            exp.class_name == "CompositeDataTable" || exp.class_name == "CurveFloat" ||
            exp.class_name == "CurveLinearColor" || exp.class_name == "CurveVector" ||
            exp.class_name == "DataAsset" || exp.class_name == "PrimaryDataAsset" ||
            exp.class_name == "InputAction" || exp.class_name == "InputMappingContext" ||
            exp.class_name == "BehaviorTree" || exp.class_name == "BlackboardData" ||
            exp.class_name == "LevelSequence" || exp.class_name == "GameplayEffect" ||
            exp.class_name == "Blueprint" || exp.class_name == "AnimBlueprint") {
            out.primary_class = exp.class_name;
            out.primary_name = exp.object_name;
            break;
        }
    }
    if (out.primary_class.empty()) {
        for (const auto& exp : out.exports) {
            if (exp.outer_index == 0 && exp.class_name != "MetaData" && exp.class_name != "PackageMetaData" && !exp.class_name.empty()) {
                out.primary_class = exp.class_name;
                out.primary_name = exp.object_name;
                break;
            }
        }
    }
    return true;
}

static bool ReadVec3Prop(const uint8_t* data, const ParsedProp& prop, FVector& out) {
    if (prop.size == 24) {
        double v[3];
        std::memcpy(v, data + prop.value_offset, 24);
        out = FVector(v[0], v[1], v[2]);
        return true;
    }
    if (prop.size == 12) {
        float v[3];
        std::memcpy(v, data + prop.value_offset, 12);
        out = FVector(v[0], v[1], v[2]);
        return true;
    }
    return false;
}

static bool ReadRotProp(const uint8_t* data, const ParsedProp& prop, FRotator& out) {
    if (prop.size == 24) {
        double v[3];
        std::memcpy(v, data + prop.value_offset, 24);
        out = FRotator(v[0], v[1], v[2]);
        return true;
    }
    if (prop.size == 12) {
        float v[3];
        std::memcpy(v, data + prop.value_offset, 12);
        out = FRotator(v[0], v[1], v[2]);
        return true;
    }
    return false;
}

static bool ReadColorProp(const uint8_t* data, const ParsedProp& prop, FLinearColor& out) {
    if (prop.size == 16) {
        float c[4];
        std::memcpy(c, data + prop.value_offset, 16);
        out = FLinearColor(c[0], c[1], c[2], c[3]);
        return true;
    }
    if (prop.size == 4) {
        uint8_t b = data[prop.value_offset + 0];
        uint8_t g = data[prop.value_offset + 1];
        uint8_t r = data[prop.value_offset + 2];
        uint8_t a = data[prop.value_offset + 3];
        out = FLinearColor(std::pow(r / 255.0f, 2.2f),
                           std::pow(g / 255.0f, 2.2f),
                           std::pow(b / 255.0f, 2.2f),
                           a / 255.0f);
        return true;
    }
    return false;
}

static void ExtractExportPropsFromRange(const uint8_t* data, size_t size, size_t s0, size_t s1,
                                        const ParsedUAsset& asset, ParsedExportProps& ep) {
    if (s0 >= s1 || s1 > size) return;
    BinReader r(data, size, s0);
    std::vector<ParsedProp> props;
    if (!ParseTaggedProperties(r, s1, asset.names, props, true, asset.package_format_version)) return;

    for (const auto& p : props) {
        if (p.name == "RelativeLocation") {
            if (ReadVec3Prop(data, p, ep.location)) ep.has_location = true;
        } else if (p.name == "RelativeRotation") {
            if (ReadRotProp(data, p, ep.rotation)) ep.has_rotation = true;
        } else if (p.name == "RelativeScale3D") {
            if (ReadVec3Prop(data, p, ep.scale)) ep.has_scale = true;
        } else if (p.name == "AttachParent" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            if (idx > 0) ep.attach_parent_index = idx;
        } else if (p.name == "RootComponent" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            if (idx > 0) ep.root_component_index = idx;
        } else if (p.name == "StaticMesh" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            ep.static_mesh_path = ResolvePackageIndexPath(idx, asset);
        } else if ((p.name == "SkeletalMesh" || p.name == "SkinnedAsset") && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            std::string sp = ResolvePackageIndexPath(idx, asset);
            if (!sp.empty()) ep.skeletal_mesh_path = std::move(sp);
        } else if (p.name == "AnimClass" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            std::string ap = ResolvePackageIndexPath(idx, asset);
            if (!ap.empty()) ep.anim_class_path = std::move(ap);
        } else if (p.name == "OverrideMaterials" && p.size >= 4) {
            int32_t cnt = 0;
            std::memcpy(&cnt, data + p.value_offset, 4);
            if (cnt > 0 && cnt <= 64 && static_cast<size_t>(p.size) >= 4u + static_cast<size_t>(cnt) * 4u) {
                ep.override_materials.resize(static_cast<size_t>(cnt));
                for (int32_t i = 0; i < cnt; ++i) {
                    int32_t ref = 0;
                    std::memcpy(&ref, data + p.value_offset + 4 + static_cast<size_t>(i) * 4, 4);
                    ep.override_materials[static_cast<size_t>(i)] = ResolvePackageIndexPath(ref, asset);
                }
            }
        } else if (p.name == "Intensity" && p.size == 4) {
            std::memcpy(&ep.intensity, data + p.value_offset, 4);
        } else if (p.name == "IntensityUnits") {
            if (p.size >= 8) {
                BinReader nr(data, size, p.value_offset);
                std::string u = nr.ReadFName(asset.names);
                if (u.find("Candelas") != std::string::npos) ep.intensity_units = 1;
                else if (u.find("Lumens") != std::string::npos) ep.intensity_units = 2;
                else ep.intensity_units = 0;
            } else if (p.size == 1) {
                uint8_t b = data[p.value_offset];
                if (b == 1) ep.intensity_units = 1;
                else if (b == 2) ep.intensity_units = 2;
                else ep.intensity_units = 0;
            }
        } else if (p.name == "CastShadows") {
            ep.has_cast_shadows = true;
            ep.cast_shadows = p.bool_val;
        } else if (p.name == "AttenuationRadius" && p.size == 4) {
            std::memcpy(&ep.attenuation_radius, data + p.value_offset, 4);
        } else if (p.name == "Temperature" && p.size == 4) {
            std::memcpy(&ep.temperature, data + p.value_offset, 4);
        } else if (p.name == "bUseTemperature") {
            ep.use_temperature = p.bool_val;
        } else if (p.name == "LightColor") {
            if (ReadColorProp(data, p, ep.light_color)) ep.has_light_color = true;
        } else if (p.name == "FogDensity" && p.size == 4) {
            std::memcpy(&ep.fog_density, data + p.value_offset, 4);
        } else if (p.name == "FogHeightFalloff" && p.size == 4) {
            std::memcpy(&ep.fog_height_falloff, data + p.value_offset, 4);
        } else if (p.name == "StartDistance" && p.size == 4) {
            std::memcpy(&ep.fog_start_distance, data + p.value_offset, 4);
        } else if (p.name == "FogInscatteringLuminance" || p.name == "FogInscatteringColor") {
            if (ReadColorProp(data, p, ep.fog_inscattering_color)) ep.has_fog_color = true;
        } else if (p.name == "bUnbound") {
            ep.pp_unbound = p.bool_val;
        } else if (p.name == "Priority" && p.size == 4) {
            std::memcpy(&ep.pp_priority, data + p.value_offset, 4);
        } else if (p.name == "BlendRadius" && p.size == 4) {
            std::memcpy(&ep.pp_blend_radius, data + p.value_offset, 4);
        } else if (p.name == "BlendWeight" && p.size == 4) {
            std::memcpy(&ep.pp_blend_weight, data + p.value_offset, 4);
        } else if (p.name == "Settings" && p.size >= 4) {
            BinReader sr(data, size, p.value_offset);
            std::vector<ParsedProp> sprops;
            if (ParseTaggedProperties(sr, p.value_offset + static_cast<size_t>(p.size), asset.names, sprops, false, asset.package_format_version)) {
                bool has_ae_val = false, has_bl_val = false, has_vg_val = false;
                for (const auto& sp : sprops) {
                    if (sp.name == "bOverride_AutoExposureBias") ep.pp_override_exposure = sp.bool_val;
                    else if (sp.name == "AutoExposureBias" && sp.size == 4) { std::memcpy(&ep.pp_exposure_bias, data + sp.value_offset, 4); has_ae_val = true; }
                    else if (sp.name == "bOverride_BloomIntensity") ep.pp_override_bloom = sp.bool_val;
                    else if (sp.name == "BloomIntensity" && sp.size == 4) { std::memcpy(&ep.pp_bloom_intensity, data + sp.value_offset, 4); has_bl_val = true; }
                    else if (sp.name == "bOverride_VignetteIntensity") ep.pp_override_vignette = sp.bool_val;
                    else if (sp.name == "VignetteIntensity" && sp.size == 4) { std::memcpy(&ep.pp_vignette_intensity, data + sp.value_offset, 4); has_vg_val = true; }
                }
                if (has_ae_val && std::fabs(ep.pp_exposure_bias) > 1e-4f) ep.pp_override_exposure = true;
                if (has_bl_val && ep.pp_bloom_intensity > 1e-4f) ep.pp_override_bloom = true;
                if (has_vg_val && ep.pp_vignette_intensity > 1e-4f) ep.pp_override_vignette = true;
            }
        } else if (p.name == "ActorLabel" && p.size >= 4) {
            BinReader sr(data, size, p.value_offset);
            ep.actor_label = sr.ReadFString();
        } else if (p.name == "DefaultPawnClass" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            ep.default_pawn_class_path = ResolvePackageIndexPath(idx, asset);
        } else if (p.name == "PlayerControllerClass" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            ep.player_controller_class_path = ResolvePackageIndexPath(idx, asset);
        } else if (p.name == "HUDClass" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            ep.hud_class_path = ResolvePackageIndexPath(idx, asset);
        } else if (p.name == "GameStateClass" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            ep.game_state_class_path = ResolvePackageIndexPath(idx, asset);
        } else if (p.name == "PlayerStateClass" && p.size == 4) {
            int32_t idx = 0;
            std::memcpy(&idx, data + p.value_offset, 4);
            ep.player_state_class_path = ResolvePackageIndexPath(idx, asset);
        }
    }

    if (ep.use_temperature && ep.temperature > 0.0f && !ep.has_light_color) {
        ep.light_color = KelvinToLinearRGB(ep.temperature);
        ep.has_light_color = true;
    }
}

static bool DecompressUE4ChunkedZlib(const uint8_t* data, size_t size, size_t search_from,
                                     std::vector<uint8_t>& out) {
    out.clear();
    if (!data || search_from + 48u > size) return false;
    static constexpr uint8_t kTagLE[8] = {0xC1u, 0x83u, 0x2Au, 0x9Eu, 0x00u, 0x00u, 0x00u, 0x00u};
    for (size_t off = search_from; off + 48u <= size; ++off) {
        if (data[off] != 0xC1u || std::memcmp(data + off, kTagLE, 8) != 0) continue;
        uint64_t hdr[4]{};
        std::memcpy(hdr, data + off, 32);
        const uint64_t block_size = hdr[1];
        const uint64_t total_comp = hdr[2];
        const uint64_t total_uncomp = hdr[3];
        if (block_size < 1024u || block_size > 1048576u) continue;
        if (total_comp == 0 || total_comp > size - off) continue;
        if (total_uncomp == 0 || total_uncomp > 64ULL * 1024ULL * 1024ULL) continue;
        const uint64_t nblocks = (total_uncomp + block_size - 1u) / block_size;
        if (nblocks == 0 || nblocks > 2048u) continue;
        const size_t table_bytes = static_cast<size_t>(nblocks) * 16u;
        if (off + 32u + table_bytes + static_cast<size_t>(total_comp) > size) continue;

        uint64_t sum_c = 0, sum_u = 0;
        std::vector<std::pair<uint64_t, uint64_t>> blocks(static_cast<size_t>(nblocks));
        for (size_t i = 0; i < static_cast<size_t>(nblocks); ++i) {
            uint64_t pair[2]{};
            std::memcpy(pair, data + off + 32u + i * 16u, 16);
            blocks[i] = {pair[0], pair[1]};
            sum_c += pair[0];
            sum_u += pair[1];
        }
        if (sum_c != total_comp || sum_u != total_uncomp) continue;

        out.resize(static_cast<size_t>(total_uncomp));
        size_t src_cur = off + 32u + table_bytes;
        size_t dst_cur = 0;
        bool ok = true;
        for (const auto& [csz, usz] : blocks) {
            uLongf dst_len = static_cast<uLongf>(usz);
            int zr = ::uncompress(reinterpret_cast<Bytef*>(out.data() + dst_cur), &dst_len,
                                  reinterpret_cast<const Bytef*>(data + src_cur), static_cast<uLong>(csz));
            if (zr != Z_OK || dst_len != static_cast<uLongf>(usz)) {
                ok = false;
                break;
            }
            src_cur += static_cast<size_t>(csz);
            dst_cur += static_cast<size_t>(usz);
        }
        if (ok) return true;
        out.clear();
    }
    return false;
}

static std::string ResolvePackagePathToDisk(const std::string& raw_path, const char* ext) {
    if (raw_path.empty()) return {};
    namespace fs = std::filesystem;
    std::error_code ec;
    if (raw_path[0] != '/') {
        if (fs::is_regular_file(raw_path, ec)) return raw_path;
        return {};
    }
    // Check if raw_path is already an absolute disk path
    if (fs::is_regular_file(raw_path, ec)) return raw_path;

    std::string norm = raw_path;
    auto dot = norm.rfind('.');
    auto slash = norm.rfind('/');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        norm.resize(dot);
    }

    if (norm.rfind("/Game/", 0) == 0) {
        std::string rel = norm.substr(6);
        std::string disk = (FPaths::ProjectContentDir() / FString(rel + ext)).Std();
        if (fs::is_regular_file(disk, ec)) return disk;
        return {};
    }

    // UE5 Plugin content mount point: /<PluginName>/<RelPath> -> <ProjectDir>/Plugins/<PluginName>/Content/<RelPath><ext>
    if (norm.rfind("/Engine/", 0) != 0 && norm.rfind("/Script/", 0) != 0) {
        size_t second_slash = norm.find('/', 1);
        if (second_slash != std::string::npos && second_slash + 1 < norm.size()) {
            std::string plugin_name = norm.substr(1, second_slash - 1);
            std::string rel = norm.substr(second_slash + 1);
            fs::path proj_dir = fs::path(FPaths::ProjectDir().Std());
            if (!proj_dir.empty()) {
                fs::path direct = proj_dir / "Plugins" / plugin_name / "Content" / (rel + ext);
                if (fs::is_regular_file(direct, ec)) return direct.string();
                // Also probe one level deeper (e.g. Plugins/GameFeatures/<PluginName>/Content/...)
                fs::path plugins_root = proj_dir / "Plugins";
                if (fs::is_directory(plugins_root, ec)) {
                    for (const auto& ent : fs::directory_iterator(plugins_root, ec)) {
                        if (!ent.is_directory(ec)) continue;
                        fs::path nested = ent.path() / plugin_name / "Content" / (rel + ext);
                        if (fs::is_regular_file(nested, ec)) return nested.string();
                    }
                }
            }
        }
    }
    return {};
}

} // namespace

std::string ResolveContentPackagePathToDisk(const std::string& raw_path, const char* ext) {
    return ResolvePackagePathToDisk(raw_path, ext ? ext : ".uasset");
}

bool LoadUAssetFile(const std::string& file_path, ParsedUAsset& out,
                    bool decode_payloads, std::string* out_error,
                    int max_texture_dim) {
    out = ParsedUAsset{};
    out.asset_id = Uuid7::New();
    out.file_path = file_path;

    MappedFileView bytes;
    if (!bytes.Open(file_path)) {
        if (out_error) *out_error = "Failed to open .uasset: " + file_path;
        return false;
    }

    size_t end_of_exports = 0;
    if (!ParsePackageHeaderAndTables(bytes.data(), bytes.size(), out, end_of_exports, out_error)) {
        return false;
    }

    // 4. Parse FPackageTrailer (immediately after EndOfExports + 4B tag 0x9E2A83C1)
    size_t trailer_pos = end_of_exports + 4;
    size_t payloads_base = 0;
    if (trailer_pos + 24 <= bytes.size()) {
        uint64_t ttag = 0;
        std::memcpy(&ttag, bytes.data() + trailer_pos, 8);
        if (ttag == 0xD1C43B2E80A5F697ULL) {
            BinReader tr(bytes.data(), bytes.size(), trailer_pos + 8);
            (void)tr.Read<uint32_t>(); // version (2)
            uint32_t hlen = tr.Read<uint32_t>();
            int64_t plen = tr.Read<int64_t>();
            int32_t pcnt = tr.Read<int32_t>();
            payloads_base = trailer_pos + hlen;
            if (pcnt > 0 && pcnt < 1024 && plen > 0) {
                for (int32_t i = 0; i < pcnt; ++i) {
                    UAssetTrailerEntry ent;
                    tr.ReadBytes(ent.io_hash, 20);
                    ent.offset = tr.Read<int64_t>();
                    ent.compressed_size = tr.Read<int64_t>();
                    ent.raw_size = tr.Read<int64_t>();
                    tr.Skip(5); // flags + access mode
                    out.trailer_entries.push_back(ent);
                }
            }
        }
    }

    if (!decode_payloads) return true;

    // Helper to decompress the largest (or first) VioLZ payload from trailer
    auto decompress_trailer_payload = [&](std::vector<uint8_t>& raw_out, size_t entry_index = 0) -> bool {
        if (entry_index >= out.trailer_entries.size()) return false;
        const auto& ent = out.trailer_entries[entry_index];
        size_t off = payloads_base + static_cast<size_t>(ent.offset);
        size_t csz = static_cast<size_t>(ent.compressed_size);
        if (off + csz > bytes.size()) return false;
        if (csz >= 4 && bytes[off] == 0xB7 && bytes[off + 1] == 0x75 && bytes[off + 2] == 0x63 && bytes[off + 3] == 0x62) {
            return DecompressCompressedBuffer(bytes.data() + off, csz, raw_out, nullptr, true, out_error);
        }
        raw_out.assign(bytes.data() + off, bytes.data() + off + csz);
        return true;
    };

    // 5. Decode asset-specific payloads
    for (const auto& exp : out.exports) {
        size_t s0 = static_cast<size_t>(exp.serial_offset);
        size_t s1 = s0 + static_cast<size_t>(exp.serial_size);
        if (s1 > bytes.size()) continue;

        if (exp.class_name == "StaticMesh") {
            out.has_static_mesh = true;
            // Decompress FMeshDescription from trailer (pick largest entry if multiple LODs/HiRes)
            if (!out.trailer_entries.empty()) {
                size_t best_idx = 0;
                for (size_t i = 1; i < out.trailer_entries.size(); ++i) {
                    if (out.trailer_entries[i].raw_size > out.trailer_entries[best_idx].raw_size) best_idx = i;
                }
                std::vector<uint8_t> md_raw;
                if (decompress_trailer_payload(md_raw, best_idx)) {
                    ParseFMeshDescription(md_raw, out.mesh);
                }
            }
            BindMeshMaterialsToSlots(bytes.data(), s0, s1, out);
        } else if (exp.class_name == "SkeletalMesh") {
            out.has_skeletal_mesh = true;
            BinReader sr(bytes.data(), bytes.size(), s0);
            std::vector<ParsedProp> props;
            ParseTaggedProperties(sr, s1, out.names, props, true, out.package_format_version);
            for (const auto& pr : props) {
                if (pr.name == "Skeleton" && pr.size == 4) {
                    int32_t idx = 0;
                    std::memcpy(&idx, bytes.data() + pr.value_offset, 4);
                    out.skeleton_asset_path = ResolvePackageIndexPath(idx, out);
                }
            }
            // Decompress SkeletalMeshDescription from trailer (UE 5.4+), or parse inline UE 5.0-5.3 FSkeletalMeshLODModel
            if (!out.trailer_entries.empty()) {
                std::vector<uint8_t> md_raw;
                if (decompress_trailer_payload(md_raw, 0)) {
                    ParseFMeshDescription(md_raw, out.mesh);
                }
            }
            BindMeshMaterialsToSlots(bytes.data(), s0, s1, out);
            // Also try loading ReferenceSkeleton from companion *_Skeleton.uasset or inline post-props
            // Scan post-props for FReferenceSkeleton (immediately after FBoxSphereBounds + TArray<FSkeletalMaterial>)
            size_t after_p = sr.Pos();
            // Look for bone count matching skeleton: first bone has parent_index == -1 (0xFFFFFFFF)
            for (size_t probe = after_p; probe + 20 <= std::min(s1, after_p + 4096); probe += 1) {
                int32_t bcnt = 0, name_idx = 0, name_num = 0, parent = 0;
                std::memcpy(&bcnt, bytes.data() + probe, 4);
                std::memcpy(&name_idx, bytes.data() + probe + 4, 4);
                std::memcpy(&name_num, bytes.data() + probe + 8, 4);
                std::memcpy(&parent, bytes.data() + probe + 12, 4);
                if (bcnt >= 2 && bcnt <= 512 && parent == -1 && name_num == 0 &&
                    name_idx >= 0 && static_cast<size_t>(name_idx) < out.names.size()) {
                    // Verify ExportName string matches NameMap[name_idx]!
                    int32_t slen = 0;
                    std::memcpy(&slen, bytes.data() + probe + 16, 4);
                    const std::string& bn = out.names[static_cast<size_t>(name_idx)];
                    if (slen == static_cast<int32_t>(bn.size() + 1) &&
                        probe + 20 + bn.size() <= s1 &&
                        std::memcmp(bytes.data() + probe + 20, bn.data(), bn.size()) == 0) {
                        BinReader br(bytes.data(), bytes.size(), probe);
                        if (ParseReferenceSkeleton(br, s1, out.names, out.bones)) {
                            break;
                        }
                    }
                }
            }
            // Fallback for UE 5.0-5.3 SkeletalMeshes whose LOD0 geometry lives inline as 136-byte FSoftSkinVertex sections
            if (out.mesh.positions.empty() && s1 > s0 + 512) {
                constexpr size_t kSoftVertSize = 136u;
                auto isValidSoftVert = [&](size_t off) -> bool {
                    if (off + kSoftVertSize > s1) return false;
                    float pos[3], tx[3], ty[3], tz[4], uv[2];
                    std::memcpy(pos, bytes.data() + off, 12);
                    std::memcpy(tx,  bytes.data() + off + 12, 12);
                    std::memcpy(ty,  bytes.data() + off + 24, 12);
                    std::memcpy(tz,  bytes.data() + off + 36, 16);
                    std::memcpy(uv,  bytes.data() + off + 52, 8);
                    for (int k = 0; k < 3; ++k) {
                        if (!std::isfinite(pos[k]) || std::fabs(pos[k]) > 1e6f) return false;
                        if (!std::isfinite(tx[k]) || !std::isfinite(ty[k]) || !std::isfinite(tz[k])) return false;
                    }
                    if (!std::isfinite(uv[0]) || !std::isfinite(uv[1]) ||
                        std::fabs(uv[0]) > 1000.0f || std::fabs(uv[1]) > 1000.0f) return false;
                    if (!std::isfinite(tz[3]) || std::fabs(std::fabs(tz[3]) - 1.0f) > 0.25f) return false;
                    float tx2 = tx[0]*tx[0] + tx[1]*tx[1] + tx[2]*tx[2];
                    float ty2 = ty[0]*ty[0] + ty[1]*ty[1] + ty[2]*ty[2];
                    float tz2 = tz[0]*tz[0] + tz[1]*tz[1] + tz[2]*tz[2];
                    if (tx2 < 0.25f || tx2 > 2.25f || ty2 < 0.25f || ty2 > 2.25f || tz2 < 0.25f || tz2 > 2.25f) return false;
                    float d_xz = std::fabs(tx[0]*tz[0] + tx[1]*tz[1] + tx[2]*tz[2]);
                    float d_yz = std::fabs(ty[0]*tz[0] + ty[1]*tz[1] + ty[2]*tz[2]);
                    if (d_xz > 0.45f || d_yz > 0.45f) return false;
                    uint16_t wts[12];
                    std::memcpy(wts, bytes.data() + off + 112, 24);
                    uint32_t wsum = 0;
                    for (int k = 0; k < 12; ++k) wsum += wts[k];
                    return (wsum >= 65000u && wsum <= 66000u);
                };

                struct LegacySkelSec {
                    size_t verts_off = 0;
                    uint32_t vert_count = 0;
                    uint16_t mat_idx = 0;
                    uint32_t base_idx = 0;
                    uint32_t num_tris = 0;
                    std::vector<uint16_t> bone_map;
                };
                std::vector<LegacySkelSec> secs;
                size_t scan = s0;
                const size_t max_scan = std::min(s1, s0 + 512u * 1024u);
                while (scan + 4 + kSoftVertSize * 3 <= max_scan) {
                    uint32_t cnt = 0;
                    std::memcpy(&cnt, bytes.data() + scan, 4);
                    if (cnt >= 3u && cnt <= 250000u && scan + 4 + static_cast<size_t>(cnt) * kSoftVertSize <= s1) {
                        const size_t voff = scan + 4;
                        if (isValidSoftVert(voff) &&
                            isValidSoftVert(voff + kSoftVertSize) &&
                            isValidSoftVert(voff + 2 * kSoftVertSize) &&
                            isValidSoftVert(voff + static_cast<size_t>(cnt - 1u) * kSoftVertSize)) {
                            LegacySkelSec ls{};
                            ls.verts_off = voff;
                            ls.vert_count = cnt;
                            // Try recovering MaterialIndex / BaseIndex / NumTriangles ~24-34B before count
                            if (scan >= s0 + 36) {
                                for (size_t back = 20; back <= 36; ++back) {
                                    uint32_t cand_tris = 0, cand_base = 0;
                                    uint16_t cand_mat = 0;
                                    std::memcpy(&cand_mat, bytes.data() + scan - back - 6, 2);
                                    std::memcpy(&cand_base, bytes.data() + scan - back - 4, 4);
                                    std::memcpy(&cand_tris, bytes.data() + scan - back, 4);
                                    if (cand_mat < 64u && cand_tris >= cnt / 4u && cand_tris <= cnt * 6u && cand_base <= 1000000u) {
                                        ls.mat_idx = cand_mat;
                                        ls.base_idx = cand_base;
                                        ls.num_tris = cand_tris;
                                        break;
                                    }
                                }
                            }
                            const size_t after_v = voff + static_cast<size_t>(cnt) * kSoftVertSize;
                            // Read BoneMap (TArray<uint16>) right after SoftVertices (+4B empty RigidVertices count)
                            for (size_t bm_off : {after_v + 4u, after_v, after_v + 8u}) {
                                if (bm_off + 4 <= s1) {
                                    uint32_t bm_cnt = 0;
                                    std::memcpy(&bm_cnt, bytes.data() + bm_off, 4);
                                    const size_t max_b = std::max<size_t>(out.bones.size(), 512u);
                                    if (bm_cnt >= 1u && bm_cnt <= 512u && bm_off + 4 + bm_cnt * 2 <= s1) {
                                        std::vector<uint16_t> bm(bm_cnt);
                                        std::memcpy(bm.data(), bytes.data() + bm_off + 4, bm_cnt * 2);
                                        bool ok_bm = true;
                                        for (uint16_t b : bm) {
                                            if (b >= max_b) { ok_bm = false; break; }
                                        }
                                        if (ok_bm) {
                                            ls.bone_map = std::move(bm);
                                            break;
                                        }
                                    }
                                }
                            }
                            secs.push_back(std::move(ls));
                            // Look briefly after this section for any sibling LOD0 sections before IndexBuffer
                            scan = after_v;
                            break; // LOD0 primary section captured (multi-section continuation checked below)
                        }
                    }
                    scan += 1;
                }

                if (!secs.empty()) {
                    // Check for any additional LOD0 sections immediately following before the IndexBuffer
                    const size_t first_after = secs.back().verts_off + static_cast<size_t>(secs.back().vert_count) * kSoftVertSize;
                    size_t total_verts = secs[0].vert_count;
                    size_t total_expected_tris = secs[0].num_tris;
                    size_t idx_search_start = first_after;
                    // Search for LOD0 uint32 IndexBuffer (count == total_expected_tris*3, or valid triangle indices < total_verts)
                    const size_t idx_search_end = std::min(s1, first_after + 512u * 1024u);
                    size_t found_ib_off = 0;
                    uint32_t found_ib_cnt = 0;
                    for (size_t q = idx_search_start; q + 16 <= idx_search_end; ++q) {
                        uint32_t ic = 0;
                        std::memcpy(&ic, bytes.data() + q, 4);
                        const bool exact_match = (total_expected_tris > 0 && ic == total_expected_tris * 3u);
                        const bool plausible = (ic >= total_verts && ic <= total_verts * 12u && (ic % 3u) == 0u);
                        if ((exact_match || plausible) && q + 4 + static_cast<size_t>(ic) * 4u <= s1) {
                            bool all_ok = true;
                            const uint32_t sample_tris = std::min<uint32_t>(ic / 3u, 16u);
                            uint32_t non_degen = 0;
                            for (uint32_t t = 0; t < sample_tris; ++t) {
                                uint32_t tri[3];
                                std::memcpy(tri, bytes.data() + q + 4 + static_cast<size_t>(t) * 12u, 12);
                                if (tri[0] >= total_verts || tri[1] >= total_verts || tri[2] >= total_verts) {
                                    all_ok = false; break;
                                }
                                if (tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]) non_degen++;
                            }
                            if (all_ok && non_degen >= std::min<uint32_t>(sample_tris, 3u)) {
                                found_ib_off = q + 4;
                                found_ib_cnt = ic;
                                if (exact_match) break;
                            }
                        }
                    }

                    if (found_ib_cnt >= 3u) {
                        out.mesh.positions.reserve(total_verts);
                        out.mesh.normals.reserve(total_verts);
                        out.mesh.tangents.reserve(total_verts);
                        out.mesh.uvs.reserve(total_verts);
                        out.mesh.colors.reserve(total_verts);
                        out.mesh.source_vertex_id.reserve(total_verts);
                        out.mesh.skin_weights.reserve(total_verts);
                        out.mesh.bounds = FBox();

                        uint32_t vbase = 0;
                        for (const auto& ls : secs) {
                            for (uint32_t vi = 0; vi < ls.vert_count; ++vi) {
                                const uint8_t* vp = bytes.data() + ls.verts_off + static_cast<size_t>(vi) * kSoftVertSize;
                                float pos[3], tx[3], tz[4], uv[2];
                                uint8_t col[4];
                                uint16_t ibones[12], iweights[12];
                                std::memcpy(pos, vp + 0, 12);
                                std::memcpy(tx,  vp + 12, 12);
                                std::memcpy(tz,  vp + 36, 16);
                                std::memcpy(uv,  vp + 52, 8);
                                std::memcpy(col, vp + 84, 4);
                                std::memcpy(ibones,   vp + 88, 24);
                                std::memcpy(iweights, vp + 112, 24);

                                FVector3f p3(pos[0], pos[1], pos[2]);
                                FVector3f n3(tz[0], tz[1], tz[2]);
                                float nlen = std::sqrt(n3.X*n3.X + n3.Y*n3.Y + n3.Z*n3.Z);
                                if (nlen > 1e-6f) { n3.X /= nlen; n3.Y /= nlen; n3.Z /= nlen; } else { n3 = FVector3f(0, 0, 1); }
                                FVector3f t3(tx[0], tx[1], tx[2]);
                                float tlen = std::sqrt(t3.X*t3.X + t3.Y*t3.Y + t3.Z*t3.Z);
                                if (tlen > 1e-6f) { t3.X /= tlen; t3.Y /= tlen; t3.Z /= tlen; } else { t3 = FVector3f(1, 0, 0); }

                                out.mesh.positions.push_back(p3);
                                out.mesh.normals.push_back(n3);
                                out.mesh.tangents.push_back(t3);
                                out.mesh.uvs.push_back(FVector2f(uv[0], uv[1]));
                                out.mesh.colors.push_back(FColor(col[2], col[1], col[0], col[3]));
                                out.mesh.source_vertex_id.push_back(vbase + vi);
                                out.mesh.bounds += FVector(p3.X, p3.Y, p3.Z);

                                ParsedSkinInfluence inf{};
                                float wsum = 0.0f;
                                for (int k = 0; k < 8; ++k) {
                                    uint16_t raw_b = ibones[k];
                                    uint16_t mapped_b = (!ls.bone_map.empty() && raw_b < ls.bone_map.size())
                                        ? ls.bone_map[raw_b] : raw_b;
                                    float fw = static_cast<float>(iweights[k]) * (1.0f / 65535.0f);
                                    inf.bone_indices[k] = mapped_b;
                                    inf.bone_weights[k] = fw;
                                    wsum += fw;
                                }
                                if (wsum > 1e-5f) {
                                    for (int k = 0; k < 8; ++k) inf.bone_weights[k] /= wsum;
                                } else {
                                    inf.bone_weights[0] = 1.0f;
                                }
                                out.mesh.skin_weights.push_back(inf);
                            }
                            vbase += ls.vert_count;
                        }

                        out.mesh.indices.resize(found_ib_cnt);
                        std::memcpy(out.mesh.indices.data(), bytes.data() + found_ib_off, static_cast<size_t>(found_ib_cnt) * 4u);
                        out.mesh.raw_vertex_count = static_cast<uint32_t>(out.mesh.positions.size());
                        out.mesh.triangle_count = found_ib_cnt / 3u;
                        out.mesh.triangle_material_slot.assign(out.mesh.triangle_count, 0);
                        ParsedMeshSection sec{};
                        sec.material_index = 0;
                        sec.first_index = 0;
                        sec.index_count = found_ib_cnt;
                        out.mesh.sections.push_back(sec);
                    }
                }
            }
        } else if (exp.class_name == "Skeleton") {
            out.has_skeleton = true;
            BinReader sr(bytes.data(), bytes.size(), s0);
            std::vector<ParsedProp> props;
            ParseTaggedProperties(sr, s1, out.names, props, true, out.package_format_version);
            sr.Skip(4); // bHasGuid(0)
            ParseReferenceSkeleton(sr, s1, out.names, out.bones);
        } else if (exp.class_name == "MorphTarget") {
            ParsedMorphTarget mt;
            if (ParseMorphTargetExport(bytes.data(), bytes.size(), exp, out.names, out.package_format_version, mt)) {
                out.morph_targets.push_back(std::move(mt));
            }
        } else if (exp.class_name == "Texture2D") {
            out.has_texture = true;
            std::string compression_format;
            BinReader sr(bytes.data(), bytes.size(), s0);
            std::vector<ParsedProp> props;
            ParseTaggedProperties(sr, s1, out.names, props, true, out.package_format_version);
            for (const auto& pr : props) {
                if (pr.name == "Source") {
                    BinReader subr(bytes.data(), bytes.size(), pr.value_offset);
                    std::vector<ParsedProp> sprops;
                    ParseTaggedProperties(subr, pr.value_offset + static_cast<size_t>(pr.size), out.names, sprops, false, out.package_format_version);
                    for (const auto& sp : sprops) {
                        if (sp.name == "SizeX" && sp.size == 4) std::memcpy(&out.texture.width, bytes.data() + sp.value_offset, 4);
                        else if (sp.name == "SizeY" && sp.size == 4) std::memcpy(&out.texture.height, bytes.data() + sp.value_offset, 4);
                        else if (sp.name == "Format" && sp.size == 8) {
                            BinReader fr(bytes.data(), bytes.size(), sp.value_offset);
                            out.texture.source_format = fr.ReadFName(out.names);
                        } else if (sp.name == "CompressionFormat" && sp.size == 8) {
                            BinReader cfr(bytes.data(), bytes.size(), sp.value_offset);
                            compression_format = cfr.ReadFName(out.names);
                        }
                    }
                }
            }
            if (compression_format.empty() &&
                std::find(out.names.begin(), out.names.end(), "TSCF_UEDELTA") != out.names.end()) {
                compression_format = "TSCF_UEDELTA";
            }
            if (!out.trailer_entries.empty() && out.texture.width > 0 && out.texture.height > 0) {
                std::vector<uint8_t> pix;
                if (decompress_trailer_payload(pix, 0)) {
                    static constexpr uint8_t kPngSig[8] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
                    if (pix.size() >= 33u && std::memcmp(pix.data(), kPngSig, 8) == 0) {
                        int pw = 0, ph = 0;
                        std::vector<uint8_t> decoded;
                        if (DecodePngToRGBA8(pix.data(), pix.size(), pw, ph, decoded) &&
                            pw > 0 && ph > 0 && !decoded.empty()) {
                            if (out.texture.source_format == "TSF_BGRA8") {
                                const size_t npix = static_cast<size_t>(pw) * static_cast<size_t>(ph);
                                for (size_t i = 0; i < npix; ++i) {
                                    std::swap(decoded[i * 4 + 0], decoded[i * 4 + 2]);
                                }
                            }
                            out.texture.width = pw;
                            out.texture.height = ph;
                            out.texture.rgba8_pixels = std::move(decoded);
                        }
                    }
                    if (out.texture.rgba8_pixels.empty()) {
                        if (compression_format == "TSCF_UEDELTA") {
                            size_t bpp = 4;
                            if (out.texture.source_format == "TSF_G8") bpp = 1;
                            else if (out.texture.source_format == "TSF_RGBA16") bpp = 8;
                            const size_t row_bytes = static_cast<size_t>(out.texture.width) * bpp;
                            const int stripe_rows = std::max(32, 32768 / std::max(1, out.texture.width));
                            if (pix.size() >= row_bytes * static_cast<size_t>(out.texture.height)) {
                                for (int y = 0; y < out.texture.height; ++y) {
                                    if ((y % stripe_rows) == 0) continue;
                                    uint8_t* dst_row = pix.data() + static_cast<size_t>(y) * row_bytes;
                                    const uint8_t* prev_row = pix.data() + static_cast<size_t>(y - 1) * row_bytes;
                                    for (size_t x = 0; x < row_bytes; ++x) {
                                        dst_row[x] = static_cast<uint8_t>(dst_row[x] + prev_row[x]);
                                    }
                                }
                            }
                        }
                        const int sw = out.texture.width;
                        const int sh = out.texture.height;
                        int step = 1;
                        if (max_texture_dim > 0) {
                            while (((sw / step) > max_texture_dim || (sh / step) > max_texture_dim) &&
                                   (sw / (step * 2)) >= 1 && (sh / (step * 2)) >= 1) {
                                step *= 2;
                            }
                        }
                        const int dw = std::max(1, sw / step);
                        const int dh = std::max(1, sh / step);
                        const size_t npix = static_cast<size_t>(sw) * static_cast<size_t>(sh);
                        const size_t dnpix = static_cast<size_t>(dw) * static_cast<size_t>(dh);
                        if (out.texture.source_format == "TSF_BGRA8" && pix.size() >= npix * 4) {
                            out.texture.rgba8_pixels.resize(dnpix * 4, 255);
                            if (step == 1) {
                                for (size_t i = 0; i < npix; ++i) {
                                    out.texture.rgba8_pixels[i * 4 + 0] = pix[i * 4 + 2];
                                    out.texture.rgba8_pixels[i * 4 + 1] = pix[i * 4 + 1];
                                    out.texture.rgba8_pixels[i * 4 + 2] = pix[i * 4 + 0];
                                    out.texture.rgba8_pixels[i * 4 + 3] = pix[i * 4 + 3];
                                }
                            } else {
                                const uint32_t area = static_cast<uint32_t>(step * step);
                                const uint32_t half_area = area >> 1u;
                                for (int dy = 0; dy < dh; ++dy) {
                                    for (int dx = 0; dx < dw; ++dx) {
                                        uint32_t sr = 0, sg = 0, sb = 0, sa = 0;
                                        for (int oy = 0; oy < step; ++oy) {
                                            const size_t row_off = static_cast<size_t>(dy * step + oy) * static_cast<size_t>(sw);
                                            for (int ox = 0; ox < step; ++ox) {
                                                const size_t si = (row_off + static_cast<size_t>(dx * step + ox)) * 4u;
                                                sb += pix[si + 0];
                                                sg += pix[si + 1];
                                                sr += pix[si + 2];
                                                sa += pix[si + 3];
                                            }
                                        }
                                        const size_t di = (static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)) * 4u;
                                        out.texture.rgba8_pixels[di + 0] = static_cast<uint8_t>((sr + half_area) / area);
                                        out.texture.rgba8_pixels[di + 1] = static_cast<uint8_t>((sg + half_area) / area);
                                        out.texture.rgba8_pixels[di + 2] = static_cast<uint8_t>((sb + half_area) / area);
                                        out.texture.rgba8_pixels[di + 3] = static_cast<uint8_t>((sa + half_area) / area);
                                    }
                                }
                                out.texture.width = dw;
                                out.texture.height = dh;
                            }
                        } else if (out.texture.source_format == "TSF_G8" && pix.size() >= npix) {
                            out.texture.rgba8_pixels.resize(dnpix * 4, 255);
                            if (step == 1) {
                                for (size_t i = 0; i < npix; ++i) {
                                    uint8_t g = pix[i];
                                    out.texture.rgba8_pixels[i * 4 + 0] = g;
                                    out.texture.rgba8_pixels[i * 4 + 1] = g;
                                    out.texture.rgba8_pixels[i * 4 + 2] = g;
                                    out.texture.rgba8_pixels[i * 4 + 3] = 255;
                                }
                            } else {
                                const uint32_t area = static_cast<uint32_t>(step * step);
                                const uint32_t half_area = area >> 1u;
                                for (int dy = 0; dy < dh; ++dy) {
                                    for (int dx = 0; dx < dw; ++dx) {
                                        uint32_t sg = 0;
                                        for (int oy = 0; oy < step; ++oy) {
                                            const size_t row_off = static_cast<size_t>(dy * step + oy) * static_cast<size_t>(sw);
                                            for (int ox = 0; ox < step; ++ox) {
                                                sg += pix[row_off + static_cast<size_t>(dx * step + ox)];
                                            }
                                        }
                                        uint8_t g = static_cast<uint8_t>((sg + half_area) / area);
                                        const size_t di = (static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)) * 4u;
                                        out.texture.rgba8_pixels[di + 0] = g;
                                        out.texture.rgba8_pixels[di + 1] = g;
                                        out.texture.rgba8_pixels[di + 2] = g;
                                        out.texture.rgba8_pixels[di + 3] = 255;
                                    }
                                }
                                out.texture.width = dw;
                                out.texture.height = dh;
                            }
                        } else if (out.texture.source_format == "TSF_RGBA16" && pix.size() >= npix * 8) {
                            out.texture.rgba8_pixels.resize(dnpix * 4, 255);
                            if (step == 1) {
                                for (size_t i = 0; i < npix; ++i) {
                                    out.texture.rgba8_pixels[i * 4 + 0] = pix[i * 8 + 1];
                                    out.texture.rgba8_pixels[i * 4 + 1] = pix[i * 8 + 3];
                                    out.texture.rgba8_pixels[i * 4 + 2] = pix[i * 8 + 5];
                                    out.texture.rgba8_pixels[i * 4 + 3] = pix[i * 8 + 7];
                                }
                            } else {
                                const uint32_t area = static_cast<uint32_t>(step * step);
                                const uint32_t half_area = area >> 1u;
                                for (int dy = 0; dy < dh; ++dy) {
                                    for (int dx = 0; dx < dw; ++dx) {
                                        uint32_t sr = 0, sg = 0, sb = 0, sa = 0;
                                        for (int oy = 0; oy < step; ++oy) {
                                            const size_t row_off = static_cast<size_t>(dy * step + oy) * static_cast<size_t>(sw);
                                            for (int ox = 0; ox < step; ++ox) {
                                                const size_t si = (row_off + static_cast<size_t>(dx * step + ox)) * 8u;
                                                sr += pix[si + 1];
                                                sg += pix[si + 3];
                                                sb += pix[si + 5];
                                                sa += pix[si + 7];
                                            }
                                        }
                                        const size_t di = (static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)) * 4u;
                                        out.texture.rgba8_pixels[di + 0] = static_cast<uint8_t>((sr + half_area) / area);
                                        out.texture.rgba8_pixels[di + 1] = static_cast<uint8_t>((sg + half_area) / area);
                                        out.texture.rgba8_pixels[di + 2] = static_cast<uint8_t>((sb + half_area) / area);
                                        out.texture.rgba8_pixels[di + 3] = static_cast<uint8_t>((sa + half_area) / area);
                                    }
                                }
                                out.texture.width = dw;
                                out.texture.height = dh;
                            }
                        } else {
                            ECompressedTexFormat cfmt = ECompressedTexFormat::Unknown;
                            if (out.texture.source_format == "PF_DXT1") cfmt = ECompressedTexFormat::BC1_DXT1;
                            else if (out.texture.source_format == "PF_DXT5") cfmt = ECompressedTexFormat::BC3_DXT5;
                            else if (out.texture.source_format == "PF_BC4") cfmt = ECompressedTexFormat::BC4_ATI1;
                            else if (out.texture.source_format == "PF_BC5") cfmt = ECompressedTexFormat::BC5_ATI2;
                            else if (out.texture.source_format == "PF_BC7") cfmt = ECompressedTexFormat::BC7;
                            else if (out.texture.source_format == "PF_ASTC_4x4") cfmt = ECompressedTexFormat::ASTC_4x4;
                            else if (out.texture.source_format == "PF_ASTC_6x6") cfmt = ECompressedTexFormat::ASTC_6x6;
                            else if (out.texture.source_format == "PF_ASTC_8x8") cfmt = ECompressedTexFormat::ASTC_8x8;

                            if (cfmt != ECompressedTexFormat::Unknown) {
                                out.texture.rgba8_pixels.resize(npix * 4, 255);
                                DecodeCompressedTextureToRGBA8(cfmt, out.texture.width, out.texture.height,
                                                               pix.data(), pix.size(), out.texture.rgba8_pixels);
                            } else if (pix.size() >= npix * 4) {
                                out.texture.rgba8_pixels.resize(npix * 4, 255);
                                std::memcpy(out.texture.rgba8_pixels.data(), pix.data(), npix * 4);
                            }
                        }
                    }
                }
            }
            // Fallback for UE4 / embedded-source PNG bulk data (chunked-zlib 2048x2048 PNG first, then raw PNG scan)
            if (out.texture.rgba8_pixels.empty()) {
                static constexpr uint8_t kPngSig[8] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
                std::vector<uint8_t> bulk_raw;
                if (DecompressUE4ChunkedZlib(bytes.data(), bytes.size(), s0, bulk_raw) &&
                    bulk_raw.size() >= 33u && std::memcmp(bulk_raw.data(), kPngSig, 8) == 0) {
                    int pw = 0, ph = 0;
                    std::vector<uint8_t> decoded;
                    if (DecodePngToRGBA8(bulk_raw.data(), bulk_raw.size(), pw, ph, decoded) &&
                        pw > 0 && ph > 0 && !decoded.empty()) {
                        out.texture.width = pw;
                        out.texture.height = ph;
                        out.texture.source_format = "PNG";
                        out.texture.rgba8_pixels = std::move(decoded);
                    }
                }
                if (out.texture.rgba8_pixels.empty()) {
                    auto scanPngRange = [&](size_t r0, size_t r1) -> bool {
                        for (size_t off = r0; off + 33u <= r1; ++off) {
                            if (bytes[off] == 0x89u && std::memcmp(bytes.data() + off, kPngSig, 8) == 0) {
                                int pw = 0, ph = 0;
                                std::vector<uint8_t> decoded;
                                if (DecodePngToRGBA8(bytes.data() + off, bytes.size() - off, pw, ph, decoded) &&
                                    pw > 0 && ph > 0 && !decoded.empty()) {
                                    out.texture.width = pw;
                                    out.texture.height = ph;
                                    out.texture.source_format = "PNG";
                                    out.texture.rgba8_pixels = std::move(decoded);
                                    return true;
                                }
                            }
                        }
                        return false;
                    };
                    if (!scanPngRange(s0, bytes.size())) {
                        scanPngRange(0u, std::min(s0, bytes.size()));
                    }
                }
            }
        } else if (exp.class_name == "Material" || exp.class_name == "MaterialInstanceConstant" ||
                   exp.class_name == "MaterialFunction") {
            out.has_material = true;
            out.material.is_instance = (exp.class_name == "MaterialInstanceConstant");
            ParseMaterialParams(bytes.data(), bytes.size(), s0, s1, out, out.material);
        } else if (exp.class_name == "MaterialParameterCollection") {
            out.has_mpc = true;
            out.mpc.name = exp.object_name;
            BinReader mr(bytes.data(), bytes.size(), s0);
            std::vector<ParsedProp> mprops;
            ParseTaggedProperties(mr, s1, out.names, mprops, true, out.package_format_version);
            for (const auto& mp : mprops) {
                if ((mp.name == "ScalarParameters" || mp.name == "VectorParameters") && mp.size >= 4) {
                    BinReader ar(bytes.data(), bytes.size(), mp.value_offset);
                    int32_t cnt = ar.Read<int32_t>();
                    size_t arr_end = mp.value_offset + static_cast<size_t>(mp.size);
                    // Classic UE 4/5.0-5.3 ArrayProperty<StructProperty> embeds a single inner FPropertyTag (49B) after count
                    if (out.package_format_version < 1013 && ar.Pos() + 49 <= arr_end) {
                        size_t save_pos = ar.Pos();
                        std::string inner_name = ar.ReadFName(out.names);
                        std::string inner_type = ar.ReadFName(out.names);
                        if (inner_type == "StructProperty") {
                            ar.Skip(4 + 4 + 8 + 16); // size + array_idx + struct_name + struct_guid
                            uint8_t has_g = ar.Read<uint8_t>();
                            if (has_g != 0) ar.Skip(16);
                        } else {
                            ar.Seek(save_pos);
                        }
                    }
                    for (int32_t pi = 0; pi < cnt && pi < 128 && ar.Pos() < arr_end; ++pi) {
                        std::vector<ParsedProp> elem_props;
                        if (!ParseTaggedProperties(ar, arr_end, out.names, elem_props, false, out.package_format_version)) break;
                        std::string pname;
                        float sval = 0.0f;
                        FLinearColor vval = FLinearColor::White;
                        for (const auto& ep : elem_props) {
                            if (ep.name == "ParameterName" && ep.size >= 8) {
                                BinReader nr(bytes.data(), bytes.size(), ep.value_offset);
                                pname = nr.ReadFName(out.names);
                            } else if (ep.name == "DefaultValue" && ep.size == 4 && mp.name == "ScalarParameters") {
                                std::memcpy(&sval, bytes.data() + ep.value_offset, 4);
                            } else if (ep.name == "DefaultValue" && ep.size >= 16 && mp.name == "VectorParameters") {
                                std::memcpy(&vval, bytes.data() + ep.value_offset, 16);
                            }
                        }
                        if (!pname.empty()) {
                            if (mp.name == "ScalarParameters") out.mpc.scalar_params[pname] = sval;
                            else out.mpc.vector_params[pname] = vval;
                        }
                    }
                }
            }
            UMaterialParameterCollection reg_mpc;
            reg_mpc.name = out.mpc.name;
            for (const auto& [k, v] : out.mpc.scalar_params) reg_mpc.SetScalarParameter(k, v);
            for (const auto& [k, v] : out.mpc.vector_params) reg_mpc.SetVectorParameter(k, {v.R, v.G, v.B, v.A});
            std::string norm_pkg = out.package_name;
            if (!norm_pkg.empty() && norm_pkg != "None") {
                MaterialParameterCollectionRegistry::Get().RegisterOrUpdateByPath(norm_pkg, reg_mpc);
            }
        }
    }

    return true;
}

namespace {
static void DecodeTaggedStructToMap(const uint8_t* data,
                                    size_t size,
                                    size_t start_off,
                                    size_t end_off,
                                    const ParsedUAsset& asset,
                                    std::unordered_map<std::string, FReflectedPropValue>& out_map,
                                    int depth);
} // namespace

bool LoadLevelPackageProps(const std::string& file_path, ParsedUAsset& out_asset,
                           std::vector<ParsedExportProps>& out_props,
                           std::string* out_error) {
    out_asset = ParsedUAsset{};
    out_asset.asset_id = Uuid7::New();
    out_asset.file_path = file_path;
    out_props.clear();

    MappedFileView bytes;
    if (!bytes.Open(file_path)) {
        if (out_error) *out_error = "Failed to open package: " + file_path;
        return false;
    }

    size_t end_of_exports = 0;
    if (!ParsePackageHeaderAndTables(bytes.data(), bytes.size(), out_asset, end_of_exports, out_error)) {
        return false;
    }

    out_props.resize(out_asset.exports.size());
    for (size_t i = 0; i < out_asset.exports.size(); ++i) {
        const auto& exp = out_asset.exports[i];
        if (exp.serial_offset < 0 || exp.serial_size <= 0) continue;
        size_t s0 = static_cast<size_t>(exp.serial_offset);
        size_t s1 = s0 + static_cast<size_t>(exp.serial_size);
        if (s1 > bytes.size()) continue;
        ExtractExportPropsFromRange(bytes.data(), bytes.size(), s0, s1, out_asset, out_props[i]);
        // Decode full reflected Blueprint level-instance properties (arrays, structs, soft refs, scalars)
        const std::string& cn = exp.class_name;
        const bool is_bp_instance =
            (cn.size() >= 2 && cn.compare(cn.size() - 2, 2, "_C") == 0) ||
            (cn.rfind("BP_", 0) == 0);
        if (is_bp_instance) {
            DecodeTaggedStructToMap(bytes.data(), bytes.size(), s0, s1, out_asset, out_props[i].custom_props, 0);
        }
    }
    return true;
}

bool InspectBlueprintAsset(const std::string& package_or_disk_path, ParsedBlueprintInfo& out, int max_depth) {
    if (max_depth < 0) return false;
    std::string disk_path = ResolvePackagePathToDisk(package_or_disk_path, ".uasset");
    if (disk_path.empty()) return false;

    ParsedUAsset asset;
    std::vector<ParsedExportProps> props;
    if (!LoadLevelPackageProps(disk_path, asset, props, nullptr)) return false;
    out.blueprint_disk_path = disk_path;

    // 1. Follow parent chain first so child overrides win
    std::string super_path;
    for (const auto& exp : asset.exports) {
        if ((exp.class_name == "BlueprintGeneratedClass" ||
             exp.class_name == "WidgetBlueprintGeneratedClass" ||
             exp.class_name == "AnimBlueprintGeneratedClass") && exp.super_index < 0) {
            super_path = ResolvePackageIndexPath(exp.super_index, asset);
            break;
        }
    }
    if (!super_path.empty()) {
        if (super_path.rfind("/Script/", 0) == 0) {
            out.native_parent_script_path = super_path;
        } else if (super_path.rfind("/Game/", 0) == 0 && max_depth > 0) {
            InspectBlueprintAsset(super_path, out, max_depth - 1);
            out.blueprint_disk_path = disk_path; // preserve leaf blueprint path
        }
    }

    // 1b. Parse SCS_Node hierarchy (ComponentTemplate -> ParentComponentOrVariableName & ChildNodes)
    std::unordered_map<int32_t, std::string> tpl_export_parent_name;
    {
        MappedFileView scs_bytes;
        if (scs_bytes.Open(disk_path)) {
            struct ScsRec {
                int32_t tpl_export = 0;
                std::string var_name;
                std::string parent_var;
                std::vector<int32_t> child_nodes;
            };
            std::unordered_map<int32_t, ScsRec> scs_nodes;
            for (size_t i = 0; i < asset.exports.size(); ++i) {
                const auto& ex = asset.exports[i];
                if (ex.class_name != "SCS_Node" || ex.serial_offset < 0 || ex.serial_size <= 0) continue;
                size_t s0 = static_cast<size_t>(ex.serial_offset);
                size_t s1 = s0 + static_cast<size_t>(ex.serial_size);
                if (s1 > scs_bytes.size()) continue;
                BinReader sr(scs_bytes.data(), scs_bytes.size(), s0);
                std::vector<ParsedProp> sprops;
                ParseTaggedProperties(sr, s1, asset.names, sprops, true, asset.package_format_version);
                ScsRec rec;
                for (const auto& sp : sprops) {
                    if (sp.name == "ComponentTemplate" && sp.size == 4) {
                        std::memcpy(&rec.tpl_export, scs_bytes.data() + sp.value_offset, 4);
                    } else if (sp.name == "InternalVariableName" && sp.size >= 8) {
                        BinReader nr(scs_bytes.data(), scs_bytes.size(), sp.value_offset);
                        rec.var_name = nr.ReadFName(asset.names);
                    } else if (sp.name == "ParentComponentOrVariableName" && sp.size >= 8) {
                        BinReader nr(scs_bytes.data(), scs_bytes.size(), sp.value_offset);
                        rec.parent_var = nr.ReadFName(asset.names);
                    } else if (sp.name == "ChildNodes" && sp.size >= 4) {
                        int32_t cnt = 0;
                        std::memcpy(&cnt, scs_bytes.data() + sp.value_offset, 4);
                        if (cnt > 0 && cnt <= 64 && static_cast<size_t>(sp.size) >= 4u + static_cast<size_t>(cnt) * 4u) {
                            for (int32_t k = 0; k < cnt; ++k) {
                                int32_t cidx = 0;
                                std::memcpy(&cidx, scs_bytes.data() + sp.value_offset + 4u + static_cast<size_t>(k) * 4u, 4);
                                if (cidx > 0) rec.child_nodes.push_back(cidx);
                            }
                        }
                    }
                }
                scs_nodes[static_cast<int32_t>(i) + 1] = std::move(rec);
            }
            for (const auto& [nid, rec] : scs_nodes) {
                if (rec.tpl_export > 0 && !rec.parent_var.empty() && rec.parent_var != "None") {
                    tpl_export_parent_name[rec.tpl_export] = rec.parent_var;
                }
                for (int32_t cn : rec.child_nodes) {
                    auto cit = scs_nodes.find(cn);
                    if (cit != scs_nodes.end() && cit->second.tpl_export > 0 && !rec.var_name.empty()) {
                        tpl_export_parent_name[cit->second.tpl_export] = rec.var_name;
                    }
                }
            }
        }
    }

    // 2. Harvest CDO GameMode properties, Blueprint Function names, and component templates
    auto stripGenSuffix = [](const std::string& name) -> std::string {
        const std::string suffix = "_GEN_VARIABLE";
        if (name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            return name.substr(0, name.size() - suffix.size());
        }
        return name;
    };

    for (size_t i = 0; i < asset.exports.size(); ++i) {
        const auto& exp = asset.exports[i];
        const auto& ep = props[i];
        if (exp.class_name == "Function" && !exp.object_name.empty()) {
            if (std::find(out.function_names.begin(), out.function_names.end(), exp.object_name) == out.function_names.end()) {
                out.function_names.push_back(exp.object_name);
            }
        }
        if (exp.object_name.rfind("Default__", 0) == 0) {
            if (!ep.default_pawn_class_path.empty()) out.default_pawn_class_path = ep.default_pawn_class_path;
            if (!ep.player_controller_class_path.empty()) out.player_controller_class_path = ep.player_controller_class_path;
            if (!ep.hud_class_path.empty()) out.hud_class_path = ep.hud_class_path;
            if (!ep.game_state_class_path.empty()) out.game_state_class_path = ep.game_state_class_path;
            if (!ep.player_state_class_path.empty()) out.player_state_class_path = ep.player_state_class_path;
        }
        if (exp.class_name.find("StaticMeshComponent") != std::string::npos ||
            exp.class_name.find("SkeletalMeshComponent") != std::string::npos ||
            exp.class_name == "SceneComponent") {
            std::string clean_name = stripGenSuffix(exp.object_name);
            std::string parent_nm;
            auto pit = tpl_export_parent_name.find(static_cast<int32_t>(i) + 1);
            if (pit != tpl_export_parent_name.end()) {
                parent_nm = pit->second;
            } else if (ep.attach_parent_index > 0 && static_cast<size_t>(ep.attach_parent_index) <= asset.exports.size()) {
                parent_nm = stripGenSuffix(asset.exports[static_cast<size_t>(ep.attach_parent_index - 1)].object_name);
            }
            auto mergeTemplate = [&](const std::string& key) {
                auto& dst = out.component_templates[key];
                if (!ep.static_mesh_path.empty()) dst.static_mesh_path = ep.static_mesh_path;
                if (!ep.skeletal_mesh_path.empty()) dst.skeletal_mesh_path = ep.skeletal_mesh_path;
                if (!ep.anim_class_path.empty()) dst.anim_class_path = ep.anim_class_path;
                if (!parent_nm.empty()) dst.scs_parent_name = parent_nm;
                if (!ep.override_materials.empty()) dst.override_materials = ep.override_materials;
                if (ep.has_location) { dst.location = ep.location; dst.has_location = true; }
                if (ep.has_rotation) { dst.rotation = ep.rotation; dst.has_rotation = true; }
                if (ep.has_scale) { dst.scale = ep.scale; dst.has_scale = true; }
            };
            mergeTemplate(clean_name);
            if (clean_name != exp.object_name) mergeTemplate(exp.object_name);
        }
    }
    return true;
}

bool InspectAnimBlueprintGraph(const std::string& anim_bp_path, ParsedAnimBPGraph& out_graph) {
    out_graph = ParsedAnimBPGraph{};
    out_graph.asset_path = anim_bp_path;

    // Native persistent .vioanimbp.json fast path (authored by MCP anim_bp_create or on disk)
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string json_disk;
        if (anim_bp_path.size() >= 15 && anim_bp_path.compare(anim_bp_path.size() - 15, 15, ".vioanimbp.json") == 0 &&
            fs::is_regular_file(anim_bp_path, ec)) {
            json_disk = anim_bp_path;
        } else if (fs::is_regular_file(anim_bp_path + ".vioanimbp.json", ec)) {
            json_disk = anim_bp_path + ".vioanimbp.json";
        } else {
            std::string p = ResolvePackagePathToDisk(anim_bp_path, ".vioanimbp.json");
            if (!p.empty() && fs::is_regular_file(p, ec)) {
                json_disk = p;
            } else if (anim_bp_path.rfind("/Game/", 0) == 0) {
                std::string cand = (FPaths::ProjectContentDir() / FString(anim_bp_path.substr(6) + ".vioanimbp.json")).Std();
                if (fs::is_regular_file(cand, ec)) json_disk = cand;
            }
        }
        if (!json_disk.empty()) {
            FString txt;
            TSharedPtr<FJsonObject> root;
            if (FFileHelper::LoadFileToString(txt, json_disk.c_str()) &&
                FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                FString entry_s;
                if (root->TryGetStringField(TEXT("entry_state"), entry_s) && !entry_s.IsEmpty()) {
                    out_graph.entry_state_name = entry_s.Std();
                }
                const TArray<TSharedPtr<FJsonValue>>* states_arr = nullptr;
                if (root->TryGetArrayField(TEXT("states"), states_arr) && states_arr) {
                    for (int32 si = 0; si < states_arr->Num(); ++si) {
                        if (!(*states_arr)[si] || (*states_arr)[si]->Type != EJson::Object) continue;
                        auto so = (*states_arr)[si]->AsObject();
                        FString sname, seq_p, bs_p;
                        so->TryGetStringField(TEXT("name"), sname);
                        if (sname.IsEmpty()) continue;
                        so->TryGetStringField(TEXT("sequence_path"), seq_p);
                        if (seq_p.IsEmpty()) so->TryGetStringField(TEXT("clip_path"), seq_p);
                        so->TryGetStringField(TEXT("blendspace_path"), bs_p);
                        bool loop = true;
                        so->TryGetBoolField(TEXT("loop"), loop);
                        double rate = 1.0;
                        so->TryGetNumberField(TEXT("play_rate"), rate);

                        ParsedAnimBPState st{};
                        st.name = sname.Std();
                        st.sequence_path = seq_p.Std();
                        st.blendspace_path = bs_p.Std();
                        st.loop = loop;
                        st.play_rate = static_cast<float>(rate);
                        out_graph.states.push_back(st);
                        out_graph.state_names.push_back(st.name);
                        if (!st.sequence_path.empty()) out_graph.sequence_paths.push_back(st.sequence_path);
                        if (!st.blendspace_path.empty()) out_graph.blendspace_paths.push_back(st.blendspace_path);
                        if (out_graph.idle_sequence_path.empty() &&
                            (st.name == "Idle" || st.name == "idle" || st.name == out_graph.entry_state_name) &&
                            !st.sequence_path.empty()) {
                            out_graph.idle_sequence_path = st.sequence_path;
                        }
                        if (out_graph.run_sequence_path.empty() &&
                            (st.name == "Run" || st.name == "Walk" || st.name == "Locomotion") &&
                            !st.sequence_path.empty()) {
                            out_graph.run_sequence_path = st.sequence_path;
                        }
                    }
                }
                const TArray<TSharedPtr<FJsonValue>>* trans_arr = nullptr;
                if (root->TryGetArrayField(TEXT("transitions"), trans_arr) && trans_arr) {
                    for (int32 ti = 0; ti < trans_arr->Num(); ++ti) {
                        if (!(*trans_arr)[ti] || (*trans_arr)[ti]->Type != EJson::Object) continue;
                        auto to = (*trans_arr)[ti]->AsObject();
                        FString from_s, to_s, cond_s, op_s;
                        to->TryGetStringField(TEXT("from"), from_s);
                        to->TryGetStringField(TEXT("to"), to_s);
                        if (!to->TryGetStringField(TEXT("condition_var"), cond_s)) {
                            to->TryGetStringField(TEXT("param"), cond_s);
                        }
                        to->TryGetStringField(TEXT("op"), op_s);
                        double thresh = 15.0, xf = 0.15;
                        to->TryGetNumberField(TEXT("threshold"), thresh);
                        if (!to->TryGetNumberField(TEXT("crossfade"), xf)) {
                            to->TryGetNumberField(TEXT("blend_time"), xf);
                        }
                        bool inv = false;
                        to->TryGetBoolField(TEXT("invert"), inv);
                        if (op_s == "<" || op_s == "<=" || op_s == "lt" || op_s == "le" || op_s == "false") {
                            inv = true;
                        }
                        ParsedAnimTransitionRule tr{};
                        tr.from_state = from_s.Std();
                        tr.to_state = to_s.Std();
                        tr.condition_var = cond_s.Std();
                        tr.invert = inv;
                        tr.speed_threshold = static_cast<float>(thresh);
                        tr.crossfade_duration = static_cast<float>(xf);
                        if (!tr.from_state.empty() && !tr.to_state.empty()) {
                            out_graph.transitions.push_back(std::move(tr));
                        }
                    }
                }
                if (out_graph.entry_state_name.empty() && !out_graph.state_names.empty()) {
                    out_graph.entry_state_name = out_graph.state_names[0];
                }
                return !out_graph.states.empty();
            }
        }
    }

    std::string disk_path;
    {
        std::error_code ec;
        if (std::filesystem::is_regular_file(anim_bp_path, ec)) {
            disk_path = anim_bp_path;
        } else {
            disk_path = ResolvePackagePathToDisk(anim_bp_path, ".uasset");
        }
    }
    if (disk_path.empty()) return false;

    ParsedUAsset parsed;
    if (!LoadUAssetFile(disk_path, parsed, false, nullptr)) return false;

    auto addUniqueState = [&](const std::string& s) {
        if (s.empty() || s == "None") return;
        if (std::find(out_graph.state_names.begin(), out_graph.state_names.end(), s) == out_graph.state_names.end()) {
            out_graph.state_names.push_back(s);
        }
    };
    auto addUniqueSlot = [&](const std::string& s) {
        if (s.empty() || s == "None") return;
        if (std::find(out_graph.slot_names.begin(), out_graph.slot_names.end(), s) == out_graph.slot_names.end()) {
            out_graph.slot_names.push_back(s);
        }
    };
    auto addUniqueAimOffset = [&](const std::string& s) {
        if (s.empty() || s == "None") return;
        if (std::find(out_graph.aim_offset_paths.begin(), out_graph.aim_offset_paths.end(), s) == out_graph.aim_offset_paths.end()) {
            out_graph.aim_offset_paths.push_back(s);
        }
    };
    auto addUniqueKismetFn = [&](const std::string& s) {
        if (s.empty() || s == "None") return;
        if (std::find(out_graph.kismet_update_functions.begin(), out_graph.kismet_update_functions.end(), s) == out_graph.kismet_update_functions.end()) {
            out_graph.kismet_update_functions.push_back(s);
        }
    };
    for (const auto& ex : parsed.exports) {
        if (ex.class_name == "Function" && !ex.object_name.empty()) {
            if (ex.object_name == "BlueprintUpdateAnimation" ||
                ex.object_name.rfind("EvaluateGraphExposedInputs_", 0) == 0 ||
                ex.object_name.rfind("ExecuteUbergraph_", 0) == 0) {
                addUniqueKismetFn(ex.object_name);
            }
        }
    }

    // Map 1-based export indices for AnimStateNode -> resolved state name, and AnimationStateGraph -> name
    std::unordered_map<int32_t, std::string> state_node_names;
    std::unordered_map<int32_t, std::string> state_graph_names;
    for (size_t i = 0; i < parsed.exports.size(); ++i) {
        const auto& ex = parsed.exports[i];
        int32_t exp_idx = static_cast<int32_t>(i) + 1;
        if (ex.class_name == "AnimationStateGraph" && !ex.object_name.empty()) {
            state_graph_names[exp_idx] = ex.object_name;
            addUniqueState(ex.object_name);
        }
    }

    // Open binary payload to inspect AnimStateNode, AnimStateTransitionNode, AnimationTransitionGraph,
    // and AnimGraphNode_TransitionResult exports for real state names, crossfades, and condition variables.
    MappedFileView bytes;
    if (bytes.Open(disk_path)) {
        const int32_t pv = parsed.package_format_version;
        const uint8_t* data = bytes.data();
        const size_t size = bytes.size();

        // Pass A: map AnimStateNode export -> state name (via BoundGraph or StateName)
        for (size_t i = 0; i < parsed.exports.size(); ++i) {
            const auto& ex = parsed.exports[i];
            if (ex.class_name != "AnimStateNode" || ex.serial_offset < 0 || ex.serial_size <= 0) continue;
            int32_t exp_idx = static_cast<int32_t>(i) + 1;
            size_t s0 = static_cast<size_t>(ex.serial_offset);
            size_t s1 = s0 + static_cast<size_t>(ex.serial_size);
            if (s1 > size) continue;
            BinReader r(data, size, s0);
            std::vector<ParsedProp> props;
            ParseTaggedProperties(r, s1, parsed.names, props, true, pv);
            std::string sname;
            for (const auto& p : props) {
                if (p.name == "BoundGraph" && p.size == 4) {
                    int32_t gidx = 0;
                    std::memcpy(&gidx, data + p.value_offset, 4);
                    auto git = state_graph_names.find(gidx);
                    if (git != state_graph_names.end()) sname = git->second;
                } else if ((p.name == "StateName" || p.name == "NodeTitle") && p.size >= 4 && sname.empty()) {
                    BinReader sr(data, size, p.value_offset);
                    sname = (p.type.name == "NameProperty") ? sr.ReadFName(parsed.names) : sr.ReadFString();
                }
            }
            if (sname.empty()) sname = ex.object_name;
            state_node_names[exp_idx] = sname;
            addUniqueState(sname);
        }

        // Helper: scan an AnimationTransitionGraph export (and all its child exports including
        // AnimGraphNode_TransitionResult, K2Node_VariableGet, K2Node_CallFunction) for condition var & inversion
        auto analyzeTransitionGraph = [&](int32_t trans_graph_idx, ParsedAnimTransitionRule& rule) {
            static const char* kKnownCondVars[] = {
                "GroundSpeed", "bShouldMove", "ShouldMove", "bIsFalling", "IsFalling",
                "bIsInAir", "IsInAir", "bIsDead", "IsDead", "bIsJumping", "IsJumping",
                "bIsMoving", "IsMoving", "bIsCrouching", "IsCrouching", "bIsAttacking", "IsAttacking",
                "bIsSprinting", "IsSprinting", "bIsAccelerating", "Speed", "Velocity", "bHasVelocity"
            };
            static const char* kInvertTokens[] = {
                "Not_PreBool", "BooleanNOT", "Less_DoubleDouble", "LessEqual_DoubleDouble",
                "Less_FloatFloat", "LessEqual_FloatFloat", "NotEqual_BoolBool"
            };

            auto checkToken = [&](const std::string& tok) {
                if (tok.empty()) return;
                if (rule.condition_var.empty()) {
                    for (const char* kv : kKnownCondVars) {
                        if (tok == kv) {
                            rule.condition_var = tok;
                            break;
                        }
                    }
                }
                for (const char* inv : kInvertTokens) {
                    if (tok == inv) {
                        rule.invert = true;
                        break;
                    }
                }
            };

            auto scanExportRange = [&](size_t s0, size_t s1, const std::string& cls_name) {
                if (s0 >= s1 || s1 > size) return;
                BinReader r(data, size, s0);
                std::vector<ParsedProp> props;
                if (ParseTaggedProperties(r, s1, parsed.names, props, true, pv)) {
                    for (const auto& p : props) {
                        if (p.name == "VariableReference" || p.name == "FunctionReference") {
                            BinReader sr(data, size, p.value_offset);
                            std::vector<ParsedProp> sub;
                            if (ParseTaggedProperties(sr, p.value_offset + static_cast<size_t>(p.size), parsed.names, sub, false, pv)) {
                                for (const auto& sp : sub) {
                                    if (sp.name == "MemberName" && sp.size >= 8) {
                                        BinReader nr(data, size, sp.value_offset);
                                        std::string mname = nr.ReadFName(parsed.names);
                                        if (p.name == "VariableReference" && !mname.empty() && mname != "None") {
                                            if (rule.condition_var.empty()) rule.condition_var = mname;
                                        }
                                        checkToken(mname);
                                    }
                                }
                            }
                        } else if (p.name == "DefaultValue" && p.size >= 4 && p.type.name == "StrProperty") {
                            BinReader sr(data, size, p.value_offset);
                            std::string dv = sr.ReadFString();
                            if (!dv.empty()) {
                                char* endp = nullptr;
                                float fv = std::strtof(dv.c_str(), &endp);
                                if (endp != dv.c_str() && std::isfinite(fv) && fv > 0.0f && fv < 10000.0f) {
                                    rule.speed_threshold = fv;
                                }
                            }
                        }
                    }
                }
                // Scan FName indices in serialized range (captures pin default values & PropertyAccess/TransitionResult refs)
                if (cls_name == "AnimGraphNode_TransitionResult" || cls_name == "K2Node_VariableGet" ||
                    cls_name == "K2Node_CallFunction" || cls_name == "K2Node_PromotableOperator" ||
                    cls_name == "K2Node_PropertyAccess" || cls_name == "AnimationTransitionGraph") {
                    for (size_t off = s0; off + 8 <= s1; off += 4) {
                        int32_t nidx = 0, nnum = 0;
                        std::memcpy(&nidx, data + off, 4);
                        std::memcpy(&nnum, data + off + 4, 4);
                        if (nnum == 0 && nidx >= 0 && static_cast<size_t>(nidx) < parsed.names.size()) {
                            checkToken(parsed.names[static_cast<size_t>(nidx)]);
                        }
                    }
                }
            };

            if (trans_graph_idx > 0 && static_cast<size_t>(trans_graph_idx) <= parsed.exports.size()) {
                const auto& gex = parsed.exports[static_cast<size_t>(trans_graph_idx - 1)];
                if (gex.serial_offset >= 0 && gex.serial_size > 0) {
                    scanExportRange(static_cast<size_t>(gex.serial_offset),
                                    static_cast<size_t>(gex.serial_offset + gex.serial_size),
                                    gex.class_name);
                }
                // Parse "FromState to ToState" naming convention on AnimationTransitionGraph if endpoints unset
                if (rule.from_state.empty() || rule.to_state.empty()) {
                    auto pos = gex.object_name.find(" to ");
                    if (pos != std::string::npos) {
                        if (rule.from_state.empty()) rule.from_state = gex.object_name.substr(0, pos);
                        if (rule.to_state.empty()) rule.to_state = gex.object_name.substr(pos + 4);
                    }
                }
            }

            // Scan all child exports belonging to this AnimationTransitionGraph
            for (size_t ci = 0; ci < parsed.exports.size(); ++ci) {
                const auto& cex = parsed.exports[ci];
                if (cex.outer_index != trans_graph_idx) continue;
                if (cex.serial_offset < 0 || cex.serial_size <= 0) continue;
                scanExportRange(static_cast<size_t>(cex.serial_offset),
                                static_cast<size_t>(cex.serial_offset + cex.serial_size),
                                cex.class_name);
            }
        };

        std::unordered_set<int32_t> covered_trans_graphs;

        // Pass B: inspect AnimStateTransitionNode exports
        for (size_t i = 0; i < parsed.exports.size(); ++i) {
            const auto& ex = parsed.exports[i];
            if (ex.class_name != "AnimStateTransitionNode" || ex.serial_offset < 0 || ex.serial_size <= 0) continue;
            size_t s0 = static_cast<size_t>(ex.serial_offset);
            size_t s1 = s0 + static_cast<size_t>(ex.serial_size);
            if (s1 > size) continue;

            ParsedAnimTransitionRule rule;
            int32_t bound_graph_idx = 0;

            BinReader r(data, size, s0);
            std::vector<ParsedProp> props;
            ParseTaggedProperties(r, s1, parsed.names, props, true, pv);
            for (const auto& p : props) {
                if (p.name == "CrossfadeDuration" && p.size == 4) {
                    float dur = 0.15f;
                    std::memcpy(&dur, data + p.value_offset, 4);
                    if (std::isfinite(dur) && dur >= 0.0f && dur <= 10.0f) rule.crossfade_duration = dur;
                } else if (p.name == "BoundGraph" && p.size == 4) {
                    std::memcpy(&bound_graph_idx, data + p.value_offset, 4);
                }
            }

            // Scan serialized pin links after tagged properties for references to AnimStateNode exports
            std::vector<std::string> linked_states;
            for (size_t off = s0; off + 4 <= s1; off += 4) {
                int32_t ref = 0;
                std::memcpy(&ref, data + off, 4);
                auto sit = state_node_names.find(ref);
                if (sit != state_node_names.end()) {
                    if (std::find(linked_states.begin(), linked_states.end(), sit->second) == linked_states.end()) {
                        linked_states.push_back(sit->second);
                        if (linked_states.size() >= 2) break;
                    }
                }
            }
            if (linked_states.size() >= 1) rule.from_state = linked_states[0];
            if (linked_states.size() >= 2) rule.to_state = linked_states[1];

            if (bound_graph_idx > 0) {
                covered_trans_graphs.insert(bound_graph_idx);
                analyzeTransitionGraph(bound_graph_idx, rule);
            }
            if (!rule.from_state.empty() || !rule.to_state.empty() || !rule.condition_var.empty()) {
                out_graph.transitions.push_back(std::move(rule));
            }
        }

        // Pass C: catch any AnimationTransitionGraph / AnimGraphNode_TransitionResult not already linked via AnimStateTransitionNode
        for (size_t i = 0; i < parsed.exports.size(); ++i) {
            const auto& ex = parsed.exports[i];
            int32_t exp_idx = static_cast<int32_t>(i) + 1;
            int32_t tg_idx = 0;
            if (ex.class_name == "AnimationTransitionGraph") {
                tg_idx = exp_idx;
            } else if (ex.class_name == "AnimGraphNode_TransitionResult" && ex.outer_index > 0) {
                tg_idx = ex.outer_index;
            } else {
                continue;
            }
            if (!covered_trans_graphs.insert(tg_idx).second) continue;
            ParsedAnimTransitionRule rule;
            analyzeTransitionGraph(tg_idx, rule);
            if (!rule.from_state.empty() || !rule.to_state.empty() || !rule.condition_var.empty()) {
                out_graph.transitions.push_back(std::move(rule));
            }
        }

        // Pass D: Per-state SequencePlayer / BlendSpacePlayer bindings, AnimGraphNode_Slot, AnimGraphNode_LayeredBoneBlend, and BakedStateMachines
        std::unordered_map<std::string, ParsedAnimBPState> state_map;
        auto ensureState = [&](const std::string& sn) -> ParsedAnimBPState& {
            addUniqueState(sn);
            auto& st = state_map[sn];
            if (st.name.empty()) st.name = sn;
            return st;
        };
        for (const auto& sn : out_graph.state_names) ensureState(sn);

        for (size_t i = 0; i < parsed.exports.size(); ++i) {
            const auto& ex = parsed.exports[i];
            if (ex.serial_offset < 0 || ex.serial_size <= 0) continue;
            const size_t s0 = static_cast<size_t>(ex.serial_offset);
            const size_t s1 = s0 + static_cast<size_t>(ex.serial_size);
            if (s1 > size) continue;

            if (ex.class_name == "AnimGraphNode_SequencePlayer" || ex.class_name == "AnimGraphNode_BlendSpacePlayer" ||
                ex.class_name == "AnimGraphNode_BlendSpacePlayer_Standalone") {
                std::string owner_state;
                auto oit = state_graph_names.find(ex.outer_index);
                if (oit != state_graph_names.end()) owner_state = oit->second;
                if (owner_state.empty() && ex.outer_index > 0 && static_cast<size_t>(ex.outer_index) <= parsed.exports.size()) {
                    const auto& oex = parsed.exports[static_cast<size_t>(ex.outer_index - 1)];
                    if (oex.class_name == "AnimationStateGraph") owner_state = oex.object_name;
                }
                std::string found_seq, found_bs;
                bool found_loop = true;
                float found_rate = 1.0f;
                // Scan tagged properties & nested Node struct + negative import refs
                BinReader r(data, size, s0);
                std::vector<ParsedProp> props;
                if (ParseTaggedProperties(r, s1, parsed.names, props, true, pv)) {
                    for (const auto& p : props) {
                        if (p.name == "Node" && p.size > 8) {
                            BinReader nr(data, size, p.value_offset);
                            std::vector<ParsedProp> nprops;
                            if (ParseTaggedProperties(nr, p.value_offset + static_cast<size_t>(p.size), parsed.names, nprops, false, pv)) {
                                for (const auto& np : nprops) {
                                    if ((np.name == "Sequence" || np.name == "BlendSpace") && np.size == 4) {
                                        int32_t idx = 0; std::memcpy(&idx, data + np.value_offset, 4);
                                        std::string resolved = ResolvePackageIndexPath(idx, parsed);
                                        if (np.name == "Sequence") found_seq = resolved;
                                        else found_bs = resolved;
                                    } else if (np.name == "bLoopAnimation" || np.name == "bLoop") {
                                        found_loop = np.bool_val;
                                    } else if (np.name == "PlayRate" && np.size == 4) {
                                        float pr = 1.0f; std::memcpy(&pr, data + np.value_offset, 4);
                                        if (std::isfinite(pr) && pr > 0.01f && pr < 20.0f) found_rate = pr;
                                    }
                                }
                            }
                        }
                    }
                }
                if (found_seq.empty() && found_bs.empty()) {
                    for (size_t off = s0; off + 4 <= s1; off += 4) {
                        int32_t ref = 0; std::memcpy(&ref, data + off, 4);
                        if (ref < 0) {
                            const size_t iidx = static_cast<size_t>(-ref - 1);
                            if (iidx < parsed.imports.size()) {
                                const auto& imp = parsed.imports[iidx];
                                if (imp.class_name == "AnimSequence" || imp.class_name == "AnimSequenceBase") {
                                    found_seq = ResolvePackageIndexPath(ref, parsed);
                                    break;
                                } else if (imp.class_name == "BlendSpace" || imp.class_name == "BlendSpace1D") {
                                    found_bs = ResolvePackageIndexPath(ref, parsed);
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!owner_state.empty() && (!found_seq.empty() || !found_bs.empty())) {
                    auto& st = ensureState(owner_state);
                    if (!found_seq.empty() && st.sequence_path.empty()) st.sequence_path = found_seq;
                    if (!found_bs.empty() && st.blendspace_path.empty()) st.blendspace_path = found_bs;
                    st.loop = found_loop;
                    st.play_rate = found_rate;
                }
            } else if (ex.class_name == "AnimGraphNode_Slot") {
                std::string slot_nm;
                BinReader r(data, size, s0);
                std::vector<ParsedProp> props;
                if (ParseTaggedProperties(r, s1, parsed.names, props, true, pv)) {
                    for (const auto& p : props) {
                        if (p.name == "Node" && p.size > 8) {
                            BinReader nr(data, size, p.value_offset);
                            std::vector<ParsedProp> nprops;
                            if (ParseTaggedProperties(nr, p.value_offset + static_cast<size_t>(p.size), parsed.names, nprops, false, pv)) {
                                for (const auto& np : nprops) {
                                    if (np.name == "SlotName" && np.size >= 8) {
                                        BinReader sr(data, size, np.value_offset);
                                        slot_nm = sr.ReadFName(parsed.names);
                                    }
                                }
                            }
                        } else if (p.name == "SlotName" && p.size >= 8) {
                            BinReader sr(data, size, p.value_offset);
                            slot_nm = sr.ReadFName(parsed.names);
                        }
                    }
                }
                if (slot_nm.empty()) slot_nm = "DefaultSlot";
                addUniqueSlot(slot_nm);
            } else if (ex.class_name == "AnimGraphNode_RotationOffsetBlendSpace" ||
                       ex.class_name == "AnimGraphNode_AimOffsetLookAt") {
                for (size_t off = s0; off + 4 <= s1; off += 4) {
                    int32_t ref = 0; std::memcpy(&ref, data + off, 4);
                    if (ref < 0) {
                        const size_t iidx = static_cast<size_t>(-ref - 1);
                        if (iidx < parsed.imports.size()) {
                            const auto& imp = parsed.imports[iidx];
                            if (imp.class_name == "AimOffsetBlendSpace" || imp.class_name == "AimOffsetBlendSpace1D" ||
                                imp.class_name == "BlendSpace" || imp.class_name == "BlendSpace1D") {
                                addUniqueAimOffset(ResolvePackageIndexPath(ref, parsed));
                                break;
                            }
                        }
                    }
                }
            } else if (ex.class_name == "AnimGraphNode_LayeredBoneBlend") {
                std::unordered_map<std::string, FReflectedPropValue> node_map;
                DecodeTaggedStructToMap(data, size, s0, s1, parsed, node_map, 0);
                auto extractFilters = [&](const std::unordered_map<std::string, FReflectedPropValue>& m) {
                    bool mesh_space = false;
                    if (auto ms_it = m.find("bMeshSpaceRotationBlend"); ms_it != m.end()) {
                        mesh_space = ms_it->second.bool_val;
                    }
                    auto ls_it = m.find("LayerSetup");
                    if (ls_it == m.end() || ls_it->second.kind != EReflectedValueKind::Array) return;
                    for (const auto& layer : ls_it->second.array_val) {
                        if (layer.kind != EReflectedValueKind::Map) continue;
                        auto bf_it = layer.map_val.find("BranchFilters");
                        if (bf_it == layer.map_val.end() || bf_it->second.kind != EReflectedValueKind::Array) continue;
                        for (const auto& filt : bf_it->second.array_val) {
                            if (filt.kind != EReflectedValueKind::Map) continue;
                            ParsedLayeredBoneFilter lbf;
                            lbf.mesh_space_rotation = mesh_space;
                            if (auto bit = filt.map_val.find("BoneName"); bit != filt.map_val.end()) {
                                lbf.branch_bone_name = bit->second.str_val;
                            }
                            if (auto dit = filt.map_val.find("BlendDepth"); dit != filt.map_val.end()) {
                                lbf.blend_depth = static_cast<int32_t>(std::max<int64_t>(0, dit->second.int_val));
                            }
                            if (!lbf.branch_bone_name.empty() && lbf.branch_bone_name != "None") {
                                out_graph.layered_bone_filters.push_back(std::move(lbf));
                            }
                        }
                    }
                };
                extractFilters(node_map);
                if (auto nit = node_map.find("Node"); nit != node_map.end() && nit->second.kind == EReflectedValueKind::Map) {
                    extractFilters(nit->second.map_val);
                }
            } else if (ex.class_name == "AnimBlueprintGeneratedClass" ||
                       ex.object_name.rfind("Default__", 0) == 0) {
                // Cooked BakedStateMachines support
                std::unordered_map<std::string, FReflectedPropValue> cls_map;
                DecodeTaggedStructToMap(data, size, s0, s1, parsed, cls_map, 0);
                auto bsm_it = cls_map.find("BakedStateMachines");
                if (bsm_it != cls_map.end() && bsm_it->second.kind == EReflectedValueKind::Array) {
                    for (const auto& sm_v : bsm_it->second.array_val) {
                        if (sm_v.kind != EReflectedValueKind::Map) continue;
                        std::vector<std::string> sm_state_idx_names;
                        if (auto st_it = sm_v.map_val.find("States"); st_it != sm_v.map_val.end() && st_it->second.kind == EReflectedValueKind::Array) {
                            for (const auto& st_v : st_it->second.array_val) {
                                std::string sname;
                                if (st_v.kind == EReflectedValueKind::Map) {
                                    if (auto nit = st_v.map_val.find("StateName"); nit != st_v.map_val.end()) sname = nit->second.str_val;
                                }
                                sm_state_idx_names.push_back(sname);
                                if (!sname.empty() && sname != "None") ensureState(sname);
                            }
                        }
                        if (auto ii = sm_v.map_val.find("InitialState"); ii != sm_v.map_val.end()) {
                            const int64_t idx = ii->second.int_val;
                            if (idx >= 0 && static_cast<size_t>(idx) < sm_state_idx_names.size() && !sm_state_idx_names[static_cast<size_t>(idx)].empty()) {
                                if (out_graph.entry_state_name.empty()) out_graph.entry_state_name = sm_state_idx_names[static_cast<size_t>(idx)];
                            }
                        }
                        if (auto tr_it = sm_v.map_val.find("Transitions"); tr_it != sm_v.map_val.end() && tr_it->second.kind == EReflectedValueKind::Array) {
                            for (const auto& tv : tr_it->second.array_val) {
                                if (tv.kind != EReflectedValueKind::Map) continue;
                                int64_t prev_i = -1, next_i = -1;
                                float dur = 0.15f;
                                if (auto pit = tv.map_val.find("PreviousState"); pit != tv.map_val.end()) prev_i = pit->second.int_val;
                                if (auto nit = tv.map_val.find("NextState"); nit != tv.map_val.end()) next_i = nit->second.int_val;
                                if (auto dit = tv.map_val.find("CrossfadeDuration"); dit != tv.map_val.end() && dit->second.double_val >= 0.0) {
                                    dur = static_cast<float>(dit->second.double_val);
                                }
                                if (prev_i >= 0 && next_i >= 0 &&
                                    static_cast<size_t>(prev_i) < sm_state_idx_names.size() &&
                                    static_cast<size_t>(next_i) < sm_state_idx_names.size()) {
                                    ParsedAnimTransitionRule r_baked;
                                    r_baked.from_state = sm_state_idx_names[static_cast<size_t>(prev_i)];
                                    r_baked.to_state = sm_state_idx_names[static_cast<size_t>(next_i)];
                                    r_baked.crossfade_duration = dur;
                                    bool dup = false;
                                    for (const auto& ex_tr : out_graph.transitions) {
                                        if (ex_tr.from_state == r_baked.from_state && ex_tr.to_state == r_baked.to_state) { dup = true; break; }
                                    }
                                    if (!dup && !r_baked.from_state.empty() && !r_baked.to_state.empty()) {
                                        out_graph.transitions.push_back(std::move(r_baked));
                                    }
                                }
                            }
                        }
                    }
                }
                // Also capture any AnimNode_Slot & AnimNode_LayeredBoneBlend properties inside compiled CDO
                for (const auto& [k, v] : cls_map) {
                    if (k.find("AnimGraphNode_Slot") != std::string::npos && v.kind == EReflectedValueKind::Map) {
                        if (auto sit = v.map_val.find("SlotName"); sit != v.map_val.end() && !sit->second.str_val.empty()) {
                            addUniqueSlot(sit->second.str_val);
                        }
                    } else if (k.find("LayeredBoneBlend") != std::string::npos && v.kind == EReflectedValueKind::Map) {
                        bool mesh_space = false;
                        if (auto ms_it = v.map_val.find("bMeshSpaceRotationBlend"); ms_it != v.map_val.end()) {
                            mesh_space = ms_it->second.bool_val;
                        }
                        if (auto ls_it = v.map_val.find("LayerSetup"); ls_it != v.map_val.end() && ls_it->second.kind == EReflectedValueKind::Array) {
                            for (const auto& layer : ls_it->second.array_val) {
                                if (layer.kind != EReflectedValueKind::Map) continue;
                                auto bf_it = layer.map_val.find("BranchFilters");
                                if (bf_it == layer.map_val.end() || bf_it->second.kind != EReflectedValueKind::Array) continue;
                                for (const auto& filt : bf_it->second.array_val) {
                                    if (filt.kind != EReflectedValueKind::Map) continue;
                                    ParsedLayeredBoneFilter lbf;
                                    lbf.mesh_space_rotation = mesh_space;
                                    if (auto bit = filt.map_val.find("BoneName"); bit != filt.map_val.end()) {
                                        lbf.branch_bone_name = bit->second.str_val;
                                    }
                                    if (auto dit = filt.map_val.find("BlendDepth"); dit != filt.map_val.end()) {
                                        lbf.blend_depth = static_cast<int32_t>(std::max<int64_t>(0, dit->second.int_val));
                                    }
                                    if (!lbf.branch_bone_name.empty() && lbf.branch_bone_name != "None") {
                                        bool exists = false;
                                        for (const auto& ex_f : out_graph.layered_bone_filters) {
                                            if (ex_f.branch_bone_name == lbf.branch_bone_name) { exists = true; break; }
                                        }
                                        if (!exists) out_graph.layered_bone_filters.push_back(std::move(lbf));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for (const auto& sn : out_graph.state_names) {
            auto it = state_map.find(sn);
            if (it != state_map.end()) out_graph.states.push_back(it->second);
        }
    }

    for (size_t i = 0; i < parsed.imports.size(); ++i) {
        const auto& imp = parsed.imports[i];
        std::string path = ResolvePackageIndexPath(-static_cast<int32_t>(i) - 1, parsed);
        if (path.empty()) continue;
        std::string low = imp.object_name;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (imp.class_name == "AnimSequence" || imp.class_name == "AnimSequenceBase") {
            out_graph.sequence_paths.push_back(path);
            if (out_graph.idle_sequence_path.empty() && low == "idle") {
                out_graph.idle_sequence_path = path;
            } else if (out_graph.idle_sequence_path.empty() && low.find("idle") != std::string::npos &&
                       low.find("adjust") == std::string::npos) {
                out_graph.idle_sequence_path = path;
            }
            if (out_graph.run_sequence_path.empty() &&
                (low.find("run") != std::string::npos || low.find("jog") != std::string::npos || low.find("walk") != std::string::npos) &&
                low.find("stop") == std::string::npos && low.find("start") == std::string::npos) {
                out_graph.run_sequence_path = path;
            }
            if (out_graph.jump_start_path.empty() && low.find("jump") != std::string::npos && low.find("start") != std::string::npos) {
                out_graph.jump_start_path = path;
            } else if (out_graph.jump_loop_path.empty() && low.find("jump") != std::string::npos &&
                       (low.find("apex") != std::string::npos || low.find("loop") != std::string::npos || low.find("fall") != std::string::npos)) {
                out_graph.jump_loop_path = path;
            } else if (out_graph.jump_land_path.empty() && low.find("jump") != std::string::npos &&
                       (low.find("land") != std::string::npos || low.find("recover") != std::string::npos)) {
                out_graph.jump_land_path = path;
            }
        } else if (imp.class_name == "BlendSpace" || imp.class_name == "BlendSpace1D") {
            out_graph.blendspace_paths.push_back(path);
            if (out_graph.run_blendspace_path.empty() &&
                (low.find("run") != std::string::npos || low.find("jog") != std::string::npos || low.find("loco") != std::string::npos)) {
                out_graph.run_blendspace_path = path;
            }
        } else if (imp.class_name == "AimOffsetBlendSpace" || imp.class_name == "AimOffsetBlendSpace1D") {
            addUniqueAimOffset(path);
        }
    }
    // Decode primary BlendSpace or AimOffset sample grid into out_graph.blendspace_samples
    {
        std::string primary_bs = !out_graph.run_blendspace_path.empty()
            ? out_graph.run_blendspace_path
            : (!out_graph.blendspace_paths.empty() ? out_graph.blendspace_paths[0]
               : (!out_graph.aim_offset_paths.empty() ? out_graph.aim_offset_paths[0] : std::string()));
        if (!primary_bs.empty()) {
            std::string bs_disk = ResolvePackagePathToDisk(primary_bs, ".uasset");
            if (bs_disk.empty() && primary_bs.rfind("/Game/", 0) == 0) {
                // Resolve relative to the ancestor Content/ directory of disk_path when running standalone
                auto cpos = disk_path.find("/Content/");
                if (cpos != std::string::npos) {
                    std::string rel = primary_bs.substr(6);
                    auto dot = rel.find('.');
                    if (dot != std::string::npos) rel = rel.substr(0, dot);
                    std::string cand = disk_path.substr(0, cpos + 9) + rel + ".uasset";
                    std::error_code ec;
                    if (std::filesystem::is_regular_file(cand, ec)) bs_disk = cand;
                }
            }
            if (!bs_disk.empty()) {
                InspectBlendSpaceSamples(bs_disk, out_graph.blendspace_samples);
            }
        }
    }
    if (out_graph.idle_sequence_path.empty() && !out_graph.sequence_paths.empty()) {
        out_graph.idle_sequence_path = out_graph.sequence_paths[0];
    }
    if (out_graph.entry_state_name.empty()) {
        for (const auto& sn : out_graph.state_names) {
            std::string low = sn;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (low.find("idle") != std::string::npos) { out_graph.entry_state_name = sn; break; }
        }
        if (out_graph.entry_state_name.empty() && !out_graph.state_names.empty()) {
            out_graph.entry_state_name = out_graph.state_names[0];
        }
    }
    // Backfill missing per-state sequences from heuristic Idle/Run/Jump matches
    for (auto& st : out_graph.states) {
        if (!st.sequence_path.empty() || !st.blendspace_path.empty()) continue;
        std::string low = st.name;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("idle") != std::string::npos) st.sequence_path = out_graph.idle_sequence_path;
        else if (low.find("run") != std::string::npos || low.find("walk") != std::string::npos || low.find("loco") != std::string::npos || low.find("move") != std::string::npos) {
            if (!out_graph.run_blendspace_path.empty()) st.blendspace_path = out_graph.run_blendspace_path;
            else st.sequence_path = !out_graph.run_sequence_path.empty() ? out_graph.run_sequence_path : out_graph.idle_sequence_path;
        } else if (low.find("land") != std::string::npos) st.sequence_path = !out_graph.jump_land_path.empty() ? out_graph.jump_land_path : out_graph.idle_sequence_path;
        else if (low.find("jump") != std::string::npos || low.find("fall") != std::string::npos || low.find("air") != std::string::npos) {
            st.sequence_path = !out_graph.jump_start_path.empty() ? out_graph.jump_start_path : (!out_graph.jump_loop_path.empty() ? out_graph.jump_loop_path : out_graph.idle_sequence_path);
        } else {
            st.sequence_path = out_graph.idle_sequence_path;
        }
    }
    return !out_graph.sequence_paths.empty() || !out_graph.blendspace_paths.empty() ||
           !out_graph.aim_offset_paths.empty() || !out_graph.state_names.empty() ||
           !out_graph.transitions.empty();
}

bool InspectBlendSpaceSamples(const std::string& blendspace_path,
                              std::vector<ParsedBlendSpaceSample>& out_samples) {
    out_samples.clear();
    if (blendspace_path.empty()) return false;

    std::string disk_path;
    {
        std::error_code ec;
        if (std::filesystem::is_regular_file(blendspace_path, ec)) {
            disk_path = blendspace_path;
        } else {
            disk_path = ResolvePackagePathToDisk(blendspace_path, ".uasset");
        }
    }
    if (disk_path.empty()) return false;

    ParsedUAsset parsed;
    if (!LoadUAssetFile(disk_path, parsed, false, nullptr)) return false;

    const UAssetExport* bs_exp = nullptr;
    for (const auto& ex : parsed.exports) {
        if (ex.class_name == "BlendSpace" || ex.class_name == "BlendSpace1D" ||
            ex.class_name == "AimOffsetBlendSpace" || ex.class_name == "AimOffsetBlendSpace1D") {
            bs_exp = &ex;
            break;
        }
    }
    if (!bs_exp) return false;

    MappedFileView bytes;
    if (bytes.Open(disk_path) && bs_exp->serial_offset >= 0 && bs_exp->serial_size > 0) {
        const size_t s0 = static_cast<size_t>(bs_exp->serial_offset);
        const size_t s1 = s0 + static_cast<size_t>(bs_exp->serial_size);
        if (s1 <= bytes.size()) {
            std::unordered_map<std::string, FReflectedPropValue> bs_map;
            DecodeTaggedStructToMap(bytes.data(), bytes.size(), s0, s1, parsed, bs_map, 0);
            if (auto sit = bs_map.find("SampleData"); sit != bs_map.end() &&
                sit->second.kind == EReflectedValueKind::Array) {
                for (const auto& elem : sit->second.array_val) {
                    if (elem.kind != EReflectedValueKind::Map) continue;
                    ParsedBlendSpaceSample smp;
                    if (auto ait = elem.map_val.find("Animation"); ait != elem.map_val.end()) {
                        smp.sequence_path = ait->second.str_val;
                    }
                    if (auto vit = elem.map_val.find("SampleValue"); vit != elem.map_val.end()) {
                        smp.x = static_cast<float>(vit->second.vec_val.X);
                        smp.y = static_cast<float>(vit->second.vec_val.Y);
                    }
                    if (auto rit = elem.map_val.find("RateScale"); rit != elem.map_val.end() &&
                        rit->second.double_val > 0.01) {
                        smp.rate_scale = static_cast<float>(rit->second.double_val);
                    }
                    if (!smp.sequence_path.empty()) {
                        out_samples.push_back(std::move(smp));
                    }
                }
            }
        }
    }

    // Fallback when SampleData is stripped or uses an older packed layout: synthesize sample grid from imported AnimSequences
    if (out_samples.empty()) {
        std::vector<std::string> seqs;
        for (size_t i = 0; i < parsed.imports.size(); ++i) {
            const auto& imp = parsed.imports[i];
            if (imp.class_name == "AnimSequence" || imp.class_name == "AnimSequenceBase") {
                std::string sp = ResolvePackageIndexPath(-static_cast<int32_t>(i) - 1, parsed);
                if (!sp.empty()) seqs.push_back(std::move(sp));
            }
        }
        const bool is_1d = (bs_exp->class_name == "BlendSpace1D" || bs_exp->class_name == "AimOffsetBlendSpace1D");
        const size_t n = seqs.size();
        const size_t cols = is_1d ? n : std::max<size_t>(1u, static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(n)))));
        for (size_t i = 0; i < n; ++i) {
            ParsedBlendSpaceSample smp;
            smp.sequence_path = seqs[i];
            smp.x = static_cast<float>(i % cols) * 100.0f;
            smp.y = is_1d ? 0.0f : static_cast<float>(i / cols) * 90.0f;
            smp.rate_scale = 1.0f;
            out_samples.push_back(std::move(smp));
        }
    }
    return !out_samples.empty();
}

bool InspectAnimBlueprintIdleSequence(const std::string& anim_bp_path, std::string& out_idle_seq_path) {
    out_idle_seq_path.clear();
    std::string disk_path = ResolvePackagePathToDisk(anim_bp_path, ".uasset");
    if (disk_path.empty()) return false;

    ParsedUAsset parsed;
    if (!LoadUAssetFile(disk_path, parsed, false, nullptr)) return false;

    std::string first_seq;
    for (size_t i = 0; i < parsed.imports.size(); ++i) {
        const auto& imp = parsed.imports[i];
        if (imp.class_name == "AnimSequence" || imp.class_name == "AnimSequenceBase") {
            std::string seq_path = ResolvePackageIndexPath(-static_cast<int32_t>(i) - 1, parsed);
            if (seq_path.empty()) continue;
            if (first_seq.empty()) first_seq = seq_path;
            std::string low = imp.object_name;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (low.find("idle") != std::string::npos) {
                out_idle_seq_path = std::move(seq_path);
                return true;
            }
        }
    }
    if (!first_seq.empty()) {
        out_idle_seq_path = std::move(first_seq);
        return true;
    }
    return false;
}

namespace {

static std::string ResolveAnyPackageIndex(int32_t pkg_idx, const ParsedUAsset& asset) {
    if (pkg_idx < 0) return ResolvePackageIndexPath(pkg_idx, asset);
    if (pkg_idx > 0 && static_cast<size_t>(pkg_idx) <= asset.exports.size()) {
        const auto& ex = asset.exports[static_cast<size_t>(pkg_idx - 1)];
        return "@export:" + std::to_string(pkg_idx) + ":" + ex.class_name + ":" + ex.object_name;
    }
    return {};
}

static bool DecodeSingleParsedProp(const ParsedProp& p,
                                   const uint8_t* data,
                                   size_t size,
                                   const ParsedUAsset& asset,
                                   FReflectedPropValue& out,
                                   int depth = 0);

static void DecodeTaggedStructToMap(const uint8_t* data,
                                    size_t size,
                                    size_t off,
                                    size_t end_off,
                                    const ParsedUAsset& asset,
                                    std::unordered_map<std::string, FReflectedPropValue>& out_map,
                                    int depth) {
    if (depth > 8 || off >= end_off || end_off > size) return;
    BinReader sr(data, size, off);
    std::vector<ParsedProp> sub;
    if (!ParseTaggedProperties(sr, end_off, asset.names, sub, false, asset.package_format_version)) return;
    for (const auto& sp : sub) {
        FReflectedPropValue sv;
        if (DecodeSingleParsedProp(sp, data, size, asset, sv, depth + 1)) {
            out_map[sp.name] = std::move(sv);
        }
    }
}

static bool DecodeSingleParsedProp(const ParsedProp& p,
                                   const uint8_t* data,
                                   size_t size,
                                   const ParsedUAsset& asset,
                                   FReflectedPropValue& out,
                                   int depth) {
    if (depth > 10) return false;
    const size_t vo = p.value_offset;
    const size_t vs = static_cast<size_t>(std::max(0, p.size));
    if (vo + vs > size) return false;
    const std::string& tn = p.type.name;

    if (tn == "BoolProperty") {
        out = FReflectedPropValue::MakeBool(p.bool_val);
        return true;
    }
    if (tn == "IntProperty" && vs == 4) {
        int32_t v = 0; std::memcpy(&v, data + vo, 4);
        out = FReflectedPropValue::MakeInt(v);
        return true;
    }
    if (tn == "UInt32Property" && vs == 4) {
        uint32_t v = 0; std::memcpy(&v, data + vo, 4);
        out = FReflectedPropValue::MakeInt(static_cast<int64_t>(v));
        return true;
    }
    if ((tn == "Int64Property" || tn == "UInt64Property") && vs == 8) {
        int64_t v = 0; std::memcpy(&v, data + vo, 8);
        out = FReflectedPropValue::MakeInt(v);
        return true;
    }
    if (tn == "FloatProperty" && vs == 4) {
        float v = 0.f; std::memcpy(&v, data + vo, 4);
        out = FReflectedPropValue::MakeFloat(v);
        return true;
    }
    if (tn == "DoubleProperty" && vs == 8) {
        double v = 0.0; std::memcpy(&v, data + vo, 8);
        out = FReflectedPropValue::MakeDouble(v);
        return true;
    }
    if (tn == "ByteProperty" || tn == "EnumProperty") {
        if (vs == 1) {
            out = FReflectedPropValue::MakeInt(static_cast<int64_t>(data[vo]));
            return true;
        }
        if (vs >= 8) {
            BinReader nr(data, size, vo);
            std::string en = nr.ReadFName(asset.names);
            out = FReflectedPropValue::MakeName(std::move(en));
            return true;
        }
        return false;
    }
    if (tn == "NameProperty" && vs >= 8) {
        BinReader nr(data, size, vo);
        out = FReflectedPropValue::MakeName(nr.ReadFName(asset.names));
        return true;
    }
    if (tn == "StrProperty" && vs >= 4) {
        BinReader sr(data, size, vo);
        out = FReflectedPropValue::MakeString(sr.ReadFString());
        return true;
    }
    if ((tn == "ObjectProperty" || tn == "ClassProperty" || tn == "WeakObjectProperty" || tn == "LazyObjectProperty") && vs == 4) {
        int32_t idx = 0; std::memcpy(&idx, data + vo, 4);
        std::string resolved = ResolveAnyPackageIndex(idx, asset);
        if (tn == "ClassProperty") out = FReflectedPropValue::MakeClassPath(std::move(resolved));
        else out = FReflectedPropValue::MakeObjectPath(std::move(resolved));
        return true;
    }
    if (tn == "SoftObjectProperty" || tn == "SoftClassProperty") {
        if (vs == 4 && !asset.soft_object_paths.empty()) {
            int32_t sidx = -1;
            std::memcpy(&sidx, data + vo, 4);
            std::string full = (sidx >= 0 && static_cast<size_t>(sidx) < asset.soft_object_paths.size())
                ? asset.soft_object_paths[static_cast<size_t>(sidx)]
                : "";
            if (tn == "SoftClassProperty") out = FReflectedPropValue::MakeClassPath(std::move(full));
            else out = FReflectedPropValue::MakeObjectPath(std::move(full));
            return true;
        }
        if (vs >= 16) {
            BinReader sr(data, size, vo);
            std::string pkg_nm = sr.ReadFName(asset.names);
            std::string asset_nm = sr.ReadFName(asset.names);
            std::string full = (!pkg_nm.empty() && pkg_nm != "None")
                ? ((!asset_nm.empty() && asset_nm != "None") ? (pkg_nm + "." + asset_nm) : pkg_nm)
                : "";
            if (tn == "SoftClassProperty") out = FReflectedPropValue::MakeClassPath(std::move(full));
            else out = FReflectedPropValue::MakeObjectPath(std::move(full));
            return true;
        }
    }
    if (tn == "StructProperty") {
        std::string st = !p.type.inners.empty() ? p.type.inners[0].name : "";
        if ((st == "Vector" || st == "Vector3d") && vs == 24) {
            double v[3]; std::memcpy(v, data + vo, 24);
            out = FReflectedPropValue::MakeVector(FVector(v[0], v[1], v[2]));
            return true;
        }
        if ((st == "Vector" || st == "Vector3f") && vs == 12) {
            float v[3]; std::memcpy(v, data + vo, 12);
            out = FReflectedPropValue::MakeVector(FVector(v[0], v[1], v[2]));
            return true;
        }
        if ((st == "Vector2D" || st == "Vector2d") && vs == 16) {
            double v[2]; std::memcpy(v, data + vo, 16);
            out = FReflectedPropValue::MakeVector(FVector(v[0], v[1], 0.0));
            return true;
        }
        if ((st == "Vector2D" || st == "Vector2f") && vs == 8) {
            float v[2]; std::memcpy(v, data + vo, 8);
            out = FReflectedPropValue::MakeVector(FVector(v[0], v[1], 0.0));
            return true;
        }
        if ((st == "Rotator" || st == "Rotator3d") && vs == 24) {
            double v[3]; std::memcpy(v, data + vo, 24);
            out = FReflectedPropValue::MakeRotator(FRotator(v[0], v[1], v[2]));
            return true;
        }
        if ((st == "Rotator" || st == "Rotator3f") && vs == 12) {
            float v[3]; std::memcpy(v, data + vo, 12);
            out = FReflectedPropValue::MakeRotator(FRotator(v[0], v[1], v[2]));
            return true;
        }
        if (st == "LinearColor" && vs == 16) {
            float v[4]; std::memcpy(v, data + vo, 16);
            out = FReflectedPropValue::MakeColor(FLinearColor(v[0], v[1], v[2], v[3]));
            return true;
        }
        if (st == "Color" && vs == 4) {
            FColor c(data[vo + 2], data[vo + 1], data[vo + 0], data[vo + 3]);
            out = FReflectedPropValue::MakeColor(FLinearColor(c));
            return true;
        }
        if (st == "GameplayTag") {
            std::unordered_map<std::string, FReflectedPropValue> sm;
            DecodeTaggedStructToMap(data, size, vo, vo + vs, asset, sm, depth + 1);
            auto it = sm.find("TagName");
            if (it != sm.end() && !it->second.str_val.empty()) {
                out = FReflectedPropValue::MakeGameplayTag(it->second.str_val);
                return true;
            }
            if (vs >= 8) {
                BinReader nr(data, size, vo);
                std::string tname = nr.ReadFName(asset.names);
                if (!tname.empty() && tname != "None") {
                    out = FReflectedPropValue::MakeGameplayTag(std::move(tname));
                    return true;
                }
            }
            return false;
        }
        if (st == "GameplayTagContainer" && vs >= 4) {
            BinReader tr(data, size, vo);
            int32_t cnt = tr.Read<int32_t>();
            out = FReflectedPropValue{};
            out.kind = EReflectedValueKind::Array;
            if (cnt > 0 && cnt <= 256 && vs >= 4u + static_cast<size_t>(cnt) * 8u) {
                for (int32_t k = 0; k < cnt; ++k) {
                    std::string tname = tr.ReadFName(asset.names);
                    if (!tname.empty() && tname != "None") {
                        out.array_val.push_back(FReflectedPropValue::MakeGameplayTag(std::move(tname)));
                    }
                }
                return true;
            }
            // Fallback: tagged GameplayTags array inside GameplayTagContainer
            std::unordered_map<std::string, FReflectedPropValue> sm;
            DecodeTaggedStructToMap(data, size, vo, vo + vs, asset, sm, depth + 1);
            auto it = sm.find("GameplayTags");
            if (it != sm.end()) { out = std::move(it->second); return true; }
            return true;
        }
        if (st == "Key") {
            std::unordered_map<std::string, FReflectedPropValue> sm;
            DecodeTaggedStructToMap(data, size, vo, vo + vs, asset, sm, depth + 1);
            auto it = sm.find("KeyName");
            if (it != sm.end() && !it->second.str_val.empty()) {
                out = FReflectedPropValue::MakeName(it->second.str_val);
                return true;
            }
            if (vs >= 8) {
                BinReader nr(data, size, vo);
                std::string kn = nr.ReadFName(asset.names);
                if (!kn.empty() && kn != "None") {
                    out = FReflectedPropValue::MakeName(std::move(kn));
                    return true;
                }
            }
            return false;
        }
        if (st == "PrimaryAssetId") {
            std::unordered_map<std::string, FReflectedPropValue> sm;
            DecodeTaggedStructToMap(data, size, vo, vo + vs, asset, sm, depth + 1);
            std::string type_str;
            if (auto it = sm.find("PrimaryAssetType"); it != sm.end()) {
                if (it->second.kind == EReflectedValueKind::Map) {
                    if (auto nit = it->second.map_val.find("Name"); nit != it->second.map_val.end()) {
                        type_str = nit->second.str_val;
                    }
                } else {
                    type_str = it->second.str_val;
                }
            }
            std::string name_str;
            if (auto it = sm.find("PrimaryAssetName"); it != sm.end()) {
                name_str = it->second.str_val;
            }
            if (!name_str.empty()) {
                out = FReflectedPropValue::MakeString((type_str.empty() ? std::string("Monsters") : type_str) + ":" + name_str);
                return true;
            }
            return false;
        }
        // Generic tagged struct -> Map
        out = FReflectedPropValue{};
        out.kind = EReflectedValueKind::Map;
        DecodeTaggedStructToMap(data, size, vo, vo + vs, asset, out.map_val, depth + 1);
        return !out.map_val.empty();
    }
    if (tn == "ArrayProperty" && vs >= 4) {
        const std::string inner = !p.type.inners.empty() ? p.type.inners[0].name : "";
        BinReader ar(data, size, vo);
        int32_t cnt = ar.Read<int32_t>();
        if (cnt < 0 || cnt > 4096) return false;
        out = FReflectedPropValue{};
        out.kind = EReflectedValueKind::Array;
        if (cnt == 0) return true;

        if (inner == "ObjectProperty" || inner == "ClassProperty") {
            for (int32_t k = 0; k < cnt && ar.Pos() + 4 <= vo + vs; ++k) {
                int32_t idx = ar.Read<int32_t>();
                std::string resolved = ResolveAnyPackageIndex(idx, asset);
                if (inner == "ClassProperty") out.array_val.push_back(FReflectedPropValue::MakeClassPath(std::move(resolved)));
                else out.array_val.push_back(FReflectedPropValue::MakeObjectPath(std::move(resolved)));
            }
            return true;
        }
        if (inner == "SoftObjectProperty" || inner == "SoftClassProperty") {
            const bool use_idx_table = (!asset.soft_object_paths.empty() &&
                                        vs == static_cast<size_t>(4 + cnt * 4));
            if (use_idx_table) {
                for (int32_t k = 0; k < cnt && ar.Pos() + 4 <= vo + vs; ++k) {
                    int32_t sidx = ar.Read<int32_t>();
                    std::string full = (sidx >= 0 && static_cast<size_t>(sidx) < asset.soft_object_paths.size())
                        ? asset.soft_object_paths[static_cast<size_t>(sidx)]
                        : "";
                    if (inner == "SoftClassProperty") out.array_val.push_back(FReflectedPropValue::MakeClassPath(std::move(full)));
                    else out.array_val.push_back(FReflectedPropValue::MakeObjectPath(std::move(full)));
                }
            } else {
                for (int32_t k = 0; k < cnt && ar.Pos() + 16 <= vo + vs; ++k) {
                    std::string pkg_nm = ar.ReadFName(asset.names);
                    std::string asset_nm = ar.ReadFName(asset.names);
                    (void)ar.ReadFString(); // SubPathString
                    std::string full = (!pkg_nm.empty() && pkg_nm != "None")
                        ? ((!asset_nm.empty() && asset_nm != "None") ? (pkg_nm + "." + asset_nm) : pkg_nm)
                        : "";
                    if (inner == "SoftClassProperty") out.array_val.push_back(FReflectedPropValue::MakeClassPath(std::move(full)));
                    else out.array_val.push_back(FReflectedPropValue::MakeObjectPath(std::move(full)));
                }
            }
            return true;
        }
        if (inner == "NameProperty") {
            for (int32_t k = 0; k < cnt && ar.Pos() + 8 <= vo + vs; ++k) {
                out.array_val.push_back(FReflectedPropValue::MakeName(ar.ReadFName(asset.names)));
            }
            return true;
        }
        if (inner == "StrProperty") {
            for (int32_t k = 0; k < cnt && ar.Pos() + 4 <= vo + vs; ++k) {
                out.array_val.push_back(FReflectedPropValue::MakeString(ar.ReadFString()));
            }
            return true;
        }
        if (inner == "IntProperty") {
            for (int32_t k = 0; k < cnt && ar.Pos() + 4 <= vo + vs; ++k) {
                out.array_val.push_back(FReflectedPropValue::MakeInt(ar.Read<int32_t>()));
            }
            return true;
        }
        if (inner == "FloatProperty") {
            for (int32_t k = 0; k < cnt && ar.Pos() + 4 <= vo + vs; ++k) {
                out.array_val.push_back(FReflectedPropValue::MakeFloat(ar.Read<float>()));
            }
            return true;
        }
        if (inner == "StructProperty") {
            // Classic UE 5.0-5.3 arrays of structs embed an inner StructProperty FPropertyTag header
            if (asset.package_format_version < 1012 && ar.Pos() + 49 <= vo + vs) {
                std::string inner_nm = ar.ReadFName(asset.names);
                std::string inner_ty = ar.ReadFName(asset.names);
                (void)ar.Read<int32_t>(); // total byte size
                (void)ar.Read<int32_t>(); // array idx
                std::string inner_st = ar.ReadFName(asset.names);
                ar.Skip(16); // struct guid
                uint8_t hg = ar.Read<uint8_t>();
                if (hg != 0) ar.Skip(16);
                (void)inner_nm; (void)inner_ty; (void)inner_st;
            }
            const size_t elems_start = ar.Pos();
            for (int32_t k = 0; k < cnt && ar.Pos() + 8 <= vo + vs; ++k) {
                std::vector<ParsedProp> elem_props;
                if (!ParseTaggedProperties(ar, vo + vs, asset.names, elem_props, false, asset.package_format_version)) break;
                FReflectedPropValue elem_val;
                elem_val.kind = EReflectedValueKind::Map;
                for (const auto& ep : elem_props) {
                    FReflectedPropValue ev;
                    if (DecodeSingleParsedProp(ep, data, size, asset, ev, depth + 1)) {
                        elem_val.map_val[ep.name] = std::move(ev);
                    }
                }
                out.array_val.push_back(std::move(elem_val));
            }
            // Native-serialized FRichCurveKey array fallback (27 or 28 bytes per key: 3x uint8 + 6x float)
            if (out.array_val.empty() && p.name == "Keys" && cnt > 0 && cnt <= 256) {
                const size_t rem = (vo + vs) - elems_start;
                const size_t stride = (rem == static_cast<size_t>(cnt) * 27u) ? 27u
                                    : (rem == static_cast<size_t>(cnt) * 28u ? 28u : 0u);
                if (stride != 0u) {
                    const size_t f_off = (stride == 28u) ? 4u : 3u;
                    for (int32_t k = 0; k < cnt; ++k) {
                        const uint8_t* kp = data + elems_start + static_cast<size_t>(k) * stride;
                        float vals[6]{};
                        std::memcpy(vals, kp + f_off, sizeof(vals));
                        if (std::isfinite(vals[0]) && std::isfinite(vals[1])) {
                            FReflectedPropValue kv;
                            kv.kind = EReflectedValueKind::Map;
                            kv.map_val["Time"] = FReflectedPropValue::MakeFloat(vals[0]);
                            kv.map_val["Value"] = FReflectedPropValue::MakeFloat(vals[1]);
                            kv.map_val["ArriveTangent"] = FReflectedPropValue::MakeFloat(vals[2]);
                            kv.map_val["LeaveTangent"] = FReflectedPropValue::MakeFloat(vals[4]);
                            out.array_val.push_back(std::move(kv));
                        }
                    }
                }
            }
            return true;
        }
        return false;
    }
    if (tn == "MapProperty" && vs >= 8) {
        const std::string kt = (p.type.inners.size() >= 1) ? p.type.inners[0].name : "";
        const std::string vt = (p.type.inners.size() >= 2) ? p.type.inners[1].name : "";
        BinReader mr(data, size, vo);
        auto readMapKey = [&](std::string& out_key) -> bool {
            if (kt == "NameProperty") { out_key = mr.ReadFName(asset.names); return mr.Ok(); }
            if (kt == "StrProperty") { out_key = mr.ReadFString(); return mr.Ok(); }
            if (kt == "ObjectProperty" || kt == "ClassProperty") {
                out_key = ResolveAnyPackageIndex(mr.Read<int32_t>(), asset);
                return mr.Ok();
            }
            if (kt == "SoftObjectProperty" || kt == "SoftClassProperty") {
                std::string pkg_nm = mr.ReadFName(asset.names);
                std::string asset_nm = mr.ReadFName(asset.names);
                (void)mr.ReadFString();
                out_key = (!pkg_nm.empty() && pkg_nm != "None")
                    ? ((!asset_nm.empty() && asset_nm != "None") ? (pkg_nm + "." + asset_nm) : pkg_nm)
                    : "";
                return mr.Ok();
            }
            if (kt == "IntProperty") {
                out_key = std::to_string(mr.Read<int32_t>());
                return mr.Ok();
            }
            return false;
        };
        int32_t num_keys_to_remove = mr.Read<int32_t>();
        if (num_keys_to_remove < 0 || num_keys_to_remove > 1024) return false;
        for (int32_t k = 0; k < num_keys_to_remove && mr.Pos() < vo + vs; ++k) {
            std::string dummy_k;
            if (!readMapKey(dummy_k)) return false;
        }
        int32_t cnt = mr.Read<int32_t>();
        if (cnt < 0 || cnt > 2048) return false;
        out = FReflectedPropValue{};
        out.kind = EReflectedValueKind::Map;
        for (int32_t k = 0; k < cnt && mr.Pos() < vo + vs; ++k) {
            std::string key_str;
            if (!readMapKey(key_str)) break;
            FReflectedPropValue val;
            if (vt == "NameProperty") val = FReflectedPropValue::MakeName(mr.ReadFName(asset.names));
            else if (vt == "StrProperty") val = FReflectedPropValue::MakeString(mr.ReadFString());
            else if (vt == "IntProperty") val = FReflectedPropValue::MakeInt(mr.Read<int32_t>());
            else if (vt == "FloatProperty") val = FReflectedPropValue::MakeFloat(mr.Read<float>());
            else if (vt == "DoubleProperty") val = FReflectedPropValue::MakeDouble(mr.Read<double>());
            else if (vt == "BoolProperty") val = FReflectedPropValue::MakeBool(mr.Read<uint8_t>() != 0);
            else if (vt == "ObjectProperty" || vt == "ClassProperty") {
                std::string rp = ResolveAnyPackageIndex(mr.Read<int32_t>(), asset);
                val = (vt == "ClassProperty") ? FReflectedPropValue::MakeClassPath(std::move(rp))
                                              : FReflectedPropValue::MakeObjectPath(std::move(rp));
            } else if (vt == "SoftObjectProperty" || vt == "SoftClassProperty") {
                std::string pkg_nm = mr.ReadFName(asset.names);
                std::string asset_nm = mr.ReadFName(asset.names);
                (void)mr.ReadFString();
                std::string full = (!pkg_nm.empty() && pkg_nm != "None")
                    ? ((!asset_nm.empty() && asset_nm != "None") ? (pkg_nm + "." + asset_nm) : pkg_nm)
                    : "";
                val = (vt == "SoftClassProperty") ? FReflectedPropValue::MakeClassPath(std::move(full))
                                                  : FReflectedPropValue::MakeObjectPath(std::move(full));
            } else break;
            if (!mr.Ok()) break;
            if (!key_str.empty()) out.map_val[std::move(key_str)] = std::move(val);
        }
        return true;
    }
    return false;
}

} // namespace

bool ExtractUAssetObjectProperties(
    const std::string& package_or_disk_path,
    std::unordered_map<std::string, FReflectedPropValue>& out_cdo_props,
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>>* out_subobject_props,
    std::string* out_primary_class,
    std::vector<std::string>* out_export_classes) {
    out_cdo_props.clear();
    if (out_subobject_props) out_subobject_props->clear();
    if (out_export_classes) out_export_classes->clear();

    std::string disk_path = ResolvePackagePathToDisk(package_or_disk_path, ".uasset");
    if (disk_path.empty()) return false;

    ParsedUAsset asset;
    if (!LoadUAssetFile(disk_path, asset, false, nullptr)) return false;
    if (out_primary_class) *out_primary_class = asset.primary_class;

    MappedFileView bytes;
    if (!bytes.Open(disk_path)) return false;

    const uint8_t* data = bytes.data();
    const size_t size = bytes.size();
    const int32_t pv = asset.package_format_version;

    // Locate CDO export (Default__*) first; otherwise primary asset export
    int target_cdo_idx = -1;
    for (size_t i = 0; i < asset.exports.size(); ++i) {
        if (out_export_classes) out_export_classes->push_back(asset.exports[i].class_name);
        if (asset.exports[i].object_name.rfind("Default__", 0) == 0) {
            target_cdo_idx = static_cast<int>(i);
        }
    }
    if (target_cdo_idx < 0 && !asset.exports.empty()) {
        for (size_t i = 0; i < asset.exports.size(); ++i) {
            if (asset.exports[i].object_name == asset.primary_name && asset.exports[i].serial_size > 0) {
                target_cdo_idx = static_cast<int>(i);
                break;
            }
        }
        if (target_cdo_idx < 0) target_cdo_idx = 0;
    }

    auto parseExportProps = [&](const UAssetExport& ex, std::unordered_map<std::string, FReflectedPropValue>& dst) {
        if (ex.serial_offset < 0 || ex.serial_size <= 0) return;
        size_t s0 = static_cast<size_t>(ex.serial_offset);
        size_t s1 = s0 + static_cast<size_t>(ex.serial_size);
        if (s1 > size) return;
        std::vector<ParsedProp> props;
        bool ok = false;
        if (pv >= 1012) {
            BinReader r(data, size, s0);
            ok = ParseTaggedProperties(r, s1, asset.names, props, true, pv) && !props.empty();
            if (!ok) {
                BinReader r2(data, size, s0);
                ok = ParseTaggedProperties(r2, s1, asset.names, props, false, pv) && !props.empty();
            }
        } else {
            BinReader r(data, size, s0);
            ok = ParseTaggedProperties(r, s1, asset.names, props, false, pv);
        }
        if (!ok) return;
        for (const auto& p : props) {
            FReflectedPropValue val;
            if (DecodeSingleParsedProp(p, data, size, asset, val, 0)) {
                dst[p.name] = std::move(val);
            }
        }
    };

    if (target_cdo_idx >= 0) {
        parseExportProps(asset.exports[static_cast<size_t>(target_cdo_idx)], out_cdo_props);
    }

    if (out_subobject_props) {
        for (size_t i = 0; i < asset.exports.size(); ++i) {
            if (static_cast<int>(i) == target_cdo_idx) continue;
            const auto& ex = asset.exports[i];
            if (ex.serial_offset < 0 || ex.serial_size <= 0) continue;
            std::unordered_map<std::string, FReflectedPropValue> sub_map;
            parseExportProps(ex, sub_map);
            if (!sub_map.empty()) {
                (*out_subobject_props)[ex.object_name] = sub_map;
                std::string exp_key = "@export:" + std::to_string(i + 1) + ":" + ex.class_name + ":" + ex.object_name;
                (*out_subobject_props)[exp_key] = std::move(sub_map);
            }
        }
    }
    return true;
}

bool ExtractUAssetDataTableReflectedRows(
    const std::string& file_path,
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>>& out_rows) {
    out_rows.clear();
    std::string disk_path = ResolvePackagePathToDisk(file_path, ".uasset");
    if (disk_path.empty()) return false;

    ParsedUAsset asset;
    if (!LoadUAssetFile(disk_path, asset, false, nullptr)) return false;

    const UAssetExport* dt_exp = nullptr;
    for (const auto& ex : asset.exports) {
        if (ex.class_name == "DataTable" && ex.serial_offset >= 0 && ex.serial_size > 0) {
            dt_exp = &ex;
            break;
        }
    }
    if (!dt_exp) return false;

    MappedFileView bytes;
    if (!bytes.Open(disk_path)) return false;
    const uint8_t* data = bytes.data();
    const size_t size = bytes.size();
    const int32_t pv = asset.package_format_version;
    const size_t s0 = static_cast<size_t>(dt_exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(dt_exp->serial_size);
    if (s1 > size) return false;

    // 1. Parse UDataTable's own header properties to land on optional UObject FGuid flag + int32 NumRows
    size_t row_map_off = s1;
    auto checkNumRowsAt = [&](size_t pos) -> bool {
        if (pos + 12 > s1) return false;
        BinReader peek(data, size, pos);
        int32_t nr = peek.Read<int32_t>();
        std::string first_key = peek.ReadFName(asset.names);
        if (nr >= 1 && nr <= 4096 && !first_key.empty() && first_key != "None") {
            row_map_off = pos;
            return true;
        }
        return false;
    };
    auto tryHeader = [&](bool overridable) -> bool {
        BinReader hr(data, size, s0);
        std::vector<ParsedProp> hdr_props;
        if (!ParseTaggedProperties(hr, s1, asset.names, hdr_props, overridable, pv)) return false;
        if (checkNumRowsAt(hr.Pos())) return true;
        if (hr.Pos() + 4 <= s1) {
            int32_t guid_flag = 0;
            std::memcpy(&guid_flag, data + hr.Pos(), 4);
            if (guid_flag == 0 && checkNumRowsAt(hr.Pos() + 4)) return true;
            if (guid_flag != 0 && checkNumRowsAt(hr.Pos() + 20)) return true;
        }
        return false;
    };

    if (!(pv >= 1012 && tryHeader(true)) && !tryHeader(false)) {
        // Fallback scan for None + valid NumRows + valid first row FName
        int32_t none_idx = -1;
        for (size_t i = 0; i < asset.names.size(); ++i) {
            if (asset.names[i] == "None") { none_idx = static_cast<int32_t>(i); break; }
        }
        if (none_idx >= 0) {
            for (size_t p = s0; p + 20 <= s1; ++p) {
                int32_t ni = 0, nn = 0, nr = 0, rk = 0, rn = 0;
                std::memcpy(&ni, data + p, 4);
                std::memcpy(&nn, data + p + 4, 4);
                std::memcpy(&nr, data + p + 8, 4);
                std::memcpy(&rk, data + p + 12, 4);
                std::memcpy(&rn, data + p + 16, 4);
                if (ni == none_idx && nn == 0 && nr >= 1 && nr <= 4096 &&
                    rk >= 0 && static_cast<size_t>(rk) < asset.names.size() && rk != none_idx &&
                    rn >= 0 && rn < 10000) {
                    row_map_off = p + 8;
                    break;
                }
            }
        }
    }

    if (row_map_off + 12 > s1) return false;
    BinReader r(data, size, row_map_off);
    int32_t num_rows = r.Read<int32_t>();
    if (num_rows < 1 || num_rows > 4096) return false;

    for (int32_t i = 0; i < num_rows && r.Pos() + 8 <= s1; ++i) {
        std::string row_name = r.ReadFName(asset.names);
        if (!r.Ok() || row_name.empty() || row_name == "None") break;
        std::vector<ParsedProp> row_props;
        if (!ParseTaggedProperties(r, s1, asset.names, row_props, false, pv)) break;
        auto& pm = out_rows[row_name];
        pm["Name"] = FReflectedPropValue::MakeString(row_name);
        for (const auto& prop : row_props) {
            FReflectedPropValue val;
            if (DecodeSingleParsedProp(prop, data, size, asset, val, 0)) {
                pm[prop.name] = std::move(val);
            }
        }
    }
    return !out_rows.empty();
}

std::string FormatUAssetInspectJson(const ParsedUAsset& a) {
    std::ostringstream oss;
    oss << "{"
        << "\"asset_id\":\"" << a.asset_id.ToString() << "\","
        << "\"file\":\"" << Telemetry::EscapeJson(a.file_path) << "\","
        << "\"package\":\"" << Telemetry::EscapeJson(a.package_name) << "\","
        << "\"package_version\":" << a.package_format_version << ","
        << "\"primary_class\":\"" << Telemetry::EscapeJson(a.primary_class) << "\","
        << "\"primary_name\":\"" << Telemetry::EscapeJson(a.primary_name) << "\","
        << "\"names\":" << a.names.size() << ","
        << "\"imports\":" << a.imports.size() << ","
        << "\"exports\":" << a.exports.size() << ","
        << "\"trailer_payloads\":" << a.trailer_entries.size();

    if (a.has_static_mesh || a.has_skeletal_mesh) {
        oss << ",\"mesh\":{"
            << "\"raw_vertices\":" << a.mesh.raw_vertex_count << ","
            << "\"vertex_instances\":" << a.mesh.positions.size() << ","
            << "\"triangles\":" << a.mesh.triangle_count << ","
            << "\"has_skin_weights\":" << (!a.mesh.skin_weights.empty() ? "true" : "false") << ","
            << "\"material_slots\":" << a.mesh.material_slots.size() << ","
            << "\"bounds_min\":[" << a.mesh.bounds.Min.X << "," << a.mesh.bounds.Min.Y << "," << a.mesh.bounds.Min.Z << "],"
            << "\"bounds_max\":[" << a.mesh.bounds.Max.X << "," << a.mesh.bounds.Max.Y << "," << a.mesh.bounds.Max.Z << "]"
            << "}";
    }
    if (!a.bones.empty()) {
        oss << ",\"bones\":" << a.bones.size();
    }
    if (!a.morph_targets.empty()) {
        oss << ",\"morph_targets\":[";
        for (size_t i = 0; i < a.morph_targets.size(); ++i) {
            if (i) oss << ",";
            oss << "{\"name\":\"" << Telemetry::EscapeJson(a.morph_targets[i].name)
                << "\",\"deltas\":" << a.morph_targets[i].deltas.size() << "}";
        }
        oss << "]";
    }
    if (a.has_texture) {
        oss << ",\"texture\":{\"width\":" << a.texture.width
            << ",\"height\":" << a.texture.height
            << ",\"format\":\"" << Telemetry::EscapeJson(a.texture.source_format)
            << "\",\"rgba8_bytes\":" << a.texture.rgba8_pixels.size() << "}";
    }
    if (a.has_material) {
        oss << ",\"material\":{\"is_instance\":" << (a.material.is_instance ? "true" : "false")
            << ",\"parent\":\"" << Telemetry::EscapeJson(a.material.parent_asset_path) << "\""
            << ",\"blend_mode\":\"" << Telemetry::EscapeJson(a.material.blend_mode) << "\""
            << ",\"scalars\":" << a.material.scalar_params.size()
            << ",\"vectors\":" << a.material.vector_params.size()
            << ",\"textures\":" << a.material.referenced_textures.size()
            << ",\"expression_nodes\":" << a.material.graph.nodes.size() << "}";
    }
    oss << "}";
    return oss.str();
}

} // namespace ooovio
