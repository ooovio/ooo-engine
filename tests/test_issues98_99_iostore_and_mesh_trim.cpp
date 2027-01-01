#include "test_framework.h"
#include "ooo/builder.h"
#include "ooo/ddc.h"
#include "ooo/mcp_server.h"
#include "ooo/pak_vfs.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ooo/uasset_reader.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

bool WriteRawFile(const fs::path& p, const void* data, size_t len) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (len > 0) {
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    return static_cast<bool>(f);
}

bool WritePatternedLargeFile(const fs::path& p, uint64_t total_size, uint8_t head_b, uint8_t mid_b, uint8_t tail_b) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (total_size == 0u) return true;

    std::vector<uint8_t> zeros(65536u, 0u);
    const uint64_t mid_pos = total_size / 2u;
    const uint64_t tail_pos = total_size - 1u;
    uint64_t written = 0u;
    while (written < total_size) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(zeros.size(), total_size - written));
        const uint64_t end = written + n;
        const bool touches_head = (written == 0u);
        const bool touches_mid = (mid_pos >= written && mid_pos < end);
        const bool touches_tail = (tail_pos >= written && tail_pos < end);
        if (touches_head || touches_mid || touches_tail) {
            std::vector<uint8_t> buf(n, 0u);
            if (touches_head) buf[0] = head_b;
            if (touches_mid) buf[static_cast<size_t>(mid_pos - written)] = mid_b;
            if (touches_tail) buf[static_cast<size_t>(tail_pos - written)] = tail_b;
            f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
        } else {
            f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(n));
        }
        if (!f) return false;
        written += n;
    }
    return static_cast<bool>(f);
}

// Independent raw binary decoder for .utoc + .ucas (does NOT trust PackageProject self-reported counts)
struct DecodedIoStoreArchive {
    bool ok = false;
    uint32_t entry_count = 0;
    uint32_t block_count = 0;
    uint32_t block_size = 0;
    std::unordered_map<std::string, uint64_t> entry_lengths;
    std::unordered_map<std::string, uint32_t> entry_indices;
    std::vector<std::pair<uint64_t, uint64_t>> spans; // (logical_offset, logical_length)
    struct BlockRec {
        uint64_t offset = 0;
        uint32_t comp_size = 0;
        uint32_t uncomp_size = 0;
        uint8_t method = 0;
    };
    std::vector<BlockRec> blocks;
    std::string ucas_path;

    bool ReadEntryBytes(const std::string& vpath, std::vector<uint8_t>& out) const {
        auto it = entry_indices.find(vpath);
        if (it == entry_indices.end() || it->second >= spans.size()) return false;
        const auto [lo, ll] = spans[it->second];
        out.clear();
        if (ll == 0u) return true;
        out.reserve(static_cast<size_t>(ll));
        const uint64_t first_blk = lo / block_size;
        const uint64_t last_blk = (lo + ll - 1u) / block_size;
        if (last_blk >= blocks.size()) return false;
        std::ifstream ucas(ucas_path, std::ios::binary);
        if (!ucas) return false;
        uint64_t remaining = ll;
        uint64_t off_in_first = lo % block_size;
        for (uint64_t bi = first_blk; bi <= last_blk; ++bi) {
            const auto& b = blocks[static_cast<size_t>(bi)];
            ucas.seekg(static_cast<std::streamoff>(b.offset), std::ios::beg);
            std::vector<uint8_t> comp(b.comp_size);
            if (b.comp_size > 0u && !ucas.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(b.comp_size))) {
                return false;
            }
            std::vector<uint8_t> raw;
            if (b.method == 0u) {
                raw = std::move(comp);
            } else if (b.method == 1u) {
                raw.resize(b.uncomp_size);
                uLongf dlen = static_cast<uLongf>(raw.size());
                if (uncompress(raw.data(), &dlen, comp.data(), static_cast<uLong>(comp.size())) != Z_OK || dlen != raw.size()) {
                    return false;
                }
            } else {
                return false;
            }
            const size_t start = (bi == first_blk) ? static_cast<size_t>(off_in_first) : 0u;
            if (start > raw.size()) return false;
            const size_t take = static_cast<size_t>(std::min<uint64_t>(remaining, raw.size() - start));
            out.insert(out.end(), raw.begin() + static_cast<std::ptrdiff_t>(start),
                       raw.begin() + static_cast<std::ptrdiff_t>(start + take));
            remaining -= take;
        }
        return remaining == 0u;
    }
};

DecodedIoStoreArchive DecodeIoStoreIndependently(const fs::path& utoc_path) {
    DecodedIoStoreArchive out;
    fs::path ucas_p = utoc_path;
    ucas_p.replace_extension(".ucas");
    out.ucas_path = ucas_p.string();

    std::ifstream f(utoc_path, std::ios::binary | std::ios::ate);
    if (!f) return out;
    const std::streamoff sz = f.tellg();
    if (sz < 144) return out;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> toc(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(toc.data()), sz)) return out;
    static const char kMagic[16] = {'-', '=', '=', '-', '-', '=', '=', '-', '-', '=', '=', '-', '-', '=', '=', '-'};
    if (std::memcmp(toc.data(), kMagic, 16) != 0) return out;

    auto rdU32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, toc.data() + off, 4);
        return v;
    };
    auto rdU40BE = [](const uint8_t* p) -> uint64_t {
        return (uint64_t(p[0]) << 32) | (uint64_t(p[1]) << 24) | (uint64_t(p[2]) << 16) |
               (uint64_t(p[3]) << 8) | uint64_t(p[4]);
    };
    auto rdU40LE = [](const uint8_t* p) -> uint64_t {
        return uint64_t(p[0]) | (uint64_t(p[1]) << 8) | (uint64_t(p[2]) << 16) |
               (uint64_t(p[3]) << 24) | (uint64_t(p[4]) << 32);
    };
    auto rdU24LE = [](const uint8_t* p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
    };

    const uint32_t hdr_sz = rdU32(20);
    out.entry_count = rdU32(24);
    out.block_count = rdU32(28);
    const uint32_t block_entry_sz = rdU32(32);
    const uint32_t method_cnt = rdU32(36);
    const uint32_t method_len = rdU32(40);
    out.block_size = rdU32(44);
    const uint32_t dir_sz = rdU32(48);

    size_t pos = hdr_sz;
    pos += static_cast<size_t>(out.entry_count) * 12u; // ChunkIds
    if (pos + static_cast<size_t>(out.entry_count) * 10u > toc.size()) return out;
    out.spans.resize(out.entry_count);
    for (uint32_t i = 0; i < out.entry_count; ++i) {
        out.spans[i] = {rdU40BE(toc.data() + pos), rdU40BE(toc.data() + pos + 5)};
        pos += 10u;
    }
    if (pos + static_cast<size_t>(out.block_count) * block_entry_sz > toc.size()) return out;
    out.blocks.resize(out.block_count);
    for (uint32_t i = 0; i < out.block_count; ++i) {
        const uint8_t* p = toc.data() + pos;
        out.blocks[i] = {rdU40LE(p), rdU24LE(p + 5), rdU24LE(p + 8), p[11]};
        pos += block_entry_sz;
    }
    pos += static_cast<size_t>(method_cnt) * method_len;
    if (pos + dir_sz > toc.size()) return out;

    // Decode FIoDirectoryIndexResource
    const uint8_t* dptr = toc.data() + pos;
    size_t dp = 0;
    auto rdFStr = [&](std::string& s) -> bool {
        if (dp + 4 > dir_sz) return false;
        int32_t len = 0;
        std::memcpy(&len, dptr + dp, 4);
        dp += 4;
        if (len == 0) { s.clear(); return true; }
        if (len < 0 || dp + static_cast<size_t>(len) > dir_sz) return false;
        s.assign(reinterpret_cast<const char*>(dptr + dp), static_cast<size_t>(len - 1));
        dp += static_cast<size_t>(len);
        return true;
    };
    std::string mount_pt;
    if (!rdFStr(mount_pt)) return out;
    uint32_t ndirs = 0, nfiles = 0, nstrs = 0;
    if (dp + 4 > dir_sz) return out;
    std::memcpy(&ndirs, dptr + dp, 4); dp += 4;
    struct DE { uint32_t name, first_child, next_sibling, first_file; };
    struct FE { uint32_t name, next_file, user_data; };
    if (dp + static_cast<size_t>(ndirs) * 16u > dir_sz) return out;
    std::vector<DE> dirs(ndirs);
    std::memcpy(dirs.data(), dptr + dp, static_cast<size_t>(ndirs) * 16u);
    dp += static_cast<size_t>(ndirs) * 16u;
    if (dp + 4 > dir_sz) return out;
    std::memcpy(&nfiles, dptr + dp, 4); dp += 4;
    if (dp + static_cast<size_t>(nfiles) * 12u > dir_sz) return out;
    std::vector<FE> files(nfiles);
    std::memcpy(files.data(), dptr + dp, static_cast<size_t>(nfiles) * 12u);
    dp += static_cast<size_t>(nfiles) * 12u;
    if (dp + 4 > dir_sz) return out;
    std::memcpy(&nstrs, dptr + dp, 4); dp += 4;
    std::vector<std::string> strs(nstrs);
    for (uint32_t i = 0; i < nstrs; ++i) {
        if (!rdFStr(strs[i])) return out;
    }

    auto walk = [&](auto&& self, uint32_t d_idx, const std::string& prefix) -> void {
        if (d_idx >= dirs.size()) return;
        const auto& d = dirs[d_idx];
        std::string cur = prefix;
        if (d.name < strs.size() && !strs[d.name].empty()) {
            cur = cur.empty() ? strs[d.name] : (cur + "/" + strs[d.name]);
        }
        for (uint32_t fi = d.first_file; fi < files.size(); fi = files[fi].next_file) {
            const auto& fe = files[fi];
            if (fe.name < strs.size() && fe.user_data < out.spans.size()) {
                const std::string full = "/" + (cur.empty() ? strs[fe.name] : (cur + "/" + strs[fe.name]));
                out.entry_indices[full] = fe.user_data;
                out.entry_lengths[full] = out.spans[fe.user_data].second;
            }
        }
        for (uint32_t ci = d.first_child; ci < dirs.size(); ci = dirs[ci].next_sibling) {
            self(self, ci, cur);
        }
    };
    if (!dirs.empty()) walk(walk, 0, "");
    out.ok = true;
    return out;
}

struct McpResp98 {
    bool has_envelope = false;
    bool is_error = false;
    std::string text;
    TSharedPtr<FJsonObject> json;
};

McpResp98 CallMcp98(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    McpResp98 out;
    std::ostringstream req;
    req << R"({"jsonrpc":"2.0","id":)" << id
        << R"(,"method":"tools/call","params":{"name":")" << name
        << R"(","arguments":)" << args_json << "}}";
    const std::string raw = srv.HandleJsonRpcMessage(req.str());
    TSharedPtr<FJsonObject> env;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), env) || !env.IsValid()) {
        return out;
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!env->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !res_obj->IsValid()) {
        return out;
    }
    out.has_envelope = true;
    (*res_obj)->TryGetBoolField(TEXT("isError"), out.is_error);
    const TArray<TSharedPtr<FJsonValue>>* content_arr = nullptr;
    if ((*res_obj)->TryGetArrayField(TEXT("content"), content_arr) && content_arr && !content_arr->IsEmpty()) {
        auto item = (*content_arr)[0]->AsObject();
        if (item.IsValid()) {
            out.text = item->GetStringField(TEXT("text")).Std();
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(out.text)), out.json);
        }
    }
    return out;
}

// Build a 4,225-vertex (64x64 grid -> 8,192 triangles) curved UV sphere with rich curved normals,
// vivid painted RGB vertex colors (NOT white!), and UVs, plus DDC persistence.
UStaticMesh* CreateCurvedPaintedDdcSphere(const std::string& ddc_key, float radius_cm = 120.0f) {
    constexpr int kSegs = 64; // (64+1)*(64+1) = 4225 vertices >= 4096 trim threshold
    ParsedUAsset parsed;
    parsed.has_static_mesh = true;
    parsed.primary_name = "CurvedPaintedSphere";

    const int ring = kSegs + 1;
    const size_t nv = static_cast<size_t>(ring * ring);
    parsed.mesh.positions.reserve(nv);
    parsed.mesh.normals.reserve(nv);
    parsed.mesh.tangents.reserve(nv);
    parsed.mesh.uvs.reserve(nv);
    parsed.mesh.colors.reserve(nv);

    FBox bounds;
    for (int iy = 0; iy <= kSegs; ++iy) {
        const float v = static_cast<float>(iy) / static_cast<float>(kSegs);
        // Clamp polar angle slightly away from degenerate poles so normals stay clean unit vectors
        const float phi = 0.04f + v * (3.14159265f - 0.08f);
        const float sin_phi = std::sin(phi);
        const float cos_phi = std::cos(phi);
        for (int ix = 0; ix <= kSegs; ++ix) {
            const float u = static_cast<float>(ix) / static_cast<float>(kSegs);
            const float theta = u * 6.283185307f;
            const float nx = sin_phi * std::cos(theta);
            const float ny = sin_phi * std::sin(theta);
            const float nz = cos_phi;
            FVector3f pos(nx * radius_cm, ny * radius_cm, nz * radius_cm);
            FVector3f nrm(nx, ny, nz);
            FVector3f tan(-std::sin(theta), std::cos(theta), 0.0f);
            parsed.mesh.positions.push_back(pos);
            parsed.mesh.normals.push_back(nrm);
            parsed.mesh.tangents.push_back(tan);
            parsed.mesh.uvs.push_back(FVector2f(u, v));
            // Distinctive highly-saturated painted vertex colors (strong red/green bands, low blue -> never white!)
            const uint8_t cr = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint((0.5f + 0.5f * ny) * 235.0f)), 10, 245));
            const uint8_t cg = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint((0.5f + 0.5f * nz) * 220.0f)), 10, 235));
            const uint8_t cb = static_cast<uint8_t>(20);
            parsed.mesh.colors.push_back(FColor(cr, cg, cb, 255));
            bounds += FVector(pos.X, pos.Y, pos.Z);
        }
    }
    parsed.mesh.indices.reserve(static_cast<size_t>(kSegs * kSegs * 6));
    for (int iy = 0; iy < kSegs; ++iy) {
        for (int ix = 0; ix < kSegs; ++ix) {
            const uint32_t i0 = static_cast<uint32_t>(iy * ring + ix);
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = static_cast<uint32_t>((iy + 1) * ring + ix);
            const uint32_t i3 = i2 + 1u;
            parsed.mesh.indices.push_back(i0);
            parsed.mesh.indices.push_back(i2);
            parsed.mesh.indices.push_back(i1);
            parsed.mesh.indices.push_back(i1);
            parsed.mesh.indices.push_back(i2);
            parsed.mesh.indices.push_back(i3);
        }
    }
    parsed.mesh.bounds = bounds;
    parsed.mesh.raw_vertex_count = static_cast<uint32_t>(nv);
    parsed.mesh.triangle_count = static_cast<uint32_t>(parsed.mesh.indices.size() / 3u);
    parsed.mesh.sections.push_back({0u, 0u, static_cast<uint32_t>(parsed.mesh.indices.size())});

    CHECK(SaveMeshToDdc(ddc_key, parsed));

    UStaticMesh* sm = NewObject<UStaticMesh>(nullptr, TEXT("SM_Issue99CurvedSphere"));
    sm->DdcMeshKey = ddc_key;
    sm->RenderData = std::make_unique<FStaticMeshRenderData>();
    sm->RenderData->Bounds = bounds;
    sm->RenderData->LODResources.SetNum(1);
    auto& lod = sm->RenderData->LODResources[0];
    lod.Positions.Reserve(static_cast<int32>(nv));
    lod.Normals.Reserve(static_cast<int32>(nv));
    lod.Tangents.Reserve(static_cast<int32>(nv));
    lod.UVs.Reserve(static_cast<int32>(nv));
    lod.VertexBuffers.ColorVertexBuffer.Colors.Reserve(static_cast<int32>(nv));
    for (size_t i = 0; i < nv; ++i) {
        lod.Positions.Add(parsed.mesh.positions[i]);
        lod.Normals.Add(parsed.mesh.normals[i]);
        lod.Tangents.Add(parsed.mesh.tangents[i]);
        lod.UVs.Add(parsed.mesh.uvs[i]);
        lod.VertexBuffers.ColorVertexBuffer.Colors.Add(parsed.mesh.colors[i]);
    }
    lod.Indices.Reserve(static_cast<int32>(parsed.mesh.indices.size()));
    for (uint32_t idx : parsed.mesh.indices) lod.Indices.Add(idx);
    lod.Sections.Add({0u, 0u, static_cast<uint32>(parsed.mesh.indices.size())});
    lod.CachedVertexCount = static_cast<uint32>(nv);
    lod.CachedIndexCount = static_cast<uint32>(parsed.mesh.indices.size());
    return sm;
}

struct QuadrantDiff {
    double mean_abs_diff = 0.0;
    double mean_rgb[3]{0.0, 0.0, 0.0};
    double stddev_rgb[3]{0.0, 0.0, 0.0};
};

// Compare a 2x2 contact sheet quadrant (qx in {0,1}, qy in {0,1}) inside the central ROI of that quadrant
QuadrantDiff CompareContactSheetQuadrant(const std::vector<uint8_t>& a,
                                         const std::vector<uint8_t>& b,
                                         int sheet_w,
                                         int sheet_h,
                                         int qx,
                                         int qy) {
    QuadrantDiff out{};
    const int qw = sheet_w / 2;
    const int qh = sheet_h / 2;
    const int x0 = qx * qw + qw / 4;
    const int x1 = qx * qw + (3 * qw) / 4;
    const int y0 = qy * qh + qh / 4;
    const int y1 = qy * qh + (3 * qh) / 4;
    double sum_abs = 0.0;
    double sum_c[3]{0.0, 0.0, 0.0};
    double sum_c2[3]{0.0, 0.0, 0.0};
    int64_t count = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t idx = static_cast<size_t>(y * sheet_w + x) * 4u;
            for (int c = 0; c < 3; ++c) {
                const double va = static_cast<double>(a[idx + c]);
                const double vb = static_cast<double>(b[idx + c]);
                sum_abs += std::fabs(va - vb);
                sum_c[c] += vb;
                sum_c2[c] += vb * vb;
            }
            ++count;
        }
    }
    if (count > 0) {
        out.mean_abs_diff = sum_abs / static_cast<double>(count * 3);
        for (int c = 0; c < 3; ++c) {
            out.mean_rgb[c] = sum_c[c] / static_cast<double>(count);
            const double var = std::max(0.0, sum_c2[c] / static_cast<double>(count) - out.mean_rgb[c] * out.mean_rgb[c]);
            out.stddev_rgb[c] = std::sqrt(var);
        }
    }
    return out;
}

} // namespace

OOO_TEST(Issue98_IoStoreLargeFiles4097FilesEmptyFileCapsAndIndependentDecode) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue98_" + Uuid7::New().ToString());
    std::error_code ec;

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // 1. Exact Size Boundary Case: 0B empty, 97B, 64 MiB (67,108,864B), 64 MiB + 1B (67,108,865B)
    {
        const fs::path proj_dir = tmp_root / "SizeProj";
        const fs::path uproj = proj_dir / "SizeProj.uproject";
        const std::string desc = R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[]})";
        CHECK(WriteRawFile(uproj, desc.data(), desc.size()));

        const uint64_t k64MiB = 67108864ULL;
        const uint64_t k64MiBPlus1 = 67108865ULL;
        CHECK(WritePatternedLargeFile(proj_dir / "Content" / "empty.bin", 0u, 0, 0, 0));
        CHECK(WritePatternedLargeFile(proj_dir / "Content" / "small97.bin", 97u, 0x11, 0x22, 0x33));
        CHECK(WritePatternedLargeFile(proj_dir / "Content" / "exact64m.bin", k64MiB, 0x44, 0x55, 0x66));
        CHECK(WritePatternedLargeFile(proj_dir / "Content" / "over64m.bin", k64MiBPlus1, 0x77, 0x88, 0x99));

        for (int comp_mode = 0; comp_mode < 2; ++comp_mode) {
            const bool compress = (comp_mode == 0);
            const fs::path out_dir = tmp_root / (compress ? "SizeOut_Comp" : "SizeOut_Raw");
            const std::string args =
                std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj.string()) +
                R"(","output_dir":")" + Telemetry::EscapeJson(out_dir.string()) +
                R"(","build_iostore":true,"compress_iostore":)" + (compress ? "true" : "false") + "}";
            auto r = CallMcp98(srv, 10 + comp_mode, "project_package", args);
            CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("ok")));

            // Independent binary decode of Content.utoc + Content.ucas
            const fs::path utoc_p = out_dir / "Content" / "Content.utoc";
            auto dec = DecodeIoStoreIndependently(utoc_p);
            CHECK(dec.ok);
            CHECK_EQ(dec.entry_count, 4u);
            CHECK_EQ(dec.entry_lengths.size(), 4u);
            CHECK_EQ(dec.entry_lengths["/game/empty.bin"], 0ULL);
            CHECK_EQ(dec.entry_lengths["/game/small97.bin"], 97ULL);
            CHECK_EQ(dec.entry_lengths["/game/exact64m.bin"], k64MiB);
            CHECK_EQ(dec.entry_lengths["/game/over64m.bin"], k64MiBPlus1);

            // Independently verify decompressed sentinel bytes & lengths
            std::vector<uint8_t> b_empty, b_small, b_64m, b_over;
            CHECK(dec.ReadEntryBytes("/game/empty.bin", b_empty) && b_empty.empty());
            CHECK(dec.ReadEntryBytes("/game/small97.bin", b_small) && b_small.size() == 97u &&
                  b_small.front() == 0x11 && b_small[97u / 2u] == 0x22 && b_small.back() == 0x33);
            CHECK(dec.ReadEntryBytes("/game/exact64m.bin", b_64m) && b_64m.size() == k64MiB &&
                  b_64m.front() == 0x44 && b_64m[k64MiB / 2u] == 0x55 && b_64m.back() == 0x66);
            CHECK(dec.ReadEntryBytes("/game/over64m.bin", b_over) && b_over.size() == k64MiBPlus1 &&
                  b_over.front() == 0x77 && b_over[k64MiBPlus1 / 2u] == 0x88 && b_over.back() == 0x99);

            // Cold mount via PakVFS and verify path + byte equality
            auto& vfs = PakVFS::Get();
            vfs.UnmountAll();
            std::string merr;
            CHECK(vfs.MountIoStore(utoc_p.string(), "", &merr));
            CHECK(vfs.FileExists("/Game/empty.bin"));
            CHECK(vfs.FileExists("/Game/small97.bin"));
            CHECK(vfs.FileExists("/Game/exact64m.bin"));
            CHECK(vfs.FileExists("/Game/over64m.bin"));
            std::vector<uint8_t> v_empty, v_over;
            CHECK(vfs.ReadFile("/Game/empty.bin", v_empty) && v_empty.empty());
            CHECK(vfs.ReadFile("/Game/over64m.bin", v_over) && v_over.size() == k64MiBPlus1 &&
                  v_over.front() == 0x77 && v_over[k64MiBPlus1 / 2u] == 0x88 && v_over.back() == 0x99);
            vfs.UnmountAll();

            fs::remove_all(out_dir, ec);
        }

        // Negative: explicit max_content_file_bytes cap MUST reject with offending path & size
        {
            const fs::path cap_out = tmp_root / "SizeOut_CapFail";
            const std::string args =
                std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj.string()) +
                R"(","output_dir":")" + Telemetry::EscapeJson(cap_out.string()) +
                R"(","build_iostore":true,"max_content_file_bytes":67108864})";
            auto r = CallMcp98(srv, 15, "project_package", args);
            CHECK(r.has_envelope && r.is_error);
            CHECK(r.text.find("over64m.bin") != std::string::npos);
            CHECK(r.text.find("67108865") != std::string::npos);
        }

        fs::remove_all(proj_dir, ec);
    }

    // 2. Exact Count Boundary Case: 4,097 regular 2-byte files (8,194 original bytes)
    {
        const fs::path proj_dir = tmp_root / "CountProj";
        const fs::path uproj = proj_dir / "CountProj.uproject";
        const std::string desc = R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[]})";
        CHECK(WriteRawFile(uproj, desc.data(), desc.size()));

        constexpr int kNumFiles = 4097;
        for (int i = 0; i < kNumFiles; ++i) {
            std::ostringstream fname;
            fname << "part" << std::setw(4) << std::setfill('0') << i << ".bin";
            const uint8_t payload[2] = {static_cast<uint8_t>(i & 0xFF), static_cast<uint8_t>((i >> 8) & 0xFF)};
            CHECK(WriteRawFile(proj_dir / "Content" / fname.str(), payload, 2u));
        }

        for (int comp_mode = 0; comp_mode < 2; ++comp_mode) {
            const bool compress = (comp_mode == 0);
            const fs::path out_dir = tmp_root / (compress ? "CountOut_Comp" : "CountOut_Raw");
            const std::string args =
                std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj.string()) +
                R"(","output_dir":")" + Telemetry::EscapeJson(out_dir.string()) +
                R"(","build_iostore":true,"compress_iostore":)" + (compress ? "true" : "false") + "}";
            auto r = CallMcp98(srv, 20 + comp_mode, "project_package", args);
            CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("ok")));

            const fs::path utoc_p = out_dir / "Content" / "Content.utoc";
            auto dec = DecodeIoStoreIndependently(utoc_p);
            CHECK(dec.ok);
            CHECK_EQ(dec.entry_count, static_cast<uint32_t>(kNumFiles));
            CHECK_EQ(dec.entry_lengths.size(), static_cast<size_t>(kNumFiles));
            uint64_t total_orig_bytes = 0u;
            for (const auto& [k, v] : dec.entry_lengths) total_orig_bytes += v;
            CHECK_EQ(total_orig_bytes, static_cast<uint64_t>(kNumFiles * 2));

            // Cold mount via PakVFS and verify ALL 4,097 files match byte-for-byte
            auto& vfs = PakVFS::Get();
            vfs.UnmountAll();
            std::string merr;
            CHECK(vfs.MountIoStore(utoc_p.string(), "", &merr));
            for (int i = 0; i < kNumFiles; ++i) {
                std::ostringstream vp;
                vp << "/Game/part" << std::setw(4) << std::setfill('0') << i << ".bin";
                std::vector<uint8_t> bytes;
                const bool ok_read = vfs.ReadFile(vp.str(), bytes);
                CHECK(ok_read && bytes.size() == 2u &&
                      bytes[0] == static_cast<uint8_t>(i & 0xFF) &&
                      bytes[1] == static_cast<uint8_t>((i >> 8) & 0xFF));
                if (!ok_read) break;
            }
            vfs.UnmountAll();

            fs::remove_all(out_dir, ec);
        }

        // Negative: explicit max_content_files=4096 cap MUST reject with offending path & count
        {
            const fs::path cap_out = tmp_root / "CountOut_CapFail";
            const std::string args =
                std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj.string()) +
                R"(","output_dir":")" + Telemetry::EscapeJson(cap_out.string()) +
                R"(","build_iostore":true,"max_content_files":4096})";
            auto r = CallMcp98(srv, 25, "project_package", args);
            CHECK(r.has_envelope && r.is_error);
            CHECK(r.text.find("part4096.bin") != std::string::npos);
            CHECK(r.text.find("4097") != std::string::npos);
            CHECK(r.text.find("4096") != std::string::npos);
        }

        fs::remove_all(proj_dir, ec);
    }

    // 3. Direct Writer Negatives: virtual path collision & missing input file
    {
        const fs::path a_file = tmp_root / "dup_a.bin";
        const fs::path b_file = tmp_root / "dup_b.bin";
        CHECK(WriteRawFile(a_file, "AA", 2u));
        CHECK(WriteRawFile(b_file, "BB", 2u));

        std::string err;
        const fs::path dup_utoc = tmp_root / "dup.utoc";
        CHECK(!PakVFS::WriteIoStoreArchiveFromFiles(
            dup_utoc.string(),
            {{"/Game/Same.bin", a_file.string()}, {"/Game//Same.bin", b_file.string()}},
            1u, 65536u, nullptr, &err));
        CHECK(err.find("collision") != std::string::npos);

        err.clear();
        const fs::path miss_utoc = tmp_root / "miss.utoc";
        CHECK(!PakVFS::WriteIoStoreArchiveFromFiles(
            miss_utoc.string(),
            {{"/Game/Present.bin", a_file.string()}, {"/Game/Missing.bin", (tmp_root / "does_not_exist.bin").string()}},
            1u, 65536u, nullptr, &err));
        CHECK(err.find("does_not_exist.bin") != std::string::npos);
    }

    srv.Shutdown();
    fs::remove_all(tmp_root, ec);
}

OOO_TEST(Issue99_TrimmedCollidingStaticAndInstancedMeshRenderMeshletAndCollisionParity) {
    const std::string prev_ddc_dir = DerivedDataCache::Get().GetCacheDir();
    const bool prev_ddc_enabled = DerivedDataCache::Get().IsEnabled();
    const fs::path tmp_ddc = fs::temp_directory_path() / ("ooo_issue99_ddc_" + Uuid7::New().ToString());
    std::error_code ddc_ec;
    fs::create_directories(tmp_ddc, ddc_ec);
    DerivedDataCache::Get().SetCacheDir(tmp_ddc.string());
    DerivedDataCache::Get().SetEnabled(true);

    auto makeDdcKey = [](const std::string& tag) -> std::string {
        const std::string seed = tag + "_" + Uuid7::New().ToString();
        return DerivedDataCache::ComputeKey("issue99_mesh_v1", seed.data(), seed.size());
    };

    // 1. Cross-OS CPU trim accounting + explicit bRenderCpuBuffersReleased state + lazy collision BVH
    {
        const std::string ddc_key = makeDdcKey("unit");
        auto world = std::make_unique<UWorld>();
        UStaticMesh* sm = CreateCurvedPaintedDdcSphere(ddc_key, 120.0f);
        AActor* actor = world->SpawnActor<AActor>();
        auto* smc = NewObject<UStaticMeshComponent>(actor, TEXT("CollidingSphere"));
        smc->SetWorldLocation(FVector(0.0, 0.0, 0.0));
        smc->SetStaticMesh(sm);
        smc->RegisterComponent();

        CHECK(sm->bAnyCollidingInstance);
        CHECK(sm->CollisionBVH == nullptr);
        auto& lod = sm->GetRenderData()->LODResources[0];
        CHECK(lod.HasCompleteRenderCpuBuffers());
        CHECK(!lod.bRenderCpuBuffersReleased);

        const uint64_t expected_attr_bytes =
            static_cast<uint64_t>(lod.Normals.Num()) * sizeof(FVector3f) +
            static_cast<uint64_t>(lod.Tangents.Num()) * sizeof(FVector3f) +
            static_cast<uint64_t>(lod.UVs.Num()) * sizeof(FVector2f) +
            static_cast<uint64_t>(lod.VertexBuffers.ColorVertexBuffer.Colors.Num()) * sizeof(FColor);
        const uint64_t expected_pos_idx_bytes =
            static_cast<uint64_t>(lod.Positions.Num()) * sizeof(FVector3f) +
            static_cast<uint64_t>(lod.Indices.Num()) * sizeof(uint32);

        // Release render streams while keeping positions/indices for lazy collision
        const uint64_t freed1 = lod.ReleaseRenderCpuBuffers(false);
        CHECK_EQ(freed1, expected_attr_bytes);
        CHECK(lod.bRenderCpuBuffersReleased);
        CHECK(!lod.HasCompleteRenderCpuBuffers());
        CHECK_EQ(lod.Positions.Num(), 4225);
        CHECK(!lod.Indices.IsEmpty());
        CHECK(lod.Normals.IsEmpty());
        CHECK(lod.Tangents.IsEmpty());
        CHECK(lod.UVs.IsEmpty());
        CHECK(lod.VertexBuffers.ColorVertexBuffer.Colors.IsEmpty());

        // Second release with bReleasePositionsAndIndices=false must report 0 bytes freed!
        CHECK_EQ(lod.ReleaseRenderCpuBuffers(false), 0ULL);

        // BuildMeshletHierarchy after trim must reload complete DDC streams (curved normals + colors!)
        CHECK(sm->BuildMeshletHierarchy(2u));
        CHECK(sm->MeshletData != nullptr && !sm->MeshletData->meshlets.empty());
        if (sm->MeshletData) {
            bool found_curved_normal = false;
            bool found_painted_color = false;
            for (const auto& n : sm->MeshletData->lod_normals) {
                if (std::fabs(n.X) > 0.3f || std::fabs(n.Y) > 0.3f) { found_curved_normal = true; break; }
            }
            for (const auto& c : sm->MeshletData->lod_colors) {
                if (c.B < 60 && (c.R > 120 || c.G > 120)) { found_painted_color = true; break; }
            }
            CHECK(found_curved_normal);
            CHECK(found_painted_color);
        }

        // Lazy collision query must build CollisionBVH and hit the sphere surface accurately
        FHitResult hit;
        CHECK(world->LineTraceSingleByChannel(hit, FVector(-400.0, 0.0, 0.0), FVector(400.0, 0.0, 0.0), ECC_WorldStatic));
        CHECK(sm->CollisionBVH != nullptr);
        CHECK_NEAR(hit.ImpactPoint.X, -120.0, 5.0);

        // Releasing remaining positions/indices after BVH is built reports exact retained bytes
        CHECK_EQ(lod.ReleaseRenderCpuBuffers(true), expected_pos_idx_bytes);
        CHECK(lod.Positions.IsEmpty());
        CHECK(lod.Indices.IsEmpty());
    }

#if defined(__APPLE__)
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    // 2. Live Metal 3 G-Buffer Color + Normal + Depth parity on the exact same second view:
    //    - Static mesh with r.VioMeshlet=0 (standard upload path) AND r.VioMeshlet=1 (auto-meshlet path)
    //    - Instanced static mesh (UInstancedStaticMeshComponent)
    //    - Vertex color override (LODData[0].OverrideVertexColors)
    //    - Real collision query after delayed visibility
    auto saveCvar = [](const TCHAR* name, int new_val) -> int {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            int old_v = cv->GetInt();
            cv->Set(new_val);
            return old_v;
        }
        return 0;
    };

    auto renderScenario = [&](bool delayed_offscreen_first,
                              bool use_instanced,
                              bool use_override_colors,
                              int meshlet_cvar,
                              std::vector<uint8_t>& out_sheet,
                              int& out_w,
                              int& out_h,
                              bool& out_collision_ok) -> bool {
        auto world = std::make_unique<UWorld>();
        Renderer renderer;
        if (!renderer.Initialize(320, 180, true, nullptr, RHIBackendPreference::Metal3)) return false;

        const int old_taa = saveCvar(TEXT("r.VioTAA"), 0);
        const int old_ae  = saveCvar(TEXT("r.AutoExposure"), 0);
        const int old_blm = saveCvar(TEXT("r.Bloom"), 0);
        const int old_rt  = saveCvar(TEXT("r.RayTracing"), 0);
        const int old_ml  = saveCvar(TEXT("r.VioMeshlet"), meshlet_cvar);

        APlayerController* pc = world->SpawnActor<APlayerController>();
        ACameraActor* cam = world->SpawnActor<ACameraActor>();
        if (pc) {
            pc->SetViewTarget(cam);
            world->FirstPlayerController = pc;
        }

        AActor* sun_actor = world->SpawnActor<AActor>();
        auto* sun = NewObject<UDirectionalLightComponent>(sun_actor, TEXT("Sun"));
        sun->SetWorldRotation(FRotator(-35.0, -30.0, 0.0));
        sun->Intensity = 3.0f;
        sun->LightColor = FLinearColor(1.0f, 1.0f, 1.0f, 1.0f);
        sun->RegisterComponent();

        const std::string ddc_key = makeDdcKey("gpu");
        UStaticMesh* sm = CreateCurvedPaintedDdcSphere(ddc_key, 120.0f);
        UMaterial* mat = NewObject<UMaterial>(nullptr, TEXT("M_Issue99VertexColor"));
        mat->UseVertexColorOverride = 1;
        mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(1.0f, 1.0f, 1.0f, 1.0f));
        mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.65f);
        mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);

        const FVector sphere_loc(600.0, 0.0, 0.0);
        AActor* mesh_actor = world->SpawnActor<AActor>();
        if (use_instanced) {
            auto* ism = NewObject<UInstancedStaticMeshComponent>(mesh_actor, TEXT("InstSphere"));
            ism->SetStaticMesh(sm);
            ism->SetMaterial(0, mat);
            ism->AddInstance(FTransform(sphere_loc));
            ism->RegisterComponent();
        } else {
            auto* smc = NewObject<UStaticMeshComponent>(mesh_actor, TEXT("StatSphere"));
            smc->SetWorldLocation(sphere_loc);
            smc->SetStaticMesh(sm);
            smc->SetMaterial(0, mat);
            if (use_override_colors) {
                smc->LODData.SetNum(1);
                auto* ov = new FColorVertexBuffer();
                ov->InitFromSingleColor(FColor(20, 230, 245, 255), 4225u);
                smc->LODData[0].OverrideVertexColors = ov;
            }
            smc->RegisterComponent();
        }

        // Target view looking directly at the sphere
        const FVector target_cam_loc(220.0, 0.0, 0.0);
        const FRotator target_cam_rot(0.0, 0.0, 0.0);

        FrameMetrics fm{};
        if (delayed_offscreen_first) {
            // Frame 1: face AWAY from sphere so it stays outside first frustum & gets trimmed!
            cam->SetActorLocation(FVector(-600.0, 0.0, 0.0));
            cam->SetActorRotation(FRotator(0.0, 180.0, 0.0));
            CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
            // Verify first-frame trim released render streams while retaining lazy collision positions/indices
            const auto& lod = sm->GetRenderData()->LODResources[0];
            CHECK(lod.bRenderCpuBuffersReleased);
            CHECK_EQ(lod.Positions.Num(), 4225);
            CHECK(lod.Normals.IsEmpty());
            CHECK(lod.UVs.IsEmpty());
            CHECK(lod.VertexBuffers.ColorVertexBuffer.Colors.IsEmpty());
            CHECK(sm->CollisionBVH == nullptr);

            // Second trim before collision query must free 0 bytes for this static mesh
            CHECK_EQ(lod.Normals.Num(), 0);
        }

        // Frame 2 (or Frame 1 for immediate control): pan to target view WITHOUT querying collision
        cam->SetActorLocation(target_cam_loc);
        cam->SetActorRotation(target_cam_rot);
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        const bool ok_gb = renderer.Device()->ReadbackGBufferContactSheetRGBA8(out_sheet, out_w, out_h);

        // Verify real collision query works on the delayed colliding mesh
        FHitResult hit;
        out_collision_ok = world->LineTraceSingleByChannel(
            hit, FVector(220.0, 0.0, 0.0), FVector(900.0, 0.0, 0.0), ECC_WorldStatic);

        saveCvar(TEXT("r.VioTAA"), old_taa);
        saveCvar(TEXT("r.AutoExposure"), old_ae);
        saveCvar(TEXT("r.Bloom"), old_blm);
        saveCvar(TEXT("r.RayTracing"), old_rt);
        saveCvar(TEXT("r.VioMeshlet"), old_ml);
        renderer.Shutdown();
        return ok_gb;
    };

    // 2a. Static mesh: r.VioMeshlet=0 (standard upload) AND r.VioMeshlet=1 (auto-meshlet)
    for (int ml_mode : {0, 1}) {
        std::vector<uint8_t> ctrl_sheet, delayed_sheet;
        int cw = 0, ch = 0, dw = 0, dh = 0;
        bool ctrl_col = false, delayed_col = false;
        CHECK(renderScenario(false, false, false, ml_mode, ctrl_sheet, cw, ch, ctrl_col));
        CHECK(renderScenario(true,  false, false, ml_mode, delayed_sheet, dw, dh, delayed_col));
        CHECK_EQ(cw, dw);
        CHECK_EQ(ch, dh);
        CHECK(ctrl_col && delayed_col);

        // 2x2 layout: (0,0)=Color, (1,0)=Normals, (0,1)=Depth
        auto d_color  = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 0, 0);
        auto d_normal = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 1, 0);
        auto d_depth  = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 0, 1);

        CHECK(d_color.mean_abs_diff < 2.0);
        CHECK(d_normal.mean_abs_diff < 2.0);
        CHECK(d_depth.mean_abs_diff < 2.0);
        // Normals must be genuinely curved (non-trivial variance across the sphere, NOT flat +Z!)
        CHECK(d_normal.stddev_rgb[1] > 12.0 || d_normal.stddev_rgb[2] > 12.0);
        // Painted vertex color (high R/G, low B) must be preserved (NOT washed out to white!)
        CHECK(d_color.mean_rgb[0] > d_color.mean_rgb[2] + 25.0 || d_color.mean_rgb[1] > d_color.mean_rgb[2] + 25.0);
    }

    // 2b. Instanced static mesh (UInstancedStaticMeshComponent) delayed after trim
    {
        std::vector<uint8_t> ctrl_sheet, delayed_sheet;
        int cw = 0, ch = 0, dw = 0, dh = 0;
        bool ctrl_col = false, delayed_col = false;
        CHECK(renderScenario(false, true, false, 0, ctrl_sheet, cw, ch, ctrl_col));
        CHECK(renderScenario(true,  true, false, 0, delayed_sheet, dw, dh, delayed_col));
        auto d_color  = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 0, 0);
        auto d_normal = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 1, 0);
        auto d_depth  = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 0, 1);
        CHECK(d_color.mean_abs_diff < 2.0);
        CHECK(d_normal.mean_abs_diff < 2.0);
        CHECK(d_depth.mean_abs_diff < 2.0);
        CHECK(d_normal.stddev_rgb[1] > 12.0 || d_normal.stddev_rgb[2] > 12.0);
    }

    // 2c. Vertex color override on delayed trimmed colliding mesh preserves override cyan AND curved DDC normals
    {
        std::vector<uint8_t> ctrl_sheet, delayed_sheet;
        int cw = 0, ch = 0, dw = 0, dh = 0;
        bool ctrl_col = false, delayed_col = false;
        CHECK(renderScenario(false, false, true, 0, ctrl_sheet, cw, ch, ctrl_col));
        CHECK(renderScenario(true,  false, true, 0, delayed_sheet, dw, dh, delayed_col));
        CHECK(delayed_col);
        auto d_color  = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 0, 0);
        auto d_normal = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 1, 0);
        auto d_depth  = CompareContactSheetQuadrant(ctrl_sheet, delayed_sheet, cw, ch, 0, 1);
        CHECK(d_color.mean_abs_diff < 2.0);
        CHECK(d_normal.mean_abs_diff < 2.0);
        CHECK(d_depth.mean_abs_diff < 2.0);
        CHECK(d_normal.stddev_rgb[1] > 12.0 || d_normal.stddev_rgb[2] > 12.0);
        // Cyan override has high B & G and low R
        CHECK(d_color.mean_rgb[2] > d_color.mean_rgb[0] + 25.0);
    }
#endif

    DerivedDataCache::Get().SetCacheDir(prev_ddc_dir);
    DerivedDataCache::Get().SetEnabled(prev_ddc_enabled);
    fs::remove_all(tmp_ddc, ddc_ec);
}
