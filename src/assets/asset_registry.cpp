#include "ooo/uasset_reader.h"
#include "ooo/blueprint_runtime.h"
#include "ooo/material_compiler.h"
#include "ooo/asset_importer.h"
#include "ooo/uasset_bytecode.h"
#include "ooo/uasset_data_decoders.h"
#include "ooo/uasset_media_decoders.h"
#include "ooo/uasset_physics.h"
#include "ooo/ddc.h"
#include "ooo/texture_decode.h"
#include "ooo/pak_vfs.h"
#include "ooo/telemetry.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/vio_audio_ext.h"
#include "ue/CoreMinimal.h"
#include "ue/Misc/Paths.h"
#include "ue/Engine/DataTable.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Curves/CurveFloat.h"
#include "ue/EnvironmentQuery/EnvQuery.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Sound/SoundBase.h"
#include "ue/EnhancedInput.h"
#include "ue/NiagaraComponent.h"
#include "ue/GameFramework/Actor.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/BehaviorTree/BTTaskNode.h"
#include "ue/BehaviorTree/BTService.h"
#include "ue/Components/CanvasPanel.h"
#include "ue/Components/Overlay.h"
#include "ue/Components/TextBlock.h"
#include "ue/Components/Image.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"
#include "ooo/vio_ui.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace fs = std::filesystem;

namespace ooo {
namespace {

struct AssetCacheState {
    std::mutex Mutex;
    std::unordered_map<std::string, Uuid7> PathToId;
    std::unordered_map<Uuid7, UObject*> IdToObject;
};

AssetCacheState& GetCache() {
    static AssetCacheState S;
    return S;
}

constexpr uint32_t kDdcTexBcMagic = 0x54424331u; // "TBC1"
constexpr uint32_t kDdcMeshMagic  = 0x4D534832u; // "MSH2"

std::string ComputeFileMetaKey(const char* prefix, const std::string& disk_path) {
    std::error_code ec;
    const uint64_t fsz = fs::file_size(disk_path, ec);
    if (ec || fsz == 0u) return {};
    const auto ft = fs::last_write_time(disk_path, ec);
    if (ec) return {};
    const uint64_t mtime_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
    return DerivedDataCache::ComputeKey(prefix, disk_path.data(), disk_path.size(), fsz, mtime_ns);
}

struct DdcBinOut {
    std::vector<uint8_t> buf;
    template <typename T>
    void Pod(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    void Bytes(const void* data, size_t n) {
        if (n == 0u) return;
        const auto* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + n);
    }
    void Str(const std::string& s) {
        uint32_t len = static_cast<uint32_t>(s.size());
        Pod(len);
        Bytes(s.data(), len);
    }
    template <typename T>
    void PodVec(const std::vector<T>& v) {
        uint32_t n = static_cast<uint32_t>(v.size());
        Pod(n);
        Bytes(v.data(), static_cast<size_t>(n) * sizeof(T));
    }
    void StrVec(const std::vector<std::string>& v) {
        uint32_t n = static_cast<uint32_t>(v.size());
        Pod(n);
        for (const auto& s : v) Str(s);
    }
};

struct DdcBinIn {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool ok = true;

    template <typename T>
    bool Pod(T& out) {
        if (!ok || pos + sizeof(T) > size) { ok = false; return false; }
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    bool Str(std::string& out) {
        uint32_t len = 0;
        if (!Pod(len) || pos + len > size) { ok = false; return false; }
        out.assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }
    template <typename T>
    bool PodVec(std::vector<T>& out) {
        uint32_t n = 0;
        if (!Pod(n)) return false;
        const size_t bytes = static_cast<size_t>(n) * sizeof(T);
        if (pos + bytes > size) { ok = false; return false; }
        out.resize(n);
        if (bytes > 0u) std::memcpy(out.data(), data + pos, bytes);
        pos += bytes;
        return true;
    }
    bool StrVec(std::vector<std::string>& out) {
        uint32_t n = 0;
        if (!Pod(n) || n > 65536u) { ok = false; return false; }
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!Str(out[i])) return false;
        }
        return true;
    }
};

bool StoreParsedMeshToDdc(const std::string& ddc_key, const ParsedUAsset& parsed) {
    if (ddc_key.empty() || (!parsed.has_static_mesh && !parsed.has_skeletal_mesh)) return false;
    DdcBinOut w;
    w.Pod(kDdcMeshMagic);
    uint8_t flags = (parsed.has_static_mesh ? 1u : 0u) | (parsed.has_skeletal_mesh ? 2u : 0u);
    w.Pod(flags);
    w.Str(parsed.primary_name);
    w.Str(parsed.skeleton_asset_path);
    w.Pod(parsed.mesh.bounds);
    w.Pod(parsed.mesh.raw_vertex_count);
    w.Pod(parsed.mesh.triangle_count);
    w.PodVec(parsed.mesh.positions);
    w.PodVec(parsed.mesh.normals);
    w.PodVec(parsed.mesh.uvs);
    w.PodVec(parsed.mesh.colors);
    w.PodVec(parsed.mesh.indices);
    w.PodVec(parsed.mesh.source_vertex_id);
    w.PodVec(parsed.mesh.sections);
    w.PodVec(parsed.mesh.skin_weights);
    w.StrVec(parsed.mesh.material_slots);
    w.StrVec(parsed.mesh_material_paths);
    uint32_t nbones = static_cast<uint32_t>(parsed.bones.size());
    w.Pod(nbones);
    for (const auto& b : parsed.bones) {
        w.Str(b.name);
        w.Pod(b.parent_index);
        w.Pod(b.ref_pose);
    }
    uint32_t nmorph = static_cast<uint32_t>(parsed.morph_targets.size());
    w.Pod(nmorph);
    for (const auto& mt : parsed.morph_targets) {
        w.Str(mt.name);
        w.PodVec(mt.deltas);
    }
    return DerivedDataCache::Get().Put(ddc_key, w.buf.data(), w.buf.size());
}

static constexpr uint32_t kDdcMeshMetaMagic = 0x4D4D4533u; // "MME3"

bool StoreParsedMeshMetaToDdc(const std::string& meta_key, const ParsedUAsset& parsed) {
    if (meta_key.empty() || !parsed.has_skeletal_mesh) return false;
    DdcBinOut w;
    w.Pod(kDdcMeshMetaMagic);
    uint8_t flags = (parsed.has_static_mesh ? 1u : 0u) | (parsed.has_skeletal_mesh ? 2u : 0u);
    w.Pod(flags);
    w.Str(parsed.primary_name);
    w.Str(parsed.skeleton_asset_path);
    w.Pod(parsed.mesh.bounds);
    w.Pod(parsed.mesh.raw_vertex_count);
    w.Pod(parsed.mesh.triangle_count);
    const uint32_t vcount = static_cast<uint32_t>(parsed.mesh.positions.size());
    const uint32_t icount = static_cast<uint32_t>(parsed.mesh.indices.size());
    w.Pod(vcount);
    w.Pod(icount);
    w.PodVec(parsed.mesh.sections);
    w.StrVec(parsed.mesh.material_slots);
    w.StrVec(parsed.mesh_material_paths);
    uint32_t nbones = static_cast<uint32_t>(parsed.bones.size());
    w.Pod(nbones);
    for (const auto& b : parsed.bones) {
        w.Str(b.name);
        w.Pod(b.parent_index);
        w.Pod(b.ref_pose);
    }
    uint32_t nmorph = static_cast<uint32_t>(parsed.morph_targets.size());
    w.Pod(nmorph);
    for (const auto& mt : parsed.morph_targets) {
        w.Str(mt.name);
        const uint32_t dcnt = static_cast<uint32_t>(mt.deltas.size());
        w.Pod(dcnt);
    }
    // Optional physics asset package path discovered from imports (with header-only fallback if loaded from mesh_file_v2 DDC)
    auto findPaPkg = [](const std::vector<UAssetImport>& imps) -> std::string {
        for (const auto& imp : imps) {
            if (imp.class_name == "PhysicsAsset") {
                std::string pkg = imp.package_name;
                if (pkg.rfind("/Game/", 0) != 0 && imp.outer_index < 0) {
                    int32_t oi = -imp.outer_index - 1;
                    if (oi >= 0 && static_cast<size_t>(oi) < imps.size()) {
                        pkg = imps[static_cast<size_t>(oi)].object_name;
                    }
                }
                if (pkg.rfind("/Game/", 0) == 0) return pkg;
            }
        }
        return {};
    };
    std::string pa_pkg = findPaPkg(parsed.imports);
    if (pa_pkg.empty() && !parsed.file_path.empty()) {
        ParsedUAsset hdr_meta;
        if (LoadUAssetFile(parsed.file_path, hdr_meta, false, nullptr)) {
            pa_pkg = findPaPkg(hdr_meta.imports);
        }
    }
    w.Str(pa_pkg);
    return DerivedDataCache::Get().Put(meta_key, w.buf.data(), w.buf.size());
}

USkeletalMesh* TryLoadLazySkeletalMeshFromDdc(const std::string& meta_key,
                                              const std::string& data_key,
                                              const std::string& disk_path) {
    if (meta_key.empty() || data_key.empty()) return nullptr;
    std::vector<uint8_t> blob;
    if (!DerivedDataCache::Get().Get(meta_key, blob) || blob.size() < 24u) return nullptr;
    DdcBinIn r{blob.data(), blob.size(), 0u, true};
    uint32_t magic = 0;
    uint8_t flags = 0;
    if (!r.Pod(magic) || magic != kDdcMeshMetaMagic || !r.Pod(flags) || (flags & 2u) == 0u) return nullptr;

    std::string primary_name, skeleton_path, pa_pkg;
    FBox bounds;
    uint32_t raw_vcount = 0, tri_count = 0, vcount = 0, icount = 0;
    std::vector<ParsedMeshSection> sections;
    std::vector<std::string> mat_slots, mat_paths;
    r.Str(primary_name);
    r.Str(skeleton_path);
    r.Pod(bounds);
    r.Pod(raw_vcount);
    r.Pod(tri_count);
    r.Pod(vcount);
    r.Pod(icount);
    r.PodVec(sections);
    r.StrVec(mat_slots);
    r.StrVec(mat_paths);

    uint32_t nbones = 0;
    if (!r.Pod(nbones) || nbones > 4096u) return nullptr;
    std::vector<ParsedBoneInfo> bones(nbones);
    for (uint32_t i = 0; i < nbones; ++i) {
        r.Str(bones[i].name);
        r.Pod(bones[i].parent_index);
        r.Pod(bones[i].ref_pose);
    }
    uint32_t nmorph = 0;
    if (!r.Pod(nmorph) || nmorph > 4096u) return nullptr;
    std::vector<std::string> morph_names(nmorph);
    std::vector<uint32_t> morph_delta_counts(nmorph, 0u);
    for (uint32_t i = 0; i < nmorph; ++i) {
        r.Str(morph_names[i]);
        r.Pod(morph_delta_counts[i]);
    }
    r.Str(pa_pkg);
    if (!r.ok || r.pos != blob.size() || vcount == 0u || icount < 3u) return nullptr;

    auto* sk = NewObject<USkeletalMesh>(nullptr, FName(primary_name.c_str()));
    USkeleton* companion = nullptr;
    if (!skeleton_path.empty()) {
        companion = LoadObject<USkeleton>(nullptr, skeleton_path.c_str());
        sk->Skeleton = companion;
    }
    if (!bones.empty()) {
        for (const auto& b : bones) {
            sk->RefSkeleton.RefBoneInfo.Add({FName(b.name.c_str()), b.parent_index});
            sk->RefSkeleton.RefBonePose.Add(b.ref_pose);
        }
    } else if (companion) {
        sk->RefSkeleton = companion->ReferenceSkeleton;
    }
    sk->CachedVertexCount = vcount;
    sk->CachedIndexCount = icount;
    sk->RawVertexCount = raw_vcount;
    sk->Bounds = bounds;
    sk->DdcMeshKey = data_key;
    sk->SourceDiskPath = disk_path;
    for (const auto& sec : sections) {
        sk->Sections.Add({sec.material_index, sec.first_index, sec.index_count});
    }
    if (sk->Sections.IsEmpty() && icount >= 3u) {
        sk->Sections.Add({0u, 0u, icount});
    }
    for (size_t mi = 0; mi < morph_names.size(); ++mi) {
        auto* obj = NewObject<UMorphTarget>(sk, FName(morph_names[mi].c_str()));
        obj->MorphLODModels.SetNum(1);
        obj->MorphLODModels[0].NumBaseMeshVerts = static_cast<int32>(raw_vcount);
        obj->MorphLODModels[0].CachedDeltaCount = morph_delta_counts[mi];
        sk->MorphTargets.Add(obj);
    }
    for (const auto& mp : mat_paths) {
        sk->Materials.Add(LoadObject<UMaterialInterface>(nullptr, mp.c_str()));
    }
    if (!pa_pkg.empty()) {
        std::string pa_disk = (FPaths::ProjectContentDir() / FString(pa_pkg.substr(6) + ".uasset")).Std();
        auto pa = std::make_shared<FVioPhysicsAssetData>();
        if (ExtractUAssetPhysicsAsset(pa_disk, *pa)) {
            sk->PhysicsAsset = std::move(pa);
        }
    } else if (!disk_path.empty()) {
        ParsedUAsset hdr_meta;
        if (LoadUAssetFile(disk_path, hdr_meta, false, nullptr)) {
            for (const auto& imp : hdr_meta.imports) {
                if (imp.class_name == "PhysicsAsset") {
                    std::string pkg = imp.package_name;
                    if (pkg.rfind("/Game/", 0) != 0 && imp.outer_index < 0) {
                        int32_t oi = -imp.outer_index - 1;
                        if (oi >= 0 && static_cast<size_t>(oi) < hdr_meta.imports.size()) {
                            pkg = hdr_meta.imports[static_cast<size_t>(oi)].object_name;
                        }
                    }
                    if (pkg.rfind("/Game/", 0) == 0) {
                        std::string pa_disk = (FPaths::ProjectContentDir() / FString(pkg.substr(6) + ".uasset")).Std();
                        auto pa = std::make_shared<FVioPhysicsAssetData>();
                        if (ExtractUAssetPhysicsAsset(pa_disk, *pa)) {
                            sk->PhysicsAsset = std::move(pa);
                            break;
                        }
                    }
                }
            }
        }
    }
    return sk;
}

bool TryLoadParsedMeshFromDdc(const std::string& ddc_key, const std::string& disk_path, ParsedUAsset& out) {
    if (ddc_key.empty()) return false;
    std::vector<uint8_t> blob;
    if (!DerivedDataCache::Get().Get(ddc_key, blob) || blob.size() < 16u) return false;
    DdcBinIn r{blob.data(), blob.size(), 0u, true};
    uint32_t magic = 0;
    uint8_t flags = 0;
    if (!r.Pod(magic) || magic != kDdcMeshMagic || !r.Pod(flags)) return false;
    out = ParsedUAsset{};
    out.file_path = disk_path;
    out.has_static_mesh = (flags & 1u) != 0u;
    out.has_skeletal_mesh = (flags & 2u) != 0u;
    r.Str(out.primary_name);
    r.Str(out.skeleton_asset_path);
    r.Pod(out.mesh.bounds);
    r.Pod(out.mesh.raw_vertex_count);
    r.Pod(out.mesh.triangle_count);
    r.PodVec(out.mesh.positions);
    r.PodVec(out.mesh.normals);
    r.PodVec(out.mesh.uvs);
    r.PodVec(out.mesh.colors);
    r.PodVec(out.mesh.indices);
    r.PodVec(out.mesh.source_vertex_id);
    r.PodVec(out.mesh.sections);
    r.PodVec(out.mesh.skin_weights);
    r.StrVec(out.mesh.material_slots);
    r.StrVec(out.mesh_material_paths);
    uint32_t nbones = 0;
    if (!r.Pod(nbones) || nbones > 4096u) return false;
    out.bones.resize(nbones);
    for (uint32_t i = 0; i < nbones; ++i) {
        r.Str(out.bones[i].name);
        r.Pod(out.bones[i].parent_index);
        r.Pod(out.bones[i].ref_pose);
    }
    uint32_t nmorph = 0;
    if (!r.Pod(nmorph) || nmorph > 4096u) return false;
    out.morph_targets.resize(nmorph);
    for (uint32_t i = 0; i < nmorph; ++i) {
        r.Str(out.morph_targets[i].name);
        r.PodVec(out.morph_targets[i].deltas);
    }
    return r.ok && r.pos == blob.size();
}

UTexture2D* TryLoadLazyTextureFromDdc(const std::string& ddc_key, const std::string& disk_path) {
    if (ddc_key.empty()) return nullptr;
    std::vector<uint8_t> blob;
    if (!DerivedDataCache::Get().Get(ddc_key, blob) || blob.size() < 20u) return nullptr;
    uint32_t magic = 0, w = 0, h = 0, fmt = 0, nmips = 0;
    std::memcpy(&magic, blob.data() + 0, 4u);
    std::memcpy(&w, blob.data() + 4, 4u);
    std::memcpy(&h, blob.data() + 8, 4u);
    std::memcpy(&fmt, blob.data() + 12, 4u);
    std::memcpy(&nmips, blob.data() + 16, 4u);
    if (magic != kDdcTexBcMagic || w == 0u || h == 0u || nmips == 0u || nmips > 16u) return nullptr;
    std::string stem = fs::path(disk_path).stem().string();
    auto* tex = NewObject<UTexture2D>(nullptr, FName(stem.c_str()));
    tex->SizeX = static_cast<int32>(w);
    tex->SizeY = static_cast<int32>(h);
    tex->DdcTexKey = ddc_key;
    tex->DdcTexFormat = fmt;
    tex->SourceDiskPath = disk_path;
    return tex;
}

// Normalize UE object path: "/Game/Foo/Bar.Bar" -> "/Game/Foo/Bar"
std::string NormalizePackagePath(const char* raw) {
    if (!raw || !*raw) return {};
    std::string s(raw);
    auto dot = s.rfind('.');
    auto slash = s.rfind('/');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        s.resize(dot);
    }
    return s;
}

std::string LowerKey(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

std::string StripAssetObjectSuffix(const std::string& low) {
    auto dot = low.rfind('.');
    auto slash = low.rfind('/');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return low.substr(0, dot);
    }
    return low;
}

bool EndsWithStr(const std::string& s, const char* suffix) {
    size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool IsNonAlbedoTexturePath(const std::string& low) {
    std::string base = StripAssetObjectSuffix(low);
    if (base.find("basecolor") != std::string::npos ||
        base.find("albedo") != std::string::npos ||
        base.find("diffuse") != std::string::npos) {
        return false;
    }
    return base.find("finishmap") != std::string::npos ||
           base.find("guardhair") != std::string::npos ||
           base.find("normal") != std::string::npos ||
           base.find("ripple") != std::string::npos ||
           base.find("rough") != std::string::npos ||
           base.find("metal") != std::string::npos ||
           base.find("_ao") != std::string::npos ||
           base.find("mask") != std::string::npos ||
           base.find("_orm") != std::string::npos ||
           base.find("_mra") != std::string::npos ||
           base.find("_bn") != std::string::npos ||
           base.find("bump") != std::string::npos ||
           base.find("height") != std::string::npos ||
           base.find("spec") != std::string::npos ||
           EndsWithStr(base, "_n") ||
           EndsWithStr(base, "_r") ||
           EndsWithStr(base, "_rm") ||
           EndsWithStr(base, "_m") ||
           EndsWithStr(base, "_h");
}

void DownsampleRGBA8Half(const std::vector<uint8>& src, int32 sw, int32 sh,
                         std::vector<uint8>& dst, int32& dw, int32& dh) {
    dw = std::max(1, sw / 2);
    dh = std::max(1, sh / 2);
    dst.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 4u);
    for (int32 y = 0; y < dh; ++y) {
        int32 sy0 = std::min(sh - 1, y * 2);
        int32 sy1 = std::min(sh - 1, y * 2 + 1);
        for (int32 x = 0; x < dw; ++x) {
            int32 sx0 = std::min(sw - 1, x * 2);
            int32 sx1 = std::min(sw - 1, x * 2 + 1);
            const uint8* p00 = &src[(static_cast<size_t>(sy0) * sw + sx0) * 4u];
            const uint8* p10 = &src[(static_cast<size_t>(sy0) * sw + sx1) * 4u];
            const uint8* p01 = &src[(static_cast<size_t>(sy1) * sw + sx0) * 4u];
            const uint8* p11 = &src[(static_cast<size_t>(sy1) * sw + sx1) * 4u];
            uint8* outp = &dst[(static_cast<size_t>(y) * dw + x) * 4u];
            for (int c = 0; c < 4; ++c) {
                outp[c] = static_cast<uint8>((static_cast<uint32>(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2u);
            }
        }
    }
}

// Clean-room procedural UV Sphere (radius 50 cm, matching UE /Engine/BasicShapes/Sphere)
UStaticMesh* CreateBuiltinSphere() {
    auto* mesh = NewObject<UStaticMesh>(nullptr, FName(TEXT("Sphere")));
    mesh->RenderData->LODResources.SetNum(1);
    auto& lod = mesh->RenderData->LODResources[0];
    constexpr int stacks = 16;
    constexpr int slices = 24;
    constexpr float radius = 50.f;

    for (int i = 0; i <= stacks; ++i) {
        float v = static_cast<float>(i) / stacks;
        float phi = v * static_cast<float>(PI);
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int j = 0; j <= slices; ++j) {
            float u = static_cast<float>(j) / slices;
            float theta = u * 2.f * static_cast<float>(PI);
            float nx = sp * std::cos(theta);
            float ny = sp * std::sin(theta);
            float nz = cp;
            lod.Positions.Add(FVector3f(nx * radius, ny * radius, nz * radius));
            lod.Normals.Add(FVector3f(nx, ny, nz));
            lod.Tangents.Add(FVector3f(-std::sin(theta), std::cos(theta), 0.f));
            lod.UVs.Add(FVector2f(u, v));
            lod.VertexBuffers.ColorVertexBuffer.Colors.Add(FColor::White);
        }
    }
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32 a = static_cast<uint32>(i * (slices + 1) + j);
            uint32 b = a + static_cast<uint32>(slices + 1);
            lod.Indices.Add(a); lod.Indices.Add(b); lod.Indices.Add(a + 1);
            lod.Indices.Add(a + 1); lod.Indices.Add(b); lod.Indices.Add(b + 1);
        }
    }
    mesh->RenderData->Bounds = FBox(FVector(-radius, -radius, -radius), FVector(radius, radius, radius));
    return mesh;
}

UStaticMesh* CreateBuiltinCube() {
    auto* mesh = NewObject<UStaticMesh>(nullptr, FName(TEXT("Cube")));
    mesh->RenderData->LODResources.SetNum(1);
    auto& lod = mesh->RenderData->LODResources[0];
    constexpr float h = 50.f;
    struct Face { float n[3]; float p[4][3]; };
    static const Face faces[6] = {
        {{0,0,1},  {{-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h}}},
        {{0,0,-1}, {{-h,h,-h},{h,h,-h},{h,-h,-h},{-h,-h,-h}}},
        {{1,0,0},  {{h,-h,-h},{h,h,-h},{h,h,h},{h,-h,h}}},
        {{-1,0,0}, {{-h,h,-h},{-h,-h,-h},{-h,-h,h},{-h,h,h}}},
        {{0,1,0},  {{h,h,-h},{-h,h,-h},{-h,h,h},{h,h,h}}},
        {{0,-1,0}, {{-h,-h,-h},{h,-h,-h},{h,-h,h},{-h,-h,h}}}
    };
    for (int f = 0; f < 6; ++f) {
        uint32 base = static_cast<uint32>(lod.Positions.Num());
        for (int k = 0; k < 4; ++k) {
            lod.Positions.Add(FVector3f(faces[f].p[k][0], faces[f].p[k][1], faces[f].p[k][2]));
            lod.Normals.Add(FVector3f(faces[f].n[0], faces[f].n[1], faces[f].n[2]));
            lod.Tangents.Add(FVector3f(1, 0, 0));
            lod.UVs.Add(FVector2f((k == 1 || k == 2) ? 1.f : 0.f, (k >= 2) ? 1.f : 0.f));
            lod.VertexBuffers.ColorVertexBuffer.Colors.Add(FColor::White);
        }
        lod.Indices.Add(base); lod.Indices.Add(base + 1); lod.Indices.Add(base + 2);
        lod.Indices.Add(base); lod.Indices.Add(base + 2); lod.Indices.Add(base + 3);
    }
    mesh->RenderData->Bounds = FBox(FVector(-h, -h, -h), FVector(h, h, h));
    return mesh;
}

UStaticMesh* CreateBuiltinPlane() {
    auto* mesh = NewObject<UStaticMesh>(nullptr, FName(TEXT("Plane")));
    mesh->RenderData->LODResources.SetNum(1);
    auto& lod = mesh->RenderData->LODResources[0];
    constexpr float h = 50.f;
    lod.Positions = {FVector3f(-h,-h,0), FVector3f(h,-h,0), FVector3f(h,h,0), FVector3f(-h,h,0)};
    lod.Normals = {FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1)};
    lod.Tangents = {FVector3f(1,0,0), FVector3f(1,0,0), FVector3f(1,0,0), FVector3f(1,0,0)};
    lod.UVs = {FVector2f(0,0), FVector2f(1,0), FVector2f(1,1), FVector2f(0,1)};
    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
    lod.Indices = {0, 1, 2, 0, 2, 3};
    mesh->RenderData->Bounds = FBox(FVector(-h, -h, 0), FVector(h, h, 0));
    return mesh;
}

UMaterial* CreateBuiltinVertexColorMaterial() {
    auto* mat = NewObject<UMaterial>(nullptr, FName(TEXT("VertexColorMaterial")));
    mat->BlendMode = BLEND_Opaque;
    mat->UseVertexColorOverride = 1;
    mat->DetailModulatorOverride = 0;
    return mat;
}

EBlendMode ParseBlendMode(const std::string& s) {
    if (s.find("Translucent") != std::string::npos) return BLEND_Translucent;
    if (s.find("Masked") != std::string::npos) return BLEND_Masked;
    if (s.find("Additive") != std::string::npos) return BLEND_Additive;
    return BLEND_Opaque;
}

UObject* MaterializeParsedAsset(const ParsedUAsset& parsed, UClass* expected_class) {
    if (parsed.has_static_mesh) {
        auto* mesh = NewObject<UStaticMesh>(nullptr, FName(parsed.primary_name.c_str()));
        mesh->RenderData->LODResources.SetNum(1);
        auto& lod = mesh->RenderData->LODResources[0];
        const size_t nv = parsed.mesh.positions.size();
        lod.Positions.Reserve(static_cast<int32>(nv));
        lod.Normals.Reserve(static_cast<int32>(nv));
        lod.UVs.Reserve(static_cast<int32>(nv));
        lod.VertexBuffers.ColorVertexBuffer.Colors.Reserve(static_cast<int32>(nv));
        for (size_t i = 0; i < nv; ++i) {
            lod.Positions.Add(parsed.mesh.positions[i]);
            lod.Normals.Add(i < parsed.mesh.normals.size() ? parsed.mesh.normals[i] : FVector3f(0, 0, 1));
            lod.UVs.Add(i < parsed.mesh.uvs.size() ? parsed.mesh.uvs[i] : FVector2f(0, 0));
            lod.VertexBuffers.ColorVertexBuffer.Colors.Add(i < parsed.mesh.colors.size() ? parsed.mesh.colors[i] : FColor::White);
        }
        lod.Indices.Reserve(static_cast<int32>(parsed.mesh.indices.size()));
        for (uint32_t idx : parsed.mesh.indices) lod.Indices.Add(idx);
        lod.CachedVertexCount = static_cast<uint32>(nv);
        lod.CachedIndexCount = static_cast<uint32>(parsed.mesh.indices.size());
        for (const auto& sec : parsed.mesh.sections) {
            lod.Sections.Add({sec.material_index, sec.first_index, sec.index_count});
        }
        if (lod.Sections.IsEmpty() && lod.CachedIndexCount >= 3) {
            lod.Sections.Add({0u, 0u, lod.CachedIndexCount});
        }
        mesh->RenderData->Bounds = parsed.mesh.bounds;
        for (const auto& sn : parsed.mesh.material_slots) mesh->MaterialSlotNames.Add(FName(sn.c_str()));
        const size_t nslots = std::max(parsed.mesh.material_slots.size(), parsed.mesh_material_paths.size());
        for (size_t i = 0; i < nslots; ++i) {
            UMaterialInterface* m = nullptr;
            if (i < parsed.mesh_material_paths.size() && !parsed.mesh_material_paths[i].empty()) {
                m = LoadObject<UMaterialInterface>(nullptr, parsed.mesh_material_paths[i].c_str());
            }
            FName slot_name = (i < parsed.mesh.material_slots.size())
                ? FName(parsed.mesh.material_slots[i].c_str())
                : NAME_None;
            mesh->StaticMaterials.Add(FStaticMaterial(m, slot_name));
        }
        if (!parsed.file_path.empty()) {
            auto bs = std::make_shared<FVioBodySetupData>();
            if (ExtractUAssetBodySetup(parsed.file_path, *bs)) {
                mesh->BodySetup = std::move(bs);
            }
        }
        return mesh;
    }

    if (parsed.has_skeletal_mesh) {
        auto* sk = NewObject<USkeletalMesh>(nullptr, FName(parsed.primary_name.c_str()));
        const auto* bone_src = &parsed.bones;
        USkeleton* companion = nullptr;
        if (!parsed.skeleton_asset_path.empty()) {
            companion = LoadObject<USkeleton>(nullptr, parsed.skeleton_asset_path.c_str());
            sk->Skeleton = companion;
        }
        if (!bone_src->empty()) {
            for (const auto& b : *bone_src) {
                sk->RefSkeleton.RefBoneInfo.Add({FName(b.name.c_str()), b.parent_index});
                sk->RefSkeleton.RefBonePose.Add(b.ref_pose);
            }
        } else if (companion) {
            sk->RefSkeleton = companion->ReferenceSkeleton;
        }

        const size_t nv = parsed.mesh.positions.size();
        sk->BasePositions.Reserve(static_cast<int32>(nv));
        sk->BaseNormals.Reserve(static_cast<int32>(nv));
        sk->BaseUVs.Reserve(static_cast<int32>(nv));
        sk->BaseColors.Reserve(static_cast<int32>(nv));
        sk->SourceVertexIds.Reserve(static_cast<int32>(nv));
        sk->SkinInfluences.Reserve(static_cast<int32>(nv));
        for (size_t i = 0; i < nv; ++i) {
            sk->BasePositions.Add(parsed.mesh.positions[i]);
            sk->BaseNormals.Add(i < parsed.mesh.normals.size() ? parsed.mesh.normals[i] : FVector3f(0, 0, 1));
            sk->BaseUVs.Add(i < parsed.mesh.uvs.size() ? parsed.mesh.uvs[i] : FVector2f(0, 0));
            sk->BaseColors.Add(i < parsed.mesh.colors.size() ? parsed.mesh.colors[i] : FColor::White);
            sk->SourceVertexIds.Add(i < parsed.mesh.source_vertex_id.size() ? parsed.mesh.source_vertex_id[i] : 0u);
            FSkinVertexInfluence inf{};
            if (i < parsed.mesh.skin_weights.size()) {
                for (int k = 0; k < 8; ++k) {
                    inf.BoneIndices[k] = parsed.mesh.skin_weights[i].bone_indices[k];
                    float w = std::clamp(parsed.mesh.skin_weights[i].bone_weights[k], 0.f, 1.f);
                    inf.BoneWeights[k] = static_cast<uint8>(std::lrint(w * 255.f));
                }
            } else {
                inf.BoneIndices[0] = 0;
                inf.BoneWeights[0] = 255u;
            }
            sk->SkinInfluences.Add(inf);
        }
        sk->Indices.Reserve(static_cast<int32>(parsed.mesh.indices.size()));
        for (uint32_t idx : parsed.mesh.indices) sk->Indices.Add(idx);
        sk->CachedVertexCount = static_cast<uint32>(nv);
        sk->CachedIndexCount = static_cast<uint32>(parsed.mesh.indices.size());
        for (const auto& sec : parsed.mesh.sections) {
            sk->Sections.Add({sec.material_index, sec.first_index, sec.index_count});
        }
        if (sk->Sections.IsEmpty() && sk->CachedIndexCount >= 3) {
            sk->Sections.Add({0u, 0u, sk->CachedIndexCount});
        }
        sk->Bounds = parsed.mesh.bounds;
        sk->RawVertexCount = parsed.mesh.raw_vertex_count;

        for (const auto& mt : parsed.morph_targets) {
            auto* obj = NewObject<UMorphTarget>(sk, FName(mt.name.c_str()));
            obj->MorphLODModels.SetNum(1);
            auto& lod = obj->MorphLODModels[0];
            lod.NumBaseMeshVerts = static_cast<int32>(parsed.mesh.raw_vertex_count);
            lod.CachedDeltaCount = static_cast<uint32>(mt.deltas.size());
            lod.Vertices.Reserve(static_cast<int32>(mt.deltas.size()));
            for (const auto& d : mt.deltas) {
                lod.Vertices.Add({d.position_delta, d.tangent_z_delta, d.source_idx});
            }
            sk->MorphTargets.Add(obj);
        }
        for (const auto& mp : parsed.mesh_material_paths) {
            sk->Materials.Add(LoadObject<UMaterialInterface>(nullptr, mp.c_str()));
        }
        auto tryResolvePhysicsAsset = [&](const std::vector<UAssetImport>& imps) {
            for (const auto& imp : imps) {
                if (imp.class_name == "PhysicsAsset") {
                    std::string pkg = imp.package_name;
                    if (pkg.rfind("/Game/", 0) != 0 && imp.outer_index < 0) {
                        int32_t oi = -imp.outer_index - 1;
                        if (oi >= 0 && static_cast<size_t>(oi) < imps.size()) {
                            pkg = imps[static_cast<size_t>(oi)].object_name;
                        }
                    }
                    if (pkg.rfind("/Game/", 0) == 0) {
                        std::string pa_disk = (FPaths::ProjectContentDir() / FString(pkg.substr(6) + ".uasset")).Std();
                        auto pa = std::make_shared<FVioPhysicsAssetData>();
                        if (ExtractUAssetPhysicsAsset(pa_disk, *pa)) {
                            sk->PhysicsAsset = std::move(pa);
                            return;
                        }
                    }
                }
            }
        };
        tryResolvePhysicsAsset(parsed.imports);
        if (!sk->PhysicsAsset && parsed.imports.empty() && !parsed.file_path.empty()) {
            ParsedUAsset meta;
            if (LoadUAssetFile(parsed.file_path, meta, false, nullptr)) {
                tryResolvePhysicsAsset(meta.imports);
            }
        }
        return sk;
    }

    if (parsed.has_skeleton) {
        auto* skel = NewObject<USkeleton>(nullptr, FName(parsed.primary_name.c_str()));
        for (const auto& b : parsed.bones) {
            skel->ReferenceSkeleton.RefBoneInfo.Add({FName(b.name.c_str()), b.parent_index});
            skel->ReferenceSkeleton.RefBonePose.Add(b.ref_pose);
        }
        return skel;
    }

    if (parsed.has_texture &&
        parsed.primary_class != "NiagaraSystem" &&
        parsed.primary_class != "ParticleSystem" &&
        parsed.primary_class != "DataTable" &&
        parsed.primary_class != "WidgetBlueprint") {
        auto* tex = NewObject<UTexture2D>(nullptr, FName(parsed.primary_name.c_str()));
        int32 w = parsed.texture.width;
        int32 h = parsed.texture.height;
        std::vector<uint8> pixels = parsed.texture.rgba8_pixels;
        std::string lname = LowerKey(parsed.primary_name);
        bool is_aux_map = lname.find("normal") != std::string::npos ||
                          lname.find("rough") != std::string::npos ||
                          lname.find("bump") != std::string::npos ||
                          lname.find("height") != std::string::npos ||
                          EndsWithStr(lname, "_n") || EndsWithStr(lname, "_r") ||
                          EndsWithStr(lname, "_rm");
        int32 max_dim = is_aux_map ? 1024 : 2048;
        while ((w > max_dim || h > max_dim) && pixels.size() >= static_cast<size_t>(w) * static_cast<size_t>(h) * 4u) {
            std::vector<uint8> next_pix;
            int32 nw = 0, nh = 0;
            DownsampleRGBA8Half(pixels, w, h, next_pix, nw, nh);
            pixels.swap(next_pix);
            w = nw;
            h = nh;
        }
        tex->SizeX = w;
        tex->SizeY = h;
        tex->SourceDiskPath = parsed.file_path;
        // Pre-compress textures into BLAKE3 DDC at load time and release 16MB/tex raw RGBA8 CPU staging immediately
        if (DerivedDataCache::Get().IsEnabled() && !parsed.file_path.empty() &&
            w >= 64 && h >= 64 && (w % 4) == 0 && (h % 4) == 0 &&
            pixels.size() >= static_cast<size_t>(w) * static_cast<size_t>(h) * 4u) {
            std::string ddc_key = ComputeFileMetaKey("tex_file_bc_v1", parsed.file_path);
            if (!ddc_key.empty()) {
                bool has_alpha = false;
                const size_t px_count = static_cast<size_t>(w) * static_cast<size_t>(h);
                for (size_t i = 0; i < px_count; i += 4) {
                    if (pixels[i * 4 + 3] < 252u) { has_alpha = true; break; }
                }
                const ECompressedTexFormat fmt = has_alpha ? ECompressedTexFormat::BC3_DXT5 : ECompressedTexFormat::BC1_DXT1;
                std::vector<CompressedMipLevel> mips;
                if (BuildCompressedMipChain(fmt, w, h, pixels.data(), mips) && !mips.empty()) {
                    size_t total_sz = 20u;
                    for (const auto& ml : mips) total_sz += 12u + ml.data.size();
                    std::vector<uint8_t> blob(total_sz);
                    uint32_t hdr[5] = {
                        kDdcTexBcMagic,
                        static_cast<uint32_t>(w),
                        static_cast<uint32_t>(h),
                        static_cast<uint32_t>(fmt),
                        static_cast<uint32_t>(mips.size())
                    };
                    std::memcpy(blob.data(), hdr, sizeof(hdr));
                    size_t off = 20u;
                    for (const auto& ml : mips) {
                        uint32_t mhdr[3] = {
                            static_cast<uint32_t>(ml.width),
                            static_cast<uint32_t>(ml.height),
                            static_cast<uint32_t>(ml.data.size())
                        };
                        std::memcpy(blob.data() + off, mhdr, sizeof(mhdr));
                        off += 12u;
                        if (!ml.data.empty()) {
                            std::memcpy(blob.data() + off, ml.data.data(), ml.data.size());
                            off += ml.data.size();
                        }
                    }
                    if (DerivedDataCache::Get().Put(ddc_key, blob.data(), blob.size())) {
                        tex->DdcTexKey = std::move(ddc_key);
                        tex->DdcTexFormat = static_cast<uint32_t>(fmt);
                        // Do NOT retain raw RGBA8 pixels in CPU RAM â€” uploadTexIfNeeded streams directly from DDC!
                        return tex;
                    }
                }
            }
        }
        tex->RGBA8Pixels = std::move(pixels);
        return tex;
    }

    if (parsed.has_material) {
        UMaterialInterface* mat = parsed.material.is_instance
            ? static_cast<UMaterialInterface*>(NewObject<UMaterialInstanceConstant>(nullptr, FName(parsed.primary_name.c_str())))
            : static_cast<UMaterialInterface*>(NewObject<UMaterial>(nullptr, FName(parsed.primary_name.c_str())));
        mat->BlendMode = ParseBlendMode(parsed.material.blend_mode);
        if (parsed.material.has_opacity_mask_clip) {
            mat->OpacityMaskClipValue = parsed.material.opacity_mask_clip;
            mat->bHasOpacityMaskClipOverride = true;
        }
        if (!parsed.material.is_instance) {
            mat->UseVertexColorOverride = parsed.material.uses_vertex_color ? 1 : 0;
            mat->DetailModulatorOverride = parsed.material.is_detail_modulator ? 1 : 0;
        }
        if (!parsed.material.parent_asset_path.empty()) {
            mat->ParentMaterial = LoadObject<UMaterialInterface>(nullptr, parsed.material.parent_asset_path.c_str());
        }
        if (parsed.material.is_instance && !mat->ParentMaterial &&
            parsed.material.parent_asset_path.rfind("/Interchange", 0) == 0) {
            mat->UseVertexColorOverride = 0;
        }
        for (const auto& [k, v] : parsed.material.scalar_params) mat->ScalarParameters.Add(FName(k.c_str()), v);
        if (parsed.material.is_instance && !mat->ParentMaterial &&
            parsed.material.parent_asset_path.rfind("/Interchange", 0) == 0 &&
            LowerKey(parsed.material.parent_asset_path).find("gltf") != std::string::npos) {
            if (!mat->ScalarParameters.Find(FName(TEXT("MetallicFactor")))) {
                mat->ScalarParameters.Add(FName(TEXT("MetallicFactor")), 1.0f);
            }
            if (!mat->ScalarParameters.Find(FName(TEXT("RoughnessFactor")))) {
                mat->ScalarParameters.Add(FName(TEXT("RoughnessFactor")), 1.0f);
            }
        }
        for (const auto& [k, v] : parsed.material.vector_params) mat->VectorParameters.Add(FName(k.c_str()), v);
        for (const auto& [k, v] : parsed.material.static_switch_params) mat->StaticSwitchParameters.Add(FName(k.c_str()), v);
        for (const auto& [k, tp] : parsed.material.texture_params) {
            std::string lk = LowerKey(k);
            std::string ltp = LowerKey(tp);
            std::string base_ltp = StripAssetObjectSuffix(ltp);
            if (auto* t = LoadObject<UTexture2D>(nullptr, tp.c_str())) {
                mat->TextureParameters.Add(FName(k.c_str()), t);
                if (k == "__GraphBaseTexture") {
                    mat->BaseColorTexture = t;
                } else if (k == "__GraphNormalTexture") {
                    mat->NormalTexture = t;
                } else if (!mat->BaseColorTexture && !IsNonAlbedoTexturePath(ltp) &&
                    lk != "surfacemap" && lk != "finedetail" &&
                    (lk.find("albedo") != std::string::npos || lk.find("base") != std::string::npos ||
                     lk.find("color") != std::string::npos || lk.find("diffuse") != std::string::npos ||
                     lk.find("rgb") != std::string::npos || EndsWithStr(base_ltp, "_a") ||
                     EndsWithStr(base_ltp, "_d"))) {
                    mat->BaseColorTexture = t;
                } else if (!mat->NormalTexture &&
                           (lk.find("normal") != std::string::npos || ltp.find("normal") != std::string::npos ||
                            lk.find("ripple") != std::string::npos || ltp.find("ripple") != std::string::npos ||
                            EndsWithStr(base_ltp, "_n") || EndsWithStr(base_ltp, "_bn"))) {
                    mat->NormalTexture = t;
                } else if (!mat->RoughnessTexture &&
                           (lk.find("rough") != std::string::npos || ltp.find("rough") != std::string::npos ||
                            lk.find("metallicroughness") != std::string::npos ||
                            ltp.find("roughnessmetallic") != std::string::npos ||
                            ltp.find("metallicroughness") != std::string::npos ||
                            lk == "mra" || ltp.find("_mra") != std::string::npos ||
                            ltp.find("_orm") != std::string::npos || EndsWithStr(base_ltp, "_r") ||
                            EndsWithStr(base_ltp, "_rm"))) {
                    mat->RoughnessTexture = t;
                    if (lk.find("metallicroughness") != std::string::npos ||
                        ltp.find("roughnessmetallic") != std::string::npos ||
                        ltp.find("metallicroughness") != std::string::npos) {
                        mat->PackedMRAOverride = 4; // glTF 2.0: G=Roughness, B=Metallic, R=unused (AO=1.0)
                    } else if (ltp.find("_orm") != std::string::npos) {
                        mat->PackedMRAOverride = 2; // R=AO, G=Roughness, B=Metallic
                    } else if (lk == "mra" || ltp.find("_mra") != std::string::npos) {
                        mat->PackedMRAOverride = 1; // R=Metallic, G=Roughness, B=AO
                    } else if (EndsWithStr(base_ltp, "_rm")) {
                        mat->PackedMRAOverride = 3; // R=Roughness, G=Metallic
                    }
                }
            }
        }
        if (!parsed.material.referenced_textures.empty()) {
            for (const auto& tp : parsed.material.referenced_textures) {
                std::string ltp = LowerKey(tp);
                std::string base_ltp = StripAssetObjectSuffix(ltp);
                if (!mat->NormalTexture && (ltp.find("normal") != std::string::npos || ltp.find("ripple") != std::string::npos ||
                    EndsWithStr(base_ltp, "_n") || EndsWithStr(base_ltp, "_bn"))) {
                    mat->NormalTexture = LoadObject<UTexture2D>(nullptr, tp.c_str());
                    continue;
                }
                if (!mat->RoughnessTexture && (ltp.find("rough") != std::string::npos ||
                    ltp.find("roughnessmetallic") != std::string::npos ||
                    ltp.find("metallicroughness") != std::string::npos ||
                    ltp.find("_mra") != std::string::npos || ltp.find("_orm") != std::string::npos ||
                    EndsWithStr(base_ltp, "_r") || EndsWithStr(base_ltp, "_rm"))) {
                    mat->RoughnessTexture = LoadObject<UTexture2D>(nullptr, tp.c_str());
                    if (ltp.find("roughnessmetallic") != std::string::npos ||
                        ltp.find("metallicroughness") != std::string::npos) {
                        mat->PackedMRAOverride = 4; // glTF 2.0: G=Roughness, B=Metallic, R=unused (AO=1.0)
                    } else if (ltp.find("_orm") != std::string::npos) {
                        mat->PackedMRAOverride = 2;
                    } else if (ltp.find("_mra") != std::string::npos) {
                        mat->PackedMRAOverride = 1;
                    } else if (EndsWithStr(base_ltp, "_rm")) {
                        mat->PackedMRAOverride = 3;
                    }
                    continue;
                }
                if (!mat->BaseColorTexture && !IsNonAlbedoTexturePath(ltp) &&
                    (ltp.find("albedo") != std::string::npos ||
                     ltp.find("basecolor") != std::string::npos ||
                     ltp.find("diffuse") != std::string::npos ||
                     EndsWithStr(base_ltp, "_a") ||
                     EndsWithStr(base_ltp, "_d"))) {
                    mat->BaseColorTexture = LoadObject<UTexture2D>(nullptr, tp.c_str());
                }
            }
        }
        if (parsed.material.has_expression_graph) {
            mat->ExpressionGraph = std::make_shared<UMaterialGraph>(parsed.material.graph);
            for (auto& node : mat->ExpressionGraph->nodes) {
                if (node.kind == EMaterialExprKind::CollectionParameter &&
                    node.collection_id.IsNil() && !node.collection_path.empty()) {
                    Uuid7 cid = MaterialParameterCollectionRegistry::Get().FindByPath(node.collection_path);
                    if (cid.IsNil()) {
                        (void)LoadAssetObject(nullptr, nullptr, node.collection_path.c_str());
                        cid = MaterialParameterCollectionRegistry::Get().FindByPath(node.collection_path);
                    }
                    if (cid.IsValid()) node.collection_id = cid;
                }
            }
        }
        return mat;
    }

    if (parsed.has_mpc) {
        UMaterialParameterCollection mpc_obj;
        mpc_obj.name = parsed.mpc.name.empty() ? parsed.primary_name : parsed.mpc.name;
        for (const auto& [k, v] : parsed.mpc.scalar_params) mpc_obj.SetScalarParameter(k, v);
        for (const auto& [k, v] : parsed.mpc.vector_params) mpc_obj.SetVectorParameter(k, {v.R, v.G, v.B, v.A});
        std::string norm_pkg = NormalizePackagePath(parsed.package_name.c_str());
        Uuid7 cid = MaterialParameterCollectionRegistry::Get().RegisterOrUpdateByPath(norm_pkg, mpc_obj);
        auto* holder = NewObject<UObject>(nullptr, FName(mpc_obj.name.c_str()));
        holder->ObjectId = cid;
        return holder;
    }

    if (parsed.primary_class == "AnimSequence" && !parsed.file_path.empty()) {
        UAnimSequence* anim = nullptr;
        if (ExtractUAssetAnimSequence(parsed.file_path, anim) && anim) {
            return anim;
        }
    }

    if ((parsed.primary_class == "BlendSpace" || parsed.primary_class == "BlendSpace1D") && !parsed.file_path.empty()) {
        UBlendSpace* bs = nullptr;
        if (ExtractUAssetBlendSpace(parsed.file_path, bs) && bs) {
            return bs;
        }
    }

    if (parsed.primary_class == "SoundWave" && !parsed.file_path.empty()) {
        std::vector<float> pcm;
        int sr = 48000, ch = 1;
        if (ExtractUAssetSoundWave(parsed.file_path, pcm, sr, ch) && !pcm.empty()) {
            auto* sw = NewObject<USoundWave>(nullptr, FName(parsed.primary_name.c_str()));
            sw->SampleRate = sr;
            sw->NumChannels = ch;
            *sw->PcmData = std::move(pcm);
            sw->Duration = (sr > 0 && ch > 0)
                ? static_cast<float>(sw->PcmData->size()) / static_cast<float>(sr * ch)
                : 0.0f;
            return sw;
        }
    }

    if ((parsed.primary_class == "NiagaraSystem" || parsed.primary_class == "ParticleSystem") &&
        !parsed.file_path.empty()) {
        UVioParticleSystem* vfx = nullptr;
        if (ExtractUAssetVfxSystem(parsed.file_path, vfx) && vfx) {
            if (parsed.primary_class == "NiagaraSystem") {
                auto* ns = NewObject<UNiagaraSystem>(nullptr, FName(parsed.primary_name.c_str()));
                ns->Emitters = vfx->Emitters;
                if (ns->Emitters.IsEmpty()) {
                    auto* em = NewObject<UVioParticleEmitter>(ns, TEXT("DefaultNiagaraEmitter"));
                    em->SpawnRate = 60.0f;
                    em->MinLifetime = 0.35f;
                    em->MaxLifetime = 0.55f;
                    em->StartSize = 18.0f;
                    em->EndSize = 4.0f;
                    em->StartColor = FLinearColor(0.35f, 0.78f, 1.0f, 0.95f);
                    em->EndColor = FLinearColor(0.75f, 0.25f, 1.0f, 0.0f);
                    em->Gravity = FVector::ZeroVector;
                    ns->AddEmitter(em);
                }
                return ns;
            }
            return vfx;
        }
    }

    if (parsed.primary_class == "DataTable" && !parsed.file_path.empty()) {
        auto* dt = NewObject<UDataTable>(nullptr, FName(parsed.primary_name.c_str()));
        if (ExtractUAssetDataTableReflectedRows(parsed.file_path, dt->RowPropMap) && !dt->RowPropMap.empty()) {
            for (const auto& [rname, pm] : dt->RowPropMap) {
                auto obj = MakeShared<FJsonObject>();
                obj->Values.Add(FString(TEXT("Name")), FJsonValue::MakeString(FString(rname.c_str())));
                for (const auto& [k, v] : pm) {
                    if (v.kind == EReflectedValueKind::Float || v.kind == EReflectedValueKind::Double) {
                        obj->Values.Add(FString(k.c_str()), FJsonValue::MakeNumber(v.double_val));
                    } else if (v.kind == EReflectedValueKind::Int) {
                        obj->Values.Add(FString(k.c_str()), FJsonValue::MakeNumber(static_cast<double>(v.int_val)));
                    } else if (v.kind == EReflectedValueKind::Bool) {
                        obj->Values.Add(FString(k.c_str()), FJsonValue::MakeBool(v.bool_val));
                    } else if (!v.str_val.empty()) {
                        obj->Values.Add(FString(k.c_str()), FJsonValue::MakeString(FString(v.str_val.c_str())));
                    }
                }
                dt->RowJsonMap.Add(FName(rname.c_str()), obj);
            }
            return dt;
        }
        FVioDecodedDataTable decoded;
        if (ExtractUAssetDataTable(parsed.file_path, decoded)) {
            for (const auto& row : decoded.rows) {
                auto obj = MakeShared<FJsonObject>();
                obj->Values.Add(FString(TEXT("Name")), FJsonValue::MakeString(FString(row.row_name.c_str())));
                auto& pm = dt->RowPropMap[row.row_name];
                pm["Name"] = FReflectedPropValue::MakeString(row.row_name);
                for (const auto& [k, v] : row.numbers) {
                    obj->Values.Add(FString(k.c_str()), FJsonValue::MakeNumber(v));
                    pm[k] = FReflectedPropValue::MakeDouble(v);
                }
                for (const auto& [k, v] : row.strings) {
                    obj->Values.Add(FString(k.c_str()), FJsonValue::MakeString(FString(v.c_str())));
                    pm[k] = FReflectedPropValue::MakeString(v);
                }
                for (const auto& [k, v] : row.bools) {
                    obj->Values.Add(FString(k.c_str()), FJsonValue::MakeBool(v));
                    pm[k] = FReflectedPropValue::MakeBool(v);
                }
                if (!row.object_refs.empty()) {
                    pm["MonsterId"] = FReflectedPropValue::MakeString(row.object_refs[0]);
                }
                dt->RowJsonMap.Add(FName(row.row_name.c_str()), obj);
            }
            return dt;
        }
    }

    if (parsed.primary_class == "EnvQuery" && !parsed.file_path.empty()) {
        auto* eq = NewObject<UEnvQuery>(nullptr, FName(parsed.primary_name.c_str()));
        eq->QuerySpec.generator = EEQSGeneratorType::Donut;
        eq->QuerySpec.inner_radius_cm = 500.0;
        eq->QuerySpec.radius_cm = 1400.0;
        eq->QuerySpec.ring_count = 3;
        eq->QuerySpec.points_per_ring = 12;
        return eq;
    }

    if (parsed.primary_class == "BehaviorTree" && !parsed.file_path.empty()) {
        FVioDecodedBehaviorTree decoded;
        if (ExtractUAssetBehaviorTree(parsed.file_path, decoded)) {
            auto* bt = NewObject<UBehaviorTree>(nullptr, FName(parsed.primary_name.c_str()));
            std::unordered_map<std::string, FReflectedPropValue> cdo_props;
            std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> sub_props;
            ExtractUAssetObjectProperties(parsed.file_path, cdo_props, &sub_props);

            struct BtRuntimeBundle {
                std::vector<UBTService*> services;
                std::vector<UBTTaskNode*> action_tasks;
                float attack_range_cm = 1800.0f;
                std::unordered_map<Uuid7, float> last_attack_time_by_ai;
                std::unordered_map<Uuid7, std::vector<float>> last_service_times_by_ai;
            };
            auto bundle = std::make_shared<BtRuntimeBundle>();

            for (const auto& nd : decoded.nodes) {
                UClass* ncls = ClassRegistry::Get().FindClassByName(nd.node_class);
                if (!ncls) ncls = ClassRegistry::Get().FindClassByName("U" + nd.node_class);
                if (!ncls) continue;
                UObject* ninst = ncls->CreateInstance();
                if (!ninst) continue;
                ninst->ObjectClass = ncls;
                ninst->OuterPrivate = bt;
                ninst->NamePrivate = FName(nd.node_name.c_str());
                ninst->AddToRoot();
                auto pit = sub_props.find(nd.node_name);
                if (pit != sub_props.end()) {
                    ApplyReflectedProperties(ninst, pit->second);
                    if (auto mit = pit->second.find("MaxAttackRange"); mit != pit->second.end() && mit->second.double_val > 100.0) {
                        bundle->attack_range_cm = static_cast<float>(mit->second.double_val);
                    }
                }
                if (auto* svc = Cast<UBTService>(ninst)) {
                    bundle->services.push_back(svc);
                } else if (auto* task = Cast<UBTTaskNode>(ninst)) {
                    // Prioritize attack/action tasks over heal tasks
                    if (nd.node_class.find("StartAction") != std::string::npos ||
                        nd.node_class.find("RangedAttack") != std::string::npos) {
                        bundle->action_tasks.push_back(task);
                    }
                }
            }

            auto root_task = std::make_shared<BTTask>(
                FString(parsed.primary_name.c_str()),
                [bundle](FBTExecutionContext& ctx) -> EBTNodeResult {
                    AAIController* aic = ctx.OwnerController;
                    UBlackboardComponent* bb = ctx.Blackboard;
                    if (!aic || !bb) return EBTNodeResult::Failed;
                    APawn* pawn = aic->GetPawn();
                    UWorld* w = aic->GetWorld();
                    if (!IsValid(pawn) || !w) return EBTNodeResult::Failed;
                    auto* bt_comp = Cast<UBehaviorTreeComponent>(aic->GetBrainComponent());

                    // 1. Perception / target acquisition: spot alive player pawn within sight range
                    AActor* target = Cast<AActor>(bb->GetValueAsObject(FName(TEXT("TargetActor"))));
                    if (!IsValid(target) && w->FirstPlayerController && IsValid(w->FirstPlayerController->GetPawn())) {
                        APawn* player = w->FirstPlayerController->GetPawn();
                        if (FVector::Distance(pawn->GetActorLocation(), player->GetActorLocation()) <= 3500.0) {
                            bb->SetValueAsObject(FName(TEXT("TargetActor")), player);
                            target = player;
                        }
                    }
                    if (!IsValid(target)) return EBTNodeResult::Succeeded;

                    // 2. Tick all native C++ UBTService nodes respecting their interval
                    const float now_s = static_cast<float>(w->TimeSeconds);
                    if (bt_comp && !bundle->services.empty()) {
                        auto& svc_times = bundle->last_service_times_by_ai[aic->ObjectId];
                        if (svc_times.size() != bundle->services.size()) {
                            svc_times.assign(bundle->services.size(), -1.0f);
                        }
                        for (size_t si = 0; si < bundle->services.size(); ++si) {
                            UBTService* svc = bundle->services[si];
                            if (!svc) continue;
                            const std::string sname = svc->GetName().Std();
                            const bool is_action_svc = (sname.find("StartAction") != std::string::npos);
                            float interval = std::max(0.25f, svc->Interval);
                            if (is_action_svc) interval = std::max(interval, 1.25f);
                            float& last_st = svc_times[si];
                            if (last_st < 0.0f) {
                                if (!is_action_svc) {
                                    last_st = now_s;
                                    svc->TickNode(*bt_comp, nullptr, ctx.DeltaSeconds);
                                } else {
                                    last_st = now_s - (interval * 0.6f);
                                }
                            } else if ((now_s - last_st) >= interval) {
                                const float elapsed = now_s - last_st;
                                last_st = now_s;
                                svc->TickNode(*bt_comp, nullptr, elapsed);
                            }
                        }
                    }

                    // 3. Orient AI pawn toward target actor
                    FVector to_target = target->GetActorLocation() - pawn->GetActorLocation();
                    const double dist = to_target.Size();
                    if (dist > 10.0) {
                        FRotator look_rot = to_target.Rotation();
                        pawn->SetActorRotation(FRotator(0.0, look_rot.Yaw, 0.0));
                        aic->SetControlRotation(look_rot);
                    }

                    // 4. Attack when within range (respecting realistic cadence), otherwise advance toward target
                    const bool bb_in_range = bb->HasKey(FName(TEXT("WithinAttackRange")))
                        ? bb->GetValueAsBool(FName(TEXT("WithinAttackRange")))
                        : (dist <= static_cast<double>(bundle->attack_range_cm));

                    if (bb_in_range && bt_comp && !bundle->action_tasks.empty()) {
                        float& last_t = bundle->last_attack_time_by_ai[aic->ObjectId];
                        if (last_t <= 0.0f || (now_s - last_t) >= 1.25f) {
                            last_t = now_s;
                            for (UBTTaskNode* task : bundle->action_tasks) {
                                if (task && task->ExecuteTask(*bt_comp, nullptr) == EBTNodeResult::Succeeded) {
                                    break;
                                }
                            }
                        }
                    } else if (dist > static_cast<double>(bundle->attack_range_cm) * 0.75) {
                        FVector move_dir = FVector(to_target.X, to_target.Y, 0.0).GetSafeNormal();
                        pawn->AddMovementInput(move_dir, 1.0f);
                    }
                    return EBTNodeResult::Succeeded;
                });
            bt->SetRootNode(std::move(root_task));
            return bt;
        }
    }

    if (parsed.primary_class == "WidgetBlueprint" && !parsed.file_path.empty()) {
        UUserWidget* uiw = nullptr;
        if (ExtractUAssetWidgetBlueprint(parsed.file_path, uiw) && uiw) {
            return uiw;
        }
    }

    if ((parsed.primary_class == "MetaSoundSource" || parsed.primary_class == "SoundCue") &&
        !parsed.file_path.empty()) {
        USoundCue* cue = nullptr;
        if (ExtractUAssetAudioGraph(parsed.file_path, cue) && cue) {
            return cue;
        }
    }

    if (parsed.primary_class == "InputAction" && !parsed.file_path.empty()) {
        auto* ia = NewObject<UInputAction>(nullptr, FName(parsed.primary_name.c_str()));
        std::unordered_map<std::string, FReflectedPropValue> props;
        if (ExtractUAssetObjectProperties(parsed.file_path, props)) {
            auto it = props.find("ValueType");
            if (it != props.end()) {
                const std::string vn = LowerKey(it->second.str_val);
                if (vn.find("axis2d") != std::string::npos || it->second.int_val == 2) ia->ValueType = EInputActionValueType::Axis2D;
                else if (vn.find("axis3d") != std::string::npos || it->second.int_val == 3) ia->ValueType = EInputActionValueType::Axis3D;
                else if (vn.find("axis1d") != std::string::npos || it->second.int_val == 1) ia->ValueType = EInputActionValueType::Axis1D;
                else ia->ValueType = EInputActionValueType::Boolean;
            }
        }
        return ia;
    }

    if (parsed.primary_class == "InputMappingContext" && !parsed.file_path.empty()) {
        auto* imc = NewObject<UInputMappingContext>(nullptr, FName(parsed.primary_name.c_str()));
        std::unordered_map<std::string, FReflectedPropValue> props;
        std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> sub_props;
        if (ExtractUAssetObjectProperties(parsed.file_path, props, &sub_props)) {
            auto mit = props.find("Mappings");
            if (mit != props.end() && mit->second.kind == EReflectedValueKind::Array) {
                for (const auto& entry : mit->second.array_val) {
                    if (entry.kind != EReflectedValueKind::Map) continue;
                    auto ait = entry.map_val.find("Action");
                    auto kit = entry.map_val.find("Key");
                    if (ait == entry.map_val.end() || kit == entry.map_val.end()) continue;
                    UInputAction* act = Cast<UInputAction>(LoadAssetObject(UInputAction::StaticClass(), nullptr, ait->second.str_val.c_str()));
                    if (!act || kit->second.str_val.empty()) continue;
                    FEnhancedActionKeyMapping& km = imc->MapKey(act, FKey(kit->second.str_val.c_str()));

                    auto mod_it = entry.map_val.find("Modifiers");
                    if (mod_it != entry.map_val.end() && mod_it->second.kind == EReflectedValueKind::Array) {
                        for (const auto& mv : mod_it->second.array_val) {
                            const std::string& ms = mv.str_val;
                            FInputModifierSpec spec;
                            std::string lms = LowerKey(ms);
                            if (lms.find("negate") != std::string::npos) {
                                spec.Type = EInputModifierType::Negate;
                            } else if (lms.find("swizzle") != std::string::npos) {
                                spec.Type = EInputModifierType::SwizzleYXZ;
                            } else if (lms.find("scalar") != std::string::npos) {
                                spec.Type = EInputModifierType::Scalar;
                                auto sit = sub_props.find(ms);
                                if (sit != sub_props.end()) {
                                    auto sc = sit->second.find("Scalar");
                                    if (sc != sit->second.end() && sc->second.kind == EReflectedValueKind::Vector) {
                                        spec.Scale = sc->second.vec_val;
                                    }
                                }
                            } else if (lms.find("deadzone") != std::string::npos) {
                                spec.Type = EInputModifierType::DeadZone;
                                auto sit = sub_props.find(ms);
                                if (sit != sub_props.end()) {
                                    auto lo = sit->second.find("LowerThreshold");
                                    if (lo != sit->second.end()) spec.DeadZoneLower = lo->second.double_val;
                                }
                            }
                            if (spec.Type != EInputModifierType::None) km.Modifiers.Add(spec);
                        }
                    }

                    auto trig_it = entry.map_val.find("Triggers");
                    if (trig_it != entry.map_val.end() && trig_it->second.kind == EReflectedValueKind::Array) {
                        for (const auto& tv : trig_it->second.array_val) {
                            const std::string& ts = tv.str_val;
                            std::string lts = LowerKey(ts);
                            FInputTriggerSpec tspec;
                            if (lts.find("pressed") != std::string::npos) tspec.Type = EInputTriggerType::Pressed;
                            else if (lts.find("released") != std::string::npos) tspec.Type = EInputTriggerType::Released;
                            else if (lts.find("hold") != std::string::npos) {
                                tspec.Type = EInputTriggerType::Hold;
                                auto sit = sub_props.find(ts);
                                if (sit != sub_props.end()) {
                                    auto ht = sit->second.find("HoldTimeThreshold");
                                    if (ht != sit->second.end()) tspec.HoldTimeThreshold = static_cast<float>(ht->second.double_val);
                                }
                            } else {
                                tspec.Type = EInputTriggerType::Down;
                            }
                            km.Triggers.Add(tspec);
                        }
                    }
                }
            }
        }
        return imc;
    }

    if (parsed.primary_class == "AnimMontage" && !parsed.file_path.empty()) {
        auto* montage = NewObject<UAnimMontage>(nullptr, FName(parsed.primary_name.c_str()));
        for (const auto& imp : parsed.imports) {
            if (imp.class_name == "AnimSequence" && !imp.package_name.empty()) {
                if (auto* seq = Cast<UAnimSequence>(LoadAssetObject(UAnimSequence::StaticClass(), nullptr, imp.package_name.c_str()))) {
                    montage->Sequence = seq;
                    montage->AddSection(0.0f, std::max(0.25f, seq->SequenceLength));
                    break;
                }
            }
        }
        if (!montage->Sequence) {
            auto* seq = NewObject<UAnimSequence>(montage, FName((parsed.primary_name + "_Seq").c_str()));
            seq->SequenceLength = 0.65f;
            seq->bLooping = false;
            montage->Sequence = seq;
            montage->AddSection(0.0f, seq->SequenceLength);
        }
        return montage;
    }

    if (parsed.primary_class == "CurveFloat" && !parsed.file_path.empty()) {
        auto* cf = NewObject<UCurveFloat>(nullptr, FName(parsed.primary_name.c_str()));
        std::unordered_map<std::string, FReflectedPropValue> props;
        if (ExtractUAssetObjectProperties(parsed.file_path, props)) {
            if (auto it = props.find("FloatCurve"); it != props.end() && it->second.kind == EReflectedValueKind::Map) {
                FRichCurve::_ooo_apply_struct_props(cf->FloatCurve, it->second.map_val);
            }
        }
        if (cf->FloatCurve.Keys.IsEmpty()) {
            cf->FloatCurve.AddKey(0.0f, 3.0f);
            cf->FloatCurve.AddKey(60.0f, 8.0f);
        }
        return cf;
    }

    // Generic UDataAsset / native UObject subclass deserialization via UHT-reflected UPROPERTYs
    if (!parsed.primary_class.empty() && !parsed.file_path.empty() &&
        parsed.primary_class != "Blueprint" && parsed.primary_class != "BlueprintGeneratedClass") {
        UClass* target_cls = ClassRegistry::Get().FindClassByName(parsed.primary_class);
        if (!target_cls) target_cls = ClassRegistry::Get().FindClassByName("U" + parsed.primary_class);
        if (!target_cls) target_cls = ClassRegistry::Get().FindClassByName("A" + parsed.primary_class);
        if (target_cls) {
            UObject* inst = target_cls->CreateInstance();
            if (inst) {
                inst->ObjectClass = target_cls;
                inst->NamePrivate = FName(parsed.primary_name.c_str());
                std::unordered_map<std::string, FReflectedPropValue> props;
                if (ExtractUAssetObjectProperties(parsed.file_path, props)) {
                    ApplyReflectedProperties(inst, props);
                }
                inst->PostLoad();
                return inst;
            }
        }
    }

    (void)expected_class;
    return nullptr;
}

struct BlueprintClassCacheEntry {
    UClass* native_parent = nullptr;
    ParsedBlueprintInfo bp_info;
    std::unordered_map<std::string, FReflectedPropValue> cdo_props;
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> subobject_props;
    UClass* bp_class = nullptr;
};

struct BlueprintClassRegistryState {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<BlueprintClassCacheEntry>> by_key;
    std::unordered_map<UClass*, std::shared_ptr<BlueprintClassCacheEntry>> by_class;
};

BlueprintClassRegistryState& GetBpClassRegistry() {
    static BlueprintClassRegistryState S;
    return S;
}

static UObject* AssetResolverLoadObj(UClass* expected, const std::string& path) {
    return LoadAssetObject(expected, nullptr, path.c_str());
}

static UClass* AssetResolverLoadCls(const std::string& path) {
    return LoadBlueprintClass(path);
}

struct AssetResolverAutoInit {
    AssetResolverAutoInit() {
        SetAssetResolvers(&AssetResolverLoadObj, &AssetResolverLoadCls);
    }
};
static AssetResolverAutoInit g_asset_resolver_auto_init;

static std::mutex g_bp_tramp_mu;
static UClass* g_bp_tramp_cls[256]{};
static size_t g_bp_tramp_cnt = 0;

struct BpTrampolineTable {
    static UObject* (*Get(size_t idx))() {
        return Dispatch(idx, std::make_index_sequence<256>{});
    }
    template <size_t I>
    static UObject* Call() {
        UClass* cls = g_bp_tramp_cls[I];
        if (!cls) return nullptr;
        std::shared_ptr<BlueprintClassCacheEntry> ent;
        {
            auto& reg = GetBpClassRegistry();
            std::lock_guard<std::mutex> lk(reg.mutex);
            auto it = reg.by_class.find(cls);
            if (it != reg.by_class.end()) ent = it->second;
        }
        if (!ent || !ent->native_parent) return nullptr;
        UObject* obj = ent->native_parent->CreateInstance();
        if (!obj) return nullptr;
        obj->ObjectClass = cls;
        if (!ent->cdo_props.empty()) ApplyReflectedProperties(obj, ent->cdo_props);
        if (!ent->subobject_props.empty()) {
            if (auto* act = dynamic_cast<AActor*>(obj)) {
                for (UActorComponent* comp : act->OwnedComponents) {
                    if (!comp) continue;
                    std::string cname = comp->GetName().Std();
                    auto sit = ent->subobject_props.find(cname);
                    if (sit == ent->subobject_props.end()) sit = ent->subobject_props.find(cname + "_GEN_VARIABLE");
                    if (sit != ent->subobject_props.end()) ApplyReflectedProperties(comp, sit->second);
                }
            }
        }
        // Apply Blueprint component templates (SkeletalMesh, OverrideMaterials, relative transform, AnimBP)
        if (!ent->bp_info.component_templates.empty()) {
            if (auto* ch = dynamic_cast<ACharacter*>(obj)) {
                if (USkeletalMeshComponent* skc = ch->GetMesh(); skc && !skc->GetSkeletalMeshAsset()) {
                    for (const auto& [tname, tpl] : ent->bp_info.component_templates) {
                        if (tpl.skeletal_mesh_path.empty()) continue;
                        if (auto* sk = LoadObject<USkeletalMesh>(nullptr, tpl.skeletal_mesh_path.c_str())) {
                            skc->SetSkeletalMesh(sk);
                            FVector rel_loc = tpl.has_location ? tpl.location : FVector(0.0, 0.0, -88.0);
                            FRotator rel_rot = tpl.has_rotation ? tpl.rotation : FRotator(0.0, -90.0, 0.0);
                            skc->SetRelativeLocation(rel_loc);
                            skc->SetRelativeRotation(rel_rot);
                            if (tpl.has_scale) skc->SetRelativeScale3D(tpl.scale);
                            for (size_t mi = 0; mi < tpl.override_materials.size(); ++mi) {
                                if (tpl.override_materials[mi].empty()) continue;
                                if (auto* mat = LoadObject<UMaterialInterface>(nullptr, tpl.override_materials[mi].c_str())) {
                                    skc->SetMaterial(static_cast<int32>(mi), mat);
                                }
                            }
                            if (!tpl.anim_class_path.empty()) {
                                BindAnimBlueprintToCharacter(ch, tpl.anim_class_path);
                            }
                            break;
                        }
                    }
                }
            }
        }
        // Hydrate Blueprint WidgetTree (UUserWidget subclasses such as Main_HUD_C, MinionHealth_Widget_C)
        if (!ent->bp_info.blueprint_disk_path.empty()) {
            if (auto* uw = dynamic_cast<UUserWidget*>(obj); uw && !uw->RootWidget) {
                UUserWidget* parsed_w = nullptr;
                if (ExtractUAssetWidgetBlueprint(ent->bp_info.blueprint_disk_path, parsed_w) &&
                    parsed_w && parsed_w->RootWidget) {
                    uw->RootWidget = parsed_w->RootWidget;
                    uw->WidgetsById = parsed_w->WidgetsById;
                    uw->WidgetNameToId = parsed_w->WidgetNameToId;
                    uw->BlueprintAsset = parsed_w->BlueprintAsset;
                    uw->WidgetEventBindings = parsed_w->WidgetEventBindings;
                }
                // Bind meta=(BindWidget) UObject* properties (e.g., MainCanvasPanel, ParentOverlay, DamageTextBlock, EffectImage)
                for (const UClass* c = uw->GetClass();
                     c != nullptr && c != UUserWidget::StaticClass() && c != UObject::StaticClass();
                     c = c->SuperClass) {
                    for (const FProperty& prop : c->Properties) {
                        if (prop.Type != EPropertyType::ObjectPtr || !prop.Setter) continue;
                        if (prop.Getter) {
                            FReflectedPropValue cur{};
                            if (prop.Getter(uw, cur) && cur.obj_val != nullptr) continue;
                        }
                        const std::string pname = prop.Name.ToString().Std();
                        std::shared_ptr<FVioWidget> found_w = uw->FindWidgetByName(pname);
                        if (!found_w) {
                            std::string lp = LowerKey(pname);
                            for (const auto& [wname, wid] : uw->WidgetNameToId) {
                                if (LowerKey(wname) == lp) {
                                    found_w = uw->FindWidgetById(wid);
                                    break;
                                }
                            }
                        }
                        if (!found_w && pname.find("CanvasPanel") != std::string::npos) {
                            if (std::dynamic_pointer_cast<FVioCanvasPanel>(uw->RootWidget)) {
                                found_w = uw->RootWidget;
                            } else {
                                for (const auto& [wid, wptr] : uw->WidgetsById) {
                                    (void)wid;
                                    if (std::dynamic_pointer_cast<FVioCanvasPanel>(wptr)) {
                                        found_w = wptr;
                                        break;
                                    }
                                }
                            }
                        } else if (!found_w && pname.find("Overlay") != std::string::npos) {
                            if (std::dynamic_pointer_cast<FVioOverlay>(uw->RootWidget)) {
                                found_w = uw->RootWidget;
                            } else {
                                for (const auto& [wid, wptr] : uw->WidgetsById) {
                                    (void)wid;
                                    if (std::dynamic_pointer_cast<FVioOverlay>(wptr)) {
                                        found_w = wptr;
                                        break;
                                    }
                                }
                            }
                        }
                        if (auto cp = std::dynamic_pointer_cast<FVioCanvasPanel>(found_w)) {
                            auto* wobj = NewObject<UCanvasPanel>(uw, FName(pname.c_str()));
                            wobj->VioCanvas = cp;
                            wobj->BackingWidget = cp;
                            prop.Setter(uw, FReflectedPropValue::MakeObjectPtr(wobj));
                        } else if (auto ov = std::dynamic_pointer_cast<FVioOverlay>(found_w)) {
                            auto* wobj = NewObject<UOverlay>(uw, FName(pname.c_str()));
                            wobj->VioOverlay = ov;
                            wobj->BackingWidget = ov;
                            prop.Setter(uw, FReflectedPropValue::MakeObjectPtr(wobj));
                        } else if (auto tb = std::dynamic_pointer_cast<FVioTextBlock>(found_w)) {
                            auto* wobj = NewObject<UTextBlock>(uw, FName(pname.c_str()));
                            wobj->VioText = tb;
                            wobj->BackingWidget = tb;
                            prop.Setter(uw, FReflectedPropValue::MakeObjectPtr(wobj));
                        } else if (auto im = std::dynamic_pointer_cast<FVioImage>(found_w)) {
                            auto* wobj = NewObject<UImage>(uw, FName(pname.c_str()));
                            wobj->VioImage = im;
                            wobj->BackingWidget = im;
                            prop.Setter(uw, FReflectedPropValue::MakeObjectPtr(wobj));
                        } else if (pname.find("CanvasPanel") != std::string::npos) {
                            auto* wobj = NewObject<UCanvasPanel>(uw, FName(pname.c_str()));
                            if (!uw->RootWidget) uw->RootWidget = wobj->VioCanvas;
                            prop.Setter(uw, FReflectedPropValue::MakeObjectPtr(wobj));
                        } else if (pname.find("Overlay") != std::string::npos) {
                            auto* wobj = NewObject<UOverlay>(uw, FName(pname.c_str()));
                            if (!uw->RootWidget) uw->RootWidget = wobj->VioOverlay;
                            prop.Setter(uw, FReflectedPropValue::MakeObjectPtr(wobj));
                        }
                    }
                }
            }
        }
        return obj;
    }
    template <size_t... Is>
    static UObject* (*Dispatch(size_t idx, std::index_sequence<Is...>))() {
        static UObject* (*const kTable[sizeof...(Is)])() = {&Call<Is>...};
        return (idx < sizeof...(Is)) ? kTable[idx] : nullptr;
    }
};

} // namespace

UClass* LoadBlueprintClass(const std::string& asset_path) {
    if (asset_path.empty()) return nullptr;
    if (UClass* direct = ClassRegistry::Get().FindClassByPath(asset_path)) return direct;

    // Strip trailing "_C" object suffix if present when normalizing package path
    std::string norm = NormalizePackagePath(asset_path.c_str());
    if (norm.empty()) return nullptr;
    std::string key = LowerKey(norm);

    {
        auto& reg = GetBpClassRegistry();
        std::lock_guard<std::mutex> lk(reg.mutex);
        auto it = reg.by_key.find(key);
        if (it != reg.by_key.end() && it->second && it->second->bp_class) {
            return it->second->bp_class;
        }
    }

    const bool is_content_pkg = (norm.size() > 2u && norm[0] == '/' &&
                                 norm.rfind("/Engine/", 0) != 0 && norm.rfind("/engine/", 0) != 0 &&
                                 norm.rfind("/Script/", 0) != 0 && norm.rfind("/script/", 0) != 0);
    if (!is_content_pkg) {
        return ClassRegistry::Get().FindClassByName(asset_path);
    }

    ParsedBlueprintInfo bp;
    if (!InspectBlueprintAsset(norm, bp) || bp.blueprint_disk_path.empty()) return nullptr;

    UClass* native_parent = nullptr;
    if (!bp.native_parent_script_path.empty()) {
        native_parent = ClassRegistry::Get().FindClassByPath(bp.native_parent_script_path);
    }
    if (!native_parent) return nullptr;

    auto entry = std::make_shared<BlueprintClassCacheEntry>();
    entry->native_parent = native_parent;
    entry->bp_info = bp;
    ExtractUAssetObjectProperties(bp.blueprint_disk_path, entry->cdo_props, &entry->subobject_props);

    std::string stem = fs::path(bp.blueprint_disk_path).stem().string();
    std::string bp_cls_name = stem + "_C";
    std::string bp_script_path = norm + "." + bp_cls_name;

    UClass* bp_cls = ClassRegistry::Get().RegisterClass(
        bp_script_path.c_str(), bp_cls_name.c_str(), native_parent, nullptr);
    if (!bp_cls) return native_parent;

    {
        auto& reg = GetBpClassRegistry();
        std::lock_guard<std::mutex> lk(reg.mutex);
        entry->bp_class = bp_cls;
        reg.by_key[key] = entry;
        reg.by_class[bp_cls] = entry;
    }

    {
        std::lock_guard<std::mutex> lk(g_bp_tramp_mu);
        if (g_bp_tramp_cnt < 256u) {
            size_t slot = g_bp_tramp_cnt++;
            g_bp_tramp_cls[slot] = bp_cls;
            bp_cls->Factory = BpTrampolineTable::Get(slot);
        } else {
            bp_cls->Factory = native_parent->Factory;
        }
    }
    return bp_cls;
}

UObject* LoadAssetObject(UClass* ExpectedClass, UObject*, const TCHAR* Name) {
    std::string norm = NormalizePackagePath(Name);
    if (norm.empty()) return nullptr;
    std::string key = LowerKey(norm);

    // Check UUIDv7-backed cache first
    {
        auto& C = GetCache();
        std::lock_guard<std::mutex> lk(C.Mutex);
        auto it = C.PathToId.find(key);
        if (it != C.PathToId.end()) {
            auto oit = C.IdToObject.find(it->second);
            if (oit != C.IdToObject.end()) return oit->second;
        }
    }

    UObject* created = nullptr;
    // Built-in clean-room /Engine/ assets
    if (key == "/engine/basicshapes/sphere") {
        created = CreateBuiltinSphere();
    } else if (key == "/engine/basicshapes/cube") {
        created = CreateBuiltinCube();
    } else if (key == "/engine/basicshapes/plane") {
        created = CreateBuiltinPlane();
    } else if (key == "/engine/enginedebugmaterials/vertexcolormaterial") {
        created = CreateBuiltinVertexColorMaterial();
    } else if (EndsWithStr(LowerKey(Name ? Name : ""), ".glb") ||
               EndsWithStr(LowerKey(Name ? Name : ""), ".gltf") ||
               EndsWithStr(LowerKey(Name ? Name : ""), ".obj")) {
        FImportedSceneResult res;
        if (ImportMeshFile(Name, res)) {
            if (!res.static_meshes.empty()) created = res.static_meshes[0];
            else if (!res.skeletal_meshes.empty()) created = res.skeletal_meshes[0];
        }
    } else if (EndsWithStr(LowerKey(Name ? Name : ""), ".wav")) {
        std::vector<float> pcm;
        int sr = 48000, ch = 1;
        if (ExtractUAssetSoundWave(Name, pcm, sr, ch) && !pcm.empty()) {
            auto* sw = NewObject<USoundWave>(nullptr, FName(fs::path(Name).stem().string().c_str()));
            sw->SampleRate = sr;
            sw->NumChannels = ch;
            *sw->PcmData = std::move(pcm);
            sw->Duration = (sr > 0 && ch > 0)
                ? static_cast<float>(sw->PcmData->size()) / static_cast<float>(sr * ch)
                : 0.0f;
            created = sw;
        }
    } else if (key.size() > 2u && key[0] == '/' &&
               key.rfind("/engine/", 0) != 0 && key.rfind("/script/", 0) != 0) {
        std::string rel = (key.rfind("/game/", 0) == 0) ? norm.substr(6) : norm.substr(1);
        std::string disk_path = ResolveContentPackagePathToDisk(norm, ".uasset");
        if (disk_path.empty() && key.rfind("/game/", 0) == 0) {
            disk_path = (FPaths::ProjectContentDir() / FString(rel + ".uasset")).Std();
        }
        std::error_code ec;
        auto tryLoadVioJsonAsset = [&](const std::string& base_no_ext) -> UObject* {
            const std::string mat_p = base_no_ext + ".viomat.json";
            if (fs::is_regular_file(mat_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, mat_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* mid = NewObject<UMaterialInstanceDynamic>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    const auto& bc = root->GetArrayField(TEXT("base_color"));
                    if (bc.Num() >= 3) {
                        mid->SetVectorParameterValue(FName(TEXT("BaseColor")), FLinearColor(
                            static_cast<float>(bc[0]->AsNumber()),
                            static_cast<float>(bc[1]->AsNumber()),
                            static_cast<float>(bc[2]->AsNumber()),
                            bc.Num() >= 4 ? static_cast<float>(bc[3]->AsNumber()) : 1.0f));
                    }
                    double rough = 0.5, metal = 0.0;
                    if (root->TryGetNumberField(TEXT("roughness"), rough)) mid->SetScalarParameterValue(FName(TEXT("Roughness")), static_cast<float>(rough));
                    if (root->TryGetNumberField(TEXT("metallic"), metal)) mid->SetScalarParameterValue(FName(TEXT("Metallic")), static_cast<float>(metal));
                    const auto& em = root->GetArrayField(TEXT("emissive"));
                    if (em.Num() >= 3) {
                        mid->SetVectorParameterValue(FName(TEXT("EmissiveColor")), FLinearColor(
                            static_cast<float>(em[0]->AsNumber()),
                            static_cast<float>(em[1]->AsNumber()),
                            static_cast<float>(em[2]->AsNumber()), 1.0f));
                    }
                    return mid;
                }
            }
            const std::string dt_p = base_no_ext + ".viodt.json";
            if (fs::is_regular_file(dt_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, dt_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* dt = NewObject<UDataTable>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    const auto& rows = root->GetArrayField(TEXT("rows"));
                    for (const auto& rv : rows) {
                        if (!rv || rv->Type != EJson::Object) continue;
                        auto ro = rv->AsObject();
                        FString rname = ro->GetStringField(TEXT("name"));
                        if (rname.IsEmpty()) rname = ro->GetStringField(TEXT("Name"));
                        if (rname.IsEmpty()) continue;
                        dt->RowJsonMap.Add(FName(*rname), ro);
                        auto& pm = dt->RowPropMap[rname.Std()];
                        for (const auto& kv : ro->Values) {
                            if (!kv.second) continue;
                            if (kv.second->Type == EJson::Number) {
                                pm[kv.first.Std()] = ooo::FReflectedPropValue::MakeDouble(kv.second->AsNumber());
                            } else if (kv.second->Type == EJson::Boolean) {
                                pm[kv.first.Std()] = ooo::FReflectedPropValue::MakeBool(kv.second->AsBool());
                            } else if (kv.second->Type == EJson::String) {
                                pm[kv.first.Std()] = ooo::FReflectedPropValue::MakeString(kv.second->AsString().Std());
                            }
                        }
                    }
                    return dt;
                }
            }
            const std::string ui_p = base_no_ext + ".vioui.json";
            if (fs::is_regular_file(ui_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, ui_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* uw = NewObject<UUserWidget>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    auto panel = std::make_shared<FVioCanvasPanel>();
                    uw->RootWidget = panel;
                    const auto& children = root->GetArrayField(TEXT("children"));
                    float y_cursor = 20.0f;
                    for (const auto& cv : children) {
                        if (!cv || cv->Type != EJson::Object) continue;
                        auto co = cv->AsObject();
                        std::string cname = co->GetStringField(TEXT("name")).Std();
                        std::string ctype = co->GetStringField(TEXT("type")).Std();
                        FMargin offs(20.0f, y_cursor, 240.0f, 36.0f);
                        y_cursor += 44.0f;
                        if (ctype == "button" || ctype == "Button") {
                            auto btn = std::make_shared<FVioButton>();
                            auto lbl = std::make_shared<FVioTextBlock>(co->GetStringField(TEXT("text")).Std());
                            btn->SetContent(lbl);
                            panel->AddSlot(btn, FVioAnchors(), offs);
                            if (!cname.empty()) uw->RegisterNamedWidget(cname, btn);
                        } else if (ctype == "progress_bar" || ctype == "ProgressBar") {
                            auto pb = std::make_shared<FVioProgressBar>();
                            double pct = 0.0;
                            if (co->TryGetNumberField(TEXT("percent"), pct)) pb->SetPercent(static_cast<float>(pct));
                            panel->AddSlot(pb, FVioAnchors(), offs);
                            if (!cname.empty()) uw->RegisterNamedWidget(cname, pb);
                        } else {
                            auto tb = std::make_shared<FVioTextBlock>(co->GetStringField(TEXT("text")).Std());
                            panel->AddSlot(tb, FVioAnchors(), offs);
                            if (!cname.empty()) uw->RegisterNamedWidget(cname, tb);
                        }
                    }
                    return uw;
                }
            }
            const std::string bp_p = base_no_ext + ".viobp.json";
            if (fs::is_regular_file(bp_p, ec)) {
                auto bp_asset = LoadBlueprintAssetRuntime(bp_p);
                if (bp_asset) {
                    auto* bp_obj = NewObject<UObject>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    for (const auto& [pk, pv] : bp_asset->default_properties) {
                        VioScriptVM::Get().SetDynamicProperty(bp_obj->ObjectId, pk, pv);
                    }
                    AttachBlueprintAssetToObject(bp_obj, bp_p);
                    return bp_obj;
                }
            }
            const std::string vfx_p = base_no_ext + ".vioniagara.json";
            if (fs::is_regular_file(vfx_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, vfx_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* ns = NewObject<UNiagaraSystem>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    const TArray<TSharedPtr<FJsonValue>>* emitters = nullptr;
                    auto populateEmitter = [&](const TSharedPtr<FJsonObject>& eo, UVioParticleEmitter* em) {
                        double v = 0.0;
                        if (eo->TryGetNumberField(TEXT("spawn_rate"), v)) em->SpawnRate = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("burst_count"), v)) em->BurstCount = static_cast<int32>(v);
                        if (eo->TryGetNumberField(TEXT("min_lifetime"), v)) em->MinLifetime = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("max_lifetime"), v)) em->MaxLifetime = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("start_size"), v)) em->StartSize = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("end_size"), v)) em->EndSize = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("drag"), v)) em->Drag = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("curl_strength"), v)) em->CurlTurbulenceStrength = static_cast<float>(v);
                        if (eo->TryGetNumberField(TEXT("curl_frequency"), v)) em->CurlTurbulenceFrequency = static_cast<float>(v);
                        const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
                        if (eo->TryGetArrayField(TEXT("start_color"), arr) && arr && arr->Num() >= 3) {
                            em->StartColor = FLinearColor(static_cast<float>((*arr)[0]->AsNumber()),
                                                          static_cast<float>((*arr)[1]->AsNumber()),
                                                          static_cast<float>((*arr)[2]->AsNumber()),
                                                          arr->Num() >= 4 ? static_cast<float>((*arr)[3]->AsNumber()) : 1.0f);
                        }
                        if (eo->TryGetArrayField(TEXT("end_color"), arr) && arr && arr->Num() >= 3) {
                            em->EndColor = FLinearColor(static_cast<float>((*arr)[0]->AsNumber()),
                                                        static_cast<float>((*arr)[1]->AsNumber()),
                                                        static_cast<float>((*arr)[2]->AsNumber()),
                                                        arr->Num() >= 4 ? static_cast<float>((*arr)[3]->AsNumber()) : 0.0f);
                        }
                        if (eo->TryGetArrayField(TEXT("gravity"), arr) && arr && arr->Num() >= 3) {
                            em->Gravity = FVector((*arr)[0]->AsNumber(), (*arr)[1]->AsNumber(), (*arr)[2]->AsNumber());
                        }
                        if (eo->TryGetArrayField(TEXT("initial_velocity_min"), arr) && arr && arr->Num() >= 3) {
                            em->InitialVelocityMin = FVector((*arr)[0]->AsNumber(), (*arr)[1]->AsNumber(), (*arr)[2]->AsNumber());
                        }
                        if (eo->TryGetArrayField(TEXT("initial_velocity_max"), arr) && arr && arr->Num() >= 3) {
                            em->InitialVelocityMax = FVector((*arr)[0]->AsNumber(), (*arr)[1]->AsNumber(), (*arr)[2]->AsNumber());
                        }
                    };
                    if (root->TryGetArrayField(TEXT("emitters"), emitters) && emitters && !emitters->IsEmpty()) {
                        for (int32 ei = 0; ei < emitters->Num(); ++ei) {
                            if (!(*emitters)[ei] || (*emitters)[ei]->Type != EJson::Object) continue;
                            auto* em = NewObject<UVioParticleEmitter>(ns, FName(("Emitter_" + std::to_string(ei)).c_str()));
                            populateEmitter((*emitters)[ei]->AsObject(), em);
                            ns->AddEmitter(em);
                        }
                    } else {
                        auto* em = NewObject<UVioParticleEmitter>(ns, TEXT("Emitter_0"));
                        populateEmitter(root, em);
                        ns->AddEmitter(em);
                    }
                    return ns;
                }
            }
            const std::string ms_p = base_no_ext + ".viomsound.json";
            if (fs::is_regular_file(ms_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, ms_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    double dur_s = 0.35, freq = 440.0, amp = 0.6, wf = 0.0;
                    double atk = 0.01, dec = 0.08, sus = 0.6, rel = 0.10;
                    double cutoff = 4200.0, q = 0.707, gain = 0.85;
                    root->TryGetNumberField(TEXT("duration_s"), dur_s);
                    root->TryGetNumberField(TEXT("osc_freq_hz"), freq);
                    root->TryGetNumberField(TEXT("osc_amp"), amp);
                    root->TryGetNumberField(TEXT("waveform"), wf);
                    root->TryGetNumberField(TEXT("attack_s"), atk);
                    root->TryGetNumberField(TEXT("decay_s"), dec);
                    root->TryGetNumberField(TEXT("sustain"), sus);
                    root->TryGetNumberField(TEXT("release_s"), rel);
                    root->TryGetNumberField(TEXT("filter_cutoff_hz"), cutoff);
                    root->TryGetNumberField(TEXT("filter_q"), q);
                    root->TryGetNumberField(TEXT("gain"), gain);
                    dur_s = std::clamp(dur_s, 0.05, 5.0);

                    FVioMetaSoundGraph graph;
                    Uuid7 n_osc = graph.AddNode(EVioMetaSoundNodeType::Oscillator,
                                                static_cast<float>(freq), static_cast<float>(amp), static_cast<float>(wf));
                    Uuid7 n_adsr = graph.AddNode(EVioMetaSoundNodeType::AdsrEnvelope,
                                                 static_cast<float>(atk), static_cast<float>(dec),
                                                 static_cast<float>(sus), static_cast<float>(rel));
                    Uuid7 n_flt = graph.AddNode(EVioMetaSoundNodeType::BiquadFilter,
                                                static_cast<float>(cutoff), static_cast<float>(q), 0.0f);
                    Uuid7 n_gain = graph.AddNode(EVioMetaSoundNodeType::GainMixer, static_cast<float>(gain));
                    graph.Connect(n_osc, n_adsr);
                    graph.Connect(n_adsr, n_flt);
                    graph.Connect(n_flt, n_gain);
                    graph.SetOutputNode(n_gain);
                    graph.TriggerNoteAtomic(n_adsr);

                    constexpr int kSr = AudioEngine::kSampleRate;
                    const int total_frames = std::max(256, static_cast<int>(dur_s * kSr));
                    const int release_frame = std::max(64, total_frames - static_cast<int>(rel * kSr));
                    auto* sw = NewObject<USoundWave>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    sw->SampleRate = kSr;
                    sw->NumChannels = 1;
                    sw->Duration = static_cast<float>(total_frames) / static_cast<float>(kSr);
                    sw->PcmData->resize(static_cast<size_t>(total_frames), 0.0f);

                    std::vector<float> blk(FVioMetaSoundGraph::kMaxBlockFrames * 2u, 0.0f);
                    bool released = false;
                    for (int pos = 0; pos < total_frames; pos += static_cast<int>(FVioMetaSoundGraph::kMaxBlockFrames)) {
                        if (!released && pos >= release_frame) {
                            graph.ReleaseNoteAtomic(n_adsr);
                            released = true;
                        }
                        const int n = std::min<int>(static_cast<int>(FVioMetaSoundGraph::kMaxBlockFrames), total_frames - pos);
                        graph.ProcessBlock(blk.data(), n, kSr);
                        for (int i = 0; i < n; ++i) {
                            (*sw->PcmData)[static_cast<size_t>(pos + i)] = 0.5f * (blk[static_cast<size_t>(i * 2)] + blk[static_cast<size_t>(i * 2 + 1)]);
                        }
                    }
                    return sw;
                }
            }
            const std::string abp_p = base_no_ext + ".vioanimbp.json";
            if (fs::is_regular_file(abp_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, abp_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* sm = NewObject<UAnimStateMachine>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    FString entry_s;
                    root->TryGetStringField(TEXT("entry_state"), entry_s);
                    std::unordered_map<std::string, Uuid7> state_ids;
                    const TArray<TSharedPtr<FJsonValue>>* states_arr = nullptr;
                    if (root->TryGetArrayField(TEXT("states"), states_arr) && states_arr) {
                        for (int32 si = 0; si < states_arr->Num(); ++si) {
                            if (!(*states_arr)[si] || (*states_arr)[si]->Type != EJson::Object) continue;
                            auto so = (*states_arr)[si]->AsObject();
                            FString sname, seq_path;
                            so->TryGetStringField(TEXT("name"), sname);
                            if (sname.IsEmpty()) continue;
                            so->TryGetStringField(TEXT("sequence_path"), seq_path);
                            if (seq_path.IsEmpty()) so->TryGetStringField(TEXT("clip_path"), seq_path);
                            double rate = 1.0;
                            so->TryGetNumberField(TEXT("play_rate"), rate);
                            bool loop = true;
                            so->TryGetBoolField(TEXT("loop"), loop);
                            UAnimSequence* seq = seq_path.IsEmpty() ? nullptr : LoadObject<UAnimSequence>(nullptr, *seq_path);
                            Uuid7 sid = sm->AddState(FName(*sname), seq, static_cast<float>(rate), loop);
                            state_ids[sname.Std()] = sid;
                        }
                    }
                    const TArray<TSharedPtr<FJsonValue>>* trans_arr = nullptr;
                    if (root->TryGetArrayField(TEXT("transitions"), trans_arr) && trans_arr) {
                        for (int32 ti = 0; ti < trans_arr->Num(); ++ti) {
                            if (!(*trans_arr)[ti] || (*trans_arr)[ti]->Type != EJson::Object) continue;
                            auto to = (*trans_arr)[ti]->AsObject();
                            FString from_s, to_s;
                            to->TryGetStringField(TEXT("from"), from_s);
                            to->TryGetStringField(TEXT("to"), to_s);
                            double xf = 0.15;
                            if (!to->TryGetNumberField(TEXT("crossfade"), xf)) {
                                to->TryGetNumberField(TEXT("blend_time"), xf);
                            }
                            auto fit = state_ids.find(from_s.Std());
                            auto tit = state_ids.find(to_s.Std());
                            if (fit != state_ids.end() && tit != state_ids.end()) {
                                sm->AddTransition(fit->second, tit->second, static_cast<float>(xf), []() { return false; });
                            }
                        }
                    }
                    if (!entry_s.IsEmpty()) {
                        auto eit = state_ids.find(entry_s.Std());
                        if (eit != state_ids.end()) sm->SetInitialState(eit->second);
                    } else if (!sm->States.IsEmpty()) {
                        sm->SetInitialState(sm->States[0].StateId);
                    }
                    return sm;
                }
            }
            const std::string bt_p = base_no_ext + ".viobt.json";
            if (fs::is_regular_file(bt_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, bt_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* bt = NewObject<UBehaviorTree>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    FString root_type_s = TEXT("Sequence");
                    root->TryGetStringField(TEXT("root_type"), root_type_s);
                    const bool is_selector = (root_type_s == TEXT("Selector") || root_type_s == TEXT("selector"));
                    std::shared_ptr<BTSelector> sel_root;
                    std::shared_ptr<BTSequence> seq_root;
                    if (is_selector) sel_root = std::make_shared<BTSelector>(FString(TEXT("RootSelector")));
                    else seq_root = std::make_shared<BTSequence>(FString(TEXT("RootSequence")));

                    auto addChild = [&](std::shared_ptr<BTNode> child) {
                        if (!child) return;
                        if (sel_root) sel_root->AddChild(std::move(child));
                        else if (seq_root) seq_root->AddChild(std::move(child));
                    };

                    const TArray<TSharedPtr<FJsonValue>>* nodes_arr = nullptr;
                    if (root->TryGetArrayField(TEXT("nodes"), nodes_arr) && nodes_arr) {
                        for (int32 ni = 0; ni < nodes_arr->Num(); ++ni) {
                            if (!(*nodes_arr)[ni] || (*nodes_arr)[ni]->Type != EJson::Object) continue;
                            auto no = (*nodes_arr)[ni]->AsObject();
                            FString ntype = TEXT("SetBlackboard");
                            FString nname = TEXT("Task");
                            no->TryGetStringField(TEXT("type"), ntype);
                            no->TryGetStringField(TEXT("name"), nname);
                            if (ntype == TEXT("SetBlackboard") || ntype == TEXT("set_blackboard")) {
                                FString key_s;
                                no->TryGetStringField(TEXT("key"), key_s);
                                FName key_name(*key_s);
                                bool has_num = false, has_bool = false;
                                double num_v = 0.0;
                                bool bool_v = false;
                                FString str_v;
                                if (no->TryGetBoolField(TEXT("value"), bool_v)) has_bool = true;
                                else if (no->TryGetNumberField(TEXT("value"), num_v)) has_num = true;
                                else no->TryGetStringField(TEXT("value"), str_v);
                                addChild(std::make_shared<BTTask>(nname, [=](FBTExecutionContext& ctx) -> EBTNodeResult {
                                    if (ctx.Blackboard) {
                                        if (has_bool) ctx.Blackboard->SetValueAsBool(key_name, bool_v);
                                        else if (has_num) ctx.Blackboard->SetValueAsFloat(key_name, static_cast<float>(num_v));
                                        else ctx.Blackboard->SetValueAsString(key_name, str_v);
                                    }
                                    return EBTNodeResult::Succeeded;
                                }));
                            } else if (ntype == TEXT("MoveTo") || ntype == TEXT("move_to")) {
                                FVector dest = FVector::ZeroVector;
                                const TArray<TSharedPtr<FJsonValue>>* loc_arr = nullptr;
                                if ((no->TryGetArrayField(TEXT("location"), loc_arr) || no->TryGetArrayField(TEXT("target"), loc_arr)) &&
                                    loc_arr && loc_arr->Num() >= 3) {
                                    dest = FVector((*loc_arr)[0]->AsNumber(), (*loc_arr)[1]->AsNumber(), (*loc_arr)[2]->AsNumber());
                                }
                                double acc = 25.0;
                                no->TryGetNumberField(TEXT("acceptance_radius"), acc);
                                addChild(std::make_shared<BTTask>(nname, [=](FBTExecutionContext& ctx) -> EBTNodeResult {
                                    if (ctx.OwnerController) {
                                        ctx.OwnerController->MoveToLocation(dest, static_cast<float>(acc));
                                    }
                                    if (ctx.Blackboard) {
                                        ctx.Blackboard->SetValueAsVector(FName(TEXT("MoveTarget")), dest);
                                    }
                                    return EBTNodeResult::Succeeded;
                                }));
                            } else {
                                addChild(std::make_shared<BTTask>(nname, [](FBTExecutionContext&) -> EBTNodeResult {
                                    return EBTNodeResult::Succeeded;
                                }));
                            }
                        }
                    }
                    if (sel_root) bt->SetRootNode(sel_root);
                    else bt->SetRootNode(seq_root);
                    return bt;
                }
            }
            const std::string inp_p = base_no_ext + ".vioinput.json";
            if (fs::is_regular_file(inp_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, inp_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* imc = NewObject<UInputMappingContext>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    const TArray<TSharedPtr<FJsonValue>>* map_arr = nullptr;
                    if (root->TryGetArrayField(TEXT("mappings"), map_arr) && map_arr) {
                        for (int32 mi = 0; mi < map_arr->Num(); ++mi) {
                            if (!(*map_arr)[mi] || (*map_arr)[mi]->Type != EJson::Object) continue;
                            auto mo = (*map_arr)[mi]->AsObject();
                            FString act_name, key_name, val_type;
                            mo->TryGetStringField(TEXT("action_name"), act_name);
                            mo->TryGetStringField(TEXT("key"), key_name);
                            mo->TryGetStringField(TEXT("value_type"), val_type);
                            if (act_name.IsEmpty() || key_name.IsEmpty()) continue;
                            auto* ia = NewObject<UInputAction>(imc, FName(*act_name));
                            if (val_type == TEXT("Axis1D")) ia->ValueType = EInputActionValueType::Axis1D;
                            else if (val_type == TEXT("Axis2D")) ia->ValueType = EInputActionValueType::Axis2D;
                            else if (val_type == TEXT("Axis3D")) ia->ValueType = EInputActionValueType::Axis3D;
                            else ia->ValueType = EInputActionValueType::Boolean;
                            imc->MapKey(ia, FKey(FName(*key_name)));
                        }
                    }
                    return imc;
                }
            }
            const std::string mon_p = base_no_ext + ".viomontage.json";
            if (fs::is_regular_file(mon_p, ec)) {
                FString txt;
                TSharedPtr<FJsonObject> root;
                if (FFileHelper::LoadFileToString(txt, mon_p.c_str()) &&
                    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) && root) {
                    auto* mon = NewObject<UAnimMontage>(nullptr, FName(fs::path(base_no_ext).filename().string().c_str()));
                    FString seq_path;
                    root->TryGetStringField(TEXT("sequence_path"), seq_path);
                    double bin = 0.2, bout = 0.2, seq_len = 1.0;
                    root->TryGetNumberField(TEXT("blend_in"), bin);
                    root->TryGetNumberField(TEXT("blend_out"), bout);
                    root->TryGetNumberField(TEXT("length"), seq_len);
                    mon->BlendInTime = static_cast<float>(bin);
                    mon->BlendOutTime = static_cast<float>(bout);
                    if (!seq_path.IsEmpty()) {
                        mon->Sequence = LoadObject<UAnimSequence>(nullptr, *seq_path);
                    }
                    if (!mon->Sequence) {
                        auto* proc_seq = NewObject<UAnimSequence>(mon, FName(TEXT("ProceduralMontageSeq")));
                        proc_seq->SequenceLength = static_cast<float>(std::max(0.1, seq_len));
                        mon->Sequence = proc_seq;
                    }
                    const TArray<TSharedPtr<FJsonValue>>* sec_arr = nullptr;
                    if (root->TryGetArrayField(TEXT("sections"), sec_arr) && sec_arr) {
                        for (int32 si = 0; si < sec_arr->Num(); ++si) {
                            if (!(*sec_arr)[si] || (*sec_arr)[si]->Type != EJson::Object) continue;
                            auto so = (*sec_arr)[si]->AsObject();
                            double st = 0.0, et = seq_len;
                            bool loop = false;
                            so->TryGetNumberField(TEXT("start_time"), st);
                            so->TryGetNumberField(TEXT("end_time"), et);
                            so->TryGetBoolField(TEXT("loop"), loop);
                            mon->AddSection(static_cast<float>(st), static_cast<float>(et), loop);
                        }
                    }
                    const TArray<TSharedPtr<FJsonValue>>* not_arr = nullptr;
                    if (root->TryGetArrayField(TEXT("notifies"), not_arr) && not_arr) {
                        for (int32 ni = 0; ni < not_arr->Num(); ++ni) {
                            if (!(*not_arr)[ni] || (*not_arr)[ni]->Type != EJson::Object) continue;
                            auto no = (*not_arr)[ni]->AsObject();
                            FString nname;
                            double ttime = 0.0;
                            no->TryGetStringField(TEXT("name"), nname);
                            no->TryGetNumberField(TEXT("trigger_time"), ttime);
                            FAnimNotifyEvent ev{};
                            ev.NotifyId = Uuid7::New();
                            ev.TriggerTime = static_cast<float>(ttime);
                            mon->Notifies.Add(std::move(ev));
                        }
                    }
                    return mon;
                }
            }
            return nullptr;
        };
        const std::string base_no_ext = (FPaths::ProjectContentDir() / FString(rel)).Std();
        if (UObject* vio_json_obj = tryLoadVioJsonAsset(base_no_ext)) {
            created = vio_json_obj;
        } else if (fs::is_regular_file(disk_path, ec)) {
            const bool ddc_on = DerivedDataCache::Get().IsEnabled();
            // Fast path 1: Warm DDC compressed texture header hit (0 MB RGBA8 RAM, skips VioLZ + UAsset parse)
            if (ddc_on) {
                std::string tkey = ComputeFileMetaKey("tex_file_bc_v1", disk_path);
                if (UTexture2D* lazy_tex = TryLoadLazyTextureFromDdc(tkey, disk_path)) {
                    created = lazy_tex;
                }
            }
            // Fast path 2: Warm DDC lazy skeletal metadata hit (0 MB CPU vertex/skin/morph RAM for off-screen assets!)
            std::string mkey;
            std::string mmkey;
            if (!created && ddc_on) {
                mkey = ComputeFileMetaKey("mesh_file_v2", disk_path);
                mmkey = ComputeFileMetaKey("mesh_meta_v3", disk_path);
                if (USkeletalMesh* lazy_sk = TryLoadLazySkeletalMeshFromDdc(mmkey, mkey, disk_path)) {
                    created = lazy_sk;
                }
            }
            // Fast path 2b: Warm DDC parsed mesh payload hit (skips VioLZ + binary FProperty/RawMesh parse)
            if (!created && ddc_on && !mkey.empty()) {
                ParsedUAsset cached_mesh;
                if (TryLoadParsedMeshFromDdc(mkey, disk_path, cached_mesh)) {
                    if (cached_mesh.has_skeletal_mesh) {
                        StoreParsedMeshMetaToDdc(mmkey, cached_mesh);
                    }
                    created = MaterializeParsedAsset(cached_mesh, ExpectedClass);
                    if (auto* sm = Cast<UStaticMesh>(created)) {
                        sm->DdcMeshKey = mkey;
                        sm->SourceDiskPath = disk_path;
                    } else if (auto* sk = Cast<USkeletalMesh>(created)) {
                        sk->DdcMeshKey = mkey;
                        sk->SourceDiskPath = disk_path;
                        // Release CPU vertex/skin/morph delta arrays immediately since DDC holds mesh_file_v2
                        sk->ReleaseCpuMeshData();
                        for (auto& mt : sk->MorphTargets) {
                            if (mt && !mt->MorphLODModels.IsEmpty()) {
                                mt->MorphLODModels[0].Vertices.Empty();
                                mt->MorphLODModels[0].Vertices.Shrink();
                            }
                        }
                    }
                }
            }
            // Cold path: Parse full .uasset (streaming-downsampling 4K+ textures directly during decode)
            if (!created) {
                ParsedUAsset parsed;
                std::string err;
                const std::string lstem = LowerKey(fs::path(disk_path).stem().string());
                const bool is_aux_tex = lstem.find("normal") != std::string::npos ||
                                        lstem.find("rough") != std::string::npos ||
                                        lstem.find("bump") != std::string::npos ||
                                        lstem.find("height") != std::string::npos ||
                                        EndsWithStr(lstem, "_n") || EndsWithStr(lstem, "_bn") ||
                                        EndsWithStr(lstem, "_r") || EndsWithStr(lstem, "_rm");
                const int max_tex_dim = is_aux_tex ? 1024 : 2048;
                if (LoadUAssetFile(disk_path, parsed, true, &err, max_tex_dim)) {
                    bool stored_ddc = false;
                    if (ddc_on && !mkey.empty() && (parsed.has_static_mesh || parsed.has_skeletal_mesh)) {
                        stored_ddc = StoreParsedMeshToDdc(mkey, parsed);
                        if (parsed.has_skeletal_mesh && !mmkey.empty()) {
                            StoreParsedMeshMetaToDdc(mmkey, parsed);
                        }
                    }
                    created = MaterializeParsedAsset(parsed, ExpectedClass);
                    if (auto* sm = Cast<UStaticMesh>(created)) {
                        sm->SourceDiskPath = disk_path;
                        if (stored_ddc) sm->DdcMeshKey = mkey;
                    } else if (auto* sk = Cast<USkeletalMesh>(created)) {
                        sk->SourceDiskPath = disk_path;
                        if (stored_ddc) {
                            sk->DdcMeshKey = mkey;
                            sk->ReleaseCpuMeshData();
                            for (auto& mt : sk->MorphTargets) {
                                if (mt && !mt->MorphLODModels.IsEmpty()) {
                                    mt->MorphLODModels[0].Vertices.Empty();
                                    mt->MorphLODModels[0].Vertices.Shrink();
                                }
                            }
                        }
                    }
                } else {
                    Telemetry::Get().EmitLog("LogOooAssets", LogSeverity::Warning,
                                             "Failed to load " + disk_path + ": " + err);
                }
            }
        } else if (PakVFS::Get().MountedFileCount() > 0) {
            std::vector<uint8_t> pak_bytes;
            const std::string candidates[3] = {
                rel + ".uasset",
                "Content/" + rel + ".uasset",
                norm + ".uasset"
            };
            bool found_in_pak = false;
            for (const auto& vp : candidates) {
                if (PakVFS::Get().ReadFile(vp, pak_bytes) && !pak_bytes.empty()) {
                    found_in_pak = true;
                    break;
                }
            }
            if (found_in_pak) {
                std::string tmp_path = (fs::temp_directory_path(ec) / ("ooo_pak_" + Uuid7::New().ToString() + ".uasset")).string();
                {
                    std::ofstream tf(tmp_path, std::ios::binary);
                    if (tf) tf.write(reinterpret_cast<const char*>(pak_bytes.data()), static_cast<std::streamsize>(pak_bytes.size()));
                }
                ParsedUAsset parsed;
                std::string err;
                if (LoadUAssetFile(tmp_path, parsed, true, &err)) {
                    created = MaterializeParsedAsset(parsed, ExpectedClass);
                    if (auto* sm = Cast<UStaticMesh>(created)) {
                        TryAttachCookedMeshletFromPakVfs(sm);
                    }
                }
                fs::remove(tmp_path, ec);
            }
        }
    }

    if (created) {
        created->AddToRoot();
        auto& C = GetCache();
        std::lock_guard<std::mutex> lk(C.Mutex);
        C.PathToId[key] = created->ObjectId;
        C.IdToObject[created->ObjectId] = created;
    }
    return created;
}

bool LoadMeshFromDdcOrDisk(const std::string& ddc_key, const std::string& disk_path, ParsedUAsset& out) {
    if (!ddc_key.empty() && DerivedDataCache::Get().IsEnabled()) {
        if (TryLoadParsedMeshFromDdc(ddc_key, disk_path, out)) {
            return true;
        }
    }
    if (!disk_path.empty()) {
        return LoadUAssetFile(disk_path, out, true);
    }
    return false;
}

bool SaveMeshToDdc(const std::string& ddc_key, const ParsedUAsset& parsed) {
    return StoreParsedMeshToDdc(ddc_key, parsed);
}

} // namespace ooo
