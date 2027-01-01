#include "test_framework.h"
#include "ooo/asset_importer.h"
#include "ooo/builder.h"
#include "ooo/ddc.h"
#include "ooo/mcp_server.h"
#include "ooo/pak_vfs.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif
#include "ooo/vio_meshlet.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/ProceduralMeshComponent.h"
#include "ue/Serialization/JsonSerializer.h"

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
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

struct ScopedCvarInt {
    std::string name;
    int old_val = 0;
    bool active = false;
    ScopedCvarInt(const char* cname, int new_val) : name(cname) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(cname)) {
            old_val = cv->GetInt();
            cv->Set(new_val);
            active = true;
        }
    }
    ~ScopedCvarInt() {
        if (active) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(old_val);
            }
        }
    }
};

struct ScopedDdcDir {
    std::string old_dir;
    bool old_enabled = true;
    fs::path temp_dir;
    explicit ScopedDdcDir(const std::string& tag, bool enabled = true) {
        old_dir = DerivedDataCache::Get().GetCacheDir();
        old_enabled = DerivedDataCache::Get().IsEnabled();
        std::error_code ec;
        temp_dir = fs::temp_directory_path(ec) / ("ooo_ddc_" + tag + "_" + Uuid7::New().ToString());
        fs::create_directories(temp_dir, ec);
        DerivedDataCache::Get().SetCacheDir(temp_dir.string());
        DerivedDataCache::Get().SetEnabled(enabled);
    }
    ~ScopedDdcDir() {
        DerivedDataCache::Get().SetCacheDir(old_dir);
        DerivedDataCache::Get().SetEnabled(old_enabled);
        std::error_code ec;
        if (!temp_dir.empty()) fs::remove_all(temp_dir, ec);
    }
    size_t CountVddcFiles() const {
        size_t n = 0;
        std::error_code ec;
        if (!fs::is_directory(temp_dir, ec)) return 0;
        for (const auto& ent : fs::recursive_directory_iterator(temp_dir, ec)) {
            if (ent.is_regular_file(ec) && ent.path().extension() == ".vddc") ++n;
        }
        return n;
    }
};

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(const std::string& tag) {
        std::error_code ec;
        path = fs::temp_directory_path(ec) / ("ooo_" + tag + "_" + Uuid7::New().ToString());
        fs::create_directories(path, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

struct ScopedPakVfsCleanup {
    ~ScopedPakVfsCleanup() { PakVFS::Get().UnmountAll(); }
};

struct GridMeshData {
    std::vector<FVector3f> positions;
    std::vector<FVector3f> normals;
    std::vector<FVector2f> uvs;
    std::vector<FColor>    colors;
    std::vector<uint32_t>  indices;
};

// Deterministic planar grid matching Issues #101, #102, and #103 fixtures exactly:
// Row i, col j in 0..N-1; z = 2*i/(N-1) - 1, y = 2*j/(N-1) - 1;
// POSITION = (0, 80*y, 72*z + extra_top_z * max(z, 0)), NORMAL = (-1, 0, 0).
GridMeshData BuildPlanarPanelGrid(int N, float extra_top_z, FColor vcol = FColor(255, 255, 255, 255),
                                  int max_tri_rows = -1) {
    GridMeshData g;
    const float half_steps = static_cast<float>(N - 1) * 0.5f;
    g.positions.reserve(static_cast<size_t>(N) * static_cast<size_t>(N));
    g.normals.reserve(static_cast<size_t>(N) * static_cast<size_t>(N));
    g.uvs.reserve(static_cast<size_t>(N) * static_cast<size_t>(N));
    g.colors.reserve(static_cast<size_t>(N) * static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        const float z = static_cast<float>(i) / half_steps - 1.0f;
        const float pz = 72.0f * z + extra_top_z * std::max(z, 0.0f);
        for (int j = 0; j < N; ++j) {
            const float y = static_cast<float>(j) / half_steps - 1.0f;
            g.positions.emplace_back(0.0f, 80.0f * y, pz);
            g.normals.emplace_back(-1.0f, 0.0f, 0.0f);
            g.uvs.emplace_back(static_cast<float>(j) / static_cast<float>(N - 1),
                               static_cast<float>(i) / static_cast<float>(N - 1));
            g.colors.push_back(vcol);
        }
    }
    const int row_limit = (max_tri_rows >= 0) ? std::min(max_tri_rows, N - 1) : (N - 1);
    g.indices.reserve(static_cast<size_t>(row_limit) * static_cast<size_t>(N - 1) * 6u);
    for (int i = 0; i < row_limit; ++i) {
        for (int j = 0; j < N - 1; ++j) {
            const uint32_t k = static_cast<uint32_t>(i * N + j);
            g.indices.push_back(k);
            g.indices.push_back(k + static_cast<uint32_t>(N));
            g.indices.push_back(k + static_cast<uint32_t>(N) + 1u);
            g.indices.push_back(k);
            g.indices.push_back(k + static_cast<uint32_t>(N) + 1u);
            g.indices.push_back(k + 1u);
        }
    }
    return g;
}

bool WriteGridGltf(const fs::path& gltf_path,
                   const GridMeshData& g,
                   const float base_color[4],
                   float roughness,
                   float metallic,
                   bool include_color0 = false) {
    fs::path bin_path = gltf_path;
    bin_path.replace_extension(".bin");
    const std::string bin_name = bin_path.filename().string();

    std::vector<uint8_t> bin;
    auto appendAligned = [&](const void* src, size_t bytes) -> size_t {
        while ((bin.size() & 3u) != 0u) bin.push_back(0u);
        const size_t off = bin.size();
        bin.resize(off + bytes);
        if (bytes > 0u) std::memcpy(bin.data() + off, src, bytes);
        return off;
    };

    const size_t pos_bytes = g.positions.size() * sizeof(float) * 3u;
    const size_t nrm_bytes = g.normals.size() * sizeof(float) * 3u;
    const size_t uv_bytes  = g.uvs.size() * sizeof(float) * 2u;
    const size_t idx_bytes = g.indices.size() * sizeof(uint32_t);
    const size_t pos_off = appendAligned(g.positions.data(), pos_bytes);
    const size_t nrm_off = appendAligned(g.normals.data(), nrm_bytes);
    const size_t uv_off  = appendAligned(g.uvs.data(), uv_bytes);

    std::vector<float> col_f;
    size_t col_off = 0u;
    size_t col_bytes = 0u;
    if (include_color0) {
        col_f.resize(g.colors.size() * 4u);
        for (size_t i = 0; i < g.colors.size(); ++i) {
            col_f[i * 4u + 0u] = static_cast<float>(g.colors[i].R) / 255.0f;
            col_f[i * 4u + 1u] = static_cast<float>(g.colors[i].G) / 255.0f;
            col_f[i * 4u + 2u] = static_cast<float>(g.colors[i].B) / 255.0f;
            col_f[i * 4u + 3u] = static_cast<float>(g.colors[i].A) / 255.0f;
        }
        col_bytes = col_f.size() * sizeof(float);
        col_off = appendAligned(col_f.data(), col_bytes);
    }
    const size_t idx_off = appendAligned(g.indices.data(), idx_bytes);

    {
        std::ofstream bf(bin_path, std::ios::binary | std::ios::trunc);
        if (!bf) return false;
        bf.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
        if (!bf.good()) return false;
    }

    FVector3f bmin = g.positions[0], bmax = g.positions[0];
    for (const auto& p : g.positions) {
        bmin.X = std::min(bmin.X, p.X); bmax.X = std::max(bmax.X, p.X);
        bmin.Y = std::min(bmin.Y, p.Y); bmax.Y = std::max(bmax.Y, p.Y);
        bmin.Z = std::min(bmin.Z, p.Z); bmax.Z = std::max(bmax.Z, p.Z);
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"asset\": {\"version\": \"2.0\"},\n"
       << "  \"scene\": 0,\n"
       << "  \"scenes\": [{\"nodes\": [0]}],\n"
       << "  \"nodes\": [{\"mesh\": 0}],\n"
       << "  \"materials\": [{\n"
       << "    \"doubleSided\": true,\n"
       << "    \"pbrMetallicRoughness\": {\n"
       << "      \"baseColorFactor\": [" << base_color[0] << "," << base_color[1] << "," << base_color[2] << "," << base_color[3] << "],\n"
       << "      \"metallicFactor\": " << metallic << ",\n"
       << "      \"roughnessFactor\": " << roughness << "\n"
       << "    }\n"
       << "  }],\n"
       << "  \"buffers\": [{\"uri\": \"" << bin_name << "\", \"byteLength\": " << bin.size() << "}],\n"
       << "  \"bufferViews\": [\n"
       << "    {\"buffer\": 0, \"byteOffset\": " << pos_off << ", \"byteLength\": " << pos_bytes << ", \"target\": 34962},\n"
       << "    {\"buffer\": 0, \"byteOffset\": " << nrm_off << ", \"byteLength\": " << nrm_bytes << ", \"target\": 34962},\n"
       << "    {\"buffer\": 0, \"byteOffset\": " << uv_off  << ", \"byteLength\": " << uv_bytes  << ", \"target\": 34962},\n";
    int idx_acc = 3;
    if (include_color0) {
        js << "    {\"buffer\": 0, \"byteOffset\": " << col_off << ", \"byteLength\": " << col_bytes << ", \"target\": 34962},\n";
        idx_acc = 4;
    }
    js << "    {\"buffer\": 0, \"byteOffset\": " << idx_off << ", \"byteLength\": " << idx_bytes << ", \"target\": 34963}\n"
       << "  ],\n"
       << "  \"accessors\": [\n"
       << "    {\"bufferView\": 0, \"componentType\": 5126, \"count\": " << g.positions.size()
       << ", \"type\": \"VEC3\", \"min\": [" << bmin.X << "," << bmin.Y << "," << bmin.Z
       << "], \"max\": [" << bmax.X << "," << bmax.Y << "," << bmax.Z << "]},\n"
       << "    {\"bufferView\": 1, \"componentType\": 5126, \"count\": " << g.normals.size() << ", \"type\": \"VEC3\"},\n"
       << "    {\"bufferView\": 2, \"componentType\": 5126, \"count\": " << g.uvs.size() << ", \"type\": \"VEC2\"},\n";
    if (include_color0) {
        js << "    {\"bufferView\": 3, \"componentType\": 5126, \"count\": " << g.colors.size() << ", \"type\": \"VEC4\"},\n";
    }
    js << "    {\"bufferView\": " << idx_acc << ", \"componentType\": 5125, \"count\": " << g.indices.size() << ", \"type\": \"SCALAR\"}\n"
       << "  ],\n"
       << "  \"meshes\": [{\"primitives\": [{\"attributes\": {\"POSITION\": 0, \"NORMAL\": 1, \"TEXCOORD_0\": 2";
    if (include_color0) js << ", \"COLOR_0\": 3";
    js << "}, \"indices\": " << idx_acc << ", \"material\": 0}]}]\n"
       << "}\n";

    std::ofstream gf(gltf_path, std::ios::binary | std::ios::trunc);
    if (!gf) return false;
    gf << js.str();
    return gf.good();
}

// Helper: measure panel silhouette height & pixel count in an X window [x0, x1) using the orange/warm color mask
// (R > 1.14 * G && R > 1.3 * B) matching Issues #101/#102/#103!
struct MaskMetrics {
    uint64_t pixels = 0;
    int y_min = 1000000;
    int y_max = -1;
    int height() const { return (y_max >= y_min) ? (y_max - y_min + 1) : 0; }
};

MaskMetrics MeasureWarmColorMask(const std::vector<uint8_t>& rgba, int w, int h, int x0, int x1) {
    MaskMetrics m{};
    x0 = std::clamp(x0, 0, w);
    x1 = std::clamp(x1, x0, w);
    for (int y = 0; y < h; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            const float r = static_cast<float>(rgba[idx + 0]);
            const float g = static_cast<float>(rgba[idx + 1]);
            const float b = static_cast<float>(rgba[idx + 2]);
            if (r > 1.14f * g && r > 1.30f * b && r > 20.0f) {
                m.pixels++;
                if (y < m.y_min) m.y_min = y;
                if (y > m.y_max) m.y_max = y;
            }
        }
    }
    return m;
}

MaskMetrics MeasurePickMask(const std::vector<uint32_t>& ids, int w, int h, int x0, int x1, uint32_t target_id = 0u) {
    MaskMetrics m{};
    x0 = std::clamp(x0, 0, w);
    x1 = std::clamp(x1, x0, w);
    for (int y = 0; y < h; ++y) {
        for (int x = x0; x < x1; ++x) {
            const uint32_t pid = ids[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            const bool hit = (target_id == 0u) ? (pid != 0u) : (pid == target_id);
            if (hit) {
                m.pixels++;
                if (y < m.y_min) m.y_min = y;
                if (y > m.y_max) m.y_max = y;
            }
        }
    }
    return m;
}

TSharedPtr<FJsonObject> CallMcpTool(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                      ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                      "\",\"arguments\":" + args_json + "}}";
    std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) {
        return nullptr;
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !(*res_obj)) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res_obj)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    if (!(*content)[0] || (*content)[0]->Type != EJson::Object) return nullptr;
    FString text;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), text)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(text), payload);
    return payload;
}

bool InitMcpProtocol(McpServer& srv) {
    std::string init_req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"1.0\"}}}";
    std::string resp = srv.HandleJsonRpcMessage(init_req);
    return resp.find("\"result\"") != std::string::npos;
}

void ConfigureCleanCamera(UWorld* world, const FVector& loc, const FVector& look_at, float fov_deg) {
    APlayerController* pc = world->GetFirstPlayerController();
    if (!pc) {
        pc = world->SpawnActor<APlayerController>();
        world->FirstPlayerController = pc;
    }
    ACameraActor* cam = Cast<ACameraActor>(pc->GetViewTarget());
    if (!cam) {
        cam = world->SpawnActor<ACameraActor>();
        pc->SetViewTarget(cam);
    }
    cam->SetActorLocation(loc);
    const FVector dir = (look_at - loc).GetSafeNormal();
    const double yaw = std::atan2(dir.Y, dir.X) * (180.0 / PI);
    const double horiz = std::sqrt(dir.X * dir.X + dir.Y * dir.Y);
    const double pitch = std::atan2(dir.Z, std::max(1e-6, horiz)) * (180.0 / PI);
    cam->SetActorRotation(FRotator(pitch, yaw, 0.0));
    if (cam->GetCameraComponent()) {
        cam->GetCameraComponent()->FieldOfView = fov_deg;
    }
}

void AddNeutralSun(UWorld* world) {
    AActor* sun_actor = world->SpawnActor<AActor>();
    auto* sun = NewObject<UDirectionalLightComponent>(sun_actor, TEXT("Sun"));
    sun->SetWorldRotation(FRotator(-20.0, 15.0, 0.0));
    sun->Intensity = 3.2f;
    sun->LightColor = FLinearColor(1.0f, 1.0f, 1.0f, 1.0f);
    sun->RegisterComponent();
    sun_actor->RootComponent = sun;
}

} // namespace

// ============================================================================
// Issue #101: Complete Meshlet DDC Input Identity, MLT4 Invalidation,
// Two-Panel Import Orders (Cold & Warm Cache), Paint-Only & Index-Only Edits,
// and Procedural Mesh Audit
// ============================================================================
OOO_TEST(Issue101_MeshletDdcIdentityFormatInvalidationAndAudit) {
    // 1. Cross-OS unit checks: MLT4 format invalidation + complete BLAKE3 input identity
    const GridMeshData short_g = BuildPlanarPanelGrid(73, 0.0f);
    const GridMeshData tall_g  = BuildPlanarPanelGrid(73, 55.0f);
    CHECK_EQ(short_g.positions.size(), 5329u);
    CHECK_EQ(short_g.indices.size(), 10368u * 3u);
    // Verify the first 16,384 bytes of positions are bit-identical (why old prefix hash collided!)
    CHECK_EQ(std::memcmp(short_g.positions.data(), tall_g.positions.data(), 16384u), 0);

    // Build MLT4 blob & verify strict rejection of legacy MLT3 header and corrupted bounds
    FVioMeshletMesh mm;
    BuildMeshletLodHierarchy(short_g.positions.data(), short_g.normals.data(), short_g.uvs.data(),
                             static_cast<uint32_t>(short_g.positions.size()),
                             short_g.indices.data(), static_cast<uint32_t>(short_g.indices.size()),
                             mm, 4u, short_g.colors.data());
    CHECK(!mm.meshlets.empty());

    std::vector<uint8_t> mlt4_blob;
    CHECK(SerializeMeshletMesh(mm, mlt4_blob));
    uint32_t magic = 0;
    std::memcpy(&magic, mlt4_blob.data(), sizeof(magic));
    CHECK_EQ(magic, kVioMeshletFormatMagic); // "MLT4"

    FVioMeshletMesh decoded;
    CHECK(DeserializeMeshletMesh(mlt4_blob.data(), mlt4_blob.size(), decoded));
    CHECK_EQ(decoded.meshlets.size(), mm.meshlets.size());
    CHECK_EQ(decoded.groups.size(), mm.groups.size());

    // Legacy MLT3 blob MUST be strictly rejected
    std::vector<uint8_t> fake_mlt3 = mlt4_blob;
    const uint32_t old_magic = 0x4D4C5433u; // "MLT3"
    std::memcpy(fake_mlt3.data(), &old_magic, sizeof(old_magic));
    FVioMeshletMesh bad_out;
    CHECK(!DeserializeMeshletMesh(fake_mlt3.data(), fake_mlt3.size(), bad_out));

    // Complete BLAKE3 key distinguishes EVERY input dimension
    auto keyOf = [](const char* domain, const GridMeshData& g,
                    const FVioMeshletBuildSettings& st = FVioMeshletBuildSettings{},
                    const std::vector<VioMeshletMaterialSection>* secs = nullptr) {
        return ComputeMeshletDdcKey(
            domain,
            g.positions.data(), static_cast<uint32_t>(g.positions.size()),
            g.normals.data(), static_cast<uint32_t>(g.normals.size()),
            g.uvs.data(), static_cast<uint32_t>(g.uvs.size()),
            g.colors.data(), static_cast<uint32_t>(g.colors.size()),
            g.indices.data(), static_cast<uint32_t>(g.indices.size()),
            secs ? secs->data() : nullptr,
            secs ? static_cast<uint32_t>(secs->size()) : 0u,
            st);
    };

    const std::string k_short = keyOf("meshlet_dag_v3", short_g);
    const std::string k_tall  = keyOf("meshlet_dag_v3", tall_g);
    CHECK_EQ(k_short.size(), 64u);
    CHECK_EQ(k_tall.size(), 64u);
    CHECK(k_short != k_tall);

    // Index-only edit (after index 0)
    GridMeshData idx_edited = short_g;
    std::swap(idx_edited.indices[300], idx_edited.indices[301]);
    CHECK(keyOf("meshlet_dag_v3", idx_edited) != k_short);

    // Normal-only edit (near tail)
    GridMeshData nrm_edited = short_g;
    nrm_edited.normals.back() = FVector3f(0.0f, 1.0f, 0.0f);
    CHECK(keyOf("meshlet_dag_v3", nrm_edited) != k_short);

    // UV-only edit
    GridMeshData uv_edited = short_g;
    uv_edited.uvs.back() = FVector2f(0.25f, 0.75f);
    CHECK(keyOf("meshlet_dag_v3", uv_edited) != k_short);

    // Paint-only edit (vertex color change)
    GridMeshData paint_edited = short_g;
    paint_edited.colors[paint_edited.colors.size() - 1u] = FColor(12, 220, 40, 255);
    CHECK(keyOf("meshlet_dag_v3", paint_edited) != k_short);

    // Build settings change (max_lods 4 -> 3)
    FVioMeshletBuildSettings lod3_set{};
    lod3_set.max_lods = 3u;
    CHECK(keyOf("meshlet_dag_v3", short_g, lod3_set) != k_short);

    // Procedural domain audit: identical prefix + paint-only + index-only edits all distinct
    const std::string kp_short = keyOf("proc_meshlet_v2", short_g);
    CHECK(kp_short != k_short);
    CHECK(keyOf("proc_meshlet_v2", tall_g) != kp_short);
    CHECK(keyOf("proc_meshlet_v2", paint_edited) != kp_short);
    CHECK(keyOf("proc_meshlet_v2", idx_edited) != kp_short);

    // 2. Live bare-metal Metal 3 rendering verification
#if !defined(__APPLE__)
    return;
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    ScopedTempDir tmp("issue101_gltf");
    const float warm_col[4] = {0.58f, 0.17f, 0.063f, 1.0f};
    const fs::path short_gltf = tmp.path / "short_panel.gltf";
    const fs::path tall_gltf  = tmp.path / "tall_panel.gltf";
    CHECK(WriteGridGltf(short_gltf, short_g, warm_col, 0.7f, 0.0f));
    CHECK(WriteGridGltf(tall_gltf,  tall_g,  warm_col, 0.7f, 0.0f));

    ScopedCvarInt cv_rt("r.RayTracing", 0);
    ScopedCvarInt cv_ae("r.AutoExposure", 0);
    ScopedCvarInt cv_bl("r.Bloom", 0);
    ScopedCvarInt cv_taa("r.VioTAA", 0);
    ScopedCvarInt cv_fog("r.VolumetricFog", 0);
    ScopedCvarInt cv_ml("r.VioMeshlet", 1);
    ScopedCvarInt cv_ab("r.VioMeshlet.AutoBuild", 1);
    ScopedCvarInt cv_mb("r.VioMeshlet.MaxMeshletsPerPass", 12000);
    ScopedCvarInt cv_mp("r.VioMeshlet.MaxPublicationsPerFrame", 4);

    // 2a. Both import orders (short_first & tall_first) with BOTH cold cache and populated cache
    struct RunHeights { int left_col_h = 0, right_col_h = 0, left_pick_h = 0, right_pick_h = 0; };
    auto runTwoPanelCase = [&](bool tall_first, ScopedDdcDir& ddc) -> RunHeights {
        (void)ddc;
        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        FImportedSceneResult r_short, r_tall;
        if (tall_first) {
            CHECK(ImportMeshFile(tall_gltf.string(), r_tall));
            CHECK(ImportMeshFile(short_gltf.string(), r_short));
        } else {
            CHECK(ImportMeshFile(short_gltf.string(), r_short));
            CHECK(ImportMeshFile(tall_gltf.string(), r_tall));
        }
        CHECK(!r_short.static_meshes.empty());
        CHECK(!r_tall.static_meshes.empty());

        auto spawnPanel = [&](UStaticMesh* sm, UMaterialInterface* mat, const FVector& loc) {
            AActor* a = world->SpawnActor<AActor>();
            auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("Panel"));
            smc->SetStaticMesh(sm);
            if (mat) smc->SetMaterial(0, mat);
            smc->RegisterComponent();
            a->RootComponent = smc;
            a->SetActorLocation(loc);
            return a;
        };
        spawnPanel(r_short.static_meshes[0], r_short.materials.empty() ? nullptr : r_short.materials[0], FVector(0.0, 1000.0, 300.0));
        spawnPanel(r_tall.static_meshes[0],  r_tall.materials.empty()  ? nullptr : r_tall.materials[0],  FVector(0.0, 1214.0, 300.0));

        Renderer renderer;
        CHECK(renderer.Initialize(1920, 1080, true, nullptr, RHIBackendPreference::Metal3));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.Device()->HasMeshletMesh(r_short.static_meshes[0]->ObjectId));
        CHECK(renderer.Device()->HasMeshletMesh(r_tall.static_meshes[0]->ObjectId));

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(renderer.Device()->ReadbackActorPickIds(picks, pw, ph));
        CHECK_EQ(w, 1920);
        CHECK_EQ(h, 1080);

        // With camera looking +X from Y=1107, Y=1000 is on the left (x < w/2) and Y=1214 is on the right (x >= w/2)
        const MaskMetrics lc = MeasureWarmColorMask(rgba, w, h, 0, w / 2);
        const MaskMetrics rc = MeasureWarmColorMask(rgba, w, h, w / 2, w);
        const MaskMetrics lp = MeasurePickMask(picks, pw, ph, 0, pw / 2);
        const MaskMetrics rp = MeasurePickMask(picks, pw, ph, pw / 2, pw);
        renderer.Shutdown();
        return RunHeights{lc.height(), rc.height(), lp.height(), rp.height()};
    };

    {
        ScopedDdcDir ddc_sf("issue101_short_first");
        const RunHeights cold = runTwoPanelCase(false, ddc_sf);
        CHECK(ddc_sf.CountVddcFiles() >= 2u);
        const RunHeights warm = runTwoPanelCase(false, ddc_sf);
        const RunHeights warm_rev = runTwoPanelCase(true, ddc_sf);

        // Short panel ~519 px, tall panel ~717 px; tall must be >150 px taller in every order & cache state
        CHECK(cold.left_col_h > 450 && cold.left_col_h < 580);
        CHECK(cold.right_col_h > cold.left_col_h + 150);
        CHECK(std::abs(cold.left_col_h - cold.left_pick_h) <= 4);
        CHECK(std::abs(cold.right_col_h - cold.right_pick_h) <= 4);
        CHECK(std::abs(warm.left_col_h - cold.left_col_h) <= 2);
        CHECK(std::abs(warm.right_col_h - cold.right_col_h) <= 2);
        CHECK(std::abs(warm_rev.left_col_h - cold.left_col_h) <= 2);
        CHECK(std::abs(warm_rev.right_col_h - cold.right_col_h) <= 2);
    }
    {
        ScopedDdcDir ddc_tf("issue101_tall_first");
        const RunHeights cold_tf = runTwoPanelCase(true, ddc_tf);
        CHECK(ddc_tf.CountVddcFiles() >= 2u);
        CHECK(cold_tf.left_col_h > 450 && cold_tf.left_col_h < 580);
        CHECK(cold_tf.right_col_h > cold_tf.left_col_h + 150);
        CHECK(std::abs(cold_tf.left_col_h - cold_tf.left_pick_h) <= 4);
        CHECK(std::abs(cold_tf.right_col_h - cold_tf.right_pick_h) <= 4);
    }

    // 2b. Paint-only edit AND Index-only edit on Metal 3 with active meshlets + populated DDC
    {
        ScopedDdcDir ddc_edits("issue101_edits");
        const float white_col[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const GridMeshData red_g  = BuildPlanarPanelGrid(73, 0.0f, FColor(235, 30, 25, 255));
        const GridMeshData blue_g = BuildPlanarPanelGrid(73, 0.0f, FColor(25, 50, 240, 255));
        const GridMeshData half_idx_g = BuildPlanarPanelGrid(73, 0.0f, FColor(255, 255, 255, 255), 36);

        const fs::path red_gltf  = tmp.path / "paint_red.gltf";
        const fs::path blue_gltf = tmp.path / "paint_blue.gltf";
        const fs::path full_gltf = tmp.path / "idx_full.gltf";
        const fs::path half_gltf = tmp.path / "idx_half.gltf";
        CHECK(WriteGridGltf(red_gltf,  red_g,  white_col, 0.7f, 0.0f, true));
        CHECK(WriteGridGltf(blue_gltf, blue_g, white_col, 0.7f, 0.0f, true));
        CHECK(WriteGridGltf(full_gltf, short_g, warm_col, 0.7f, 0.0f, false));
        CHECK(WriteGridGltf(half_gltf, half_idx_g, warm_col, 0.7f, 0.0f, false));

        // Paint-only edit: identical geometry/indices, different vertex COLOR_0
        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        FImportedSceneResult r_red, r_blue;
        CHECK(ImportMeshFile(red_gltf.string(), r_red));
        CHECK(ImportMeshFile(blue_gltf.string(), r_blue));
        auto* vcol_mat = NewObject<UMaterial>(world.get(), TEXT("M_VCol"));
        vcol_mat->UseVertexColorOverride = 1;
        vcol_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(1.0f, 1.0f, 1.0f, 1.0f));
        vcol_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.7f);
        vcol_mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);

        auto spawnSm = [&](UStaticMesh* sm, UMaterialInterface* mat, const FVector& loc) {
            AActor* a = world->SpawnActor<AActor>();
            auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("P"));
            smc->SetStaticMesh(sm);
            smc->SetMaterial(0, mat);
            smc->RegisterComponent();
            a->RootComponent = smc;
            a->SetActorLocation(loc);
        };
        spawnSm(r_red.static_meshes[0], vcol_mat, FVector(0.0, 1000.0, 300.0));
        spawnSm(r_blue.static_meshes[0], vcol_mat, FVector(0.0, 1214.0, 300.0));

        Renderer renderer;
        CHECK(renderer.Initialize(960, 540, true, nullptr, RHIBackendPreference::Metal3));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.Device()->HasMeshletMesh(r_red.static_meshes[0]->ObjectId));
        CHECK(renderer.Device()->HasMeshletMesh(r_blue.static_meshes[0]->ObjectId));

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(renderer.Device()->ReadbackActorPickIds(picks, pw, ph));

        double left_r = 0, left_b = 0, right_r = 0, right_b = 0;
        uint64_t left_n = 0, right_n = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t pi = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                if (picks[pi] == 0u) continue;
                if (x < w / 2) {
                    left_r += rgba[pi * 4u + 0u];
                    left_b += rgba[pi * 4u + 2u];
                    left_n++;
                } else {
                    right_r += rgba[pi * 4u + 0u];
                    right_b += rgba[pi * 4u + 2u];
                    right_n++;
                }
            }
        }
        CHECK(left_n > 5000u && right_n > 5000u);
        CHECK((left_r / left_n) > (left_b / left_n) + 40.0);
        CHECK((right_b / right_n) > (right_r / right_n) + 40.0);
        renderer.Shutdown();

        // Index-only edit: identical vertex stream, second omits upper half of triangles
        auto world_idx = std::make_unique<UWorld>();
        AddNeutralSun(world_idx.get());
        ConfigureCleanCamera(world_idx.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);
        FImportedSceneResult r_full, r_half;
        CHECK(ImportMeshFile(full_gltf.string(), r_full));
        CHECK(ImportMeshFile(half_gltf.string(), r_half));
        {
            AActor* a1 = world_idx->SpawnActor<AActor>();
            auto* c1 = NewObject<UStaticMeshComponent>(a1, TEXT("Full"));
            c1->SetStaticMesh(r_full.static_meshes[0]);
            c1->SetMaterial(0, r_full.materials[0]);
            c1->RegisterComponent();
            a1->RootComponent = c1;
            a1->SetActorLocation(FVector(0.0, 1000.0, 300.0));

            AActor* a2 = world_idx->SpawnActor<AActor>();
            auto* c2 = NewObject<UStaticMeshComponent>(a2, TEXT("Half"));
            c2->SetStaticMesh(r_half.static_meshes[0]);
            c2->SetMaterial(0, r_half.materials[0]);
            c2->RegisterComponent();
            a2->RootComponent = c2;
            a2->SetActorLocation(FVector(0.0, 1214.0, 300.0));
        }
        Renderer r_idx;
        CHECK(r_idx.Initialize(960, 540, true, nullptr, RHIBackendPreference::Metal3));
        CHECK(r_idx.RenderWorld(world_idx.get(), nullptr, nullptr, fm));
        r_idx.WaitForAsyncMeshlets();
        CHECK(r_idx.RenderWorld(world_idx.get(), nullptr, nullptr, fm));
        CHECK(r_idx.RenderWorld(world_idx.get(), nullptr, nullptr, fm));
        CHECK(r_idx.Device()->HasMeshletMesh(r_full.static_meshes[0]->ObjectId));
        CHECK(r_idx.Device()->HasMeshletMesh(r_half.static_meshes[0]->ObjectId));

        CHECK(r_idx.ReadbackRGBA8(rgba, w, h));
        CHECK(r_idx.Device()->ReadbackActorPickIds(picks, pw, ph));
        const MaskMetrics full_m = MeasureWarmColorMask(rgba, w, h, 0, w / 2);
        const MaskMetrics half_m = MeasureWarmColorMask(rgba, w, h, w / 2, w);
        const MaskMetrics full_p = MeasurePickMask(picks, pw, ph, 0, pw / 2);
        const MaskMetrics half_p = MeasurePickMask(picks, pw, ph, pw / 2, pw);
        CHECK(full_m.height() > half_m.height() + 80);
        CHECK(std::abs(full_m.height() - full_p.height()) <= 4);
        CHECK(std::abs(half_m.height() - half_p.height()) <= 4);
        r_idx.Shutdown();
    }

    // 2c. Procedural mesh path audit: shared >16 KiB prefix + in-place paint-only edit
    {
        ScopedDdcDir ddc_proc("issue101_proc");
        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        auto* pmat = NewObject<UMaterial>(world.get(), TEXT("M_ProcVCol"));
        pmat->UseVertexColorOverride = 1;
        pmat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(1.0f, 1.0f, 1.0f, 1.0f));
        pmat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.7f);
        pmat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);

        auto populateProc = [](UProceduralMeshComponent* pmc, const GridMeshData& g) {
            TArray<FVector> v;
            TArray<int32> idx;
            TArray<FVector> n;
            TArray<FVector2D> uv;
            TArray<FColor> col;
            TArray<FProcMeshTangent> tan;
            v.Reserve(static_cast<int32>(g.positions.size()));
            n.Reserve(static_cast<int32>(g.normals.size()));
            uv.Reserve(static_cast<int32>(g.uvs.size()));
            col.Reserve(static_cast<int32>(g.colors.size()));
            idx.Reserve(static_cast<int32>(g.indices.size()));
            for (size_t i = 0; i < g.positions.size(); ++i) {
                v.Add(FVector(g.positions[i].X, g.positions[i].Y, g.positions[i].Z));
                n.Add(FVector(g.normals[i].X, g.normals[i].Y, g.normals[i].Z));
                uv.Add(FVector2D(g.uvs[i].X, g.uvs[i].Y));
                col.Add(g.colors[i]);
            }
            for (uint32_t ii : g.indices) idx.Add(static_cast<int32>(ii));
            pmc->CreateMeshSection(0, v, idx, n, uv, col, tan, false);
        };

        const GridMeshData proc_short = BuildPlanarPanelGrid(73, 0.0f, FColor(235, 35, 25, 255));
        const GridMeshData proc_tall  = BuildPlanarPanelGrid(73, 55.0f, FColor(235, 35, 25, 255));

        AActor* a_ps = world->SpawnActor<AActor>();
        auto* pmc_s = NewObject<UProceduralMeshComponent>(a_ps, TEXT("ProcShort"));
        populateProc(pmc_s, proc_short);
        pmc_s->SetMaterial(0, pmat);
        pmc_s->RegisterComponent();
        a_ps->RootComponent = pmc_s;
        a_ps->SetActorLocation(FVector(0.0, 1000.0, 300.0));

        AActor* a_pt = world->SpawnActor<AActor>();
        auto* pmc_t = NewObject<UProceduralMeshComponent>(a_pt, TEXT("ProcTall"));
        populateProc(pmc_t, proc_tall);
        pmc_t->SetMaterial(0, pmat);
        pmc_t->RegisterComponent();
        a_pt->RootComponent = pmc_t;
        a_pt->SetActorLocation(FVector(0.0, 1214.0, 300.0));

        Renderer renderer;
        CHECK(renderer.Initialize(960, 540, true, nullptr, RHIBackendPreference::Metal3));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        const MaskMetrics pl = MeasureWarmColorMask(rgba, w, h, 0, w / 2);
        const MaskMetrics pr = MeasureWarmColorMask(rgba, w, h, w / 2, w);
        CHECK(pr.height() > pl.height() + 75);

        // In-place paint-only edit on procedural tall panel (red -> blue) must invalidate & update!
        const GridMeshData proc_tall_blue = BuildPlanarPanelGrid(73, 55.0f, FColor(20, 45, 240, 255));
        populateProc(pmc_t, proc_tall_blue);
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(renderer.Device()->ReadbackActorPickIds(picks, pw, ph));
        double r_sum = 0.0, b_sum = 0.0;
        uint64_t r_cnt = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = w / 2; x < w; ++x) {
                const size_t pi = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                if (picks[pi] == 0u) continue;
                r_sum += rgba[pi * 4u + 0u];
                b_sum += rgba[pi * 4u + 2u];
                r_cnt++;
            }
        }
        CHECK(r_cnt > 5000u);
        CHECK((b_sum / r_cnt) > (r_sum / r_cnt) + 40.0);
        renderer.Shutdown();
    }
#endif
}

// ============================================================================
// Issue #102: Registered Default Meshlet Budget, Complete Draws / Valid LOD Cuts,
// Per-Draw ID Storage & Regular Indexed Fallback, Camera Move, Still Frames,
// and Exact Color/Pick Parity
// ============================================================================
OOO_TEST(Issue102_MetalMeshletBudgetCompleteDrawsAndPickParity) {
    // 1. Cross-OS check: r.VioMeshlet.MaxMeshletsPerPass must be registered with default 12000 (never 0!)
    IConsoleVariable* cv_default = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"));
    CHECK(cv_default != nullptr);
    CHECK_EQ(cv_default->GetInt(), 12000);

    // 1b. Cross-OS open-boundary LOD silhouette preservation check: every simplified LOD must preserve outer bounds
    {
        const GridMeshData g65 = BuildPlanarPanelGrid(65, 55.0f);
        FVioMeshletMesh mm_bnd;
        BuildMeshletLodHierarchy(g65.positions.data(), g65.normals.data(), g65.uvs.data(),
                                 static_cast<uint32_t>(g65.positions.size()),
                                 g65.indices.data(), static_cast<uint32_t>(g65.indices.size()),
                                 mm_bnd, 4u, g65.colors.data());
        CHECK(mm_bnd.lod_count >= 2u);
        for (uint32_t li = 0u; li < mm_bnd.lod_count; ++li) {
            float min_y = 1e30f, max_y = -1e30f, min_z = 1e30f, max_z = -1e30f;
            uint32_t vert_hits = 0u;
            for (const FVioMeshlet& ml : mm_bnd.meshlets) {
                if (ml.lod_level != li) continue;
                for (uint32_t vi = 0u; vi < ml.vertex_count; ++vi) {
                    const uint32_t gv = mm_bnd.meshlet_vertices[ml.vertex_offset + vi];
                    const FVector3f& p = mm_bnd.lod_positions[gv];
                    min_y = std::min(min_y, p.Y); max_y = std::max(max_y, p.Y);
                    min_z = std::min(min_z, p.Z); max_z = std::max(max_z, p.Z);
                    ++vert_hits;
                }
            }
            CHECK(vert_hits > 0u);
            CHECK(std::fabs(min_y - (-80.0f)) <= 0.05f);
            CHECK(std::fabs(max_y -   80.0f)  <= 0.05f);
            CHECK(std::fabs(min_z - (-72.0f)) <= 0.05f);
            CHECK(std::fabs(max_z -  127.0f)  <= 0.05f);
        }
    }

#if !defined(__APPLE__)
    return;
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    ScopedDdcDir ddc("issue102");
    ScopedTempDir tmp("issue102_gltf");
    const float panel_col[4] = {0.58f, 0.17f, 0.063f, 1.0f};
    const GridMeshData grid257 = BuildPlanarPanelGrid(257, 55.0f);
    CHECK_EQ(grid257.positions.size(), 66049u);
    CHECK_EQ(grid257.indices.size(), 131072u * 3u);
    const fs::path panel_gltf = tmp.path / "panel_257.gltf";
    CHECK(WriteGridGltf(panel_gltf, grid257, panel_col, 0.7f, 0.0f));

    ScopedCvarInt cv_rt("r.RayTracing", 0);
    ScopedCvarInt cv_ae("r.AutoExposure", 0);
    ScopedCvarInt cv_bl("r.Bloom", 0);
    ScopedCvarInt cv_taa("r.VioTAA", 0);
    ScopedCvarInt cv_fog("r.VolumetricFog", 0);
    ScopedCvarInt cv_ml("r.VioMeshlet", 1);
    ScopedCvarInt cv_ab("r.VioMeshlet.AutoBuild", 1);
    ScopedCvarInt cv_mb("r.VioMeshlet.MaxMeshletsPerPass", 12000);
    ScopedCvarInt cv_mp("r.VioMeshlet.MaxPublicationsPerFrame", 4);

    // 2a. Single large draw (131,072 tris, ~1,819 LOD0 meshlets) at 1920x1080:
    //     default 12000 -> meshlets active, full coverage; low budget 1024 -> full indexed fallback,
    //     zero missing pixels, zero flicker across repeated still frames, camera move parity!
    {
        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        FImportedSceneResult imp;
        CHECK(ImportMeshFile(panel_gltf.string(), imp));
        CHECK(!imp.static_meshes.empty());
        UStaticMesh* sm = imp.static_meshes[0];

        AActor* actor = world->SpawnActor<AActor>();
        auto* smc = NewObject<UStaticMeshComponent>(actor, TEXT("LargePanel"));
        smc->SetStaticMesh(sm);
        if (!imp.materials.empty()) smc->SetMaterial(0, imp.materials[0]);
        smc->RegisterComponent();
        actor->RootComponent = smc;
        actor->SetActorLocation(FVector(0.0, 1214.0, 300.0));

        Renderer renderer;
        CHECK(renderer.Initialize(1920, 1080, true, nullptr, RHIBackendPreference::Metal3));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.Device()->HasMeshletMesh(sm->ObjectId));

        auto captureMaskAndPick = [&](uint64_t& out_col, uint64_t& out_pick) {
            std::vector<uint8_t> rgba;
            int w = 0, h = 0;
            CHECK(renderer.ReadbackRGBA8(rgba, w, h));
            std::vector<uint32_t> picks;
            int pw = 0, ph = 0;
            CHECK(renderer.Device()->ReadbackActorPickIds(picks, pw, ph));
            out_col  = MeasureWarmColorMask(rgba, w, h, 0, w).pixels;
            out_pick = MeasurePickMask(picks, pw, ph, 0, pw).pixels;
        };

        // Default 12,000 budget: meshlets active & full coverage
        const GpuIndirectStats st_12k = renderer.Device()->LastGpuDrivenStats();
        CHECK(st_12k.meshlet_indirect_dispatches >= 1u);
        uint64_t col_12k = 0, pick_12k = 0;
        captureMaskAndPick(col_12k, pick_12k);
        CHECK(pick_12k > 350000u);
        CHECK(std::llabs(static_cast<long long>(col_12k) - static_cast<long long>(pick_12k)) <=
              static_cast<long long>(std::max<uint64_t>(64u, pick_12k / 200u)));

        // Low budget 1,024 (< 1,819 LOD0 meshlets): must NOT truncate; must fall back cleanly to indexed path
        // with 100% consistent color/pick coverage and ZERO flicker across 5 still frames!
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))->Set(1024);
        uint64_t first_low_col = 0, first_low_pick = 0;
        for (int sf = 0; sf < 5; ++sf) {
            CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
            uint64_t cpx = 0, ppx = 0;
            captureMaskAndPick(cpx, ppx);
            const GpuIndirectStats st_low = renderer.Device()->LastGpuDrivenStats();
            CHECK(st_low.meshlet_budget_fallback_draws >= 1u);
            CHECK_EQ(cpx, col_12k);
            CHECK_EQ(ppx, pick_12k);
            if (sf == 0) {
                first_low_col = cpx;
                first_low_pick = ppx;
            } else {
                CHECK_EQ(cpx, first_low_col);
                CHECK_EQ(ppx, first_low_pick);
            }
        }

        // Camera move at low budget 1,024: move far away so a coarser valid LOD cut fits, then move back close
        ConfigureCleanCamera(world.get(), FVector(-3600.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        uint64_t far_col = 0, far_pick = 0;
        captureMaskAndPick(far_col, far_pick);
        CHECK(far_pick > 8000u);
        CHECK(std::llabs(static_cast<long long>(far_col) - static_cast<long long>(far_pick)) <=
              static_cast<long long>(std::max<uint64_t>(64u, far_pick / 50u)));

        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        uint64_t back_col = 0, back_pick = 0;
        captureMaskAndPick(back_col, back_pick);
        CHECK_EQ(back_col, col_12k);
        CHECK_EQ(back_pick, pick_12k);

        renderer.Shutdown();
    }

    // 2b. Two individually fitting draws that collectively overflow budget (e.g. ~600 + ~600 > 1024)
    {
        const GridMeshData grid145 = BuildPlanarPanelGrid(145, 0.0f); // 41,472 tris -> ~600 LOD0 meshlets
        const fs::path med_gltf = tmp.path / "panel_145.gltf";
        CHECK(WriteGridGltf(med_gltf, grid145, panel_col, 0.7f, 0.0f));

        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        FImportedSceneResult imp;
        CHECK(ImportMeshFile(med_gltf.string(), imp));
        UStaticMesh* sm = imp.static_meshes[0];
        UMaterialInterface* mat = imp.materials[0];

        auto spawnPanel = [&](const FVector& loc) {
            AActor* a = world->SpawnActor<AActor>();
            auto* c = NewObject<UStaticMeshComponent>(a, TEXT("MedPanel"));
            c->SetStaticMesh(sm);
            c->SetMaterial(0, mat);
            c->RegisterComponent();
            a->RootComponent = c;
            a->SetActorLocation(loc);
        };
        spawnPanel(FVector(0.0, 1000.0, 300.0));
        spawnPanel(FVector(0.0, 1214.0, 300.0));

        IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))->Set(12000);
        Renderer renderer;
        CHECK(renderer.Initialize(960, 540, true, nullptr, RHIBackendPreference::Metal3));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));

        std::vector<uint8_t> rgba_hi;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba_hi, w, h));
        const uint64_t hi_left  = MeasureWarmColorMask(rgba_hi, w, h, 0, w / 2).pixels;
        const uint64_t hi_right = MeasureWarmColorMask(rgba_hi, w, h, w / 2, w).pixels;
        CHECK(hi_left > 25000u && hi_right > 25000u);

        // Set budget to 900: each draw (~580 LOD0 meshlets) fits individually, but 2 draws (~1,160) overflow!
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))->Set(900);
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        std::vector<uint8_t> rgba_lo;
        CHECK(renderer.ReadbackRGBA8(rgba_lo, w, h));
        std::vector<uint32_t> picks_lo;
        int pw = 0, ph = 0;
        CHECK(renderer.Device()->ReadbackActorPickIds(picks_lo, pw, ph));

        const GpuIndirectStats st_pair = renderer.Device()->LastGpuDrivenStats();
        CHECK(st_pair.meshlet_indirect_dispatches >= 1u);   // First draw fits meshlet budget
        CHECK(st_pair.meshlet_budget_fallback_draws >= 1u); // Second draw falls back cleanly to indexed path

        const uint64_t lo_left  = MeasureWarmColorMask(rgba_lo, w, h, 0, w / 2).pixels;
        const uint64_t lo_right = MeasureWarmColorMask(rgba_lo, w, h, w / 2, w).pixels;
        const uint64_t lp_left  = MeasurePickMask(picks_lo, pw, ph, 0, pw / 2).pixels;
        const uint64_t lp_right = MeasurePickMask(picks_lo, pw, ph, pw / 2, pw).pixels;
        CHECK(std::llabs(static_cast<long long>(lo_left) - static_cast<long long>(hi_left)) <= 64);
        CHECK(std::llabs(static_cast<long long>(lo_right) - static_cast<long long>(hi_right)) <= 64);
        CHECK(std::llabs(static_cast<long long>(lo_left) - static_cast<long long>(lp_left)) <= 128);
        CHECK(std::llabs(static_cast<long long>(lo_right) - static_cast<long long>(lp_right)) <= 128);
        renderer.Shutdown();
    }

    // 2c. Per-draw ID storage overflow (> 16,384 meshlets) with ample pass budget (65,536):
    //     must fall back cleanly to regular indexed path without dropping any triangles!
    {
        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        const GridMeshData small_g = BuildPlanarPanelGrid(33, 0.0f);
        auto* sm = NewObject<UStaticMesh>(world.get(), TEXT("OverflowIdMesh"));
        sm->RenderData->LODResources.SetNum(1);
        auto& lod = sm->RenderData->LODResources[0];
        for (const auto& p : small_g.positions) lod.Positions.Add(p);
        for (const auto& n : small_g.normals) lod.Normals.Add(n);
        for (const auto& uv : small_g.uvs) lod.UVs.Add(uv);
        for (uint32_t ii : small_g.indices) lod.Indices.Add(ii);
        lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
        lod.CachedIndexCount  = static_cast<uint32>(lod.Indices.Num());
        sm->RenderData->Bounds = FBox(FVector(-5.0, -85.0, -75.0), FVector(5.0, 85.0, 75.0));

        // Synthetic meshlet DAG with 17,000 LOD0 meshlets (> 16,384 per-draw ID buffer capacity)
        auto big_mm = std::make_shared<FVioMeshletMesh>();
        big_mm->lod_count = 1u;
        big_mm->lod_positions = small_g.positions;
        big_mm->lod_normals   = small_g.normals;
        big_mm->lod_uvs       = small_g.uvs;
        big_mm->lod_colors    = small_g.colors;
        big_mm->meshlet_vertices = {0u, 1u, 33u};
        big_mm->meshlet_triangles = {0u, 1u, 2u};
        big_mm->meshlets.resize(17000u);
        for (uint32_t i = 0u; i < 17000u; ++i) {
            FVioMeshlet& m = big_mm->meshlets[i];
            m.vertex_offset = 0u;
            m.vertex_count = 3u;
            m.triangle_offset = 0u;
            m.triangle_count = 1u;
            m.bound_center[0] = 0.f; m.bound_center[1] = 0.f; m.bound_center[2] = 0.f;
            m.bound_radius = 120.f;
            m.cone_axis[0] = -1.f; m.cone_axis[1] = 0.f; m.cone_axis[2] = 0.f;
            m.cone_cutoff = 1.0f;
            m.lod_error = 0.0f;
            m.parent_error = 1e30f;
            m.lod_level = 0u;
            m.group_id = 0u;
        }
        FVioMeshletGroup grp{};
        grp.parent_bound_radius = 120.f;
        grp.group_error = 0.0f;
        grp.parent_error = 1e30f;
        grp.first_meshlet = 0u;
        grp.meshlet_count = 17000u;
        big_mm->groups.push_back(grp);
        sm->MeshletData = big_mm;

        auto* mat = NewObject<UMaterial>(world.get(), TEXT("M_Warm"));
        mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.58f, 0.17f, 0.063f, 1.0f));
        mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.7f);
        mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);

        AActor* a = world->SpawnActor<AActor>();
        auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("OverflowComp"));
        smc->SetStaticMesh(sm);
        smc->SetMaterial(0, mat);
        smc->RegisterComponent();
        a->RootComponent = smc;
        a->SetActorLocation(FVector(0.0, 1214.0, 300.0));

        IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))->Set(65536);
        Renderer renderer;
        CHECK(renderer.Initialize(960, 540, true, nullptr, RHIBackendPreference::Metal3));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(renderer.Device()->ReadbackActorPickIds(picks, pw, ph));

        const GpuIndirectStats st = renderer.Device()->LastGpuDrivenStats();
        CHECK(st.meshlet_budget_fallback_draws >= 1u);
        const uint64_t cpx = MeasureWarmColorMask(rgba, w, h, 0, w).pixels;
        const uint64_t ppx = MeasurePickMask(picks, pw, ph, 0, pw).pixels;
        CHECK(ppx > 25000u);
        CHECK(std::llabs(static_cast<long long>(cpx) - static_cast<long long>(ppx)) <= 128);
        renderer.Shutdown();
    }
#endif
}

// ============================================================================
// Issue #103: Off-Render-Path Async Meshlet Generation, Content Cook Prebuild,
// Moving Camera First-Visibility Latency, Separate p99/Worst CPU & GPU Reporting,
// Collision, Material Overrides, Shared Instance, Eviction, World Reload & Cancel
// ============================================================================
OOO_TEST(Issue103_AsyncMeshletCookPrebuildAndLifecycle) {
    ScopedTempDir tmp("issue103");
    const float panel_col[4] = {0.58f, 0.17f, 0.063f, 1.0f};
    const GridMeshData grid257 = BuildPlanarPanelGrid(257, 55.0f);
    const fs::path panel_gltf = tmp.path / "panel_257.gltf";
    CHECK(WriteGridGltf(panel_gltf, grid257, panel_col, 0.7f, 0.0f));

    // 1. Cross-OS Content Cook Prebuild check (CookDirectoryToIoStore + PakVFS runtime pre-attach)
    {
        ScopedDdcDir cook_ddc("issue103_cook");
        ScopedPakVfsCleanup pak_guard;

        const fs::path content_dir = tmp.path / "CookProject" / "Content";
        std::error_code ec;
        fs::create_directories(content_dir, ec);
        const fs::path cooked_gltf = content_dir / "DensePanel.gltf";
        CHECK(WriteGridGltf(cooked_gltf, grid257, panel_col, 0.7f, 0.0f));

        const fs::path utoc_path = tmp.path / "CookOut" / "Content.utoc";
        fs::create_directories(utoc_path.parent_path(), ec);
        size_t file_cnt = 0;
        std::string io_err;
        CHECK(PakVFS::CookDirectoryToIoStore(content_dir.string(), utoc_path.string(), 1u, &file_cnt, &io_err));
        // Content had 2 files (.gltf + .bin) + 1 prebuilt .mlt4 derived meshlet sidecar = 3 entries
        CHECK(file_cnt >= 3u);

        // Now verify cold-DDC runtime mount attaches sm->MeshletData at load time (0 ms on Frame 1!)
        ScopedDdcDir cold_runtime_ddc("issue103_cold_runtime");
        CHECK_EQ(cold_runtime_ddc.CountVddcFiles(), 0u);
        std::string m_err;
        CHECK(PakVFS::Get().MountIoStore(utoc_path.string(), "", &m_err));
        FImportedSceneResult imp;
        CHECK(ImportMeshFile(cooked_gltf.string(), imp));
        CHECK(!imp.static_meshes.empty());
        CHECK(imp.static_meshes[0]->MeshletData != nullptr);
        if (imp.static_meshes[0]->MeshletData) {
            CHECK(!imp.static_meshes[0]->MeshletData->meshlets.empty());
        }
        CHECK_EQ(imp.static_meshes[0]->MeshletDdcKey.size(), 64u);
        PakVFS::Get().UnmountAll();
    }

#if !defined(__APPLE__)
    return;
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        return;
    }

    ScopedCvarInt cv_rt("r.RayTracing", 0);
    ScopedCvarInt cv_ae("r.AutoExposure", 0);
    ScopedCvarInt cv_bl("r.Bloom", 0);
    ScopedCvarInt cv_taa("r.VioTAA", 0);
    ScopedCvarInt cv_fog("r.VolumetricFog", 0);
    ScopedCvarInt cv_ml("r.VioMeshlet", 1);
    ScopedCvarInt cv_ab("r.VioMeshlet.AutoBuild", 1);
    ScopedCvarInt cv_mb("r.VioMeshlet.MaxMeshletsPerPass", 12000);
    ScopedCvarInt cv_mw("r.VioMeshlet.AsyncWorkers", 2);
    ScopedCvarInt cv_mp("r.VioMeshlet.MaxPublicationsPerFrame", 1);

    // 2. Exact #103 moving-camera repro via MCP server (empty DDC, 1920x1080, unprepared 131k-tri panel)
    {
        ScopedDdcDir empty_ddc("issue103_mcp_bench");
        McpServerConfig cfg;
        cfg.width = 1920;
        cfg.height = 1080;
        cfg.headless = true;
        cfg.rhi_backend = RHIBackendPreference::Metal3;

        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcpProtocol(srv));

        auto imp_res = CallMcpTool(srv, 2, "asset_import",
            "{\"path\":\"" + Telemetry::EscapeJson(panel_gltf.string()) +
            "\",\"spawn_into_world\":true,\"location\":[0,1214,300]}");
        CHECK(imp_res != nullptr);

        // Camera starts away from the panel
        auto cam_away = CallMcpTool(srv, 3, "camera_set_view",
            "{\"location\":[-660,-3500,335],\"look_at\":[0,-3500,335],\"fov\":44}");
        CHECK(cam_away != nullptr);
        auto away_bench = CallMcpTool(srv, 4, "render_hardware_benchmark",
            "{\"frames\":18,\"warmup_frames\":6}");
        CHECK(away_bench != nullptr);

        // Move camera onto unprepared 131k-tri panel; measure 1 frame, 0 warm-ups
        auto cam_on = CallMcpTool(srv, 5, "camera_set_view",
            "{\"location\":[-660,1107,335],\"look_at\":[0,1107,335],\"fov\":44}");
        CHECK(cam_on != nullptr);
        auto first_bench = CallMcpTool(srv, 6, "render_hardware_benchmark",
            "{\"frames\":1,\"warmup_frames\":0}");
        CHECK(first_bench != nullptr);

        double f1_cpu_avg = 0.0, f1_cpu_p99 = 0.0, f1_cpu_max = 0.0;
        double f1_gpu_avg = 0.0, f1_gpu_p99 = 0.0, f1_gpu_max = 0.0;
        CHECK(first_bench->TryGetNumberField(TEXT("avg_cpu_ms"), f1_cpu_avg));
        CHECK(first_bench->TryGetNumberField(TEXT("p99_cpu_ms"), f1_cpu_p99));
        CHECK(first_bench->TryGetNumberField(TEXT("max_cpu_ms"), f1_cpu_max));
        CHECK(first_bench->TryGetNumberField(TEXT("avg_gpu_ms"), f1_gpu_avg));
        CHECK(first_bench->TryGetNumberField(TEXT("p99_gpu_ms"), f1_gpu_p99));
        CHECK(first_bench->TryGetNumberField(TEXT("max_gpu_ms"), f1_gpu_max));

        // Structured separate CPU submission and GPU completion objects must exist
        const TSharedPtr<FJsonObject>* cpu_sub = nullptr;
        const TSharedPtr<FJsonObject>* gpu_cmp = nullptr;
        CHECK(first_bench->TryGetObjectField(TEXT("cpu_submission_ms"), cpu_sub) && cpu_sub && *cpu_sub);
        CHECK(first_bench->TryGetObjectField(TEXT("gpu_completion_ms"), gpu_cmp) && gpu_cmp && *gpu_cmp);

        // Must NOT stall 42-46 ms on the first visible frame!
        CHECK(f1_cpu_max < 15.0);
        CHECK(f1_cpu_p99 >= 0.0 && f1_cpu_max >= f1_cpu_p99);
        CHECK(f1_gpu_avg > 0.0 && f1_gpu_max >= f1_gpu_p99);

        // Verify first displayed surface already has complete coverage in pick buffer
        auto bbox_f1 = CallMcpTool(srv, 7, "render_get_visible_actors_2d_bboxes", "{\"render_first\":false}");
        CHECK(bbox_f1 != nullptr);
        uint64_t f1_pick_px = 0;
        const TArray<TSharedPtr<FJsonValue>>* actors_arr = nullptr;
        if (bbox_f1->TryGetArrayField(TEXT("actors"), actors_arr) && actors_arr) {
            for (int32 i = 0; i < actors_arr->Num(); ++i) {
                if ((*actors_arr)[i] && (*actors_arr)[i]->Type == EJson::Object) {
                    double px = 0.0;
                    if ((*actors_arr)[i]->AsObject()->TryGetNumberField(TEXT("pixel_count"), px)) {
                        f1_pick_px = std::max(f1_pick_px, static_cast<uint64_t>(px));
                    }
                }
            }
        }
        CHECK(f1_pick_px > 350000u);

        // Run follow-up 32-frame benchmark so async meshlet build completes & publishes
        auto steady_bench = CallMcpTool(srv, 8, "render_hardware_benchmark",
            "{\"frames\":32,\"warmup_frames\":0}");
        CHECK(steady_bench != nullptr);
        double st_cpu_min = 0, st_cpu_p95 = 0, st_cpu_p99 = 0, st_cpu_max = 0;
        double st_gpu_min = 0, st_gpu_p95 = 0, st_gpu_p99 = 0, st_gpu_max = 0;
        CHECK(steady_bench->TryGetNumberField(TEXT("min_cpu_ms"), st_cpu_min));
        CHECK(steady_bench->TryGetNumberField(TEXT("p95_cpu_ms"), st_cpu_p95));
        CHECK(steady_bench->TryGetNumberField(TEXT("p99_cpu_ms"), st_cpu_p99));
        CHECK(steady_bench->TryGetNumberField(TEXT("max_cpu_ms"), st_cpu_max));
        CHECK(steady_bench->TryGetNumberField(TEXT("min_gpu_ms"), st_gpu_min));
        CHECK(steady_bench->TryGetNumberField(TEXT("p95_gpu_ms"), st_gpu_p95));
        CHECK(steady_bench->TryGetNumberField(TEXT("p99_gpu_ms"), st_gpu_p99));
        CHECK(steady_bench->TryGetNumberField(TEXT("max_gpu_ms"), st_gpu_max));
        CHECK(st_cpu_min <= st_cpu_p95 + 1e-6 && st_cpu_p95 <= st_cpu_p99 + 1e-6 && st_cpu_p99 <= st_cpu_max + 1e-6);
        CHECK(st_gpu_min <= st_gpu_p95 + 1e-6 && st_gpu_p95 <= st_gpu_p99 + 1e-6 && st_gpu_p99 <= st_gpu_max + 1e-6);

        // Verify world_reset cancels any pending jobs cleanly
        auto reset_res = CallMcpTool(srv, 9, "world_reset", "{}");
        CHECK(reset_res != nullptr);
        srv.Shutdown();
    }

    // 3. Full lifecycle matrix: collision queries, material overrides, shared instance,
    //    eviction, world reload, and in-flight cancellation
    {
        ScopedDdcDir lifecycle_ddc("issue103_lifecycle");
        auto world = std::make_unique<UWorld>();
        AddNeutralSun(world.get());
        ConfigureCleanCamera(world.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);

        FImportedSceneResult imp;
        CHECK(ImportMeshFile(panel_gltf.string(), imp));
        UStaticMesh* shared_sm = imp.static_meshes[0];

        auto* mat_red = NewObject<UMaterial>(world.get(), TEXT("M_OverrideRed"));
        mat_red->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.85f, 0.08f, 0.06f, 1.0f));
        mat_red->ScalarParameters.Add(FName(TEXT("Roughness")), 0.65f);
        mat_red->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);

        auto* mat_green = NewObject<UMaterial>(world.get(), TEXT("M_OverrideGreen"));
        mat_green->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.08f, 0.80f, 0.12f, 1.0f));
        mat_green->ScalarParameters.Add(FName(TEXT("Roughness")), 0.65f);
        mat_green->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);

        // Two actors sharing the SAME UStaticMesh* with distinct material overrides
        AActor* a1 = world->SpawnActor<AActor>();
        auto* c1 = NewObject<UStaticMeshComponent>(a1, TEXT("SharedLeft"));
        c1->SetStaticMesh(shared_sm);
        c1->SetMaterial(0, mat_red);
        c1->RegisterComponent();
        a1->RootComponent = c1;
        a1->SetActorLocation(FVector(0.0, 1000.0, 300.0));

        AActor* a2 = world->SpawnActor<AActor>();
        auto* c2 = NewObject<UStaticMeshComponent>(a2, TEXT("SharedRight"));
        c2->SetStaticMesh(shared_sm);
        c2->SetMaterial(0, mat_green);
        c2->RegisterComponent();
        a2->RootComponent = c2;
        a2->SetActorLocation(FVector(0.0, 1214.0, 300.0));

        // Collision query BEFORE first render
        FHitResult hit_before;
        CHECK(world->LineTraceSingleByChannel(hit_before, FVector(-200.0, 1000.0, 300.0), FVector(200.0, 1000.0, 300.0), ECC_WorldStatic));

        Renderer renderer;
        CHECK(renderer.Initialize(960, 540, true, nullptr, RHIBackendPreference::Metal3));

        // Frame 1: first displayed surface via full indexed stream + async meshlet enqueued
        FrameMetrics fm1{};
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm1));
        CHECK(fm1.render_ms < 15.0);

        // Collision query DURING async build
        FHitResult hit_during;
        CHECK(world->LineTraceSingleByChannel(hit_during, FVector(-200.0, 1214.0, 300.0), FVector(200.0, 1214.0, 300.0), ECC_WorldStatic));

        auto checkRedLeftGreenRight = [&]() {
            std::vector<uint8_t> rgba;
            int w = 0, h = 0;
            CHECK(renderer.ReadbackRGBA8(rgba, w, h));
            std::vector<uint32_t> picks;
            int pw = 0, ph = 0;
            CHECK(renderer.Device()->ReadbackActorPickIds(picks, pw, ph));
            double lr = 0, lg = 0, rr = 0, rg = 0;
            uint64_t ln = 0, rn = 0;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t pi = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    if (picks[pi] == 0u) continue;
                    if (x < w / 2) {
                        lr += rgba[pi * 4u + 0u];
                        lg += rgba[pi * 4u + 1u];
                        ln++;
                    } else {
                        rr += rgba[pi * 4u + 0u];
                        rg += rgba[pi * 4u + 1u];
                        rn++;
                    }
                }
            }
            CHECK(ln > 10000u && rn > 10000u);
            CHECK((lr / ln) > (lg / ln) + 35.0);
            CHECK((rg / rn) > (rr / rn) + 35.0);
        };
        checkRedLeftGreenRight();

        // Wait for async build -> transition to prepared meshlet version (deduplicated: 1 build for 2 shared instances!)
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm1));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm1));
        CHECK(renderer.Device()->HasMeshletMesh(shared_sm->ObjectId));
        CHECK_EQ(renderer.PublishedAsyncMeshletCount(), 1u);
        CHECK(renderer.Device()->LastGpuDrivenStats().meshlet_indirect_dispatches >= 2u);
        checkRedLeftGreenRight();

        // Collision query AFTER meshlet transition
        FHitResult hit_after;
        CHECK(world->LineTraceSingleByChannel(hit_after, FVector(-200.0, 1000.0, 300.0), FVector(200.0, 1000.0, 300.0), ECC_WorldStatic));

        // Eviction: evict shared_sm, verify re-entry renders immediately & re-prepares cleanly!
        renderer.EvictMesh(shared_sm->ObjectId);
        CHECK(!renderer.Device()->HasMeshletMesh(shared_sm->ObjectId));
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm1));
        checkRedLeftGreenRight(); // Immediate full surface via indexed re-upload
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm1));
        CHECK(renderer.Device()->HasMeshletMesh(shared_sm->ObjectId));
        checkRedLeftGreenRight();

        // World reload + in-flight cancellation: create fresh unprepared dense meshes in a new world,
        // enqueue async builds on Frame 1, then immediately switch to another world / cancel in flight!
        ScopedDdcDir cancel_ddc("issue103_cancel");
        auto world_a = std::make_unique<UWorld>();
        AddNeutralSun(world_a.get());
        ConfigureCleanCamera(world_a.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);
        std::vector<Uuid7> cancelled_ids;
        for (int k = 0; k < 4; ++k) {
            const GridMeshData gk = BuildPlanarPanelGrid(257, 20.0f + static_cast<float>(k) * 15.0f);
            auto* smk = NewObject<UStaticMesh>(world_a.get(), FName(("CancelMesh_" + std::to_string(k)).c_str()));
            smk->RenderData->LODResources.SetNum(1);
            auto& lk = smk->RenderData->LODResources[0];
            for (const auto& p : gk.positions) lk.Positions.Add(p);
            for (const auto& n : gk.normals) lk.Normals.Add(n);
            for (const auto& uv : gk.uvs) lk.UVs.Add(uv);
            for (uint32_t ii : gk.indices) lk.Indices.Add(ii);
            lk.CachedVertexCount = static_cast<uint32>(lk.Positions.Num());
            lk.CachedIndexCount  = static_cast<uint32>(lk.Indices.Num());
            smk->RenderData->Bounds = FBox(FVector(-5.0, -85.0, -75.0), FVector(5.0, 85.0, 140.0));
            cancelled_ids.push_back(smk->ObjectId);

            AActor* ak = world_a->SpawnActor<AActor>();
            auto* ck = NewObject<UStaticMeshComponent>(ak, TEXT("CancelComp"));
            ck->SetStaticMesh(smk);
            ck->SetMaterial(0, mat_red);
            ck->RegisterComponent();
            ak->RootComponent = ck;
            ak->SetActorLocation(FVector(0.0, 950.0 + static_cast<double>(k) * 100.0, 300.0));
        }
        const uint64_t cancel_before = renderer.CancelledAsyncMeshletCount();
        CHECK(renderer.RenderWorld(world_a.get(), nullptr, nullptr, fm1));
        // Immediately reload into a brand-new empty World B while World A's 4 jobs are in flight/queued
        auto world_b = std::make_unique<UWorld>();
        AddNeutralSun(world_b.get());
        ConfigureCleanCamera(world_b.get(), FVector(-660.0, 1107.0, 335.0), FVector(0.0, 1107.0, 335.0), 44.0f);
        CHECK(renderer.RenderWorld(world_b.get(), nullptr, nullptr, fm1));
        renderer.WaitForAsyncMeshlets();
        CHECK(renderer.RenderWorld(world_b.get(), nullptr, nullptr, fm1));
        CHECK(renderer.CancelledAsyncMeshletCount() > cancel_before);
        for (const Uuid7& cid : cancelled_ids) {
            CHECK(!renderer.Device()->HasMeshletMesh(cid));
        }

        renderer.Shutdown();
    }
#endif
}
