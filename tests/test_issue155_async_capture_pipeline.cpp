#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/mcp_server.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/texture_decode.h"
#include "ooo/vio_capture.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

static TSharedPtr<FJsonObject> ParseObj155(const std::string& s) {
    TSharedPtr<FJsonObject> o;
    auto r = TJsonReaderFactory<>::Create(FString(s));
    FJsonSerializer::Deserialize(r, o);
    return o;
}

static TSharedPtr<FJsonObject> CallMcp155(McpServer& srv, int& req_id,
                                          const std::string& name,
                                          const std::string& args_json,
                                          bool* out_is_error = nullptr,
                                          bool* out_has_image = nullptr,
                                          std::string* out_image_b64 = nullptr) {
    const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(++req_id) +
                            ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                            "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    auto root = ParseObj155(resp);
    if (!root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res_ptr = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res_ptr) || !res_ptr || !res_ptr->IsValid()) return nullptr;
    auto res = *res_ptr;
    bool is_err = false;
    res->TryGetBoolField(TEXT("isError"), is_err);
    if (out_is_error) *out_is_error = is_err;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!res->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    if (out_has_image) *out_has_image = false;
    if (out_image_b64) out_image_b64->clear();
    for (const auto& item : *content) {
        if (item.IsValid() && item->Type == EJson::Object) {
            FString tp;
            if (item->AsObject()->TryGetStringField(TEXT("type"), tp) && tp == TEXT("image")) {
                FString data;
                if (item->AsObject()->TryGetStringField(TEXT("data"), data) && data.Len() > 16) {
                    if (out_has_image) *out_has_image = true;
                    if (out_image_b64) *out_image_b64 = data.Std();
                }
            }
        }
    }
    FString txt;
    (*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt);
    return ParseObj155(txt.Std());
}

static bool ReadAllBytes155(const std::string& path, std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize sz = in.tellg();
    if (sz < 0) return false;
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz == 0) return true;
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

static bool LoadPngRgba155(const std::string& path, int& out_w, int& out_h, std::vector<uint8_t>& out_rgba) {
    std::vector<uint8_t> bytes;
    if (!ReadAllBytes155(path, bytes) || bytes.empty()) return false;
    return DecodePngToRGBA8(bytes.data(), bytes.size(), out_w, out_h, out_rgba);
}

static uint64_t HashBytesFnv1a64(const uint8_t* data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static UStaticMesh* BuildSphereMesh96x48(UObject* outer, float radius_cm) {
    constexpr int kMeridians = 96;
    constexpr int kRings = 48;
    UStaticMesh* mesh = NewObject<UStaticMesh>(outer, TEXT("Issue155Sphere96x48"));
    FStaticMeshRenderData* rd = mesh->GetRenderData();
    rd->LODResources.SetNum(1);
    auto& lod = rd->LODResources[0];

    const int vert_count = (kRings + 1) * (kMeridians + 1);
    lod.Positions.Reserve(vert_count);
    lod.Normals.Reserve(vert_count);
    lod.UVs.Reserve(vert_count);

    for (int r = 0; r <= kRings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(kRings);
        const float phi = v * 3.14159265359f;
        const float sp = std::sin(phi);
        const float cp = std::cos(phi);
        for (int m = 0; m <= kMeridians; ++m) {
            const float u = static_cast<float>(m) / static_cast<float>(kMeridians);
            const float theta = u * 6.28318530718f;
            const float nx = sp * std::cos(theta);
            const float ny = sp * std::sin(theta);
            const float nz = cp;
            lod.Positions.Add(FVector3f(nx * radius_cm, ny * radius_cm, nz * radius_cm));
            lod.Normals.Add(FVector3f(nx, ny, nz));
            lod.UVs.Add(FVector2f(u, v));
        }
    }
    lod.Indices.Reserve(kRings * kMeridians * 6);
    for (int r = 0; r < kRings; ++r) {
        for (int m = 0; m < kMeridians; ++m) {
            const uint32 i0 = static_cast<uint32>(r * (kMeridians + 1) + m);
            const uint32 i1 = i0 + 1u;
            const uint32 i2 = i0 + static_cast<uint32>(kMeridians + 1);
            const uint32 i3 = i2 + 1u;
            lod.Indices.Add(i0); lod.Indices.Add(i2); lod.Indices.Add(i1);
            lod.Indices.Add(i1); lod.Indices.Add(i2); lod.Indices.Add(i3);
        }
    }
    rd->Bounds = FBox(FVector(-radius_cm, -radius_cm, -radius_cm), FVector(radius_cm, radius_cm, radius_cm));
    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, static_cast<uint32>(lod.Positions.Num()));
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    mesh->GeometryRevision = 1u;
    return mesh;
}

// Configures the exact Issue #155 1-draw sphere scene (96 meridians x 48 rings, 1 directional light,
// fixed camera, r.VioTAA=0, r.AutoExposure=0, r.RayTracing=0).
static std::string SetupIssue155SingleDrawSphereScene(McpServer& srv, int& req_id) {
    UWorld* world = srv.World();
    // Hide all pre-existing static mesh actors (e.g. default ground plane) so scene has exactly 1 draw call
    int dir_lights_seen = 0;
    for (AActor* a : world->Actors) {
        if (!a || !IsValid(a)) continue;
        bool has_mesh = false;
        bool has_dir_light = false;
        for (UActorComponent* c : a->OwnedComponents) {
            if (Cast<UStaticMeshComponent>(c)) has_mesh = true;
            if (Cast<UDirectionalLightComponent>(c)) has_dir_light = true;
        }
        if (has_mesh) {
            a->SetActorHiddenInGame(true);
            for (UActorComponent* c : a->OwnedComponents) {
                if (auto* sc = Cast<USceneComponent>(c)) sc->SetVisibility(false, true);
            }
        }
        if (has_dir_light) {
            ++dir_lights_seen;
            if (dir_lights_seen > 1) {
                a->SetActorHiddenInGame(true);
            }
        }
    }

    // Deterministic capture CVars (disable temporal/async-feedback/atomic-order passes for bit-exact memcmp==0 parity)
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.VioTAA","int_val":0})");
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.AutoExposure","int_val":0})");
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":0})");
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.VioMeshlet","int_val":0})");
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.Shadow.Virtual","int_val":0})");
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.VolumetricClouds","int_val":0})");

    // Spawn the single 96x48 sphere actor
    AActor* sphere = world->SpawnActor<AActor>();
    UStaticMeshComponent* smc = NewObject<UStaticMeshComponent>(sphere, TEXT("Issue155SphereMesh"));
    UStaticMesh* sphere_mesh = BuildSphereMesh96x48(world, 95.0f);
    smc->SetStaticMesh(sphere_mesh);
    UMaterial* mat = NewObject<UMaterial>(world, TEXT("Issue155SphereMat"));
    mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.8f, 0.3f, 0.2f, 1.0f));
    mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.35f);
    mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.15f);
    smc->SetMaterial(0, mat);
    smc->RegisterComponent();
    sphere->RootComponent = smc;
    sphere->SetActorLocation(FVector(0.0, 0.0, 120.0));

    // Fixed camera framed squarely on the sphere
    CallMcp155(srv, req_id, "camera_set_view",
               R"({"location":[-320,0,130],"look_at":[0,0,120],"fov":55.0})");
    return sphere->ObjectId.ToString();
}

static void SetSphereMaterialForStep(McpServer& srv, int& req_id, const std::string& sphere_id, int step) {
    const double t = static_cast<double>(step % 30) / 29.0;
    const double r = 0.12 + 0.80 * t;
    const double g = 0.88 - 0.72 * t;
    const double b = 0.18 + 0.70 * std::fabs(std::sin(static_cast<double>(step) * 0.41));
    const double rough = 0.12 + 0.75 * std::fabs(std::cos(static_cast<double>(step) * 0.27));
    const double metal = 0.05 + 0.85 * t;
    std::ostringstream args;
    args.imbue(std::locale::classic());
    args << "{\"actor_id\":\"" << sphere_id
         << "\",\"base_color\":[" << r << "," << g << "," << b
         << "],\"roughness\":" << rough << ",\"metallic\":" << metal << "}";
    CallMcp155(srv, req_id, "actor_set_property", args.str());
}

static std::string JsonEscapePath(const std::string& p) {
    return Telemetry::EscapeJson(p);
}

struct ScopedCvarRestore155 {
    struct Entry {
        FString name;
        int32 prev_int = 1;
        bool existed = false;
    };
    std::vector<Entry> entries;

    ScopedCvarRestore155() {
        const char* names[] = {"r.VioTAA", "r.AutoExposure", "r.RayTracing", "r.Shadow.Virtual", "r.VioMeshlet", "r.VolumetricClouds"};
        for (const char* n : names) {
            Entry e{};
            e.name = FString(n);
            if (IConsoleVariable* cv = IConsoleManager::Get().FindConsoleVariable(*e.name)) {
                e.prev_int = cv->GetInt();
                e.existed = true;
            }
            entries.push_back(e);
        }
    }
    ~ScopedCvarRestore155() {
        for (const auto& e : entries) {
            if (e.existed) {
                if (IConsoleVariable* cv = IConsoleManager::Get().FindConsoleVariable(*e.name)) {
                    cv->Set(e.prev_int);
                }
            }
        }
    }
};

struct ScopedTempDir155 {
    fs::path path;
    explicit ScopedTempDir155(const std::string& tag) {
        std::error_code ec;
        path = fs::temp_directory_path(ec) / ("ooo_issue155_" + tag + "_" + Uuid7::New().ToString());
        fs::create_directories(path, ec);
    }
    ~ScopedTempDir155() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

} // namespace

// ============================================================================
// 1. Sync vs Async 1-Draw Sphere (96x48), Per-Stage Timings, Parity & Throughput
// ============================================================================
OOO_TEST(Issue155_SyncVsAsync_1DrawSphere_ParityTimingsAndThroughput_Metal) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue155_SyncVsAsync_1DrawSphere_ParityTimingsAndThroughput_Metal");

    ScopedCvarRestore155 cvar_guard;
    ScopedTempDir155 tmp("sync_vs_async");
    McpServer srv;
    McpServerConfig cfg{};
    cfg.width = 960;
    cfg.height = 540;
    cfg.headless = true;
    cfg.require_initialize = false;
    cfg.rhi_backend = ooo_test::PlatformTestBackendPref();
    CHECK(srv.Initialize(cfg));
    CHECK(srv.GetRenderer() != nullptr && srv.GetRenderer()->Device() != nullptr);

    int req_id = 0;
    const std::string sphere_id = SetupIssue155SingleDrawSphereScene(srv, req_id);

    const std::pair<int, int> kResolutions[2] = {{960, 540}, {1920, 1080}};
    constexpr int kNumFrames = 30;
    constexpr double kDt = 1.0 / 30.0;

    for (const auto& [w, h] : kResolutions) {
        // Warm up pipelines and render targets at this resolution
        {
            const std::string warm_path = (tmp.path / ("warm_" + std::to_string(w) + ".rgba")).string();
            auto warm = CallMcp155(srv, req_id, "render_frame_and_capture",
                                   "{\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                                   ",\"format\":\"raw_rgba8\",\"output_path\":\"" + JsonEscapePath(warm_path) + "\"}");
            CHECK(warm.IsValid());
            double dc = 0.0;
            CHECK(warm->TryGetNumberField(TEXT("draw_calls"), dc));
            CHECK_EQ(static_cast<int>(dc), 1);
        }

        // ---- (a) Synchronous PNG via render_frame_and_capture ----
        srv.World()->TimeSeconds = 0.0;
        std::vector<std::vector<uint8_t>> sync_pixels(kNumFrames);
        std::vector<uint64_t> sync_hashes;
        std::unordered_set<uint64_t> unique_hashes;
        std::vector<double> sync_wall_ms, sync_total_ms, sync_submit_ms, sync_wait_ms, sync_rb_ms, sync_enc_ms, sync_wr_ms;
        uint64_t prev_frame_id = 0u;
        uint64_t prev_tick_id = srv.World()->TickCount;

        for (int i = 0; i < kNumFrames; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            auto tick_res = CallMcp155(srv, req_id, "world_tick",
                                       "{\"dt\":" + std::to_string(kDt) + ",\"steps\":1}");
            CHECK(tick_res.IsValid());
            double tick_id_from_tick = 0.0;
            CHECK(tick_res->TryGetNumberField(TEXT("tick_id"), tick_id_from_tick));
            CHECK_EQ(static_cast<uint64_t>(tick_id_from_tick), prev_tick_id + 1u);
            prev_tick_id = static_cast<uint64_t>(tick_id_from_tick);

            const std::string p = (tmp.path / ("sync_" + std::to_string(w) + "_" + std::to_string(i) + ".png")).string();
            const bool ask_b64 = (i == 0);
            bool has_img = false;
            const double t0 = FPlatformTime::Seconds();
            auto cap = CallMcp155(srv, req_id, "render_frame_and_capture",
                                  "{\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                                  ",\"format\":\"png\",\"compression_level\":1" +
                                  (ask_b64 ? ",\"return_base64\":true" : "") +
                                  ",\"output_path\":\"" + JsonEscapePath(p) + "\"}",
                                  nullptr, &has_img);
            const double wall_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
            CHECK(cap.IsValid());
            if (ask_b64) CHECK(has_img);

            double f_id = 0, t_id = 0, sub = 0, wt = 0, rb = 0, enc = 0, wr = 0, tot = 0, rfps = 0, cfps = 0, bw = 0, dc = 0;
            CHECK(cap->TryGetNumberField(TEXT("frame_id"), f_id));
            CHECK(cap->TryGetNumberField(TEXT("tick_id"), t_id));
            CHECK(cap->TryGetNumberField(TEXT("submit_ms"), sub));
            CHECK(cap->TryGetNumberField(TEXT("wait_ms"), wt));
            CHECK(cap->TryGetNumberField(TEXT("readback_ms"), rb));
            CHECK(cap->TryGetNumberField(TEXT("encode_ms"), enc));
            CHECK(cap->TryGetNumberField(TEXT("write_ms"), wr));
            CHECK(cap->TryGetNumberField(TEXT("total_ms"), tot));
            CHECK(cap->TryGetNumberField(TEXT("render_fps"), rfps));
            CHECK(cap->TryGetNumberField(TEXT("capture_fps"), cfps));
            CHECK(cap->TryGetNumberField(TEXT("bytes_written"), bw));
            CHECK(cap->TryGetNumberField(TEXT("draw_calls"), dc));

            CHECK_EQ(static_cast<int>(dc), 1);
            CHECK(static_cast<uint64_t>(f_id) > prev_frame_id);
            prev_frame_id = static_cast<uint64_t>(f_id);
            CHECK_EQ(static_cast<uint64_t>(t_id), prev_tick_id);
            CHECK(bw > 100.0);
            CHECK(sub >= 0.0 && wt >= 0.0 && rb >= 0.0 && enc > 0.0 && wr >= 0.0 && tot > 0.0);
            CHECK(rfps > 0.0 && cfps > 0.0);

            // No hidden export cost: stage sum matches total_ms, and total_ms tracks wall-clock!
            const double stage_sum = sub + wt + rb + enc + wr;
            CHECK(stage_sum <= tot + 1.5);
            if (!ask_b64) {
                CHECK(tot >= stage_sum * 0.80);
                CHECK(tot >= wall_ms * 0.50);
                CHECK(tot <= wall_ms + 2.0);
                sync_wall_ms.push_back(wall_ms);
                sync_total_ms.push_back(tot);
                sync_submit_ms.push_back(sub);
                sync_wait_ms.push_back(wt);
                sync_rb_ms.push_back(rb);
                sync_enc_ms.push_back(enc);
                sync_wr_ms.push_back(wr);
            }

            int dw = 0, dh = 0;
            CHECK(LoadPngRgba155(p, dw, dh, sync_pixels[i]));
            CHECK_EQ(dw, w);
            CHECK_EQ(dh, h);
            const uint64_t h64 = HashBytesFnv1a64(sync_pixels[i].data(), sync_pixels[i].size());
            sync_hashes.push_back(h64);
            unique_hashes.insert(h64);
        }
        CHECK_EQ(unique_hashes.size(), static_cast<size_t>(kNumFrames));

        // ---- (b) Async PNG sequence via capture_sequence ----
        srv.World()->TimeSeconds = 0.0;
        const std::string async_png_dir = (tmp.path / ("async_png_" + std::to_string(w))).string();
        auto st_png = CallMcp155(srv, req_id, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"png\",\"compression_level\":1,"
                                 "\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,"
                                 "\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                                 ",\"output_dir\":\"" + JsonEscapePath(async_png_dir) + "\"}");
        CHECK(st_png.IsValid());
        std::vector<uint64_t> async_png_expected_ticks(kNumFrames);
        const double t_apng0 = FPlatformTime::Seconds();
        for (int i = 0; i < kNumFrames; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            auto cap = CallMcp155(srv, req_id, "capture_sequence",
                                  "{\"action\":\"capture\",\"advance_ticks\":1,\"dt\":" + std::to_string(kDt) + "}");
            CHECK(cap.IsValid());
            double sidx = -1, tid = 0;
            CHECK(cap->TryGetNumberField(TEXT("seq_index"), sidx));
            CHECK(cap->TryGetNumberField(TEXT("tick_id"), tid));
            CHECK_EQ(static_cast<int>(sidx), i);
            async_png_expected_ticks[i] = static_cast<uint64_t>(tid);
        }
        auto fin_png = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        const double async_png_wall_ms = (FPlatformTime::Seconds() - t_apng0) * 1000.0;
        CHECK(fin_png.IsValid());
        bool fin_ok = false;
        double sub_n = 0, comp_n = 0, fail_n = 0, canc_n = 0, peak_stg = 0, peak_eq = 0, apng_rfps = 0, apng_efps = 0;
        CHECK(fin_png->TryGetBoolField(TEXT("ok"), fin_ok) && fin_ok);
        CHECK(fin_png->TryGetNumberField(TEXT("submitted_frames"), sub_n) && static_cast<int>(sub_n) == kNumFrames);
        CHECK(fin_png->TryGetNumberField(TEXT("completed_frames"), comp_n) && static_cast<int>(comp_n) == kNumFrames);
        CHECK(fin_png->TryGetNumberField(TEXT("failed_frames"), fail_n) && static_cast<int>(fail_n) == 0);
        CHECK(fin_png->TryGetNumberField(TEXT("cancelled_frames"), canc_n) && static_cast<int>(canc_n) == 0);
        CHECK(fin_png->TryGetNumberField(TEXT("peak_staging_in_flight"), peak_stg) && static_cast<int>(peak_stg) <= 4);
        CHECK(fin_png->TryGetNumberField(TEXT("peak_encode_queue_depth"), peak_eq) && static_cast<int>(peak_eq) <= 4);
        CHECK(fin_png->TryGetNumberField(TEXT("render_fps"), apng_rfps) && apng_rfps > 0.0);
        CHECK(fin_png->TryGetNumberField(TEXT("end_to_end_fps"), apng_efps) && apng_efps > 0.0);

        const TArray<TSharedPtr<FJsonValue>>* frames_arr = nullptr;
        CHECK(fin_png->TryGetArrayField(TEXT("frames"), frames_arr) && frames_arr && frames_arr->Num() == kNumFrames);
        for (int i = 0; i < kNumFrames; ++i) {
            auto fo = (*frames_arr)[i]->AsObject();
            double fseq = -1, ftick = 0;
            FString fpath;
            CHECK(fo->TryGetNumberField(TEXT("seq_index"), fseq) && static_cast<int>(fseq) == i);
            CHECK(fo->TryGetNumberField(TEXT("tick_id"), ftick) && static_cast<uint64_t>(ftick) == async_png_expected_ticks[i]);
            CHECK(fo->TryGetStringField(TEXT("output_path"), fpath));
            int dw = 0, dh = 0;
            std::vector<uint8_t> dec;
            CHECK(LoadPngRgba155(fpath.Std(), dw, dh, dec));
            CHECK_EQ(dw, w);
            CHECK_EQ(dh, h);
            CHECK_EQ(dec.size(), sync_pixels[i].size());
            CHECK_EQ(std::memcmp(dec.data(), sync_pixels[i].data(), dec.size()), 0);
        }

        // ---- (c) Async raw_framed lossless local stream ----
        srv.World()->TimeSeconds = 0.0;
        const std::string framed_path = (tmp.path / ("stream_" + std::to_string(w) + ".oooraw")).string();
        auto st_fr = CallMcp155(srv, req_id, "capture_sequence",
                                "{\"action\":\"start\",\"format\":\"raw_framed\","
                                "\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,"
                                "\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                                ",\"stream_path\":\"" + JsonEscapePath(framed_path) + "\"}");
        CHECK(st_fr.IsValid());
        std::vector<uint64_t> framed_ticks(kNumFrames);
        const double t_fr0 = FPlatformTime::Seconds();
        for (int i = 0; i < kNumFrames; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            auto cap = CallMcp155(srv, req_id, "capture_sequence",
                                  "{\"action\":\"capture\",\"advance_ticks\":1,\"dt\":" + std::to_string(kDt) + "}");
            CHECK(cap.IsValid());
            double tid = 0;
            CHECK(cap->TryGetNumberField(TEXT("tick_id"), tid));
            framed_ticks[i] = static_cast<uint64_t>(tid);
        }
        auto fin_fr = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        const double framed_wall_ms = (FPlatformTime::Seconds() - t_fr0) * 1000.0;
        CHECK(fin_fr.IsValid());
        bool fr_ok = false;
        double fr_rfps = 0, fr_efps = 0;
        CHECK(fin_fr->TryGetBoolField(TEXT("ok"), fr_ok) && fr_ok);
        CHECK(fin_fr->TryGetNumberField(TEXT("render_fps"), fr_rfps));
        CHECK(fin_fr->TryGetNumberField(TEXT("end_to_end_fps"), fr_efps));

        std::vector<FVioRawFramedReadFrame> read_frames;
        std::string rerr;
        CHECK(ReadRawFramedStreamFile(framed_path, read_frames, &rerr));
        CHECK_EQ(read_frames.size(), static_cast<size_t>(kNumFrames));
        for (int i = 0; i < kNumFrames; ++i) {
            CHECK_EQ(read_frames[i].header.seq_index, static_cast<uint32_t>(i));
            CHECK_EQ(static_cast<int>(read_frames[i].header.width), w);
            CHECK_EQ(static_cast<int>(read_frames[i].header.height), h);
            CHECK_EQ(read_frames[i].header.tick_id, framed_ticks[i]);
            CHECK_EQ(read_frames[i].rgba8.size(), sync_pixels[i].size());
            CHECK_EQ(std::memcmp(read_frames[i].rgba8.data(), sync_pixels[i].data(), sync_pixels[i].size()), 0);
        }

        // ---- (d) Async raw_rgba8 continuous stream ----
        srv.World()->TimeSeconds = 0.0;
        const std::string raw_stream_path = (tmp.path / ("stream_" + std::to_string(w) + ".rgba")).string();
        auto st_raw = CallMcp155(srv, req_id, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"raw_rgba8\","
                                 "\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,"
                                 "\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                                 ",\"stream_path\":\"" + JsonEscapePath(raw_stream_path) + "\"}");
        CHECK(st_raw.IsValid());
        const double t_raw0 = FPlatformTime::Seconds();
        for (int i = 0; i < kNumFrames; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            auto cap = CallMcp155(srv, req_id, "capture_sequence",
                                  "{\"action\":\"capture\",\"advance_ticks\":1,\"dt\":" + std::to_string(kDt) + "}");
            CHECK(cap.IsValid());
        }
        auto fin_raw = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        const double raw_wall_ms = (FPlatformTime::Seconds() - t_raw0) * 1000.0;
        CHECK(fin_raw.IsValid());
        bool raw_ok = false;
        CHECK(fin_raw->TryGetBoolField(TEXT("ok"), raw_ok) && raw_ok);

        std::vector<uint8_t> raw_blob;
        CHECK(ReadAllBytes155(raw_stream_path, raw_blob));
        const size_t frame_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
        CHECK_EQ(raw_blob.size(), frame_bytes * static_cast<size_t>(kNumFrames));
        for (int i = 0; i < kNumFrames; ++i) {
            CHECK_EQ(std::memcmp(raw_blob.data() + static_cast<size_t>(i) * frame_bytes,
                                 sync_pixels[i].data(), frame_bytes), 0);
        }

        const auto st_wall = ComputeCaptureTimingStats(sync_wall_ms);
        const auto st_tot  = ComputeCaptureTimingStats(sync_total_ms);
        const auto st_sub  = ComputeCaptureTimingStats(sync_submit_ms);
        const auto st_wt   = ComputeCaptureTimingStats(sync_wait_ms);
        const auto st_rb   = ComputeCaptureTimingStats(sync_rb_ms);
        const auto st_enc  = ComputeCaptureTimingStats(sync_enc_ms);
        const auto st_wr   = ComputeCaptureTimingStats(sync_wr_ms);

        std::printf("  [Issue155 %dx%d] Sync PNG: total p50=%.2f ms p95=%.2f ms (wall p50=%.2f) "
                    "[sub=%.2f wait=%.2f rb=%.2f enc=%.2f wr=%.2f] | "
                    "Async PNG: %.2f ms/f (render_fps=%.1f, end_to_end_fps=%.1f) | "
                    "Async raw_framed: %.2f ms/f (render_fps=%.1f, end_to_end_fps=%.1f) | "
                    "Async raw_rgba8: %.2f ms/f | 30/30 bit-exact parity!\n",
                    w, h,
                    st_tot.p50_ms, st_tot.p95_ms, st_wall.p50_ms,
                    st_sub.p50_ms, st_wt.p50_ms, st_rb.p50_ms, st_enc.p50_ms, st_wr.p50_ms,
                    async_png_wall_ms / kNumFrames, apng_rfps, apng_efps,
                    framed_wall_ms / kNumFrames, fr_rfps, fr_efps,
                    raw_wall_ms / kNumFrames);
    }

    srv.Shutdown();
}

// ============================================================================
// 2. Mid-Sequence Resolution Changes & Odd Row Widths (NEON + Staging Ring)
// ============================================================================
OOO_TEST(Issue155_ResolutionChangesAndOddRowWidths_ExactParity_Metal) {
    // First unit-test NEON BGRA->RGBA row converter across odd & edge widths (out-of-place & in-place)
    {
        const int widths[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 321, 639, 1919};
        for (int w : widths) {
            std::vector<uint8_t> src(static_cast<size_t>(w) * 4u);
            std::vector<uint8_t> ref(static_cast<size_t>(w) * 4u);
            for (int x = 0; x < w; ++x) {
                src[x * 4 + 0] = static_cast<uint8_t>((x * 13 + 7) & 0xFF);
                src[x * 4 + 1] = static_cast<uint8_t>((x * 29 + 3) & 0xFF);
                src[x * 4 + 2] = static_cast<uint8_t>((x * 47 + 11) & 0xFF);
                src[x * 4 + 3] = static_cast<uint8_t>((x * 5 + 200) & 0xFF);
                ref[x * 4 + 0] = src[x * 4 + 2];
                ref[x * 4 + 1] = src[x * 4 + 1];
                ref[x * 4 + 2] = src[x * 4 + 0];
                ref[x * 4 + 3] = src[x * 4 + 3];
            }
            std::vector<uint8_t> out(static_cast<size_t>(w) * 4u, 0xCCu);
            ConvertBgraToRgbaRow(src.data(), out.data(), w);
            CHECK_EQ(std::memcmp(out.data(), ref.data(), ref.size()), 0);
            // In-place test
            std::vector<uint8_t> inplace = src;
            ConvertBgraToRgbaRow(inplace.data(), inplace.data(), w);
            CHECK_EQ(std::memcmp(inplace.data(), ref.data(), ref.size()), 0);
        }
    }

    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue155_ResolutionChangesAndOddRowWidths_ExactParity_Metal");

    ScopedCvarRestore155 cvar_guard;
    ScopedTempDir155 tmp("odd_widths");
    McpServer srv;
    McpServerConfig cfg{};
    cfg.width = 960;
    cfg.height = 540;
    cfg.headless = true;
    cfg.require_initialize = false;
    cfg.rhi_backend = ooo_test::PlatformTestBackendPref();
    CHECK(srv.Initialize(cfg));

    int req_id = 0;
    const std::string sphere_id = SetupIssue155SingleDrawSphereScene(srv, req_id);
    // Disable demand-driven VSM page-feedback streaming across sudden per-frame resolution jumps
    // so every single resolution renders deterministically on frame 1 without prior-frame feedback lag.
    CallMcp155(srv, req_id, "console_set_cvar", R"({"name":"r.Shadow.Virtual","int_val":0})");

    const std::vector<std::pair<int, int>> kMixedRes = {
        {960, 540}, {1920, 1080}, {321, 181}, {639, 359}, {1919, 1079}, {17, 13}
    };

    // Synchronous ground truth for each resolution (warm up async meshlet builder first!)
    {
        const std::string wp = (tmp.path / "mix_warm.rgba").string();
        CHECK(CallMcp155(srv, req_id, "render_frame_and_capture",
                         "{\"width\":960,\"height\":540,\"format\":\"raw_rgba8\",\"output_path\":\"" + JsonEscapePath(wp) + "\"}").IsValid());
        srv.GetRenderer()->WaitForAsyncMeshlets();
    }
    srv.World()->TimeSeconds = 0.0;
    std::vector<std::vector<uint8_t>> sync_ref(kMixedRes.size());
    for (size_t i = 0; i < kMixedRes.size(); ++i) {
        const auto [w, h] = kMixedRes[i];
        SetSphereMaterialForStep(srv, req_id, sphere_id, static_cast<int>(i * 3));
        const std::string sp = (tmp.path / ("sync_mix_" + std::to_string(i) + ".png")).string();
        auto r = CallMcp155(srv, req_id, "render_frame_and_capture",
                            "{\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                            ",\"output_path\":\"" + JsonEscapePath(sp) + "\"}");
        CHECK(r.IsValid());
        int dw = 0, dh = 0;
        CHECK(LoadPngRgba155(sp, dw, dh, sync_ref[i]));
        CHECK_EQ(dw, w);
        CHECK_EQ(dh, h);
    }

    // Async PNG sequence across all 6 mixed resolutions (including odd widths)
    srv.World()->TimeSeconds = 0.0;
    const std::string apng_dir = (tmp.path / "mixed_png").string();
    CHECK(CallMcp155(srv, req_id, "capture_sequence",
                     "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,"
                     "\"output_dir\":\"" + JsonEscapePath(apng_dir) + "\"}").IsValid());
    for (size_t i = 0; i < kMixedRes.size(); ++i) {
        const auto [w, h] = kMixedRes[i];
        SetSphereMaterialForStep(srv, req_id, sphere_id, static_cast<int>(i * 3));
        auto c = CallMcp155(srv, req_id, "capture_sequence",
                            "{\"action\":\"capture\",\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) + "}");
        CHECK(c.IsValid());
    }
    auto fin_png = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
    CHECK(fin_png.IsValid());
    bool ok_png = false;
    CHECK(fin_png->TryGetBoolField(TEXT("ok"), ok_png) && ok_png);
    const TArray<TSharedPtr<FJsonValue>>* frames = nullptr;
    CHECK(fin_png->TryGetArrayField(TEXT("frames"), frames) && frames && frames->Num() == static_cast<int32>(kMixedRes.size()));
    for (size_t i = 0; i < kMixedRes.size(); ++i) {
        FString fpath;
        CHECK((*frames)[static_cast<int32>(i)]->AsObject()->TryGetStringField(TEXT("output_path"), fpath));
        int dw = 0, dh = 0;
        std::vector<uint8_t> dec;
        CHECK(LoadPngRgba155(fpath.Std(), dw, dh, dec));
        CHECK_EQ(dw, kMixedRes[i].first);
        CHECK_EQ(dh, kMixedRes[i].second);
        CHECK_EQ(dec.size(), sync_ref[i].size());
        CHECK_EQ(std::memcmp(dec.data(), sync_ref[i].data(), dec.size()), 0);
    }

    // Async raw_framed stream across all 6 mixed resolutions (seamless mid-stream resolution changes + CRC32!)
    srv.World()->TimeSeconds = 0.0;
    const std::string framed_path = (tmp.path / "mixed_stream.oooraw").string();
    CHECK(CallMcp155(srv, req_id, "capture_sequence",
                     "{\"action\":\"start\",\"format\":\"raw_framed\",\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,"
                     "\"stream_path\":\"" + JsonEscapePath(framed_path) + "\"}").IsValid());
    for (size_t i = 0; i < kMixedRes.size(); ++i) {
        const auto [w, h] = kMixedRes[i];
        SetSphereMaterialForStep(srv, req_id, sphere_id, static_cast<int>(i * 3));
        auto c = CallMcp155(srv, req_id, "capture_sequence",
                            "{\"action\":\"capture\",\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) + "}");
        CHECK(c.IsValid());
    }
    auto fin_fr = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
    CHECK(fin_fr.IsValid());
    bool ok_fr = false;
    CHECK(fin_fr->TryGetBoolField(TEXT("ok"), ok_fr) && ok_fr);

    std::vector<FVioRawFramedReadFrame> rf;
    std::string rerr;
    CHECK(ReadRawFramedStreamFile(framed_path, rf, &rerr));
    CHECK_EQ(rf.size(), kMixedRes.size());
    for (size_t i = 0; i < kMixedRes.size(); ++i) {
        CHECK_EQ(rf[i].header.seq_index, static_cast<uint32_t>(i));
        CHECK_EQ(static_cast<int>(rf[i].header.width), kMixedRes[i].first);
        CHECK_EQ(static_cast<int>(rf[i].header.height), kMixedRes[i].second);
        CHECK_EQ(rf[i].rgba8.size(), sync_ref[i].size());
        CHECK_EQ(std::memcmp(rf[i].rgba8.data(), sync_ref[i].data(), sync_ref[i].size()), 0);
    }

    srv.Shutdown();
}

// ============================================================================
// 3. Slow Destination Backpressure, Mid-Flight Cancellation & Failed Writes
// ============================================================================
OOO_TEST(Issue155_SlowDestinationBackpressure_CancelAndFailedWrites_Metal) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue155_SlowDestinationBackpressure_CancelAndFailedWrites_Metal");

    ScopedCvarRestore155 cvar_guard;
    ScopedTempDir155 tmp("bp_cancel_fail");
    McpServer srv;
    McpServerConfig cfg{};
    cfg.width = 320;
    cfg.height = 180;
    cfg.headless = true;
    cfg.require_initialize = false;
    cfg.rhi_backend = ooo_test::PlatformTestBackendPref();
    CHECK(srv.Initialize(cfg));

    int req_id = 0;
    const std::string sphere_id = SetupIssue155SingleDrawSphereScene(srv, req_id);

    // (a) Slow destination backpressure (write_delay_ms=12, max_staging=3, max_encode=3)
    {
        const std::string slow_dir = (tmp.path / "slow_bp").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":3,\"max_encode_queue\":3,"
                         "\"worker_threads\":2,\"write_delay_ms\":12.0,\"width\":320,\"height\":180,"
                         "\"output_dir\":\"" + JsonEscapePath(slow_dir) + "\"}").IsValid());
        constexpr int kFrames = 14;
        for (int i = 0; i < kFrames; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            auto c = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"capture","advance_ticks":1,"dt":0.033333})");
            CHECK(c.IsValid());
        }
        auto fin = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        CHECK(fin.IsValid());
        bool ok = false;
        double bp = 0, pstg = 0, peq = 0, comp = 0, fail = 0;
        CHECK(fin->TryGetBoolField(TEXT("ok"), ok) && ok);
        CHECK(fin->TryGetNumberField(TEXT("backpressure_waits"), bp) && bp > 0.0);
        CHECK(fin->TryGetNumberField(TEXT("peak_staging_in_flight"), pstg) && pstg <= 3.0);
        CHECK(fin->TryGetNumberField(TEXT("peak_encode_queue_depth"), peq) && peq <= 3.0);
        CHECK(fin->TryGetNumberField(TEXT("completed_frames"), comp) && static_cast<int>(comp) == kFrames);
        CHECK(fin->TryGetNumberField(TEXT("failed_frames"), fail) && static_cast<int>(fail) == 0);
        const TArray<TSharedPtr<FJsonValue>>* frames = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("frames"), frames) && frames && frames->Num() == kFrames);
        for (int i = 0; i < kFrames; ++i) {
            FString fpath;
            CHECK((*frames)[i]->AsObject()->TryGetStringField(TEXT("output_path"), fpath));
            int dw = 0, dh = 0;
            std::vector<uint8_t> dec;
            CHECK(LoadPngRgba155(fpath.Std(), dw, dh, dec));
            CHECK_EQ(dw, 320);
            CHECK_EQ(dh, 180);
        }
    }

    // (b) Mid-flight cancellation (20 frames with slow write_delay_ms, cancel immediately)
    {
        const std::string cancel_dir = (tmp.path / "cancel_midflight").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":3,\"max_encode_queue\":3,"
                         "\"worker_threads\":1,\"write_delay_ms\":20.0,\"width\":320,\"height\":180,"
                         "\"output_dir\":\"" + JsonEscapePath(cancel_dir) + "\"}").IsValid());
        constexpr int kSub = 20;
        for (int i = 0; i < kSub; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            CHECK(CallMcp155(srv, req_id, "capture_sequence", R"({"action":"capture","advance_ticks":1})").IsValid());
        }
        auto canc = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"cancel"})");
        CHECK(canc.IsValid());
        bool is_cancelled = false;
        double sub_n = 0, comp_n = 0, canc_n = 0, fail_n = 0;
        CHECK(canc->TryGetBoolField(TEXT("cancelled"), is_cancelled) && is_cancelled);
        CHECK(canc->TryGetNumberField(TEXT("submitted_frames"), sub_n) && static_cast<int>(sub_n) == kSub);
        CHECK(canc->TryGetNumberField(TEXT("completed_frames"), comp_n));
        CHECK(canc->TryGetNumberField(TEXT("cancelled_frames"), canc_n));
        CHECK(canc->TryGetNumberField(TEXT("failed_frames"), fail_n));
        CHECK_EQ(static_cast<int>(comp_n + canc_n + fail_n), kSub);
        CHECK(static_cast<int>(canc_n) > 0);
        const TArray<TSharedPtr<FJsonValue>>* missing = nullptr;
        CHECK(canc->TryGetArrayField(TEXT("missing_frame_indices"), missing) && missing);
        CHECK_EQ(missing->Num(), static_cast<int32>(canc_n + fail_n));
    }

    // (c) Failed writes on frames 2 and 5 of an 8-frame sequence
    {
        const fs::path blocker_file = tmp.path / "not_a_directory_blocker";
        {
            std::ofstream f(blocker_file, std::ios::binary | std::ios::trunc);
            f << "blocker";
        }
        const std::string good_dir = (tmp.path / "partial_fail").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":4,\"max_encode_queue\":4,"
                         "\"worker_threads\":2,\"width\":320,\"height\":180,"
                         "\"output_dir\":\"" + JsonEscapePath(good_dir) + "\"}").IsValid());
        std::vector<uint64_t> expected_fids(8), expected_tids(8);
        std::string bad_path_2 = (blocker_file / "impossible_2.png").string();
        std::string bad_path_5 = (blocker_file / "impossible_5.png").string();
        for (int i = 0; i < 8; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            std::string args = "{\"action\":\"capture\",\"advance_ticks\":1";
            if (i == 2) args += ",\"output_path\":\"" + JsonEscapePath(bad_path_2) + "\"";
            if (i == 5) args += ",\"output_path\":\"" + JsonEscapePath(bad_path_5) + "\"";
            args += "}";
            auto c = CallMcp155(srv, req_id, "capture_sequence", args);
            CHECK(c.IsValid());
            double fid = 0, tid = 0;
            CHECK(c->TryGetNumberField(TEXT("frame_id"), fid));
            CHECK(c->TryGetNumberField(TEXT("tick_id"), tid));
            expected_fids[i] = static_cast<uint64_t>(fid);
            expected_tids[i] = static_cast<uint64_t>(tid);
        }
        bool is_err = false;
        auto fin = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
        CHECK(!is_err);
        CHECK(fin.IsValid());
        bool fin_ok = true;
        double comp_n = 0, fail_n = 0;
        CHECK(fin->TryGetBoolField(TEXT("ok"), fin_ok) && !fin_ok);
        CHECK(fin->TryGetNumberField(TEXT("completed_frames"), comp_n) && static_cast<int>(comp_n) == 6);
        CHECK(fin->TryGetNumberField(TEXT("failed_frames"), fail_n) && static_cast<int>(fail_n) == 2);

        const TArray<TSharedPtr<FJsonValue>>* missing = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("missing_frame_indices"), missing) && missing && missing->Num() == 2);
        CHECK_EQ(static_cast<int>((*missing)[0]->AsNumber()), 2);
        CHECK_EQ(static_cast<int>((*missing)[1]->AsNumber()), 5);

        const TArray<TSharedPtr<FJsonValue>>* failures = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("failures"), failures) && failures && failures->Num() == 2);
        for (int fi = 0; fi < 2; ++fi) {
            const int expect_idx = (fi == 0) ? 2 : 5;
            const std::string& expect_path = (fi == 0) ? bad_path_2 : bad_path_5;
            auto fo = (*failures)[fi]->AsObject();
            double sidx = -1, fid = 0, tid = 0;
            FString opath, ferr;
            CHECK(fo->TryGetNumberField(TEXT("seq_index"), sidx) && static_cast<int>(sidx) == expect_idx);
            CHECK(fo->TryGetNumberField(TEXT("frame_id"), fid) && static_cast<uint64_t>(fid) == expected_fids[expect_idx]);
            CHECK(fo->TryGetNumberField(TEXT("tick_id"), tid) && static_cast<uint64_t>(tid) == expected_tids[expect_idx]);
            CHECK(fo->TryGetStringField(TEXT("output_path"), opath) && opath.Std() == expect_path);
            CHECK(fo->TryGetStringField(TEXT("error"), ferr) && !ferr.IsEmpty());
        }
    }

    srv.Shutdown();
}

// ============================================================================
// 4. 300-Frame Bounded-Queue Stress (Clean 300/300 + 3 Injected Failures)
// ============================================================================
OOO_TEST(Issue155_300FrameBoundedQueueStress_Metal) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue155_300FrameBoundedQueueStress_Metal");

    ScopedCvarRestore155 cvar_guard;
    ScopedTempDir155 tmp("stress300");
    McpServer srv;
    McpServerConfig cfg{};
    cfg.width = 320;
    cfg.height = 180;
    cfg.headless = true;
    cfg.require_initialize = false;
    cfg.rhi_backend = ooo_test::PlatformTestBackendPref();
    CHECK(srv.Initialize(cfg));

    int req_id = 0;
    const std::string sphere_id = SetupIssue155SingleDrawSphereScene(srv, req_id);
    constexpr int kN = 300;

    // (a) Clean 300/300 run (raw_framed for ultra-fast lossless 300-frame verification + exact ordering)
    {
        const std::string spath = (tmp.path / "stress300.oooraw").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"raw_framed\",\"max_staging_buffers\":4,\"max_encode_queue\":4,"
                         "\"worker_threads\":2,\"width\":320,\"height\":180,"
                         "\"stream_path\":\"" + JsonEscapePath(spath) + "\"}").IsValid());
        uint64_t prev_tick = srv.World()->TickCount;
        for (int i = 0; i < kN; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            auto c = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"capture","advance_ticks":1,"dt":0.033333})");
            CHECK(c.IsValid());
            double tid = 0;
            CHECK(c->TryGetNumberField(TEXT("tick_id"), tid));
            CHECK_EQ(static_cast<uint64_t>(tid), prev_tick + 1u);
            prev_tick = static_cast<uint64_t>(tid);
        }
        auto fin = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        CHECK(fin.IsValid());
        bool ok = false;
        double sub = 0, comp = 0, fail = 0, pstg = 0, peq = 0, rfps = 0, efps = 0;
        CHECK(fin->TryGetBoolField(TEXT("ok"), ok) && ok);
        CHECK(fin->TryGetNumberField(TEXT("submitted_frames"), sub) && static_cast<int>(sub) == kN);
        CHECK(fin->TryGetNumberField(TEXT("completed_frames"), comp) && static_cast<int>(comp) == kN);
        CHECK(fin->TryGetNumberField(TEXT("failed_frames"), fail) && static_cast<int>(fail) == 0);
        CHECK(fin->TryGetNumberField(TEXT("peak_staging_in_flight"), pstg) && static_cast<int>(pstg) <= 4);
        CHECK(fin->TryGetNumberField(TEXT("peak_encode_queue_depth"), peq) && static_cast<int>(peq) <= 4);
        CHECK(fin->TryGetNumberField(TEXT("render_fps"), rfps) && rfps > 0.0);
        CHECK(fin->TryGetNumberField(TEXT("end_to_end_fps"), efps) && efps > 0.0);

        const TArray<TSharedPtr<FJsonValue>>* frames = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("frames"), frames) && frames && frames->Num() == kN);
        uint64_t last_tid = 0u, last_fid = 0u;
        for (int i = 0; i < kN; ++i) {
            auto fo = (*frames)[i]->AsObject();
            double si = -1, ti = 0, fi = 0;
            CHECK(fo->TryGetNumberField(TEXT("seq_index"), si) && static_cast<int>(si) == i);
            CHECK(fo->TryGetNumberField(TEXT("tick_id"), ti) && static_cast<uint64_t>(ti) > last_tid);
            CHECK(fo->TryGetNumberField(TEXT("frame_id"), fi) && static_cast<uint64_t>(fi) > last_fid);
            last_tid = static_cast<uint64_t>(ti);
            last_fid = static_cast<uint64_t>(fi);
        }
        std::vector<FVioRawFramedReadFrame> read_back;
        std::string rerr;
        CHECK(ReadRawFramedStreamFile(spath, read_back, &rerr));
        CHECK_EQ(read_back.size(), static_cast<size_t>(kN));
        for (int i = 0; i < kN; ++i) {
            CHECK_EQ(read_back[i].header.seq_index, static_cast<uint32_t>(i));
        }
        std::printf("  [Issue155 300-Frame Clean] peak_staging=%d/4 peak_encode=%d/4 render_fps=%.1f end_to_end_fps=%.1f\n",
                    static_cast<int>(pstg), static_cast<int>(peq), rfps, efps);
    }

    // (b) 300-frame run with 3 deliberately failing frames at indices 17, 149, 288
    {
        const fs::path blocker = tmp.path / "stress300_blocker";
        {
            std::ofstream f(blocker, std::ios::binary | std::ios::trunc);
            f << "block";
        }
        const std::string out_dir = (tmp.path / "stress300_png").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"png\",\"compression_level\":0,"
                         "\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,"
                         "\"width\":320,\"height\":180,\"output_dir\":\"" + JsonEscapePath(out_dir) + "\"}").IsValid());
        for (int i = 0; i < kN; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            std::string args = "{\"action\":\"capture\",\"advance_ticks\":1";
            if (i == 17 || i == 149 || i == 288) {
                args += ",\"output_path\":\"" + JsonEscapePath((blocker / ("fail_" + std::to_string(i) + ".png")).string()) + "\"";
            }
            args += "}";
            CHECK(CallMcp155(srv, req_id, "capture_sequence", args).IsValid());
        }
        auto fin = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        CHECK(fin.IsValid());
        bool ok = true;
        double comp = 0, fail = 0, pstg = 0, peq = 0;
        CHECK(fin->TryGetBoolField(TEXT("ok"), ok) && !ok);
        CHECK(fin->TryGetNumberField(TEXT("completed_frames"), comp) && static_cast<int>(comp) == kN - 3);
        CHECK(fin->TryGetNumberField(TEXT("failed_frames"), fail) && static_cast<int>(fail) == 3);
        CHECK(fin->TryGetNumberField(TEXT("peak_staging_in_flight"), pstg) && static_cast<int>(pstg) <= 4);
        CHECK(fin->TryGetNumberField(TEXT("peak_encode_queue_depth"), peq) && static_cast<int>(peq) <= 4);

        const TArray<TSharedPtr<FJsonValue>>* missing = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("missing_frame_indices"), missing) && missing && missing->Num() == 3);
        CHECK_EQ(static_cast<int>((*missing)[0]->AsNumber()), 17);
        CHECK_EQ(static_cast<int>((*missing)[1]->AsNumber()), 149);
        CHECK_EQ(static_cast<int>((*missing)[2]->AsNumber()), 288);
    }

    srv.Shutdown();
}

// ============================================================================
// 5. Live Vulkan 1.3 (MoltenVK) Async Staging Ring, Odd Row Width & Resize
// ============================================================================
OOO_TEST(Issue155_AsyncStagingRingAndOddRowWidth_Vulkan13) {
    OOO_SKIP_IF_NO_VULKAN_GPU("Issue155_AsyncStagingRingAndOddRowWidth_Vulkan13");

    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    CHECK(vk->Initialize(321, 181, true, nullptr));
    const auto st = GetVulkanRuntimeStats(vk.get());
    CHECK(st.hardware_active);
    CHECK(vk->SupportsAsyncFrameCapture());

    const Uuid7 mid = Uuid7::New();
    std::vector<GpuVertex> verts(3);
    verts[0].pos[0] = -100.f; verts[0].pos[1] = 200.f; verts[0].pos[2] = -50.f; verts[0].normal[1] = -32767; verts[0].color[0] = 255u; verts[0].color[1] = 90u; verts[0].color[2] = 40u; verts[0].color[3] = 255u;
    verts[1].pos[0] =  100.f; verts[1].pos[1] = 200.f; verts[1].pos[2] = -50.f; verts[1].normal[1] = -32767; verts[1].color[0] = 40u; verts[1].color[1] = 220u; verts[1].color[2] = 80u; verts[1].color[3] = 255u;
    verts[2].pos[0] =    0.f; verts[2].pos[1] = 200.f; verts[2].pos[2] = 100.f; verts[2].normal[1] = -32767; verts[2].color[0] = 60u; verts[2].color[1] = 110u; verts[2].color[2] = 255u; verts[2].color[3] = 255u;
    std::vector<uint32_t> idxs = {0u, 1u, 2u};
    CHECK(vk->UploadStaticMesh(mid, verts.data(), 3u, idxs.data(), 3u, 1u));

    GpuFrameConstants frame{};
    frame.view_proj.m[0] = frame.view_proj.m[5] = frame.view_proj.m[10] = frame.view_proj.m[15] = 1.0f;
    frame.inv_view_proj = frame.view_proj;
    frame.prev_view_proj = frame.view_proj;
    for (int c = 0; c < 3; ++c) frame.cascade_view_proj[c] = frame.view_proj;
    frame.sun_dir[2] = 1.0f; frame.sun_dir[3] = 4.0f;
    frame.sun_color[0] = frame.sun_color[1] = frame.sun_color[2] = 1.0f; frame.sun_color[3] = 1.8f;
    frame.sky_color[0] = 0.35f; frame.sky_color[1] = 0.55f; frame.sky_color[2] = 0.85f;
    frame.jitter_params[3] = static_cast<float>(1u | 2u | 32u); // TAA off for deterministic parity

    RenderDrawItem item{};
    item.mesh_id = mid;
    item.vertex_count = 3u;
    item.index_count = 3u;
    item.cast_shadow = true;
    item.uniforms.model = frame.view_proj;
    item.uniforms.base_color[0] = 0.85f; item.uniforms.base_color[1] = 0.45f; item.uniforms.base_color[2] = 0.25f; item.uniforms.base_color[3] = 1.0f;
    item.uniforms.material_params[0] = 0.4f;

    // Frame 1 at odd resolution 321x181 armed in staging slot 1 (leave slot 1 pending across Resize!)
    CHECK(vk->ArmAsyncFrameCapture(101u, 1u, 10u, 4u));
    CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
    std::vector<uint8_t> sync1;
    int sw1 = 0, sh1 = 0;
    double w1 = 0.0, rb1_ms = 0.0;
    CHECK(vk->ReadbackColorRGBA8Timed(sync1, sw1, sh1, w1, rb1_ms));
    CHECK_EQ(sw1, 321);
    CHECK_EQ(sh1, 181);

    // Mid-sequence resize to 640x360 while handle 101 is still unresolved in the ring!
    vk->Resize(640, 360);
    item.uniforms.base_color[0] = 0.25f; item.uniforms.base_color[1] = 0.75f; item.uniforms.base_color[2] = 0.85f;
    CHECK(vk->ArmAsyncFrameCapture(102u, 2u, 20u, 4u));
    CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
    std::vector<uint8_t> sync2;
    int sw2 = 0, sh2 = 0;
    double w2 = 0.0, rb2_ms = 0.0;
    CHECK(vk->ReadbackColorRGBA8Timed(sync2, sw2, sh2, w2, rb2_ms));
    CHECK_EQ(sw2, 640);
    CHECK_EQ(sh2, 360);

    // Resolve BOTH slots cleanly and verify bit-exact match vs synchronous ReadbackColorRGBA8
    CHECK(vk->IsAsyncCaptureReady(101u));
    CHECK(vk->IsAsyncCaptureReady(102u));

    GpuAsyncCaptureReadback out1{}, out2{};
    CHECK(vk->ResolveAsyncFrameCapture(101u, true, out1));
    CHECK(out1.ok);
    CHECK_EQ(out1.frame_id, 1u);
    CHECK_EQ(out1.tick_id, 10u);
    CHECK_EQ(out1.width, 321);
    CHECK_EQ(out1.height, 181);
    CHECK_EQ(out1.rgba8.size(), sync1.size());
    CHECK_EQ(std::memcmp(out1.rgba8.data(), sync1.data(), sync1.size()), 0);

    CHECK(vk->ResolveAsyncFrameCapture(102u, true, out2));
    CHECK(out2.ok);
    CHECK_EQ(out2.frame_id, 2u);
    CHECK_EQ(out2.tick_id, 20u);
    CHECK_EQ(out2.width, 640);
    CHECK_EQ(out2.height, 360);
    CHECK_EQ(out2.rgba8.size(), sync2.size());
    CHECK_EQ(std::memcmp(out2.rgba8.data(), sync2.data(), sync2.size()), 0);

    // Verify fast zlib SaveLastFramePNG matches out2 bit-for-bit
    ScopedTempDir155 tmp("vk_png");
    const std::string vk_png = (tmp.path / "vk_last.png").string();
    CHECK(vk->SaveLastFramePNG(vk_png));
    int pw = 0, ph = 0;
    std::vector<uint8_t> dec;
    CHECK(LoadPngRgba155(vk_png, pw, ph, dec));
    CHECK_EQ(pw, 640);
    CHECK_EQ(ph, 360);
    CHECK_EQ(dec.size(), out2.rgba8.size());
    CHECK_EQ(std::memcmp(dec.data(), out2.rgba8.data(), dec.size()), 0);

    // Verify DiscardAsyncFrameCapture + DiscardAllAsyncFrameCaptures + re-arm work cleanly under sync validation
    CHECK(vk->ArmAsyncFrameCapture(103u, 3u, 30u, 4u));
    CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
    vk->DiscardAsyncFrameCapture(103u);
    CHECK(!vk->IsAsyncCaptureReady(103u));
    vk->DiscardAllAsyncFrameCaptures();
    CHECK(vk->ArmAsyncFrameCapture(104u, 4u, 40u, 2u));
    CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
    GpuAsyncCaptureReadback out4{};
    CHECK(vk->ResolveAsyncFrameCapture(104u, true, out4));
    CHECK(out4.ok && out4.width == 640 && out4.height == 360);
    vk->DiscardAllAsyncFrameCaptures();

    std::printf("  [Issue155 Vulkan13] 321x181 & 640x360 async staging ring bit-exact parity OK (rb1=%.3f ms, rb2=%.3f ms)\n",
                out1.readback_ms, out2.readback_ms);
    vk->Shutdown();
}

// ============================================================================
// 6. Adversarial Edge Cases: Incompressible Noise PNG, Overflow, GPU Memory,
//    Atomic Start Failure, Serialized Stream, Non-Async Fallback & ~McpServer()
// ============================================================================
OOO_TEST(Issue155_AdversarialEdgeCases_PngNoiseFallbackCancelAndGpuMemory_Metal) {
    ScopedTempDir155 tmp("adversarial");

    // 1. EncodeRGBA8ToPngBytes across levels 0,1,2,6,9 on extreme odd dimensions AND 1080p incompressible noise
    {
        const std::pair<int, int> kEdgeDims[] = {
            {1, 1}, {1, 128}, {1, 1080}, {1919, 1}, {129, 129}, {321, 181}, {1920, 1080}
        };
        const int kLevels[] = {0, 1, 2, 6, 9};
        for (const auto& [w, h] : kEdgeDims) {
            const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
            std::vector<uint8_t> noise(nbytes);
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(w) << 16) ^ static_cast<uint64_t>(h);
            for (size_t i = 0; i < nbytes; ++i) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                noise[i] = static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
            }
            for (int lvl : kLevels) {
                if (w == 1920 && h == 1080 && (lvl == 2 || lvl == 6 || lvl == 9)) continue; // keep test fast; test 0 & 1 at 1080p noise
                std::vector<uint8_t> png1, png2;
                CHECK(EncodeRGBA8ToPngBytes(noise.data(), w, h, png1, lvl));
                CHECK(EncodeRGBA8ToPngBytes(noise.data(), w, h, png2, lvl));
                // Bit-exact deterministic output across runs!
                CHECK_EQ(png1.size(), png2.size());
                CHECK_EQ(std::memcmp(png1.data(), png2.data(), png1.size()), 0);
                int dw = 0, dh = 0;
                std::vector<uint8_t> dec;
                CHECK(DecodePngToRGBA8(png1.data(), png1.size(), dw, dh, dec));
                CHECK_EQ(dw, w);
                CHECK_EQ(dh, h);
                CHECK_EQ(dec.size(), noise.size());
                CHECK_EQ(std::memcmp(dec.data(), noise.data(), noise.size()), 0);
            }
        }
    }

    // 2. Malformed raw_framed integer-overflow header rejection (0x80000000 x 0x80000000 * 4 wraps to 0!)
    {
        const std::string bad_stream = (tmp.path / "overflow.oooraw").string();
        FVioRawFramedHeader bad_hdr{};
        bad_hdr.seq_index = 0u;
        bad_hdr.width = 0x80000000u;
        bad_hdr.height = 0x80000000u;
        bad_hdr.frame_id = 1u;
        bad_hdr.tick_id = 1u;
        bad_hdr.crc32 = ComputeCrc32(nullptr, 0u);
        uint8_t hbytes[kRawFramedHeaderBytes]{};
        SerializeRawFramedHeader(bad_hdr, hbytes);
        CHECK(WriteBytesToFile(bad_stream, hbytes, kRawFramedHeaderBytes));
        std::vector<FVioRawFramedReadFrame> out_frames;
        std::string rerr;
        CHECK(!ReadRawFramedStreamFile(bad_stream, out_frames, &rerr));
        CHECK(!rerr.empty());
    }

    // 3. Non-async fallback RHI (SupportsAsyncFrameCapture() == false via CUDA CPU fallback on macOS)
#if defined(__APPLE__) && !defined(OOO_ENABLE_CUDA)
    {
        McpServer fb_srv;
        McpServerConfig fcfg{};
        fcfg.width = 64;
        fcfg.height = 64;
        fcfg.headless = true;
        fcfg.require_initialize = false;
        fcfg.rhi_backend = RHIBackendPreference::CUDA;
        if (fb_srv.Initialize(fcfg) && fb_srv.GetRenderer() && fb_srv.GetRenderer()->Device() &&
            !fb_srv.GetRenderer()->Device()->SupportsAsyncFrameCapture()) {
            int fid = 0;
            const std::string fb_dir = (tmp.path / "non_async_fb").string();
            auto st = CallMcp155(fb_srv, fid, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":2,\"max_encode_queue\":2,"
                                 "\"worker_threads\":1,\"write_delay_ms\":8.0,\"width\":64,\"height\":64,"
                                 "\"output_dir\":\"" + JsonEscapePath(fb_dir) + "\"}");
            CHECK(st.IsValid());
            bool async_sup = true;
            CHECK(st->TryGetBoolField(TEXT("async_gpu_supported"), async_sup) && !async_sup);

            const fs::path blocker = tmp.path / "fb_blocker";
            { std::ofstream bf(blocker, std::ios::binary | std::ios::trunc); bf << "x"; }
            for (int i = 0; i < 6; ++i) {
                std::string a = "{\"action\":\"capture\",\"advance_ticks\":1";
                if (i == 3) a += ",\"output_path\":\"" + JsonEscapePath((blocker / "bad.png").string()) + "\"";
                a += "}";
                CHECK(CallMcp155(fb_srv, fid, "capture_sequence", a).IsValid());
            }
            auto fin = CallMcp155(fb_srv, fid, "capture_sequence", R"({"action":"finish"})");
            CHECK(fin.IsValid());
            bool ok = true;
            double bp = 0, peq = 0, comp = 0, fail = 0;
            CHECK(fin->TryGetBoolField(TEXT("ok"), ok) && !ok);
            CHECK(fin->TryGetNumberField(TEXT("backpressure_waits"), bp) && bp > 0.0);
            CHECK(fin->TryGetNumberField(TEXT("peak_encode_queue_depth"), peq) && peq <= 2.0);
            CHECK(fin->TryGetNumberField(TEXT("completed_frames"), comp) && static_cast<int>(comp) == 5);
            CHECK(fin->TryGetNumberField(TEXT("failed_frames"), fail) && static_cast<int>(fail) == 1);
            fb_srv.Shutdown();
        }
    }
#endif

    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue155_AdversarialEdgeCases_PngNoiseFallbackCancelAndGpuMemory_Metal");

    ScopedCvarRestore155 cvar_guard;
    McpServer srv;
    McpServerConfig cfg{};
    cfg.width = 1920;
    cfg.height = 1080;
    cfg.headless = true;
    cfg.require_initialize = false;
    cfg.rhi_backend = ooo_test::PlatformTestBackendPref();
    CHECK(srv.Initialize(cfg));
    CHECK(srv.GetRenderer() != nullptr && srv.GetRenderer()->Device() != nullptr);

    int req_id = 0;
    const std::string sphere_id = SetupIssue155SingleDrawSphereScene(srv, req_id);

    // 4. GPU memory cleanup after 1080p capture_sequence Finish() AND Cancel() (zero staging ring leak!)
    {
        const std::string warm_p = (tmp.path / "gpu_warm.png").string();
        CHECK(CallMcp155(srv, req_id, "render_frame_and_capture",
                         "{\"width\":1920,\"height\":1080,\"output_path\":\"" + JsonEscapePath(warm_p) + "\"}").IsValid());
        const uint64_t baseline_gpu_bytes = srv.GetRenderer()->Device()->AllocatedGpuBytes();

        const std::string st_path = (tmp.path / "mem_check.oooraw").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"raw_framed\",\"max_staging_buffers\":8,\"max_encode_queue\":4,"
                         "\"worker_threads\":2,\"width\":1920,\"height\":1080,"
                         "\"stream_path\":\"" + JsonEscapePath(st_path) + "\"}").IsValid());
        for (int i = 0; i < 10; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            CHECK(CallMcp155(srv, req_id, "capture_sequence", R"({"action":"capture","advance_ticks":1})").IsValid());
        }
        auto fin = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        CHECK(fin.IsValid());
        bool ok = false;
        CHECK(fin->TryGetBoolField(TEXT("ok"), ok) && ok);
        const uint64_t after_finish_gpu_bytes = srv.GetRenderer()->Device()->AllocatedGpuBytes();
        CHECK_EQ(after_finish_gpu_bytes, baseline_gpu_bytes);

        // 5. Atomic failed Start(): must NOT corrupt previous finished sequence_id / stream_path / frames!
        FString prev_seq_id, prev_stream_path;
        CHECK(fin->TryGetStringField(TEXT("sequence_id"), prev_seq_id));
        CHECK(fin->TryGetStringField(TEXT("stream_path"), prev_stream_path));

        const fs::path blocker = tmp.path / "start_fail_blocker";
        { std::ofstream bf(blocker, std::ios::binary | std::ios::trunc); bf << "x"; }
        bool is_err = false;
        auto bad_start = CallMcp155(srv, req_id, "capture_sequence",
                                    "{\"action\":\"start\",\"format\":\"raw_framed\","
                                    "\"stream_path\":\"" + JsonEscapePath((blocker / "nope.oooraw").string()) + "\"}",
                                    &is_err);
        CHECK(is_err);
        auto st_after = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"status"})");
        CHECK(st_after.IsValid());
        FString cur_seq_id, cur_stream_path;
        double cur_sub = 0;
        CHECK(st_after->TryGetStringField(TEXT("sequence_id"), cur_seq_id));
        CHECK(st_after->TryGetStringField(TEXT("stream_path"), cur_stream_path));
        CHECK(st_after->TryGetNumberField(TEXT("submitted_frames"), cur_sub));
        CHECK_EQ(cur_seq_id.Std(), prev_seq_id.Std());
        CHECK_EQ(cur_stream_path.Std(), prev_stream_path.Std());
        CHECK_EQ(static_cast<int>(cur_sub), 10);
    }

    // 6. Serialized stream_mode write_delay_ms + mid-flight Cancel() integrity + GPU memory release on Cancel()
    {
        const std::string sp = (tmp.path / "serial_stream.oooraw").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"raw_framed\",\"max_staging_buffers\":4,\"max_encode_queue\":4,"
                         "\"worker_threads\":4,\"write_delay_ms\":12.0,\"width\":320,\"height\":180,"
                         "\"stream_path\":\"" + JsonEscapePath(sp) + "\"}").IsValid());
        for (int i = 0; i < 6; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            CHECK(CallMcp155(srv, req_id, "capture_sequence", R"({"action":"capture","advance_ticks":1})").IsValid());
        }
        auto fin = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        CHECK(fin.IsValid());
        bool ok = false;
        double wall_ms = 0.0;
        CHECK(fin->TryGetBoolField(TEXT("ok"), ok) && ok);
        // 6 serialized 12ms writes must take >= ~60ms (not collapsed by 4x parallel workers!)
        CHECK(fin->TryGetNumberField(TEXT("wall_elapsed_ms"), wall_ms) && wall_ms >= 55.0);

        const uint64_t baseline_320_gpu_bytes = srv.GetRenderer()->Device()->AllocatedGpuBytes();

        // Now cancel mid-flight on raw_framed and verify partial stream parses cleanly with exact completed count
        const std::string sp_canc = (tmp.path / "cancel_stream.oooraw").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"raw_framed\",\"max_staging_buffers\":3,\"max_encode_queue\":3,"
                         "\"worker_threads\":2,\"write_delay_ms\":20.0,\"width\":320,\"height\":180,"
                         "\"stream_path\":\"" + JsonEscapePath(sp_canc) + "\"}").IsValid());
        for (int i = 0; i < 10; ++i) {
            SetSphereMaterialForStep(srv, req_id, sphere_id, i);
            CHECK(CallMcp155(srv, req_id, "capture_sequence", R"({"action":"capture","advance_ticks":1})").IsValid());
        }
        auto canc = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"cancel"})");
        CHECK(canc.IsValid());
        double comp_c = 0.0, canc_c = 0.0;
        CHECK(canc->TryGetNumberField(TEXT("completed_frames"), comp_c));
        CHECK(canc->TryGetNumberField(TEXT("cancelled_frames"), canc_c) && canc_c > 0.0);
        std::vector<FVioRawFramedReadFrame> parsed;
        std::string perr;
        CHECK(ReadRawFramedStreamFile(sp_canc, parsed, &perr));
        CHECK_EQ(parsed.size(), static_cast<size_t>(comp_c));
        for (size_t i = 0; i < parsed.size(); ++i) {
            CHECK_EQ(parsed[i].header.seq_index, static_cast<uint32_t>(i));
        }
        CHECK_EQ(srv.GetRenderer()->Device()->AllocatedGpuBytes(), baseline_320_gpu_bytes);
    }

    // 7. Single-frame raw_framed + return_base64=true + dimension upper-bound rejection + min-bounds (1/1/1)
    {
        const std::string single_rf = (tmp.path / "single_rf.oooraw").string();
        bool has_img = false;
        auto rr = CallMcp155(srv, req_id, "render_frame_and_capture",
                             "{\"width\":321,\"height\":181,\"format\":\"raw_framed\",\"return_base64\":true,"
                             "\"output_path\":\"" + JsonEscapePath(single_rf) + "\"}",
                             nullptr, &has_img);
        CHECK(rr.IsValid());
        CHECK(has_img);
        std::vector<FVioRawFramedReadFrame> rf;
        std::string rerr;
        CHECK(ReadRawFramedStreamFile(single_rf, rf, &rerr) && rf.size() == 1u);
        CHECK_EQ(rf[0].header.width, 321u);
        CHECK_EQ(rf[0].header.height, 181u);

        bool dim_err = false;
        auto bad_dim = CallMcp155(srv, req_id, "render_frame_and_capture",
                                  R"({"width":50000,"height":50000})", &dim_err);
        CHECK(dim_err);
        CHECK(bad_dim.IsValid());

        const std::string min_dir = (tmp.path / "min_1_1_1").string();
        CHECK(CallMcp155(srv, req_id, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":1,\"max_encode_queue\":1,"
                         "\"worker_threads\":1,\"write_delay_ms\":5.0,\"output_dir\":\"" + JsonEscapePath(min_dir) + "\"}").IsValid());
        const std::pair<int, int> kMinRes[] = {{321, 181}, {640, 360}, {17, 13}, {1, 1}};
        for (const auto& [mw, mh] : kMinRes) {
            auto c = CallMcp155(srv, req_id, "capture_sequence",
                                "{\"action\":\"capture\",\"width\":" + std::to_string(mw) + ",\"height\":" + std::to_string(mh) + "}");
            CHECK(c.IsValid());
        }
        auto fin_min = CallMcp155(srv, req_id, "capture_sequence", R"({"action":"finish"})");
        CHECK(fin_min.IsValid());
        bool ok_min = false;
        double pstg = 0, peq = 0;
        CHECK(fin_min->TryGetBoolField(TEXT("ok"), ok_min) && ok_min);
        CHECK(fin_min->TryGetNumberField(TEXT("peak_staging_in_flight"), pstg) && pstg <= 1.0);
        CHECK(fin_min->TryGetNumberField(TEXT("peak_encode_queue_depth"), peq) && peq <= 1.0);
    }

    srv.Shutdown();

    // 8. ~McpServer() destructor safety WITHOUT explicit Shutdown() while a slow capture_sequence is actively running!
    {
        McpServer dtor_srv;
        McpServerConfig dcfg{};
        dcfg.width = 320;
        dcfg.height = 180;
        dcfg.headless = true;
        dcfg.require_initialize = false;
        dcfg.rhi_backend = ooo_test::PlatformTestBackendPref();
        CHECK(dtor_srv.Initialize(dcfg));
        int did = 0;
        const std::string ddir = (tmp.path / "dtor_slow").string();
        CHECK(CallMcp155(dtor_srv, did, "capture_sequence",
                         "{\"action\":\"start\",\"format\":\"png\",\"max_staging_buffers\":3,\"max_encode_queue\":3,"
                         "\"worker_threads\":2,\"write_delay_ms\":40.0,\"output_dir\":\"" + JsonEscapePath(ddir) + "\"}").IsValid());
        for (int i = 0; i < 8; ++i) {
            CHECK(CallMcp155(dtor_srv, did, "capture_sequence", R"({"action":"capture","advance_ticks":1})").IsValid());
        }
        // Intentionally drop out of scope without calling finish/cancel/Shutdown!
    }
}
