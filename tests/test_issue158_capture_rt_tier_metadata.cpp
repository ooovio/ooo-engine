#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/mcp_server.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/texture_decode.h"
#include "ooo/vio_capture.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/Engine.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

static TSharedPtr<FJsonObject> ParseObj158(const std::string& s) {
    TSharedPtr<FJsonObject> o;
    auto r = TJsonReaderFactory<>::Create(FString(s));
    FJsonSerializer::Deserialize(r, o);
    return o;
}

static TSharedPtr<FJsonObject> CallMcp158(McpServer& srv, int& req_id,
                                          const std::string& name,
                                          const std::string& args_json,
                                          bool* out_is_error = nullptr) {
    const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(++req_id) +
                            ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                            "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    auto root = ParseObj158(resp);
    if (!root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res_ptr = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res_ptr) || !res_ptr || !res_ptr->IsValid()) return nullptr;
    auto res = *res_ptr;
    bool is_err = false;
    res->TryGetBoolField(TEXT("isError"), is_err);
    if (out_is_error) *out_is_error = is_err;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!res->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    FString txt;
    (*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt);
    return ParseObj158(txt.Std());
}

static bool ReadAllBytes158(const std::string& path, std::vector<uint8_t>& out) {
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

static bool LoadPngRgba158(const std::string& path, int& out_w, int& out_h, std::vector<uint8_t>& out_rgba) {
    std::vector<uint8_t> bytes;
    if (!ReadAllBytes158(path, bytes) || bytes.empty()) return false;
    return DecodePngToRGBA8(bytes.data(), bytes.size(), out_w, out_h, out_rgba);
}

static std::string JsonEsc158(const std::string& s) {
    return Telemetry::EscapeJson(s);
}

struct ScopedRtCvars158 {
    int prev_rt = 1;
    int prev_q = -1;
    float prev_target_ms = 16.6f;
    int prev_taa = 1;
    int prev_ae = 1;
    int prev_vsm = 1;
    int prev_ml = 1;
    int prev_clouds = 1;
    int prev_mfx = 1;
    int prev_sp = 100;

    ScopedRtCvars158() {
        auto& cm = IConsoleManager::Get();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.RayTracing"))) prev_rt = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.RayTracing.Quality"))) prev_q = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.RayTracing.TargetFrameMs"))) prev_target_ms = c->GetFloat();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.VioTAA"))) prev_taa = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.AutoExposure"))) prev_ae = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.Shadow.Virtual"))) prev_vsm = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.VioMeshlet"))) prev_ml = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.VolumetricClouds"))) prev_clouds = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.MetalFX"))) prev_mfx = c->GetInt();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.ScreenPercentage"))) prev_sp = c->GetInt();
    }

    ~ScopedRtCvars158() {
        auto& cm = IConsoleManager::Get();
        if (auto* c = cm.FindConsoleVariable(TEXT("r.RayTracing"))) c->Set(prev_rt, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.RayTracing.Quality"))) c->Set(prev_q, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.RayTracing.TargetFrameMs"))) c->Set(prev_target_ms, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.VioTAA"))) c->Set(prev_taa, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.AutoExposure"))) c->Set(prev_ae, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.Shadow.Virtual"))) c->Set(prev_vsm, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.VioMeshlet"))) c->Set(prev_ml, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.VolumetricClouds"))) c->Set(prev_clouds, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.MetalFX"))) c->Set(prev_mfx, ECVF_SetByCode);
        if (auto* c = cm.FindConsoleVariable(TEXT("r.ScreenPercentage"))) c->Set(prev_sp, ECVF_SetByCode);
    }
};

static UStaticMesh* BuildSphereMesh158(UObject* outer, float radius_cm) {
    constexpr int kMeridians = 96;
    constexpr int kRings = 48;
    UStaticMesh* mesh = NewObject<UStaticMesh>(outer, TEXT("Issue158Sphere96x48"));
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

static std::string SetupIssue158SphereScene(McpServer& srv, int& req_id) {
    UWorld* world = srv.World();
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
            if (dir_lights_seen > 1) a->SetActorHiddenInGame(true);
        }
    }

    // Keep RayTracing active while stabilizing non-RT variable passes for clean deterministic parity
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":1})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.TargetFrameMs","float_val":16.6})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.VioTAA","int_val":0})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.AutoExposure","int_val":0})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.VioMeshlet","int_val":0})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.Shadow.Virtual","int_val":0})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.VolumetricClouds","int_val":0})");
    CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.ScreenPercentage","int_val":100})");

    AActor* sphere = world->SpawnActor<AActor>();
    UStaticMeshComponent* smc = NewObject<UStaticMeshComponent>(sphere, TEXT("Issue158SphereMesh"));
    UStaticMesh* sphere_mesh = BuildSphereMesh158(world, 95.0f);
    smc->SetStaticMesh(sphere_mesh);
    UMaterial* mat = NewObject<UMaterial>(world, TEXT("Issue158SphereMat"));
    mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.75f, 0.35f, 0.22f, 1.0f));
    mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.35f);
    mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.20f);
    smc->SetMaterial(0, mat);
    smc->RegisterComponent();
    sphere->RootComponent = smc;
    sphere->SetActorLocation(FVector(0.0, 0.0, 120.0));

    CallMcp158(srv, req_id, "camera_set_view",
               R"({"location":[-320,0,130],"look_at":[0,0,120],"fov":55.0})");
    return sphere->ObjectId.ToString();
}

static void SetSphereMaterialStep158(McpServer& srv, int& req_id, const std::string& sphere_id, int step) {
    const double t = static_cast<double>(step % 30) / 29.0;
    const double rough = 0.08 + 0.84 * std::fabs(std::cos(static_cast<double>(step) * 0.31));
    const double metal = 0.05 + 0.90 * t;
    std::ostringstream args;
    args.imbue(std::locale::classic());
    args << "{\"actor_id\":\"" << sphere_id
         << "\",\"base_color\":[0.75,0.42,0.28,1.0]"
         << ",\"roughness\":" << rough
         << ",\"metallic\":" << metal << "}";
    CallMcp158(srv, req_id, "actor_set_property", args.str());
}

struct ParsedRtMeta158 {
    std::string policy;
    std::string requested_tier;
    std::string effective_tier;
    std::string selection_reason;
    std::string acceleration_tier;
    uint32_t resolution_divisor = 0u;
    uint32_t internal_width = 0u;
    uint32_t internal_height = 0u;
    bool capability_fallback = false;
    bool ok = false;
};

static ParsedRtMeta158 ExtractRtMeta158(const TSharedPtr<FJsonObject>& parent, const char* field = "ray_tracing") {
    ParsedRtMeta158 m{};
    if (!parent.IsValid()) return m;
    const TSharedPtr<FJsonObject>* rt_ptr = nullptr;
    if (!parent->TryGetObjectField(FString(field), rt_ptr) || !rt_ptr || !rt_ptr->IsValid()) return m;
    const auto& rt = *rt_ptr;
    FString s;
    if (!rt->TryGetStringField(TEXT("policy"), s)) return m;
    m.policy = s.Std();
    if (!rt->TryGetStringField(TEXT("requested_tier"), s)) return m;
    m.requested_tier = s.Std();
    if (!rt->TryGetStringField(TEXT("effective_tier"), s)) return m;
    m.effective_tier = s.Std();
    if (!rt->TryGetStringField(TEXT("selection_reason"), s)) return m;
    m.selection_reason = s.Std();
    if (!rt->TryGetStringField(TEXT("acceleration_tier"), s)) return m;
    m.acceleration_tier = s.Std();
    double d = 0.0;
    if (!rt->TryGetNumberField(TEXT("resolution_divisor"), d)) return m;
    m.resolution_divisor = static_cast<uint32_t>(d);
    if (!rt->TryGetNumberField(TEXT("internal_width"), d)) return m;
    m.internal_width = static_cast<uint32_t>(d);
    if (!rt->TryGetNumberField(TEXT("internal_height"), d)) return m;
    m.internal_height = static_cast<uint32_t>(d);
    if (!rt->TryGetBoolField(TEXT("capability_fallback"), m.capability_fallback)) return m;
    m.ok = true;
    return m;
}

static bool InitMetalMcp158(McpServer& srv, int& req_id, int w, int h) {
    McpServerConfig cfg{};
    cfg.width = w;
    cfg.height = h;
    cfg.headless = true;
    cfg.require_initialize = false;
    cfg.rhi_backend = RHIBackendPreference::Metal3;
    if (!srv.Initialize(cfg) || !srv.GetRenderer() || !srv.GetRenderer()->Device()) return false;
    req_id = 0;
    return true;
}

} // namespace

// ============================================================================
// 1. Delayed-reader pair: Fixed Low (CVar & pin_rt_tier) bit-parity + Auto/tier
//    transition per-frame metadata accuracy on Metal 3
// ============================================================================
OOO_TEST(Issue158_DelayedReaderPair_FixedQualityVsAuto_MetadataAndParity_Metal) {
#if defined(__APPLE__)
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_raytracing_api) {
        return;
    }

    ScopedRtCvars158 cvar_guard;
    const std::string base_dir = (fs::temp_directory_path() / ("ooo_issue158_pair_" + Uuid7::New().ToString())).string();
    fs::create_directories(base_dir);
    struct DirCleanup {
        std::string p;
        ~DirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{base_dir};

    constexpr int kW = 640;
    constexpr int kH = 360;
    constexpr int kFrames = 16;
    constexpr int kPauseBeforeFrame = 6;

    // Helper: run one complete delayed-reader sequence via render_frame_and_capture (Pair A: fixed CVar)
    auto runFixedCvarSync = [&](const std::string& tag, bool pause_mid_run,
                                std::vector<std::vector<uint8_t>>& out_rgba_frames,
                                std::vector<ParsedRtMeta158>& out_meta) {
        out_rgba_frames.clear();
        out_meta.clear();
        McpServer srv;
        int req_id = 0;
        CHECK(InitMetalMcp158(srv, req_id, kW, kH));
        const std::string sphere_id = SetupIssue158SphereScene(srv, req_id);
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.Quality","int_val":1})");

        const std::string run_dir = (fs::path(base_dir) / tag).string();
        fs::create_directories(run_dir);
        for (int i = 0; i < kFrames; ++i) {
            if (pause_mid_run && i == kPauseBeforeFrame) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1850));
            }
            SetSphereMaterialStep158(srv, req_id, sphere_id, i);
            CallMcp158(srv, req_id, "world_tick", R"({"dt":0.0333333333,"steps":1})");
            const std::string out_png = (fs::path(run_dir) / ("f_" + std::to_string(i) + ".png")).string();
            bool is_err = false;
            auto res = CallMcp158(srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(out_png) +
                                  "\",\"width\":" + std::to_string(kW) +
                                  ",\"height\":" + std::to_string(kH) + "}",
                                  &is_err);
            CHECK(!is_err);
            CHECK(res.IsValid());
            const ParsedRtMeta158 rm = ExtractRtMeta158(res);
            CHECK(rm.ok);
            CHECK_EQ(rm.policy, std::string("fixed_low"));
            CHECK_EQ(rm.requested_tier, std::string("low"));
            CHECK_EQ(rm.effective_tier, std::string("low"));
            CHECK_EQ(rm.selection_reason, std::string("user_quality_override_low"));
            CHECK_EQ(rm.resolution_divisor, 4u);
            CHECK_EQ(rm.internal_width, static_cast<uint32_t>(kW / 4));
            CHECK_EQ(rm.internal_height, static_cast<uint32_t>(kH / 4));
            CHECK(!rm.capability_fallback);
            CHECK(!rm.acceleration_tier.empty());
            out_meta.push_back(rm);

            int dw = 0, dh = 0;
            std::vector<uint8_t> rgba;
            CHECK(LoadPngRgba158(out_png, dw, dh, rgba));
            CHECK_EQ(dw, kW);
            CHECK_EQ(dh, kH);
            out_rgba_frames.push_back(std::move(rgba));
        }
        srv.Shutdown();
    };

    // Pair A: Fixed Low via console_set_cvar r.RayTracing.Quality=1 (normal vs 1.85s paused reader)
    std::vector<std::vector<uint8_t>> pairA_fast, pairA_paused;
    std::vector<ParsedRtMeta158> metaA_fast, metaA_paused;
    runFixedCvarSync("pairA_fast", false, pairA_fast, metaA_fast);
    runFixedCvarSync("pairA_paused", true, pairA_paused, metaA_paused);
    CHECK_EQ(pairA_fast.size(), static_cast<size_t>(kFrames));
    CHECK_EQ(pairA_paused.size(), static_cast<size_t>(kFrames));
    int pairA_exact = 0;
    for (int i = 0; i < kFrames; ++i) {
        CHECK_EQ(pairA_fast[i].size(), pairA_paused[i].size());
        if (std::memcmp(pairA_fast[i].data(), pairA_paused[i].data(), pairA_fast[i].size()) == 0) {
            ++pairA_exact;
        }
        CHECK_EQ(metaA_fast[i].effective_tier, metaA_paused[i].effective_tier);
        CHECK_EQ(metaA_fast[i].resolution_divisor, metaA_paused[i].resolution_divisor);
    }
    CHECK_EQ(pairA_exact, kFrames);

    // Pair B: Fixed Low via capture_sequence(pin_rt_tier="low", warmup_frames=2) — normal vs 1.85s paused reader
    auto runPinnedSeq = [&](const std::string& tag, bool pause_mid_run,
                            std::vector<std::vector<uint8_t>>& out_rgba_frames) {
        out_rgba_frames.clear();
        McpServer srv;
        int req_id = 0;
        CHECK(InitMetalMcp158(srv, req_id, kW, kH));
        const std::string sphere_id = SetupIssue158SphereScene(srv, req_id);
        // Set Auto prior policy before pinning so we verify restore after finish!
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":1})");
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.Quality","int_val":-1})");

        const std::string stream_path = (fs::path(base_dir) / (tag + ".oooraw")).string();
        bool is_err = false;
        auto st = CallMcp158(srv, req_id, "capture_sequence",
                             "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                             JsonEsc158(stream_path) + "\",\"width\":" + std::to_string(kW) +
                             ",\"height\":" + std::to_string(kH) +
                             ",\"pin_rt_tier\":\"low\",\"warmup_frames\":2}",
                             &is_err);
        CHECK(!is_err);
        CHECK(st.IsValid());
        FString s_pin, s_eff, s_req;
        CHECK(st->TryGetStringField(TEXT("pinned_rt_tier"), s_pin) && s_pin.Std() == "low");
        CHECK(st->TryGetStringField(TEXT("requested_tier"), s_req) && s_req.Std() == "low");
        CHECK(st->TryGetStringField(TEXT("effective_tier"), s_eff) && s_eff.Std() == "low");
        bool cap_fb = true;
        CHECK(st->TryGetBoolField(TEXT("capability_fallback"), cap_fb) && !cap_fb);

        for (int i = 0; i < kFrames; ++i) {
            if (pause_mid_run && i == kPauseBeforeFrame) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1850));
            }
            SetSphereMaterialStep158(srv, req_id, sphere_id, i);
            CallMcp158(srv, req_id, "world_tick", R"({"dt":0.0333333333,"steps":1})");
            auto cap_res = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(cap_res);
            CHECK(rm.ok);
            CHECK_EQ(rm.effective_tier, std::string("low"));
            CHECK_EQ(rm.resolution_divisor, 4u);
            CHECK_EQ(rm.internal_width, static_cast<uint32_t>(kW / 4));
            CHECK_EQ(rm.internal_height, static_cast<uint32_t>(kH / 4));
        }

        auto fin = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
        CHECK(!is_err);
        CHECK(fin.IsValid());
        double trans = -1.0;
        CHECK(fin->TryGetNumberField(TEXT("rt_tier_transitions"), trans) && static_cast<int>(trans) == 0);
        bool restored = false;
        CHECK(fin->TryGetBoolField(TEXT("rt_policy_restored"), restored) && restored);
        // Verify prior Auto CVar policy was restored after finish!
        CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 1);
        CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), -1);

        const TArray<TSharedPtr<FJsonValue>>* frames_arr = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("frames"), frames_arr) && frames_arr && frames_arr->Num() == kFrames);
        for (int i = 0; i < kFrames; ++i) {
            const ParsedRtMeta158 rm = ExtractRtMeta158((*frames_arr)[i]->AsObject());
            CHECK(rm.ok);
            CHECK_EQ(rm.effective_tier, std::string("low"));
            CHECK_EQ(rm.resolution_divisor, 4u);
            CHECK_EQ(rm.internal_width, static_cast<uint32_t>(kW / 4));
            CHECK_EQ(rm.internal_height, static_cast<uint32_t>(kH / 4));
        }

        std::vector<FVioRawFramedReadFrame> read_frames;
        std::string rerr;
        CHECK(ReadRawFramedStreamFile(stream_path, read_frames, &rerr));
        CHECK_EQ(read_frames.size(), static_cast<size_t>(kFrames));
        for (auto& rf : read_frames) {
            out_rgba_frames.push_back(std::move(rf.rgba8));
        }
        srv.Shutdown();
    };

    std::vector<std::vector<uint8_t>> pairB_fast, pairB_paused;
    runPinnedSeq("pairB_fast", false, pairB_fast);
    runPinnedSeq("pairB_paused", true, pairB_paused);
    CHECK_EQ(pairB_fast.size(), static_cast<size_t>(kFrames));
    CHECK_EQ(pairB_paused.size(), static_cast<size_t>(kFrames));
    int pairB_exact = 0;
    for (int i = 0; i < kFrames; ++i) {
        CHECK_EQ(pairB_fast[i].size(), pairB_paused[i].size());
        if (std::memcmp(pairB_fast[i].data(), pairB_paused[i].data(), pairB_fast[i].size()) == 0) {
            ++pairB_exact;
        }
    }
    CHECK_EQ(pairB_exact, kFrames);

    // Run C: Deliberately changing tier switches + real Auto mode tracking on render_frame_and_capture
    {
        McpServer srv;
        int req_id = 0;
        CHECK(InitMetalMcp158(srv, req_id, kW, kH));
        SetupIssue158SphereScene(srv, req_id);

        struct StepExpect {
            int rt_mode;
            int rt_q;
            const char* policy;
            const char* tier;
            const char* reason;
            uint32_t div;
        };
        const StepExpect steps[] = {
            {1, 1, "fixed_low",    "low",    "user_quality_override_low",    4u},
            {1, 2, "fixed_medium", "medium", "user_quality_override_medium", 2u},
            {1, 3, "fixed_high",   "high",   "user_quality_override_high",   2u},
            {0, 0, "fixed_off",    "off",    "disabled_by_r_raytracing_0",   0u},
            {1, -1, "auto",        nullptr,  nullptr,                        0u},
        };
        for (int s = 0; s < 5; ++s) {
            CallMcp158(srv, req_id, "console_set_cvar",
                       "{\"name\":\"r.RayTracing\",\"int_val\":" + std::to_string(steps[s].rt_mode) + "}");
            CallMcp158(srv, req_id, "console_set_cvar",
                       "{\"name\":\"r.RayTracing.Quality\",\"int_val\":" + std::to_string(steps[s].rt_q) + "}");
            const std::string out_png = (fs::path(base_dir) / ("runC_" + std::to_string(s) + ".png")).string();
            bool is_err = false;
            auto res = CallMcp158(srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(out_png) +
                                  "\",\"width\":" + std::to_string(kW) +
                                  ",\"height\":" + std::to_string(kH) + "}",
                                  &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(res);
            CHECK(rm.ok);
            CHECK_EQ(rm.policy, std::string(steps[s].policy));
            if (steps[s].tier) {
                CHECK_EQ(rm.effective_tier, std::string(steps[s].tier));
                CHECK_EQ(rm.selection_reason, std::string(steps[s].reason));
                CHECK_EQ(rm.resolution_divisor, steps[s].div);
                CHECK_EQ(rm.internal_width, steps[s].div ? static_cast<uint32_t>(kW / steps[s].div) : 0u);
                CHECK_EQ(rm.internal_height, steps[s].div ? static_cast<uint32_t>(kH / steps[s].div) : 0u);
            } else {
                // Auto resumed
                CHECK(rm.effective_tier == "high" || rm.effective_tier == "medium" || rm.effective_tier == "low");
                CHECK(rm.selection_reason.find("auto_") == 0u);
                CHECK(rm.resolution_divisor == 2u || rm.resolution_divisor == 4u);
                CHECK_EQ(rm.internal_width, static_cast<uint32_t>(kW) / rm.resolution_divisor);
                CHECK_EQ(rm.internal_height, static_cast<uint32_t>(kH) / rm.resolution_divisor);
            }
            // Cross-check against introspect_runtime.rhi.ray_tracing
            auto intr = CallMcp158(srv, req_id, "introspect_runtime", "{}");
            const TSharedPtr<FJsonObject>* rhi_ptr = nullptr;
            const TSharedPtr<FJsonObject>* rt_ptr = nullptr;
            CHECK(intr->TryGetObjectField(TEXT("rhi"), rhi_ptr) && rhi_ptr && rhi_ptr->IsValid());
            CHECK((*rhi_ptr)->TryGetObjectField(TEXT("ray_tracing"), rt_ptr) && rt_ptr && rt_ptr->IsValid());
            FString intr_tier, intr_reason, intr_accel;
            double intr_div = -1.0;
            CHECK((*rt_ptr)->TryGetStringField(TEXT("quality_tier"), intr_tier));
            CHECK((*rt_ptr)->TryGetStringField(TEXT("quality_reason"), intr_reason));
            CHECK((*rt_ptr)->TryGetStringField(TEXT("acceleration_tier"), intr_accel));
            CHECK((*rt_ptr)->TryGetNumberField(TEXT("resolution_divisor"), intr_div));
            CHECK_EQ(rm.effective_tier, intr_tier.Std());
            CHECK_EQ(rm.selection_reason, intr_reason.Std());
            CHECK_EQ(rm.acceleration_tier, intr_accel.Std());
            CHECK_EQ(rm.resolution_divisor, static_cast<uint32_t>(intr_div));
        }

        // Also test render_frame_and_capture scoped pin_rt_tier & rt_quality alias restore across all modes
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":0})");
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.Quality","int_val":-1})");
        {
            const std::string p1 = (fs::path(base_dir) / "runC_pin.png").string();
            bool is_err = false;
            auto res = CallMcp158(srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(p1) +
                                  "\",\"pin_rt_tier\":\"low\",\"warmup_frames\":1}",
                                  &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(res);
            CHECK(rm.ok);
            CHECK_EQ(rm.effective_tier, std::string("low"));
            CHECK_EQ(rm.resolution_divisor, 4u);
            bool restored = false;
            CHECK(res->TryGetBoolField(TEXT("rt_policy_restored"), restored) && restored);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 0);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), -1);
        }
        {
            const std::string p2 = (fs::path(base_dir) / "runC_alias.png").string();
            bool is_err = false;
            auto res = CallMcp158(srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(p2) +
                                  "\",\"rt_quality\":2}",
                                  &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(res);
            CHECK(rm.ok);
            CHECK_EQ(rm.effective_tier, std::string("medium"));
            CHECK_EQ(rm.resolution_divisor, 2u);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 0);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), -1);
        }
        {
            // pin_rt_tier=-1 (auto) overrides r.RayTracing=0 temporarily and restores back to (0,-1)
            const std::string p3 = (fs::path(base_dir) / "runC_auto_int.png").string();
            bool is_err = false;
            auto res = CallMcp158(srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(p3) +
                                  "\",\"pin_rt_tier\":-1}",
                                  &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(res);
            CHECK(rm.ok);
            CHECK_EQ(rm.policy, std::string("auto"));
            CHECK(rm.effective_tier != "off");
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 0);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), -1);
        }
        {
            // pin_rt_tier=0 (off) when prior CVar is active (1, 2) restores back to (1, 2)
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":1})");
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.Quality","int_val":2})");
            const std::string p4 = (fs::path(base_dir) / "runC_off_int.png").string();
            bool is_err = false;
            auto res = CallMcp158(srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(p4) +
                                  "\",\"pin_rt_tier\":0}",
                                  &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(res);
            CHECK(rm.ok);
            CHECK_EQ(rm.policy, std::string("fixed_off"));
            CHECK_EQ(rm.effective_tier, std::string("off"));
            CHECK_EQ(rm.resolution_divisor, 0u);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 1);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), 2);
        }
        srv.Shutdown();
    }

    std::printf("  [Issue158 DelayedReaderPair Metal] PairA(fixed CVar)=%d/%d bit-exact, PairB(pin_rt_tier=low)=%d/%d bit-exact, RunC(tier transitions + introspect parity)=PASS\n",
                pairA_exact, kFrames, pairB_exact, kFrames);
#endif
}

// ============================================================================
// 2. Async capture_sequence with backed-up staging/encode queue preserves exact
//    submission-time RT metadata across mid-sequence tier switches AND real Auto
//    demotion/promotion without extra GPU synchronization
// ============================================================================
OOO_TEST(Issue158_AsyncCaptureBackedUpQueue_PreservesSubmissionTimeRtMetadata_Metal) {
#if defined(__APPLE__)
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_raytracing_api) {
        return;
    }

    ScopedRtCvars158 cvar_guard;
    const std::string base_dir = (fs::temp_directory_path() / ("ooo_issue158_queue_" + Uuid7::New().ToString())).string();
    fs::create_directories(base_dir);
    struct DirCleanup {
        std::string p;
        ~DirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{base_dir};

    constexpr int kW = 640;
    constexpr int kH = 360;

    // Part A: 16 frames with slow destination (write_delay_ms=15.0) switching Low -> Medium -> Off -> High
    //         while earlier frames are backed up in staging/encode queue!
    {
        McpServer srv;
        int req_id = 0;
        CHECK(InitMetalMcp158(srv, req_id, kW, kH));
        const std::string sphere_id = SetupIssue158SphereScene(srv, req_id);

        const std::string stream_path = (fs::path(base_dir) / "backed_up_switches.oooraw").string();
        bool is_err = false;
        auto st = CallMcp158(srv, req_id, "capture_sequence",
                             "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                             JsonEsc158(stream_path) + "\",\"width\":" + std::to_string(kW) +
                             ",\"height\":" + std::to_string(kH) +
                             ",\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,\"write_delay_ms\":15.0}",
                             &is_err);
        CHECK(!is_err);
        CHECK(st.IsValid());

        struct ExpectedFrame {
            const char* policy;
            const char* requested;
            const char* effective;
            const char* reason;
            uint32_t div;
            uint32_t iw;
            uint32_t ih;
        };
        std::vector<ExpectedFrame> expected(16);
        std::vector<ParsedRtMeta158> submitted_meta(16);
        uint32_t max_observed_encode_depth = 0u;

        for (int i = 0; i < 16; ++i) {
            int rt_mode = 1;
            int rt_q = 1;
            ExpectedFrame ef{};
            if (i < 4) {
                rt_mode = 1; rt_q = 1;
                ef = {"fixed_low", "low", "low", "user_quality_override_low", 4u, static_cast<uint32_t>(kW / 4), static_cast<uint32_t>(kH / 4)};
            } else if (i < 8) {
                rt_mode = 1; rt_q = 2;
                ef = {"fixed_medium", "medium", "medium", "user_quality_override_medium", 2u, static_cast<uint32_t>(kW / 2), static_cast<uint32_t>(kH / 2)};
            } else if (i < 12) {
                rt_mode = 0; rt_q = 0;
                ef = {"fixed_off", "off", "off", "disabled_by_r_raytracing_0", 0u, 0u, 0u};
            } else {
                rt_mode = 1; rt_q = 3;
                ef = {"fixed_high", "high", "high", "user_quality_override_high", 2u, static_cast<uint32_t>(kW / 2), static_cast<uint32_t>(kH / 2)};
            }
            expected[static_cast<size_t>(i)] = ef;

            CallMcp158(srv, req_id, "console_set_cvar",
                       "{\"name\":\"r.RayTracing\",\"int_val\":" + std::to_string(rt_mode) + "}");
            CallMcp158(srv, req_id, "console_set_cvar",
                       "{\"name\":\"r.RayTracing.Quality\",\"int_val\":" + std::to_string(rt_q) + "}");
            SetSphereMaterialStep158(srv, req_id, sphere_id, i);
            auto cap_res = CallMcp158(srv, req_id, "capture_sequence",
                                      R"({"action":"capture","advance_ticks":1,"dt":0.0333333333})",
                                      &is_err);
            CHECK(!is_err);
            CHECK(cap_res.IsValid());
            double eq_depth = 0.0;
            if (cap_res->TryGetNumberField(TEXT("encode_queue_depth"), eq_depth)) {
                max_observed_encode_depth = std::max(max_observed_encode_depth, static_cast<uint32_t>(eq_depth));
            }
            const ParsedRtMeta158 rm = ExtractRtMeta158(cap_res);
            CHECK(rm.ok);
            CHECK_EQ(rm.policy, std::string(ef.policy));
            CHECK_EQ(rm.requested_tier, std::string(ef.requested));
            CHECK_EQ(rm.effective_tier, std::string(ef.effective));
            CHECK_EQ(rm.selection_reason, std::string(ef.reason));
            CHECK_EQ(rm.resolution_divisor, ef.div);
            CHECK_EQ(rm.internal_width, ef.iw);
            CHECK_EQ(rm.internal_height, ef.ih);
            CHECK(!rm.capability_fallback);
            submitted_meta[static_cast<size_t>(i)] = rm;

            if (i == 5) {
                auto stat = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"status"})", &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 last_m = ExtractRtMeta158(stat, "last_rt_metadata");
                CHECK(last_m.ok);
                CHECK_EQ(last_m.effective_tier, std::string("medium"));
                CHECK_EQ(last_m.resolution_divisor, 2u);
            }
        }

        auto fin = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
        CHECK(!is_err);
        CHECK(fin.IsValid());
        bool ok_flag = false;
        CHECK(fin->TryGetBoolField(TEXT("ok"), ok_flag) && ok_flag);
        double completed = 0.0, failed = 0.0, transitions = 0.0, peak_stg = 0.0, peak_eq = 0.0, bp_waits = 0.0;
        CHECK(fin->TryGetNumberField(TEXT("completed_frames"), completed) && static_cast<int>(completed) == 16);
        CHECK(fin->TryGetNumberField(TEXT("failed_frames"), failed) && static_cast<int>(failed) == 0);
        CHECK(fin->TryGetNumberField(TEXT("rt_tier_transitions"), transitions) && static_cast<int>(transitions) == 3);
        fin->TryGetNumberField(TEXT("peak_staging_in_flight"), peak_stg);
        fin->TryGetNumberField(TEXT("peak_encode_queue_depth"), peak_eq);
        fin->TryGetNumberField(TEXT("backpressure_waits"), bp_waits);
        // Confirm the queue actually backed up while tiers were switching!
        CHECK(peak_eq >= 2.0 || bp_waits >= 1.0 || max_observed_encode_depth >= 2u);

        const TArray<TSharedPtr<FJsonValue>>* frames_arr = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("frames"), frames_arr) && frames_arr && frames_arr->Num() == 16);
        std::printf("  [Issue158 BackedUpQueue PartA] peak_stg=%.0f peak_encode_q=%.0f bp_waits=%.0f transitions=%.0f\n",
                    peak_stg, peak_eq, bp_waits, transitions);
        for (int i = 0; i < 16; ++i) {
            auto fo = (*frames_arr)[i]->AsObject();
            double seq_idx = -1.0;
            CHECK(fo->TryGetNumberField(TEXT("seq_index"), seq_idx) && static_cast<int>(seq_idx) == i);
            const ParsedRtMeta158 fm = ExtractRtMeta158(fo);
            const auto& ef = expected[static_cast<size_t>(i)];
            const auto& sm = submitted_meta[static_cast<size_t>(i)];
            CHECK(fm.ok);
            CHECK_EQ(fm.policy, std::string(ef.policy));
            CHECK_EQ(fm.requested_tier, std::string(ef.requested));
            CHECK_EQ(fm.effective_tier, std::string(ef.effective));
            CHECK_EQ(fm.selection_reason, std::string(ef.reason));
            CHECK_EQ(fm.resolution_divisor, ef.div);
            CHECK_EQ(fm.internal_width, ef.iw);
            CHECK_EQ(fm.internal_height, ef.ih);
            CHECK_EQ(fm.effective_tier, sm.effective_tier);
            CHECK_EQ(fm.selection_reason, sm.selection_reason);
            CHECK_EQ(fm.resolution_divisor, sm.resolution_divisor);
            if (i == 0 || i == 4 || i == 8 || i == 12 || i == 15) {
                std::printf("    seq=%2d tier=%-6s div=%u internal=%ux%u reason=%s\n",
                            i, fm.effective_tier.c_str(), fm.resolution_divisor,
                            fm.internal_width, fm.internal_height, fm.selection_reason.c_str());
            }
        }
        srv.Shutdown();
    }

    // Part B: Real Auto tier promotion mid-sequence inside a backed-up capture_sequence!
    {
        McpServer srv;
        int req_id = 0;
        // Use 1920x1080 during Auto overload so GPU time exceeds the 1.0 ms min target budget even on fast GPUs
        CHECK(InitMetalMcp158(srv, req_id, 1920, 1080));
        const std::string sphere_id = SetupIssue158SphereScene(srv, req_id);
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":1})");
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.Quality","int_val":-1})");
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.TargetFrameMs","float_val":1.0})");

        // Prime until Auto demotes at least one tier below its initial ceiling (e.g. High->Medium or Medium->Low)
        std::string initial_auto_tier;
        std::string demoted_auto_tier;
        for (int p = 0; p < 40; ++p) {
            FrameMetrics fm{};
            CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
            const auto& rm = srv.GetRenderer()->LastSubmittedRtMetadata();
            if (p == 0) initial_auto_tier = rm.effective_tier;
            if (rm.effective_tier != initial_auto_tier && rm.effective_tier != "off") {
                demoted_auto_tier = rm.effective_tier;
                break;
            }
        }

        // Now start backed-up capture_sequence in Auto mode and relax budget to trigger real Auto promotion mid-sequence!
        const std::string auto_stream = (fs::path(base_dir) / "backed_up_auto_promo.oooraw").string();
        bool is_err = false;
        auto st = CallMcp158(srv, req_id, "capture_sequence",
                             "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                             JsonEsc158(auto_stream) + "\",\"width\":640,\"height\":360"
                             ",\"max_staging_buffers\":4,\"max_encode_queue\":4,\"worker_threads\":2,\"write_delay_ms\":15.0}",
                             &is_err);
        CHECK(!is_err);

        // Relax target frame time so sustained headroom triggers real Auto promotion after settle + 12 headroom frames
        CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.RayTracing.TargetFrameMs","float_val":33.3})");

        constexpr int kAutoFrames = 24;
        std::vector<ParsedRtMeta158> step_metas;
        step_metas.reserve(kAutoFrames);
        bool saw_auto_promo_reason = false;
        for (int i = 0; i < kAutoFrames; ++i) {
            SetSphereMaterialStep158(srv, req_id, sphere_id, i);
            auto cap_res = CallMcp158(srv, req_id, "capture_sequence",
                                      R"({"action":"capture","advance_ticks":1,"dt":0.0333333333})",
                                      &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 rm = ExtractRtMeta158(cap_res);
            CHECK(rm.ok);
            CHECK_EQ(rm.policy, std::string("auto"));
            CHECK_EQ(rm.requested_tier, std::string("auto"));
            if (rm.selection_reason.find("auto_promoted_sustained_headroom_") == 0u) {
                saw_auto_promo_reason = true;
            }
            step_metas.push_back(rm);
        }

        auto fin = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
        CHECK(!is_err);
        const TArray<TSharedPtr<FJsonValue>>* frames_arr = nullptr;
        CHECK(fin->TryGetArrayField(TEXT("frames"), frames_arr) && frames_arr && frames_arr->Num() == kAutoFrames);
        for (int i = 0; i < kAutoFrames; ++i) {
            const ParsedRtMeta158 fm = ExtractRtMeta158((*frames_arr)[i]->AsObject());
            const auto& sm = step_metas[static_cast<size_t>(i)];
            CHECK(fm.ok);
            CHECK_EQ(fm.policy, sm.policy);
            CHECK_EQ(fm.effective_tier, sm.effective_tier);
            CHECK_EQ(fm.selection_reason, sm.selection_reason);
            CHECK_EQ(fm.resolution_divisor, sm.resolution_divisor);
            CHECK_EQ(fm.internal_width, sm.internal_width);
            CHECK_EQ(fm.internal_height, sm.internal_height);
        }
        double auto_trans = 0.0, auto_peak_stg = 0.0, auto_peak_eq = 0.0, auto_bp = 0.0;
        CHECK(fin->TryGetNumberField(TEXT("rt_tier_transitions"), auto_trans));
        fin->TryGetNumberField(TEXT("peak_staging_in_flight"), auto_peak_stg);
        fin->TryGetNumberField(TEXT("peak_encode_queue_depth"), auto_peak_eq);
        fin->TryGetNumberField(TEXT("backpressure_waits"), auto_bp);
        CHECK(auto_peak_eq >= 2.0 || auto_bp >= 1.0);
        int promo_seq = -1;
        std::string promo_reason;
        for (int i = 0; i < kAutoFrames; ++i) {
            if (step_metas[static_cast<size_t>(i)].selection_reason.find("auto_promoted_sustained_headroom_") == 0u) {
                promo_seq = i;
                promo_reason = step_metas[static_cast<size_t>(i)].selection_reason;
                break;
            }
        }
        std::printf("  [Issue158 BackedUpQueue PartB Auto] init=%s demoted=%s promo_seq=%d(%s) peak_stg=%.0f peak_q=%.0f bp=%.0f transitions=%.0f\n",
                    initial_auto_tier.c_str(),
                    demoted_auto_tier.empty() ? "(none)" : demoted_auto_tier.c_str(),
                    promo_seq,
                    promo_reason.empty() ? "none" : promo_reason.c_str(),
                    auto_peak_stg, auto_peak_eq, auto_bp, auto_trans);
        // If GPU load caused real demotion, we MUST have observed real mid-sequence promotion!
        if (!demoted_auto_tier.empty()) {
            CHECK(saw_auto_promo_reason);
            CHECK(auto_trans >= 1.0);
        }
        srv.Shutdown();
    }
#endif
}

// ============================================================================
// 3. Reproducible pin + warmup + capability fallback + guaranteed CVar restore
//    on ALL exit paths + mid-session RegisterConsoleVariable pointer stability
// ============================================================================
OOO_TEST(Issue158_ReproduciblePinWarmupFallbackAndRestoreOnAllExitPaths_Metal) {
    ScopedRtCvars158 cvar_guard;

    // ------------------------------------------------------------------------
    // 3A. Unit tests for capability fallback & PreviewCaptureRtMetadata / BuildCaptureRtMetadata
    // ------------------------------------------------------------------------
    {
        // (1) !api_supported (Paravirtual Metal / WARP) requesting Low/Medium/High/Auto -> Off + capability_fallback=true
        GpuRayTracingProbeInput pv{};
        pv.backend = RHIBackendType::Metal3;
        pv.device_name = "Apple Paravirtual device";
        pv.available = true;
        pv.is_paravirtual = true;
        pv.api_supported = true;
        const GpuRayTracingCapabilities pv_cap = ClassifyRayTracingCapabilities(pv);
        CHECK(!pv_cap.api_supported);
        CHECK_EQ(pv_cap.acceleration_tier, ERayTracingAccelerationTier::Unsupported);

        for (int q : {-1, 1, 2, 3}) {
            GpuRtBudgetInput bi{};
            bi.caps = pv_cap;
            bi.rt_cvar_mode = 1;
            bi.quality_override = q;
            bi.render_width = 1280u;
            bi.render_height = 720u;
            const FVioCaptureRtMetadata m = PreviewCaptureRtMetadata(bi);
            CHECK(m.valid);
            CHECK_EQ(m.effective_tier, std::string("off"));
            CHECK_EQ(m.selection_reason, std::string("backend_rt_api_unsupported"));
            CHECK_EQ(m.acceleration_tier, std::string("unsupported"));
            CHECK_EQ(m.resolution_divisor, 0u);
            CHECK_EQ(m.internal_width, 0u);
            CHECK_EQ(m.internal_height, 0u);
            CHECK(m.capability_fallback);
        }

        // Requesting Off on !api_supported is NOT a fallback
        {
            GpuRtBudgetInput bi{};
            bi.caps = pv_cap;
            bi.rt_cvar_mode = 0;
            bi.quality_override = 0;
            const FVioCaptureRtMetadata m = PreviewCaptureRtMetadata(bi);
            CHECK(m.valid);
            CHECK_EQ(m.policy, std::string("fixed_off"));
            CHECK_EQ(m.requested_tier, std::string("off"));
            CHECK_EQ(m.effective_tier, std::string("off"));
            CHECK(!m.capability_fallback);
        }

        // (2) ShaderEmulated (Apple M2): Auto caps at Medium (no fallback), explicit High honors override
        GpuRayTracingProbeInput m2{};
        m2.backend = RHIBackendType::Metal3;
        m2.device_name = "Apple M2 Ultra";
        m2.available = true;
        m2.api_supported = true;
        m2.is_apple_gpu = true;
        m2.supports_apple9_plus = false;
        const GpuRayTracingCapabilities m2_cap = ClassifyRayTracingCapabilities(m2);
        CHECK(m2_cap.api_supported);
        CHECK_EQ(m2_cap.acceleration_tier, ERayTracingAccelerationTier::ShaderEmulated);
        {
            GpuRtBudgetInput bi{};
            bi.caps = m2_cap;
            bi.rt_cvar_mode = 1;
            bi.quality_override = -1;
            bi.render_width = 1920u;
            bi.render_height = 1080u;
            bi.measured_gpu_ms = 5.0;
            const FVioCaptureRtMetadata m = PreviewCaptureRtMetadata(bi);
            CHECK_EQ(m.policy, std::string("auto"));
            CHECK_EQ(m.effective_tier, std::string("medium"));
            CHECK_EQ(m.acceleration_tier, std::string("shader_emulated"));
            CHECK_EQ(m.resolution_divisor, 2u);
            CHECK_EQ(m.internal_width, 960u);
            CHECK_EQ(m.internal_height, 540u);
            CHECK(!m.capability_fallback);
        }
        {
            GpuRtBudgetInput bi{};
            bi.caps = m2_cap;
            bi.rt_cvar_mode = 1;
            bi.quality_override = 3;
            bi.render_width = 1920u;
            bi.render_height = 1080u;
            const FVioCaptureRtMetadata m = PreviewCaptureRtMetadata(bi);
            CHECK_EQ(m.policy, std::string("fixed_high"));
            CHECK_EQ(m.requested_tier, std::string("high"));
            CHECK_EQ(m.effective_tier, std::string("high"));
            CHECK(!m.capability_fallback);
        }

        // (3) Runtime rt_pipeline_unavailable (has_tlas=true, pass_ran=false) -> capability_fallback=true
        //     vs empty scene no_live_tlas_geometry (has_tlas=false, pass_ran=false) -> capability_fallback=false
        {
            GpuRtBudgetInput bi{};
            bi.caps = m2_cap;
            bi.rt_cvar_mode = 1;
            bi.quality_override = 2;
            bi.render_width = 1280u;
            bi.render_height = 720u;
            const GpuRtBudget b = SelectRayTracingBudget(bi);
            const FVioCaptureRtMetadata m_unavail = BuildCaptureRtMetadata(
                b, 1, 2, true, m2_cap, false /*pass_ran*/, true /*has_tlas*/);
            CHECK_EQ(m_unavail.effective_tier, std::string("off"));
            CHECK_EQ(m_unavail.selection_reason, std::string("rt_pipeline_unavailable"));
            CHECK(m_unavail.capability_fallback);

            const FVioCaptureRtMetadata m_notlas = BuildCaptureRtMetadata(
                b, 1, 2, true, m2_cap, false /*pass_ran*/, false /*has_tlas*/);
            CHECK_EQ(m_notlas.effective_tier, std::string("off"));
            CHECK_EQ(m_notlas.selection_reason, std::string("no_live_tlas_geometry"));
            CHECK(!m_notlas.capability_fallback);
        }

        // (4) Synthetic budget demotion (explicit fixed High demoted to Medium by capability) -> capability_fallback=true
        {
            GpuRtBudget demoted_b{};
            demoted_b.tier = ERayTracingQualityTier::Medium;
            demoted_b.resolution_divisor = 2u;
            demoted_b.internal_width = 960u;
            demoted_b.internal_height = 540u;
            demoted_b.selection_reason = "capability_clamped_medium";
            const FVioCaptureRtMetadata m_demoted = BuildCaptureRtMetadata(
                demoted_b, 1, 3, true, m2_cap, true /*pass_ran*/, true /*has_tlas*/);
            CHECK_EQ(m_demoted.policy, std::string("fixed_high"));
            CHECK_EQ(m_demoted.requested_tier, std::string("high"));
            CHECK_EQ(m_demoted.effective_tier, std::string("medium"));
            CHECK(m_demoted.capability_fallback);
        }
    }

#if defined(__APPLE__)
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_raytracing_api) {
        return;
    }

    const std::string base_dir = (fs::temp_directory_path() / ("ooo_issue158_restore_" + Uuid7::New().ToString())).string();
    fs::create_directories(base_dir);
    struct DirCleanup {
        std::string p;
        ~DirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{base_dir};

    // Create a regular file whose path acts as a non-directory blocker to force unwritable child paths portably
    const std::string blocker_file = (fs::path(base_dir) / "not_a_dir").string();
    {
        std::ofstream bf(blocker_file, std::ios::binary);
        bf << "blocker";
    }

    auto setSentinel = [](int rt_val, int q_val) {
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->Set(rt_val, ECVF_SetByCode);
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->Set(q_val, ECVF_SetByCode);
    };
    auto checkSentinel = [&](int expected_rt, int expected_q) {
        CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), expected_rt);
        CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), expected_q);
    };

    // ------------------------------------------------------------------------
    // 3B. Guaranteed policy restoration on ALL 6 exit paths + schema check
    // ------------------------------------------------------------------------
    {
        McpServer srv;
        int req_id = 0;
        CHECK(InitMetalMcp158(srv, req_id, 640, 360));
        SetupIssue158SphereScene(srv, req_id);

        // Verify tools/list still reports exactly 122 tools and exposes valid typed schemas for pin_rt_tier / warmup_frames
        {
            auto tl = ParseObj158(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":999,"method":"tools/list"})"));
            CHECK(tl.IsValid());
            const TSharedPtr<FJsonObject>* res_ptr = nullptr;
            CHECK(tl->TryGetObjectField(TEXT("result"), res_ptr) && res_ptr && res_ptr->IsValid());
            const TArray<TSharedPtr<FJsonValue>>* tools = nullptr;
            CHECK((*res_ptr)->TryGetArrayField(TEXT("tools"), tools) && tools);
            CHECK_EQ(tools->Num(), 122);
            int checked_capture_schemas = 0;
            for (int32 ti = 0; ti < tools->Num(); ++ti) {
                auto to = (*tools)[ti]->AsObject();
                FString tname;
                if (!to.IsValid() || !to->TryGetStringField(TEXT("name"), tname)) continue;
                if (tname.Std() != "render_frame_and_capture" && tname.Std() != "capture_sequence") continue;
                const TSharedPtr<FJsonObject>* schema_ptr = nullptr;
                const TSharedPtr<FJsonObject>* props_ptr = nullptr;
                CHECK(to->TryGetObjectField(TEXT("inputSchema"), schema_ptr) && schema_ptr && schema_ptr->IsValid());
                CHECK((*schema_ptr)->TryGetObjectField(TEXT("properties"), props_ptr) && props_ptr && props_ptr->IsValid());
                for (const char* pfield : {"pin_rt_tier", "rt_quality"}) {
                    const TSharedPtr<FJsonObject>* pf_ptr = nullptr;
                    CHECK((*props_ptr)->TryGetObjectField(FString(pfield), pf_ptr) && pf_ptr && pf_ptr->IsValid());
                    const TArray<TSharedPtr<FJsonValue>>* type_arr = nullptr;
                    CHECK((*pf_ptr)->TryGetArrayField(TEXT("type"), type_arr) && type_arr && type_arr->Num() == 2);
                }
                const TSharedPtr<FJsonObject>* wf_ptr = nullptr;
                CHECK((*props_ptr)->TryGetObjectField(TEXT("warmup_frames"), wf_ptr) && wf_ptr && wf_ptr->IsValid());
                double wf_min = -1.0, wf_max = -1.0;
                CHECK((*wf_ptr)->TryGetNumberField(TEXT("minimum"), wf_min) && wf_min == 0.0);
                CHECK((*wf_ptr)->TryGetNumberField(TEXT("maximum"), wf_max) && wf_max == 120.0);
                ++checked_capture_schemas;
            }
            CHECK_EQ(checked_capture_schemas, 2);
        }

        // (a) Restore on finish (with warmup_frames=4 applied AFTER pinning!)
        setSentinel(0, 2);
        {
            const std::string sp = (fs::path(base_dir) / "path_a_finish.oooraw").string();
            bool is_err = false;
            auto st = CallMcp158(srv, req_id, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                 JsonEsc158(sp) + "\",\"pin_rt_tier\":\"LOW\",\"warmup_frames\":4}",
                                 &is_err);
            CHECK(!is_err);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 1);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), 1);
            const ParsedRtMeta158 srm = ExtractRtMeta158(st);
            CHECK(srm.ok);
            CHECK_EQ(srm.effective_tier, std::string("low"));
            CHECK_EQ(srm.resolution_divisor, 4u);
            CHECK(!srm.capability_fallback);

            // status before finish reports pinned_rt_tier="low", rt_policy_restored=false, and no last_rt_metadata yet
            auto stat0 = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"status"})", &is_err);
            CHECK(!is_err);
            FString pin_s;
            bool rest_b = true;
            CHECK(stat0->TryGetStringField(TEXT("pinned_rt_tier"), pin_s) && pin_s.Std() == "low");
            CHECK(stat0->TryGetBoolField(TEXT("rt_policy_restored"), rest_b) && !rest_b);
            CHECK(!ExtractRtMeta158(stat0, "last_rt_metadata").ok);

            // Duplicate start while active MUST fail WITHOUT clobbering active pin or CVars!
            bool dup_err = false;
            CallMcp158(srv, req_id, "capture_sequence",
                       R"({"action":"start","pin_rt_tier":"high"})", &dup_err);
            CHECK(dup_err);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 1);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), 1);

            auto cap_r = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 crm = ExtractRtMeta158(cap_r);
            CHECK(crm.ok && crm.effective_tier == "low" && crm.resolution_divisor == 4u);

            // status after capture reports last_rt_metadata
            auto stat1 = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"status"})", &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 lrm = ExtractRtMeta158(stat1, "last_rt_metadata");
            CHECK(lrm.ok && lrm.effective_tier == "low" && lrm.resolution_divisor == 4u);

            auto fin = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
            CHECK(!is_err);
            CHECK(fin->TryGetBoolField(TEXT("rt_policy_restored"), rest_b) && rest_b);
            checkSentinel(0, 2);
        }

        // (b) Restore on cancel (using rt_quality integer alias = 2 -> medium)
        setSentinel(0, 3);
        {
            const std::string sp = (fs::path(base_dir) / "path_b_cancel.oooraw").string();
            bool is_err = false;
            auto st = CallMcp158(srv, req_id, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                 JsonEsc158(sp) + "\",\"rt_quality\":2,\"warmup_frames\":2,\"write_delay_ms\":20.0}",
                                 &is_err);
            CHECK(!is_err);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 1);
            CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), 2);

            auto cap_r = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
            CHECK(!is_err);
            auto can = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"cancel"})", &is_err);
            CHECK(!is_err);
            bool rest_b = false;
            CHECK(can->TryGetBoolField(TEXT("rt_policy_restored"), rest_b) && rest_b);
            const TArray<TSharedPtr<FJsonValue>>* frames_arr = nullptr;
            CHECK(can->TryGetArrayField(TEXT("frames"), frames_arr) && frames_arr && frames_arr->Num() == 1);
            const ParsedRtMeta158 fm = ExtractRtMeta158((*frames_arr)[0]->AsObject());
            CHECK(fm.ok && fm.effective_tier == "medium" && fm.resolution_divisor == 2u);
            checkSentinel(0, 3);
        }

        // (c) Restore / untouched on failed capture_sequence(start) (unwritable stream_path)
        setSentinel(0, 1);
        {
            const std::string bad_stream = (fs::path(blocker_file) / "cannot_open.oooraw").string();
            bool is_err = false;
            auto st = CallMcp158(srv, req_id, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                 JsonEsc158(bad_stream) + "\",\"pin_rt_tier\":\"high\",\"warmup_frames\":2}",
                                 &is_err);
            CHECK(is_err);
            checkSentinel(0, 1);
        }

        // (d) Reject invalid pin_rt_tier / rt_quality / warmup_frames cleanly BEFORE mutating any CVar
        setSentinel(0, 2);
        {
            const char* bad_args[] = {
                R"({"action":"start","pin_rt_tier":"ultra"})",
                R"({"action":"start","pin_rt_tier":""})",
                R"({"action":"start","pin_rt_tier":99})",
                R"({"action":"start","pin_rt_tier":-2})",
                R"({"action":"start","pin_rt_tier":1.5})",
                R"({"action":"start","pin_rt_tier":true})",
                R"({"action":"start","pin_rt_tier":"low","rt_quality":"high"})",
                R"({"action":"start","pin_rt_tier":"low","warmup_frames":-1})",
                R"({"action":"start","pin_rt_tier":"low","warmup_frames":121})",
                R"({"action":"start","pin_rt_tier":"low","warmup_frames":"4"})",
                R"({"action":"start","pin_rt_tier":"low","width":-1})",
                R"({"action":"start","pin_rt_tier":"low","width":1e20})",
                R"({"action":"start","pin_rt_tier":"low","width":320.5})",
                R"({"action":"start","pin_rt_tier":"low","width":"640"})",
            };
            for (const char* a : bad_args) {
                bool is_err = false;
                auto r = CallMcp158(srv, req_id, "capture_sequence", a, &is_err);
                CHECK(is_err);
                CHECK(r.IsValid());
                checkSentinel(0, 2);
            }
            // Same validation on render_frame_and_capture
            bool is_err = false;
            CallMcp158(srv, req_id, "render_frame_and_capture", R"({"pin_rt_tier":"bogus"})", &is_err);
            CHECK(is_err);
            checkSentinel(0, 2);
            CallMcp158(srv, req_id, "render_frame_and_capture", R"({"pin_rt_tier":"low","warmup_frames":200})", &is_err);
            CHECK(is_err);
            checkSentinel(0, 2);
            CallMcp158(srv, req_id, "render_frame_and_capture", R"({"pin_rt_tier":"low","width":1e20})", &is_err);
            CHECK(is_err);
            checkSentinel(0, 2);
            CallMcp158(srv, req_id, "render_frame_and_capture", R"({"pin_rt_tier":"low","height":180.5})", &is_err);
            CHECK(is_err);
            checkSentinel(0, 2);
        }

        // (e) Restore on failed render_frame_and_capture write (unwritable output_path)
        setSentinel(0, 3);
        {
            const std::string bad_png = (fs::path(blocker_file) / "cannot_write.png").string();
            bool is_err = false;
            auto r = CallMcp158(srv, req_id, "render_frame_and_capture",
                                "{\"output_path\":\"" + JsonEsc158(bad_png) +
                                "\",\"pin_rt_tier\":\"low\",\"warmup_frames\":2}",
                                &is_err);
            CHECK(is_err);
            checkSentinel(0, 3);
        }

        // --------------------------------------------------------------------
        // 3C. Mid-session IConsoleManager::RegisterConsoleVariable pointer stability
        // --------------------------------------------------------------------
        {
            IConsoleVariable* before_q = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"));
            IConsoleVariable* before_t = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.TargetFrameMs"));
            CHECK(before_q != nullptr);
            CHECK(before_t != nullptr);
            IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->Set(1, ECVF_SetByCode);
            // Render once to ensure Renderer's CachedCVarSlot holds live pointers
            FrameMetrics fm{};
            CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));

            // Re-register mid-session while Renderer is alive — MUST update in-place without freeing ConsoleVarImpl!
            IConsoleVariable* after_q = IConsoleManager::Get().RegisterConsoleVariable(TEXT("r.RayTracing.Quality"), 1);
            IConsoleVariable* after_t = IConsoleManager::Get().RegisterConsoleVariable(TEXT("r.RayTracing.TargetFrameMs"), 12.5f);
            CHECK(after_q == before_q);
            CHECK(after_t == before_t);
            CHECK_EQ(before_q->GetInt(), 1);
            CHECK(std::fabs(before_t->GetFloat() - 12.5f) < 1e-4f);

            // Render immediately using the live Renderer — must not UAF and must observe new value = 1 (Low)!
            CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
            CHECK_EQ(srv.GetRenderer()->LastSubmittedRtMetadata().effective_tier, std::string("low"));
            CHECK_EQ(srv.GetRenderer()->LastSubmittedRtMetadata().resolution_divisor, 4u);
        }

        // --------------------------------------------------------------------
        // 3C2. Adversarial hardening: r.ScreenPercentage preview parity before RenderWorld,
        //      partial-dimension warmup/capture resize, nested pin stack, and failed frame-0
        //      CaptureFrame wall-clock/restore invariants!
        // --------------------------------------------------------------------
        {
            // (1) r.ScreenPercentage = 75 changed BEFORE any RenderWorld sync:
            //     start(warmup_frames=0) preview MUST match frame 0's 240x135 (not stale 320x180)!
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.MetalFX","int_val":1})");
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.ScreenPercentage","int_val":75})");
            {
                const std::string sp = (fs::path(base_dir) / "sp75_preview.oooraw").string();
                bool is_err = false;
                auto st = CallMcp158(srv, req_id, "capture_sequence",
                                     "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                     JsonEsc158(sp) + "\",\"width\":640,\"height\":360,\"pin_rt_tier\":\"medium\",\"warmup_frames\":0}",
                                     &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 srm = ExtractRtMeta158(st);
                CHECK(srm.ok);
                CHECK_EQ(srm.effective_tier, std::string("medium"));
                CHECK_EQ(srm.internal_width, 240u);
                CHECK_EQ(srm.internal_height, 135u);

                auto cap0 = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 crm = ExtractRtMeta158(cap0);
                CHECK(crm.ok);
                CHECK_EQ(crm.internal_width, 240u);
                CHECK_EQ(crm.internal_height, 135u);

                // Invalid capture dimension must NOT advance world ticks!
                const uint64_t ticks_before = srv.World()->TickCount;
                bool bad_cap_err = false;
                CallMcp158(srv, req_id, "capture_sequence",
                           R"({"action":"capture","advance_ticks":5,"width":-1})", &bad_cap_err);
                CHECK(bad_cap_err);
                CHECK_EQ(srv.World()->TickCount, ticks_before);

                auto fin = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
                CHECK(!is_err);
            }
            // Now reset r.ScreenPercentage back to 100 BEFORE rendering -> preview MUST immediately return 320x180!
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.ScreenPercentage","int_val":100})");
            {
                const std::string sp = (fs::path(base_dir) / "sp100_preview.oooraw").string();
                bool is_err = false;
                auto st = CallMcp158(srv, req_id, "capture_sequence",
                                     "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                     JsonEsc158(sp) + "\",\"width\":640,\"height\":360,\"pin_rt_tier\":\"medium\",\"warmup_frames\":0}",
                                     &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 srm = ExtractRtMeta158(st);
                CHECK(srm.ok);
                CHECK_EQ(srm.internal_width, 320u);
                CHECK_EQ(srm.internal_height, 180u);
                CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
            }
            // Also verify r.ScreenPercentage=75 with warmup_frames=2 matches frame 0 (120x67 at Low)
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.ScreenPercentage","int_val":75})");
            {
                const std::string sp = (fs::path(base_dir) / "sp75_warmup.oooraw").string();
                bool is_err = false;
                auto st = CallMcp158(srv, req_id, "capture_sequence",
                                     "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                     JsonEsc158(sp) + "\",\"width\":640,\"height\":360,\"pin_rt_tier\":\"low\",\"warmup_frames\":2}",
                                     &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 srm = ExtractRtMeta158(st);
                CHECK(srm.ok && srm.internal_width == 120u && srm.internal_height == 67u);
                auto cap0 = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 crm = ExtractRtMeta158(cap0);
                CHECK(crm.ok && crm.internal_width == 120u && crm.internal_height == 67u);
                CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
            }
            CallMcp158(srv, req_id, "console_set_cvar", R"({"name":"r.ScreenPercentage","int_val":100})");

            // (2) Partial-dimension resize: width-only with warmup_frames=2 on capture_sequence,
            //     and height=0 with width=480 on render_frame_and_capture!
            {
                srv.GetRenderer()->Resize(640, 360);
                const std::string sp = (fs::path(base_dir) / "partial_dim.oooraw").string();
                bool is_err = false;
                auto st = CallMcp158(srv, req_id, "capture_sequence",
                                     "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                     JsonEsc158(sp) + "\",\"width\":480,\"pin_rt_tier\":\"low\",\"warmup_frames\":2}",
                                     &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 srm = ExtractRtMeta158(st);
                CHECK(srm.ok && srm.internal_width == 120u && srm.internal_height == 90u);
                auto cap0 = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
                CHECK(!is_err);
                double cw = 0.0, ch = 0.0;
                CHECK(cap0->TryGetNumberField(TEXT("width"), cw) && static_cast<int>(cw) == 480);
                CHECK(cap0->TryGetNumberField(TEXT("height"), ch) && static_cast<int>(ch) == 360);
                const ParsedRtMeta158 crm = ExtractRtMeta158(cap0);
                CHECK(crm.ok && crm.internal_width == 120u && crm.internal_height == 90u);
                CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);

                const std::string p_partial = (fs::path(base_dir) / "rfc_partial.png").string();
                auto rfc = CallMcp158(srv, req_id, "render_frame_and_capture",
                                      "{\"output_path\":\"" + JsonEsc158(p_partial) +
                                      "\",\"width\":320,\"height\":0,\"pin_rt_tier\":\"medium\"}",
                                      &is_err);
                CHECK(!is_err);
                CHECK(rfc->TryGetNumberField(TEXT("width"), cw) && static_cast<int>(cw) == 320);
                CHECK(rfc->TryGetNumberField(TEXT("height"), ch) && static_cast<int>(ch) == 360);
                const ParsedRtMeta158 rrm = ExtractRtMeta158(rfc);
                CHECK(rrm.ok && rrm.internal_width == 160u && rrm.internal_height == 180u);
            }

            // (3) Nested pin stack: render_frame_and_capture(pin_rt_tier="high") inside active
            //     capture_sequence(pin_rt_tier="low") restores (1,1) during sequence and (0,2) after finish!
            setSentinel(0, 2);
            {
                const std::string sp = (fs::path(base_dir) / "nested_pin.oooraw").string();
                const std::string nested_png = (fs::path(base_dir) / "nested_high.png").string();
                bool is_err = false;
                auto st = CallMcp158(srv, req_id, "capture_sequence",
                                     "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                     JsonEsc158(sp) + "\",\"width\":320,\"height\":180,\"pin_rt_tier\":\"low\"}",
                                     &is_err);
                CHECK(!is_err);
                checkSentinel(1, 1);

                auto rfc = CallMcp158(srv, req_id, "render_frame_and_capture",
                                      "{\"output_path\":\"" + JsonEsc158(nested_png) +
                                      "\",\"width\":320,\"height\":180,\"pin_rt_tier\":\"high\"}",
                                      &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 hrm = ExtractRtMeta158(rfc);
                CHECK(hrm.ok && hrm.effective_tier == "high");
                // Must restore sequence's active pin (1, 1), NOT clobber it!
                checkSentinel(1, 1);

                auto cap0 = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
                CHECK(!is_err);
                const ParsedRtMeta158 lrm = ExtractRtMeta158(cap0);
                CHECK(lrm.ok && lrm.effective_tier == "low" && lrm.resolution_divisor == 4u);

                auto fin = CallMcp158(srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
                CHECK(!is_err);
                checkSentinel(0, 2);
            }

            // (4) Direct FVioCaptureSequenceManager::CaptureFrame failure on frame 0 (null world):
            //     must NOT latch wall_elapsed_ms and Cancel() must still restore pinned CVars!
            setSentinel(0, 2);
            {
                FVioCaptureSequenceManager mgr;
                FVioCaptureSequenceConfig mcfg{};
                mcfg.format = EVioCaptureFormat::RawFramed;
                mcfg.stream_path = (fs::path(base_dir) / "null_world_fail.oooraw").string();
                mcfg.pin_rt_tier = EVioCaptureRtPinMode::Low;
                std::string serr;
                CHECK(mgr.Start(srv.GetRenderer()->Device(), mcfg, &serr));
                checkSentinel(1, 1);

                FrameMetrics fm{};
                FVioCaptureFrameRequest freq{};
                FVioCaptureStepResult step{};
                CHECK(!mgr.CaptureFrame(srv.GetRenderer(), nullptr /*world*/, nullptr, nullptr, fm, freq, step));
                std::this_thread::sleep_for(std::chrono::milliseconds(15));

                FVioCaptureSequenceSummary sum{};
                CHECK(mgr.Cancel(sum));
                CHECK_EQ(sum.submitted_frames, 0u);
                CHECK(sum.wall_elapsed_ms == 0.0);
                CHECK(sum.rt_policy_restored);
                CHECK_EQ(sum.pinned_rt_tier, std::string("low"));
                checkSentinel(0, 2);
            }
        }

        srv.Shutdown();
    }

    // (f) Restore in ~McpServer() destructor while a pinned sequence is STILL ACTIVE!
    setSentinel(0, 2);
    {
        McpServer srv;
        int req_id = 0;
        CHECK(InitMetalMcp158(srv, req_id, 320, 180));
        SetupIssue158SphereScene(srv, req_id);
        setSentinel(0, 2);

        const std::string sp = (fs::path(base_dir) / "path_f_dtor.oooraw").string();
        bool is_err = false;
        auto st = CallMcp158(srv, req_id, "capture_sequence",
                             "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                             JsonEsc158(sp) + "\",\"pin_rt_tier\":\"high\",\"warmup_frames\":2}",
                             &is_err);
        CHECK(!is_err);
        CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->GetInt(), 1);
        CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->GetInt(), 3);
        CallMcp158(srv, req_id, "capture_sequence", R"({"action":"capture"})", &is_err);
        CHECK(!is_err);
        // Deliberately exit scope WITHOUT calling finish, cancel, or Shutdown() -> ~McpServer() must restore!
    }
    checkSentinel(0, 2);

    // ------------------------------------------------------------------------
    // 3D. Live Vulkan (MoltenVK) capability fallback check when RT API is unsupported
    // ------------------------------------------------------------------------
    bool ran_vk_fallback = false;
    if (ooo_test::HasLiveVulkanHardware()) {
        McpServer vk_srv;
        McpServerConfig vcfg{};
        vcfg.width = 320;
        vcfg.height = 180;
        vcfg.headless = true;
        vcfg.require_initialize = false;
        vcfg.rhi_backend = RHIBackendPreference::Vulkan;
        if (vk_srv.Initialize(vcfg) && vk_srv.GetRenderer() && vk_srv.GetRenderer()->Device() &&
            !vk_srv.GetRenderer()->Device()->SupportsRayTracingApi()) {
            int req_id = 0;
            setSentinel(1, -1);
            const std::string vk_sp = (fs::path(base_dir) / "vk_fallback.oooraw").string();
            bool is_err = false;
            auto st = CallMcp158(vk_srv, req_id, "capture_sequence",
                                 "{\"action\":\"start\",\"format\":\"raw_framed\",\"stream_path\":\"" +
                                 JsonEsc158(vk_sp) + "\",\"pin_rt_tier\":\"low\"}",
                                 &is_err);
            CHECK(!is_err);
            bool fb = false;
            FString eff, reason;
            CHECK(st->TryGetBoolField(TEXT("capability_fallback"), fb) && fb);
            CHECK(st->TryGetStringField(TEXT("effective_tier"), eff) && eff.Std() == "off");
            CHECK(st->TryGetStringField(TEXT("selection_reason"), reason) && reason.Std() == "backend_rt_api_unsupported");
            auto fin = CallMcp158(vk_srv, req_id, "capture_sequence", R"({"action":"finish"})", &is_err);
            CHECK(!is_err);
            CHECK(fin->TryGetBoolField(TEXT("capability_fallback"), fb) && fb);
            checkSentinel(1, -1);

            const std::string vk_png = (fs::path(base_dir) / "vk_fallback.png").string();
            auto rfc = CallMcp158(vk_srv, req_id, "render_frame_and_capture",
                                  "{\"output_path\":\"" + JsonEsc158(vk_png) + "\",\"pin_rt_tier\":\"high\"}",
                                  &is_err);
            CHECK(!is_err);
            const ParsedRtMeta158 vrm = ExtractRtMeta158(rfc);
            CHECK(vrm.ok);
            CHECK_EQ(vrm.requested_tier, std::string("high"));
            CHECK_EQ(vrm.effective_tier, std::string("off"));
            CHECK(vrm.capability_fallback);
            checkSentinel(1, -1);
            ran_vk_fallback = true;
            vk_srv.Shutdown();
        }
    }

    std::printf("  [Issue158 PinWarmupFallbackRestore] 6/6 exit-path restores=PASS, RegisterConsoleVariable stability=PASS, Vulkan live fallback=%s\n",
                ran_vk_fallback ? "PASS" : "skipped(no non-RT VK ICD)");
#endif
}
