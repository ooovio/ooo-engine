#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/engine_host.h"
#include "ooo/material_compiler.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_metal.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/umap_loader.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"

#include "ue/AI/BehaviorTree.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/EnhancedInput.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

using namespace ooo;

static const std::string kWave3ArtifactDir = ooo_test::ArtifactDir();

GpuMat4 MulMat4W3(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    }
    return r;
}

GpuMat4 MakeOrthoLightVPW3(const FVector& dir_to_sun, const FVector& center, float half_extent, float near_z, float far_z) {
    FVector fwd = (-dir_to_sun).GetSafeNormal();
    FVector up = (std::fabs(fwd.Z) > 0.95) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    FVector right = FVector::CrossProduct(fwd, up).GetSafeNormal();
    up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    FVector eye = center + dir_to_sun.GetSafeNormal() * (far_z * 0.5);

    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[3] = 0.f; V.m[7] = 0.f; V.m[11] = 0.f; V.m[15] = 1.f;

    GpuMat4 P{};
    P.m[0] = 1.f / half_extent;
    P.m[5] = 1.f / half_extent;
    P.m[10] = 1.f / (far_z - near_z);
    P.m[14] = -near_z / (far_z - near_z);
    P.m[15] = 1.f;
    return MulMat4W3(P, V);
}

void BuildBoxW3(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
    v.clear(); idx.clear();
    struct Face { float nx, ny, nz; float p[4][3]; float uv[4][2]; };
    const Face faces[6] = {
        { 0, 0, 1, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0, 0,-1, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 1, 0, 0, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        {-1, 0, 0, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0, 1, 0, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0,-1, 0, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
    };
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(v.size());
        for (int k = 0; k < 4; ++k) {
            GpuVertex gv{};
            gv.pos[0] = faces[f].p[k][0]; gv.pos[1] = faces[f].p[k][1]; gv.pos[2] = faces[f].p[k][2];
            gv.u = faces[f].uv[k][0]; gv.v = faces[f].uv[k][1];
            gv.normal[0] = PackSNorm16(faces[f].nx);
            gv.normal[1] = PackSNorm16(faces[f].ny);
            gv.normal[2] = PackSNorm16(faces[f].nz);
            gv.normal[3] = 0;
            gv.color[0] = 255; gv.color[1] = 255; gv.color[2] = 255; gv.color[3] = 255;
            v.push_back(gv);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

void BuildDenseSphereW3(std::vector<FVector3f>& pos, std::vector<FVector3f>& nrm,
                        std::vector<FVector2f>& uvs, std::vector<uint32_t>& idx,
                        float radius, int rings, int segs) {
    pos.clear(); nrm.clear(); uvs.clear(); idx.clear();
    for (int r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * 3.14159265f;
        const float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= segs; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(segs);
            const float theta = u * 6.28318530f;
            const float nx = sp * std::cos(theta);
            const float ny = sp * std::sin(theta);
            const float nz = cp;
            pos.emplace_back(nx * radius, ny * radius, nz * radius);
            nrm.emplace_back(nx, ny, nz);
            uvs.emplace_back(u, v);
        }
    }
    const int stride = segs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t a = static_cast<uint32_t>(r * stride + s);
            const uint32_t b = static_cast<uint32_t>((r + 1) * stride + s);
            const uint32_t c = static_cast<uint32_t>((r + 1) * stride + s + 1);
            const uint32_t d = static_cast<uint32_t>(r * stride + s + 1);
            idx.push_back(a); idx.push_back(b); idx.push_back(c);
            idx.push_back(a); idx.push_back(c); idx.push_back(d);
        }
    }
}

double ComputeSSIMW3(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, int h) {
    if (a.size() != b.size() || a.size() < static_cast<size_t>(w * h * 4)) return 0.0;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    double mu_a = 0.0, mu_b = 0.0;
    std::vector<double> la(n), lb(n);
    for (size_t i = 0; i < n; ++i) {
        la[i] = 0.299 * a[i * 4 + 0] + 0.587 * a[i * 4 + 1] + 0.114 * a[i * 4 + 2];
        lb[i] = 0.299 * b[i * 4 + 0] + 0.587 * b[i * 4 + 1] + 0.114 * b[i * 4 + 2];
        mu_a += la[i]; mu_b += lb[i];
    }
    mu_a /= static_cast<double>(n);
    mu_b /= static_cast<double>(n);
    double va = 0.0, vb = 0.0, cov = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = la[i] - mu_a;
        const double db = lb[i] - mu_b;
        va += da * da; vb += db * db; cov += da * db;
    }
    va /= static_cast<double>(n);
    vb /= static_cast<double>(n);
    cov /= static_cast<double>(n);
    const double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    const double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    return ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) /
           ((mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2));
}

TSharedPtr<FJsonObject> ParseJsonW3(const std::string& raw) {
    TSharedPtr<FJsonObject> obj;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), obj);
    return obj;
}

TSharedPtr<FJsonObject> CallMcpW3(McpServer& srv, int id, const std::string& tool, const std::string& args_json = "{}") {
    std::ostringstream req;
    req << "{\"jsonrpc\":\"2.0\",\"id\":" << id
        << ",\"method\":\"tools/call\",\"params\":{\"name\":\"" << tool
        << "\",\"arguments\":" << args_json << "}}";
    auto resp = ParseJsonW3(srv.HandleJsonRpcMessage(req.str()));
    if (!resp.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    return ParseJsonW3(txt.Std());
}

#ifndef _WIN32
struct ChildMcpProc {
    pid_t pid = -1;
    int to_child = -1;
    int from_child = -1;
    FILE* in_stream = nullptr;
    int next_id = 1;

    bool Start(const std::string& bin_path, int w, int h) {
        int p_in[2]{-1, -1}, p_out[2]{-1, -1};
        if (::pipe(p_in) != 0) return false;
        if (::pipe(p_out) != 0) { ::close(p_in[0]); ::close(p_in[1]); return false; }
        ::fcntl(p_in[0], F_SETFD, FD_CLOEXEC);
        ::fcntl(p_in[1], F_SETFD, FD_CLOEXEC);
        ::fcntl(p_out[0], F_SETFD, FD_CLOEXEC);
        ::fcntl(p_out[1], F_SETFD, FD_CLOEXEC);
        pid = ::fork();
        if (pid < 0) {
            ::close(p_in[0]); ::close(p_in[1]); ::close(p_out[0]); ::close(p_out[1]);
            return false;
        }
        if (pid == 0) {
            ::dup2(p_in[0], STDIN_FILENO);
            ::dup2(p_out[1], STDOUT_FILENO);
            ::close(p_in[0]); ::close(p_in[1]);
            ::close(p_out[0]); ::close(p_out[1]);
            std::string ws = std::to_string(w);
            std::string hs = std::to_string(h);
            char* argv_c[] = {
                const_cast<char*>(bin_path.c_str()),
                const_cast<char*>("mcp"),
                const_cast<char*>("--headless"),
                const_cast<char*>("--width"), const_cast<char*>(ws.c_str()),
                const_cast<char*>("--height"), const_cast<char*>(hs.c_str()),
                nullptr
            };
            ::execv(bin_path.c_str(), argv_c);
            ::_exit(127);
        }
        ::close(p_in[0]);
        ::close(p_out[1]);
        to_child = p_in[1];
        from_child = p_out[0];
        in_stream = ::fdopen(from_child, "r");
        if (!in_stream) return false;
        const char* init_msg = "{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"initialize\",\"params\":{}}\n";
        const size_t init_len = std::strlen(init_msg);
        size_t sent = 0;
        while (sent < init_len) {
            ssize_t n = ::write(to_child, init_msg + sent, init_len - sent);
            if (n <= 0) { Stop(); return false; }
            sent += static_cast<size_t>(n);
        }
        char buf[4096];
        std::string resp_line;
        while (::fgets(buf, sizeof(buf), in_stream)) {
            resp_line.append(buf);
            if (!resp_line.empty() && resp_line.back() != '\n') continue;
            if (resp_line.find("\"jsonrpc\"") != std::string::npos) return true;
            resp_line.clear();
        }
        Stop();
        return false;
    }

    TSharedPtr<FJsonObject> CallTool(const std::string& tool, const std::string& args_json = "{}") {
        if (to_child < 0 || !in_stream) return nullptr;
        std::ostringstream req;
        req << "{\"jsonrpc\":\"2.0\",\"id\":" << next_id++
            << ",\"method\":\"tools/call\",\"params\":{\"name\":\"" << tool
            << "\",\"arguments\":" << args_json << "}}\n";
        std::string line = req.str();
        size_t sent = 0;
        while (sent < line.size()) {
            ssize_t n = ::write(to_child, line.data() + sent, line.size() - sent);
            if (n <= 0) return nullptr;
            sent += static_cast<size_t>(n);
        }
        char buf[16384];
        std::string resp_line;
        while (::fgets(buf, sizeof(buf), in_stream)) {
            resp_line.append(buf);
            if (!resp_line.empty() && resp_line.back() != '\n') continue;
            if (resp_line.find("\"jsonrpc\"") == std::string::npos) {
                resp_line.clear();
                continue;
            }
            auto resp = ParseJsonW3(resp_line);
            if (!resp.IsValid()) return nullptr;
            const TSharedPtr<FJsonObject>* res = nullptr;
            const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
            if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
            if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
            FString txt;
            if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
            return ParseJsonW3(txt.Std());
        }
        return nullptr;
    }

    void Stop() {
        if (to_child >= 0) { ::close(to_child); to_child = -1; }
        if (in_stream) { ::fclose(in_stream); in_stream = nullptr; from_child = -1; }
        else if (from_child >= 0) { ::close(from_child); from_child = -1; }
        if (pid > 0) {
            int st = 0;
            ::waitpid(pid, &st, 0);
            pid = -1;
        }
    }

    ~ChildMcpProc() { Stop(); }
};
#endif

} // namespace

// ============================================================================
// Wave 3 Track 1: Real-Project Map Capture (ActionRoguelike TestLevel +
// Cropout Village Clean Shadows) & ooo bench Golden SSIM Regression Gating
// ============================================================================
OOO_TEST(Wave3_Track1_RealProjectsShadowBiasAndBenchGolden) {
    const FString saved_proj = FPaths::ProjectDir();
    const fs::path art_dir(kWave3ArtifactDir);
    std::error_code ec;
    fs::create_directories(art_dir, ec);

#ifndef _WIN32
    const std::string bin_path = ooo_test::EngineCliBinaryPath();
    const std::string ar_uproj = ooo_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";
    const std::string crop_uproj = ooo_test::CropoutRoot() + "/CropoutSampleProject.uproject";
    if (fs::is_regular_file(bin_path, ec)) {
        // 1. Run real-project CLI benchmark with :map override in isolated child process
        std::string proj_list;
        const bool has_ar = fs::is_regular_file(ar_uproj, ec);
        const bool has_crop = fs::is_regular_file(crop_uproj, ec);
        if (has_ar) proj_list += ar_uproj + ":/Game/ActionRoguelike/Maps/TestLevel";
        if (has_crop) {
            if (!proj_list.empty()) proj_list += ",";
            proj_list += crop_uproj + ":/Game/Village";
        }
        if (!proj_list.empty()) {
            const fs::path real_tmp = fs::temp_directory_path() / ("ooo_w3_real_" + Uuid7::New().ToString().substr(0, 8));
            const fs::path real_frames = real_tmp / "frames";
            const fs::path real_json = real_tmp / "bench.json";
            fs::create_directories(real_frames, ec);
            std::string rcmd = "\"" + bin_path + "\" bench --projects \"" + proj_list +
                "\" --frames 4 --width 960 --height 540 --save-frames \"" + real_frames.string() +
                "\" --out-json \"" + real_json.string() + "\" >/dev/null 2>&1";
            CHECK_EQ(::system(rcmd.c_str()), 0);
            std::ifstream jf(real_json);
            std::ostringstream jss;
            jss << jf.rdbuf();
            auto jroot = ParseJsonW3(jss.str());
            CHECK(jroot.IsValid() && jroot->GetBoolField(TEXT("ok")));
            const TArray<TSharedPtr<FJsonValue>>* barr = nullptr;
            CHECK(jroot->TryGetArrayField(TEXT("projects"), barr) && barr);
            for (int32 i = 0; i < barr->Num(); ++i) {
                auto po = (*barr)[i]->AsObject();
                CHECK(po.IsValid() && po->GetBoolField(TEXT("ok")));
                const std::string pname = po->GetStringField(TEXT("project")).Std();
                const int dc = static_cast<int>(po->GetNumberField(TEXT("draw_calls")));
                if (pname == "ActionRoguelike") {
                    CHECK(dc > 10);
                    const fs::path src = real_frames / "ActionRoguelike.png";
                    const fs::path dst = art_dir / "wave3_track1_ar_testlevel.png";
                    CHECK(fs::is_regular_file(src, ec) && fs::file_size(src) > 10000u);
                    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
                } else if (pname == "CropoutSampleProject") {
                    CHECK(dc >= 3);
                    const fs::path src = real_frames / "CropoutSampleProject.png";
                    const fs::path dst = art_dir / "wave3_track1_cropout_village_clean.png";
                    CHECK(fs::is_regular_file(src, ec) && fs::file_size(src) > 10000u);
                    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
                }
            }
            fs::remove_all(real_tmp, ec);
        }

        // 2. Verify ooo bench :map syntax & --min-ssim golden regression pass/fail gate on a tiny temp project
        const fs::path tmp_root = fs::temp_directory_path() / ("ooo_w3_bench_" + Uuid7::New().ToString().substr(0, 8));
        const fs::path maps_dir = tmp_root / "Content" / "Maps";
        const fs::path golden_dir = tmp_root / "golden";
        const fs::path out_dir = tmp_root / "frames";
        fs::create_directories(maps_dir, ec);
        fs::create_directories(golden_dir, ec);
        fs::create_directories(out_dir, ec);
        const fs::path uproj = tmp_root / "BenchMini.uproject";
        {
            std::ofstream f(uproj);
            f << "{\"FileVersion\":3,\"EngineAssociation\":\"5.9\"}\n";
        }
        {
            std::ofstream f(maps_dir / "Arena.viomap.json");
            f << "{\"map_id\":\"" << Uuid7::New().ToString() << "\",\"actors\":["
              << "{\"name\":\"Sun\",\"type\":\"DirectionalLight\",\"location\":[0,0,500],\"rotation\":[-45,-35,0],\"scale\":[1,1,1],\"intensity\":3.5},"
              << "{\"name\":\"Sky\",\"type\":\"SkyLight\",\"location\":[0,0,600],\"rotation\":[0,0,0],\"scale\":[1,1,1],\"intensity\":1.1},"
              << "{\"name\":\"Cam\",\"type\":\"CameraActor\",\"location\":[-380,0,180],\"rotation\":[-15,0,0],\"scale\":[1,1,1]},"
              << "{\"name\":\"Floor\",\"type\":\"StaticMeshActor\",\"shape\":\"plane\",\"size_cm\":900,\"location\":[0,0,0],\"rotation\":[0,0,0],\"scale\":[1,1,1],\"color\":[0.55,0.62,0.52,1.0]},"
              << "{\"name\":\"Cube\",\"type\":\"StaticMeshActor\",\"shape\":\"box\",\"size_cm\":130,\"location\":[120,0,65],\"rotation\":[0,25,0],\"scale\":[1,1,1],\"color\":[0.9,0.5,0.2,1.0]}"
              << "]}\n";
        }
        const std::string proj_arg = uproj.string() + ":/Game/Maps/Arena";
        // 1. Capture golden reference frame
        std::string cmd1 = "\"" + bin_path + "\" bench --projects \"" + proj_arg +
            "\" --frames 3 --width 320 --height 180 --save-frames \"" + golden_dir.string() + "\" >/dev/null 2>&1";
        CHECK_EQ(::system(cmd1.c_str()), 0);
        if (ooo_test::HasLivePlatformGpu()) {
            CHECK(fs::is_regular_file(golden_dir / "BenchMini.png", ec));

            // 2. Run bench against matching golden -> must PASS (exit 0)
            std::string cmd2 = "\"" + bin_path + "\" bench --projects \"" + proj_arg +
                "\" --frames 3 --width 320 --height 180 --golden-dir \"" + golden_dir.string() +
                "\" --min-ssim 0.90 --save-frames \"" + out_dir.string() + "\" >/dev/null 2>&1";
            CHECK_EQ(::system(cmd2.c_str()), 0);

            // 3. Overwrite golden with solid black PNG -> bench --min-ssim 0.90 MUST FAIL (non-zero exit)!
            std::vector<uint8_t> black(320u * 180u * 4u, 0u);
            for (size_t i = 0; i < 320u * 180u; ++i) black[i * 4u + 3u] = 255u;
            // Create a solid black PNG via a headless renderer with zero actors/black sky
            auto dev = ooo_test::CreatePlatformTestRHIDevice();
            if (dev && dev->Initialize(320, 180, true, nullptr)) {
                GpuFrameConstants bf{};
                bf.view_proj = MakePerspectiveMatrixZUp(60.f, 16.f / 9.f, 10.f, 10000.f);
                bf.inv_view_proj = InvertMat4(bf.view_proj);
                bf.sun_dir[2] = -1.f; bf.sun_dir[3] = 0.f;
                bf.sky_color[0] = 0.f; bf.sky_color[1] = 0.f; bf.sky_color[2] = 0.f;
                bf.scene_tint[0] = 0.f; bf.scene_tint[1] = 0.f; bf.scene_tint[2] = 0.f; bf.scene_tint[3] = 1.f;
                dev->RenderFrame(bf, {}, {}, nullptr);
                dev->SaveLastFramePNG((golden_dir / "BenchMini.png").string());
                dev->Shutdown();
            }
            std::string cmd3 = "\"" + bin_path + "\" bench --projects \"" + proj_arg +
                "\" --frames 3 --width 320 --height 180 --golden-dir \"" + golden_dir.string() +
                "\" --min-ssim 0.90 >/dev/null 2>&1";
            CHECK(::system(cmd3.c_str()) != 0);
        } else if (ooo_test::RequireLiveGpu()) {
            CHECK(false);
        }
        fs::remove_all(tmp_root, ec);
    }
#endif

    FPaths::SetProjectDir(saved_proj);
}

// ============================================================================
// Wave 3 Track 2: True Hierarchical Cluster-Group Meshlet DAG + MLT3 DDC
// + Live Metal 3 GPU-Driven drawMeshThreadgroupsWithIndirectBuffer Dispatch
// ============================================================================
OOO_TEST(Wave3_Track2_ClusterGroupMeshletDagAndIndirect) {
    std::vector<FVector3f> pos, nrm;
    std::vector<FVector2f> uvs;
    std::vector<uint32_t> idx;
    BuildDenseSphereW3(pos, nrm, uvs, idx, 120.0f, 44, 88);

    FVioMeshletMesh mm{};
    BuildMeshletLodHierarchy(pos.data(), nrm.data(), uvs.data(),
                             static_cast<uint32_t>(pos.size()),
                             idx.data(), static_cast<uint32_t>(idx.size()), mm, 4);
    CHECK(mm.meshlets.size() > 32u);
    CHECK(mm.lod_count >= 2u);
    CHECK(!mm.groups.empty());

    // Verify every cluster group has enclosing parent bounding sphere and monotonic error
    for (size_t gi = 0; gi < mm.groups.size(); ++gi) {
        const FVioMeshletGroup& g = mm.groups[gi];
        CHECK(g.meshlet_count > 0u);
        CHECK(g.parent_bound_radius > 0.0f);
        CHECK(g.parent_error >= g.group_error);
        for (uint32_t k = 0; k < g.meshlet_count; ++k) {
            const uint32_t mid = g.first_meshlet + k;
            CHECK(mid < mm.meshlets.size());
            const FVioMeshlet& m = mm.meshlets[mid];
            CHECK_EQ(m.group_id, static_cast<uint32_t>(gi));
            const float dx = m.bound_center[0] - g.parent_bound_center[0];
            const float dy = m.bound_center[1] - g.parent_bound_center[1];
            const float dz = m.bound_center[2] - g.parent_bound_center[2];
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
            CHECK(d + m.bound_radius <= g.parent_bound_radius + 0.5f);
        }
    }

    // Verify DDC v4 ("MLT4") serialization & exact roundtrip of groups + meshlets
    std::vector<uint8_t> blob;
    CHECK(SerializeMeshletMesh(mm, blob));
    CHECK(blob.size() >= 56u);
    uint32_t magic = 0;
    std::memcpy(&magic, blob.data(), sizeof(magic));
    CHECK_EQ(magic, 0x4D4C5434u); // "MLT4"

    FVioMeshletMesh mm2{};
    CHECK(DeserializeMeshletMesh(blob.data(), blob.size(), mm2));
    CHECK_EQ(mm2.meshlets.size(), mm.meshlets.size());
    CHECK_EQ(mm2.groups.size(), mm.groups.size());
    CHECK_EQ(mm2.lod_count, mm.lod_count);
    CHECK(std::fabs(mm2.groups[0].parent_bound_radius - mm.groups[0].parent_bound_radius) < 1e-4f);
    CHECK_EQ(mm2.groups[0].meshlet_count, mm.groups[0].meshlet_count);

    // Live Metal 3 execution verifying meshlet_cull_compact_kernel + drawMeshThreadgroupsWithIndirectBuffer
    OOO_SKIP_IF_NO_PLATFORM_GPU("Wave3_Track2_ClusterGroupMeshletDag");
    Renderer renderer;
    CHECK(renderer.Initialize(640, 360, true, nullptr, ooo_test::PlatformTestBackendPref()));
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("W3MeshletWorld"));
    auto* cam = world->SpawnActor<ACameraActor>();
    cam->SetActorLocationAndRotation(FVector(-380.0, 0.0, 120.0), FRotator(-14.0, 0.0, 0.0));
    auto* sun = world->SpawnActor<AActor>();
    auto* dl = NewObject<UDirectionalLightComponent>(sun, TEXT("Sun"));
    dl->Intensity = 3.5f; dl->RegisterComponent(); sun->RootComponent = dl;
    sun->SetActorRotation(FRotator(-45.0, -35.0, 0.0));

    auto* sm = NewObject<UStaticMesh>(world, TEXT("W3DenseSphere"));
    FStaticMeshLODResources lod0;
    for (const auto& p : pos) lod0.Positions.Add(p);
    for (const auto& n : nrm) lod0.Normals.Add(n);
    for (const auto& uv : uvs) lod0.UVs.Add(uv);
    for (uint32_t ii : idx) lod0.Indices.Add(ii);
    sm->RenderData->LODResources.Add(std::move(lod0));
    sm->RenderData->Bounds = FBox(FVector(-120, -120, -120), FVector(120, 120, 120));
    CHECK(sm->BuildMeshletHierarchy(4));
    CHECK(sm->MeshletData && !sm->MeshletData->groups.empty());

    auto* actor = world->SpawnActor<AActor>();
    auto* smc = NewObject<UStaticMeshComponent>(actor, TEXT("MeshletComp"));
    smc->SetStaticMesh(sm);
    smc->RegisterComponent();
    actor->RootComponent = smc;
    actor->SetActorLocation(FVector(120.0, 0.0, 80.0));

    FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    const GpuIndirectStats ist = renderer.Device()->LastGpuDrivenStats();
    CHECK(ist.meshlet_draws_submitted >= 1u);
    CHECK(ist.meshlet_groups_tested >= 1u);
    CHECK(ist.meshlet_indirect_dispatches >= 1u);
    renderer.Shutdown();
}

// ============================================================================
// Wave 3 Track 3: Full AAA Parity on Live MoltenVK Vulkan 1.3 vs Metal 3
// (Textured PBR, Metallic Gold, CSM Shadows, Translucent Glass, Custom Material
//  SPIR-V, Deferred Decal, GTAO+VioGI, RVT Upload -> SSIM >= 0.94!)
// ============================================================================
OOO_TEST(Wave3_Track3_Vulkan13FullAAAParity) {
    OOO_SKIP_IF_NO_VULKAN_GPU("Wave3_Track3_Vulkan13FullAAAParity");
    OOO_SKIP_IF_NO_PLATFORM_GPU("Wave3_Track3_Vulkan13FullAAAParity");
    const int W = 640, H = 360;
    auto metal = ooo_test::CreatePlatformTestRHIDevice();
    auto vk = CreateVulkanRHIDevice();
    CHECK(metal && metal->Initialize(W, H, true, nullptr));
    CHECK(vk && vk->Initialize(W, H, true, nullptr));

    const VulkanRuntimeStats init_st = GetVulkanRuntimeStats(vk.get());
    CHECK(init_st.hardware_active);

    // Build shared meshes & procedural PBR textures
    std::vector<GpuVertex> ground_v, box_v, glass_v, pillar_v;
    std::vector<uint32_t> ground_i, box_i, glass_i, pillar_i;
    BuildBoxW3(ground_v, ground_i, 600.f, 600.f, 10.f);
    BuildBoxW3(box_v, box_i, 55.f, 55.f, 55.f);
    BuildBoxW3(glass_v, glass_i, 6.f, 55.f, 70.f);
    BuildBoxW3(pillar_v, pillar_i, 36.f, 36.f, 80.f);

    const Uuid7 id_ground = Uuid7::New();
    const Uuid7 id_box = Uuid7::New();
    const Uuid7 id_glass = Uuid7::New();
    const Uuid7 id_pillar = Uuid7::New();
    const Uuid7 id_alb_tex = Uuid7::New();
    const Uuid7 id_nrm_tex = Uuid7::New();
    const Uuid7 id_mra_tex = Uuid7::New();
    const Uuid7 id_decal_tex = Uuid7::New();
    const Uuid7 id_custom_mat = Uuid7::New();

    std::vector<uint8_t> alb(64u * 64u * 4u), nrm(64u * 64u * 4u), mra(64u * 64u * 4u), dectex(64u * 64u * 4u);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const size_t o = static_cast<size_t>((y * 64 + x) * 4);
            const bool chk = (((x / 8) + (y / 8)) & 1) == 0;
            alb[o + 0] = chk ? 215u : 120u;
            alb[o + 1] = chk ? 150u : 82u;
            alb[o + 2] = chk ? 90u  : 55u;
            alb[o + 3] = 255u;
            nrm[o + 0] = 128u; nrm[o + 1] = 128u; nrm[o + 2] = 255u; nrm[o + 3] = 255u;
            mra[o + 0] = 20u; mra[o + 1] = chk ? 110u : 175u; mra[o + 2] = 230u; mra[o + 3] = 255u;
            const float dx = (static_cast<float>(x) - 31.5f) / 31.5f;
            const float dy = (static_cast<float>(y) - 31.5f) / 31.5f;
            const float r2 = dx * dx + dy * dy;
            dectex[o + 0] = 45u; dectex[o + 1] = 185u; dectex[o + 2] = 225u;
            dectex[o + 3] = (r2 < 0.72f) ? 210u : 0u;
        }
    }

    // Custom PBR Material Graph compiled to BOTH Metal MSL and Vulkan 1.3 GLSL/SPIR-V
    UMaterialGraph mg;
    mg.name = "W3ParityPillarMat";
    auto addC3 = [&](float r, float g, float b) {
        FMaterialExprNode n{};
        n.kind = EMaterialExprKind::Constant3;
        n.vec3_value[0] = r; n.vec3_value[1] = g; n.vec3_value[2] = b;
        return mg.AddNode(n);
    };
    auto addC1 = [&](float v) {
        FMaterialExprNode n{};
        n.kind = EMaterialExprKind::Constant;
        n.scalar_value = v;
        return mg.AddNode(n);
    };
    mg.BaseColor = addC3(0.22f, 0.72f, 0.88f);
    mg.Roughness = addC1(0.28f);
    mg.Metallic = addC1(0.35f);
    mg.Emissive = addC3(0.08f, 0.16f, 0.22f);
    const FCompiledMaterialShader msl_sh = CompileMaterialGraphFullPbrMsl(mg);
    const FCompiledMaterialShader glsl_sh = CompileMaterialGraphFullPbrGlsl(mg);
    CHECK(msl_sh.ok && glsl_sh.ok);

    // RVT tile upload on both backends
    std::vector<uint32_t> rvt_pt(4u * 4u, 0xFF000000u);
    std::vector<uint8_t> rvt_atlas(64u * 64u * 4u, 180u);
    GpuRvtUniforms rvt_u{};
    rvt_u.dims_enabled[0] = 4u; rvt_u.dims_enabled[1] = 4u; rvt_u.dims_enabled[2] = 2u; rvt_u.dims_enabled[3] = 1u;

    for (IRHIDevice* d : {metal.get(), vk.get()}) {
        CHECK(d->UploadStaticMesh(id_ground, ground_v.data(), static_cast<uint32_t>(ground_v.size()), ground_i.data(), static_cast<uint32_t>(ground_i.size()), 1));
        CHECK(d->UploadStaticMesh(id_box, box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()), 1));
        CHECK(d->UploadStaticMesh(id_glass, glass_v.data(), static_cast<uint32_t>(glass_v.size()), glass_i.data(), static_cast<uint32_t>(glass_i.size()), 1));
        CHECK(d->UploadStaticMesh(id_pillar, pillar_v.data(), static_cast<uint32_t>(pillar_v.size()), pillar_i.data(), static_cast<uint32_t>(pillar_i.size()), 1));
        CHECK(d->UploadTextureRGBA8(id_alb_tex, 64, 64, alb.data()));
        CHECK(d->UploadTextureRGBA8(id_nrm_tex, 64, 64, nrm.data()));
        CHECK(d->UploadTextureRGBA8(id_mra_tex, 64, 64, mra.data()));
        CHECK(d->UploadTextureRGBA8(id_decal_tex, 64, 64, dectex.data()));
        CHECK(d->UploadRuntimeVirtualTexture(rvt_pt.data(), 4u, 4u, rvt_atlas.data(), 64u, 64u, rvt_u));
    }
#ifdef _WIN32
    const FCompiledMaterialShader plat_sh = CompileMaterialGraphFullPbrHlsl(mg);
    CHECK(plat_sh.ok);
    CHECK(metal->CompileCustomMaterialShader(id_custom_mat, plat_sh.source, false));
#else
    CHECK(metal->CompileCustomMaterialShader(id_custom_mat, msl_sh.source, false));
#endif
    if (GetVulkanRuntimeStats(vk.get()).spirv_modules_compiled == 0u) {
        std::printf("  [Wave3_Track3] glslangValidator absent on host; skipping live Vulkan SPIR-V assertions\n");
        metal->Shutdown();
        vk->Shutdown();
        return;
    }
    CHECK(vk->CompileCustomMaterialShader(id_custom_mat, glsl_sh.source, false));

    // Shared camera, directional sun + 3-cascade CSM, point light, GTAO + VioGI + Bloom
    const FVector cam_pos(-380.0, 0.0, 195.0);
    const FVector look_at(60.0, 0.0, 55.0);
    const FVector sun_dir = FVector(-0.55, -0.45, 0.70).GetSafeNormal();

    GpuFrameConstants frame{};
    GpuMat4 V = MakeLookAtMatrixZUp(cam_pos, look_at, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(60.f, static_cast<float>(W) / static_cast<float>(H), 10.f, 20000.f);
    frame.view_proj = MulMat4W3(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.cascade_view_proj[0] = MakeOrthoLightVPW3(sun_dir, FVector(40, 0, 40), 500.f, 10.f, 3000.f);
    frame.cascade_view_proj[1] = MakeOrthoLightVPW3(sun_dir, FVector(40, 0, 40), 1500.f, 10.f, 6000.f);
    frame.cascade_view_proj[2] = MakeOrthoLightVPW3(sun_dir, FVector(40, 0, 40), 4000.f, 10.f, 12000.f);
    frame.cascade_splits[0] = 2500.f; frame.cascade_splits[1] = 8000.f; frame.cascade_splits[2] = 20000.f;
    frame.camera_pos[0] = static_cast<float>(cam_pos.X);
    frame.camera_pos[1] = static_cast<float>(cam_pos.Y);
    frame.camera_pos[2] = static_cast<float>(cam_pos.Z);
    frame.sun_dir[0] = static_cast<float>(sun_dir.X);
    frame.sun_dir[1] = static_cast<float>(sun_dir.Y);
    frame.sun_dir[2] = static_cast<float>(sun_dir.Z);
    frame.sun_dir[3] = 3.2f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.96f; frame.sun_color[2] = 0.88f; frame.sun_color[3] = 1.2f;
    frame.sky_color[0] = 0.62f; frame.sky_color[1] = 0.78f; frame.sky_color[2] = 0.96f; frame.sky_color[3] = 0.0f;
    frame.post_params[0] = 0.0f; frame.post_params[1] = 0.25f; frame.post_params[2] = 10.0f; frame.post_params[3] = 1.0f;
    frame.scene_tint[0] = 1.f; frame.scene_tint[1] = 1.f; frame.scene_tint[2] = 1.f; frame.scene_tint[3] = 1.f;
    frame.shadow_params[0] = 1.0f; frame.shadow_params[1] = 0.0008f; frame.shadow_params[2] = 1.0f / 1024.0f;
    frame.jitter_params[2] = 0.0f;
    frame.jitter_params[3] = static_cast<float>(1u | 2u | 4u); // GTAO + VioGI + Bloom
    frame.point_lights[0].pos_radius[0] = -40.f; frame.point_lights[0].pos_radius[1] = -90.f;
    frame.point_lights[0].pos_radius[2] = 150.f; frame.point_lights[0].pos_radius[3] = 700.f;
    frame.point_lights[0].color_inten[0] = 1.0f; frame.point_lights[0].color_inten[1] = 0.78f;
    frame.point_lights[0].color_inten[2] = 0.55f; frame.point_lights[0].color_inten[3] = 2800.f;

    std::vector<RenderDrawItem> draws;
    // 0: Ground plane
    {
        RenderDrawItem d{};
        d.mesh_id = id_ground;
        d.index_count = static_cast<uint32_t>(ground_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(40, 0, -10), FVector::OneVector));
        d.uniforms.base_color[0] = 0.52f; d.uniforms.base_color[1] = 0.55f; d.uniforms.base_color[2] = 0.50f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.80f; d.uniforms.material_params[1] = 0.0f;
        d.bound_origin[0] = 40.f; d.bound_origin[2] = -10.f; d.bound_radius = 900.f;
        d.cast_shadow = false;
        draws.push_back(d);
    }
    // 1: Textured PBR crate
    {
        RenderDrawItem d{};
        d.mesh_id = id_box;
        d.texture_id = id_alb_tex;
        d.normal_texture_id = id_nrm_tex;
        d.roughness_texture_id = id_mra_tex;
        d.index_count = static_cast<uint32_t>(box_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator(0, 22, 0), FVector(50, -125, 55), FVector::OneVector));
        d.uniforms.base_color[0] = 1.0f; d.uniforms.base_color[1] = 1.0f; d.uniforms.base_color[2] = 1.0f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.55f; d.uniforms.material_params[1] = 0.05f; d.uniforms.material_params[3] = 1.0f;
        d.uniforms.material_flags[0] = 1.0f; d.uniforms.material_flags[1] = 2.0f;
        d.bound_origin[0] = 50.f; d.bound_origin[1] = -125.f; d.bound_origin[2] = 55.f; d.bound_radius = 120.f;
        d.cast_shadow = true;
        draws.push_back(d);
    }
    // 2: Metallic Gold Hero Box
    {
        RenderDrawItem d{};
        d.mesh_id = id_box;
        d.index_count = static_cast<uint32_t>(box_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator(0, -18, 0), FVector(70, 5, 55), FVector::OneVector));
        d.uniforms.base_color[0] = 0.96f; d.uniforms.base_color[1] = 0.78f; d.uniforms.base_color[2] = 0.28f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.22f; d.uniforms.material_params[1] = 0.88f;
        d.bound_origin[0] = 70.f; d.bound_origin[1] = 5.f; d.bound_origin[2] = 55.f; d.bound_radius = 120.f;
        d.cast_shadow = true;
        draws.push_back(d);
    }
    // 3: Custom Material Graph Pillar
    {
        RenderDrawItem d{};
        d.mesh_id = id_pillar;
        d.custom_shader_id = id_custom_mat;
        d.index_count = static_cast<uint32_t>(pillar_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(110, 145, 80), FVector::OneVector));
        d.uniforms.base_color[0] = 1.0f; d.uniforms.base_color[1] = 1.0f; d.uniforms.base_color[2] = 1.0f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.28f; d.uniforms.material_params[1] = 0.35f;
        d.bound_origin[0] = 110.f; d.bound_origin[1] = 145.f; d.bound_origin[2] = 80.f; d.bound_radius = 140.f;
        d.cast_shadow = true;
        draws.push_back(d);
    }
    // 4: Translucent Glass Panel
    {
        RenderDrawItem d{};
        d.mesh_id = id_glass;
        d.translucent = true;
        d.index_count = static_cast<uint32_t>(glass_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator(0, 12, 0), FVector(-45, 110, 70), FVector::OneVector));
        d.uniforms.base_color[0] = 0.45f; d.uniforms.base_color[1] = 0.85f; d.uniforms.base_color[2] = 0.98f; d.uniforms.base_color[3] = 0.42f;
        d.uniforms.material_params[0] = 0.12f; d.uniforms.material_params[1] = 0.0f;
        d.bound_origin[0] = -45.f; d.bound_origin[1] = 110.f; d.bound_origin[2] = 70.f; d.bound_radius = 120.f;
        d.cast_shadow = false;
        draws.push_back(d);
    }

    // Deferred decal on ground in front of gold box
    std::vector<GpuDecalItem> decals(1);
    decals[0].model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(-75.0, -10.0, 2.0), FVector(55.0, 55.0, 30.0)));
    decals[0].uniforms.inv_model = InvertMat4(decals[0].model);
    decals[0].uniforms.color_tint[0] = 0.25f; decals[0].uniforms.color_tint[1] = 0.85f;
    decals[0].uniforms.color_tint[2] = 0.95f; decals[0].uniforms.color_tint[3] = 0.75f;
    decals[0].uniforms.params[0] = 0.35f; decals[0].uniforms.params[2] = 1.0f;
    decals[0].texture_id = id_decal_tex;

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<GpuHudQuad> no_hud;
    CHECK(metal->RenderFrameAAA(frame, no_skin, draws, decals, no_hud, nullptr));
    CHECK(vk->RenderFrameAAA(frame, no_skin, draws, decals, no_hud, nullptr));

    std::vector<uint8_t> m_rgba, v_rgba;
    int mw = 0, mh = 0, vw = 0, vh = 0;
    CHECK(metal->ReadbackColorRGBA8(m_rgba, mw, mh));
    CHECK(vk->ReadbackColorRGBA8(v_rgba, vw, vh));
    CHECK_EQ(mw, W); CHECK_EQ(mh, H);
    CHECK_EQ(vw, W); CHECK_EQ(vh, H);

    const fs::path art_dir(kWave3ArtifactDir);
    std::error_code ec;
    fs::create_directories(art_dir, ec);
    const std::string m_png = (art_dir / "wave3_track3_metal3_ref.png").string();
    const std::string v_png = (art_dir / "wave3_track3_vulkan13_aaa_parity.png").string();
    CHECK(metal->SaveLastFramePNG(m_png));
    CHECK(vk->SaveLastFramePNG(v_png));

    const VulkanRuntimeStats vstats = GetVulkanRuntimeStats(vk.get());
    CHECK(vstats.shadow_passes >= 1u);
    CHECK(vstats.decal_passes >= 1u);
    CHECK(vstats.gtao_gi_passes >= 1u);
    CHECK(vstats.post_passes >= 1u);
    CHECK(vstats.rvt_uploads >= 1u);
    CHECK(vstats.custom_material_pipelines >= 1u);

    const double ssim = ComputeSSIMW3(m_rgba, v_rgba, W, H);
    std::printf("  [Wave3 Track 3] Live Vulkan 1.3 vs Metal 3 AAA SSIM = %.4f (decal=%u, gtao_gi=%u, rvt=%u)\n",
                ssim, vstats.decal_passes, vstats.gtao_gi_passes, vstats.rvt_uploads);
    CHECK(ssim >= 0.94);

    vk->Shutdown();
    metal->Shutdown();
}

// ============================================================================
// Wave 3 Track 4: Streaming Proximity-Prioritized, Time-Sliced Hardware RT
// (Stays ACTIVE even when prev_frame_tris > 2,000,000 within BLAS/TLAS budgets!)
// ============================================================================
OOO_TEST(Wave3_Track4_StreamingHardwareRTBudgeting) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Wave3_Track4_StreamingHardwareRTBudgeting");
    Renderer renderer;
    CHECK(renderer.Initialize(480, 270, true, nullptr, ooo_test::PlatformTestBackendPref()));

    auto* cv_rt = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"));
    auto* cv_ms = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.MaxBlasBuildMs"));
    auto* cv_tlas = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.MaxTlasInstances"));
    auto* cv_dist = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.MaxBlasDistCm"));
    CHECK(cv_rt && cv_ms && cv_tlas && cv_dist);
    cv_rt->Set(1);
    cv_ms->Set(4.0f);
    cv_tlas->Set(256);
    cv_dist->Set(18000.0f);

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("W3StreamRtWorld"));
    auto* cam = world->SpawnActor<ACameraActor>();
    cam->SetActorLocationAndRotation(FVector(-400.0, 0.0, 140.0), FRotator(-12.0, 0.0, 0.0));
    auto* sun = world->SpawnActor<AActor>();
    auto* dl = NewObject<UDirectionalLightComponent>(sun, TEXT("Sun"));
    dl->Intensity = 3.5f; dl->RegisterComponent(); sun->RootComponent = dl;
    sun->SetActorRotation(FRotator(-45.0, -35.0, 0.0));

    // Build a 14,400-tri sphere mesh and spawn 160 instances via UInstancedStaticMeshComponent
    // -> 160 * 14,400 = 2,304,000 triangles (> 2M cliff!) + 8 separate nearby unique meshes to test per-frame BLAS cap!
    std::vector<FVector3f> pos, nrm;
    std::vector<FVector2f> uvs;
    std::vector<uint32_t> idx;
    BuildDenseSphereW3(pos, nrm, uvs, idx, 60.0f, 60, 120); // 14,400 tris

    auto makeMesh = [&](const char* name) {
        auto* m = NewObject<UStaticMesh>(world, FName(name));
        FStaticMeshLODResources lod;
        for (const auto& p : pos) lod.Positions.Add(p);
        for (const auto& n : nrm) lod.Normals.Add(n);
        for (const auto& u : uvs) lod.UVs.Add(u);
        for (uint32_t ii : idx) lod.Indices.Add(ii);
        m->RenderData->LODResources.Add(std::move(lod));
        m->RenderData->Bounds = FBox(FVector(-60, -60, -60), FVector(60, 60, 60));
        return m;
    };

    auto* inst_actor = world->SpawnActor<AActor>();
    auto* ismc = NewObject<UInstancedStaticMeshComponent>(inst_actor, TEXT("HighPolyISMC"));
    ismc->SetStaticMesh(makeMesh("HighPolyBaseSphere"));
    for (int i = 0; i < 160; ++i) {
        const double gx = 100.0 + static_cast<double>(i % 16) * 140.0;
        const double gy = -700.0 + static_cast<double>(i / 16) * 140.0;
        ismc->AddInstance(FTransform(FRotator::ZeroRotator, FVector(gx, gy, 60.0), FVector::OneVector));
    }
    ismc->RegisterComponent();
    inst_actor->RootComponent = ismc;

    // Add 8 distinct nearby meshes to exercise streaming MaxNewBlasPerFrame <= 4 on >2M tri scenes
    for (int k = 0; k < 8; ++k) {
        auto* a = world->SpawnActor<AActor>();
        auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("NearMesh"));
        std::string nm = "NearSphere_" + std::to_string(k);
        smc->SetStaticMesh(makeMesh(nm.c_str()));
        smc->RegisterComponent();
        a->RootComponent = smc;
        a->SetActorLocation(FVector(80.0 + k * 40.0, -160.0 + k * 45.0, 70.0));
    }

    FrameMetrics fm1{}, fm2{}, fm3{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm1));
    CHECK(fm1.triangles > 2000000u);

    // Frame 2 & 3: prev_frame_tris > 2,000,000 -> streaming proximity Hardware RT MUST stay active & budgeted!
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm2));
    const GpuRtStats rt2 = renderer.GetLastRtStats();
    CHECK(rt2.rt_active);
    CHECK(rt2.tlas_instances > 0u);
    CHECK(rt2.tlas_instances <= 256u);
    CHECK(rt2.blas_built_this_frame <= 4u);

    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm3));
    const GpuRtStats rt3 = renderer.GetLastRtStats();
    CHECK(rt3.rt_active);
    CHECK(rt3.blas_built_total >= rt2.blas_built_total);
    CHECK(rt3.tlas_instances <= 256u);

    renderer.Shutdown();
}

// ============================================================================
// Wave 3 Track 5: Pure-MCP Autonomous Game Build E2E (98 Tools, Save & Reload)
// ============================================================================
OOO_TEST(Wave3_Track5_AutonomousAgentGameBuildE2E) {
    const FString saved_proj = FPaths::ProjectDir();
    const fs::path tmp_proj = fs::temp_directory_path() / ("ooo_w3_game_" + Uuid7::New().ToString().substr(0, 8));
    std::error_code ec;
    fs::create_directories(tmp_proj / "Content", ec);
    FPaths::SetProjectDir(FString(tmp_proj.string()));

    // Phase 1: Pure-MCP authoring session builds a complete game from scratch
    {
        McpServer srv;
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = 480;
        cfg.height = 270;
        CHECK(srv.Initialize(cfg));
        (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

        // 1. Custom PBR Material Graph
        auto mat_r = CallMcpW3(srv, 1, "material_graph_edit",
            "{\"asset_path\":\"/Game/Wave3Game/M_HeroGold\",\"base_color\":[0.95,0.75,0.22],\"roughness\":0.25,\"metallic\":0.85}");
        CHECK(mat_r.IsValid() && mat_r->GetBoolField(TEXT("ok")));

        // 2. Blueprint asset
        auto bp_r = CallMcpW3(srv, 2, "blueprint_create",
            "{\"asset_path\":\"/Game/Wave3Game/BP_Hero\",\"properties\":{\"Points\":100},"
            "\"events\":[{\"name\":\"BeginPlay\",\"actions\":[{\"op\":\"add_property\",\"target\":\"Points\",\"value\":50}]}]}");
        CHECK(bp_r.IsValid() && bp_r->GetBoolField(TEXT("ok")));

        // 3. AnimBlueprint state machine
        auto abp_r = CallMcpW3(srv, 3, "anim_bp_create",
            "{\"asset_path\":\"/Game/Wave3Game/ABP_Hero\",\"entry_state\":\"Idle\","
            "\"states\":[{\"name\":\"Idle\",\"loop\":true},{\"name\":\"Run\",\"loop\":true}],"
            "\"transitions\":[{\"from\":\"Idle\",\"to\":\"Run\",\"param\":\"GroundSpeed\",\"op\":\">\",\"threshold\":20}]}");
        CHECK(abp_r.IsValid() && abp_r->GetBoolField(TEXT("ok")));

        // 4. Behavior Tree (.viobt.json)
        auto bt_r = CallMcpW3(srv, 4, "behavior_tree_create",
            "{\"asset_path\":\"/Game/Wave3Game/BT_Guard\",\"root_type\":\"Sequence\","
            "\"nodes\":[{\"type\":\"SetBlackboard\",\"name\":\"MarkAlert\",\"key\":\"Alerted\",\"value\":true},"
            "{\"type\":\"MoveTo\",\"name\":\"PatrolPoint\",\"location\":[300,120,0]}]}");
        CHECK(bt_r.IsValid() && bt_r->GetBoolField(TEXT("ok")));
        CHECK(bt_r->GetBoolField(TEXT("loaded_in_registry")));

        // 5. Enhanced Input Mapping Context (.vioinput.json)
        auto inp_r = CallMcpW3(srv, 5, "input_mapping_create",
            "{\"asset_path\":\"/Game/Wave3Game/IMC_Hero\",\"priority\":1,\"apply_to_player\":true,"
            "\"mappings\":[{\"action_name\":\"IA_MoveForward\",\"key\":\"W\",\"value_type\":\"Axis1D\"},"
            "{\"action_name\":\"IA_Attack\",\"key\":\"SpaceBar\",\"value_type\":\"Boolean\"}]}");
        CHECK(inp_r.IsValid() && inp_r->GetBoolField(TEXT("ok")));
        CHECK(inp_r->GetBoolField(TEXT("applied_to_player")));

        // 6. AnimMontage (.viomontage.json)
        auto mon_r = CallMcpW3(srv, 6, "anim_montage_create",
            "{\"asset_path\":\"/Game/Wave3Game/AM_Slash\",\"blend_in\":0.1,\"blend_out\":0.15,\"length\":1.0,"
            "\"sections\":[{\"name\":\"Windup\",\"start_time\":0.0,\"end_time\":0.4,\"loop\":false},"
            "{\"name\":\"Strike\",\"start_time\":0.4,\"end_time\":1.0,\"loop\":false}],"
            "\"notifies\":[{\"name\":\"HitFrame\",\"trigger_time\":0.55}]}");
        CHECK(mon_r.IsValid() && mon_r->GetBoolField(TEXT("ok")));
        CHECK_EQ(static_cast<int>(mon_r->GetNumberField(TEXT("section_count"))), 2);
        CHECK_EQ(static_cast<int>(mon_r->GetNumberField(TEXT("notify_count"))), 1);

        // 7. Particle System + MetaSound
        auto pfx_r = CallMcpW3(srv, 7, "asset_create_particle_system",
            "{\"asset_path\":\"/Game/Wave3Game/NS_Sparks\",\"spawn_rate\":30,\"burst_count\":8,\"spawn_actor_location\":[120,0,80]}");
        CHECK(pfx_r.IsValid() && pfx_r->GetBoolField(TEXT("ok")));
        auto ms_r = CallMcpW3(srv, 8, "asset_create_metasound",
            "{\"asset_path\":\"/Game/Wave3Game/MS_Chime\",\"duration_s\":0.3,\"osc_freq_hz\":523.25,\"osc_amp\":0.6,\"gain\":0.8}");
        CHECK(ms_r.IsValid() && ms_r->GetBoolField(TEXT("ok")));

        // 8. Author complete level via level_author (.viomap.json)
        auto lvl_r = CallMcpW3(srv, 9, "level_author",
            "{\"map_path\":\"/Game/Wave3Game/ArenaLevel\",\"build_navmesh\":true,"
            "\"camera\":{\"location\":[-380,0,190],\"rotation\":[-16,0,0]},"
            "\"actors\":["
            "{\"name\":\"ArenaFloor\",\"shape\":\"plane\",\"size_cm\":1000,\"location\":[0,0,0],\"color\":[0.45,0.52,0.48,1.0]},"
            "{\"name\":\"HeroMonolith\",\"shape\":\"box\",\"size_cm\":120,\"location\":[120,0,60],\"material\":\"/Game/Wave3Game/M_HeroGold\",\"blueprint\":\"/Game/Wave3Game/BP_Hero\",\"behavior_tree\":\"/Game/Wave3Game/BT_Guard\"},"
            "{\"name\":\"BeaconLight\",\"kind\":\"point_light\",\"location\":[40,-100,150],\"intensity\":4500,\"radius\":900}"
            "]}");
        CHECK(lvl_r.IsValid() && lvl_r->GetBoolField(TEXT("ok")));
        CHECK(lvl_r->GetBoolField(TEXT("navmesh_built")));
        CHECK(lvl_r->GetNumberField(TEXT("actor_count")) >= 6.0);

        srv.Shutdown();
    }

    // Phase 2: Fresh McpServer reloads all authored disk assets + .viomap.json and passes playtest_assert_av!
    {
        McpServer srv2;
        McpServerConfig cfg2{};
        cfg2.headless = true;
        cfg2.width = 480;
        cfg2.height = 270;
        CHECK(srv2.Initialize(cfg2));
        (void)srv2.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

        // Reload .viomap.json into fresh world
        TArray<AActor*> existing = srv2.World()->Actors;
        for (AActor* a : existing) if (IsValid(a)) a->Destroy();
        UMapLoadResult lr = LoadLevelIntoWorld(srv2.World(), "/Game/Wave3Game/ArenaLevel");
        CHECK(lr.ok);
        CHECK(lr.actors_spawned >= 6);
        CHECK(lr.meshes_bound >= 2);

        // Reload & execute persisted .viobt.json, .vioinput.json, .viomontage.json from disk
        auto* bt = LoadObject<UBehaviorTree>(nullptr, TEXT("/Game/Wave3Game/BT_Guard"));
        CHECK(bt != nullptr && bt->GetRootNode() != nullptr);
        auto* aic = srv2.World()->SpawnActor<AAIController>();
        CHECK(aic->RunBehaviorTree(bt));
        CHECK_EQ(bt->TickTree(aic, aic->GetBlackboardComponent(), 0.016f), EBTNodeResult::Succeeded);
        CHECK(aic->GetBlackboardComponent()->GetValueAsBool(FName(TEXT("Alerted"))));

        auto* imc = LoadObject<UInputMappingContext>(nullptr, TEXT("/Game/Wave3Game/IMC_Hero"));
        CHECK(imc != nullptr && imc->Mappings.Num() == 2);

        auto* mon = LoadObject<UAnimMontage>(nullptr, TEXT("/Game/Wave3Game/AM_Slash"));
        CHECK(mon != nullptr && mon->Sections.Num() == 2 && mon->Notifies.Num() == 1);
        FMontagePlayState mps = PlayMontage(mon, 1.0f);
        AdvanceMontage(mps, 0.25f, nullptr);
        CHECK(mps.bPlaying && mps.Position > 0.2f);

        // Play persisted MetaSound & assert Audio + Visual playtest passes!
        auto play_ms = CallMcpW3(srv2, 10, "asset_create_metasound",
            "{\"asset_path\":\"/Game/Wave3Game/MS_Chime\",\"duration_s\":0.25,\"osc_freq_hz\":523.25,\"osc_amp\":0.6,\"gain\":0.8,\"play_at_location\":[120,0,60]}");
        CHECK(play_ms.IsValid() && play_ms->GetBoolField(TEXT("ok")));

        if (ooo_test::HasLivePlatformGpu()) {
            const std::string cap_png = (tmp_proj / "reloaded_av.png").string();
            auto av = CallMcpW3(srv2, 11, "playtest_assert_av",
                "{\"capture_path\":\"" + Telemetry::EscapeJson(cap_png) + "\",\"require_non_blank\":true,\"min_luma_stddev\":5.0,"
                "\"audio_duration_ms\":120,\"min_audio_rms\":0.005,\"require_audio_event\":true}");
            CHECK(av.IsValid());
            CHECK(av.IsValid() && av->GetBoolField(TEXT("passed")));
        } else if (ooo_test::RequireLiveGpu()) {
            CHECK(false);
        }
        srv2.Shutdown();
    }

    fs::remove_all(tmp_proj, ec);
    FPaths::SetProjectDir(saved_proj);
}

// ============================================================================
// Wave 3 Track 6: Live 3-Process Dedicated Server + 2 Co-Op Clients Over
// Real Encrypted Localhost UDP Sockets (Authoritative Move + GAS Combat + PNGs)
// ============================================================================
OOO_TEST(Wave3_Track6_LiveThreeProcessDedicatedServerCoOp) {
#ifdef _WIN32
    CHECK(true);
#else
    const std::string bin_path = ooo_test::EngineCliBinaryPath();
    std::error_code ec;
    CHECK(fs::is_regular_file(bin_path, ec));

    ChildMcpProc srv_proc, cli1_proc, cli2_proc;
    CHECK(srv_proc.Start(bin_path, 640, 360));
    CHECK(cli1_proc.Start(bin_path, 640, 360));
    CHECK(cli2_proc.Start(bin_path, 640, 360));

    const std::string net_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const std::string hero1_rep = Uuid7::New().ToString();
    const std::string hero2_rep = Uuid7::New().ToString();

    // 1. Start encrypted UDP multi-client dedicated server on ephemeral OS port
    auto srv_net = srv_proc.CallTool("net_start_listen_server",
        "{\"port\":0,\"encryption_key_hex\":\"" + net_key + "\",\"allow_unapproved_dev_transport\":true}");
    CHECK(srv_net.IsValid() && srv_net->GetBoolField(TEXT("ok")));
    if (!srv_net.IsValid()) {
        srv_proc.Stop();
        cli1_proc.Stop();
        cli2_proc.Stop();
        return;
    }
    const int srv_port = static_cast<int>(srv_net->GetNumberField(TEXT("bound_port")));
    CHECK(srv_port > 0);

    // 2. Connect Client 1 and Client 2 to Dedicated Server over real localhost UDP
    auto c1_net = cli1_proc.CallTool("net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(srv_port) +
        ",\"encryption_key_hex\":\"" + net_key + "\",\"allow_unapproved_dev_transport\":true}");
    auto c2_net = cli2_proc.CallTool("net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(srv_port) +
        ",\"encryption_key_hex\":\"" + net_key + "\",\"allow_unapproved_dev_transport\":true}");
    CHECK(c1_net.IsValid() && c1_net->GetBoolField(TEXT("ok")));
    CHECK(c2_net.IsValid() && c2_net->GetBoolField(TEXT("ok")));

    // Wait for server to register both UDP clients
    int connected_cnt = 0;
    for (int i = 0; i < 40 && connected_cnt < 2; ++i) {
        auto sp = srv_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.016}");
        if (sp.IsValid()) {
            const TArray<TSharedPtr<FJsonValue>>* carr = nullptr;
            if (sp->TryGetArrayField(TEXT("connected_clients"), carr) && carr) {
                connected_cnt = carr->Num();
            }
        }
        if (connected_cnt < 2) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK_EQ(connected_cnt, 2);

    // 3. Spawn & bind matching Hero 1 (Blue) and Hero 2 (Crimson) characters across ALL 3 OS processes
    auto setupArena = [&](ChildMcpProc& p, const std::string& cam_args) {
        auto h1 = p.CallTool("actor_spawn",
            "{\"kind\":\"character\",\"shape\":\"box\",\"size_cm\":85,\"location\":[0,0,50],\"color\":[0.18,0.52,0.96,1.0],\"roughness\":0.3}");
        auto h2 = p.CallTool("actor_spawn",
            "{\"kind\":\"character\",\"shape\":\"box\",\"size_cm\":85,\"location\":[420,0,50],\"color\":[0.92,0.22,0.22,1.0],\"roughness\":0.3}");
        CHECK(h1.IsValid() && h2.IsValid());
        const std::string h1_id = h1->GetStringField(TEXT("actor_id")).Std();
        const std::string h2_id = h2->GetStringField(TEXT("actor_id")).Std();
        auto b1 = p.CallTool("net_poll_sync",
            "{\"bind_auth_actor_id\":\"" + h1_id + "\",\"auth_rep_id\":\"" + hero1_rep + "\",\"initial_health\":100.0}");
        auto b2 = p.CallTool("net_poll_sync",
            "{\"bind_auth_actor_id\":\"" + h2_id + "\",\"auth_rep_id\":\"" + hero2_rep + "\",\"initial_health\":100.0}");
        CHECK(b1.IsValid() && b2.IsValid());
        if (!cam_args.empty()) {
            CHECK(p.CallTool("camera_set_view", cam_args).IsValid());
        }
    };
    setupArena(srv_proc, "");
    setupArena(cli1_proc, "{\"location\":[-240,-260,210],\"look_at\":[260,0,60],\"fov\":60}");
    setupArena(cli2_proc, "{\"location\":[680,260,210],\"look_at\":[240,0,60],\"fov\":60}");

    // 4. Client 1 runs 6 predicted movement steps (+X) over real encrypted UDP -> Server authorizes & broadcasts to Client 1 + Client 2
    for (int step = 0; step < 6; ++step) {
        CHECK(cli1_proc.CallTool("net_poll_sync",
            "{\"dt_seconds\":0.05,\"auth_move_actor_id\":\"" + hero1_rep + "\",\"auth_move_input\":[1,0,0]}").IsValid());
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        CHECK(srv_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.05}").IsValid());
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        CHECK(cli1_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.016}").IsValid());
        CHECK(cli2_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.016}").IsValid());
    }

    // 5. Client 1 fires GAS ability toward Hero 2 -> Server validates hit & broadcasts authoritative Health = 75.0
    CHECK(cli1_proc.CallTool("net_poll_sync",
        "{\"dt_seconds\":0.016,\"auth_fire_attacker_id\":\"" + hero1_rep +
        "\",\"auth_fire_origin\":[150,0,50],\"auth_fire_dir\":[1,0,0],\"auth_fire_damage\":25.0}").IsValid());
    for (int i = 0; i < 12; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        CHECK(srv_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.016}").IsValid());
        CHECK(cli1_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.016}").IsValid());
        CHECK(cli2_proc.CallTool("net_poll_sync", "{\"dt_seconds\":0.016}").IsValid());
    }

    // 6. Query authoritative state across ALL 3 OS processes: < 2.0 cm position convergence & identical GAS Health = 75.0!
    auto qs_h1 = srv_proc.CallTool("net_poll_sync", "{\"query_auth_actor_id\":\"" + hero1_rep + "\"}");
    auto q1_h1 = cli1_proc.CallTool("net_poll_sync", "{\"query_auth_actor_id\":\"" + hero1_rep + "\"}");
    auto q2_h1 = cli2_proc.CallTool("net_poll_sync", "{\"query_auth_actor_id\":\"" + hero1_rep + "\"}");
    CHECK(qs_h1.IsValid() && q1_h1.IsValid() && q2_h1.IsValid());

    auto readX = [](const TSharedPtr<FJsonObject>& o) -> double {
        const TArray<TSharedPtr<FJsonValue>>* a = nullptr;
        if (o && o->TryGetArrayField(TEXT("auth_pos"), a) && a && a->Num() >= 1) return (*a)[0]->AsNumber();
        return -9999.0;
    };
    const double sx = readX(qs_h1), c1x = readX(q1_h1), c2x = readX(q2_h1);
    CHECK(sx > 100.0);
    CHECK(std::fabs(sx - c1x) < 2.0);
    CHECK(std::fabs(sx - c2x) < 2.0);

    auto qs_h2 = srv_proc.CallTool("net_poll_sync", "{\"query_auth_actor_id\":\"" + hero2_rep + "\"}");
    auto q1_h2 = cli1_proc.CallTool("net_poll_sync", "{\"query_auth_actor_id\":\"" + hero2_rep + "\"}");
    auto q2_h2 = cli2_proc.CallTool("net_poll_sync", "{\"query_auth_actor_id\":\"" + hero2_rep + "\"}");
    CHECK(qs_h2.IsValid() && q1_h2.IsValid() && q2_h2.IsValid());
    CHECK(std::fabs(qs_h2->GetNumberField(TEXT("auth_health")) - 75.0) < 0.01);
    CHECK(std::fabs(q1_h2->GetNumberField(TEXT("auth_health")) - 75.0) < 0.01);
    CHECK(std::fabs(q2_h2->GetNumberField(TEXT("auth_health")) - 75.0) < 0.01);

    // 7. Capture live Metal 3 screenshots from BOTH co-op clients showing synced arena from opposite angles!
    if (ooo_test::HasLivePlatformGpu()) {
        const fs::path art_dir(kWave3ArtifactDir);
        fs::create_directories(art_dir, ec);
        const std::string c1_png = (art_dir / "wave3_track6_coop_client1.png").string();
        const std::string c2_png = (art_dir / "wave3_track6_coop_client2.png").string();
        auto cap1 = cli1_proc.CallTool("render_frame_and_capture", "{\"output_path\":\"" + c1_png + "\"}");
        auto cap2 = cli2_proc.CallTool("render_frame_and_capture", "{\"output_path\":\"" + c2_png + "\"}");
        CHECK(cap1.IsValid() && cap1->GetBoolField(TEXT("ok")));
        CHECK(cap2.IsValid() && cap2->GetBoolField(TEXT("ok")));
        CHECK(fs::is_regular_file(c1_png, ec) && fs::file_size(c1_png) > 5000u);
        CHECK(fs::is_regular_file(c2_png, ec) && fs::file_size(c2_png) > 5000u);
    } else if (ooo_test::RequireLiveGpu()) {
        CHECK(false);
    }

    srv_proc.Stop();
    cli1_proc.Stop();
    cli2_proc.Stop();
#endif
}
