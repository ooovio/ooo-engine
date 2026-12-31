#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/builder.h"
#include "ooovio/engine_host.h"
#include "ooovio/material_compiler.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_font.h"
#include "ooovio/vio_media.h"
#include "ooovio/window.h"

#include "ue/Animation/AnimSequence.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Misc/Paths.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

static const std::string kWave4ArtifactDir = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W4(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeOrthoLightVPW4(const FVector& dir_to_sun, const FVector& center, float half_extent, float near_z, float far_z) {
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
    return MulMat4W4(P, V);
}

void BuildBoxW4(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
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

void BuildScreenQuadW4(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float half_w, float half_h) {
    v.clear(); idx.clear();
    // Vertical cinema screen in YZ plane facing -X toward camera
    const float p[4][3] = {
        {0.f, -half_w,  half_h},
        {0.f,  half_w,  half_h},
        {0.f,  half_w, -half_h},
        {0.f, -half_w, -half_h},
    };
    const float uv[4][2] = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};
    for (int k = 0; k < 4; ++k) {
        GpuVertex gv{};
        gv.pos[0] = p[k][0]; gv.pos[1] = p[k][1]; gv.pos[2] = p[k][2];
        gv.u = uv[k][0]; gv.v = uv[k][1];
        gv.normal[0] = PackSNorm16(-1.f);
        gv.normal[1] = PackSNorm16(0.f);
        gv.normal[2] = PackSNorm16(0.f);
        gv.color[0] = 255; gv.color[1] = 255; gv.color[2] = 255; gv.color[3] = 255;
        v.push_back(gv);
    }
    idx = {0, 1, 2, 0, 2, 3};
}

double ComputeSSIMW4(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, int h) {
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

void AppendHudTextW4(std::vector<GpuHudQuad>& out, const std::string& text,
                     float x, float y, float glyph_h,
                     float r, float g, float b, float a, uint32_t mode) {
    const FVioFontAtlas& font = FVioFontAtlas::GetDefault();
    float pen_x = x;
    for (unsigned char ch : text) {
        FVioGlyphMetrics gm = font.GetGlyph(static_cast<int>(ch));
        if (ch > 32 && ch < 127) {
            GpuHudQuad q{};
            q.x = pen_x;
            q.y = y;
            q.w = glyph_h * 0.85f;
            q.h = glyph_h;
            q.r = r; q.g = g; q.b = b; q.a = a;
            q.u0 = gm.u0; q.v0 = gm.v0; q.u1 = gm.u1; q.v1 = gm.v1;
            q.is_text = mode;
            out.push_back(q);
        }
        pen_x += glyph_h * gm.advance_ratio;
    }
}

TSharedPtr<FJsonObject> ParseJsonW4(const std::string& raw) {
    TSharedPtr<FJsonObject> obj;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), obj);
    return obj;
}

#ifndef _WIN32
struct ChildMcpProcW4 {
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
            auto resp = ParseJsonW4(resp_line);
            if (!resp.IsValid()) return nullptr;
            const TSharedPtr<FJsonObject>* res = nullptr;
            const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
            if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
            if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
            FString txt;
            if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
            return ParseJsonW4(txt.Std());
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

    ~ChildMcpProcW4() { Stop(); }
};
#endif

} // namespace

// ============================================================================
// Wave 4 Track 1: Real-Project Gameplay & Visual Completeness
//   - Cropout /Game/Village (NavMesh + Blueprint warm-up + overview camera)
//   - ActionRoguelike TestLevel live combat loop via isolated MCP process
// ============================================================================
OOOVIO_TEST(Wave4_Track1_CropoutPopulatedVillageAndArCombatLoop) {
    const fs::path art_dir(kWave4ArtifactDir);
    std::error_code ec;
    fs::create_directories(art_dir, ec);

#ifndef _WIN32
    const std::string bin_path = ooovio_test::EngineCliBinaryPath();
    const std::string crop_uproj = ooovio_test::CropoutRoot() + "/CropoutSampleProject.uproject";
    const std::string ar_uproj = ooovio_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";

    if (fs::is_regular_file(bin_path, ec) && fs::is_regular_file(crop_uproj, ec)) {
        const fs::path tmp_dir = fs::temp_directory_path() / ("ooovio_w4_crop_" + Uuid7::New().ToString().substr(0, 8));
        const fs::path frames_dir = tmp_dir / "frames";
        const fs::path out_json = tmp_dir / "bench.json";
        fs::create_directories(frames_dir, ec);

        std::string cmd = "\"" + bin_path + "\" bench --projects \"" + crop_uproj +
            ":/Game/Village\" --frames 4 --width 960 --height 540 --save-frames \"" +
            frames_dir.string() + "\" --out-json \"" + out_json.string() + "\" >/dev/null 2>&1";
        CHECK_EQ(::system(cmd.c_str()), 0);

        std::ifstream jf(out_json);
        std::ostringstream jss;
        jss << jf.rdbuf();
        auto root = ParseJsonW4(jss.str());
        CHECK(root.IsValid() && root->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* barr = nullptr;
        CHECK(root->TryGetArrayField(TEXT("projects"), barr) && barr && barr->Num() >= 1);
        auto po = (*barr)[0]->AsObject();
        CHECK(po.IsValid() && po->GetBoolField(TEXT("ok")));
        const TSharedPtr<FJsonObject>* bm = nullptr;
        CHECK(po->TryGetObjectField(TEXT("benchmark"), bm) && bm && bm->IsValid());
        const int draw_calls = static_cast<int>((*bm)->GetNumberField(TEXT("draw_calls")));
        const int tris = static_cast<int>((*bm)->GetNumberField(TEXT("triangles")));
        CHECK(draw_calls >= 5);
        CHECK(tris >= 35000);

        const fs::path src = frames_dir / "CropoutSampleProject.png";
        const fs::path dst = art_dir / "wave4_track1_cropout_populated_village.png";
        CHECK(fs::is_regular_file(src, ec) && fs::file_size(src) > 15000u);
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        std::printf("  [Wave4 Track 1a] Cropout /Game/Village OK (draws=%d, tris=%d)\n", draw_calls, tris);
        fs::remove_all(tmp_dir, ec);
    }

    if (fs::is_regular_file(bin_path, ec) && fs::is_regular_file(ar_uproj, ec)) {
        ChildMcpProcW4 mcp;
        CHECK(mcp.Start(bin_path, 960, 540));

        auto load_res = mcp.CallTool("project_load",
            std::string("{\"uproject_path\":\"") + ar_uproj + "\","
            "\"map\":\"/Game/ActionRoguelike/Maps/TestLevel\"}");
        CHECK(load_res.IsValid() && load_res->GetBoolField(TEXT("ok")));
        const int initial_actors = static_cast<int>(load_res->GetNumberField(TEXT("actor_count")));
        CHECK(initial_actors > 20);

        // Live combat loop: inject forward movement + primary attack input and tick world
        auto inp_w = mcp.CallTool("input_inject", "{\"key\":\"W\",\"event\":\"pressed\"}");
        CHECK(inp_w.IsValid());
        auto inp_atk = mcp.CallTool("input_inject", "{\"key\":\"LeftMouseButton\",\"event\":\"pressed\"}");
        CHECK(inp_atk.IsValid());
        auto tick_res = mcp.CallTool("world_tick", "{\"steps\":10,\"delta_seconds\":0.033}");
        CHECK(tick_res.IsValid() && tick_res->GetBoolField(TEXT("ok")));
        (void)mcp.CallTool("input_inject", "{\"key\":\"LeftMouseButton\",\"event\":\"released\"}");
        (void)mcp.CallTool("input_inject", "{\"key\":\"W\",\"event\":\"released\"}");

        auto snap = mcp.CallTool("world_get_snapshot", "{}");
        CHECK(snap.IsValid());
        const double t_sec = snap->GetNumberField(TEXT("time_seconds"));
        const int post_actors = static_cast<int>(snap->GetNumberField(TEXT("actor_count")));
        CHECK(t_sec > 0.15);
        CHECK(post_actors > 20);

        if (ooovio_test::HasLivePlatformGpu()) {
            const fs::path ar_png = art_dir / "wave4_track1_ar_combat_live.png";
            auto cap = mcp.CallTool("render_frame_and_capture",
                std::string("{\"output_path\":\"") + ar_png.string() + "\"}");
            CHECK(cap.IsValid() && cap->GetBoolField(TEXT("ok")));
            CHECK(fs::is_regular_file(ar_png, ec) && fs::file_size(ar_png) > 15000u);
        } else if (ooovio_test::RequireLiveGpu()) {
            CHECK(false);
        }
        std::printf("  [Wave4 Track 1b] ActionRoguelike TestLevel combat loop OK (actors=%d->%d, t=%.2fs)\n",
                    initial_actors, post_actors, t_sec);
        mcp.Stop();
    }
#endif
}

// ============================================================================
// Wave 4 Track 2: Complete Live Vulkan 1.3 Parity
//   - Live Metal 3 vs Vulkan 1.3 with 3D PBR + RVT + 2D Post-TAA HUD (all 4 modes)
//   - Live Vulkan 1.3 GPU Compute Particle Simulation vs CpuReferenceParticleSim
//   - Live CAMetalLayer VK_EXT_metal_surface + VkSwapchainKHR windowed present
// ============================================================================
OOOVIO_TEST(Wave4_Track2_Vulkan13HudRvtGpuParticlesAndSwapchain) {
    OOOVIO_SKIP_IF_NO_VULKAN_GPU("Wave4_Track2_Vulkan13HudRvtGpuParticlesAndSwapchain");
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave4_Track2_Vulkan13HudRvtGpuParticlesAndSwapchain");
    const int W = 640, H = 360;
    auto metal = ooovio_test::CreatePlatformTestRHIDevice();
    auto vk = CreateVulkanRHIDevice();
    CHECK(metal != nullptr && vk != nullptr);
    CHECK(metal->Initialize(W, H, true, nullptr));
    CHECK(vk->Initialize(W, H, true, nullptr));
    CHECK(GetVulkanRuntimeStats(vk.get()).hardware_active);

    // Build shared 3D geometry
    std::vector<GpuVertex> ground_v, box_v, pillar_v;
    std::vector<uint32_t> ground_i, box_i, pillar_i;
    BuildBoxW4(ground_v, ground_i, 700.f, 700.f, 10.f);
    BuildBoxW4(box_v, box_i, 60.f, 60.f, 60.f);
    BuildBoxW4(pillar_v, pillar_i, 42.f, 42.f, 95.f);

    // Shared 64x64 albedo texture & UI icon texture
    std::vector<uint8_t> alb(64u * 64u * 4u, 255u);
    std::vector<uint8_t> icon_px(64u * 64u * 4u, 255u);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            size_t o = (static_cast<size_t>(y) * 64u + static_cast<size_t>(x)) * 4u;
            bool chk = ((x / 8) ^ (y / 8)) & 1;
            alb[o + 0] = chk ? 210 : 95;
            alb[o + 1] = chk ? 175 : 120;
            alb[o + 2] = chk ? 115 : 155;
            alb[o + 3] = 255;

            float dx = static_cast<float>(x) - 31.5f;
            float dy = static_cast<float>(y) - 31.5f;
            float dist = std::sqrt(dx * dx + dy * dy);
            if (dist < 24.f) {
                icon_px[o + 0] = 40; icon_px[o + 1] = 220; icon_px[o + 2] = 175; icon_px[o + 3] = 255;
            } else if (dist < 29.f) {
                icon_px[o + 0] = 245; icon_px[o + 1] = 245; icon_px[o + 2] = 250; icon_px[o + 3] = 255;
            } else {
                icon_px[o + 0] = 24; icon_px[o + 1] = 32; icon_px[o + 2] = 48; icon_px[o + 3] = 220;
            }
        }
    }

    // Custom RVT-sampling material graph compiled identically to MSL and GLSL
    UMaterialGraph mg;
    {
        FMaterialExprNode rvt_n{};
        rvt_n.kind = EMaterialExprKind::RuntimeVirtualTextureSample;
        rvt_n.vec3_value[0] = 0.25f; rvt_n.vec3_value[1] = 0.68f; rvt_n.vec3_value[2] = 0.42f;
        mg.BaseColor = mg.AddNode(rvt_n);

        FMaterialExprNode rough_n{};
        rough_n.kind = EMaterialExprKind::Constant;
        rough_n.scalar_value = 0.35f;
        mg.Roughness = mg.AddNode(rough_n);

        FMaterialExprNode met_n{};
        met_n.kind = EMaterialExprKind::Constant;
        met_n.scalar_value = 0.15f;
        mg.Metallic = mg.AddNode(met_n);
    }
    const FCompiledMaterialShader msl_rvt = CompileMaterialGraphFullPbrMsl(mg);
    const FCompiledMaterialShader glsl_rvt = CompileMaterialGraphFullPbrGlsl(mg);
    CHECK(msl_rvt.ok && glsl_rvt.ok);

    // RVT 4x4 page table mapping tile (0,0) -> physical atlas tile (0,0) with vibrant emerald/teal stripe
    std::vector<uint32_t> rvt_pt(4u * 4u, 0x00000001u); // tile_x=0, tile_y=0, resident=1
    std::vector<uint8_t> rvt_atlas(64u * 64u * 4u, 255u);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            size_t o = (static_cast<size_t>(y) * 64u + static_cast<size_t>(x)) * 4u;
            rvt_atlas[o + 0] = 64u;
            rvt_atlas[o + 1] = 195u;
            rvt_atlas[o + 2] = 148u;
            rvt_atlas[o + 3] = 255u;
        }
    }
    GpuRvtUniforms rvt_u{};
    rvt_u.world_min_inv_size[0] = -800.f; rvt_u.world_min_inv_size[1] = -800.f;
    rvt_u.world_min_inv_size[2] = 1.f / 1600.f; rvt_u.world_min_inv_size[3] = 1.f / 1600.f;
    rvt_u.dims_enabled[0] = 4u; rvt_u.dims_enabled[1] = 4u; rvt_u.dims_enabled[2] = 1u; rvt_u.dims_enabled[3] = 1u;

    const Uuid7 id_ground = Uuid7::New();
    const Uuid7 id_box = Uuid7::New();
    const Uuid7 id_pillar = Uuid7::New();
    const Uuid7 id_alb = Uuid7::New();
    const Uuid7 id_icon = Uuid7::New();
    const Uuid7 id_rvt_mat = Uuid7::New();

    for (IRHIDevice* d : {metal.get(), vk.get()}) {
        CHECK(d->UploadStaticMesh(id_ground, ground_v.data(), static_cast<uint32_t>(ground_v.size()), ground_i.data(), static_cast<uint32_t>(ground_i.size()), 1));
        CHECK(d->UploadStaticMesh(id_box, box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()), 1));
        CHECK(d->UploadStaticMesh(id_pillar, pillar_v.data(), static_cast<uint32_t>(pillar_v.size()), pillar_i.data(), static_cast<uint32_t>(pillar_i.size()), 1));
        CHECK(d->UploadTextureRGBA8(id_alb, 64, 64, alb.data()));
        CHECK(d->UploadTextureRGBA8(id_icon, 64, 64, icon_px.data()));
        CHECK(d->UploadRuntimeVirtualTexture(rvt_pt.data(), 4u, 4u, rvt_atlas.data(), 64u, 64u, rvt_u));
    }
#ifdef _WIN32
    const FCompiledMaterialShader plat_rvt = CompileMaterialGraphFullPbrHlsl(mg);
    CHECK(plat_rvt.ok);
    CHECK(metal->CompileCustomMaterialShader(id_rvt_mat, plat_rvt.source, false));
#else
    CHECK(metal->CompileCustomMaterialShader(id_rvt_mat, msl_rvt.source, false));
#endif
    if (GetVulkanRuntimeStats(vk.get()).spirv_modules_compiled == 0u) {
        std::printf("  [Wave4_Track2] glslangValidator absent on host; skipping live Vulkan SPIR-V assertions\n");
        metal->Shutdown();
        vk->Shutdown();
        return;
    }
    CHECK(vk->CompileCustomMaterialShader(id_rvt_mat, glsl_rvt.source, false));

    const FVector cam_pos(-360.0, 0.0, 185.0);
    const FVector look_at(60.0, 0.0, 55.0);
    const FVector sun_dir = FVector(-0.55, -0.45, 0.70).GetSafeNormal();
    GpuFrameConstants frame{};
    GpuMat4 V = MakeLookAtMatrixZUp(cam_pos, look_at, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(60.f, static_cast<float>(W) / static_cast<float>(H), 10.f, 20000.f);
    frame.view_proj = MulMat4W4(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.cascade_view_proj[0] = MakeOrthoLightVPW4(sun_dir, FVector(40, 0, 40), 500.f, 10.f, 3000.f);
    frame.cascade_view_proj[1] = MakeOrthoLightVPW4(sun_dir, FVector(40, 0, 40), 1500.f, 10.f, 6000.f);
    frame.cascade_view_proj[2] = MakeOrthoLightVPW4(sun_dir, FVector(40, 0, 40), 4000.f, 10.f, 12000.f);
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
    frame.jitter_params[3] = static_cast<float>(1u | 2u | 4u);

    std::vector<RenderDrawItem> draws;
    {
        RenderDrawItem d{};
        d.mesh_id = id_ground;
        d.index_count = static_cast<uint32_t>(ground_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(40, 0, -10), FVector::OneVector));
        d.uniforms.base_color[0] = 0.50f; d.uniforms.base_color[1] = 0.54f; d.uniforms.base_color[2] = 0.50f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.80f;
        d.bound_origin[0] = 40.f; d.bound_origin[2] = -10.f; d.bound_radius = 900.f;
        d.cast_shadow = false;
        draws.push_back(d);
    }
    {
        RenderDrawItem d{};
        d.mesh_id = id_box;
        d.texture_id = id_alb;
        d.index_count = static_cast<uint32_t>(box_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator(0, 22, 0), FVector(50, -120, 55), FVector::OneVector));
        d.uniforms.base_color[0] = 1.0f; d.uniforms.base_color[1] = 1.0f; d.uniforms.base_color[2] = 1.0f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.55f; d.uniforms.material_params[3] = 1.0f;
        d.bound_origin[0] = 50.f; d.bound_origin[1] = -120.f; d.bound_origin[2] = 55.f; d.bound_radius = 120.f;
        d.cast_shadow = true;
        draws.push_back(d);
    }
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
    {
        RenderDrawItem d{};
        d.mesh_id = id_pillar;
        d.custom_shader_id = id_rvt_mat;
        d.index_count = static_cast<uint32_t>(pillar_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(105, 135, 85), FVector::OneVector));
        d.uniforms.base_color[0] = 1.0f; d.uniforms.base_color[1] = 1.0f; d.uniforms.base_color[2] = 1.0f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.35f; d.uniforms.material_params[1] = 0.15f;
        d.bound_origin[0] = 105.f; d.bound_origin[1] = 135.f; d.bound_origin[2] = 85.f; d.bound_radius = 140.f;
        d.cast_shadow = true;
        draws.push_back(d);
    }

    // 2D Post-TAA HUD overlay exercising all 4 modes (solid, SDF text, outlined SDF text, textured icon)
    std::vector<GpuHudQuad> hud;
    {
        GpuHudQuad bar{};
        bar.x = 16.f; bar.y = 14.f; bar.w = 340.f; bar.h = 56.f;
        bar.r = 0.08f; bar.g = 0.11f; bar.b = 0.18f; bar.a = 0.82f;
        bar.is_text = 0u;
        hud.push_back(bar);

        GpuHudQuad accent{};
        accent.x = 16.f; accent.y = 14.f; accent.w = 6.f; accent.h = 56.f;
        accent.r = 0.22f; accent.g = 0.86f; accent.b = 0.68f; accent.a = 1.0f;
        accent.is_text = 0u;
        hud.push_back(accent);

        GpuHudQuad badge{};
        badge.x = 30.f; badge.y = 22.f; badge.w = 40.f; badge.h = 40.f;
        badge.r = 1.f; badge.g = 1.f; badge.b = 1.f; badge.a = 1.f;
        badge.u0 = 0.f; badge.v0 = 0.f; badge.u1 = 1.f; badge.v1 = 1.f;
        badge.is_text = 3u;
        badge.texture_id = id_icon;
        hud.push_back(badge);

        AppendHudTextW4(hud, "OOOVIO ENGINE", 82.f, 20.f, 20.f, 0.96f, 0.98f, 1.0f, 1.0f, 1u);
        AppendHudTextW4(hud, "VULKAN 1.3 HUD", 82.f, 44.f, 18.f, 0.35f, 0.95f, 0.78f, 1.0f, 2u);
    }

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<GpuDecalItem> no_decals;
    CHECK(metal->RenderFrameAAA(frame, no_skin, draws, no_decals, hud, nullptr));
    CHECK(vk->RenderFrameAAA(frame, no_skin, draws, no_decals, hud, nullptr));

    std::vector<uint8_t> m_rgba, v_rgba;
    int mw = 0, mh = 0, vw = 0, vh = 0;
    CHECK(metal->ReadbackColorRGBA8(m_rgba, mw, mh));
    CHECK(vk->ReadbackColorRGBA8(v_rgba, vw, vh));
    CHECK_EQ(mw, W); CHECK_EQ(mh, H);
    CHECK_EQ(vw, W); CHECK_EQ(vh, H);

    const fs::path art_dir(kWave4ArtifactDir);
    std::error_code ec;
    fs::create_directories(art_dir, ec);
    CHECK(metal->SaveLastFramePNG((art_dir / "wave4_track2_metal3_hud_ref.png").string()));
    CHECK(vk->SaveLastFramePNG((art_dir / "wave4_track2_vulkan13_hud_parity.png").string()));

    const double ssim = ComputeSSIMW4(m_rgba, v_rgba, W, H);
    const VulkanRuntimeStats vstats = GetVulkanRuntimeStats(vk.get());
    CHECK(vstats.hud_passes >= 1u);
    CHECK(vstats.rvt_uploads >= 1u);
    CHECK(ssim >= 0.94);

    // Part B: Live Vulkan 1.3 GPU Compute Particle Simulation parity vs CpuReferenceParticleSim
    GpuParticleSimParams sp{};
    sp.gravity_dt[0] = 0.0f; sp.gravity_dt[1] = 0.0f; sp.gravity_dt[2] = -980.0f; sp.gravity_dt[3] = 0.016f;
    sp.drag_curl[0] = 0.25f; sp.drag_curl[1] = 45.0f; sp.drag_curl[2] = 0.02f; sp.drag_curl[3] = 1.25f;
    sp.start_color[0] = 1.0f; sp.start_color[1] = 0.6f; sp.start_color[2] = 0.2f; sp.start_color[3] = 1.0f;
    sp.end_color[0] = 0.2f; sp.end_color[1] = 0.3f; sp.end_color[2] = 0.9f; sp.end_color[3] = 0.0f;
    sp.count = 128u;

    std::vector<GpuParticleState> cpu_p(sp.count);
    for (uint32_t i = 0; i < sp.count; ++i) {
        cpu_p[i].pos_age[0] = static_cast<float>(i) * 4.5f - 200.0f;
        cpu_p[i].pos_age[1] = std::sin(static_cast<float>(i) * 0.3f) * 80.0f;
        cpu_p[i].pos_age[2] = 50.0f + static_cast<float>(i % 16) * 12.0f;
        cpu_p[i].pos_age[3] = (i == 0) ? 1.99f : (0.1f + static_cast<float>(i % 10) * 0.1f);
        cpu_p[i].vel_life[0] = 20.0f * std::cos(static_cast<float>(i));
        cpu_p[i].vel_life[1] = 20.0f * std::sin(static_cast<float>(i));
        cpu_p[i].vel_life[2] = 180.0f;
        cpu_p[i].vel_life[3] = 2.0f;
        cpu_p[i].size_flags[0] = 14.0f;
        cpu_p[i].size_flags[1] = 14.0f;
        cpu_p[i].size_flags[2] = 4.0f;
        cpu_p[i].size_flags[3] = 1.0f;
    }
    std::vector<GpuParticleState> gpu_p = cpu_p;
    CpuReferenceParticleSim(sp, cpu_p);
    CHECK(vk->SimulateGpuParticles(sp, gpu_p));

    float max_err = 0.0f;
    for (uint32_t i = 0; i < sp.count; ++i) {
        for (int k = 0; k < 4; ++k) {
            max_err = std::max(max_err, std::fabs(cpu_p[i].pos_age[k] - gpu_p[i].pos_age[k]));
            max_err = std::max(max_err, std::fabs(cpu_p[i].vel_life[k] - gpu_p[i].vel_life[k]));
            max_err = std::max(max_err, std::fabs(cpu_p[i].color[k] - gpu_p[i].color[k]));
        }
    }
    const VulkanRuntimeStats vstats2 = GetVulkanRuntimeStats(vk.get());
    CHECK(vstats2.compute_particle_dispatches >= 1u);
    CHECK(max_err < 1e-3f);

    metal->Shutdown();
    vk->Shutdown();

    // Part C: Live CAMetalLayer VK_EXT_metal_surface + VkSwapchainKHR windowed presentation
    uint32_t sw_presents = 0u;
#ifdef __APPLE__
    void* offscreen_layer = CreateOffscreenMetalLayer(320, 180);
    CHECK(offscreen_layer != nullptr);
    {
        auto vk_sw = CreateVulkanRHIDevice();
        CHECK(vk_sw != nullptr);
        CHECK(vk_sw->Initialize(320, 180, /*headless=*/false, offscreen_layer));
        const VulkanRuntimeStats sw_init = GetVulkanRuntimeStats(vk_sw.get());
        CHECK(sw_init.hardware_active);
        CHECK(vk_sw->RenderFrameAAA(frame, no_skin, {}, no_decals, {}, nullptr));
        const VulkanRuntimeStats sw_post = GetVulkanRuntimeStats(vk_sw.get());
        sw_presents = sw_post.swapchain_presents;
        CHECK(sw_presents >= 1u);
        vk_sw->Shutdown();
    }
    DestroyOffscreenMetalLayer(offscreen_layer);
#endif
    std::printf("  [Wave4 Track 2] Vulkan 1.3 vs Metal 3 HUD+RVT SSIM=%.4f, particle max_err=%.6f, swapchain_presents=%u\n",
                ssim, max_err, sw_presents);
}

// ============================================================================
// Wave 4 Track 3: Native Apple VideoToolbox H.264 MP4 Hardware Decode -> GPU
// ============================================================================
OOOVIO_TEST(Wave4_Track3_AppleVideoToolboxH264Mp4DecodeToGpu) {
#if defined(__APPLE__) || defined(_WIN32)
    const int VW = 320, VH = 180;
    std::vector<FVioVideoFrame> src_frames(12);
    for (int f = 0; f < 12; ++f) {
        src_frames[f].Width = VW;
        src_frames[f].Height = VH;
        src_frames[f].RGBA8.resize(static_cast<size_t>(VW) * static_cast<size_t>(VH) * 4u);
        for (int y = 0; y < VH; ++y) {
            for (int x = 0; x < VW; ++x) {
                uint8_t r = 20, g = 20, b = 20;
                if (f < 4) {
                    r = 225; g = 38; b = 42;
                } else if (f < 8) {
                    r = 35; g = 210; b = 78;
                } else {
                    r = 36; g = 92; b = 232;
                }
                // Crisp outer white cinema border & corner color test patches
                if (x < 8 || x >= VW - 8 || y < 8 || y >= VH - 8) {
                    r = 242; g = 245; b = 250;
                } else if (x >= 16 && x < 48 && y >= 16 && y < 40) {
                    r = 235; g = 55; b = 55; // red swatch
                } else if (x >= 56 && x < 88 && y >= 16 && y < 40) {
                    r = 55; g = 220; b = 95; // green swatch
                } else if (x >= 96 && x < 128 && y >= 16 && y < 40) {
                    r = 65; g = 185; b = 245; // cyan swatch
                } else if (std::abs(x - VW / 2) < 4 && std::abs(y - VH / 2) < 28) {
                    r = 250; g = 230; b = 80; // animated progress emblem
                } else if (std::abs(y - VH / 2) < 4 && std::abs(x - VW / 2) < 28) {
                    r = 250; g = 230; b = 80;
                } else if (y > VH - 24 && y < VH - 14 && x > 20 && x < 20 + ((VW - 40) * (f + 1)) / 12) {
                    r = 250; g = 210; b = 60; // scrub bar
                }
                size_t o = (static_cast<size_t>(y) * static_cast<size_t>(VW) + static_cast<size_t>(x)) * 4u;
                src_frames[f].RGBA8[o + 0] = r;
                src_frames[f].RGBA8[o + 1] = g;
                src_frames[f].RGBA8[o + 2] = b;
                src_frames[f].RGBA8[o + 3] = 255u;
            }
        }
    }

    const fs::path mp4_path = fs::temp_directory_path() /
        ("ooovio_w4_test_h264_" + Uuid7::New().ToString().substr(0, 8) + ".mp4");
    std::error_code ec;
    CHECK(EncodeTestMp4VideoHardware(mp4_path.string(), src_frames, 30.0f));
    CHECK(fs::is_regular_file(mp4_path, ec) && fs::file_size(mp4_path) > 1024u);

    auto* player = NewObject<UVioMediaPlayer>();
    auto* media_tex = NewObject<UVioMediaTexture>();
    CHECK(player->OpenSource(FString(mp4_path.string())));
    CHECK(player->IsHardwareVideoDecoded());
    CHECK_EQ(player->GetVideoWidth(), VW);
    CHECK_EQ(player->GetVideoHeight(), VH);
    media_tex->SetMediaPlayer(player);

    auto sampleOffCenter = [&](int px, int py, uint8_t& r, uint8_t& g, uint8_t& b) {
        const auto& buf = player->GetCurrentFrameRGBA8();
        CHECK(buf.size() >= static_cast<size_t>(VW * VH * 4));
        size_t o = (static_cast<size_t>(py) * static_cast<size_t>(VW) + static_cast<size_t>(px)) * 4u;
        r = buf[o + 0]; g = buf[o + 1]; b = buf[o + 2];
    };

    // Verify H.264 decoded red -> green -> blue phases accurately
    uint8_t r = 0, g = 0, b = 0;
    CHECK(player->Seek(0.0));
    sampleOffCenter(220, 100, r, g, b);
    CHECK(r > 150 && r > g + 70 && r > b + 70);

    CHECK(player->Seek(5.0 / 30.0));
    sampleOffCenter(220, 100, r, g, b);
    CHECK(g > 140 && g > r + 60 && g > b + 50);

    CHECK(player->Seek(10.0 / 30.0));
    sampleOffCenter(220, 100, r, g, b);
    CHECK(b > 150 && b > r + 70 && b > g + 50);

    // Render live hardware-decoded video frame onto a 3D cinema screen via live Metal 3
    CHECK(media_tex->UpdateResourceFromPlayer());
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave4_Track3_AppleVideoToolboxH264Mp4DecodeToGpu");
    const int W = 960, H = 540;
    auto metal = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(metal && metal->Initialize(W, H, true, nullptr));

    std::vector<GpuVertex> floor_v, bezel_v, screen_v;
    std::vector<uint32_t> floor_i, bezel_i, screen_i;
    BuildBoxW4(floor_v, floor_i, 500.f, 500.f, 10.f);
    BuildBoxW4(bezel_v, bezel_i, 12.f, 178.f, 104.f);
    BuildScreenQuadW4(screen_v, screen_i, 160.f, 90.f);

    const Uuid7 id_floor = Uuid7::New();
    const Uuid7 id_bezel = Uuid7::New();
    const Uuid7 id_screen = Uuid7::New();
    const Uuid7 id_vid_tex = Uuid7::New();
    CHECK(metal->UploadStaticMesh(id_floor, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1));
    CHECK(metal->UploadStaticMesh(id_bezel, bezel_v.data(), static_cast<uint32_t>(bezel_v.size()), bezel_i.data(), static_cast<uint32_t>(bezel_i.size()), 1));
    CHECK(metal->UploadStaticMesh(id_screen, screen_v.data(), static_cast<uint32_t>(screen_v.size()), screen_i.data(), static_cast<uint32_t>(screen_i.size()), 1));
    CHECK(metal->UploadTextureRGBA8(id_vid_tex, media_tex->SizeX, media_tex->SizeY, media_tex->RGBA8Pixels.data()));

    const FVector cam_pos(-320.0, -35.0, 128.0);
    const FVector look_at(100.0, 0.0, 118.0);
    const FVector sun_dir = FVector(-0.6, -0.3, 0.74).GetSafeNormal();
    GpuFrameConstants frame{};
    GpuMat4 V = MakeLookAtMatrixZUp(cam_pos, look_at, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(52.f, static_cast<float>(W) / static_cast<float>(H), 10.f, 15000.f);
    frame.view_proj = MulMat4W4(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.cascade_view_proj[0] = MakeOrthoLightVPW4(sun_dir, FVector(60, 0, 100), 600.f, 10.f, 3000.f);
    frame.cascade_view_proj[1] = MakeOrthoLightVPW4(sun_dir, FVector(60, 0, 100), 1600.f, 10.f, 6000.f);
    frame.cascade_view_proj[2] = MakeOrthoLightVPW4(sun_dir, FVector(60, 0, 100), 4000.f, 10.f, 12000.f);
    frame.cascade_splits[0] = 2500.f; frame.cascade_splits[1] = 8000.f; frame.cascade_splits[2] = 20000.f;
    frame.camera_pos[0] = static_cast<float>(cam_pos.X);
    frame.camera_pos[1] = static_cast<float>(cam_pos.Y);
    frame.camera_pos[2] = static_cast<float>(cam_pos.Z);
    frame.sun_dir[0] = static_cast<float>(sun_dir.X);
    frame.sun_dir[1] = static_cast<float>(sun_dir.Y);
    frame.sun_dir[2] = static_cast<float>(sun_dir.Z);
    frame.sun_dir[3] = 2.4f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.94f; frame.sun_color[2] = 0.86f; frame.sun_color[3] = 1.1f;
    frame.sky_color[0] = 0.14f; frame.sky_color[1] = 0.18f; frame.sky_color[2] = 0.28f; frame.sky_color[3] = 0.0f;
    frame.post_params[0] = 0.0f; frame.post_params[1] = 0.25f; frame.post_params[2] = 10.0f; frame.post_params[3] = 1.0f;
    frame.scene_tint[0] = 1.f; frame.scene_tint[1] = 1.f; frame.scene_tint[2] = 1.f; frame.scene_tint[3] = 1.f;
    frame.point_lights[0].pos_radius[0] = -120.f; frame.point_lights[0].pos_radius[1] = 0.f;
    frame.point_lights[0].pos_radius[2] = 150.f; frame.point_lights[0].pos_radius[3] = 800.f;
    frame.point_lights[0].color_inten[0] = 1.0f; frame.point_lights[0].color_inten[1] = 0.95f;
    frame.point_lights[0].color_inten[2] = 0.90f; frame.point_lights[0].color_inten[3] = 3500.f;

    std::vector<RenderDrawItem> draws;
    {
        RenderDrawItem d{};
        d.mesh_id = id_floor;
        d.index_count = static_cast<uint32_t>(floor_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(0, 0, -10), FVector::OneVector));
        d.uniforms.base_color[0] = 0.18f; d.uniforms.base_color[1] = 0.20f; d.uniforms.base_color[2] = 0.25f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = 0.35f; d.uniforms.material_params[1] = 0.15f;
        d.bound_radius = 800.f;
        draws.push_back(d);
    }
    {
        RenderDrawItem d{};
        d.mesh_id = id_bezel;
        d.index_count = static_cast<uint32_t>(bezel_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(120, 0, 125), FVector::OneVector));
        d.uniforms.base_color[0] = 0.12f; d.uniforms.base_color[1] = 0.14f; d.uniforms.base_color[2] = 0.18f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = 0.28f; d.uniforms.material_params[1] = 0.85f;
        d.bound_origin[0] = 120.f; d.bound_origin[2] = 125.f; d.bound_radius = 240.f;
        draws.push_back(d);
    }
    {
        RenderDrawItem d{};
        d.mesh_id = id_screen;
        d.texture_id = id_vid_tex;
        d.index_count = static_cast<uint32_t>(screen_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(105, 0, 125), FVector::OneVector));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = 0.25f; d.uniforms.material_params[3] = 1.0f;
        d.bound_origin[0] = 105.f; d.bound_origin[2] = 125.f; d.bound_radius = 220.f;
        draws.push_back(d);
    }

    std::vector<GpuHudQuad> hud;
    AppendHudTextW4(hud, "VIDEOTOOLBOX H.264 HW DECODE", 24.f, 20.f, 20.f, 0.96f, 0.98f, 1.0f, 1.0f, 2u);

    CHECK(metal->RenderFrameAAA(frame, {}, draws, {}, hud, nullptr));
    const fs::path png_out = fs::path(kWave4ArtifactDir) / "wave4_track3_videotoolbox_h264_screen.png";
    fs::create_directories(png_out.parent_path(), ec);
    CHECK(metal->SaveLastFramePNG(png_out.string()));
    CHECK(fs::is_regular_file(png_out, ec) && fs::file_size(png_out) > 15000u);
    metal->Shutdown();

    fs::remove(mp4_path, ec);
    std::printf("  [Wave4 Track 3] Apple VideoToolbox H.264 MP4 hardware decode -> GPU texture OK (%dx%d)\n", VW, VH);
#endif
}

// ============================================================================
// Wave 4 Track 4: Deep Binary .uasset AnimBP Decoding, 2D BlendSpace +
// Per-Bone Upper-Body Montage Layering, and Stylized Water Material Parity
// ============================================================================
OOOVIO_TEST(Wave4_Track4_BinaryAnimBpLayeredSlotBlendSpaceAndWaterMat) {
    std::error_code ec;
    // Part A: Real binary ActionRoguelike .uasset AnimBP & BlendSpace/AimOffset parsing
    const std::string gideon_abp = ooovio_test::ActionRoguelikeRoot() + "/Content/ControlRig/Characters/Mannequins/Animations/Gideon/GideonManny_AnimBlueprint.uasset";
    const std::string ao_bs = ooovio_test::ActionRoguelikeRoot() + "/Content/ControlRig/Characters/Mannequins/Animations/Gideon/AO_Blendspace.uasset";
    const std::string spider_bs = ooovio_test::ActionRoguelikeRoot() + "/Content/ExampleContent/Enemy_Great_Spider/Animation/BS_SpiderBoss.uasset";
    const std::string spider_abp = ooovio_test::ActionRoguelikeRoot() + "/Content/ExampleContent/Enemy_Great_Spider/Animation/ABP_SpiderBoss.uasset";

    if (fs::is_regular_file(gideon_abp, ec)) {
        ParsedAnimBPGraph g{};
        CHECK(InspectAnimBlueprintGraph(gideon_abp, g));
        CHECK(!g.state_names.empty());
        CHECK(!g.slot_names.empty() || !g.aim_offset_paths.empty() || !g.blendspace_paths.empty());
        std::printf("  [Wave4 Track 4a] GideonManny_AnimBlueprint: states=%zu, trans=%zu, slots=%zu, aim_offsets=%zu, bs_samples=%zu\n",
                    g.state_names.size(), g.transitions.size(), g.slot_names.size(),
                    g.aim_offset_paths.size(), g.blendspace_samples.size());
    }
    if (fs::is_regular_file(ao_bs, ec)) {
        std::vector<ParsedBlendSpaceSample> ao_samples;
        CHECK(InspectBlendSpaceSamples(ao_bs, ao_samples));
        CHECK(ao_samples.size() >= 2u);
        for (const auto& s : ao_samples) {
            CHECK(!s.sequence_path.empty());
            CHECK(std::isfinite(s.x) && std::isfinite(s.y));
        }
    }
    if (fs::is_regular_file(spider_bs, ec)) {
        std::vector<ParsedBlendSpaceSample> sp_samples;
        CHECK(InspectBlendSpaceSamples(spider_bs, sp_samples));
        CHECK(sp_samples.size() >= 2u);
    }
    if (fs::is_regular_file(spider_abp, ec)) {
        ParsedAnimBPGraph sg{};
        CHECK(InspectAnimBlueprintGraph(spider_abp, sg));
        CHECK(!sg.state_names.empty() || !sg.blendspace_paths.empty());
    }

    // Part B: 2D Bilinear BlendSpace evaluation + BlendPosesPerBone upper-body montage masking
    FReferenceSkeleton skel;
    auto addBone = [&](const char* name, int32 parent, const FVector& pos) {
        FMeshBoneInfo bi;
        bi.Name = FName(name);
        bi.ParentIndex = parent;
        skel.RefBoneInfo.Add(bi);
        skel.RefBonePose.Add(FTransform(FQuat::Identity, pos, FVector::OneVector));
    };
    addBone("root",     INDEX_NONE, FVector(0.0, 0.0, 0.0));
    addBone("pelvis",   0,          FVector(0.0, 0.0, 90.0));
    addBone("spine_01", 1,          FVector(0.0, 0.0, 25.0));
    addBone("hand_r",   2,          FVector(15.0, 35.0, 20.0));

    auto makeConstClip = [&](double pelvis_x, double hand_z) -> UAnimSequence* {
        UAnimSequence* seq = NewObject<UAnimSequence>();
        seq->SequenceLength = 1.0f;
        seq->bLooping = true;
        for (int32 bi = 0; bi < skel.GetNum(); ++bi) {
            FRawAnimSequenceTrack tr;
            tr.BoneName = skel.RefBoneInfo[bi].Name;
            FTransform xf = skel.RefBonePose[bi];
            if (bi == 1) xf.Translation.X += pelvis_x;
            if (bi == 3) xf.Translation.Z += hand_z;
            tr.PosKeys.Add(xf.Translation);
            tr.RotKeys.Add(xf.Rotation);
            tr.ScaleKeys.Add(xf.Scale3D);
            seq->BoneTracks.Add(std::move(tr));
        }
        return seq;
    };

    auto* bs = NewObject<UBlendSpace>();
    bs->Samples.Add({makeConstClip(0.0,   0.0),  FVector2D(0.0,   0.0)});
    bs->Samples.Add({makeConstClip(100.0, 0.0),  FVector2D(100.0, 0.0)});
    bs->Samples.Add({makeConstClip(0.0,   40.0), FVector2D(0.0,   100.0)});
    bs->Samples.Add({makeConstClip(100.0, 40.0), FVector2D(100.0, 100.0)});

    std::vector<std::pair<int32, double>> weights;
    CHECK(bs->FindBlendWeights(FVector2D(50.0, 50.0), weights));
    CHECK(weights.size() >= 2u);
    double wsum = 0.0;
    for (const auto& [idx, w] : weights) { CHECK(idx >= 0 && idx < 4); wsum += w; }
    CHECK_NEAR(wsum, 1.0, 1e-4);

    TArray<FTransform> loco_pose;
    bs->EvaluatePose(FVector2D(50.0, 50.0), 0.5f, skel, loco_pose);
    CHECK_EQ(loco_pose.Num(), 4);
    CHECK_NEAR(loco_pose[1].Translation.X, 50.0, 5.0);
    CHECK_NEAR(loco_pose[3].Translation.Z, 40.0, 5.0);

    // Upper-body attack montage raises hand_r by +80cm & twists spine_01, while lower body stays on locomotion
    UAnimSequence* attack_clip = makeConstClip(-999.0, 80.0);
    TArray<FTransform> attack_pose;
    attack_clip->EvaluatePose(0.5f, skel, attack_pose, nullptr);

    TArray<FTransform> layered_pose;
    const int32 spine_idx = skel.FindBoneIndex(FName("spine_01"));
    CHECK_EQ(spine_idx, 2);
    BlendPosesPerBone(skel, loco_pose, attack_pose, spine_idx, 1, 1.0f, layered_pose);
    CHECK_EQ(layered_pose.Num(), 4);
    // Lower body (pelvis) MUST stay untouched at locomotion X ~= 50 (NOT -999!)
    CHECK_NEAR(layered_pose[1].Translation.X, loco_pose[1].Translation.X, 1e-3);
    // Upper body (hand_r) MUST adopt the attack montage height (+80 over ref 20 = 100)
    CHECK_NEAR(layered_pose[3].Translation.Z, 100.0, 1e-3);

    // Part C: Stylized LandscapeLayerBlend + DepthFade water material compiles to BOTH live Metal 3 & Vulkan 1.3 PSOs
    UMaterialGraph wmg;
    {
        auto c3 = [&](float r, float g, float b) {
            FMaterialExprNode n{}; n.kind = EMaterialExprKind::Constant3;
            n.vec3_value[0] = r; n.vec3_value[1] = g; n.vec3_value[2] = b;
            return wmg.AddNode(n);
        };
        FMaterialExprNode llb{};
        llb.kind = EMaterialExprKind::LandscapeLayerBlend;
        llb.input_a = c3(0.24f, 0.56f, 0.22f); // grass
        llb.input_b = c3(0.76f, 0.68f, 0.45f); // shoreline sand
        llb.input_c = c3(0.38f, 0.40f, 0.44f); // cliff rock
        wmg.BaseColor = wmg.AddNode(llb);

        FMaterialExprNode df{};
        df.kind = EMaterialExprKind::DepthFade;
        df.const_a = 0.85f;
        df.scalar_value = 180.0f;
        const Uuid7 df_id = wmg.AddNode(df);
        wmg.Opacity = df_id;
        wmg.Emissive = df_id;

        FMaterialExprNode rn{};
        rn.kind = EMaterialExprKind::Constant;
        rn.scalar_value = 0.18f;
        wmg.Roughness = wmg.AddNode(rn);
    }
    const FCompiledMaterialShader water_msl = CompileMaterialGraphFullPbrMsl(wmg);
    const FCompiledMaterialShader water_glsl = CompileMaterialGraphFullPbrGlsl(wmg);
    CHECK(water_msl.ok && water_glsl.ok);
    CHECK(water_msl.source.find("llb_hm_") != std::string::npos);
    CHECK(water_glsl.source.find("llb_hm_") != std::string::npos);
    CHECK(water_msl.source.find("exp(") != std::string::npos);
    CHECK(water_glsl.source.find("exp(") != std::string::npos);

    OOOVIO_SKIP_IF_NO_VULKAN_GPU("Wave4_Track4_WaterMatGpu");
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave4_Track4_WaterMatGpu");
    auto metal = ooovio_test::CreatePlatformTestRHIDevice();
    auto vk = CreateVulkanRHIDevice();
    CHECK(metal && metal->Initialize(128, 128, true, nullptr));
    CHECK(vk && vk->Initialize(128, 128, true, nullptr));
    const Uuid7 id_wmat = Uuid7::New();
#ifdef _WIN32
    const FCompiledMaterialShader plat_wmat = CompileMaterialGraphFullPbrHlsl(wmg);
    CHECK(plat_wmat.ok);
    CHECK(metal->CompileCustomMaterialShader(id_wmat, plat_wmat.source, false));
#else
    CHECK(metal->CompileCustomMaterialShader(id_wmat, water_msl.source, false));
#endif
    if (GetVulkanRuntimeStats(vk.get()).spirv_modules_compiled == 0u) {
        std::printf("  [Wave4_Track4b] glslangValidator absent on host; skipping live Vulkan SPIR-V assertions\n");
        metal->Shutdown();
        vk->Shutdown();
        return;
    }
    CHECK(vk->CompileCustomMaterialShader(id_wmat, water_glsl.source, false));
    metal->Shutdown();
    vk->Shutdown();
    std::printf("  [Wave4 Track 4b] 2D BlendSpace + BlendPosesPerBone + Metal 3 & Vulkan 1.3 Water/Terrain PSOs OK\n");
}

// ============================================================================
// Wave 4 Track 5: Multi-Process Concurrent Module Build Lock (flock) Stress
// ============================================================================
OOOVIO_TEST(Wave4_Track5_ConcurrentModuleBuildLockStress) {
#ifndef _WIN32
    std::error_code ec;
    const std::string suffix = Uuid7::New().ToString().substr(0, 8);
    const fs::path proj_dir = fs::temp_directory_path() / ("ooovio_w4_lock_proj_" + suffix);
    const fs::path mod_dir = proj_dir / "Source" / "LockTestMod";
    fs::create_directories(mod_dir, ec);

    const fs::path uproj = proj_dir / "LockTestProj.uproject";
    {
        std::ofstream f(uproj);
        f << "{\n"
          << "  \"FileVersion\": 3,\n"
          << "  \"EngineAssociation\": \"5.9\",\n"
          << "  \"Modules\": [\n"
          << "    { \"Name\": \"LockTestMod\", \"Type\": \"Runtime\", \"LoadingPhase\": \"Default\" }\n"
          << "  ]\n"
          << "}\n";
    }
    {
        std::ofstream f(mod_dir / "LockTestMod.cpp");
        f << "#include \"Modules/ModuleManager.h\"\n"
          << "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, LockTestMod, \"LockTestMod\");\n";
    }

    const std::string self_bin = ooovio_test::CurrentTestBinaryPath();
    CHECK(fs::is_regular_file(self_bin, ec));
    const std::string uproj_str = uproj.string();

    constexpr int kWorkers = 3;
    pid_t pids[kWorkers]{-1, -1, -1};
    int pipes[kWorkers][2]{{-1, -1}, {-1, -1}, {-1, -1}};

    for (int i = 0; i < kWorkers; ++i) {
        CHECK_EQ(::pipe(pipes[i]), 0);
        pids[i] = ::fork();
        CHECK(pids[i] >= 0);
        if (pids[i] == 0) {
            ::close(pipes[i][0]);
            ::dup2(pipes[i][1], STDOUT_FILENO);
            ::close(pipes[i][1]);
            char* argv_c[] = {
                const_cast<char*>(self_bin.c_str()),
                const_cast<char*>("--internal-resolve-modules"),
                const_cast<char*>(uproj_str.c_str()),
                nullptr
            };
            ::execv(self_bin.c_str(), argv_c);
            ::_exit(127);
        }
        ::close(pipes[i][1]);
    }

    std::string shared_bins;
    int rebuilt_count = 0;
    for (int i = 0; i < kWorkers; ++i) {
        std::string raw;
        char buf[2048]{};
        ssize_t n = 0;
        while ((n = ::read(pipes[i][0], buf, sizeof(buf) - 1)) > 0) {
            raw.append(buf, static_cast<size_t>(n));
        }
        ::close(pipes[i][0]);
        int st = 0;
        CHECK_EQ(::waitpid(pids[i], &st, 0), pids[i]);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
        std::string msg;
        std::istringstream iss(raw);
        std::string ln;
        while (std::getline(iss, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.find('|') != std::string::npos) msg = ln;
        }
        auto p1 = msg.find('|');
        auto p2 = (p1 != std::string::npos) ? msg.find('|', p1 + 1) : std::string::npos;
        CHECK(p1 != std::string::npos && p2 != std::string::npos);
        if (p1 == std::string::npos || p2 == std::string::npos) continue;
        if (msg.substr(0, p1) == "1") ++rebuilt_count;
        std::string bins = msg.substr(p1 + 1, p2 - p1 - 1);
        std::string err = msg.substr(p2 + 1);
        CHECK(!bins.empty());
        CHECK(err.empty());
        if (shared_bins.empty()) shared_bins = bins;
        else CHECK_EQ(bins, shared_bins);
    }

    CHECK(rebuilt_count >= 1);
#ifdef __APPLE__
    const fs::path dylib_path = fs::path(shared_bins) / "libLockTestMod.dylib";
#else
    const fs::path dylib_path = fs::path(shared_bins) / "libLockTestMod.so";
#endif
    CHECK(fs::is_regular_file(dylib_path, ec) && fs::file_size(dylib_path) > 4096u);
    std::printf("  [Wave4 Track 5] 3-way concurrent module build flock() stress OK (rebuilt=%d/3, dylib=%zuB)\n",
                rebuilt_count, static_cast<size_t>(fs::file_size(dylib_path)));

    // Clean up temp project and its ooovio_mod_cache/<hash> directory
    fs::path cache_entry = fs::path(shared_bins).parent_path().parent_path();
    if (cache_entry.parent_path().filename() == "ooovio_mod_cache") {
        fs::remove_all(cache_entry, ec);
    }
    fs::remove_all(proj_dir, ec);
#endif
}
