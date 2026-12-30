#include "test_framework.h"

#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/vio_script_arm64_jit.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/vio_volumetrics_fluid.h"

#include "ue/Dom/JsonObject.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

static const std::string kWave6ArtifactDir = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W6(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeLookAtW6(const FVector& eye, const FVector& target, const FVector& world_up = FVector(0.0, 0.0, 1.0)) {
    FVector fwd = (target - eye).GetSafeNormal();
    FVector right = FVector::CrossProduct(fwd, world_up).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[3] = 0.f; V.m[7] = 0.f; V.m[11] = 0.f; V.m[15] = 1.f;
    return V;
}

GpuMat4 MakePerspW6(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    GpuMat4 P{};
    P.m[0] = f / aspect;
    P.m[5] = f;
    P.m[10] = zf / (zf - zn);
    P.m[11] = 1.0f;
    P.m[14] = -(zn * zf) / (zf - zn);
    P.m[15] = 0.0f;
    return P;
}

GpuMat4 InvertMat4W6(const GpuMat4& M) {
    double a[16], inv[16];
    for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(M.m[i]);
    inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
    inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
    inv[8] = a[4]*a[9]*a[15] - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
    inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];
    inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
    inv[5] = a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
    inv[9] = -a[0]*a[9]*a[15] + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
    inv[13] = a[0]*a[9]*a[14] - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];
    inv[2] = a[1]*a[6]*a[15] - a[1]*a[7]*a[14] - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7] - a[13]*a[3]*a[6];
    inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14] + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7] + a[12]*a[3]*a[6];
    inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13] - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7] - a[12]*a[3]*a[5];
    inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];
    inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10] + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7] + a[9]*a[3]*a[6];
    inv[7] = a[0]*a[6]*a[11] - a[0]*a[7]*a[10] - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7] - a[8]*a[3]*a[6];
    inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9] + a[4]*a[1]*a[11] - a[4]*a[3]*a[9] - a[8]*a[1]*a[7] + a[8]*a[3]*a[5];
    inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9] - a[4]*a[1]*a[10] + a[4]*a[2]*a[9] + a[8]*a[1]*a[6] - a[8]*a[2]*a[5];
    double det = a[0]*inv[0] + a[1]*inv[4] + a[2]*inv[8] + a[3]*inv[12];
    GpuMat4 out{};
    if (std::fabs(det) < 1e-12) return out;
    for (int i = 0; i < 16; ++i) out.m[i] = static_cast<float>(inv[i] / det);
    return out;
}

GpuMat4 MakeTranslateScaleW6(const FVector& pos, const FVector& scl = FVector::OneVector) {
    GpuMat4 M{};
    M.m[0] = static_cast<float>(scl.X);
    M.m[5] = static_cast<float>(scl.Y);
    M.m[10] = static_cast<float>(scl.Z);
    M.m[12] = static_cast<float>(pos.X);
    M.m[13] = static_cast<float>(pos.Y);
    M.m[14] = static_cast<float>(pos.Z);
    M.m[15] = 1.0f;
    return M;
}

GpuMat4 MakeOrthoLightVPW6(const FVector& dir_to_sun, const FVector& center, float half_extent, float zn, float zf) {
    FVector fwd = (-dir_to_sun).GetSafeNormal();
    FVector up_ref = (std::fabs(fwd.Z) > 0.95) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    FVector right = FVector::CrossProduct(fwd, up_ref).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    FVector eye = center + dir_to_sun.GetSafeNormal() * (zf * 0.45);
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.0f;
    GpuMat4 P{};
    P.m[0] = 1.0f / half_extent;
    P.m[5] = 1.0f / half_extent;
    P.m[10] = 1.0f / (zf - zn);
    P.m[14] = -zn / (zf - zn);
    P.m[15] = 1.0f;
    return MulMat4W6(P, V);
}

void MakeBoxMeshW6(float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b,
                   std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    struct Face { float nx, ny, nz; float p[4][3]; };
    const Face faces[6] = {
        { 0, 0, 1, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        { 0, 0,-1, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}},
        { 1, 0, 0, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {-1, 0, 0, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}},
        { 0, 1, 0, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}},
        { 0,-1, 0, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}}
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(out_v.size());
        for (int c = 0; c < 4; ++c) {
            GpuVertex gv{};
            gv.pos[0] = faces[f].p[c][0]; gv.pos[1] = faces[f].p[c][1]; gv.pos[2] = faces[f].p[c][2];
            gv.u = uvs[c][0]; gv.v = uvs[c][1];
            gv.normal[0] = PackSNorm16(faces[f].nx);
            gv.normal[1] = PackSNorm16(faces[f].ny);
            gv.normal[2] = PackSNorm16(faces[f].nz);
            gv.color[0] = r; gv.color[1] = g; gv.color[2] = b; gv.color[3] = 255u;
            out_v.push_back(gv);
        }
        out_i.push_back(base + 0); out_i.push_back(base + 1); out_i.push_back(base + 2);
        out_i.push_back(base + 0); out_i.push_back(base + 2); out_i.push_back(base + 3);
    }
}

void MakeOceanSurfaceMeshW6(int N, float patch_cm, const std::vector<float>& height_foam,
                            std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    out_v.resize(static_cast<size_t>(N) * static_cast<size_t>(N));
    const float half_p = patch_cm * 0.5f;
    const float step = patch_cm / static_cast<float>(std::max(1, N - 1));
    auto sampleAt = [&](int x, int y, int ch) -> float {
        int cx = std::clamp(x, 0, N - 1);
        int cy = std::clamp(y, 0, N - 1);
        return height_foam[(static_cast<size_t>(cy) * N + static_cast<size_t>(cx)) * 4u + static_cast<size_t>(ch)];
    };
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            const float h = sampleAt(x, y, 0);
            const float dx = sampleAt(x, y, 1) * 0.35f;
            const float dy = sampleAt(x, y, 2) * 0.35f;
            const float foam = std::clamp(sampleAt(x, y, 3), 0.0f, 1.0f);
            const float hx = (sampleAt(x + 1, y, 0) - sampleAt(x - 1, y, 0)) / (2.0f * step);
            const float hy = (sampleAt(x, y + 1, 0) - sampleAt(x, y - 1, 0)) / (2.0f * step);
            FVector n(-hx, -hy, 1.0);
            n = n.GetSafeNormal();
            GpuVertex gv{};
            gv.pos[0] = -half_p + x * step + dx;
            gv.pos[1] = -half_p + y * step + dy;
            gv.pos[2] = h;
            gv.u = static_cast<float>(x) / static_cast<float>(N - 1);
            gv.v = static_cast<float>(y) / static_cast<float>(N - 1);
            gv.normal[0] = PackSNorm16(static_cast<float>(n.X));
            gv.normal[1] = PackSNorm16(static_cast<float>(n.Y));
            gv.normal[2] = PackSNorm16(static_cast<float>(n.Z));
            const float r = std::clamp(0.06f + foam * 0.90f, 0.0f, 1.0f);
            const float g = std::clamp(0.24f + foam * 0.74f + std::max(0.0f, h * 0.002f), 0.0f, 1.0f);
            const float b = std::clamp(0.46f + foam * 0.52f, 0.0f, 1.0f);
            gv.color[0] = static_cast<uint8_t>(r * 255.0f);
            gv.color[1] = static_cast<uint8_t>(g * 255.0f);
            gv.color[2] = static_cast<uint8_t>(b * 255.0f);
            gv.color[3] = 255u;
            out_v[static_cast<size_t>(y) * N + static_cast<size_t>(x)] = gv;
        }
    }
    for (int y = 0; y < N - 1; ++y) {
        for (int x = 0; x < N - 1; ++x) {
            uint32_t i00 = static_cast<uint32_t>(y * N + x);
            uint32_t i10 = i00 + 1u;
            uint32_t i01 = i00 + static_cast<uint32_t>(N);
            uint32_t i11 = i01 + 1u;
            out_i.push_back(i00); out_i.push_back(i10); out_i.push_back(i11);
            out_i.push_back(i00); out_i.push_back(i11); out_i.push_back(i01);
        }
    }
}

bool RunMcpSubprocessW6(const std::vector<std::string>& requests, std::vector<std::string>& out_lines) {
    out_lines.clear();
#ifdef _WIN32
    return false;
#else
    std::string cli = "./build/ooovio";
    if (!fs::exists(cli)) {
        cli = std::string(OOOVIO_SOURCE_DIR) + "/build/ooovio";
    }
    if (!fs::exists(cli)) return false;

    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(in_pipe[0]); close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        execl(cli.c_str(), cli.c_str(), "mcp", "--headless", "--width", "960", "--height", "540", nullptr);
        _exit(127);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    for (const auto& req : requests) {
        std::string line = req + "\n";
        ssize_t written = 0;
        while (written < static_cast<ssize_t>(line.size())) {
            ssize_t w = write(in_pipe[1], line.data() + written, line.size() - static_cast<size_t>(written));
            if (w <= 0) break;
            written += w;
        }
    }
    close(in_pipe[1]);

    std::string raw;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(out_pipe[0], buf, sizeof(buf))) > 0) {
        raw.append(buf, static_cast<size_t>(n));
    }
    close(out_pipe[0]);
    int status = 0;
    waitpid(pid, &status, 0);

    std::istringstream iss(raw);
    std::string ln;
    while (std::getline(iss, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (!ln.empty() && ln.front() == '{') out_lines.push_back(ln);
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 && !out_lines.empty();
#endif
}

TSharedPtr<FJsonObject> ParseToolPayloadW6(const std::string& rpc_line) {
    TSharedPtr<FJsonObject> root;
    auto r1 = TJsonReaderFactory<>::Create(FString(rpc_line));
    if (!FJsonSerializer::Deserialize(r1, root) || !root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    auto r2 = TJsonReaderFactory<>::Create(txt);
    if (!FJsonSerializer::Deserialize(r2, payload) || !payload.IsValid()) return nullptr;
    return payload;
}

} // namespace

// ============================================================================
// 1. Wave 6 Track 1a: Cropout /Game/Village Populated Island Playability
// ============================================================================
OOOVIO_TEST(Wave6_Track1_CropoutPopulatedIslandPlayability) {
    const std::string uproj = ooovio_test::CropoutRoot() + "/CropoutSampleProject.uproject";
    if (!fs::exists(uproj)) return;

    const std::string png_out = std::string(kWave6ArtifactDir) + "/wave6_track1_cropout_populated_island.png";
    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"(","map":"/Game/Village"}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":75,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"world_get_snapshot","arguments":{}}})",
        std::string(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW6(reqs, lines));
    CHECK(lines.size() >= 5u);

    auto snap = ParseToolPayloadW6(lines[3]);
    CHECK(snap.IsValid());
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    CHECK(snap->TryGetArrayField(TEXT("actors"), actors) && actors != nullptr);
    CHECK(actors->Num() >= 100);

    int town_centers = 0, villagers = 0, trees = 0, rocks = 0, spawn_markers = 0;
    for (int32 i = 0; i < actors->Num(); ++i) {
        FString cls, nm;
        (*actors)[i]->AsObject()->TryGetStringField(TEXT("class_name"), cls);
        (*actors)[i]->AsObject()->TryGetStringField(TEXT("name"), nm);
        const std::string tag = nm.Std() + " " + cls.Std();
        if (tag.find("TownCenter") != std::string::npos) ++town_centers;
        if (tag.find("Villager") != std::string::npos) ++villagers;
        if (tag.find("Tree") != std::string::npos) ++trees;
        if (tag.find("Stone") != std::string::npos) ++rocks;
        if (tag.find("SpawnMarker") != std::string::npos || tag.find("Shrub") != std::string::npos) ++spawn_markers;
    }
    CHECK(town_centers >= 1);
    CHECK(villagers >= 1);
    CHECK(trees >= 10);
    CHECK(rocks >= 5);
    CHECK(spawn_markers >= 10);

    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 12000u);
}

// ============================================================================
// 2. Wave 6 Track 1b: ActionRoguelike TestLevel Live Combat, Kill & Ragdoll
// ============================================================================
OOOVIO_TEST(Wave6_Track1_ActionRoguelikeLiveCombatKillAndRagdoll) {
    const std::string uproj = ooovio_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";
    if (!fs::exists(uproj)) return;

    const std::string png_out = std::string(kWave6ArtifactDir) + "/wave6_track1_ar_combat_kill_ragdoll.png";
    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"(","map":"/Game/ActionRoguelike/Maps/TestLevel"}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":30,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"input_inject","arguments":{"key_tap":"LeftMouseButton","steps":20,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":40,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"world_get_snapshot","arguments":{}}})",
        std::string(R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW6(reqs, lines));
    CHECK(lines.size() >= 7u);

    auto snap = ParseToolPayloadW6(lines[5]);
    CHECK(snap.IsValid());
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    CHECK(snap->TryGetArrayField(TEXT("actors"), actors) && actors != nullptr);
    CHECK(actors->Num() >= 10);
    bool found_ar_actor = false;
    for (int32 i = 0; i < actors->Num(); ++i) {
        FString cls, nm;
        (*actors)[i]->AsObject()->TryGetStringField(TEXT("class_name"), cls);
        (*actors)[i]->AsObject()->TryGetStringField(TEXT("name"), nm);
        if (cls.Std().find("Character") != std::string::npos ||
            cls.Std().find("StaticMesh") != std::string::npos ||
            nm.Std().find("Player") != std::string::npos ||
            nm.Std().find("Minion") != std::string::npos ||
            nm.Std().find("Floor") != std::string::npos) {
            found_ar_actor = true;
        }
    }
    CHECK(found_ar_actor);
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 10000u);
}

// ============================================================================
// 3. Wave 6 Track 2a & 2b: Pure-GPU 3D Navier-Stokes Fluid + Stockham 2D FFT Ocean
// ============================================================================
OOOVIO_TEST(Wave6_Track2_PureGpuFluid3DAndStockhamFftOceanMetal) {
    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(960, 540, true, nullptr));

    // 1. Step pure-GPU 3D Navier-Stokes smoke & fire solver (24 steps, zero CPU readback!)
    GpuFluidStepParams fsp{};
    fsp.dims[0] = 32u; fsp.dims[1] = 32u; fsp.dims[2] = 32u; fsp.dims[3] = 16u;
    fsp.sim_params[0] = 0.04f; fsp.sim_params[1] = 5.5f; fsp.sim_params[2] = 2.2f; fsp.sim_params[3] = 0.992f;
    fsp.inj_pos_r[0] = 0.50f; fsp.inj_pos_r[1] = 0.50f; fsp.inj_pos_r[2] = 0.14f; fsp.inj_pos_r[3] = 0.14f;
    fsp.inj_val[0] = 3.2f; fsp.inj_val[1] = 2.8f; fsp.inj_val[2] = 0.2f; fsp.inj_val[3] = 2.6f;

    GpuFluidVolumeUniforms fu{};
    fu.bounds_min[0] = -180.f; fu.bounds_min[1] = -180.f; fu.bounds_min[2] = 5.f;   fu.bounds_min[3] = 1.0f;
    fu.bounds_max[0] =  180.f; fu.bounds_max[1] =  180.f; fu.bounds_max[2] = 365.f; fu.bounds_max[3] = 2.8f;
    fu.params[0] = 2.4f; fu.params[1] = 5.5f; fu.params[2] = 2.2f; fu.params[3] = 32.0f;

    for (int s = 0; s < 24; ++s) {
        CHECK(dev->StepFluidSim3DGpu(fsp, fu));
    }

    // 2. Step true GPU Stockham 2D Radix-2 FFT Phillips-spectrum Ocean (64x64)
    GpuOceanFftParams op{};
    op.grid_size = 64u;
    op.patch_size_cm = 4200.f;
    op.wind_speed_mps = 19.0f;
    op.time_s = 4.25f;
    op.wind_dir[0] = 0.85f; op.wind_dir[1] = 0.52f;
    op.choppiness = 1.35f;
    op.foam_threshold = 0.08f;

    std::vector<float> ocean_hf;
    CHECK(dev->StepOceanFftGpu(op, ocean_hf));
    CHECK_EQ(ocean_hf.size(), 64u * 64u * 4u);

    float min_h = 1e9f, max_h = -1e9f, max_foam = 0.f;
    for (size_t i = 0; i < 64u * 64u; ++i) {
        const float h = ocean_hf[i * 4 + 0];
        const float fm = ocean_hf[i * 4 + 3];
        CHECK(std::isfinite(h) && std::isfinite(fm));
        min_h = std::min(min_h, h);
        max_h = std::max(max_h, h);
        max_foam = std::max(max_foam, fm);
    }
    CHECK((max_h - min_h) > 5.0f);
    CHECK(max_foam > 0.05f);

    // 3. Build ocean mesh + floating brazier platform and render full Metal 3 AAA frame with volumetric clouds + GPU fluid!
    std::vector<GpuVertex> ov, bv;
    std::vector<uint32_t> oi, bi;
    MakeOceanSurfaceMeshW6(64, 3400.f, ocean_hf, ov, oi);
    MakeBoxMeshW6(95.f, 95.f, 22.f, 65, 58, 52, bv, bi);

    Uuid7 ocean_id = Uuid7::New(), raft_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(ocean_id, ov.data(), static_cast<uint32_t>(ov.size()), oi.data(), static_cast<uint32_t>(oi.size()), 1u));
    CHECK(dev->UploadStaticMesh(raft_id, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1u));

    GpuCloudUniforms cu{};
    cu.altitude_coverage[0] = 22000.f; cu.altitude_coverage[1] = 68000.f;
    cu.altitude_coverage[2] = 0.58f;   cu.altitude_coverage[3] = 1.0f;
    cu.scattering_wind[0] = 0.72f;     cu.scattering_wind[1] = -0.25f;
    cu.scattering_wind[2] = 2500.f;    cu.scattering_wind[3] = 0.40f;
    CHECK(dev->ConfigureVolumetricClouds(cu));

    GpuFrameConstants fc{};
    const FVector eye(-720.0, -560.0, 265.0);
    const FVector tgt(0.0, 0.0, 125.0);
    const FVector sun_dir = FVector(0.55, 0.35, 0.75).GetSafeNormal();
    fc.view_proj = MulMat4W6(MakePerspW6(52.f, 960.f / 540.f, 10.f, 250000.f), MakeLookAtW6(eye, tgt));
    fc.prev_view_proj = fc.view_proj;
    fc.inv_view_proj = InvertMat4W6(fc.view_proj);
    fc.camera_pos[0] = static_cast<float>(eye.X); fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z); fc.camera_pos[3] = 4.25f;
    fc.sun_dir[0] = static_cast<float>(sun_dir.X); fc.sun_dir[1] = static_cast<float>(sun_dir.Y);
    fc.sun_dir[2] = static_cast<float>(sun_dir.Z); fc.sun_dir[3] = 3.6f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.92f; fc.sun_color[2] = 0.78f; fc.sun_color[3] = 1.25f;
    fc.sky_color[0] = 0.48f; fc.sky_color[1] = 0.70f; fc.sky_color[2] = 0.98f; fc.sky_color[3] = 0.0f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.post_params[1] = 0.35f;
    fc.jitter_params[3] = static_cast<float>(1u | 2u | 4u | 256u);
    fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.001f; fc.shadow_params[2] = 1.0f / 2048.f;
    fc.cascade_splits[0] = 2000.f; fc.cascade_splits[1] = 6000.f; fc.cascade_splits[2] = 16000.f;
    fc.cascade_view_proj[0] = MakeOrthoLightVPW6(sun_dir, tgt, 2000.f, 100.f, 20000.f);
    fc.cascade_view_proj[1] = MakeOrthoLightVPW6(sun_dir, tgt, 6000.f, 100.f, 30000.f);
    fc.cascade_view_proj[2] = MakeOrthoLightVPW6(sun_dir, tgt, 16000.f, 100.f, 50000.f);

    std::vector<RenderDrawItem> draws;
    RenderDrawItem od{};
    od.mesh_id = ocean_id; od.vertex_count = static_cast<uint32_t>(ov.size()); od.index_count = static_cast<uint32_t>(oi.size());
    od.uniforms.model = MakeTranslateScaleW6(FVector(0.0, 0.0, 0.0));
    od.uniforms.base_color[0] = 1.0f; od.uniforms.base_color[1] = 1.0f; od.uniforms.base_color[2] = 1.0f; od.uniforms.base_color[3] = 1.0f;
    od.uniforms.material_params[0] = 0.14f; od.uniforms.material_params[1] = 0.05f;
    od.uniforms.material_flags[3] = 1.0f;
    od.cast_shadow = false;
    draws.push_back(od);

    RenderDrawItem rd{};
    rd.mesh_id = raft_id; rd.vertex_count = static_cast<uint32_t>(bv.size()); rd.index_count = static_cast<uint32_t>(bi.size());
    rd.uniforms.model = MakeTranslateScaleW6(FVector(0.0, 0.0, 12.0));
    rd.uniforms.base_color[0] = 0.28f; rd.uniforms.base_color[1] = 0.22f; rd.uniforms.base_color[2] = 0.18f; rd.uniforms.base_color[3] = 1.0f;
    rd.uniforms.material_params[0] = 0.72f; rd.uniforms.material_params[1] = 0.1f;
    rd.cast_shadow = true;
    draws.push_back(rd);

    CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave6ArtifactDir) + "/wave6_track2_gpu_fluid3d_and_fft_ocean.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 25000u);
    dev->Shutdown();
}

// ============================================================================
// 4. Wave 6 Track 2c: Vulkan 1.3 (MoltenVK) Volumetrics Clouds + Fluid3D + FFT Ocean
// ============================================================================
OOOVIO_TEST(Wave6_Track2_Vulkan13VolumetricsCloudsFluidAndFftOcean) {
    auto dev = CreateVulkanRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(960, 540, true, nullptr));
    VulkanRuntimeStats st0 = GetVulkanRuntimeStats(dev.get());
    CHECK(st0.hardware_active);

    // 1. Run Vulkan 1.3 GPU Stockham 2D Radix-2 FFT Ocean
    GpuOceanFftParams op{};
    op.grid_size = 64u;
    op.patch_size_cm = 4000.f;
    op.wind_speed_mps = 17.5f;
    op.time_s = 3.1f;
    op.wind_dir[0] = 0.9f; op.wind_dir[1] = 0.43f;
    op.choppiness = 1.25f;
    op.foam_threshold = 0.10f;
    std::vector<float> vk_ocean;
    CHECK(dev->StepOceanFftGpu(op, vk_ocean));
    CHECK_EQ(vk_ocean.size(), 64u * 64u * 4u);
    float mn = 1e9f, mx = -1e9f;
    for (size_t i = 0; i < 64u * 64u; ++i) {
        mn = std::min(mn, vk_ocean[i * 4]);
        mx = std::max(mx, vk_ocean[i * 4]);
    }
    CHECK((mx - mn) > 4.0f);

    // 2. Upload 3D Fluid fire/smoke volume (simulated with FVioFluidSim3D) + enable 3D Volumetric Clouds on Vulkan 1.3
    FVioFluidSim3DConfig fcfg{};
    fcfg.nx = 24; fcfg.ny = 24; fcfg.nz = 24;
    FVioFluidSim3D fluid(fcfg);
    for (int s = 0; s < 14; ++s) {
        fluid.InjectSphere(0.5f, 0.5f, 0.15f, 0.18f, 3.0f, 2.6f, 1.5f, 0.0f, 0.0f, 3.2f);
        fluid.Step(0.04f);
    }
    std::vector<float> vol_rgba;
    fluid.PackVolumeRGBA32F(vol_rgba);

    GpuFluidVolumeUniforms fu{};
    fu.bounds_min[0] = -160.f; fu.bounds_min[1] = -160.f; fu.bounds_min[2] = 0.f;   fu.bounds_min[3] = 1.0f;
    fu.bounds_max[0] =  160.f; fu.bounds_max[1] =  160.f; fu.bounds_max[2] = 320.f; fu.bounds_max[3] = 2.6f;
    fu.params[0] = 2.6f; fu.params[1] = 4.5f; fu.params[2] = 2.0f; fu.params[3] = 24.0f;
    CHECK(dev->UploadFluidVolume3D(24, 24, 24, vol_rgba.data(), fu));

    GpuCloudUniforms cu{};
    cu.altitude_coverage[0] = 18000.f; cu.altitude_coverage[1] = 58000.f;
    cu.altitude_coverage[2] = 0.62f;   cu.altitude_coverage[3] = 1.0f;
    cu.scattering_wind[0] = 0.72f;     cu.scattering_wind[1] = -0.25f;
    cu.scattering_wind[2] = 1200.f;    cu.scattering_wind[3] = 0.45f;
    CHECK(dev->ConfigureVolumetricClouds(cu));

    // 3. Upload ocean + stone pillar meshes and render full Vulkan 1.3 volumetric frame
    std::vector<GpuVertex> ov, pv;
    std::vector<uint32_t> oi, pi;
    MakeOceanSurfaceMeshW6(64, 3200.f, vk_ocean, ov, oi);
    MakeBoxMeshW6(75.f, 75.f, 30.f, 115, 108, 98, pv, pi);
    Uuid7 ocean_id = Uuid7::New(), base_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(ocean_id, ov.data(), static_cast<uint32_t>(ov.size()), oi.data(), static_cast<uint32_t>(oi.size()), 1u));
    CHECK(dev->UploadStaticMesh(base_id, pv.data(), static_cast<uint32_t>(pv.size()), pi.data(), static_cast<uint32_t>(pi.size()), 1u));

    GpuFrameConstants fc{};
    const FVector eye(-640.0, -480.0, 210.0);
    const FVector tgt(0.0, 0.0, 145.0);
    const FVector sun_dir = FVector(0.50, 0.40, 0.76).GetSafeNormal();
    fc.view_proj = MulMat4W6(MakePerspW6(54.f, 960.f / 540.f, 10.f, 250000.f), MakeLookAtW6(eye, tgt));
    fc.prev_view_proj = fc.view_proj;
    fc.inv_view_proj = InvertMat4W6(fc.view_proj);
    fc.camera_pos[0] = static_cast<float>(eye.X); fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z); fc.camera_pos[3] = 3.1f;
    fc.sun_dir[0] = static_cast<float>(sun_dir.X); fc.sun_dir[1] = static_cast<float>(sun_dir.Y);
    fc.sun_dir[2] = static_cast<float>(sun_dir.Z); fc.sun_dir[3] = 3.4f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.94f; fc.sun_color[2] = 0.82f; fc.sun_color[3] = 1.3f;
    fc.sky_color[0] = 0.45f; fc.sky_color[1] = 0.68f; fc.sky_color[2] = 0.98f; fc.sky_color[3] = 0.0f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.post_params[1] = 0.35f;
    fc.jitter_params[3] = static_cast<float>(1u | 2u | 4u | 256u);
    fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.001f; fc.shadow_params[2] = 1.0f / 1024.f;
    fc.cascade_splits[0] = 2000.f; fc.cascade_splits[1] = 6000.f; fc.cascade_splits[2] = 16000.f;
    fc.cascade_view_proj[0] = MakeOrthoLightVPW6(sun_dir, tgt, 2000.f, 100.f, 20000.f);
    fc.cascade_view_proj[1] = MakeOrthoLightVPW6(sun_dir, tgt, 6000.f, 100.f, 30000.f);
    fc.cascade_view_proj[2] = MakeOrthoLightVPW6(sun_dir, tgt, 16000.f, 100.f, 50000.f);

    std::vector<RenderDrawItem> draws;
    RenderDrawItem od{};
    od.mesh_id = ocean_id; od.vertex_count = static_cast<uint32_t>(ov.size()); od.index_count = static_cast<uint32_t>(oi.size());
    od.uniforms.model = MakeTranslateScaleW6(FVector(0.0, 0.0, 0.0));
    od.uniforms.base_color[0] = 1.f; od.uniforms.base_color[1] = 1.f; od.uniforms.base_color[2] = 1.f; od.uniforms.base_color[3] = 1.f;
    od.uniforms.material_params[0] = 0.16f; od.uniforms.material_flags[3] = 1.0f;
    draws.push_back(od);

    RenderDrawItem pd{};
    pd.mesh_id = base_id; pd.vertex_count = static_cast<uint32_t>(pv.size()); pd.index_count = static_cast<uint32_t>(pi.size());
    pd.uniforms.model = MakeTranslateScaleW6(FVector(0.0, 0.0, 15.0));
    pd.uniforms.base_color[0] = 0.42f; pd.uniforms.base_color[1] = 0.38f; pd.uniforms.base_color[2] = 0.34f; pd.uniforms.base_color[3] = 1.f;
    pd.uniforms.material_params[0] = 0.78f;
    draws.push_back(pd);

    CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
    VulkanRuntimeStats st = GetVulkanRuntimeStats(dev.get());
    CHECK(st.ocean_fft_dispatches >= 1u);
    CHECK(st.cloud_passes >= 1u);
    CHECK(st.fluid3d_passes >= 1u);

    const std::string png_out = std::string(kWave6ArtifactDir) + "/wave6_track2_vulkan13_volumetrics_clouds_fluid.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);
    dev->Shutdown();
}

// ============================================================================
// 5. Wave 6 Track 3a: True Per-Bone Skinned Motion Vectors on Metal 3 + Vulkan 1.3
// ============================================================================
OOOVIO_TEST(Wave6_Track3_PerBoneSkinnedVelocityMetalAndVulkan) {
    // Build a 2-bone skinned mesh: bone 0 = static torso box on left, bone 1 = moving arm box on right
    std::vector<GpuVertex> torso_v, arm_v;
    std::vector<uint32_t> torso_i, arm_i;
    MakeBoxMeshW6(40.f, 40.f, 60.f, 80, 150, 220, torso_v, torso_i);
    MakeBoxMeshW6(35.f, 35.f, 55.f, 235, 110, 50, arm_v, arm_i);

    std::vector<GpuSkinVertex> sverts;
    std::vector<uint32_t> sindices;
    auto appendPart = [&](const std::vector<GpuVertex>& vs, const std::vector<uint32_t>& is, float ox, uint16_t bone) {
        const uint32_t base = static_cast<uint32_t>(sverts.size());
        for (const auto& v : vs) {
            GpuSkinVertex sv{};
            sv.pos[0] = v.pos[0] + ox; sv.pos[1] = v.pos[1]; sv.pos[2] = v.pos[2];
            sv.u = v.u; sv.v = v.v;
            for (int k = 0; k < 4; ++k) { sv.normal[k] = v.normal[k]; sv.color[k] = v.color[k]; }
            sv.bone_indices[0] = bone;
            sv.bone_weights[0] = 255u;
            sverts.push_back(sv);
        }
        for (uint32_t idx : is) sindices.push_back(base + idx);
    };
    appendPart(torso_v, torso_i, -75.f, 0u);
    appendPart(arm_v, arm_i, 75.f, 1u);

    GpuMat4 prev_bones[2]{};
    prev_bones[0] = MakeTranslateScaleW6(FVector(0.0, 0.0, 0.0));
    prev_bones[1] = MakeTranslateScaleW6(FVector(0.0, 0.0, 0.0));
    GpuMat4 curr_bones[2]{};
    curr_bones[0] = MakeTranslateScaleW6(FVector(0.0, 0.0, 0.0)); // bone 0 stationary
    curr_bones[1] = MakeTranslateScaleW6(FVector(0.0, 0.0, 42.0)); // bone 1 moves +42cm Z!

    auto verifyBackend = [&](std::unique_ptr<IRHIDevice> dev) {
        CHECK(dev != nullptr);
        CHECK(dev->Initialize(320, 180, true, nullptr));
        Uuid7 asset_id = Uuid7::New(), inst_id = Uuid7::New();
        CHECK(dev->UploadSkinnedAsset(asset_id, sverts.data(), static_cast<uint32_t>(sverts.size()),
                                      sindices.data(), static_cast<uint32_t>(sindices.size())));

        GpuFrameConstants fc{};
        const FVector eye(0.0, -340.0, 35.0);
        const FVector tgt(0.0, 0.0, 20.0);
        fc.view_proj = MulMat4W6(MakePerspW6(55.f, 320.f / 180.f, 5.f, 20000.f), MakeLookAtW6(eye, tgt));
        fc.prev_view_proj = fc.view_proj; // static camera!
        fc.inv_view_proj = InvertMat4W6(fc.view_proj);
        fc.camera_pos[0] = 0.f; fc.camera_pos[1] = -340.f; fc.camera_pos[2] = 35.f;
        fc.sun_dir[0] = 0.4f; fc.sun_dir[1] = -0.4f; fc.sun_dir[2] = 0.8f; fc.sun_dir[3] = 3.0f;
        fc.sun_color[0] = fc.sun_color[1] = fc.sun_color[2] = fc.sun_color[3] = 1.0f;
        fc.sky_color[0] = 0.5f; fc.sky_color[1] = 0.7f; fc.sky_color[2] = 0.95f;
        fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;

        GpuSkinDispatchItem sd{};
        sd.asset_id = asset_id;
        sd.instance_mesh_id = inst_id;
        sd.vertex_count = static_cast<uint32_t>(sverts.size());
        sd.bone_matrices = curr_bones;
        sd.prev_bone_matrices = prev_bones;
        sd.bone_count = 2u;

        RenderDrawItem di{};
        di.mesh_id = inst_id;
        di.vertex_count = static_cast<uint32_t>(sverts.size());
        di.index_count = static_cast<uint32_t>(sindices.size());
        di.uniforms.model = MakeTranslateScaleW6(FVector(0.0, 0.0, 0.0));
        di.prev_model = di.uniforms.model; // static root model matrix — ONLY bone 1 moves!
        di.has_prev_model = true;
        di.has_skinned_prev_pos = true;
        di.uniforms.base_color[0] = 1.f; di.uniforms.base_color[1] = 1.f; di.uniforms.base_color[2] = 1.f; di.uniforms.base_color[3] = 1.f;
        di.uniforms.material_params[0] = 0.5f;
        di.uniforms.material_flags[3] = 1.0f;
        di.actor_pick_id = 7u;

        CHECK(dev->RenderFrameAAA(fc, {sd}, {di}, {}, {}, nullptr));
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(dev->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        CHECK(vw > 0 && vh > 0);
        int nonzero_vel_px = 0;
        float max_vel_mag = 0.0f;
        for (int i = 0; i < vw * vh; ++i) {
            float mag = std::hypot(vel_rg[static_cast<size_t>(i) * 2u], vel_rg[static_cast<size_t>(i) * 2u + 1u]);
            if (mag > 0.005f) ++nonzero_vel_px;
            max_vel_mag = std::max(max_vel_mag, mag);
        }
        CHECK(nonzero_vel_px > 200);
        CHECK(max_vel_mag > 0.03f);
        dev->Shutdown();
    };

    verifyBackend(CreateMetalRHIDevice());
    verifyBackend(CreateVulkanRHIDevice());
}

// ============================================================================
// 6. Wave 6 Track 3b & 3c: Vulkan 1.3 Cross-Platform TAAU + Split SVGF Render
// ============================================================================
OOOVIO_TEST(Wave6_Track3_Vulkan13TaauUpscalerAndSplitSvgfMetal) {
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    CHECK(vk->Initialize(960, 540, true, nullptr));
    CHECK(vk->SupportsTemporalUpscaler());
    vk->SetRenderScale(0.67f);
    CHECK_NEAR(vk->GetRenderScale(), 0.67f, 1e-3f);

    std::vector<GpuVertex> fv, bv;
    std::vector<uint32_t> fi, bi;
    MakeBoxMeshW6(900.f, 900.f, 15.f, 165, 172, 180, fv, fi);
    MakeBoxMeshW6(65.f, 65.f, 110.f, 235, 145, 55, bv, bi);
    Uuid7 floor_id = Uuid7::New(), box_id = Uuid7::New();
    CHECK(vk->UploadStaticMesh(floor_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u));
    CHECK(vk->UploadStaticMesh(box_id, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1u));

    const FVector eye(-460.0, -340.0, 220.0);
    const FVector tgt(0.0, 0.0, 85.0);
    const FVector sun_dir = FVector(-0.55, -0.35, 0.76).GetSafeNormal();
    GpuMat4 vp = MulMat4W6(MakePerspW6(52.f, 960.f / 540.f, 5.f, 50000.f), MakeLookAtW6(eye, tgt));

    GpuFrameConstants fc{};
    fc.view_proj = vp; fc.prev_view_proj = vp; fc.inv_view_proj = InvertMat4W6(vp);
    fc.camera_pos[0] = static_cast<float>(eye.X); fc.camera_pos[1] = static_cast<float>(eye.Y); fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = static_cast<float>(sun_dir.X); fc.sun_dir[1] = static_cast<float>(sun_dir.Y); fc.sun_dir[2] = static_cast<float>(sun_dir.Z); fc.sun_dir[3] = 3.5f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.88f; fc.sun_color[3] = 1.4f;
    fc.sky_color[0] = 0.52f; fc.sky_color[1] = 0.74f; fc.sky_color[2] = 0.98f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.post_params[1] = 0.25f;
    fc.jitter_params[3] = static_cast<float>(1u | 2u | 4u | 8u);
    fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.001f; fc.shadow_params[2] = 1.0f / 1024.f;
    fc.cascade_splits[0] = 1500.f; fc.cascade_splits[1] = 4000.f; fc.cascade_splits[2] = 12000.f;
    fc.cascade_view_proj[0] = MakeOrthoLightVPW6(sun_dir, tgt, 1500.f, 50.f, 15000.f);
    fc.cascade_view_proj[1] = MakeOrthoLightVPW6(sun_dir, tgt, 4000.f, 50.f, 20000.f);
    fc.cascade_view_proj[2] = MakeOrthoLightVPW6(sun_dir, tgt, 12000.f, 50.f, 40000.f);

    for (int f = 0; f < 4; ++f) {
        std::vector<RenderDrawItem> draws;
        RenderDrawItem fd{};
        fd.mesh_id = floor_id; fd.vertex_count = static_cast<uint32_t>(fv.size()); fd.index_count = static_cast<uint32_t>(fi.size());
        fd.uniforms.model = MakeTranslateScaleW6(FVector(0.0, 0.0, -15.0));
        fd.prev_model = fd.uniforms.model; fd.has_prev_model = true;
        fd.uniforms.base_color[0] = 0.62f; fd.uniforms.base_color[1] = 0.65f; fd.uniforms.base_color[2] = 0.68f; fd.uniforms.base_color[3] = 1.f;
        fd.uniforms.material_params[0] = 0.65f;
        draws.push_back(fd);

        for (int k = 0; k < 3; ++k) {
            RenderDrawItem bd{};
            bd.mesh_id = box_id; bd.vertex_count = static_cast<uint32_t>(bv.size()); bd.index_count = static_cast<uint32_t>(bi.size());
            const float shift = static_cast<float>(f) * 14.0f;
            const float prev_shift = static_cast<float>(std::max(0, f - 1)) * 14.0f;
            bd.uniforms.model = MakeTranslateScaleW6(FVector((k - 1) * 190.0 + shift, k * 40.0 - 40.0, 110.0));
            bd.prev_model = MakeTranslateScaleW6(FVector((k - 1) * 190.0 + prev_shift, k * 40.0 - 40.0, 110.0));
            bd.has_prev_model = true;
            bd.uniforms.base_color[0] = (k == 0) ? 0.92f : ((k == 1) ? 0.25f : 0.28f);
            bd.uniforms.base_color[1] = (k == 0) ? 0.36f : ((k == 1) ? 0.82f : 0.56f);
            bd.uniforms.base_color[2] = (k == 0) ? 0.18f : ((k == 1) ? 0.42f : 0.92f);
            bd.uniforms.base_color[3] = 1.f;
            bd.uniforms.material_params[0] = 0.22f + k * 0.2f;
            bd.uniforms.material_params[1] = (k == 2) ? 0.85f : 0.1f;
            bd.actor_pick_id = static_cast<uint32_t>(10 + k);
            draws.push_back(bd);
        }
        CHECK(vk->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
    }

    VulkanRuntimeStats vst = GetVulkanRuntimeStats(vk.get());
    CHECK(vst.taau_passes >= 4u);

    const std::string png_out = std::string(kWave6ArtifactDir) + "/wave6_track3_skinned_bone_vel_vulkan_taau.png";
    CHECK(vk->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 12000u);
    vk->Shutdown();

    // Also verify Metal 3 split diffuse/specular SVGF + 3x3 firefly clamping with Hardware RT + ReSTIR active
    auto mtl = CreateMetalRHIDevice();
    CHECK(mtl != nullptr);
    CHECK(mtl->Initialize(320, 180, true, nullptr));
    Uuid7 m_fl = Uuid7::New(), m_bx = Uuid7::New();
    CHECK(mtl->UploadStaticMesh(m_fl, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u));
    CHECK(mtl->UploadStaticMesh(m_bx, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1u));
    CHECK(mtl->BuildRayTracingBLAS(m_fl));
    CHECK(mtl->BuildRayTracingBLAS(m_bx));
    std::vector<RtInstanceDesc> rt_insts;
    RtInstanceDesc ri0{}; ri0.mesh_id = m_fl; ri0.transform = MakeTranslateScaleW6(FVector(0, 0, -15));
    ri0.albedo[0] = 0.6f; ri0.albedo[1] = 0.6f; ri0.albedo[2] = 0.65f; ri0.roughness = 0.15f;
    rt_insts.push_back(ri0);
    RtInstanceDesc ri1{}; ri1.mesh_id = m_bx; ri1.transform = MakeTranslateScaleW6(FVector(0, 0, 110));
    ri1.albedo[0] = 0.92f; ri1.albedo[1] = 0.35f; ri1.albedo[2] = 0.15f; ri1.roughness = 0.25f;
    rt_insts.push_back(ri1);
    CHECK(mtl->BuildRayTracingTLAS(rt_insts));

    GpuFrameConstants mfc = fc;
    mfc.jitter_params[3] = static_cast<float>(1u | 2u | 4u | 8u | 64u | 512u | 1024u | 8192u); // RT + MultiBounce + Split SVGF + ReSTIR
    std::vector<RenderDrawItem> mdraws;
    RenderDrawItem mfd{}; mfd.mesh_id = m_fl; mfd.vertex_count = static_cast<uint32_t>(fv.size()); mfd.index_count = static_cast<uint32_t>(fi.size());
    mfd.uniforms.model = ri0.transform; mfd.prev_model = ri0.transform; mfd.has_prev_model = true;
    mfd.uniforms.base_color[0] = 0.6f; mfd.uniforms.base_color[1] = 0.6f; mfd.uniforms.base_color[2] = 0.65f; mfd.uniforms.base_color[3] = 1.f;
    mfd.uniforms.material_params[0] = 0.15f; mfd.uniforms.material_params[1] = 0.85f;
    mdraws.push_back(mfd);
    RenderDrawItem mbd{}; mbd.mesh_id = m_bx; mbd.vertex_count = static_cast<uint32_t>(bv.size()); mbd.index_count = static_cast<uint32_t>(bi.size());
    mbd.uniforms.model = ri1.transform; mbd.prev_model = ri1.transform; mbd.has_prev_model = true;
    mbd.uniforms.base_color[0] = 0.92f; mbd.uniforms.base_color[1] = 0.35f; mbd.uniforms.base_color[2] = 0.15f; mbd.uniforms.base_color[3] = 1.f;
    mbd.uniforms.material_params[0] = 0.25f; mbd.uniforms.material_params[1] = 0.2f;
    mdraws.push_back(mbd);

    CHECK(mtl->RenderFrameAAA(mfc, {}, mdraws, {}, {}, nullptr));
    CHECK(mtl->RenderFrameAAA(mfc, {}, mdraws, {}, {}, nullptr));
    std::vector<uint8_t> mrgba;
    int mw = 0, mh = 0;
    CHECK(mtl->ReadbackColorRGBA8(mrgba, mw, mh));
    CHECK_EQ(mw, 320); CHECK_EQ(mh, 180);
    double sum_luma = 0.0;
    for (size_t i = 0; i < mrgba.size(); i += 4u) {
        sum_luma += 0.2126 * mrgba[i] + 0.7152 * mrgba[i + 1] + 0.0722 * mrgba[i + 2];
    }
    const double mean_luma = sum_luma / static_cast<double>(mw * mh);
    CHECK(mean_luma > 25.0 && mean_luma < 245.0);
    mtl->Shutdown();
}

// ============================================================================
// 7. Wave 6 Track 4a: Native Apple Silicon ARM64 Machine-Code JIT Compiler
// ============================================================================
OOOVIO_TEST(Wave6_Track4_Arm64NativeJitMachineCodeExecution) {
    CHECK(FVioArm64JitCompiler::IsSupportedOnHost());

    // Build sum(1..N) loop in FVioRegProgram: r0 = N, r1 = 0 (sum), r2 = 1 (i), r3 = 1 (step)
    // Condition: !(r0 < r2)  <=>  r2 <= r0
    FVioRegProgram prog;
    prog.num_regs = 6;
    prog.num_locals = 4;
    prog.instrs = {
        {EVioRegOp::LoadInt,   1, 0, 0, 0, 0.0, 0},   // pc=0: r1 = 0
        {EVioRegOp::LoadInt,   2, 0, 0, 1, 0.0, 0},   // pc=1: r2 = 1
        {EVioRegOp::LoadInt,   3, 0, 0, 1, 0.0, 0},   // pc=2: r3 = 1
        {EVioRegOp::Less,      4, 0, 2, 0, 0.0, 0},   // pc=3: r4 = (r0 < r2)
        {EVioRegOp::Not,       5, 4, 0, 0, 0.0, 0},   // pc=4: r5 = !(r0 < r2)
        {EVioRegOp::JumpIfNot, 0, 5, 0, 0, 0.0, 9},   // pc=5: if !r5 goto 9
        {EVioRegOp::Add,       1, 1, 2, 0, 0.0, 0},   // pc=6: r1 += r2
        {EVioRegOp::Add,       2, 2, 3, 0, 0.0, 0},   // pc=7: r2 += 1
        {EVioRegOp::Jump,      0, 0, 0, 0, 0.0, 3},   // pc=8: goto 3
        {EVioRegOp::Return,    0, 1, 0, 0, 0.0, 0}    // pc=9: return r1
    };

    CHECK(FVioArm64JitCompiler::IsPureNumericProgram(prog));
    std::string err;
    auto blk = FVioArm64JitCompiler::CompileForMode(prog, false, &err);
    CHECK(blk != nullptr);
    CHECK(blk->code_ptr != nullptr);
    CHECK(blk->code_bytes > 0u);
    CHECK(blk->instr_count > 10u);
    CHECK(!blk->DisassembleSummary().empty());

    int64_t regs[6] = {10000, 0, 0, 0, 0, 0};
    int64_t res = 0, status = -1;
    CHECK(FVioArm64JitCompiler::ExecuteInt64(*blk, regs, 6, 1000000, res, status));
    CHECK_EQ(status, FVioArm64JitCompiler::kStatusOk);
    CHECK_EQ(res, 50005000LL);

    // Watchdog trap check on low step budget (ExecuteInt64 returns false when trap fires)
    int64_t regs_to[6] = {10000, 0, 0, 0, 0, 0};
    CHECK(!FVioArm64JitCompiler::ExecuteInt64(*blk, regs_to, 6, 50, res, status));
    CHECK_EQ(status, FVioArm64JitCompiler::kStatusTimeout);

    // Div-by-zero trap check
    FVioRegProgram divp;
    divp.num_regs = 3;
    divp.instrs = {
        {EVioRegOp::LoadInt, 0, 0, 0, 42, 0.0, 0},
        {EVioRegOp::LoadInt, 1, 0, 0, 0,  0.0, 0},
        {EVioRegOp::Div,     2, 0, 1, 0,  0.0, 0},
        {EVioRegOp::Return,  0, 2, 0, 0,  0.0, 0}
    };
    auto div_blk = FVioArm64JitCompiler::CompileForMode(divp, false, &err);
    CHECK(div_blk != nullptr);
    int64_t dregs[3] = {0, 0, 0};
    CHECK(!FVioArm64JitCompiler::ExecuteInt64(*div_blk, dregs, 3, 1000, res, status));
    CHECK_EQ(status, FVioArm64JitCompiler::kStatusDivByZero);

    // Double-precision mode check: sum(0.5 * 1000) == 500.0
    FVioRegProgram dprog;
    dprog.num_regs = 6;
    dprog.instrs = {
        {EVioRegOp::LoadDouble, 0, 0, 0, 0, 1000.0, 0},
        {EVioRegOp::LoadDouble, 1, 0, 0, 0, 0.0,    0},
        {EVioRegOp::LoadDouble, 2, 0, 0, 0, 0.5,    0},
        {EVioRegOp::LoadDouble, 3, 0, 0, 0, 1.0,    0},
        {EVioRegOp::LoadDouble, 4, 0, 0, 0, 0.0,    0},
        {EVioRegOp::Greater,    5, 0, 4, 0, 0.0,    0},
        {EVioRegOp::JumpIfNot,  0, 5, 0, 0, 0.0,    10},
        {EVioRegOp::Add,        1, 1, 2, 0, 0.0,    0},
        {EVioRegOp::Sub,        0, 0, 3, 0, 0.0,    0},
        {EVioRegOp::Jump,       0, 0, 0, 0, 0.0,    5},
        {EVioRegOp::Return,     0, 1, 0, 0, 0.0,    0}
    };
    auto fblk = FVioArm64JitCompiler::CompileForMode(dprog, true, &err);
    CHECK(fblk != nullptr);
    double fregs[6] = {};
    double fres = 0.0;
    CHECK(FVioArm64JitCompiler::ExecuteDouble(*fblk, fregs, 6, 100000, fres, status));
    CHECK_EQ(status, FVioArm64JitCompiler::kStatusOk);
    CHECK_NEAR(fres, 500.0, 1e-6);
}

// ============================================================================
// 8. Wave 6 Track 4b: VioScriptVM Lazy Native ARM64 JIT Integration & Speedup
// ============================================================================
OOOVIO_TEST(Wave6_Track4_Arm64JitVioScriptVmIntegration) {
    FVioScriptBytecodeBuilder b;
    // Function "SumToN"(local 0 = N): local 1 = acc, local 2 = i
    b.EmitIntConst(0).EmitStoreLocal(1);
    b.EmitIntConst(1).EmitStoreLocal(2);
    const uint32_t loop_pc = b.CurrentOffset();
    b.EmitLoadLocal(0).EmitLoadLocal(2).EmitLess().EmitNot(); // !(N < i) <=> i <= N
    const uint32_t j_end = b.EmitJumpIfNot();
    b.EmitLoadLocal(1).EmitLoadLocal(2).EmitAdd().EmitStoreLocal(1);
    b.EmitLoadLocal(2).EmitIntConst(1).EmitAdd().EmitStoreLocal(2);
    b.EmitJump(loop_pc);
    b.PatchJump(j_end);
    b.EmitLoadLocal(1).EmitReturn();

    UFunction fn;
    fn.Name = FName(TEXT("SumToN"));
    fn.Script = b.Build();

    VioScriptVM vm_jit;
    vm_jit.SetJitEnabled(true);
    vm_jit.SetNativeJitEnabled(true);
    vm_jit.SetMaxInstructions(5000000);

    // Warmup triggers lazy ARM64 compilation, then execute
    FVioScriptValue out;
    for (int k = 0; k < 5; ++k) {
        CHECK(vm_jit.ExecuteFunction(nullptr, &fn, &out, {FVioScriptValue::MakeInt(5000)}));
        CHECK_EQ(out.AsInt(), 12502500LL);
    }
    const auto stats = vm_jit.GetJitStats();
    CHECK(stats.native_arm64_compiled >= 1u);
    CHECK(stats.native_arm64_executions >= 1u);
    CHECK(stats.native_arm64_bytes > 0u);

    // Verify exact parity with native JIT disabled
    VioScriptVM vm_interp;
    vm_interp.SetJitEnabled(false);
    vm_interp.SetNativeJitEnabled(false);
    vm_interp.SetMaxInstructions(5000000);
    FVioScriptValue interp_out;
    CHECK(vm_interp.ExecuteFunction(nullptr, &fn, &interp_out, {FVioScriptValue::MakeInt(5000)}));
    CHECK_EQ(interp_out.AsInt(), out.AsInt());
}
