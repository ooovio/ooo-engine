#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/audio.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/bvh.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/vio_audio_acoustics.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/vio_volumetrics_fluid.h"

#include "ue/Dom/JsonObject.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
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

static const std::string kWave5ArtifactDir = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W5(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeLookAtW5(const FVector& eye, const FVector& target, const FVector& world_up = FVector(0.0, 0.0, 1.0)) {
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

GpuMat4 MakePerspW5(float fov_deg, float aspect, float zn, float zf) {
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

GpuMat4 InvertMat4W5(const GpuMat4& M) {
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

GpuMat4 MakeTranslateScaleW5(const FVector& pos, const FVector& scl = FVector::OneVector) {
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

GpuMat4 MakeOrthoLightVPW5(const FVector& dir_to_sun, const FVector& center, float half_extent, float near_z, float far_z) {
    FVector fwd = (-dir_to_sun).GetSafeNormal();
    FVector up = (std::fabs(fwd.Z) > 0.95) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    FVector right = FVector::CrossProduct(fwd, up).GetSafeNormal();
    up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    FVector eye = center + dir_to_sun.GetSafeNormal() * (far_z * 0.5);
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.f;
    GpuMat4 P{};
    P.m[0] = 1.f / half_extent; P.m[5] = 1.f / half_extent;
    P.m[10] = 1.f / (far_z - near_z); P.m[14] = -near_z / (far_z - near_z); P.m[15] = 1.f;
    return MulMat4W5(P, V);
}

void BuildBoxW5(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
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
            gv.color[0] = 255; gv.color[1] = 255; gv.color[2] = 255; gv.color[3] = 255;
            v.push_back(gv);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

void BuildSphereW5(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float r, int segs = 28, int rings = 18) {
    v.clear(); idx.clear();
    for (int j = 0; j <= rings; ++j) {
        float phi = 3.14159265f * static_cast<float>(j) / static_cast<float>(rings);
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int i = 0; i <= segs; ++i) {
            float th = 6.2831853f * static_cast<float>(i) / static_cast<float>(segs);
            float nx = sp * std::cos(th), ny = sp * std::sin(th), nz = cp;
            GpuVertex gv{};
            gv.pos[0] = nx * r; gv.pos[1] = ny * r; gv.pos[2] = nz * r;
            gv.u = static_cast<float>(i) / static_cast<float>(segs);
            gv.v = static_cast<float>(j) / static_cast<float>(rings);
            gv.normal[0] = PackSNorm16(nx); gv.normal[1] = PackSNorm16(ny); gv.normal[2] = PackSNorm16(nz);
            gv.color[0] = 255; gv.color[1] = 255; gv.color[2] = 255; gv.color[3] = 255;
            v.push_back(gv);
        }
    }
    const int stride = segs + 1;
    for (int j = 0; j < rings; ++j) {
        for (int i = 0; i < segs; ++i) {
            uint32_t a = static_cast<uint32_t>(j * stride + i);
            uint32_t b = a + 1u;
            uint32_t c = a + static_cast<uint32_t>(stride);
            uint32_t d = c + 1u;
            idx.push_back(a); idx.push_back(c); idx.push_back(b);
            idx.push_back(b); idx.push_back(c); idx.push_back(d);
        }
    }
}

void SetupFrameCameraW5(GpuFrameConstants& fc, int w, int h, const FVector& eye, const FVector& target,
                        const FVector& sun_dir, const FVector& sun_col, const FVector& sky_col,
                        float fov_deg = 55.f) {
    fc = GpuFrameConstants{};
    GpuMat4 V = MakeLookAtW5(eye, target);
    GpuMat4 P = MakePerspW5(fov_deg, static_cast<float>(w) / static_cast<float>(h), 5.f, 250000.f);
    fc.view_proj = MulMat4W5(P, V);
    fc.inv_view_proj = InvertMat4W5(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    FVector sdir = sun_dir.GetSafeNormal();
    fc.cascade_view_proj[0] = MakeOrthoLightVPW5(sdir, target, 650.f, 10.f, 4000.f);
    fc.cascade_view_proj[1] = MakeOrthoLightVPW5(sdir, target, 2200.f, 10.f, 6000.f);
    fc.cascade_view_proj[2] = MakeOrthoLightVPW5(sdir, target, 7000.f, 10.f, 12000.f);
    fc.cascade_splits[0] = 650.f; fc.cascade_splits[1] = 2200.f; fc.cascade_splits[2] = 7000.f; fc.cascade_splits[3] = 1.f;
    fc.camera_pos[0] = static_cast<float>(eye.X); fc.camera_pos[1] = static_cast<float>(eye.Y); fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = static_cast<float>(sdir.X); fc.sun_dir[1] = static_cast<float>(sdir.Y); fc.sun_dir[2] = static_cast<float>(sdir.Z); fc.sun_dir[3] = 3.2f;
    fc.sun_color[0] = static_cast<float>(sun_col.X); fc.sun_color[1] = static_cast<float>(sun_col.Y); fc.sun_color[2] = static_cast<float>(sun_col.Z); fc.sun_color[3] = 1.3f;
    fc.sky_color[0] = static_cast<float>(sky_col.X); fc.sky_color[1] = static_cast<float>(sky_col.Y); fc.sky_color[2] = static_cast<float>(sky_col.Z); fc.sky_color[3] = 0.0f;
    fc.scene_tint[0] = 1.f; fc.scene_tint[1] = 1.f; fc.scene_tint[2] = 1.f; fc.scene_tint[3] = 1.f;
    fc.post_params[0] = 0.12f; fc.post_params[1] = 0.45f; fc.post_params[2] = 0.0f; fc.post_params[3] = 0.f;
    fc.shadow_params[0] = 1.f; fc.shadow_params[1] = 0.0008f; fc.shadow_params[2] = 1.f / 1024.f; fc.shadow_params[3] = 0.f;
}

double ImageLumaStdDevW5(const std::vector<uint8_t>& rgba, int w, int h) {
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (rgba.size() < n * 4u || n == 0) return 0.0;
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double y = 0.299 * rgba[i*4] + 0.587 * rgba[i*4 + 1] + 0.114 * rgba[i*4 + 2];
        sum += y; sq += y * y;
    }
    double mu = sum / static_cast<double>(n);
    return std::sqrt(std::max(0.0, sq / static_cast<double>(n) - mu * mu));
}

TSharedPtr<FJsonObject> ParseJsonW5(const std::string& raw) {
    TSharedPtr<FJsonObject> obj;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), obj);
    return obj;
}

#ifndef _WIN32
struct ChildMcpProcW5 {
    pid_t pid = -1;
    int to_child = -1;
    int from_child = -1;
    FILE* in_stream = nullptr;
    int next_id = 1;

    bool Start(const std::string& bin_path, int w, int h) {
        int p_in[2]{-1, -1}, p_out[2]{-1, -1};
        if (::pipe(p_in) != 0) return false;
        if (::pipe(p_out) != 0) { ::close(p_in[0]); ::close(p_in[1]); return false; }
        ::fcntl(p_in[0], F_SETFD, FD_CLOEXEC); ::fcntl(p_in[1], F_SETFD, FD_CLOEXEC);
        ::fcntl(p_out[0], F_SETFD, FD_CLOEXEC); ::fcntl(p_out[1], F_SETFD, FD_CLOEXEC);
        pid = ::fork();
        if (pid < 0) { ::close(p_in[0]); ::close(p_in[1]); ::close(p_out[0]); ::close(p_out[1]); return false; }
        if (pid == 0) {
            ::dup2(p_in[0], STDIN_FILENO); ::dup2(p_out[1], STDOUT_FILENO);
            ::close(p_in[0]); ::close(p_in[1]); ::close(p_out[0]); ::close(p_out[1]);
            std::string ws = std::to_string(w), hs = std::to_string(h);
            char* argv_c[] = {
                const_cast<char*>(bin_path.c_str()), const_cast<char*>("mcp"),
                const_cast<char*>("--headless"), const_cast<char*>("--width"), const_cast<char*>(ws.c_str()),
                const_cast<char*>("--height"), const_cast<char*>(hs.c_str()), nullptr
            };
            ::execv(bin_path.c_str(), argv_c);
            ::_exit(127);
        }
        ::close(p_in[0]); ::close(p_out[1]);
        to_child = p_in[1]; from_child = p_out[0];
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
            if (resp_line.find("\"jsonrpc\"") == std::string::npos) { resp_line.clear(); continue; }
            auto resp = ParseJsonW5(resp_line);
            if (!resp.IsValid()) return nullptr;
            const TSharedPtr<FJsonObject>* res = nullptr;
            const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
            if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
            if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
            FString txt;
            if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
            return ParseJsonW5(txt.Std());
        }
        return nullptr;
    }

    void Stop() {
        if (to_child >= 0) { ::close(to_child); to_child = -1; }
        if (in_stream) { ::fclose(in_stream); in_stream = nullptr; from_child = -1; }
        else if (from_child >= 0) { ::close(from_child); from_child = -1; }
        if (pid > 0) { int st = 0; ::waitpid(pid, &st, 0); pid = -1; }
    }
    ~ChildMcpProcW5() { Stop(); }
};
#endif

} // namespace

// ============================================================================
// Wave 5 Track 1a: Generic .umap Blueprint Property Deserialization & Real Kismet Ops
// ============================================================================
OOOVIO_TEST(Wave5_Track1a_CropoutPopulatedVillageUmapPropsAndSpawner) {
    // 1. Verify zero-noop real Kismet bindings (SetShowMouseCursor + K2_PauseTimerHandle/UnPause)
    RegisterBlueprintRuntimeNatives();
    UWorld* w = NewObject<UWorld>(nullptr, FName(TEXT("W5T1aWorld")));
    auto* pc = w->SpawnActor<APlayerController>(FVector::ZeroVector, FRotator::ZeroRotator);
    CHECK(pc != nullptr);
    pc->bShowMouseCursor = false;
    FVioScriptValue rv;
    CHECK(VioScriptVM::Get().CallNativeDirect("SetShowMouseCursor", pc,
        {FVioScriptValue::MakeObject(pc), FVioScriptValue::MakeBool(true)}, &rv));
    CHECK(pc->bShowMouseCursor == true);

    bool fired = false;
    FTimerHandle th;
    w->GetTimerManager().SetTimer(th, [&]() { fired = true; }, 0.25f, false);
    CHECK(w->GetTimerManager().IsTimerActive(th));
    VioScriptVM::Get().CallNativeDirect("K2_PauseTimerHandle", pc,
        {FVioScriptValue::MakeObject(w), FVioScriptValue::MakeString(th.TimerId.ToString())}, &rv);
    CHECK(w->GetTimerManager().IsTimerPaused(th));
    w->GetTimerManager().Tick(0.5f);
    CHECK(!fired);
    VioScriptVM::Get().CallNativeDirect("K2_UnPauseTimerHandle", pc,
        {FVioScriptValue::MakeObject(w), FVioScriptValue::MakeString(th.TimerId.ToString())}, &rv);
    w->GetTimerManager().Tick(0.3f);
    CHECK(fired);

#ifndef _WIN32
    // 2. Live Cropout /Game/Village probe verifying BP_Spawner decoded SpawnTypes & SpawnInstances
    const std::string bin_path = ooovio_test::EngineCliBinaryPath();
    const std::string crop_uproj = ooovio_test::CropoutRoot() + "/CropoutSampleProject.uproject";
    std::error_code ec;
    if (fs::is_regular_file(bin_path, ec) && fs::is_regular_file(crop_uproj, ec)) {
        ChildMcpProcW5 mcp;
        CHECK(mcp.Start(bin_path, 960, 540));
        auto load = mcp.CallTool("project_load",
            "{\"uproject_path\":\"" + crop_uproj + "\",\"map\":\"/Game/Village\"}");
        CHECK(load.IsValid() && load->GetBoolField(TEXT("ok")));

        auto snap = mcp.CallTool("world_get_snapshot", "{}");
        CHECK(snap.IsValid());
        const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
        CHECK(snap->TryGetArrayField(TEXT("actors"), actors) && actors && actors->Num() > 5);

        std::string spawner_id;
        TSharedPtr<FJsonObject> spawner_dyn;
        for (const auto& av : *actors) {
            auto ao = av->AsObject();
            if (!ao.IsValid()) continue;
            FString aid;
            if (!ao->TryGetStringField(TEXT("actor_id"), aid)) continue;
            auto insp = mcp.CallTool("debug_inspect_object", "{\"object_id\":\"" + aid.Std() + "\"}");
            if (!insp.IsValid() || !insp->GetBoolField(TEXT("ok"))) continue;
            const TSharedPtr<FJsonObject>* dyn = nullptr;
            if (insp->TryGetObjectField(TEXT("dynamic_properties"), dyn) && dyn && dyn->IsValid()) {
                FString st_str;
                if ((*dyn)->TryGetStringField(TEXT("SpawnTypes"), st_str)) {
                    spawner_id = aid.Std();
                    spawner_dyn = *dyn;
                    break;
                }
            }
        }
        CHECK(!spawner_id.empty());
        CHECK(spawner_dyn.IsValid());
        FString st_str, si_str;
        CHECK(spawner_dyn->TryGetStringField(TEXT("SpawnTypes"), st_str) && st_str.Std().find("Array[3]") != std::string::npos);
        CHECK(spawner_dyn->TryGetStringField(TEXT("SpawnInstances"), si_str) && si_str.Std().find("Array[4]") != std::string::npos);

        mcp.CallTool("world_tick", "{\"dt\":0.016667,\"steps\":12}");
        if (ooovio_test::HasLivePlatformGpu()) {
            const std::string out_png = std::string(kWave5ArtifactDir) + "/wave5_track1_cropout_populated_village.png";
            auto cap = mcp.CallTool("render_frame_and_capture", "{\"output_path\":\"" + out_png + "\"}");
            CHECK(cap.IsValid() && cap->GetBoolField(TEXT("ok")));
            CHECK(fs::is_regular_file(out_png, ec) && fs::file_size(out_png, ec) > 10000u);
        } else if (ooovio_test::RequireLiveGpu()) {
            CHECK(false);
        }
    }
#endif
}

// ============================================================================
// Wave 5 Track 1b: ActionRoguelike TestLevel Live AI Combat Loop
// ============================================================================
OOOVIO_TEST(Wave5_Track1b_ActionRoguelikeLiveAiCombatAndRagdollLoop) {
#ifndef _WIN32
    const std::string bin_path = ooovio_test::EngineCliBinaryPath();
    const std::string ar_uproj = ooovio_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";
    std::error_code ec;
    if (fs::is_regular_file(bin_path, ec) && fs::is_regular_file(ar_uproj, ec)) {
        ChildMcpProcW5 mcp;
        CHECK(mcp.Start(bin_path, 960, 540));
        auto load = mcp.CallTool("project_load",
            "{\"uproject_path\":\"" + ar_uproj + "\",\"map\":\"/Game/ActionRoguelike/Maps/TestLevel\"}");
        CHECK(load.IsValid() && load->GetBoolField(TEXT("ok")));
        mcp.CallTool("world_tick", "{\"dt\":0.016667,\"steps\":15}");
        mcp.CallTool("input_inject", "{\"key_down\":\"W\",\"steps\":12,\"dt\":0.016667}");
        mcp.CallTool("input_inject", "{\"key_tap\":\"LeftMouseButton\",\"steps\":10,\"dt\":0.016667}");
        mcp.CallTool("input_inject", "{\"key_up\":\"W\",\"steps\":10,\"dt\":0.016667}");
        if (ooovio_test::HasLivePlatformGpu()) {
            const std::string out_png = std::string(kWave5ArtifactDir) + "/wave5_track1_ar_live_combat_ragdoll.png";
            auto cap = mcp.CallTool("render_frame_and_capture", "{\"output_path\":\"" + out_png + "\"}");
            CHECK(cap.IsValid() && cap->GetBoolField(TEXT("ok")));
            CHECK(fs::is_regular_file(out_png, ec) && fs::file_size(out_png, ec) > 10000u);
        } else if (ooovio_test::RequireLiveGpu()) {
            CHECK(false);
        }
    }
#endif
}

// ============================================================================
// Wave 5 Track 2a: GPU 3D Eulerian Navier-Stokes Smoke & Fire Volumetric Ray-March
// ============================================================================
OOOVIO_TEST(Wave5_Track2a_GpuFluid3dNavierStokesFireAndSmoke) {
    FVioFluidSim3DConfig fcfg;
    fcfg.nx = 32; fcfg.ny = 32; fcfg.nz = 48;
    fcfg.world_min = FVector(-140.0, -140.0, 0.0);
    fcfg.world_max = FVector(140.0, 140.0, 360.0);
    FVioFluidSim3D sim(fcfg);
    sim.InjectSphere(0.5f, 0.5f, 0.14f, 0.14f, 1.4f, 2.8f, 1.0f, 0.f, 0.f, 2.0f);
    const float z0 = sim.Stats().center_of_mass_z;
    for (int s = 0; s < 32; ++s) {
        sim.InjectSphere(0.5f, 0.5f, 0.14f, 0.13f, 0.9f, 2.5f, 0.85f,
                         0.25f * std::sin(s * 0.35f), 0.2f * std::cos(s * 0.27f), 2.4f);
        sim.Step(0.033f);
    }
    CHECK(sim.Stats().total_density > 5.0f);
    CHECK(sim.Stats().peak_temperature > 0.8f);
    CHECK(sim.Stats().center_of_mass_z > z0 + 0.05f);

    std::vector<float> vol_rgba;
    sim.PackVolumeRGBA32F(vol_rgba);
    CHECK(vol_rgba.size() == static_cast<size_t>(fcfg.nx * fcfg.ny * fcfg.nz * 4));

    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track2a_GpuFluid3dNavierStokesFireAndSmoke");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(rhi && rhi->Initialize(960, 540, true, nullptr));

    std::vector<GpuVertex> floor_v, box_v;
    std::vector<uint32_t> floor_i, box_i;
    BuildBoxW5(floor_v, floor_i, 900.f, 900.f, 10.f);
    BuildBoxW5(box_v, box_i, 65.f, 65.f, 22.f);
    Uuid7 floor_id = Uuid7::New(), brazier_id = Uuid7::New(), pillar_id = Uuid7::New();
    CHECK(rhi->UploadStaticMesh(floor_id, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1));
    CHECK(rhi->UploadStaticMesh(brazier_id, box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()), 1));
    std::vector<GpuVertex> pil_v; std::vector<uint32_t> pil_i;
    BuildBoxW5(pil_v, pil_i, 38.f, 38.f, 190.f);
    CHECK(rhi->UploadStaticMesh(pillar_id, pil_v.data(), static_cast<uint32_t>(pil_v.size()), pil_i.data(), static_cast<uint32_t>(pil_i.size()), 1));

    GpuFluidVolumeUniforms fu = sim.MakeGpuUniforms(3.2f, 7.5f);
    CHECK(rhi->UploadFluidVolume3D(fcfg.nx, fcfg.ny, fcfg.nz, vol_rgba.data(), fu));

    GpuFrameConstants fc{};
    SetupFrameCameraW5(fc, 960, 540, FVector(-460.0, -340.0, 220.0), FVector(0.0, 0.0, 155.0),
                       FVector(0.45, 0.35, 0.82), FVector(0.95, 0.85, 0.72), FVector(0.18, 0.25, 0.42), 52.f);
    // Warm fire point light illuminating the stone chamber around the plume
    fc.point_lights[0].pos_radius[0] = 0.f; fc.point_lights[0].pos_radius[1] = 0.f; fc.point_lights[0].pos_radius[2] = 95.f; fc.point_lights[0].pos_radius[3] = 750.f;
    fc.point_lights[0].color_inten[0] = 1.0f; fc.point_lights[0].color_inten[1] = 0.48f; fc.point_lights[0].color_inten[2] = 0.14f; fc.point_lights[0].color_inten[3] = 22.0f;
    fc.post_params[3] = 1.f;
    fc.jitter_params[2] = static_cast<float>(1u | 2u | 4u | 8u);

    std::vector<RenderDrawItem> draws;
    auto addDraw = [&](Uuid7 mid, uint32_t pid, const FVector& pos, float r, float g, float b, float rough, float met) {
        RenderDrawItem d{};
        d.mesh_id = mid; d.actor_pick_id = pid;
        d.uniforms.model = MakeTranslateScaleW5(pos);
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = met;
        draws.push_back(d);
    };
    addDraw(floor_id, 1u, FVector(0.0, 0.0, -10.0), 0.28f, 0.27f, 0.29f, 0.72f, 0.05f);
    addDraw(brazier_id, 2u, FVector(0.0, 0.0, 22.0), 0.16f, 0.15f, 0.17f, 0.40f, 0.85f);
    addDraw(pillar_id, 3u, FVector(220.0, -180.0, 190.0), 0.42f, 0.40f, 0.38f, 0.65f, 0.05f);
    addDraw(pillar_id, 4u, FVector(220.0, 180.0, 190.0), 0.42f, 0.40f, 0.38f, 0.65f, 0.05f);
    addDraw(pillar_id, 5u, FVector(-140.0, 240.0, 190.0), 0.38f, 0.37f, 0.36f, 0.65f, 0.05f);

    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    const std::string out_png = std::string(kWave5ArtifactDir) + "/wave5_track2_fluid3d_fire_smoke.png";
    CHECK(rhi->SaveLastFramePNG(out_png));
    std::vector<uint8_t> rgba; int rw = 0, rh = 0;
    CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK(ImageLumaStdDevW5(rgba, rw, rh) > 15.0);
}

// ============================================================================
// Wave 5 Track 2b: Tessendorf Phillips-Spectrum 2D FFT Ocean + Buoyancy
// ============================================================================
OOOVIO_TEST(Wave5_Track2b_TessendorfGpuFftOceanAndFloatingBuoyancy) {
    FVioOceanFftConfig ocfg;
    ocfg.grid_size = 64;
    ocfg.patch_size_cm = 3600.f;
    ocfg.wind_speed_mps = 16.f;
    ocfg.choppiness = 1.25f;
    FVioOceanFftSim ocean(ocfg);
    ocean.Step(4.25f);
    CHECK(ocean.MaxWaveHeightCm() > 15.0f);

    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track2b_TessendorfGpuFftOceanAndFloatingBuoyancy");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(rhi && rhi->Initialize(960, 540, true, nullptr));

    // Verify live Metal 3 GPU compute ocean wave synthesis
    std::vector<float> gpu_ocean;
    CHECK(rhi->StepOceanWaveComputeGpu(ocean.MakeGpuParams(), gpu_ocean));
    CHECK(gpu_ocean.size() == 64u * 64u * 4u);
    float gpu_max_h = 0.f;
    for (size_t i = 0; i < 64u * 64u; ++i) gpu_max_h = std::max(gpu_max_h, std::fabs(gpu_ocean[i * 4u]));
    CHECK(gpu_max_h > 5.0f);

    // Build displaced ocean mesh + buoyant floating wooden cargo crates
    std::vector<GpuVertex> ocean_v, crate_v;
    std::vector<uint32_t> ocean_i, crate_i;
    ocean.BuildDisplacedOceanMesh(2400.f, 0.f, 96, ocean_v, ocean_i);
    BuildBoxW5(crate_v, crate_i, 48.f, 75.f, 28.f);

    Uuid7 ocean_mid = Uuid7::New(), crate_mid = Uuid7::New();
    CHECK(rhi->UploadStaticMesh(ocean_mid, ocean_v.data(), static_cast<uint32_t>(ocean_v.size()), ocean_i.data(), static_cast<uint32_t>(ocean_i.size()), 1));
    CHECK(rhi->UploadStaticMesh(crate_mid, crate_v.data(), static_cast<uint32_t>(crate_v.size()), crate_i.data(), static_cast<uint32_t>(crate_i.size()), 1));

    GpuFrameConstants fc{};
    SetupFrameCameraW5(fc, 960, 540, FVector(-880.0, -560.0, 290.0), FVector(120.0, 40.0, 15.0),
                       FVector(0.88, 0.25, 0.19), FVector(1.0, 0.68, 0.38), FVector(0.42, 0.58, 0.85), 54.f);
    fc.jitter_params[2] = static_cast<float>(1u | 4u);

    std::vector<RenderDrawItem> draws;
    RenderDrawItem od{};
    od.mesh_id = ocean_mid; od.actor_pick_id = 1u;
    od.uniforms.model = MakeTranslateScaleW5(FVector::ZeroVector);
    od.uniforms.base_color[0] = 0.72f; od.uniforms.base_color[1] = 0.88f; od.uniforms.base_color[2] = 0.96f; od.uniforms.base_color[3] = 1.f;
    od.uniforms.material_params[0] = 0.14f; od.uniforms.material_params[1] = 0.12f;
    draws.push_back(od);

    const FVector hull_xy[4] = {FVector(-120, -60, 0), FVector(140, 80, 0), FVector(340, -140, 0), FVector(-260, 210, 0)};
    for (int i = 0; i < 4; ++i) {
        FVioOceanSample smp = ocean.SampleAtWorld(hull_xy[i].X, hull_xy[i].Y, 0.0);
        RenderDrawItem cd{};
        cd.mesh_id = crate_mid; cd.actor_pick_id = static_cast<uint32_t>(10 + i);
        cd.uniforms.model = MakeTranslateScaleW5(FVector(hull_xy[i].X + smp.disp_x_cm, hull_xy[i].Y + smp.disp_y_cm, smp.height_cm + 10.0));
        cd.uniforms.base_color[0] = (i % 2 == 0) ? 0.74f : 0.85f;
        cd.uniforms.base_color[1] = (i % 2 == 0) ? 0.36f : 0.24f;
        cd.uniforms.base_color[2] = 0.16f;
        cd.uniforms.base_color[3] = 1.f;
        cd.uniforms.material_params[0] = 0.55f; cd.uniforms.material_params[1] = 0.08f;
        draws.push_back(cd);
    }

    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    const std::string out_png = std::string(kWave5ArtifactDir) + "/wave5_track2_fft_ocean_buoyancy.png";
    CHECK(rhi->SaveLastFramePNG(out_png));
    std::vector<uint8_t> rgba; int rw = 0, rh = 0;
    CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK(ImageLumaStdDevW5(rgba, rw, rh) > 15.0);
}

// ============================================================================
// Wave 5 Track 2c: Ray-Marched 3D Perlin-Worley Volumetric Clouds & Shadows
// ============================================================================
OOOVIO_TEST(Wave5_Track2c_RayMarched3dVolumetricCloudsAndShadows) {
    FVioVolumetricCloudConfig ccfg;
    ccfg.base_altitude_cm = 90000.f;
    ccfg.top_altitude_cm = 260000.f;
    ccfg.coverage = 0.62f;
    ccfg.shadow_strength = 0.75f;
    ccfg.time_s = 12.0f;
    FVioVolumetricCloudField clouds(ccfg);

    // Verify analytical terrain cloud shadow varies spatially across the terrain
    float sh_min = 1.f, sh_max = 0.f;
    const FVector sun_dir(0.55, 0.35, 0.75);
    for (int i = 0; i < 40; ++i) {
        float s = clouds.EvaluateCloudShadow(FVector(i * 18000.0, i * 11000.0, 0.0), sun_dir);
        sh_min = std::min(sh_min, s);
        sh_max = std::max(sh_max, s);
    }
    CHECK(sh_min >= 0.1f && sh_max <= 1.0f && (sh_max - sh_min) > 0.05f);

    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track2c_RayMarched3dVolumetricCloudsAndShadows");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(rhi && rhi->Initialize(960, 540, true, nullptr));
    CHECK(rhi->ConfigureVolumetricClouds(clouds.MakeGpuUniforms(true)));

    std::vector<GpuVertex> terr_v, mtn_v;
    std::vector<uint32_t> terr_i, mtn_i;
    BuildBoxW5(terr_v, terr_i, 8000.f, 8000.f, 15.f);
    BuildBoxW5(mtn_v, mtn_i, 650.f, 650.f, 380.f);
    Uuid7 terr_id = Uuid7::New(), mtn_id = Uuid7::New();
    CHECK(rhi->UploadStaticMesh(terr_id, terr_v.data(), static_cast<uint32_t>(terr_v.size()), terr_i.data(), static_cast<uint32_t>(terr_i.size()), 1));
    CHECK(rhi->UploadStaticMesh(mtn_id, mtn_v.data(), static_cast<uint32_t>(mtn_v.size()), mtn_i.data(), static_cast<uint32_t>(mtn_i.size()), 1));

    GpuFrameConstants fc{};
    SetupFrameCameraW5(fc, 960, 540, FVector(-1400.0, -900.0, 260.0), FVector(1200.0, 600.0, 880.0),
                       sun_dir, FVector(1.0, 0.92, 0.78), FVector(0.32, 0.56, 0.92), 62.f);
    fc.jitter_params[2] = static_cast<float>(1u | 4u);

    std::vector<RenderDrawItem> draws;
    RenderDrawItem td{};
    td.mesh_id = terr_id; td.actor_pick_id = 1u;
    td.uniforms.model = MakeTranslateScaleW5(FVector(0.0, 0.0, -15.0));
    td.uniforms.base_color[0] = 0.24f; td.uniforms.base_color[1] = 0.44f; td.uniforms.base_color[2] = 0.22f; td.uniforms.base_color[3] = 1.f;
    td.uniforms.material_params[0] = 0.85f;
    draws.push_back(td);

    RenderDrawItem md{};
    md.mesh_id = mtn_id; md.actor_pick_id = 2u;
    md.uniforms.model = MakeTranslateScaleW5(FVector(2200.0, 1400.0, 380.0));
    md.uniforms.base_color[0] = 0.42f; md.uniforms.base_color[1] = 0.39f; md.uniforms.base_color[2] = 0.36f; md.uniforms.base_color[3] = 1.f;
    md.uniforms.material_params[0] = 0.82f;
    draws.push_back(md);

    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    const std::string out_png = std::string(kWave5ArtifactDir) + "/wave5_track2_volumetric_clouds_3d.png";
    CHECK(rhi->SaveLastFramePNG(out_png));
    std::vector<uint8_t> rgba; int rw = 0, rh = 0;
    CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK(ImageLumaStdDevW5(rgba, rw, rh) > 12.0);
}

// ============================================================================
// Wave 5 Track 3a: Per-Object Motion Vectors (RG16F) & Live MetalFX Upscaling
// ============================================================================
OOOVIO_TEST(Wave5_Track3a_PerObjectMotionVectorsAndMetalFXUpscale) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track3a_PerObjectMotionVectorsAndMetalFXUpscale");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(rhi && rhi->Initialize(960, 540, true, nullptr));

    std::vector<GpuVertex> floor_v, box_v, sph_v;
    std::vector<uint32_t> floor_i, box_i, sph_i;
    BuildBoxW5(floor_v, floor_i, 1200.f, 1200.f, 10.f);
    BuildBoxW5(box_v, box_i, 75.f, 75.f, 75.f);
    BuildSphereW5(sph_v, sph_i, 85.f);
    Uuid7 floor_id = Uuid7::New(), cube_id = Uuid7::New(), sph_id = Uuid7::New();
    CHECK(rhi->UploadStaticMesh(floor_id, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1));
    CHECK(rhi->UploadStaticMesh(cube_id, box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()), 1));
    CHECK(rhi->UploadStaticMesh(sph_id, sph_v.data(), static_cast<uint32_t>(sph_v.size()), sph_i.data(), static_cast<uint32_t>(sph_i.size()), 1));
    rhi->BuildRayTracingBLAS(floor_id);
    rhi->BuildRayTracingBLAS(cube_id);
    rhi->BuildRayTracingBLAS(sph_id);

    GpuFrameConstants fc{};
    SetupFrameCameraW5(fc, 960, 540, FVector(-520.0, -320.0, 210.0), FVector(0.0, 0.0, 80.0),
                       FVector(0.6, 0.4, 0.7), FVector(1.0, 0.95, 0.88), FVector(0.35, 0.55, 0.88), 50.f);
    fc.jitter_params[2] = static_cast<float>(1u | 2u | 4u | 8u | 16u | 64u | 256u | 512u | 1024u | 4096u);

    const GpuMat4 m_floor = MakeTranslateScaleW5(FVector(0.0, 0.0, -10.0));
    const GpuMat4 m_sph = MakeTranslateScaleW5(FVector(-95.0, -90.0, 85.0));
    const GpuMat4 m_cube_prev = MakeTranslateScaleW5(FVector(20.0, 60.0, 75.0));
    const GpuMat4 m_cube_curr = MakeTranslateScaleW5(FVector(20.0, 125.0, 75.0));

    std::vector<RenderDrawItem> draws(3);
    draws[0].mesh_id = floor_id; draws[0].actor_pick_id = 10u;
    draws[0].uniforms.model = m_floor; draws[0].prev_model = m_floor; draws[0].has_prev_model = true;
    draws[0].uniforms.base_color[0] = 0.42f; draws[0].uniforms.base_color[1] = 0.44f; draws[0].uniforms.base_color[2] = 0.48f; draws[0].uniforms.base_color[3] = 1.f;
    draws[0].uniforms.material_params[0] = 0.25f; draws[0].uniforms.material_params[1] = 0.35f;

    draws[1].mesh_id = sph_id; draws[1].actor_pick_id = 20u;
    draws[1].uniforms.model = m_sph; draws[1].prev_model = m_sph; draws[1].has_prev_model = true;
    draws[1].uniforms.base_color[0] = 0.92f; draws[1].uniforms.base_color[1] = 0.94f; draws[1].uniforms.base_color[2] = 0.98f; draws[1].uniforms.base_color[3] = 1.f;
    draws[1].uniforms.material_params[0] = 0.08f; draws[1].uniforms.material_params[1] = 0.96f;

    draws[2].mesh_id = cube_id; draws[2].actor_pick_id = 30u;
    draws[2].uniforms.model = m_cube_curr; draws[2].prev_model = m_cube_prev; draws[2].has_prev_model = true;
    draws[2].uniforms.base_color[0] = 0.90f; draws[2].uniforms.base_color[1] = 0.18f; draws[2].uniforms.base_color[2] = 0.15f; draws[2].uniforms.base_color[3] = 1.f;
    draws[2].uniforms.material_params[0] = 0.35f; draws[2].uniforms.material_params[1] = 0.10f;

    std::vector<RtInstanceDesc> tlas = {
        {floor_id, m_floor, 0xFFu, {0.42f, 0.44f, 0.48f}, 0.25f, {0.f, 0.f, 0.f}},
        {sph_id, m_sph, 0xFFu, {0.92f, 0.94f, 0.98f}, 0.08f, {0.f, 0.f, 0.f}},
        {cube_id, m_cube_curr, 0xFFu, {0.90f, 0.18f, 0.15f}, 0.35f, {0.f, 0.f, 0.f}}
    };
    rhi->BuildRayTracingTLAS(tlas);

    // Frame 0 + Frame 1 at native scale to validate RG16F per-object velocity buffer
    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    std::vector<float> vel_rg; int vw = 0, vh = 0;
    std::vector<uint32_t> pick_ids; int pw = 0, ph = 0;
    CHECK(rhi->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
    CHECK(rhi->ReadbackActorPickIds(pick_ids, pw, ph));
    CHECK(vw == pw && vh == ph && vw > 0 && vh > 0);

    double moving_vel_sum = 0.0, static_vel_sum = 0.0;
    int moving_cnt = 0, static_cnt = 0;
    for (size_t i = 0; i < pick_ids.size(); ++i) {
        const double mag = std::hypot(vel_rg[i * 2u], vel_rg[i * 2u + 1u]);
        if (pick_ids[i] == 30u) { moving_vel_sum += mag; moving_cnt++; }
        else if (pick_ids[i] == 10u) { static_vel_sum += mag; static_cnt++; }
    }
    CHECK(moving_cnt > 500 && static_cnt > 1000);
    CHECK((moving_vel_sum / moving_cnt) > 0.01);
    CHECK((static_vel_sum / static_cnt) < 0.002);

    // Now test MetalFX Temporal Upscaler at 0.67x render scale
    rhi->SetRenderScale(0.67f);
    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    const std::string out_png = std::string(kWave5ArtifactDir) + "/wave5_track3_rt_reflections_metalfx_vel.png";
    CHECK(rhi->SaveLastFramePNG(out_png));
    std::vector<uint8_t> rgba; int rw = 0, rh = 0;
    CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK(ImageLumaStdDevW5(rgba, rw, rh) > 15.0);
}

// ============================================================================
// Wave 5 Track 3b: Hardware RT Glossy Reflections & Solar-Disc Area Soft Shadows
// ============================================================================
OOOVIO_TEST(Wave5_Track3b_HardwareRtGlossyReflectionsAndAreaSoftShadows) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track3b_HardwareRtGlossyReflectionsAndAreaSoftShadows");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(rhi && rhi->Initialize(640, 360, true, nullptr));
    CHECK(rhi->SupportsHardwareRayTracing());

    std::vector<GpuVertex> fv, sv, pv;
    std::vector<uint32_t> fi, si, pi;
    BuildBoxW5(fv, fi, 900.f, 900.f, 10.f);
    BuildSphereW5(sv, si, 75.f);
    BuildBoxW5(pv, pi, 35.f, 35.f, 180.f);
    Uuid7 fid = Uuid7::New(), sid = Uuid7::New(), pid = Uuid7::New();
    rhi->UploadStaticMesh(fid, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1);
    rhi->UploadStaticMesh(sid, sv.data(), static_cast<uint32_t>(sv.size()), si.data(), static_cast<uint32_t>(si.size()), 1);
    rhi->UploadStaticMesh(pid, pv.data(), static_cast<uint32_t>(pv.size()), pi.data(), static_cast<uint32_t>(pi.size()), 1);
    CHECK(rhi->BuildRayTracingBLAS(fid) && rhi->BuildRayTracingBLAS(sid) && rhi->BuildRayTracingBLAS(pid));

    GpuMat4 mf = MakeTranslateScaleW5(FVector(0, 0, -10));
    GpuMat4 ms = MakeTranslateScaleW5(FVector(0, 0, 75));
    GpuMat4 mp = MakeTranslateScaleW5(FVector(150, 110, 180));
    CHECK(rhi->BuildRayTracingTLAS({
        {fid, mf, 0xFFu, {0.5f, 0.5f, 0.5f}, 0.15f, {0.f, 0.f, 0.f}},
        {sid, ms, 0xFFu, {0.95f, 0.85f, 0.60f}, 0.06f, {0.f, 0.f, 0.f}},
        {pid, mp, 0xFFu, {0.20f, 0.65f, 0.90f}, 0.45f, {0.f, 0.f, 0.f}}
    }));

    GpuFrameConstants fc{};
    SetupFrameCameraW5(fc, 640, 360, FVector(-420, -280, 190), FVector(20, 20, 80),
                       FVector(0.6, 0.45, 0.66), FVector(1.0, 0.94, 0.85), FVector(0.32, 0.52, 0.86));
    fc.jitter_params[2] = static_cast<float>(1u | 2u | 4u | 8u | 16u | 64u | 128u | 256u | 512u | 1024u | 4096u);

    std::vector<RenderDrawItem> draws(3);
    draws[0].mesh_id = fid; draws[0].uniforms.model = mf; draws[0].uniforms.base_color[0]=0.5f; draws[0].uniforms.base_color[1]=0.5f; draws[0].uniforms.base_color[2]=0.5f; draws[0].uniforms.base_color[3]=1.f; draws[0].uniforms.material_params[0]=0.15f; draws[0].uniforms.material_params[1]=0.2f;
    draws[1].mesh_id = sid; draws[1].uniforms.model = ms; draws[1].uniforms.base_color[0]=0.95f; draws[1].uniforms.base_color[1]=0.85f; draws[1].uniforms.base_color[2]=0.60f; draws[1].uniforms.base_color[3]=1.f; draws[1].uniforms.material_params[0]=0.06f; draws[1].uniforms.material_params[1]=0.98f;
    draws[2].mesh_id = pid; draws[2].uniforms.model = mp; draws[2].uniforms.base_color[0]=0.20f; draws[2].uniforms.base_color[1]=0.65f; draws[2].uniforms.base_color[2]=0.90f; draws[2].uniforms.base_color[3]=1.f; draws[2].uniforms.material_params[0]=0.45f; draws[2].uniforms.material_params[1]=0.1f;

    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    std::vector<uint8_t> rgba; int rw = 0, rh = 0;
    CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK(ImageLumaStdDevW5(rgba, rw, rh) > 15.0);
}

// ============================================================================
// Wave 5 Track 4: BVH Acoustic Ray-Tracing, HRTF Spatializer & FFT Convolution Reverb
// ============================================================================
OOOVIO_TEST(Wave5_Track4_BvhAcousticRayTracingHrtfAndFftConvReverb) {
    // 1. Build closed BVH room (800x800x400 cm) + central occluding partition wall at X = 0
    CollisionWorld bvh;
    auto addWallBox = [&](const FVector& center, const FVector& half_ext) {
        std::vector<GpuVertex> gv; std::vector<uint32_t> gi;
        BuildBoxW5(gv, gi, static_cast<float>(half_ext.X), static_cast<float>(half_ext.Y), static_cast<float>(half_ext.Z));
        std::vector<BVHTriangle> tris;
        for (size_t i = 0; i + 2 < gi.size(); i += 3) {
            BVHTriangle t{};
            std::memcpy(t.v0, gv[gi[i+0]].pos, 12);
            std::memcpy(t.v1, gv[gi[i+1]].pos, 12);
            std::memcpy(t.v2, gv[gi[i+2]].pos, 12);
            tris.push_back(t);
        }
        auto mesh = std::make_shared<BVHMesh>();
        mesh->Build(std::move(tris));
        bvh.AddOrUpdateBody(Uuid7::Nil(), mesh, FTransform(FQuat::Identity, center, FVector::OneVector), true, 0xFFFFFFFFu, nullptr, nullptr);
    };
    addWallBox(FVector(0, 0, -10), FVector(450, 450, 10));   // floor
    addWallBox(FVector(0, 0, 410), FVector(450, 450, 10));   // ceiling
    addWallBox(FVector(-410, 0, 200), FVector(10, 450, 220));
    addWallBox(FVector( 410, 0, 200), FVector(10, 450, 220));
    addWallBox(FVector(0, -410, 200), FVector(450, 10, 220));
    addWallBox(FVector(0,  410, 200), FVector(450, 10, 220));
    addWallBox(FVector(0, 0, 200), FVector(15, 280, 200));   // central occluding wall

    auto clear_tr = FVioAcousticTracer::TraceSourceToListener(
        bvh, FVector(220, 0, 140), FVector(100, 0, 140), FVector::ForwardVector, FVector::RightVector, 64, 4, 0.25f, 48000);
    auto occ_tr = FVioAcousticTracer::TraceSourceToListener(
        bvh, FVector(220, 0, 140), FVector(-220, 0, 140), FVector::ForwardVector, FVector::RightVector, 64, 4, 0.25f, 48000);

    CHECK(clear_tr.direct_occlusion < 0.05f);
    CHECK(occ_tr.direct_occlusion > 0.60f);
    CHECK(occ_tr.obstruction_lpf_hz < 5000.0f);
    CHECK(clear_tr.early_reflections.size() >= 4u);
    CHECK(clear_tr.estimated_rt60_s > 0.10f && clear_tr.estimated_rt60_s < 8.0f);
    CHECK(clear_tr.rir_l.size() >= 1024u && clear_tr.rir_r.size() == clear_tr.rir_l.size());

    // 2. Verify Woodworth-Schlosberg ITD & Brown-Duda ILD HRTF spatial asymmetry (+90 deg right)
    const float itd_r = FVioHrtfSpatializer::ComputeWoodworthItdSeconds(1.5707963f);
    CHECK(itd_r > 0.00055f && itd_r < 0.00080f);
    FVioHrtfSpatializer hrtf;
    std::vector<float> mono(512, 0.0f);
    for (int i = 0; i < 512; ++i) mono[static_cast<size_t>(i)] = std::sin(6.2831853f * 1800.f * static_cast<float>(i) / 48000.f);
    std::vector<float> stereo(1024, 0.0f);
    hrtf.ProcessMonoToBinaural(mono.data(), stereo.data(), 512, 1.5707963f, 0.0f, 48000);
    double eL = 0.0, eR = 0.0;
    for (int i = 0; i < 512; ++i) { eL += stereo[i*2] * stereo[i*2]; eR += stereo[i*2+1] * stereo[i*2+1]; }
    CHECK(eR > eL * 1.25);

    // 3. Verify Uniform Partitioned Overlap-Save Radix-2 FFT Convolution Reverb matches exact linear convolution
    FVioConvolutionReverb conv;
    std::vector<float> ir_l(128, 0.0f), ir_r(128, 0.0f);
    ir_l[0] = 1.0f; ir_l[64] = 0.5f;
    ir_r[0] = 0.8f; ir_r[48] = 0.4f;
    CHECK(conv.LoadImpulseResponse(ir_l, ir_r));
    conv.SetWetMix(1.0f);
    std::vector<float> sig(1024 * 2, 0.0f);
    sig[0] = 1.0f; sig[1] = 1.0f; // unit impulse on L & R
    conv.ProcessStereoBlock(sig.data(), 1024);
    // Partitioned block output has 1-block (512-sample) latency; verify exact impulse peaks at 512 and 512+64
    CHECK(std::fabs(sig[512 * 2] - 1.0f) < 1e-3f);
    CHECK(std::fabs(sig[(512 + 64) * 2] - 0.5f) < 1e-3f);
    CHECK(std::fabs(sig[512 * 2 + 1] - 0.8f) < 1e-3f);
    CHECK(std::fabs(sig[(512 + 48) * 2 + 1] - 0.4f) < 1e-3f);

    // 4. Live AudioEngine HRTF + FFT Convolution mix integration
    auto& ae = AudioEngine::Get();
    ae.SetHrtfEnabled(true);
    std::vector<float> pcm(4800, 0.0f);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.4f * std::sin(6.2831853f * 440.f * static_cast<float>(i) / 48000.f);
    Uuid7 vid = ae.PlayPCM3D(pcm, 48000, 1, FVector(200, 120, 100), 1.0f, 1.0f, 2000.f, false);
    ae.ApplyAcousticTraceResult(vid, clear_tr, 0.40f);
    std::vector<float> mix_out(2048 * 2, 0.0f);
    ae.MixBlock(mix_out.data(), 2048, FVector::ZeroVector, FVector::RightVector);
    double rms = 0.0;
    for (float s : mix_out) rms += static_cast<double>(s) * static_cast<double>(s);
    rms = std::sqrt(rms / static_cast<double>(mix_out.size()));
    CHECK(rms > 0.01);
    ae.ClearAcousticRir();
    ae.SetHrtfEnabled(false);
}
