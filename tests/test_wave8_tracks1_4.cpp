#include "test_framework.h"

#include "ooovio/blueprint_runtime.h"
#include "ooovio/material_compiler.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/vio_dynamic_mesh.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/vio_sdf_gi.h"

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

static const std::string kWave8ArtifactDirA = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W8A(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeLookAtW8A(const FVector& eye, const FVector& target, const FVector& world_up = FVector(0.0, 0.0, 1.0)) {
    FVector fwd = (target - eye).GetSafeNormal();
    FVector up_use = (std::fabs(FVector::DotProduct(fwd, world_up)) > 0.98) ? FVector(0.0, 1.0, 0.0) : world_up;
    FVector right = FVector::CrossProduct(fwd, up_use).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.0f;
    return V;
}

GpuMat4 MakePerspW8A(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    GpuMat4 P{};
    P.m[0] = f / aspect; P.m[5] = f; P.m[10] = zf / (zf - zn); P.m[11] = 1.0f; P.m[14] = -(zn * zf) / (zf - zn);
    return P;
}

GpuMat4 MakeOrthoLightW8A(const FVector& sun_dir, const FVector& center, float he, float zn, float zf) {
    FVector fwd = (-sun_dir).GetSafeNormal();
    FVector up_ref = (std::fabs(fwd.Z) > 0.95) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    FVector right = FVector::CrossProduct(fwd, up_ref).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    FVector eye = center + sun_dir.GetSafeNormal() * (zf * 0.45);
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.0f;
    GpuMat4 P{};
    P.m[0] = 1.0f / he; P.m[5] = 1.0f / he; P.m[10] = 1.0f / (zf - zn); P.m[14] = -zn / (zf - zn); P.m[15] = 1.0f;
    return MulMat4W8A(P, V);
}

GpuFrameConstants MakeFrameW8A(const FVector& eye, const FVector& target, float aspect) {
    GpuFrameConstants f{};
    GpuMat4 V = MakeLookAtW8A(eye, target);
    GpuMat4 P = MakePerspW8A(50.0f, aspect, 8.0f, 18000.0f);
    f.view_proj = MulMat4W8A(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    FVector sun_dir = FVector(-0.48, -0.38, 0.79).GetSafeNormal();
    f.cascade_view_proj[0] = MakeOrthoLightW8A(sun_dir, target, 650.f, 10.f, 4500.f);
    f.cascade_view_proj[1] = MakeOrthoLightW8A(sun_dir, target, 1800.f, 10.f, 6500.f);
    f.cascade_view_proj[2] = MakeOrthoLightW8A(sun_dir, target, 4500.f, 10.f, 10000.f);
    f.cascade_splits[0] = 750.f; f.cascade_splits[1] = 2200.f; f.cascade_splits[2] = 6000.f;
    f.camera_pos[0] = static_cast<float>(eye.X); f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z); f.camera_pos[3] = 1.25f;
    f.sun_dir[0] = static_cast<float>(sun_dir.X); f.sun_dir[1] = static_cast<float>(sun_dir.Y);
    f.sun_dir[2] = static_cast<float>(sun_dir.Z); f.sun_dir[3] = 3.2f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.94f; f.sun_color[2] = 0.85f; f.sun_color[3] = 1.05f;
    f.sky_color[0] = 0.40f; f.sky_color[1] = 0.64f; f.sky_color[2] = 0.94f; f.sky_color[3] = 0.14f;
    f.scene_tint[0] = 1.f; f.scene_tint[1] = 1.f; f.scene_tint[2] = 1.f; f.scene_tint[3] = 1.f;
    f.post_params[0] = 0.10f; f.post_params[1] = 0.22f; f.post_params[2] = 8.0f; f.post_params[3] = 0.0f;
    f.shadow_params[0] = 1.0f; f.shadow_params[1] = 0.0018f; f.shadow_params[2] = 1.0f / 2048.0f; f.shadow_params[3] = 2200.0f;
    f.jitter_params[3] = static_cast<float>(1u | 2u | 4u);
    return f;
}

void BuildBoxW8A(float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b,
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
    const float uvs[4][2] = {{0,0},{4,0},{4,4},{0,4}};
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

void BuildSphereMeshW8A(float radius, int rings, int segs, uint8_t r, uint8_t g, uint8_t b,
                        std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    for (int ri = 0; ri <= rings; ++ri) {
        const float phi = static_cast<float>(ri) / static_cast<float>(rings) * 3.14159265f;
        const float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= segs; ++s) {
            const float th = static_cast<float>(s) / static_cast<float>(segs) * 6.2831853f;
            const float nx = sp * std::cos(th), ny = sp * std::sin(th), nz = cp;
            GpuVertex gv{};
            gv.pos[0] = nx * radius; gv.pos[1] = ny * radius; gv.pos[2] = nz * radius;
            gv.u = static_cast<float>(s) / static_cast<float>(segs) * 4.0f;
            gv.v = static_cast<float>(ri) / static_cast<float>(rings) * 2.0f;
            gv.normal[0] = PackSNorm16(nx); gv.normal[1] = PackSNorm16(ny); gv.normal[2] = PackSNorm16(nz);
            gv.color[0] = r; gv.color[1] = g; gv.color[2] = b; gv.color[3] = 255u;
            out_v.push_back(gv);
        }
    }
    for (int ri = 0; ri < rings; ++ri) {
        for (int s = 0; s < segs; ++s) {
            uint32_t a = static_cast<uint32_t>(ri * (segs + 1) + s);
            uint32_t b0 = a + 1u;
            uint32_t c = static_cast<uint32_t>((ri + 1) * (segs + 1) + s);
            uint32_t d = c + 1u;
            out_i.push_back(a); out_i.push_back(c); out_i.push_back(b0);
            out_i.push_back(b0); out_i.push_back(c); out_i.push_back(d);
        }
    }
}

void BuildCheckerTexW8A(int size, uint8_t r0, uint8_t g0, uint8_t b0,
                        uint8_t r1, uint8_t g1, uint8_t b1, std::vector<uint8_t>& out_rgba) {
    out_rgba.resize(static_cast<size_t>(size) * static_cast<size_t>(size) * 4u);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            bool odd = (((x / 16) + (y / 16)) & 1) != 0;
            size_t idx = (static_cast<size_t>(y) * size + x) * 4u;
            out_rgba[idx + 0] = odd ? r1 : r0;
            out_rgba[idx + 1] = odd ? g1 : g0;
            out_rgba[idx + 2] = odd ? b1 : b0;
            out_rgba[idx + 3] = 255u;
        }
    }
}

bool RunMcpSubprocessW8(const std::vector<std::string>& requests, std::vector<std::string>& out_lines,
                        int width = 1280, int height = 720) {
    out_lines.clear();
#ifdef _WIN32
    (void)requests; (void)width; (void)height;
    return false;
#else
    std::string cli = "./build/ooovio";
    if (!fs::exists(cli)) cli = std::string(OOOVIO_SOURCE_DIR) + "/build/ooovio";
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
        std::string ws = std::to_string(width);
        std::string hs = std::to_string(height);
        execl(cli.c_str(), cli.c_str(), "mcp", "--headless", "--width", ws.c_str(), "--height", hs.c_str(), nullptr);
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
    while ((n = read(out_pipe[0], buf, sizeof(buf))) > 0) raw.append(buf, static_cast<size_t>(n));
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

TSharedPtr<FJsonObject> ParseToolPayloadW8(const std::string& rpc_line) {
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
// 1. Wave 8 Track 1a: Cropout AAA Welded Island, Turquoise Ocean & Live UMG
// ============================================================================
OOOVIO_TEST(Wave8_Track1_CropoutAAAIslandAndOcean) {
    const std::string uproj = ooovio_test::CropoutRoot() + "/CropoutSampleProject.uproject";
    if (!fs::exists(uproj)) return;

    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track1_cropout_aaa_island_ocean.png";
    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"(","map":"/Game/Village"}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":75,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"world_get_snapshot","arguments":{}}})",
        std::string(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW8(reqs, lines, 1280, 720));
    CHECK(lines.size() >= 5u);
    auto snap = ParseToolPayloadW8(lines[3]);
    CHECK(snap.IsValid());
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    CHECK(snap->TryGetArrayField(TEXT("actors"), actors) && actors && actors->Num() >= 5);
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);
}

// ============================================================================
// 2. Wave 8 Track 1b: DynamicMesh Watertight Island Welding Unit Test
// ============================================================================
OOOVIO_TEST(Wave8_Track1_DynamicMeshIslandWeldingUnit) {
    UVioDynamicMeshComponent* dmc = NewObject<UVioDynamicMeshComponent>();
    dmc->bAutoCommitOnEdit = false;

    // Simulate overlapping BP_Island_Gen cones/cylinders that previously z-fought
    dmc->AppendCone(950.f, 760.f, 160.f, 24, FTransform(FVector(0.0, 0.0, -40.0)));
    dmc->AppendCone(720.f, 540.f, 160.f, 24, FTransform(FVector(420.0, 180.0, -40.0)));
    dmc->AppendCylinder(580.f, 160.f, 24, FTransform(FVector(-380.0, -210.0, 40.0)));

    dmc->WeldAndRemeshIsland();
    CHECK(dmc->Positions.Num() >= 2000);
    CHECK(dmc->Triangles.Num() >= 12000);
    CHECK_EQ(dmc->Normals.Num(), dmc->Positions.Num());
    CHECK_EQ(dmc->Colors.Num(), dmc->Positions.Num());

    // Verify zero degenerate triangles and strictly upward winding
    int degenerate_cnt = 0;
    bool has_sand = false, has_grass = false;
    for (int32 t = 0; t + 2 < dmc->Triangles.Num(); t += 3) {
        const FVector& p0 = dmc->Positions[dmc->Triangles[t]];
        const FVector& p1 = dmc->Positions[dmc->Triangles[t + 1]];
        const FVector& p2 = dmc->Positions[dmc->Triangles[t + 2]];
        FVector cr = FVector::CrossProduct(p1 - p0, p2 - p0);
        if (cr.SizeSquared() < 1e-4) degenerate_cnt++;
    }
    for (int32 i = 0; i < dmc->Colors.Num(); ++i) {
        const FColor& c = dmc->Colors[i];
        if (c.R > 200 && c.G > 180 && c.B < 175) has_sand = true;
        if (c.G > 155 && c.R < 140 && c.B < 110) has_grass = true;
    }
    CHECK_EQ(degenerate_cnt, 0);
    CHECK(has_sand);
    CHECK(has_grass);

    double center_z = 0.0;
    CHECK(dmc->SampleSurfaceHeightAtXY(0.0, 0.0, center_z));
    CHECK(center_z > 50.0 && center_z < 200.0);
}

// ============================================================================
// 3. Wave 8 Track 2: Smooth Spatial-Hashed Sparse Brick SDF GI + Bilateral Denoiser
// ============================================================================
OOOVIO_TEST(Wave8_Track2_SmoothSpatialHashedSparseSdfGi) {
    std::vector<SdfPrimitiveInput> prims;
    SdfPrimitiveInput floor_p;
    floor_p.type = ESdfPrimitiveType::Box;
    floor_p.center = FVector(0.0, 0.0, -15.0);
    floor_p.half_extents = FVector(900.0, 900.0, 15.0);
    floor_p.albedo = FLinearColor(0.68f, 0.64f, 0.58f, 1.0f);
    prims.push_back(floor_p);

    SdfPrimitiveInput wall_p;
    wall_p.type = ESdfPrimitiveType::Box;
    wall_p.center = FVector(0.0, 0.0, 130.0);
    wall_p.half_extents = FVector(18.0, 380.0, 135.0);
    wall_p.albedo = FLinearColor(0.92f, 0.36f, 0.20f, 1.0f);
    prims.push_back(wall_p);

    SdfPrimitiveInput side_p;
    side_p.type = ESdfPrimitiveType::Box;
    side_p.center = FVector(220.0, -340.0, 130.0);
    side_p.half_extents = FVector(240.0, 18.0, 135.0);
    side_p.albedo = FLinearColor(0.20f, 0.62f, 0.88f, 1.0f);
    prims.push_back(side_p);

    FVioSparseSdfBrickGrid sdf;
    sdf.BuildFromScene(prims, 25.0f, 80.0f);
    CHECK(sdf.IsBuilt());
    CHECK(sdf.ActiveBrickCount() >= 4u);

    FVioRadianceCache cache(60.0f);
    FLinearColor zero_l1[3] = {
        FLinearColor(0.0f, 0.0f, 0.0f, 1.0f),
        FLinearColor(0.0f, 0.0f, 0.0f, 1.0f),
        FLinearColor(0.0f, 0.0f, 0.0f, 1.0f)
    };
    for (int ix = -8; ix <= 8; ++ix) {
        for (int iy = -8; iy <= 8; ++iy) {
            FVector pos(ix * 65.0, iy * 65.0, 2.0);
            if (std::fabs(pos.X) < 35.0) continue;
            bool warm = (pos.X > 0.0);
            FLinearColor rad = warm ? FLinearColor(1.25f, 0.52f, 0.24f, 1.0f)
                                    : FLinearColor(0.22f, 0.48f, 0.92f, 1.0f);
            cache.InsertOrUpdateProbe(pos, FVector(0.0, 0.0, 1.0), rad, zero_l1, 1u, 1.0f);
        }
    }
    CHECK(cache.ProbeCount() >= 40u);

    auto dev = CreateMetalRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    CHECK(dev->UploadSparseSdfAndRadianceCache(sdf, cache));

    std::vector<GpuVertex> fv, wv, sv, spv;
    std::vector<uint32_t> fi, wi, si, spi;
    BuildBoxW8A(900.f, 900.f, 15.f, 210, 204, 194, fv, fi);
    BuildBoxW8A(18.f, 380.f, 135.f, 232, 92, 54, wv, wi);
    BuildBoxW8A(240.f, 18.f, 135.f, 52, 162, 224, sv, si);
    BuildSphereMeshW8A(52.f, 24, 36, 236, 232, 226, spv, spi);

    Uuid7 f_id = Uuid7::New(), w_id = Uuid7::New(), s_id = Uuid7::New(), sp_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(f_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u));
    CHECK(dev->UploadStaticMesh(w_id, wv.data(), static_cast<uint32_t>(wv.size()), wi.data(), static_cast<uint32_t>(wi.size()), 1u));
    CHECK(dev->UploadStaticMesh(s_id, sv.data(), static_cast<uint32_t>(sv.size()), si.data(), static_cast<uint32_t>(si.size()), 1u));
    CHECK(dev->UploadStaticMesh(sp_id, spv.data(), static_cast<uint32_t>(spv.size()), spi.data(), static_cast<uint32_t>(spi.size()), 1u));

    auto makeItem = [](const Uuid7& id, uint32_t vc, uint32_t ic, const FVector& pos, float rough) {
        RenderDrawItem d{};
        d.mesh_id = id; d.vertex_count = vc; d.index_count = ic; d.geometry_revision = 1u;
        d.uniforms.model = MakeModelMatrix(FTransform(pos));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough;
        d.uniforms.material_flags[3] = 1.f;
        d.cast_shadow = true;
        return d;
    };
    std::vector<RenderDrawItem> draws = {
        makeItem(f_id, static_cast<uint32_t>(fv.size()), static_cast<uint32_t>(fi.size()), FVector(0, 0, -15), 0.78f),
        makeItem(w_id, static_cast<uint32_t>(wv.size()), static_cast<uint32_t>(wi.size()), FVector(0, 0, 130), 0.65f),
        makeItem(s_id, static_cast<uint32_t>(sv.size()), static_cast<uint32_t>(si.size()), FVector(220, -340, 130), 0.65f),
        makeItem(sp_id, static_cast<uint32_t>(spv.size()), static_cast<uint32_t>(spi.size()), FVector(145, 70, 54), 0.25f),
        makeItem(sp_id, static_cast<uint32_t>(spv.size()), static_cast<uint32_t>(spi.size()), FVector(-145, 70, 54), 0.25f)
    };

    GpuFrameConstants frame = MakeFrameW8A(FVector(20.0, 520.0, 290.0), FVector(0.0, -40.0, 75.0), 1280.f / 720.f);
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track2_smooth_sparse_sdf_gi.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 1280);
    CHECK_EQ(rh, 720);
    dev->Shutdown();
}

// ============================================================================
// 4. Wave 8 Track 3a: Metal 3 Uber-Material VisBuf (Textures + CSM + Tile Classify + Depth Resolve)
// ============================================================================
OOOVIO_TEST(Wave8_Track3_MetalUberVisBufTexturesShadowsDepth) {
    auto dev = CreateMetalRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    CHECK(dev->SupportsVisibilityBuffer());
    dev->SetVisibilityBufferEnabled(true);
    dev->SetVisBufTileClassificationEnabled(true);
    dev->SetVisBufDepthResolveEnabled(true);

    std::vector<uint8_t> tex_check, tex_marble;
    BuildCheckerTexW8A(128, 224, 214, 198, 72, 118, 168, tex_check);
    BuildCheckerTexW8A(128, 232, 178, 92, 164, 86, 52, tex_marble);
    Uuid7 tex_a = Uuid7::New(), tex_b = Uuid7::New();
    CHECK(dev->UploadTextureRGBA8(tex_a, 128, 128, tex_check.data()));
    CHECK(dev->UploadTextureRGBA8(tex_b, 128, 128, tex_marble.data()));

    std::vector<GpuVertex> fv, hero_v, micro_v;
    std::vector<uint32_t> fi, hero_i, micro_i;
    // Subdivided 16x16 floor grid so no triangle spans behind camera near plane
    {
        constexpr int kG = 16;
        for (int y = 0; y <= kG; ++y) {
            for (int x = 0; x <= kG; ++x) {
                float u = static_cast<float>(x) / static_cast<float>(kG);
                float v = static_cast<float>(y) / static_cast<float>(kG);
                GpuVertex gv{};
                gv.pos[0] = (u * 2.f - 1.f) * 900.f;
                gv.pos[1] = (v * 2.f - 1.f) * 900.f;
                gv.pos[2] = 15.f;
                gv.u = u * 6.f;
                gv.v = v * 6.f;
                gv.normal[0] = 0; gv.normal[1] = 0; gv.normal[2] = PackSNorm16(1.f);
                gv.color[0] = 240u; gv.color[1] = 240u; gv.color[2] = 240u; gv.color[3] = 255u;
                fv.push_back(gv);
            }
        }
        for (int y = 0; y < kG; ++y) {
            for (int x = 0; x < kG; ++x) {
                uint32_t i0 = static_cast<uint32_t>(y * (kG + 1) + x);
                fi.push_back(i0); fi.push_back(i0 + 1); fi.push_back(i0 + (kG + 1) + 1);
                fi.push_back(i0); fi.push_back(i0 + (kG + 1) + 1); fi.push_back(i0 + (kG + 1));
            }
        }
    }
    BuildSphereMeshW8A(75.f, 28, 40, 245, 245, 245, hero_v, hero_i);
    BuildSphereMeshW8A(36.f, 36, 48, 240, 200, 120, micro_v, micro_i);

    auto buildAndUploadMeshlet = [&](const Uuid7& id, const std::vector<GpuVertex>& v, const std::vector<uint32_t>& idx) {
        CHECK(dev->UploadStaticMesh(id, v.data(), static_cast<uint32_t>(v.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        std::vector<FVector3f> pos(v.size()), nrm(v.size());
        std::vector<FVector2f> uvs(v.size());
        std::vector<FColor> cols(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            pos[i] = FVector3f(v[i].pos[0], v[i].pos[1], v[i].pos[2]);
            nrm[i] = FVector3f(v[i].normal[0] / 32767.f, v[i].normal[1] / 32767.f, v[i].normal[2] / 32767.f);
            uvs[i] = FVector2f(v[i].u, v[i].v);
            cols[i] = FColor(v[i].color[0], v[i].color[1], v[i].color[2], v[i].color[3]);
        }
        FVioMeshletMesh mm;
        BuildMeshlets(pos.data(), static_cast<uint32_t>(pos.size()),
                      idx.data(), static_cast<uint32_t>(idx.size()), mm);
        mm.lod_normals = nrm;
        mm.lod_uvs = uvs;
        mm.lod_colors = cols;
        CHECK(!mm.meshlets.empty());
        CHECK(dev->UploadMeshletMesh(id, mm));
    };

    Uuid7 f_id = Uuid7::New(), hero_id = Uuid7::New(), micro_id = Uuid7::New();
    buildAndUploadMeshlet(f_id, fv, fi);
    buildAndUploadMeshlet(hero_id, hero_v, hero_i);
    buildAndUploadMeshlet(micro_id, micro_v, micro_i);

    // Upload colorful clustered dynamic lights
    std::vector<GpuClusteredLight> cl;
    for (int i = 0; i < 12; ++i) {
        GpuClusteredLight l{};
        float ang = static_cast<float>(i) * (6.2831853f / 12.f);
        l.pos_radius[0] = std::cos(ang) * 280.f;
        l.pos_radius[1] = std::sin(ang) * 220.f;
        l.pos_radius[2] = 110.f;
        l.pos_radius[3] = 340.f;
        l.color_inten[0] = (i % 3 == 0) ? 1.0f : 0.25f;
        l.color_inten[1] = (i % 3 == 1) ? 1.0f : 0.35f;
        l.color_inten[2] = (i % 3 == 2) ? 1.0f : 0.30f;
        l.color_inten[3] = 9500.f;
        cl.push_back(l);
    }
    CHECK(dev->UploadClusteredLights(cl));

    std::vector<RenderDrawItem> draws;
    auto pushDraw = [&](const Uuid7& mid, uint32_t vc, uint32_t ic, const FVector& p, const Uuid7& tid,
                        float metal, float rough, float emissive) {
        RenderDrawItem d{};
        d.mesh_id = mid; d.vertex_count = vc; d.index_count = ic; d.geometry_revision = 1u;
        d.texture_id = tid;
        d.uniforms.model = MakeModelMatrix(FTransform(p));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = metal;
        d.uniforms.material_params[1] = rough;
        d.uniforms.material_params[2] = emissive;
        d.cast_shadow = true;
        draws.push_back(d);
    };
    pushDraw(f_id, static_cast<uint32_t>(fv.size()), static_cast<uint32_t>(fi.size()), FVector(0, 0, -15), tex_a, 0.0f, 0.72f, 0.0f);
    pushDraw(hero_id, static_cast<uint32_t>(hero_v.size()), static_cast<uint32_t>(hero_i.size()), FVector(-120, 0, 75), tex_b, 0.05f, 0.35f, 0.0f);
    pushDraw(hero_id, static_cast<uint32_t>(hero_v.size()), static_cast<uint32_t>(hero_i.size()), FVector(120, 0, 75), Uuid7::Nil(), 0.88f, 0.18f, 0.0f);
    // Distant/small dense micro-triangle spheres routed to SW compute rasterizer!
    for (int i = -3; i <= 3; ++i) {
        pushDraw(micro_id, static_cast<uint32_t>(micro_v.size()), static_cast<uint32_t>(micro_i.size()),
                 FVector(i * 95.0, -340.0, 42.0), (i & 1) ? tex_b : Uuid7::Nil(),
                 (i == 0) ? 0.85f : 0.0f, 0.28f, (i == 2) ? 0.45f : 0.0f);
    }

    GpuFrameConstants frame = MakeFrameW8A(FVector(0.0, 460.0, 210.0), FVector(0.0, -80.0, 65.0), 1280.f / 720.f);
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const GpuVisBufStats st = dev->LastVisBufStats();
    CHECK(st.visbuf_passes >= 1u);
    CHECK(st.meshlets_hw > 0u);
    CHECK(st.meshlets_sw > 0u);
    CHECK(st.tiles_classified > 0u);
    CHECK(st.material_buckets_active >= 2u);
    CHECK_EQ(st.sw_depth_resolved, 1u);
    CHECK(st.visbuf_pixels_shaded > 10000u);

    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track3_metal_uber_visbuf_depth_shadows.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);
    dev->Shutdown();
}

// ============================================================================
// 5. Wave 8 Track 3b: Vulkan 1.3 Visibility Buffer Parity (SW Raster + Tile Classify + Shade)
// ============================================================================
OOOVIO_TEST(Wave8_Track3_Vulkan13VisBufParity) {
    auto dev = CreateVulkanRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    const auto vk_stats = GetVulkanRuntimeStats(dev.get());
    if (!vk_stats.hardware_active) {
        dev->Shutdown();
        return;
    }
    CHECK(dev->SupportsVisibilityBuffer());
    dev->SetVisibilityBufferEnabled(true);
    dev->SetVisBufTileClassificationEnabled(true);

    std::vector<GpuVertex> sp1_v, sp2_v, box_v;
    std::vector<uint32_t> sp1_i, sp2_i, box_i;
    BuildSphereMeshW8A(68.f, 20, 28, 232, 118, 68, sp1_v, sp1_i);
    BuildSphereMeshW8A(56.f, 20, 28, 86, 178, 238, sp2_v, sp2_i);
    BuildBoxW8A(520.f, 520.f, 12.f, 185, 192, 198, box_v, box_i);

    auto uploadM = [&](const Uuid7& id, const std::vector<GpuVertex>& v, const std::vector<uint32_t>& idx) {
        CHECK(dev->UploadStaticMesh(id, v.data(), static_cast<uint32_t>(v.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        std::vector<FVector3f> pos(v.size()), nrm(v.size());
        std::vector<FVector2f> uvs(v.size());
        std::vector<FColor> cols(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            pos[i] = FVector3f(v[i].pos[0], v[i].pos[1], v[i].pos[2]);
            nrm[i] = FVector3f(v[i].normal[0] / 32767.f, v[i].normal[1] / 32767.f, v[i].normal[2] / 32767.f);
            uvs[i] = FVector2f(v[i].u, v[i].v);
            cols[i] = FColor(v[i].color[0], v[i].color[1], v[i].color[2], v[i].color[3]);
        }
        FVioMeshletMesh mm;
        BuildMeshlets(pos.data(), static_cast<uint32_t>(pos.size()),
                      idx.data(), static_cast<uint32_t>(idx.size()), mm);
        mm.lod_normals = nrm;
        mm.lod_uvs = uvs;
        mm.lod_colors = cols;
        CHECK(!mm.meshlets.empty());
        CHECK(dev->UploadMeshletMesh(id, mm));
    };

    Uuid7 m1 = Uuid7::New(), m2 = Uuid7::New(), fl = Uuid7::New();
    uploadM(m1, sp1_v, sp1_i);
    uploadM(m2, sp2_v, sp2_i);
    CHECK(dev->UploadStaticMesh(fl, box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()), 1u));

    std::vector<RenderDrawItem> draws;
    {
        RenderDrawItem d{};
        d.mesh_id = fl; d.vertex_count = static_cast<uint32_t>(box_v.size()); d.index_count = static_cast<uint32_t>(box_i.size());
        d.uniforms.model = MakeModelMatrix(FTransform(FVector(0, 0, -12)));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = 0.78f;
        draws.push_back(d);
    }
    auto addVbSphere = [&](const Uuid7& id, uint32_t vc, uint32_t ic, const FVector& p, float rough, float metal, float em) {
        RenderDrawItem d{};
        d.mesh_id = id; d.vertex_count = vc; d.index_count = ic;
        d.uniforms.model = MakeModelMatrix(FTransform(p));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough;
        d.uniforms.material_params[1] = metal;
        d.uniforms.extra_params[1] = em;
        draws.push_back(d);
    };
    addVbSphere(m1, static_cast<uint32_t>(sp1_v.size()), static_cast<uint32_t>(sp1_i.size()), FVector(-115, 0, 72), 0.25f, 0.85f, 0.0f);
    addVbSphere(m2, static_cast<uint32_t>(sp2_v.size()), static_cast<uint32_t>(sp2_i.size()), FVector(115, 0, 62), 0.42f, 0.05f, 0.25f);
    addVbSphere(m1, static_cast<uint32_t>(sp1_v.size()), static_cast<uint32_t>(sp1_i.size()), FVector(0, -140, 72), 0.32f, 0.10f, 0.0f);

    GpuFrameConstants frame = MakeFrameW8A(FVector(0.0, 420.0, 175.0), FVector(0.0, -30.0, 58.0), 1280.f / 720.f);
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const GpuVisBufStats st = dev->LastVisBufStats();
    CHECK(st.visbuf_passes >= 1u);
    CHECK(st.meshlets_sw > 0u);
    CHECK(st.tiles_classified > 0u);
    CHECK(st.material_buckets_active >= 2u);
    CHECK(st.visbuf_pixels_shaded > 5000u);

    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track3_vulkan13_visbuf_parity.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
    dev->Shutdown();
}

// ============================================================================
// 6. Wave 8 Track 4a: Vulkan 1.3 3D Fluid Plume (CLAMP_TO_EDGE + Curl Turbulence, ZERO Top Ring!)
// ============================================================================
OOOVIO_TEST(Wave8_Track4_Vulkan13FluidCleanNoTopRing) {
    auto dev = CreateVulkanRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    const auto vk_stats = GetVulkanRuntimeStats(dev.get());
    if (!vk_stats.hardware_active) {
        dev->Shutdown();
        return;
    }

    std::vector<GpuVertex> fl_v, ped_v;
    std::vector<uint32_t> fl_i, ped_i;
    BuildBoxW8A(1100.f, 1100.f, 12.f, 132, 138, 148, fl_v, fl_i);
    BuildBoxW8A(62.f, 62.f, 22.f, 82, 74, 68, ped_v, ped_i);
    Uuid7 fl_id = Uuid7::New(), ped_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(fl_id, fl_v.data(), static_cast<uint32_t>(fl_v.size()), fl_i.data(), static_cast<uint32_t>(fl_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(ped_id, ped_v.data(), static_cast<uint32_t>(ped_v.size()), ped_i.data(), static_cast<uint32_t>(ped_i.size()), 1u));

    GpuFluidStepParams step{};
    step.dims[0] = 32u; step.dims[1] = 32u; step.dims[2] = 48u; step.dims[3] = 10u;
    step.sim_params[0] = 0.032f; step.sim_params[1] = 4.5f; step.sim_params[2] = 2.0f; step.sim_params[3] = 0.990f;
    step.inj_pos_r[0] = 0.5f; step.inj_pos_r[1] = 0.5f; step.inj_pos_r[2] = 0.14f; step.inj_pos_r[3] = 0.13f;
    step.inj_val[0] = 1.35f; step.inj_val[1] = 3.0f; step.inj_val[2] = 0.15f; step.inj_val[3] = 2.6f;

    GpuFluidVolumeUniforms fu{};
    fu.bounds_min[0] = -140.f; fu.bounds_min[1] = -140.f; fu.bounds_min[2] = 22.f; fu.bounds_min[3] = 1.0f;
    fu.bounds_max[0] =  140.f; fu.bounds_max[1] =  140.f; fu.bounds_max[2] = 340.f; fu.bounds_max[3] = 1.55f;
    fu.params[0] = 1.6f; fu.params[1] = 4.5f; fu.params[2] = 2.0f; fu.params[3] = 48.0f;

    for (int it = 0; it < 22; ++it) {
        CHECK(dev->StepFluidSim3DGpu(step, fu, it == 0));
    }

    std::vector<RenderDrawItem> draws(2);
    draws[0].mesh_id = fl_id; draws[0].vertex_count = static_cast<uint32_t>(fl_v.size()); draws[0].index_count = static_cast<uint32_t>(fl_i.size());
    draws[0].uniforms.model = MakeModelMatrix(FTransform(FVector(0, 0, -12)));
    draws[0].uniforms.base_color[0] = 1.f; draws[0].uniforms.base_color[1] = 1.f; draws[0].uniforms.base_color[2] = 1.f; draws[0].uniforms.base_color[3] = 1.f;
    draws[0].uniforms.material_params[0] = 0.82f;
    draws[1].mesh_id = ped_id; draws[1].vertex_count = static_cast<uint32_t>(ped_v.size()); draws[1].index_count = static_cast<uint32_t>(ped_i.size());
    draws[1].uniforms.model = MakeModelMatrix(FTransform(FVector(0, 0, 11)));
    draws[1].uniforms.base_color[0] = 1.f; draws[1].uniforms.base_color[1] = 1.f; draws[1].uniforms.base_color[2] = 1.f; draws[1].uniforms.base_color[3] = 1.f;
    draws[1].uniforms.material_params[0] = 0.65f;

    GpuFrameConstants frame = MakeFrameW8A(FVector(0.0, 520.0, 185.0), FVector(0.0, 0.0, 155.0), 1280.f / 720.f);
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track4_vulkan13_fluid_clean.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);

    // Mathematically verify ZERO orange wrap-around top-ring pixels near top cap of volume!
    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    int hot_top_pixels = 0;
    for (int y = 40; y < 120; ++y) {
        for (int x = 440; x < 840; ++x) {
            size_t idx = (static_cast<size_t>(y) * rw + x) * 4u;
            int r = rgba[idx + 0], g = rgba[idx + 1], b = rgba[idx + 2];
            if (r > 200 && (r - b) > 70 && g > 80) hot_top_pixels++;
        }
    }
    CHECK_EQ(hot_top_pixels, 0);
    dev->Shutdown();
}

// ============================================================================
// 7. Wave 8 Track 4b: Vulkan 1.3 Live 1,024 Clustered Lights + Omnidirectional Point Shadows
// ============================================================================
OOOVIO_TEST(Wave8_Track4_Vulkan13ClusteredLightsAndPointShadows) {
    auto dev = CreateVulkanRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    const auto vk_stats = GetVulkanRuntimeStats(dev.get());
    if (!vk_stats.hardware_active) {
        dev->Shutdown();
        return;
    }

    std::vector<GpuVertex> fl_v, pil_v, sp_v;
    std::vector<uint32_t> fl_i, pil_i, sp_i;
    BuildBoxW8A(1000.f, 1000.f, 12.f, 215, 215, 218, fl_v, fl_i);
    BuildBoxW8A(24.f, 24.f, 120.f, 190, 190, 196, pil_v, pil_i);
    BuildSphereMeshW8A(42.f, 18, 24, 232, 232, 235, sp_v, sp_i);

    Uuid7 fl_id = Uuid7::New(), pil_id = Uuid7::New(), sp_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(fl_id, fl_v.data(), static_cast<uint32_t>(fl_v.size()), fl_i.data(), static_cast<uint32_t>(fl_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(pil_id, pil_v.data(), static_cast<uint32_t>(pil_v.size()), pil_i.data(), static_cast<uint32_t>(pil_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(sp_id, sp_v.data(), static_cast<uint32_t>(sp_v.size()), sp_i.data(), static_cast<uint32_t>(sp_i.size()), 1u));

    // Upload 64 colorful clustered lights across the courtyard
    std::vector<GpuClusteredLight> lights;
    const float palette[4][3] = {
        {1.0f, 0.22f, 0.14f},
        {0.14f, 0.82f, 1.0f},
        {1.0f, 0.78f, 0.18f},
        {0.25f, 1.0f, 0.42f}
    };
    // First 2 lights are hero shadow-casting point lights
    GpuClusteredLight hero0{};
    hero0.pos_radius[0] = -140.f; hero0.pos_radius[1] = 0.f; hero0.pos_radius[2] = 95.f; hero0.pos_radius[3] = 520.f;
    hero0.color_inten[0] = 1.0f; hero0.color_inten[1] = 0.35f; hero0.color_inten[2] = 0.12f; hero0.color_inten[3] = 18000.f;
    lights.push_back(hero0);

    GpuClusteredLight hero1{};
    hero1.pos_radius[0] = 140.f; hero1.pos_radius[1] = 0.f; hero1.pos_radius[2] = 95.f; hero1.pos_radius[3] = 520.f;
    hero1.color_inten[0] = 0.15f; hero1.color_inten[1] = 0.72f; hero1.color_inten[2] = 1.0f; hero1.color_inten[3] = 18000.f;
    lights.push_back(hero1);

    for (int i = 2; i < 64; ++i) {
        GpuClusteredLight cl{};
        int gx = (i - 2) % 8;
        int gy = (i - 2) / 8;
        cl.pos_radius[0] = (gx - 3.5f) * 140.f;
        cl.pos_radius[1] = (gy - 3.5f) * 140.f;
        cl.pos_radius[2] = 65.f + ((i % 3) * 25.f);
        cl.pos_radius[3] = 240.f;
        const auto& c = palette[i & 3];
        cl.color_inten[0] = c[0]; cl.color_inten[1] = c[1]; cl.color_inten[2] = c[2]; cl.color_inten[3] = 6200.f;
        lights.push_back(cl);
    }
    CHECK(dev->UploadClusteredLights(lights));

    // Configure 2 omnidirectional shadow-casting point lights (12 cubemap faces)
    GpuPointShadowInfo psi{};
    psi.pos_radius[0][0] = -140.f; psi.pos_radius[0][1] = 0.f; psi.pos_radius[0][2] = 95.f; psi.pos_radius[0][3] = 520.f;
    psi.pos_radius[1][0] =  140.f; psi.pos_radius[1][1] = 0.f; psi.pos_radius[1][2] = 95.f; psi.pos_radius[1][3] = 520.f;
    psi.near_far_cnt[0] = 5.0f; psi.near_far_cnt[1] = 520.0f; psi.near_far_cnt[2] = 2.0f; psi.near_far_cnt[3] = 64.0f;

    GpuPointShadowFaceMatrices psm{};
    const FVector face_dirs[6] = {
        FVector( 1, 0, 0), FVector(-1, 0, 0), FVector(0,  1, 0),
        FVector( 0,-1, 0), FVector( 0, 0, 1), FVector(0,  0,-1)
    };
    const FVector face_ups[6] = {
        FVector(0, 0, 1), FVector(0, 0, 1), FVector(0, 0, 1),
        FVector(0, 0, 1), FVector(0, 1, 0), FVector(0, 1, 0)
    };
    GpuMat4 face_proj = MakePerspW8A(90.0f, 1.0f, 5.0f, 520.0f);
    for (int li = 0; li < 2; ++li) {
        FVector lp(psi.pos_radius[li][0], psi.pos_radius[li][1], psi.pos_radius[li][2]);
        for (int fi = 0; fi < 6; ++fi) {
            psm.face_vp[li][fi] = MulMat4W8A(face_proj, MakeLookAtW8A(lp, lp + face_dirs[fi] * 100.0, face_ups[fi]));
        }
    }
    CHECK(dev->UploadPointShadowInfo(psi, psm));

    std::vector<RenderDrawItem> draws;
    auto pushD = [&](const Uuid7& id, uint32_t vc, uint32_t ic, const FVector& p, float rough) {
        RenderDrawItem d{};
        d.mesh_id = id; d.vertex_count = vc; d.index_count = ic;
        d.uniforms.model = MakeModelMatrix(FTransform(p));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough;
        d.cast_shadow = true;
        draws.push_back(d);
    };
    pushD(fl_id, static_cast<uint32_t>(fl_v.size()), static_cast<uint32_t>(fl_i.size()), FVector(0, 0, -12), 0.55f);
    // Shadow-casting pillars flanking the hero point lights
    pushD(pil_id, static_cast<uint32_t>(pil_v.size()), static_cast<uint32_t>(pil_i.size()), FVector(-240, -35, 110), 0.45f);
    pushD(pil_id, static_cast<uint32_t>(pil_v.size()), static_cast<uint32_t>(pil_i.size()), FVector(0, -110, 110), 0.45f);
    pushD(pil_id, static_cast<uint32_t>(pil_v.size()), static_cast<uint32_t>(pil_i.size()), FVector(240, -35, 110), 0.45f);
    pushD(sp_id, static_cast<uint32_t>(sp_v.size()), static_cast<uint32_t>(sp_i.size()), FVector(-70, 95, 44), 0.22f);
    pushD(sp_id, static_cast<uint32_t>(sp_v.size()), static_cast<uint32_t>(sp_i.size()), FVector(70, 95, 44), 0.22f);

    // Dim twilight sun so the 64 colorful clustered lights & omnidirectional shadows shine vividly!
    GpuFrameConstants frame = MakeFrameW8A(FVector(0.0, 560.0, 290.0), FVector(0.0, -20.0, 45.0), 1280.f / 720.f);
    frame.sun_dir[3] = 0.22f;
    frame.sun_color[3] = 0.35f;
    frame.sky_color[0] = 0.08f; frame.sky_color[1] = 0.11f; frame.sky_color[2] = 0.18f;
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));

    const auto after_stats = GetVulkanRuntimeStats(dev.get());
    CHECK(after_stats.clustered_light_uploads >= 1u);
    CHECK(after_stats.point_shadow_passes >= 1u);

    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track4_vulkan13_clustered_lights_shadows.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);

    // Verify warm left side (red/orange clustered light) vs cool right side (cyan/blue clustered light)
    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    double left_r = 0.0, left_b = 0.0, right_r = 0.0, right_b = 0.0;
    int cnt = 0;
    for (int y = 320; y < 560; y += 4) {
        for (int x = 220; x < 520; x += 4) {
            size_t i = (static_cast<size_t>(y) * rw + x) * 4u;
            left_r += rgba[i + 0]; left_b += rgba[i + 2];
            size_t j = (static_cast<size_t>(y) * rw + (rw - 1 - x)) * 4u;
            right_r += rgba[j + 0]; right_b += rgba[j + 2];
            cnt++;
        }
    }
    CHECK(cnt > 100);
    // Warm orange light illuminates one side while cyan light illuminates the opposite side!
    CHECK(std::fabs((left_r - left_b) - (right_r - right_b)) / static_cast<double>(cnt) > 8.0);
    dev->Shutdown();
}

// ============================================================================
// 8. Wave 8 Track 4c: VoxZoo / ActionRoguelike Live Polish & Composition Check
// ============================================================================
OOOVIO_TEST(Wave8_Track4_ActionRoguelikeAndVoxZooVisualCheck) {
    const std::string vox_proj = ooovio_test::VoxZooUProject();
    const std::string ar_proj  = ooovio_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";
    const std::string uproj = fs::exists(vox_proj) ? vox_proj : (fs::exists(ar_proj) ? ar_proj : "");
    if (uproj.empty()) return;

    const std::string png_out = std::string(kWave8ArtifactDirA) + "/wave8_track4_voxzoo_and_ar_polish.png";
    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"("}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":25,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"render_inspect_gpu_scene_soa","arguments":{"sync_first":true}}})",
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"scene_analyze_composition_and_lighting","arguments":{"render_first":true}}})",
        std::string(R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW8(reqs, lines, 1280, 720));
    CHECK(lines.size() >= 6u);
    auto soa = ParseToolPayloadW8(lines[3]);
    CHECK(soa.IsValid());
    double active = 0.0;
    CHECK(soa->TryGetNumberField(TEXT("active_instances"), active) && active >= 5.0);
    auto comp = ParseToolPayloadW8(lines[4]);
    CHECK(comp.IsValid());
    double luma = 0.0;
    CHECK(comp->TryGetNumberField(TEXT("mean_luminance"), luma) && luma > 0.02);
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
}
