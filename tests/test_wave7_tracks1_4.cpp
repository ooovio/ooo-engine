#include "test_framework.h"

#include "ooovio/blueprint_runtime.h"
#include "ooovio/material_compiler.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/vio_sdf_gi.h"

#include "ue/Dom/JsonObject.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/CharacterMovementComponent.h"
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

static const std::string kWave7ArtifactDirA = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W7A(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeLookAtW7A(const FVector& eye, const FVector& target, const FVector& world_up = FVector(0.0, 0.0, 1.0)) {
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

GpuMat4 MakePerspW7A(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    GpuMat4 P{};
    P.m[0] = f / aspect; P.m[5] = f; P.m[10] = zf / (zf - zn); P.m[11] = 1.0f; P.m[14] = -(zn * zf) / (zf - zn);
    return P;
}

GpuMat4 MakeOrthoLightW7A(const FVector& sun_dir, const FVector& center, float he, float zn, float zf) {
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
    return MulMat4W7A(P, V);
}

GpuFrameConstants MakeFrameW7A(const FVector& eye, const FVector& target, float aspect) {
    GpuFrameConstants f{};
    GpuMat4 V = MakeLookAtW7A(eye, target);
    GpuMat4 P = MakePerspW7A(50.0f, aspect, 8.0f, 18000.0f);
    f.view_proj = MulMat4W7A(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    FVector sun_dir = FVector(-0.48, -0.38, 0.79).GetSafeNormal();
    f.cascade_view_proj[0] = MakeOrthoLightW7A(sun_dir, target, 650.f, 10.f, 4500.f);
    f.cascade_view_proj[1] = MakeOrthoLightW7A(sun_dir, target, 1800.f, 10.f, 6500.f);
    f.cascade_view_proj[2] = MakeOrthoLightW7A(sun_dir, target, 4500.f, 10.f, 10000.f);
    f.cascade_splits[0] = 750.f; f.cascade_splits[1] = 2200.f; f.cascade_splits[2] = 6000.f;
    f.camera_pos[0] = static_cast<float>(eye.X); f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z); f.camera_pos[3] = 1.0f;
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

void BuildBoxW7A(float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b,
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

void BuildSphereMeshW7A(float radius, int rings, int segs, uint8_t r, uint8_t g, uint8_t b,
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
            gv.u = static_cast<float>(s) / static_cast<float>(segs);
            gv.v = static_cast<float>(ri) / static_cast<float>(rings);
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

bool RunMcpSubprocessW7(const std::vector<std::string>& requests, std::vector<std::string>& out_lines,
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

TSharedPtr<FJsonObject> ParseToolPayloadW7(const std::string& rpc_line) {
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
// 1. Wave 7 Track 1a: Cropout Stylized Terrain/Water Materials & Live Villagers
// ============================================================================
OOOVIO_TEST(Wave7_Track1_CropoutStylizedVillageAndVillagers) {
    // 1. Verify new stylized material expressions compile to valid Metal 3 & Vulkan GLSL
    CHECK(MapUE5MaterialExpressionClass("MaterialExpressionDistanceToNearestSurface") == EMaterialExprKind::DistanceToNearestSurface);
    CHECK(MapUE5MaterialExpressionClass("MaterialExpressionSmoothStep") == EMaterialExprKind::SmoothStep);
    CHECK(MapUE5MaterialExpressionClass("MaterialExpressionHeightLerp") == EMaterialExprKind::HeightLerp);
    CHECK(MapUE5MaterialExpressionClass("MaterialExpressionPixelDepth") == EMaterialExprKind::PixelDepth);

    UMaterialGraph water_graph;
    water_graph.name = "M_Water_Wave7Test";
    FMaterialExprNode n_dist;
    n_dist.kind = EMaterialExprKind::DistanceToNearestSurface;
    auto id_dist = water_graph.AddNode(n_dist);

    FMaterialExprNode n_foam;
    n_foam.kind = EMaterialExprKind::SmoothStep;
    n_foam.input_a = id_dist;
    n_foam.const_a = 0.0f;
    n_foam.const_b = 180.0f;
    auto id_foam = water_graph.AddNode(n_foam);

    FMaterialExprNode n_pdepth;
    n_pdepth.kind = EMaterialExprKind::PixelDepth;
    auto id_pdepth = water_graph.AddNode(n_pdepth);

    FMaterialExprNode n_hl;
    n_hl.kind = EMaterialExprKind::HeightLerp;
    n_hl.const_a = 0.08f;
    n_hl.const_b = 0.92f;
    n_hl.input_c = id_foam;
    n_hl.input_d = id_pdepth;
    auto id_hl = water_graph.AddNode(n_hl);
    water_graph.BaseColor = id_hl;

    auto msl = CompileMaterialGraphFullPbrMsl(water_graph);
    auto glsl = CompileMaterialGraph(water_graph, EShaderTargetLang::VulkanGLSL);
    CHECK(msl.ok && msl.source.find("VioDistanceToNearestSurface") != std::string::npos);
    CHECK(glsl.ok && glsl.source.find("VioDistanceToNearestSurface") != std::string::npos);

    // Live-compile generated MSL into a real Metal 3 PSO!
    {
        auto dev = CreateMetalRHIDevice();
        CHECK(dev && dev->Initialize(320, 180, true, nullptr));
        CHECK(dev->CompileCustomMaterialShader(water_graph.graph_id, msl.source, false));
        dev->Shutdown();
    }

    // 2. Verify live Cropout Villager Harvest + Deposit + Construction runtime
    {
        UWorld* world = NewObject<UWorld>();
        AActor* gm = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        gm->NamePrivate = FName("BP_GM_C_0");
        VioScriptVM::Get().SetDynamicProperty(gm->ObjectId, "Wood", FVioScriptValue::MakeInt(0));

        AActor* tc = world->SpawnActor<AActor>(FVector(0.0, 0.0, 0.0), FRotator::ZeroRotator);
        tc->NamePrivate = FName("BPC_TownCenter_C_0");

        AActor* tree = world->SpawnActor<AActor>(FVector(160.0, 0.0, 0.0), FRotator::ZeroRotator);
        tree->NamePrivate = FName("BP_Tree_C_0");
        VioScriptVM::Get().SetDynamicProperty(tree->ObjectId, "ResourceAmount", FVioScriptValue::MakeInt(100));
        VioScriptVM::Get().SetDynamicProperty(tree->ObjectId, "ResourceType", FVioScriptValue::MakeString("Wood"));

        AActor* house = world->SpawnActor<AActor>(FVector(-120.0, 0.0, 0.0), FRotator::ZeroRotator);
        house->NamePrivate = FName("BPC_House_C_0");
        VioScriptVM::Get().SetDynamicProperty(house->ObjectId, "BuildProgress", FVioScriptValue::MakeDouble(0.0));

        ACharacter* vil_harv = world->SpawnActor<ACharacter>(FVector(40.0, 0.0, 0.0), FRotator::ZeroRotator);
        vil_harv->NamePrivate = FName("BP_Villager_C_0");
        VioScriptVM::Get().SetDynamicProperty(vil_harv->ObjectId, "TargetResource", FVioScriptValue::MakeObject(tree));

        ACharacter* vil_bld = world->SpawnActor<ACharacter>(FVector(-40.0, 0.0, 0.0), FRotator::ZeroRotator);
        vil_bld->NamePrivate = FName("BP_Villager_C_1");
        VioScriptVM::Get().SetDynamicProperty(vil_bld->ObjectId, "TargetBuilding", FVioScriptValue::MakeObject(house));

        for (int t = 0; t < 270; ++t) {
            TickWorldBlueprintRuntimes(world, 1.0f / 30.0f);
        }
        FVioScriptValue wood_val, bprog_val;
        CHECK(VioScriptVM::Get().GetDynamicProperty(gm->ObjectId, "Wood", wood_val) && wood_val.AsInt() >= 10);
        CHECK(VioScriptVM::Get().GetDynamicProperty(house->ObjectId, "BuildProgress", bprog_val) && bprog_val.AsDouble() >= 0.95);
    }

    // 3. Load real Cropout /Game/Village & render 1280x720 stylized showcase PNG
    const std::string uproj = ooovio_test::CropoutRoot() + "/CropoutSampleProject.uproject";
    if (!fs::exists(uproj)) return;
    const std::string png_out = std::string(kWave7ArtifactDirA) + "/wave7_track1_cropout_stylized_village.png";
    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"(","map":"/Game/Village"}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":60,"dt":0.0166667}}})",
        std::string(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW7(reqs, lines, 1280, 720));
    CHECK(lines.size() >= 4u);
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);
}

// ============================================================================
// 2. Wave 7 Track 1b: ActionRoguelike Full Live Combat Loop + 1280x720 PNG
// ============================================================================
OOOVIO_TEST(Wave7_Track1_ActionRoguelikeFullCombatLoop) {
    const std::string uproj = ooovio_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";
    if (!fs::exists(uproj)) return;

    const std::string png_out = std::string(kWave7ArtifactDirA) + "/wave7_track1_ar_full_combat_loop.png";
    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"(","map":"/Game/ActionRoguelike/Maps/TestLevel"}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":30,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"input_inject","arguments":{"key_tap":"LeftMouseButton","steps":25,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":35,"dt":0.0166667}}})",
        R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"world_get_snapshot","arguments":{}}})",
        std::string(R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW7(reqs, lines, 1280, 720));
    CHECK(lines.size() >= 7u);
    auto snap = ParseToolPayloadW7(lines[5]);
    CHECK(snap.IsValid());
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    CHECK(snap->TryGetArrayField(TEXT("actors"), actors) && actors && actors->Num() >= 10);
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
}

// ============================================================================
// 3. Wave 7 Track 1c: VoxZoo Live MCP Tour & Hardware H.264 MP4 Capture
// ============================================================================
OOOVIO_TEST(Wave7_Track1_VoxZooLiveMcpTourAndVideo) {
    const std::string uproj = ooovio_test::VoxZooUProject();
    if (!fs::exists(uproj)) return;

    const std::string png_out = std::string(kWave7ArtifactDirA) + "/wave7_track1_voxzoo_tour_mcp.png";
    const std::string mp4_tmp = "/tmp/ooovio_w7_voxzoo_tour.mp4";
    std::error_code ec;
    fs::remove(mp4_tmp, ec);

    std::vector<std::string> reqs = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
        std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") + uproj + R"("}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_tick","arguments":{"steps":30,"dt":0.0166667}}})",
        std::string(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"playtest_record_video","arguments":{"output_path":")") + mp4_tmp + R"(","steps":12,"fps":24}}})",
        std::string(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") + png_out + R"("}}})"
    };
    std::vector<std::string> lines;
    CHECK(RunMcpSubprocessW7(reqs, lines, 1280, 720));
    CHECK(lines.size() >= 5u);

    auto vid = ParseToolPayloadW7(lines[3]);
    CHECK(vid.IsValid());
    double vbytes = 0.0;
    CHECK(vid->TryGetNumberField(TEXT("bytes"), vbytes) && vbytes > 4096.0);
    CHECK(fs::exists(mp4_tmp) && fs::file_size(mp4_tmp) > 4096u);
    fs::remove(mp4_tmp, ec);

    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
}

// ============================================================================
// 4. Wave 7 Track 2: GPU-Resident Sparse 3D Brick SDF & World-Space Radiance Cache
// ============================================================================
OOOVIO_TEST(Wave7_Track2_GpuSparseSdfAndRadianceCache) {
    std::vector<SdfPrimitiveInput> prims;
    SdfPrimitiveInput floor_p;
    floor_p.type = ESdfPrimitiveType::Box;
    floor_p.center = FVector(0.0, 0.0, -15.0);
    floor_p.half_extents = FVector(900.0, 900.0, 15.0);
    floor_p.albedo = FLinearColor(0.65f, 0.60f, 0.54f, 1.0f);
    prims.push_back(floor_p);

    // Thin dividing wall at X = 0 separating warm sunlit courtyard (+X) from cool shadowed bunker (-X)
    SdfPrimitiveInput wall_p;
    wall_p.type = ESdfPrimitiveType::Box;
    wall_p.center = FVector(0.0, 0.0, 130.0);
    wall_p.half_extents = FVector(16.0, 380.0, 135.0);
    wall_p.albedo = FLinearColor(0.86f, 0.42f, 0.24f, 1.0f);
    prims.push_back(wall_p);

    SdfPrimitiveInput roof_p;
    roof_p.type = ESdfPrimitiveType::Box;
    roof_p.center = FVector(-220.0, 0.0, 260.0);
    roof_p.half_extents = FVector(230.0, 380.0, 16.0);
    roof_p.albedo = FLinearColor(0.22f, 0.26f, 0.34f, 1.0f);
    prims.push_back(roof_p);

    // Distant landmark so sparse grid covers ~90m with huge memory compression
    SdfPrimitiveInput far_p;
    far_p.type = ESdfPrimitiveType::Sphere;
    far_p.center = FVector(4200.0, 4200.0, 900.0);
    far_p.half_extents = FVector(90.0, 90.0, 90.0);
    prims.push_back(far_p);

    FVioSparseSdfBrickGrid sdf;
    sdf.BuildFromScene(prims, 25.0f, 150.0f);
    CHECK(sdf.IsBuilt());
    CHECK(sdf.ActiveBrickCount() > 10u);
    CHECK(sdf.CompressionRatio() >= 10.0f);

    FVioRadianceCache rc(85.0f);
    FLinearColor warm_l1[3] = {FLinearColor(0.8f, 0.4f, 0.1f, 1), FLinearColor(0,0,0,1), FLinearColor(0.5f, 0.3f, 0.1f, 1)};
    FLinearColor cool_l1[3] = {FLinearColor(0.02f, 0.05f, 0.12f, 1), FLinearColor(0,0,0,1), FLinearColor(0.02f, 0.04f, 0.1f, 1)};
    for (int iy = -2; iy <= 2; ++iy) {
        // Warm bounce probes on +X sunlit courtyard side
        rc.InsertOrUpdateProbe(FVector(55.0, iy * 80.0, 90.0), FVector(1.0, 0.0, 0.0),
                               FLinearColor(2.2f, 1.15f, 0.42f, 1.0f), warm_l1, 1u, 1.0f);
        rc.InsertOrUpdateProbe(FVector(135.0, iy * 80.0, 20.0), FVector(0.0, 0.0, 1.0),
                               FLinearColor(2.0f, 1.10f, 0.42f, 1.0f), warm_l1, 1u, 1.0f);
        rc.InsertOrUpdateProbe(FVector(145.0, iy * 80.0 - 40.0, 80.0), FVector(0.0, -1.0, 0.2).GetSafeNormal(),
                               FLinearColor(2.1f, 1.12f, 0.40f, 1.0f), warm_l1, 1u, 1.0f);
        // Dark cool probes on -X shadowed bunker side
        rc.InsertOrUpdateProbe(FVector(-55.0, iy * 80.0, 90.0), FVector(-1.0, 0.0, 0.0),
                               FLinearColor(0.04f, 0.08f, 0.18f, 1.0f), cool_l1, 1u, 1.0f);
        rc.InsertOrUpdateProbe(FVector(-140.0, iy * 80.0, 20.0), FVector(0.0, 0.0, 1.0),
                               FLinearColor(0.04f, 0.07f, 0.16f, 1.0f), cool_l1, 1u, 1.0f);
        rc.InsertOrUpdateProbe(FVector(-145.0, iy * 80.0 - 40.0, 80.0), FVector(0.0, -1.0, 0.2).GetSafeNormal(),
                               FLinearColor(0.04f, 0.08f, 0.18f, 1.0f), cool_l1, 1u, 1.0f);
    }
    FLinearColor q_lit = rc.QueryIrradiance(FVector(58.0, 0.0, 90.0), FVector(1.0, 0.0, 0.0), &sdf);
    FLinearColor q_dark = rc.QueryIrradiance(FVector(-58.0, 0.0, 90.0), FVector(-1.0, 0.0, 0.0), &sdf);
    CHECK(q_lit.R > 1.5f);
    CHECK(q_dark.R < 0.15f);

    // Upload to BOTH Metal 3 AND Vulkan 1.3!
    auto vk = CreateVulkanRHIDevice();
    if (vk && vk->Initialize(320, 180, true, nullptr)) {
        CHECK(vk->UploadSparseSdfAndRadianceCache(sdf, rc));
        CHECK(GetVulkanRuntimeStats(vk.get()).sparse_sdf_uploads >= 1u);
        vk->Shutdown();
    }

    auto dev = CreateMetalRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    CHECK(dev->UploadSparseSdfAndRadianceCache(sdf, rc));

    std::vector<GpuVertex> fl_v, wl_v, rf_v, sp_v;
    std::vector<uint32_t> fl_i, wl_i, rf_i, sp_i;
    BuildBoxW7A(700.f, 700.f, 15.f, 196, 192, 186, fl_v, fl_i);
    BuildBoxW7A(16.f, 360.f, 135.f, 235, 118, 68, wl_v, wl_i);
    BuildBoxW7A(220.f, 360.f, 16.f, 82, 92, 112, rf_v, rf_i);
    BuildSphereMeshW7A(62.f, 24, 36, 238, 238, 242, sp_v, sp_i);

    const Uuid7 m_fl = Uuid7::New(), m_wl = Uuid7::New(), m_rf = Uuid7::New(), m_sp = Uuid7::New();
    CHECK(dev->UploadStaticMesh(m_fl, fl_v.data(), static_cast<uint32_t>(fl_v.size()), fl_i.data(), static_cast<uint32_t>(fl_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_wl, wl_v.data(), static_cast<uint32_t>(wl_v.size()), wl_i.data(), static_cast<uint32_t>(wl_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_rf, rf_v.data(), static_cast<uint32_t>(rf_v.size()), rf_i.data(), static_cast<uint32_t>(rf_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_sp, sp_v.data(), static_cast<uint32_t>(sp_v.size()), sp_i.data(), static_cast<uint32_t>(sp_i.size()), 1));

    GpuFrameConstants frame = MakeFrameW7A(FVector(45.0, -560.0, 235.0), FVector(0.0, 20.0, 95.0), 1280.0f / 720.0f);
    std::vector<RenderDrawItem> draws;
    auto pushD = [&](Uuid7 mid, const FVector& pos, float rough, float metal) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.uniforms.model = MakeModelMatrix(FTransform(FQuat::Identity, pos, FVector::OneVector));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = metal;
        d.uniforms.material_flags[3] = 1.0f;
        d.bound_origin[0] = static_cast<float>(pos.X); d.bound_origin[1] = static_cast<float>(pos.Y); d.bound_origin[2] = static_cast<float>(pos.Z);
        d.bound_radius = 650.f;
        draws.push_back(d);
    };
    pushD(m_fl, FVector(0.0, 0.0, -15.0), 0.72f, 0.05f);
    pushD(m_wl, FVector(0.0, 0.0, 130.0), 0.58f, 0.04f);
    pushD(m_rf, FVector(-220.0, 0.0, 260.0), 0.65f, 0.08f);
    pushD(m_sp, FVector(145.0, 20.0, 62.0), 0.35f, 0.08f);   // sunlit courtyard side (warm terracotta bounce)
    pushD(m_sp, FVector(-145.0, 20.0, 62.0), 0.35f, 0.08f);  // shadowed bunker side (cool ambient, zero leak)

    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave7ArtifactDirA) + "/wave7_track2_gpu_sparse_sdf_radiance_cache.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
    dev->Shutdown();
}

// ============================================================================
// 5. Wave 7 Track 3: Hardware Visibility Buffer & Compute Micro-Triangle Rasterizer
// ============================================================================
OOOVIO_TEST(Wave7_Track3_VisibilityBufferHwSwMicroTris) {
    auto dev = CreateMetalRHIDevice();
    CHECK(dev && dev->Initialize(1280, 720, true, nullptr));
    CHECK(dev->SupportsVisibilityBuffer());
    dev->SetVisibilityBufferEnabled(true);
    CHECK(dev->IsVisibilityBufferEnabled());

    // Build a dense 36x56 sphere (~4,032 tris) partitioned into VioMeshlets!
    std::vector<GpuVertex> sp_v, fl_v;
    std::vector<uint32_t> sp_i, fl_i;
    BuildSphereMeshW7A(75.f, 36, 56, 245, 245, 250, sp_v, sp_i);
    BuildBoxW7A(1400.f, 1400.f, 10.f, 92, 98, 112, fl_v, fl_i);

    std::vector<FVector3f> pos_f(sp_v.size()), nrm_f(sp_v.size());
    std::vector<FVector2f> uv_f(sp_v.size());
    std::vector<FColor> col_f(sp_v.size());
    for (size_t i = 0; i < sp_v.size(); ++i) {
        pos_f[i] = FVector3f(sp_v[i].pos[0], sp_v[i].pos[1], sp_v[i].pos[2]);
        nrm_f[i] = FVector3f(sp_v[i].normal[0] / 32767.f, sp_v[i].normal[1] / 32767.f, sp_v[i].normal[2] / 32767.f);
        uv_f[i]  = FVector2f(sp_v[i].u, sp_v[i].v);
        col_f[i] = FColor(sp_v[i].color[0], sp_v[i].color[1], sp_v[i].color[2], 255);
    }
    FVioMeshletMesh mm;
    BuildMeshletLodHierarchy(pos_f.data(), nrm_f.data(), uv_f.data(), static_cast<uint32_t>(pos_f.size()),
                             sp_i.data(), static_cast<uint32_t>(sp_i.size()), mm, 1u, col_f.data());
    CHECK(mm.meshlets.size() >= 30u);

    const Uuid7 m_hero = Uuid7::New(), m_floor = Uuid7::New();
    CHECK(dev->UploadStaticMesh(m_floor, fl_v.data(), static_cast<uint32_t>(fl_v.size()), fl_i.data(), static_cast<uint32_t>(fl_i.size()), 1));
    CHECK(dev->UploadMeshletMesh(m_hero, mm));

    GpuFrameConstants frame = MakeFrameW7A(FVector(0.0, -480.0, 220.0), FVector(0.0, 180.0, 95.0), 1280.0f / 720.0f);
    std::vector<RenderDrawItem> draws;
    {
        RenderDrawItem fl{};
        fl.mesh_id = m_floor;
        fl.uniforms.model = MakeModelMatrix(FTransform(FQuat::Identity, FVector(0, 250, -10), FVector::OneVector));
        fl.uniforms.base_color[0] = 1.f; fl.uniforms.base_color[1] = 1.f; fl.uniforms.base_color[2] = 1.f; fl.uniforms.base_color[3] = 1.f;
        fl.uniforms.material_params[0] = 0.72f; fl.uniforms.material_params[1] = 0.08f;
        fl.uniforms.material_flags[3] = 1.0f;
        fl.bound_radius = 1600.f;
        draws.push_back(fl);
    }
    auto pushSphere = [&](const FVector& pos, float scale, float r, float g, float b, float rough, float metal) {
        RenderDrawItem d{};
        d.mesh_id = m_hero;
        d.use_meshlet_shader = true;
        d.uniforms.model = MakeModelMatrix(FTransform(FQuat::Identity, pos, FVector(scale, scale, scale)));
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = metal;
        d.uniforms.material_flags[3] = 1.0f;
        d.bound_origin[0] = static_cast<float>(pos.X); d.bound_origin[1] = static_cast<float>(pos.Y); d.bound_origin[2] = static_cast<float>(pos.Z);
        d.bound_radius = 85.f * scale;
        draws.push_back(d);
    };
    // Foreground large hero spheres -> HW Visibility Buffer (large triangles)
    pushSphere(FVector(-145.0, -80.0, 105.0), 1.45f, 0.92f, 0.34f, 0.24f, 0.26f, 0.45f);
    pushSphere(FVector( 145.0, -60.0, 105.0), 1.45f, 0.22f, 0.76f, 0.88f, 0.22f, 0.65f);
    // Distant dense micro-triangle spheres -> SW Compute Micro-Triangle Rasterizer
    for (int i = -3; i <= 3; ++i) {
        pushSphere(FVector(i * 125.0, 620.0 + std::abs(i) * 90.0, 52.0), 0.35f,
                   0.88f - 0.08f * std::abs(i), 0.72f, 0.26f + 0.10f * std::abs(i), 0.32f, 0.35f);
    }

    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    GpuVisBufStats vbs = dev->LastVisBufStats();
    CHECK(vbs.visbuf_passes >= 1u);
    CHECK(vbs.meshlets_hw > 0u);
    CHECK(vbs.meshlets_sw > 0u);
    CHECK(vbs.sw_tris_rasterized > 0u);
    CHECK(vbs.visbuf_pixels_shaded > 5000u);

    const std::string png_out = std::string(kWave7ArtifactDirA) + "/wave7_track3_visbuf_hw_sw_microtris.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
    dev->SetVisibilityBufferEnabled(false);
    dev->Shutdown();
}

// ============================================================================
// 6. Wave 7 Track 4a: Vulkan 1.3 Pure-GPU 3D Navier-Stokes Fluid Compute
// ============================================================================
OOOVIO_TEST(Wave7_Track4_Vulkan13PureGpuFluid3D) {
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk && vk->Initialize(640, 360, true, nullptr));

    GpuFluidStepParams fsp{};
    fsp.dims[0] = 24u; fsp.dims[1] = 24u; fsp.dims[2] = 32u; fsp.dims[3] = 8u;
    fsp.sim_params[0] = 0.04f; fsp.sim_params[1] = 5.2f; fsp.sim_params[2] = 1.9f; fsp.sim_params[3] = 0.992f;
    fsp.inj_pos_r[0] = 0.50f; fsp.inj_pos_r[1] = 0.50f; fsp.inj_pos_r[2] = 0.14f; fsp.inj_pos_r[3] = 0.16f;
    fsp.inj_val[0] = 2.8f; fsp.inj_val[1] = 3.1f; fsp.inj_val[2] = 0.25f; fsp.inj_val[3] = 2.6f;

    GpuFluidVolumeUniforms fu{};
    fu.bounds_min[0] = -150.f; fu.bounds_min[1] = -150.f; fu.bounds_min[2] = 0.f;   fu.bounds_min[3] = 1.0f;
    fu.bounds_max[0] =  150.f; fu.bounds_max[1] =  150.f; fu.bounds_max[2] = 320.f; fu.bounds_max[3] = 2.5f;
    fu.params[0] = 2.8f; fu.params[1] = 5.2f; fu.params[2] = 1.9f; fu.params[3] = 24.0f;

    for (int s = 0; s < 12; ++s) {
        CHECK(vk->StepFluidSim3DGpu(fsp, fu, s == 0));
    }
    VulkanRuntimeStats st = GetVulkanRuntimeStats(vk.get());
    CHECK(st.fluid3d_compute_steps >= 12u);
    vk->Shutdown();
}

// ============================================================================
// 7. Wave 7 Track 4b/4c: Vulkan 1.3 Fluid + 128 Clustered Lights + Point Shadows + Meshlets
// ============================================================================
OOOVIO_TEST(Wave7_Track4_Vulkan13ClusteredLightsAndPointShadows) {
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk && vk->Initialize(1280, 720, true, nullptr));

    // 1. Pure-GPU 3D Fluid Plume (20 steps)
    GpuFluidStepParams fsp{};
    fsp.dims[0] = 28u; fsp.dims[1] = 28u; fsp.dims[2] = 36u; fsp.dims[3] = 10u;
    fsp.sim_params[0] = 0.045f; fsp.sim_params[1] = 5.8f; fsp.sim_params[2] = 2.2f; fsp.sim_params[3] = 0.992f;
    fsp.inj_pos_r[0] = 0.50f; fsp.inj_pos_r[1] = 0.50f; fsp.inj_pos_r[2] = 0.14f; fsp.inj_pos_r[3] = 0.16f;
    fsp.inj_val[0] = 3.2f; fsp.inj_val[1] = 3.4f; fsp.inj_val[2] = 0.15f; fsp.inj_val[3] = 2.8f;

    GpuFluidVolumeUniforms fu{};
    fu.bounds_min[0] = -140.f; fu.bounds_min[1] = -140.f; fu.bounds_min[2] = 10.f;  fu.bounds_min[3] = 1.0f;
    fu.bounds_max[0] =  140.f; fu.bounds_max[1] =  140.f; fu.bounds_max[2] = 340.f; fu.bounds_max[3] = 2.8f;
    fu.params[0] = 3.2f; fu.params[1] = 5.8f; fu.params[2] = 2.2f; fu.params[3] = 28.0f;
    for (int s = 0; s < 20; ++s) {
        CHECK(vk->StepFluidSim3DGpu(fsp, fu, s == 0));
    }

    // 2. Upload 128 Clustered Forward+ Dynamic Point/Spot Lights
    std::vector<GpuClusteredLight> clights(128);
    for (uint32_t i = 0; i < 128u; ++i) {
        float ang = static_cast<float>(i) * 0.35f;
        float rad = 180.f + (i % 8u) * 55.f;
        clights[i].pos_radius[0] = std::cos(ang) * rad;
        clights[i].pos_radius[1] = std::sin(ang) * rad;
        clights[i].pos_radius[2] = 95.f + (i % 4u) * 35.f;
        clights[i].pos_radius[3] = 260.f;
        clights[i].color_inten[0] = (i % 3 == 0) ? 1.0f : 0.35f;
        clights[i].color_inten[1] = (i % 3 == 1) ? 0.95f : 0.55f;
        clights[i].color_inten[2] = (i % 3 == 2) ? 1.0f : 0.25f;
        clights[i].color_inten[3] = 3.5f;
        clights[i].type_cos_inner[0] = 0.0f;
    }
    CHECK(vk->UploadClusteredLights(clights));

    // 3. Upload Omnidirectional Point-Light Shadow Cubemap (6 faces)
    GpuPointShadowInfo psi{};
    psi.pos_radius[0][0] = 0.f; psi.pos_radius[0][1] = 0.f; psi.pos_radius[0][2] = 160.f; psi.pos_radius[0][3] = 900.f;
    psi.near_far_cnt[0] = 10.f; psi.near_far_cnt[1] = 0.004f; psi.near_far_cnt[2] = 1.0f;
    for (int i = 0; i < 16; ++i) psi.light_to_slot[i] = (i == 0) ? 0 : -1;

    GpuPointShadowFaceMatrices psm{};
    const FVector lp(0.0, 0.0, 160.0);
    const FVector dirs[6] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    const FVector ups[6]  = {{0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,0},{0,1,0}};
    GpuMat4 face_p = MakePerspW7A(90.0f, 1.0f, 10.0f, 900.0f);
    for (int f = 0; f < 6; ++f) {
        psm.face_vp[0][f] = MulMat4W7A(face_p, MakeLookAtW7A(lp, lp + dirs[f] * 100.0, ups[f]));
    }
    CHECK(vk->UploadPointShadowInfo(psi, psm));

    // 4. Upload Meshlet Asset + Static Scene Geometry and Render 1280x720 Vulkan 1.3 Frame
    std::vector<GpuVertex> fl_v, sp_v, pl_v;
    std::vector<uint32_t> fl_i, sp_i, pl_i;
    BuildBoxW7A(900.f, 900.f, 12.f, 84, 88, 102, fl_v, fl_i);
    BuildSphereMeshW7A(68.f, 24, 36, 232, 184, 96, sp_v, sp_i);
    BuildBoxW7A(38.f, 38.f, 120.f, 178, 186, 204, pl_v, pl_i);

    std::vector<FVector3f> pos_f(sp_v.size()), nrm_f(sp_v.size());
    std::vector<FVector2f> uv_f(sp_v.size());
    std::vector<FColor> col_f(sp_v.size());
    for (size_t i = 0; i < sp_v.size(); ++i) {
        pos_f[i] = FVector3f(sp_v[i].pos[0], sp_v[i].pos[1], sp_v[i].pos[2]);
        nrm_f[i] = FVector3f(sp_v[i].normal[0] / 32767.f, sp_v[i].normal[1] / 32767.f, sp_v[i].normal[2] / 32767.f);
        uv_f[i]  = FVector2f(sp_v[i].u, sp_v[i].v);
        col_f[i] = FColor(sp_v[i].color[0], sp_v[i].color[1], sp_v[i].color[2], 255);
    }
    FVioMeshletMesh mm;
    BuildMeshletLodHierarchy(pos_f.data(), nrm_f.data(), uv_f.data(), static_cast<uint32_t>(pos_f.size()),
                             sp_i.data(), static_cast<uint32_t>(sp_i.size()), mm, 1u, col_f.data());

    const Uuid7 m_fl = Uuid7::New(), m_sp = Uuid7::New(), m_pl = Uuid7::New();
    CHECK(vk->UploadStaticMesh(m_fl, fl_v.data(), static_cast<uint32_t>(fl_v.size()), fl_i.data(), static_cast<uint32_t>(fl_i.size()), 1));
    CHECK(vk->UploadStaticMesh(m_sp, sp_v.data(), static_cast<uint32_t>(sp_v.size()), sp_i.data(), static_cast<uint32_t>(sp_i.size()), 1));
    CHECK(vk->UploadStaticMesh(m_pl, pl_v.data(), static_cast<uint32_t>(pl_v.size()), pl_i.data(), static_cast<uint32_t>(pl_i.size()), 1));
    CHECK(vk->UploadMeshletMesh(m_sp, mm));
    CHECK(vk->HasMeshletMesh(m_sp));

    GpuFrameConstants frame = MakeFrameW7A(FVector(0.0, -560.0, 250.0), FVector(0.0, 0.0, 125.0), 1280.0f / 720.0f);
    frame.sun_dir[3] = 2.1f;
    frame.post_params[3] = 3.0f; // 3 bright local point lights around the plume
    frame.point_lights[0] = {{0.f, 0.f, 160.f, 650.f}, {1.0f, 0.52f, 0.16f, 6.5f}};
    frame.point_lights[1] = {{-220.f, -80.f, 130.f, 520.f}, {0.22f, 0.72f, 1.0f, 5.0f}};
    frame.point_lights[2] = {{ 220.f, -80.f, 130.f, 520.f}, {0.95f, 0.30f, 0.85f, 5.0f}};

    std::vector<RenderDrawItem> draws;
    auto pushD = [&](Uuid7 mid, uint32_t vc, uint32_t ic, const FVector& pos, float r, float g, float b, float rough, float metal) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.vertex_count = vc;
        d.index_count = ic;
        d.uniforms.model = MakeModelMatrix(FTransform(FQuat::Identity, pos, FVector::OneVector));
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = metal;
        d.uniforms.material_flags[3] = 1.0f;
        d.bound_origin[0] = static_cast<float>(pos.X); d.bound_origin[1] = static_cast<float>(pos.Y); d.bound_origin[2] = static_cast<float>(pos.Z);
        d.bound_radius = 400.f;
        draws.push_back(d);
    };
    pushD(m_fl, static_cast<uint32_t>(fl_v.size()), static_cast<uint32_t>(fl_i.size()), FVector(0.0, 0.0, -12.0), 1.f, 1.f, 1.f, 0.65f, 0.12f);
    pushD(m_sp, static_cast<uint32_t>(sp_v.size()), static_cast<uint32_t>(sp_i.size()), FVector(-210.0, 10.0, 68.0), 1.0f, 0.88f, 0.65f, 0.24f, 0.75f);
    pushD(m_sp, static_cast<uint32_t>(sp_v.size()), static_cast<uint32_t>(sp_i.size()), FVector( 210.0, 10.0, 68.0), 0.55f, 0.85f, 1.0f, 0.24f, 0.75f);
    pushD(m_pl, static_cast<uint32_t>(pl_v.size()), static_cast<uint32_t>(pl_i.size()), FVector(-290.0, 190.0, 120.0), 0.9f, 0.9f, 0.95f, 0.50f, 0.20f);
    pushD(m_pl, static_cast<uint32_t>(pl_v.size()), static_cast<uint32_t>(pl_i.size()), FVector( 290.0, 190.0, 120.0), 0.9f, 0.9f, 0.95f, 0.50f, 0.20f);

    CHECK(vk->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    VulkanRuntimeStats st = GetVulkanRuntimeStats(vk.get());
    CHECK(st.fluid3d_compute_steps >= 20u);
    CHECK(st.clustered_light_uploads >= 1u);
    CHECK(st.point_shadow_passes >= 1u);
    CHECK(st.meshlet_cull_dispatches >= 1u);

    const std::string png_out = std::string(kWave7ArtifactDirA) + "/wave7_track4_vulkan13_fluid_lights_meshlets.png";
    CHECK(vk->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 12000u);
    vk->Shutdown();
}

// ============================================================================
// 8. Wave 7 Track 4d/5: Cross-Backend Metal 3 vs Vulkan 1.3 Cloth & Hair Parity
// ============================================================================
OOOVIO_TEST(Wave7_Track4_Vulkan13AndMetalParityCheck) {
    auto mtl = CreateMetalRHIDevice();
    auto vk  = CreateVulkanRHIDevice();
    CHECK(mtl && mtl->Initialize(320, 180, true, nullptr));
    CHECK(vk  && vk->Initialize(320, 180, true, nullptr));

    // Identical 8x8 cloth setup on Metal 3 and Vulkan 1.3
    const int n = 8;
    std::vector<GpuClothParticle> p_mtl(n * n), p_vk(n * n);
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            auto& p = p_mtl[static_cast<size_t>(y * n + x)];
            p.pos_invmass[0] = x * 10.f; p.pos_invmass[1] = 0.f; p.pos_invmass[2] = 100.f - y * 10.f;
            p.pos_invmass[3] = (y == 0) ? 0.0f : 1.0f;
            p.prev_pos_pad[0] = p.pos_invmass[0]; p.prev_pos_pad[1] = 0.f; p.prev_pos_pad[2] = p.pos_invmass[2];
            p.prev_pos_pad[3] = 0.01f;
        }
    }
    p_vk = p_mtl;
    std::vector<GpuClothConstraint> cs;
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            uint32_t i = static_cast<uint32_t>(y * n + x);
            if (x + 1 < n) cs.push_back({i, i + 1u, 10.f, 1e-5f});
            if (y + 1 < n) cs.push_back({i, i + static_cast<uint32_t>(n), 10.f, 1e-5f});
        }
    }
    GpuClothStepParams cp{};
    cp.gravity_dt[2] = -980.f; cp.gravity_dt[3] = 1.0f / 60.0f;
    cp.wind_turb[1] = 220.f;
    cp.counts[0] = static_cast<uint32_t>(p_mtl.size());
    cp.counts[1] = static_cast<uint32_t>(cs.size());
    cp.counts[2] = 4u; cp.counts[3] = 1u;

    for (int s = 0; s < 10; ++s) {
        cp.wind_turb[3] = s * (1.0f / 60.0f);
        CHECK(mtl->StepClothXpbdGpu(cp, cs, p_mtl));
        CHECK(vk->StepClothXpbdGpu(cp, cs, p_vk));
    }
    float max_cloth_diff = 0.0f;
    for (size_t i = 0; i < p_mtl.size(); ++i) {
        float dx = p_mtl[i].pos_invmass[0] - p_vk[i].pos_invmass[0];
        float dy = p_mtl[i].pos_invmass[1] - p_vk[i].pos_invmass[1];
        float dz = p_mtl[i].pos_invmass[2] - p_vk[i].pos_invmass[2];
        max_cloth_diff = std::max(max_cloth_diff, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    CHECK(max_cloth_diff < 1.5f);

    // Identical 16-strand groom hair setup on Metal 3 and Vulkan 1.3
    const uint32_t ns = 16u, pps = 8u;
    std::vector<GpuHairPoint> rest(ns * pps);
    for (uint32_t s = 0; s < ns; ++s) {
        for (uint32_t j = 0; j < pps; ++j) {
            auto& hp = rest[s * pps + j];
            hp.pos_invmass[0] = s * 4.f; hp.pos_invmass[1] = 0.f; hp.pos_invmass[2] = 100.f - j * 5.f;
            hp.pos_invmass[3] = (j == 0u) ? 0.f : 1.f;
            hp.prev_pos_restlen[0] = hp.pos_invmass[0]; hp.prev_pos_restlen[1] = 0.f;
            hp.prev_pos_restlen[2] = hp.pos_invmass[2]; hp.prev_pos_restlen[3] = 5.f;
        }
    }
    std::vector<GpuHairPoint> h_mtl = rest, h_vk = rest;
    GpuHairStepParams hp{};
    hp.gravity_dt[2] = -980.f; hp.gravity_dt[3] = 1.0f / 60.0f;
    hp.wind_stiff[1] = 240.f; hp.wind_stiff[3] = 0.15f;
    hp.counts[0] = ns; hp.counts[1] = pps; hp.counts[2] = 4u;
    for (int s = 0; s < 10; ++s) {
        hp.counts[3] = static_cast<uint32_t>(s * 16);
        CHECK(mtl->StepGroomHairGpu(hp, rest, h_mtl));
        CHECK(vk->StepGroomHairGpu(hp, rest, h_vk));
    }
    float max_hair_diff = 0.0f;
    for (size_t i = 0; i < h_mtl.size(); ++i) {
        float dx = h_mtl[i].pos_invmass[0] - h_vk[i].pos_invmass[0];
        float dy = h_mtl[i].pos_invmass[1] - h_vk[i].pos_invmass[1];
        float dz = h_mtl[i].pos_invmass[2] - h_vk[i].pos_invmass[2];
        max_hair_diff = std::max(max_hair_diff, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    CHECK(max_hair_diff < 1.5f);

    VulkanRuntimeStats st = GetVulkanRuntimeStats(vk.get());
    CHECK(st.cloth_gpu_dispatches >= 10u);
    CHECK(st.hair_gpu_dispatches >= 10u);

    mtl->Shutdown();
    vk->Shutdown();
}
