#include "test_framework.h"
#include "ooo/rhi.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

struct ScopedIndirectDrawCvarGuard120 {
    int prev = 1;
    ScopedIndirectDrawCvarGuard120() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            prev = cv->GetInt();
        }
    }
    ~ScopedIndirectDrawCvarGuard120() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            cv->Set(prev, ECVF_SetByCode);
        }
    }
};

#if defined(__APPLE__)

fs::path ResolveSiblingOooBinary120() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0u) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::error_code ec;
            fs::path exe = fs::weakly_canonical(fs::path(buf.c_str()), ec);
            fs::path cand = exe.parent_path() / "ooo";
            if (fs::exists(cand, ec)) return cand;
        }
    }
    std::error_code ec;
    fs::path fallback = fs::current_path(ec) / "build" / "ooo";
    if (fs::exists(fallback, ec)) return fallback;
    return {};
}

struct McpBatchRunResult120 {
    int exit_code = -1;
    std::unordered_map<int, TSharedPtr<FJsonObject>> tool_results;
    std::string stderr_text;
};

TSharedPtr<FJsonObject> ParseToolResultLine120(const std::string& line, int& out_id) {
    out_id = -1;
    TSharedPtr<FJsonObject> env;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(line)), env) || !env.IsValid()) {
        return nullptr;
    }
    if (!env->HasField(TEXT("id"))) return nullptr;
    out_id = static_cast<int>(env->GetNumberField(TEXT("id")));
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!env->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !res_obj->IsValid()) {
        return nullptr;
    }
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res_obj)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) {
        return nullptr;
    }
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) {
        return nullptr;
    }
    TSharedPtr<FJsonObject> parsed;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), parsed) || !parsed.IsValid()) {
        return nullptr;
    }
    return parsed;
}

McpBatchRunResult120 RunFreshHeadlessMetalMcp120(const fs::path& ooo_bin, const std::vector<std::string>& requests) {
    McpBatchRunResult120 out{};
    const fs::path tmp_dir = fs::temp_directory_path() / ("ooo_issue120_" + Uuid7::New().ToString());
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path req_path = tmp_dir / "requests.jsonl";
    const fs::path resp_path = tmp_dir / "responses.jsonl";
    const fs::path err_path = tmp_dir / "stderr.log";

    {
        std::ofstream f(req_path, std::ios::binary | std::ios::trunc);
        for (const auto& r : requests) {
            f << r << "\n";
        }
    }

    const int fd_in = ::open(req_path.c_str(), O_RDONLY);
    const int fd_out = ::open(resp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int fd_err = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd_in >= 0 && fd_out >= 0 && fd_err >= 0) {
        pid_t pid = ::fork();
        if (pid == 0) {
            ::dup2(fd_in, STDIN_FILENO);
            ::dup2(fd_out, STDOUT_FILENO);
            ::dup2(fd_err, STDERR_FILENO);
            ::close(fd_in);
            ::close(fd_out);
            ::close(fd_err);
            std::string exe_s = ooo_bin.string();
            char* argv[] = {
                const_cast<char*>(exe_s.c_str()),
                const_cast<char*>("mcp"),
                const_cast<char*>("--headless"),
                const_cast<char*>("--width"),
                const_cast<char*>("320"),
                const_cast<char*>("--height"),
                const_cast<char*>("180"),
                const_cast<char*>("--rhi"),
                const_cast<char*>("metal"),
                nullptr
            };
            ::execv(exe_s.c_str(), argv);
            ::_exit(127);
        }
        ::close(fd_in);
        ::close(fd_out);
        ::close(fd_err);
        if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
            out.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        }
    } else {
        if (fd_in >= 0) ::close(fd_in);
        if (fd_out >= 0) ::close(fd_out);
        if (fd_err >= 0) ::close(fd_err);
    }

    {
        std::ifstream rf(resp_path);
        std::string line;
        while (std::getline(rf, line)) {
            if (line.empty()) continue;
            int id = -1;
            auto parsed = ParseToolResultLine120(line, id);
            if (id >= 0 && parsed.IsValid()) {
                out.tool_results[id] = parsed;
            }
        }
    }
    {
        std::ifstream ef(err_path);
        std::ostringstream ss;
        ss << ef.rdbuf();
        out.stderr_text = ss.str();
    }

    fs::remove_all(tmp_dir, ec);
    return out;
}

std::string MakeToolReq120(int id, const std::string& name, const std::string& args_json) {
    std::ostringstream ss;
    ss << R"({"jsonrpc":"2.0","id":)" << id
       << R"(,"method":"tools/call","params":{"name":")" << name
       << R"(","arguments":)" << args_json << "}}";
    return ss.str();
}

void BuildBox120(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
    verts.clear();
    idx.clear();
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 1,0,0}, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {{-1,0,0}, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}},
        {{0, 1,0}, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}},
        {{0,-1,0}, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}},
        {{0,0, 1}, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        {{0,0,-1}, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}},
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int c = 0; c < 4; ++c) {
            GpuVertex v{};
            v.pos[0] = faces[f].p[c][0];
            v.pos[1] = faces[f].p[c][1];
            v.pos[2] = faces[f].p[c][2];
            v.u = uvs[c][0];
            v.v = uvs[c][1];
            v.normal[0] = PackSNorm16(faces[f].n[0]);
            v.normal[1] = PackSNorm16(faces[f].n[1]);
            v.normal[2] = PackSNorm16(faces[f].n[2]);
            v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
            verts.push_back(v);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

GpuMat4 MulMat4_120(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = s;
        }
    }
    return r;
}

GpuFrameConstants MakeFrame120(float aspect) {
    GpuFrameConstants f{};
    const FVector eye(0.0, 0.0, 60.0);
    const FVector target(320.0, 0.0, 60.0);
    GpuMat4 V = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(50.0f, aspect, 10.0f, 10000.0f);
    f.view_proj = MulMat4_120(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    f.sun_dir[0] = -0.6f; f.sun_dir[1] = -0.3f; f.sun_dir[2] = 0.74f; f.sun_dir[3] = 2.5f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 1.0f; f.sun_color[2] = 1.0f; f.sun_color[3] = 1.0f;
    f.sky_color[0] = 0.2f; f.sky_color[1] = 0.3f; f.sky_color[2] = 0.5f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.jitter_params[2] = 0.0f;
    f.jitter_params[3] = 0.0f;
    return f;
}

#endif // defined(__APPLE__)

} // namespace

OOO_TEST(Issue120_CentralIndirectDrawCvarDefaultAndLiveUpdate) {
    ScopedIndirectDrawCvarGuard120 guard;
    IConsoleVariable* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"));
    CHECK(cv != nullptr);
    if (!cv) return;
    cv->Set(0, ECVF_SetByCode);
    CHECK_EQ(cv->GetInt(), 0);
    CHECK_EQ(IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw")), cv);
    cv->Set(1, ECVF_SetByCode);
    CHECK_EQ(cv->GetInt(), 1);
}

#if defined(__APPLE__)

// Exact Issue #120 isolated regression across TWO genuinely fresh headless Metal MCP child processes:
// Process A keeps the untouched central default (1) and submits indirect draws.
// Process B sets r.GpuDriven.IndirectDraw=0 before the first Metal draw and confirms it stays 0
// with indirect_submitted==0 & direct_submitted>=1 on both the 1st and subsequent frames,
// after a second explicit 0, and switches back to indirect_submitted>=1 when toggled to 1.
OOO_TEST(Issue120_TwoFreshHeadlessMetalMcpProcesses) {
    const fs::path ooo_bin = ResolveSiblingOooBinary120();
    if (ooo_bin.empty()) {
        OOO_SKIP_TEST("ooo CLI binary not found next to ooo-tests");
    }

    const std::string init_req = R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})";
    const std::string spawn_box_args =
        R"({"kind":"static_mesh","shape":"box","size_cm":120,"location":[320,0,60],"color":[0.85,0.25,0.20,1.0],"roughness":0.45,"metallic":0.1})";
    const std::string cam_args =
        R"({"location":[0,0,60],"look_at":[320,0,60],"fov":50,"bloom":0,"vignette":0})";

    // Process A: untouched central default (r.GpuDriven.IndirectDraw == 1)
    const std::vector<std::string> reqs_default = {
        init_req,
        MakeToolReq120(1, "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        MakeToolReq120(2, "actor_spawn", spawn_box_args),
        MakeToolReq120(3, "camera_set_view", cam_args),
        MakeToolReq120(4, "render_hardware_benchmark", R"({"frames":3,"warmup_frames":1})"),
        MakeToolReq120(5, "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        MakeToolReq120(6, "profiler_pass_breakdown", R"({"render_fresh_frame":false})"),
    };
    const auto res_a = RunFreshHeadlessMetalMcp120(ooo_bin, reqs_default);
    CHECK_EQ(res_a.exit_code, 0);
    CHECK(res_a.tool_results.count(1) == 1u && res_a.tool_results.at(1)->GetBoolField(TEXT("ok")));
    CHECK_EQ(static_cast<int>(res_a.tool_results.at(1)->GetNumberField(TEXT("int_val"))), 1);
    CHECK(res_a.tool_results.count(2) == 1u && res_a.tool_results.at(2)->GetBoolField(TEXT("ok")));
    CHECK(res_a.tool_results.count(4) == 1u && res_a.tool_results.at(4)->GetBoolField(TEXT("ok")));
    CHECK(res_a.tool_results.count(5) == 1u && static_cast<int>(res_a.tool_results.at(5)->GetNumberField(TEXT("int_val"))) == 1);
    CHECK(res_a.tool_results.count(6) == 1u && res_a.tool_results.at(6)->GetBoolField(TEXT("ok")));
    const TSharedPtr<FJsonObject>* gd_a = nullptr;
    CHECK(res_a.tool_results.at(6)->TryGetObjectField(TEXT("gpu_driven"), gd_a) && gd_a && gd_a->IsValid());
    if (gd_a && gd_a->IsValid()) {
        const int ind_sub = static_cast<int>((*gd_a)->GetNumberField(TEXT("indirect_submitted")));
        const int ind_vis = static_cast<int>((*gd_a)->GetNumberField(TEXT("indirect_visible")));
        CHECK(ind_sub >= 1);
        CHECK(ind_vis >= 1);
    }

    // Process B: explicit early r.GpuDriven.IndirectDraw=0 BEFORE any Metal frame
    const std::vector<std::string> reqs_early_zero = {
        init_req,
        MakeToolReq120(1,  "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw","int_val":0})"),
        MakeToolReq120(2,  "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        MakeToolReq120(3,  "actor_spawn", spawn_box_args),
        MakeToolReq120(4,  "camera_set_view", cam_args),
        // First Metal frame in this fresh process:
        MakeToolReq120(5,  "profiler_pass_breakdown", R"({"render_fresh_frame":true})"),
        MakeToolReq120(6,  "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        // Subsequent frames via render_hardware_benchmark:
        MakeToolReq120(7,  "render_hardware_benchmark", R"({"frames":3,"warmup_frames":1})"),
        MakeToolReq120(8,  "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        MakeToolReq120(9,  "profiler_pass_breakdown", R"({"render_fresh_frame":false})"),
        // Set 0 a second time and repeat:
        MakeToolReq120(10, "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw","int_val":0})"),
        MakeToolReq120(11, "render_hardware_benchmark", R"({"frames":2,"warmup_frames":0})"),
        MakeToolReq120(12, "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        MakeToolReq120(13, "profiler_pass_breakdown", R"({"render_fresh_frame":false})"),
        // Runtime change to 1 and repeat:
        MakeToolReq120(14, "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw","int_val":1})"),
        MakeToolReq120(15, "render_hardware_benchmark", R"({"frames":2,"warmup_frames":0})"),
        MakeToolReq120(16, "console_set_cvar", R"({"name":"r.GpuDriven.IndirectDraw"})"),
        MakeToolReq120(17, "profiler_pass_breakdown", R"({"render_fresh_frame":false})"),
    };
    const auto res_b = RunFreshHeadlessMetalMcp120(ooo_bin, reqs_early_zero);
    CHECK_EQ(res_b.exit_code, 0);

    // Verify early set & readback before first draw
    CHECK(res_b.tool_results.count(1) == 1u && static_cast<int>(res_b.tool_results.at(1)->GetNumberField(TEXT("int_val"))) == 0);
    CHECK(res_b.tool_results.count(2) == 1u && static_cast<int>(res_b.tool_results.at(2)->GetNumberField(TEXT("int_val"))) == 0);

    auto checkGpuDriven = [&](int breakdown_id, int expected_cvar_id, int expected_cvar, bool expect_indirect) {
        CHECK(res_b.tool_results.count(expected_cvar_id) == 1u);
        if (res_b.tool_results.count(expected_cvar_id) == 1u) {
            CHECK_EQ(static_cast<int>(res_b.tool_results.at(expected_cvar_id)->GetNumberField(TEXT("int_val"))), expected_cvar);
        }
        CHECK(res_b.tool_results.count(breakdown_id) == 1u);
        if (res_b.tool_results.count(breakdown_id) != 1u) return;
        const TSharedPtr<FJsonObject>* gd = nullptr;
        CHECK(res_b.tool_results.at(breakdown_id)->TryGetObjectField(TEXT("gpu_driven"), gd) && gd && gd->IsValid());
        if (!gd || !gd->IsValid()) return;
        const int ind_sub = static_cast<int>((*gd)->GetNumberField(TEXT("indirect_submitted")));
        const int ind_vis = static_cast<int>((*gd)->GetNumberField(TEXT("indirect_visible")));
        const int dir_sub = static_cast<int>((*gd)->GetNumberField(TEXT("direct_submitted")));
        if (expect_indirect) {
            CHECK(ind_sub >= 1);
            CHECK(ind_vis >= 1);
        } else {
            CHECK_EQ(ind_sub, 0);
            CHECK(dir_sub >= 1);
        }
    };

    // First frame, subsequent benchmark frames, second set-0 repeat, and runtime toggle to 1:
    checkGpuDriven(5,  6,  0, false);
    checkGpuDriven(9,  8,  0, false);
    checkGpuDriven(13, 12, 0, false);
    checkGpuDriven(17, 16, 1, true);
}

// Exercise Metal device recreation and assert actual direct vs indirect path counters BEFORE comparing images.
OOO_TEST(Issue120_DeviceRecreationAssertsPathCountersBeforeImageCompare) {
    ScopedIndirectDrawCvarGuard120 guard;
    auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"));
    CHECK(cv != nullptr);
    if (!cv) return;

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    BuildBox120(verts, idx, 55.0f, 55.0f, 55.0f);
    const Uuid7 mesh_id = Uuid7::New();

    RenderDrawItem draw{};
    draw.mesh_id = mesh_id;
    draw.uniforms.model = MakeModelMatrix(FTransform(FVector(320.0, 0.0, 60.0)));
    draw.uniforms.base_color[0] = 0.85f;
    draw.uniforms.base_color[1] = 0.25f;
    draw.uniforms.base_color[2] = 0.20f;
    draw.uniforms.base_color[3] = 1.0f;
    draw.uniforms.material_params[0] = 0.45f;
    draw.uniforms.material_params[1] = 0.10f;
    draw.uniforms.material_flags[3] = 1.0f;
    draw.bound_origin[0] = 320.0f; draw.bound_origin[1] = 0.0f; draw.bound_origin[2] = 60.0f;
    draw.bound_radius = 100.0f;

    const GpuFrameConstants frame = MakeFrame120(320.0f / 180.0f);
    std::vector<uint8_t> img_direct_1, img_direct_2, img_indirect_2;
    int w1 = 0, h1 = 0, w2 = 0, h2 = 0, w3 = 0, h3 = 0;

    // Device #1: explicit 0 before initialization and first render
    cv->Set(0, ECVF_SetByCode);
    {
        auto dev1 = CreateMetalRHIDevice();
        if (!dev1 || !dev1->Initialize(320, 180, true, nullptr)) {
            OOO_SKIP_TEST("Metal device unavailable");
        }
        CHECK(dev1->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()),
                                     idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(dev1->RenderFrameAAA(frame, {}, {draw}, {}, {}, nullptr));
        CHECK_EQ(cv->GetInt(), 0);
        const GpuIndirectStats st1 = dev1->LastGpuDrivenStats();
        CHECK_EQ(st1.indirect_submitted, 0u);
        CHECK(st1.direct_submitted >= 1u);
        CHECK(dev1->ReadbackColorRGBA8(img_direct_1, w1, h1));
        dev1->Shutdown();
    }

    // Device #2 (recreated): still 0 -> direct first, then toggle to 1 -> indirect
    {
        auto dev2 = CreateMetalRHIDevice();
        CHECK(dev2 && dev2->Initialize(320, 180, true, nullptr));
        CHECK(dev2->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()),
                                     idx.data(), static_cast<uint32_t>(idx.size()), 1u));

        CHECK(dev2->RenderFrameAAA(frame, {}, {draw}, {}, {}, nullptr));
        CHECK_EQ(cv->GetInt(), 0);
        const GpuIndirectStats st_dir = dev2->LastGpuDrivenStats();
        CHECK_EQ(st_dir.indirect_submitted, 0u);
        CHECK(st_dir.direct_submitted >= 1u);
        CHECK(dev2->ReadbackColorRGBA8(img_direct_2, w2, h2));

        cv->Set(1, ECVF_SetByCode);
        CHECK(dev2->RenderFrameAAA(frame, {}, {draw}, {}, {}, nullptr));
        CHECK_EQ(cv->GetInt(), 1);
        const GpuIndirectStats st_ind = dev2->LastGpuDrivenStats();
        CHECK(st_ind.indirect_submitted >= 1u);
        CHECK(st_ind.indirect_visible >= 1u);
        CHECK_EQ(st_ind.direct_submitted, 0u);
        CHECK(dev2->ReadbackColorRGBA8(img_indirect_2, w3, h3));
        dev2->Shutdown();
    }

    // Only compare images after path counters were positively proven above
    CHECK_EQ(w1, 320); CHECK_EQ(h1, 180);
    CHECK_EQ(w2, 320); CHECK_EQ(h2, 180);
    CHECK_EQ(w3, 320); CHECK_EQ(h3, 180);
    const size_t center_off = (static_cast<size_t>(h1 / 2) * static_cast<size_t>(w1) + static_cast<size_t>(w1 / 2)) * 4u;
    for (size_t c = 0; c < 3u; ++c) {
        CHECK(std::abs(static_cast<int>(img_direct_1[center_off + c]) - static_cast<int>(img_direct_2[center_off + c])) <= 2);
        CHECK(std::abs(static_cast<int>(img_direct_2[center_off + c]) - static_cast<int>(img_indirect_2[center_off + c])) <= 2);
    }
    // Verify the box actually drew red-dominant pixels at screen center
    CHECK(img_direct_2[center_off + 0] > img_direct_2[center_off + 1] + 40);
}

#endif // defined(__APPLE__)
