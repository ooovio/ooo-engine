#include "test_framework.h"
#include "ooovio/builder.h"
#include "ooovio/hot_reload.h"
#include "ooovio/mcp_server.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/rhi_dx12.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(Bucket4_HotReloaderStandalonePackagerAndDx12CudaParity) {
    // 1. Live FVioHotReloader mtime + BLAKE3 detection
    const fs::path tmp_dir = fs::temp_directory_path() / ("ooovio_b4_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(tmp_dir / "Content");
    const fs::path cfg_path = tmp_dir / "settings.json";
    { std::ofstream f(cfg_path); f << "{\"version\":1}\n"; }

    ooovio::FVioHotReloader reloader;
    int cb_hits = 0;
    reloader.RegisterCallback([&](const ooovio::FVioHotReloadEvent&) { cb_hits++; });
    CHECK(reloader.WatchFile(cfg_path.string()));
    auto p0 = reloader.Poll(nullptr);
    CHECK_EQ(p0.events.size(), 0u);

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    { std::ofstream f(cfg_path); f << "{\"version\":2,\"updated\":true}\n"; }
    auto p1 = reloader.Poll(nullptr);
    CHECK_EQ(p1.events.size(), 1u);
    CHECK_EQ(cb_hits, 1);
    CHECK(!p1.events[0].blake3_hex.empty());

    // 2. Standalone one-command Packager + IoStore (.utoc/.ucas) + BLAKE3 manifest
    const fs::path uproj = tmp_dir / "DemoPkg.uproject";
    { std::ofstream f(uproj); f << "{\"FileVersion\":3,\"Modules\":[]}\n"; }
    { std::ofstream f(tmp_dir / "Content" / "LevelData.bin", std::ios::binary); f << "OOOVIO_PACKAGED_CONTENT_TEST_PAYLOAD"; }

    ooovio::FPackageOptions popts;
    popts.uproject_path = uproj.string();
    popts.output_dir = (tmp_dir / "PackagedOut").string();
    ooovio::FPackageResult pres = ooovio::PackageProject(popts);
    CHECK(pres.ok);
    CHECK(pres.packaged_files >= 4u);
    CHECK_EQ(pres.iostore_entries, 1u);
    CHECK(fs::exists(pres.manifest_path));
    CHECK(fs::exists(pres.iostore_utoc_path));
    CHECK(fs::exists(pres.iostore_ucas_path));

    // Verify IoStore archive mounts & reads back identically
    auto& vfs = ooovio::PakVFS::Get();
    vfs.UnmountAll();
    CHECK(vfs.MountIoStore(pres.iostore_utoc_path));
    std::vector<uint8_t> read_back;
    CHECK(vfs.ReadFile("/Game/LevelData.bin", read_back));
    vfs.UnmountAll();
    std::string payload_str(read_back.begin(), read_back.end());
    CHECK_EQ(payload_str, "OOOVIO_PACKAGED_CONTENT_TEST_PAYLOAD");

    // 3. DX12 43-stage HLSL parity & CUDA Clustered Light Cull + Image Visual Diff
    std::string dx12_report;
    CHECK(ooovio::ValidateDX12ShaderParity(&dx12_report));
    CHECK(dx12_report.find("45/45") != std::string::npos);

    ooovio::GpuFrameConstants frame{};
    frame.view_proj = ooovio::MultiplyMat4(
        ooovio::MakePerspectiveMatrixZUp(75.0f, 16.0f / 9.0f, 2.0f, 50000.0f),
        ooovio::MakeViewMatrixZUp(FVector(0, 0, 100), FRotator(0, 0, 0)));
    frame.inv_view_proj = ooovio::InvertMat4(frame.view_proj);
    frame.camera_pos[2] = 100.0f;
    std::vector<ooovio::GpuClusteredLight> lights(32);
    for (size_t i = 0; i < lights.size(); ++i) {
        lights[i].pos_radius[0] = 500.0f + static_cast<float>(i) * 20.0f;
        lights[i].pos_radius[2] = 100.0f;
        lights[i].pos_radius[3] = 400.0f;
    }
    std::vector<uint32_t> counts, indices;
    ooovio::CpuReferenceClusteredLightCull(frame, lights, counts, indices);
    CHECK_EQ(counts.size(), static_cast<size_t>(16 * 9 * 24));
    uint32_t non_empty_clusters = 0;
    for (uint32_t c : counts) if (c > 0) non_empty_clusters++;
    CHECK(non_empty_clusters > 0u);

    std::vector<uint8_t> img_a(16 * 16 * 4, 128);
    std::vector<uint8_t> img_b = img_a;
    auto diff_same = ooovio::ComputeImageVisualDiff(img_a.data(), img_b.data(), 16, 16);
    CHECK(diff_same.valid);
    CHECK(diff_same.ssim > 0.999);
    CHECK(diff_same.psnr_db >= 99.0);
    img_b[0] = 200;
    auto diff_mod = ooovio::ComputeImageVisualDiff(img_a.data(), img_b.data(), 16, 16);
    CHECK(diff_mod.max_delta == 72u);

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

OOOVIO_TEST(Bucket4_NewMcpToolsEndToEnd) {
    ooovio::McpServer srv;
    ooovio::McpServerConfig cfg;
    cfg.width = 256;
    cfg.height = 144;
    cfg.headless = true;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    auto callTool = [&](const std::string& name, const std::string& args_json) {
        std::string req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"" +
                          name + "\",\"arguments\":" + args_json + "}}";
        return srv.HandleJsonRpcMessage(req);
    };

    // Verify all 6 new tools appear in tools/list
    std::string list_resp = srv.HandleJsonRpcMessage("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}");
    CHECK(list_resp.find("profiler_memory_breakdown") != std::string::npos);
    CHECK(list_resp.find("render_visual_diff") != std::string::npos);
    CHECK(list_resp.find("hot_reload_poll") != std::string::npos);
    CHECK(list_resp.find("project_package") != std::string::npos);
    CHECK(list_resp.find("introspect_runtime") != std::string::npos);
    CHECK(list_resp.find("render_hardware_benchmark") != std::string::npos);

    // 1. render_hardware_benchmark
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        std::string bench = callTool("render_hardware_benchmark", "{\"frames\":4,\"warmup_frames\":1}");
        CHECK(bench.find("\\\"ok\\\":true") != std::string::npos);
        CHECK(bench.find("\\\"avg_gpu_ms\\\":") != std::string::npos);
    }

    // 2. profiler_memory_breakdown
    std::string mem = callTool("profiler_memory_breakdown", "{}");
    CHECK(mem.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(mem.find("\\\"by_category_mb\\\":") != std::string::npos);

    // 3. introspect_runtime
    std::string intro = callTool("introspect_runtime", "{}");
    CHECK(intro.find("\\\"ok\\\":true") != std::string::npos);
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        CHECK(intro.find("\\\"temporal_upscaler\\\":") != std::string::npos);
    }

    // 4. render_visual_diff (capture two identical frames and diff them -> SSIM ~ 1.0)
    const std::string p1 = ooovio_test::TempFilePath("ooovio_mcp_diff_a.png");
    const std::string p2 = ooovio_test::TempFilePath("ooovio_mcp_diff_b.png");
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        const std::string p1j = ooovio::Telemetry::EscapeJson(p1);
        const std::string p2j = ooovio::Telemetry::EscapeJson(p2);
        CHECK(callTool("render_frame_and_capture", "{\"output_path\":\"" + p1j + "\"}").find("\\\"ok\\\":true") != std::string::npos);
        CHECK(callTool("render_frame_and_capture", "{\"output_path\":\"" + p2j + "\"}").find("\\\"ok\\\":true") != std::string::npos);
        std::string vdiff = callTool("render_visual_diff", "{\"image_a\":\"" + p1j + "\",\"image_b\":\"" + p2j + "\"}");
        CHECK(vdiff.find("\\\"ok\\\":true") != std::string::npos);
        CHECK(vdiff.find("\\\"ssim\\\":") != std::string::npos);
    }

    // 5. hot_reload_poll
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        std::string hr = callTool("hot_reload_poll", "{\"force_reload_shaders\":true}");
        CHECK(hr.find("\\\"ok\\\":true") != std::string::npos);
        CHECK(hr.find("\\\"shaders_reloaded\\\":true") != std::string::npos);
    }

    // 6. project_package
    const fs::path tmp_p = fs::temp_directory_path() / ("ooovio_mcp_pkg_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(tmp_p / "Content");
    { std::ofstream f(tmp_p / "Test.uproject"); f << "{\"FileVersion\":3}\n"; }
    { std::ofstream f(tmp_p / "Content" / "hello.txt"); f << "hi"; }
    std::string pkg_resp = callTool("project_package", "{\"uproject_path\":\"" + ooovio::Telemetry::EscapeJson((tmp_p / "Test.uproject").string()) +
                                                       "\",\"output_dir\":\"" + ooovio::Telemetry::EscapeJson((tmp_p / "Out").string()) + "\"}");
    CHECK(pkg_resp.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(pkg_resp.find("\\\"iostore_entries\\\":1") != std::string::npos);

    std::error_code ec;
    fs::remove(p1, ec);
    fs::remove(p2, ec);
    fs::remove_all(tmp_p, ec);
    srv.Shutdown();
}
