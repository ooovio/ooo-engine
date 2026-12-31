#include "ooovio/builder.h"
#include "ooovio/engine_host.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uht.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/mcp_server.h"
#include "ooovio/asset_importer.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/telemetry.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#if defined(_WIN32) && defined(OOOVIO_D3D12_AGILITY_SDK_VERSION)
extern "C" {
__declspec(dllexport) extern const unsigned int D3D12SDKVersion = OOOVIO_D3D12_AGILITY_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

static void PrintUsage() {
    std::printf(
        "ooo-engine CLI (High-Performance C11/C++20 3D Engine â€” Metal 3, DirectX 12 & CUDA, AI-Agent Optimized)\n"
        "Usage:\n"
        "  ooovio build <project.uproject> [--out-dir <dir>] [--clean] [--verbose]\n"
        "  ooovio run <project.uproject> [--map <path>] [--module-dir <dir>] [--headless] [--rhi auto|metal|vulkan|dx12|cuda] [--dedicated-server] [--port <P>] [--connect <host:port>] [--net-key <64-hex>] [--json-log] [--json-log-file <path>]\n"
        "             [--dump-scene <path.json>] [--screenshot <path.png>]\n"
        "             [--frames <N>] [--duration <sec>] [--fixed-dt <sec>] [--width <W>] [--height <H>] [--window-width <W>] [--window-height <H>] [--cvar <k=v>] [--camera-path <path.json>] [--capture-rgba-stdout] [project args...]\n"
        "  ooovio inspect <file.uasset|project.uproject> [--header-only]\n"
        "  ooovio import <mesh.glb|mesh.gltf|mesh.obj|mesh.usda|mesh.usdc>\n"
        "  ooovio cook <src_dir> <out.pak>\n"
        "  ooovio package <project.uproject> [--out-dir <dir>|<out_dir>] [--module-dir <dir>] [--no-iostore] [--app-bundle]\n"
        "  ooovio mcp [--project <project.uproject>] [--map <path>] [--module-dir <dir>] [--headless|--windowed] [--width <W>] [--height <H>] [--rhi auto|metal|vulkan|dx12|cuda]\n"
        "  ooovio bench --projects <p1.uproject[:/Game/Map],p2.uproject,...> [--frames <N>] [--width <W>] [--height <H>] [--rhi auto|metal|vulkan] [--golden-dir <dir>] [--min-ssim <0.90>] [--save-frames <dir>] [--out-json <path>]\n"
        "  ooovio uht <header.h> <out.generated.h> <module_name>\n"
        "  ooovio test [filter]\n"
    );
}

int main(int argc, char** argv) {
    if (argc < 2) {
        PrintUsage();
        return 0;
    }

    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        PrintUsage();
        return 0;
    }

    if (cmd == "uht") {
        if (argc < 5) {
            std::fprintf(stderr, "Usage: ooovio uht <header.h> <out.generated.h> <module_name>\n");
            return 1;
        }
        auto r = ooovio::RunUhtOnHeader(argv[2], argv[3], argv[4]);
        if (!r.ok) {
            std::fprintf(stderr, "UHT error: %s\n", r.error.c_str());
            return 1;
        }
        std::printf("{\"ok\":true,\"generated\":%s,\"classes\":%zu}\n",
                    r.generated ? "true" : "false", r.classes.size());
        return 0;
    }

    if (cmd == "inspect") {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: ooovio inspect <file.uasset|project.uproject> [--header-only]\n");
            return 1;
        }
        std::string target = argv[2];
        bool decode_payloads = true;
        for (int i = 3; i < argc; ++i) {
            if (std::strcmp(argv[i], "--header-only") == 0) decode_payloads = false;
        }
        std::string ext = fs::path(target).extension().string();
        if (ext == ".uproject") {
            std::printf("%s\n", ooovio::InspectUProjectJson(target).c_str());
            return 0;
        }
        ooovio::ParsedUAsset asset;
        std::string err;
        if (!ooovio::LoadUAssetFile(target, asset, decode_payloads, &err)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", ooovio::FormatUAssetInspectJson(asset).c_str());
        return 0;
    }

    if (cmd == "build") {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: ooovio build <project.uproject> [--out-dir <dir>] [--clean] [--verbose]\n");
            return 1;
        }
        ooovio::BuildOptions bo;
        bo.uproject_path = argv[2];
        for (int i = 3; i < argc; ++i) {
            if (std::strcmp(argv[i], "--clean") == 0) bo.clean = true;
            else if (std::strcmp(argv[i], "--verbose") == 0) bo.verbose = true;
            else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) bo.output_dir = argv[++i];
        }
        auto r = ooovio::BuildProject(bo);
        if (!r.ok) {
            std::fprintf(stderr, "Build failed: %s\n", r.error.c_str());
            return 1;
        }
        return 0;
    }

    if (cmd == "play") {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: ooovio play <project.uproject> [--mcp] [--mcp-socket <path>] [--headless|--windowed] [--width <W>] [--height <H>] [--map <path>] [--frames <N>]\n");
            return 1;
        }
        bool use_mcp = false;
        std::string mcp_socket;
        int max_frames = 0;
        ooovio::McpServerConfig cfg;
        cfg.uproject_path = argv[2];
        cfg.headless = false;
        ooovio::RunOptions ro;
        ro.uproject_path = argv[2];
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--mcp") use_mcp = true;
            else if (a == "--mcp-socket" && i + 1 < argc) { use_mcp = true; mcp_socket = argv[++i]; }
            else if (a == "--headless") { cfg.headless = true; ro.headless = true; }
            else if (a == "--windowed") { cfg.headless = false; ro.headless = false; }
            else if (a == "--map" && i + 1 < argc) { cfg.map_override = argv[++i]; ro.map_override = cfg.map_override; }
            else if (a == "--module-dir" && i + 1 < argc) { cfg.module_dir_override = argv[++i]; ro.module_dir_override = cfg.module_dir_override; }
            else if (a == "--width" && i + 1 < argc) { cfg.width = std::atoi(argv[++i]); ro.width = cfg.width; }
            else if (a == "--height" && i + 1 < argc) { cfg.height = std::atoi(argv[++i]); ro.height = cfg.height; }
            else if (a == "--frames" && i + 1 < argc) { max_frames = std::atoi(argv[++i]); ro.max_frames = max_frames; }
            else { cfg.project_args.push_back(a); ro.project_args.push_back(a); }
        }
        if (use_mcp) {
            ooovio::McpServer server;
            if (!server.Initialize(cfg)) {
                std::fprintf(stderr, "Failed to initialize live MCP play session\n");
                return 1;
            }
            if (!mcp_socket.empty()) return server.RunUnixSocketLoop(mcp_socket, max_frames);
            return server.RunStdioLoop();
        }
        return ooovio::RunProject(ro);
    }

    if (cmd == "run") {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: ooovio run <project.uproject> [options...] [project args...]\n");
            return 1;
        }
        ooovio::RunOptions ro;
        ro.uproject_path = argv[2];
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--headless") ro.headless = true;
            else if (a == "--map" && i + 1 < argc) ro.map_override = argv[++i];
            else if (a == "--module-dir" && i + 1 < argc) ro.module_dir_override = argv[++i];
            else if (a == "--rhi" && i + 1 < argc) {
                std::string b = argv[++i];
                if (b == "metal" || b == "metal3") ro.rhi_backend = ooovio::RHIBackendPreference::Metal3;
                else if (b == "dx12" || b == "d3d12" || b == "directx12") ro.rhi_backend = ooovio::RHIBackendPreference::DirectX12;
                else if (b == "cuda") ro.rhi_backend = ooovio::RHIBackendPreference::CUDA;
                else if (b == "vulkan" || b == "vk") ro.rhi_backend = ooovio::RHIBackendPreference::Vulkan;
                else ro.rhi_backend = ooovio::RHIBackendPreference::Auto;
            }
            else if (a == "--json-log") ro.json_log = true;
            else if (a == "--json-log-file" && i + 1 < argc) { ro.json_log = true; ro.json_log_path = argv[++i]; }
            else if (a == "--dump-scene" && i + 1 < argc) ro.dump_scene_path = argv[++i];
            else if (a == "--screenshot" && i + 1 < argc) ro.screenshot_path = argv[++i];
            else if (a == "--frames" && i + 1 < argc) ro.max_frames = std::atoi(argv[++i]);
            else if (a == "--duration" && i + 1 < argc) ro.max_duration_s = std::atof(argv[++i]);
            else if (a == "--camera-path" && i + 1 < argc) ro.camera_path_json = argv[++i];
            else if (a == "--capture-rgba-stdout") ro.capture_rgba_stdout = true;
            else if (a == "--fixed-dt" && i + 1 < argc) ro.fixed_dt = std::atof(argv[++i]);
            else if (a == "--width" && i + 1 < argc) ro.width = std::atoi(argv[++i]);
            else if (a == "--height" && i + 1 < argc) ro.height = std::atoi(argv[++i]);
            else if (a == "--window-width" && i + 1 < argc) ro.window_width = std::atoi(argv[++i]);
            else if (a == "--window-height" && i + 1 < argc) ro.window_height = std::atoi(argv[++i]);
            else if (a == "--cvar" && i + 1 < argc) {
                std::string kv = argv[++i];
                size_t eq = kv.find('=');
                if (eq != std::string::npos && eq > 0) {
                    ro.cvar_overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
                }
            }
            else if (a == "--dedicated-server") { ro.dedicated_server = true; ro.headless = true; }
            else if (a == "--port" && i + 1 < argc) ro.listen_port = static_cast<uint16_t>(std::atoi(argv[++i]));
            else if (a == "--connect" && i + 1 < argc) {
                std::string hp = argv[++i];
                size_t col = hp.rfind(':');
                if (col != std::string::npos) {
                    ro.connect_host = hp.substr(0, col);
                    ro.connect_port = static_cast<uint16_t>(std::atoi(hp.substr(col + 1).c_str()));
                } else {
                    ro.connect_host = hp;
                    ro.connect_port = 7777;
                }
            }
            else if (a == "--net-key" && i + 1 < argc) ro.net_key_hex = argv[++i];
            else ro.project_args.push_back(a);
        }
        return ooovio::RunProject(ro);
    }

    if (cmd == "import") {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: ooovio import <mesh.glb|mesh.gltf|mesh.obj|mesh.usda|mesh.usdc>\n");
            return 1;
        }
        ooovio::FImportedSceneResult res;
        if (!ooovio::ImportMeshFile(argv[2], res)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", res.error.c_str());
            return 1;
        }
        std::printf("{\"ok\":true,\"import_id\":\"%s\",\"static_meshes\":%zu,\"skeletal_meshes\":%zu,\"materials\":%zu,\"animations\":%zu,\"textures\":%zu}\n",
                    res.import_id.ToString().c_str(), res.static_meshes.size(), res.skeletal_meshes.size(),
                    res.materials.size(), res.animations.size(), res.textures.size());
        return 0;
    }

    if (cmd == "cook-iostore") {
        if (argc < 4) {
            std::fprintf(stderr, "Usage: ooovio cook-iostore <src_dir> <out.utoc> [--codec none|zlib|violz]\n");
            return 1;
        }
        uint32_t codec = 2u; // default VioLZ
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--codec" && i + 1 < argc) {
                std::string c = argv[++i];
                if (c == "none") codec = 0u;
                else if (c == "zlib") codec = 1u;
                else codec = 2u;
            }
        }
        size_t file_cnt = 0;
        std::string err;
        if (!ooovio::PakVFS::CookDirectoryToIoStore(argv[2], argv[3], codec, &file_cnt, &err)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", ooovio::Telemetry::EscapeJson(err).c_str());
            return 1;
        }
        std::printf("{\"ok\":true,\"files_cooked\":%zu,\"codec\":%u,\"utoc_path\":\"%s\"}\n",
                    file_cnt, codec, ooovio::Telemetry::EscapeJson(argv[3]).c_str());
        return 0;
    }

    if (cmd == "cook") {
        if (argc < 4) {
            std::fprintf(stderr, "Usage: ooovio cook <src_dir> <out.pak>\n");
            return 1;
        }
        ooovio::FCookPakStats stats;
        std::string err;
        if (!ooovio::CookDirectoryToPak(argv[2], argv[3], &stats, &err)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            return 1;
        }
        std::printf("{\"ok\":true,\"cook_id\":\"%s\",\"files_cooked\":%zu,\"compressed_files\":%zu,\"total_raw_bytes\":%llu,\"output_pak_bytes\":%llu}\n",
                    stats.cook_id.ToString().c_str(), stats.files_cooked, stats.compressed_files,
                    static_cast<unsigned long long>(stats.total_raw_bytes),
                    static_cast<unsigned long long>(stats.output_pak_bytes));
        return 0;
    }

    if (cmd == "package") {
        if (argc < 4) {
            std::fprintf(stderr, "Usage: ooovio package <project.uproject> [--out-dir <dir>|<out_dir>] [--module-dir <dir>] [--no-iostore] [--app-bundle]\n");
            return 1;
        }
        ooovio::FPackageOptions popts;
        popts.uproject_path = argv[2];
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--out-dir" && i + 1 < argc) popts.output_dir = argv[++i];
            else if (a == "--module-dir" && i + 1 < argc) popts.module_dir_override = argv[++i];
            else if (a == "--no-iostore") popts.build_iostore = false;
            else if (a == "--app-bundle") popts.create_app_bundle = true;
            else if (popts.output_dir.empty() && !a.empty() && a[0] != '-') popts.output_dir = a;
        }
        if (popts.output_dir.empty()) {
            std::fprintf(stderr, "Usage: ooovio package <project.uproject> --out-dir <dir>\n");
            return 1;
        }
        ooovio::FPackageResult pres = ooovio::PackageProject(popts);
        if (!pres.ok) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", ooovio::Telemetry::EscapeJson(pres.error).c_str());
            return 1;
        }
        std::printf("{\"ok\":true,\"package_id\":\"%s\",\"output_dir\":\"%s\",\"packaged_files\":%zu,\"iostore_entries\":%zu,\"total_output_bytes\":%llu,\"manifest_path\":\"%s\",\"launcher_path\":\"%s\",\"app_bundle_path\":\"%s\",\"elapsed_seconds\":%.3f}\n",
                    pres.package_id.ToString().c_str(),
                    ooovio::Telemetry::EscapeJson(pres.output_dir).c_str(),
                    pres.packaged_files, pres.iostore_entries,
                    static_cast<unsigned long long>(pres.total_output_bytes),
                    ooovio::Telemetry::EscapeJson(pres.manifest_path).c_str(),
                    ooovio::Telemetry::EscapeJson(pres.launcher_path).c_str(),
                    ooovio::Telemetry::EscapeJson(pres.app_bundle_path).c_str(),
                    pres.elapsed_seconds);
        return 0;
    }

    if (cmd == "mcp") {
        ooovio::McpServerConfig cfg;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--project" && i + 1 < argc) cfg.uproject_path = argv[++i];
            else if (a == "--map" && i + 1 < argc) cfg.map_override = argv[++i];
            else if (a == "--module-dir" && i + 1 < argc) cfg.module_dir_override = argv[++i];
            else if (a == "--headless") cfg.headless = true;
            else if (a == "--windowed") cfg.headless = false;
            else if (a == "--width" && i + 1 < argc) cfg.width = std::atoi(argv[++i]);
            else if (a == "--height" && i + 1 < argc) cfg.height = std::atoi(argv[++i]);
            else if (a == "--rhi" && i + 1 < argc) {
                std::string b = argv[++i];
                if (b == "metal" || b == "metal3") cfg.rhi_backend = ooovio::RHIBackendPreference::Metal3;
                else if (b == "dx12" || b == "d3d12" || b == "directx12") cfg.rhi_backend = ooovio::RHIBackendPreference::DirectX12;
                else if (b == "cuda") cfg.rhi_backend = ooovio::RHIBackendPreference::CUDA;
                else if (b == "vulkan" || b == "vk") cfg.rhi_backend = ooovio::RHIBackendPreference::Vulkan;
                else cfg.rhi_backend = ooovio::RHIBackendPreference::Auto;
            } else {
                cfg.project_args.push_back(a);
            }
        }
        ooovio::McpServer server;
        if (!server.Initialize(cfg)) {
            std::fprintf(stderr, "Failed to initialize ooovio MCP server\n");
            return 1;
        }
        return server.RunStdioLoop();
    }

    if (cmd == "bench") {
        std::vector<std::string> projects;
        int frames = 12;
        int width = 1280;
        int height = 720;
        std::string rhi_str = "auto";
        ooovio::RHIBackendPreference rhi_pref = ooovio::RHIBackendPreference::Auto;
        std::string golden_dir;
        std::string save_frames_dir;
        std::string out_json_path;
        double min_ssim = 0.90;

        auto splitCsv = [&](const std::string& csv) {
            std::stringstream ss(csv);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) projects.push_back(item);
            }
        };
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--projects" && i + 1 < argc) splitCsv(argv[++i]);
            else if (a == "--project" && i + 1 < argc) projects.push_back(argv[++i]);
            else if (a == "--frames" && i + 1 < argc) frames = std::max(1, std::atoi(argv[++i]));
            else if (a == "--width" && i + 1 < argc) width = std::max(64, std::atoi(argv[++i]));
            else if (a == "--height" && i + 1 < argc) height = std::max(64, std::atoi(argv[++i]));
            else if (a == "--golden-dir" && i + 1 < argc) golden_dir = argv[++i];
            else if (a == "--min-ssim" && i + 1 < argc) min_ssim = std::atof(argv[++i]);
            else if (a == "--save-frames" && i + 1 < argc) save_frames_dir = argv[++i];
            else if (a == "--out-json" && i + 1 < argc) out_json_path = argv[++i];
            else if (a == "--rhi" && i + 1 < argc) {
                rhi_str = argv[++i];
                if (rhi_str == "metal" || rhi_str == "metal3") rhi_pref = ooovio::RHIBackendPreference::Metal3;
                else if (rhi_str == "vulkan" || rhi_str == "vk") rhi_pref = ooovio::RHIBackendPreference::Vulkan;
                else if (rhi_str == "dx12" || rhi_str == "d3d12") rhi_pref = ooovio::RHIBackendPreference::DirectX12;
                else if (rhi_str == "cuda") rhi_pref = ooovio::RHIBackendPreference::CUDA;
                else rhi_pref = ooovio::RHIBackendPreference::Auto;
            }
        }
        if (projects.empty()) {
            std::fprintf(stderr, "Usage: ooovio bench --projects <p1.uproject,p2.uproject,...> [--frames N] [--width W] [--height H] [--rhi auto|metal|vulkan]\n");
            return 1;
        }
        if (!save_frames_dir.empty()) {
            std::error_code ec;
            fs::create_directories(save_frames_dir, ec);
        }

        auto callMcpTool = [](ooovio::McpServer& srv, int id, const std::string& name, const std::string& args_json) -> std::string {
            std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                              ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                              "\",\"arguments\":" + args_json + "}}";
            std::string resp = srv.HandleJsonRpcMessage(req);
            TSharedPtr<FJsonObject> root;
            if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) return "{}";
            const TSharedPtr<FJsonObject>* res = nullptr;
            if (!root->TryGetObjectField(TEXT("result"), res) || !res || !*res) return "{}";
            const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
            if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return "{}";
            if ((*content)[0] && (*content)[0]->Type == EJson::Object) {
                FString txt;
                if ((*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return txt.Std();
            }
            return "{}";
        };

        std::ostringstream report;
        report << "{\"ok\":true,\"rhi\":\"" << ooovio::Telemetry::EscapeJson(rhi_str)
               << "\",\"frames\":" << frames << ",\"width\":" << width << ",\"height\":" << height
               << ",\"projects\":[";
        bool all_ok = true;
        for (size_t pi = 0; pi < projects.size(); ++pi) {
            if (pi > 0) report << ",";
            std::string proj = projects[pi];
            std::string map_ov;
            if (size_t sep = proj.find(":/Game/"); sep != std::string::npos) {
                map_ov = proj.substr(sep + 1);
                proj = proj.substr(0, sep);
            }
            const std::string stem = fs::path(proj).stem().string();
            ooovio::McpServerConfig cfg;
            cfg.uproject_path = proj;
            cfg.map_override = map_ov;
            cfg.headless = true;
            cfg.width = width;
            cfg.height = height;
            cfg.rhi_backend = rhi_pref;

            ooovio::McpServer srv;
            if (!srv.Initialize(cfg)) {
                all_ok = false;
                report << "{\"ok\":false,\"project\":\"" << ooovio::Telemetry::EscapeJson(proj)
                       << "\",\"error\":\"Failed to initialize project session\"}";
                continue;
            }
            (void)srv.HandleJsonRpcMessage(
                "{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"clientInfo\":{\"name\":\"ooovio-bench\",\"version\":\"1\"}}}");
            std::string bench_json = callMcpTool(srv, 1, "render_hardware_benchmark",
                "{\"frames\":" + std::to_string(frames) + ",\"warmup_frames\":2}");
            std::string prof_json = callMcpTool(srv, 2, "profiler_pass_breakdown", "{\"render_fresh_frame\":false}");
            std::string saved_frame;
            std::string ssim_json = "null";
            bool ssim_passed = true;
            if (!save_frames_dir.empty() || !golden_dir.empty()) {
                saved_frame = !save_frames_dir.empty()
                    ? (fs::path(save_frames_dir) / (stem + ".png")).string()
                    : (fs::temp_directory_path() / ("ooovio_bench_" + stem + ".png")).string();
                (void)callMcpTool(srv, 3, "render_frame_and_capture",
                    "{\"output_path\":\"" + ooovio::Telemetry::EscapeJson(saved_frame) + "\"}");
                if (!golden_dir.empty()) {
                    std::string golden_p = (fs::path(golden_dir) / (stem + ".png")).string();
                    std::error_code ec;
                    if (fs::is_regular_file(golden_p, ec)) {
                        ssim_json = callMcpTool(srv, 4, "render_visual_diff",
                            "{\"image_a\":\"" + ooovio::Telemetry::EscapeJson(golden_p) +
                            "\",\"image_b\":\"" + ooovio::Telemetry::EscapeJson(saved_frame) + "\"}");
                        TSharedPtr<FJsonObject> dobj;
                        double got_ssim = 1.0;
                        if (FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(ssim_json.c_str())), dobj) &&
                            dobj && dobj->TryGetNumberField(TEXT("ssim"), got_ssim)) {
                            if (got_ssim < min_ssim) {
                                ssim_passed = false;
                                all_ok = false;
                            }
                        }
                    }
                }
                if (save_frames_dir.empty()) {
                    std::error_code ec;
                    fs::remove(saved_frame, ec);
                    saved_frame.clear();
                }
            }
            srv.Shutdown();

            report << "{\"ok\":" << (ssim_passed ? "true" : "false")
                   << ",\"name\":\"" << ooovio::Telemetry::EscapeJson(stem)
                   << "\",\"project\":\"" << ooovio::Telemetry::EscapeJson(proj) << "\"";
            if (!map_ov.empty()) report << ",\"map\":\"" << ooovio::Telemetry::EscapeJson(map_ov) << "\"";
            report << ",\"benchmark\":" << bench_json
                   << ",\"breakdown\":" << prof_json
                   << ",\"visual_diff\":" << ssim_json
                   << ",\"ssim_passed\":" << (ssim_passed ? "true" : "false");
            if (!saved_frame.empty()) {
                report << ",\"frame_path\":\"" << ooovio::Telemetry::EscapeJson(saved_frame) << "\"";
            }
            report << "}";
        }
        report << "]}";
        std::string final_json = report.str();
        if (!out_json_path.empty()) {
            std::ofstream of(out_json_path, std::ios::trunc);
            if (of) of << final_json << "\n";
        }
        std::printf("%s\n", final_json.c_str());
        return all_ok ? 0 : 1;
    }

    if (cmd == "test") {
        fs::path exe_dir = fs::weakly_canonical(fs::path(argv[0])).parent_path();
        fs::path test_path = exe_dir / "ooovio-tests";
#ifdef _WIN32
        if (!fs::exists(test_path) && fs::exists(exe_dir / "ooovio-tests.exe")) {
            test_path = exe_dir / "ooovio-tests.exe";
        }
#endif
        std::string test_bin = "\"" + test_path.string() + "\"";
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg.find_first_of(" \t\"") != std::string::npos) {
                std::string quoted = "\"";
                for (char c : arg) {
                    if (c == '"') quoted += "\\\"";
                    else quoted.push_back(c);
                }
                quoted.push_back('"');
                test_bin += " " + quoted;
            } else {
                test_bin += " " + arg;
            }
        }
        return std::system(test_bin.c_str()) == 0 ? 0 : 1;
    }

    std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    PrintUsage();
    return 1;
}
