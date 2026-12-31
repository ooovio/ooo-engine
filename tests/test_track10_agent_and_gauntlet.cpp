#include "test_framework.h"
#include "ooovio/hot_reload.h"
#include "ooovio/mcp_server.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/telemetry.h"
#include "ooovio/vio_audio_ext.h"
#include "ooovio/vio_net_replay.h"
#include "ooovio/zen_package.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Serialization/JsonSerializer.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

static TSharedPtr<FJsonObject> ParseJsonObj(const std::string& s) {
    TSharedPtr<FJsonObject> o;
    auto r = TJsonReaderFactory<>::Create(FString(s));
    FJsonSerializer::Deserialize(r, o);
    return o;
}

static TSharedPtr<FJsonObject> CallMcpTool(ooovio::McpServer& srv, int id,
                                           const std::string& name, const std::string& args_json) {
    std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                      ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                      "\",\"arguments\":" + args_json + "}}";
    auto root = ParseJsonObj(srv.HandleJsonRpcMessage(req));
    if (!root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res_ptr = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res_ptr) || !res_ptr || !res_ptr->IsValid()) return nullptr;
    bool is_err = false;
    (*res_ptr)->TryGetBoolField(TEXT("isError"), is_err);
    if (is_err) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res_ptr)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    FString txt;
    (*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt);
    return ParseJsonObj(txt.Std());
}

} // namespace

OOOVIO_TEST(Track10_HotReloadStatePreserveReplayVisualAssertAndUnixSocketMcp) {
    using namespace ooovio;

    // 1. FVioModuleHotReloader UProperty & transform state snapshot/restore by UUIDv7
    auto world = std::make_unique<UWorld>();
    AActor* a1 = world->SpawnActor<AActor>(FVector(123.0, -45.0, 67.0), FRotator(10.0, 20.0, 30.0));
    auto* root_sc = NewObject<USceneComponent>(a1, TEXT("TestRoot"));
    a1->SetRootComponent(root_sc);
    root_sc->RegisterComponent();
    a1->SetActorLocationAndRotation(FVector(123.0, -45.0, 67.0), FRotator(10.0, 20.0, 30.0));
    a1->SetActorScale3D(FVector(1.5, 2.0, 0.5));
    auto snap = FVioModuleHotReloader::SnapshotWorldPropertyState(world.get());
    CHECK(snap.find(a1->ObjectId) != snap.end());

    // Mutate actor, then restore from snapshot
    a1->SetActorLocation(FVector(999.0, 999.0, 999.0));
    a1->SetActorScale3D(FVector(4.0, 4.0, 4.0));
    size_t restored = FVioModuleHotReloader::RestoreWorldPropertyState(world.get(), snap);
    CHECK(restored >= 1u);
    CHECK_NEAR(a1->GetActorLocation().X, 123.0, 1e-3);
    CHECK_NEAR(a1->GetActorLocation().Y, -45.0, 1e-3);
    CHECK_NEAR(a1->GetActorLocation().Z, 67.0, 1e-3);
    CHECK_NEAR(a1->GetActorScale3D().X, 1.5, 1e-3);

    // 2. EvaluateReplayVisualAssertion (identical -> SSIM=1.0 pass; budget exceeded -> fail)
    std::vector<uint8_t> img(64 * 64 * 4, 180u);
    auto pass_res = EvaluateReplayVisualAssertion(img.data(), img.data(), 64, 64, 0.98, 16.0, 4.2, 2048.0, 120.0);
    CHECK(pass_res.passed);
    CHECK_NEAR(pass_res.ssim, 1.0, 1e-4);

    auto fail_budget = EvaluateReplayVisualAssertion(img.data(), img.data(), 64, 64, 0.98, 5.0, 12.5, 2048.0, 120.0);
    CHECK(!fail_budget.passed);

    // 3. Live Unix-domain socket MCP loop (`ooovio play --mcp --mcp-socket`)
#ifndef _WIN32
    std::string sock_path = "/tmp/ooovio_mcp_sock_" + Uuid7::New().ToString().substr(0, 8) + ".sock";
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    CHECK(srv.Initialize(cfg));

    std::thread srv_thread([&]() {
        srv.RunUnixSocketLoop(sock_path, 400);
    });

    // Wait briefly for socket bind
    int cfd = -1;
    for (int attempt = 0; attempt < 50; ++attempt) {
        cfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
        ::close(cfd);
        cfd = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(cfd >= 0);
    if (cfd >= 0) {
        std::string init_req = "{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"initialize\",\"params\":{}}\n";
        CHECK(::send(cfd, init_req.data(), init_req.size(), 0) == static_cast<ssize_t>(init_req.size()));
        std::string init_resp;
        char init_buf[4096];
        for (int tries = 0; tries < 200 && init_resp.find('\n') == std::string::npos; ++tries) {
            ssize_t n = ::recv(cfd, init_buf, sizeof(init_buf), 0);
            if (n > 0) init_resp.append(init_buf, static_cast<size_t>(n));
            else std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(init_resp.find("protocolVersion") != std::string::npos);

        std::string req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}\n";
        CHECK(::send(cfd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
        std::string resp;
        char buf[8192];
        for (int tries = 0; tries < 200 && resp.find('\n') == std::string::npos; ++tries) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n > 0) resp.append(buf, static_cast<size_t>(n));
            else std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(resp.find("profile_gpu_passes") != std::string::npos);
        CHECK(resp.find("replay_assert_visual") != std::string::npos);

        std::string bye = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"__vio_shutdown\"}\n";
        (void)::send(cfd, bye.data(), bye.size(), 0);
        // Wait briefly for server ack before closing fd to avoid SIGPIPE
        (void)::recv(cfd, buf, sizeof(buf), 0);
        ::close(cfd);
    }
    if (srv_thread.joinable()) srv_thread.join();
    srv.Shutdown();
    ::unlink(sock_path.c_str());
#endif
}

OOOVIO_TEST(Track10_VioShowcase5thProjectCookedIoStoreFullPipeline) {
    using namespace ooovio;

    // Build clean 5th project "VioShowcase" cooked into VioLZ IoStore (.utoc/.ucas)
    fs::path root = fs::temp_directory_path() / ("VioShowcase_test_" + Uuid7::New().ToString().substr(0, 8));
    fs::path content_dir = root / "Content";
    fs::path paks_dir = root / "Paks";
    fs::create_directories(content_dir / "Config");
    fs::create_directories(paks_dir);
    {
        std::ofstream mf(content_dir / "Config" / "VioShowcase.json");
        mf << "{\"project\":\"VioShowcase\",\"version\":1,\"scene\":\"NeonMonolithHall\",\"features\":[\"HWRT\",\"ClearCoat\",\"ContactShadows\",\"MetaSound\",\"Replay\"]}";
    }
    size_t cooked_files = 0;
    std::string err;
    fs::path utoc_path = paks_dir / "VioShowcase.utoc";
    CHECK(PakVFS::CookDirectoryToIoStore(content_dir.string(), utoc_path.string(), 2u, &cooked_files, &err));
    CHECK_EQ(cooked_files, 1u);

    PakVFS::Get().UnmountAll();
    CHECK_EQ(PakVFS::Get().MountDirectory(paks_dir.string()), 1u);
    std::vector<uint8_t> cfg_bytes;
    CHECK(PakVFS::Get().ReadFile("/Game/Config/VioShowcase.json", cfg_bytes));
    std::string cfg_str(cfg_bytes.begin(), cfg_bytes.end());
    CHECK(cfg_str.find("NeonMonolithHall") != std::string::npos);

    // Launch live Metal 3 MCP session, populate VioShowcase (emissive monoliths, clear-coat sphere, HUD, MetaSound)
    McpServer srv;
    McpServerConfig mcfg{};
    mcfg.headless = true;
    mcfg.width = 256;
    mcfg.height = 144;
    CHECK(srv.Initialize(mcfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    CHECK(CallMcpTool(srv, 1, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"box\",\"size_cm\":140,\"location\":[260,-110,90],\"scale\":[0.5,0.5,2.2],\"color\":[0.08,2.8,3.2,1.0],\"roughness\":0.2}").IsValid());
    CHECK(CallMcpTool(srv, 2, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"sphere\",\"size_cm\":90,\"location\":[260,80,70],\"color\":[0.92,0.22,0.16,1.0],\"roughness\":0.18,\"metallic\":0.85}").IsValid());
    CHECK(CallMcpTool(srv, 3, "ui_create_widget",
        "{\"title\":\"VioShowcase 5th Project\",\"rich_text\":\"Cooked IoStore VioLZ | <color=#55FFFF>LIVE</>\",\"slider_value\":0.85,\"checked\":true}").IsValid());
    CHECK(CallMcpTool(srv, 4, "camera_set_view",
        "{\"location\":[-180,0,150],\"look_at\":[260,0,75],\"fov\":60}").IsValid());

    // Attach lock-free MetaSound ambient drone and verify audio output
    auto drone = std::make_shared<FVioMetaSoundGraph>();
    Uuid7 osc = drone->AddNode(EVioMetaSoundNodeType::Oscillator, 110.0f, 0.35f, 0.0f);
    Uuid7 pan = drone->AddNode(EVioMetaSoundNodeType::SpatialPanner, 0.0f, 0.8f);
    CHECK(drone->Connect(osc, pan));
    CHECK(drone->SetOutputNode(pan));
    float audio_blk[256]{};
    drone->ProcessBlock(audio_blk, 128, 48000);
    double e = 0.0;
    for (float s : audio_blk) e += s * s;
    CHECK(e > 1e-4);

    // Record deterministic replay, warm up TAA/AutoExposure, capture reference PNG, and assert visual parity SSIM >= 0.98
    fs::path ref_png = root / "vioshowcase_ref.png";
    fs::path rep_file = root / "vioshowcase.vioreplay";
    CHECK(CallMcpTool(srv, 5, "replay_record", "{\"action\":\"start\"}").IsValid());
    CHECK(CallMcpTool(srv, 6, "world_tick", "{\"dt\":0.016,\"steps\":2}").IsValid());
    CHECK(CallMcpTool(srv, 7, "replay_record", "{\"action\":\"step\",\"dt\":0.032}").IsValid());
    CHECK(CallMcpTool(srv, 8, "replay_record", "{\"action\":\"save\",\"path\":\"" + Telemetry::EscapeJson(rep_file.string()) + "\"}").IsValid());
    CHECK(CallMcpTool(srv, 81, "console_set_cvar", "{\"name\":\"r.VioTAA\",\"int_val\":0}").IsValid());
    CHECK(CallMcpTool(srv, 82, "console_set_cvar", "{\"name\":\"r.AutoExposure\",\"int_val\":0}").IsValid());
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        CHECK(CallMcpTool(srv, 9, "render_frame_and_capture", "{\"output_path\":\"" + Telemetry::EscapeJson(ref_png.string()) + "\"}").IsValid());
        CHECK(fs::exists(ref_png) && fs::file_size(ref_png) > 1000);

        auto va = CallMcpTool(srv, 11, "replay_assert_visual",
            "{\"reference_png_path\":\"" + Telemetry::EscapeJson(ref_png.string()) + "\",\"min_ssim\":0.98,\"max_frame_ms\":500.0,\"max_rss_mb\":4096.0}");
        CHECK(va.IsValid());
        bool va_passed = false;
        double va_ssim = 0.0;
        CHECK(va->TryGetBoolField(TEXT("passed"), va_passed) && va_passed);
        CHECK(va->TryGetNumberField(TEXT("ssim"), va_ssim) && va_ssim >= 0.98);
    }
    CHECK(CallMcpTool(srv, 10, "replay_play", "{\"path\":\"" + Telemetry::EscapeJson(rep_file.string()) + "\",\"seek_time_s\":0.032}").IsValid());

    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        auto gp = CallMcpTool(srv, 12, "profile_gpu_passes", "{}");
        CHECK(gp.IsValid());
    }
    auto pm = CallMcpTool(srv, 13, "profile_memory_breakdown", "{}");
    CHECK(pm.IsValid());

    srv.Shutdown();
    PakVFS::Get().UnmountAll();
    std::error_code ec;
    fs::remove_all(root, ec);
}
