#include "test_framework.h"
#include "ooo/builder.h"
#include "ooo/engine_paths.h"
#include "ooo/mcp_server.h"
#include "ooo/telemetry.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace fs = std::filesystem;
using namespace ooo;

namespace {

bool WriteFileText(const fs::path& p, const std::string& content) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    return static_cast<bool>(f);
}

struct McpCallOut {
    bool has_envelope = false;
    bool is_error = false;
    std::string text;
    TSharedPtr<FJsonObject> json;
};

McpCallOut CallMcpToolRaw(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    McpCallOut out;
    std::ostringstream req;
    req << R"({"jsonrpc":"2.0","id":)" << id
        << R"(,"method":"tools/call","params":{"name":")" << name
        << R"(","arguments":)" << args_json << "}}";
    const std::string reply = srv.HandleJsonRpcMessage(req.str());
    TSharedPtr<FJsonObject> env;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(reply)), env) || !env.IsValid()) {
        return out;
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!env->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !res_obj->IsValid()) {
        return out;
    }
    out.has_envelope = true;
    bool is_err = false;
    if ((*res_obj)->TryGetBoolField(TEXT("isError"), is_err)) {
        out.is_error = is_err;
    }
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if ((*res_obj)->TryGetArrayField(TEXT("content"), content) && content && !content->IsEmpty()) {
        FString txt;
        if ((*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) {
            out.text = txt.Std();
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), out.json);
        }
    }
    return out;
}

#ifndef _WIN32
std::string ResolveCliBinaryPathForBuildTests() {
    std::error_code ec;
    std::vector<fs::path> candidates;
#if defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            candidates.push_back(fs::path(buf.c_str()).parent_path() / "ooo");
        }
    }
#else
    char buf[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        candidates.push_back(fs::path(buf).parent_path() / "ooo");
    }
#endif
    candidates.push_back(fs::current_path(ec) / "build" / "ooo");
    candidates.push_back(fs::current_path(ec) / "build_cmake" / "ooo");
    const fs::path root = ResolveEngineRootPath();
    candidates.push_back(root / "build" / "ooo");
    candidates.push_back(root / "build_cmake" / "ooo");
    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec)) return c.string();
    }
    return {};
}

struct McpSubprocessSessionResult {
    bool ran = false;
    int exit_code = -1;
    std::vector<std::string> stdout_frames;
    std::string raw_stdout;
    std::string raw_stderr;
};

// Runs a fresh `ooo mcp --headless` process over Content-Length framed stdin/stdout pipes
// and captures stdout & stderr completely separately to verify transport isolation & restarts.
McpSubprocessSessionResult RunFreshMcpSession(const std::string& cli_bin, const std::vector<std::string>& requests) {
    McpSubprocessSessionResult out;
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0) return out;
    if (::pipe(out_pipe) != 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); return out; }
    if (::pipe(err_pipe) != 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        return out;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        return out;
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        ::execl(cli_bin.c_str(), cli_bin.c_str(), "mcp", "--headless", static_cast<char*>(nullptr));
        ::_exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    // Write all Content-Length framed requests and close stdin so the child exits cleanly after answering
    std::string payload;
    for (const auto& r : requests) {
        payload += "Content-Length: " + std::to_string(r.size()) + "\r\n\r\n" + r;
    }
    size_t sent = 0;
    while (sent < payload.size()) {
        ssize_t n = ::write(in_pipe[1], payload.data() + sent, payload.size() - sent);
        if (n > 0) sent += static_cast<size_t>(n);
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    ::close(in_pipe[1]);

    // Drain stdout and stderr concurrently using poll()
    bool out_open = true;
    bool err_open = true;
    while (out_open || err_open) {
        struct pollfd pfds[2]{};
        int nfds = 0;
        if (out_open) { pfds[nfds].fd = out_pipe[0]; pfds[nfds].events = POLLIN; ++nfds; }
        if (err_open) { pfds[nfds].fd = err_pipe[0]; pfds[nfds].events = POLLIN; ++nfds; }
        int pr = ::poll(pfds, static_cast<nfds_t>(nfds), 60000);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) break;
        char buf[4096];
        for (int i = 0; i < nfds; ++i) {
            if (pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                ssize_t n = ::read(pfds[i].fd, buf, sizeof(buf));
                if (n > 0) {
                    if (pfds[i].fd == out_pipe[0]) out.raw_stdout.append(buf, static_cast<size_t>(n));
                    else out.raw_stderr.append(buf, static_cast<size_t>(n));
                } else if (n == 0 || (n < 0 && errno != EINTR)) {
                    if (pfds[i].fd == out_pipe[0]) out_open = false;
                    else err_open = false;
                }
            }
        }
    }
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int st = 0;
    while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    out.ran = true;
    if (WIFEXITED(st)) out.exit_code = WEXITSTATUS(st);

    // Parse all Content-Length frames from stdout (asserting zero stray non-framed bytes)
    size_t pos = 0;
    while (pos < out.raw_stdout.size()) {
        const size_t sep = out.raw_stdout.find("\r\n\r\n", pos);
        if (sep == std::string::npos) break;
        const std::string hdr = out.raw_stdout.substr(pos, sep - pos);
        const size_t cl = hdr.find("Content-Length:");
        if (cl == std::string::npos) break;
        const size_t len = static_cast<size_t>(std::strtoull(hdr.c_str() + cl + 15, nullptr, 10));
        if (sep + 4u + len > out.raw_stdout.size()) break;
        out.stdout_frames.push_back(out.raw_stdout.substr(sep + 4u, len));
        pos = sep + 4u + len;
    }
    return out;
}
#endif

} // namespace

// ============================================================================
// Issue #85: Wait Status Decoding & Compiler/Linker Diagnostic Extraction
// ============================================================================
OOO_TEST(Issue85_WaitStatusDecodingAndDiagnosticExtraction) {
#ifndef _WIN32
    // POSIX wait status encoding: exit code N is stored in (N << 8); 256 == exit 1!
    {
        auto r0 = DecodeSubprocessWaitStatus(0 << 8, false);
        CHECK(r0.kind == EBuildProcessStatusKind::Exited);
        CHECK_EQ(r0.exit_code, 0);
        CHECK(r0.Succeeded());
        CHECK_EQ(FormatBuildProcessStatus(r0), std::string("exit 0"));

        auto r1 = DecodeSubprocessWaitStatus(1 << 8, false); // raw 256 -> exit 1!
        CHECK(r1.kind == EBuildProcessStatusKind::Exited);
        CHECK_EQ(r1.exit_code, 1);
        CHECK(!r1.Succeeded());
        CHECK_EQ(FormatBuildProcessStatus(r1), std::string("exit 1"));

        auto rsig = DecodeSubprocessWaitStatus(SIGKILL, false);
        CHECK(rsig.kind == EBuildProcessStatusKind::Signaled);
        CHECK_EQ(rsig.signal_number, SIGKILL);
        CHECK_EQ(FormatBuildProcessStatus(rsig), std::string("signal " + std::to_string(SIGKILL)));

        auto rfail = DecodeSubprocessWaitStatus(-1, false);
        CHECK(rfail.kind == EBuildProcessStatusKind::LaunchFailed);
        CHECK_EQ(FormatBuildProcessStatus(rfail), std::string("launch failed"));

        auto rl = DecodeSubprocessWaitStatus(0, true);
        CHECK(rl.kind == EBuildProcessStatusKind::LaunchFailed);
    }
#else
    {
        auto r0 = DecodeSubprocessWaitStatus(0, false);
        CHECK(r0.kind == EBuildProcessStatusKind::Exited && r0.exit_code == 0 && r0.Succeeded());
        auto r2 = DecodeSubprocessWaitStatus(2, false);
        CHECK(r2.kind == EBuildProcessStatusKind::Exited && r2.exit_code == 2);
        CHECK_EQ(FormatBuildProcessStatus(r2), std::string("exit 2"));
        auto rl = DecodeSubprocessWaitStatus(0, true);
        CHECK(rl.kind == EBuildProcessStatusKind::LaunchFailed);
        CHECK_EQ(FormatBuildProcessStatus(rl), std::string("launch failed"));
    }
#endif

    // Clang ANSI-colored diagnostic extraction
    const std::string clang_out =
        "In file included from Foo.cpp:1:\n"
        "\x1b[1mCanary.cpp:1:2: \x1b[31merror:\x1b[0m OOO_EXPECTED_TEST_FAILURE\n"
        "#error OOO_EXPECTED_TEST_FAILURE\n"
        " ^\n";
    const std::string cdiag = ExtractFirstCompilerDiagnostic(clang_out, 320u);
    CHECK(cdiag.find("Canary.cpp:1:2: error: OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
    CHECK(cdiag.find('\x1b') == std::string::npos);

    // MSVC output preceded by /showIncludes lines
    const std::string msvc_out =
        "Canary.cpp\r\n"
        "Note: including file: C:\\proj\\Include\\Foo.h\r\n"
        "C:\\proj\\Canary.cpp(1): fatal error C1189: #error:  OOO_EXPECTED_TEST_FAILURE\r\n";
    const std::string mdiag = ExtractFirstCompilerDiagnostic(msvc_out, 320u);
    CHECK(mdiag.find("fatal error C1189") != std::string::npos);
    CHECK(mdiag.find("OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
    CHECK(mdiag.find("Note: including file") == std::string::npos);

    // macOS ld Undefined symbols joins the symbol name line
    const std::string ld_out =
        "Undefined symbols for architecture arm64:\n"
        "  \"MissingSym::Run()\", referenced from:\n"
        "      _main in Canary.cpp.o\n";
    const std::string ldiag = ExtractFirstCompilerDiagnostic(ld_out, 320u);
    CHECK(ldiag.find("Undefined symbols") != std::string::npos);
    CHECK(ldiag.find("MissingSym::Run()") != std::string::npos);

    // Length bounding
    const std::string huge_out = "Canary.cpp:1:2: error: " + std::string(600u, 'X') + "\n";
    const std::string bdiag = ExtractFirstCompilerDiagnostic(huge_out, 120u);
    CHECK(bdiag.size() <= 120u);
    CHECK(bdiag.size() >= 10u);
    CHECK(bdiag.substr(bdiag.size() - 3u) == "...");
}

// ============================================================================
// Issue #85: Real Compiler Failure Diagnostics, Simultaneous TUs & MCP Stdio
// ============================================================================
OOO_TEST(Issue85_SingleAndSimultaneousCompileFailuresAndMcpStdioIsolation) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue85_" + Uuid7::New().ToString());
    const fs::path p1_dir = tmp_root / "SingleErr";
    const fs::path p1_uproj = p1_dir / "Canary.uproject";
    const fs::path p1_cpp = p1_dir / "Source" / "Canary" / "Canary.cpp";
    const std::string uproj_json =
        R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"Canary","Type":"Runtime","LoadingPhase":"Default"}]})";
    CHECK(WriteFileText(p1_uproj, uproj_json));
    CHECK(WriteFileText(p1_cpp, "#error OOO_EXPECTED_TEST_FAILURE\n"));

    // 1. Direct BuildProject reports decoded exit code + diagnostic marker
    {
        BuildOptions bo;
        bo.uproject_path = p1_uproj.string();
        bo.output_dir = (tmp_root / "Out1").string();
        bo.clean = true;
        BuildResult br = BuildProject(bo);
        CHECK(!br.ok);
        CHECK_EQ(br.failures.size(), 1u);
        if (!br.failures.empty()) {
            CHECK(br.failures[0].status_kind == EBuildProcessStatusKind::Exited);
#ifndef _WIN32
            CHECK_EQ(br.failures[0].exit_code, 1);
            CHECK(br.error.find("(exit 1)") != std::string::npos);
            CHECK(br.error.find("exit 256") == std::string::npos);
#else
            CHECK(br.failures[0].exit_code != 0);
#endif
            CHECK(br.failures[0].diagnostic.find("OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
            CHECK(br.failures[0].diagnostic.find("Canary.cpp") != std::string::npos);
        }
        CHECK(br.error.find("OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
    }

    // 2. MCP project_rebuild_and_hot_reload returns isError=true, decoded exit 1, marker, and structured failures
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    {
        auto res = CallMcpToolRaw(srv, 1, "project_rebuild_and_hot_reload",
            R"({"uproject_path":")" + Telemetry::EscapeJson(p1_uproj.string()) + R"("})");
        CHECK(res.has_envelope);
        CHECK(res.is_error);
        CHECK(res.json.IsValid());
        if (res.json.IsValid()) {
            CHECK(!res.json->GetBoolField(TEXT("ok")));
            const std::string err = res.json->GetStringField(TEXT("error")).Std();
            CHECK(err.find("OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
#ifndef _WIN32
            CHECK(err.find("(exit 1)") != std::string::npos);
            CHECK(err.find("exit 256") == std::string::npos);
#endif
            const TArray<TSharedPtr<FJsonValue>>* fails = nullptr;
            CHECK(res.json->TryGetArrayField(TEXT("failures"), fails) && fails && fails->Num() == 1);
            if (fails && fails->Num() == 1) {
                auto fo = (*fails)[0]->AsObject();
                CHECK_EQ(fo->GetStringField(TEXT("status")).Std(), std::string("exited"));
#ifndef _WIN32
                CHECK_EQ(static_cast<int>(fo->GetNumberField(TEXT("exit_code"))), 1);
#else
                CHECK(static_cast<int>(fo->GetNumberField(TEXT("exit_code"))) != 0);
#endif
                CHECK(fo->GetStringField(TEXT("diagnostic")).Std().find("OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
            }
        }
    }

    // 3. Missing include via project_load reports decoded exit + missing header diagnostic
    {
        const fs::path p2_dir = tmp_root / "MissingInc";
        const fs::path p2_uproj = p2_dir / "Canary.uproject";
        const fs::path p2_cpp = p2_dir / "Source" / "Canary" / "Canary.cpp";
        CHECK(WriteFileText(p2_uproj, uproj_json));
        CHECK(WriteFileText(p2_cpp, "#include \"DefinitelyMissingHeader_Issue85.h\"\n"));

        auto res = CallMcpToolRaw(srv, 2, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(p2_uproj.string()) + R"("})");
        CHECK(res.has_envelope && res.is_error && res.json.IsValid());
        if (res.json.IsValid()) {
            const std::string err = res.json->GetStringField(TEXT("error")).Std();
            CHECK(err.find("DefinitelyMissingHeader_Issue85.h") != std::string::npos);
#ifndef _WIN32
            CHECK(err.find("(exit 1)") != std::string::npos);
            CHECK(err.find("exit 256") == std::string::npos);
#endif
        }
    }

    // 4. Two simultaneous compiler errors in parallel TUs: zero stream corruption / interleaving
    {
        const fs::path p3_dir = tmp_root / "DualErr";
        const fs::path p3_uproj = p3_dir / "Canary.uproject";
        CHECK(WriteFileText(p3_uproj, uproj_json));
        CHECK(WriteFileText(p3_dir / "Source" / "Canary" / "AlphaFail.cpp", "#error OOO_MARKER_ALPHA_85\n"));
        CHECK(WriteFileText(p3_dir / "Source" / "Canary" / "BetaFail.cpp", "#error OOO_MARKER_BETA_85\n"));

        auto res = CallMcpToolRaw(srv, 3, "project_rebuild_and_hot_reload",
            R"({"uproject_path":")" + Telemetry::EscapeJson(p3_uproj.string()) + R"("})");
        CHECK(res.has_envelope && res.is_error && res.json.IsValid());
        if (res.json.IsValid()) {
            const std::string err = res.json->GetStringField(TEXT("error")).Std();
            CHECK(err.find("OOO_MARKER_ALPHA_85") != std::string::npos);
            CHECK(err.find("OOO_MARKER_BETA_85") != std::string::npos);
            const TArray<TSharedPtr<FJsonValue>>* fails = nullptr;
            CHECK(res.json->TryGetArrayField(TEXT("failures"), fails) && fails && fails->Num() == 2);
            if (fails && fails->Num() == 2) {
                const std::string d0 = (*fails)[0]->AsObject()->GetStringField(TEXT("diagnostic")).Std();
                const std::string d1 = (*fails)[1]->AsObject()->GetStringField(TEXT("diagnostic")).Std();
                // Sorted deterministically: AlphaFail.cpp then BetaFail.cpp, completely isolated streams
                CHECK(d0.find("OOO_MARKER_ALPHA_85") != std::string::npos);
                CHECK(d0.find("OOO_MARKER_BETA_85") == std::string::npos);
                CHECK(d1.find("OOO_MARKER_BETA_85") != std::string::npos);
                CHECK(d1.find("OOO_MARKER_ALPHA_85") == std::string::npos);
            }
        }
    }

    srv.Shutdown();

#ifndef _WIN32
    // 5. Real MCP stdio subprocess transport isolation: zero compiler stderr leaked onto stdout or stderr
    const std::string cli_bin = ResolveCliBinaryPathForBuildTests();
    if (!cli_bin.empty()) {
        std::vector<std::string> reqs = {
            R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
            std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_rebuild_and_hot_reload","arguments":{"uproject_path":")") +
                Telemetry::EscapeJson(p1_uproj.string()) + R"("}}})"
        };
        auto proc = RunFreshMcpSession(cli_bin, reqs);
        CHECK(proc.ran);
        CHECK_EQ(proc.exit_code, 0);
        CHECK_EQ(proc.stdout_frames.size(), 2u);
        if (proc.stdout_frames.size() == 2u) {
            TSharedPtr<FJsonObject> env;
            CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(proc.stdout_frames[1])), env) && env.IsValid());
            CHECK(proc.stdout_frames[1].find("OOO_EXPECTED_TEST_FAILURE") != std::string::npos);
            CHECK(proc.stdout_frames[1].find("(exit 1)") != std::string::npos);
            CHECK(proc.stdout_frames[1].find("exit 256") == std::string::npos);
        }
        // Raw compiler stderr must NOT leak to parent stderr (it was captured cleanly in the worker pipe)
        CHECK(proc.raw_stderr.find("OOO_EXPECTED_TEST_FAILURE") == std::string::npos);
    }
#endif

    std::error_code ec;
    fs::remove_all(tmp_root, ec);
}

// ============================================================================
// Issue #84: Stale Binary Cache Invalidation Across All Inputs & Process Restart
// ============================================================================
OOO_TEST(Issue84_StaleCacheInvalidationAllInputsAndProcessRestart) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue84_" + Uuid7::New().ToString());
    const fs::path proj_dir = tmp_root / "CanaryProj";
    const fs::path ext_inc_dir = tmp_root / "ext_inc";
    const fs::path uproj_path = proj_dir / "Canary.uproject";
    const fs::path canary_cpp = proj_dir / "Source" / "Canary" / "Canary.cpp";
    const fs::path in_tree_hdr = proj_dir / "Source" / "Canary" / "CanaryVal.h";
    const fs::path ext_hdr = ext_inc_dir / "ExtVal.h";

    const std::string single_mod_uproj =
        R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"Canary","Type":"Runtime","LoadingPhase":"Default"}]})";
    const std::string valid_cpp =
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Canary, \"Canary\");\n";

    CHECK(WriteFileText(uproj_path, single_mod_uproj));
    CHECK(WriteFileText(canary_cpp, valid_cpp));

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    const std::string rebuild_args = R"({"uproject_path":")" + Telemetry::EscapeJson(uproj_path.string()) + R"("})";
    std::string cached_mod_dir;

    // 1. Valid source, empty cache -> ok=true, rebuilt=true
    {
        auto r = CallMcpToolRaw(srv, 1, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid());
        if (r.json.IsValid()) {
            CHECK(r.json->GetBoolField(TEXT("ok")));
            CHECK(r.json->GetBoolField(TEXT("rebuilt")));
            cached_mod_dir = r.json->GetStringField(TEXT("module_dir")).Std();
        }
        CHECK(!cached_mod_dir.empty());
    }

    // Load project and spawn a sentinel actor via MCP to verify failed rebuilds/loads keep live world intact
    {
        auto lr = CallMcpToolRaw(srv, 2, "project_load", rebuild_args);
        CHECK(lr.has_envelope && !lr.is_error && lr.json.IsValid() && lr.json->GetBoolField(TEXT("ok")));
    }
    Uuid7 sentinel_id = Uuid7::Nil();
    {
        auto sp = CallMcpToolRaw(srv, 20, "actor_spawn", R"({"class":"StaticMeshActor","location":[10,20,30]})");
        CHECK(sp.has_envelope && !sp.is_error && sp.json.IsValid() && sp.json->GetBoolField(TEXT("ok")));
        if (sp.json.IsValid()) {
            CHECK(Uuid7::FromString(sp.json->GetStringField(TEXT("actor_id")).Std(), sentinel_id));
        }
    }
    CHECK(sentinel_id.IsValid());

    // 2. Unchanged source -> fast manifest cache hit (ok=true, rebuilt=false)
    {
        auto r = CallMcpToolRaw(srv, 3, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid());
        if (r.json.IsValid()) {
            CHECK(r.json->GetBoolField(TEXT("ok")));
            CHECK(!r.json->GetBoolField(TEXT("rebuilt")));
        }
    }

    // 3. Edit Canary.cpp at the SAME path to contain a compile error (#error OOO_AFTER_EDIT)
    CHECK(WriteFileText(canary_cpp, "#error OOO_AFTER_EDIT\n"));

    // In-process rebuild MUST fail, report OOO_AFTER_EDIT, and keep live world + sentinel intact!
    {
        auto r = CallMcpToolRaw(srv, 4, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && r.is_error && r.json.IsValid());
        if (r.json.IsValid()) {
            CHECK(!r.json->GetBoolField(TEXT("ok")));
            CHECK(r.json->GetStringField(TEXT("error")).Std().find("OOO_AFTER_EDIT") != std::string::npos);
        }
        auto* still_alive = Cast<AActor>(ObjectRegistry::Get().FindObjectById(sentinel_id));
        CHECK(still_alive != nullptr && !still_alive->IsGarbage());
    }

    // Subsequent project_load at the same path MUST also fail (never silently reuse stale cached binary!)
    {
        auto lr = CallMcpToolRaw(srv, 5, "project_load", rebuild_args);
        CHECK(lr.has_envelope && lr.is_error && lr.json.IsValid());
        if (lr.json.IsValid()) {
            CHECK(!lr.json->GetBoolField(TEXT("ok")));
            CHECK(lr.json->GetStringField(TEXT("error")).Std().find("OOO_AFTER_EDIT") != std::string::npos);
        }
        auto* still_alive = Cast<AActor>(ObjectRegistry::Get().FindObjectById(sentinel_id));
        CHECK(still_alive != nullptr && !still_alive->IsGarbage());
    }

#ifndef _WIN32
    // 4. Fresh restarted MCP process at the EXACT SAME path MUST also detect the stale cache & fail!
    const std::string cli_bin = ResolveCliBinaryPathForBuildTests();
    if (!cli_bin.empty()) {
        std::vector<std::string> reqs = {
            R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
            std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_rebuild_and_hot_reload","arguments":)") + rebuild_args + "}}",
            std::string(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"project_load","arguments":)") + rebuild_args + "}}"
        };
        auto proc = RunFreshMcpSession(cli_bin, reqs);
        CHECK(proc.ran);
        CHECK_EQ(proc.exit_code, 0);
        CHECK_EQ(proc.stdout_frames.size(), 3u);
        if (proc.stdout_frames.size() == 3u) {
            CHECK(proc.stdout_frames[1].find("OOO_AFTER_EDIT") != std::string::npos);
            CHECK(proc.stdout_frames[1].find("(exit 1)") != std::string::npos);
            CHECK(proc.stdout_frames[2].find("OOO_AFTER_EDIT") != std::string::npos);
            CHECK(proc.stdout_frames[2].find("(exit 1)") != std::string::npos);
        }
    }
#endif

    // 5. Restore valid source including both an in-tree header AND an external sibling header
    CHECK(WriteFileText(in_tree_hdr, "#pragma once\ninline int CanaryInTreeVal() { return 1; }\n"));
    CHECK(WriteFileText(ext_hdr, "#pragma once\ninline int CanaryExtVal() { return 10; }\n"));
    CHECK(WriteFileText(canary_cpp,
        "#include \"Modules/ModuleManager.h\"\n"
        "#include \"CanaryVal.h\"\n"
        "#include \"../../../ext_inc/ExtVal.h\"\n"
        "int CanarySum() { return CanaryInTreeVal() + CanaryExtVal(); }\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Canary, \"Canary\");\n"));
    {
        auto r = CallMcpToolRaw(srv, 6, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
        auto r_hit = CallMcpToolRaw(srv, 7, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r_hit.has_envelope && !r_hit.is_error && r_hit.json.IsValid() && !r_hit.json->GetBoolField(TEXT("rebuilt")));
    }

    // 6. Edit in-tree included header -> must rebuild (rebuilt=true), then cache hit (rebuilt=false)
    CHECK(WriteFileText(in_tree_hdr, "#pragma once\ninline int CanaryInTreeVal() { return 2; }\n"));
    {
        auto r = CallMcpToolRaw(srv, 8, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
        auto r_hit = CallMcpToolRaw(srv, 9, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r_hit.has_envelope && !r_hit.is_error && r_hit.json.IsValid() && !r_hit.json->GetBoolField(TEXT("rebuilt")));
    }

    // 7. Edit external included header outside Source/ -> must rebuild (rebuilt=true), then cache hit
    CHECK(WriteFileText(ext_hdr, "#pragma once\ninline int CanaryExtVal() { return 20; }\n"));
    {
        auto r = CallMcpToolRaw(srv, 10, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
        auto r_hit = CallMcpToolRaw(srv, 11, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r_hit.has_envelope && !r_hit.is_error && r_hit.json.IsValid() && !r_hit.json->GetBoolField(TEXT("rebuilt")));
    }

    // 8. Edit .uproject module list: add second runtime module CanaryExtra, then remove it (verifying pruning)
#if defined(__APPLE__)
    const std::string extra_lib_name = "libCanaryExtra.dylib";
#elif defined(_WIN32)
    const std::string extra_lib_name = "CanaryExtra.dll";
#else
    const std::string extra_lib_name = "libCanaryExtra.so";
#endif
    CHECK(WriteFileText(proj_dir / "Source" / "CanaryExtra" / "CanaryExtra.cpp",
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, CanaryExtra, \"CanaryExtra\");\n"));
    CHECK(WriteFileText(uproj_path,
        R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"Canary","Type":"Runtime","LoadingPhase":"Default"},{"Name":"CanaryExtra","Type":"Runtime","LoadingPhase":"Default"}]})"));
    {
        auto r = CallMcpToolRaw(srv, 12, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
        CHECK(fs::is_regular_file(fs::path(cached_mod_dir) / extra_lib_name));
    }
    CHECK(WriteFileText(uproj_path, single_mod_uproj));
    {
        auto r = CallMcpToolRaw(srv, 13, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
        CHECK(!fs::exists(fs::path(cached_mod_dir) / extra_lib_name));
    }

    // 9. Generated reflection input edits (UCLASS/UPROPERTY header edit + tampered .generated.h in cache)
    const fs::path refl_hdr = proj_dir / "Source" / "Canary" / "CanaryActor.h";
    CHECK(WriteFileText(refl_hdr,
        "#pragma once\n"
        "#include \"GameFramework/Actor.h\"\n"
        "#include \"CanaryActor.generated.h\"\n"
        "UCLASS()\n"
        "class CANARY_API ACanaryActor : public AActor {\n"
        "    GENERATED_BODY()\n"
        "public:\n"
        "    UPROPERTY(EditAnywhere)\n"
        "    int32 CanaryScore = 1;\n"
        "};\n"));
    CHECK(WriteFileText(canary_cpp,
        "#include \"Modules/ModuleManager.h\"\n"
        "#include \"CanaryActor.h\"\n"
        "#include \"CanaryVal.h\"\n"
        "#include \"../../../ext_inc/ExtVal.h\"\n"
        "int CanarySum() { return CanaryInTreeVal() + CanaryExtVal(); }\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Canary, \"Canary\");\n"));
    {
        auto r = CallMcpToolRaw(srv, 14, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
        auto r_hit = CallMcpToolRaw(srv, 15, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r_hit.has_envelope && !r_hit.is_error && r_hit.json.IsValid() && !r_hit.json->GetBoolField(TEXT("rebuilt")));
    }

    // Edit reflected UPROPERTY declaration -> triggers UHT + rebuild
    CHECK(WriteFileText(refl_hdr,
        "#pragma once\n"
        "#include \"GameFramework/Actor.h\"\n"
        "#include \"CanaryActor.generated.h\"\n"
        "UCLASS()\n"
        "class CANARY_API ACanaryActor : public AActor {\n"
        "    GENERATED_BODY()\n"
        "public:\n"
        "    UPROPERTY(EditAnywhere)\n"
        "    int32 CanaryScore = 2;\n"
        "    UPROPERTY(EditAnywhere)\n"
        "    float CanaryHealth = 100.0f;\n"
        "};\n"));
    {
        auto r = CallMcpToolRaw(srv, 16, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
    }

    // Tamper with generated reflection file inside cache -> manifest catches it & rebuilds!
    const fs::path cached_gen_h = fs::path(cached_mod_dir).parent_path().parent_path() /
                                  "Intermediate" / "Ooo" / "Generated" / "Canary" / "CanaryActor.generated.h";
    CHECK(fs::is_regular_file(cached_gen_h));
    {
        std::ofstream gf(cached_gen_h, std::ios::binary | std::ios::app);
        gf << "\n// tampered generated reflection file\n";
    }
    {
        auto r = CallMcpToolRaw(srv, 17, "project_rebuild_and_hot_reload", rebuild_args);
        CHECK(r.has_envelope && !r.is_error && r.json.IsValid() && r.json->GetBoolField(TEXT("rebuilt")));
    }

    // 10. Rapid back-to-back same-millisecond hot-reload burst: every staged shadow copy path must be unique
    {
        std::unordered_set<std::string> seen_shadow_paths;
        for (int burst = 0; burst < 12; ++burst) {
            auto r = CallMcpToolRaw(srv, 100 + burst, "project_rebuild_and_hot_reload", rebuild_args);
            CHECK(r.has_envelope && !r.is_error && r.json.IsValid());
            if (r.json.IsValid()) {
                CHECK(r.json->GetBoolField(TEXT("ok")));
                CHECK(!r.json->GetBoolField(TEXT("rebuilt")));
                const std::string copy_path = r.json->GetStringField(TEXT("reloaded_module")).Std();
                CHECK(!copy_path.empty());
                CHECK(seen_shadow_paths.insert(copy_path).second);
            }
        }
        CHECK_EQ(seen_shadow_paths.size(), 12u);
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    if (!cached_mod_dir.empty()) {
        fs::remove_all(fs::path(cached_mod_dir).parent_path().parent_path(), ec);
    }
}
