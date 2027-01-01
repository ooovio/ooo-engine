#include "test_framework.h"
#include "ooo/builder.h"
#include "ooo/engine_host.h"
#include "ooo/engine_paths.h"
#include "ooo/mcp_server.h"
#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ue/Hash/Blake3.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace ooo;

namespace {

bool WriteTextFile(const fs::path& p, const std::string& content) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    return static_cast<bool>(f);
}

std::string BytesToLowerHex(const uint8_t* data, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2u] = kHex[(data[i] >> 4) & 0xFu];
        out[i * 2u + 1u] = kHex[data[i] & 0xFu];
    }
    return out;
}

std::string ComputeFileBlake3(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    OooBlake3Hasher h;
    ooo_blake3_init(&h);
    char buf[16384];
    while (f) {
        f.read(buf, sizeof(buf));
        std::streamsize n = f.gcount();
        if (n > 0) ooo_blake3_update(&h, buf, static_cast<size_t>(n));
    }
    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    return BytesToLowerHex(digest, 32);
}

struct McpCallResp {
    bool has_envelope = false;
    bool is_error = false;
    std::string text;
    TSharedPtr<FJsonObject> json;
};

McpCallResp ParseMcpToolResponse(const std::string& raw_frame) {
    McpCallResp out;
    TSharedPtr<FJsonObject> env;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw_frame)), env) || !env.IsValid()) {
        return out;
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!env->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !res_obj->IsValid()) {
        return out;
    }
    out.has_envelope = true;
    (*res_obj)->TryGetBoolField(TEXT("isError"), out.is_error);
    const TArray<TSharedPtr<FJsonValue>>* content_arr = nullptr;
    if ((*res_obj)->TryGetArrayField(TEXT("content"), content_arr) && content_arr && content_arr->Num() > 0) {
        auto item = (*content_arr)[0]->AsObject();
        if (item.IsValid()) {
            out.text = item->GetStringField(TEXT("text")).Std();
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(out.text)), out.json);
        }
    }
    return out;
}

McpCallResp CallMcpTool(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    std::ostringstream req;
    req << "{\"jsonrpc\":\"2.0\",\"id\":" << id
        << ",\"method\":\"tools/call\",\"params\":{\"name\":\"" << name
        << "\",\"arguments\":" << args_json << "}}";
    return ParseMcpToolResponse(srv.HandleJsonRpcMessage(req.str()));
}

std::unordered_map<std::string, std::string> ParsePackageManifest(const fs::path& manifest_path) {
    std::unordered_map<std::string, std::string> out;
    FString txt;
    if (!FFileHelper::LoadFileToString(txt, manifest_path.string().c_str())) return out;
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) || !root.IsValid()) return out;
    const TArray<TSharedPtr<FJsonValue>>* files = nullptr;
    if (!root->TryGetArrayField(TEXT("files"), files) || !files) return out;
    for (int32 i = 0; i < files->Num(); ++i) {
        if (!(*files)[i].IsValid() || (*files)[i]->Type != EJson::Object) continue;
        auto fo = (*files)[i]->AsObject();
        out[fo->GetStringField(TEXT("path")).Std()] = fo->GetStringField(TEXT("blake3")).Std();
    }
    return out;
}

#ifndef _WIN32
struct CleanProcessMcpResult {
    bool ran = false;
    int exit_code = -1;
    std::vector<std::string> stdout_frames;
    std::string stderr_output;
};

CleanProcessMcpResult RunCleanPackagedMcpSession(
    const fs::path& exe_path,
    const std::vector<std::string>& extra_args,
    const fs::path& cwd_dir,
    const std::vector<std::pair<std::string, std::string>>& env_kv,
    const std::vector<std::string>& requests) {
    CleanProcessMcpResult res;
    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (pipe(in_pipe) != 0) return res;
    if (pipe(out_pipe) != 0) { close(in_pipe[0]); close(in_pipe[1]); return res; }
    if (pipe(err_pipe) != 0) {
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        return res;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(in_pipe[0]); close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        return res;
    }
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(in_pipe[0]); close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);

        if (!cwd_dir.empty()) {
            (void)::chdir(cwd_dir.c_str());
        }

        std::vector<std::string> argv_storage;
        argv_storage.push_back(exe_path.string());
        for (const auto& a : extra_args) argv_storage.push_back(a);
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(argv_storage.size() + 1u);
        for (auto& s : argv_storage) argv_ptrs.push_back(s.data());
        argv_ptrs.push_back(nullptr);

        std::vector<std::string> env_storage;
        env_storage.reserve(env_kv.size());
        for (const auto& kv : env_kv) {
            env_storage.push_back(kv.first + "=" + kv.second);
        }
        std::vector<char*> env_ptrs;
        env_ptrs.reserve(env_storage.size() + 1u);
        for (auto& s : env_storage) env_ptrs.push_back(s.data());
        env_ptrs.push_back(nullptr);

        execve(exe_path.c_str(), argv_ptrs.data(), env_ptrs.data());
        _exit(127);
    }

    res.ran = true;
    close(in_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[1]);

    std::string payload;
    for (const auto& r : requests) {
        payload += r;
        payload.push_back('\n');
    }
    size_t written = 0;
    while (written < payload.size()) {
        ssize_t n = ::write(in_pipe[1], payload.data() + written, payload.size() - written);
        if (n > 0) written += static_cast<size_t>(n);
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(in_pipe[1]);

    std::string raw_stdout;
    struct pollfd pfds[2];
    pfds[0] = {out_pipe[0], POLLIN, 0};
    pfds[1] = {err_pipe[0], POLLIN, 0};
    int open_cnt = 2;
    char buf[4096];
    while (open_cnt > 0) {
        int pr = ::poll(pfds, 2, 60000);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) break;
        for (int i = 0; i < 2; ++i) {
            if (pfds[i].fd < 0) continue;
            if (pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                ssize_t n = ::read(pfds[i].fd, buf, sizeof(buf));
                if (n > 0) {
                    if (i == 0) raw_stdout.append(buf, static_cast<size_t>(n));
                    else res.stderr_output.append(buf, static_cast<size_t>(n));
                } else if (n == 0 || (n < 0 && errno != EINTR)) {
                    close(pfds[i].fd);
                    pfds[i].fd = -1;
                    open_cnt--;
                }
            }
        }
    }
    if (pfds[0].fd >= 0) close(pfds[0].fd);
    if (pfds[1].fd >= 0) close(pfds[1].fd);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);

    std::istringstream iss(raw_stdout);
    std::string line;
    while (std::getline(iss, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (!line.empty()) res.stdout_frames.push_back(line);
    }
    return res;
}

bool CompileStaleAbiStubLib(const fs::path& tmp_dir, const fs::path& out_lib) {
    const fs::path stub_cpp = tmp_dir / "stale_abi_stub.cpp";
    if (!WriteTextFile(stub_cpp,
            "extern \"C\" __attribute__((visibility(\"default\"))) "
            "const char* ooo_module_abi_signature() { return \"deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef\"; }\n")) {
        return false;
    }
    std::string compiler;
    if (const char* ev = std::getenv("CXX"); ev && ev[0] != '\0') {
        compiler = ev;
    } else {
#if defined(__APPLE__)
        compiler = fs::is_regular_file("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++")
            ? "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++"
            : "clang++";
#else
        compiler = "clang++";
#endif
    }
    std::vector<std::string> argv_s = {compiler, "-std=c++20", "-fPIC"};
#if defined(__APPLE__)
    argv_s.push_back("-dynamiclib");
    if (fs::is_directory("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")) {
        argv_s.push_back("-isysroot");
        argv_s.push_back("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk");
    }
#else
    argv_s.push_back("-shared");
#endif
    argv_s.push_back(stub_cpp.string());
    argv_s.push_back("-o");
    argv_s.push_back(out_lib.string());

    std::vector<char*> argv_p;
    for (auto& s : argv_s) argv_p.push_back(s.data());
    argv_p.push_back(nullptr);

    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        execvp(argv_p[0], argv_p.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 && fs::is_regular_file(out_lib);
}
#endif

} // namespace

OOO_TEST(Issue96_CompiledEngineAbiMatchesLiveTreeAndWorksWithoutCheckout) {
    const std::string compiled_abi = ComputeEngineAbiSignature();
    CHECK_EQ(compiled_abi.size(), 64u);
    for (char c : compiled_abi) {
        const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        CHECK(is_hex);
    }

    // Must match the live source tree ABI digest bit-for-bit when running from a dev checkout
    const fs::path repo_root = ResolveEngineRootPath();
    std::error_code ec;
    if (fs::is_directory(repo_root / "include" / "ue", ec) &&
        fs::is_regular_file(repo_root / "include" / "ooo" / "rhi.h", ec) &&
        fs::is_regular_file(repo_root / "src" / "tools" / "ooo_uht.cpp", ec)) {
        const std::string live_abi = ComputeEngineAbiSignature(repo_root.string());
        CHECK_EQ(compiled_abi, live_abi);

        // Cross-check directly with C++ BLAKE3 hash over the exact same sorted input set
        std::vector<std::pair<std::string, fs::path>> hdrs;
        for (const auto& ent : fs::recursive_directory_iterator(repo_root / "include" / "ue", ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string ext = ent.path().extension().string();
            if (ext == ".h" || ext == ".hpp") {
                hdrs.emplace_back(fs::relative(ent.path(), repo_root, ec).generic_string(), ent.path());
            }
        }
        for (const char* rel : {"include/ooo/rhi.h", "include/ooo/uuid7.h", "include/ooo/material_compiler.h", "src/tools/ooo_uht.cpp"}) {
            fs::path p = repo_root / rel;
            if (fs::is_regular_file(p, ec)) hdrs.emplace_back(std::string(rel), p);
        }
        std::sort(hdrs.begin(), hdrs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        OooBlake3Hasher h;
        ooo_blake3_init(&h);
        const char kBanner[] = "ooo-abi-v1\n";
        ooo_blake3_update(&h, kBanner, sizeof(kBanner) - 1);
        char buf[16384];
        for (const auto& item : hdrs) {
            ooo_blake3_update(&h, item.first.data(), item.first.size());
            ooo_blake3_update(&h, "\0", 1);
            std::ifstream f(item.second, std::ios::binary);
            while (f) {
                f.read(buf, sizeof(buf));
                std::streamsize n = f.gcount();
                if (n > 0) ooo_blake3_update(&h, buf, static_cast<size_t>(n));
            }
        }
        uint8_t digest[32];
        ooo_blake3_finalize(&h, digest, 32);
        CHECK_EQ(compiled_abi, BytesToLowerHex(digest, 32));
    }

    // Must still return the exact compiled-in ABI when engine_root has no source tree (clean packaged host)
    const fs::path empty_dir = fs::temp_directory_path() / ("ooo_empty_root_" + Uuid7::New().ToString());
    fs::create_directories(empty_dir, ec);
    CHECK_EQ(ComputeEngineAbiSignature(empty_dir.string()), compiled_abi);
    fs::remove_all(empty_dir, ec);
}

OOO_TEST(Issue94_95_96_PackageFlowSourceEditNegativesAndRelocatedColdHost) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issues94_95_96_" + Uuid7::New().ToString());
    const fs::path proj_dir = tmp_root / "CanaryProj";
    const fs::path uproj_path = proj_dir / "Canary.uproject";
    const fs::path canary_cpp = proj_dir / "Source" / "Canary" / "Canary.cpp";
    const fs::path pkg1_dir = tmp_root / "PkgOut1";
    const fs::path pkg2_dir = tmp_root / "PkgOut2";
    const fs::path relocated_dir = fs::temp_directory_path() / ("ooo_reloc_pkg_" + Uuid7::New().ToString());

    const std::string canary_uproj =
        R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"Canary","Type":"Runtime","LoadingPhase":"Default"}]})";
    CHECK(WriteTextFile(uproj_path, canary_uproj));
    CHECK(WriteTextFile(canary_cpp,
        "#include \"Modules/ModuleManager.h\"\n"
        "int CanaryPkgMarker() { return 101; }\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Canary, \"Canary\");\n"));

#if defined(__APPLE__)
    const std::string host_cli_rel = "Binaries/ooo";
    const std::string host_lib_rel = "Binaries/libooo.dylib";
    const std::string canary_lib_rel = "Binaries/libCanary.dylib";
    const std::string launcher_rel = "run.sh";
#elif defined(_WIN32)
    const std::string host_cli_rel = "Binaries/ooo.exe";
    const std::string host_lib_rel = "Binaries/ooo.dll";
    const std::string canary_lib_rel = "Binaries/Canary.dll";
    const std::string launcher_rel = "run.bat";
#else
    const std::string host_cli_rel = "Binaries/ooo";
    const std::string host_lib_rel = "Binaries/libooo.so";
    const std::string canary_lib_rel = "Binaries/libCanary.so";
    const std::string launcher_rel = "run.sh";
#endif
    const std::string canary_abi_rel = canary_lib_rel + ".abi";
    const std::string canary_manifest_rel = canary_lib_rel + ".manifest.json";

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 256;
    cfg.height = 144;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // 1. Issue #94 repro: project_load builds out-of-tree (no local Binaries/Ooo), then project_package without module_dir
    {
        const std::string load_args = std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj_path.string()) + R"("})";
        auto lr = CallMcpTool(srv, 1, "project_load", load_args);
        CHECK(lr.has_envelope && !lr.is_error && lr.json.IsValid() && lr.json->GetBoolField(TEXT("ok")));
        CHECK(!fs::exists(proj_dir / "Binaries"));
    }

    std::string cached_mod_dir;
    {
        std::string rerr;
        cached_mod_dir = ResolveOrBuildProjectModules(uproj_path.string(), "", &rerr);
        CHECK(rerr.empty() && !cached_mod_dir.empty());
    }

    std::string pkg1_canary_hash;
    {
        const std::string pkg_args =
            std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj_path.string()) +
            R"(","output_dir":")" + Telemetry::EscapeJson(pkg1_dir.string()) + R"("})";
        auto pr = CallMcpTool(srv, 2, "project_package", pkg_args);
        CHECK(pr.has_envelope && !pr.is_error && pr.json.IsValid() && pr.json->GetBoolField(TEXT("ok")));

        auto manifest = ParsePackageManifest(pkg1_dir / "package_manifest.json");
        const std::vector<std::string> must_exist = {
            "Canary.uproject",
            host_cli_rel,
            host_lib_rel,
            canary_lib_rel,
            canary_abi_rel,
            "Shaders/ooo_metal.metal",
            "Shaders/ooo_metal_common.metal",
            launcher_rel,
        };
        for (const auto& rel : must_exist) {
            CHECK(manifest.count(rel) == 1u);
            CHECK(fs::is_regular_file(pkg1_dir / rel));
            if (manifest.count(rel) == 1u) {
                CHECK_EQ(manifest[rel], ComputeFileBlake3(pkg1_dir / rel));
            }
        }
        // Build-host .manifest.json must NOT be leaked into standalone Binaries/
        CHECK(!fs::exists(pkg1_dir / canary_manifest_rel));
        CHECK(manifest.count(canary_manifest_rel) == 0u);

        // Packaged .abi sidecar must match compiled-in ABI signature
        std::ifstream af(pkg1_dir / canary_abi_rel);
        std::string abi_txt;
        std::getline(af, abi_txt);
        while (!abi_txt.empty() && (abi_txt.back() == '\r' || abi_txt.back() == '\n' || abi_txt.back() == ' ')) abi_txt.pop_back();
        CHECK_EQ(abi_txt, ComputeEngineAbiSignature());
        pkg1_canary_hash = manifest[canary_lib_rel];
    }

    // 2. Issue #94 source-edit freshness: compile error must fail packaging, valid edit must produce updated binary
    CHECK(WriteTextFile(canary_cpp, "#error OOO_PKG_EDIT_FAIL\n"));
    {
        const fs::path fail_pkg = tmp_root / "PkgOutFail";
        const std::string pkg_args =
            std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj_path.string()) +
            R"(","output_dir":")" + Telemetry::EscapeJson(fail_pkg.string()) + R"("})";
        auto pr = CallMcpTool(srv, 3, "project_package", pkg_args);
        CHECK(pr.has_envelope && pr.is_error && pr.json.IsValid());
        if (pr.json.IsValid()) {
            const std::string err = pr.json->GetStringField(TEXT("error")).Std();
            CHECK(err.find("OOO_PKG_EDIT_FAIL") != std::string::npos);
        }
        CHECK(!fs::exists(fail_pkg / "package_manifest.json"));
    }

    CHECK(WriteTextFile(canary_cpp,
        "#include \"Modules/ModuleManager.h\"\n"
        "extern \"C\" int CanaryPkgMarkerV2() { return 20270101; }\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Canary, \"Canary\");\n"));
    {
        const std::string pkg_args =
            std::string(R"({"uproject_path":")") + Telemetry::EscapeJson(uproj_path.string()) +
            R"(","output_dir":")" + Telemetry::EscapeJson(pkg2_dir.string()) + R"("})";
        auto pr = CallMcpTool(srv, 4, "project_package", pkg_args);
        CHECK(pr.has_envelope && !pr.is_error && pr.json.IsValid() && pr.json->GetBoolField(TEXT("ok")));
        auto manifest2 = ParsePackageManifest(pkg2_dir / "package_manifest.json");
        CHECK(manifest2.count(canary_lib_rel) == 1u);
        CHECK(manifest2[canary_lib_rel] != pkg1_canary_hash);
    }

    // 3. Issue #94 negative (missing module) + Blueprint-only & Editor-only positive controls
    {
        const fs::path miss_dir = tmp_root / "MissingModProj";
        const fs::path miss_uproj = miss_dir / "Missing.uproject";
        CHECK(WriteTextFile(miss_uproj,
            R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"MissingPkgMod","Type":"Runtime","LoadingPhase":"Default"}]})"));
        FPackageOptions po;
        po.uproject_path = miss_uproj.string();
        po.output_dir = (tmp_root / "MissingPkgOut").string();
        FPackageResult pres = PackageProject(po);
        CHECK(!pres.ok);
        CHECK(pres.error.find("MissingPkgMod") != std::string::npos);
        CHECK(!fs::exists(tmp_root / "MissingPkgOut" / "package_manifest.json"));
    }
    {
        const fs::path bp_dir = tmp_root / "BpOnlyProj";
        const fs::path bp_uproj = bp_dir / "BpOnly.uproject";
        CHECK(WriteTextFile(bp_uproj, R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[]})"));
        FPackageOptions po;
        po.uproject_path = bp_uproj.string();
        po.output_dir = (tmp_root / "BpOnlyOut").string();
        FPackageResult pres = PackageProject(po);
        CHECK(pres.ok);
    }
    {
        const fs::path ed_dir = tmp_root / "EdOnlyProj";
        const fs::path ed_uproj = ed_dir / "EdOnly.uproject";
        CHECK(WriteTextFile(ed_uproj,
            R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"OnlyEditorMod","Type":"Editor","LoadingPhase":"Default"}]})"));
        FPackageOptions po;
        po.uproject_path = ed_uproj.string();
        po.output_dir = (tmp_root / "EdOnlyOut").string();
        FPackageResult pres = PackageProject(po);
        CHECK(pres.ok);
    }

    srv.Shutdown();

    // 4. Relocate standalone package to an isolated path and delete original source project + build cache!
    std::error_code ec;
    fs::copy(pkg2_dir, relocated_dir, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    CHECK(!ec);
    fs::remove_all(proj_dir, ec);
    if (!cached_mod_dir.empty()) {
        fs::remove_all(fs::path(cached_mod_dir).parent_path().parent_path(), ec);
    }

    // Cross-OS in-process check: relocated packaged descriptor loads cleanly with and without explicit module_dir,
    // and rejects mismatched/missing sidecars with exact diagnostics (never Not a directory!).
    {
        ProjectBootstrapResult boot;
        CHECK(BootstrapProjectWorld((relocated_dir / "Canary.uproject").string(), "", {}, 320, 180, boot,
                                    (relocated_dir / "Binaries").string()));
        CHECK(boot.error.empty());

        std::string rerr;
        std::string auto_dir = ResolveOrBuildProjectModules((relocated_dir / "Canary.uproject").string(), "", &rerr);
        CHECK(rerr.empty());
        CHECK(!auto_dir.empty());
    }

#ifndef _WIN32
    // 5. Issues #95 & #96: Cold relocated packaged executable in a completely isolated clean process
    const fs::path clean_tmp = tmp_root / "clean_tmp";
    const fs::path clean_cache = tmp_root / "clean_cache";
    fs::create_directories(clean_tmp, ec);
    fs::create_directories(clean_cache, ec);

    const std::string sys_path = std::getenv("PATH") ? std::string(std::getenv("PATH")) : "/usr/bin:/bin";
    const auto makeCleanEnv = [&](const fs::path& pkg_root, const fs::path& cache_dir) {
        std::vector<std::pair<std::string, std::string>> env = {
            {"PATH", sys_path},
            {"HOME", cache_dir.string()},
            {"TMPDIR", clean_tmp.string()},
            {"OOO_ENGINE_ROOT", pkg_root.string()},
            {"OOO_SHADER_DIR", (pkg_root / "Shaders").string()},
            {"OOO_DDC_DIR", cache_dir.string()},
            {"OOO_PSO_CACHE_PATH", (cache_dir / "pso_cache.metallib").string()},
            {"DYLD_LIBRARY_PATH", (pkg_root / "Binaries").string()},
            {"LD_LIBRARY_PATH", (pkg_root / "Binaries").string()},
        };
        return env;
    };

    const bool has_live_metal =
#if defined(__APPLE__)
        ProbeMetalDeviceCapabilities().available && !ProbeMetalDeviceCapabilities().is_paravirtual;
#else
        false;
#endif

    // 5a. Cold relocated packaged process: introspect + cold Metal render + project_load (explicit & implicit module_dir)
    {
        const fs::path out_png = clean_tmp / "cold_pkg_frame.png";
        std::vector<std::string> args = {"mcp", "--headless"};
#if defined(__APPLE__)
        args.push_back("--rhi");
        args.push_back("metal");
        args.push_back("--width");
        args.push_back("320");
        args.push_back("--height");
        args.push_back("180");
#endif
        std::vector<std::string> reqs = {
            R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
            R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"introspect_runtime","arguments":{}}})",
            std::string(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{"output_path":")") +
                Telemetry::EscapeJson(out_png.string()) + R"("}}})",
            std::string(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") +
                Telemetry::EscapeJson((relocated_dir / "Canary.uproject").string()) +
                R"(","module_dir":")" + Telemetry::EscapeJson((relocated_dir / "Binaries").string()) + R"("}}})",
            std::string(R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") +
                Telemetry::EscapeJson((relocated_dir / "Canary.uproject").string()) + R"("}}})",
        };
        auto proc = RunCleanPackagedMcpSession(relocated_dir / "Binaries" / "ooo", args, relocated_dir,
                                               makeCleanEnv(relocated_dir, clean_cache / "c1"), reqs);
        CHECK(proc.ran);
        CHECK_EQ(proc.exit_code, 0);
        CHECK_EQ(proc.stdout_frames.size(), 5u);
        if (proc.stdout_frames.size() == 5u) {
            auto r_intro = ParseMcpToolResponse(proc.stdout_frames[1]);
            auto r_render = ParseMcpToolResponse(proc.stdout_frames[2]);
            auto r_load_exp = ParseMcpToolResponse(proc.stdout_frames[3]);
            auto r_load_imp = ParseMcpToolResponse(proc.stdout_frames[4]);

            CHECK(r_intro.has_envelope && !r_intro.is_error && r_intro.json.IsValid());
            if (has_live_metal && r_intro.json.IsValid()) {
                const TSharedPtr<FJsonObject>* rhi_obj = nullptr;
                CHECK(r_intro.json->TryGetObjectField(TEXT("rhi"), rhi_obj) && rhi_obj && rhi_obj->IsValid());
                if (rhi_obj && rhi_obj->IsValid()) {
                    const std::string dev_name = (*rhi_obj)->GetStringField(TEXT("device_name")).Std();
                    CHECK(!dev_name.empty() && dev_name != "None" && dev_name != "Unavailable");
                }
                CHECK(r_render.has_envelope && !r_render.is_error && r_render.json.IsValid() &&
                      r_render.json->GetBoolField(TEXT("ok")));
                CHECK(fs::is_regular_file(out_png) && fs::file_size(out_png, ec) > 512u);
            }

            CHECK(r_load_exp.has_envelope && !r_load_exp.is_error && r_load_exp.json.IsValid() &&
                  r_load_exp.json->GetBoolField(TEXT("ok")));
            CHECK(r_load_imp.has_envelope && !r_load_imp.is_error && r_load_imp.json.IsValid() &&
                  r_load_imp.json->GetBoolField(TEXT("ok")));
        }
    }

    // 5b. Issue #95 negative: deliberately delete Shaders/ooo_metal_common.metal -> error must name dependency!
    if (has_live_metal) {
        const fs::path broken_shader_pkg = tmp_root / "BrokenShaderPkg";
        fs::copy(relocated_dir, broken_shader_pkg, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
        fs::remove(broken_shader_pkg / "Shaders" / "ooo_metal_common.metal", ec);
        CHECK(!fs::exists(broken_shader_pkg / "Shaders" / "ooo_metal_common.metal"));

        std::vector<std::string> args = {"mcp", "--headless", "--rhi", "metal", "--width", "320", "--height", "180"};
        std::vector<std::string> reqs = {
            R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
            R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"introspect_runtime","arguments":{}}})",
            R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"render_frame_and_capture","arguments":{}}})",
        };
        auto proc = RunCleanPackagedMcpSession(broken_shader_pkg / "Binaries" / "ooo", args, broken_shader_pkg,
                                               makeCleanEnv(broken_shader_pkg, clean_cache / "c_shader_fail"), reqs);
        CHECK(proc.ran);
        CHECK_EQ(proc.exit_code, 0);
        CHECK_EQ(proc.stdout_frames.size(), 3u);
        if (proc.stdout_frames.size() == 3u) {
            auto r_intro = ParseMcpToolResponse(proc.stdout_frames[1]);
            auto r_render = ParseMcpToolResponse(proc.stdout_frames[2]);
            CHECK(r_intro.has_envelope && r_intro.text.find("ooo_metal_common.metal") != std::string::npos);
            CHECK(r_render.has_envelope && r_render.is_error &&
                  r_render.text.find("ooo_metal_common.metal") != std::string::npos);
        }
    }

    // 5c. Issue #96 negatives in clean relocated process: mismatched sidecar, missing sidecar, missing lib, stale exported ABI
    auto runRelocatedLoadExpectFail = [&](const fs::path& pkg_copy,
                                          const std::string& cache_tag,
                                          const std::string& must_contain_a,
                                          const std::string& must_contain_b) {
        std::vector<std::string> args = {"mcp", "--headless"};
        std::vector<std::string> reqs = {
            R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})",
            std::string(R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project_load","arguments":{"uproject_path":")") +
                Telemetry::EscapeJson((pkg_copy / "Canary.uproject").string()) +
                R"(","module_dir":")" + Telemetry::EscapeJson((pkg_copy / "Binaries").string()) + R"("}}})",
        };
        auto proc = RunCleanPackagedMcpSession(pkg_copy / "Binaries" / "ooo", args, pkg_copy,
                                               makeCleanEnv(pkg_copy, clean_cache / cache_tag), reqs);
        CHECK(proc.ran);
        CHECK_EQ(proc.exit_code, 0);
        CHECK_EQ(proc.stdout_frames.size(), 2u);
        if (proc.stdout_frames.size() == 2u) {
            auto r = ParseMcpToolResponse(proc.stdout_frames[1]);
            CHECK(r.has_envelope && r.is_error);
            CHECK(r.text.find(must_contain_a) != std::string::npos);
            CHECK(r.text.find(must_contain_b) != std::string::npos);
            CHECK(r.text.find("Not a directory") == std::string::npos);
        }
    };

    // Mismatched .abi sidecar
    {
        const fs::path p = tmp_root / "NegBadSidecar";
        fs::copy(relocated_dir, p, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
        CHECK(WriteTextFile(p / canary_abi_rel, "0000000000000000000000000000000000000000000000000000000000000000\n"));
        runRelocatedLoadExpectFail(p, "c_bad_sidecar", "Canary", "ABI sidecar mismatch");
    }
    // Missing .abi sidecar
    {
        const fs::path p = tmp_root / "NegMissingSidecar";
        fs::copy(relocated_dir, p, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
        fs::remove(p / canary_abi_rel, ec);
        runRelocatedLoadExpectFail(p, "c_miss_sidecar", "Canary", "Missing ABI sidecar");
    }
    // Missing module library
    {
        const fs::path p = tmp_root / "NegMissingLib";
        fs::copy(relocated_dir, p, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
        fs::remove(p / canary_lib_rel, ec);
        runRelocatedLoadExpectFail(p, "c_miss_lib", "Canary", "Missing compiled module");
    }
    // Stale module binary exporting a mismatched ooo_module_abi_signature even with a forged matching .abi sidecar
    {
        const fs::path p = tmp_root / "NegStaleBinary";
        fs::copy(relocated_dir, p, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
        CHECK(CompileStaleAbiStubLib(tmp_root, p / canary_lib_rel));
        runRelocatedLoadExpectFail(p, "c_stale_bin", "Canary", "ABI signature mismatch");
    }
#endif

    fs::remove_all(tmp_root, ec);
    fs::remove_all(relocated_dir, ec);
}
