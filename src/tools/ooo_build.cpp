#include "ooo/builder.h"
#include "ooo/asset_importer.h"
#include "ooo/engine_paths.h"
#include "ue/Engine/Engine.h"
#include "ooo_engine_abi.h"
#include "ue/Hash/Blake3.h"
#include "ooo/pak_vfs.h"
#include "ooo/uht.h"
#include "ooo/telemetry.h"
#include "ue/CoreMinimal.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <crt_externs.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace fs = std::filesystem;

namespace ooo {

static std::string UpperStr(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return r;
}

static std::string ShellQuote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

static std::string WinQuote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

std::string FormatModuleCompileCommand(const FModuleCompileCommandSpec& spec) {
    std::ostringstream cmd;
    if (spec.toolchain == EToolchainKind::MsvcWindows || spec.toolchain == EToolchainKind::ClangClWindows) {
        const std::string cc = !spec.compiler_path.empty()
            ? spec.compiler_path
            : (spec.toolchain == EToolchainKind::MsvcWindows ? "cl.exe" : "clang-cl.exe");
        cmd << WinQuote(cc)
            << " /nologo /c /O2 /std:c++20 /EHsc /MD /W3 /bigobj /utf-8 /Zc:preprocessor"
            << " /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS";
        if (!spec.api_macro.empty()) cmd << " /D" << spec.api_macro;
        for (const auto& def : spec.extra_defines) {
            if (!def.empty()) cmd << " /D" << def;
        }
        if (spec.standalone_gen_cpp) cmd << " /DOOO_STANDALONE_GEN_CPP=1";
        if (spec.emit_show_includes) cmd << " /showIncludes";
        for (const auto& inc : spec.include_dirs) {
            if (!inc.empty()) cmd << " /I" << WinQuote(inc);
        }
        cmd << " " << WinQuote(spec.src_path)
            << " /Fo" << WinQuote(spec.obj_path);
        return cmd.str();
    }

    const std::string cc = !spec.compiler_path.empty() ? spec.compiler_path : "clang++";
    cmd << ShellQuote(cc)
        << " -O2 -std=c++20 -fPIC -Wno-switch -Wno-reorder -Wno-unused-variable -Wno-unused-function -Wno-deprecated-declarations";
    if (!spec.sdk_path.empty()) cmd << " -isysroot " << ShellQuote(spec.sdk_path);
    if (!spec.api_macro.empty()) cmd << " -D" << spec.api_macro;
    for (const auto& def : spec.extra_defines) {
        if (!def.empty()) cmd << " -D" << ShellQuote(def);
    }
    if (spec.standalone_gen_cpp) cmd << " -DOOO_STANDALONE_GEN_CPP=1";
    for (const auto& inc : spec.include_dirs) {
        if (!inc.empty()) cmd << " -I" << ShellQuote(inc);
    }
    if (!spec.depfile_path.empty()) {
        cmd << " -MMD -MF " << ShellQuote(spec.depfile_path);
    }
    cmd << " -c " << ShellQuote(spec.src_path)
        << " -o " << ShellQuote(spec.obj_path);
    return cmd.str();
}

std::string FormatModuleLinkCommand(const FModuleLinkCommandSpec& spec) {
    std::ostringstream cmd;
    if (spec.toolchain == EToolchainKind::MsvcWindows || spec.toolchain == EToolchainKind::ClangClWindows) {
        const std::string ld = !spec.linker_path.empty()
            ? spec.linker_path
            : (spec.toolchain == EToolchainKind::MsvcWindows ? "link.exe" : "lld-link.exe");
        cmd << WinQuote(ld) << " /nologo /DLL /OUT:" << WinQuote(spec.out_lib_path);
        for (const auto& obj : spec.obj_paths) {
            if (!obj.empty()) cmd << " " << WinQuote(obj);
        }
        std::string lib_path = spec.engine_lib_dir.empty()
            ? "ooo.lib"
            : (fs::path(spec.engine_lib_dir) / "ooo.lib").string();
        cmd << " " << WinQuote(lib_path);
        for (const auto& extra_lib : spec.extra_link_libs) {
            if (extra_lib.empty()) continue;
            if (!spec.extra_lib_dirs.empty() && !spec.extra_lib_dirs[0].empty()) {
                cmd << " " << WinQuote((fs::path(spec.extra_lib_dirs[0]) / (extra_lib + ".lib")).string());
            } else {
                cmd << " " << WinQuote(extra_lib + ".lib");
            }
        }
        return cmd.str();
    }

    const std::string ld = !spec.linker_path.empty() ? spec.linker_path : "clang++";
    cmd << ShellQuote(ld);
    if (!spec.sdk_path.empty()) cmd << " -isysroot " << ShellQuote(spec.sdk_path);
    if (spec.toolchain == EToolchainKind::ClangMacOS) {
        cmd << " -dynamiclib -install_name @rpath/lib" << spec.module_name << ".dylib";
    } else {
        cmd << " -shared";
    }
    for (const auto& obj : spec.obj_paths) {
        if (!obj.empty()) cmd << " " << ShellQuote(obj);
    }
    if (!spec.extra_link_libs.empty()) {
        if (spec.toolchain == EToolchainKind::ClangMacOS) {
            cmd << " -Wl,-rpath,@loader_path";
        } else if (spec.toolchain == EToolchainKind::ClangLinux) {
            cmd << " -Wl,-rpath," << ShellQuote("$ORIGIN");
        }
    }
    cmd << " -L" << ShellQuote(spec.engine_lib_dir)
        << " -looo"
        << " -Wl,-rpath," << ShellQuote(spec.engine_lib_dir);
    for (const auto& extra_dir : spec.extra_lib_dirs) {
        if (!extra_dir.empty() && extra_dir != spec.engine_lib_dir) {
            cmd << " -L" << ShellQuote(extra_dir)
                << " -Wl,-rpath," << ShellQuote(extra_dir);
        }
    }
    for (const auto& extra_lib : spec.extra_link_libs) {
        if (!extra_lib.empty()) {
            cmd << " -l" << ShellQuote(extra_lib);
        }
    }
    if (spec.toolchain == EToolchainKind::ClangMacOS && !spec.extra_link_libs.empty()) {
        cmd << " -Wl,-dead_strip_dylibs";
    }
    cmd << " -o " << ShellQuote(spec.out_lib_path);
    return cmd.str();
}

static bool IsRuntimeModuleType(const std::string& type) {
    if (type.empty()) return true;
    return type == "Runtime" || type == "RuntimeNoCommandlet" ||
           type == "RuntimeAndProgram" || type == "ClientOnly" ||
           type == "ClientOnlyNoCommandlet" || type == "ServerOnly";
}

static std::string BytesToHex(const uint8_t* bytes, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(len * 2u, '0');
    for (size_t i = 0; i < len; ++i) {
        out[i * 2u] = kHex[(bytes[i] >> 4) & 0xF];
        out[i * 2u + 1u] = kHex[bytes[i] & 0xF];
    }
    return out;
}

static std::string StringBlake3Hex(const std::string& data) {
    OooBlake3Hasher h;
    ooo_blake3_init(&h);
    if (!data.empty()) ooo_blake3_update(&h, data.data(), data.size());
    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    return BytesToHex(digest, 32);
}

static std::string FileBlake3Hex(const fs::path& p) {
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
    return BytesToHex(digest, 32);
}

static std::string TrimCopy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static std::string StripAnsiEscapes(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\x1b' && i + 1 < in.size() && in[i + 1] == '[') {
            i += 2;
            while (i < in.size() && !(in[i] >= '@' && in[i] <= '~')) ++i;
            continue;
        }
        out.push_back(in[i]);
    }
    return out;
}

static std::string SanitizeDiagnosticText(const std::string& in, size_t max_chars) {
    std::string out;
    out.reserve(std::min(in.size(), max_chars + 4u));
    bool prev_space = true;
    for (unsigned char c : in) {
        if (c < 0x20u || c == 0x7Fu) {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else if (c == ' ') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (max_chars > 3u && out.size() > max_chars) {
        out.resize(max_chars - 3u);
        while (!out.empty() && out.back() == ' ') out.pop_back();
        out += "...";
    }
    return out;
}

FBuildProcessResult DecodeSubprocessWaitStatus(int raw_status, bool launch_failed) {
    FBuildProcessResult res;
#ifdef _WIN32
    if (launch_failed) {
        res.kind = EBuildProcessStatusKind::LaunchFailed;
        res.exit_code = -1;
        return res;
    }
    res.kind = EBuildProcessStatusKind::Exited;
    res.exit_code = raw_status;
    return res;
#else
    if (launch_failed || raw_status == -1) {
        res.kind = EBuildProcessStatusKind::LaunchFailed;
        res.exit_code = -1;
        return res;
    }
    if (WIFEXITED(raw_status)) {
        res.kind = EBuildProcessStatusKind::Exited;
        res.exit_code = WEXITSTATUS(raw_status);
        return res;
    }
    if (WIFSIGNALED(raw_status)) {
        res.kind = EBuildProcessStatusKind::Signaled;
        res.signal_number = WTERMSIG(raw_status);
        res.exit_code = -1;
        return res;
    }
    res.kind = EBuildProcessStatusKind::LaunchFailed;
    res.exit_code = -1;
    return res;
#endif
}

std::string FormatBuildProcessStatus(const FBuildProcessResult& status) {
    switch (status.kind) {
        case EBuildProcessStatusKind::Exited:
            return "exit " + std::to_string(status.exit_code);
        case EBuildProcessStatusKind::Signaled:
            return "signal " + std::to_string(status.signal_number);
        case EBuildProcessStatusKind::LaunchFailed:
            return "launch failed";
    }
    return "launch failed";
}

std::string ExtractFirstCompilerDiagnostic(const std::string& raw_output, size_t max_chars) {
    const std::string clean = StripAnsiEscapes(raw_output);
    std::vector<std::string> lines;
    {
        std::string cur;
        for (size_t i = 0; i < clean.size(); ++i) {
            char c = clean[i];
            if (c == '\r') {
                if (i + 1 < clean.size() && clean[i + 1] == '\n') ++i;
                std::string t = TrimCopy(cur);
                if (!t.empty()) lines.push_back(std::move(t));
                cur.clear();
            } else if (c == '\n') {
                std::string t = TrimCopy(cur);
                if (!t.empty()) lines.push_back(std::move(t));
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        std::string t = TrimCopy(cur);
        if (!t.empty()) lines.push_back(std::move(t));
    }

    auto isCaretOrNoteInclude = [](const std::string& line) -> bool {
        if (line.rfind("Note: including file:", 0) == 0) return true;
        bool only_markers = true;
        for (char c : line) {
            if (c != '^' && c != '~' && c != '|' && c != ' ' && c != '\t') {
                only_markers = false;
                break;
            }
        }
        return only_markers;
    };

    auto isErrorDiagnostic = [](const std::string& line) -> bool {
        return line.find(": fatal error:") != std::string::npos ||
               line.find(": error:") != std::string::npos ||
               line.find(": fatal error ") != std::string::npos ||
               line.find(": error C") != std::string::npos ||
               line.find(": error LNK") != std::string::npos ||
               line.find("fatal error LNK") != std::string::npos ||
               line.rfind("ld:", 0) == 0 ||
               line.rfind("ld64.lld:", 0) == 0 ||
               line.rfind("lld-link:", 0) == 0 ||
               line.rfind("clang:", 0) == 0 ||
               line.rfind("clang++:", 0) == 0 ||
               line.rfind("Undefined symbols", 0) == 0 ||
               line.find("undefined reference to") != std::string::npos ||
               line.find("unresolved external symbol") != std::string::npos;
    };

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& line = lines[i];
        if (isCaretOrNoteInclude(line)) continue;
        if (isErrorDiagnostic(line)) {
            if (line.rfind("Undefined symbols", 0) == 0 && i + 1 < lines.size() && !isCaretOrNoteInclude(lines[i + 1])) {
                return SanitizeDiagnosticText(line + " | " + lines[i + 1], max_chars);
            }
            return SanitizeDiagnosticText(line, max_chars);
        }
    }

    // Fallback: first informative non-include-stack line, else first non-empty line
    std::string fallback_include;
    for (const auto& line : lines) {
        if (isCaretOrNoteInclude(line)) continue;
        if (line.rfind("In file included from ", 0) == 0) {
            if (fallback_include.empty()) fallback_include = line;
            continue;
        }
        return SanitizeDiagnosticText(line, max_chars);
    }
    if (!fallback_include.empty()) return SanitizeDiagnosticText(fallback_include, max_chars);
    return {};
}

static FBuildProcessResult RunBuildSubprocess(const std::string& cmd_str,
                                              const std::string& expected_exe = "",
                                              size_t max_capture_bytes = 65536u) {
    FBuildProcessResult res;
    if (!expected_exe.empty() &&
        (expected_exe.find('/') != std::string::npos || expected_exe.find('\\') != std::string::npos)) {
        std::error_code ec;
        if (!fs::is_regular_file(expected_exe, ec)) {
            res.kind = EBuildProcessStatusKind::LaunchFailed;
            res.exit_code = -1;
            res.output = "Executable not found: " + expected_exe;
            return res;
        }
    }

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = nullptr;

    HANDLE hRead = nullptr;
    HANDLE hWrite = nullptr;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0)) {
        res.kind = EBuildProcessStatusKind::LaunchFailed;
        res.exit_code = -1;
        res.output = "CreatePipe failed";
        return res;
    }

    PROCESS_INFORMATION pi{};
    BOOL launched = FALSE;
    DWORD last_err = 0;
    {
        // Serialize inheritable pipe creation + CreateProcessA so sibling worker threads
        // never inherit another thread's pipe write handle (which would stall EOF).
        static std::mutex s_win_spawn_mu;
        std::lock_guard<std::mutex> lk(s_win_spawn_mu);
        SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = hWrite;
        si.hStdError = hWrite;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

        std::vector<char> mutable_cmd(cmd_str.begin(), cmd_str.end());
        mutable_cmd.push_back('\0');
        launched = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                                  CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
        if (!launched) last_err = GetLastError();
        CloseHandle(hWrite);
        hWrite = nullptr;
    }

    if (!launched) {
        CloseHandle(hRead);
        res.kind = EBuildProcessStatusKind::LaunchFailed;
        res.exit_code = -1;
        res.output = "CreateProcessA failed (Win32 error " + std::to_string(last_err) + ")";
        return res;
    }

    char buf[4096];
    DWORD bytes_read = 0;
    while (ReadFile(hRead, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0) {
        if (res.output.size() < max_capture_bytes) {
            const size_t avail = max_capture_bytes - res.output.size();
            res.output.append(buf, std::min<size_t>(avail, bytes_read));
        }
    }
    CloseHandle(hRead);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    BOOL got_code = GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    FBuildProcessResult decoded = DecodeSubprocessWaitStatus(static_cast<int>(exit_code), !got_code);
    decoded.output = std::move(res.output);
    return decoded;
#else
    int fds[2] = {-1, -1};
    if (::pipe(fds) != 0) {
        res.kind = EBuildProcessStatusKind::LaunchFailed;
        res.exit_code = -1;
        res.output = std::string("pipe failed: ") + std::strerror(errno);
        return res;
    }
    (void)::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(fds[1], F_SETFD, FD_CLOEXEC);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_addclose(&actions, fds[1]);

    std::string sh_bin = "/bin/sh";
    std::string dash_c = "-c";
    std::string cmd_copy = cmd_str;
    char* argv[] = {sh_bin.data(), dash_c.data(), cmd_copy.data(), nullptr};
#ifdef __APPLE__
    char** envp = *_NSGetEnviron();
#else
    char** envp = environ;
#endif

    pid_t pid = -1;
    const int spawn_err = ::posix_spawn(&pid, "/bin/sh", &actions, nullptr, argv, envp);
    posix_spawn_file_actions_destroy(&actions);
    ::close(fds[1]);

    if (spawn_err != 0) {
        ::close(fds[0]);
        res.kind = EBuildProcessStatusKind::LaunchFailed;
        res.exit_code = -1;
        res.output = std::string("posix_spawn failed: ") + std::strerror(spawn_err);
        return res;
    }

    char buf[4096];
    while (true) {
        const ssize_t n = ::read(fds[0], buf, sizeof(buf));
        if (n > 0) {
            if (res.output.size() < max_capture_bytes) {
                const size_t avail = max_capture_bytes - res.output.size();
                res.output.append(buf, std::min<size_t>(avail, static_cast<size_t>(n)));
            }
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    ::close(fds[0]);

    int raw_status = 0;
    pid_t wpid = -1;
    do {
        wpid = ::waitpid(pid, &raw_status, 0);
    } while (wpid < 0 && errno == EINTR);

    FBuildProcessResult decoded = DecodeSubprocessWaitStatus(raw_status, wpid < 0);
    // /bin/sh returns 127 (command not found) or 126 (cannot execute) when exec fails
    if (decoded.kind == EBuildProcessStatusKind::Exited && (decoded.exit_code == 126 || decoded.exit_code == 127)) {
        decoded.kind = EBuildProcessStatusKind::LaunchFailed;
    }
    decoded.output = std::move(res.output);
    return decoded;
#endif
}

struct FResolvedBuildToolchain {
    EToolchainKind kind = EToolchainKind::ClangMacOS;
    std::string kind_name;
    std::string cxx;
    std::string linker;
    std::string sdk;
    std::string vcvars_bat;
    std::string compiler_identity;
    std::string shlib_prefix;
    std::string shlib_ext;
    std::string obj_ext;
};

static const char* ToolchainKindName(EToolchainKind k) {
    switch (k) {
        case EToolchainKind::ClangMacOS: return "ClangMacOS";
        case EToolchainKind::ClangLinux: return "ClangLinux";
        case EToolchainKind::MsvcWindows: return "MsvcWindows";
        case EToolchainKind::ClangClWindows: return "ClangClWindows";
    }
    return "Unknown";
}

static std::string QueryCompilerIdentityCached(const FResolvedBuildToolchain& tc) {
    const std::string cache_key = tc.kind_name + "|" + tc.cxx + "|" + tc.vcvars_bat;
    static std::mutex s_id_mu;
    static std::unordered_map<std::string, std::string> s_id_cache;
    {
        std::lock_guard<std::mutex> lk(s_id_mu);
        auto it = s_id_cache.find(cache_key);
        if (it != s_id_cache.end()) return it->second;
    }

    std::string probe_cmd;
    if (tc.kind == EToolchainKind::MsvcWindows) {
        probe_cmd = WinQuote(tc.cxx);
#ifdef _WIN32
        if (!tc.vcvars_bat.empty()) {
            // WrapWithVsEnv is declared below; simple inline call works here
            probe_cmd = "cmd.exe /d /s /c \"call \"" + tc.vcvars_bat + "\" >NUL 2>&1 && " + probe_cmd + "\"";
        }
#endif
    } else if (tc.kind == EToolchainKind::ClangClWindows) {
        probe_cmd = WinQuote(tc.cxx) + " --version";
    } else {
        probe_cmd = ShellQuote(tc.cxx) + " --version";
    }

    FBuildProcessResult pr = RunBuildSubprocess(probe_cmd, "", 4096u);
    std::string identity = tc.cxx;
    std::istringstream iss(StripAnsiEscapes(pr.output));
    std::string line;
    while (std::getline(iss, line)) {
        line = TrimCopy(line);
        if (!line.empty()) {
            identity = SanitizeDiagnosticText(line, 200u);
            break;
        }
    }
    {
        std::lock_guard<std::mutex> lk(s_id_mu);
        s_id_cache[cache_key] = identity;
    }
    return identity;
}

static fs::path ResolveEngineRootDir(const std::string& engine_root) {
    if (!engine_root.empty()) return fs::absolute(engine_root).lexically_normal();
    return ResolveEngineRootPath();
}

static fs::path GetCurrentExecutableDir() {
    std::error_code ec;
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4]{};
    DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (len > 0 && len < sizeof(buf) / sizeof(buf[0])) {
        return fs::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            return fs::canonical(fs::path(buf.c_str()), ec).parent_path();
        }
    }
#else
    char buf[4096]{};
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return fs::path(buf).parent_path();
    }
#endif
    return {};
}

static fs::path ResolveEngineLibDir(const fs::path& engine_dir) {
#if defined(_WIN32)
    const char* lib_name = "ooo.lib";
#elif defined(__APPLE__)
    const char* lib_name = "libooo.dylib";
#else
    const char* lib_name = "libooo.so";
#endif
    std::error_code ec;
    auto hasLib = [&](const fs::path& dir) -> bool {
        return !dir.empty() && fs::is_regular_file(dir / lib_name, ec);
    };
    if (const char* env = std::getenv("OOO_LIB_DIR"); env && env[0] != '\0') {
        fs::path p(env);
        if (hasLib(p)) return p;
    }
    const fs::path exe_dir = GetCurrentExecutableDir();
    if (hasLib(exe_dir)) return exe_dir;
    if (!exe_dir.empty() && hasLib(exe_dir.parent_path())) return exe_dir.parent_path();
    if (!exe_dir.empty() && hasLib(exe_dir.parent_path() / "lib")) return exe_dir.parent_path() / "lib";
    if (hasLib(engine_dir / "lib")) return engine_dir / "lib";

    const char* build_dirs[] = {"build", "build_cmake", "build_dx12", "build_dx12_cuda"};
    const char* configs[] = {"", "Release", "RelWithDebInfo", "Debug"};
    for (const char* bd : build_dirs) {
        for (const char* cfg : configs) {
            fs::path cand = cfg[0] ? (engine_dir / bd / cfg) : (engine_dir / bd);
            if (hasLib(cand)) return cand;
        }
    }
    return engine_dir / "build";
}

#ifdef _WIN32
static std::string FindVsDevVars64Bat() {
    std::error_code ec;
    const char* vswhere_cands[] = {
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\Installer\\vswhere.exe",
        "C:\\Program Files\\Microsoft Visual Studio\\Installer\\vswhere.exe"
    };
    for (const char* vw : vswhere_cands) {
        if (!fs::is_regular_file(vw, ec)) continue;
        std::string cmd = std::string("\"") + vw +
            "\" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath";
        FILE* pipe = _popen(cmd.c_str(), "r");
        if (!pipe) continue;
        char line[1024]{};
        std::string inst;
        if (std::fgets(line, sizeof(line), pipe)) {
            inst = line;
            while (!inst.empty() && (inst.back() == '\r' || inst.back() == '\n' || inst.back() == ' ')) inst.pop_back();
        }
        _pclose(pipe);
        if (!inst.empty()) {
            fs::path bat = fs::path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat";
            if (fs::is_regular_file(bat, ec)) return bat.string();
        }
    }
    const char* fallback_bats[] = {
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Professional\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Enterprise\\VC\\Auxiliary\\Build\\vcvars64.bat"
    };
    for (const char* b : fallback_bats) {
        if (fs::is_regular_file(b, ec)) return b;
    }
    return {};
}

static std::string WrapWithVsEnv(const std::string& inner_cmd, const std::string& vcvars_bat) {
    if (vcvars_bat.empty()) return inner_cmd;
    // cmd.exe requires outer quotes when both call target and inner command contain quotes.
    return "cmd.exe /d /s /c \"call \"" + vcvars_bat + "\" >NUL 2>&1 && " + inner_cmd + "\"";
}
#endif

std::string ComputeEngineAbiSignature(const std::string& engine_root) {
    if (engine_root.empty()) {
        return std::string(OOO_COMPILED_ENGINE_ABI_SIGNATURE);
    }

    fs::path eng = ResolveEngineRootDir(engine_root);
    static std::mutex s_mu;
    static std::unordered_map<std::string, std::string> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto it = s_cache.find(eng.string());
        if (it != s_cache.end()) return it->second;
    }

    std::error_code ec;
    fs::path ue_inc = eng / "include" / "ue";
    const bool has_core_abi_files =
        fs::is_directory(ue_inc, ec) &&
        fs::is_regular_file(eng / "include" / "ooo" / "rhi.h", ec) &&
        fs::is_regular_file(eng / "src" / "tools" / "ooo_uht.cpp", ec);
    if (!has_core_abi_files) {
        return std::string(OOO_COMPILED_ENGINE_ABI_SIGNATURE);
    }

    std::vector<std::pair<std::string, fs::path>> hdrs;
    for (const auto& ent : fs::recursive_directory_iterator(ue_inc, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        std::string ext = ent.path().extension().string();
        if (ext == ".h" || ext == ".hpp") {
            std::string rel = fs::relative(ent.path(), eng, ec).generic_string();
            if (!rel.empty()) hdrs.emplace_back(std::move(rel), ent.path());
        }
    }
    if (hdrs.empty()) {
        return std::string(OOO_COMPILED_ENGINE_ABI_SIGNATURE);
    }
    for (const char* rel : {"include/ooo/rhi.h", "include/ooo/uuid7.h", "include/ooo/material_compiler.h", "src/tools/ooo_uht.cpp"}) {
        fs::path p = eng / rel;
        if (fs::is_regular_file(p, ec)) hdrs.emplace_back(std::string(rel), p);
    }
    std::sort(hdrs.begin(), hdrs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    OooBlake3Hasher h;
    ooo_blake3_init(&h);
    const char kBanner[] = "ooo-abi-v1\n";
    ooo_blake3_update(&h, kBanner, sizeof(kBanner) - 1);
    char buf[16384];
    for (const auto& item : hdrs) {
        const std::string& rel = item.first;
        const fs::path& p = item.second;
        ooo_blake3_update(&h, rel.data(), rel.size());
        ooo_blake3_update(&h, "\0", 1);
        std::ifstream f(p, std::ios::binary);
        while (f) {
            f.read(buf, sizeof(buf));
            std::streamsize n = f.gcount();
            if (n > 0) ooo_blake3_update(&h, buf, static_cast<size_t>(n));
        }
    }
    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    std::string sig = BytesToHex(digest, 32);
    {
        std::lock_guard<std::mutex> lk(s_mu);
        s_cache[eng.string()] = sig;
    }
    return sig;
}

static FResolvedBuildToolchain ResolveBuildToolchain() {
    FResolvedBuildToolchain tc;
#if defined(__APPLE__)
    auto resolveMacTool = [](const char* env_name, const char* xcrun_cmd, const char* fallback_abs, bool want_dir) -> std::string {
        std::error_code tec;
        if (const char* ev = std::getenv(env_name); ev && ev[0] != '\0') {
            return std::string(ev);
        }
        FBuildProcessResult pr = RunBuildSubprocess(xcrun_cmd, "", 4096u);
        std::string line;
        {
            std::istringstream iss(pr.output);
            if (std::getline(iss, line)) line = TrimCopy(line);
        }
        if (pr.Succeeded() && !line.empty() && (want_dir ? fs::is_directory(line, tec) : fs::is_regular_file(line, tec))) {
            return line;
        }
        if (fallback_abs && (want_dir ? fs::is_directory(fallback_abs, tec) : fs::is_regular_file(fallback_abs, tec))) {
            return std::string(fallback_abs);
        }
        return want_dir ? std::string() : std::string("clang++");
    };
    tc.kind = EToolchainKind::ClangMacOS;
    tc.cxx = resolveMacTool("CXX", "xcrun --find clang++",
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++", false);
    tc.linker = tc.cxx;
    tc.sdk = resolveMacTool("SDKROOT", "xcrun --show-sdk-path",
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk", true);
    tc.shlib_prefix = "lib";
    tc.shlib_ext = ".dylib";
    tc.obj_ext = ".o";
#elif defined(_WIN32)
    bool has_msvc = RunBuildSubprocess("where cl.exe", "", 2048u).Succeeded();
    if (!has_msvc) {
        tc.vcvars_bat = FindVsDevVars64Bat();
        if (!tc.vcvars_bat.empty()) has_msvc = true;
    }
    const bool has_clang_cl = !has_msvc && RunBuildSubprocess("where clang-cl.exe", "", 2048u).Succeeded();
    tc.kind = has_msvc ? EToolchainKind::MsvcWindows
        : (has_clang_cl ? EToolchainKind::ClangClWindows : EToolchainKind::ClangLinux);
    tc.cxx = has_msvc ? "cl.exe" : (has_clang_cl ? "clang-cl.exe" : "clang++");
    tc.linker = has_msvc ? "link.exe" : (has_clang_cl ? "lld-link.exe" : "clang++");
    tc.sdk = "";
    tc.shlib_prefix = "";
    tc.shlib_ext = ".dll";
    tc.obj_ext = (has_msvc || has_clang_cl) ? ".obj" : ".o";
#else
    tc.kind = EToolchainKind::ClangLinux;
    if (const char* ev = std::getenv("CXX"); ev && ev[0] != '\0') {
        tc.cxx = ev;
    } else {
        tc.cxx = "clang++";
    }
    tc.linker = tc.cxx;
    tc.sdk = "";
    tc.shlib_prefix = "lib";
    tc.shlib_ext = ".so";
    tc.obj_ext = ".o";
#endif
    tc.kind_name = ToolchainKindName(tc.kind);
    tc.compiler_identity = QueryCompilerIdentityCached(tc);
    return tc;
}

static std::vector<std::string> CollectModuleIncludeDirs(
    const fs::path& engine_dir,
    const fs::path& proj_dir,
    const fs::path& mod_src,
    const std::string& gen_dir_str,
    const std::vector<std::string>& dep_public_dirs = {}) {
    std::error_code ec;
    std::vector<std::string> include_dirs = {
        (engine_dir / "include").string(),
        (engine_dir / "include" / "ue").string(),
        gen_dir_str,
        (proj_dir / "Source").string(),
        mod_src.string()
    };
    if (fs::is_directory(mod_src / "Public", ec)) {
        include_dirs.push_back((mod_src / "Public").string());
    }
    if (fs::is_directory(mod_src / "Private", ec)) {
        include_dirs.push_back((mod_src / "Private").string());
    }
    for (const auto& dp : dep_public_dirs) {
        if (!dp.empty() && fs::is_directory(dp, ec)) {
            include_dirs.push_back(dp);
        }
    }
    return include_dirs;
}

// ============================================================================
// Issue #87: .Build.cs Dependency Graph & Pre-Compile Static Compatibility Preflight
// ============================================================================

struct FModuleBuildCsDeps {
    std::vector<std::string> public_deps;          // PublicDependencyModuleNames + PublicIncludePathModuleNames
    std::vector<std::string> private_deps;         // PrivateDependencyModuleNames + PrivateIncludePathModuleNames
    std::vector<std::string> all_deps;             // Sorted union of public + private deps
    std::vector<std::string> link_deps;            // PublicDependencyModuleNames + PrivateDependencyModuleNames (linkable)
};

static std::string StripCSharpComments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false;
    bool in_verbatim_str = false;
    bool in_chr = false;
    bool in_line_comment = false;
    bool in_block_comment = false;
    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];
        char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_line_comment) {
            if (c == '\n') {
                in_line_comment = false;
                out.push_back('\n');
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && next == '/') {
                in_block_comment = false;
                ++i;
            } else if (c == '\n') {
                out.push_back('\n');
            }
            continue;
        }
        if (in_verbatim_str) {
            out.push_back(c);
            if (c == '"') {
                if (next == '"') {
                    out.push_back(src[++i]);
                } else {
                    in_verbatim_str = false;
                }
            }
            continue;
        }
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(src[++i]);
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (in_chr) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(src[++i]);
            } else if (c == '\'') {
                in_chr = false;
            }
            continue;
        }
        if (c == '@' && next == '"') {
            in_verbatim_str = true;
            out.push_back(c);
            out.push_back(src[++i]);
        } else if (c == '"') {
            in_str = true;
            out.push_back(c);
        } else if (c == '\'') {
            in_chr = true;
            out.push_back(c);
        } else if (c == '/' && next == '/') {
            in_line_comment = true;
            ++i;
        } else if (c == '/' && next == '*') {
            in_block_comment = true;
            ++i;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

static std::string StripOuterParens(std::string s);

enum class EBuildCsCondKind { Other, EditorOnlyTrue, EditorOnlyFalse };

static EBuildCsCondKind ClassifyBuildCsCondition(const std::string& raw_cond) {
    std::string cond = StripOuterParens(raw_cond);
    if (cond.empty()) return EBuildCsCondKind::Other;

    // Split top-level ||
    std::vector<std::string> or_parts;
    {
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i + 1 < cond.size(); ++i) {
            if (cond[i] == '(') ++depth;
            else if (cond[i] == ')') --depth;
            else if (depth == 0 && cond[i] == '|' && cond[i + 1] == '|') {
                or_parts.push_back(cond.substr(start, i - start));
                ++i;
                start = i + 1;
            }
        }
        or_parts.push_back(cond.substr(start));
    }

    auto classifySingleTerm = [](std::string t) -> EBuildCsCondKind {
        t = StripOuterParens(std::move(t));
        bool neg = false;
        while (!t.empty() && t[0] == '!') {
            neg = !neg;
            t = StripOuterParens(t.substr(1));
        }
        auto flip = [&](EBuildCsCondKind k) -> EBuildCsCondKind {
            if (!neg) return k;
            if (k == EBuildCsCondKind::EditorOnlyTrue) return EBuildCsCondKind::EditorOnlyFalse;
            if (k == EBuildCsCondKind::EditorOnlyFalse) return EBuildCsCondKind::EditorOnlyTrue;
            return EBuildCsCondKind::Other;
        };
        // Strip internal whitespace for simple comparisons
        std::string compact;
        compact.reserve(t.size());
        for (char c : t) {
            if (!std::isspace(static_cast<unsigned char>(c))) compact.push_back(c);
        }
        if (compact == "Target.bBuildEditor" ||
            compact == "Target.bBuildEditor==true" ||
            compact == "true==Target.bBuildEditor" ||
            compact == "Target.bBuildEditor!=false" ||
            compact == "false!=Target.bBuildEditor" ||
            compact == "Target.Type==TargetType.Editor" ||
            compact == "TargetType.Editor==Target.Type" ||
            compact == "Target.Type==TargetRules.TargetType.Editor") {
            return flip(EBuildCsCondKind::EditorOnlyTrue);
        }
        if (compact == "Target.bBuildEditor==false" ||
            compact == "false==Target.bBuildEditor" ||
            compact == "Target.bBuildEditor!=true" ||
            compact == "true!=Target.bBuildEditor" ||
            compact == "Target.Type!=TargetType.Editor" ||
            compact == "TargetType.Editor!=Target.Type" ||
            compact == "Target.Type!=TargetRules.TargetType.Editor") {
            return flip(EBuildCsCondKind::EditorOnlyFalse);
        }
        return EBuildCsCondKind::Other;
    };

    auto classifyConj = [&](const std::string& conj) -> EBuildCsCondKind {
        std::vector<std::string> and_parts;
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i + 1 < conj.size(); ++i) {
            if (conj[i] == '(') ++depth;
            else if (conj[i] == ')') --depth;
            else if (depth == 0 && conj[i] == '&' && conj[i + 1] == '&') {
                and_parts.push_back(conj.substr(start, i - start));
                ++i;
                start = i + 1;
            }
        }
        and_parts.push_back(conj.substr(start));
        bool all_false = true;
        for (const auto& p : and_parts) {
            EBuildCsCondKind k = classifySingleTerm(p);
            if (k == EBuildCsCondKind::EditorOnlyTrue) return EBuildCsCondKind::EditorOnlyTrue;
            if (k != EBuildCsCondKind::EditorOnlyFalse) all_false = false;
        }
        return all_false ? EBuildCsCondKind::EditorOnlyFalse : EBuildCsCondKind::Other;
    };

    bool all_ed_true = true;
    for (const auto& op : or_parts) {
        EBuildCsCondKind k = classifyConj(op);
        if (k == EBuildCsCondKind::EditorOnlyFalse) return EBuildCsCondKind::EditorOnlyFalse;
        if (k != EBuildCsCondKind::EditorOnlyTrue) all_ed_true = false;
    }
    return all_ed_true ? EBuildCsCondKind::EditorOnlyTrue : EBuildCsCondKind::Other;
}

static std::string StripEditorOnlyBuildCsBlocks(const std::string& cleaned) {
    // Skip C# literal helper
    auto advanceLiteral = [&](size_t i) -> size_t {
        if (i + 1 < cleaned.size() && cleaned[i] == '@' && cleaned[i + 1] == '"') {
            i += 2;
            while (i < cleaned.size()) {
                if (cleaned[i] == '"') {
                    if (i + 1 < cleaned.size() && cleaned[i + 1] == '"') { i += 2; continue; }
                    return i;
                }
                ++i;
            }
            return cleaned.size() - 1;
        }
        if (cleaned[i] == '"' || cleaned[i] == '\'') {
            char q = cleaned[i++];
            while (i < cleaned.size()) {
                if (cleaned[i] == '\\' && i + 1 < cleaned.size()) { i += 2; continue; }
                if (cleaned[i] == q) return i;
                ++i;
            }
            return cleaned.size() - 1;
        }
        return i;
    };

    auto scanBalanced = [&](size_t start, char open_c, char close_c) -> size_t {
        int depth = 0;
        for (size_t i = start; i < cleaned.size(); ++i) {
            if ((cleaned[i] == '@' && i + 1 < cleaned.size() && cleaned[i + 1] == '"') ||
                cleaned[i] == '"' || cleaned[i] == '\'') {
                i = advanceLiteral(i);
                continue;
            }
            if (cleaned[i] == open_c) ++depth;
            else if (cleaned[i] == close_c) {
                --depth;
                if (depth == 0) return i;
            }
        }
        return std::string::npos;
    };

    auto isWordChar = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
    };

    std::function<size_t(size_t)> scanStatementEnd = [&](size_t start) -> size_t {
        while (start < cleaned.size() && std::isspace(static_cast<unsigned char>(cleaned[start]))) ++start;
        if (start >= cleaned.size()) return std::string::npos;
        if (cleaned[start] == '{') {
            size_t cb = scanBalanced(start, '{', '}');
            return (cb == std::string::npos) ? std::string::npos : (cb + 1);
        }
        if (cleaned.compare(start, 2, "if") == 0 &&
            (start + 2 >= cleaned.size() || !isWordChar(cleaned[start + 2]))) {
            size_t p = start + 2;
            while (p < cleaned.size() && std::isspace(static_cast<unsigned char>(cleaned[p]))) ++p;
            if (p < cleaned.size() && cleaned[p] == '(') {
                size_t cp = scanBalanced(p, '(', ')');
                if (cp != std::string::npos) {
                    size_t end_if = scanStatementEnd(cp + 1);
                    if (end_if == std::string::npos) return std::string::npos;
                    size_t ep = end_if;
                    while (ep < cleaned.size() && std::isspace(static_cast<unsigned char>(cleaned[ep]))) ++ep;
                    if (cleaned.compare(ep, 4, "else") == 0 &&
                        (ep + 4 >= cleaned.size() || !isWordChar(cleaned[ep + 4]))) {
                        size_t end_else = scanStatementEnd(ep + 4);
                        return (end_else == std::string::npos) ? end_if : end_else;
                    }
                    return end_if;
                }
            }
        }
        int pdepth = 0;
        for (size_t i = start; i < cleaned.size(); ++i) {
            if ((cleaned[i] == '@' && i + 1 < cleaned.size() && cleaned[i + 1] == '"') ||
                cleaned[i] == '"' || cleaned[i] == '\'') {
                i = advanceLiteral(i);
                continue;
            }
            if (cleaned[i] == '(') ++pdepth;
            else if (cleaned[i] == ')') --pdepth;
            else if (cleaned[i] == ';' && pdepth <= 0) return i + 1;
        }
        return std::string::npos;
    };

    std::string out = cleaned;
    auto blankSpan = [&](size_t a, size_t b) {
        for (size_t k = a; k < b && k < out.size(); ++k) {
            if (out[k] != '\n') out[k] = ' ';
        }
    };

    for (size_t i = 0; i < cleaned.size(); ++i) {
        if ((cleaned[i] == '@' && i + 1 < cleaned.size() && cleaned[i + 1] == '"') ||
            cleaned[i] == '"' || cleaned[i] == '\'') {
            i = advanceLiteral(i);
            continue;
        }
        if (cleaned.compare(i, 2, "if") == 0 &&
            (i == 0 || !isWordChar(cleaned[i - 1])) &&
            (i + 2 >= cleaned.size() || !isWordChar(cleaned[i + 2]))) {
            size_t p = i + 2;
            while (p < cleaned.size() && std::isspace(static_cast<unsigned char>(cleaned[p]))) ++p;
            if (p >= cleaned.size() || cleaned[p] != '(') continue;
            size_t cp = scanBalanced(p, '(', ')');
            if (cp == std::string::npos) continue;
            const std::string cond = cleaned.substr(p + 1, cp - p - 1);
            const EBuildCsCondKind ck = ClassifyBuildCsCondition(cond);
            if (ck == EBuildCsCondKind::Other) continue;

            size_t body_end = scanStatementEnd(cp + 1);
            if (body_end == std::string::npos) continue;

            // Check optional trailing `else`
            size_t ep = body_end;
            while (ep < cleaned.size() && std::isspace(static_cast<unsigned char>(cleaned[ep]))) ++ep;
            bool has_else = (cleaned.compare(ep, 4, "else") == 0 &&
                             (ep + 4 >= cleaned.size() || !isWordChar(cleaned[ep + 4])));

            if (ck == EBuildCsCondKind::EditorOnlyTrue) {
                // Drop `if (Target.bBuildEditor) <body...>` and drop the `else` keyword if present (keeping runtime else body)
                blankSpan(i, body_end);
                if (has_else) {
                    blankSpan(ep, ep + 4);
                    i = ep + 3;
                } else {
                    i = body_end - 1;
                }
            } else if (ck == EBuildCsCondKind::EditorOnlyFalse) {
                // Keep runtime `if` body, drop `else <editor_body...>` if present
                blankSpan(i, cp + 1);
                if (has_else) {
                    size_t else_end = scanStatementEnd(ep + 4);
                    if (else_end != std::string::npos) {
                        blankSpan(ep, else_end);
                    }
                }
            }
        }
    }
    return out;
}

static void ExtractCSharpListStrings(const std::string& text,
                                     const std::string& list_name,
                                     std::unordered_set<std::string>& out_names) {
    size_t pos = 0;
    while ((pos = text.find(list_name, pos)) != std::string::npos) {
        // Ensure word boundary before list_name
        if (pos > 0 && (std::isalnum(static_cast<unsigned char>(text[pos - 1])) || text[pos - 1] == '_')) {
            pos += list_name.size();
            continue;
        }
        size_t after = pos + list_name.size();
        while (after < text.size() && std::isspace(static_cast<unsigned char>(text[after]))) ++after;
        if (after >= text.size() || text[after] != '.') {
            pos = after;
            continue;
        }
        ++after;
        while (after < text.size() && std::isspace(static_cast<unsigned char>(text[after]))) ++after;
        size_t method_end = after;
        while (method_end < text.size() && (std::isalnum(static_cast<unsigned char>(text[method_end])) || text[method_end] == '_')) {
            ++method_end;
        }
        const std::string method = text.substr(after, method_end - after);
        if (method != "Add" && method != "AddRange" && method != "AddUnique") {
            pos = method_end;
            continue;
        }
        size_t open_paren = method_end;
        while (open_paren < text.size() && std::isspace(static_cast<unsigned char>(text[open_paren]))) ++open_paren;
        if (open_paren >= text.size() || text[open_paren] != '(') {
            pos = open_paren;
            continue;
        }
        // Scan balanced parentheses respecting string and char literals
        int depth = 0;
        bool in_s = false;
        bool in_vs = false;
        bool in_c = false;
        size_t close_paren = std::string::npos;
        for (size_t i = open_paren; i < text.size(); ++i) {
            char c = text[i];
            if (in_vs) {
                if (c == '"') {
                    if (i + 1 < text.size() && text[i + 1] == '"') { ++i; continue; }
                    in_vs = false;
                }
                continue;
            }
            if (in_s) {
                if (c == '\\' && i + 1 < text.size()) { ++i; continue; }
                if (c == '"') in_s = false;
                continue;
            }
            if (in_c) {
                if (c == '\\' && i + 1 < text.size()) { ++i; continue; }
                if (c == '\'') in_c = false;
                continue;
            }
            if (c == '@' && i + 1 < text.size() && text[i + 1] == '"') { in_vs = true; ++i; continue; }
            if (c == '"') { in_s = true; continue; }
            if (c == '\'') { in_c = true; continue; }
            if (c == '(') ++depth;
            else if (c == ')') {
                --depth;
                if (depth == 0) { close_paren = i; break; }
            }
        }
        if (close_paren == std::string::npos) break;

        // Extract every quoted string inside the Add(...) / AddRange(...) / AddUnique(...) call
        for (size_t i = open_paren + 1; i < close_paren; ++i) {
            if (text[i] == '\'') {
                ++i;
                while (i < close_paren && text[i] != '\'') {
                    if (text[i] == '\\' && i + 1 < close_paren) ++i;
                    ++i;
                }
                continue;
            }
            if (text[i] == '@' && i + 1 < close_paren && text[i + 1] == '"') {
                i += 2;
                std::string val;
                while (i < close_paren) {
                    if (text[i] == '"') {
                        if (i + 1 < close_paren && text[i + 1] == '"') { val.push_back('"'); i += 2; continue; }
                        break;
                    }
                    val.push_back(text[i++]);
                }
                val = TrimCopy(val);
                if (!val.empty()) out_names.insert(std::move(val));
            } else if (text[i] == '"') {
                ++i;
                std::string val;
                while (i < close_paren && text[i] != '"') {
                    if (text[i] == '\\' && i + 1 < close_paren) {
                        val.push_back(text[++i]);
                    } else {
                        val.push_back(text[i]);
                    }
                    ++i;
                }
                val = TrimCopy(val);
                if (!val.empty()) out_names.insert(std::move(val));
            }
        }
        pos = close_paren + 1;
    }
}

static FModuleBuildCsDeps ParseModuleBuildCsDependencies(const fs::path& mod_src, const std::string& mod_name) {
    FModuleBuildCsDeps out;
    std::error_code ec;
    if (!fs::is_directory(mod_src, ec)) return out;

    fs::path build_cs = mod_src / (mod_name + ".Build.cs");
    if (!fs::is_regular_file(build_cs, ec)) {
        for (const auto& ent : fs::directory_iterator(mod_src, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.size() > 9 && fn.compare(fn.size() - 9, 9, ".Build.cs") == 0) {
                build_cs = ent.path();
                break;
            }
        }
    }
    if (!fs::is_regular_file(build_cs, ec)) return out;

    std::ifstream f(build_cs, std::ios::binary);
    if (!f) return out;
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string cleaned = StripEditorOnlyBuildCsBlocks(StripCSharpComments(ss.str()));

    std::unordered_set<std::string> pub_set, priv_set, link_set;
    ExtractCSharpListStrings(cleaned, "PublicDependencyModuleNames", pub_set);
    for (const auto& d : pub_set) link_set.insert(d);
    ExtractCSharpListStrings(cleaned, "PublicIncludePathModuleNames", pub_set);

    ExtractCSharpListStrings(cleaned, "PrivateDependencyModuleNames", priv_set);
    for (const auto& d : priv_set) link_set.insert(d);
    ExtractCSharpListStrings(cleaned, "PrivateIncludePathModuleNames", priv_set);

    // Self-reference guard
    pub_set.erase(mod_name);
    priv_set.erase(mod_name);
    link_set.erase(mod_name);

    out.public_deps.assign(pub_set.begin(), pub_set.end());
    std::sort(out.public_deps.begin(), out.public_deps.end());
    out.private_deps.assign(priv_set.begin(), priv_set.end());
    std::sort(out.private_deps.begin(), out.private_deps.end());
    out.link_deps.assign(link_set.begin(), link_set.end());
    std::sort(out.link_deps.begin(), out.link_deps.end());

    std::unordered_set<std::string> all_set;
    all_set.insert(pub_set.begin(), pub_set.end());
    all_set.insert(priv_set.begin(), priv_set.end());
    out.all_deps.assign(all_set.begin(), all_set.end());
    std::sort(out.all_deps.begin(), out.all_deps.end());
    return out;
}

static std::vector<std::string> ResolveModuleTransitiveProjectDeps(
    const std::string& mod_name,
    const std::unordered_set<std::string>& declared_project_mods,
    const std::unordered_map<std::string, FModuleBuildCsDeps>& deps_by_mod) {
    // Direct public + private project dependencies, plus their transitive public dependencies.
    std::unordered_set<std::string> visited;
    std::vector<std::string> queue;
    auto dit = deps_by_mod.find(mod_name);
    if (dit != deps_by_mod.end()) {
        for (const auto& d : dit->second.all_deps) {
            if (d != mod_name && declared_project_mods.count(d) && visited.insert(d).second) {
                queue.push_back(d);
            }
        }
    }
    for (size_t qi = 0; qi < queue.size(); ++qi) {
        const std::string cur = queue[qi];
        auto cit = deps_by_mod.find(cur);
        if (cit == deps_by_mod.end()) continue;
        for (const auto& pd : cit->second.public_deps) {
            if (pd != mod_name && declared_project_mods.count(pd) && visited.insert(pd).second) {
                queue.push_back(pd);
            }
        }
    }
    std::sort(queue.begin(), queue.end());
    return queue;
}

static std::vector<std::string> ResolveModulePublicDepIncludeDirs(
    const std::string& mod_name,
    const fs::path& proj_dir,
    const std::unordered_set<std::string>& declared_project_mods,
    const std::unordered_map<std::string, FModuleBuildCsDeps>& deps_by_mod) {
    const std::vector<std::string> dep_mods =
        ResolveModuleTransitiveProjectDeps(mod_name, declared_project_mods, deps_by_mod);
    std::error_code ec;
    std::vector<std::string> out;
    for (const auto& dep_mod : dep_mods) {
        fs::path pub_dir = proj_dir / "Source" / dep_mod / "Public";
        if (fs::is_directory(pub_dir, ec)) {
            out.push_back(pub_dir.string());
        }
    }
    return out;
}

static std::vector<std::string> ResolveModuleDepApiDefines(
    const std::string& mod_name,
    const std::unordered_set<std::string>& declared_project_mods,
    const std::unordered_map<std::string, FModuleBuildCsDeps>& deps_by_mod,
    EToolchainKind toolchain) {
    const std::vector<std::string> dep_mods =
        ResolveModuleTransitiveProjectDeps(mod_name, declared_project_mods, deps_by_mod);
    const bool is_win = (toolchain == EToolchainKind::MsvcWindows || toolchain == EToolchainKind::ClangClWindows);
    std::vector<std::string> defines;
    defines.reserve(dep_mods.size());
    for (const auto& dep_mod : dep_mods) {
        defines.push_back(UpperStr(dep_mod) + (is_win ? "_API=__declspec(dllimport)" : "_API="));
    }
    return defines;
}

static std::vector<std::string> OrderProjectModulesTopologically(
    const std::vector<std::string>& candidate_mods,
    const std::unordered_map<std::string, FModuleBuildCsDeps>& deps_by_mod) {
    std::unordered_set<std::string> cand_set(candidate_mods.begin(), candidate_mods.end());
    std::unordered_map<std::string, size_t> decl_rank;
    for (size_t i = 0; i < candidate_mods.size(); ++i) decl_rank[candidate_mods[i]] = i;

    std::unordered_map<std::string, int> indeg;
    std::unordered_map<std::string, std::vector<std::string>> dependents;
    for (const auto& m : candidate_mods) indeg[m] = 0;
    for (const auto& m : candidate_mods) {
        auto it = deps_by_mod.find(m);
        if (it == deps_by_mod.end()) continue;
        for (const auto& d : it->second.all_deps) {
            if (d != m && cand_set.count(d)) {
                dependents[d].push_back(m);
                indeg[m]++;
            }
        }
    }

    auto cmpReady = [&](const std::string& a, const std::string& b) {
        const size_t ra = decl_rank[a];
        const size_t rb = decl_rank[b];
        if (ra != rb) return ra < rb;
        return a < b;
    };

    std::vector<std::string> ready;
    for (const auto& m : candidate_mods) {
        if (indeg[m] == 0) ready.push_back(m);
    }
    std::sort(ready.begin(), ready.end(), cmpReady);

    std::vector<std::string> ordered;
    ordered.reserve(candidate_mods.size());
    std::unordered_set<std::string> emitted;
    while (!ready.empty()) {
        std::string cur = ready.front();
        ready.erase(ready.begin());
        ordered.push_back(cur);
        emitted.insert(cur);
        auto dit = dependents.find(cur);
        if (dit != dependents.end()) {
            for (const auto& nxt : dit->second) {
                if (--indeg[nxt] == 0) {
                    ready.push_back(nxt);
                }
            }
            std::sort(ready.begin(), ready.end(), cmpReady);
        }
    }
    // Append any remaining cycle members deterministically
    for (const auto& m : candidate_mods) {
        if (!emitted.count(m)) ordered.push_back(m);
    }
    return ordered;
}

static bool ResolveSelectedRuntimeModuleClosure(
    const std::vector<std::string>& all_runtime_mods,
    const std::vector<std::string>& selected_modules,
    const std::unordered_map<std::string, FModuleBuildCsDeps>& deps_by_mod,
    std::vector<std::string>& out_closure,
    std::string& out_error) {
    out_closure.clear();
    if (selected_modules.empty()) {
        out_closure = OrderProjectModulesTopologically(all_runtime_mods, deps_by_mod);
        return true;
    }
    std::unordered_set<std::string> runtime_set(all_runtime_mods.begin(), all_runtime_mods.end());
    std::unordered_set<std::string> closure_set;
    std::vector<std::string> work;
    for (const auto& req : selected_modules) {
        if (!runtime_set.count(req)) {
            out_error = "Selected module '" + req + "' is not a declared runtime module in this .uproject";
            return false;
        }
        if (closure_set.insert(req).second) work.push_back(req);
    }
    for (size_t i = 0; i < work.size(); ++i) {
        const std::string cur = work[i];
        auto it = deps_by_mod.find(cur);
        if (it == deps_by_mod.end()) continue;
        for (const auto& dep : it->second.all_deps) {
            if (runtime_set.count(dep) && closure_set.insert(dep).second) {
                work.push_back(dep);
            }
        }
    }
    std::vector<std::string> filtered;
    for (const auto& m : all_runtime_mods) {
        if (closure_set.count(m)) filtered.push_back(m);
    }
    out_closure = OrderProjectModulesTopologically(filtered, deps_by_mod);
    return true;
}

static std::string ComputeToolchainFlagsHash(const FResolvedBuildToolchain& tc,
                                             const std::string& mod_name,
                                             const fs::path& engine_dir,
                                             const fs::path& proj_dir,
                                             const fs::path& mod_src,
                                             const std::vector<std::string>& dep_public_dirs = {},
                                             const std::vector<std::string>& dep_link_libs = {},
                                             const std::vector<std::string>& dep_api_defines = {}) {
    FModuleCompileCommandSpec cspec;
    cspec.toolchain = tc.kind;
    cspec.compiler_path = tc.cxx;
    cspec.sdk_path = tc.sdk;
    cspec.api_macro = UpperStr(mod_name) + "_API=DLLEXPORT";
    cspec.extra_defines = dep_api_defines;
    cspec.include_dirs = CollectModuleIncludeDirs(engine_dir, proj_dir, mod_src, "<GEN_DIR>", dep_public_dirs);
    cspec.src_path = "<SRC>";
    cspec.obj_path = "<OBJ>";

    FModuleLinkCommandSpec lspec;
    lspec.toolchain = tc.kind;
    lspec.linker_path = tc.linker;
    lspec.sdk_path = tc.sdk;
    lspec.module_name = mod_name;
    lspec.obj_paths = {"<OBJ>"};
    lspec.engine_lib_dir = ResolveEngineLibDir(engine_dir).string();
    lspec.out_lib_path = "<OUT_LIB>";
    if (!dep_link_libs.empty()) {
        lspec.extra_lib_dirs = {"<BIN_DIR>"};
        lspec.extra_link_libs = dep_link_libs;
    }

    const std::string payload = "ooo-flags-v1\n" + tc.kind_name + "\n" + tc.compiler_identity + "\n" +
        FormatModuleCompileCommand(cspec) + "\n" + FormatModuleLinkCommand(lspec);
    return StringBlake3Hex(payload);
}

static bool IsStandardOrSystemHeader(const std::string& norm_header) {
    static const std::unordered_set<std::string> kStdHeaders = {
        // C++ standard library
        "algorithm", "any", "array", "atomic", "barrier", "bit", "bitset", "cassert", "ccomplex",
        "cctype", "cerrno", "cfenv", "cfloat", "charconv", "chrono", "cinttypes", "ciso646",
        "climits", "clocale", "cmath", "codecvt", "compare", "complex", "concepts",
        "condition_variable", "coroutine", "csetjmp", "csignal", "cstdalign", "cstdarg",
        "cstdbool", "cstddef", "cstdint", "cstdio", "cstdlib", "cstring", "ctgmath", "ctime",
        "cuchar", "cwchar", "cwctype", "deque", "exception", "execution", "expected",
        "filesystem", "format", "forward_list", "fstream", "functional", "future",
        "initializer_list", "iomanip", "ios", "iosfwd", "iostream", "istream", "iterator",
        "latch", "limits", "list", "locale", "map", "mdspan", "memory", "memory_resource",
        "mutex", "new", "numbers", "numeric", "optional", "ostream", "print", "queue", "random",
        "ranges", "ratio", "regex", "scoped_allocator", "semaphore", "set", "shared_mutex",
        "source_location", "span", "spanstream", "sstream", "stack", "stacktrace", "stdexcept",
        "stdfloat", "stop_token", "streambuf", "string", "string_view", "strstream", "syncstream",
        "system_error", "thread", "tuple", "type_traits", "typeindex", "typeinfo",
        "unordered_map", "unordered_set", "utility", "valarray", "variant", "vector", "version",
        // C / POSIX / platform headers
        "assert.h", "complex.h", "ctype.h", "errno.h", "fenv.h", "float.h", "inttypes.h",
        "iso646.h", "limits.h", "locale.h", "math.h", "setjmp.h", "signal.h", "stdalign.h",
        "stdarg.h", "stdatomic.h", "stdbool.h", "stddef.h", "stdint.h", "stdio.h", "stdlib.h",
        "stdnoreturn.h", "string.h", "tgmath.h", "threads.h", "time.h", "uchar.h", "wchar.h",
        "wctype.h", "unistd.h", "fcntl.h", "pthread.h", "dlfcn.h", "dirent.h", "poll.h",
        "netdb.h", "zlib.h", "sqlite3.h", "immintrin.h", "xmmintrin.h", "emmintrin.h",
        "arm_neon.h", "TargetConditionals.h", "Availability.h", "windows.h", "winsock2.h",
        "ws2tcpip.h", "intrin.h", "malloc.h", "alloca.h"
    };
    if (kStdHeaders.count(norm_header)) return true;

    static const char* kSysPrefixes[] = {
        "sys/", "mach/", "arpa/", "netinet/", "net/", "os/", "dispatch/", "simd/",
        "Metal/", "MetalFX/", "Foundation/", "CoreFoundation/", "CoreGraphics/",
        "QuartzCore/", "Cocoa/", "AppKit/", "AudioToolbox/", "AVFoundation/",
        "CoreMedia/", "CoreVideo/", "ImageIO/", "GameController/", "Security/",
        "d3d12", "dxgi", "vulkan/"
    };
    for (const char* pref : kSysPrefixes) {
        if (norm_header.rfind(pref, 0) == 0) return true;
    }

    // Check host SDK / toolchain include directories directly via filesystem (no compiler subprocess!)
    static const std::vector<fs::path> kSystemIncludeRoots = []() {
        std::vector<fs::path> roots;
        std::error_code ec;
        auto addIfDir = [&](const fs::path& p) {
            if (!p.empty() && fs::is_directory(p, ec)) roots.push_back(p);
        };
        if (const char* sdk_env = std::getenv("SDKROOT"); sdk_env && sdk_env[0] != '\0') {
            addIfDir(fs::path(sdk_env) / "usr" / "include");
            addIfDir(fs::path(sdk_env) / "usr" / "include" / "c++" / "v1");
        }
        std::vector<fs::path> dev_dirs;
        if (const char* dev_env = std::getenv("DEVELOPER_DIR"); dev_env && dev_env[0] != '\0') {
            dev_dirs.emplace_back(dev_env);
        }
        dev_dirs.emplace_back("/Applications/Xcode.app/Contents/Developer");
        dev_dirs.emplace_back("/Library/Developer/CommandLineTools");
        for (const auto& dd : dev_dirs) {
            addIfDir(dd / "Toolchains/XcodeDefault.xctoolchain/usr/include/c++/v1");
            addIfDir(dd / "Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/usr/include");
            addIfDir(dd / "SDKs/MacOSX.sdk/usr/include");
            addIfDir(dd / "usr/include/c++/v1");
        }
        addIfDir("/usr/include");
        addIfDir("/usr/local/include");
        return roots;
    }();

    std::error_code ec;
    for (const auto& root : kSystemIncludeRoots) {
        if (fs::is_regular_file(root / norm_header, ec)) return true;
    }
    return false;
}

static std::string LowerAsciiCopy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static void ClassifyUnavailableHeaderCapability(const std::string& norm_header,
                                                const std::string& public_provider,
                                                const std::string& mod_name,
                                                std::string& out_capability,
                                                std::string& out_native_alternative) {
    if (!public_provider.empty()) {
        out_capability = "missing_module_dependency";
        out_native_alternative = "Declare \"" + public_provider +
            "\" in PublicDependencyModuleNames or PrivateDependencyModuleNames in " + mod_name + ".Build.cs";
        return;
    }
    const std::string base = LowerAsciiCopy(fs::path(norm_header).filename().string());
    if (base == "sceneviewextension.h" || base == "sceneviewextensioncontext.h" || base == "sceneviewextensionbase.h") {
        out_capability = "scene_view_extension";
        out_native_alternative = "Use ooo::IVioViewExtension + Renderer::RegisterViewExtension() for native per-view hooks and hardware scene depth readback";
        return;
    }
    if (base == "localvertexfactory.h" || base == "vertexfactory.h" || base == "gpuskinvertexfactory.h" ||
        base == "meshmaterialshader.h" || base == "meshpassprocessor.h") {
        out_capability = "custom_vertex_factory";
        out_native_alternative = "Use ooo::FVioCustomSkinnedGeometryInput + Renderer::SubmitCustomSkinnedGeometry() for custom GPU-skinned vertex streams";
        return;
    }
    if (base == "rendergraphbuilder.h" || base == "rendergraphutils.h" || base == "rendergraphresources.h" ||
        base == "globalshader.h" || base == "shaderparameterstruct.h" || base == "postprocessmaterialinputs.h" ||
        base == "screenpass.h") {
        out_capability = "render_graph";
        out_native_alternative = "Use ooo::VioRDG and ooo::IVioViewExtension native render passes and view hooks";
        return;
    }
    if (base == "sceneview.h" || base == "scenerendering.h" || base == "sceneinterface.h" ||
        base == "sceneprivate.h" || base == "rendererinterface.h" || base == "primitivesceneproxy.h" ||
        base == "meshbatch.h") {
        out_capability = "scene_view";
        out_native_alternative = "Use ooo::FVioViewHookContext via ooo::IVioViewExtension::OnPostRenderView()";
        return;
    }
    out_capability = "unsupported_header";
    out_native_alternative = "Header is not present in engine include roots or declared project module Public/ paths";
}

struct FParsedIncludeEntry {
    std::string raw_header;
    int line = 0;
    bool is_angle = false;
    bool guarded = false;
    std::string guard_condition;
};

static bool IsKnownInactiveRuntimeMacro(const std::string& sym) {
    static const std::unordered_set<std::string> kInactiveMacros = {
        "WITH_EDITOR",
        "WITH_EDITORONLY_DATA",
        "UE_EDITOR",
        "WITH_AUTOMATION_TESTS",
        "WITH_DEV_AUTOMATION_TESTS",
        "WITH_AUTOMATION_WORKER",
        "UE_BUILD_TESTS",
        "WITH_PERFCOUNTERS",
        "WITH_DEVELOPER_TOOLS",
#if defined(__APPLE__)
        "_WIN32", "_WIN64", "PLATFORM_WINDOWS", "_MSC_VER",
        "__linux__", "PLATFORM_LINUX",
        "__ANDROID__", "PLATFORM_ANDROID",
        "PLATFORM_IOS", "PLATFORM_PS5", "PLATFORM_XBOXONE", "PLATFORM_XSX", "PLATFORM_SWITCH"
#elif defined(_WIN32)
        "__APPLE__", "PLATFORM_MAC", "PLATFORM_IOS",
        "__linux__", "PLATFORM_LINUX",
        "__ANDROID__", "PLATFORM_ANDROID",
        "PLATFORM_PS5", "PLATFORM_XBOXONE", "PLATFORM_XSX", "PLATFORM_SWITCH"
#else
        "_WIN32", "_WIN64", "PLATFORM_WINDOWS", "_MSC_VER",
        "__APPLE__", "PLATFORM_MAC", "PLATFORM_IOS",
        "__ANDROID__", "PLATFORM_ANDROID",
        "PLATFORM_PS5", "PLATFORM_XBOXONE", "PLATFORM_XSX", "PLATFORM_SWITCH"
#endif
    };
    return kInactiveMacros.count(sym) > 0;
}

static bool IsKnownActiveRuntimeMacro(const std::string& sym) {
    static const std::unordered_set<std::string> kActiveMacros = {
#if defined(__APPLE__)
        "__APPLE__", "PLATFORM_MAC", "__MACH__"
#elif defined(_WIN32)
        "_WIN32", "_WIN64", "PLATFORM_WINDOWS"
#else
        "__linux__", "PLATFORM_LINUX"
#endif
    };
    return kActiveMacros.count(sym) > 0;
}

static std::string StripOuterParens(std::string s) {
    s = TrimCopy(s);
    while (s.size() >= 2 && s.front() == '(' && s.back() == ')') {
        int depth = 0;
        bool wraps_all = true;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '(') ++depth;
            else if (s[i] == ')') {
                --depth;
                if (depth == 0 && i + 1 < s.size()) { wraps_all = false; break; }
            }
        }
        if (!wraps_all) break;
        s = TrimCopy(s.substr(1, s.size() - 2));
    }
    return s;
}

enum class EPpTruth { Unknown, KnownTrue, KnownFalse };

struct FPpEval {
    EPpTruth truth = EPpTruth::Unknown;
    std::string guard_label;
};

static EPpTruth InvertPpTruth(EPpTruth t) {
    if (t == EPpTruth::KnownTrue) return EPpTruth::KnownFalse;
    if (t == EPpTruth::KnownFalse) return EPpTruth::KnownTrue;
    return EPpTruth::Unknown;
}

static FPpEval EvaluateSinglePpTerm(std::string term) {
    term = StripOuterParens(std::move(term));
    if (term.empty()) return {};

    bool negated = false;
    while (!term.empty() && term[0] == '!') {
        negated = !negated;
        term = StripOuterParens(term.substr(1));
    }
    auto applyNeg = [&](EPpTruth t, std::string lbl) -> FPpEval {
        EPpTruth out_t = negated ? InvertPpTruth(t) : t;
        if (out_t == EPpTruth::Unknown) return {};
        return {out_t, std::move(lbl)};
    };

    if (term == "0" || term == "false") return applyNeg(EPpTruth::KnownFalse, "0");
    if (term == "1" || term == "true") return applyNeg(EPpTruth::KnownTrue, "1");

    auto extractDefinedSym = [](const std::string& t) -> std::string {
        if (t.rfind("defined", 0) != 0) return {};
        size_t pos = 7;
        while (pos < t.size() && std::isspace(static_cast<unsigned char>(t[pos]))) ++pos;
        if (pos < t.size() && t[pos] == '(') {
            size_t close = t.find(')', pos + 1);
            if (close != std::string::npos) return TrimCopy(t.substr(pos + 1, close - pos - 1));
            return {};
        }
        if (pos > 7 && pos < t.size()) return TrimCopy(t.substr(pos));
        return {};
    };

    std::string sym = extractDefinedSym(term);
    if (!sym.empty()) {
        if (IsKnownInactiveRuntimeMacro(sym)) return applyNeg(EPpTruth::KnownFalse, sym);
        if (IsKnownActiveRuntimeMacro(sym)) return applyNeg(EPpTruth::KnownTrue, sym);
        return {};
    }

    // Handle simple "SYM == 0" / "SYM == 1" / "SYM != 0" (both operand orders)
    auto checkCmp = [&](const std::string& op, bool eq) -> FPpEval {
        size_t opos = term.find(op);
        if (opos == std::string::npos) return {};
        std::string lhs = StripOuterParens(term.substr(0, opos));
        std::string rhs = StripOuterParens(term.substr(opos + op.size()));
        auto evalSide = [&](const std::string& ident, const std::string& num) -> FPpEval {
            if (num != "0" && num != "1") return {};
            const bool cmp_one = (num == "1");
            if (IsKnownInactiveRuntimeMacro(ident)) {
                // ident evaluates to 0
                const bool is_true = eq ? !cmp_one : cmp_one;
                return applyNeg(is_true ? EPpTruth::KnownTrue : EPpTruth::KnownFalse, ident);
            }
            if (IsKnownActiveRuntimeMacro(ident)) {
                // ident evaluates to 1
                const bool is_true = eq ? cmp_one : !cmp_one;
                return applyNeg(is_true ? EPpTruth::KnownTrue : EPpTruth::KnownFalse, ident);
            }
            return {};
        };
        if (auto r = evalSide(lhs, rhs); r.truth != EPpTruth::Unknown) return r;
        if (auto r = evalSide(rhs, lhs); r.truth != EPpTruth::Unknown) return r;
        return {};
    };
    if (auto r = checkCmp("==", true); r.truth != EPpTruth::Unknown) return r;
    if (auto r = checkCmp("!=", false); r.truth != EPpTruth::Unknown) return r;

    // Bare identifier: #if WITH_EDITOR / #if PLATFORM_MAC
    bool is_ident = !term.empty();
    for (char c : term) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) { is_ident = false; break; }
    }
    if (is_ident) {
        if (IsKnownInactiveRuntimeMacro(term)) return applyNeg(EPpTruth::KnownFalse, term);
        if (IsKnownActiveRuntimeMacro(term)) return applyNeg(EPpTruth::KnownTrue, term);
    }
    return {};
}

static FPpEval EvaluatePpExpr(const std::string& raw_expr) {
    std::string expr = StripOuterParens(raw_expr);
    if (expr.empty()) return {};

    // Handle top-level unary negation wrapping a parenthesized compound expression: !(A || B)
    if (expr[0] == '!') {
        std::string inner = TrimCopy(expr.substr(1));
        if (inner.size() >= 2 && inner.front() == '(' && inner.back() == ')') {
            int depth = 0;
            bool wraps_all = true;
            for (size_t i = 0; i < inner.size(); ++i) {
                if (inner[i] == '(') ++depth;
                else if (inner[i] == ')') {
                    --depth;
                    if (depth == 0 && i + 1 < inner.size()) { wraps_all = false; break; }
                }
            }
            if (wraps_all) {
                FPpEval sub = EvaluatePpExpr(inner);
                return {InvertPpTruth(sub.truth), sub.guard_label};
            }
        }
    }

    // Split top-level ||
    std::vector<std::string> or_parts;
    {
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i + 1 < expr.size(); ++i) {
            if (expr[i] == '(') ++depth;
            else if (expr[i] == ')') --depth;
            else if (depth == 0 && expr[i] == '|' && expr[i + 1] == '|') {
                or_parts.push_back(expr.substr(start, i - start));
                ++i;
                start = i + 1;
            }
        }
        or_parts.push_back(expr.substr(start));
    }

    auto evalConjunction = [&](const std::string& conj) -> FPpEval {
        std::vector<std::string> and_parts;
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i + 1 < conj.size(); ++i) {
            if (conj[i] == '(') ++depth;
            else if (conj[i] == ')') --depth;
            else if (depth == 0 && conj[i] == '&' && conj[i + 1] == '&') {
                and_parts.push_back(conj.substr(start, i - start));
                ++i;
                start = i + 1;
            }
        }
        and_parts.push_back(conj.substr(start));
        if (and_parts.size() == 1u) {
            std::string trimmed = StripOuterParens(and_parts[0]);
            if (trimmed != expr && (trimmed.find("||") != std::string::npos || trimmed.find("&&") != std::string::npos)) {
                return EvaluatePpExpr(trimmed);
            }
            return EvaluateSinglePpTerm(trimmed);
        }
        bool all_true = true;
        std::string first_true_lbl;
        for (const auto& part : and_parts) {
            std::string trimmed = StripOuterParens(part);
            FPpEval ev = (trimmed.find("||") != std::string::npos || trimmed.find("&&") != std::string::npos)
                ? EvaluatePpExpr(trimmed)
                : EvaluateSinglePpTerm(trimmed);
            if (ev.truth == EPpTruth::KnownFalse) {
                return {EPpTruth::KnownFalse, ev.guard_label};
            }
            if (ev.truth == EPpTruth::KnownTrue) {
                if (first_true_lbl.empty()) first_true_lbl = ev.guard_label;
            } else {
                all_true = false;
            }
        }
        return all_true ? FPpEval{EPpTruth::KnownTrue, first_true_lbl} : FPpEval{};
    };

    if (or_parts.size() == 1u) return evalConjunction(or_parts[0]);
    bool all_false = true;
    std::string first_false_lbl;
    for (const auto& op : or_parts) {
        FPpEval ev = evalConjunction(op);
        if (ev.truth == EPpTruth::KnownTrue) {
            return {EPpTruth::KnownTrue, ev.guard_label};
        }
        if (ev.truth == EPpTruth::KnownFalse) {
            if (first_false_lbl.empty()) first_false_lbl = ev.guard_label;
        } else {
            all_false = false;
        }
    }
    return all_false ? FPpEval{EPpTruth::KnownFalse, first_false_lbl} : FPpEval{};
}

static std::vector<FParsedIncludeEntry> ParseCppFileIncludes(const fs::path& file_path) {
    std::vector<FParsedIncludeEntry> out;
    std::ifstream f(file_path, std::ios::binary);
    if (!f) return out;

    // Splice backslash line continuations into logical lines while preserving exact 1-based physical line numbers
    std::vector<std::pair<int, std::string>> logical_lines;
    {
        std::string phys;
        int phys_no = 0;
        while (std::getline(f, phys)) {
            ++phys_no;
            if (!phys.empty() && phys.back() == '\r') phys.pop_back();
            int start_no = phys_no;
            std::string combined = phys;
            while (!combined.empty() && combined.back() == '\\') {
                combined.pop_back();
                std::string next_phys;
                if (!std::getline(f, next_phys)) break;
                ++phys_no;
                if (!next_phys.empty() && next_phys.back() == '\r') next_phys.pop_back();
                combined += next_phys;
            }
            logical_lines.emplace_back(start_no, std::move(combined));
        }
    }

    struct PpFrame {
        bool any_known_true_taken = false;
        bool cur_inactive = false;
        std::string guard_label;
    };
    std::vector<PpFrame> pp_stack;

    bool in_block_comment = false;
    bool in_raw_str = false;
    std::string raw_delim;

    auto isRawPrefixStart = [](const std::string& line, size_t r_pos) -> bool {
        if (r_pos == 0) return true;
        char prev = line[r_pos - 1];
        if (!(std::isalnum(static_cast<unsigned char>(prev)) || prev == '_')) return true;
        // Valid encoding prefixes before R": L, u, U, u8
        if ((prev == 'L' || prev == 'u' || prev == 'U') &&
            (r_pos == 1 || !(std::isalnum(static_cast<unsigned char>(line[r_pos - 2])) || line[r_pos - 2] == '_'))) {
            return true;
        }
        if (prev == '8' && r_pos >= 2 && line[r_pos - 2] == 'u' &&
            (r_pos == 2 || !(std::isalnum(static_cast<unsigned char>(line[r_pos - 3])) || line[r_pos - 3] == '_'))) {
            return true;
        }
        return false;
    };

    for (const auto& [line_no, raw_line] : logical_lines) {
        // Strip comments & multi-line C++11 raw string literals while preserving directive string/angle tokens
        std::string clean;
        clean.reserve(raw_line.size());
        bool in_str = false;
        bool in_chr = false;
        for (size_t i = 0; i < raw_line.size(); ++i) {
            char c = raw_line[i];
            char next = (i + 1 < raw_line.size()) ? raw_line[i + 1] : '\0';
            if (in_block_comment) {
                if (c == '*' && next == '/') {
                    in_block_comment = false;
                    ++i;
                    clean.push_back(' ');
                }
                continue;
            }
            if (in_raw_str) {
                if (c == ')' && i + 1 + raw_delim.size() < raw_line.size() &&
                    raw_line.compare(i + 1, raw_delim.size(), raw_delim) == 0 &&
                    raw_line[i + 1 + raw_delim.size()] == '"') {
                    in_raw_str = false;
                    i += 1 + raw_delim.size();
                    raw_delim.clear();
                    clean.push_back(' ');
                }
                continue;
            }
            if (in_str) {
                clean.push_back(c);
                if (c == '\\' && i + 1 < raw_line.size()) {
                    clean.push_back(raw_line[++i]);
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (in_chr) {
                clean.push_back(c);
                if (c == '\\' && i + 1 < raw_line.size()) {
                    clean.push_back(raw_line[++i]);
                } else if (c == '\'') {
                    in_chr = false;
                }
                continue;
            }
            if (c == '/' && next == '/') break;
            if (c == '/' && next == '*') {
                in_block_comment = true;
                ++i;
                clean.push_back(' ');
                continue;
            }
            if (c == 'R' && next == '"' && isRawPrefixStart(raw_line, i)) {
                size_t open_p = std::string::npos;
                bool valid_delim = true;
                for (size_t k = i + 2; k < raw_line.size() && k <= i + 18; ++k) {
                    char dc = raw_line[k];
                    if (dc == '(') { open_p = k; break; }
                    if (dc == ')' || dc == '\\' || std::isspace(static_cast<unsigned char>(dc))) {
                        valid_delim = false;
                        break;
                    }
                }
                if (valid_delim && open_p != std::string::npos) {
                    raw_delim = raw_line.substr(i + 2, open_p - (i + 2));
                    in_raw_str = true;
                    i = open_p;
                    clean.push_back(' ');
                    continue;
                }
            }
            if (c == '"') in_str = true;
            else if (c == '\'') in_chr = true;
            clean.push_back(c);
        }

        std::string trimmed = TrimCopy(clean);
        if (trimmed.empty() || trimmed[0] != '#') continue;

        size_t pos = 1;
        while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) ++pos;
        size_t kw_start = pos;
        while (pos < trimmed.size() && (std::isalpha(static_cast<unsigned char>(trimmed[pos])) || trimmed[pos] == '_')) ++pos;
        const std::string directive = trimmed.substr(kw_start, pos - kw_start);
        const std::string rest = TrimCopy(trimmed.substr(pos));

        if (directive == "if") {
            FPpEval ev = EvaluatePpExpr(rest);
            if (ev.truth == EPpTruth::KnownTrue) {
                pp_stack.push_back({true, false, ev.guard_label});
            } else if (ev.truth == EPpTruth::KnownFalse) {
                pp_stack.push_back({false, true, ev.guard_label});
            } else {
                pp_stack.push_back({false, false, {}});
            }
            continue;
        }
        if (directive == "ifdef") {
            const std::string sym = TrimCopy(rest);
            if (IsKnownInactiveRuntimeMacro(sym)) {
                pp_stack.push_back({false, true, sym});
            } else if (IsKnownActiveRuntimeMacro(sym)) {
                pp_stack.push_back({true, false, sym});
            } else {
                pp_stack.push_back({false, false, {}});
            }
            continue;
        }
        if (directive == "ifndef") {
            const std::string sym = TrimCopy(rest);
            if (IsKnownInactiveRuntimeMacro(sym)) {
                pp_stack.push_back({true, false, sym});
            } else if (IsKnownActiveRuntimeMacro(sym)) {
                pp_stack.push_back({false, true, sym});
            } else {
                pp_stack.push_back({false, false, {}});
            }
            continue;
        }
        if (directive == "elif") {
            if (!pp_stack.empty()) {
                auto& top = pp_stack.back();
                if (top.any_known_true_taken) {
                    top.cur_inactive = true;
                    if (!top.guard_label.empty() && top.guard_label[0] != '!') {
                        top.guard_label = "!" + top.guard_label;
                    }
                } else {
                    FPpEval ev = EvaluatePpExpr(rest);
                    if (ev.truth == EPpTruth::KnownTrue) {
                        top.any_known_true_taken = true;
                        top.cur_inactive = false;
                        top.guard_label = ev.guard_label;
                    } else if (ev.truth == EPpTruth::KnownFalse) {
                        top.cur_inactive = true;
                        top.guard_label = ev.guard_label;
                    } else {
                        top.cur_inactive = false;
                        top.guard_label.clear();
                    }
                }
            }
            continue;
        }
        if (directive == "else") {
            if (!pp_stack.empty()) {
                auto& top = pp_stack.back();
                if (top.any_known_true_taken) {
                    top.cur_inactive = true;
                    if (!top.guard_label.empty() && top.guard_label[0] != '!') {
                        top.guard_label = "!" + top.guard_label;
                    }
                } else {
                    top.cur_inactive = false;
                    top.guard_label.clear();
                }
            }
            continue;
        }
        if (directive == "endif") {
            if (!pp_stack.empty()) pp_stack.pop_back();
            continue;
        }
        if (directive != "include") continue;

        if (rest.size() < 3) continue;
        bool is_angle = false;
        std::string inc_target;
        if (rest[0] == '"') {
            size_t q2 = rest.find('"', 1);
            if (q2 != std::string::npos && q2 > 1) {
                inc_target = rest.substr(1, q2 - 1);
                is_angle = false;
            }
        } else if (rest[0] == '<') {
            size_t g2 = rest.find('>', 1);
            if (g2 != std::string::npos && g2 > 1) {
                inc_target = rest.substr(1, g2 - 1);
                is_angle = true;
            }
        }
        if (inc_target.empty()) continue;
        for (char& ch : inc_target) {
            if (ch == '\\') ch = '/';
        }

        // Ignore UHT-generated headers (*.generated.h) which are emitted immediately prior to compile
        static const std::string kGenSuffix = ".generated.h";
        if (inc_target.size() >= kGenSuffix.size() &&
            inc_target.compare(inc_target.size() - kGenSuffix.size(), kGenSuffix.size(), kGenSuffix) == 0) {
            continue;
        }

        bool guarded = false;
        std::string guard_cond;
        for (const auto& fr : pp_stack) {
            if (fr.cur_inactive) {
                guarded = true;
                guard_cond = fr.guard_label;
                break;
            }
        }
        out.push_back({std::move(inc_target), line_no, is_angle, guarded, std::move(guard_cond)});
    }
    return out;
}

static bool HeaderNeedsUhtGenUnit(const fs::path& hdr_path) {
    std::ifstream f(hdr_path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string cleaned = StripCSharpComments(ss.str());
    static const std::regex kDeclRe(R"(\b(?:UCLASS|USTRUCT|UINTERFACE)\s*\()");
    static const std::regex kBodyRe(R"(\b(?:GENERATED_BODY|GENERATED_USTRUCT_BODY)\s*\()");
    return std::regex_search(cleaned, kDeclRe) && std::regex_search(cleaned, kBodyRe);
}

static bool PathStartsWithDir(const std::string& norm_path, const std::string& norm_dir);

FProjectPreflightReport PreflightProjectCompatibility(const std::string& uproject_path,
                                                      const std::string& engine_root) {
    FProjectPreflightReport report;
    report.compiled = false;
    std::error_code ec;

    if (uproject_path.empty()) {
        report.error = "uproject_path is empty";
        return report;
    }

    fs::path uproj = fs::absolute(uproject_path, ec).lexically_normal();
    if (ec || !fs::is_regular_file(uproj, ec)) {
        report.error = "Could not read uproject: " + uproject_path;
        return report;
    }
    report.uproject_path = uproj.string();
    report.project_name = uproj.stem().string();

    fs::path proj_dir = uproj.parent_path();
    fs::path engine_dir = engine_root.empty()
        ? ResolveEngineRootPath()
        : fs::absolute(engine_root, ec).lexically_normal();

    FString json_text;
    if (!FFileHelper::LoadFileToString(json_text, uproj.string().c_str())) {
        report.error = "Could not read uproject: " + uproj.string();
        return report;
    }

    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(json_text), root) || !root) {
        report.error = "Invalid JSON in uproject: " + uproj.string();
        return report;
    }

    struct RawModDecl {
        std::string name;
        std::string type;
        bool is_runtime = true;
    };
    std::vector<RawModDecl> decls;
    std::unordered_set<std::string> all_proj_mod_names;
    std::unordered_set<std::string> runtime_mod_names;

    const auto& mods = root->GetArrayField(TEXT("Modules"));
    for (int32 i = 0; i < mods.Num(); ++i) {
        if (!mods[i] || mods[i]->Type != EJson::Object) continue;
        auto mo = mods[i]->AsObject();
        std::string mname = mo->GetStringField(TEXT("Name")).Std();
        std::string mtype = mo->GetStringField(TEXT("Type")).Std();
        if (mname.empty()) continue;
        const bool is_rt = IsRuntimeModuleType(mtype);
        decls.push_back({mname, mtype.empty() ? std::string("Runtime") : mtype, is_rt});
        all_proj_mod_names.insert(mname);
        if (is_rt) runtime_mod_names.insert(mname);
    }

    // Parse .Build.cs dependencies for every declared module
    std::unordered_map<std::string, FModuleBuildCsDeps> deps_by_mod;
    for (const auto& d : decls) {
        deps_by_mod[d.name] = ParseModuleBuildCsDependencies(proj_dir / "Source" / d.name, d.name);
    }

    // Index every module's Public/ header tree so we can distinguish missing module dependencies
    // from truly unsupported engine APIs (NEVER index Private/ directories as public providers!).
    std::unordered_map<std::string, std::vector<std::string>> public_header_providers;
    for (const auto& d : decls) {
        if (!d.is_runtime) continue;
        fs::path pub_root = proj_dir / "Source" / d.name / "Public";
        if (!fs::is_directory(pub_root, ec)) continue;
        for (const auto& ent : fs::recursive_directory_iterator(pub_root, fs::directory_options::skip_permission_denied, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string rel = fs::relative(ent.path(), pub_root, ec).generic_string();
            if (!rel.empty()) {
                public_header_providers[rel].push_back(d.name);
            }
        }
    }
    for (auto& [hdr, provs] : public_header_providers) {
        std::sort(provs.begin(), provs.end());
        provs.erase(std::unique(provs.begin(), provs.end()), provs.end());
    }

    const fs::path eng_inc = engine_dir / "include";
    const fs::path eng_ue_inc = engine_dir / "include" / "ue";
    const fs::path proj_src_root = proj_dir / "Source";
    std::string proj_src_norm = fs::weakly_canonical(proj_src_root, ec).generic_string();
    if (ec || proj_src_norm.empty()) proj_src_norm = proj_src_root.lexically_normal().generic_string();

    // Shared parsed include cache across all modules/TUs in this preflight pass
    std::unordered_map<std::string, std::vector<FParsedIncludeEntry>> parsed_file_cache;
    auto getIncludesForFile = [&](const fs::path& p) -> const std::vector<FParsedIncludeEntry>& {
        std::error_code cec;
        fs::path canon = fs::weakly_canonical(p, cec);
        std::string key = (cec || canon.empty()) ? p.lexically_normal().generic_string() : canon.generic_string();
        auto it = parsed_file_cache.find(key);
        if (it != parsed_file_cache.end()) return it->second;
        auto ins = parsed_file_cache.emplace(std::move(key), ParseCppFileIncludes(p));
        return ins.first->second;
    };

    auto relProjPath = [&](const fs::path& p) -> std::string {
        std::error_code rec;
        fs::path r = fs::relative(p, proj_dir, rec);
        return (!rec && !r.empty()) ? r.generic_string() : p.lexically_normal().generic_string();
    };

    report.modules.reserve(decls.size());
    std::unordered_map<std::string, size_t> mod_index_by_name;

    for (const auto& d : decls) {
        FModulePreflightReport mr;
        mr.name = d.name;
        mr.type = d.type;
        mr.is_runtime = d.is_runtime;
        const auto& bdeps = deps_by_mod[d.name];
        mr.dependencies = bdeps.all_deps;
        for (const auto& dep : bdeps.all_deps) {
            if (d.is_runtime) {
                if (runtime_mod_names.count(dep)) mr.project_dependencies.push_back(dep);
            } else {
                if (all_proj_mod_names.count(dep)) mr.project_dependencies.push_back(dep);
            }
        }
        std::sort(mr.project_dependencies.begin(), mr.project_dependencies.end());

        if (!d.is_runtime) {
            mr.compatible = false;
            mr.status = "skipped_non_runtime";
            mod_index_by_name[d.name] = report.modules.size();
            report.modules.push_back(std::move(mr));
            continue;
        }

        report.runtime_module_count++;
        fs::path mod_src = proj_src_root / d.name;
        if (!fs::is_directory(mod_src, ec)) {
            mr.compatible = false;
            mr.status = "blocked_direct";
            mr.source_error = "Module source directory missing: " + mod_src.string();
            mod_index_by_name[d.name] = report.modules.size();
            report.modules.push_back(std::move(mr));
            continue;
        }

        // Exact compiler include search roots for this module (engine + module + declared dep Public/ only)
        std::vector<std::string> dep_pub_dirs =
            ResolveModulePublicDepIncludeDirs(d.name, proj_dir, runtime_mod_names, deps_by_mod);
        std::vector<fs::path> search_roots;
        search_roots.push_back(eng_inc);
        search_roots.push_back(eng_ue_inc);
        search_roots.push_back(proj_src_root);
        search_roots.push_back(mod_src);
        if (fs::is_directory(mod_src / "Public", ec)) search_roots.push_back(mod_src / "Public");
        if (fs::is_directory(mod_src / "Private", ec)) search_roots.push_back(mod_src / "Private");
        for (const auto& dp : dep_pub_dirs) search_roots.emplace_back(dp);

        auto resolveInclude = [&](const fs::path& cur_file,
                                  const std::string& header,
                                  bool is_angle,
                                  fs::path& out_resolved,
                                  bool& out_is_project_header) -> bool {
            std::error_code rec;
            out_is_project_header = false;
            if (!is_angle) {
                fs::path local_cand = (cur_file.parent_path() / header).lexically_normal();
                if (fs::is_regular_file(local_cand, rec)) {
                    out_resolved = local_cand;
                    fs::path c = fs::weakly_canonical(local_cand, rec);
                    const std::string cn = (rec || c.empty()) ? local_cand.generic_string() : c.generic_string();
                    out_is_project_header = PathStartsWithDir(cn, proj_src_norm);
                    return true;
                }
            }
            for (const auto& root_dir : search_roots) {
                fs::path cand = (root_dir / header).lexically_normal();
                if (fs::is_regular_file(cand, rec)) {
                    out_resolved = cand;
                    fs::path c = fs::weakly_canonical(cand, rec);
                    const std::string cn = (rec || c.empty()) ? cand.generic_string() : c.generic_string();
                    out_is_project_header = PathStartsWithDir(cn, proj_src_norm);
                    return true;
                }
            }
            const std::string norm_hdr = fs::path(header).lexically_normal().generic_string();
            if (IsStandardOrSystemHeader(header) || (!norm_hdr.empty() && IsStandardOrSystemHeader(norm_hdr))) {
                out_resolved.clear();
                out_is_project_header = false;
                return true;
            }
            return false;
        };

        // Collect all translation units (.cpp/.cc/.cxx) and module headers deterministically sorted
        std::vector<fs::path> tu_files;
        std::vector<fs::path> hdr_files;
        for (const auto& ent : fs::recursive_directory_iterator(mod_src, fs::directory_options::skip_permission_denied, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string ext = LowerAsciiCopy(ent.path().extension().string());
            if (ext == ".cpp" || ext == ".cc" || ext == ".cxx") {
                tu_files.push_back(ent.path());
            } else if (ext == ".h" || ext == ".hpp") {
                hdr_files.push_back(ent.path());
            }
        }
        std::sort(tu_files.begin(), tu_files.end(),
                  [&](const fs::path& a, const fs::path& b) { return relProjPath(a) < relProjPath(b); });
        std::sort(hdr_files.begin(), hdr_files.end(),
                  [&](const fs::path& a, const fs::path& b) { return relProjPath(a) < relProjPath(b); });

        mr.translation_unit_count = static_cast<int>(tu_files.size());

        // Deduplicated findings maps keyed by "header|file|line"
        std::unordered_map<std::string, FPreflightUnavailableHeader> hard_findings;
        std::unordered_map<std::string, FPreflightUnavailableHeader> guarded_findings;
        std::unordered_set<std::string> blocked_unit_set;
        std::unordered_set<std::string> visited_unguarded_in_module;

        auto scanTranslationUnitRoot = [&](const fs::path& tu) {
            const std::string tu_rel = relProjPath(tu);
            std::unordered_set<std::string> active_stack;
            std::unordered_set<std::string> visited_in_tu;
            std::vector<std::string> chain;

            std::function<void(const fs::path&, bool, const std::string&)> scanFile =
                [&](const fs::path& cur_file, bool inherited_guarded, const std::string& inherited_guard) {
                    std::error_code cec;
                    fs::path canon = fs::weakly_canonical(cur_file, cec);
                    const std::string canon_key = (cec || canon.empty())
                        ? cur_file.lexically_normal().generic_string()
                        : canon.generic_string();
                    if (active_stack.count(canon_key)) return; // Include cycle: never false-block or recurse!
                    const std::string visit_key = canon_key + (inherited_guarded ? "|G" : "|U");
                    if (!visited_in_tu.insert(visit_key).second) return;
                    if (!inherited_guarded) visited_unguarded_in_module.insert(canon_key);

                    active_stack.insert(canon_key);
                    const std::string cur_rel = relProjPath(cur_file);
                    chain.push_back(cur_rel);

                    const auto& incs = getIncludesForFile(cur_file);
                    for (const auto& inc : incs) {
                        const bool eff_guarded = inherited_guarded || inc.guarded;
                        const std::string eff_guard = inherited_guarded ? inherited_guard : inc.guard_condition;

                        fs::path resolved;
                        bool is_proj_hdr = false;
                        if (resolveInclude(cur_file, inc.raw_header, inc.is_angle, resolved, is_proj_hdr)) {
                            if (is_proj_hdr && !resolved.empty()) {
                                scanFile(resolved, eff_guarded, eff_guard);
                            }
                            continue;
                        }

                        // Unresolved header: check if another sibling runtime module exposes it under Public/
                        std::string provider;
                        const std::string norm_inc = fs::path(inc.raw_header).lexically_normal().generic_string();
                        auto pit = public_header_providers.find(inc.raw_header);
                        if (pit == public_header_providers.end() && !norm_inc.empty()) {
                            pit = public_header_providers.find(norm_inc);
                        }
                        if (pit != public_header_providers.end()) {
                            for (const auto& pm : pit->second) {
                                if (pm != d.name) { provider = pm; break; }
                            }
                        }

                        std::string cap, alt;
                        ClassifyUnavailableHeaderCapability(inc.raw_header, provider, d.name, cap, alt);

                        const std::string fkey = inc.raw_header + "|" + cur_rel + "|" + std::to_string(inc.line);
                        auto& target_map = eff_guarded ? guarded_findings : hard_findings;
                        auto fit = target_map.find(fkey);
                        if (fit == target_map.end()) {
                            FPreflightUnavailableHeader entry;
                            entry.header = inc.raw_header;
                            entry.file = cur_rel;
                            entry.line = inc.line;
                            entry.capability = cap;
                            entry.native_alternative = alt;
                            entry.public_header_provider = provider;
                            entry.include_chain = chain;
                            entry.affected_units.push_back(tu_rel);
                            entry.guarded = eff_guarded;
                            entry.guard_condition = eff_guard;
                            target_map.emplace(fkey, std::move(entry));
                        } else {
                            auto& au = fit->second.affected_units;
                            if (std::find(au.begin(), au.end(), tu_rel) == au.end()) {
                                au.push_back(tu_rel);
                            }
                        }
                        if (!eff_guarded) {
                            blocked_unit_set.insert(tu_rel);
                        }
                    }

                    chain.pop_back();
                    active_stack.erase(canon_key);
                };

            scanFile(tu, false, "");
        };

        for (const auto& tu : tu_files) {
            scanTranslationUnitRoot(tu);
        }

        // Also scan orphan reflected headers (UCLASS/USTRUCT/UINTERFACE + GENERATED_BODY) not reached from any .cpp,
        // since BuildProject runs ooo-uht and compiles their generated <Stem>.gen.cpp translation units!
        for (const auto& hdr : hdr_files) {
            std::error_code cec;
            fs::path canon = fs::weakly_canonical(hdr, cec);
            const std::string canon_key = (cec || canon.empty())
                ? hdr.lexically_normal().generic_string()
                : canon.generic_string();
            if (visited_unguarded_in_module.count(canon_key)) continue;
            if (!HeaderNeedsUhtGenUnit(hdr)) continue;
            mr.translation_unit_count++;
            scanTranslationUnitRoot(hdr);
        }
        report.runtime_unit_count += mr.translation_unit_count;

        // Remove any guarded warning that also appeared as a hard unguarded blocker at the exact same file:line
        for (const auto& [k, _] : hard_findings) {
            guarded_findings.erase(k);
        }

        auto finalizeFindings = [](std::unordered_map<std::string, FPreflightUnavailableHeader>& src_map,
                                   std::vector<FPreflightUnavailableHeader>& dst_vec) {
            dst_vec.reserve(src_map.size());
            for (auto& [_, entry] : src_map) {
                std::sort(entry.affected_units.begin(), entry.affected_units.end());
                dst_vec.push_back(std::move(entry));
            }
            std::sort(dst_vec.begin(), dst_vec.end(),
                      [](const FPreflightUnavailableHeader& a, const FPreflightUnavailableHeader& b) {
                          if (a.header != b.header) return a.header < b.header;
                          if (a.file != b.file) return a.file < b.file;
                          return a.line < b.line;
                      });
        };
        finalizeFindings(hard_findings, mr.unavailable_headers);
        finalizeFindings(guarded_findings, mr.guarded_warnings);

        mr.blocked_units.assign(blocked_unit_set.begin(), blocked_unit_set.end());
        std::sort(mr.blocked_units.begin(), mr.blocked_units.end());
        mr.blocked_unit_count = static_cast<int>(mr.blocked_units.size());
        report.blocked_unit_count += mr.blocked_unit_count;

        mod_index_by_name[d.name] = report.modules.size();
        report.modules.push_back(std::move(mr));
    }

    // Propagate transitive module blockers across project_dependencies (cycle-safe DFS)
    std::unordered_set<std::string> direct_blocked_mods;
    for (const auto& m : report.modules) {
        if (m.is_runtime && (!m.unavailable_headers.empty() || !m.source_error.empty())) {
            direct_blocked_mods.insert(m.name);
        }
    }

    std::unordered_set<std::string> missing_caps_set;
    std::vector<std::string> compatible_runtime_mods;
    for (auto& m : report.modules) {
        if (!m.is_runtime) continue;

        std::unordered_set<std::string> visited_deps;
        std::vector<std::string> stack = m.project_dependencies;
        std::unordered_set<std::string> tblockers;
        while (!stack.empty()) {
            std::string dep = std::move(stack.back());
            stack.pop_back();
            if (dep == m.name || !visited_deps.insert(dep).second) continue;
            if (direct_blocked_mods.count(dep)) {
                tblockers.insert(dep);
            }
            auto mit = mod_index_by_name.find(dep);
            if (mit != mod_index_by_name.end() && report.modules[mit->second].is_runtime) {
                for (const auto& sub : report.modules[mit->second].project_dependencies) {
                    if (!visited_deps.count(sub)) stack.push_back(sub);
                }
            }
        }
        m.transitive_blockers.assign(tblockers.begin(), tblockers.end());
        std::sort(m.transitive_blockers.begin(), m.transitive_blockers.end());

        const bool is_direct = direct_blocked_mods.count(m.name) > 0;
        if (is_direct) {
            m.compatible = false;
            m.status = "blocked_direct";
            report.blocked_modules.push_back(m.name);
            for (const auto& uh : m.unavailable_headers) {
                if (!uh.capability.empty()) missing_caps_set.insert(uh.capability);
            }
            if (!m.source_error.empty()) missing_caps_set.insert("missing_module_source");
        } else if (!m.transitive_blockers.empty()) {
            m.compatible = false;
            m.status = "blocked_transitive";
            report.blocked_modules.push_back(m.name);
        } else {
            m.compatible = true;
            m.status = "compatible";
            compatible_runtime_mods.push_back(m.name);
        }
    }

    std::sort(report.blocked_modules.begin(), report.blocked_modules.end());
    report.missing_capabilities.assign(missing_caps_set.begin(), missing_caps_set.end());
    std::sort(report.missing_capabilities.begin(), report.missing_capabilities.end());
    report.buildable_dependency_closure = OrderProjectModulesTopologically(compatible_runtime_mods, deps_by_mod);
    report.ok = true;
    report.project_complete = report.blocked_modules.empty();
    return report;
}

std::string FormatProjectPreflightJson(const FProjectPreflightReport& report) {
    auto writeStrArr = [](std::ostringstream& ss, const std::vector<std::string>& arr) {
        ss << "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << Telemetry::EscapeJson(arr[i]) << "\"";
        }
        ss << "]";
    };
    auto writeHeaderArr = [&](std::ostringstream& ss, const std::vector<FPreflightUnavailableHeader>& arr) {
        ss << "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) ss << ",";
            const auto& h = arr[i];
            ss << "{\"header\":\"" << Telemetry::EscapeJson(h.header)
               << "\",\"file\":\"" << Telemetry::EscapeJson(h.file)
               << "\",\"line\":" << h.line
               << ",\"capability\":\"" << Telemetry::EscapeJson(h.capability)
               << "\",\"native_alternative\":\"" << Telemetry::EscapeJson(h.native_alternative)
               << "\",\"public_header_provider\":\"" << Telemetry::EscapeJson(h.public_header_provider)
               << "\",\"include_chain\":";
            writeStrArr(ss, h.include_chain);
            ss << ",\"affected_units\":";
            writeStrArr(ss, h.affected_units);
            ss << ",\"guarded\":" << (h.guarded ? "true" : "false")
               << ",\"guard_condition\":\"" << Telemetry::EscapeJson(h.guard_condition) << "\"}";
        }
        ss << "]";
    };

    std::ostringstream ss;
    ss << "{\"ok\":" << (report.ok ? "true" : "false")
       << ",\"compiled\":" << (report.compiled ? "true" : "false")
       << ",\"project_complete\":" << (report.project_complete ? "true" : "false");
    if (!report.error.empty()) {
        ss << ",\"error\":\"" << Telemetry::EscapeJson(report.error) << "\"";
    }
    ss << ",\"uproject_path\":\"" << Telemetry::EscapeJson(report.uproject_path)
       << "\",\"project_name\":\"" << Telemetry::EscapeJson(report.project_name)
       << "\",\"runtime_module_count\":" << report.runtime_module_count
       << ",\"runtime_unit_count\":" << report.runtime_unit_count
       << ",\"blocked_unit_count\":" << report.blocked_unit_count
       << ",\"modules\":[";
    for (size_t i = 0; i < report.modules.size(); ++i) {
        if (i > 0) ss << ",";
        const auto& m = report.modules[i];
        ss << "{\"name\":\"" << Telemetry::EscapeJson(m.name)
           << "\",\"type\":\"" << Telemetry::EscapeJson(m.type)
           << "\",\"is_runtime\":" << (m.is_runtime ? "true" : "false")
           << ",\"compatible\":" << (m.compatible ? "true" : "false")
           << ",\"status\":\"" << Telemetry::EscapeJson(m.status)
           << "\",\"translation_unit_count\":" << m.translation_unit_count
           << ",\"blocked_unit_count\":" << m.blocked_unit_count
           << ",\"blocked_units\":";
        writeStrArr(ss, m.blocked_units);
        ss << ",\"dependencies\":";
        writeStrArr(ss, m.dependencies);
        ss << ",\"project_dependencies\":";
        writeStrArr(ss, m.project_dependencies);
        ss << ",\"transitive_blockers\":";
        writeStrArr(ss, m.transitive_blockers);
        ss << ",\"unavailable_headers\":";
        writeHeaderArr(ss, m.unavailable_headers);
        ss << ",\"guarded_warnings\":";
        writeHeaderArr(ss, m.guarded_warnings);
        if (!m.source_error.empty()) {
            ss << ",\"source_error\":\"" << Telemetry::EscapeJson(m.source_error) << "\"";
        }
        ss << "}";
    }
    ss << "],\"buildable_dependency_closure\":";
    writeStrArr(ss, report.buildable_dependency_closure);
    ss << ",\"blocked_modules\":";
    writeStrArr(ss, report.blocked_modules);
    ss << ",\"missing_capabilities\":";
    writeStrArr(ss, report.missing_capabilities);
    ss << "}";
    return ss.str();
}

static std::string ComputeProjectSourceTreeBlake3(const fs::path& proj_dir) {
    std::error_code ec;
    fs::path src_root = proj_dir / "Source";
    std::vector<fs::path> files;
    if (fs::is_directory(src_root, ec)) {
        for (const auto& ent : fs::recursive_directory_iterator(src_root, fs::directory_options::skip_permission_denied, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            files.push_back(ent.path());
        }
    }
    std::sort(files.begin(), files.end());

    OooBlake3Hasher h;
    ooo_blake3_init(&h);
    const char kBanner[] = "ooo-src-tree-v1\n";
    ooo_blake3_update(&h, kBanner, sizeof(kBanner) - 1);
    char buf[16384];
    for (const auto& p : files) {
        std::string rel = fs::relative(p, proj_dir, ec).generic_string();
        ooo_blake3_update(&h, rel.data(), rel.size());
        ooo_blake3_update(&h, "\0", 1);
        std::ifstream f(p, std::ios::binary);
        while (f) {
            f.read(buf, sizeof(buf));
            std::streamsize n = f.gcount();
            if (n > 0) ooo_blake3_update(&h, buf, static_cast<size_t>(n));
        }
        ooo_blake3_update(&h, "\0", 1);
    }
    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    return BytesToHex(digest, 32);
}

static std::vector<std::string> ParseMakeDepfile(const fs::path& depfile) {
    std::vector<std::string> deps;
    std::ifstream f(depfile, std::ios::binary);
    if (!f) return deps;
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string raw = ss.str();

    // Join Makefile line continuations ("\\\n" / "\\\r\n")
    std::string joined;
    joined.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1 < raw.size()) {
            if (raw[i + 1] == '\n') { ++i; joined.push_back(' '); continue; }
            if (raw[i + 1] == '\r' && i + 2 < raw.size() && raw[i + 2] == '\n') { i += 2; joined.push_back(' '); continue; }
        }
        joined.push_back(raw[i]);
    }

    // Skip target up to first unescaped ": " or ":\n" or ":\t"
    size_t pos = 0;
    while (pos < joined.size()) {
        if (joined[pos] == '\\' && pos + 1 < joined.size()) { pos += 2; continue; }
        if (joined[pos] == ':' && (pos + 1 == joined.size() || std::isspace(static_cast<unsigned char>(joined[pos + 1])))) {
            ++pos;
            break;
        }
        ++pos;
    }

    std::string cur;
    for (size_t i = pos; i < joined.size(); ++i) {
        char c = joined[i];
        if (c == '\\' && i + 1 < joined.size() && (joined[i + 1] == ' ' || joined[i + 1] == '#' || joined[i + 1] == '\\')) {
            cur.push_back(joined[i + 1]);
            ++i;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) {
                deps.push_back(std::move(cur));
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) deps.push_back(std::move(cur));
    return deps;
}

static std::vector<std::string> ParseMsvcShowIncludes(const std::string& output) {
    std::vector<std::string> deps;
    std::istringstream iss(StripAnsiEscapes(output));
    std::string line;
    const std::string prefix = "Note: including file:";
    while (std::getline(iss, line)) {
        std::string t = TrimCopy(line);
        if (t.rfind(prefix, 0) == 0) {
            std::string p = TrimCopy(t.substr(prefix.size()));
            if (!p.empty()) deps.push_back(std::move(p));
        }
    }
    return deps;
}

static bool PathStartsWithDir(const std::string& norm_path, const std::string& norm_dir) {
    if (norm_dir.empty() || norm_path.size() < norm_dir.size()) return false;
#ifdef _WIN32
    auto lowerStr = [](std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    const std::string a = lowerStr(norm_path);
    const std::string b = lowerStr(norm_dir);
#else
    const std::string& a = norm_path;
    const std::string& b = norm_dir;
#endif
    if (a.compare(0, b.size(), b) != 0) return false;
    return a.size() == b.size() || a[b.size()] == '/';
}

static bool IsTrackedExternalDependency(const fs::path& dep_path,
                                        const fs::path& engine_dir,
                                        const fs::path& gen_dir,
                                        const std::string& sdk_path,
                                        std::string& out_norm_path) {
    std::error_code ec;
    if (!fs::is_regular_file(dep_path, ec)) return false;
    fs::path abs_p = fs::weakly_canonical(dep_path, ec);
    if (ec) abs_p = fs::absolute(dep_path, ec).lexically_normal();
    const std::string norm = abs_p.generic_string();

    // Engine headers are covered by engine_abi; generated files are covered by generated_files
    const std::string eng_inc = (engine_dir / "include").lexically_normal().generic_string();
    const std::string gen_norm = gen_dir.lexically_normal().generic_string();
    if (PathStartsWithDir(norm, eng_inc) || PathStartsWithDir(norm, gen_norm)) return false;

    // System / SDK headers are covered by toolchain.sdk_path + compiler_identity
    if (!sdk_path.empty()) {
        fs::path sdk_c = fs::weakly_canonical(fs::path(sdk_path), ec);
        const std::string sdk_norm = (ec ? fs::path(sdk_path).lexically_normal() : sdk_c).generic_string();
        if (PathStartsWithDir(norm, sdk_norm)) return false;
    }
    static const char* kSystemRoots[] = {
        "/Applications/Xcode.app",
        "/Library/Developer",
        "/usr/include",
        "/usr/lib",
        "/usr/local/include",
        "C:/Program Files",
        "C:/Program Files (x86)",
        "C:/Windows"
    };
    for (const char* sr : kSystemRoots) {
        if (PathStartsWithDir(norm, sr)) return false;
    }

    out_norm_path = norm;
    return true;
}

static bool WriteModuleBuildManifest(const fs::path& manifest_path,
                                     const std::string& mod_name,
                                     const std::string& engine_abi,
                                     const std::string& uproj_blake3,
                                     const std::vector<std::string>& runtime_mods,
                                     const FResolvedBuildToolchain& tc,
                                     const std::string& flags_blake3,
                                     const std::string& src_tree_blake3,
                                     const std::vector<std::pair<std::string, std::string>>& deps,
                                     const std::vector<std::pair<std::string, std::string>>& gen_files,
                                     const std::string& out_lib_blake3) {
    std::ofstream mf(manifest_path, std::ios::binary | std::ios::trunc);
    if (!mf) return false;
    mf << "{\n"
       << "  \"manifest_version\": 1,\n"
       << "  \"module_name\": \"" << Telemetry::EscapeJson(mod_name) << "\",\n"
       << "  \"engine_abi\": \"" << Telemetry::EscapeJson(engine_abi) << "\",\n"
       << "  \"uproject_blake3\": \"" << Telemetry::EscapeJson(uproj_blake3) << "\",\n"
       << "  \"runtime_modules\": [";
    for (size_t i = 0; i < runtime_mods.size(); ++i) {
        if (i > 0) mf << ",";
        mf << "\"" << Telemetry::EscapeJson(runtime_mods[i]) << "\"";
    }
    mf << "],\n"
       << "  \"toolchain\": {\n"
       << "    \"kind\": \"" << Telemetry::EscapeJson(tc.kind_name) << "\",\n"
       << "    \"compiler_path\": \"" << Telemetry::EscapeJson(tc.cxx) << "\",\n"
       << "    \"compiler_identity\": \"" << Telemetry::EscapeJson(tc.compiler_identity) << "\",\n"
       << "    \"linker_path\": \"" << Telemetry::EscapeJson(tc.linker) << "\",\n"
       << "    \"sdk_path\": \"" << Telemetry::EscapeJson(tc.sdk) << "\",\n"
       << "    \"flags_blake3\": \"" << Telemetry::EscapeJson(flags_blake3) << "\"\n"
       << "  },\n"
       << "  \"module_source_tree_blake3\": \"" << Telemetry::EscapeJson(src_tree_blake3) << "\",\n"
       << "  \"dependencies\": [\n";
    for (size_t i = 0; i < deps.size(); ++i) {
        mf << "    {\"path\":\"" << Telemetry::EscapeJson(deps[i].first)
           << "\",\"blake3\":\"" << Telemetry::EscapeJson(deps[i].second) << "\"}"
           << (i + 1 < deps.size() ? "," : "") << "\n";
    }
    mf << "  ],\n"
       << "  \"generated_files\": [\n";
    for (size_t i = 0; i < gen_files.size(); ++i) {
        mf << "    {\"path\":\"" << Telemetry::EscapeJson(gen_files[i].first)
           << "\",\"blake3\":\"" << Telemetry::EscapeJson(gen_files[i].second) << "\"}"
           << (i + 1 < gen_files.size() ? "," : "") << "\n";
    }
    mf << "  ],\n"
       << "  \"output_lib_blake3\": \"" << Telemetry::EscapeJson(out_lib_blake3) << "\"\n"
       << "}\n";
    return static_cast<bool>(mf);
}

static bool VerifyModuleBuildManifest(const fs::path& manifest_path,
                                      const fs::path& out_lib_path,
                                      const std::string& expected_mod_name,
                                      const std::string& expected_engine_abi,
                                      const std::string& expected_uproj_blake3,
                                      const std::vector<std::string>& expected_runtime_mods,
                                      const FResolvedBuildToolchain& expected_tc,
                                      const std::string& expected_flags_blake3,
                                      const std::string& expected_src_tree_blake3) {
    std::error_code ec;
    if (!fs::is_regular_file(manifest_path, ec)) return false;
    FString txt;
    if (!FFileHelper::LoadFileToString(txt, manifest_path.string().c_str())) return false;
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) || !root.IsValid()) return false;

    int32 ver = 0;
    if (!root->TryGetNumberField(TEXT("manifest_version"), ver) || ver != 1) return false;
    if (root->GetStringField(TEXT("module_name")).Std() != expected_mod_name) return false;
    if (root->GetStringField(TEXT("engine_abi")).Std() != expected_engine_abi) return false;
    if (root->GetStringField(TEXT("uproject_blake3")).Std() != expected_uproj_blake3) return false;
    if (root->GetStringField(TEXT("module_source_tree_blake3")).Std() != expected_src_tree_blake3) return false;

    const TArray<TSharedPtr<FJsonValue>>* mods_arr = nullptr;
    if (!root->TryGetArrayField(TEXT("runtime_modules"), mods_arr) || !mods_arr) return false;
    if (static_cast<size_t>(mods_arr->Num()) != expected_runtime_mods.size()) return false;
    for (size_t i = 0; i < expected_runtime_mods.size(); ++i) {
        if (!(*mods_arr)[static_cast<int32>(i)].IsValid() ||
            (*mods_arr)[static_cast<int32>(i)]->AsString().Std() != expected_runtime_mods[i]) {
            return false;
        }
    }

    const TSharedPtr<FJsonObject>* tc_obj = nullptr;
    if (!root->TryGetObjectField(TEXT("toolchain"), tc_obj) || !tc_obj || !tc_obj->IsValid()) return false;
    if ((*tc_obj)->GetStringField(TEXT("kind")).Std() != expected_tc.kind_name) return false;
    if ((*tc_obj)->GetStringField(TEXT("compiler_path")).Std() != expected_tc.cxx) return false;
    if ((*tc_obj)->GetStringField(TEXT("compiler_identity")).Std() != expected_tc.compiler_identity) return false;
    if ((*tc_obj)->GetStringField(TEXT("linker_path")).Std() != expected_tc.linker) return false;
    if ((*tc_obj)->GetStringField(TEXT("sdk_path")).Std() != expected_tc.sdk) return false;
    if ((*tc_obj)->GetStringField(TEXT("flags_blake3")).Std() != expected_flags_blake3) return false;

    const std::string recorded_lib_hash = root->GetStringField(TEXT("output_lib_blake3")).Std();
    if (recorded_lib_hash.empty() || FileBlake3Hex(out_lib_path) != recorded_lib_hash) return false;

    auto verifyHashArray = [&](const char* field_name) -> bool {
        const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
        if (!root->TryGetArrayField(field_name, arr) || !arr) return false;
        for (int32 i = 0; i < arr->Num(); ++i) {
            if (!(*arr)[i].IsValid() || (*arr)[i]->Type != EJson::Object) return false;
            auto eo = (*arr)[i]->AsObject();
            const std::string p = eo->GetStringField(TEXT("path")).Std();
            const std::string expected_h = eo->GetStringField(TEXT("blake3")).Std();
            if (p.empty() || expected_h.empty()) return false;
            if (!fs::is_regular_file(fs::path(p), ec)) return false;
            if (FileBlake3Hex(fs::path(p)) != expected_h) return false;
        }
        return true;
    };

    if (!verifyHashArray("dependencies")) return false;
    if (!verifyHashArray("generated_files")) return false;
    return true;
}

std::string ResolveOrBuildProjectModules(const std::string& uproject_path,
                                         const std::string& explicit_module_dir,
                                         std::string* out_error,
                                         bool* out_rebuilt,
                                         std::vector<FBuildUnitFailure>* out_failures,
                                         const std::vector<std::string>& selected_modules) {
    if (out_rebuilt) *out_rebuilt = false;
    if (out_failures) out_failures->clear();
    std::error_code ec;
    fs::path uproj = fs::absolute(uproject_path).lexically_normal();
    fs::path proj_dir = uproj.parent_path();

    FString json_text;
    if (!FFileHelper::LoadFileToString(json_text, uproj.string().c_str())) {
        if (out_error) *out_error = "Cannot read uproject: " + uproj.string();
        return {};
    }
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(json_text), root) || !root) {
        if (out_error) *out_error = "Invalid JSON in uproject: " + uproj.string();
        return {};
    }

    std::vector<std::string> all_runtime_mods;
    const auto& mods = root->GetArrayField(TEXT("Modules"));
    for (int32 i = 0; i < mods.Num(); ++i) {
        if (!mods[i] || mods[i]->Type != EJson::Object) continue;
        auto mo = mods[i]->AsObject();
        std::string mname = mo->GetStringField(TEXT("Name")).Std();
        std::string mtype = mo->GetStringField(TEXT("Type")).Std();
        if (!mname.empty() && IsRuntimeModuleType(mtype)) {
            all_runtime_mods.push_back(std::move(mname));
        }
    }
    if (all_runtime_mods.empty()) {
        return explicit_module_dir.empty() ? (proj_dir / "Binaries" / "Ooo").string() : explicit_module_dir;
    }

    std::unordered_map<std::string, FModuleBuildCsDeps> deps_by_mod;
    std::unordered_set<std::string> all_runtime_set(all_runtime_mods.begin(), all_runtime_mods.end());
    for (const auto& m : all_runtime_mods) {
        deps_by_mod[m] = ParseModuleBuildCsDependencies(proj_dir / "Source" / m, m);
    }

    std::vector<std::string> runtime_mods;
    if (!selected_modules.empty()) {
        std::string sel_err;
        if (!ResolveSelectedRuntimeModuleClosure(all_runtime_mods, selected_modules, deps_by_mod, runtime_mods, sel_err)) {
            if (out_error) *out_error = sel_err;
            return {};
        }
    } else {
        runtime_mods = OrderProjectModulesTopologically(all_runtime_mods, deps_by_mod);
    }
    const bool is_partial_selection = (!selected_modules.empty() && runtime_mods.size() < all_runtime_mods.size());
    std::unordered_set<std::string> target_mod_set(runtime_mods.begin(), runtime_mods.end());

    bool has_sources = true;
    std::vector<std::string> missing_source_mods;
    for (const auto& m : runtime_mods) {
        if (!fs::is_directory(proj_dir / "Source" / m, ec)) {
            has_sources = false;
            missing_source_mods.push_back(m);
        }
    }

    const fs::path engine_dir = ResolveEngineRootPath();
    const std::string expected_sig = ComputeEngineAbiSignature();
    const FResolvedBuildToolchain tc = has_sources ? ResolveBuildToolchain() : FResolvedBuildToolchain{};
#if defined(__APPLE__)
    const std::string shlib_prefix = "lib";
    const std::string shlib_ext = ".dylib";
#elif defined(_WIN32)
    const std::string shlib_prefix = "";
    const std::string shlib_ext = ".dll";
#else
    const std::string shlib_prefix = "lib";
    const std::string shlib_ext = ".so";
#endif
    const std::string current_uproj_blake3 = has_sources ? FileBlake3Hex(uproj) : std::string();
    const std::string current_src_tree_blake3 = has_sources ? ComputeProjectSourceTreeBlake3(proj_dir) : std::string();
    std::unordered_map<std::string, std::string> mod_flags_hashes;
    if (has_sources) {
        for (const auto& m : runtime_mods) {
            std::vector<std::string> dep_pub_dirs =
                ResolveModulePublicDepIncludeDirs(m, proj_dir, target_mod_set, deps_by_mod);
            std::vector<std::string> dep_api_defines =
                ResolveModuleDepApiDefines(m, target_mod_set, deps_by_mod, tc.kind);
            std::vector<std::string> dep_link_libs;
            for (const auto& ld : deps_by_mod[m].link_deps) {
                if (target_mod_set.count(ld)) dep_link_libs.push_back(ld);
            }
            mod_flags_hashes[m] = ComputeToolchainFlagsHash(
                tc, m, engine_dir, proj_dir, proj_dir / "Source" / m, dep_pub_dirs, dep_link_libs, dep_api_defines);
        }
    }

    auto diagnoseModuleDir = [&](const fs::path& bin_dir, bool require_manifest, std::string& out_reason) -> bool {
        std::error_code dec;
        if (!fs::is_directory(bin_dir, dec)) {
            out_reason = "Module directory is not a valid directory: " + bin_dir.string();
            return false;
        }
        for (const auto& m : runtime_mods) {
            fs::path lp = bin_dir / (shlib_prefix + m + shlib_ext);
            if (!fs::is_regular_file(lp, dec)) {
                out_reason = "Missing compiled module '" + m + "' at " + lp.string();
                return false;
            }
            fs::path abi_p = lp;
            abi_p += ".abi";
            if (!fs::is_regular_file(abi_p, dec)) {
                out_reason = "Missing ABI sidecar for module '" + m + "' at " + abi_p.string();
                return false;
            }
            std::ifstream af(abi_p);
            if (!af) {
                out_reason = "Unable to read ABI sidecar for module '" + m + "' at " + abi_p.string();
                return false;
            }
            std::string got;
            std::getline(af, got);
            while (!got.empty() && (got.back() == '\r' || got.back() == '\n' || got.back() == ' ')) got.pop_back();
            if (got != expected_sig) {
                out_reason = "ABI sidecar mismatch for module '" + m + "' at " + abi_p.string() +
                             " (expected " + expected_sig + ", found " + got + ")";
                return false;
            }
            if (require_manifest) {
                fs::path manifest_p = lp;
                manifest_p += ".manifest.json";
                if (!VerifyModuleBuildManifest(manifest_p, lp, m, expected_sig, current_uproj_blake3,
                                               runtime_mods, tc, mod_flags_hashes[m], current_src_tree_blake3)) {
                    out_reason = "Build manifest stale or missing for module '" + m + "' at " + manifest_p.string();
                    return false;
                }
            }
        }
        return true;
    };

    auto dirMatchesBuildFreshness = [&](const fs::path& bin_dir) -> bool {
        std::string ignored;
        return diagnoseModuleDir(bin_dir, has_sources, ignored);
    };

    if (!explicit_module_dir.empty()) {
        fs::path exp_dir = fs::absolute(explicit_module_dir).lexically_normal();
        std::string exp_diag;
        if (diagnoseModuleDir(exp_dir, has_sources, exp_diag)) {
            return exp_dir.string();
        }
        if (!has_sources) {
            if (out_error) *out_error = exp_diag;
            return {};
        }
    }

    // Check deterministic out-of-tree cache dir keyed by BLAKE3(uproject_path [+ partial selection])
    uint8_t phash[32];
    OooBlake3Hasher ph;
    ooo_blake3_init(&ph);
    std::string cache_key_str = uproj.string();
    if (is_partial_selection) {
        std::vector<std::string> sorted_sel = runtime_mods;
        std::sort(sorted_sel.begin(), sorted_sel.end());
        cache_key_str += "|selected:";
        for (size_t i = 0; i < sorted_sel.size(); ++i) {
            if (i > 0) cache_key_str += ",";
            cache_key_str += sorted_sel[i];
        }
    }
    ooo_blake3_update(&ph, cache_key_str.data(), cache_key_str.size());
    ooo_blake3_finalize(&ph, phash, 32);
    fs::path cache_root = fs::temp_directory_path() / "ooo_mod_cache" / BytesToHex(phash, 8);
    fs::path cache_bins = cache_root / "Binaries" / "Ooo";

    if (!has_sources) {
        std::vector<fs::path> candidates;
        std::error_code cec;
        const fs::path proj_bins_ooo = proj_dir / "Binaries" / "Ooo";
        const fs::path proj_bins_flat = proj_dir / "Binaries";
        if (fs::is_directory(proj_bins_ooo, cec)) candidates.push_back(proj_bins_ooo);
        if (fs::is_directory(proj_bins_flat, cec)) candidates.push_back(proj_bins_flat);
        if (fs::is_directory(cache_bins, cec)) candidates.push_back(cache_bins);

        std::string best_diag;
        for (const auto& cand : candidates) {
            std::string diag;
            if (diagnoseModuleDir(cand, false, diag)) {
                return cand.string();
            }
            if (best_diag.empty() ||
                (diag.find("ABI sidecar") != std::string::npos && best_diag.find("ABI sidecar") == std::string::npos)) {
                best_diag = diag;
            }
        }
        if (out_error) {
            if (!best_diag.empty()) {
                *out_error = best_diag;
            } else {
                std::ostringstream ms;
                ms << "Missing compiled runtime module(s) and source directory absent for ";
                for (size_t i = 0; i < missing_source_mods.size(); ++i) {
                    if (i > 0) ms << ", ";
                    ms << "'" << missing_source_mods[i] << "'";
                }
                ms << " (no valid prebuilt modules found under " << proj_bins_flat.string() << ")";
                *out_error = ms.str();
            }
        }
        return {};
    }

    // Check in-tree project binaries first (read-only)
    fs::path proj_bins = proj_dir / "Binaries" / "Ooo";
    if (dirMatchesBuildFreshness(proj_bins)) return proj_bins.string();

    // Serialize concurrent multi-process module builds targeting the same project cache directory
    fs::create_directories(cache_root, ec);
#ifdef _WIN32
    struct ScopedCacheFileLock {
        HANDLE h = INVALID_HANDLE_VALUE;
        explicit ScopedCacheFileLock(const fs::path& lock_path) {
            h = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                OVERLAPPED ov{};
                LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov);
            }
        }
        ~ScopedCacheFileLock() {
            if (h != INVALID_HANDLE_VALUE) {
                OVERLAPPED ov{};
                UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
                CloseHandle(h);
            }
        }
    } cache_lock(cache_root / ".build.lock");
#else
    struct ScopedCacheFileLock {
        int fd = -1;
        explicit ScopedCacheFileLock(const fs::path& lock_path) {
            fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
            if (fd >= 0) {
                while (::flock(fd, LOCK_EX) != 0 && errno == EINTR) {}
            }
        }
        ~ScopedCacheFileLock() {
            if (fd >= 0) {
                ::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
    } cache_lock(cache_root / ".build.lock");
#endif

    if (dirMatchesBuildFreshness(cache_bins)) return cache_bins.string();

    // Auto-rebuild out-of-tree into cache_root whenever Source/<Mod> exists (never modifies source project!)
    if (has_sources) {
        Telemetry::Get().EmitLog("LogOooBuild", LogSeverity::Display,
            "Module inputs changed, ABI mismatch, or missing binaries for " + uproj.filename().string() +
            "; auto-rebuilding out-of-tree into " + cache_root.string());
        BuildOptions bo;
        bo.uproject_path = uproj.string();
        bo.output_dir = cache_root.string();
        bo.clean = true;
        if (!selected_modules.empty()) bo.selected_modules = runtime_mods;
        BuildResult br = BuildProject(bo);
        if (!br.ok) {
            if (out_error) *out_error = "Auto out-of-tree rebuild failed: " + br.error;
            if (out_failures) *out_failures = std::move(br.failures);
            return {};
        }
        if (out_rebuilt) *out_rebuilt = true;
        return cache_bins.string();
    }

    return proj_bins.string();
}

BuildResult BuildProject(const BuildOptions& opts) {
    BuildResult res;
    double t0 = FPlatformTime::Seconds();

    fs::path uproj = fs::absolute(opts.uproject_path).lexically_normal();
    fs::path proj_dir = uproj.parent_path();
    fs::path engine_dir = opts.engine_root.empty()
        ? ResolveEngineRootPath()
        : fs::absolute(opts.engine_root).lexically_normal();

    FString json_text;
    if (!FFileHelper::LoadFileToString(json_text, uproj.string().c_str())) {
        res.error = "Could not read uproject: " + uproj.string();
        return res;
    }

    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(json_text), root) || !root) {
        res.error = "Invalid JSON in uproject: " + uproj.string();
        return res;
    }

    const auto& modules = root->GetArrayField(TEXT("Modules"));
    if (modules.IsEmpty()) {
        res.error = "No Modules listed in " + uproj.string();
        return res;
    }

    std::vector<std::string> all_runtime_mods;
    for (const auto& modVal : modules) {
        if (!modVal || modVal->Type != EJson::Object) continue;
        auto mod_obj = modVal->AsObject();
        std::string mname = mod_obj->GetStringField(TEXT("Name")).Std();
        std::string mtype = mod_obj->GetStringField(TEXT("Type")).Std();
        if (mname.empty()) continue;
        if (!IsRuntimeModuleType(mtype)) {
            Telemetry::Get().EmitLog("LogOooBuild", LogSeverity::Display,
                "Skipping non-runtime module " + mname + " (Type=" + mtype + ")");
            continue;
        }
        all_runtime_mods.push_back(std::move(mname));
    }

    std::unordered_map<std::string, FModuleBuildCsDeps> deps_by_mod;
    for (const auto& m : all_runtime_mods) {
        deps_by_mod[m] = ParseModuleBuildCsDependencies(proj_dir / "Source" / m, m);
    }

    std::vector<std::string> runtime_mods;
    if (!opts.selected_modules.empty()) {
        std::string sel_err;
        if (!ResolveSelectedRuntimeModuleClosure(all_runtime_mods, opts.selected_modules, deps_by_mod, runtime_mods, sel_err)) {
            res.error = sel_err;
            return res;
        }
    } else {
        runtime_mods = OrderProjectModulesTopologically(all_runtime_mods, deps_by_mod);
    }
    std::unordered_set<std::string> target_mod_set(runtime_mods.begin(), runtime_mods.end());

    const FResolvedBuildToolchain tc = ResolveBuildToolchain();
    const EToolchainKind toolchain = tc.kind;
    const std::string& cxx = tc.cxx;
    const std::string& linker = tc.linker;
    const std::string& sdk = tc.sdk;
    const std::string& shlib_prefix = tc.shlib_prefix;
    const std::string& shlib_ext = tc.shlib_ext;
    const std::string& obj_ext = tc.obj_ext;
#ifdef _WIN32
    const std::string& vcvars_bat = tc.vcvars_bat;
#endif

    const std::string uproj_blake3 = FileBlake3Hex(uproj);
    const std::string src_tree_blake3 = ComputeProjectSourceTreeBlake3(proj_dir);
    fs::path last_bin_dir;

    for (const auto& mod_name : runtime_mods) {
        fs::path mod_src = proj_dir / "Source" / mod_name;
        if (!fs::is_directory(mod_src)) {
            res.error = "Module source directory missing: " + mod_src.string();
            return res;
        }

        fs::path out_base = !opts.output_dir.empty()
            ? fs::absolute(opts.output_dir).lexically_normal()
            : proj_dir;
        fs::path gen_dir = out_base / "Intermediate" / "Ooo" / "Generated" / mod_name;
        fs::path obj_dir = out_base / "Intermediate" / "Ooo" / "Obj" / mod_name;
        fs::path bin_dir = out_base / "Binaries" / "Ooo";
        last_bin_dir = bin_dir;
        std::error_code ec;
        if (opts.clean) {
            fs::remove_all(obj_dir, ec);
            fs::remove_all(gen_dir, ec);
        }
        fs::create_directories(gen_dir, ec);
        fs::create_directories(obj_dir, ec);
        fs::create_directories(bin_dir, ec);

        // 1. Run ooo-uht on all headers in module & collect .cpp files
        struct CompileUnit {
            fs::path src;
            fs::path obj;
            fs::path depfile;
            bool standalone_gen_cpp = false;
        };
        std::vector<fs::path> cpp_files;
        std::vector<std::pair<std::string, fs::path>> gen_cpps_with_body;
        int uht_count = 0;

        for (const auto& entry : fs::recursive_directory_iterator(mod_src)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            if (ext == ".h" || ext == ".hpp") {
                std::string stem = entry.path().stem().string();
                fs::path gen_h = gen_dir / (stem + ".generated.h");
                auto ur = RunUhtOnHeader(entry.path().string(), gen_h.string(), mod_name);
                if (!ur.ok) {
                    res.error = "UHT failed on " + entry.path().string() + ": " + ur.error;
                    return res;
                }
                if (ur.generated) {
                    uht_count++;
                    if (ur.has_gen_cpp_body && !ur.gen_cpp_path.empty()) {
                        gen_cpps_with_body.emplace_back(stem, fs::path(ur.gen_cpp_path));
                    }
                }
            } else if (ext == ".cpp") {
                cpp_files.push_back(entry.path());
            }
        }
        std::sort(cpp_files.begin(), cpp_files.end());

        // Detect which <Stem>.gen.cpp files are already inline-included via UE_INLINE_GENERATED_CPP_BY_NAME
        std::unordered_set<std::string> inline_included_stems;
        std::regex inline_re(R"(UE_INLINE_GENERATED_CPP_BY_NAME\s*\(\s*([A-Za-z0-9_]+)\s*\))");
        for (const auto& cpp : cpp_files) {
            std::ifstream f(cpp);
            if (!f) continue;
            std::ostringstream ss;
            ss << f.rdbuf();
            std::string txt = ss.str();
            for (std::sregex_iterator it(txt.begin(), txt.end(), inline_re), end; it != end; ++it) {
                inline_included_stems.insert((*it)[1].str());
            }
        }

        std::vector<CompileUnit> units;
        units.reserve(cpp_files.size() + gen_cpps_with_body.size() + 1u);
        for (const auto& cpp : cpp_files) {
            fs::path rel = fs::relative(cpp, mod_src);
            fs::path obj = obj_dir / (rel.string() + obj_ext);
            fs::path dep = obj_dir / (rel.string() + ".d");
            fs::create_directories(obj.parent_path(), ec);
            units.push_back({cpp, obj, dep, false});
        }
        for (const auto& kv : gen_cpps_with_body) {
            if (inline_included_stems.count(kv.first)) continue;
            fs::path obj = obj_dir / "Gen" / (kv.first + ".gen.cpp" + obj_ext);
            fs::path dep = obj_dir / "Gen" / (kv.first + ".gen.cpp.d");
            fs::create_directories(obj.parent_path(), ec);
            units.push_back({kv.second, obj, dep, true});
        }

        // Embed deterministic engine header-hash ABI signature symbol into every built module
        const std::string abi_sig = ComputeEngineAbiSignature(engine_dir.string());
        fs::path abi_cpp = gen_dir / "_ooo_abi_stamp.cpp";
        {
            std::ofstream af(abi_cpp);
            af << "#ifdef _WIN32\n#define OOO_ABI_EXPORT __declspec(dllexport)\n#else\n#define OOO_ABI_EXPORT __attribute__((visibility(\"default\")))\n#endif\n"
               << "extern \"C\" OOO_ABI_EXPORT const char* ooo_module_abi_signature() { return \"" << abi_sig << "\"; }\n";
        }
        fs::path abi_obj = obj_dir / ("_ooo_abi_stamp.cpp" + obj_ext);
        fs::path abi_dep = obj_dir / "_ooo_abi_stamp.cpp.d";
        units.push_back({abi_cpp, abi_obj, abi_dep, false});

        Telemetry::Get().EmitLog("LogOooBuild", LogSeverity::Display,
            "Module " + mod_name + ": UHT generated " + std::to_string(uht_count) +
            " headers, compiling " + std::to_string(units.size()) + " translation units");

        // 2. Compile each translation unit in parallel with isolated per-TU output capture
        std::string api_macro = UpperStr(mod_name) + "_API=DLLEXPORT";
        std::vector<std::string> dep_pub_dirs =
            ResolveModulePublicDepIncludeDirs(mod_name, proj_dir, target_mod_set, deps_by_mod);
        std::vector<std::string> dep_api_defines =
            ResolveModuleDepApiDefines(mod_name, target_mod_set, deps_by_mod, toolchain);
        std::vector<std::string> dep_link_libs;
        for (const auto& ld : deps_by_mod[mod_name].link_deps) {
            if (target_mod_set.count(ld)) dep_link_libs.push_back(ld);
        }
        std::vector<std::string> include_dirs =
            CollectModuleIncludeDirs(engine_dir, proj_dir, mod_src, gen_dir.string(), dep_pub_dirs);

        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> fail_count{0};
        std::mutex log_mu;
        std::vector<uint8_t> unit_failed(units.size(), 0u);
        std::vector<FBuildUnitFailure> unit_failures(units.size());
        std::vector<std::vector<std::string>> unit_discovered_deps(units.size());

        const bool use_show_includes = (toolchain == EToolchainKind::MsvcWindows || toolchain == EToolchainKind::ClangClWindows);

        const size_t num_threads = std::min<size_t>(
            units.size(),
            std::min<size_t>(32u, std::max<size_t>(1u, std::thread::hardware_concurrency())));

        auto worker = [&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= units.size()) break;
                const auto& u = units[idx];

                FModuleCompileCommandSpec cspec;
                cspec.toolchain = toolchain;
                cspec.compiler_path = cxx;
                cspec.sdk_path = sdk;
                cspec.api_macro = api_macro;
                cspec.extra_defines = dep_api_defines;
                cspec.standalone_gen_cpp = u.standalone_gen_cpp;
                cspec.include_dirs = include_dirs;
                cspec.src_path = u.src.string();
                cspec.obj_path = u.obj.string();
                if (use_show_includes) {
                    cspec.emit_show_includes = true;
                } else {
                    cspec.depfile_path = u.depfile.string();
                }
                std::string cmd_str = FormatModuleCompileCommand(cspec);
#ifdef _WIN32
                if (toolchain == EToolchainKind::MsvcWindows && !vcvars_bat.empty()) {
                    cmd_str = WrapWithVsEnv(cmd_str, vcvars_bat);
                }
#endif

                if (opts.verbose) {
                    std::lock_guard<std::mutex> lk(log_mu);
                    Telemetry::Get().EmitLog("LogOooBuild", LogSeverity::Log, cmd_str);
                }

                FBuildProcessResult pr = RunBuildSubprocess(cmd_str, cxx, 65536u);
                if (!pr.Succeeded()) {
                    fail_count.fetch_add(1);
                    unit_failed[idx] = 1u;
                    FBuildUnitFailure uf;
                    uf.source_path = u.src.string();
                    uf.phase = "compile";
                    uf.status_kind = pr.kind;
                    uf.exit_code = pr.exit_code;
                    uf.signal_number = pr.signal_number;
                    uf.diagnostic = ExtractFirstCompilerDiagnostic(pr.output, 320u);
                    if (uf.diagnostic.empty()) {
                        uf.diagnostic = "Compiler failed without diagnostic output (" + FormatBuildProcessStatus(pr) + ")";
                    }
                    unit_failures[idx] = std::move(uf);
                } else {
                    if (use_show_includes) {
                        unit_discovered_deps[idx] = ParseMsvcShowIncludes(pr.output);
                    } else {
                        unit_discovered_deps[idx] = ParseMakeDepfile(u.depfile);
                    }
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        for (size_t t = 0; t < num_threads; ++t) threads.emplace_back(worker);
        for (auto& th : threads) th.join();

        if (fail_count.load() > 0) {
            for (size_t idx = 0; idx < units.size(); ++idx) {
                if (unit_failed[idx]) {
                    res.failures.push_back(std::move(unit_failures[idx]));
                }
            }
            const size_t total_failed = res.failures.size();
            if (total_failed == 1u) {
                const auto& f = res.failures[0];
                FBuildProcessResult tmp;
                tmp.kind = f.status_kind;
                tmp.exit_code = f.exit_code;
                tmp.signal_number = f.signal_number;
                res.error = "Compilation failed for " + f.source_path + " (" + FormatBuildProcessStatus(tmp) + "): " +
                            f.diagnostic + " [1/" + std::to_string(units.size()) + " translation units failed]";
            } else {
                std::ostringstream es;
                es << "Compilation failed [" << total_failed << "/" << units.size() << " translation units failed]: ";
                const size_t shown = std::min<size_t>(total_failed, 8u);
                for (size_t i = 0; i < shown; ++i) {
                    if (i > 0) es << " | ";
                    const auto& f = res.failures[i];
                    FBuildProcessResult tmp;
                    tmp.kind = f.status_kind;
                    tmp.exit_code = f.exit_code;
                    tmp.signal_number = f.signal_number;
                    es << f.source_path << " (" << FormatBuildProcessStatus(tmp) << "): " << f.diagnostic;
                }
                if (total_failed > shown) {
                    es << " | ... (+" << (total_failed - shown) << " more)";
                }
                res.error = SanitizeDiagnosticText(es.str(), 2048u);
            }
            return res;
        }

        // 3. Link module shared library against libooo / ooo.lib
        fs::path out_lib = bin_dir / (shlib_prefix + mod_name + shlib_ext);
        FModuleLinkCommandSpec lspec;
        lspec.toolchain = toolchain;
        lspec.linker_path = linker;
        lspec.sdk_path = sdk;
        lspec.module_name = mod_name;
        for (const auto& u : units) lspec.obj_paths.push_back(u.obj.string());
        lspec.engine_lib_dir = ResolveEngineLibDir(engine_dir).string();
        lspec.out_lib_path = out_lib.string();
        if (!dep_link_libs.empty()) {
            lspec.extra_lib_dirs = {bin_dir.string()};
            lspec.extra_link_libs = dep_link_libs;
        }
        std::string lcmd_str;
        std::string expected_ld = linker;
        bool need_win_pdb_mirror = false;
        fs::path unique_pdb;
#ifdef _WIN32
        if (toolchain == EToolchainKind::MsvcWindows || toolchain == EToolchainKind::ClangClWindows) {
            const std::string pdb_prefix = mod_name + "_";
            for (const auto& ent : fs::directory_iterator(bin_dir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                const std::string fname = ent.path().filename().string();
                if (fname.rfind(pdb_prefix, 0) == 0 && ent.path().extension() == ".pdb") {
                    std::error_code rm_ec;
                    fs::remove(ent.path(), rm_ec);
                }
            }
            unique_pdb = bin_dir / (mod_name + "_" + Uuid7::New().ToString() + ".pdb");
            fs::path rsp_path = obj_dir / (mod_name + "_link.rsp");
            std::string lib_path = lspec.engine_lib_dir.empty()
                ? "ooo.lib"
                : (fs::path(lspec.engine_lib_dir) / "ooo.lib").string();
            {
                std::ofstream rf(rsp_path, std::ios::binary | std::ios::trunc);
                rf << "/nologo\n/DLL\n/DEBUG\n/PDB:" << WinQuote(unique_pdb.string()) << "\n/OUT:" << WinQuote(lspec.out_lib_path) << "\n";
                for (const auto& obj : lspec.obj_paths) {
                    if (!obj.empty()) rf << WinQuote(obj) << "\n";
                }
                rf << WinQuote(lib_path) << "\n";
                for (const auto& extra_lib : lspec.extra_link_libs) {
                    if (!extra_lib.empty()) {
                        rf << WinQuote((bin_dir / (extra_lib + ".lib")).string()) << "\n";
                    }
                }
            }
            const std::string ld = !lspec.linker_path.empty()
                ? lspec.linker_path
                : (toolchain == EToolchainKind::MsvcWindows ? "link.exe" : "lld-link.exe");
            expected_ld = ld;
            lcmd_str = WinQuote(ld) + " @" + WinQuote(rsp_path.string());
            if (toolchain == EToolchainKind::MsvcWindows && !vcvars_bat.empty()) {
                lcmd_str = WrapWithVsEnv(lcmd_str, vcvars_bat);
            }
            need_win_pdb_mirror = true;
        } else {
            lcmd_str = FormatModuleLinkCommand(lspec);
        }
#else
        lcmd_str = FormatModuleLinkCommand(lspec);
#endif
        FBuildProcessResult lpr = RunBuildSubprocess(lcmd_str, expected_ld, 65536u);
        if (!lpr.Succeeded()) {
            FBuildUnitFailure lf;
            lf.source_path = out_lib.string();
            lf.phase = "link";
            lf.status_kind = lpr.kind;
            lf.exit_code = lpr.exit_code;
            lf.signal_number = lpr.signal_number;
            lf.diagnostic = ExtractFirstCompilerDiagnostic(lpr.output, 320u);
            if (lf.diagnostic.empty()) {
                lf.diagnostic = "Linker failed without diagnostic output (" + FormatBuildProcessStatus(lpr) + ")";
            }
            res.error = "Link failed for " + out_lib.string() + " (" + FormatBuildProcessStatus(lpr) + "): " + lf.diagnostic;
            res.failures.push_back(std::move(lf));
            return res;
        }
        if (need_win_pdb_mirror) {
            std::error_code cp_ec;
            fs::copy_file(unique_pdb, bin_dir / (mod_name + ".pdb"), fs::copy_options::overwrite_existing, cp_ec);
        }

        // Write sidecar .abi signature file for fast pre-dlopen ABI validation
        {
            fs::path abi_sidecar = out_lib;
            abi_sidecar += ".abi";
            std::ofstream sf(abi_sidecar);
            if (sf) sf << abi_sig << "\n";
        }

        // Collect & hash discovered non-system header dependencies + generated reflection files for manifest
        std::unordered_set<std::string> unique_dep_paths;
        for (const auto& dep_list : unit_discovered_deps) {
            for (const auto& dp : dep_list) {
                std::string norm_dep;
                if (IsTrackedExternalDependency(fs::path(dp), engine_dir, gen_dir, sdk, norm_dep)) {
                    unique_dep_paths.insert(std::move(norm_dep));
                }
            }
        }
        std::vector<std::string> sorted_deps(unique_dep_paths.begin(), unique_dep_paths.end());
        std::sort(sorted_deps.begin(), sorted_deps.end());
        std::vector<std::pair<std::string, std::string>> hashed_deps;
        hashed_deps.reserve(sorted_deps.size());
        for (const auto& dp : sorted_deps) {
            std::string h = FileBlake3Hex(fs::path(dp));
            if (!h.empty()) hashed_deps.emplace_back(dp, std::move(h));
        }

        std::vector<fs::path> gen_paths;
        if (fs::is_directory(gen_dir, ec)) {
            for (const auto& ent : fs::recursive_directory_iterator(gen_dir, ec)) {
                if (ent.is_regular_file(ec)) gen_paths.push_back(ent.path());
            }
        }
        std::sort(gen_paths.begin(), gen_paths.end());
        std::vector<std::pair<std::string, std::string>> hashed_gen_files;
        hashed_gen_files.reserve(gen_paths.size());
        for (const auto& gp : gen_paths) {
            std::string h = FileBlake3Hex(gp);
            if (!h.empty()) hashed_gen_files.emplace_back(gp.lexically_normal().generic_string(), std::move(h));
        }

        const std::string flags_blake3 = ComputeToolchainFlagsHash(
            tc, mod_name, engine_dir, proj_dir, mod_src, dep_pub_dirs, dep_link_libs, dep_api_defines);
        const std::string out_lib_blake3 = FileBlake3Hex(out_lib);
        fs::path manifest_sidecar = out_lib;
        manifest_sidecar += ".manifest.json";
        WriteModuleBuildManifest(manifest_sidecar, mod_name, abi_sig, uproj_blake3, runtime_mods,
                                 tc, flags_blake3, src_tree_blake3, hashed_deps, hashed_gen_files, out_lib_blake3);

        res.built_modules.push_back(mod_name);
        res.output_dylib = out_lib.string();
    }

    // Under opts.clean, prune stale module libraries/sidecars from bin_dir when a module was removed from .uproject
    if (opts.clean && !last_bin_dir.empty() && !res.built_modules.empty()) {
        std::unordered_set<std::string> keep_libs;
        for (const auto& m : res.built_modules) {
            keep_libs.insert(shlib_prefix + m + shlib_ext);
        }
        std::error_code ec;
        for (const auto& ent : fs::directory_iterator(last_bin_dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fname = ent.path().filename().string();
            auto endsWith = [](const std::string& s, const std::string& suf) -> bool {
                return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
            };
            std::string base_lib;
            if (endsWith(fname, shlib_ext)) {
                base_lib = fname;
            } else if (endsWith(fname, shlib_ext + ".abi")) {
                base_lib = fname.substr(0, fname.size() - 4u);
            } else if (endsWith(fname, shlib_ext + ".manifest.json")) {
                base_lib = fname.substr(0, fname.size() - 14u);
            }
            if (!base_lib.empty() && !keep_libs.count(base_lib)) {
                std::error_code rm_ec;
                fs::remove(ent.path(), rm_ec);
            }
        }
    }

    res.elapsed_seconds = FPlatformTime::Seconds() - t0;
    res.ok = true;
    Telemetry::Get().EmitLog("LogOooBuild", LogSeverity::Display,
        "Build succeeded in " + std::to_string(res.elapsed_seconds) + "s -> " + res.output_dylib);
    return res;
}

static bool CollectMetalShaderDependencies(const fs::path& entry_metal,
                                           std::vector<fs::path>& out_files,
                                           std::string& out_error) {
    out_files.clear();
    std::error_code ec;
    if (!fs::is_regular_file(entry_metal, ec)) {
        out_error = "Missing Metal shader entry '" + entry_metal.filename().string() + "' at " + entry_metal.string();
        return false;
    }
    std::unordered_set<std::string> visited;
    std::vector<fs::path> stack;
    stack.push_back(entry_metal);
    while (!stack.empty()) {
        fs::path cur = stack.back();
        stack.pop_back();
        std::string canon = fs::weakly_canonical(cur, ec).string();
        std::string key = canon.empty() ? cur.lexically_normal().string() : canon;
        if (!visited.insert(key).second) continue;
        out_files.push_back(cur);

        std::ifstream f(cur);
        if (!f) {
            out_error = "Unable to read Metal shader file '" + cur.filename().string() + "' at " + cur.string();
            return false;
        }
        std::string line;
        while (std::getline(f, line)) {
            size_t first = line.find_first_not_of(" \t");
            if (first == std::string::npos) continue;
            std::string trimmed = line.substr(first);
            if (trimmed.rfind("#include", 0) != 0) continue;
            size_t q1 = trimmed.find('"');
            size_t q2 = (q1 != std::string::npos) ? trimmed.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                const std::string inc_name = trimmed.substr(q1 + 1, q2 - q1 - 1);
                fs::path inc_path = cur.parent_path() / inc_name;
                if (!fs::is_regular_file(inc_path, ec)) {
                    out_error = "Missing Metal shader include dependency '" + inc_name +
                                "' required by " + cur.string() + " (expected at " + inc_path.string() + ")";
                    return false;
                }
                stack.push_back(inc_path);
            }
        }
    }
    std::sort(out_files.begin(), out_files.end(),
              [](const fs::path& a, const fs::path& b) { return a.filename().string() < b.filename().string(); });
    return true;
}

FPackageResult PackageProject(const FPackageOptions& opts) {
    FPackageResult res;
    res.package_id = Uuid7::New();
    const double t0 = FPlatformTime::Seconds();

    std::error_code ec;
    fs::path uproj = opts.uproject_path.empty() ? fs::path() : fs::absolute(opts.uproject_path, ec).lexically_normal();
    if (opts.uproject_path.empty() || !fs::is_regular_file(uproj, ec)) {
        res.error = "Project descriptor not found: " + opts.uproject_path;
        return res;
    }
    if (opts.output_dir.empty()) {
        res.error = "Output directory is empty";
        return res;
    }

    // 0. Parse .uproject and resolve fresh runtime modules BEFORE writing package output
    FString uproj_text;
    if (!FFileHelper::LoadFileToString(uproj_text, uproj.string().c_str())) {
        res.error = "Could not read project descriptor: " + uproj.string();
        return res;
    }
    TSharedPtr<FJsonObject> uproj_root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(uproj_text), uproj_root) || !uproj_root) {
        res.error = "Invalid JSON in project descriptor: " + uproj.string();
        return res;
    }

    std::vector<std::string> runtime_mods;
    const auto& declared_mods = uproj_root->GetArrayField(TEXT("Modules"));
    for (int32 i = 0; i < declared_mods.Num(); ++i) {
        if (!declared_mods[i] || declared_mods[i]->Type != EJson::Object) continue;
        auto mo = declared_mods[i]->AsObject();
        std::string mname = mo->GetStringField(TEXT("Name")).Std();
        std::string mtype = mo->GetStringField(TEXT("Type")).Std();
        if (!mname.empty() && IsRuntimeModuleType(mtype)) {
            runtime_mods.push_back(std::move(mname));
        }
    }

#if defined(__APPLE__)
    const std::string host_cli_name = "ooo";
    const std::string host_lib_name = "libooo.dylib";
    const std::string mod_prefix = "lib";
    const std::string mod_ext = ".dylib";
#elif defined(_WIN32)
    const std::string host_cli_name = "ooo.exe";
    const std::string host_lib_name = "ooo.dll";
    const std::string mod_prefix = "";
    const std::string mod_ext = ".dll";
#else
    const std::string host_cli_name = "ooo";
    const std::string host_lib_name = "libooo.so";
    const std::string mod_prefix = "lib";
    const std::string mod_ext = ".so";
#endif

    fs::path proj_dir = uproj.parent_path();
    fs::path engine_dir = opts.engine_root.empty()
        ? ResolveEngineRootPath()
        : fs::absolute(fs::path(opts.engine_root), ec).lexically_normal();

    fs::path resolved_mod_dir;
    if (!runtime_mods.empty()) {
        std::string mod_err;
        bool rebuilt = false;
        std::vector<FBuildUnitFailure> build_failures;
        std::string resolved_str = ResolveOrBuildProjectModules(
            uproj.string(), opts.module_dir_override, &mod_err, &rebuilt, &build_failures);
        if (resolved_str.empty() || !mod_err.empty()) {
            res.error = "Failed to resolve/build runtime module(s) for packaging: " +
                        (mod_err.empty() ? std::string("unknown module resolution error") : mod_err);
            return res;
        }
        resolved_mod_dir = fs::path(resolved_str);
        const std::string expected_abi = ComputeEngineAbiSignature();
        for (const auto& m : runtime_mods) {
            const fs::path lp = resolved_mod_dir / (mod_prefix + m + mod_ext);
            const fs::path abi_p = fs::path(lp.string() + ".abi");
            if (!fs::is_regular_file(lp, ec)) {
                res.error = "Missing compiled runtime module '" + m + "' at " + lp.string();
                return res;
            }
            if (!fs::is_regular_file(abi_p, ec)) {
                res.error = "Missing ABI sidecar for runtime module '" + m + "' at " + abi_p.string();
                return res;
            }
            std::ifstream af(abi_p);
            std::string got_abi;
            std::getline(af, got_abi);
            while (!got_abi.empty() && (got_abi.back() == '\r' || got_abi.back() == '\n' || got_abi.back() == ' ')) {
                got_abi.pop_back();
            }
            if (got_abi != expected_abi) {
                res.error = "Stale ABI sidecar for runtime module '" + m + "' at " + abi_p.string() +
                            " (expected " + expected_abi + ", found " + got_abi + ")";
                return res;
            }
        }
    }

    // Pre-validate Metal shader dependency set before writing output
    fs::path metal_entry = engine_dir / "src/rhi/metal/shaders/ooo_metal.metal";
    if (!fs::is_regular_file(metal_entry, ec)) {
        fs::path dist_metal = engine_dir / "Shaders/ooo_metal.metal";
        if (fs::is_regular_file(dist_metal, ec)) metal_entry = dist_metal;
    }
    std::vector<fs::path> metal_shader_files;
    if (fs::is_regular_file(metal_entry, ec)) {
        std::string shader_dep_err;
        if (!CollectMetalShaderDependencies(metal_entry, metal_shader_files, shader_dep_err)) {
            res.error = "Failed to collect Metal shader dependencies for packaging: " + shader_dep_err;
            return res;
        }
    }
#if defined(__APPLE__)
    else {
        res.error = "Missing required Metal shader entry 'ooo_metal.metal' under " + engine_dir.string();
        return res;
    }
#endif

    fs::path out_root = fs::absolute(fs::path(opts.output_dir), ec).lexically_normal();
    fs::path bin_out = out_root / "Binaries";
    fs::path shader_out = out_root / "Shaders";
    fs::path content_out = out_root / "Content";
    fs::create_directories(bin_out, ec);
    fs::create_directories(shader_out, ec);
    fs::create_directories(content_out, ec);
    if (ec) {
        res.error = "Failed to create output directories: " + ec.message();
        return res;
    }

    struct ManifestEntry {
        std::string rel_path;
        uint64_t bytes = 0;
        std::string blake3;
    };
    std::vector<ManifestEntry> manifest_entries;
    std::unordered_set<std::string> recorded_paths;
    std::vector<std::string> required_manifest_paths;

    auto recordFile = [&](const fs::path& dst, const std::string& precomputed_blake3 = "") -> bool {
        std::error_code e2;
        if (!fs::is_regular_file(dst, e2)) return false;
        const std::string rel = fs::relative(dst, out_root, e2).generic_string();
        if (e2 || rel.empty()) return false;
        if (!recorded_paths.insert(rel).second) return true;
        const uint64_t sz = fs::file_size(dst, e2);
        const std::string hash = precomputed_blake3.empty() ? FileBlake3Hex(dst) : precomputed_blake3;
        if (hash.empty()) return false;
        manifest_entries.push_back({rel, sz, hash});
        res.total_output_bytes += sz;
        res.packaged_files++;
        return true;
    };

    auto copyOptional = [&](const fs::path& src, const fs::path& dst) {
        std::error_code e2;
        if (!fs::is_regular_file(src, e2)) return;
        fs::create_directories(dst.parent_path(), e2);
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, e2);
        if (e2) return;
        recordFile(dst);
    };

    auto copyRequired = [&](const fs::path& src, const fs::path& dst, const std::string& label) -> bool {
        std::error_code e2;
        if (!fs::is_regular_file(src, e2)) {
            res.error = "Failed to copy required " + label + ": source file missing at " + src.string();
            return false;
        }
        fs::create_directories(dst.parent_path(), e2);
        if (e2) {
            res.error = "Failed to create directory for required " + label + " (" + dst.string() + "): " + e2.message();
            return false;
        }
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, e2);
        if (e2) {
            res.error = "Failed to copy required " + label + " (" + src.string() + " -> " + dst.string() + "): " + e2.message();
            return false;
        }
        if (!recordFile(dst)) {
            res.error = "Failed to hash/record required " + label + " at " + dst.string();
            return false;
        }
        required_manifest_paths.push_back(fs::relative(dst, out_root, e2).generic_string());
        return true;
    };

    // 1. Bundle project descriptor, Config/*.ini & host engine runtime binaries
    if (!copyRequired(uproj, out_root / uproj.filename(), "project descriptor")) return res;
    fs::path cfg_src = proj_dir / "Config";
    if (fs::is_directory(cfg_src, ec)) {
        for (const auto& ent : fs::recursive_directory_iterator(cfg_src, fs::directory_options::skip_permission_denied, ec)) {
            if (ent.is_regular_file(ec)) {
                fs::path rel_cfg = fs::relative(ent.path(), cfg_src, ec);
                copyOptional(ent.path(), out_root / "Config" / rel_cfg);
            }
        }
    }
    const fs::path eng_lib_dir = ResolveEngineLibDir(engine_dir);
    fs::path host_cli_src = eng_lib_dir / host_cli_name;
    if (!fs::is_regular_file(host_cli_src, ec)) {
        fs::path resolved_cli = fs::path(ResolveEngineCliBinaryPath());
        if (fs::is_regular_file(resolved_cli, ec)) host_cli_src = resolved_cli;
    }
    if (!copyRequired(host_cli_src, bin_out / host_cli_name, "engine executable (" + host_cli_name + ")")) return res;
    if (!copyRequired(eng_lib_dir / host_lib_name, bin_out / host_lib_name, "engine runtime library (" + host_lib_name + ")")) return res;

#ifdef _WIN32
    copyOptional(eng_lib_dir / "ooo.lib", bin_out / "ooo.lib");
    if (fs::is_directory(eng_lib_dir, ec)) {
        for (const auto& ent : fs::directory_iterator(eng_lib_dir, ec)) {
            if (ent.is_regular_file(ec) && ent.path().extension() == ".dll") {
                copyOptional(ent.path(), bin_out / ent.path().filename());
            }
        }
    }
#endif

    // 2. Bundle complete Metal shader dependency set + DX12 / Vulkan / CUDA shaders
    for (const auto& msf : metal_shader_files) {
        if (!copyRequired(msf, shader_out / msf.filename(), "Metal shader '" + msf.filename().string() + "'")) {
            return res;
        }
    }
    fs::path dx12_src = engine_dir / "src/rhi/dx12/shaders/ooo_dx12.hlsl";
    if (!fs::is_regular_file(dx12_src, ec)) dx12_src = engine_dir / "Shaders/ooo_dx12.hlsl";
    fs::path vk_src = engine_dir / "src/rhi/vulkan/shaders/ooo_vulkan.glsl";
    if (!fs::is_regular_file(vk_src, ec)) vk_src = engine_dir / "Shaders/ooo_vulkan.glsl";
    fs::path cu_src = engine_dir / "src/rhi/cuda/kernels/meshlet_cull.cu";
    if (!fs::is_regular_file(cu_src, ec)) cu_src = engine_dir / "Shaders/meshlet_cull.cu";
#if defined(_WIN32)
    if (!copyRequired(dx12_src, shader_out / "ooo_dx12.hlsl", "DX12 shader 'ooo_dx12.hlsl'")) return res;
    copyOptional(vk_src, shader_out / "ooo_vulkan.glsl");
#elif !defined(__APPLE__)
    copyOptional(dx12_src, shader_out / "ooo_dx12.hlsl");
    if (!copyRequired(vk_src, shader_out / "ooo_vulkan.glsl", "Vulkan shader 'ooo_vulkan.glsl'")) return res;
#else
    copyOptional(dx12_src, shader_out / "ooo_dx12.hlsl");
    copyOptional(vk_src, shader_out / "ooo_vulkan.glsl");
#endif
    copyOptional(cu_src, shader_out / "meshlet_cull.cu");

    // 3. Bundle all declared runtime module binaries + .abi sidecars (never copying host-path .manifest.json)
    for (const auto& m : runtime_mods) {
        const std::string lib_fname = mod_prefix + m + mod_ext;
        const std::string abi_fname = lib_fname + ".abi";
        if (!copyRequired(resolved_mod_dir / lib_fname, bin_out / lib_fname, "runtime module '" + m + "' library")) {
            return res;
        }
        if (!copyRequired(resolved_mod_dir / abi_fname, bin_out / abi_fname, "runtime module '" + m + "' ABI sidecar")) {
            return res;
        }
#ifdef _WIN32
        copyOptional(resolved_mod_dir / (m + ".pdb"), bin_out / (m + ".pdb"));
#endif
    }

    // 4. Stream ALL project Content/ regular files into a standalone IoStore (.utoc + .ucas) archive
    //    (0-byte regular files are preserved as valid 0-length entries; user-specified caps fail loudly)
    fs::path content_src = proj_dir / "Content";
    if (opts.build_iostore && fs::is_directory(content_src, ec)) {
        struct PendingContentFile {
            std::string virtual_path;
            fs::path disk_path;
            uint64_t bytes = 0;
        };
        std::vector<PendingContentFile> pending_files;
        std::error_code walk_ec;
        fs::recursive_directory_iterator it(content_src, walk_ec);
        fs::recursive_directory_iterator end;
        if (walk_ec) {
            res.error = "Failed to enumerate Content directory '" + content_src.string() + "': " + walk_ec.message();
            return res;
        }
        for (; it != end; it.increment(walk_ec)) {
            if (walk_ec) {
                res.error = "Content directory traversal failed under '" + content_src.string() + "': " + walk_ec.message();
                return res;
            }
            std::error_code stat_ec;
            const bool is_reg = it->is_regular_file(stat_ec);
            if (stat_ec) {
                res.error = "Failed to inspect content entry '" + it->path().string() + "': " + stat_ec.message();
                return res;
            }
            if (!is_reg) continue;

            const fs::path rel = fs::relative(it->path(), content_src, stat_ec);
            if (stat_ec) {
                res.error = "Failed to resolve relative content path '" + it->path().string() + "': " + stat_ec.message();
                return res;
            }
            const uint64_t sz = fs::file_size(it->path(), stat_ec);
            if (stat_ec) {
                res.error = "Failed to read content file size '" + it->path().string() + "': " + stat_ec.message();
                return res;
            }
            pending_files.push_back({"/Game/" + rel.generic_string(), it->path(), sz});
        }

        std::sort(pending_files.begin(), pending_files.end(),
                  [](const PendingContentFile& a, const PendingContentFile& b) {
                      return a.virtual_path < b.virtual_path;
                  });

        if (opts.max_content_files > 0u && pending_files.size() > opts.max_content_files) {
            const std::string& offending = pending_files[opts.max_content_files].virtual_path;
            res.error = "Content directory exceeds max_content_files limit (" +
                        std::to_string(pending_files.size()) + " files > limit " +
                        std::to_string(opts.max_content_files) + "; offending path '" + offending + "')";
            return res;
        }
        if (opts.max_content_file_bytes > 0u) {
            for (const auto& pf : pending_files) {
                if (pf.bytes > opts.max_content_file_bytes) {
                    res.error = "Content file '" + pf.virtual_path + "' (" +
                                std::to_string(pf.bytes) + " bytes) exceeds max_content_file_bytes limit (" +
                                std::to_string(opts.max_content_file_bytes) + " bytes)";
                    return res;
                }
            }
        }

        if (!pending_files.empty()) {
            std::vector<IoStoreFileInput> io_inputs;
            io_inputs.reserve(pending_files.size());
            std::vector<std::pair<std::string, std::string>> cook_inputs;
            cook_inputs.reserve(pending_files.size());
            for (const auto& pf : pending_files) {
                io_inputs.push_back({pf.virtual_path, pf.disk_path.string(), {}});
                cook_inputs.emplace_back(pf.virtual_path, pf.disk_path.string());
            }

            // Issue #103 / #146: Prebuild MLT4 meshlet hierarchies in memory (zero temp-file write/read churn)
            {
                uint32_t min_tris = 4096u;
                if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.AutoThresholdTris"))) {
                    min_tris = static_cast<uint32_t>(std::max(1024, cv->GetInt()));
                }
                std::vector<FCookedMeshletSidecar> sidecars;
                CookDerivedMeshletsForContentFiles(cook_inputs, "", sidecars, min_tris);
                res.cooked_meshlets = sidecars.size();
                for (auto& sc : sidecars) {
                    io_inputs.push_back(IoStoreFileInput{std::move(sc.virtual_path), "", std::move(sc.blob)});
                }
                if (!sidecars.empty()) {
                    std::sort(io_inputs.begin(), io_inputs.end(),
                              [](const IoStoreFileInput& a, const IoStoreFileInput& b) {
                                  return a.virtual_path < b.virtual_path;
                              });
                }
            }

            fs::path utoc_p = content_out / "Content.utoc";
            fs::path ucas_p = content_out / "Content.ucas";
            std::string io_err;
            std::string utoc_blake3, ucas_blake3;
            if (!PakVFS::WriteIoStoreArchiveFromFiles(
                    utoc_p.string(), io_inputs, opts.compress_iostore ? 1u : 0u, 65536u, nullptr, &io_err,
                    &utoc_blake3, &ucas_blake3)) {
                res.error = "Failed to write IoStore content archive: " +
                            (io_err.empty() ? std::string("unknown archive error") : io_err);
                return res;
            }
            res.iostore_utoc_path = utoc_p.string();
            res.iostore_ucas_path = ucas_p.string();
            res.iostore_entries = io_inputs.size();
            if (!recordFile(utoc_p, utoc_blake3) || !recordFile(ucas_p, ucas_blake3)) {
                res.error = "Failed to record packaged IoStore archive (.utoc/.ucas) in manifest";
                return res;
            }
            required_manifest_paths.push_back("Content/Content.utoc");
            required_manifest_paths.push_back("Content/Content.ucas");
        }
    }

    // 4b. Emit ready-to-run standalone launcher script & optional macOS .app bundle
    {
        fs::path run_sh = out_root / "run.sh";
        {
            std::ofstream rf(run_sh);
            rf << "#!/usr/bin/env bash\n"
               << "set -euo pipefail\n"
               << "DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
               << "export DYLD_LIBRARY_PATH=\"$DIR/Binaries:${DYLD_LIBRARY_PATH:-}\"\n"
               << "export LD_LIBRARY_PATH=\"$DIR/Binaries:${LD_LIBRARY_PATH:-}\"\n"
               << "export OOO_ENGINE_ROOT=\"$DIR\"\n"
               << "export OOO_SHADER_DIR=\"$DIR/Shaders\"\n"
               << "exec \"$DIR/Binaries/ooo\" run \"$DIR/" << uproj.filename().string()
               << "\" --module-dir \"$DIR/Binaries\" \"$@\"\n";
        }
        fs::permissions(run_sh, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                                fs::perms::others_read | fs::perms::others_exec, ec);
        if (!recordFile(run_sh)) {
            res.error = "Failed to write standalone launcher script: " + run_sh.string();
            return res;
        }
#ifndef _WIN32
        required_manifest_paths.push_back("run.sh");
#endif
        res.launcher_path = run_sh.string();
#ifdef _WIN32
        fs::path run_bat = out_root / "run.bat";
        {
            std::ofstream bf(run_bat);
            bf << "@echo off\r\n"
               << "setlocal\r\n"
               << "set \"DIR=%~dp0\"\r\n"
               << "set \"PATH=%DIR%Binaries;%PATH%\"\r\n"
               << "set \"OOO_ENGINE_ROOT=%DIR%\"\r\n"
               << "set \"OOO_SHADER_DIR=%DIR%Shaders\"\r\n"
               << "\"%DIR%Binaries\\ooo.exe\" run \"%DIR%" << uproj.filename().string()
               << "\" --module-dir \"%DIR%Binaries\" %*\r\n";
        }
        if (!recordFile(run_bat)) {
            res.error = "Failed to write standalone Windows launcher script: " + run_bat.string();
            return res;
        }
        required_manifest_paths.push_back("run.bat");
        res.launcher_path = run_bat.string();
#endif
    }

    if (opts.create_app_bundle) {
        std::string app_name = uproj.stem().string();
        fs::path app_dir = out_root / (app_name + ".app");
        fs::path contents_dir = app_dir / "Contents";
        fs::path macos_dir = contents_dir / "MacOS";
        fs::create_directories(macos_dir, ec);
        fs::path plist_p = contents_dir / "Info.plist";
        {
            std::ofstream pf(plist_p);
            pf << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
               << "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
               << "<plist version=\"1.0\"><dict>\n"
               << "  <key>CFBundleExecutable</key><string>" << app_name << "</string>\n"
               << "  <key>CFBundleIdentifier</key><string>com.ooo." << app_name << "</string>\n"
               << "  <key>CFBundleName</key><string>" << app_name << "</string>\n"
               << "  <key>CFBundlePackageType</key><string>APPL</string>\n"
               << "  <key>CFBundleVersion</key><string>1.0</string>\n"
               << "</dict></plist>\n";
        }
        fs::path exec_p = macos_dir / app_name;
        {
            std::ofstream ef(exec_p);
            ef << "#!/usr/bin/env bash\n"
               << "ROOT=\"$(cd \"$(dirname \"$0\")/../../..\" && pwd)\"\n"
               << "exec \"$ROOT/run.sh\" \"$@\"\n";
        }
        fs::permissions(exec_p, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                                fs::perms::others_read | fs::perms::others_exec, ec);
        for (const auto& ap : {plist_p, exec_p}) {
            recordFile(ap);
        }
        res.app_bundle_path = app_dir.string();
    }

    // 5. Final manifest completeness verification against all required artifacts
    std::unordered_map<std::string, std::string> manifest_hash_by_path;
    for (const auto& e : manifest_entries) {
        manifest_hash_by_path.emplace(e.rel_path, e.blake3);
    }
    for (const auto& req_rel : required_manifest_paths) {
        auto it = manifest_hash_by_path.find(req_rel);
        if (it == manifest_hash_by_path.end() || it->second.size() != 64u ||
            !fs::is_regular_file(out_root / req_rel, ec)) {
            res.error = "Package manifest verification failed: missing or invalid required entry '" + req_rel + "'";
            return res;
        }
    }

    // 6. Write deterministic JSON package manifest with BLAKE3 checksums
    fs::path manifest_p = out_root / "package_manifest.json";
    {
        std::ofstream mf(manifest_p);
        if (!mf) {
            res.error = "Failed to write package_manifest.json";
            return res;
        }
        mf << "{\n";
        mf << "  \"package_id\": \"" << res.package_id.ToString() << "\",\n";
        mf << "  \"project\": \"" << Telemetry::EscapeJson(uproj.filename().string()) << "\",\n";
        mf << "  \"iostore_entries\": " << res.iostore_entries << ",\n";
        mf << "  \"files\": [\n";
        for (size_t i = 0; i < manifest_entries.size(); ++i) {
            const auto& e = manifest_entries[i];
            mf << "    {\"path\":\"" << Telemetry::EscapeJson(e.rel_path)
               << "\",\"bytes\":" << e.bytes
               << ",\"blake3\":\"" << e.blake3 << "\"}"
               << (i + 1 < manifest_entries.size() ? "," : "") << "\n";
        }
        mf << "  ]\n";
        mf << "}\n";
    }

    res.output_dir = out_root.string();
    res.manifest_path = manifest_p.string();
    res.elapsed_seconds = FPlatformTime::Seconds() - t0;
    res.ok = true;
    return res;
}

} // namespace ooo
