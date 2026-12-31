#include "test_platform_helpers.h"
#include "ooovio/engine_paths.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"

#include <cstdlib>
#include <filesystem>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace ooovio_test {

std::unique_ptr<ooovio::IRHIDevice> CreatePlatformTestRHIDevice() {
#if defined(__APPLE__)
    return ooovio::CreateMetalRHIDevice();
#elif defined(_WIN32)
    return ooovio::CreateDX12RHIDevice();
#else
    return nullptr;
#endif
}

ooovio::RHIBackendPreference PlatformTestBackendPref() {
#if defined(__APPLE__)
    return ooovio::RHIBackendPreference::Metal3;
#else
    return ooovio::RHIBackendPreference::Auto;
#endif
}

bool RequireLiveGpu() {
    const char* v = std::getenv("OOOVIO_REQUIRE_GPU");
    return v && v[0] == '1';
}

bool HasLivePlatformGpu() {
    static int s_cached = -1;
    if (s_cached >= 0) return s_cached != 0;
    auto dev = CreatePlatformTestRHIDevice();
    if (!dev || !dev->Initialize(64, 64, true, nullptr)) {
        s_cached = 0;
        return false;
    }
    dev->Shutdown();
    s_cached = 1;
    return true;
}

bool HasLiveHardwareGpu() {
    if (!HasLivePlatformGpu()) return false;
#if defined(_WIN32)
    return ooovio::QueryDX12DeviceInfo().available;
#else
    return true;
#endif
}

bool HasLiveVulkanHardware() {
    static int s_cached = -1;
    if (s_cached >= 0) return s_cached != 0;
    const bool ok = ooovio::QueryVulkanDeviceInfo().available;
    s_cached = ok ? 1 : 0;
    return ok;
}

std::string CurrentTestBinaryPath() {
#ifdef _WIN32
    char exe_buf[MAX_PATH] = {};
    DWORD exe_len = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
    if (exe_len > 0 && exe_len < MAX_PATH) {
        return std::string(exe_buf, exe_len);
    }
    return {};
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::error_code ec;
            fs::path can = fs::canonical(fs::path(buf.c_str()), ec);
            return ec ? std::string(buf.c_str()) : can.string();
        }
    }
    return {};
#else
    char buf[4096]{};
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return std::string(buf);
    }
    return {};
#endif
}

std::string EngineCliBinaryPath() {
    std::string cli;
    auto tryPath = [&](const fs::path& p) {
        std::error_code ec;
        if (cli.empty() && !p.empty() && fs::is_regular_file(p, ec)) cli = p.string();
    };
#ifdef _WIN32
    char exe_buf[MAX_PATH] = {};
    DWORD exe_len = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
    if (exe_len > 0 && exe_len < MAX_PATH) {
        tryPath(fs::path(std::string(exe_buf, exe_len)).parent_path() / "ooo.exe");
    }
    tryPath("./build_cmake/Release/ooo.exe");
    tryPath("./build_dx12/Release/ooo.exe");
    tryPath("./build_dx12_cuda/Release/ooo.exe");
    {
        const fs::path engine_root = ooovio::ResolveEngineRootPath();
        tryPath(engine_root / "build_cmake" / "Release" / "ooo.exe");
        tryPath(engine_root / "build_dx12" / "Release" / "ooo.exe");
        tryPath(engine_root / "build_dx12_cuda" / "Release" / "ooo.exe");
    }
#elif defined(__APPLE__)
    {
        uint32_t sz = 0;
        _NSGetExecutablePath(nullptr, &sz);
        if (sz > 0) {
            std::string buf(sz, '\0');
            if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
                std::error_code ec;
                tryPath(fs::canonical(fs::path(buf.c_str()), ec).parent_path() / "ooo");
            }
        }
    }
    tryPath("./build_cmake/ooo");
    tryPath("./build/ooo");
    {
        const fs::path engine_root = ooovio::ResolveEngineRootPath();
        tryPath(engine_root / "build_cmake" / "ooo");
        tryPath(engine_root / "build" / "ooo");
    }
#else
    {
        char buf[4096]{};
        ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (len > 0) {
            buf[len] = '\0';
            tryPath(fs::path(buf).parent_path() / "ooo");
        }
    }
    tryPath("./build_cmake/ooo");
    tryPath("./build/ooo");
    {
        const fs::path engine_root = ooovio::ResolveEngineRootPath();
        tryPath(engine_root / "build_cmake" / "ooo");
        tryPath(engine_root / "build" / "ooo");
    }
#endif
    return cli;
}

bool RunMcpSubprocess(const std::vector<std::string>& requests,
                      std::vector<std::string>& out_lines,
                      int width,
                      int height) {
    out_lines.clear();
#ifdef _WIN32
    const std::string cli_str = EngineCliBinaryPath();
    if (cli_str.empty()) return false;
    const fs::path cli_path(cli_str);

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE in_read = nullptr, in_write = nullptr;
    HANDLE out_read = nullptr, out_write = nullptr;
    HANDLE nul_err = INVALID_HANDLE_VALUE;
    if (!CreatePipe(&in_read, &in_write, &sa, 0) ||
        !CreatePipe(&out_read, &out_write, &sa, 0)) {
        if (in_read) CloseHandle(in_read);
        if (in_write) CloseHandle(in_write);
        if (out_read) CloseHandle(out_read);
        if (out_write) CloseHandle(out_write);
        return false;
    }
    SetHandleInformation(in_write, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);

    nul_err = CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_read;
    si.hStdOutput = out_write;
    si.hStdError = (nul_err != INVALID_HANDLE_VALUE) ? nul_err : out_write;

    std::string cmd = "\"" + cli_path.string() + "\" mcp --headless --width " +
                      std::to_string(width) + " --height " + std::to_string(height);
    std::vector<char> cmd_mut(cmd.begin(), cmd.end());
    cmd_mut.push_back('\0');

    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessA(nullptr, cmd_mut.data(), nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(in_read);
    CloseHandle(out_write);
    if (nul_err != INVALID_HANDLE_VALUE) CloseHandle(nul_err);

    if (!ok) {
        CloseHandle(in_write);
        CloseHandle(out_read);
        return false;
    }

    for (const auto& req : requests) {
        std::string line = req + "\n";
        DWORD offset = 0;
        while (offset < static_cast<DWORD>(line.size())) {
            DWORD written = 0;
            if (!WriteFile(in_write, line.data() + offset,
                           static_cast<DWORD>(line.size()) - offset, &written, nullptr) || written == 0) {
                break;
            }
            offset += written;
        }
    }
    CloseHandle(in_write);

    std::string raw;
    char buf[4096];
    DWORD nread = 0;
    while (ReadFile(out_read, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
        raw.append(buf, static_cast<size_t>(nread));
    }
    CloseHandle(out_read);

    WaitForSingleObject(pi.hProcess, 60000);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    std::istringstream iss(raw);
    std::string ln;
    while (std::getline(iss, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (!ln.empty() && ln.front() == '{') out_lines.push_back(ln);
    }
    return exit_code == 0 && !out_lines.empty();
#else
    std::string cli;
    auto tryPath = [&](const fs::path& p) {
        std::error_code ec;
        if (cli.empty() && !p.empty() && fs::is_regular_file(p, ec)) cli = p.string();
    };
#ifdef __APPLE__
    {
        uint32_t sz = 0;
        _NSGetExecutablePath(nullptr, &sz);
        if (sz > 0) {
            std::string buf(sz, '\0');
            if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
                std::error_code ec;
                tryPath(fs::canonical(fs::path(buf.c_str()), ec).parent_path() / "ooo");
            }
        }
    }
#else
    {
        char buf[4096]{};
        ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (len > 0) {
            buf[len] = '\0';
            tryPath(fs::path(buf).parent_path() / "ooo");
        }
    }
#endif
    tryPath("./build_cmake/ooo");
    tryPath("./build/ooo");
    {
        const fs::path engine_root = ooovio::ResolveEngineRootPath();
        tryPath(engine_root / "build_cmake" / "ooo");
        tryPath(engine_root / "build" / "ooo");
    }
    if (cli.empty()) return false;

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

} // namespace ooovio_test
