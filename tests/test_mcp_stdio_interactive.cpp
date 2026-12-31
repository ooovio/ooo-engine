#include "test_framework.h"

#include "ooovio/engine_paths.h"
#include "ooovio/mcp_server.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace {

std::string MakeContentLengthFrame(const std::string& json_body) {
    return "Content-Length: " + std::to_string(json_body.size()) + "\r\n\r\n" + json_body;
}

#ifndef _WIN32
std::string ResolveCliBinaryPathForInteractiveTest() {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> candidates;

#if defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            fs::path exe_dir = fs::path(buf.c_str()).parent_path();
            candidates.push_back(exe_dir / "ooo");
        }
    }
#else
    char buf[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        fs::path exe_dir = fs::path(buf).parent_path();
        candidates.push_back(exe_dir / "ooo");
    }
#endif
    candidates.push_back(fs::current_path(ec) / "build" / "ooo");
    candidates.push_back(fs::current_path(ec) / "build_cmake" / "ooo");
    {
        const fs::path root = ooovio::ResolveEngineRootPath();
        candidates.push_back(root / "build" / "ooo");
        candidates.push_back(root / "build_cmake" / "ooo");
    }

    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec)) {
            return c.string();
        }
    }
    return {};
}

bool WriteAllFd(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::write(fd, data.data() + sent, data.size() - sent);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool ReadOneFramedReplyWithTimeout(int fd, std::string& buffer, std::string& out_body, int timeout_ms) {
    auto tryExtract = [&]() -> bool {
        const size_t sep = buffer.find("\r\n\r\n");
        if (sep == std::string::npos) return false;
        const std::string hdr = buffer.substr(0, sep);
        const size_t cl_pos = hdr.find("Content-Length:");
        if (cl_pos == std::string::npos) return false;
        const size_t len = static_cast<size_t>(std::strtoull(hdr.c_str() + cl_pos + 15, nullptr, 10));
        const size_t total = sep + 4u + len;
        if (buffer.size() < total) return false;
        out_body = buffer.substr(sep + 4u, len);
        buffer.erase(0, total);
        return true;
    };

    if (tryExtract()) return true;

    int remaining_ms = timeout_ms;
    while (remaining_ms > 0) {
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, remaining_ms);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            return false;
        }
        char tmp[4096];
        const ssize_t r = ::read(fd, tmp, sizeof(tmp));
        if (r > 0) {
            buffer.append(tmp, static_cast<size_t>(r));
            if (tryExtract()) return true;
        } else if (r == 0) {
            return tryExtract();
        } else if (errno != EINTR) {
            return false;
        }
        remaining_ms -= 50;
    }
    return false;
}
#endif

} // namespace

// ============================================================================
// Issue #36: Interactive MCP stdio loop must respond immediately without EOF
// ============================================================================

OOOVIO_TEST(McpStdio_InteractivePipeRespondsWithoutEof) {
#ifdef _WIN32
    ooovio::McpServerConfig cfg{};
    cfg.headless = true;
    ooovio::McpServer srv;
    CHECK(srv.Initialize(cfg));
    std::istringstream in(
        MakeContentLengthFrame("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}") +
        MakeContentLengthFrame("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}"));
    std::ostringstream out;
    CHECK_EQ(srv.RunStdioLoop(in, out), 0);
    const std::string res = out.str();
    CHECK(res.find("\"protocolVersion\"") != std::string::npos);
    CHECK(res.find("\"tools\"") != std::string::npos);
#else
    const std::string cli_path = ResolveCliBinaryPathForInteractiveTest();
    if (cli_path.empty()) {
        OOOVIO_SKIP_TEST("ooovio CLI binary not found next to test runner");
    }

    int to_child[2]{-1, -1};
    int from_child[2]{-1, -1};
    CHECK_EQ(::pipe(to_child), 0);
    CHECK_EQ(::pipe(from_child), 0);

    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        ::dup2(to_child[0], STDIN_FILENO);
        ::dup2(from_child[1], STDOUT_FILENO);
        ::close(to_child[0]);
        ::close(to_child[1]);
        ::close(from_child[0]);
        ::close(from_child[1]);
        char* const argv[] = {
            const_cast<char*>(cli_path.c_str()),
            const_cast<char*>("mcp"),
            const_cast<char*>("--headless"),
            nullptr
        };
        ::execv(cli_path.c_str(), argv);
        ::_exit(127);
    }

    ::close(to_child[0]);
    ::close(from_child[1]);

    std::string rx_buf;
    std::string reply1;
    std::string reply2;

    // 1. Send single <120-byte initialize request WITHOUT closing stdin.
    // Previously deadlocked forever inside in.read(chunk, 4096)!
    const std::string init_req =
        MakeContentLengthFrame("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    CHECK(WriteAllFd(to_child[1], init_req));
    const bool got_init = ReadOneFramedReplyWithTimeout(from_child[0], rx_buf, reply1, 5000);
    CHECK(got_init);
    CHECK(reply1.find("\"id\":1") != std::string::npos);
    CHECK(reply1.find("\"protocolVersion\"") != std::string::npos);

    // 2. Over the SAME still-open pipe, send tools/list and verify immediate response.
    const std::string list_req =
        MakeContentLengthFrame("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}");
    CHECK(WriteAllFd(to_child[1], list_req));
    const bool got_list = ReadOneFramedReplyWithTimeout(from_child[0], rx_buf, reply2, 5000);
    CHECK(got_list);
    CHECK(reply2.find("\"id\":2") != std::string::npos);
    CHECK(reply2.find("\"tools\"") != std::string::npos);

    // 3. Close stdin so the child exits cleanly with code 0.
    ::close(to_child[1]);
    ::close(from_child[0]);

    int status = 0;
    const pid_t waited = ::waitpid(pid, &status, 0);
    if (waited != pid) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
    }
    CHECK_EQ(waited, pid);
    CHECK(WIFEXITED(status));
    CHECK_EQ(WEXITSTATUS(status), 0);
#endif
}

OOOVIO_TEST(McpStdio_InMemoryStreamPreservesBatchReads) {
    ooovio::McpServerConfig cfg{};
    cfg.headless = true;
    ooovio::McpServer srv;
    CHECK(srv.Initialize(cfg));
    std::istringstream in(
        MakeContentLengthFrame("{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"initialize\",\"params\":{}}") +
        MakeContentLengthFrame("{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/list\",\"params\":{}}"));
    std::ostringstream out;
    CHECK_EQ(srv.RunStdioLoop(in, out), 0);
    const std::string res = out.str();
    CHECK(res.find("\"id\":10") != std::string::npos);
    CHECK(res.find("\"id\":11") != std::string::npos);
    CHECK(res.find("\"tools\"") != std::string::npos);
}
