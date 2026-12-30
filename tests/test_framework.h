#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace ooovio_test {

inline std::string NormalizeSlashes(std::string s) {
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    return s;
}

inline std::string HomeDir() {
    if (const char* h = std::getenv("HOME"); h && h[0] != '\0') return NormalizeSlashes(h);
#ifdef _WIN32
    if (const char* p = std::getenv("USERPROFILE"); p && p[0] != '\0') return NormalizeSlashes(p);
#endif
    return std::string();
}

inline std::string ArtifactDir() {
    std::error_code ec;
    std::filesystem::path dir;
    if (const char* env = std::getenv("OOOVIO_TEST_ARTIFACT_DIR"); env && env[0] != '\0') {
        dir = env;
    } else {
        dir = std::filesystem::temp_directory_path(ec) / "ooovio-test-artifacts";
    }
    std::filesystem::create_directories(dir, ec);
    return NormalizeSlashes(dir.string());
}

inline std::string TempFilePath(const std::string& filename) {
    std::error_code ec;
    return NormalizeSlashes((std::filesystem::temp_directory_path(ec) / filename).string());
}

inline std::string ActionRoguelikeRoot() {
    if (const char* env = std::getenv("OOOVIO_ACTIONROGUELIKE_DIR"); env && env[0] != '\0') {
        return NormalizeSlashes(env);
    }
    const std::string h = HomeDir();
    return h.empty() ? std::string() : (h + "/ActionRoguelike");
}

inline std::string CropoutRoot() {
    if (const char* env = std::getenv("OOOVIO_CROPOUT_DIR"); env && env[0] != '\0') {
        return NormalizeSlashes(env);
    }
    std::error_code ec;
    const std::string h = HomeDir();
    if (!h.empty()) {
        const std::string cand = h + "/CropoutSampleProject53";
        if (std::filesystem::is_directory(cand, ec)) return cand;
    }
#ifndef _WIN32
    if (std::filesystem::is_directory("/tmp/CropoutSampleProject53", ec)) {
        return "/tmp/CropoutSampleProject53";
    }
#endif
    return NormalizeSlashes((std::filesystem::temp_directory_path(ec) / "CropoutSampleProject53").string());
}

enum class TestOutcome : uint8_t {
    Pass = 0,
    Skip,
    Fail
};

struct TestCase {
    std::string name;
    std::string suite = "unit";
    std::function<void()> fn;
};

struct TestCaseResult {
    std::string name;
    std::string suite;
    TestOutcome outcome = TestOutcome::Pass;
    int failed_checks = 0;
    std::string skip_reason;
};

struct TestRunOptions {
    std::string filter;
    std::string suite_filter;
    bool json_stdout = false;
    std::string json_out_path;
    bool quiet = false;
};

struct TestRunSummary {
    int matched = 0;
    int passed = 0;
    int skipped = 0;
    int failed = 0;
    bool unmatched_filter = false;
    std::vector<TestCaseResult> results;
};

inline std::vector<TestCase>& Registry() {
    static std::vector<TestCase> cases;
    return cases;
}

inline int& FailCount() {
    static int fails = 0;
    return fails;
}

inline int& CurrentTestFails() {
    static int cur = 0;
    return cur;
}

inline bool& CurrentTestSkipped() {
    static bool skipped = false;
    return skipped;
}

inline std::string& CurrentTestSkipReason() {
    static std::string reason;
    return reason;
}

inline std::string EscapeTestJson(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline const char* TestOutcomeName(TestOutcome outcome) {
    switch (outcome) {
        case TestOutcome::Pass: return "PASS";
        case TestOutcome::Skip: return "SKIP";
        case TestOutcome::Fail: return "FAIL";
    }
    return "FAIL";
}

inline std::string FormatTestRunJson(const TestRunSummary& summary) {
    std::string out;
    out.reserve(128 + summary.results.size() * 96);
    out += "{\"matched\":";
    out += std::to_string(summary.matched);
    out += ",\"passed\":";
    out += std::to_string(summary.passed);
    out += ",\"skipped\":";
    out += std::to_string(summary.skipped);
    out += ",\"failed\":";
    out += std::to_string(summary.failed);
    out += ",\"unmatched_filter\":";
    out += summary.unmatched_filter ? "true" : "false";
    out += ",\"tests\":[";
    for (size_t i = 0; i < summary.results.size(); ++i) {
        const auto& r = summary.results[i];
        if (i > 0) out += ",";
        out += "{\"name\":\"";
        out += EscapeTestJson(r.name);
        out += "\",\"suite\":\"";
        out += EscapeTestJson(r.suite);
        out += "\",\"outcome\":\"";
        out += TestOutcomeName(r.outcome);
        out += "\",\"failed_checks\":";
        out += std::to_string(r.failed_checks);
        out += ",\"skip_reason\":\"";
        out += EscapeTestJson(r.skip_reason);
        out += "\"}";
    }
    out += "]}";
    return out;
}

inline int RunRegisteredTests(const std::vector<TestCase>& cases,
                              const TestRunOptions& opts,
                              TestRunSummary* out_summary = nullptr) {
    TestRunSummary summary;
    const bool use_suite = !opts.suite_filter.empty() && opts.suite_filter != "all";

    for (const auto& tc : cases) {
        if (use_suite && tc.suite != opts.suite_filter) continue;
        if (!opts.filter.empty() && tc.name.find(opts.filter) == std::string::npos) continue;
        ++summary.matched;

        // Preserve outer harness state when RunRegisteredTests is invoked recursively by self-tests.
        const int prev_fails = CurrentTestFails();
        const bool prev_skipped = CurrentTestSkipped();
        const std::string prev_reason = CurrentTestSkipReason();

        CurrentTestFails() = 0;
        CurrentTestSkipped() = false;
        CurrentTestSkipReason().clear();
        if (!opts.quiet) {
            std::fflush(stdout);
            std::fflush(stderr);
        }

        tc.fn();

        const int fails = CurrentTestFails();
        const bool skipped = CurrentTestSkipped();
        const std::string reason = CurrentTestSkipReason();

        CurrentTestFails() = prev_fails;
        CurrentTestSkipped() = prev_skipped;
        CurrentTestSkipReason() = prev_reason;

        TestCaseResult r;
        r.name = tc.name;
        r.suite = tc.suite;
        r.failed_checks = fails;
        if (fails > 0) {
            r.outcome = TestOutcome::Fail;
            ++summary.failed;
            if (!opts.quiet && !opts.json_stdout) {
                std::printf("[FAIL] %s (%d assertions failed)\n", tc.name.c_str(), fails);
            }
        } else if (skipped) {
            r.outcome = TestOutcome::Skip;
            r.skip_reason = reason;
            ++summary.skipped;
            if (!opts.quiet && !opts.json_stdout) {
                if (!reason.empty()) {
                    std::printf("[SKIP] %s (%s)\n", tc.name.c_str(), reason.c_str());
                } else {
                    std::printf("[SKIP] %s\n", tc.name.c_str());
                }
            }
        } else {
            r.outcome = TestOutcome::Pass;
            ++summary.passed;
            if (!opts.quiet && !opts.json_stdout) {
                std::printf("[PASS] %s\n", tc.name.c_str());
            }
        }
        summary.results.push_back(std::move(r));

        if (!opts.quiet) {
            std::fflush(stdout);
            std::fflush(stderr);
        }
    }

    if (!opts.filter.empty() && summary.matched == 0) {
        summary.unmatched_filter = true;
        if (!opts.quiet && !opts.json_stdout) {
            std::fprintf(stderr, "ERROR: no tests matched filter '%s'\n", opts.filter.c_str());
        }
    }

    if (!opts.json_out_path.empty()) {
        std::FILE* jf = std::fopen(opts.json_out_path.c_str(), "wb");
        if (jf) {
            const std::string json = FormatTestRunJson(summary);
            std::fwrite(json.data(), 1, json.size(), jf);
            std::fputc('\n', jf);
            std::fclose(jf);
        }
    }

    if (opts.json_stdout && !opts.quiet) {
        const std::string json = FormatTestRunJson(summary);
        std::printf("%s\n", json.c_str());
        std::fflush(stdout);
    } else if (!opts.quiet) {
        std::printf("\nooovio-tests: %d passed, %d skipped, %d failed\n",
                    summary.passed, summary.skipped, summary.failed);
        std::fflush(stdout);
    }

    if (out_summary) {
        *out_summary = std::move(summary);
        return (out_summary->failed == 0 && !out_summary->unmatched_filter) ? 0 : 1;
    }
    return (summary.failed == 0 && !summary.unmatched_filter) ? 0 : 1;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn, const char* suite = "unit") {
        Registry().push_back({name, suite ? suite : "unit", std::move(fn)});
    }
};

} // namespace ooovio_test

#define OOOVIO_TEST(Name) \
    static void test_fn_##Name(); \
    static ::ooovio_test::Registrar test_reg_##Name(#Name, test_fn_##Name, "unit"); \
    static void test_fn_##Name()

#define OOOVIO_TEST_SUITE(Name, Suite) \
    static void test_fn_##Name(); \
    static ::ooovio_test::Registrar test_reg_##Name(#Name, test_fn_##Name, (Suite)); \
    static void test_fn_##Name()

#define OOOVIO_SKIP_TEST(Reason) \
    do { \
        ::ooovio_test::CurrentTestSkipped() = true; \
        ::ooovio_test::CurrentTestSkipReason() = (Reason); \
        return; \
    } while (0)

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "  FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ::ooovio_test::CurrentTestFails()++; \
        } \
    } while (0)

#define CHECK_EQ(a, b) \
    do { \
        auto _a = (a); auto _b = (b); \
        if (!(_a == _b)) { \
            std::fprintf(stderr, "  FAIL [%s:%d]: %s == %s\n", __FILE__, __LINE__, #a, #b); \
            ::ooovio_test::CurrentTestFails()++; \
        } \
    } while (0)

#define CHECK_NEAR(a, b, eps) \
    do { \
        double _da = static_cast<double>(a); double _db = static_cast<double>(b); \
        if (!(std::fabs(_da - _db) <= (eps))) { \
            std::fprintf(stderr, "  FAIL [%s:%d]: |%s (%.9f) - %s (%.9f)| > %.9f\n", \
                         __FILE__, __LINE__, #a, _da, #b, _db, static_cast<double>(eps)); \
            ::ooovio_test::CurrentTestFails()++; \
        } \
    } while (0)
