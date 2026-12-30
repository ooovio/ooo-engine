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

inline std::string HomeDir() {
    if (const char* h = std::getenv("HOME"); h && h[0] != '\0') return std::string(h);
#ifdef _WIN32
    if (const char* p = std::getenv("USERPROFILE"); p && p[0] != '\0') return std::string(p);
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
    return dir.string();
}

inline std::string ActionRoguelikeRoot() {
    if (const char* env = std::getenv("OOOVIO_ACTIONROGUELIKE_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    const std::string h = HomeDir();
    return h.empty() ? std::string() : (h + "/ActionRoguelike");
}

inline std::string VoxZooUProject() {
    if (const char* env = std::getenv("OOOVIO_VOXZOO_UPROJECT"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* dir = std::getenv("OOOVIO_VOXZOO_DIR"); dir && dir[0] != '\0') {
        return std::string(dir) + "/Unreal/VoxZoo.uproject";
    }
    const std::string h = HomeDir();
    return h.empty() ? std::string() : (h + "/voxzoo-unreal/Unreal/VoxZoo.uproject");
}

inline std::string CropoutRoot() {
    if (const char* env = std::getenv("OOOVIO_CROPOUT_DIR"); env && env[0] != '\0') {
        return std::string(env);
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
    return (std::filesystem::temp_directory_path(ec) / "CropoutSampleProject53").string();
}

struct TestCase {
    std::string name;
    std::function<void()> fn;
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

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        Registry().push_back({name, std::move(fn)});
    }
};

} // namespace ooovio_test

#define OOOVIO_TEST(Name) \
    static void test_fn_##Name(); \
    static ::ooovio_test::Registrar test_reg_##Name(#Name, test_fn_##Name); \
    static void test_fn_##Name()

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
