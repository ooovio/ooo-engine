#include "ooovio/builder.h"
#include "ue/Hash/Blake3.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/uht.h"
#include "ooovio/telemetry.h"
#include "ue/CoreMinimal.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>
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
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <sys/file.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace ooovio {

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
        if (spec.standalone_gen_cpp) cmd << " /DOOOVIO_STANDALONE_GEN_CPP=1";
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
    if (spec.standalone_gen_cpp) cmd << " -DOOOVIO_STANDALONE_GEN_CPP=1";
    for (const auto& inc : spec.include_dirs) {
        if (!inc.empty()) cmd << " -I" << ShellQuote(inc);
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
            ? "ooovio.lib"
            : (fs::path(spec.engine_lib_dir) / "ooovio.lib").string();
        cmd << " " << WinQuote(lib_path);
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
    cmd << " -L" << ShellQuote(spec.engine_lib_dir)
        << " -looovio"
        << " -Wl,-rpath," << ShellQuote(spec.engine_lib_dir)
        << " -o " << ShellQuote(spec.out_lib_path);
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

static fs::path ResolveEngineRootDir(const std::string& engine_root) {
    if (!engine_root.empty()) return fs::absolute(engine_root).lexically_normal();
#ifdef OOOVIO_SOURCE_DIR
    return fs::path(OOOVIO_SOURCE_DIR);
#else
    return fs::current_path();
#endif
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
    const char* lib_name = "ooovio.lib";
#elif defined(__APPLE__)
    const char* lib_name = "libooovio.dylib";
#else
    const char* lib_name = "libooovio.so";
#endif
    std::error_code ec;
    auto hasLib = [&](const fs::path& dir) -> bool {
        return !dir.empty() && fs::is_regular_file(dir / lib_name, ec);
    };
    if (const char* env = std::getenv("OOOVIO_LIB_DIR"); env && env[0] != '\0') {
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
    fs::path eng = ResolveEngineRootDir(engine_root);
    static std::mutex s_mu;
    static std::unordered_map<std::string, std::string> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto it = s_cache.find(eng.string());
        if (it != s_cache.end()) return it->second;
    }

    std::vector<fs::path> hdrs;
    std::error_code ec;
    fs::path ue_inc = eng / "include" / "ue";
    if (fs::is_directory(ue_inc, ec)) {
        for (const auto& ent : fs::recursive_directory_iterator(ue_inc, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string ext = ent.path().extension().string();
            if (ext == ".h" || ext == ".hpp") hdrs.push_back(ent.path());
        }
    }
    for (const char* rel : {"include/ooovio/rhi.h", "include/ooovio/uuid7.h", "include/ooovio/material_compiler.h", "src/tools/ooovio_uht.cpp"}) {
        fs::path p = eng / rel;
        if (fs::is_regular_file(p, ec)) hdrs.push_back(p);
    }
    std::sort(hdrs.begin(), hdrs.end());

    OoovioBlake3Hasher h;
    ooovio_blake3_init(&h);
    const char kBanner[] = "ooovio-abi-v1\n";
    ooovio_blake3_update(&h, kBanner, sizeof(kBanner) - 1);
    char buf[16384];
    for (const auto& p : hdrs) {
        std::string rel = fs::relative(p, eng, ec).generic_string();
        ooovio_blake3_update(&h, rel.data(), rel.size());
        ooovio_blake3_update(&h, "\0", 1);
        std::ifstream f(p, std::ios::binary);
        while (f) {
            f.read(buf, sizeof(buf));
            std::streamsize n = f.gcount();
            if (n > 0) ooovio_blake3_update(&h, buf, static_cast<size_t>(n));
        }
    }
    uint8_t digest[32];
    ooovio_blake3_finalize(&h, digest, 32);
    std::string sig = BytesToHex(digest, 32);
    {
        std::lock_guard<std::mutex> lk(s_mu);
        s_cache[eng.string()] = sig;
    }
    return sig;
}

std::string ResolveOrBuildProjectModules(const std::string& uproject_path,
                                         const std::string& explicit_module_dir,
                                         std::string* out_error,
                                         bool* out_rebuilt) {
    if (out_rebuilt) *out_rebuilt = false;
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

    std::vector<std::string> runtime_mods;
    const auto& mods = root->GetArrayField(TEXT("Modules"));
    for (int32 i = 0; i < mods.Num(); ++i) {
        if (!mods[i] || mods[i]->Type != EJson::Object) continue;
        auto mo = mods[i]->AsObject();
        std::string mname = mo->GetStringField(TEXT("Name")).Std();
        std::string mtype = mo->GetStringField(TEXT("Type")).Std();
        if (!mname.empty() && IsRuntimeModuleType(mtype)) {
            runtime_mods.push_back(std::move(mname));
        }
    }
    if (runtime_mods.empty()) {
        return explicit_module_dir.empty() ? (proj_dir / "Binaries" / "Ooovio").string() : explicit_module_dir;
    }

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

    const std::string expected_sig = ComputeEngineAbiSignature();
    auto dirMatchesAbi = [&](const fs::path& bin_dir) -> bool {
        if (!fs::is_directory(bin_dir, ec)) return false;
        for (const auto& m : runtime_mods) {
            fs::path lp = bin_dir / (shlib_prefix + m + shlib_ext);
            if (!fs::is_regular_file(lp, ec)) return false;
            fs::path abi_p = lp;
            abi_p += ".abi";
            std::ifstream af(abi_p);
            if (!af) return false;
            std::string got;
            std::getline(af, got);
            while (!got.empty() && (got.back() == '\r' || got.back() == '\n' || got.back() == ' ')) got.pop_back();
            if (got != expected_sig) return false;
        }
        return true;
    };

    if (!explicit_module_dir.empty()) {
        fs::path exp_dir = fs::absolute(explicit_module_dir).lexically_normal();
        if (dirMatchesAbi(exp_dir)) return exp_dir.string();
        // If explicit_module_dir contains the dylibs without a mismatched sidecar, let caller load & verify exported symbol
        bool all_present = true;
        bool sidecar_mismatch = false;
        for (const auto& m : runtime_mods) {
            fs::path lp = exp_dir / (shlib_prefix + m + shlib_ext);
            if (!fs::is_regular_file(lp, ec)) { all_present = false; break; }
            fs::path abi_p = lp;
            abi_p += ".abi";
            if (fs::is_regular_file(abi_p, ec)) {
                std::ifstream af(abi_p);
                std::string got;
                std::getline(af, got);
                while (!got.empty() && (got.back() == '\r' || got.back() == '\n' || got.back() == ' ')) got.pop_back();
                if (got != expected_sig) sidecar_mismatch = true;
            }
        }
        if (all_present && !sidecar_mismatch) return exp_dir.string();
    }

    // Check in-tree project binaries first (read-only)
    fs::path proj_bins = proj_dir / "Binaries" / "Ooovio";
    if (dirMatchesAbi(proj_bins)) return proj_bins.string();

    // Check deterministic out-of-tree cache dir keyed by BLAKE3(uproject_path)
    uint8_t phash[32];
    OoovioBlake3Hasher ph;
    ooovio_blake3_init(&ph);
    std::string up_str = uproj.string();
    ooovio_blake3_update(&ph, up_str.data(), up_str.size());
    ooovio_blake3_finalize(&ph, phash, 32);
    fs::path cache_root = fs::temp_directory_path() / "ooovio_mod_cache" / BytesToHex(phash, 8);
    fs::path cache_bins = cache_root / "Binaries" / "Ooovio";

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

    if (dirMatchesAbi(cache_bins)) return cache_bins.string();

    // Auto-rebuild out-of-tree into cache_root whenever Source/<Mod> exists (never modifies source project!)
    bool has_sources = true;
    for (const auto& m : runtime_mods) {
        if (!fs::is_directory(proj_dir / "Source" / m, ec)) { has_sources = false; break; }
    }
    if (has_sources) {
        Telemetry::Get().EmitLog("LogOoovioBuild", LogSeverity::Display,
            "Module ABI mismatch or missing binaries for " + uproj.filename().string() +
            "; auto-rebuilding out-of-tree into " + cache_root.string());
        BuildOptions bo;
        bo.uproject_path = uproj.string();
        bo.output_dir = cache_root.string();
        bo.clean = true;
        BuildResult br = BuildProject(bo);
        if (!br.ok) {
            if (out_error) *out_error = "Auto out-of-tree rebuild failed: " + br.error;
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
#ifdef OOOVIO_SOURCE_DIR
        ? fs::path(OOOVIO_SOURCE_DIR)
#else
        ? fs::current_path()
#endif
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

#if defined(__APPLE__)
    auto resolveMacTool = [](const char* env_name, const char* xcrun_cmd, const char* fallback_abs, bool want_dir) -> std::string {
        std::error_code tec;
        if (const char* ev = std::getenv(env_name); ev && ev[0] != '\0') {
            return std::string(ev);
        }
        if (FILE* pipe = ::popen(xcrun_cmd, "r")) {
            char buf[2048]{};
            std::string line;
            if (std::fgets(buf, sizeof(buf), pipe)) {
                line = buf;
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            }
            const int rc = ::pclose(pipe);
            if (rc == 0 && !line.empty() && (want_dir ? fs::is_directory(line, tec) : fs::is_regular_file(line, tec))) {
                return line;
            }
        }
        if (fallback_abs && (want_dir ? fs::is_directory(fallback_abs, tec) : fs::is_regular_file(fallback_abs, tec))) {
            return std::string(fallback_abs);
        }
        return want_dir ? std::string() : std::string("clang++");
    };
    const EToolchainKind toolchain = EToolchainKind::ClangMacOS;
    const std::string cxx = resolveMacTool("CXX", "xcrun --find clang++ 2>/dev/null",
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++", false);
    const std::string linker = cxx;
    const std::string sdk = resolveMacTool("SDKROOT", "xcrun --show-sdk-path 2>/dev/null",
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk", true);
    const std::string shlib_prefix = "lib";
    const std::string shlib_ext = ".dylib";
    const std::string obj_ext = ".o";
#elif defined(_WIN32)
    bool has_msvc = (std::system("where cl.exe >NUL 2>&1") == 0);
    std::string vcvars_bat;
    if (!has_msvc) {
        vcvars_bat = FindVsDevVars64Bat();
        if (!vcvars_bat.empty()) has_msvc = true;
    }
    const bool has_clang_cl = !has_msvc && (std::system("where clang-cl.exe >NUL 2>&1") == 0);
    const EToolchainKind toolchain = has_msvc ? EToolchainKind::MsvcWindows
        : (has_clang_cl ? EToolchainKind::ClangClWindows : EToolchainKind::ClangLinux);
    const std::string cxx = has_msvc ? "cl.exe" : (has_clang_cl ? "clang-cl.exe" : "clang++");
    const std::string linker = has_msvc ? "link.exe" : (has_clang_cl ? "lld-link.exe" : "clang++");
    const std::string sdk = "";
    const std::string shlib_prefix = "";
    const std::string shlib_ext = ".dll";
    const std::string obj_ext = (has_msvc || has_clang_cl) ? ".obj" : ".o";
#else
    const EToolchainKind toolchain = EToolchainKind::ClangLinux;
    const std::string cxx = "clang++";
    const std::string linker = cxx;
    const std::string sdk = "";
    const std::string shlib_prefix = "lib";
    const std::string shlib_ext = ".so";
    const std::string obj_ext = ".o";
#endif

    for (const auto& modVal : modules) {
        if (!modVal || modVal->Type != EJson::Object) continue;
        auto mod_obj = modVal->AsObject();
        std::string mod_name = mod_obj->GetStringField(TEXT("Name")).Std();
        std::string mod_type = mod_obj->GetStringField(TEXT("Type")).Std();
        if (mod_name.empty()) continue;
        if (!IsRuntimeModuleType(mod_type)) {
            Telemetry::Get().EmitLog("LogOoovioBuild", LogSeverity::Display,
                "Skipping non-runtime module " + mod_name + " (Type=" + mod_type + ")");
            continue;
        }

        fs::path mod_src = proj_dir / "Source" / mod_name;
        if (!fs::is_directory(mod_src)) {
            res.error = "Module source directory missing: " + mod_src.string();
            return res;
        }

        fs::path out_base = !opts.output_dir.empty()
            ? fs::absolute(opts.output_dir).lexically_normal()
            : proj_dir;
        fs::path gen_dir = out_base / "Intermediate" / "Ooovio" / "Generated" / mod_name;
        fs::path obj_dir = out_base / "Intermediate" / "Ooovio" / "Obj" / mod_name;
        fs::path bin_dir = out_base / "Binaries" / "Ooovio";
        std::error_code ec;
        if (opts.clean) {
            fs::remove_all(obj_dir, ec);
            fs::remove_all(gen_dir, ec);
        }
        fs::create_directories(gen_dir, ec);
        fs::create_directories(obj_dir, ec);
        fs::create_directories(bin_dir, ec);

        // 1. Run ooovio-uht on all headers in module & collect .cpp files
        struct CompileUnit {
            fs::path src;
            fs::path obj;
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
        units.reserve(cpp_files.size() + gen_cpps_with_body.size());
        for (const auto& cpp : cpp_files) {
            fs::path rel = fs::relative(cpp, mod_src);
            fs::path obj = obj_dir / (rel.string() + obj_ext);
            fs::create_directories(obj.parent_path(), ec);
            units.push_back({cpp, obj, false});
        }
        for (const auto& kv : gen_cpps_with_body) {
            if (inline_included_stems.count(kv.first)) continue;
            fs::path obj = obj_dir / "Gen" / (kv.first + ".gen.cpp" + obj_ext);
            fs::create_directories(obj.parent_path(), ec);
            units.push_back({kv.second, obj, true});
        }

        // Embed deterministic engine header-hash ABI signature symbol into every built module
        const std::string abi_sig = ComputeEngineAbiSignature(engine_dir.string());
        fs::path abi_cpp = gen_dir / "_ooovio_abi_stamp.cpp";
        {
            std::ofstream af(abi_cpp);
            af << "#ifdef _WIN32\n#define OOOVIO_ABI_EXPORT __declspec(dllexport)\n#else\n#define OOOVIO_ABI_EXPORT __attribute__((visibility(\"default\")))\n#endif\n"
               << "extern \"C\" OOOVIO_ABI_EXPORT const char* ooovio_module_abi_signature() { return \"" << abi_sig << "\"; }\n";
        }
        fs::path abi_obj = obj_dir / ("_ooovio_abi_stamp.cpp" + obj_ext);
        units.push_back({abi_cpp, abi_obj, false});

        Telemetry::Get().EmitLog("LogOoovioBuild", LogSeverity::Display,
            "Module " + mod_name + ": UHT generated " + std::to_string(uht_count) +
            " headers, compiling " + std::to_string(units.size()) + " translation units");

        // 2. Compile each translation unit in parallel
        std::string api_macro = UpperStr(mod_name) + "_API=DLLEXPORT";
        std::vector<std::string> include_dirs = {
            (engine_dir / "include").string(),
            (engine_dir / "include" / "ue").string(),
            gen_dir.string(),
            (proj_dir / "Source").string(),
            mod_src.string()
        };
        if (fs::is_directory(mod_src / "Public")) {
            include_dirs.push_back((mod_src / "Public").string());
        }
        if (fs::is_directory(mod_src / "Private")) {
            include_dirs.push_back((mod_src / "Private").string());
        }

        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> fail_count{0};
        std::mutex err_mu;
        std::string first_error;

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
                cspec.standalone_gen_cpp = u.standalone_gen_cpp;
                cspec.include_dirs = include_dirs;
                cspec.src_path = u.src.string();
                cspec.obj_path = u.obj.string();
                std::string cmd_str = FormatModuleCompileCommand(cspec);
#ifdef _WIN32
                if (toolchain == EToolchainKind::MsvcWindows && !vcvars_bat.empty()) {
                    cmd_str = WrapWithVsEnv(cmd_str, vcvars_bat);
                }
#endif

                if (opts.verbose) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    Telemetry::Get().EmitLog("LogOoovioBuild", LogSeverity::Log, cmd_str);
                }
                int rc = std::system(cmd_str.c_str());
                if (rc != 0) {
                    fail_count.fetch_add(1);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_error.empty()) {
                        first_error = "Compilation failed for " + u.src.string() + " (exit " + std::to_string(rc) + ")";
                    }
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        for (size_t t = 0; t < num_threads; ++t) threads.emplace_back(worker);
        for (auto& th : threads) th.join();

        if (fail_count.load() > 0) {
            res.error = first_error + " [" + std::to_string(fail_count.load()) + "/" +
                        std::to_string(units.size()) + " translation units failed]";
            return res;
        }

        // 3. Link module shared library against libooovio / ooovio.lib
        fs::path out_lib = bin_dir / (shlib_prefix + mod_name + shlib_ext);
        FModuleLinkCommandSpec lspec;
        lspec.toolchain = toolchain;
        lspec.linker_path = linker;
        lspec.sdk_path = sdk;
        lspec.module_name = mod_name;
        for (const auto& u : units) lspec.obj_paths.push_back(u.obj.string());
        lspec.engine_lib_dir = ResolveEngineLibDir(engine_dir).string();
        lspec.out_lib_path = out_lib.string();
        std::string lcmd_str;
#ifdef _WIN32
        if (toolchain == EToolchainKind::MsvcWindows || toolchain == EToolchainKind::ClangClWindows) {
            // Best-effort cleanup of stale UUIDv7-stamped PDBs so repeated hot-reloads never lock or leak disk
            const std::string pdb_prefix = mod_name + "_";
            for (const auto& ent : fs::directory_iterator(bin_dir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                const std::string fname = ent.path().filename().string();
                if (fname.rfind(pdb_prefix, 0) == 0 && ent.path().extension() == ".pdb") {
                    std::error_code rm_ec;
                    fs::remove(ent.path(), rm_ec);
                }
            }
            const fs::path unique_pdb = bin_dir / (mod_name + "_" + Uuid7::New().ToString().substr(0, 13) + ".pdb");
            // Use a linker response file (@link.rsp) to avoid Windows cmd.exe's 8,191-char command-line limit
            fs::path rsp_path = obj_dir / (mod_name + "_link.rsp");
            std::string lib_path = lspec.engine_lib_dir.empty()
                ? "ooovio.lib"
                : (fs::path(lspec.engine_lib_dir) / "ooovio.lib").string();
            {
                std::ofstream rf(rsp_path, std::ios::binary | std::ios::trunc);
                rf << "/nologo\n/DLL\n/DEBUG\n/PDB:" << WinQuote(unique_pdb.string()) << "\n/OUT:" << WinQuote(lspec.out_lib_path) << "\n";
                for (const auto& obj : lspec.obj_paths) {
                    if (!obj.empty()) rf << WinQuote(obj) << "\n";
                }
                rf << WinQuote(lib_path) << "\n";
            }
            const std::string ld = !lspec.linker_path.empty()
                ? lspec.linker_path
                : (toolchain == EToolchainKind::MsvcWindows ? "link.exe" : "lld-link.exe");
            lcmd_str = WinQuote(ld) + " @" + WinQuote(rsp_path.string());
            if (toolchain == EToolchainKind::MsvcWindows && !vcvars_bat.empty()) {
                lcmd_str = WrapWithVsEnv(lcmd_str, vcvars_bat);
            }
            int lrc_win = std::system(lcmd_str.c_str());
            if (lrc_win != 0) {
                res.error = "Link failed for " + out_lib.string() + " (exit " + std::to_string(lrc_win) + ")";
                return res;
            }
            // Mirror unique PDB to canonical <mod>.pdb best-effort (never fails if a debugger holds the old one)
            std::error_code cp_ec;
            fs::copy_file(unique_pdb, bin_dir / (mod_name + ".pdb"), fs::copy_options::overwrite_existing, cp_ec);
        } else {
            lcmd_str = FormatModuleLinkCommand(lspec);
            int lrc = std::system(lcmd_str.c_str());
            if (lrc != 0) {
                res.error = "Link failed for " + out_lib.string() + " (exit " + std::to_string(lrc) + ")";
                return res;
            }
        }
#else
        lcmd_str = FormatModuleLinkCommand(lspec);
        int lrc = std::system(lcmd_str.c_str());
        if (lrc != 0) {
            res.error = "Link failed for " + out_lib.string() + " (exit " + std::to_string(lrc) + ")";
            return res;
        }
#endif

        // Write sidecar .abi signature file for fast pre-dlopen ABI validation
        {
            fs::path abi_sidecar = out_lib;
            abi_sidecar += ".abi";
            std::ofstream sf(abi_sidecar);
            if (sf) sf << abi_sig << "\n";
        }

        res.built_modules.push_back(mod_name);
        res.output_dylib = out_lib.string();
    }

    res.elapsed_seconds = FPlatformTime::Seconds() - t0;
    res.ok = true;
    Telemetry::Get().EmitLog("LogOoovioBuild", LogSeverity::Display,
        "Build succeeded in " + std::to_string(res.elapsed_seconds) + "s -> " + res.output_dylib);
    return res;
}

namespace {
static std::string FileBlake3HexPkg(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    OoovioBlake3Hasher h;
    ooovio_blake3_init(&h);
    char buf[16384];
    while (f) {
        f.read(buf, sizeof(buf));
        std::streamsize n = f.gcount();
        if (n > 0) ooovio_blake3_update(&h, buf, static_cast<size_t>(n));
    }
    uint8_t digest[32];
    ooovio_blake3_finalize(&h, digest, 32);
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[static_cast<size_t>(i * 2)] = kHex[(digest[i] >> 4) & 0xF];
        out[static_cast<size_t>(i * 2 + 1)] = kHex[digest[i] & 0xF];
    }
    return out;
}
} // namespace

FPackageResult PackageProject(const FPackageOptions& opts) {
    FPackageResult res;
    res.package_id = Uuid7::New();
    const double t0 = FPlatformTime::Seconds();

    std::error_code ec;
    fs::path uproj(opts.uproject_path);
    if (opts.uproject_path.empty() || !fs::exists(uproj, ec)) {
        res.error = "Project descriptor not found: " + opts.uproject_path;
        return res;
    }
    if (opts.output_dir.empty()) {
        res.error = "Output directory is empty";
        return res;
    }

    fs::path proj_dir = uproj.parent_path();
    fs::path engine_dir = opts.engine_root.empty()
#ifdef OOOVIO_SOURCE_DIR
        ? fs::path(OOOVIO_SOURCE_DIR)
#else
        ? fs::current_path()
#endif
        : fs::path(opts.engine_root);

    fs::path out_root(opts.output_dir);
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

    auto copyAndRecord = [&](const fs::path& src, const fs::path& dst) {
        std::error_code e2;
        if (!fs::is_regular_file(src, e2)) return;
        fs::create_directories(dst.parent_path(), e2);
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, e2);
        if (e2) return;
        uint64_t sz = fs::file_size(dst, e2);
        std::string rel = fs::relative(dst, out_root, e2).generic_string();
        manifest_entries.push_back({rel, sz, FileBlake3HexPkg(dst)});
        res.total_output_bytes += sz;
        res.packaged_files++;
    };

    // 1. Bundle project descriptor, Config/*.ini & runtime binaries
    copyAndRecord(uproj, out_root / uproj.filename());
    fs::path cfg_src = proj_dir / "Config";
    if (fs::is_directory(cfg_src, ec)) {
        for (const auto& ent : fs::recursive_directory_iterator(cfg_src, fs::directory_options::skip_permission_denied, ec)) {
            if (ent.is_regular_file(ec)) {
                fs::path rel_cfg = fs::relative(ent.path(), cfg_src, ec);
                copyAndRecord(ent.path(), out_root / "Config" / rel_cfg);
            }
        }
    }
    const fs::path eng_lib_dir = ResolveEngineLibDir(engine_dir);
    copyAndRecord(eng_lib_dir / "ooovio", bin_out / "ooovio");
    copyAndRecord(eng_lib_dir / "libooovio.dylib", bin_out / "libooovio.dylib");
    copyAndRecord(eng_lib_dir / "libooovio.so", bin_out / "libooovio.so");
    copyAndRecord(eng_lib_dir / "ooovio.exe", bin_out / "ooovio.exe");
    copyAndRecord(eng_lib_dir / "ooovio.dll", bin_out / "ooovio.dll");
    copyAndRecord(eng_lib_dir / "ooovio.lib", bin_out / "ooovio.lib");
#ifdef _WIN32
    if (fs::is_directory(eng_lib_dir, ec)) {
        for (const auto& ent : fs::directory_iterator(eng_lib_dir, ec)) {
            if (ent.is_regular_file(ec) && ent.path().extension() == ".dll") {
                copyAndRecord(ent.path(), bin_out / ent.path().filename());
            }
        }
    }
#endif

    // 2. Bundle Metal / DX12 / Vulkan / CUDA shaders
    copyAndRecord(engine_dir / "src/rhi/metal/shaders/ooovio_metal.metal", shader_out / "ooovio_metal.metal");
    copyAndRecord(engine_dir / "src/rhi/dx12/shaders/ooovio_dx12.hlsl", shader_out / "ooovio_dx12.hlsl");
    copyAndRecord(engine_dir / "src/rhi/vulkan/shaders/ooovio_vulkan.glsl", shader_out / "ooovio_vulkan.glsl");
    copyAndRecord(engine_dir / "src/rhi/cuda/kernels/meshlet_cull.cu", shader_out / "meshlet_cull.cu");

    // 3. Bundle project compiled module binaries (from explicit override, ABI cache, or project Binaries/Ooovio)
    fs::path proj_bins = !opts.module_dir_override.empty()
        ? fs::path(opts.module_dir_override)
        : (proj_dir / "Binaries" / "Ooovio");
    if (fs::is_directory(proj_bins, ec)) {
        for (const auto& ent : fs::directory_iterator(proj_bins, ec)) {
            if (ent.is_regular_file(ec)) {
                copyAndRecord(ent.path(), bin_out / ent.path().filename());
            }
        }
    }

    // 4. Pack project Content/ into a standalone IoStore (.utoc + .ucas) archive
    fs::path content_src = proj_dir / "Content";
    if (opts.build_iostore && fs::is_directory(content_src, ec)) {
        std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
        for (const auto& ent : fs::recursive_directory_iterator(content_src, fs::directory_options::skip_permission_denied, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            if (entries.size() >= opts.max_content_files) break;
            std::ifstream cf(ent.path(), std::ios::binary | std::ios::ate);
            if (!cf) continue;
            auto sz = cf.tellg();
            if (sz <= 0 || sz > 64 * 1024 * 1024) continue;
            std::string vpath = "/Game/" + fs::relative(ent.path(), content_src, ec).generic_string();
            std::vector<uint8_t> data(static_cast<size_t>(sz));
            cf.seekg(0, std::ios::beg);
            if (cf.read(reinterpret_cast<char*>(data.data()), sz)) {
                entries.emplace_back(std::move(vpath), std::move(data));
            }
        }
        if (!entries.empty()) {
            fs::path utoc_p = content_out / "Content.utoc";
            fs::path ucas_p = content_out / "Content.ucas";
            if (PakVFS::WriteIoStoreArchive(utoc_p.string(), entries, opts.compress_iostore ? 1u : 0u)) {
                res.iostore_utoc_path = utoc_p.string();
                res.iostore_ucas_path = ucas_p.string();
                res.iostore_entries = entries.size();
                for (const auto& ip : {utoc_p, ucas_p}) {
                    uint64_t sz = fs::file_size(ip, ec);
                    manifest_entries.push_back({fs::relative(ip, out_root, ec).generic_string(), sz, FileBlake3HexPkg(ip)});
                    res.total_output_bytes += sz;
                    res.packaged_files++;
                }
            }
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
               << "export OOOVIO_SHADER_DIR=\"$DIR/Shaders\"\n"
               << "exec \"$DIR/Binaries/ooovio\" run \"$DIR/" << uproj.filename().string()
               << "\" --module-dir \"$DIR/Binaries\" \"$@\"\n";
        }
        fs::permissions(run_sh, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                                fs::perms::others_read | fs::perms::others_exec, ec);
        if (fs::is_regular_file(run_sh, ec)) {
            uint64_t sz = fs::file_size(run_sh, ec);
            manifest_entries.push_back({"run.sh", sz, FileBlake3HexPkg(run_sh)});
            res.total_output_bytes += sz;
            res.packaged_files++;
            res.launcher_path = run_sh.string();
        }
#ifdef _WIN32
        fs::path run_bat = out_root / "run.bat";
        {
            std::ofstream bf(run_bat);
            bf << "@echo off\r\n"
               << "setlocal\r\n"
               << "set \"DIR=%~dp0\"\r\n"
               << "set \"PATH=%DIR%Binaries;%PATH%\"\r\n"
               << "set \"OOOVIO_SHADER_DIR=%DIR%Shaders\"\r\n"
               << "\"%DIR%Binaries\\ooovio.exe\" run \"%DIR%" << uproj.filename().string()
               << "\" --module-dir \"%DIR%Binaries\" %*\r\n";
        }
        if (fs::is_regular_file(run_bat, ec)) {
            uint64_t sz = fs::file_size(run_bat, ec);
            manifest_entries.push_back({"run.bat", sz, FileBlake3HexPkg(run_bat)});
            res.total_output_bytes += sz;
            res.packaged_files++;
            res.launcher_path = run_bat.string();
        }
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
               << "  <key>CFBundleIdentifier</key><string>com.ooovio." << app_name << "</string>\n"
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
            if (fs::is_regular_file(ap, ec)) {
                uint64_t sz = fs::file_size(ap, ec);
                manifest_entries.push_back({fs::relative(ap, out_root, ec).generic_string(), sz, FileBlake3HexPkg(ap)});
                res.total_output_bytes += sz;
                res.packaged_files++;
            }
        }
        res.app_bundle_path = app_dir.string();
    }

    // 5. Write deterministic JSON package manifest with BLAKE3 checksums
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

} // namespace ooovio
