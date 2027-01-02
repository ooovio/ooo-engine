#include "ooo/engine_host.h"
#include "ooo/blueprint_runtime.h"
#include "ooo/builder.h"
#include "ooo/renderer.h"
#include "ooo/window.h"
#include "ooo/audio.h"
#include "ooo/telemetry.h"
#include "ooo/pak_vfs.h"
#include "ooo/uasset_reader.h"
#include "ooo/umap_loader.h"
#include "ooo/vio_dynamic_mesh.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ue/AI/NavigationSystem.h"
#include "ue/CoreMinimal.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Engine/Engine.h"
#include "ue/Engine/GameInstance.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/GameFramework/HUD.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/EnhancedInput.h"
#include "ue/Misc/CommandLine.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/Paths.h"
#include "ue/Modules/ModuleManager.h"
#include "ue/Serialization/JsonSerializer.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <dlfcn.h>
#endif
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace ooo {
namespace {

#ifdef _WIN32
static HMODULE CopyDllAndPdbToShadowAndLoad(const fs::path& src_lib, fs::path& out_copy_path, std::string& out_err,
                                            const fs::path& session_shadow_dir = {}) {
    std::error_code ec;
    fs::path copy_path;
    if (!session_shadow_dir.empty()) {
        fs::create_directories(session_shadow_dir, ec);
        ec.clear();
        copy_path = session_shadow_dir / src_lib.filename();
    } else {
        const std::string hr_tag = Uuid7::New().ToString();
        fs::path tmp_dir = src_lib.parent_path() / ".ooo_shadow";
        fs::create_directories(tmp_dir, ec);
        if (ec) {
            ec.clear();
            tmp_dir = fs::temp_directory_path(ec) / "ooo_hotreload";
            ec.clear();
            fs::create_directories(tmp_dir, ec);
        }
        ec.clear();
        copy_path = tmp_dir / (src_lib.stem().string() + "_hot_" + hr_tag + src_lib.extension().string());
    }
    if (!fs::is_regular_file(copy_path, ec)) {
        ec.clear();
        fs::copy_file(src_lib, copy_path, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            out_err = "Failed to stage shadow DLL copy: " + ec.message();
            return nullptr;
        }
        // Copy sibling PDB if present so original PDB is never locked by Windows loader/debugger
        fs::path src_pdb = src_lib;
        src_pdb.replace_extension(".pdb");
        if (fs::is_regular_file(src_pdb, ec)) {
            fs::path dst_pdb = copy_path;
            dst_pdb.replace_extension(".pdb");
            std::error_code pdb_ec;
            fs::copy_file(src_pdb, dst_pdb, fs::copy_options::overwrite_existing, pdb_ec);
        }
    }
    out_copy_path = copy_path;
    const std::string copy_utf8 = copy_path.string();
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, copy_utf8.c_str(), -1, nullptr, 0);
    std::wstring copy_w(wlen > 0 ? static_cast<size_t>(wlen - 1) : 0, L'\0');
    if (wlen > 1) MultiByteToWideChar(CP_UTF8, 0, copy_utf8.c_str(), -1, copy_w.data(), wlen);
    HMODULE h = nullptr;
    if (!session_shadow_dir.empty()) {
        h = LoadLibraryExW(copy_w.c_str(), nullptr,
                           LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    }
    if (!h) {
        h = LoadLibraryW(copy_w.c_str());
    }
    if (!h) {
        out_err = "LoadLibraryW failed on " + copy_utf8 + " (Win32 error " + std::to_string(GetLastError()) + ")";
    }
    return h;
}
#else
static void* CopySharedLibToShadowAndLoad(const fs::path& src_lib,
                                          int dlopen_flags,
                                          fs::path& out_copy_path,
                                          std::string& out_err,
                                          const fs::path& session_shadow_dir = {}) {
    std::error_code ec;
    fs::path copy_path;
    if (!session_shadow_dir.empty()) {
        fs::create_directories(session_shadow_dir, ec);
        ec.clear();
        copy_path = session_shadow_dir / src_lib.filename();
    } else {
        const std::string hr_tag = Uuid7::New().ToString();
        fs::path tmp_dir = fs::temp_directory_path(ec) / "ooo_hotreload";
        ec.clear();
        fs::create_directories(tmp_dir, ec);
        ec.clear();
        copy_path = tmp_dir / (src_lib.stem().string() + "_hr_" + hr_tag + src_lib.extension().string());
    }
    if (!fs::is_regular_file(copy_path, ec)) {
        ec.clear();
        fs::copy_file(src_lib, copy_path, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            out_err = "Failed to stage shadow library copy: " + ec.message();
            return nullptr;
        }
    }
    out_copy_path = copy_path;
    void* h = dlopen(copy_path.c_str(), dlopen_flags);
    if (!h) {
        const char* derr = dlerror();
        out_err = "dlopen failed on " + copy_path.string() + ": " + (derr ? derr : "unknown");
    }
    return h;
}
#endif

struct IniConfig {
    std::string global_default_game_mode;
    std::string game_default_map;
    std::string editor_startup_map;
    std::string game_instance_class;
    std::string project_name;
    float near_clip_plane = 2.0f;
};

IniConfig ParseProjectIni(const fs::path& proj_dir) {
    IniConfig cfg;
    auto parseFile = [&](const fs::path& p) {
        std::ifstream f(p);
        if (!f) return;
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            auto eq = line.find('=');
            if (eq == std::string::npos || line.empty() || line[0] == ';' || line[0] == '[') continue;
            std::string k = line.substr(0, eq);
            std::string v = line.substr(eq + 1);
            if (k == "GlobalDefaultGameMode") cfg.global_default_game_mode = v;
            else if (k == "GameDefaultMap") cfg.game_default_map = v;
            else if (k == "EditorStartupMap") cfg.editor_startup_map = v;
            else if (k == "GameInstanceClass") cfg.game_instance_class = v;
            else if (k == "ProjectName") cfg.project_name = v;
            else if (k == "NearClipPlane") cfg.near_clip_plane = std::strtof(v.c_str(), nullptr);
            else if (k.rfind("r.", 0) == 0) {
                if (auto* cv = IConsoleManager::Get().FindConsoleVariable(k.c_str())) {
                    if (v == "True" || v == "true") cv->Set(1, ECVF_SetByCode);
                    else if (v == "False" || v == "false") cv->Set(0, ECVF_SetByCode);
                    else cv->Set(v.c_str(), ECVF_SetByCode);
                }
            }
        }
    };
    parseFile(proj_dir / "Config" / "DefaultEngine.ini");
    parseFile(proj_dir / "Config" / "DefaultGame.ini");
    return cfg;
}

UClass* ResolveClassOrBlueprint(const std::string& class_path, ParsedBlueprintInfo* out_bp = nullptr) {
    // Ensure core engine GameMode classes are always registered in ClassRegistry
    (void)AGameModeBase::StaticClass();
    (void)AGameMode::StaticClass();
    (void)AGameStateBase::StaticClass();
    (void)APlayerController::StaticClass();
    (void)APlayerState::StaticClass();
    (void)AHUD::StaticClass();
    (void)APawn::StaticClass();
    (void)ACharacter::StaticClass();
    (void)UGameInstance::StaticClass();

    if (class_path.empty()) return nullptr;
    if (UClass* direct = ClassRegistry::Get().FindClassByPath(class_path)) {
        if (out_bp && class_path[0] == '/' && class_path.rfind("/Script/", 0) != 0) {
            InspectBlueprintAsset(class_path, *out_bp);
        }
        return direct;
    }
    if (class_path.rfind("/Game/", 0) == 0) {
        if (out_bp) InspectBlueprintAsset(class_path, *out_bp);
        if (UClass* bp_cls = LoadBlueprintClass(class_path)) {
            return bp_cls;
        }
    }
    std::string cur = class_path;
    bool captured_first = false;
    for (int hop = 0; hop < 8 && cur.rfind("/Game/", 0) == 0; ++hop) {
        ParsedBlueprintInfo bp;
        if (!InspectBlueprintAsset(cur, bp)) break;
        if (out_bp && !captured_first) {
            *out_bp = bp;
            captured_first = true;
        }
        if (bp.native_parent_script_path.empty()) break;
        if (UClass* found = ClassRegistry::Get().FindClassByPath(bp.native_parent_script_path)) {
            return found;
        }
        if (bp.native_parent_script_path == cur) break;
        cur = bp.native_parent_script_path;
    }
    return nullptr;
}

std::string ResolveMapDiskPath(const std::string& map_spec) {
    if (map_spec.empty()) return {};
    std::error_code ec;
    if (map_spec.rfind("/Game/", 0) != 0) {
        if (fs::is_regular_file(map_spec, ec)) return map_spec;
        if (fs::is_regular_file(map_spec + ".viomap.json", ec)) return map_spec + ".viomap.json";
        return {};
    }
    std::string norm = map_spec;
    auto dot = norm.rfind('.');
    auto slash = norm.rfind('/');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        norm.resize(dot);
    }
    std::string rel = norm.substr(6);
    std::string disk = (FPaths::ProjectContentDir() / FString(rel + ".umap")).Std();
    if (fs::is_regular_file(disk, ec)) return disk;
    std::string viomap = (FPaths::ProjectContentDir() / FString(rel + ".viomap.json")).Std();
    if (fs::is_regular_file(viomap, ec)) return viomap;
    // Standalone packaged IoStore (.utoc/.ucas) fallback when loose .umap files are absent
    if (PakVFS::Get().MountedFileCount() > 0) {
        std::vector<uint8_t> pak_bytes;
        const std::string candidates[4] = {
            "/Game/" + rel + ".umap",
            rel + ".umap",
            "Content/" + rel + ".umap",
            "/Game/" + rel + ".viomap.json"
        };
        for (const auto& vp : candidates) {
            if (PakVFS::Get().ReadFile(vp, pak_bytes) && !pak_bytes.empty()) {
                const bool is_json = vp.size() >= 5u && vp.compare(vp.size() - 5u, 5u, ".json") == 0;
                std::error_code tmp_ec;
                std::string tmp_path = (fs::temp_directory_path(tmp_ec) / ("ooo_pak_map_" + Uuid7::New().ToString() + (is_json ? ".viomap.json" : ".umap"))).string();
                std::ofstream tf(tmp_path, std::ios::binary | std::ios::trunc);
                if (tf) {
                    tf.write(reinterpret_cast<const char*>(pak_bytes.data()), static_cast<std::streamsize>(pak_bytes.size()));
                    tf.close();
                    return tmp_path;
                }
            }
        }
    }
    return {};
}

} // namespace

std::string InspectUProjectJson(const std::string& uproject_path) {
    fs::path uproj = fs::absolute(uproject_path).lexically_normal();
    fs::path proj_dir = uproj.parent_path();
    FString txt;
    if (!FFileHelper::LoadFileToString(txt, uproj.string().c_str())) {
        return "{\"error\":\"failed to read uproject\"}";
    }
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) || !root) {
        return "{\"error\":\"invalid uproject json\"}";
    }
    IniConfig cfg = ParseProjectIni(proj_dir);
    const std::string resolved_name = !cfg.project_name.empty() ? cfg.project_name : uproj.stem().string();
    std::ostringstream oss;
    oss << "{"
        << "\"project_id\":\"" << Uuid7::New().ToString() << "\","
        << "\"uproject\":\"" << Telemetry::EscapeJson(uproj.string()) << "\","
        << "\"project_name\":\"" << Telemetry::EscapeJson(resolved_name) << "\","
        << "\"engine_association\":\"" << Telemetry::EscapeJson(root->GetStringField(TEXT("EngineAssociation")).Std()) << "\","
        << "\"default_game_mode\":\"" << Telemetry::EscapeJson(cfg.global_default_game_mode) << "\","
        << "\"game_default_map\":\"" << Telemetry::EscapeJson(cfg.game_default_map) << "\","
        << "\"editor_startup_map\":\"" << Telemetry::EscapeJson(cfg.editor_startup_map) << "\","
        << "\"modules\":[";
    const auto& mods = root->GetArrayField(TEXT("Modules"));
    for (int32 i = 0; i < mods.Num(); ++i) {
        if (i) oss << ",";
        oss << "\"" << Telemetry::EscapeJson(mods[i]->AsObject()->GetStringField(TEXT("Name")).Std()) << "\"";
    }
    oss << "]}";
    return oss.str();
}

bool BootstrapProjectWorld(const std::string& uproject_path,
                           const std::string& map_override,
                           const std::vector<std::string>& project_args,
                           int viewport_width,
                           int viewport_height,
                           ProjectBootstrapResult& out,
                           const std::string& module_dir_override,
                           const std::vector<std::string>& selected_modules) {
    out = ProjectBootstrapResult{};
    fs::path uproj = fs::absolute(uproject_path).lexically_normal();
    fs::path proj_dir = uproj.parent_path();

    FString txt;
    if (!FFileHelper::LoadFileToString(txt, uproj.string().c_str())) {
        out.error = "Cannot open " + uproj.string();
        return false;
    }
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) || !root) {
        out.error = "Invalid JSON in " + uproj.string();
        return false;
    }

    FPaths::SetProjectDir(FString(proj_dir.string()));
    ClearUIViewport();
    std::string cmdline;
    for (const auto& a : project_args) {
        if (!cmdline.empty()) cmdline.push_back(' ');
        cmdline += a;
    }
    FCommandLine::Set(cmdline.c_str());

    IniConfig cfg = ParseProjectIni(proj_dir);
    out.project_name = !cfg.project_name.empty() ? cfg.project_name : uproj.stem().string();

    // Auto-mount standalone packaged IoStore archive (Content/Content.utoc + Content.ucas) when present
    {
        std::error_code pak_ec;
        fs::path utoc_p = proj_dir / "Content" / "Content.utoc";
        if (fs::is_regular_file(utoc_p, pak_ec)) {
            PakVFS::Get().MountIoStore(utoc_p.string());
        }
    }

    // Resolve ABI-matching module binaries (auto-rebuilding out-of-tree into cache if stale/missing)
    const auto& mods = root->GetArrayField(TEXT("Modules"));
    auto isRuntimeMod = [](const std::string& mod_type) -> bool {
        return mod_type.empty() || mod_type == "Runtime" || mod_type == "RuntimeNoCommandlet" ||
               mod_type == "RuntimeAndProgram" || mod_type == "ClientOnly" ||
               mod_type == "ClientOnlyNoCommandlet" || mod_type == "ServerOnly";
    };

    std::vector<std::string> all_runtime_mods;
    for (int32 i = 0; i < mods.Num(); ++i) {
        if (!mods[i] || mods[i]->Type != EJson::Object) continue;
        auto mod_obj = mods[i]->AsObject();
        std::string mod_name = mod_obj->GetStringField(TEXT("Name")).Std();
        std::string mod_type = mod_obj->GetStringField(TEXT("Type")).Std();
        if (!mod_name.empty() && isRuntimeMod(mod_type)) {
            all_runtime_mods.push_back(std::move(mod_name));
        }
    }

    std::vector<std::string> modules_to_load = all_runtime_mods;
    std::vector<std::string> missing_caps;
    if (!selected_modules.empty()) {
        std::unordered_set<std::string> all_rt_set(all_runtime_mods.begin(), all_runtime_mods.end());
        for (const auto& req : selected_modules) {
            if (!all_rt_set.count(req)) {
                out.error = "Selected module '" + req + "' is not a declared runtime module in " + uproj.string();
                return false;
            }
        }
        std::error_code src_ec;
        if (fs::is_directory(proj_dir / "Source", src_ec)) {
            FProjectPreflightReport pf = PreflightProjectCompatibility(uproj.string());
            if (!pf.ok) {
                out.error = "Preflight failed: " + pf.error;
                return false;
            }
            missing_caps = pf.missing_capabilities;
            std::unordered_map<std::string, const FModulePreflightReport*> pf_by_name;
            for (const auto& m : pf.modules) pf_by_name[m.name] = &m;

            std::unordered_set<std::string> closure_set;
            std::vector<std::string> work;
            for (const auto& req : selected_modules) {
                auto it = pf_by_name.find(req);
                if (it == pf_by_name.end() || !it->second->is_runtime || !it->second->compatible) {
                    out.error = "Selected module '" + req + "' is blocked by preflight (" +
                                ((it != pf_by_name.end()) ? it->second->status : std::string("unknown")) + ")";
                    return false;
                }
                if (closure_set.insert(req).second) work.push_back(req);
            }
            for (size_t wi = 0; wi < work.size(); ++wi) {
                auto it = pf_by_name.find(work[wi]);
                if (it == pf_by_name.end()) continue;
                for (const auto& dep : it->second->project_dependencies) {
                    auto dit = pf_by_name.find(dep);
                    if (dit == pf_by_name.end() || !dit->second->is_runtime) continue;
                    if (!dit->second->compatible) {
                        out.error = "Selected module closure depends on blocked module '" + dep + "'";
                        return false;
                    }
                    if (closure_set.insert(dep).second) work.push_back(dep);
                }
            }
            // Order selected closure using preflight's topological buildable_dependency_closure
            modules_to_load.clear();
            for (const auto& bm : pf.buildable_dependency_closure) {
                if (closure_set.count(bm)) modules_to_load.push_back(bm);
            }
        } else {
            modules_to_load.clear();
            std::unordered_set<std::string> seen;
            for (const auto& req : selected_modules) {
                if (seen.insert(req).second) modules_to_load.push_back(req);
            }
        }
    } else {
        // Order full runtime modules topologically when sources exist so dependencies load before dependents
        std::error_code src_ec;
        if (all_runtime_mods.size() > 1u && fs::is_directory(proj_dir / "Source", src_ec)) {
            FProjectPreflightReport pf = PreflightProjectCompatibility(uproj.string());
            if (pf.ok && pf.project_complete && pf.buildable_dependency_closure.size() == all_runtime_mods.size()) {
                modules_to_load = pf.buildable_dependency_closure;
            }
        }
    }

    std::string mod_resolve_err;
    std::string resolved_mod_dir = ResolveOrBuildProjectModules(
        uproj.string(), module_dir_override, &mod_resolve_err, nullptr, nullptr,
        selected_modules.empty() ? std::vector<std::string>{} : modules_to_load);
    if (!mod_resolve_err.empty()) {
        out.error = mod_resolve_err;
        return false;
    }
    const std::string expected_abi = ComputeEngineAbiSignature();

    // When loading multiple interdependent modules, stage all binaries together under canonical filenames
    // in a unique per-session shadow directory so @loader_path / $ORIGIN / DLL search resolves every
    // inter-module dependency to the single loaded shadow image (never duplicating static state!).
    fs::path session_shadow_dir;
    fs::path module_bin_dir = !resolved_mod_dir.empty()
        ? fs::absolute(resolved_mod_dir).lexically_normal()
        : (proj_dir / "Binaries" / "Ooo");
    if (modules_to_load.size() > 1u) {
        std::error_code sh_ec;
        const std::string session_tag = "session_" + Uuid7::New().ToString();
#ifdef _WIN32
        session_shadow_dir = module_bin_dir / ".ooo_shadow" / session_tag;
        fs::create_directories(session_shadow_dir, sh_ec);
        if (sh_ec) {
            sh_ec.clear();
            session_shadow_dir = fs::temp_directory_path(sh_ec) / "ooo_hotreload" / session_tag;
            sh_ec.clear();
            fs::create_directories(session_shadow_dir, sh_ec);
        }
#else
        session_shadow_dir = fs::temp_directory_path(sh_ec) / "ooo_hotreload" / session_tag;
        sh_ec.clear();
        fs::create_directories(session_shadow_dir, sh_ec);
#endif
        for (const auto& mod_name : modules_to_load) {
#if defined(__APPLE__)
            fs::path src_lib = module_bin_dir / ("lib" + mod_name + ".dylib");
#elif defined(_WIN32)
            fs::path src_lib = module_bin_dir / (mod_name + ".dll");
#else
            fs::path src_lib = module_bin_dir / ("lib" + mod_name + ".so");
#endif
            std::error_code cp_ec;
            fs::path dst_lib = session_shadow_dir / src_lib.filename();
            fs::copy_file(src_lib, dst_lib, fs::copy_options::overwrite_existing, cp_ec);
            if (cp_ec) {
                out.error = "Failed to stage module '" + mod_name + "' (" + src_lib.string() + "): " + cp_ec.message();
                return false;
            }
#ifdef _WIN32
            fs::path src_pdb = src_lib;
            src_pdb.replace_extension(".pdb");
            if (fs::is_regular_file(src_pdb, cp_ec)) {
                fs::path dst_pdb = dst_lib;
                dst_pdb.replace_extension(".pdb");
                std::error_code pdb_ec;
                fs::copy_file(src_pdb, dst_pdb, fs::copy_options::overwrite_existing, pdb_ec);
            }
#endif
        }
    }

    // Load target runtime project module shared libraries in topological dependency order
    for (const auto& mod_name : modules_to_load) {
#if defined(__APPLE__)
        fs::path lib_path = module_bin_dir / ("lib" + mod_name + ".dylib");
#elif defined(_WIN32)
        fs::path lib_path = module_bin_dir / (mod_name + ".dll");
#else
        fs::path lib_path = module_bin_dir / ("lib" + mod_name + ".so");
#endif
        using CreateFn = IModuleInterface* (*)();
        using AbiSigFn = const char* (*)();
#ifdef _WIN32
        fs::path shadow_path;
        std::string load_err;
        HMODULE h = CopyDllAndPdbToShadowAndLoad(lib_path, shadow_path, load_err, session_shadow_dir);
        if (!h) {
            out.error = "Failed to load module " + lib_path.string() + ": " + load_err;
            return false;
        }
        auto abi_fn = reinterpret_cast<AbiSigFn>(GetProcAddress(h, "ooo_module_abi_signature"));
        if (!abi_fn) {
            FreeLibrary(h);
            out.error = "Module '" + mod_name + "' (" + lib_path.string() +
                        ") does not export required ooo_module_abi_signature symbol (stale or incompatible binary)";
            return false;
        }
        const char* got = abi_fn();
        if (!got || expected_abi != got) {
            std::string got_str = got ? std::string(got) : std::string("<null>");
            FreeLibrary(h);
            out.error = "ABI signature mismatch in module '" + mod_name + "' (" + lib_path.string() +
                        "): expected " + expected_abi + ", exported " + got_str;
            return false;
        }
        if (auto fn = reinterpret_cast<CreateFn>(GetProcAddress(h, "ooo_create_primary_module"))) {
            if (IModuleInterface* mi = fn()) mi->StartupModule();
        }
#else
        fs::path shadow_path;
        std::string load_err;
        void* h = CopySharedLibToShadowAndLoad(lib_path, RTLD_NOW | RTLD_GLOBAL, shadow_path, load_err, session_shadow_dir);
        if (!h) {
            out.error = "Failed to load module " + lib_path.string() + ": " + load_err;
            return false;
        }
        auto abi_fn = reinterpret_cast<AbiSigFn>(dlsym(h, "ooo_module_abi_signature"));
        if (!abi_fn) {
            dlclose(h);
            out.error = "Module '" + mod_name + "' (" + lib_path.string() +
                        ") does not export required ooo_module_abi_signature symbol (stale or incompatible binary)";
            return false;
        }
        const char* got = abi_fn();
        if (!got || expected_abi != got) {
            std::string got_str = got ? std::string(got) : std::string("<null>");
            dlclose(h);
            out.error = "ABI signature mismatch in module '" + mod_name + "' (" + lib_path.string() +
                        "): expected " + expected_abi + ", exported " + got_str;
            return false;
        }
        if (auto fn = reinterpret_cast<CreateFn>(dlsym(h, "ooo_create_primary_module"))) {
            if (IModuleInterface* mi = fn()) mi->StartupModule();
        }
#endif
    }

    // Record exact loaded vs excluded runtime module state (Issue #87)
    out.loaded_modules = modules_to_load;
    {
        std::unordered_set<std::string> loaded_set(modules_to_load.begin(), modules_to_load.end());
        out.excluded_modules.clear();
        for (const auto& m : all_runtime_mods) {
            if (!loaded_set.count(m)) out.excluded_modules.push_back(m);
        }
        std::sort(out.excluded_modules.begin(), out.excluded_modules.end());
        out.partial_load = !out.excluded_modules.empty();
        out.project_complete = !out.partial_load && missing_caps.empty();
        out.missing_capabilities = std::move(missing_caps);
    }

    if (!GEngine) {
        GEngine = NewObject<UEngine>();
        GEngine->AddToRoot();
    }
    UWorld* world = NewObject<UWorld>(nullptr, FName(out.project_name.c_str()));
    out.world = world;
    RegisterStandardK2Natives(VioScriptVM::Get(), world);

    // 1. Instantiate GameInstance (and attach Blueprint runtime when GameInstanceClass is a Blueprint like BP_GI)
    UGameInstance* gi = nullptr;
    ParsedBlueprintInfo gi_bp;
    if (UClass* gi_class = ResolveClassOrBlueprint(cfg.game_instance_class, &gi_bp)) {
        gi = Cast<UGameInstance>(gi_class->CreateInstance());
        if (gi) gi->OuterPrivate = world;
    }
    if (!gi) gi = NewObject<UGameInstance>(world, TEXT("DefaultGameInstance"));
    world->GameInstancePrivate = gi;
    if (!gi_bp.blueprint_disk_path.empty()) {
        AttachBlueprintAssetToObject(gi, gi_bp.blueprint_disk_path);
    }
    gi->Init();

    // 2. Resolve GlobalDefaultGameMode (native script class or Blueprint -> native parent; graceful fallback for Blueprint-only projects)
    ParsedBlueprintInfo gm_bp;
    UClass* gm_class = ResolveClassOrBlueprint(cfg.global_default_game_mode, &gm_bp);
    if (!gm_class) {
        std::string excluded_owner;
        if (out.partial_load && cfg.global_default_game_mode.rfind("/Script/", 0) == 0) {
            const size_t dot_pos = cfg.global_default_game_mode.find('.', 8);
            const std::string gm_mod = (dot_pos != std::string::npos)
                ? cfg.global_default_game_mode.substr(8, dot_pos - 8)
                : std::string();
            for (const auto& em : out.excluded_modules) {
                if (em == gm_mod) { excluded_owner = em; break; }
            }
        }
        if (!excluded_owner.empty()) {
            Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Warning,
                "Partial project load: GlobalDefaultGameMode '" + cfg.global_default_game_mode +
                "' belongs to excluded module '" + excluded_owner +
                "'; falling back to AGameModeBase while project_complete=false");
        } else {
            Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Display,
                "GlobalDefaultGameMode '" + cfg.global_default_game_mode +
                "' resolved to Blueprint-only fallback AGameModeBase");
        }
        gm_class = AGameModeBase::StaticClass();
    }
    AGameModeBase* gm = Cast<AGameModeBase>(world->SpawnActorByClass(gm_class));
    if (!gm) {
        out.error = "Failed to spawn GameMode: " + gm_class->ScriptPath.Std();
        return false;
    }
    if (UClass* c = ResolveClassOrBlueprint(gm_bp.player_controller_class_path)) gm->PlayerControllerClass = c;
    if (UClass* c = ResolveClassOrBlueprint(gm_bp.hud_class_path)) gm->HUDClass = c;
    if (UClass* c = ResolveClassOrBlueprint(gm_bp.default_pawn_class_path)) gm->DefaultPawnClass = c;
    if (UClass* c = ResolveClassOrBlueprint(gm_bp.game_state_class_path)) gm->GameStateClass = c;
    if (UClass* c = ResolveClassOrBlueprint(gm_bp.player_state_class_path)) gm->PlayerStateClass = c;
    world->AuthorityGameMode = gm;
    out.game_mode = gm;
    out.game_mode_path = gm_class->ScriptPath.Std();
    if (!gm_bp.blueprint_disk_path.empty() && !gm_bp.function_names.empty()) {
        AttachBlueprintRuntimeToActor(gm, gm_bp.blueprint_disk_path);
    }

    // 3. Spawn GameState, PlayerController, PlayerState, and HUD
    UClass* gs_class = gm->GameStateClass ? gm->GameStateClass : AGameStateBase::StaticClass();
    world->GameStatePrivate = Cast<AGameStateBase>(world->SpawnActorByClass(gs_class));

    UClass* pc_class = gm->PlayerControllerClass ? gm->PlayerControllerClass : APlayerController::StaticClass();
    APlayerController* pc = Cast<APlayerController>(world->SpawnActorByClass(pc_class));
    if (!pc) pc = world->SpawnActor<APlayerController>();
    pc->ViewportWidth = viewport_width;
    pc->ViewportHeight = viewport_height;
    world->FirstPlayerController = pc;
    out.player_controller = pc;
    if (gm_bp.player_controller_class_path.rfind("/Game/", 0) == 0) {
        ParsedBlueprintInfo pc_bp;
        if (InspectBlueprintAsset(gm_bp.player_controller_class_path, pc_bp) &&
            !pc_bp.blueprint_disk_path.empty() && !pc_bp.function_names.empty()) {
            AttachBlueprintRuntimeToActor(pc, pc_bp.blueprint_disk_path);
        }
    }

    UClass* ps_class = gm->PlayerStateClass ? gm->PlayerStateClass : APlayerState::StaticClass();
    APlayerState* ps = Cast<APlayerState>(world->SpawnActorByClass(ps_class));
    if (!ps) ps = world->SpawnActor<APlayerState>();
    pc->PlayerState = ps;

    if (gm->HUDClass) {
        AHUD* hud = Cast<AHUD>(world->SpawnActorByClass(gm->HUDClass));
        if (hud) {
            hud->PlayerOwner = pc;
            hud->Canvas = NewObject<UCanvas>(hud);
            hud->Canvas->SizeX = viewport_width;
            hud->Canvas->SizeY = viewport_height;
            pc->MyHUD = hud;
            out.hud = hud;
        }
    }

    // 4. Load target .umap level if one exists on disk
    std::string target_map = !map_override.empty()
        ? map_override
        : (!cfg.game_default_map.empty() ? cfg.game_default_map : cfg.editor_startup_map);
    std::string map_disk = ResolveMapDiskPath(target_map);
    bool loaded_umap = false;
    if (!map_disk.empty()) {
        out.map_result = LoadLevelIntoWorld(world, map_disk);
        if (out.map_result.ok) {
            loaded_umap = true;
            out.loaded_map_path = map_disk;
            // Honor map WorldSettings::DefaultGameMode override (e.g., MainMenu.umap -> BP_MainMenuGM)
            if (!out.map_result.world_settings_game_mode.empty() &&
                out.map_result.world_settings_game_mode != cfg.global_default_game_mode) {
                ParsedBlueprintInfo ws_gm_bp;
                if (UClass* ws_gm_cls = ResolveClassOrBlueprint(out.map_result.world_settings_game_mode, &ws_gm_bp)) {
                    if (auto* ws_gm = Cast<AGameModeBase>(world->SpawnActorByClass(ws_gm_cls))) {
                        // Retire replaced default GameMode so its Blueprint BeginPlay does not fire on this map
                        if (gm && gm != ws_gm) {
                            gm->bHidden = true;
                            world->Actors.Remove(gm);
                        }
                        gm = ws_gm;
                        gm_bp = ws_gm_bp;
                        world->AuthorityGameMode = gm;
                        out.game_mode = gm;
                        out.game_mode_path = ws_gm_cls->ScriptPath.Std();
                        if (!gm_bp.blueprint_disk_path.empty() && !gm_bp.function_names.empty()) {
                            AttachBlueprintRuntimeToActor(gm, gm_bp.blueprint_disk_path);
                        }
                    }
                } else if (!ws_gm_bp.blueprint_disk_path.empty() && !ws_gm_bp.function_names.empty()) {
                    AttachBlueprintRuntimeToActor(gm, ws_gm_bp.blueprint_disk_path);
                }
            }
        } else {
            Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Warning,
                "Failed to load map " + map_disk + ": " + out.map_result.error);
        }
    }

    // 5. Spawn DefaultPawn & chase camera if a .umap with PlayerStart was loaded
    if (loaded_umap && out.map_result.has_player_start) {
        const FVector start_loc = out.map_result.player_start_location;
        const FRotator start_rot = out.map_result.player_start_rotation;

        if (gm->DefaultPawnClass) {
            APawn* pawn = Cast<APawn>(world->SpawnActorByClass(gm->DefaultPawnClass));
            if (pawn) {
                pawn->SetActorLocationAndRotation(start_loc, start_rot);
                if (auto* ch = Cast<ACharacter>(pawn)) {
                    if (ch->GetMesh() && !ch->GetMesh()->GetSkeletalMeshAsset() &&
                        gm_bp.default_pawn_class_path.rfind("/Game/", 0) == 0) {
                        ParsedBlueprintInfo pawn_bp;
                        if (InspectBlueprintAsset(gm_bp.default_pawn_class_path, pawn_bp)) {
                            for (const auto& [tname, tpl] : pawn_bp.component_templates) {
                                if (!tpl.skeletal_mesh_path.empty()) {
                                    if (auto* sk = LoadObject<USkeletalMesh>(nullptr, tpl.skeletal_mesh_path.c_str())) {
                                        ch->GetMesh()->SetSkeletalMesh(sk);
                                        FVector rel_loc = tpl.has_location ? tpl.location : FVector(0.0, 0.0, -88.0);
                                        FRotator rel_rot = tpl.has_rotation ? tpl.rotation : FRotator(0.0, -90.0, 0.0);
                                        ch->GetMesh()->SetRelativeLocation(rel_loc);
                                        ch->GetMesh()->SetRelativeRotation(rel_rot);
                                        if (tpl.has_scale) ch->GetMesh()->SetRelativeScale3D(tpl.scale);
                                        ch->GetMesh()->RegisterComponent();
                                        ch->GetMesh()->UpdateBounds();
                                        if (!tpl.anim_class_path.empty()) {
                                            if (!BindAnimBlueprintToCharacter(ch, tpl.anim_class_path)) {
                                                std::string idle_seq_path;
                                                if (InspectAnimBlueprintIdleSequence(tpl.anim_class_path, idle_seq_path)) {
                                                    if (auto* idle_seq = LoadObject<UAnimSequence>(nullptr, idle_seq_path.c_str())) {
                                                        if (!idle_seq->BoneTracks.IsEmpty()) {
                                                            auto* anim_inst = NewObject<UAnimInstance>(ch->GetMesh(), FName(TEXT("AnimBPInstance")));
                                                            anim_inst->OwningComponent = ch->GetMesh();
                                                            anim_inst->StateMachine = NewObject<UAnimStateMachine>(anim_inst, FName(TEXT("LocomotionSM")));
                                                            auto idle_id = anim_inst->StateMachine->AddState(FName(TEXT("Idle")), idle_seq, 1.0f, true);
                                                            anim_inst->StateMachine->SetInitialState(idle_id);
                                                            ch->GetMesh()->AnimScriptInstance = anim_inst;
                                                            ch->GetMesh()->bPlaying = true;
                                                            ch->GetMesh()->TickAnimation(0.0f);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                pc->Possess(pawn);
                pc->ControlRotation = FRotator(0.0, start_rot.Yaw, 0.0);
                pawn->PostInitializeComponents();
                pawn->BeginPlay();

                // Bind Enhanced Input Mapping Context (from PC/Pawn Blueprint or Content/*/Input/IMC_*.uasset)
                // and invoke native SetupPlayerInputComponent / SetupInputComponent!
                {
                    UEnhancedInputComponent* eic = pawn->FindComponentByClass<UEnhancedInputComponent>();
                    if (!eic) {
                        eic = NewObject<UEnhancedInputComponent>(pawn, FName(TEXT("EnhancedInputComponent")));
                        eic->RegisterComponent();
                    }
                    if (ULocalPlayer* lp = pc->GetLocalPlayer()) {
                        if (auto* eis = lp->GetSubsystem<UEnhancedInputLocalPlayerSubsystem>()) {
                            auto tryLoadImcFromAsset = [&](const std::string& bp_path) {
                                if (bp_path.empty()) return;
                                std::unordered_map<std::string, FReflectedPropValue> props;
                                if (ExtractUAssetObjectProperties(bp_path, props)) {
                                    for (const auto& [k, v] : props) {
                                        if (v.kind == EReflectedValueKind::ObjectPath &&
                                            v.str_val.find("IMC_") != std::string::npos) {
                                            if (auto* imc = LoadObject<UInputMappingContext>(nullptr, v.str_val.c_str())) {
                                                eis->AddMappingContext(imc, 0);
                                            }
                                        }
                                    }
                                }
                            };
                            tryLoadImcFromAsset(gm_bp.player_controller_class_path);
                            tryLoadImcFromAsset(gm_bp.default_pawn_class_path);
                            // Also discover any IMC_PlayerDefault.uasset in project Content if none loaded yet
                            if (eis->ActiveContexts.IsEmpty()) {
                                std::error_code iec;
                                fs::path cdir(FPaths::ProjectContentDir().Std());
                                if (fs::is_directory(cdir, iec)) {
                                    for (const auto& de : fs::recursive_directory_iterator(cdir, iec)) {
                                        if (!de.is_regular_file()) continue;
                                        std::string fn = de.path().filename().string();
                                        if (fn == "IMC_PlayerDefault.uasset" || fn == "IMC_BaseInput.uasset") {
                                            fs::path rel = fs::relative(de.path(), cdir, iec);
                                            std::string pkg = "/Game/" + rel.replace_extension("").generic_string();
                                            if (auto* imc = LoadObject<UInputMappingContext>(nullptr, pkg.c_str())) {
                                                eis->AddMappingContext(imc, 0);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Only call SetupPlayerInputComponent when any required PlayerConfig UPROPERTY is non-null
                    bool can_setup_input = true;
                    if (const FProperty* pcfg = pawn->GetClass()->FindPropertyByName(FName(TEXT("PlayerConfig")))) {
                        (void)pcfg;
                        // Verify via reflected getter or CDO presence; if PlayerConfig was populated it won't abort
                        std::unordered_map<std::string, FReflectedPropValue> pchk;
                        if (gm_bp.default_pawn_class_path.rfind("/Game/", 0) == 0 &&
                            ExtractUAssetObjectProperties(gm_bp.default_pawn_class_path, pchk)) {
                            auto it = pchk.find("PlayerConfig");
                            if (it == pchk.end() || it->second.str_val.empty()) can_setup_input = false;
                        } else {
                            can_setup_input = false;
                        }
                    }
                    if (can_setup_input) {
                        pawn->SetupPlayerInputComponent(eic);
                    }
                    if (!pc->InputComponent) {
                        auto* pc_eic = NewObject<UEnhancedInputComponent>(pc, FName(TEXT("PCInputComponent")));
                        pc_eic->RegisterComponent();
                        pc->InputComponent = pc_eic;
                    }
                    pc->SetupInputComponent();
                }
                if (gm_bp.default_pawn_class_path.rfind("/Game/", 0) == 0) {
                    ParsedBlueprintInfo p_bp;
                    if (InspectBlueprintAsset(gm_bp.default_pawn_class_path, p_bp) &&
                        !p_bp.blueprint_disk_path.empty() && !p_bp.function_names.empty()) {
                        AttachBlueprintRuntimeToActor(pawn, p_bp.blueprint_disk_path);
                    }
                }
                out.player_pawn = pawn;
            }
        }

        if (!pc->GetViewTarget()) {
            ACameraActor* cam = world->SpawnActor<ACameraActor>();
            const FVector fwd = FRotator(0.0, start_rot.Yaw, 0.0).Vector().GetSafeNormal();
            cam->SetActorLocation(start_loc - fwd * 360.0 + FVector(0.0, 0.0, 160.0));
            cam->SetActorRotation(FRotator(-12.0, start_rot.Yaw, 0.0));
            pc->SetViewTarget(cam);
            out.main_camera = cam;
        }
    } else if (loaded_umap && out.map_result.actors_spawned > 0 && !pc->GetViewTarget()) {
        ACameraActor* cam = world->SpawnActor<ACameraActor>();
        FBox focused_bounds;
        for (USceneComponent* sc : world->SceneComponents) {
            auto* pc_comp = Cast<UPrimitiveComponent>(sc);
            if (!pc_comp || !pc_comp->bBoundsValid) continue;
            const FBox b = pc_comp->Bounds.GetBox();
            if (!b.IsValid) continue;
            const FVector bext = b.GetExtent();
            if (std::max(bext.X, bext.Y) > 15000.0) continue; // skip huge backdrop/ocean planes
            focused_bounds += b;
        }
        const FBox& use_bounds = focused_bounds.IsValid ? focused_bounds : out.map_result.world_bounds;
        FVector center = use_bounds.IsValid ? use_bounds.GetCenter() : FVector::ZeroVector;
        FVector ext = use_bounds.IsValid ? use_bounds.GetExtent() : FVector(1000.0);
        double dist = std::clamp(ext.Size() * 0.85, 800.0, 6000.0);
        FVector eye = center + FVector(-dist, dist * 0.6, dist * 0.45);
        FVector dir = (center - eye).GetSafeNormal();
        cam->SetActorLocationAndRotation(eye, dir.Rotation());
        pc->SetViewTarget(cam);
        out.main_camera = cam;
    }

    // 6. Standard GameMode + PlayerController startup sequence + Blueprint BeginPlay lifecycle
    FString init_err;
    gm->InitGame(FString(target_map), FString(cmdline), init_err);
    gm->StartPlay();
    pc->BeginPlay();
    if (out.hud) {
        out.hud->PostInitializeComponents();
        out.hud->BeginPlay();
    }

    // Execute Blueprint ReceiveBeginPlay across GameMode, PlayerController, Pawn, and map-placed Blueprint actors
    TickWorldBlueprintRuntimes(world, 0.016f);

    // If a Blueprint-procedural map generated dynamic island geometry or queued latent spawner actions,
    // build NavMesh over the dynamic geometry and advance a brief warm-up so async spawners populate cleanly.
    {
        FBox dyn_bounds;
        for (USceneComponent* sc : world->SceneComponents) {
            if (auto* dm = Cast<UVioDynamicMeshComponent>(sc); dm && dm->bBoundsValid && !dm->Positions.IsEmpty()) {
                dyn_bounds += dm->Bounds.GetBox();
            }
        }
        if (dyn_bounds.IsValid) {
            if (auto* nav = UNavigationSystemV1::GetCurrent(world)) {
                FNavMeshConfig ncfg{};
                ncfg.BoundsMin = dyn_bounds.Min - FVector(200.0, 200.0, 200.0);
                ncfg.BoundsMax = dyn_bounds.Max + FVector(200.0, 200.0, 400.0);
                ncfg.CellSize = 150.0;
                nav->BuildNavMesh(world, ncfg);
            }
            for (int wstep = 0; wstep < 10; ++wstep) {
                world->Tick(0.05f);
            }
            // Frame auto-created overview camera cleanly above dynamic island center so ocean + island + props are visible
            if (out.main_camera && !out.player_pawn) {
                const FVector c = dyn_bounds.GetCenter();
                const double rad = std::clamp(dyn_bounds.GetExtent().Size2D(), 900.0, 3200.0);
                const FVector eye = c + FVector(-rad * 0.95, -rad * 0.95, rad * 0.92);
                const FVector dir = (c - eye).GetSafeNormal();
                out.main_camera->SetActorLocationAndRotation(eye, dir.Rotation());
            }
        }
    }

    if (!out.main_camera) {
        if (auto* ca = Cast<ACameraActor>(pc->GetViewTarget())) {
            out.main_camera = ca;
        }
    }

    PurgeAllMallocZones();
    out.ok = true;
    return true;
}

bool ConfigureAndStartHostNetDriver(UWorld* world,
                                    const RunOptions& opts,
                                    UVioNetDriver*& out_driver,
                                    std::string& out_mode,
                                    std::string& out_error) {
    out_driver = nullptr;
    out_mode = "standalone";
    out_error.clear();

    if (!opts.dedicated_server && opts.connect_host.empty()) {
        return true;
    }

    if (!opts.allow_unapproved_dev_net && !VioNetCrypto::IsProductionTransportApproved()) {
        out_error = "Production transport is not externally approved (Issue #1). "
                    "Pass --allow-unapproved-dev-net only for isolated local development/testing.";
        return false;
    }

    if (opts.net_key_hex.size() != 64u) {
        out_error = "Valid non-zero 64-hex-char --net-key is required; plaintext UDP fallback is disabled.";
        return false;
    }
    uint8_t net_key[32]{};
    uint8_t non_zero = 0;
    auto hexVal = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = hexVal(opts.net_key_hex[i * 2]);
        const int lo = hexVal(opts.net_key_hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) {
            VioNetCrypto::WipeMemory(net_key, sizeof(net_key));
            out_error = "Malformed --net-key hex string; plaintext UDP fallback is disabled.";
            return false;
        }
        net_key[i] = static_cast<uint8_t>((hi << 4) | lo);
        non_zero |= net_key[i];
    }
    if (non_zero == 0) {
        VioNetCrypto::WipeMemory(net_key, sizeof(net_key));
        out_error = "All-zero --net-key is rejected; plaintext UDP fallback is disabled.";
        return false;
    }

    UVioNetDriver* drv = NewObject<UVioNetDriver>(world, TEXT("RunNetDriver"));
    drv->SetRequireProductionApprovedTransport(!opts.allow_unapproved_dev_net);
    drv->SetAllowInsecurePlaintextForDevelopment(false);
    const bool key_ok = drv->SetEncryptionKey(net_key);
    VioNetCrypto::WipeMemory(net_key, sizeof(net_key));
    if (!key_ok) {
        out_error = "Failed to install authenticated encryption key on UVioNetDriver.";
        return false;
    }

    if (opts.dedicated_server) {
        if (!drv->EnableMultiClientServer(opts.listen_port)) {
            drv->CloseUdp();
            out_error = "Failed to bind encrypted dedicated server UDP socket.";
            return false;
        }
        out_mode = "dedicated_server";
        out_driver = drv;
        return true;
    }

    if (opts.connect_port == 0u) {
        out_error = "Non-zero connect_port is required for UDP client connection.";
        return false;
    }
    if (!drv->BindUdp(0) || !drv->SetRemoteUdp(opts.connect_host, opts.connect_port)) {
        drv->CloseUdp();
        out_error = "Failed to bind/connect encrypted client UDP socket.";
        return false;
    }
    const std::string hello = "hello";
    drv->SendRpc(drv->DriverId, "__vio_hello",
                 std::vector<uint8_t>(hello.begin(), hello.end()), true);
    out_mode = "client";
    out_driver = drv;
    return true;
}

int RunProject(const RunOptions& opts) {
    FPlatformMisc::ResetExitRequest();

    if (opts.capture_rgba_stdout) {
        Telemetry::Get().SetLogToStderrOnly(true);
#ifdef _WIN32
        _setmode(_fileno(stdout), _O_BINARY);
#endif
    }
    if (opts.json_log) {
        if (!opts.json_log_path.empty()) Telemetry::Get().SetJsonLogPath(opts.json_log_path);
        else Telemetry::Get().SetJsonLogEnabled(true);
    }

    if (!opts.engine_root.empty()) FPaths::SetEngineDir(FString(opts.engine_root));

    // Boot Engine + Window + Metal 3 / DirectX 12 / CUDA Renderer
    if (!GEngine) {
        GEngine = NewObject<UEngine>();
        GEngine->AddToRoot();
    }
    PlatformWindow window;
    const int win_w = (opts.window_width > 0) ? opts.window_width : opts.width;
    const int win_h = (opts.window_height > 0) ? opts.window_height : opts.height;
    const bool fixed_render_res = (opts.window_width > 0 || opts.window_height > 0);
    std::string win_title = fs::path(opts.uproject_path).stem().string();
    if (!window.Create(win_title, win_w, win_h, opts.headless)) {
        Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Error, "Failed to create platform window");
        return 3;
    }

    Renderer renderer;
    bool rhi_ok = renderer.Initialize(opts.width, opts.height, opts.headless, window.GetNativeHandle(), opts.rhi_backend);
    if (!rhi_ok) {
        Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Warning,
            "GPU RHI unavailable in current environment; continuing simulation without GPU frame output");
    }

    ProjectBootstrapResult boot;
    if (!BootstrapProjectWorld(opts.uproject_path, opts.map_override, opts.project_args,
                               opts.width, opts.height, boot, opts.module_dir_override)) {
        Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Error, boot.error);
        renderer.Shutdown();
        window.Destroy();
        return 4;
    }

    for (const auto& [k, v] : opts.cvar_overrides) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(k.c_str())) {
            if (v == "True" || v == "true") cv->Set(1, ECVF_SetByCode);
            else if (v == "False" || v == "false") cv->Set(0, ECVF_SetByCode);
            else cv->Set(v.c_str(), ECVF_SetByCode);
            Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Display, "CVar override: " + k + "=" + v);
        } else {
            Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Warning, "Unknown CVar override: " + k);
        }
    }

    UWorld* world = boot.world;
    APlayerController* pc = boot.player_controller;
    AHUD* hud = boot.hud;

    UVioNetDriver* net_drv = nullptr;
    FVioAuthoritativeMovementSession auth_move;
    FVioAuthoritativeCombatSession auth_combat;
    std::string net_mode = "standalone";
    std::string net_err;
    if (!ConfigureAndStartHostNetDriver(world, opts, net_drv, net_mode, net_err)) {
        Telemetry::Get().EmitLog("LogOooNet", LogSeverity::Error,
                                 "Refusing UDP networking startup: " + net_err);
        renderer.Shutdown();
        window.Destroy();
        return 1;
    }
    if (net_drv) {
        if (auto* ch = Cast<ACharacter>(boot.player_pawn)) {
            auth_move.BindCharacter(ch->ObjectId, ch);
            auto* asc = ch->FindComponentByClass<UAbilitySystemComponent>();
            auth_combat.RegisterCombatant(ch->ObjectId, ch, asc, 100.0f, 100.0f);
        }
    }

    Telemetry::Get().EmitEvent("session_start",
        "{\"project\":\"" + Telemetry::EscapeJson(boot.project_name) +
        "\",\"game_mode\":\"" + Telemetry::EscapeJson(boot.game_mode_path) +
        "\",\"map\":\"" + Telemetry::EscapeJson(boot.loaded_map_path) +
        "\",\"headless\":" + (opts.headless ? "true" : "false") +
        ",\"net_mode\":\"" + net_mode +
        "\",\"bound_port\":" + std::to_string(net_drv ? net_drv->GetBoundUdpPort() : 0) +
        ",\"rhi\":\"" + Telemetry::EscapeJson(rhi_ok ? renderer.Device()->DeviceName() : "none") + "\"}");

    if (!opts.headless) {
        AudioEngine::Get().StartOutputDevice();
    }

    // Optional JSON cinematic camera path (Catmull-Rom smooth flythrough)
    struct CamKeyframe {
        double t = 0.0;
        double x = 0.0, y = 0.0, z = 0.0;
        double pitch = 0.0, yaw = 0.0, roll = 0.0;
        double fov = 65.0;
    };
    std::vector<CamKeyframe> cam_kfs;
    if (!opts.camera_path_json.empty()) {
        std::ifstream cf(opts.camera_path_json);
        if (cf) {
            std::ostringstream css;
            css << cf.rdbuf();
            TArray<TSharedPtr<FJsonValue>> jarr;
            if (FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(css.str())), jarr)) {
                for (int32 i = 0; i < jarr.Num(); ++i) {
                    const auto& obj = jarr[i]->AsObject();
                    if (!obj.IsValid()) continue;
                    CamKeyframe k;
                    obj->TryGetNumberField(TEXT("t"), k.t);
                    obj->TryGetNumberField(TEXT("x"), k.x);
                    obj->TryGetNumberField(TEXT("y"), k.y);
                    obj->TryGetNumberField(TEXT("z"), k.z);
                    obj->TryGetNumberField(TEXT("pitch"), k.pitch);
                    obj->TryGetNumberField(TEXT("yaw"), k.yaw);
                    obj->TryGetNumberField(TEXT("roll"), k.roll);
                    obj->TryGetNumberField(TEXT("fov"), k.fov);
                    cam_kfs.push_back(k);
                }
                // Unwrap yaw continuously across keyframes to prevent 180-deg spins
                for (size_t i = 1; i < cam_kfs.size(); ++i) {
                    while (cam_kfs[i].yaw - cam_kfs[i - 1].yaw > 180.0) cam_kfs[i].yaw -= 360.0;
                    while (cam_kfs[i].yaw - cam_kfs[i - 1].yaw < -180.0) cam_kfs[i].yaw += 360.0;
                }
                std::sort(cam_kfs.begin(), cam_kfs.end(),
                          [](const CamKeyframe& a, const CamKeyframe& b) { return a.t < b.t; });
                Telemetry::Get().EmitLog("LogOooHost", LogSeverity::Display,
                    "Loaded camera path with " + std::to_string(cam_kfs.size()) + " keyframes from " + opts.camera_path_json);
            }
        }
    }
    auto evalCameraPath = [&](double t_sec) {
        if (cam_kfs.size() < 2u) return;
        const double t0 = cam_kfs.front().t;
        const double dur = std::max(1e-4, cam_kfs.back().t - t0);
        double tc = t0 + std::fmod(std::max(0.0, t_sec), dur);
        size_t i1 = 1;
        while (i1 + 1 < cam_kfs.size() && cam_kfs[i1].t < tc) ++i1;
        const size_t i0 = i1 - 1;
        const size_t im = (i0 > 0) ? (i0 - 1) : i0;
        const size_t i2 = (i1 + 1 < cam_kfs.size()) ? (i1 + 1) : i1;
        const double span = std::max(1e-6, cam_kfs[i1].t - cam_kfs[i0].t);
        const double u = std::clamp((tc - cam_kfs[i0].t) / span, 0.0, 1.0);
        const double u2 = u * u, u3 = u2 * u;
        auto cr = [&](double p0, double p1, double p2, double p3) {
            return 0.5 * ((2.0 * p1) + (-p0 + p2) * u +
                          (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 +
                          (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
        };
        const auto& a = cam_kfs[im];
        const auto& b = cam_kfs[i0];
        const auto& c = cam_kfs[i1];
        const auto& d = cam_kfs[i2];
        ACameraActor* target_cam = boot.main_camera;
        if (!target_cam) target_cam = Cast<ACameraActor>(pc->GetViewTarget());
        if (!target_cam) {
            target_cam = world->SpawnActor<ACameraActor>();
            pc->SetViewTarget(target_cam);
            boot.main_camera = target_cam;
        }
        target_cam->SetActorLocationAndRotation(
            FVector(cr(a.x, b.x, c.x, d.x), cr(a.y, b.y, c.y, d.y), cr(a.z, b.z, c.z, d.z)),
            FRotator(cr(a.pitch, b.pitch, c.pitch, d.pitch),
                     cr(a.yaw, b.yaw, c.yaw, d.yaw),
                     cr(a.roll, b.roll, c.roll, d.roll)));
        if (target_cam->CameraComponent) {
            target_cam->CameraComponent->SetFieldOfView(static_cast<float>(cr(a.fov, b.fov, c.fov, d.fov)));
        }
    };

    // Main simulation + render loop
    const bool rts_overview_cam = (!opts.headless && boot.main_camera && !boot.player_pawn && cam_kfs.empty());
    FVector cam_target(0.0, 0.0, 100.0);
    double cam_radius = 2200.0;
    double cam_yaw = -2.35619449;
    double cam_pitch = 0.65;
    if (rts_overview_cam) {
        pc->bShowMouseCursor = true;
        const FVector init_eye = boot.main_camera->GetActorLocation();
        const FVector init_fwd = boot.main_camera->GetActorRotation().Vector();
        if (init_fwd.Z < -0.05) {
            const double t_hit = (100.0 - init_eye.Z) / init_fwd.Z;
            if (t_hit > 50.0 && t_hit < 20000.0) {
                cam_target = init_eye + init_fwd * t_hit;
            }
        }
        const FVector off = init_eye - cam_target;
        cam_radius = std::clamp(off.Size(), 700.0, 5200.0);
        cam_yaw = std::atan2(off.Y, off.X);
        cam_pitch = std::clamp(std::asin(std::clamp(off.Z / std::max(cam_radius, 1.0), -0.95, 0.95)), 0.25, 1.25);
    }

    uint64_t frame_idx = 0;
    const double loop_start_s = FPlatformTime::Seconds();
    double last_time = loop_start_s;
    std::vector<uint8_t> capture_rgba;
    while (!FPlatformMisc::IsExitRequested() && !window.ShouldClose()) {
        if (opts.max_frames > 0 && static_cast<int>(frame_idx) >= opts.max_frames) break;
        if (opts.max_duration_s > 0.0 && (FPlatformTime::Seconds() - loop_start_s) >= opts.max_duration_s) break;

        window.PumpEvents(pc);

        if (!fixed_render_res && !opts.headless && rhi_ok &&
            (window.Width() != renderer.Width() || window.Height() != renderer.Height()) &&
            window.Width() > 0 && window.Height() > 0) {
            renderer.Resize(window.Width(), window.Height());
            if (hud && hud->Canvas) {
                hud->Canvas->SizeX = window.Width();
                hud->Canvas->SizeY = window.Height();
            }
        }

        double now = FPlatformTime::Seconds();
        double dt = (opts.fixed_dt > 0.0) ? opts.fixed_dt : FMath::Clamp(now - last_time, 1e-4, 0.05);
        last_time = now;

        if (rts_overview_cam) {
            const double fwd_in = ((pc->IsInputKeyDown(EKeys::W) || pc->IsInputKeyDown(EKeys::Up)) ? 1.0 : 0.0)
                                - ((pc->IsInputKeyDown(EKeys::S) || pc->IsInputKeyDown(EKeys::Down)) ? 1.0 : 0.0);
            const double right_in = ((pc->IsInputKeyDown(EKeys::D) || pc->IsInputKeyDown(EKeys::Right)) ? 1.0 : 0.0)
                                  - ((pc->IsInputKeyDown(EKeys::A) || pc->IsInputKeyDown(EKeys::Left)) ? 1.0 : 0.0);
            const double spin_in = (pc->IsInputKeyDown(EKeys::E) ? 1.0 : 0.0)
                                 - (pc->IsInputKeyDown(EKeys::Q) ? 1.0 : 0.0);
            const double zoom_key = (pc->IsInputKeyDown(EKeys::Equals) ? 1.0 : 0.0)
                                  - (pc->IsInputKeyDown(EKeys::Hyphen) ? 1.0 : 0.0);

            cam_yaw += spin_in * 1.05 * dt;
            if (pc->IsInputKeyDown(EKeys::MouseScrollUp)) cam_radius *= 0.92;
            if (pc->IsInputKeyDown(EKeys::MouseScrollDown)) cam_radius *= 1.08;
            if (std::abs(zoom_key) > 0.0) cam_radius *= (1.0 - zoom_key * 0.45 * dt);
            cam_radius = std::clamp(cam_radius, 750.0, 4800.0);
            cam_pitch = 0.42 + 0.34 * ((cam_radius - 750.0) / (4800.0 - 750.0));

            const FVector fwd_vec(-std::cos(cam_yaw), -std::sin(cam_yaw), 0.0);
            const FVector right_vec(std::sin(cam_yaw), -std::cos(cam_yaw), 0.0);
            const double pan_spd = cam_radius * 0.65 * dt;
            cam_target += (fwd_vec * fwd_in + right_vec * right_in) * pan_spd;
            if (pc->IsInputKeyDown(EKeys::LeftMouseButton) &&
                (std::abs(pc->MouseDeltaX) > 0.01f || std::abs(pc->MouseDeltaY) > 0.01f)) {
                cam_target += (right_vec * static_cast<double>(-pc->MouseDeltaX) +
                               fwd_vec * static_cast<double>(pc->MouseDeltaY)) * (cam_radius * 0.0018);
            }
            cam_target.X = std::clamp(cam_target.X, -3000.0, 3000.0);
            cam_target.Y = std::clamp(cam_target.Y, -3000.0, 3000.0);

            const FVector eye = cam_target + FVector(
                std::cos(cam_pitch) * std::cos(cam_yaw),
                std::cos(cam_pitch) * std::sin(cam_yaw),
                std::sin(cam_pitch)) * cam_radius;
            boot.main_camera->SetActorLocationAndRotation(eye, (cam_target - eye).GetSafeNormal().Rotation());
        }

        double t_cpu0 = FPlatformTime::Seconds();
        if (net_drv) {
            net_drv->TickNetwork(static_cast<float>(dt));
            std::vector<FVioRpcMessage> rpcs;
            net_drv->PollIncoming(rpcs, world);
            for (const auto& rpc : rpcs) {
                if (opts.dedicated_server && rpc.function_name == "__vio_auth_move") {
                    std::vector<uint8_t> adj;
                    if (auth_move.ServerProcessMoveRpc(rpc.payload, world->GetTimeSeconds(), adj)) {
                        for (const Uuid7& cid : net_drv->GetConnectedClientIds()) {
                            net_drv->SendRpcToClient(cid, rpc.target_object_id, "__vio_auth_adjust", adj, true);
                        }
                    }
                } else if (!opts.dedicated_server && rpc.function_name == "__vio_auth_adjust") {
                    auth_move.ClientApplyAdjustRpc(rpc.payload);
                } else if (opts.dedicated_server && rpc.function_name == "__vio_auth_fire") {
                    std::vector<uint8_t> gas;
                    if (auth_combat.ServerValidateAndApplyHit(rpc.payload, gas)) {
                        for (const Uuid7& cid : net_drv->GetConnectedClientIds()) {
                            net_drv->SendRpcToClient(cid, rpc.target_object_id, "__vio_auth_gas", gas, true);
                        }
                    }
                } else if (!opts.dedicated_server && rpc.function_name == "__vio_auth_gas") {
                    auth_combat.ClientApplyGasStateRpc(rpc.payload);
                }
            }
            if (opts.dedicated_server && net_drv->GetConnectedClientCount() > 0) {
                net_drv->SyncWorldReplicatedActors(world);
            }
        }
        world->Tick(static_cast<float>(dt));
        if (GEngine) GEngine->TickDebugMessages(static_cast<float>(dt));
        double t_cpu1 = FPlatformTime::Seconds();

        FrameMetrics fm{};
        fm.frame_index = frame_idx;
        fm.delta_seconds = dt;
        fm.cpu_tick_ms = (t_cpu1 - t_cpu0) * 1000.0;

        if (rhi_ok) {
            if (!cam_kfs.empty()) {
                const double cam_t = (opts.fixed_dt > 0.0)
                    ? (static_cast<double>(frame_idx) * opts.fixed_dt)
                    : std::max(0.0, static_cast<double>(world->GetTimeSeconds()) - dt);
                evalCameraPath(cam_t);
            }
            renderer.RenderWorld(world, hud, window.GetNativeHandle(), fm);
            if (opts.capture_rgba_stdout) {
                int rw = 0, rh = 0;
                if (renderer.ReadbackRGBA8(capture_rgba, rw, rh) && !capture_rgba.empty()) {
                    std::fwrite(capture_rgba.data(), 1, capture_rgba.size(), stdout);
                    std::fflush(stdout);
                }
            }
        } else {
            fm.raycasts = static_cast<uint32_t>(world->RaycastCountThisFrame);
            fm.overlaps = static_cast<uint32_t>(world->OverlapCountThisFrame);
        }

        Telemetry::Get().RecordFrame(fm);
        pc->EndFrameInput();
        frame_idx++;
    }

    if (!opts.dump_scene_path.empty()) {
        FFileHelper::SaveStringToFile(FString(world->DumpSceneJson()), opts.dump_scene_path.c_str());
    }
    if (!opts.screenshot_path.empty() && rhi_ok) {
        renderer.SaveScreenshotPNG(opts.screenshot_path);
    }

    int exit_code = FPlatformMisc::GetExitStatus();
    Telemetry::Get().EmitEvent("session_end",
        "{\"frames\":" + std::to_string(frame_idx) + ",\"exit_code\":" + std::to_string(exit_code) + "}");

    if (net_drv) {
        net_drv->CloseUdp();
    }
    if (!opts.headless) {
        AudioEngine::Get().StopOutputDevice();
    }
    renderer.Shutdown();
    window.Destroy();
    return exit_code;
}

HotReloadResult ReloadGameModule(UWorld* world,
                                 const std::string& module_lib_path,
                                 bool migrate_actors) {
    HotReloadResult res;
    if (module_lib_path.empty()) {
        res.error = "module_lib_path is required";
        return res;
    }
    std::error_code ec;
    fs::path src_lib = fs::absolute(module_lib_path, ec).lexically_normal();
    if (ec || !fs::is_regular_file(src_lib, ec)) {
        res.error = "Module library not found: " + module_lib_path;
        return res;
    }

    // 1. Snapshot all currently registered UClass factories & live actor properties before dlopen/LoadLibraryA
    std::vector<UClass*> pre_classes;
    ClassRegistry::Get().GetAllClasses(pre_classes);
    std::unordered_map<UClass*, UObjectFactoryFn> pre_factories;
    pre_factories.reserve(pre_classes.size());
    for (UClass* c : pre_classes) {
        if (c) pre_factories[c] = c->Factory;
    }

    std::unordered_map<Uuid7, std::unordered_map<std::string, FReflectedPropValue>> pre_actor_props;
    if (migrate_actors && world) {
        for (AActor* a : world->Actors) {
            if (!IsValid(a) || !a->ObjectId.IsValid()) continue;
            UClass* cls = a->GetClass();
            if (!cls) continue;
            std::unordered_map<std::string, FReflectedPropValue> props;
            for (const UClass* walk = cls; walk != nullptr; walk = walk->SuperClass) {
                for (const FProperty& p : walk->Properties) {
                    if (!p.Getter) continue;
                    FReflectedPropValue val;
                    if (p.Getter(a, val)) {
                        props.emplace(p.Name.ToString().Std(), std::move(val));
                    }
                }
            }
            if (!props.empty()) {
                pre_actor_props.emplace(a->ObjectId, std::move(props));
            }
        }
    }

    // 2. Copy library to a UUIDv7-stamped temp path so OS loader loads a fresh image
    using CreateFn = IModuleInterface* (*)();
    using AbiSigFn = const char* (*)();
    const std::string expected_abi = ComputeEngineAbiSignature();

#ifdef _WIN32
    fs::path shadow_copy;
    std::string load_err;
    HMODULE h = CopyDllAndPdbToShadowAndLoad(src_lib, shadow_copy, load_err);
    if (!h) {
        res.error = load_err;
        return res;
    }
    const std::string copy_utf8 = shadow_copy.string();
    res.loaded_copy_path = copy_utf8;
    if (auto abi_fn = reinterpret_cast<AbiSigFn>(GetProcAddress(h, "ooo_module_abi_signature"))) {
        const char* got = abi_fn();
        if (!got || expected_abi != got) {
            std::string got_str = got ? std::string(got) : std::string("<null>");
            FreeLibrary(h);
            res.error = "ABI signature mismatch during hot-reload of " + copy_utf8 +
                        ": expected " + expected_abi + ", exported " + got_str;
            return res;
        }
    }
    if (auto fn = reinterpret_cast<CreateFn>(GetProcAddress(h, "ooo_create_primary_module"))) {
        if (IModuleInterface* mi = fn()) mi->StartupModule();
    }
#else
    fs::path shadow_copy;
    std::string load_err;
    void* h = CopySharedLibToShadowAndLoad(src_lib, RTLD_NOW | RTLD_LOCAL, shadow_copy, load_err);
    if (!h) {
        res.error = load_err;
        return res;
    }
    res.loaded_copy_path = shadow_copy.string();
    if (auto abi_fn = reinterpret_cast<AbiSigFn>(dlsym(h, "ooo_module_abi_signature"))) {
        const char* got = abi_fn();
        if (!got || expected_abi != got) {
            std::string got_str = got ? std::string(got) : std::string("<null>");
            dlclose(h);
            res.error = "ABI signature mismatch during hot-reload of " + res.loaded_copy_path +
                        ": expected " + expected_abi + ", exported " + got_str;
            return res;
        }
    }
    if (auto fn = reinterpret_cast<CreateFn>(dlsym(h, "ooo_create_primary_module"))) {
        if (IModuleInterface* mi = fn()) mi->StartupModule();
    }
#endif

    // 4. Identify every UClass whose factory pointer was refreshed by the newly loaded module
    std::vector<UClass*> post_classes;
    ClassRegistry::Get().GetAllClasses(post_classes);
    std::unordered_set<UClass*> refreshed;
    for (UClass* c : post_classes) {
        if (!c || !c->Factory) continue;
        auto it = pre_factories.find(c);
        if (it == pre_factories.end() || it->second != c->Factory) {
            refreshed.insert(c);
        }
    }
    res.classes_refreshed = static_cast<int>(refreshed.size());

    // 5. Migrate live world actors belonging to refreshed classes while preserving UUIDv7 ObjectId
    if (migrate_actors && world && !refreshed.empty()) {
        for (int32 i = 0; i < world->Actors.Num(); ++i) {
            AActor* old_actor = world->Actors[i];
            if (!IsValid(old_actor)) continue;
            UClass* cls = old_actor->GetClass();
            if (!cls || refreshed.find(cls) == refreshed.end()) continue;

            const Uuid7 preserved_id = old_actor->ObjectId;
            const FName preserved_name = old_actor->NamePrivate;
            const FTransform preserved_xf = old_actor->GetActorTransform();
            const bool preserved_hidden = old_actor->IsHidden();
            AActor* preserved_owner = old_actor->GetOwner();
            APawn* preserved_instigator = old_actor->GetInstigator();

            const auto prop_it = pre_actor_props.find(preserved_id);

            AActor* new_actor = Cast<AActor>(cls->CreateInstance());
            if (!new_actor) continue;
            new_actor->ObjectClass = cls;
            new_actor->OuterPrivate = world;
            new_actor->WorldPrivate = world;
            new_actor->NamePrivate = preserved_name;
            new_actor->PostInitProperties();

            // Detach old actor components from world registries and preserve exact UUIDv7 on new actor
            for (UActorComponent* comp : old_actor->OwnedComponents) {
                if (auto* pc = Cast<UPrimitiveComponent>(comp)) {
                    world->UnregisterPrimitive(pc);
                }
                if (auto* sc = Cast<USceneComponent>(comp)) {
                    int32 sidx = world->SceneComponents.Find(sc);
                    if (sidx != INDEX_NONE) world->SceneComponents.RemoveAt(sidx);
                }
            }
            old_actor->ObjectFlags |= RF_PendingKill;
            ObjectRegistry::Get().RebindObjectId(new_actor, preserved_id);

            if (prop_it != pre_actor_props.end() && !prop_it->second.empty()) {
                ApplyReflectedProperties(new_actor, prop_it->second);
            }
            new_actor->SetOwner(preserved_owner);
            new_actor->SetInstigator(preserved_instigator);
            new_actor->SetActorTransform(preserved_xf);
            new_actor->SetActorHiddenInGame(preserved_hidden);

            world->Actors[i] = new_actor;
            if (new_actor->RootComponent) {
                new_actor->RootComponent->OwnerPrivate = new_actor;
                world->RegisterSceneComponent(new_actor->RootComponent);
            }
            for (UActorComponent* comp : new_actor->OwnedComponents) {
                if (!comp) continue;
                comp->OwnerPrivate = new_actor;
                if (auto* sc = Cast<USceneComponent>(comp)) world->RegisterSceneComponent(sc);
                if (auto* pc = Cast<UPrimitiveComponent>(comp)) world->RegisterPrimitive(pc);
            }
            res.actors_migrated++;
        }
    }

    Telemetry::Get().EmitLog("LogOooHotReload", LogSeverity::Display,
        "Hot-reloaded " + src_lib.filename().string() + " -> refreshed " +
        std::to_string(res.classes_refreshed) + " class(es), migrated " +
        std::to_string(res.actors_migrated) + " actor(s)");
    res.ok = true;
    return res;
}

} // namespace ooo
