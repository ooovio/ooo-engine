#pragma once

#include "ooo/uuid7.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ooo {

struct BuildOptions {
    std::string uproject_path;
    std::string engine_root;
    std::string output_dir;
    bool clean = false;
    bool verbose = false;
};

enum class EBuildProcessStatusKind {
    Exited,
    Signaled,
    LaunchFailed
};

struct FBuildProcessResult {
    EBuildProcessStatusKind kind = EBuildProcessStatusKind::LaunchFailed;
    int exit_code = -1;
    int signal_number = 0;
    std::string output;
    bool Succeeded() const {
        return kind == EBuildProcessStatusKind::Exited && exit_code == 0;
    }
};

struct FBuildUnitFailure {
    std::string source_path;
    std::string phase; // "compile" or "link"
    EBuildProcessStatusKind status_kind = EBuildProcessStatusKind::Exited;
    int exit_code = -1;
    int signal_number = 0;
    std::string diagnostic;
};

struct BuildResult {
    bool ok = false;
    std::vector<std::string> built_modules;
    std::string output_dylib;
    double elapsed_seconds = 0.0;
    std::string error;
    std::vector<FBuildUnitFailure> failures;
};

struct FPackageOptions {
    std::string uproject_path;
    std::string output_dir;
    std::string engine_root;
    std::string module_dir_override;
    bool build_iostore = true;
    bool compress_iostore = true;
    bool create_app_bundle = false;
    size_t max_content_files = 0;        // 0 = unlimited; non-zero enforces a hard packaging error above limit
    uint64_t max_content_file_bytes = 0; // 0 = unlimited; non-zero enforces a hard packaging error above limit
};

struct FPackageResult {
    bool ok = false;
    Uuid7 package_id = Uuid7::New();
    std::string output_dir;
    std::string manifest_path;
    std::string iostore_utoc_path;
    std::string iostore_ucas_path;
    std::string launcher_path;
    std::string app_bundle_path;
    size_t packaged_files = 0;
    size_t iostore_entries = 0;
    size_t cooked_meshlets = 0;
    uint64_t total_output_bytes = 0;
    double elapsed_seconds = 0.0;
    std::string error;
};

enum class EToolchainKind {
    ClangMacOS,
    ClangLinux,
    MsvcWindows,
    ClangClWindows
};

struct FModuleCompileCommandSpec {
    EToolchainKind toolchain = EToolchainKind::ClangMacOS;
    std::string compiler_path;
    std::string sdk_path;
    std::string api_macro;
    bool standalone_gen_cpp = false;
    std::vector<std::string> include_dirs;
    std::string src_path;
    std::string obj_path;
    std::string depfile_path;
    bool emit_show_includes = false;
};

struct FModuleLinkCommandSpec {
    EToolchainKind toolchain = EToolchainKind::ClangMacOS;
    std::string linker_path;
    std::string sdk_path;
    std::string module_name;
    std::vector<std::string> obj_paths;
    std::string engine_lib_dir;
    std::string out_lib_path;
};

std::string FormatModuleCompileCommand(const FModuleCompileCommandSpec& spec);
std::string FormatModuleLinkCommand(const FModuleLinkCommandSpec& spec);

// Decode raw POSIX wait status (or Windows exit code) into structured exit / signal / launch-failure status.
FBuildProcessResult DecodeSubprocessWaitStatus(int raw_status, bool launch_failed = false);
std::string FormatBuildProcessStatus(const FBuildProcessResult& status);
// Extract a bounded, sanitized first compiler/linker error diagnostic (location + message).
std::string ExtractFirstCompilerDiagnostic(const std::string& raw_output, size_t max_chars = 320);

// Deterministic 64-hex BLAKE3 hash of engine C++ ABI headers (include/ue/**, rhi.h, uuid7.h)
std::string ComputeEngineAbiSignature(const std::string& engine_root = "");

// Resolves ABI- and source-manifest-fresh compiled runtime module directory for a .uproject, automatically
// performing an out-of-tree rebuild into a temp cache when missing, ABI-stale, or input-stale (leaving source project untouched).
std::string ResolveOrBuildProjectModules(const std::string& uproject_path,
                                         const std::string& explicit_module_dir,
                                         std::string* out_error = nullptr,
                                         bool* out_rebuilt = nullptr,
                                         std::vector<FBuildUnitFailure>* out_failures = nullptr);

BuildResult BuildProject(const BuildOptions& opts);
FPackageResult PackageProject(const FPackageOptions& opts);

} // namespace ooo
