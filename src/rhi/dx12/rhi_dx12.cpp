#include "ooo/rhi_dx12.h"
#include "ooo/engine_paths.h"
#include "ooo/rhi_cuda.h"
#include "ooo/rhi_metal.h"
#include "ooo/vio_capture.h"
#include "ooo/vio_font.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/telemetry.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wincodec.h>

#ifdef OOO_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

using Microsoft::WRL::ComPtr;
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

namespace ooo {

// Shared 6-plane per-page VSM frustum culling helper (parity with Metal 3 & Vulkan 1.3)
[[maybe_unused]] static void FilterDrawsForVsmPageDX12(const std::vector<RenderDrawItem>& draws,
                                      const float page_planes[6][4],
                                      uint32_t clipmap_level,
                                      std::vector<uint32_t>& out_indices,
                                      uint32_t* out_culled = nullptr) {
    out_indices.clear();
    const float min_coarse_r = (clipmap_level >= 2u)
        ? (40.0f * static_cast<float>(1u << (clipmap_level - 1u))) : 0.0f;
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& item = draws[i];
        if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
        if (item.bound_radius > 0.0f) {
            if ((min_coarse_r > 0.0f && item.bound_radius < min_coarse_r) ||
                !IsSphereInsideFrustumPlanes(page_planes, item.bound_origin, item.bound_radius)) {
                if (out_culled) (*out_culled)++;
                continue;
            }
        }
        out_indices.push_back(static_cast<uint32_t>(i));
    }
}

static std::filesystem::path GetCurrentExeDirDX12() {
    std::error_code ec;
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4]{};
    DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (len > 0 && len < sizeof(buf) / sizeof(buf[0])) {
        return std::filesystem::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            return std::filesystem::canonical(std::filesystem::path(buf.c_str()), ec).parent_path();
        }
    }
#else
    char buf[4096]{};
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
#endif
    return {};
}

const char* GetDX12ShaderSourcePath() {
    namespace fs = std::filesystem;
    static std::string s_path;
    std::error_code ec;
    if (const char* env_dir = std::getenv("OOO_SHADER_DIR"); env_dir && env_dir[0] != '\0') {
        fs::path cand = fs::path(env_dir) / "ooo_dx12.hlsl";
        if (fs::is_regular_file(cand, ec)) {
            s_path = cand.string();
            return s_path.c_str();
        }
    }
    const fs::path exe_dir = GetCurrentExeDirDX12();
    if (!exe_dir.empty()) {
        fs::path c1 = exe_dir.parent_path() / "Shaders" / "ooo_dx12.hlsl";
        if (fs::is_regular_file(c1, ec)) { s_path = c1.string(); return s_path.c_str(); }
        fs::path c2 = exe_dir / "Shaders" / "ooo_dx12.hlsl";
        if (fs::is_regular_file(c2, ec)) { s_path = c2.string(); return s_path.c_str(); }
    }
    {
        fs::path c3(ResolveEngineFilePath("src/rhi/dx12/shaders/ooo_dx12.hlsl"));
        if (fs::is_regular_file(c3, ec)) { s_path = c3.string(); return s_path.c_str(); }
    }
    s_path = "src/rhi/dx12/shaders/ooo_dx12.hlsl";
    return s_path.c_str();
}

bool ValidateDX12ShaderParity(std::string* out_report) {
    std::ifstream f(GetDX12ShaderSourcePath());
    if (!f) {
        if (out_report) *out_report = std::string("Cannot open HLSL shader: ") + GetDX12ShaderSourcePath();
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();

    // 1. Strip comments & string literals while checking balanced {}, (), []
    std::string stripped;
    stripped.reserve(src.size());
    struct DelimEntry { char ch; int line; };
    std::vector<DelimEntry> stack;
    bool braces_ok = true;
    std::string brace_err;
    int line = 1;
    bool in_line_comment = false;
    bool in_block_comment = false;
    bool in_dquote = false;
    bool in_squote = false;

    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];
        char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (c == '\n') {
            line++;
            if (in_line_comment) in_line_comment = false;
            stripped.push_back('\n');
            continue;
        }
        if (in_line_comment) continue;
        if (in_block_comment) {
            if (c == '*' && next == '/') { in_block_comment = false; ++i; }
            continue;
        }
        if (in_dquote) {
            if (c == '\\' && next != '\0') { ++i; continue; }
            if (c == '"') in_dquote = false;
            continue;
        }
        if (in_squote) {
            if (c == '\\' && next != '\0') { ++i; continue; }
            if (c == '\'') in_squote = false;
            continue;
        }
        if (c == '/' && next == '/') { in_line_comment = true; ++i; continue; }
        if (c == '/' && next == '*') { in_block_comment = true; ++i; continue; }
        if (c == '"') { in_dquote = true; continue; }
        if (c == '\'') { in_squote = true; continue; }

        stripped.push_back(c);
        if (c == '{' || c == '(' || c == '[') {
            stack.push_back({c, line});
        } else if (c == '}' || c == ')' || c == ']') {
            char want = (c == '}') ? '{' : ((c == ')') ? '(' : '[');
            if (stack.empty() || stack.back().ch != want) {
                if (braces_ok) {
                    braces_ok = false;
                    brace_err = std::string("Unmatched '") + c + "' at line " + std::to_string(line);
                }
            } else {
                stack.pop_back();
            }
        }
    }
    if (braces_ok && !stack.empty()) {
        braces_ok = false;
        brace_err = std::string("Unclosed '") + stack.back().ch + "' from line " + std::to_string(stack.back().line);
    }

    // 2. Verify all 39 required HLSL SM 6.x shader stages/functions (29 prior + 10 photorealism/Item1-2 stages)
    static const char* kRequiredSymbols[] = {
        "sky_atmosphere_mrt_ps",
        "pbr_mrt_ps",
        "SampleCascadeShadowPCF",
        "poisson16",
        "viogi_composite_ps",
        "taa_tonemap_mrt_ps",
        "auto_exposure_histogram_cs",
        "auto_exposure_adapt_cs",
        "hiz_build_mip0_cs",
        "hiz_downsample_cs",
        "sdf_gi_probe_trace_cs",
        "meshlet_cull_cs",
        "meshlet_as",
        "meshlet_ms",
        "clustered_light_cull_cs",
        "volumetric_fog_inject_cs",
        "volumetric_fog_integrate_cs",
        "rt_shadows_reflections_gi_cs",
        "pbr_wpo_vs",
        "pbr_substrate_ps",
        "SampleVirtualTexture",
        "vsm_mark_pages_cs",
        "SampleVirtualShadowMap",
        "rt_multi_bounce_gi_cs",
        "rt_restir_temporal_cs",
        "rt_restir_spatial_cs",
        "rt_svgf_temporal_cs",
        "rt_svgf_atrous_cs",
        "particle_sim_cs",
        "particle_billboard_vs",
        "particle_billboard_ps",
        "generate_brdf_lut_cs",
        "bake_sky_cubemap_mip0_cs",
        "prefilter_ibl_cubemap_cs",
        "shadow_masked_vs",
        "point_shadow_vs",
        "shadow_masked_ps",
        "SamplePointShadowPCF",
        "EvaluateRectLightLTC",
        "SampleSurfaceCacheGI",
        "UnpackTangentFromNormal",
        "GpuRtInstanceMeta",
        "FmsEms",
        "coat_spec",
        "flags & 4096u"
    };
    static const char* kPhase1RtSymbols[] = {
        "GpuRtInstanceGeom",
        "SampleRtHitAlbedoDX12",
        "rt_soft_sun_shadow_cs",
        "rt_soft_sun_shadow_denoise_cs",
        "rt_restir_di_temporal_cs",
        "rt_restir_di_spatial_shade_cs",
        "rt_restir_di_denoise_cs",
        "rt_direct_resolve_cs",
        "ApplyGeometricSpecularAA",
        "sky_transmittance_lut_cs",
        "sky_multiscatter_lut_cs",
        "sky_aerial_lut_cs"
    };
    std::vector<std::string> missing_stages;
    for (const char* sym : kRequiredSymbols) {
        if (stripped.find(sym) == std::string::npos) missing_stages.emplace_back(sym);
    }
    std::vector<std::string> missing_phase1_rt;
    for (const char* sym : kPhase1RtSymbols) {
        if (stripped.find(sym) == std::string::npos) missing_phase1_rt.emplace_back(sym);
    }

    // 3. Verify FrameConstants bound to register(b0) contains all 6 required fields
    static const char* kRequiredFrameFields[] = {
        "view_proj",
        "inv_view_proj",
        "prev_view_proj",
        "cascade_view_proj",
        "jitter_params",
        "gi_sh",
        "prev_camera_pos",
        "proj_depth_params"
    };
    std::vector<std::string> missing_frame_fields;
    bool frame_b0_bound = false;
    std::string frame_block;

    size_t cb_pos = stripped.find("cbuffer FrameConstants");
    if (cb_pos != std::string::npos) {
        size_t open_b = stripped.find('{', cb_pos);
        if (open_b != std::string::npos && stripped.substr(cb_pos, open_b - cb_pos).find("register(b0)") != std::string::npos) {
            frame_b0_bound = true;
            size_t close_b = stripped.find('}', open_b);
            if (close_b != std::string::npos) frame_block = stripped.substr(open_b, close_b - open_b + 1);
        }
    }
    if (!frame_b0_bound) {
        bool has_b0_bind = (stripped.find("ConstantBuffer<GpuFrameConstants>") != std::string::npos) &&
                           (stripped.find("register(b0)") != std::string::npos);
        size_t st_pos = stripped.find("struct GpuFrameConstants");
        if (has_b0_bind && st_pos != std::string::npos) {
            size_t open_b = stripped.find('{', st_pos);
            size_t close_b = (open_b != std::string::npos) ? stripped.find('}', open_b) : std::string::npos;
            if (open_b != std::string::npos && close_b != std::string::npos) {
                frame_b0_bound = true;
                frame_block = stripped.substr(open_b, close_b - open_b + 1);
            }
        }
    }
    if (frame_b0_bound) {
        for (const char* fld : kRequiredFrameFields) {
            if (frame_block.find(fld) == std::string::npos) missing_frame_fields.emplace_back(fld);
        }
    }
    const bool frame_cb_ok = frame_b0_bound && missing_frame_fields.empty();

    // 4. Verify zero Metal Shading Language (MSL) syntax leakage & zero inverted LH normal flip bug
    static const char* kForbiddenMslTokens[] = {
        "[[buffer(",
        "[[texture(",
        "device const ",
        "threadgroup ",
        "metal::",
        "using namespace metal",
        "if (!is_front) N = -N;"
    };
    std::vector<std::string> msl_leaks;
    for (const char* tok : kForbiddenMslTokens) {
        if (stripped.find(tok) != std::string::npos) msl_leaks.emplace_back(tok);
    }
    const bool msl_clean = msl_leaks.empty();

    // 5. Static HLSL Register Binding & [numthreads] Semantic Verifier
    bool regs_ok = true;
    std::string reg_err;
    {
        std::unordered_map<int, int> seen_b_slots;
        size_t pos = 0;
        while ((pos = stripped.find("register(", pos)) != std::string::npos) {
            pos += 9;
            size_t endp = stripped.find(')', pos);
            if (endp == std::string::npos) { regs_ok = false; reg_err = "unclosed register()"; break; }
            std::string spec = stripped.substr(pos, endp - pos);
            if (spec.size() < 2u || (spec[0] != 'b' && spec[0] != 't' && spec[0] != 'u' && spec[0] != 's')) {
                regs_ok = false; reg_err = "invalid register class: " + spec; break;
            }
            int slot = std::atoi(spec.c_str() + 1);
            const int max_slot = (spec[0] == 't') ? 127 : 64;
            if (slot < 0 || slot > max_slot) {
                regs_ok = false; reg_err = "register slot out of bounds: " + spec; break;
            }
            if (spec[0] == 'b' && slot >= 1) {
                seen_b_slots[slot]++;
                if (seen_b_slots[slot] > 1) {
                    regs_ok = false; reg_err = "duplicate cbuffer slot b" + std::to_string(slot); break;
                }
            }
            pos = endp + 1;
        }
    }

    bool numthreads_ok = true;
    int numthreads_count = 0;
    {
        size_t pos = 0;
        while ((pos = stripped.find("[numthreads(", pos)) != std::string::npos) {
            pos += 12;
            size_t endp = stripped.find(")]", pos);
            if (endp == std::string::npos) { numthreads_ok = false; break; }
            std::string args = stripped.substr(pos, endp - pos);
            int tx = 0, ty = 0, tz = 0;
            if (std::sscanf(args.c_str(), "%d , %d , %d", &tx, &ty, &tz) != 3 ||
                tx <= 0 || ty <= 0 || tz <= 0 || (tx * ty * tz) > 1024) {
                numthreads_ok = false;
                break;
            }
            numthreads_count++;
            pos = endp + 2;
        }
        if (numthreads_count < 16) numthreads_ok = false;
    }

    const bool semantics_ok =
        (stripped.find("SV_Position") != std::string::npos) &&
        (stripped.find("SV_Target0") != std::string::npos) &&
        (stripped.find("SV_Target1") != std::string::npos) &&
        (stripped.find("SV_IsFrontFace") != std::string::npos) &&
        (stripped.find("SV_DispatchThreadID") != std::string::npos);

    const bool mpc_cb_ok =
        (stripped.find("cbuffer MpcConstants") != std::string::npos) &&
        (stripped.find("g_mpc_slots[64]") != std::string::npos);

    static_assert(sizeof(GpuFrameConstants) == 2304, "DX12 GpuFrameConstants layout parity");
    static_assert(sizeof(GpuDrawUniforms) == 128, "DX12 GpuDrawUniforms layout parity");
    static_assert(sizeof(GpuVertex) == 32, "DX12 GpuVertex layout parity");
    static_assert(sizeof(GpuSkinVertex) == 64, "DX12 GpuSkinVertex layout parity");
    static_assert(sizeof(GpuPointShadowInfo) == 144, "DX12 GpuPointShadowInfo layout parity");
    static_assert(sizeof(GpuMpcUniforms) == 1024, "DX12 GpuMpcUniforms layout parity");
    const bool layout_ok = true;

    const size_t total_stages = std::size(kRequiredSymbols);
    const size_t found_stages = total_stages - missing_stages.size();
    const size_t total_p1 = std::size(kPhase1RtSymbols);
    const size_t found_p1 = total_p1 - missing_phase1_rt.size();
    const bool all_ok = missing_stages.empty() && missing_phase1_rt.empty() && braces_ok && frame_cb_ok && msl_clean &&
                        regs_ok && numthreads_ok && semantics_ok && mpc_cb_ok && layout_ok;

    if (out_report) {
        std::ostringstream rep;
        rep << "DX12 HLSL SM 6.x parity " << (all_ok ? "VERIFIED" : "FAILED")
            << " (" << found_stages << "/" << total_stages << " shader stages; "
            << "phase1_rt=" << found_p1 << "/" << total_p1 << "; "
            << "braces=" << (braces_ok ? "OK" : ("FAIL:" + brace_err)) << "; "
            << "frame_b0=" << (frame_cb_ok ? "OK" : "FAIL") << "; "
            << "regs=" << (regs_ok ? "OK" : ("FAIL:" + reg_err)) << "; "
            << "numthreads=" << (numthreads_ok ? "OK" : "FAIL") << "(" << numthreads_count << "); "
            << "semantics=" << (semantics_ok ? "OK" : "FAIL") << "; "
            << "mpc_cb=" << (mpc_cb_ok ? "OK" : "FAIL") << "; "
            << "layout=OK; "
            << "msl_leak=" << (msl_clean ? "NONE" : "DETECTED") << ")";
        if (!missing_stages.empty()) {
            rep << " | missing stages: ";
            for (size_t i = 0; i < missing_stages.size(); ++i) {
                if (i) rep << ", ";
                rep << missing_stages[i];
            }
        }
        if (!frame_b0_bound) {
            rep << " | missing register(b0) FrameConstants binding";
        } else if (!missing_frame_fields.empty()) {
            rep << " | missing b0 fields: ";
            for (size_t i = 0; i < missing_frame_fields.size(); ++i) {
                if (i) rep << ", ";
                rep << missing_frame_fields[i];
            }
        }
        if (!msl_leaks.empty()) {
            rep << " | MSL leakage: ";
            for (size_t i = 0; i < msl_leaks.size(); ++i) {
                if (i) rep << ", ";
                rep << msl_leaks[i];
            }
        }
        *out_report = rep.str();
    }
    return all_ok;
}


} // namespace ooo

#ifdef _WIN32
#include "rhi_dx12_win32.inl"
#else
namespace ooo {
DX12DeviceInfo QueryDX12DeviceInfo() { return DX12DeviceInfo{}; }
std::unique_ptr<IRHIDevice> CreateDX12RHIDevice() { return nullptr; }
uint32_t GetLastDX12ValidationErrorCount() { return 0u; }
DX12ValidationDiagnostics GetLastDX12ValidationDiagnostics() { return DX12ValidationDiagnostics{}; }
bool VerifyDX12CudaExternalInterop(uint32_t, float*) { return false; }
} // namespace ooo
#endif

#ifndef __APPLE__
namespace ooo {
std::unique_ptr<IRHIDevice> CreateMetalRHIDevice() { return nullptr; }
} // namespace ooo
#endif
